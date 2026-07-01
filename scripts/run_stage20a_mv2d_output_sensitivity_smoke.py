#!/usr/bin/env python3
"""Run the Stage20-A MV2D output-sensitivity smoke.

This is a bounded downstream-2 smoke only. It prepares a small MV2D input
package, optionally runs MV2D inference for A/B/C extrinsic conditions, and
writes an explicit blocker report when runtime output sensitivity cannot be
established.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
MV2D_ROOT = ROOT / "external" / "MV2D"
MV2D_CONFIG = MV2D_ROOT / "configs" / "mv2d" / "exp" / "mv2d_r50_frcnn_two_frames_1408x512_ep72.py"
MV2D_CKPT = DATA_ROOT / "checkpoints" / "mv2d" / "mv2d_t_r50_two_frames_ep72.pth"

STAGE10_LOCKED_JSONL = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_LOCKED_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

RUNTIME_DIR = OUTPUTS / "stage20a_mv2d_runtime"
TEST_WRAPPER = RUNTIME_DIR / "stage20a_mv2d_test_wrapper.py"
CASE_MANIFEST_CSV = OUTPUTS / "stage20a_mv2d_case_manifest.csv"
CONTRACT_CSV = OUTPUTS / "stage20a_mv2d_runtime_contract_audit.csv"
REPEAT_NOISE_CSV = OUTPUTS / "stage20a_mv2d_repeat_noise.csv"
OUTPUT_DIFF_CSV = OUTPUTS / "stage20a_mv2d_extrinsic_patch_output_diff.csv"
REPORT_JSON = OUTPUTS / "stage20a_mv2d_output_sensitivity_smoke_report.json"
AUDIT_MD = OUTPUTS / "stage20a_mv2d_output_sensitivity_audit.md"

SEED = 20260701
TOPK = 50
CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
CATEGORIES = [
    "car",
    "truck",
    "trailer",
    "bus",
    "construction_vehicle",
    "bicycle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "barrier",
]
CONDITIONS = ("A_base", "B_base_repeat", "C_controlled_perturb")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Only build and audit the Stage20-A input package.")
    parser.add_argument("--run-inference", action="store_true", help="Run MV2D inference for A/B/C after preparation.")
    parser.add_argument("--case-limit", type=int, default=40)
    parser.add_argument("--one-case", action="store_true", help="Run only the first case through A/B/C inference.")
    parser.add_argument("--conda-env", default="calibguard-mv2d")
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def matrix_json(value: Any) -> str:
    return json.dumps(np.asarray(value, dtype=np.float64).round(9).tolist(), separators=(",", ":"))


def sample_token_from_candidate_id(candidate_id: str) -> str:
    match = re.match(r"^nuscenes_([0-9a-f]{32})_", candidate_id)
    if not match:
        raise ValueError(f"cannot parse sample token from {candidate_id}")
    return match.group(1)


def load_infos(*paths: Path) -> dict[str, dict[str, Any]]:
    infos: dict[str, dict[str, Any]] = {}
    for path in paths:
        obj = pickle.loads(path.read_bytes())
        rows = obj.get("infos", obj.get("data_list", [])) if isinstance(obj, dict) else obj
        for row in rows:
            if isinstance(row, dict) and row.get("token"):
                infos[str(row["token"])] = row
    return infos


def load_info_metadata(path: Path) -> dict[str, Any]:
    obj = pickle.loads(path.read_bytes())
    return dict(obj.get("metadata", {})) if isinstance(obj, dict) else {}


def stable_hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def finite_percentile(values: list[float], q: float, default: float = 0.0) -> float:
    finite = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if finite.size == 0:
        return default
    return float(np.percentile(finite, q))


def finite_median(values: list[float], default: float = 0.0) -> float:
    finite = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if finite.size == 0:
        return default
    return float(np.median(finite))


def native_lidar_to_camera(info: dict[str, Any], camera: str) -> np.ndarray:
    cam = info["cams"][camera]
    sensor2lidar_rotation = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
    sensor2lidar_translation = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64)
    lidar2camera_r = np.linalg.inv(sensor2lidar_rotation)
    lidar2camera_t = sensor2lidar_translation @ lidar2camera_r.T
    lidar2camera_rt = np.eye(4, dtype=np.float64)
    lidar2camera_rt[:3, :3] = lidar2camera_r.T
    lidar2camera_rt[3, :3] = -lidar2camera_t
    return lidar2camera_rt.T


def set_cam_from_lidar_to_camera(cam_info: dict[str, Any], transform: np.ndarray) -> None:
    t = np.asarray(transform, dtype=np.float64)
    r_lidar_to_cam = t[:3, :3]
    sensor2lidar_rotation = np.linalg.inv(r_lidar_to_cam)
    sensor2lidar_translation = -sensor2lidar_rotation @ t[:3, 3]
    cam_info["sensor2lidar_rotation"] = sensor2lidar_rotation.astype(np.float32)
    cam_info["sensor2lidar_translation"] = sensor2lidar_translation.astype(np.float32)


def intrinsic4(cam_info: dict[str, Any]) -> np.ndarray:
    intrinsic = cam_info.get("cam_intrinsic", cam_info.get("camera_intrinsics"))
    arr = np.asarray(intrinsic, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = arr
    return out


def normalize_path(value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str(NUSCENES_ROOT / path)


def camera_payload(info: dict[str, Any], camera: str, transform: np.ndarray) -> dict[str, Any]:
    cam = copy.deepcopy(info["cams"][camera])
    cam["data_path"] = normalize_path(str(cam["data_path"]))
    if "cam_intrinsic" not in cam and "camera_intrinsics" in cam:
        cam["cam_intrinsic"] = copy.deepcopy(cam["camera_intrinsics"])
    if "camera_intrinsics" not in cam and "cam_intrinsic" in cam:
        cam["camera_intrinsics"] = copy.deepcopy(cam["cam_intrinsic"])
    set_cam_from_lidar_to_camera(cam, transform)
    k4 = intrinsic4(cam)
    t = np.asarray(transform, dtype=np.float64)
    cam["intrinsics"] = k4
    cam["extrinsics"] = t.T
    cam["lidar2img"] = k4 @ t
    return cam


def perturb_transform(t_base: np.ndarray) -> np.ndarray:
    yaw = math.radians(2.0)
    delta = np.eye(4, dtype=np.float64)
    # Camera-coordinate yaw is applied around the camera y-axis.
    delta[:3, :3] = np.array(
        [
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ],
        dtype=np.float64,
    )
    delta[:3, 3] = np.array([0.20, 0.0, 0.20], dtype=np.float64)
    return delta @ t_base


def case_condition_transform(case: dict[str, str], condition: str) -> np.ndarray:
    base = matrix(json.loads(case["T_base"]))
    if condition in {"A_base", "B_base_repeat"}:
        return base
    if condition == "C_controlled_perturb":
        return perturb_transform(base)
    raise ValueError(f"unknown condition {condition}")


def select_cases(case_limit: int, seed: int) -> list[dict[str, Any]]:
    locked_report = read_json(STAGE10_LOCKED_REPORT)
    lock_hash = str(locked_report.get("lock_hash") or "")
    input_hashes = locked_report.get("hashes", {})
    rows = list(iter_jsonl(STAGE10_LOCKED_JSONL))

    def add_source_fields(row: dict[str, Any], group: str, index: int) -> dict[str, Any]:
        candidate_id = str(row["candidate_id"])
        return {
            "schema_version": "calibguard.stage20a_mv2d_case_manifest.v1",
            "case_index": index,
            "case_group": group,
            "candidate_id": candidate_id,
            "sample_token": sample_token_from_candidate_id(candidate_id),
            "bucket": str(row.get("bucket") or ""),
            "action": str(row.get("action") or ""),
            "offline_label": str(row.get("offline_label") or ""),
            "DeltaH": row.get("DeltaH"),
            "T_base": matrix_json(row["T_base"]),
            "T_prop": matrix_json(row["T_prop"]),
            "T_perturb": matrix_json(perturb_transform(matrix(row["T_base"]))),
            "perturbation_rule": "camera_yaw_plus_2deg_translation_0p20_0_0p20_left_multiply",
            "stage10_19_lock_hash": lock_hash,
            "stage10_19_candidate_audit_sha256": input_hashes.get("final_candidate_audit_jsonl_sha256", ""),
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_main_table_changed": False,
            "claim_boundary": "stage20a_smoke_only_no_full_transfer",
        }

    groups: list[tuple[str, list[dict[str, Any]]]] = []
    groups.append(
        (
            "accepted_beneficial",
            [
                r
                for r in rows
                if r.get("action") == "accept"
                and r.get("bucket") == "R0_safe_accept"
                and r.get("offline_label") == "beneficial"
            ],
        )
    )
    groups.append(
        (
            "deferred_harmful_risk_conflict",
            [
                r
                for r in rows
                if r.get("action") == "defer"
                and (r.get("bucket") == "risk_conflict_defer" or r.get("offline_label") == "harmful")
            ],
        )
    )
    groups.append(
        (
            "deferred_no_risk_secondary_risk",
            [
                r
                for r in rows
                if r.get("action") == "defer"
                and r.get("bucket") == "secondary_risk_defer"
                and r.get("offline_label") == "no_risk_change"
            ],
        )
    )
    ordinary = [
        r
        for r in rows
        if r.get("action") == "defer"
        and r.get("bucket") == "defer"
        and r.get("offline_label") == "no_risk_change"
    ]
    rng = random.Random(seed)
    rng.shuffle(ordinary)
    groups.append(("random_ordinary_no_risk_defer", ordinary))

    selected: list[dict[str, Any]] = []
    seen_samples: set[str] = set()
    per_group = case_limit // 4
    for group, source_rows in groups:
        count = 0
        for row in source_rows:
            token = sample_token_from_candidate_id(str(row["candidate_id"]))
            if token in seen_samples:
                continue
            seen_samples.add(token)
            selected.append(add_source_fields(row, group, len(selected)))
            count += 1
            if count >= per_group:
                break
    if len(selected) != case_limit:
        raise RuntimeError(f"expected {case_limit} unique Stage20-A cases, got {len(selected)}")
    return selected


def make_condition_infos(cases: list[dict[str, str]], infos: dict[str, dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for case in cases:
        source_info = infos.get(case["sample_token"])
        if source_info is None:
            raise RuntimeError(f"missing nuScenes info for {case['sample_token']}")
        info = copy.deepcopy(source_info)
        info["lidar_path"] = normalize_path(str(info["lidar_path"]))
        patched = case_condition_transform(case, condition)
        patched_cams: dict[str, Any] = {}
        for camera in CAMERAS:
            transform = patched if camera == "CAM_FRONT" else native_lidar_to_camera(source_info, camera)
            patched_cams[camera] = camera_payload(source_info, camera, transform)
        info["cams"] = patched_cams
        info["sweeps"] = [
            {
                camera: {
                    key: copy.deepcopy(patched_cams[camera][key])
                    for key in (
                        "data_path",
                        "type",
                        "sample_data_token",
                        "timestamp",
                        "sensor2lidar_rotation",
                        "sensor2lidar_translation",
                        "cam_intrinsic",
                        "intrinsics",
                        "extrinsics",
                        "lidar2img",
                    )
                    if key in patched_cams[camera]
                }
                for camera in CAMERAS
            }
        ]
        info["stage20a_condition"] = condition
        info["stage20a_candidate_id"] = case["candidate_id"]
        out.append(info)
    return out


def write_coco_stub(path: Path, infos: list[dict[str, Any]]) -> None:
    images: list[dict[str, Any]] = []
    seen: set[str] = set()
    for info in infos:
        for camera in CAMERAS:
            cam = info["cams"][camera]
            image_id = str(cam.get("sample_data_token") or f"{info['token']}_{camera}")
            if image_id in seen:
                continue
            seen.add(image_id)
            images.append(
                {
                    "file_name": str(cam["data_path"]),
                    "id": image_id,
                    "token": info["token"],
                    "cam2ego_rotation": cam.get("sensor2ego_rotation", [1.0, 0.0, 0.0, 0.0]),
                    "cam2ego_translation": cam.get("sensor2ego_translation", [0.0, 0.0, 0.0]),
                    "ego2global_rotation": info.get("ego2global_rotation", [1.0, 0.0, 0.0, 0.0]),
                    "ego2global_translation": info.get("ego2global_translation", [0.0, 0.0, 0.0]),
                    "cam_intrinsic": np.asarray(cam["cam_intrinsic"], dtype=float).tolist(),
                    "width": 1600,
                    "height": 900,
                }
            )
    payload = {
        "images": images,
        "annotations": [],
        "categories": [{"id": i, "name": name} for i, name in enumerate(CATEGORIES)],
    }
    write_json(path, payload)


def write_condition_config(condition: str, info_pkl: Path, coco_json: Path) -> Path:
    config_path = RUNTIME_DIR / f"stage20a_mv2d_{condition}.py"
    config_path.write_text(
        "\n".join(
            [
                f"_base_ = ['{MV2D_CONFIG.as_posix()}']",
                "",
                "import sys",
                "import numpy as np",
                "sys.modules.setdefault('numpy._core', np.core)",
                "sys.modules.setdefault('numpy._core.multiarray', np.core.multiarray)",
                "sys.modules.setdefault('numpy._core.numeric', np.core.numeric)",
                "",
                f"data_root = '{NUSCENES_ROOT.as_posix()}/'",
                "data = dict(",
                "    samples_per_gpu=1,",
                "    workers_per_gpu=0,",
                "    test_dataloader=dict(samples_per_gpu=1, workers_per_gpu=0, shuffle=False),",
                "    train=dict(ann_file=r'%s', ann_file_2d=r'%s', load_separate=False, test_mode=True),"
                % (info_pkl, coco_json),
                "    val=dict(ann_file=r'%s', ann_file_2d=r'%s', load_separate=False, test_mode=True),"
                % (info_pkl, coco_json),
                "    test=dict(ann_file=r'%s', ann_file_2d=r'%s', load_separate=False, test_mode=True),)"
                % (info_pkl, coco_json),
                "gpu_ids = [0]",
                "load_from = None",
                "resume_from = None",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def write_test_wrapper() -> Path:
    TEST_WRAPPER.write_text(
        "\n".join(
            [
                "import runpy",
                "import sys",
                "from pathlib import Path",
                "",
                "import numpy as np",
                "",
                "sys.modules.setdefault('numpy._core', np.core)",
                "for _name in ('multiarray', 'numeric', 'umath', '_multiarray_umath'):",
                "    if hasattr(np.core, _name):",
                "        sys.modules.setdefault('numpy._core.' + _name, getattr(np.core, _name))",
                "",
                f"_mv2d_root = Path(r'{MV2D_ROOT}')",
                "sys.path.insert(0, str(_mv2d_root))",
                "sys.argv = [str(_mv2d_root / 'tools' / 'test.py')] + sys.argv[1:]",
                "runpy.run_path(sys.argv[0], run_name='__main__')",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return TEST_WRAPPER


def cleanup_runtime_transients() -> None:
    for pattern in ("stage20a_mv2d_*_predictions.pkl", "stage20a_mv2d_*_inference.log"):
        for path in RUNTIME_DIR.glob(pattern):
            if path.is_file():
                path.unlink()


def audit_condition_infos(condition: str, info_rows: list[dict[str, Any]], cases: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for info, case in zip(info_rows, cases):
        expected = case_condition_transform(case, condition)
        cam = info["cams"]["CAM_FRONT"]
        k4 = intrinsic4(cam)
        lidar2img = np.asarray(cam["lidar2img"], dtype=np.float64)
        extrinsics = np.asarray(cam["extrinsics"], dtype=np.float64)
        rows.append(
            {
                "condition": condition,
                "candidate_id": case["candidate_id"],
                "sample_token": case["sample_token"],
                "lidar2img_equals_K_at_T": bool(np.max(np.abs(lidar2img - k4 @ expected)) < 1e-5),
                "extrinsics_equals_T_transpose": bool(np.max(np.abs(extrinsics - expected.T)) < 1e-5),
                "intrinsics_is_K4": bool(k4.shape == (4, 4) and np.max(np.abs(np.asarray(cam["intrinsics"]) - k4)) < 1e-5),
                "cam_intrinsic_alias_available": "cam_intrinsic" in cam,
                "camera_sweep_geometry_available": bool(
                    info.get("sweeps")
                    and "CAM_FRONT" in info["sweeps"][0]
                    and all(key in info["sweeps"][0]["CAM_FRONT"] for key in ("lidar2img", "intrinsics", "extrinsics"))
                ),
                "patched_camera": "CAM_FRONT",
                "non_front_cameras": "native_openpcdet_geometry",
            }
        )
    return rows


def prepare_inputs(cases: list[dict[str, Any]]) -> dict[str, Any]:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_runtime_transients()
    write_test_wrapper()
    infos = load_infos(TRAIN_INFO, VAL_INFO)
    metadata = load_info_metadata(TRAIN_INFO) or load_info_metadata(VAL_INFO) or {"version": "v1.0-trainval"}
    write_csv(CASE_MANIFEST_CSV, cases)
    contract_rows: list[dict[str, Any]] = []
    condition_outputs: dict[str, dict[str, str]] = {}
    for condition in CONDITIONS:
        condition_infos = make_condition_infos(cases, infos, condition)
        info_pkl = RUNTIME_DIR / f"stage20a_mv2d_{condition}_infos.pkl"
        coco_json = RUNTIME_DIR / f"stage20a_mv2d_{condition}_mono3d.coco.json"
        config_py = RUNTIME_DIR / f"stage20a_mv2d_{condition}.py"
        with info_pkl.open("wb") as handle:
            pickle.dump({"infos": condition_infos, "metadata": metadata}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        write_coco_stub(coco_json, condition_infos)
        config_py = write_condition_config(condition, info_pkl, coco_json)
        contract_rows.extend(audit_condition_infos(condition, condition_infos, cases))
        condition_outputs[condition] = {
            "info_pkl": rel(info_pkl),
            "coco_json": rel(coco_json),
            "config": rel(config_py),
            "prediction_pkl": rel(RUNTIME_DIR / f"stage20a_mv2d_{condition}_predictions.pkl"),
            "log": rel(RUNTIME_DIR / f"stage20a_mv2d_{condition}_inference.log"),
        }
    write_csv(CONTRACT_CSV, contract_rows)
    return {"condition_outputs": condition_outputs, "contract_rows": contract_rows}


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def conda_python_probe(env: str) -> dict[str, Any]:
    code = (
        "import importlib.metadata as m, json, platform\n"
        "names=['torch','mmcv','mmcv-full','mmdet','mmdet3d','mmsegmentation','mmseg','nuscenes-devkit','pyquaternion','shapely']\n"
        "out={'python':platform.python_version()}\n"
        "for name in names:\n"
        "    \n"
        "    try: out[name]=m.version(name)\n"
        "    except Exception: out[name]='missing'\n"
        "try:\n"
        "    import torch\n"
        "    out['torch_import']=True; out['torch_cuda']=getattr(torch.version,'cuda',None); out['cuda_available']=bool(torch.cuda.is_available())\n"
        "    out['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''\n"
        "    out['compute_capability']='.'.join(map(str, torch.cuda.get_device_capability(0))) if torch.cuda.is_available() else ''\n"
        "except Exception as e:\n"
        "    out['torch_import']=False; out['torch_error']=str(e)\n"
        "print(json.dumps(out))\n"
    )
    cmd = ["conda", "run", "-n", env, "python", "-c", code]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=60)
    except Exception as exc:
        return {"probe_ok": False, "error": str(exc)}
    payload = {"probe_ok": proc.returncode == 0, "returncode": proc.returncode, "stderr": proc.stderr[-4000:]}
    try:
        payload.update(json.loads(proc.stdout.strip().splitlines()[-1]))
    except Exception:
        payload["stdout"] = proc.stdout[-4000:]
    return payload


def run_inference(condition_outputs: dict[str, dict[str, str]], env: str, timeout_sec: int, one_case: bool) -> dict[str, Any]:
    probe = conda_python_probe(env)
    missing = [
        name
        for name in ("mmcv-full", "mmdet", "mmdet3d", "mmsegmentation", "nuscenes-devkit", "pyquaternion")
        if probe.get(name) == "missing"
    ]
    run_summary: dict[str, Any] = {
        "conda_env": env,
        "mv2d_repo": rel(MV2D_ROOT),
        "mv2d_config": rel(MV2D_CONFIG),
        "mv2d_checkpoint": str(MV2D_CKPT),
        "runtime_path": "official_mv2d_environment",
        "environment": probe,
        "dependency_missing": missing,
        "conditions": {},
        "attempted": False,
        "completed_all_conditions": False,
    }
    if missing:
        run_summary["blocker"] = "missing_mv2d_runtime_dependencies"
        return run_summary
    if one_case:
        run_summary["case_subset"] = "first_case_only"
    for condition, paths in condition_outputs.items():
        config = ROOT / paths["config"]
        out_pkl = ROOT / paths["prediction_pkl"]
        log_path = ROOT / paths["log"]
        if out_pkl.exists():
            out_pkl.unlink()
        cmd = [
            "conda",
            "run",
            "-n",
            env,
            "python",
            str(TEST_WRAPPER),
            str(config),
            str(MV2D_CKPT),
            "--out",
            str(out_pkl),
            "--gpu-id",
            "0",
            "--seed",
            str(SEED),
            "--deterministic",
        ]
        env_vars = os.environ.copy()
        env_vars["PYTHONPATH"] = (
            str(MV2D_ROOT)
            if not env_vars.get("PYTHONPATH")
            else str(MV2D_ROOT) + os.pathsep + env_vars["PYTHONPATH"]
        )
        if one_case:
            env_vars["STAGE20A_ONE_CASE"] = "1"
        run_summary["attempted"] = True
        try:
            proc = subprocess.run(
                cmd,
                cwd=MV2D_ROOT,
                text=True,
                capture_output=True,
                timeout=timeout_sec,
                env=env_vars,
            )
            log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
            run_summary["conditions"][condition] = {
                "returncode": proc.returncode,
                "prediction_exists": out_pkl.exists(),
                "log": rel(log_path),
                "prediction_pkl": rel(out_pkl),
                "stderr_tail": proc.stderr[-2000:],
            }
        except subprocess.TimeoutExpired as exc:
            log_path.write_text((exc.stdout or "") + "\n--- STDERR ---\n" + (exc.stderr or ""), encoding="utf-8")
            run_summary["conditions"][condition] = {
                "returncode": "timeout",
                "prediction_exists": out_pkl.exists(),
                "log": rel(log_path),
                "prediction_pkl": rel(out_pkl),
                "stderr_tail": f"timeout_after_{timeout_sec}s",
            }
            break
    run_summary["completed_all_conditions"] = all(
        details.get("returncode") == 0 and details.get("prediction_exists")
        for details in run_summary["conditions"].values()
    ) and set(run_summary["conditions"]) == set(CONDITIONS)
    if not run_summary["completed_all_conditions"]:
        run_summary["blocker"] = "mv2d_inference_not_completed_for_all_conditions"
    return run_summary


def tensor_to_numpy(value: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except Exception:
        pass
    if hasattr(value, "tensor"):
        return tensor_to_numpy(value.tensor)
    if hasattr(value, "numpy"):
        try:
            return value.numpy()
        except Exception:
            pass
    return np.asarray(value)


def extract_predictions(obj: Any) -> list[dict[str, np.ndarray]]:
    rows: list[Any]
    if isinstance(obj, list):
        rows = obj
    elif isinstance(obj, tuple):
        rows = list(obj)
    else:
        rows = [obj]
    parsed: list[dict[str, np.ndarray]] = []
    for item in rows:
        source = item
        if isinstance(source, dict) and "pts_bbox" in source:
            source = source["pts_bbox"]
        if isinstance(source, dict) and "boxes_3d" in source:
            boxes = tensor_to_numpy(source["boxes_3d"])
            scores = tensor_to_numpy(source.get("scores_3d", np.ones(len(boxes))))
            labels = tensor_to_numpy(source.get("labels_3d", np.zeros(len(boxes))))
        elif isinstance(source, dict) and "boxes" in source:
            boxes = tensor_to_numpy(source["boxes"])
            scores = tensor_to_numpy(source.get("scores", np.ones(len(boxes))))
            labels = tensor_to_numpy(source.get("labels", np.zeros(len(boxes))))
        else:
            boxes = np.empty((0, 7), dtype=np.float64)
            scores = np.empty((0,), dtype=np.float64)
            labels = np.empty((0,), dtype=np.int64)
        boxes = np.asarray(boxes, dtype=np.float64)
        if boxes.ndim == 1 and boxes.size:
            boxes = boxes.reshape(1, -1)
        if boxes.ndim != 2 or boxes.shape[1] < 7:
            boxes = np.empty((0, 7), dtype=np.float64)
        parsed.append(
            {
                "boxes": boxes[:, :7],
                "scores": np.asarray(scores, dtype=np.float64).reshape(-1)[: len(boxes)],
                "labels": np.asarray(labels, dtype=np.int64).reshape(-1)[: len(boxes)],
            }
        )
    return parsed


def load_predictions(path: Path) -> list[dict[str, np.ndarray]]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        return extract_predictions(pickle.load(handle))


def topk_pred(pred: dict[str, np.ndarray], topk: int = TOPK) -> dict[str, np.ndarray]:
    scores = pred["scores"]
    order = np.argsort(-scores)[:topk] if scores.size else np.asarray([], dtype=np.int64)
    return {"boxes": pred["boxes"][order], "scores": scores[order], "labels": pred["labels"][order]}


def pred_hash(pred: dict[str, np.ndarray]) -> str:
    top = topk_pred(pred)
    payload = {
        "boxes": np.round(top["boxes"], 4).tolist(),
        "scores": np.round(top["scores"], 4).tolist(),
        "labels": top["labels"].tolist(),
    }
    return stable_hash(payload)


def angle_diff(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.abs(np.arctan2(np.sin(left - right), np.cos(left - right)))


def rectangle_poly(box: np.ndarray) -> list[tuple[float, float]]:
    x, y = float(box[0]), float(box[1])
    dx = max(float(box[3]), 1e-6)
    dy = max(float(box[4]), 1e-6)
    yaw = float(box[6])
    corners = np.array([[dx / 2, dy / 2], [dx / 2, -dy / 2], [-dx / 2, -dy / 2], [-dx / 2, dy / 2]], dtype=float)
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], dtype=float)
    pts = corners @ rot.T + np.array([x, y])
    return [(float(px), float(py)) for px, py in pts]


def polygon_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        area += p[0] * q[1] - q[0] * p[1]
    return abs(area) * 0.5


def inside(point: tuple[float, float], edge_start: tuple[float, float], edge_end: tuple[float, float]) -> bool:
    return (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) - (
        edge_end[1] - edge_start[1]
    ) * (point[0] - edge_start[0]) >= -1e-9


def intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    e1: tuple[float, float],
    e2: tuple[float, float],
) -> tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = e1
    x4, y4 = e2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return float(px), float(py)


def clip_polygon(subject: list[tuple[float, float]], clipper: list[tuple[float, float]]) -> list[tuple[float, float]]:
    output = subject
    for i, edge_start in enumerate(clipper):
        edge_end = clipper[(i + 1) % len(clipper)]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if inside(e, edge_start, edge_end):
                if not inside(s, edge_start, edge_end):
                    output.append(intersection(s, e, edge_start, edge_end))
                output.append(e)
            elif inside(s, edge_start, edge_end):
                output.append(intersection(s, e, edge_start, edge_end))
            s = e
    return output


def rotated_iou_bev(left: np.ndarray, right: np.ndarray) -> float:
    poly_l = rectangle_poly(left)
    poly_r = rectangle_poly(right)
    area_l = polygon_area(poly_l)
    area_r = polygon_area(poly_r)
    inter = polygon_area(clip_polygon(poly_l, poly_r))
    union = area_l + area_r - inter
    return float(inter / union) if union > 1e-12 else 0.0


def diff_pair(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> dict[str, Any]:
    l_top = topk_pred(left)
    r_top = topk_pred(right)
    n = min(len(l_top["boxes"]), len(r_top["boxes"]))
    l_hash = pred_hash(left)
    r_hash = pred_hash(right)
    score_l2 = float(np.linalg.norm(l_top["scores"][:n] - r_top["scores"][:n])) if n else 0.0
    center_l2 = float(np.linalg.norm(l_top["boxes"][:n, :3] - r_top["boxes"][:n, :3], axis=1).mean()) if n else 0.0
    yaw_l1 = float(angle_diff(l_top["boxes"][:n, 6], r_top["boxes"][:n, 6]).mean()) if n else 0.0
    ious = [rotated_iou_bev(l_top["boxes"][i], r_top["boxes"][i]) for i in range(n)]
    iou_shift = float(np.mean([1.0 - iou for iou in ious])) if ious else 0.0
    return {
        "left_box_count": int(len(left["boxes"])),
        "right_box_count": int(len(right["boxes"])),
        "box_count_changed": int(len(left["boxes"]) != len(right["boxes"])),
        "box_hash_changed": int(l_hash != r_hash),
        "left_hash": l_hash,
        "right_hash": r_hash,
        "score_vector_l2": score_l2,
        "box_center_l2": center_l2,
        "box_yaw_l1": yaw_l1,
        "matched_box_iou_shift": iou_shift,
        "topk_prediction_changed": int(l_hash != r_hash or len(left["boxes"]) != len(right["boxes"])),
    }


def compare_predictions(cases: list[dict[str, Any]], condition_outputs: dict[str, dict[str, str]]) -> dict[str, Any]:
    preds = {
        condition: load_predictions(ROOT / condition_outputs[condition]["prediction_pkl"])
        for condition in CONDITIONS
    }
    if not all(len(preds[condition]) >= len(cases) for condition in CONDITIONS):
        write_csv(REPEAT_NOISE_CSV, [])
        write_csv(OUTPUT_DIFF_CSV, [])
        return {
            "predictions_parseable": False,
            "reason": "missing_or_short_prediction_outputs",
            "prediction_lengths": {condition: len(preds[condition]) for condition in CONDITIONS},
        }

    repeat_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        repeat = diff_pair(preds["A_base"][idx], preds["B_base_repeat"][idx])
        repeat_rows.append(
            {
                "candidate_id": case["candidate_id"],
                "sample_token": case["sample_token"],
                "case_group": case["case_group"],
                **repeat,
            }
        )
        changed = diff_pair(preds["A_base"][idx], preds["C_controlled_perturb"][idx])
        diff_rows.append(
            {
                "candidate_id": case["candidate_id"],
                "sample_token": case["sample_token"],
                "case_group": case["case_group"],
                **changed,
            }
        )
    write_csv(REPEAT_NOISE_CSV, repeat_rows)
    write_csv(OUTPUT_DIFF_CSV, diff_rows)
    return summarize_decisions(repeat_rows, diff_rows)


def summarize_decisions(repeat_rows: list[dict[str, Any]], diff_rows: list[dict[str, Any]]) -> dict[str, Any]:
    repeat_topk_rate = float(np.mean([float(row["topk_prediction_changed"]) for row in repeat_rows])) if repeat_rows else 1.0
    repeat_p95 = {
        "score_vector_l2": finite_percentile([float(row["score_vector_l2"]) for row in repeat_rows], 95),
        "box_center_l2": finite_percentile([float(row["box_center_l2"]) for row in repeat_rows], 95),
        "box_yaw_l1": finite_percentile([float(row["box_yaw_l1"]) for row in repeat_rows], 95),
        "matched_box_iou_shift": finite_percentile([float(row["matched_box_iou_shift"]) for row in repeat_rows], 95),
    }
    diff_median = {
        "score_vector_l2": finite_median([float(row["score_vector_l2"]) for row in diff_rows]),
        "box_center_l2": finite_median([float(row["box_center_l2"]) for row in diff_rows]),
        "box_yaw_l1": finite_median([float(row["box_yaw_l1"]) for row in diff_rows]),
        "matched_box_iou_shift": finite_median([float(row["matched_box_iou_shift"]) for row in diff_rows]),
    }
    diff_changed_rate = float(
        np.mean(
            [
                float(row["box_count_changed"] or row["box_hash_changed"] or row["topk_prediction_changed"])
                for row in diff_rows
            ]
        )
    ) if diff_rows else 0.0
    min_effect = {
        "score_vector_l2": 1e-3,
        "box_center_l2": 0.05,
        "box_yaw_l1": 0.01,
        "matched_box_iou_shift": 0.02,
    }
    same_t_stable = (
        repeat_topk_rate <= 0.05
        and repeat_p95["score_vector_l2"] <= 1e-3
        and repeat_p95["box_center_l2"] <= 0.05
        and repeat_p95["box_yaw_l1"] <= 0.01
        and repeat_p95["matched_box_iou_shift"] <= 0.02
    )
    changed = diff_changed_rate >= 0.25 or any(diff_median[key] > min_effect[key] for key in min_effect)
    exceeds_noise = any(diff_median[key] > max(5.0 * repeat_p95[key], min_effect[key]) for key in min_effect)
    return {
        "predictions_parseable": True,
        "repeat_topk_changed_rate": repeat_topk_rate,
        "repeat_p95": repeat_p95,
        "diff_changed_rate": diff_changed_rate,
        "diff_median": diff_median,
        "min_effect": min_effect,
        "same_T_repeated_run_stable": same_t_stable,
        "extrinsic_patch_output_changed": changed,
        "output_shift_exceeds_repeat_noise": exceeds_noise,
    }


def blocked_rows(cases: list[dict[str, Any]], reason: str) -> None:
    repeat = [
        {
            "candidate_id": case["candidate_id"],
            "sample_token": case["sample_token"],
            "case_group": case["case_group"],
            "status": reason,
            "topk_prediction_changed": "",
            "score_vector_l2": "",
            "box_center_l2": "",
            "box_yaw_l1": "",
            "matched_box_iou_shift": "",
        }
        for case in cases
    ]
    diff = [
        {
            "candidate_id": case["candidate_id"],
            "sample_token": case["sample_token"],
            "case_group": case["case_group"],
            "status": reason,
            "box_count_changed": "",
            "box_hash_changed": "",
            "score_vector_l2": "",
            "box_center_l2": "",
            "box_yaw_l1": "",
            "matched_box_iou_shift": "",
            "topk_prediction_changed": "",
        }
        for case in cases
    ]
    write_csv(REPEAT_NOISE_CSV, repeat)
    write_csv(OUTPUT_DIFF_CSV, diff)


def write_audit_md(report: dict[str, Any]) -> None:
    booleans = report["booleans"]
    if report["ready"]:
        judgment = "MV2D output sensitivity is established under a controlled smoke test; full cross-detector transfer remains not established."
    else:
        judgment = "MV2D remains a downstream-2 blocker because official runtime/output sensitivity is not established."
    lines = [
        "# Stage20-A MV2D output-sensitivity smoke",
        "",
        f"- Ready: `{str(report['ready']).lower()}`.",
        f"- Judgment: {judgment}",
        "",
        "## Four booleans",
        "",
        f"- `official_or_near_official_mv2d_runtime_ready={str(booleans['official_or_near_official_mv2d_runtime_ready']).lower()}`",
        f"- `same_T_repeated_run_stable={str(booleans['same_T_repeated_run_stable']).lower()}`",
        f"- `extrinsic_patch_output_changed={str(booleans['extrinsic_patch_output_changed']).lower()}`",
        f"- `output_shift_exceeds_repeat_noise={str(booleans['output_shift_exceeds_repeat_noise']).lower()}`",
        "",
        "## Scope guardrails",
        "",
        "- Stage10 main table was not changed.",
        "- The frozen policy and threshold were not changed.",
        "- Full second-downstream transfer was not attempted.",
        "- Controlled perturbation is used only for output-sensitivity smoke.",
        "",
        "## Outputs",
        "",
    ]
    for key, value in report["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cases = select_cases(args.case_limit, args.seed)
    if args.one_case:
        cases = cases[:1]
    prep = prepare_inputs(cases)
    case_counts = Counter(case["case_group"] for case in cases)
    contract_rows = prep["contract_rows"]
    contract_passed = bool(contract_rows) and all(
        row["lidar2img_equals_K_at_T"]
        and row["extrinsics_equals_T_transpose"]
        and row["intrinsics_is_K4"]
        and row["cam_intrinsic_alias_available"]
        and row["camera_sweep_geometry_available"]
        for row in contract_rows
    )

    runtime = {
        "attempted": False,
        "completed_all_conditions": False,
        "blocker": "prepare_only" if args.prepare_only or not args.run_inference else "",
        "environment": conda_python_probe(args.conda_env),
    }
    comparison: dict[str, Any] = {"predictions_parseable": False, "reason": runtime["blocker"]}
    if args.run_inference and not args.prepare_only:
        runtime = run_inference(prep["condition_outputs"], args.conda_env, args.timeout_sec, args.one_case)
        if runtime.get("completed_all_conditions"):
            comparison = compare_predictions(cases, prep["condition_outputs"])
        else:
            blocker = str(runtime.get("blocker") or "mv2d_runtime_not_ready")
            comparison = {"predictions_parseable": False, "reason": blocker}
            blocked_rows(cases, blocker)
    else:
        blocked_rows(cases, str(runtime["blocker"]))

    runtime_ready = bool(runtime.get("completed_all_conditions") and comparison.get("predictions_parseable"))
    booleans = {
        "official_or_near_official_mv2d_runtime_ready": runtime_ready,
        "same_T_repeated_run_stable": bool(comparison.get("same_T_repeated_run_stable", False)),
        "extrinsic_patch_output_changed": bool(comparison.get("extrinsic_patch_output_changed", False)),
        "output_shift_exceeds_repeat_noise": bool(comparison.get("output_shift_exceeds_repeat_noise", False)),
    }
    ready = all(booleans.values())
    report = {
        "schema_version": "calibguard.stage20a_mv2d_output_sensitivity_smoke.v1",
        "stage": "stage20a_mv2d_output_sensitivity_smoke",
        "ready": ready,
        "case_count": len(cases),
        "case_group_counts": dict(case_counts),
        "conditions": list(CONDITIONS),
        "controlled_perturbation": {
            "left_multiply": True,
            "frame": "camera",
            "yaw_deg": 2.0,
            "translation_m": [0.20, 0.0, 0.20],
            "used_for_policy_execution": False,
        },
        "booleans": booleans,
        "runtime": runtime,
        "comparison": comparison,
        "input_contract_passed": contract_passed,
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_main_table_changed": False,
        "full_transfer_attempted": False,
        "stage20a_accept_merged_into_main_table": False,
        "claim_if_ready": "MV2D output sensitivity is established under a controlled smoke test; full cross-detector transfer remains not established.",
        "claim_if_failed": "MV2D remains a downstream-2 blocker because official runtime/output sensitivity is not established.",
        "outputs": {
            "report": rel(REPORT_JSON),
            "runtime_contract_audit": rel(CONTRACT_CSV),
            "repeat_noise": rel(REPEAT_NOISE_CSV),
            "extrinsic_patch_output_diff": rel(OUTPUT_DIFF_CSV),
            "case_manifest": rel(CASE_MANIFEST_CSV),
            "audit_md": rel(AUDIT_MD),
            "runtime_dir": rel(RUNTIME_DIR),
        },
    }
    write_json(REPORT_JSON, report)
    write_audit_md(report)
    print(json.dumps({"ready": ready, "booleans": booleans, "runtime_blocker": runtime.get("blocker", "")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
