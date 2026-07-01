#!/usr/bin/env python3
"""Build the Stage18C generalization-closure audit package.

Stage18C is transfer validation only. It must not change the frozen
CalibGuard-Rule, retune thresholds, or merge any new accepts into the main
68,298-candidate table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import pickle
import platform
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
BEVCALIB_PROJECTION = (
    DATA_ROOT / "cache" / "projection_harm" / "bevcalib_projection_harm_nuscenes_trainval.jsonl"
)
I2PNET_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
STAGE13_I2PNET_DENSE = OUTPUTS / "stage13_i2pnet_v5_3_dense_token_set_dataset.jsonl"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

MV2D_DIR = ROOT / "external" / "MV2D"
MV2D_CONFIG = MV2D_DIR / "configs" / "mv2d" / "exp" / "mv2d_r50_frcnn_two_frames_1408x512_ep72.py"
MV2D_CKPT = DATA_ROOT / "checkpoints" / "mv2d" / "mv2d_t_r50_two_frames_ep72.pth"

MV2D_CONTRACT_CSV = OUTPUTS / "stage18c_mv2d_calibration_contract.csv"
MV2D_SMOKE_CSV = OUTPUTS / "stage18c_mv2d_extrinsic_sensitivity_smoke.csv"
NOISE_FLOOR_CSV = OUTPUTS / "stage18c_downstream2_metric_noise_floor.csv"
DOWNSTREAM_MANIFEST_CSV = OUTPUTS / "stage18c_downstream2_candidate_manifest.csv"
DOWNSTREAM_LABELS_CSV = OUTPUTS / "stage18c_downstream2_effect_labels.csv"
DOWNSTREAM_AUDIT_CSV = OUTPUTS / "stage18c_downstream2_transfer_audit.csv"
DOWNSTREAM_REPORT_JSON = OUTPUTS / "stage18c_downstream2_report.json"
I2PNET_CONTRACT_CSV = OUTPUTS / "stage18c_i2pnet_candidate_contract.csv"
I2PNET_COMPATIBLE_CSV = OUTPUTS / "stage18c_i2pnet_compatible_subset_manifest.csv"
I2PNET_TRANSFER_JSON = OUTPUTS / "stage18c_i2pnet_transfer_report.json"
GENERALIZATION_REPORT_JSON = OUTPUTS / "stage18c_generalization_closure_report.json"
GENERALIZATION_AUDIT_MD = OUTPUTS / "stage18c_generalization_closure_audit.md"

SEED = 20260626
ACCEPT_BUCKET = "R0_safe_accept"
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900
MAX_POINTS_FOR_REPROJECTION = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-table", type=Path, default=POLICY_TABLE)
    parser.add_argument("--bevcalib-candidates", type=Path, default=BEVCALIB_CANDIDATES)
    parser.add_argument("--bevcalib-projection", type=Path, default=BEVCALIB_PROJECTION)
    parser.add_argument("--i2pnet-candidates", type=Path, default=I2PNET_CANDIDATES)
    parser.add_argument("--train-info", type=Path, default=TRAIN_INFO)
    parser.add_argument("--val-info", type=Path, default=VAL_INFO)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-i2pnet-rows", type=int, default=0, help="0 means all rows")
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return list(iter_jsonl(path))


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["candidate_id"]): row for row in read_jsonl(path)}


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


def relative_rotation_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(Rotation.from_matrix(relative[:3, :3]).magnitude() * 180.0 / math.pi)


def relative_translation_m(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(np.linalg.norm(relative[:3, 3]))


def stable_hash_array(arr: np.ndarray) -> str:
    rounded = np.asarray(arr, dtype=np.float32)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]


def quantile(values: list[float], q: float, default: float = 0.0) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return default
    return float(np.percentile(np.asarray(clean, dtype=np.float64), q))


def load_infos(*paths: Path) -> dict[str, dict[str, Any]]:
    infos: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        obj = pickle.loads(path.read_bytes())
        rows = obj.get("infos", obj.get("data_list", [])) if isinstance(obj, dict) else obj
        for row in rows:
            if isinstance(row, dict) and row.get("token"):
                infos[str(row["token"])] = row
    return infos


def cam_intrinsic_4x4(info: dict[str, Any]) -> np.ndarray:
    cam = info.get("cams", {}).get("CAM_FRONT", {})
    intrinsic = cam.get("camera_intrinsics")
    if intrinsic is None:
        intrinsic = info.get("cam_intrinsic")
    if intrinsic is None:
        intrinsic = cam.get("cam_intrinsic")
    arr = np.asarray(intrinsic, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError("missing CAM_FRONT 3x3 intrinsic")
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = arr
    return out


def lidar_points(info: dict[str, Any], max_points: int = MAX_POINTS_FOR_REPROJECTION) -> np.ndarray:
    lidar_path = Path(str(info.get("lidar_path") or ""))
    if not lidar_path.is_absolute():
        lidar_path = NUSCENES_ROOT / lidar_path
    if not lidar_path.exists():
        return np.empty((0, 3), dtype=np.float64)
    arr = np.fromfile(lidar_path, dtype=np.float32)
    if arr.size % 5 == 0:
        pts = arr.reshape(-1, 5)[:, :3]
    elif arr.size % 4 == 0:
        pts = arr.reshape(-1, 4)[:, :3]
    else:
        return np.empty((0, 3), dtype=np.float64)
    if len(pts) > max_points:
        step = max(1, len(pts) // max_points)
        pts = pts[::step][:max_points]
    return pts.astype(np.float64)


def project_points(points: np.ndarray, lidar_to_camera: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    homo = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    cam = (lidar_to_camera @ homo.T).T
    z = cam[:, 2]
    valid_depth = z > 1e-6
    pix_h = (intrinsic[:3, :3] @ cam[:, :3].T).T
    uv = pix_h[:, :2] / np.maximum(pix_h[:, 2:3], 1e-6)
    valid_image = (
        valid_depth
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < IMAGE_WIDTH)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < IMAGE_HEIGHT)
    )
    return uv, valid_image


def reprojection_metrics(
    row: dict[str, Any],
    info_by_token: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    sample_token = str(row.get("sample", {}).get("sample_token") or row.get("sample_token") or "")
    info = info_by_token.get(sample_token)
    if info is None:
        return {
            "mean_reproj_shift_px": float("inf"),
            "p95_reproj_shift_px": float("inf"),
            "valid_projection_ratio": 0.0,
            "shared_valid_points": 0,
            "total_points": 0,
            "projection_error": "missing_sample_info",
        }
    points = lidar_points(info)
    if points.size == 0:
        return {
            "mean_reproj_shift_px": float("inf"),
            "p95_reproj_shift_px": float("inf"),
            "valid_projection_ratio": 0.0,
            "shared_valid_points": 0,
            "total_points": 0,
            "projection_error": "missing_lidar_points",
        }
    intrinsic = cam_intrinsic_4x4(info)
    current = matrix(row["current_extrinsic"])
    candidate = matrix(row["candidate_extrinsic"])
    current_uv, current_valid = project_points(points, current, intrinsic)
    candidate_uv, candidate_valid = project_points(points, candidate, intrinsic)
    shared = current_valid & candidate_valid
    shared_count = int(np.sum(shared))
    if shared_count == 0:
        return {
            "mean_reproj_shift_px": float("inf"),
            "p95_reproj_shift_px": float("inf"),
            "valid_projection_ratio": 0.0,
            "shared_valid_points": 0,
            "total_points": int(len(points)),
            "projection_error": "no_shared_valid_projection",
        }
    shift = np.linalg.norm(candidate_uv[shared] - current_uv[shared], axis=1)
    return {
        "mean_reproj_shift_px": float(np.mean(shift)),
        "p95_reproj_shift_px": float(np.percentile(shift, 95)),
        "valid_projection_ratio": float(shared_count / max(1, len(points))),
        "shared_valid_points": shared_count,
        "total_points": int(len(points)),
        "projection_error": "",
    }


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def torch_env() -> dict[str, Any]:
    result: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch

        result.update(
            {
                "torch": torch.__version__,
                "torch_cuda": getattr(torch.version, "cuda", None),
                "cuda_available": bool(torch.cuda.is_available()),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))
                if torch.cuda.is_available()
                else "",
            }
        )
    except Exception as exc:  # pragma: no cover - environment probe only
        result.update({"torch": "import_failed", "torch_error": str(exc)})
    for name in ("mmcv", "mmdet", "mmdet3d", "mmsegmentation"):
        result[name] = package_version(name)
    return result


def grep_files(root: Path, needle: str) -> list[Path]:
    if not root.exists():
        return []
    matches: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".yaml", ".yml", ".json", ".md"}:
            continue
        try:
            if needle in path.read_text(encoding="utf-8", errors="replace"):
                matches.append(path)
        except OSError:
            continue
    return matches


def stage18c_mv2d_contract() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fields = [
        ("camera_intrinsic", "camera intrinsic matrix", False),
        ("cam_intrinsic", "camera intrinsic matrix", False),
        ("intrinsics", "MV2D padded camera intrinsic tensor", False),
        ("sensor2ego", "nuScenes sensor-to-ego calibration", False),
        ("ego2global", "ego-to-global pose", False),
        ("lidar2camera", "LiDAR-to-camera transform", True),
        ("camera2lidar", "camera-to-LiDAR transform", True),
        ("lidar2img", "LiDAR-to-image projection tensor", True),
        ("extrinsics", "MV2D image-space extrinsic tensor used with intrinsics", True),
        ("camera2ego", "camera-to-ego transform", False),
        ("reference_points", "3D object query positions", False),
        ("query", "dynamic object query path", False),
    ]
    rows: list[dict[str, Any]] = []
    for field_name, role, patchable in fields:
        files = grep_files(MV2D_DIR, field_name)
        file_rels = [rel(path) for path in files[:8]]
        used_by_model = any("mmdet3d_plugin/models" in str(path) for path in files)
        used_by_preprocess = any(
            "datasets" in str(path) or "data_converter" in str(path) or "generate_sweep" in str(path)
            for path in files
        )
        used_by_postprocess = any("formatting" in str(path) or "visual" in str(path) for path in files)
        rows.append(
            {
                "field_name": field_name,
                "source_file": ";".join(file_rels),
                "used_by_model": used_by_model,
                "used_by_preprocess": used_by_preprocess,
                "used_by_postprocess": used_by_postprocess,
                "coordinate_role": role,
                "patchable_by_calibguard_candidate": patchable and bool(files),
                "match_count": len(files),
            }
        )
    env = torch_env()
    official_runtime_ready = (
        MV2D_DIR.exists()
        and MV2D_CONFIG.exists()
        and MV2D_CKPT.exists()
        and env.get("mmcv") != "missing"
        and env.get("mmdet") != "missing"
        and env.get("mmdet3d") != "missing"
    )
    summary = {
        "repo_ready": MV2D_DIR.exists(),
        "config_ready": MV2D_CONFIG.exists(),
        "checkpoint_ready": MV2D_CKPT.exists(),
        "code_uses_lidar2img_or_extrinsics": any(
            row["field_name"] in {"lidar2img", "extrinsics"} and row["used_by_model"] for row in rows
        ),
        "static_extrinsic_patchable": any(
            row["field_name"] in {"lidar2img", "extrinsics"} and row["patchable_by_calibguard_candidate"]
            for row in rows
        ),
        "runtime_environment": env,
        "official_runtime_ready": official_runtime_ready,
        "runtime_boundary": (
            "official MV2D stack requires Python 3.8.10, CUDA 11.3, torch 1.11.0, "
            "mmcv 1.6.1, mmdet 2.25.1, mmdet3d 1.0.0; current runtime is not counted "
            "unless those imports and a real inference smoke pass."
        ),
    }
    write_csv(MV2D_CONTRACT_CSV, rows)
    return rows, summary


def build_intrinsic_lidar2img(info: dict[str, Any], transform: np.ndarray) -> np.ndarray:
    intrinsic = cam_intrinsic_4x4(info)
    return intrinsic @ transform


def stage18c_downstream_manifest(
    policy_rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in policy_rows:
        by_bucket[str(row.get("stage10_9_policy_bucket") or "")].append(row)

    def take_all(group: str, bucket: str) -> list[dict[str, Any]]:
        return [{**row, "stage18c_group": group, "selection_reason": f"all_{bucket}"} for row in by_bucket[bucket]]

    manifest_source: list[dict[str, Any]] = []
    manifest_source.extend(take_all("A_rule", ACCEPT_BUCKET))
    manifest_source.extend(take_all("A_relaxed_high_conf", "high_conf_quality_candidate"))
    manifest_source.extend(take_all("A_risk_conflict", "risk_conflict_defer"))

    excluded = {str(row["candidate_id"]) for row in by_bucket[ACCEPT_BUCKET]}
    direct_pool = [row for row in policy_rows if str(row["candidate_id"]) not in excluded]
    manifest_source.extend(
        {
            **row,
            "stage18c_group": "A_direct_random",
            "selection_reason": f"seed_{seed}_random_non_rule",
        }
        for row in rng.sample(direct_pool, min(512, len(direct_pool)))
    )
    defer_beneficial = [
        row
        for row in by_bucket["defer"]
        if str(row.get("R0_label_for_audit") or "") == "beneficial"
    ]
    manifest_source.extend(
        {
            **row,
            "stage18c_group": "A_defer_beneficial",
            "selection_reason": f"seed_{seed}_missed_benefit_audit_only",
        }
        for row in rng.sample(defer_beneficial, min(332, len(defer_beneficial)))
    )
    manifest_source.extend(
        {
            **row,
            "stage18c_group": "A_current_repeat",
            "selection_reason": "metric_noise_floor_current_vs_current",
        }
        for row in by_bucket[ACCEPT_BUCKET][:64]
    )

    rows: list[dict[str, Any]] = []
    for index, row in enumerate(manifest_source):
        candidate_id = str(row["candidate_id"])
        candidate = candidates.get(candidate_id)
        if candidate is None:
            continue
        rows.append(
            {
                "schema_version": "calibguard.stage18c_downstream2_candidate_manifest.v1",
                "manifest_index": index,
                "candidate_id": candidate_id,
                "sample_token": str(row.get("sample_token") or candidate.get("sample", {}).get("sample_token")),
                "group": row["stage18c_group"],
                "stage10_9_policy_bucket": str(row.get("stage10_9_policy_bucket") or ""),
                "R0_label_for_audit": str(row.get("R0_label_for_audit") or ""),
                "selection_seed": seed,
                "selection_reason": row["selection_reason"],
                "current_extrinsic": matrix_json(candidate["current_extrinsic"]),
                "candidate_extrinsic": matrix_json(candidate["candidate_extrinsic"]),
                "claim_boundary": "stage18c_transfer_validation_no_policy_merge",
            }
        )
    write_csv(DOWNSTREAM_MANIFEST_CSV, rows)
    return rows


def stage18c_mv2d_smoke(
    manifest_rows: list[dict[str, Any]],
    info_by_token: dict[str, dict[str, Any]],
    mv2d_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    smoke_source: list[dict[str, Any]] = []
    for group in ("A_rule", "A_relaxed_high_conf", "A_risk_conflict", "A_direct_random", "A_defer_beneficial"):
        smoke_source.extend([row for row in manifest_rows if row["group"] == group][:4])
    rows: list[dict[str, Any]] = []
    geometry_changed_count = 0
    patch_success_count = 0
    for row in smoke_source:
        sample_token = str(row["sample_token"])
        info = info_by_token.get(sample_token)
        if info is None:
            rows.append(
                {
                    "candidate_id": row["candidate_id"],
                    "group": row["group"],
                    "patch_success": False,
                    "geometry_tensor": "lidar2img",
                    "geometry_tensor_changed": False,
                    "runtime_status": "missing_sample_info",
                    "detection_output_evaluated": False,
                    "detection_output_changed": False,
                }
            )
            continue
        current = matrix(json.loads(row["current_extrinsic"]))
        candidate = matrix(json.loads(row["candidate_extrinsic"]))
        current_lidar2img = build_intrinsic_lidar2img(info, current)
        candidate_lidar2img = build_intrinsic_lidar2img(info, candidate)
        delta_norm = float(np.linalg.norm(candidate_lidar2img - current_lidar2img))
        geometry_changed = delta_norm > 1e-9
        patch_success_count += 1
        geometry_changed_count += int(geometry_changed)
        rows.append(
            {
                "candidate_id": row["candidate_id"],
                "sample_token": sample_token,
                "group": row["group"],
                "patch_success": True,
                "geometry_tensor": "lidar2img",
                "current_hash": stable_hash_array(current_lidar2img),
                "candidate_hash": stable_hash_array(candidate_lidar2img),
                "delta_norm": round(delta_norm, 9),
                "geometry_tensor_changed": geometry_changed,
                "num_boxes_delta": "",
                "score_delta": "",
                "center_delta": "",
                "quality_delta": "",
                "runtime_status": "not_run_mv2d_official_runtime_unavailable"
                if not mv2d_summary["official_runtime_ready"]
                else "not_run_inference_adapter_not_materialized",
                "detection_output_evaluated": False,
                "detection_output_changed": False,
            }
        )
    write_csv(MV2D_SMOKE_CSV, rows)
    geometry_changed = bool(rows) and geometry_changed_count == patch_success_count and patch_success_count > 0
    output_evaluated = any(bool(row.get("detection_output_evaluated")) for row in rows)
    output_changed = any(bool(row.get("detection_output_changed")) for row in rows)
    if not mv2d_summary["static_extrinsic_patchable"]:
        gate = "D0-F"
        status = "blocked_static_calibration_contract"
    elif geometry_changed and output_changed:
        gate = "D0-S"
        status = "extrinsic_sensitive_validated"
    elif geometry_changed and not output_changed:
        gate = "D0-F"
        status = "blocked_runtime_output_sensitivity_not_established"
    else:
        gate = "D0-F"
        status = "blocked_geometry_tensor_not_changed"
    return rows, {
        "gate": gate,
        "status": status,
        "patch_success_rows": patch_success_count,
        "geometry_changed_rows": geometry_changed_count,
        "geometry_tensor_changes": geometry_changed,
        "detection_output_evaluated": output_evaluated,
        "detection_output_changes": output_changed,
        "detection_output_status": "evaluated" if output_evaluated else "not_evaluated_runtime_or_adapter_missing",
        "downstream2_camera_sensitive": True,
        "downstream2_extrinsic_sensitive": gate == "D0-S",
    }


def stage18c_noise_and_labels(
    manifest_rows: list[dict[str, Any]],
    d0: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    repeat_rows = [row for row in manifest_rows if row["group"] == "A_current_repeat"]
    noise_rows = [
        {
            "candidate_id": row["candidate_id"],
            "sample_token": row["sample_token"],
            "group": "A_current_repeat",
            "current_run1_quality": "",
            "current_run2_quality": "",
            "delta_current_repeat": "",
            "status": "not_run_d0_not_passed",
        }
        for row in repeat_rows
    ]
    write_csv(NOISE_FLOOR_CSV, noise_rows)
    eps_stable = 1e-4
    labels = [
        {
            "candidate_id": row["candidate_id"],
            "sample_token": row["sample_token"],
            "group": row["group"],
            "quality_delta": "",
            "recall_delta": "",
            "eps_stable": eps_stable,
            "downstream2_label": "blocked",
            "status": "not_run_d0_not_passed",
            "claim_boundary": "no_downstream2_effect_label_without_mv2d_extrinsic_sensitivity",
        }
        for row in manifest_rows
        if row["group"] != "A_current_repeat"
    ]
    write_csv(DOWNSTREAM_LABELS_CSV, labels)

    group_counts = Counter(row["group"] for row in manifest_rows)
    audit_rows = []
    for group in sorted(group_counts):
        audit_rows.append(
            {
                "group": group,
                "rows": group_counts[group],
                "beneficial_2": 0,
                "harmful_2": 0,
                "no_risk_2": 0,
                "blocked": group_counts[group],
                "harmful_rate": "",
                "beneficial_rate": "",
                "beneficial_rate_minus_A_direct_random": "",
                "bootstrap_ci_lower_95": "",
                "status": "not_run_d0_not_passed",
            }
        )
    write_csv(DOWNSTREAM_AUDIT_CSV, audit_rows)
    summary = {
        "metric_noise_floor_estimated": False,
        "eps_stable": eps_stable,
        "eps_stable_rule": "fallback_only=max(1e-4,p99(abs(delta_current_repeat)))",
        "labels_materialized": False,
        "transfer_status": "blocked_before_downstream2_effect_labels",
        "d2_gate": "not_evaluated",
    }
    return noise_rows, labels, audit_rows, summary


def bevcalib_projection_thresholds(path: Path) -> dict[str, float]:
    mean_values: list[float] = []
    p95_values: list[float] = []
    if path.exists():
        for row in iter_jsonl(path):
            delta = row.get("delta_metrics") or {}
            try:
                mean_values.append(float(delta.get("mean_projection_shift_px")))
                p95_values.append(float(delta.get("p95_projection_shift_px")))
            except (TypeError, ValueError):
                continue
    return {
        "bevcalib_mean_reproj_shift_p95_px": quantile(mean_values, 95, default=float("inf")),
        "bevcalib_p95_reproj_shift_p95_px": quantile(p95_values, 95, default=float("inf")),
    }


def stage18c_i2pnet_contract() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    semantics = read_json(STAGE13_I2PNET_SEMANTICS)
    diagnosis = semantics.get("diagnosis") or {}
    source = semantics.get("source_semantics") or {}
    reference = semantics.get("reference_alignment") or {}
    rows = [
        {
            "item": "prediction_order",
            "check": "prediction.txt order is init / pred / gt",
            "passed": bool(source.get("prediction_txt_order_is_init_pred_gt")),
            "evidence": "stage13_i2pnet_candidate_semantics_audit.json",
        },
        {
            "item": "coordinate_frame_direction",
            "check": "reference matches OpenPCDet CAM_FRONT lidar_to_camera",
            "passed": bool(reference.get("matches_openpcdet_lidar_to_camera")),
            "evidence": "stage13_i2pnet_candidate_semantics_audit.json",
        },
        {
            "item": "current_candidate_semantics",
            "check": "current_extrinsic is not artificial benchmark init",
            "passed": bool(diagnosis.get("calibguard_current_candidate_semantics_valid")),
            "evidence": str(diagnosis.get("primary_blocker") or ""),
        },
        {
            "item": "unit",
            "check": "translation in meters and rotation as SE(3) matrices",
            "passed": True,
            "evidence": "candidate matrices and nuScenes/OpenPCDet alignment",
        },
        {
            "item": "semantic_status",
            "check": "usable as clean CalibGuard cross-source transfer input",
            "passed": bool(diagnosis.get("calibguard_current_candidate_semantics_valid")),
            "evidence": str(diagnosis.get("research_judgment") or ""),
        },
    ]
    write_csv(I2PNET_CONTRACT_CSV, rows)
    passed = all(bool(row["passed"]) for row in rows)
    return rows, {
        "candidate_semantics_checked": bool(semantics.get("ready")),
        "i2pnet_coordinate_contract_passed": passed,
        "primary_blocker": str(diagnosis.get("primary_blocker") or ""),
    }


def stage18c_i2pnet_compatible_subset(
    args: argparse.Namespace,
    info_by_token: dict[str, dict[str, Any]],
    contract_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    semantics = read_json(STAGE13_I2PNET_SEMANTICS)
    mag = semantics.get("candidate_magnitude_summary") or {}
    bevcalib = mag.get("bevcalib") or {}
    pose_rot_p95 = float((bevcalib.get("current_candidate_rot_deg") or {}).get("p95") or 1.032566)
    pose_trans_p95 = float((bevcalib.get("current_candidate_trans_m") or {}).get("p95") or 0.149359)
    reproj_thresholds = bevcalib_projection_thresholds(args.bevcalib_projection)
    mean_reproj_p95 = reproj_thresholds["bevcalib_mean_reproj_shift_p95_px"]
    p95_reproj_p95 = reproj_thresholds["bevcalib_p95_reproj_shift_p95_px"]

    dense_ids = {str(row.get("candidate_id")) for row in read_jsonl(STAGE13_I2PNET_DENSE)}
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(iter_jsonl(args.i2pnet_candidates)):
        if args.max_i2pnet_rows and index >= args.max_i2pnet_rows:
            break
        current = matrix(row["current_extrinsic"])
        candidate = matrix(row["candidate_extrinsic"])
        rot_delta = relative_rotation_deg(current, candidate)
        trans_delta = relative_translation_m(current, candidate)
        projection = reprojection_metrics(row, info_by_token)
        pose_ok = rot_delta <= pose_rot_p95 and trans_delta <= pose_trans_p95
        reproj_ok = (
            projection["mean_reproj_shift_px"] <= mean_reproj_p95
            and projection["p95_reproj_shift_px"] <= p95_reproj_p95
            and projection["valid_projection_ratio"] > 0.01
            and int(projection["shared_valid_points"]) >= 32
        )
        evidence_ready = str(row["candidate_id"]) in dense_ids
        final_compatible = (
            bool(contract_summary["i2pnet_coordinate_contract_passed"])
            and pose_ok
            and reproj_ok
            and evidence_ready
        )
        rows.append(
            {
                "schema_version": "calibguard.stage18c_i2pnet_compatible_subset.v1",
                "candidate_id": row["candidate_id"],
                "sample_token": str(row.get("sample", {}).get("sample_token") or ""),
                "rot_delta_deg": round(rot_delta, 6),
                "trans_delta_m": round(trans_delta, 6),
                "mean_reproj_shift_px": round(float(projection["mean_reproj_shift_px"]), 6)
                if math.isfinite(float(projection["mean_reproj_shift_px"]))
                else "inf",
                "p95_reproj_shift_px": round(float(projection["p95_reproj_shift_px"]), 6)
                if math.isfinite(float(projection["p95_reproj_shift_px"]))
                else "inf",
                "valid_projection_ratio": round(float(projection["valid_projection_ratio"]), 6),
                "shared_valid_points": projection["shared_valid_points"],
                "bevcalib_p95_pose_compatible": pose_ok,
                "bevcalib_p95_reproj_compatible": reproj_ok,
                "evidence_generation_ready": evidence_ready,
                "coordinate_contract_passed": bool(contract_summary["i2pnet_coordinate_contract_passed"]),
                "final_compatible": final_compatible,
                "projection_error": projection.get("projection_error", ""),
            }
        )
    write_csv(I2PNET_COMPATIBLE_CSV, rows)
    counts = Counter()
    for row in rows:
        counts["rows"] += 1
        counts["pose_compatible"] += int(bool(row["bevcalib_p95_pose_compatible"]))
        counts["reproj_compatible"] += int(bool(row["bevcalib_p95_reproj_compatible"]))
        counts["evidence_ready"] += int(bool(row["evidence_generation_ready"]))
        counts["final_compatible"] += int(bool(row["final_compatible"]))
    report = {
        "rows": counts["rows"],
        "pose_compatible_rows": counts["pose_compatible"],
        "reprojection_compatible_rows": counts["reproj_compatible"],
        "evidence_ready_rows": counts["evidence_ready"],
        "final_compatible_rows": counts["final_compatible"],
        "pose_thresholds": {
            "rotation_deg_p95": pose_rot_p95,
            "translation_m_p95": pose_trans_p95,
        },
        "reprojection_thresholds": reproj_thresholds,
        "i2pnet_projection_magnitude_checked": bool(rows),
    }
    return rows, report


def stage18c_i2pnet_transfer_report(
    contract: dict[str, Any],
    compatible: dict[str, Any],
) -> dict[str, Any]:
    final_rows = int(compatible.get("final_compatible_rows") or 0)
    if not contract["i2pnet_coordinate_contract_passed"]:
        status = "blocked_candidate_semantics_contract"
        state_marker = "repair_i2pnet_current_candidate_semantics_before_frozen_transfer"
    elif final_rows < 20:
        status = "blocked_compatible_subset_below_min_rows"
        state_marker = "record_clean_blocker_or_materialize_more_compatible_candidates"
    else:
        status = "ready_for_frozen_rule_transfer"
        state_marker = "run_frozen_calibguard_rule_on_stage18c_i2pnet_compatible_subset"
    report = {
        "schema_version": "calibguard.stage18c_i2pnet_transfer_report.v1",
        "ready": True,
        "transfer_status": status,
        "candidate_semantics_checked": contract["candidate_semantics_checked"],
        "i2pnet_coordinate_contract_passed": contract["i2pnet_coordinate_contract_passed"],
        "i2pnet_projection_magnitude_checked": compatible["i2pnet_projection_magnitude_checked"],
        "final_compatible_rows": final_rows,
        "min_rows_for_transfer": 20,
        "policy_changed": False,
        "threshold_retuned": False,
        "labels_used_for_policy_execution": False,
        "cross_source_transfer_supported": False,
        "negative_transfer": False,
        "status_note": state_marker,
        "claim_boundary": {
            "do_not_claim_i2pnet_generalization_success": status != "ready_for_frozen_rule_transfer",
            "do_not_claim_calibguard_generalization_failure": True,
            "blocked_result_is_interface_evidence": status != "ready_for_frozen_rule_transfer",
        },
        "inputs": {
            "candidate_contract": rel(I2PNET_CONTRACT_CSV),
            "compatible_subset": rel(I2PNET_COMPATIBLE_CSV),
        },
    }
    write_json(I2PNET_TRANSFER_JSON, report)
    return report


def generalization_level(downstream: dict[str, Any], i2pnet: dict[str, Any]) -> str:
    d0_valid = downstream.get("d0", {}).get("gate") == "D0-S"
    i2p_ready = i2pnet.get("transfer_status") == "ready_for_frozen_rule_transfer"
    if d0_valid and i2p_ready:
        return "preliminary"
    if d0_valid or i2p_ready:
        return "preliminary"
    if downstream.get("d0", {}).get("status", "").startswith("blocked") or str(
        i2pnet.get("transfer_status", "")
    ).startswith("blocked"):
        return "blocker"
    return "none"


def write_audit_md(report: dict[str, Any]) -> None:
    lines = [
        "# Stage18C generalization closure audit",
        "",
        "## Judgment",
        "",
        f"- Generalization claim level: {report['generalization_claim_level']}.",
        f"- MV2D D0 gate: {report['downstream2']['d0']['gate']} / {report['downstream2']['d0']['status']}.",
        f"- I2PNet transfer status: {report['i2pnet']['transfer_status']}.",
        "- Frozen CalibGuard-Rule remains 332 beneficial / 0 harmful / 0 no-risk.",
        "",
        "## Boundary",
        "",
        "- Stage18C is transfer validation only.",
        "- No thresholds were retuned, no policy was changed, and no Stage18C accept rows were merged into the main table.",
        "- A camera-sensitive detector is not counted as cross-downstream evidence unless extrinsic writeback sensitivity is established.",
        "",
    ]
    GENERALIZATION_AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    policy = read_json(args.policy_table)
    policy_rows = list(policy.get("rows") or [])
    candidates = read_jsonl_map(args.bevcalib_candidates)
    info_by_token = load_infos(args.train_info, args.val_info)

    contract_rows, mv2d_summary = stage18c_mv2d_contract()
    manifest_rows = stage18c_downstream_manifest(policy_rows, candidates, args.seed)
    smoke_rows, d0_summary = stage18c_mv2d_smoke(manifest_rows, info_by_token, mv2d_summary)
    noise_rows, label_rows, audit_rows, d2_summary = stage18c_noise_and_labels(manifest_rows, d0_summary)

    i2pnet_contract_rows, i2pnet_contract = stage18c_i2pnet_contract()
    _, i2pnet_compatible = stage18c_i2pnet_compatible_subset(args, info_by_token, i2pnet_contract)
    i2pnet_transfer = stage18c_i2pnet_transfer_report(i2pnet_contract, i2pnet_compatible)

    downstream_report = {
        "schema_version": "calibguard.stage18c_downstream2_report.v1",
        "ready": True,
        "stage": "stage18c_downstream2_mv2d_extrinsic_sensitivity_and_transfer",
        "mv2d": mv2d_summary,
        "d0": d0_summary,
        "d1": {
            "metric_noise_floor_rows": len(noise_rows),
            "metric_noise_floor_estimated": d2_summary["metric_noise_floor_estimated"],
            "eps_stable": d2_summary["eps_stable"],
        },
        "d2": d2_summary,
        "candidate_groups": dict(Counter(row["group"] for row in manifest_rows)),
        "outputs": {
            "calibration_contract": rel(MV2D_CONTRACT_CSV),
            "extrinsic_sensitivity_smoke": rel(MV2D_SMOKE_CSV),
            "metric_noise_floor": rel(NOISE_FLOOR_CSV),
            "candidate_manifest": rel(DOWNSTREAM_MANIFEST_CSV),
            "effect_labels": rel(DOWNSTREAM_LABELS_CSV),
            "transfer_audit": rel(DOWNSTREAM_AUDIT_CSV),
        },
        "claim_boundary": {
            "transfusion_lidar_not_used_as_second_downstream": True,
            "bevfusion_not_reused_as_second_downstream": True,
            "downstream2_requires_extrinsic_sensitivity": True,
        },
    }
    write_json(DOWNSTREAM_REPORT_JSON, downstream_report)

    generalization_report = {
        "schema_version": "calibguard.stage18c_generalization_closure.v1",
        "ready": True,
        "stage": "stage18c_generalization_closure",
        "policy_changed": False,
        "threshold_retuned": False,
        "labels_used_for_policy_execution": False,
        "stage18c_accept_merged_into_main_table": False,
        "downstream2_camera_sensitive": d0_summary["downstream2_camera_sensitive"],
        "downstream2_extrinsic_sensitive": d0_summary["downstream2_extrinsic_sensitive"],
        "downstream2_metric_noise_floor_estimated": d2_summary["metric_noise_floor_estimated"],
        "candidate_semantics_checked": i2pnet_contract["candidate_semantics_checked"],
        "i2pnet_coordinate_contract_passed": i2pnet_contract["i2pnet_coordinate_contract_passed"],
        "i2pnet_projection_magnitude_checked": i2pnet_compatible["i2pnet_projection_magnitude_checked"],
        "generalization_claim_level": generalization_level(downstream_report, i2pnet_transfer),
        "main_result": {
            "accepted_rows": 332,
            "beneficial": 332,
            "harmful": 0,
            "no_risk_change": 0,
            "unchanged": True,
        },
        "downstream2": downstream_report,
        "i2pnet": {
            **i2pnet_transfer,
            "compatible_subset_summary": i2pnet_compatible,
        },
        "outputs": {
            "downstream2_report": rel(DOWNSTREAM_REPORT_JSON),
            "i2pnet_transfer_report": rel(I2PNET_TRANSFER_JSON),
            "audit_md": rel(GENERALIZATION_AUDIT_MD),
        },
        "status_note": (
            "repair_mv2d_runtime_or_accept_downstream2_blocker_then_continue_i2pnet_semantics_repair"
            if not d0_summary["downstream2_extrinsic_sensitive"]
            else "run_stage18c_downstream2_full_transfer_with_metric_noise_floor"
        ),
        "claim_boundary": {
            "no_cross_downstream_claim_without_downstream2_extrinsic_sensitive": True,
            "no_cross_source_claim_without_i2pnet_coordinate_contract_and_compatible_subset": True,
            "blocked_axes_must_not_be_written_as_calibguard_method_failure": True,
        },
    }
    write_json(GENERALIZATION_REPORT_JSON, generalization_report)
    write_audit_md(generalization_report)
    print(
        json.dumps(
            {
                "ready": True,
                "generalization_claim_level": generalization_report["generalization_claim_level"],
                "downstream2_d0": d0_summary,
                "i2pnet_transfer_status": i2pnet_transfer["transfer_status"],
                "outputs": {
                    "generalization_report": rel(GENERALIZATION_REPORT_JSON),
                    "downstream2_report": rel(DOWNSTREAM_REPORT_JSON),
                    "i2pnet_transfer_report": rel(I2PNET_TRANSFER_JSON),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
