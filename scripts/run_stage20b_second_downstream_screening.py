#!/usr/bin/env python3
"""Run Stage20-B second-downstream replacement screening.

This script is intentionally bounded. It screens replacement downstreams for
runtime/assets and a tiny output-sensitivity contract, but it never changes the
frozen Stage10 policy, thresholds, or main result table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"

STAGE20A_CASES = OUTPUTS / "stage20a_mv2d_case_manifest.csv"
STAGE20A_REPORT = OUTPUTS / "stage20a_mv2d_output_sensitivity_smoke_report.json"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

BEVFUSION_ROOT = ROOT / "external" / "BEVFusion"
BEVFUSION_CONFIG = (
    BEVFUSION_ROOT
    / "configs"
    / "nuscenes"
    / "det"
    / "transfusion"
    / "secfpn"
    / "camera+lidar"
    / "swint_v0p075"
    / "convfuser.yaml"
)
BEVFUSION_CKPT = DATA_ROOT / "checkpoints" / "bevfusion" / "bevfusion-det.pth"
BEVFUSION_LOADING = BEVFUSION_ROOT / "mmdet3d" / "datasets" / "pipelines" / "loading.py"
BEVFUSION_BEVDEPTH_CONFIG = (
    BEVFUSION_ROOT
    / "configs"
    / "nuscenes"
    / "det"
    / "centerhead"
    / "lssfpn"
    / "camera"
    / "256x704"
    / "resnet"
    / "bevdepth.yaml"
)

BEVDEPTH_ROOT = ROOT / "external" / "BEVDepth"
BEVDET_ROOT = ROOT / "external" / "BEVDet"
BEVFORMER_ROOT = ROOT / "external" / "BEVFormer"
POINTPAINTING_ROOT = ROOT / "external" / "PointPainting"

POINTPAINTING_CKPT_DIR = DATA_ROOT / "checkpoints" / "pointpainting"
BEVDEPTH_CKPT_DIR = DATA_ROOT / "checkpoints" / "bevdepth"
BEVDET_CKPT_DIR = DATA_ROOT / "checkpoints" / "bevdet"
BEVFORMER_CKPT_DIR = DATA_ROOT / "checkpoints" / "bevformer"

REPORT_JSON = OUTPUTS / "stage20b_second_downstream_screening_report.json"
CANDIDATE_TABLE_CSV = OUTPUTS / "stage20b_second_downstream_candidate_table.csv"
DOWNSTREAM_LADDER_CSV = OUTPUTS / "stage20b_downstream_ladder.csv"
RUNTIME_CONTRACT_CSV = OUTPUTS / "stage20b_second_downstream_runtime_contract.csv"
REPEAT_NOISE_CSV = OUTPUTS / "stage20b_second_downstream_repeat_noise.csv"
OUTPUT_DIFF_CSV = OUTPUTS / "stage20b_second_downstream_output_diff.csv"
AUDIT_MD = OUTPUTS / "stage20b_second_downstream_audit.md"

REQUIRED_CANDIDATE_COLUMNS = [
    "candidate_name",
    "candidate_family",
    "candidate_level",
    "camera_sensitive_contract",
    "lidar_camera_extrinsic_tied",
    "patchable_metadata",
    "patch_reaches_forward",
    "prediction_boxes_materialized",
    "same_T_repeat_stable",
    "T_perturb_output_changed",
    "output_shift_exceeds_repeat_noise",
    "failure_stage",
    "failure_reason",
    "claim_allowed",
    "downstream_ladder_level",
    "ladder_claim_allowed",
    "d2_ready",
    "d3_ready",
    "d4_ready",
    "d5_ready",
]

LADDER_COLUMNS = [
    "downstream_name",
    "source_stage",
    "legacy_level",
    "downstream_ladder_level",
    "ladder_claim_allowed",
    "camera_sensitive_contract",
    "lidar_camera_extrinsic_tied",
    "patchable_metadata",
    "patch_reaches_forward",
    "prediction_boxes_materialized",
    "same_T_repeat_stable",
    "T_perturb_output_changed",
    "output_shift_exceeds_repeat_noise",
    "d2_ready",
    "d3_ready",
    "d4_ready",
    "d5_ready",
    "failure_stage",
    "failure_reason",
]

LADDER_DEFINITIONS = {
    "D0": "asset/runtime blocker",
    "D1": "geometry/feature contract compatible but no detection boxes",
    "D2": "boxes materialized, same-T stable, and perturbation output shift exceeds repeat noise",
    "D3": "metric noise floor and downstream effect labels are materializable",
    "D4": "frozen policy is observed-clean on pilot labels",
    "D5": "full pool labels plus frozen audit support strong cross-detector evidence",
}

CONDITIONS = ["A_base", "B_base_repeat", "C_controlled_perturb"]
CAMERA_WIDTH = 1600
CAMERA_HEIGHT = 900


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-table-only", action="store_true")
    parser.add_argument("--one-case", action="store_true")
    parser.add_argument("--case-limit", type=int, default=5)
    parser.add_argument("--stop-on-b2", action="store_true", default=True)
    parser.add_argument("--no-stop-on-b2", dest="stop_on_b2", action="store_false")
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


def file_state(path: Path) -> dict[str, Any]:
    return {
        "path": rel(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else 0,
        "sha256": sha256(path) if path.exists() and path.is_file() else "",
    }


def repo_state(path: Path) -> dict[str, Any]:
    return {
        "path": rel(path),
        "exists": path.exists(),
        "python_files": len(list(path.rglob("*.py"))) if path.exists() else 0,
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def text_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def parse_matrix_text(value: str) -> np.ndarray:
    return matrix(json.loads(value))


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


def load_cases(case_limit: int) -> list[dict[str, str]]:
    rows = read_csv(STAGE20A_CASES)
    if case_limit <= 0:
        return []
    selected: list[dict[str, str]] = []
    seen_groups: set[str] = set()
    for row in rows:
        group = row.get("case_group", "")
        if group not in seen_groups:
            selected.append(row)
            seen_groups.add(group)
            if len(selected) >= case_limit:
                return selected
    for row in rows:
        if row not in selected:
            selected.append(row)
            if len(selected) >= case_limit:
                break
    return selected


def checkpoint_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob("*") if item.suffix.lower() in {".pth", ".pt", ".ckpt"})


def has_import(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def loading_supports_pointpainting() -> bool:
    if not BEVFUSION_LOADING.exists():
        return False
    text = BEVFUSION_LOADING.read_text(encoding="utf-8", errors="ignore")
    return "pointpainting" in text and "load_augmented_point_cloud" in text


def stage20a_blocked() -> bool:
    report = read_json(STAGE20A_REPORT)
    return bool(report) and not bool(report.get("ready"))


def make_mv2d_ladder_row() -> dict[str, Any]:
    report = read_json(STAGE20A_REPORT)
    booleans = report.get("booleans", {}) if isinstance(report.get("booleans"), dict) else {}
    input_contract = bool(report.get("input_contract_passed"))
    runtime = report.get("runtime", {}) if isinstance(report.get("runtime"), dict) else {}
    blocker = str(runtime.get("blocker") or report.get("claim_if_failed") or "mv2d_runtime_output_blocker")
    return {
        "downstream_name": "MV2D",
        "source_stage": "stage20a_mv2d_output_sensitivity_smoke",
        "legacy_level": "D0-F",
        "downstream_ladder_level": (
            "D1_geometry_compatible_runtime_output_blocker" if input_contract else "D0_runtime_blocker"
        ),
        "ladder_claim_allowed": "geometry_contract_only" if input_contract else "no_claim",
        "camera_sensitive_contract": "true",
        "lidar_camera_extrinsic_tied": "true",
        "patchable_metadata": bool_text(input_contract),
        "patch_reaches_forward": bool_text(input_contract),
        "prediction_boxes_materialized": "false",
        "same_T_repeat_stable": bool_text(bool(booleans.get("same_T_repeated_run_stable"))),
        "T_perturb_output_changed": bool_text(bool(booleans.get("extrinsic_patch_output_changed"))),
        "output_shift_exceeds_repeat_noise": bool_text(bool(booleans.get("output_shift_exceeds_repeat_noise"))),
        "d2_ready": "false",
        "d3_ready": "false",
        "d4_ready": "false",
        "d5_ready": "false",
        "failure_stage": "runtime_output_materialization",
        "failure_reason": blocker,
    }


def make_candidate_templates() -> list[dict[str, Any]]:
    return [
        {
            "candidate_name": "PointPainting-style",
            "candidate_family": "pointpainting_lidar_image_projection",
            "camera_sensitive_contract": True,
            "lidar_camera_extrinsic_tied": True,
            "assets": {
                "native_repo": repo_state(POINTPAINTING_ROOT),
                "local_loader_support": file_state(BEVFUSION_LOADING),
                "local_loader_supports_pointpainting": loading_supports_pointpainting(),
                "checkpoint_count": checkpoint_count(POINTPAINTING_CKPT_DIR),
                "semantic_cache": file_state(OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache_report.json"),
            },
            "runtime_entrypoint": "pointpainting_feature_contract_only",
        },
        {
            "candidate_name": "BEVDepth/BEVDet-camera-BEV",
            "candidate_family": "camera_bev",
            "camera_sensitive_contract": True,
            "lidar_camera_extrinsic_tied": False,
            "assets": {
                "bevdepth_repo": repo_state(BEVDEPTH_ROOT),
                "bevdet_repo": repo_state(BEVDET_ROOT),
                "local_bevdepth_config_proxy": file_state(BEVFUSION_BEVDEPTH_CONFIG),
                "bevdepth_checkpoint_count": checkpoint_count(BEVDEPTH_CKPT_DIR),
                "bevdet_checkpoint_count": checkpoint_count(BEVDET_CKPT_DIR),
            },
            "runtime_entrypoint": "official_camera_bev_inference_required",
        },
        {
            "candidate_name": "BEVFormer",
            "candidate_family": "camera_bev_transformer",
            "camera_sensitive_contract": True,
            "lidar_camera_extrinsic_tied": False,
            "assets": {
                "repo": repo_state(BEVFORMER_ROOT),
                "checkpoint_count": checkpoint_count(BEVFORMER_CKPT_DIR),
            },
            "runtime_entrypoint": "official_bevformer_inference_required",
        },
        {
            "candidate_name": "MIT-BEVFusion-implementation-2",
            "candidate_family": "bevfusion_family_fallback",
            "camera_sensitive_contract": True,
            "lidar_camera_extrinsic_tied": True,
            "assets": {
                "repo": repo_state(BEVFUSION_ROOT),
                "config": file_state(BEVFUSION_CONFIG),
                "checkpoint": file_state(BEVFUSION_CKPT),
                "runtime_imports": {
                    "torch": has_import("torch"),
                    "mmcv": has_import("mmcv"),
                    "mmdet": has_import("mmdet"),
                    "mmdet3d": has_import("mmdet3d"),
                    "torchpack": has_import("torchpack"),
                },
            },
            "runtime_entrypoint": "mit_bevfusion_tools_test",
        },
    ]


def base_candidate_row(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_name": candidate["candidate_name"],
        "candidate_family": candidate["candidate_family"],
        "candidate_level": "B0_asset_runtime_blocker",
        "camera_sensitive_contract": bool_text(bool(candidate["camera_sensitive_contract"])),
        "lidar_camera_extrinsic_tied": bool_text(bool(candidate["lidar_camera_extrinsic_tied"])),
        "patchable_metadata": "false",
        "patch_reaches_forward": "false",
        "prediction_boxes_materialized": "false",
        "same_T_repeat_stable": "false",
        "T_perturb_output_changed": "false",
        "output_shift_exceeds_repeat_noise": "false",
        "failure_stage": "not_screened",
        "failure_reason": "candidate_table_only",
        "claim_allowed": "no_claim",
        "downstream_ladder_level": "D0_asset_runtime_blocker",
        "ladder_claim_allowed": "no_claim",
        "d2_ready": "false",
        "d3_ready": "false",
        "d4_ready": "false",
        "d5_ready": "false",
    }


def infer_downstream_ladder(row: dict[str, Any]) -> dict[str, str]:
    boxes_ready = text_bool(row.get("prediction_boxes_materialized", "false"))
    same_t_stable = text_bool(row.get("same_T_repeat_stable", "false"))
    perturb_changed = text_bool(row.get("T_perturb_output_changed", "false"))
    shift_exceeds_noise = text_bool(row.get("output_shift_exceeds_repeat_noise", "false"))
    patch_reaches_forward = text_bool(row.get("patch_reaches_forward", "false"))
    patchable_metadata = text_bool(row.get("patchable_metadata", "false"))
    failure_stage = str(row.get("failure_stage", ""))
    failure_reason = str(row.get("failure_reason", ""))

    d2_ready = boxes_ready and same_t_stable and perturb_changed and shift_exceeds_noise
    if d2_ready:
        level = "D2_output_sensitive"
        claim_allowed = "output_sensitivity_pilot"
    elif patch_reaches_forward:
        if str(row.get("candidate_name")) == "PointPainting-style":
            level = "D1_feature_contract_only"
        else:
            level = "D1_geometry_contract_only"
        claim_allowed = "contract_only"
    elif failure_stage == "runtime_imports":
        level = "D0_runtime_dependency_blocker"
        claim_allowed = "no_claim"
    elif failure_stage in {"asset_checkpoint", "asset_repo_checkpoint"} or "official_repo_checkpoint_missing" in failure_reason:
        level = "D0_asset_blocker"
        claim_allowed = "no_claim"
    else:
        level = "D0_asset_runtime_blocker"
        claim_allowed = "no_claim"

    return {
        "downstream_ladder_level": level,
        "ladder_claim_allowed": claim_allowed,
        "d2_ready": bool_text(d2_ready),
        "d3_ready": "false",
        "d4_ready": "false",
        "d5_ready": "false",
    }


def apply_ladder(row: dict[str, Any], overrides: dict[str, str] | None = None) -> dict[str, Any]:
    ladder = infer_downstream_ladder(row)
    if overrides:
        ladder.update(overrides)
    row.update(ladder)
    return row


def project_signature(info: dict[str, Any], lidar_to_camera: np.ndarray) -> dict[str, Any]:
    lidar_path = NUSCENES_ROOT / str(info["lidar_path"])
    if not lidar_path.exists():
        raise FileNotFoundError(str(lidar_path))
    raw = np.fromfile(lidar_path, dtype=np.float32)
    dim = 5 if raw.size % 5 == 0 else 4
    points = raw.reshape(-1, dim)[:24000, :3].astype(np.float64)
    points_h = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    cam_points = (lidar_to_camera @ points_h.T).T[:, :3]
    depth = cam_points[:, 2]
    valid_depth = depth > 1.0
    k = np.asarray(info["cams"]["CAM_FRONT"]["camera_intrinsics"], dtype=np.float64)
    uvw = (k @ cam_points.T).T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-9)
    in_image = (
        valid_depth
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < CAMERA_WIDTH)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < CAMERA_HEIGHT)
    )
    bins_x = np.clip((uv[in_image, 0] / (CAMERA_WIDTH / 8)).astype(int), 0, 7)
    bins_y = np.clip((uv[in_image, 1] / (CAMERA_HEIGHT / 5)).astype(int), 0, 4)
    hist = np.zeros((5, 8), dtype=np.int64)
    for y, x in zip(bins_y, bins_x):
        hist[y, x] += 1
    payload = {
        "projected_points": int(in_image.sum()),
        "depth_positive_points": int(valid_depth.sum()),
        "histogram": hist.reshape(-1).tolist(),
    }
    payload["signature_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def screen_pointpainting(
    candidate: dict[str, Any],
    cases: list[dict[str, str]],
    infos: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    row = base_candidate_row(candidate)
    contract_rows: list[dict[str, Any]] = []
    repeat_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []

    loader_ready = bool(candidate["assets"]["local_loader_supports_pointpainting"])
    semantic_ready = Path(OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache_report.json").exists()
    detector_consumes_painted_points = False
    prediction_boxes_materialized = False
    painted_changed_any = False
    same_t_stable_all = True
    failures: list[str] = []

    for case in cases:
        sample_token = str(case.get("sample_token", ""))
        info = infos.get(sample_token)
        candidate_id = str(case.get("candidate_id", ""))
        if info is None:
            failures.append(f"missing_info:{sample_token}")
            continue
        try:
            base = project_signature(info, parse_matrix_text(case["T_base"]))
            repeat = project_signature(info, parse_matrix_text(case["T_base"]))
            perturb = project_signature(info, parse_matrix_text(case["T_perturb"]))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{candidate_id}:{type(exc).__name__}:{exc}")
            continue
        same_stable = base["signature_sha256"] == repeat["signature_sha256"]
        changed = base["signature_sha256"] != perturb["signature_sha256"]
        hist_delta = float(
            np.abs(np.asarray(base["histogram"], dtype=np.float64) - np.asarray(perturb["histogram"], dtype=np.float64)).sum()
        )
        painted_changed_any = painted_changed_any or changed
        same_t_stable_all = same_t_stable_all and same_stable
        repeat_rows.append(
            {
                "candidate_name": candidate["candidate_name"],
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "case_group": case.get("case_group", ""),
                "status": "painted_feature_repeat_stable" if same_stable else "painted_feature_repeat_unstable",
                "same_T_repeat_stable": bool_text(same_stable),
                "repeat_signature_delta": 0 if same_stable else 1,
                "prediction_box_delta": "",
            }
        )
        diff_rows.append(
            {
                "candidate_name": candidate["candidate_name"],
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "case_group": case.get("case_group", ""),
                "status": "painted_feature_changed_no_detection_boxes" if changed else "painted_feature_unchanged",
                "painted_feature_changed": bool_text(changed),
                "painted_feature_histogram_l1": hist_delta,
                "base_projected_points": base["projected_points"],
                "perturb_projected_points": perturb["projected_points"],
                "prediction_boxes_materialized": bool_text(prediction_boxes_materialized),
                "detection_output_changed": "false",
                "output_shift_exceeds_repeat_noise": "false",
            }
        )

    contract_rows.append(
        {
            "candidate_name": candidate["candidate_name"],
            "camera_sensitive_contract": "true",
            "lidar_camera_extrinsic_tied": "true",
            "patchable_metadata": bool_text(loader_ready),
            "patch_reaches_forward": bool_text(painted_changed_any),
            "painted_feature_changed": bool_text(painted_changed_any),
            "detector_consumes_painted_points": bool_text(detector_consumes_painted_points),
            "prediction_boxes_materialized": bool_text(prediction_boxes_materialized),
            "runtime_entrypoint": candidate["runtime_entrypoint"],
            "failure_reason": (
                "painted_features_change_but_no_trained_detector_consumes_painted_points_or_emits_boxes"
                if painted_changed_any
                else ";".join(failures[:3]) or "painted_feature_contract_not_established"
            ),
        }
    )

    if loader_ready and semantic_ready and painted_changed_any:
        row.update(
            {
                "candidate_level": "B1_contract_only",
                "patchable_metadata": "true",
                "patch_reaches_forward": "true",
                "same_T_repeat_stable": bool_text(same_t_stable_all),
                "failure_stage": "detection_output_materialization",
                "failure_reason": "painted_features_change_but_no_detection_boxes_materialized",
                "claim_allowed": "contract_only",
            }
        )
    else:
        row.update(
            {
                "candidate_level": "B0_asset_runtime_blocker",
                "failure_stage": "pointpainting_contract",
                "failure_reason": ";".join(failures[:3]) or "pointpainting_loader_or_semantic_cache_missing",
                "claim_allowed": "no_claim",
            }
        )
    return row, contract_rows, repeat_rows, diff_rows


def screen_asset_runtime_only(candidate: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    row = base_candidate_row(candidate)
    assets = candidate["assets"]
    failure_stage = "asset_checkpoint"
    failure_reason = "official_repo_or_checkpoint_missing"
    patchable_metadata = False
    patch_reaches_forward = False

    if candidate["candidate_name"] == "BEVDepth/BEVDet-camera-BEV":
        config_proxy = bool(assets["local_bevdepth_config_proxy"]["exists"])
        checkpoint_ready = bool(assets["bevdepth_checkpoint_count"] or assets["bevdet_checkpoint_count"])
        patchable_metadata = config_proxy
        failure_reason = (
            "camera_bev_config_proxy_exists_but_official_repo_checkpoint_missing"
            if config_proxy and not checkpoint_ready
            else "camera_bev_official_assets_missing"
        )
    elif candidate["candidate_name"] == "BEVFormer":
        repo_ready = bool(assets["repo"]["exists"])
        ckpt_ready = bool(assets["checkpoint_count"])
        failure_stage = "asset_repo_checkpoint"
        failure_reason = "bevformer_repo_or_checkpoint_missing" if not (repo_ready and ckpt_ready) else "bevformer_runtime_not_attempted"
    elif candidate["candidate_name"] == "MIT-BEVFusion-implementation-2":
        repo_ready = bool(assets["repo"]["exists"])
        config_ready = bool(assets["config"]["exists"])
        ckpt_ready = bool(assets["checkpoint"]["exists"])
        imports = assets["runtime_imports"]
        runtime_ready = all(bool(imports.get(name)) for name in ("mmcv", "mmdet", "mmdet3d", "torchpack"))
        patchable_metadata = repo_ready and config_ready and ckpt_ready
        patch_reaches_forward = False
        failure_stage = "runtime_imports" if repo_ready and config_ready and ckpt_ready else "asset_checkpoint"
        missing = [name for name, ready in imports.items() if not ready and name != "torch"]
        failure_reason = (
            "mit_bevfusion_assets_present_but_isolated_runtime_imports_missing:"
            + ",".join(missing)
            if repo_ready and config_ready and ckpt_ready and not runtime_ready
            else "mit_bevfusion_assets_or_runtime_missing"
        )

    row.update(
        {
            "patchable_metadata": bool_text(patchable_metadata),
            "patch_reaches_forward": bool_text(patch_reaches_forward),
            "failure_stage": failure_stage,
            "failure_reason": failure_reason,
            "claim_allowed": "no_claim",
        }
    )
    contract_row = {
        "candidate_name": candidate["candidate_name"],
        "camera_sensitive_contract": bool_text(bool(candidate["camera_sensitive_contract"])),
        "lidar_camera_extrinsic_tied": bool_text(bool(candidate["lidar_camera_extrinsic_tied"])),
        "patchable_metadata": bool_text(patchable_metadata),
        "patch_reaches_forward": bool_text(patch_reaches_forward),
        "prediction_boxes_materialized": "false",
        "runtime_entrypoint": candidate["runtime_entrypoint"],
        "failure_stage": failure_stage,
        "failure_reason": failure_reason,
        "asset_json": json.dumps(assets, ensure_ascii=False, sort_keys=True),
    }
    diff_row = {
        "candidate_name": candidate["candidate_name"],
        "candidate_id": "",
        "sample_token": "",
        "case_group": "",
        "status": failure_stage,
        "painted_feature_changed": "",
        "painted_feature_histogram_l1": "",
        "base_projected_points": "",
        "perturb_projected_points": "",
        "prediction_boxes_materialized": "false",
        "detection_output_changed": "false",
        "output_shift_exceeds_repeat_noise": "false",
    }
    return row, [contract_row], [diff_row]


def level_reaches_b2(level: str) -> bool:
    return level in {"B2_output_sensitive", "B3_pilot_ready"}


def ladder_reaches_d2(level: str) -> bool:
    return level.startswith(("D2_", "D3_", "D4_", "D5_"))


def ladder_order(level: str) -> int:
    if level.startswith("D5_"):
        return 5
    if level.startswith("D4_"):
        return 4
    if level.startswith("D3_"):
        return 3
    if level.startswith("D2_"):
        return 2
    if level.startswith("D1_"):
        return 1
    return 0


def make_ladder_rows(candidate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [make_mv2d_ladder_row()]
    for row in candidate_rows:
        enriched = apply_ladder(dict(row))
        rows.append(
            {
                "downstream_name": enriched["candidate_name"],
                "source_stage": "stage20b_second_downstream_replacement_screening",
                "legacy_level": enriched["candidate_level"],
                "downstream_ladder_level": enriched["downstream_ladder_level"],
                "ladder_claim_allowed": enriched["ladder_claim_allowed"],
                "camera_sensitive_contract": enriched["camera_sensitive_contract"],
                "lidar_camera_extrinsic_tied": enriched["lidar_camera_extrinsic_tied"],
                "patchable_metadata": enriched["patchable_metadata"],
                "patch_reaches_forward": enriched["patch_reaches_forward"],
                "prediction_boxes_materialized": enriched["prediction_boxes_materialized"],
                "same_T_repeat_stable": enriched["same_T_repeat_stable"],
                "T_perturb_output_changed": enriched["T_perturb_output_changed"],
                "output_shift_exceeds_repeat_noise": enriched["output_shift_exceeds_repeat_noise"],
                "d2_ready": enriched["d2_ready"],
                "d3_ready": enriched["d3_ready"],
                "d4_ready": enriched["d4_ready"],
                "d5_ready": enriched["d5_ready"],
                "failure_stage": enriched["failure_stage"],
                "failure_reason": enriched["failure_reason"],
            }
        )
    return rows


def write_audit_md(report: dict[str, Any], rows: list[dict[str, Any]], ladder_rows: list[dict[str, Any]]) -> None:
    selected = report.get("selected_candidate") or "none"
    lines = [
        "# Stage20-B downstream ladder screening",
        "",
        f"- Ready: `{bool_text(bool(report['ready']))}`.",
        f"- Selected candidate: `{selected}`.",
        f"- Stage20-C eligible: `{bool_text(bool(report['stage20c_triggered']))}`.",
        f"- Best level: `{report['best_level']}`.",
        f"- Best downstream ladder level: `{report['best_downstream_ladder_level']}`.",
        f"- D2 ready: `{bool_text(bool(report['d2_ready']))}`.",
        "",
        "## D0-D5 ladder definitions",
        "",
    ]
    for key, value in LADDER_DEFINITIONS.items():
        lines.append(f"- `{key}`: {value}.")
    lines.extend(
        [
            "",
            "## Downstream ladder outcomes",
            "",
        ]
    )
    for row in ladder_rows:
        lines.append(
            "- "
            + f"`{row['downstream_name']}` -> `{row['downstream_ladder_level']}` "
            + f"(`{row['ladder_claim_allowed']}`): {row['failure_reason']}"
        )
    lines.extend(
        [
            "",
            "## Legacy B-level outcomes",
            "",
        ]
    )
    for row in rows:
        lines.append(
            "- "
            + f"`{row['candidate_name']}` -> `{row['candidate_level']}` "
            + f"(`{row['claim_allowed']}`): {row['failure_reason']}"
        )
    lines.extend(
        [
            "",
            "## Claim guardrails",
            "",
            "- Stage10 main table was not changed.",
            "- Stage18I remains supplement-level evidence.",
            "- No full transfer, full-val run, retraining, threshold tuning, or policy change was attempted.",
            "- Camera-BEV candidates are treated only as camera-sensitive downstream routes unless the LiDAR-camera extrinsic contract is proven.",
            "- Do not write cross-detector generalization established from Stage20-B.",
            "- D1 contract evidence cannot be promoted to D2 without real detector boxes.",
            "- D3-D5 remain false in this screen.",
            "",
            "## Outputs",
            "",
        ]
    )
    for key, value in report["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_screen(args: argparse.Namespace) -> dict[str, Any]:
    candidates = make_candidate_templates()
    cases = load_cases(1 if args.one_case else args.case_limit)
    infos = load_infos(TRAIN_INFO, VAL_INFO)
    candidate_rows: list[dict[str, Any]] = []
    contract_rows: list[dict[str, Any]] = []
    repeat_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []
    selected_candidate = ""
    stop_reason = "screen_completed_without_b2"

    if args.candidate_table_only:
        for candidate in candidates:
            row = base_candidate_row(candidate)
            row["failure_reason"] = "candidate_table_only_assets_recorded"
            candidate_rows.append(row)
            contract_rows.append(
                {
                    "candidate_name": candidate["candidate_name"],
                    "camera_sensitive_contract": bool_text(bool(candidate["camera_sensitive_contract"])),
                    "lidar_camera_extrinsic_tied": bool_text(bool(candidate["lidar_camera_extrinsic_tied"])),
                    "patchable_metadata": "false",
                    "patch_reaches_forward": "false",
                    "prediction_boxes_materialized": "false",
                    "runtime_entrypoint": candidate["runtime_entrypoint"],
                    "failure_stage": "candidate_table_only",
                    "failure_reason": "candidate_table_only_assets_recorded",
                    "asset_json": json.dumps(candidate["assets"], ensure_ascii=False, sort_keys=True),
                }
            )
    else:
        for candidate in candidates:
            if candidate["candidate_name"] == "PointPainting-style":
                row, contracts, repeats, diffs = screen_pointpainting(candidate, cases, infos)
                candidate_rows.append(row)
                contract_rows.extend(contracts)
                repeat_rows.extend(repeats)
                diff_rows.extend(diffs)
            else:
                row, contracts, diffs = screen_asset_runtime_only(candidate)
                candidate_rows.append(row)
                contract_rows.extend(contracts)
                diff_rows.extend(diffs)
            if level_reaches_b2(str(row["candidate_level"])) and args.stop_on_b2:
                selected_candidate = str(row["candidate_name"])
                stop_reason = "stopped_on_first_b2_or_b3_candidate"
                break

    if not repeat_rows:
        repeat_rows.append(
            {
                "candidate_name": "",
                "candidate_id": "",
                "sample_token": "",
                "case_group": "",
                "status": "no_repeat_box_outputs_materialized",
                "same_T_repeat_stable": "false",
                "repeat_signature_delta": "",
                "prediction_box_delta": "",
            }
        )
    if not diff_rows:
        diff_rows.append(
            {
                "candidate_name": "",
                "candidate_id": "",
                "sample_token": "",
                "case_group": "",
                "status": "no_output_diff_materialized",
                "painted_feature_changed": "",
                "painted_feature_histogram_l1": "",
                "base_projected_points": "",
                "perturb_projected_points": "",
                "prediction_boxes_materialized": "false",
                "detection_output_changed": "false",
                "output_shift_exceeds_repeat_noise": "false",
            }
        )

    candidate_rows = [apply_ladder(row) for row in candidate_rows]
    ladder_rows = make_ladder_rows(candidate_rows)

    for row in candidate_rows:
        if level_reaches_b2(str(row["candidate_level"])):
            selected_candidate = selected_candidate or str(row["candidate_name"])
            break

    level_order = {
        "B0_asset_runtime_blocker": 0,
        "B1_contract_only": 1,
        "B2_output_sensitive": 2,
        "B3_pilot_ready": 3,
    }
    best_row = max(candidate_rows, key=lambda item: level_order.get(str(item["candidate_level"]), -1)) if candidate_rows else {}
    best_level = str(best_row.get("candidate_level", "B0_asset_runtime_blocker"))
    best_ladder_row = max(
        ladder_rows,
        key=lambda item: ladder_order(str(item["downstream_ladder_level"])),
    ) if ladder_rows else {}
    best_downstream_ladder_level = str(best_ladder_row.get("downstream_ladder_level", "D0_asset_runtime_blocker"))
    d2_ready = any(text_bool(row.get("d2_ready", "false")) for row in ladder_rows)
    d3_ready = any(text_bool(row.get("d3_ready", "false")) for row in ladder_rows)
    d4_ready = any(text_bool(row.get("d4_ready", "false")) for row in ladder_rows)
    d5_ready = any(text_bool(row.get("d5_ready", "false")) for row in ladder_rows)
    ready = level_reaches_b2(best_level)
    stage20c_triggered = best_level == "B3_pilot_ready"
    if ready and not stage20c_triggered:
        stop_reason = "candidate_reached_b2_route_to_stage20c_design"
    elif args.candidate_table_only:
        stop_reason = "candidate_table_only_no_screen_attempted"

    write_csv(CANDIDATE_TABLE_CSV, candidate_rows, REQUIRED_CANDIDATE_COLUMNS)
    write_csv(DOWNSTREAM_LADDER_CSV, ladder_rows, LADDER_COLUMNS)
    write_csv(RUNTIME_CONTRACT_CSV, contract_rows)
    write_csv(REPEAT_NOISE_CSV, repeat_rows)
    write_csv(OUTPUT_DIFF_CSV, diff_rows)

    report = {
        "schema_version": "calibguard.stage20b_second_downstream_screening.v2",
        "stage": "stage20b_second_downstream_replacement_screening",
        "ready": ready,
        "best_level": best_level,
        "best_downstream_ladder_level": best_downstream_ladder_level,
        "d2_ready": d2_ready,
        "d3_ready": d3_ready,
        "d4_ready": d4_ready,
        "d5_ready": d5_ready,
        "stage20c0_candidate_flag": bool(best_downstream_ladder_level.startswith("D1_") and not d2_ready),
        "selected_candidate": selected_candidate,
        "stage20c_triggered": stage20c_triggered,
        "stop_reason": stop_reason,
        "candidate_order": [candidate["candidate_name"] for candidate in candidates],
        "candidate_count": len(candidate_rows),
        "downstream_ladder_candidate_count": len(ladder_rows),
        "case_count": len(cases),
        "case_groups": dict(Counter(case.get("case_group", "") for case in cases)),
        "conditions": CONDITIONS,
        "downstream_ladder_definitions": LADDER_DEFINITIONS,
        "outcome_level_counts": dict(Counter(str(row["candidate_level"]) for row in candidate_rows)),
        "downstream_ladder_level_counts": dict(Counter(str(row["downstream_ladder_level"]) for row in ladder_rows)),
        "claim_allowed_counts": dict(Counter(str(row["claim_allowed"]) for row in candidate_rows)),
        "ladder_claim_allowed_counts": dict(Counter(str(row["ladder_claim_allowed"]) for row in ladder_rows)),
        "stage20a_mv2d_ready": not stage20a_blocked(),
        "stage20a_mv2d_blocked": stage20a_blocked(),
        "dependencies_installed": False,
        "base_calibguard_environment_modified": False,
        "isolated_candidate_environment_required": True,
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_main_table_changed": False,
        "stage18i_supplement_evidence_changed": False,
        "full_transfer_attempted": False,
        "full_val_run_attempted": False,
        "retraining_attempted": False,
        "claim_boundary": {
            "do_not_claim_cross_detector_generalization_established": True,
            "stage20b_can_claim_output_sensitivity_only_if_b2_or_b3": True,
            "stage20b_can_claim_d2_only_if_real_detector_boxes_materialized": True,
            "d1_contract_evidence_is_not_output_sensitivity": True,
            "d3_d4_d5_not_established": True,
            "camera_bev_routes_camera_sensitive_only_unless_lidar_camera_contract_proven": True,
            "pointpainting_requires_detection_boxes_for_pass": True,
            "stage10_main_result_remains_frozen": True,
            "stage18i_remains_supplement_level": True,
        },
        "paper_safe_wording_if_all_blocked": (
            "We audit second-downstream readiness through a D0-D5 ladder rather than treating "
            "missing runtime assets as method failures. MV2D and PointPainting-style reach only "
            "D1 contract evidence, while other alternatives are D0 asset/runtime blockers. "
            "No candidate establishes D2 output sensitivity, so cross-detector effect-label "
            "auditing remains not established."
        ),
        "outputs": {
            "report": rel(REPORT_JSON),
            "candidate_table": rel(CANDIDATE_TABLE_CSV),
            "downstream_ladder": rel(DOWNSTREAM_LADDER_CSV),
            "runtime_contract": rel(RUNTIME_CONTRACT_CSV),
            "repeat_noise": rel(REPEAT_NOISE_CSV),
            "output_diff": rel(OUTPUT_DIFF_CSV),
            "audit_md": rel(AUDIT_MD),
        },
    }
    write_json(REPORT_JSON, report)
    write_audit_md(report, candidate_rows, ladder_rows)
    return report


def main() -> None:
    report = run_screen(parse_args())
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "best_level": report["best_level"],
                "best_downstream_ladder_level": report["best_downstream_ladder_level"],
                "d2_ready": report["d2_ready"],
                "selected_candidate": report["selected_candidate"],
                "stage20c_triggered": report["stage20c_triggered"],
                "stop_reason": report["stop_reason"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
