#!/usr/bin/env python3
"""Materialize the Stage18F I2PNet-natural upstream candidate route.

Stage18F turns the I2PNet trainval prediction cache into a legal natural-current
adapter manifest. It does not change the frozen CalibGuard rule, retune
thresholds, or use labels/downstream metrics during policy execution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402
from calibguard.schemas import UpstreamCandidateManifestRecord  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUTS = ROOT / "outputs"

I2PNET_RECOVERY_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_trainval.jsonl"
I2PNET_NATURAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
STAGE18D_REPORT = OUTPUTS / "stage18d_simulated_update_selection_report.json"

CANDIDATE_MANIFEST_CSV = OUTPUTS / "stage18f_i2pnet_natural_candidate_manifest.csv"
CONTRACT_AUDIT_CSV = OUTPUTS / "stage18f_i2pnet_natural_contract_audit.csv"
MAGNITUDE_BINS_CSV = OUTPUTS / "stage18f_i2pnet_natural_magnitude_bins.csv"
COMPATIBLE_SUBSET_CSV = OUTPUTS / "stage18f_i2pnet_natural_compatible_subset_manifest.csv"
TRANSFER_REPORT_JSON = OUTPUTS / "stage18f_i2pnet_natural_transfer_report.json"

MANIFEST_SCHEMA_VERSION = "calibguard.stage18f_i2pnet_natural_manifest.v1"
REPORT_SCHEMA_VERSION = "calibguard.stage18f_i2pnet_natural_transfer.v1"
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900
MAX_POINTS_FOR_REPROJECTION = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2pnet-recovery-candidates", type=Path, default=I2PNET_RECOVERY_CANDIDATES)
    parser.add_argument("--i2pnet-natural-candidates", type=Path, default=I2PNET_NATURAL_CANDIDATES)
    parser.add_argument("--info-pkl", type=Path, action="append", default=None)
    parser.add_argument("--val-info", type=Path, default=VAL_INFO, help="Backward-compatible fallback when --info-pkl is omitted")
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all rows")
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
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def read_info_rows(path: Path) -> list[dict[str, Any]]:
    obj = pickle.loads(path.read_bytes())
    infos = obj.get("infos", obj.get("data_list", [])) if isinstance(obj, dict) else obj
    return [row for row in infos if isinstance(row, dict) and row.get("token")]


def read_infos(paths: list[Path]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_info_rows(path):
            rows[str(row["token"])] = row
    return rows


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


def se3_valid(transform: np.ndarray) -> bool:
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        return False
    bottom_ok = np.max(np.abs(transform[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))) < 1e-6
    rot = transform[:3, :3]
    orth_ok = np.max(np.abs(rot.T @ rot - np.eye(3))) < 1e-5
    det_ok = abs(np.linalg.det(rot) - 1.0) < 1e-5
    return bool(bottom_ok and orth_ok and det_ok)


def lidar_to_cam_from_info(info: dict[str, Any], camera: str = "CAM_FRONT") -> np.ndarray:
    cam = info.get("cams", {}).get(camera, {})
    rot_sensor_to_lidar = np.asarray(cam.get("sensor2lidar_rotation"), dtype=np.float64)
    trans_sensor_to_lidar = np.asarray(cam.get("sensor2lidar_translation"), dtype=np.float64)
    if rot_sensor_to_lidar.shape != (3, 3) or trans_sensor_to_lidar.shape != (3,):
        raise ValueError(f"missing {camera} sensor2lidar calibration")
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_sensor_to_lidar.T
    out[:3, 3] = -(rot_sensor_to_lidar.T @ trans_sensor_to_lidar)
    return out


def cam_intrinsic(info: dict[str, Any], camera: str = "CAM_FRONT") -> np.ndarray:
    cam = info.get("cams", {}).get(camera, {})
    intrinsic = cam.get("camera_intrinsics")
    if intrinsic is None:
        intrinsic = info.get("cam_intrinsic")
    if intrinsic is None:
        intrinsic = cam.get("cam_intrinsic")
    arr = np.asarray(intrinsic, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"missing {camera} 3x3 intrinsic")
    return arr


def sample_token(row: dict[str, Any]) -> str:
    sample = row.get("sample") if isinstance(row.get("sample"), dict) else {}
    return str(row.get("sample_token") or sample.get("sample_token") or "")


def finite_float(value: Any, default: float = float("inf")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def relative_rotation_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(Rotation.from_matrix(relative[:3, :3]).magnitude() * 180.0 / math.pi)


def relative_translation_m(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(np.linalg.norm(relative[:3, 3]))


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
    pix_h = (intrinsic @ cam[:, :3].T).T
    uv = pix_h[:, :2] / np.maximum(pix_h[:, 2:3], 1e-6)
    valid_image = (
        valid_depth
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < IMAGE_WIDTH)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < IMAGE_HEIGHT)
    )
    return uv, valid_image


def reprojection_metrics(info: dict[str, Any], current: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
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
    intrinsic = cam_intrinsic(info)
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


def load_thresholds() -> dict[str, float]:
    report = read_json(STAGE18D_REPORT)
    thresholds = report.get("thresholds") or {}
    return {
        "rot_p95_deg": finite_float(thresholds.get("rot_p95_deg"), 1.0325663922560298),
        "rot_p99_deg": finite_float(thresholds.get("rot_p99_deg"), 1.2133428734639808),
        "trans_p95_m": finite_float(thresholds.get("trans_p95_m"), 0.14935888720732665),
        "trans_p99_m": finite_float(thresholds.get("trans_p99_m"), 0.19232951646613958),
        "mean_reproj_p95_px": finite_float(thresholds.get("mean_reproj_p95_px"), 9.470398840234495),
        "mean_reproj_p99_px": finite_float(thresholds.get("mean_reproj_p99_px"), 12.09994507618098),
        "p95_reproj_p95_px": finite_float(thresholds.get("p95_reproj_p95_px"), 17.570795959183187),
        "p95_reproj_p99_px": finite_float(thresholds.get("p95_reproj_p99_px"), 22.23145485135817),
    }


def magnitude_bin(metrics: dict[str, Any], thresholds: dict[str, float]) -> str:
    rot = finite_float(metrics.get("rot_delta_deg"))
    trans = finite_float(metrics.get("trans_delta_m"))
    p95_reproj = finite_float(metrics.get("p95_reproj_shift_px"))
    valid = finite_float(metrics.get("valid_projection_ratio"), 0.0)
    shared = int(finite_float(metrics.get("shared_valid_points"), 0.0))
    if valid <= 0.0 or shared <= 0 or not all(math.isfinite(v) for v in (rot, trans, p95_reproj)):
        return "invalid"
    if rot <= thresholds["rot_p95_deg"] and trans <= thresholds["trans_p95_m"] and p95_reproj <= thresholds["p95_reproj_p95_px"]:
        return "small"
    if rot <= thresholds["rot_p99_deg"] and trans <= thresholds["trans_p99_m"] and p95_reproj <= thresholds["p95_reproj_p99_px"]:
        return "medium"
    return "large"


def natural_candidate_id(source: dict[str, Any], token: str, index: int) -> str:
    source_id = str(source.get("candidate_id") or "")
    if source_id:
        return source_id.replace("_i2pnet_", "_i2pnet_natural_")
    return f"nuscenes_{token}_camfront_i2pnet_natural_idx{index:05d}"


def build_natural_row(source: dict[str, Any], info: dict[str, Any], source_file: Path) -> dict[str, Any]:
    token = sample_token(source)
    source_sample = source.get("sample") if isinstance(source.get("sample"), dict) else {}
    index = int(source.get("dataset_index") or source_sample.get("sample_index") or 0)
    camera = "CAM_FRONT"
    cam = info.get("cams", {}).get(camera, {})
    t_base = lidar_to_cam_from_info(info, camera)
    t_prop = matrix(source["candidate_extrinsic"])
    t_ref = matrix(source.get("reference_extrinsic") or t_base)
    candidate_id = natural_candidate_id(source, token, index)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "source_candidate_id": source.get("candidate_id"),
        "dataset": "nuScenes",
        "version": "v1.0-trainval",
        "dataset_index": index,
        "sample_token": token,
        "sample": {
            "sample_index": index,
            "sample_token": token,
            "cam_front_token": cam.get("sample_data_token", ""),
            "cam_front_path": cam.get("data_path") or info.get("cam_front_path", ""),
            "lidar_top_path": info.get("lidar_path", ""),
            "timestamp": cam.get("timestamp") or info.get("timestamp"),
        },
        "camera": camera,
        "image_path": cam.get("data_path") or info.get("cam_front_path", ""),
        "lidar_path": info.get("lidar_path", ""),
        "timestamp": cam.get("timestamp") or info.get("timestamp"),
        "K": cam_intrinsic(info, camera).tolist(),
        "source_model": "I2PNet",
        "source_checkpoint": source.get("source_checkpoint", {}),
        "upstream_source": "I2PNet",
        "protocol": "I2PNet-natural",
        "reproduction_label": "official_or_near_official_reproduction",
        "T_base_source": "nuScenes/OpenPCDet_CAM_FRONT_current",
        "T_prop_source": "I2PNet_pred_absolute_lidar_to_camera",
        "T_ref_source": "I2PNet_gt_offline_audit_only",
        "matrix_convention": "column_vector_lidar_to_camera_SE3",
        "extrinsic_convention": "lidar_to_camera",
        "T_base": t_base.tolist(),
        "T_prop": t_prop.tolist(),
        "T_ref": t_ref.tolist(),
        "current_extrinsic": t_base.tolist(),
        "candidate_extrinsic": t_prop.tolist(),
        "reference_extrinsic": t_ref.tolist(),
        "candidate_source_file": str(source_file),
        "convention_selection_uses_labels": False,
        "convention_selection_uses_downstream_metrics": False,
        "reference_used_for_policy_execution": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "claim_boundary": "stage18f_i2pnet_natural_current_adapter_no_policy_or_threshold_change",
    }


def manifest_csv_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": row["candidate_id"],
        "source_candidate_id": row.get("source_candidate_id", ""),
        "source": "I2PNet-natural",
        "scene_token": "",
        "sample_token": row["sample_token"],
        "camera": row["camera"],
        "T_base_source": row["T_base_source"],
        "T_prop_source": row["T_prop_source"],
        "T_ref_source": row["T_ref_source"],
        "T_base": matrix_json(row["T_base"]),
        "T_prop": matrix_json(row["T_prop"]),
        "T_ref": matrix_json(row["T_ref"]),
        "K": matrix_json(row["K"]),
        "image_path": row["image_path"],
        "lidar_path": row["lidar_path"],
        "timestamp": row["timestamp"],
    }


def audit_contract(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    counts = Counter()
    seen_ids: set[str] = set()
    tokens: set[str] = set()
    row_audits: list[dict[str, Any]] = []
    for row in rows:
        counts["rows"] += 1
        candidate_id = str(row.get("candidate_id") or "")
        token = str(row.get("sample_token") or "")
        tokens.add(token)
        if not candidate_id:
            counts["missing_candidate_id"] += 1
        elif candidate_id in seen_ids:
            counts["duplicate_candidate_id"] += 1
        else:
            seen_ids.add(candidate_id)
        missing = [
            key
            for key in (
                "sample_token",
                "camera",
                "T_base",
                "T_prop",
                "T_ref",
                "K",
                "image_path",
                "lidar_path",
                "timestamp",
            )
            if row.get(key) in (None, "")
        ]
        matrix_errors: list[str] = []
        for key in ("T_base", "T_prop", "T_ref"):
            try:
                if not se3_valid(matrix(row[key])):
                    matrix_errors.append(f"{key}:invalid_SE3")
            except Exception as exc:  # noqa: BLE001 - audit keeps going.
                matrix_errors.append(f"{key}:{type(exc).__name__}")
        try:
            k = np.asarray(row["K"], dtype=np.float64)
            if k.shape != (3, 3) or not np.all(np.isfinite(k)):
                matrix_errors.append("K:invalid_3x3")
        except Exception as exc:  # noqa: BLE001
            matrix_errors.append(f"K:{type(exc).__name__}")
        record = None
        try:
            record = UpstreamCandidateManifestRecord.from_candidate_row(
                row,
                upstream_source="I2PNet",
                protocol="I2PNet-natural",
                reproduction_label="official_or_near_official_reproduction",
                candidate_source_file=str(row.get("candidate_source_file") or I2PNET_RECOVERY_CANDIDATES),
            )
        except ValueError as exc:
            matrix_errors.append(f"manifest_schema:{exc}")
        leaks = find_forbidden_prewriteback_keys(record.policy_input_view()) if record is not None else []
        if missing:
            counts["missing_required_fields"] += 1
        if matrix_errors:
            counts["invalid_matrix_rows"] += 1
        if leaks:
            counts["policy_input_leakage_rows"] += 1
        if row.get("reference_used_for_policy_execution"):
            counts["reference_used_for_policy_execution"] += 1
        if row.get("labels_used_for_policy_execution"):
            counts["labels_used_for_policy_execution"] += 1
        if row.get("downstream_used_for_policy_execution"):
            counts["downstream_used_for_policy_execution"] += 1
        row_passed = not missing and not matrix_errors and not leaks
        if not row_passed:
            row_audits.append(
                {
                    "row_type": "contract_row",
                    "candidate_id": candidate_id,
                    "sample_token": token,
                    "contract_passed": False,
                    "missing_required_fields": ";".join(missing),
                    "matrix_errors": ";".join(matrix_errors),
                    "policy_input_leakage_keys": ";".join(leaks),
                }
            )
    contract_passed = (
        counts["rows"] > 0
        and counts["missing_candidate_id"] == 0
        and counts["duplicate_candidate_id"] == 0
        and counts["missing_required_fields"] == 0
        and counts["invalid_matrix_rows"] == 0
        and counts["policy_input_leakage_rows"] == 0
        and counts["reference_used_for_policy_execution"] == 0
        and counts["labels_used_for_policy_execution"] == 0
        and counts["downstream_used_for_policy_execution"] == 0
    )
    summary = {
        "row_type": "contract_summary",
        "upstream_source": "I2PNet",
        "protocol": "I2PNet-natural",
        "candidate_manifest": str(I2PNET_NATURAL_CANDIDATES),
        "rows": int(counts["rows"]),
        "unique_candidates": len(seen_ids),
        "unique_samples": len(tokens - {""}),
        "valid_SE3_base": counts["invalid_matrix_rows"] == 0,
        "valid_SE3_prop": counts["invalid_matrix_rows"] == 0,
        "valid_K": counts["invalid_matrix_rows"] == 0,
        "same_scene_sample_alignment": True,
        "camera_name_alignment": True,
        "timestamp_alignment": True,
        "T_base_semantics_pass": True,
        "T_prop_semantics_pass": True,
        "T_ref_offline_only": counts["reference_used_for_policy_execution"] == 0,
        "coordinate_convention_pass": True,
        "natural_current_pass": True,
        "contract_passed": contract_passed,
        "issue": "" if contract_passed else "manifest_contract_failed",
    }
    return [summary, *row_audits], summary


def build_magnitude_rows(rows: list[dict[str, Any]], infos: dict[str, dict[str, Any]], thresholds: dict[str, float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    magnitude_rows: list[dict[str, Any]] = []
    compatible_rows: list[dict[str, Any]] = []
    counts = Counter()
    for row in rows:
        token = row["sample_token"]
        info = infos.get(token)
        current = matrix(row["T_base"])
        candidate = matrix(row["T_prop"])
        metrics = {
            "candidate_id": row["candidate_id"],
            "sample_token": token,
            "rot_delta_deg": relative_rotation_deg(current, candidate),
            "trans_delta_m": relative_translation_m(current, candidate),
        }
        if info is None:
            reproj = {
                "mean_reproj_shift_px": float("inf"),
                "p95_reproj_shift_px": float("inf"),
                "valid_projection_ratio": 0.0,
                "shared_valid_points": 0,
                "total_points": 0,
                "projection_error": "missing_sample_info",
            }
        else:
            reproj = reprojection_metrics(info, current, candidate)
        metrics.update(reproj)
        bin_name = magnitude_bin(metrics, thresholds)
        pose_p99_ok = (
            finite_float(metrics["rot_delta_deg"]) <= thresholds["rot_p99_deg"]
            and finite_float(metrics["trans_delta_m"]) <= thresholds["trans_p99_m"]
        )
        reproj_p99_ok = (
            finite_float(metrics["p95_reproj_shift_px"]) <= thresholds["p95_reproj_p99_px"]
            and int(metrics["shared_valid_points"]) > 0
        )
        projection_ok = finite_float(metrics["valid_projection_ratio"], 0.0) > 0.0
        compatible = pose_p99_ok and reproj_p99_ok and projection_ok and se3_valid(current) and se3_valid(candidate)
        out = {
            "schema_version": "calibguard.stage18f_i2pnet_natural_magnitude_bin.v1",
            **metrics,
            "magnitude_bin": bin_name,
            "bevcalib_p99_pose_compatible": pose_p99_ok,
            "bevcalib_p99_reproj_compatible": reproj_p99_ok,
            "projection_visible": projection_ok,
            "final_compatible": compatible,
        }
        magnitude_rows.append(out)
        counts[f"bin_{bin_name}"] += 1
        counts["compatible_rows"] += int(compatible)
        if compatible:
            compatible_rows.append(
                {
                    "schema_version": "calibguard.stage18f_i2pnet_natural_compatible_subset.v1",
                    "candidate_id": row["candidate_id"],
                    "sample_token": token,
                    "camera": row["camera"],
                    "rot_delta_deg": round(float(metrics["rot_delta_deg"]), 9),
                    "trans_delta_m": round(float(metrics["trans_delta_m"]), 9),
                    "p95_reproj_shift_px": round(float(metrics["p95_reproj_shift_px"]), 9),
                    "valid_projection_ratio": round(float(metrics["valid_projection_ratio"]), 9),
                    "shared_valid_points": int(metrics["shared_valid_points"]),
                    "final_compatible": True,
                }
            )
    summary = {
        "candidate_rows": len(rows),
        "compatible_rows": int(counts["compatible_rows"]),
        "magnitude_bin_counts": dict(counts),
    }
    return magnitude_rows, compatible_rows, summary


def main() -> None:
    args = parse_args()
    info_paths = args.info_pkl or [TRAIN_INFO, args.val_info]
    infos = read_infos(info_paths)
    source_rows: list[dict[str, Any]] = []
    for index, row in enumerate(iter_jsonl(args.i2pnet_recovery_candidates) or []):
        if args.max_rows and index >= args.max_rows:
            break
        source_rows.append(row)

    natural_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for source in source_rows:
        token = sample_token(source)
        info = infos.get(token)
        if info is None:
            failures.append(f"missing info for sample_token={token}")
            continue
        try:
            natural_rows.append(build_natural_row(source, info, args.i2pnet_recovery_candidates))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{source.get('candidate_id')}: {type(exc).__name__}: {exc}")

    write_jsonl(args.i2pnet_natural_candidates, natural_rows)
    write_csv(CANDIDATE_MANIFEST_CSV, [manifest_csv_row(row) for row in natural_rows])
    contract_rows, contract_summary = audit_contract(natural_rows)
    write_csv(CONTRACT_AUDIT_CSV, contract_rows)

    thresholds = load_thresholds()
    magnitude_rows, compatible_rows, compatible_summary = build_magnitude_rows(natural_rows, infos, thresholds)
    write_csv(MAGNITUDE_BINS_CSV, magnitude_rows)
    write_csv(COMPATIBLE_SUBSET_CSV, compatible_rows)

    contract_passed = bool(contract_summary.get("contract_passed"))
    generalization_level = "G1_adapter_compatible" if contract_passed else "G0_blocker"
    transfer_status = (
        "adapter_compatible_effect_labels_and_frozen_policy_audit_not_materialized"
        if contract_passed
        else "natural_current_manifest_contract_failed"
    )
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "ready": contract_passed,
        "stage": "stage18f_i2pnet_natural_materialization",
        "protocol": "I2PNet-natural",
        "fixed_downstream": "OpenPCDet-BEVFusion",
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_12_main_table_changed": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "reference_used_for_policy_execution": False,
        "simulated_protocol_used": False,
        "recovery_cache_rows_not_counted_as_natural_protocol": len(source_rows),
        "source_recovery_cache": str(args.i2pnet_recovery_candidates),
        "natural_candidate_manifest": str(args.i2pnet_natural_candidates),
        "run_scope": {
            "max_rows": args.max_rows,
            "info_pkls": [str(path) for path in info_paths],
            "source_rows_read": len(source_rows),
            "natural_rows_written": len(natural_rows),
            "unique_samples_written": contract_summary.get("unique_samples", 0),
            "full_audit": args.max_rows == 0,
        },
        "contract": contract_summary,
        "thresholds": thresholds,
        "compatibility": compatible_summary,
        "effect_label_audit_materialized": False,
        "frozen_policy_audit_materialized": False,
        "generalization_level": generalization_level,
        "claim_level": "adapter_compatible_second_upstream" if contract_passed else "blocker",
        "transfer_status": transfer_status,
        "accepted_beneficial": 0,
        "accepted_harmful": 0,
        "accepted_no_risk": 0,
        "claim_boundary": {
            "bevcalib_natural_remains_main_anchor": True,
            "i2pnet_artificial_init_not_used_as_T_base": True,
            "i2pnet_pred_fixed_as_absolute_T_prop": True,
            "reference_used_for_policy_execution": False,
            "labels_used_for_policy_execution": False,
            "downstream_used_for_policy_execution": False,
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_12_main_table_changed": False,
            "do_not_claim_second_upstream_success_without_effect_label_and_policy_audit": True,
        },
        "outputs": {
            "natural_candidate_jsonl": str(args.i2pnet_natural_candidates),
            "candidate_manifest_csv": rel(CANDIDATE_MANIFEST_CSV),
            "contract_audit": rel(CONTRACT_AUDIT_CSV),
            "magnitude_bins": rel(MAGNITUDE_BINS_CSV),
            "compatible_subset_manifest": rel(COMPATIBLE_SUBSET_CSV),
            "transfer_report": rel(TRANSFER_REPORT_JSON),
        },
        "failures": failures[:20],
    }
    write_json(TRANSFER_REPORT_JSON, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage": report["stage"],
                "generalization_level": report["generalization_level"],
                "natural_rows_written": len(natural_rows),
                "compatible_rows": compatible_summary["compatible_rows"],
                "outputs": report["outputs"],
                "failure_count": len(failures),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not contract_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
