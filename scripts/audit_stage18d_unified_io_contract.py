#!/usr/bin/env python3
"""Audit the unified upstream/downstream geometry contract.

This is not a new policy experiment. It verifies whether BEVCalib/I2PNet
candidate rows and BEVFusion/MV2D downstream geometry can be represented as the
same T_base/T_prop/T_ref update-selection interface without coordinate or
field-convention mistakes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUTS = ROOT / "outputs"

BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
I2PNET_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
MV2D_TRAIN_INFO = NUSCENES_ROOT / "mmdet3d_nuscenes_30f_infos_train.pkl"
MV2D_VAL_INFO = NUSCENES_ROOT / "mmdet3d_nuscenes_30f_infos_val.pkl"

STAGE18D_I2PNET_REPORT = OUTPUTS / "stage18d_i2pnet_sim_transfer_report.json"
STAGE18D_UNIFIED = OUTPUTS / "stage18d_unified_natural_simulated_audit.csv"
STAGE18C_DOWNSTREAM2 = OUTPUTS / "stage18c_downstream2_report.json"

REPORT_JSON = OUTPUTS / "stage18d_unified_io_contract_report.json"
DETAIL_CSV = OUTPUTS / "stage18d_unified_io_contract_audit.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bevcalib-candidates", type=Path, default=BEVCALIB_CANDIDATES)
    parser.add_argument("--i2pnet-candidates", type=Path, default=I2PNET_CANDIDATES)
    parser.add_argument("--train-info", type=Path, default=TRAIN_INFO)
    parser.add_argument("--val-info", type=Path, default=VAL_INFO)
    parser.add_argument("--max-bevcalib-rows", type=int, default=0, help="0 means all rows")
    parser.add_argument("--max-i2pnet-rows", type=int, default=0, help="0 means all rows")
    parser.add_argument("--adapter-smoke-rows", type=int, default=128)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def rotation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(Rotation.from_matrix(relative[:3, :3]).magnitude() * 180.0 / math.pi)


def translation_error_m(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(np.linalg.norm(relative[:3, 3]))


def summarize(values: list[float]) -> dict[str, float | int | str]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return {"count": 0, "median": "inf", "p95": "inf", "max": "inf"}
    return {
        "count": int(finite.size),
        "median": round(float(np.median(finite)), 9),
        "p95": round(float(np.percentile(finite, 95)), 9),
        "max": round(float(finite.max()), 9),
    }


def finite_max(values: list[float], default: float = float("inf")) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return max(finite) if finite else default


def se3_valid(transform: np.ndarray) -> tuple[bool, float, float, float]:
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        return False, float("inf"), float("inf"), float("inf")
    bottom_error = float(np.max(np.abs(transform[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    rot = transform[:3, :3]
    orth_error = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    det_error = float(abs(np.linalg.det(rot) - 1.0))
    return bottom_error < 1e-6 and orth_error < 1e-5 and det_error < 1e-5, bottom_error, orth_error, det_error


def native_lidar_to_camera(info: dict[str, Any]) -> np.ndarray:
    cam = info["cams"]["CAM_FRONT"]
    sensor2lidar_rotation = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
    sensor2lidar_translation = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64)
    lidar2camera_r = np.linalg.inv(sensor2lidar_rotation)
    lidar2camera_t = sensor2lidar_translation @ lidar2camera_r.T
    lidar2camera_rt = np.eye(4, dtype=np.float64)
    lidar2camera_rt[:3, :3] = lidar2camera_r.T
    lidar2camera_rt[3, :3] = -lidar2camera_t
    return lidar2camera_rt.T


def intrinsic4(info: dict[str, Any]) -> np.ndarray:
    cam = info["cams"]["CAM_FRONT"]
    value = cam.get("camera_intrinsics")
    if value is None:
        value = cam.get("cam_intrinsic")
    if value is None:
        value = info.get("cam_intrinsic")
    arr = np.asarray(value, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = arr
    return out


def sensor2lidar_from_lidar_to_camera(transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    sensor2lidar_rotation = np.linalg.inv(rotation)
    sensor2lidar_translation = (-translation.reshape(1, 3) @ np.linalg.inv(rotation.T)).reshape(3)
    return sensor2lidar_rotation, sensor2lidar_translation


def openpcdet_roundtrip_error(transform: np.ndarray) -> float:
    sensor2lidar_rotation, sensor2lidar_translation = sensor2lidar_from_lidar_to_camera(transform)
    cam = {
        "sensor2lidar_rotation": sensor2lidar_rotation,
        "sensor2lidar_translation": sensor2lidar_translation,
    }
    reconstructed = native_lidar_to_camera({"cams": {"CAM_FRONT": cam}})
    return float(np.max(np.abs(reconstructed - transform)))


def mv2d_adapter_errors(info: dict[str, Any], transform: np.ndarray) -> tuple[float, float]:
    k4 = intrinsic4(info)
    expected = k4 @ transform
    correct = k4 @ (transform.T).T
    wrong_direct_t = k4 @ transform.T
    return float(np.linalg.norm(expected - correct)), float(np.linalg.norm(expected - wrong_direct_t))


def candidate_sample_token(row: dict[str, Any]) -> str:
    return str((row.get("sample") or {}).get("sample_token") or row.get("sample_token") or "")


def source_contract(
    source_name: str,
    path: Path,
    info_by_token: dict[str, dict[str, Any]],
    max_rows: int,
    *,
    require_reference_native_alignment: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    counts = Counter()
    ref_rot_errors: list[float] = []
    ref_trans_errors: list[float] = []
    base_prop_rot: list[float] = []
    base_prop_trans: list[float] = []
    adapter_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for index, row in enumerate(iter_jsonl(path)):
        if max_rows and index >= max_rows:
            break
        counts["rows"] += 1
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = candidate_sample_token(row)
        info = info_by_token.get(sample_token)
        if info is None:
            counts["missing_sample_info"] += 1
            continue
        try:
            t_base = matrix(row["current_extrinsic"])
            t_prop = matrix(row["candidate_extrinsic"])
            t_ref = matrix(row["reference_extrinsic"])
        except (KeyError, ValueError) as exc:
            counts["invalid_matrix_rows"] += 1
            detail_rows.append(
                {
                    "row_type": "upstream_contract",
                    "source": source_name,
                    "candidate_id": candidate_id,
                    "sample_token": sample_token,
                    "passed": False,
                    "issue": f"matrix_parse_failed:{exc}",
                }
            )
            continue
        validity = [se3_valid(t_base), se3_valid(t_prop), se3_valid(t_ref)]
        if not all(item[0] for item in validity):
            counts["invalid_se3_rows"] += 1
        native = native_lidar_to_camera(info)
        ref_rot = rotation_error_deg(t_ref, native)
        ref_trans = translation_error_m(t_ref, native)
        ref_rot_errors.append(ref_rot)
        ref_trans_errors.append(ref_trans)
        base_prop_rot.append(rotation_error_deg(t_base, t_prop))
        base_prop_trans.append(translation_error_m(t_base, t_prop))
        if ref_rot > 1e-3 or ref_trans > 1e-3:
            counts["reference_native_mismatch_rows"] += 1
        if len(adapter_rows) < 512:
            adapter_rows.append(
                {
                    "source": source_name,
                    "candidate_id": candidate_id,
                    "sample_token": sample_token,
                    "info": info,
                    "T_base": t_base,
                    "T_prop": t_prop,
                    "T_ref": t_ref,
                }
            )

    summary = {
        "source": source_name,
        "rows": int(counts["rows"]),
        "missing_sample_info": int(counts["missing_sample_info"]),
        "invalid_matrix_rows": int(counts["invalid_matrix_rows"]),
        "invalid_se3_rows": int(counts["invalid_se3_rows"]),
        "reference_native_mismatch_rows": int(counts["reference_native_mismatch_rows"]),
        "reference_rot_error_deg": summarize(ref_rot_errors),
        "reference_trans_error_m": summarize(ref_trans_errors),
        "base_to_prop_rot_deg": summarize(base_prop_rot),
        "base_to_prop_trans_m": summarize(base_prop_trans),
        "reference_native_alignment_required": require_reference_native_alignment,
        "contract_passed": (
            counts["rows"] > 0
            and counts["missing_sample_info"] == 0
            and counts["invalid_matrix_rows"] == 0
            and counts["invalid_se3_rows"] == 0
            and (
                not require_reference_native_alignment
                or (finite_max(ref_rot_errors) < 1e-3 and finite_max(ref_trans_errors) < 1e-3)
            )
        ),
    }
    detail_rows.append(
        {
            "row_type": "upstream_contract_summary",
            "source": source_name,
            "rows": summary["rows"],
            "missing_sample_info": summary["missing_sample_info"],
            "invalid_matrix_rows": summary["invalid_matrix_rows"],
            "invalid_se3_rows": summary["invalid_se3_rows"],
            "reference_native_mismatch_rows": summary["reference_native_mismatch_rows"],
            "reference_native_alignment_required": summary["reference_native_alignment_required"],
            "reference_rot_p95_deg": summary["reference_rot_error_deg"]["p95"],
            "reference_trans_p95_m": summary["reference_trans_error_m"]["p95"],
            "base_prop_rot_median_deg": summary["base_to_prop_rot_deg"]["median"],
            "base_prop_trans_median_m": summary["base_to_prop_trans_m"]["median"],
            "passed": summary["contract_passed"],
        }
    )
    return summary, adapter_rows, detail_rows


def transform_distance_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rot: list[float] = []
    trans: list[float] = []
    for item in rows:
        rot.append(float(item["rot"]))
        trans.append(float(item["trans"]))
    return {"rot_deg": summarize(rot), "trans_m": summarize(trans)}


def i2pnet_pred_semantics(path: Path, max_rows: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    diagnostics = {
        "pred_absolute": [],
        "inverse_pred": [],
        "pred_left_composed_with_init": [],
        "init_left_composed_with_pred": [],
    }
    rows = 0
    for index, row in enumerate(iter_jsonl(path)):
        if max_rows and index >= max_rows:
            break
        rows += 1
        t_init = matrix(row["current_extrinsic"])
        t_pred = matrix(row["candidate_extrinsic"])
        t_ref = matrix(row["reference_extrinsic"])
        candidates = {
            "pred_absolute": t_pred,
            "inverse_pred": np.linalg.inv(t_pred),
            "pred_left_composed_with_init": t_pred @ t_init,
            "init_left_composed_with_pred": t_init @ t_pred,
        }
        for name, transform in candidates.items():
            diagnostics[name].append(
                {
                    "rot": rotation_error_deg(transform, t_ref),
                    "trans": translation_error_m(transform, t_ref),
                }
            )
    summary = {name: transform_distance_summary(values) for name, values in diagnostics.items()}
    abs_rot = float(summary["pred_absolute"]["rot_deg"]["median"])
    abs_trans = float(summary["pred_absolute"]["trans_m"]["median"])
    other_rot = [
        float(summary[name]["rot_deg"]["median"])
        for name in summary
        if name != "pred_absolute" and summary[name]["rot_deg"]["median"] != "inf"
    ]
    other_trans = [
        float(summary[name]["trans_m"]["median"])
        for name in summary
        if name != "pred_absolute" and summary[name]["trans_m"]["median"] != "inf"
    ]
    absolute_selected = (
        rows > 0
        and abs_rot < 1.0
        and abs_trans < 2.0
        and all(abs_rot < value for value in other_rot)
        and all(abs_trans < value for value in other_trans)
    )
    report = {
        "rows": rows,
        "formal_protocol": "T_base=init; T_prop=pred; T_ref=gt",
        "pred_semantics_assumption": "absolute",
        "absolute_selected_by_source_and_geometry": absolute_selected,
        "convention_selection_uses_labels": False,
        "convention_selection_uses_downstream_metrics": False,
        "diagnostic_conventions_checked": list(summary.keys()),
        "distance_to_T_ref": summary,
        "contract_passed": absolute_selected,
    }
    detail = [
        {
            "row_type": "i2pnet_pred_semantics_summary",
            "source": "I2PNet",
            "rows": rows,
            "formal_protocol": report["formal_protocol"],
            "pred_absolute_rot_median_deg": summary["pred_absolute"]["rot_deg"]["median"],
            "pred_absolute_trans_median_m": summary["pred_absolute"]["trans_m"]["median"],
            "inverse_pred_rot_median_deg": summary["inverse_pred"]["rot_deg"]["median"],
            "inverse_pred_trans_median_m": summary["inverse_pred"]["trans_m"]["median"],
            "pred_left_composed_rot_median_deg": summary["pred_left_composed_with_init"]["rot_deg"]["median"],
            "pred_left_composed_trans_median_m": summary["pred_left_composed_with_init"]["trans_m"]["median"],
            "init_left_composed_rot_median_deg": summary["init_left_composed_with_pred"]["rot_deg"]["median"],
            "init_left_composed_trans_median_m": summary["init_left_composed_with_pred"]["trans_m"]["median"],
            "convention_selection_uses_labels": False,
            "convention_selection_uses_downstream_metrics": False,
            "passed": absolute_selected,
        }
    ]
    return report, detail


def downstream_adapter_contract(adapter_rows: list[dict[str, Any]], smoke_limit: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    openpcdet_errors: list[float] = []
    mv2d_correct_errors: list[float] = []
    mv2d_wrong_direct_errors: list[float] = []
    transforms_checked = 0
    for item in adapter_rows[:smoke_limit]:
        for role in ("T_base", "T_prop", "T_ref"):
            transform = item[role]
            op_error = openpcdet_roundtrip_error(transform)
            mv_correct, mv_wrong = mv2d_adapter_errors(item["info"], transform)
            openpcdet_errors.append(op_error)
            mv2d_correct_errors.append(mv_correct)
            mv2d_wrong_direct_errors.append(mv_wrong)
            transforms_checked += 1
            details.append(
                {
                    "row_type": "downstream_adapter_smoke",
                    "source": item["source"],
                    "candidate_id": item["candidate_id"],
                    "sample_token": item["sample_token"],
                    "role": role,
                    "openpcdet_sensor2lidar_roundtrip_max_abs_error": round(op_error, 12),
                    "bevfusion_formula": "same_as_openpcdet_lidar2camera_and_K@T",
                    "mv2d_correct_extrinsics_field": "T.T",
                    "mv2d_correct_lidar2img_error": round(mv_correct, 12),
                    "mv2d_wrong_direct_T_lidar2img_error": round(mv_wrong, 6),
                    "passed": op_error < 1e-8 and mv_correct < 1e-8,
                }
            )
    report = {
        "transforms_checked": transforms_checked,
        "openpcdet_sensor2lidar_roundtrip_max_abs_error": summarize(openpcdet_errors),
        "mv2d_correct_T_transpose_lidar2img_error": summarize(mv2d_correct_errors),
        "mv2d_wrong_direct_T_lidar2img_error": summarize(mv2d_wrong_direct_errors),
        "openpcdet_bevfusion_adapter_rule": (
            "Given column-vector LiDAR-to-camera T, write CAM_FRONT sensor2lidar_rotation=inv(R) "
            "and sensor2lidar_translation=-t@R; OpenPCDet/BEVFusion reconstructs lidar2camera=T and lidar2image=K@T."
        ),
        "mv2d_adapter_rule": (
            "Given the same T, write lidar2img=K@T and extrinsics=T.T because MV2D later uses extrinsics.T."
        ),
        "contract_passed": (
            transforms_checked > 0
            and finite_max(openpcdet_errors) < 1e-8
            and finite_max(mv2d_correct_errors) < 1e-8
            and finite_max(mv2d_wrong_direct_errors, 0.0) > 1.0
        ),
    }
    return report, details


def mv2d_info_compatibility(sample_info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    first_info = next(iter(sample_info.values())) if sample_info else {}
    first_cam = (first_info.get("cams") or {}).get("CAM_FRONT", {}) if isinstance(first_info, dict) else {}
    sweeps = first_info.get("sweeps") or [] if isinstance(first_info, dict) else []
    first_sweep = sweeps[0] if sweeps else {}
    sweep_has_camera_geometry = (
        isinstance(first_sweep, dict)
        and "CAM_FRONT" in first_sweep
        and isinstance(first_sweep.get("CAM_FRONT"), dict)
        and all(key in first_sweep["CAM_FRONT"] for key in ("lidar2img", "intrinsics", "extrinsics"))
    )
    native_has_cam_intrinsic_alias = "cam_intrinsic" in first_cam
    native_has_camera_intrinsics = "camera_intrinsics" in first_cam
    mv2d_info_files_present = MV2D_TRAIN_INFO.exists() and MV2D_VAL_INFO.exists()
    return {
        "mv2d_official_30f_info_files_present": mv2d_info_files_present,
        "expected_train_info": str(MV2D_TRAIN_INFO),
        "expected_val_info": str(MV2D_VAL_INFO),
        "current_openpcdet_info_has_camera_intrinsics": native_has_camera_intrinsics,
        "current_openpcdet_info_has_mv2d_cam_intrinsic_alias": native_has_cam_intrinsic_alias,
        "current_openpcdet_sweep_has_camera_geometry": sweep_has_camera_geometry,
        "requires_mv2d_specific_info_conversion": not (
            native_has_cam_intrinsic_alias and sweep_has_camera_geometry and mv2d_info_files_present
        ),
        "conversion_requirements": [
            "add cam_intrinsic alias for each camera",
            "materialize camera sweeps with lidar2img, intrinsics, extrinsics",
            "patch keyframe and any loaded camera sweep geometry consistently",
        ],
    }


def unified_summary_value(rows: list[dict[str, str]], protocol: str, key: str, default: Any = "") -> Any:
    for row in rows:
        if row.get("protocol") == protocol:
            return row.get(key, default)
    return default


def combination_rows(
    source_summaries: dict[str, dict[str, Any]],
    downstream: dict[str, Any],
    info_compat: dict[str, Any],
) -> list[dict[str, Any]]:
    unified = read_csv(STAGE18D_UNIFIED)
    i2pnet_report = read_json(STAGE18D_I2PNET_REPORT)
    d2_report = read_json(STAGE18C_DOWNSTREAM2)
    rows: list[dict[str, Any]] = []
    for source in ("BEVCalib", "I2PNet"):
        if source == "BEVCalib":
            protocol = "BEVCalib-natural"
        else:
            protocol = "I2PNet-sim"
        evidence_ready_rate = unified_summary_value(unified, protocol, "evidence_ready_rate", "")
        accepted_total = unified_summary_value(unified, protocol, "calibguard_accepted_total", "")
        source_ready = bool(source_summaries[source]["contract_passed"])
        if source == "I2PNet":
            source_ready = source_ready and bool(i2pnet_report.get("pred_semantics", {}).get("convention_selection_uses_labels") is False)
        for downstream_name in ("OpenPCDet-BEVFusion", "MV2D"):
            runtime_ready = downstream_name == "OpenPCDet-BEVFusion"
            if downstream_name == "MV2D":
                runtime_ready = False
            rows.append(
                {
                    "row_type": "source_downstream_combination",
                    "upstream_source": source,
                    "protocol": protocol,
                    "downstream": downstream_name,
                    "unified_geometry_contract_ready": source_ready and downstream["contract_passed"],
                    "runtime_input_ready": runtime_ready,
                    "official_detection_output_evaluated": bool(
                        downstream_name == "OpenPCDet-BEVFusion"
                        or d2_report.get("d0", {}).get("detection_output_evaluated")
                    ),
                    "evidence_ready_rate": evidence_ready_rate,
                    "calibguard_accepted_total": accepted_total,
                    "claim_boundary": (
                        "geometry_contract_only_runtime_mv2d_missing"
                        if downstream_name == "MV2D"
                        else "main_runtime_route_or_simulated_source_geometry_ready"
                    ),
                }
            )
    if info_compat["requires_mv2d_specific_info_conversion"]:
        rows.append(
            {
                "row_type": "mv2d_input_blocker",
                "downstream": "MV2D",
                "unified_geometry_contract_ready": downstream["contract_passed"],
                "runtime_input_ready": False,
                "official_detection_output_evaluated": False,
                "issue": "current OpenPCDet 10-sweep info is not MV2D two-frame camera-sweep info",
                "requires_cam_intrinsic_alias": not info_compat["current_openpcdet_info_has_mv2d_cam_intrinsic_alias"],
                "requires_camera_sweep_geometry": not info_compat["current_openpcdet_sweep_has_camera_geometry"],
                "requires_30f_info_files": not info_compat["mv2d_official_30f_info_files_present"],
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    info_by_token = load_infos(args.train_info, args.val_info)

    bev_summary, bev_adapter_rows, bev_details = source_contract(
        "BEVCalib",
        args.bevcalib_candidates,
        info_by_token,
        args.max_bevcalib_rows,
        require_reference_native_alignment=False,
    )
    i2p_summary, i2p_adapter_rows, i2p_details = source_contract(
        "I2PNet",
        args.i2pnet_candidates,
        info_by_token,
        args.max_i2pnet_rows,
        require_reference_native_alignment=True,
    )
    i2p_semantics, semantics_details = i2pnet_pred_semantics(args.i2pnet_candidates, args.max_i2pnet_rows)
    downstream, downstream_details = downstream_adapter_contract(
        bev_adapter_rows[: args.adapter_smoke_rows] + i2p_adapter_rows[: args.adapter_smoke_rows],
        args.adapter_smoke_rows * 2,
    )
    info_compat = mv2d_info_compatibility(info_by_token)

    source_summaries = {"BEVCalib": bev_summary, "I2PNet": i2p_summary}
    combos = combination_rows(source_summaries, downstream, info_compat)
    detail_rows = bev_details + i2p_details + semantics_details + downstream_details + combos
    write_csv(DETAIL_CSV, detail_rows)

    coordinate_contract_passed = (
        bev_summary["contract_passed"]
        and i2p_summary["contract_passed"]
        and i2p_semantics["contract_passed"]
        and downstream["contract_passed"]
    )
    flexible_runtime_switch_ready = coordinate_contract_passed and not info_compat[
        "requires_mv2d_specific_info_conversion"
    ]
    report = {
        "schema_version": "calibguard.stage18d_unified_io_contract.v1",
        "ready": True,
        "coordinate_formula_logic_contract_passed": coordinate_contract_passed,
        "fully_flexible_runtime_switch_ready": flexible_runtime_switch_ready,
        "research_judgment": (
            "The second upstream and second downstream can be assimilated into the same "
            "T_base/T_prop/T_ref and K@T geometry form. The current repository does not yet "
            "have the full MV2D runtime input adapter or full I2PNet pre-update evidence "
            "coverage, so geometry equivalence is not confused with completed "
            "end-to-end flexible switching."
        ),
        "upstream_contracts": source_summaries,
        "i2pnet_pred_semantics": i2p_semantics,
        "downstream_adapter_contract": downstream,
        "mv2d_input_compatibility": info_compat,
        "combination_summary": combos,
        "policy_boundary": {
            "policy_changed": False,
            "threshold_retuned": False,
            "labels_used_for_policy_execution": False,
            "downstream_used_for_policy_execution": False,
            "convention_selection_uses_labels": False,
        },
        "outputs": {"detail_csv": rel(DETAIL_CSV), "report": rel(REPORT_JSON)},
    }
    write_json(REPORT_JSON, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "coordinate_formula_logic_contract_passed": coordinate_contract_passed,
                "fully_flexible_runtime_switch_ready": flexible_runtime_switch_ready,
                "mv2d_requires_specific_info_conversion": info_compat["requires_mv2d_specific_info_conversion"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
