#!/usr/bin/env python3
"""Audit whether the current I2PNet cache has CalibGuard-valid candidate semantics."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
DEFAULT_I2PNET_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
DEFAULT_BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_VAL_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_EVAL_SOURCE = DATA_ROOT / "sources" / "I2PNet-keyfiles" / "evaluation_proj.py"
DEFAULT_LOADER_SOURCE = DATA_ROOT / "sources" / "I2PNet-keyfiles" / "src" / "nuscenes_loader_proj_nolidar.py"
DEFAULT_REPORT = ROOT / "outputs" / "stage13_i2pnet_candidate_semantics_audit.json"
DEFAULT_MD = ROOT / "outputs" / "stage13_i2pnet_candidate_semantics_audit.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2pnet-candidates", type=Path, default=DEFAULT_I2PNET_CANDIDATES)
    parser.add_argument("--bevcalib-candidates", type=Path, default=DEFAULT_BEVCALIB_CANDIDATES)
    parser.add_argument("--val-info", type=Path, default=DEFAULT_VAL_INFO)
    parser.add_argument("--eval-source", type=Path, default=DEFAULT_EVAL_SOURCE)
    parser.add_argument("--loader-source", type=Path, default=DEFAULT_LOADER_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def relative_rotation_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(Rotation.from_matrix(relative[:3, :3]).magnitude() * 180.0 / math.pi)


def relative_translation_m(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(np.linalg.norm(relative[:3, 3]))


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(arr.mean()), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(arr.max()), 6),
    }


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_infos(path: Path) -> list[dict[str, Any]]:
    data = pickle.loads(path.read_bytes())
    if isinstance(data, dict):
        return list(data.get("infos", data.get("data_list", [])))
    return list(data)


def lidar_to_cam_from_info(info: dict[str, Any]) -> np.ndarray:
    cam = info["cams"]["CAM_FRONT"]
    sensor_to_lidar = np.eye(4, dtype=np.float64)
    sensor_to_lidar[:3, :3] = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
    sensor_to_lidar[:3, 3] = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64)
    return np.linalg.inv(sensor_to_lidar)


def collect_pair_stats(path: Path) -> tuple[int, dict[str, list[float]]]:
    stats: dict[str, list[float]] = {
        "current_candidate_rot_deg": [],
        "current_candidate_trans_m": [],
        "current_reference_rot_deg": [],
        "current_reference_trans_m": [],
        "candidate_reference_rot_deg": [],
        "candidate_reference_trans_m": [],
    }
    rows = 0
    for row in iter_jsonl(path):
        rows += 1
        current = matrix(row["current_extrinsic"])
        candidate = matrix(row["candidate_extrinsic"])
        reference = matrix(row["reference_extrinsic"])
        stats["current_candidate_rot_deg"].append(relative_rotation_deg(current, candidate))
        stats["current_candidate_trans_m"].append(relative_translation_m(current, candidate))
        stats["current_reference_rot_deg"].append(relative_rotation_deg(current, reference))
        stats["current_reference_trans_m"].append(relative_translation_m(current, reference))
        stats["candidate_reference_rot_deg"].append(relative_rotation_deg(candidate, reference))
        stats["candidate_reference_trans_m"].append(relative_translation_m(candidate, reference))
    return rows, stats


def collect_reference_alignment(path: Path, val_info: Path) -> dict[str, Any]:
    infos = load_infos(val_info)
    rot_values: list[float] = []
    trans_values: list[float] = []
    bad_index_rows = 0
    for row in iter_jsonl(path):
        index = int(row.get("dataset_index", -1))
        if index < 0 or index >= len(infos):
            bad_index_rows += 1
            continue
        reference = matrix(row["reference_extrinsic"])
        lidar_to_cam = lidar_to_cam_from_info(infos[index])
        rot_values.append(relative_rotation_deg(reference, lidar_to_cam))
        trans_values.append(relative_translation_m(reference, lidar_to_cam))
    return {
        "bad_index_rows": bad_index_rows,
        "reference_to_openpcdet_lidar_to_cam_rot_deg": summarize(rot_values),
        "reference_to_openpcdet_lidar_to_cam_trans_m": summarize(trans_values),
        "matches_openpcdet_lidar_to_camera": (
            bad_index_rows == 0
            and bool(rot_values)
            and max(rot_values) < 1e-3
            and max(trans_values) < 1e-3
        ),
    }


def count_thresholds(values: list[float], thresholds: list[float]) -> dict[str, int]:
    arr = np.asarray(values, dtype=np.float64)
    return {f">{threshold:g}": int(np.sum(arr > threshold)) for threshold in thresholds}


def source_semantics(eval_source: Path, loader_source: Path) -> dict[str, Any]:
    eval_text = eval_source.read_text(encoding="utf-8", errors="replace") if eval_source.exists() else ""
    loader_text = loader_source.read_text(encoding="utf-8", errors="replace") if loader_source.exists() else ""
    return {
        "eval_source": rel(eval_source),
        "loader_source": rel(loader_source),
        "prediction_txt_order_is_init_pred_gt": (
            "ex2str(init_extrinsic, i) + ex2str(pred_extrinsic, i) + ex2str(gt_extrinsic, i)"
            in eval_text
        ),
        "loader_uses_artificial_random_transform": (
            "init_extrinsic = np.dot(Pr, Tr)[:3]" in loader_text
            and "Pr = self.generate_random_transform" in loader_text
        ),
        "loader_random_transform_config": {
            "tx_m": 10.0 if "self.tx = 10." in loader_text else None,
            "ty_m": 0.0 if "self.ty = 0." in loader_text else None,
            "tz_m": 10.0 if "self.tz = 10." in loader_text else None,
            "rx_rad": 0.0 if "self.rx = 0." in loader_text else None,
            "ry_rad": "2*pi" if "self.ry = 2. * math.pi" in loader_text else None,
            "rz_rad": 0.0 if "self.rz = 0." in loader_text else None,
        },
        "rot_test_header_is_not_loader_rotation_bound_for_nuscenes": (
            "parser.add_argument('--rot_test'" in eval_text
            and "self.ry = 2. * math.pi" in loader_text
        ),
    }


def main() -> None:
    args = parse_args()
    i2pnet_rows, i2pnet_stats = collect_pair_stats(args.i2pnet_candidates)
    bevcalib_rows, bevcalib_stats = collect_pair_stats(args.bevcalib_candidates)
    reference_alignment = collect_reference_alignment(args.i2pnet_candidates, args.val_info)
    source = source_semantics(args.eval_source, args.loader_source)

    i2pnet_summary = {key: summarize(value) for key, value in i2pnet_stats.items()}
    bevcalib_summary = {key: summarize(value) for key, value in bevcalib_stats.items()}

    i2pnet_cc_rot = i2pnet_stats["current_candidate_rot_deg"]
    i2pnet_cc_trans = i2pnet_stats["current_candidate_trans_m"]
    bevcalib_cc_rot_p95 = float(np.percentile(bevcalib_stats["current_candidate_rot_deg"], 95))
    bevcalib_cc_trans_p95 = float(np.percentile(bevcalib_stats["current_candidate_trans_m"], 95))
    current_candidate_median_rot_ratio = (
        float(np.median(i2pnet_cc_rot)) / float(np.median(bevcalib_stats["current_candidate_rot_deg"]))
    )
    current_candidate_median_trans_ratio = (
        float(np.median(i2pnet_cc_trans)) / float(np.median(bevcalib_stats["current_candidate_trans_m"]))
    )

    i2pnet_current_is_artificial_benchmark_input = (
        source["prediction_txt_order_is_init_pred_gt"]
        and source["loader_uses_artificial_random_transform"]
        and float(np.median(i2pnet_cc_rot)) > 10.0
        and float(np.median(i2pnet_cc_trans)) > 1.0
    )
    i2pnet_reference_aligned = bool(reference_alignment["matches_openpcdet_lidar_to_camera"])
    i2pnet_prediction_near_reference = (
        i2pnet_summary["candidate_reference_rot_deg"]["median"] is not None
        and float(i2pnet_summary["candidate_reference_rot_deg"]["median"]) < 1.0
        and float(i2pnet_summary["candidate_reference_trans_m"]["median"]) < 2.0
    )
    calibguard_current_candidate_semantics_valid = not i2pnet_current_is_artificial_benchmark_input

    result = {
        "schema_version": "calibguard.stage13_i2pnet_candidate_semantics_audit.v1",
        "ready": True,
        "inputs": {
            "i2pnet_candidates": str(args.i2pnet_candidates),
            "bevcalib_candidates": str(args.bevcalib_candidates),
            "val_info": str(args.val_info),
            "eval_source": rel(args.eval_source),
            "loader_source": rel(args.loader_source),
        },
        "source_semantics": source,
        "reference_alignment": reference_alignment,
        "candidate_magnitude_summary": {
            "bevcalib_rows": bevcalib_rows,
            "i2pnet_rows": i2pnet_rows,
            "bevcalib": bevcalib_summary,
            "i2pnet": i2pnet_summary,
            "i2pnet_rows_above_bevcalib_current_candidate_p95": {
                "rotation": int(np.sum(np.asarray(i2pnet_cc_rot) > bevcalib_cc_rot_p95)),
                "translation": int(np.sum(np.asarray(i2pnet_cc_trans) > bevcalib_cc_trans_p95)),
            },
            "i2pnet_current_candidate_threshold_counts": {
                "rotation_deg": count_thresholds(i2pnet_cc_rot, [1.0, 5.0, 10.0, 45.0, 90.0]),
                "translation_m": count_thresholds(i2pnet_cc_trans, [0.15, 0.5, 1.0, 5.0, 10.0]),
            },
            "median_ratio_i2pnet_over_bevcalib": {
                "current_candidate_rotation": round(current_candidate_median_rot_ratio, 3),
                "current_candidate_translation": round(current_candidate_median_trans_ratio, 3),
            },
        },
        "diagnosis": {
            "i2pnet_reference_matches_openpcdet_calibration": i2pnet_reference_aligned,
            "i2pnet_prediction_txt_order_verified_as_init_pred_gt": bool(
                source["prediction_txt_order_is_init_pred_gt"]
            ),
            "i2pnet_current_is_artificial_benchmark_init": i2pnet_current_is_artificial_benchmark_input,
            "i2pnet_prediction_near_reference_in_its_own_task": i2pnet_prediction_near_reference,
            "calibguard_current_candidate_semantics_valid": calibguard_current_candidate_semantics_valid,
            "model_failure_supported_by_this_audit": False,
            "calibguard_method_generalization_failure_supported_by_this_audit": False,
            "primary_blocker": "i2pnet_cache_uses_artificial_decalibration_init_as_calibguard_current",
            "research_judgment": (
                "The current I2PNet cache is valid for the I2PNet recovery benchmark, but it is not "
                "a clean CalibGuard cross-source candidate cache. Its current_extrinsic is the "
                "artificially perturbed init pose, not a BEVCalib-like online current pose."
            ),
        },
        "status_note": (
            "rebuild_i2pnet_candidate_cache_with_calibguard_current_semantics_before_transfer"
        ),
        "claim_boundary": {
            "do_not_claim_i2pnet_model_is_broken": True,
            "do_not_claim_calibguard_method_generalization_failure_from_this_cache": True,
            "do_not_claim_cross_source_transfer_supported": True,
            "current_cache_can_only_support_i2pnet_recovery_benchmark_analysis": True,
        },
        "outputs": {
            "report": rel(args.output),
            "markdown": rel(args.markdown),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown.write_text(
        "\n".join(
            [
                "# Stage 13 I2PNet candidate semantics audit",
                "",
                "## Judgment",
                "",
                "The current I2PNet candidate cache is not a clean CalibGuard cross-source transfer input. It is an I2PNet recovery-benchmark export where the first matrix is an artificial init pose.",
                "",
                "## Key evidence",
                "",
                f"- Prediction file order verified as init / predicted / ground truth: {source['prediction_txt_order_is_init_pred_gt']}.",
                f"- I2PNet loader artificial transform: tx={source['loader_random_transform_config']['tx_m']}m, tz={source['loader_random_transform_config']['tz_m']}m, ry={source['loader_random_transform_config']['ry_rad']}.",
                f"- Reference matches OpenPCDet CAM_FRONT lidar_to_camera: {i2pnet_reference_aligned}.",
                f"- BEVCalib current-candidate median: {bevcalib_summary['current_candidate_rot_deg']['median']} deg, {bevcalib_summary['current_candidate_trans_m']['median']} m.",
                f"- I2PNet current-candidate median: {i2pnet_summary['current_candidate_rot_deg']['median']} deg, {i2pnet_summary['current_candidate_trans_m']['median']} m.",
                f"- I2PNet predicted-reference median: {i2pnet_summary['candidate_reference_rot_deg']['median']} deg, {i2pnet_summary['candidate_reference_trans_m']['median']} m.",
                "",
                "## Boundary",
                "",
                "- This audit does not support saying the I2PNet model is broken.",
                "- This audit does not support saying CalibGuard has failed to generalize.",
                "- Rebuild the I2PNet candidate cache with CalibGuard current/candidate semantics before rerunning frozen transfer.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ready": True,
                "calibguard_current_candidate_semantics_valid": calibguard_current_candidate_semantics_valid,
                "primary_blocker": result["diagnosis"]["primary_blocker"],
                "state_marker": result["status_note"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
