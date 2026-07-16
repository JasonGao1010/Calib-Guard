#!/usr/bin/env python3
"""Build the universal common-input upstream pool protocol.

Stage18G fixes the upstream comparison target pool to the full BEVCalib-natural
nuScenes trainval input set. It audits upstream coverage against that fixed pool
without changing policy, thresholds, or Stage10.12 main-table results.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUTS = ROOT / "outputs"

TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
I2PNET_NATURAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"
UNICALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "unicalib_candidates_nuscenes_trainval.jsonl"

POOL_MANIFEST_CSV = OUTPUTS / "stage18g_universal_upstream_pool_manifest.csv"
COVERAGE_AUDIT_CSV = OUTPUTS / "stage18g_upstream_pool_coverage_audit.csv"
MISSING_SAMPLES_CSV = OUTPUTS / "stage18g_upstream_pool_missing_samples.csv"
COMMON_INPUT_CANDIDATES_CSV = OUTPUTS / "stage18g_common_input_candidate_manifest.csv"
REPORT_JSON = OUTPUTS / "stage18g_universal_common_input_protocol_report.json"

REPORT_SCHEMA_VERSION = "calibguard.stage18g_universal_common_input_protocol.v1"
TARGET_SAMPLE_COUNT = 34149
CANDIDATE_PER_SAMPLE_MAIN = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-info", type=Path, default=TRAIN_INFO)
    parser.add_argument("--val-info", type=Path, default=VAL_INFO)
    parser.add_argument("--bevcalib-candidates", type=Path, default=BEVCALIB_CANDIDATES)
    parser.add_argument("--i2pnet-natural-candidates", type=Path, default=I2PNET_NATURAL_CANDIDATES)
    parser.add_argument("--unicalib-candidates", type=Path, default=UNICALIB_CANDIDATES)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full target pool")
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_infos(path: Path, split: str) -> list[dict[str, Any]]:
    obj = pickle.loads(path.read_bytes())
    infos = obj.get("infos", obj.get("data_list", [])) if isinstance(obj, dict) else obj
    rows: list[dict[str, Any]] = []
    for index, info in enumerate(infos):
        if isinstance(info, dict) and info.get("token"):
            row = dict(info)
            row["_split"] = split
            row["_split_index"] = index
            rows.append(row)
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


def se3_valid(value: Any) -> bool:
    try:
        transform = matrix(value)
    except Exception:  # noqa: BLE001 - audit reports invalid rows by count.
        return False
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


def seed_rank(candidate_id: str) -> tuple[int, str]:
    match = re.search(r"seed(\d+)", candidate_id)
    if match:
        return int(match.group(1)), candidate_id
    match = re.search(r"idx(\d+)", candidate_id)
    if match:
        return int(match.group(1)), candidate_id
    return 10**9, candidate_id


def load_candidates(path: Path) -> tuple[dict[str, list[dict[str, Any]]], int]:
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows = 0
    for row in iter_jsonl(path) or []:
        token = sample_token(row)
        if not token:
            continue
        rows += 1
        by_sample[token].append(row)
    for token in by_sample:
        by_sample[token].sort(key=lambda item: seed_rank(str(item.get("candidate_id") or "")))
    return by_sample, rows


def pool_rows(infos: list[dict[str, Any]], max_samples: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    info_by_token: dict[str, dict[str, Any]] = {}
    for target_index, info in enumerate(infos):
        if max_samples and target_index >= max_samples:
            break
        token = str(info["token"])
        cam = info.get("cams", {}).get("CAM_FRONT", {})
        t_base = lidar_to_cam_from_info(info)
        k = cam_intrinsic(info)
        image_path = cam.get("data_path") or info.get("cam_front_path") or ""
        lidar_path = info.get("lidar_path") or ""
        timestamp = cam.get("timestamp") or info.get("timestamp")
        rows.append(
            {
                "schema_version": "calibguard.stage18g_universal_pool_manifest.v1",
                "target_index": target_index,
                "split": info.get("_split"),
                "split_index": info.get("_split_index"),
                "sample_token": token,
                "camera": "CAM_FRONT",
                "lidar": "LIDAR_TOP",
                "image_path": image_path,
                "lidar_path": lidar_path,
                "timestamp": timestamp,
                "K": matrix_json(k),
                "T_base": matrix_json(t_base),
            }
        )
        info_by_token[token] = info
    return rows, info_by_token


def candidate_payload(
    *,
    pool_row: dict[str, Any],
    upstream_source: str,
    protocol: str,
    candidate: dict[str, Any],
    native_candidate_count_for_sample: int,
) -> dict[str, Any]:
    t_base = json.loads(pool_row["T_base"])
    t_prop = candidate.get("T_prop") or candidate.get("candidate_extrinsic")
    t_ref = candidate.get("T_ref") or candidate.get("reference_extrinsic")
    policy_view = {
        "sample_token": pool_row["sample_token"],
        "upstream_source": upstream_source,
        "protocol": protocol,
        "T_base": t_base,
        "T_prop": t_prop,
    }
    return {
        "schema_version": "calibguard.stage18g_common_input_candidate.v1",
        "sample_token": pool_row["sample_token"],
        "target_index": pool_row["target_index"],
        "camera": pool_row["camera"],
        "image_path": pool_row["image_path"],
        "lidar_path": pool_row["lidar_path"],
        "timestamp": pool_row["timestamp"],
        "K": pool_row["K"],
        "T_base": pool_row["T_base"],
        "upstream_source": upstream_source,
        "protocol": protocol,
        "candidate_rank": 0,
        "candidate_id": candidate.get("candidate_id", ""),
        "native_candidate_count_for_sample": native_candidate_count_for_sample,
        "native_supplement_only_candidates_for_sample": max(0, native_candidate_count_for_sample - 1),
        "T_prop": matrix_json(t_prop),
        "T_ref": matrix_json(t_ref),
        "candidate_valid_SE3": se3_valid(t_prop),
        "reference_used_for_policy_execution": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "policy_input_leakage_keys": ";".join(find_forbidden_prewriteback_keys(policy_view)),
    }


def coverage_row(
    *,
    upstream_source: str,
    protocol: str,
    candidate_path: Path,
    target_tokens: set[str],
    by_sample: dict[str, list[dict[str, Any]]],
    native_rows: int,
) -> tuple[dict[str, Any], list[str]]:
    covered = set(by_sample) & target_tokens
    missing = sorted(target_tokens - covered)
    if len(covered) == len(target_tokens):
        level = "U3_full_common_input_ready"
    elif covered:
        level = "U2_partial_common_input_ready"
    elif candidate_path.exists():
        level = "U1_adapter_only"
    else:
        level = "U0_blocker"
    native_supplement = sum(
        max(0, len(by_sample.get(token, [])) - CANDIDATE_PER_SAMPLE_MAIN)
        for token in target_tokens
    )
    return (
        {
            "schema_version": "calibguard.stage18g_upstream_coverage.v1",
            "upstream_source": upstream_source,
            "protocol": protocol,
            "candidate_manifest": str(candidate_path),
            "candidate_manifest_exists": candidate_path.exists(),
            "target_samples": len(target_tokens),
            "covered_samples": len(covered),
            "missing_samples": len(missing),
            "native_candidate_rows": native_rows,
            "common_input_main_candidates": len(covered) * CANDIDATE_PER_SAMPLE_MAIN,
            "candidate_per_sample_main": CANDIDATE_PER_SAMPLE_MAIN,
            "native_supplement_only_candidates": native_supplement,
            "admission_level": level,
        },
        missing,
    )


def main() -> None:
    args = parse_args()
    infos = read_infos(args.train_info, "train") + read_infos(args.val_info, "val")
    pool, _ = pool_rows(infos, args.max_samples)
    target_tokens = {row["sample_token"] for row in pool}

    upstreams = [
        ("BEVCalib", "BEVCalib-natural", args.bevcalib_candidates),
        ("I2PNet", "I2PNet-natural", args.i2pnet_natural_candidates),
        ("UniCalib", "UniCalib-natural", args.unicalib_candidates),
    ]
    loaded: dict[str, dict[str, list[dict[str, Any]]]] = {}
    native_counts: dict[str, int] = {}
    coverage_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    full_ready: list[str] = []
    partial_ready: list[str] = []

    for upstream_source, protocol, path in upstreams:
        by_sample, native_rows = load_candidates(path)
        loaded[protocol] = by_sample
        native_counts[protocol] = native_rows
        coverage, missing = coverage_row(
            upstream_source=upstream_source,
            protocol=protocol,
            candidate_path=path,
            target_tokens=target_tokens,
            by_sample=by_sample,
            native_rows=native_rows,
        )
        coverage_rows.append(coverage)
        if coverage["admission_level"] == "U3_full_common_input_ready":
            full_ready.append(protocol)
        elif coverage["admission_level"] == "U2_partial_common_input_ready":
            partial_ready.append(protocol)
        for token in missing:
            missing_rows.append(
                {
                    "schema_version": "calibguard.stage18g_missing_sample.v1",
                    "upstream_source": upstream_source,
                    "protocol": protocol,
                    "sample_token": token,
                    "reason": "no_rank0_T_prop_for_target_pool_sample",
                }
            )

    common_candidate_rows: list[dict[str, Any]] = []
    for row in pool:
        token = row["sample_token"]
        for upstream_source, protocol, _ in upstreams:
            candidates = loaded[protocol].get(token, [])
            if candidates:
                common_candidate_rows.append(
                    candidate_payload(
                        pool_row=row,
                        upstream_source=upstream_source,
                        protocol=protocol,
                        candidate=candidates[0],
                        native_candidate_count_for_sample=len(candidates),
                    )
                )

    pairwise_tokens = sorted(set(loaded["BEVCalib-natural"]) & set(loaded["I2PNet-natural"]) & target_tokens)
    native_supplement_total = sum(int(row["native_supplement_only_candidates"]) for row in coverage_rows)
    target_size_ok = len(pool) == (args.max_samples or TARGET_SAMPLE_COUNT)
    pairwise_full_ready = (
        (coverage_rows[0].get("admission_level") == "U3_full_common_input_ready")
        and (coverage_rows[1].get("admission_level") == "U3_full_common_input_ready")
    )
    leakage_rows = sum(1 for row in common_candidate_rows if row["policy_input_leakage_keys"])
    invalid_rows = sum(1 for row in common_candidate_rows if not row["candidate_valid_SE3"])

    write_csv(POOL_MANIFEST_CSV, pool)
    write_csv(COVERAGE_AUDIT_CSV, coverage_rows)
    write_csv(MISSING_SAMPLES_CSV, missing_rows)
    write_csv(COMMON_INPUT_CANDIDATES_CSV, common_candidate_rows)

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "ready": target_size_ok and leakage_rows == 0 and invalid_rows == 0,
        "stage": "stage18g_universal_common_input_protocol",
        "target_common_input_pool": len(pool),
        "target_common_input_pool_expected": TARGET_SAMPLE_COUNT,
        "target_pool_fixed_to_bevcalib_natural_trainval": True,
        "camera": "CAM_FRONT",
        "lidar": "LIDAR_TOP",
        "candidate_per_sample_main": CANDIDATE_PER_SAMPLE_MAIN,
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_12_main_table_changed": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "reference_used_for_policy_execution": False,
        "full_common_input_comparison_ready": pairwise_full_ready,
        "current_executable_pool": len(pairwise_tokens),
        "current_executable_pool_definition": "intersection of BEVCalib-natural and I2PNet-natural over the fixed 34149 target pool",
        "full_ready_upstreams": full_ready,
        "partial_ready_upstreams": partial_ready,
        "native_supplement_only_candidates": native_supplement_total,
        "coverage": coverage_rows,
        "common_input_main_candidate_rows": len(common_candidate_rows),
        "pairwise_bevcalib_i2pnet_rows_now": len(pairwise_tokens) * 2,
        "blocked_full_pool_reason": (
            "I2PNet-natural does not yet cover the full 34149-sample target pool"
            if "I2PNet-natural" in partial_ready
            else ""
        ),
        "claim_boundary": {
            "target_pool_not_reduced_to_current_second_upstream": True,
            "i2pnet_trainval_pool_requires_real_T_prop_materialization": True,
            "i2pnet_U3_pool_ready_is_not_zero_shot_transfer_success": True,
            "full_upstream_generalization_requires_U3_full_common_input_ready": True,
            "rank0_only_in_common_input_main": True,
            "native_extra_candidates_are_supplement_only": True,
            "no_candidate_duplication_or_perturbation_to_fill_pool": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_12_main_table_changed": False,
        },
        "audit": {
            "target_size_ok": target_size_ok,
            "policy_input_leakage_rows": leakage_rows,
            "invalid_candidate_SE3_rows": invalid_rows,
            "missing_sample_rows": len(missing_rows),
        },
        "outputs": {
            "universal_pool_manifest": rel(POOL_MANIFEST_CSV),
            "upstream_pool_coverage_audit": rel(COVERAGE_AUDIT_CSV),
            "upstream_pool_missing_samples": rel(MISSING_SAMPLES_CSV),
            "common_input_candidate_manifest": rel(COMMON_INPUT_CANDIDATES_CSV),
            "protocol_report": rel(REPORT_JSON),
        },
    }
    write_json(REPORT_JSON, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage": report["stage"],
                "target_common_input_pool": report["target_common_input_pool"],
                "full_common_input_comparison_ready": report["full_common_input_comparison_ready"],
                "current_executable_pool": report["current_executable_pool"],
                "coverage": coverage_rows,
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
