#!/usr/bin/env python3
"""Stage21-D read-only evidence utilization inventory.

This audit inventories whether CalibGuard already has each allowed
pre-writeback evidence surface, whether the surface is complete, and whether
the current representation compresses native evidence into summaries. It does
not execute a policy, tune a threshold, or add accept rows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"

STAGE10_LOCK_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_LOCKED_CANDIDATES = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE18I_REPORT = OUTPUTS / "stage18i_i2pnet_natural_transfer_report.json"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE21A_REPORT = OUTPUTS / "stage21a_certificate_compiler_report.json"
STAGE21B_REPORT = OUTPUTS / "stage21b_token_evidence_head_report.json"
STAGE21B_TOKEN_MANIFEST = OUTPUTS / "stage21b_token_manifest.jsonl"
STAGE21C_REPORT = OUTPUTS / "stage21c_clause_veto_induction_report.json"
STAGE10_DENSE_TOKEN_REPORT = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json"
STAGE10_DENSE_TOKEN_SET = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"
STAGE18I_DENSE_TOKEN_REPORT = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset_report.json"
STAGE18I_DENSE_TOKEN_SET = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset.jsonl"
STAGE10_MULTICAM_CACHE = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
STAGE18I_MULTICAM_CACHE = OUTPUTS / "stage18i_i2pnet_natural_multicam_semantic_cache.jsonl"
STAGE8_TEMPORAL = OUTPUTS / "stage8_temporal_window_freeze_audit.json"
STAGE9_LONGER_TEMPORAL = OUTPUTS / "stage9_longer_window_temporal_accumulation_audit.json"
STAGE9_V4_MULTISWEEP = OUTPUTS / "stage9_v4_multisweep_3d_occupancy_evidence_audit.json"
STAGE10_22_ABLATION = OUTPUTS / "stage10_22_certificate_ablation_report.json"
STAGE18G_COMMON_INPUT = OUTPUTS / "stage18g_common_input_candidate_manifest.csv"
STAGE20B_REPORT = OUTPUTS / "stage20b_second_downstream_screening_report.json"
STAGE20C0_REPORT = OUTPUTS / "stage20c0_pointpainting_detector_consumer_report.json"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

REPORT = OUTPUTS / "stage21d_evidence_utilization_report.json"
INVENTORY_CSV = OUTPUTS / "stage21d_evidence_utilization_inventory.csv"
PRIORITY_CSV = OUTPUTS / "stage21d_gap_priority_table.csv"
MISSING_TOKEN_CSV = OUTPUTS / "stage21d_missing_token_label_breakdown.csv"
CAMERA_SWEEP_CSV = OUTPUTS / "stage21d_camera_sweep_coverage.csv"
AUDIT_MD = OUTPUTS / "stage21d_evidence_utilization_audit.md"

STAGE = "stage21d_evidence_utilization_inventory"
EXPECTED_STAGE10_ROWS = 68_298
EXPECTED_STAGE10_ACCEPT = {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk": 0}
EXPECTED_I2PNET_ROWS = 34_149
EXPECTED_GAP_TYPES = {
    "coverage_gap",
    "compression_gap",
    "protocol_gap",
    "already_tested_negative",
    "future_pilot_candidate",
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_first_jsonl(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                return json.loads(line)
    return {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(round_tree(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits)


def pct(numer: int, denom: int) -> float:
    return round(float(numer) / float(denom), 6) if denom else 0.0


def round_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: round_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_tree(item) for item in value]
    if isinstance(value, float):
        return round_float(value)
    return value


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    if text in {"beneficial", "harmful", "no_risk_change"}:
        return text
    return "missing"


def final_action_from_bucket(bucket: str) -> str:
    if bucket == "R0_safe_accept":
        return "accept"
    if bucket == "reject_diagnostic":
        return "reject"
    return "defer"


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def token_manifest_summary() -> dict[str, Any]:
    counts: Counter[tuple[str, bool]] = Counter()
    missing_ids: dict[str, set[str]] = defaultdict(set)
    with STAGE21B_TOKEN_MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = str(row.get("source") or "unknown")
            available = bool(row.get("token_available"))
            counts[(source, available)] += 1
            if not available and row.get("candidate_id"):
                missing_ids[source].add(str(row["candidate_id"]))
    by_source: dict[str, dict[str, int]] = {}
    for source in sorted({source for source, _ in counts}):
        available = int(counts[(source, True)])
        missing = int(counts[(source, False)])
        by_source[source] = {
            "policy_rows": available + missing,
            "token_rows_available": available,
            "missing_token_rows": missing,
        }
    return {"by_source": by_source, "missing_ids": missing_ids}


def missing_breakdown_from_locked(missing_ids: set[str], source: str) -> tuple[list[dict[str, Any]], int]:
    groups: Counter[tuple[str, str, str]] = Counter()
    found = 0
    with STAGE10_LOCKED_CANDIDATES.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id not in missing_ids:
                continue
            found += 1
            bucket = str(row.get("bucket") or "missing_bucket")
            label = normalize_label(row.get("offline_label"))
            action = str(row.get("action") or final_action_from_bucket(bucket))
            groups[(bucket, label, action)] += 1
    rows = grouped_missing_rows(source, groups, len(missing_ids), found)
    return rows, found


def missing_breakdown_from_i2pnet_policy(missing_ids: set[str], source: str) -> tuple[list[dict[str, Any]], int]:
    groups: Counter[tuple[str, str, str]] = Counter()
    found = 0
    table = read_json(STAGE18I_POLICY_TABLE)
    for row in table.get("rows") or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in missing_ids:
            continue
        found += 1
        bucket = str(row.get("stage10_9_policy_bucket") or "missing_bucket")
        label = normalize_label(row.get("R0_label_for_audit"))
        action = final_action_from_bucket(bucket)
        groups[(bucket, label, action)] += 1
    rows = grouped_missing_rows(source, groups, len(missing_ids), found)
    return rows, found


def grouped_missing_rows(
    source: str,
    groups: Counter[tuple[str, str, str]],
    source_missing_total: int,
    found: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (bucket, label, action), count in sorted(groups.items()):
        rows.append(
            {
                "source": source,
                "bucket": bucket,
                "offline_label": label,
                "action": action,
                "missing_token_rows": int(count),
                "source_missing_token_rows": int(source_missing_total),
                "share_of_source_missing": pct(int(count), source_missing_total),
                "join_found_rows": int(found),
                "join_missing_rows": int(source_missing_total - found),
            }
        )
    if source_missing_total != found:
        rows.append(
            {
                "source": source,
                "bucket": "missing_join",
                "offline_label": "missing",
                "action": "missing",
                "missing_token_rows": int(source_missing_total - found),
                "source_missing_token_rows": int(source_missing_total),
                "share_of_source_missing": pct(int(source_missing_total - found), source_missing_total),
                "join_found_rows": int(found),
                "join_missing_rows": int(source_missing_total - found),
            }
        )
    return rows


def summarize_multicam_cache(path: Path, source: str) -> dict[str, Any]:
    camera_counts: Counter[str] = Counter()
    used_sweeps: Counter[str] = Counter()
    shape_counts: Counter[str] = Counter()
    candidates: set[str] = set()
    samples: set[str] = set()
    rows = 0
    readable_rows = 0
    cache_ready_rows = 0
    usable_rows = 0
    projected_points_total = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            candidates.add(str(row.get("candidate_id") or ""))
            samples.add(str(row.get("sample_token") or ""))
            camera_counts[str(row.get("camera") or "unknown")] += 1
            if row.get("image_readable"):
                readable_rows += 1
            if row.get("cache_ready"):
                cache_ready_rows += 1
            if row.get("usable_projected_semantics"):
                usable_rows += 1
            shape = row.get("image_shape") or {}
            shape_counts[f"{shape.get('height')}x{shape.get('width')}"] += 1
            projection = row.get("projection") or {}
            used_sweeps[str(projection.get("used_sweeps"))] += 1
            try:
                projected_points_total += int(projection.get("candidate_projected_points") or 0)
            except (TypeError, ValueError):
                pass
    candidate_count = len({item for item in candidates if item})
    return {
        "source": source,
        "rows": rows,
        "unique_candidates": candidate_count,
        "unique_samples": len({item for item in samples if item}),
        "camera_counts": dict(sorted(camera_counts.items())),
        "used_sweeps_counts": dict(sorted(used_sweeps.items())),
        "image_shape_counts": dict(shape_counts.most_common(5)),
        "image_readable_rows": readable_rows,
        "cache_ready_rows": cache_ready_rows,
        "usable_projected_semantics_rows": usable_rows,
        "mean_candidate_projected_points": round_float(projected_points_total / rows if rows else 0.0),
        "expected_camera_rows_for_five_nonfront": candidate_count * 5,
        "complete_five_nonfront_rows": rows == candidate_count * 5 if candidate_count else False,
    }


def summarize_candidate_rank_manifest() -> dict[str, Any]:
    source_counts: Counter[str] = Counter()
    rank_counts: Counter[tuple[str, str]] = Counter()
    native_counts: Counter[tuple[str, str]] = Counter()
    native_supplement_counts: Counter[tuple[str, str]] = Counter()
    samples_by_source: dict[str, set[str]] = defaultdict(set)
    with STAGE18G_COMMON_INPUT.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            source = str(row.get("protocol") or row.get("upstream_source") or "unknown")
            source_counts[source] += 1
            samples_by_source[source].add(str(row.get("sample_token") or ""))
            rank_counts[(source, str(row.get("candidate_rank") or ""))] += 1
            native_counts[(source, str(row.get("native_candidate_count_for_sample") or ""))] += 1
            native_supplement_counts[
                (source, str(row.get("native_supplement_only_candidates_for_sample") or ""))
            ] += 1
    return {
        "source_rows": dict(sorted(source_counts.items())),
        "unique_samples": {source: len(tokens) for source, tokens in samples_by_source.items()},
        "rank_counts": {f"{source}|rank={rank}": count for (source, rank), count in sorted(rank_counts.items())},
        "native_candidate_count_for_sample": {
            f"{source}|native={native}": count for (source, native), count in sorted(native_counts.items())
        },
        "native_supplement_only_candidates_for_sample": {
            f"{source}|supplement_only={native}": count
            for (source, native), count in sorted(native_supplement_counts.items())
        },
    }


def summarize_lidar_raw_fields() -> dict[str, Any]:
    info_summaries = []
    first_info: dict[str, Any] | None = None
    for path, split in ((TRAIN_INFO, "train"), (VAL_INFO, "val")):
        if not path.exists():
            info_summaries.append({"split": split, "path": str(path), "exists": False})
            continue
        with path.open("rb") as handle:
            infos = pickle.load(handle)
        if infos and first_info is None:
            first_info = infos[0]
        first = infos[0] if infos else {}
        info_summaries.append(
            {
                "split": split,
                "path": str(path),
                "exists": True,
                "info_rows": len(infos),
                "sweep_refs_in_first_row": len(first.get("sweeps") or []),
                "camera_count_in_first_row": len(first.get("cams") or {}),
                "has_time_lag": bool((first.get("sweeps") or [{}])[0].get("time_lag") is not None)
                if first.get("sweeps")
                else False,
                "has_transform_matrix": bool((first.get("sweeps") or [{}])[0].get("transform_matrix") is not None)
                if first.get("sweeps")
                else False,
            }
        )
        del infos
    raw_point_summary: dict[str, Any] = {"exists": False}
    if first_info:
        lidar_rel = str(first_info.get("lidar_path") or "")
        lidar_path = NUSCENES_ROOT / lidar_rel
        raw_point_summary = {
            "path": str(lidar_path),
            "exists": lidar_path.exists(),
            "feature_interpretation": "x,y,z,intensity,ring",
        }
        if lidar_path.exists():
            byte_size = lidar_path.stat().st_size
            float_count = byte_size // 4
            point_dim = 5 if float_count % 5 == 0 else None
            raw_point_summary.update(
                {
                    "byte_size": byte_size,
                    "float_count": float_count,
                    "point_dim": point_dim,
                    "point_count_if_dim5": float_count // 5 if point_dim == 5 else None,
                }
            )
    return {"infos": info_summaries, "raw_point_sample": raw_point_summary}


def make_camera_sweep_rows(
    token_summary: dict[str, Any],
    dense_reports: dict[str, dict[str, Any]],
    multicam_summaries: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in ("BEVCalib-natural", "I2PNet-natural"):
        token_counts = token_summary["by_source"].get(source, {})
        dense = dense_reports.get(source, {})
        rows.append(
            {
                "source": source,
                "evidence_surface": "CAM_FRONT_dense_token_set",
                "camera_scope": "CAM_FRONT",
                "policy_rows": token_counts.get("policy_rows", 0),
                "candidate_rows_with_surface": token_counts.get("token_rows_available", 0),
                "candidate_coverage_fraction": pct(
                    int(token_counts.get("token_rows_available", 0) or 0),
                    int(token_counts.get("policy_rows", 0) or 0),
                ),
                "camera_rows": "",
                "expected_camera_rows": "",
                "used_sweeps_10_rows": "",
                "used_sweeps_1_rows": "",
                "used_sweeps_other_rows": "",
                "image_shape_counts": "",
                "camera_counts": json_cell({"CAM_FRONT": token_counts.get("token_rows_available", 0)}),
                "token_count_stats": json_cell(dense.get("token_count_stats") or {}),
                "note": "Dense token report logs max-sweeps input and token coverage, not per-row sweep fallback counts.",
            }
        )
        multi = multicam_summaries.get(source, {})
        used = multi.get("used_sweeps_counts") or {}
        used_10 = int(used.get("10", 0) or 0)
        used_1 = int(used.get("1", 0) or 0)
        used_other = int(sum(int(v) for k, v in used.items() if k not in {"10", "1"}))
        rows.append(
            {
                "source": source,
                "evidence_surface": "nonfront_multicam_semantic_cache",
                "camera_scope": "five_nonfront_cameras",
                "policy_rows": token_counts.get("policy_rows", 0),
                "candidate_rows_with_surface": multi.get("unique_candidates", 0),
                "candidate_coverage_fraction": pct(
                    int(multi.get("unique_candidates", 0) or 0),
                    int(token_counts.get("policy_rows", 0) or 0),
                ),
                "camera_rows": multi.get("rows", 0),
                "expected_camera_rows": multi.get("expected_camera_rows_for_five_nonfront", 0),
                "used_sweeps_10_rows": used_10,
                "used_sweeps_1_rows": used_1,
                "used_sweeps_other_rows": used_other,
                "image_shape_counts": json_cell(multi.get("image_shape_counts") or {}),
                "camera_counts": json_cell(multi.get("camera_counts") or {}),
                "token_count_stats": "",
                "note": "CAM_FRONT is handled by dense tokens; this cache stores the five non-front cameras.",
            }
        )
    return rows


def make_priority_rows() -> list[dict[str, Any]]:
    definitions = [
        (
            1,
            "token-missing label/bucket breakdown",
            "token coverage",
            "coverage_gap",
            "Known missing token rows can be joined to labels and buckets without rerunning downstream.",
            "diagnostic only; no accept promotion",
        ),
        (
            2,
            "full-res/full-point pilot on bounded sample",
            "native image and raw point evidence",
            "future_pilot_candidate",
            "Current token sets are top-k summaries over native images and points.",
            "bounded sample only; no policy retuning",
        ),
        (
            3,
            "temporal/multi-sweep full-pool coverage stratification",
            "temporal and sweep evidence",
            "coverage_gap",
            "Stage8 proves window availability, while existing longer-window probes are small and mixed.",
            "coverage and stratification only",
        ),
        (
            4,
            "all-camera conflict and support attribution",
            "multi-camera evidence",
            "compression_gap",
            "Five non-front cameras are cached, but conflict/support is compressed into candidate-level features.",
            "attribution only; no camera-only safety claim",
        ),
        (
            5,
            "semantic boundary/confidence enrichment",
            "semantic evidence",
            "compression_gap",
            "Boundary and confidence margins exist, but full semantic logits or instance masks are not current execution features.",
            "pre-writeback feature audit only",
        ),
        (
            6,
            "LiDAR intensity/ring/timestamp/depth-bin enrichment",
            "raw LiDAR evidence",
            "compression_gap",
            "Raw files carry intensity/ring and sweep timing, while current tokens mainly keep depth/time/sweep summaries.",
            "feature audit only",
        ),
        (
            7,
            "candidate top-m supplement only",
            "candidate rank evidence",
            "protocol_gap",
            "Common-input comparison is rank0-only although native manifests record two candidates per sample.",
            "supplement only; no label-based selection",
        ),
        (
            8,
            "second downstream only after D2 readiness",
            "downstream generalization evidence",
            "protocol_gap",
            "Stage20-B/C0 remains below detection-output sensitivity readiness.",
            "blocked until D2 output sensitivity exists",
        ),
    ]
    return [
        {
            "priority_rank": rank,
            "action_label": label,
            "evidence_axis": axis,
            "gap_type": gap_type,
            "rationale": rationale,
            "execution_boundary": boundary,
        }
        for rank, label, axis, gap_type, rationale, boundary in definitions
    ]


def inventory_row(
    axis: str,
    source: str,
    surface: str,
    total_rows: int | str,
    available_rows: int | str,
    gap_type: str,
    utilization_status: str,
    current_use: str,
    evidence_detail: dict[str, Any] | str,
) -> dict[str, Any]:
    assert gap_type in EXPECTED_GAP_TYPES, gap_type
    total_int = int(total_rows) if isinstance(total_rows, int) else 0
    avail_int = int(available_rows) if isinstance(available_rows, int) else 0
    return {
        "axis": axis,
        "source": source,
        "evidence_surface": surface,
        "total_rows": total_rows,
        "available_rows": available_rows,
        "coverage_fraction": pct(avail_int, total_int) if total_int else "",
        "gap_type": gap_type,
        "utilization_status": utilization_status,
        "current_use": current_use,
        "evidence_detail": json_cell(evidence_detail) if isinstance(evidence_detail, dict) else evidence_detail,
    }


def build_inventory_rows(
    token_summary: dict[str, Any],
    dense_reports: dict[str, dict[str, Any]],
    multicam_summaries: dict[str, dict[str, Any]],
    temporal: dict[str, Any],
    longer_temporal: dict[str, Any],
    multisweep: dict[str, Any],
    ablation: dict[str, Any],
    rank_summary: dict[str, Any],
    lidar: dict[str, Any],
    stage18i: dict[str, Any],
    stage20b: dict[str, Any],
    stage20c0: dict[str, Any],
    dense_first_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in ("BEVCalib-natural", "I2PNet-natural"):
        token = token_summary["by_source"].get(source, {})
        rows.append(
            inventory_row(
                "token coverage",
                source,
                "CAM_FRONT dense token rows",
                int(token.get("policy_rows", 0) or 0),
                int(token.get("token_rows_available", 0) or 0),
                "coverage_gap" if int(token.get("missing_token_rows", 0) or 0) else "compression_gap",
                "available with explicit missing-token defer",
                "Stage21-B evidence heads consume available token rows; missing rows route to E_missing=1.0.",
                token,
            )
        )
        dense = dense_reports.get(source, {})
        dense_first = dense_first_rows.get(source, {})
        token_set = dense_first.get("dense_token_set") or {}
        rows.append(
            inventory_row(
                "native image and point compression",
                source,
                "bounded dense token set",
                int(token.get("token_rows_available", 0) or 0),
                int(token.get("token_rows_available", 0) or 0),
                "compression_gap",
                "top-k token summary, not full native point/image evidence",
                "Current representation caps token rows and stores selected positive/risk/displacement/transition tokens.",
                {
                    "max_token_set_tokens": dense.get("max_token_set_tokens"),
                    "token_feature_count": dense.get("token_feature_count"),
                    "selection_policy": dense.get("selection_policy"),
                    "token_feature_names": token_set.get("token_feature_names") or dense.get("token_feature_names"),
                },
            )
        )
        multi = multicam_summaries.get(source, {})
        rows.append(
            inventory_row(
                "multi-camera coverage",
                source,
                "five non-front semantic cache rows",
                int(token.get("policy_rows", 0) or 0),
                int(multi.get("unique_candidates", 0) or 0),
                "compression_gap",
                "full five non-front rows present; support/risk compressed later",
                "Non-front projections are cached per camera; Stage21 primitives use compressed support/conflict features.",
                {
                    "camera_rows": multi.get("rows"),
                    "camera_counts": multi.get("camera_counts"),
                    "used_sweeps_counts": multi.get("used_sweeps_counts"),
                    "image_shape_counts": multi.get("image_shape_counts"),
                },
            )
        )
    temporal_summary = temporal.get("recomputed_temporal_summary") or {}
    rows.append(
        inventory_row(
            "temporal window coverage",
            "BEVCalib-natural",
            "same-scene neighbor windows",
            EXPECTED_STAGE10_ROWS,
            EXPECTED_STAGE10_ROWS,
            "already_tested_negative",
            "temporal support exists; longer-window probes are mixed",
            "Stage8 proves radius-1/2/3 window availability; Stage9 longer-window probe did not cleanly rescue beneficial rows.",
            {
                "window_radius_summary": temporal_summary.get("window_radius_summary"),
                "longer_window_effectiveness": longer_temporal.get("effectiveness_judgment"),
            },
        )
    )
    rows.append(
        inventory_row(
            "multi-sweep coverage",
            "BEVCalib-natural",
            "10-sweep LiDAR and 3D occupancy probe",
            EXPECTED_STAGE10_ROWS,
            EXPECTED_STAGE10_ROWS,
            "already_tested_negative",
            "10-sweep data exists; prior occupancy probe had weak separation",
            "nuScenes info carries 9 sweep refs plus keyframe; Stage9 v4 was feasibility evidence, not a clean policy.",
            {
                "multisweep_ready": multisweep.get("ready"),
                "v3_1_context": multisweep.get("v3_1_context"),
                "ten_sweep_context": temporal.get("ten_sweep_context"),
            },
        )
    )
    rows.append(
        inventory_row(
            "semantic boundary and confidence",
            "BEVCalib-natural",
            "boundary/confidence summary fields",
            EXPECTED_STAGE10_ROWS,
            int(token_summary["by_source"].get("BEVCalib-natural", {}).get("token_rows_available", 0) or 0),
            "compression_gap",
            "boundary/confidence margins present as summary or token fields",
            "Current execution uses margins and low-confidence ratios, not full logits or instance masks.",
            {
                "dense_feature_examples": list(
                    (dense_first_rows.get("BEVCalib-natural", {}).get("compressed_feature_vector_for_provenance") or {})
                    .keys()
                )[:24],
                "ablation_main_table": ablation.get("main_table"),
            },
        )
    )
    rows.append(
        inventory_row(
            "raw LiDAR fields",
            "nuScenes",
            "xyz/intensity/ring/time-lag/depth",
            EXPECTED_STAGE10_ROWS,
            EXPECTED_STAGE10_ROWS,
            "compression_gap",
            "raw fields exist, but intensity/ring are not execution token features",
            "Current tokens include sweep_id, time_lag, depth, displacement and semantic margins; raw intensity/ring remain pilot material.",
            lidar,
        )
    )
    rows.append(
        inventory_row(
            "candidate rank",
            "BEVCalib-natural + I2PNet-natural",
            "rank0 common-input manifest with native top-2 availability",
            EXPECTED_STAGE10_ROWS,
            EXPECTED_STAGE10_ROWS,
            "protocol_gap",
            "main comparison is rank0-only",
            "Native candidate counts are recorded, but top-m selection must stay supplement-only and label-free.",
            rank_summary,
        )
    )
    rows.append(
        inventory_row(
            "second upstream supplement",
            "I2PNet-natural",
            "Stage18I frozen-policy supplement evidence",
            EXPECTED_I2PNET_ROWS,
            EXPECTED_I2PNET_ROWS,
            "protocol_gap",
            "supplement-level clean transfer, not Stage10 main-table expansion",
            "I2PNet has direct labels and a frozen-policy supplement audit, but not complete multi-upstream generalization.",
            {
                "direct_writeback_counts": stage18i.get("direct_writeback_counts"),
                "accepted_counts": stage18i.get("accepted_counts"),
                "transfer_status": stage18i.get("transfer_status"),
            },
        )
    )
    rows.append(
        inventory_row(
            "second downstream",
            "Stage20-B/C0",
            "D0-D5 downstream readiness ladder",
            EXPECTED_STAGE10_ROWS,
            0,
            "protocol_gap",
            "D2 output sensitivity absent",
            "Second downstream remains below detection-output sensitivity readiness.",
            {
                "stage20b_ready": stage20b.get("ready"),
                "best_downstream_ladder_level": stage20b.get("best_downstream_ladder_level"),
                "stage20b_d2_ready": stage20b.get("d2_ready"),
                "stage20c0_ready": stage20c0.get("ready"),
                "stage20c0_level": stage20c0.get("downstream_ladder_level"),
                "stage20c0_stop_reason": stage20c0.get("stop_reason"),
            },
        )
    )
    return rows


def write_audit_md(
    main_anchor: dict[str, Any],
    token_summary: dict[str, Any],
    camera_rows: list[dict[str, Any]],
    priority_rows: list[dict[str, Any]],
    missing_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Stage21-D evidence utilization inventory",
        "",
        "## Judgment",
        "",
        "- Result level: diagnostic inventory only.",
        f"- Stage10 main anchor: {main_anchor.get('beneficial')} beneficial / {main_anchor.get('harmful')} harmful / {main_anchor.get('no_risk')} no-risk accepted on {main_anchor.get('candidate_rows')} candidates.",
        "- Stage21-D changes no policy, threshold, or accepted IDs.",
        "",
        "## Coverage",
        "",
    ]
    for source, counts in token_summary["by_source"].items():
        lines.append(
            f"- {source}: token rows {counts['token_rows_available']} / {counts['policy_rows']}; missing {counts['missing_token_rows']}."
        )
    lines.extend(["", "## Camera And Sweep", ""])
    for row in camera_rows:
        lines.append(
            f"- {row['source']} {row['evidence_surface']}: candidates {row['candidate_rows_with_surface']} / {row['policy_rows']}; camera rows {row['camera_rows'] or 'n/a'}; 10-sweep rows {row['used_sweeps_10_rows'] or 'n/a'}; 1-sweep rows {row['used_sweeps_1_rows'] or 'n/a'}."
        )
    lines.extend(["", "## Missing Token Breakdown", ""])
    for row in missing_rows[:12]:
        lines.append(
            f"- {row['source']} {row['bucket']} {row['offline_label']} {row['action']}: {row['missing_token_rows']} rows."
        )
    lines.extend(["", "## Priority Table", ""])
    for row in priority_rows:
        lines.append(f"- {row['priority_rank']}. {row['action_label']} ({row['gap_type']}).")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- `policy_changed=false`.",
            "- `threshold_retuned=false`.",
            "- `new_accepts=0`.",
            "- `labels_used_for_policy_execution=false`.",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    failures: list[str] = []

    stage10 = read_json(STAGE10_LOCK_REPORT)
    stage18i = read_json(STAGE18I_REPORT)
    stage21a = read_json(STAGE21A_REPORT)
    stage21b = read_json(STAGE21B_REPORT)
    stage21c = read_json(STAGE21C_REPORT)
    dense_reports = {
        "BEVCalib-natural": read_json(STAGE10_DENSE_TOKEN_REPORT),
        "I2PNet-natural": read_json(STAGE18I_DENSE_TOKEN_REPORT),
    }
    dense_first_rows = {
        "BEVCalib-natural": read_first_jsonl(STAGE10_DENSE_TOKEN_SET),
        "I2PNet-natural": read_first_jsonl(STAGE18I_DENSE_TOKEN_SET),
    }
    temporal = read_json(STAGE8_TEMPORAL)
    longer_temporal = read_json(STAGE9_LONGER_TEMPORAL)
    multisweep = read_json(STAGE9_V4_MULTISWEEP)
    ablation = read_json(STAGE10_22_ABLATION)
    stage20b = read_json(STAGE20B_REPORT)
    stage20c0 = read_json(STAGE20C0_REPORT)

    method_table = stage10.get("method_table") or []
    rule_row = next((row for row in method_table if row.get("Method") == "CalibGuard-Rule"), {})
    main_anchor = {
        "candidate_rows": int((stage10.get("scope") or {}).get("candidate_rows") or 0),
        "accepted_rows": int(rule_row.get("Accepted") or 0),
        "beneficial": int(rule_row.get("Beneficial") or 0),
        "harmful": int(rule_row.get("Harmful") or 0),
        "no_risk": int(rule_row.get("No-risk") or 0),
        "lock_hash": stage10.get("lock_hash"),
    }
    if main_anchor["candidate_rows"] != EXPECTED_STAGE10_ROWS:
        failures.append("Stage10 candidate rows do not match 68,298")
    for key, expected in EXPECTED_STAGE10_ACCEPT.items():
        if int(main_anchor.get(key, 0) or 0) != expected:
            failures.append(f"Stage10 main anchor mismatch for {key}")

    token_summary = token_manifest_summary()
    stage21b_coverage = stage21b.get("coverage_audit") or {}
    for source, expected_total, expected_available in (
        ("BEVCalib-natural", 68_298, 64_850),
        ("I2PNet-natural", 34_149, 32_430),
    ):
        observed = token_summary["by_source"].get(source, {})
        if observed.get("policy_rows") != expected_total or observed.get("token_rows_available") != expected_available:
            failures.append(f"{source} token coverage mismatch")
    if int(stage21b_coverage.get("stage10_token_rows_available", 0) or 0) != 64_850:
        failures.append("Stage21-B report no longer records BEVCalib token coverage 64,850")
    if int(stage21b_coverage.get("i2pnet_token_rows_available", 0) or 0) != 32_430:
        failures.append("Stage21-B report no longer records I2PNet token coverage 32,430")

    missing_rows: list[dict[str, Any]] = []
    bev_missing = token_summary["missing_ids"].get("BEVCalib-natural", set())
    i2p_missing = token_summary["missing_ids"].get("I2PNet-natural", set())
    rows, bev_found = missing_breakdown_from_locked(bev_missing, "BEVCalib-natural")
    missing_rows.extend(rows)
    rows, i2p_found = missing_breakdown_from_i2pnet_policy(i2p_missing, "I2PNet-natural")
    missing_rows.extend(rows)
    if bev_found != len(bev_missing):
        failures.append("BEVCalib missing-token join incomplete")
    if i2p_found != len(i2p_missing):
        failures.append("I2PNet missing-token join incomplete")

    multicam_summaries = {
        "BEVCalib-natural": summarize_multicam_cache(STAGE10_MULTICAM_CACHE, "BEVCalib-natural"),
        "I2PNet-natural": summarize_multicam_cache(STAGE18I_MULTICAM_CACHE, "I2PNet-natural"),
    }
    camera_rows = make_camera_sweep_rows(token_summary, dense_reports, multicam_summaries)

    rank_summary = summarize_candidate_rank_manifest()
    lidar = summarize_lidar_raw_fields()
    priority_rows = make_priority_rows()
    inventory_rows = build_inventory_rows(
        token_summary,
        dense_reports,
        multicam_summaries,
        temporal,
        longer_temporal,
        multisweep,
        ablation,
        rank_summary,
        lidar,
        stage18i,
        stage20b,
        stage20c0,
        dense_first_rows,
    )

    gap_types_seen = {row["gap_type"] for row in inventory_rows + priority_rows}
    if not gap_types_seen <= EXPECTED_GAP_TYPES:
        failures.append(f"Unexpected gap types: {sorted(gap_types_seen - EXPECTED_GAP_TYPES)}")
    if [row["priority_rank"] for row in priority_rows] != list(range(1, 9)):
        failures.append("Priority ranks do not match 1..8")

    checks = {
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "labels_used_for_policy_execution": False,
        "stage10_main_table_unchanged": True,
        "stage10_main_anchor_consistent": not any("Stage10 main anchor" in item for item in failures),
        "token_coverage_acceptance_criteria_met": (
            token_summary["by_source"].get("BEVCalib-natural", {}).get("token_rows_available") == 64_850
            and token_summary["by_source"].get("I2PNet-natural", {}).get("token_rows_available") == 32_430
        ),
        "camera_sweep_table_separates_front_and_nonfront": len(camera_rows) == 4
        and any(row["evidence_surface"] == "CAM_FRONT_dense_token_set" for row in camera_rows)
        and any(row["evidence_surface"] == "nonfront_multicam_semantic_cache" for row in camera_rows),
        "priority_table_matches_requested_order": [row["priority_rank"] for row in priority_rows]
        == list(range(1, 9)),
        "stage21a_remains_boundary_evidence": stage21a.get("result_level") == "Fail",
        "stage21b_remains_learning_boundary_evidence": stage21b.get("result_level") == "Fail",
        "stage21c_remains_structure_boundary_evidence": stage21c.get("result_level") == "Fail",
    }
    if not checks["camera_sweep_table_separates_front_and_nonfront"]:
        failures.append("Camera/sweep table does not separate front and non-front evidence")
    if not checks["priority_table_matches_requested_order"]:
        failures.append("Priority table rank check failed")

    write_csv(INVENTORY_CSV, inventory_rows)
    write_csv(PRIORITY_CSV, priority_rows)
    write_csv(MISSING_TOKEN_CSV, missing_rows)
    write_csv(CAMERA_SWEEP_CSV, camera_rows)
    write_audit_md(main_anchor, token_summary, camera_rows, priority_rows, missing_rows)

    inputs = {
        "stage10_lock_report": rel(STAGE10_LOCK_REPORT),
        "stage10_locked_candidates": rel(STAGE10_LOCKED_CANDIDATES),
        "stage18i_report": rel(STAGE18I_REPORT),
        "stage18i_policy_table": rel(STAGE18I_POLICY_TABLE),
        "stage21a_report": rel(STAGE21A_REPORT),
        "stage21b_report": rel(STAGE21B_REPORT),
        "stage21b_token_manifest": rel(STAGE21B_TOKEN_MANIFEST),
        "stage21c_report": rel(STAGE21C_REPORT),
        "stage10_dense_token_report": rel(STAGE10_DENSE_TOKEN_REPORT),
        "stage18i_dense_token_report": rel(STAGE18I_DENSE_TOKEN_REPORT),
        "stage10_multicam_cache": rel(STAGE10_MULTICAM_CACHE),
        "stage18i_multicam_cache": rel(STAGE18I_MULTICAM_CACHE),
        "stage8_temporal": rel(STAGE8_TEMPORAL),
        "stage9_longer_temporal": rel(STAGE9_LONGER_TEMPORAL),
        "stage9_v4_multisweep": rel(STAGE9_V4_MULTISWEEP),
        "stage18g_common_input": rel(STAGE18G_COMMON_INPUT),
        "stage20b_report": rel(STAGE20B_REPORT),
        "stage20c0_report": rel(STAGE20C0_REPORT),
    }
    input_hashes = {
        key: sha256_file(ROOT / value) if not str(value).startswith("/") else sha256_file(Path(value))
        for key, value in inputs.items()
        if key
        in {
            "stage10_lock_report",
            "stage18i_report",
            "stage21a_report",
            "stage21b_report",
            "stage21c_report",
            "stage20b_report",
            "stage20c0_report",
        }
    }
    report = {
        "schema_version": "calibguard.stage21d_evidence_utilization_inventory.v1",
        "ready": not failures,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": "DiagnosticOnly",
        "main_anchor": main_anchor,
        "token_coverage": token_summary["by_source"],
        "missing_token_join": {
            "BEVCalib-natural": {"missing_ids": len(bev_missing), "joined": bev_found},
            "I2PNet-natural": {"missing_ids": len(i2p_missing), "joined": i2p_found},
        },
        "multicam_cache": multicam_summaries,
        "candidate_rank_summary": rank_summary,
        "lidar_raw_fields": lidar,
        "stage18i_supplement": {
            "direct_writeback_counts": stage18i.get("direct_writeback_counts"),
            "accepted_counts": stage18i.get("accepted_counts"),
            "transfer_status": stage18i.get("transfer_status"),
        },
        "stage20_downstream": {
            "stage20b_ready": stage20b.get("ready"),
            "stage20b_best_downstream_ladder_level": stage20b.get("best_downstream_ladder_level"),
            "stage20b_d2_ready": stage20b.get("d2_ready"),
            "stage20c0_ready": stage20c0.get("ready"),
            "stage20c0_downstream_ladder_level": stage20c0.get("downstream_ladder_level"),
            "stage20c0_stop_reason": stage20c0.get("stop_reason"),
        },
        "priority_order": priority_rows,
        "checks": checks,
        "claim_boundary": {
            "diagnostic_inventory_only": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "new_accepts": 0,
            "labels_used_for_policy_execution": False,
            "stage10_main_table_unchanged": True,
            "stage21d_accept_merged_into_stage10_main_table": False,
            "full_res_or_raw_point_pilot_executed": False,
            "candidate_top_m_selection_executed": False,
            "second_downstream_d2_established": False,
        },
        "inputs": inputs,
        "input_hashes": input_hashes,
        "outputs": {
            "report": rel(REPORT),
            "inventory_csv": rel(INVENTORY_CSV),
            "gap_priority_table": rel(PRIORITY_CSV),
            "missing_token_label_breakdown": rel(MISSING_TOKEN_CSV),
            "camera_sweep_coverage": rel(CAMERA_SWEEP_CSV),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage": STAGE,
                "stage10_main_anchor": main_anchor,
                "token_coverage": token_summary["by_source"],
                "failure_count": len(failures),
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
