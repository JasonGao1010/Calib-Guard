#!/usr/bin/env python3
"""Stage 10.23 defer-boundary and observable-ambiguity audit.

This is a read-only explanation audit.  It does not change the frozen policy,
retune thresholds, or promote deferred candidates.  The goal is to show whether
the low-recall accept set reflects an observable ambiguity boundary in the
pre-update evidence space.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

import audit_stage18a_cvpr_closure_package as stage18a


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER_FIGURES = ROOT / "paper" / "cvpr2027" / "figures"

LOCKED_CANDIDATE_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
UPDATE_SPACE = OUTPUTS / "stage10_20_direct_writeback_update_space.csv"
STAGE10_22_REPORT = OUTPUTS / "stage10_22_certificate_ablation_report.json"
STAGE11_OOF = OUTPUTS / "stage11_0_oof_risk_decomposition_baseline.csv"

REPORT = OUTPUTS / "stage10_23_defer_boundary_report.json"
BUCKET_CSV = OUTPUTS / "stage10_23_bucket_label_composition.csv"
NN_CSV = OUTPUTS / "stage10_23_nearest_neighbor_ambiguity.csv"
PROMOTION_CSV = OUTPUTS / "stage10_23_promotion_contamination_curve.csv"
CASE_JSONL = OUTPUTS / "stage10_23_ambiguous_case_pairs.jsonl"
AUDIT_MD = OUTPUTS / "stage10_23_defer_boundary_audit.md"

BUCKET_FIGURE_PDF = PAPER_FIGURES / "stage10_23_bucket_label_composition.pdf"
BUCKET_FIGURE_PNG = PAPER_FIGURES / "stage10_23_bucket_label_composition.png"
NN_FIGURE_PDF = PAPER_FIGURES / "stage10_23_nearest_neighbor_ambiguity.pdf"
NN_FIGURE_PNG = PAPER_FIGURES / "stage10_23_nearest_neighbor_ambiguity.png"
PROMOTION_FIGURE_PDF = PAPER_FIGURES / "stage10_23_promotion_contamination_curve.pdf"
PROMOTION_FIGURE_PNG = PAPER_FIGURES / "stage10_23_promotion_contamination_curve.png"
COMPOSITE_FIGURE_PDF = PAPER_FIGURES / "stage10_23_defer_boundary_composite.pdf"
COMPOSITE_FIGURE_PNG = PAPER_FIGURES / "stage10_23_defer_boundary_composite.png"

EXPECTED_ROWS = 68_298
EXPECTED_ACCEPT = {"beneficial": 332, "harmful": 0, "no_risk_change": 0}
LABELS = ("beneficial", "harmful", "no_risk_change")
BUCKET_FAMILIES = (
    "risk-conflict defer",
    "secondary-risk defer",
    "missing-evidence defer",
    "low-confidence defer",
    "generic defer",
)
K_VALUES = (10, 20, 50, 100, 200)
STAGE = "stage10_23_defer_boundary_observable_ambiguity"

COLORS = {
    "beneficial": "#009E73",
    "harmful": "#D55E00",
    "no_risk_change": "#7A7A7A",
    "blue": "#0072B2",
    "purple": "#6A3D9A",
    "black": "#111111",
}

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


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


def label(row: dict[str, Any]) -> str:
    value = str(row.get("offline_label") or row.get("R0_label_for_audit") or "")
    return value if value in LABELS else "missing"


def locked_action(row: dict[str, Any]) -> str:
    return str(row.get("locked_action") or row.get("action") or "")


def locked_bucket(row: dict[str, Any]) -> str:
    return str(row.get("locked_bucket") or row.get("bucket") or row.get("stage10_9_policy_bucket") or "")


def source_bucket_counts(rows: list[dict[str, Any]]) -> str:
    counts = Counter(locked_bucket(row) for row in rows)
    return ";".join(f"{name}:{count}" for name, count in counts.most_common())


def missing_reasons(row: dict[str, Any]) -> set[str]:
    return stage18a.normalize_missing_reasons(row)


def feature(row: dict[str, Any], key: str) -> float:
    return stage18a.feature_value(row, key)


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def selected_metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    contamination = counts["harmful"] + counts["no_risk_change"]
    return {
        "rows": len(rows),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "contamination": contamination,
        "contamination_rate": round_float(contamination / len(rows) if rows else 0.0),
    }


def bucket_family(row: dict[str, Any]) -> str:
    bucket = locked_bucket(row)
    reason = str(row.get("stage10_9_policy_reason") or "")
    if bucket == "R0_safe_accept" or locked_action(row) == "accept":
        return "accepted"
    if bucket in {"risk_conflict_defer", "reject_diagnostic"} or reason in {
        "harmful_accept_deferred_by_audit_boundary",
        "targeted_front_damage_low_target_structure_support_veto",
    }:
        return "risk-conflict defer"
    if bucket == "secondary_risk_defer" or reason == "secondary_risk_no_risk_split":
        return "secondary-risk defer"
    if reason.startswith("missing_evidence_defer") or missing_reasons(row):
        return "missing-evidence defer"
    if (
        str(row.get("positive_status") or "") == "positive_evidence_insufficient"
        or str(row.get("low_confidence_status") or "")
        in {"above_threshold_warning", "near_threshold_warning"}
    ):
        return "low-confidence defer"
    return "generic defer"


def load_policy_rows(failures: list[str]) -> list[dict[str, Any]]:
    payload = read_json(POLICY_TABLE)
    rows = payload.get("rows") or []
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"policy table rows={len(rows)}, expected {EXPECTED_ROWS}")
    return [dict(row) for row in rows]


def load_locked_rows(failures: list[str]) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(LOCKED_CANDIDATE_AUDIT)
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            by_id[candidate_id] = row
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"locked audit rows={len(rows)}, expected {EXPECTED_ROWS}")
    if len(by_id) != EXPECTED_ROWS:
        failures.append(f"locked audit unique ids={len(by_id)}, expected {EXPECTED_ROWS}")
    return by_id


def load_update_metadata(failures: list[str]) -> dict[str, dict[str, str]]:
    rows = read_csv(UPDATE_SPACE)
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            by_id[candidate_id] = row
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"Stage10.20 update-space rows={len(rows)}, expected {EXPECTED_ROWS}")
    return by_id


def attach_locked_rows(rows: list[dict[str, Any]], locked: dict[str, dict[str, Any]], failures: list[str]) -> None:
    missing = 0
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        lock = locked.get(candidate_id)
        if not lock:
            missing += 1
            continue
        row["locked_action"] = lock.get("action")
        row["locked_bucket"] = lock.get("bucket")
        row["offline_label"] = lock.get("offline_label")
        row["DeltaH"] = lock.get("DeltaH")
        row["T_base"] = lock.get("T_base")
        row["T_prop"] = lock.get("T_prop")
    if missing:
        failures.append(f"policy rows missing locked audit join: {missing}")


def build_bucket_composition(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if locked_action(row) != "accept":
            by_family[bucket_family(row)].append(row)
    for family in BUCKET_FAMILIES:
        family_rows = by_family.get(family, [])
        counts = label_counts(family_rows)
        total = len(family_rows)
        output.append(
            {
                "bucket_family": family,
                "rows": total,
                "beneficial": counts["beneficial"],
                "harmful": counts["harmful"],
                "no_risk_change": counts["no_risk_change"],
                "beneficial_rate": pct(counts["beneficial"], total),
                "harmful_rate": pct(counts["harmful"], total),
                "no_risk_rate": pct(counts["no_risk_change"], total),
                "source_buckets": source_bucket_counts(family_rows),
                "policy_action": "audit_only_no_accept_change",
            }
        )
    summary = {
        "families": {row["bucket_family"]: row for row in output},
        "non_accept_rows": int(sum(row["rows"] for row in output)),
        "missed_beneficial": int(sum(row["beneficial"] for row in output)),
    }
    return output, summary


def build_feature_space(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    matrix, names = stage18a.build_feature_matrix(rows)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    scaled = StandardScaler().fit_transform(matrix)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return scaled.astype(np.float32), names


def query_nearest(
    x: np.ndarray,
    source_indices: np.ndarray,
    query_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(x[source_indices])
    distances, positions = tree.query(x[query_indices], k=1)
    return np.asarray(distances, dtype=float), source_indices[np.asarray(positions, dtype=int)]


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=float)))


def build_nearest_neighbor_ambiguity(
    rows: list[dict[str, Any]],
    x: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray]]:
    indices = np.arange(len(rows), dtype=int)
    accepted = indices[
        np.asarray([locked_action(row) == "accept" and label(row) == "beneficial" for row in rows], dtype=bool)
    ]
    missed = indices[
        np.asarray([locked_action(row) != "accept" and label(row) == "beneficial" for row in rows], dtype=bool)
    ]
    harmful = indices[
        np.asarray([locked_action(row) != "accept" and label(row) == "harmful" for row in rows], dtype=bool)
    ]
    no_risk = indices[
        np.asarray([locked_action(row) != "accept" and label(row) == "no_risk_change" for row in rows], dtype=bool)
    ]

    dist_accept, near_accept = query_nearest(x, accepted, missed)
    dist_harmful, near_harmful = query_nearest(x, harmful, missed)
    dist_no_risk, near_no_risk = query_nearest(x, no_risk, missed)

    nn_rows: list[dict[str, Any]] = []
    closer_harmful = 0
    closer_no_risk = 0
    closer_nonbeneficial = 0
    for pos, row_index in enumerate(missed):
        row = rows[int(row_index)]
        nonbeneficial_distance = min(float(dist_harmful[pos]), float(dist_no_risk[pos]))
        if float(dist_harmful[pos]) <= float(dist_no_risk[pos]):
            nonbeneficial_label = "harmful"
            nonbeneficial_id = str(rows[int(near_harmful[pos])].get("candidate_id") or "")
        else:
            nonbeneficial_label = "no_risk_change"
            nonbeneficial_id = str(rows[int(near_no_risk[pos])].get("candidate_id") or "")
        is_closer_harmful = float(dist_harmful[pos]) < float(dist_accept[pos])
        is_closer_no_risk = float(dist_no_risk[pos]) < float(dist_accept[pos])
        is_closer_nonbeneficial = nonbeneficial_distance < float(dist_accept[pos])
        closer_harmful += int(is_closer_harmful)
        closer_no_risk += int(is_closer_no_risk)
        closer_nonbeneficial += int(is_closer_nonbeneficial)
        nn_rows.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "bucket_family": bucket_family(row),
                "policy_bucket": locked_bucket(row),
                "offline_label": label(row),
                "nearest_accepted_beneficial_id": rows[int(near_accept[pos])].get("candidate_id"),
                "distance_to_nearest_accepted_beneficial": round_float(dist_accept[pos], 8),
                "nearest_deferred_harmful_id": rows[int(near_harmful[pos])].get("candidate_id"),
                "distance_to_nearest_deferred_harmful": round_float(dist_harmful[pos], 8),
                "nearest_deferred_no_risk_id": rows[int(near_no_risk[pos])].get("candidate_id"),
                "distance_to_nearest_deferred_no_risk": round_float(dist_no_risk[pos], 8),
                "nearest_nonbeneficial_label": nonbeneficial_label,
                "nearest_nonbeneficial_id": nonbeneficial_id,
                "distance_to_nearest_nonbeneficial": round_float(nonbeneficial_distance, 8),
                "closer_to_harmful_than_accepted": is_closer_harmful,
                "closer_to_no_risk_than_accepted": is_closer_no_risk,
                "closer_to_nonbeneficial_than_accepted": is_closer_nonbeneficial,
                "accepted_minus_nonbeneficial_distance": round_float(float(dist_accept[pos]) - nonbeneficial_distance, 8),
                "policy_action": "audit_only_no_accept_change",
            }
        )

    total = len(missed)
    summary = {
        "missed_beneficial_rows": total,
        "accepted_beneficial_reference_rows": int(len(accepted)),
        "deferred_harmful_reference_rows": int(len(harmful)),
        "deferred_no_risk_reference_rows": int(len(no_risk)),
        "fraction_closer_to_harmful_than_accepted": round_float(closer_harmful / total if total else 0.0),
        "fraction_closer_to_no_risk_than_accepted": round_float(closer_no_risk / total if total else 0.0),
        "fraction_closer_to_nonbeneficial_than_accepted": round_float(
            closer_nonbeneficial / total if total else 0.0
        ),
        "median_distance_to_nearest_accepted": round_float(median([float(x) for x in dist_accept]), 8),
        "median_distance_to_nearest_harmful": round_float(median([float(x) for x in dist_harmful]), 8),
        "median_distance_to_nearest_no_risk": round_float(median([float(x) for x in dist_no_risk]), 8),
        "feature_space": "Stage18A pre-update numeric/categorical evidence matrix, z-scored on full pool",
    }
    index_sets = {
        "accepted": accepted,
        "missed_beneficial": missed,
        "harmful": harmful,
        "no_risk": no_risk,
    }
    return nn_rows, summary, index_sets


def positive_evidence_score(row: dict[str, Any]) -> float:
    support_count = min(feature(row, "support_camera_count_ge_0_20") / 5.0, 1.0)
    points = min(feature(row, "best_projected_points") / 8000.0, 1.0)
    return (
        0.30 * feature(row, "multicam_positive_v6_1")
        + 0.30 * feature(row, "safe_transition_support")
        + 0.25 * feature(row, "target_structure_support")
        + 0.10 * support_count
        + 0.05 * points
    )


def first_rank(rows: list[dict[str, Any]], target_labels: set[str]) -> tuple[int | None, str, str]:
    for rank, row in enumerate(rows, start=1):
        row_label = label(row)
        if row_label in target_labels:
            return rank, row_label, str(row.get("candidate_id") or "")
    return None, "", ""


def load_recovery_scores() -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in read_csv(STAGE11_OOF):
        if not bool_value(row.get("in_combined_recovery_pool")):
            continue
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            scores[candidate_id] = num(row.get("oof_recovery_rank_score"), default=-1e9)
    return scores


def promotion_rows_for_order(
    rows: list[dict[str, Any]],
    indices: list[int],
    score_by_index: dict[int, float],
    *,
    order_name: str,
    source_scope: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ranked_indices = sorted(
        indices,
        key=lambda idx: (-score_by_index.get(idx, -1e9), str(rows[idx].get("candidate_id") or "")),
    )
    ranked_rows = [rows[idx] for idx in ranked_indices]
    first_harmful_rank, first_harmful_label, first_harmful_id = first_rank(ranked_rows, {"harmful"})
    first_no_risk_rank, first_no_risk_label, first_no_risk_id = first_rank(ranked_rows, {"no_risk_change"})
    first_contamination_rank, first_contamination_label, first_contamination_id = first_rank(
        ranked_rows,
        {"harmful", "no_risk_change"},
    )
    output: list[dict[str, Any]] = []
    for k in K_VALUES:
        if k > len(ranked_rows):
            continue
        selected = ranked_rows[:k]
        metric = selected_metric(selected)
        output.append(
            {
                "promotion_order": order_name,
                "source_scope": source_scope,
                "released_top_k": k,
                "source_rows": len(ranked_rows),
                **metric,
                "first_harmful_rank": first_harmful_rank,
                "first_no_risk_rank": first_no_risk_rank,
                "first_contamination_rank": first_contamination_rank,
                "first_contamination_label": first_contamination_label,
                "first_contamination_candidate_id": first_contamination_id,
                "policy_action": "audit_only_no_accept_change",
            }
        )
    summary = {
        "source_scope": source_scope,
        "source_rows": len(ranked_rows),
        "first_harmful_rank": first_harmful_rank,
        "first_harmful_label": first_harmful_label,
        "first_harmful_candidate_id": first_harmful_id,
        "first_no_risk_rank": first_no_risk_rank,
        "first_no_risk_label": first_no_risk_label,
        "first_no_risk_candidate_id": first_no_risk_id,
        "first_contamination_rank": first_contamination_rank,
        "first_contamination_label": first_contamination_label,
        "first_contamination_candidate_id": first_contamination_id,
    }
    return output, summary


def build_promotion_curve(
    rows: list[dict[str, Any]],
    x: np.ndarray,
    accepted_indices: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    non_accept = [idx for idx, row in enumerate(rows) if locked_action(row) != "accept"]
    dist_to_accept, _ = query_nearest(x, accepted_indices, np.asarray(non_accept, dtype=int))
    dist_all = np.full(len(rows), np.nan, dtype=float)
    for idx, distance in zip(non_accept, dist_to_accept):
        dist_all[idx] = float(distance)

    proxy_scores = stage18a.proxy_scores(rows)
    positive_scores = np.asarray([positive_evidence_score(row) for row in rows], dtype=float)
    recovery_scores = load_recovery_scores()

    orders: list[tuple[str, str, list[int], dict[int, float]]] = [
        (
            "positive_evidence_desc",
            "all_non_accept_rows",
            non_accept,
            {idx: float(positive_scores[idx]) for idx in non_accept},
        ),
        (
            "distance_to_accept_region_asc",
            "all_non_accept_rows",
            non_accept,
            {idx: -float(dist_all[idx]) for idx in non_accept if math.isfinite(float(dist_all[idx]))},
        ),
        (
            "relaxed_certificate_score_desc",
            "all_non_accept_rows",
            non_accept,
            {idx: float(proxy_scores[idx]) for idx in non_accept},
        ),
    ]
    recovery_indices = [
        idx
        for idx, row in enumerate(rows)
        if locked_action(row) != "accept" and str(row.get("candidate_id") or "") in recovery_scores
    ]
    orders.append(
        (
            "recovery_oof_score_desc",
            "combined_recovery_pool_from_stage11_oof",
            recovery_indices,
            {idx: recovery_scores[str(rows[idx].get("candidate_id") or "")] for idx in recovery_indices},
        )
    )

    output: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for order_name, source_scope, indices, scores in orders:
        rows_out, order_summary = promotion_rows_for_order(
            rows,
            indices,
            scores,
            order_name=order_name,
            source_scope=source_scope,
        )
        output.extend(rows_out)
        summary[order_name] = order_summary
    return output, summary, dist_all


def translation_from_matrix(matrix: Any) -> list[float] | None:
    if not isinstance(matrix, list) or len(matrix) < 3:
        return None
    try:
        return [round(float(matrix[0][3]), 6), round(float(matrix[1][3]), 6), round(float(matrix[2][3]), 6)]
    except (TypeError, ValueError, IndexError):
        return None


def compact_case(row: dict[str, Any], update_meta: dict[str, dict[str, str]]) -> dict[str, Any]:
    candidate_id = str(row.get("candidate_id") or "")
    meta = update_meta.get(candidate_id) or {}
    return {
        "candidate_id": candidate_id,
        "sample_token": row.get("sample_token"),
        "action": locked_action(row),
        "bucket": locked_bucket(row),
        "bucket_family": bucket_family(row),
        "bucket_reason": row.get("stage10_9_policy_reason"),
        "offline_label": label(row),
        "DeltaH": round_float(row.get("DeltaH"), 8),
        "projection_summary": {
            "T_base_translation_xyz": translation_from_matrix(row.get("T_base")),
            "T_prop_translation_xyz": translation_from_matrix(row.get("T_prop")),
            "reprojection_shift_px": round_float(meta.get("reprojection_shift_px")),
            "reprojection_shift_q90_px": round_float(meta.get("reprojection_shift_q90_px")),
            "projection_delta_median_abs_px": round_float(meta.get("projection_delta_median_abs_px")),
        },
        "semantic_transition": {
            "safe_transition_support": round_float(feature(row, "safe_transition_support")),
            "target_structure_support": round_float(feature(row, "target_structure_support")),
            "multicam_positive_v6_1": round_float(feature(row, "multicam_positive_v6_1")),
            "max_support_gain": round_float(feature(row, "max_support_gain")),
            "max_target_gain": round_float(feature(row, "max_target_gain")),
            "max_free_space_gain": round_float(feature(row, "max_free_space_gain")),
            "low_confidence_semantic_ratio": round_float(feature(row, "low_confidence_semantic_ratio")),
        },
        "risk_support_evidence": {
            "front_risk_tail": round_float(feature(row, "front_risk_tail")),
            "front_top1_risk": round_float(feature(row, "front_top1_risk")),
            "front_boundary_damage_tail": round_float(feature(row, "front_boundary_damage_tail")),
            "front_free_space_crossing_tail": round_float(feature(row, "front_free_space_crossing_tail")),
            "max_nonfront_risk": round_float(feature(row, "max_nonfront_risk")),
            "support_camera_count_ge_0_20": round_float(feature(row, "support_camera_count_ge_0_20")),
            "positive_status": row.get("positive_status"),
            "risk_tail_status": row.get("risk_tail_status"),
            "low_confidence_status": row.get("low_confidence_status"),
            "missing_evidence_reasons": sorted(missing_reasons(row)),
        },
    }


def build_case_pairs(
    rows: list[dict[str, Any]],
    x: np.ndarray,
    nn_rows: list[dict[str, Any]],
    index_sets: dict[str, np.ndarray],
    update_meta: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    by_id = {str(row.get("candidate_id") or ""): row for row in rows}
    pairs: list[dict[str, Any]] = []
    used: set[tuple[str, str]] = set()

    def add_pair(pair_type: str, anchor_id: str, neighbor_id: str, distance: float | None) -> None:
        if not anchor_id or not neighbor_id:
            return
        key = (anchor_id, neighbor_id)
        if key in used or anchor_id not in by_id or neighbor_id not in by_id:
            return
        used.add(key)
        pair_id = f"stage10_23_pair_{len(pairs) + 1:02d}"
        pairs.append(
            {
                "pair_id": pair_id,
                "pair_type": pair_type,
                "feature_space_distance": round_float(distance, 8),
                "anchor": compact_case(by_id[anchor_id], update_meta),
                "neighbor": compact_case(by_id[neighbor_id], update_meta),
                "policy_action": "audit_only_no_accept_change",
            }
        )

    harmful_candidates = sorted(
        [
            row
            for row in nn_rows
            if row["closer_to_harmful_than_accepted"]
        ],
        key=lambda row: (
            float(row["distance_to_nearest_deferred_harmful"]),
            str(row["candidate_id"]),
        ),
    )
    for row in harmful_candidates[:20]:
        if len([p for p in pairs if p["pair_type"] == "deferred_beneficial_vs_nearest_harmful"]) >= 3:
            break
        add_pair(
            "deferred_beneficial_vs_nearest_harmful",
            str(row["candidate_id"]),
            str(row["nearest_deferred_harmful_id"]),
            float(row["distance_to_nearest_deferred_harmful"]),
        )

    no_risk_candidates = sorted(
        [
            row
            for row in nn_rows
            if row["closer_to_no_risk_than_accepted"]
        ],
        key=lambda row: (
            float(row["distance_to_nearest_deferred_no_risk"]),
            str(row["candidate_id"]),
        ),
    )
    for row in no_risk_candidates[:20]:
        if len([p for p in pairs if p["pair_type"] == "deferred_beneficial_vs_nearest_no_risk"]) >= 3:
            break
        add_pair(
            "deferred_beneficial_vs_nearest_no_risk",
            str(row["candidate_id"]),
            str(row["nearest_deferred_no_risk_id"]),
            float(row["distance_to_nearest_deferred_no_risk"]),
        )

    missed = index_sets["missed_beneficial"]
    accepted = index_sets["accepted"]
    tree = cKDTree(x[missed])
    distances, positions = tree.query(x[accepted], k=1)
    accepted_pairs = sorted(
        [
            (float(distance), int(accepted[pos]), int(missed[int(neighbor_pos)]))
            for pos, (distance, neighbor_pos) in enumerate(zip(distances, positions))
        ],
        key=lambda item: (item[0], str(rows[item[1]].get("candidate_id") or "")),
    )
    for distance, accepted_idx, missed_idx in accepted_pairs[:20]:
        if len([p for p in pairs if p["pair_type"] == "accepted_beneficial_vs_nearest_deferred_beneficial"]) >= 2:
            break
        add_pair(
            "accepted_beneficial_vs_nearest_deferred_beneficial",
            str(rows[accepted_idx].get("candidate_id") or ""),
            str(rows[missed_idx].get("candidate_id") or ""),
            distance,
        )
    return pairs


def plot_bucket(bucket_rows: list[dict[str, Any]]) -> None:
    labels_short = ["risk\nconflict", "secondary\nrisk", "missing\nevidence", "low\nconfidence", "generic"]
    totals = np.asarray([int(row["rows"]) for row in bucket_rows], dtype=float)
    beneficial = np.asarray([float(row["beneficial_rate"]) for row in bucket_rows])
    harmful = np.asarray([float(row["harmful_rate"]) for row in bucket_rows])
    no_risk = np.asarray([float(row["no_risk_rate"]) for row in bucket_rows])

    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    x_pos = np.arange(len(bucket_rows))
    ax.bar(x_pos, beneficial, color=COLORS["beneficial"], label="beneficial")
    ax.bar(x_pos, harmful, bottom=beneficial, color=COLORS["harmful"], label="harmful")
    ax.bar(x_pos, no_risk, bottom=beneficial + harmful, color=COLORS["no_risk_change"], label="no-risk")
    for x_idx, total in enumerate(totals):
        ax.text(x_idx, 1.03, f"n={int(total):,}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_short)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("label share")
    ax.set_title("Deferred/flagged bucket composition")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(BUCKET_FIGURE_PDF)
    fig.savefig(BUCKET_FIGURE_PNG)
    plt.close(fig)


def plot_nn(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.0, 1.25]})
    frac_labels = ["harmful\ncloser", "no-risk\ncloser", "either\ncloser"]
    frac_values = [
        float(summary["fraction_closer_to_harmful_than_accepted"]),
        float(summary["fraction_closer_to_no_risk_than_accepted"]),
        float(summary["fraction_closer_to_nonbeneficial_than_accepted"]),
    ]
    axes[0].bar(frac_labels, frac_values, color=[COLORS["harmful"], COLORS["no_risk_change"], COLORS["purple"]])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("missed beneficial fraction")
    axes[0].set_title("Closer to unsafe/neutral")
    for idx, value in enumerate(frac_values):
        axes[0].text(idx, value + 0.025, f"{value:.2f}", ha="center", fontsize=7)

    dist_labels = ["accepted\nbeneficial", "deferred\nharmful", "deferred\nno-risk"]
    dist_values = [
        float(summary["median_distance_to_nearest_accepted"]),
        float(summary["median_distance_to_nearest_harmful"]),
        float(summary["median_distance_to_nearest_no_risk"]),
    ]
    axes[1].bar(dist_labels, dist_values, color=[COLORS["beneficial"], COLORS["harmful"], COLORS["no_risk_change"]])
    axes[1].set_ylabel("median nearest distance")
    axes[1].set_title("Nearest-neighbor distances")
    for idx, value in enumerate(dist_values):
        axes[1].text(idx, value + max(dist_values) * 0.025, f"{value:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(NN_FIGURE_PDF)
    fig.savefig(NN_FIGURE_PNG)
    plt.close(fig)


def plot_promotion(curve_rows: list[dict[str, Any]]) -> None:
    order_titles = {
        "positive_evidence_desc": "positive evidence",
        "distance_to_accept_region_asc": "near accept region",
        "relaxed_certificate_score_desc": "relaxed certificate",
        "recovery_oof_score_desc": "recovery OOF",
    }
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0), sharex=True, sharey=True)
    for ax, order in zip(axes.flat, order_titles):
        rows = [row for row in curve_rows if row["promotion_order"] == order]
        rows.sort(key=lambda row: int(row["released_top_k"]))
        ks = [int(row["released_top_k"]) for row in rows]
        ax.plot(ks, [int(row["beneficial"]) for row in rows], marker="o", color=COLORS["beneficial"], label="beneficial")
        ax.plot(ks, [int(row["harmful"]) for row in rows], marker="o", color=COLORS["harmful"], label="harmful")
        ax.plot(ks, [int(row["no_risk_change"]) for row in rows], marker="o", color=COLORS["no_risk_change"], label="no-risk")
        ax.set_title(order_titles[order])
        ax.set_xticks(K_VALUES)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("cumulative rows")
    axes[1, 0].set_ylabel("cumulative rows")
    axes[1, 0].set_xlabel("released top-k")
    axes[1, 1].set_xlabel("released top-k")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PROMOTION_FIGURE_PDF)
    fig.savefig(PROMOTION_FIGURE_PNG)
    plt.close(fig)


def plot_composite(
    bucket_rows: list[dict[str, Any]],
    nn_summary: dict[str, Any],
    curve_rows: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    labels_short = ["risk", "secondary", "missing", "low-conf", "generic"]
    x_pos = np.arange(len(bucket_rows))
    beneficial = np.asarray([float(row["beneficial_rate"]) for row in bucket_rows])
    harmful = np.asarray([float(row["harmful_rate"]) for row in bucket_rows])
    no_risk = np.asarray([float(row["no_risk_rate"]) for row in bucket_rows])
    axes[0].bar(x_pos, beneficial, color=COLORS["beneficial"], label="beneficial")
    axes[0].bar(x_pos, harmful, bottom=beneficial, color=COLORS["harmful"], label="harmful")
    axes[0].bar(x_pos, no_risk, bottom=beneficial + harmful, color=COLORS["no_risk_change"], label="no-risk")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels_short, rotation=25, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("bucket labels")
    axes[0].set_ylabel("share")

    frac_values = [
        float(nn_summary["fraction_closer_to_harmful_than_accepted"]),
        float(nn_summary["fraction_closer_to_no_risk_than_accepted"]),
        float(nn_summary["fraction_closer_to_nonbeneficial_than_accepted"]),
    ]
    axes[1].bar(["harmful", "no-risk", "either"], frac_values, color=[COLORS["harmful"], COLORS["no_risk_change"], COLORS["purple"]])
    axes[1].set_ylim(0, 1.12)
    axes[1].set_title("NN ambiguity")
    for idx, value in enumerate(frac_values):
        axes[1].text(idx, value + 0.025, f"{value:.2f}", ha="center", fontsize=7)

    for order, color in (
        ("positive_evidence_desc", COLORS["blue"]),
        ("distance_to_accept_region_asc", COLORS["purple"]),
        ("relaxed_certificate_score_desc", COLORS["black"]),
        ("recovery_oof_score_desc", COLORS["harmful"]),
    ):
        rows = [row for row in curve_rows if row["promotion_order"] == order]
        rows.sort(key=lambda row: int(row["released_top_k"]))
        label_name = {
            "positive_evidence_desc": "positive",
            "distance_to_accept_region_asc": "near accept",
            "relaxed_certificate_score_desc": "certificate",
            "recovery_oof_score_desc": "recovery",
        }[order]
        axes[2].plot(
            [int(row["released_top_k"]) for row in rows],
            [int(row["contamination"]) for row in rows],
            marker="o",
            color=color,
            label=label_name,
        )
    axes[2].set_title("promotion contamination")
    axes[2].set_xlabel("released top-k")
    axes[2].set_ylabel("harmful + no-risk")
    axes[2].set_xticks(K_VALUES)
    axes[2].legend(frameon=False, loc="upper left")
    axes[2].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(COMPOSITE_FIGURE_PDF)
    fig.savefig(COMPOSITE_FIGURE_PNG)
    plt.close(fig)


def write_audit_md(report: dict[str, Any]) -> None:
    bucket = report["bucket_composition_summary"]
    nn = report["nearest_neighbor_summary"]
    promotion = report["promotion_summary"]
    lines = [
        "# Stage10.23 Defer Boundary Audit",
        "",
        "## Verdict",
        "",
        f"- Ready: `{str(report['ready']).lower()}`.",
        f"- Policy changed: `{str(report['policy_changed']).lower()}`; threshold retuned: `{str(report['threshold_retuned']).lower()}`; new accepts: `{report['new_accepts']}`.",
        f"- Main interpretation: `{report['verdict']}`.",
        "",
        "## Bucket Composition",
        "",
        f"- Non-accept rows: {bucket['non_accept_rows']:,}; missed beneficial: {bucket['missed_beneficial']:,}.",
        "- Risk-conflict, secondary-risk, missing-evidence, low-confidence, and generic defer families are all materialized from the frozen policy audit.",
        "",
        "## Observable Ambiguity",
        "",
        f"- Missed beneficial rows analyzed: {nn['missed_beneficial_rows']:,}.",
        f"- Fraction closer to harmful/no-risk than accepted beneficial: {nn['fraction_closer_to_nonbeneficial_than_accepted']}.",
        f"- Median distances to accepted / harmful / no-risk: {nn['median_distance_to_nearest_accepted']} / {nn['median_distance_to_nearest_harmful']} / {nn['median_distance_to_nearest_no_risk']}.",
        "",
        "## Promotion Contamination",
        "",
    ]
    for order, item in promotion.items():
        lines.append(
            f"- `{order}`: first contamination rank={item['first_contamination_rank']}, "
            f"first harmful rank={item['first_harmful_rank']}, source rows={item['source_rows']:,}."
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `{rel(BUCKET_CSV)}`",
            f"- `{rel(NN_CSV)}`",
            f"- `{rel(PROMOTION_CSV)}`",
            f"- `{rel(CASE_JSONL)}`",
            f"- `{rel(COMPOSITE_FIGURE_PDF)}`",
            "",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    failures: list[str] = []
    rows = load_policy_rows(failures)
    locked = load_locked_rows(failures)
    update_meta = load_update_metadata(failures)
    attach_locked_rows(rows, locked, failures)

    accepted_rows = [row for row in rows if locked_action(row) == "accept"]
    accepted_counts = label_counts(accepted_rows)
    if accepted_counts != EXPECTED_ACCEPT:
        failures.append(f"accepted counts drifted: {accepted_counts}")
    if len(accepted_rows) != 332:
        failures.append(f"accepted row count drifted: {len(accepted_rows)}")
    if any(bool_value(row.get("labels_used_for_stage10_9_rule_execution")) for row in rows):
        failures.append("labels_used_for_stage10_9_rule_execution contains true rows")

    bucket_rows, bucket_summary = build_bucket_composition(rows)
    write_csv(BUCKET_CSV, bucket_rows)

    x, feature_names = build_feature_space(rows)
    nn_rows, nn_summary, index_sets = build_nearest_neighbor_ambiguity(rows, x)
    write_csv(NN_CSV, nn_rows)

    promotion_rows, promotion_summary, dist_to_accept = build_promotion_curve(rows, x, index_sets["accepted"])
    write_csv(PROMOTION_CSV, promotion_rows)

    case_pairs = build_case_pairs(rows, x, nn_rows, index_sets, update_meta)
    write_jsonl(CASE_JSONL, case_pairs)

    plot_bucket(bucket_rows)
    plot_nn(nn_summary)
    plot_promotion(promotion_rows)
    plot_composite(bucket_rows, nn_summary, promotion_rows)

    first_contamination_ranks = [
        item["first_contamination_rank"]
        for item in promotion_summary.values()
        if item["first_contamination_rank"] is not None
    ]
    contamination_emerges_early = bool(first_contamination_ranks and min(first_contamination_ranks) <= 10)
    observable_ambiguity_supported = (
        float(nn_summary["fraction_closer_to_nonbeneficial_than_accepted"]) >= 0.50
    )
    verdict = (
        "defer_boundary_supported_by_observable_ambiguity"
        if not failures and contamination_emerges_early and observable_ambiguity_supported
        else "defer_boundary_partial_check_reported"
    )

    report = {
        "schema_version": "calibguard.stage10_23.defer_boundary.v1",
        "ready": not failures,
        "stage": STAGE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "labels_used_for_policy_execution": False,
        "verdict": verdict,
        "inputs": {
            "locked_candidate_audit": rel(LOCKED_CANDIDATE_AUDIT),
            "policy_table": rel(POLICY_TABLE),
            "update_space": rel(UPDATE_SPACE),
            "stage10_22_report": rel(STAGE10_22_REPORT),
            "stage11_oof": rel(STAGE11_OOF),
        },
        "input_hashes": {
            "locked_candidate_audit_sha256": sha256_file(LOCKED_CANDIDATE_AUDIT),
            "policy_table_sha256": sha256_file(POLICY_TABLE),
            "update_space_sha256": sha256_file(UPDATE_SPACE),
            "stage10_22_report_sha256": sha256_file(STAGE10_22_REPORT),
            "stage11_oof_sha256": sha256_file(STAGE11_OOF),
        },
        "row_counts": {
            "full_pool": len(rows),
            "accepted": len(accepted_rows),
            "non_accept": len(rows) - len(accepted_rows),
            "full_label_counts": label_counts(rows),
            "accepted_label_counts": accepted_counts,
        },
        "bucket_composition_summary": bucket_summary,
        "nearest_neighbor_summary": nn_summary,
        "promotion_summary": promotion_summary,
        "case_pair_summary": {
            "rows": len(case_pairs),
            "pair_type_counts": dict(Counter(pair["pair_type"] for pair in case_pairs)),
        },
        "analysis_protocol": {
            "bucket_families_are_posthoc_explanatory": True,
            "nearest_neighbor_feature_space": nn_summary["feature_space"],
            "promotion_orders_are_audit_only": True,
            "distance_to_accept_region_uses_locked_accept_set_only": True,
            "recovery_oof_score_reuses_stage11_oof_rank": True,
            "offline_labels_used_only_for_counting": True,
        },
        "outputs": {
            "bucket_label_composition": rel(BUCKET_CSV),
            "nearest_neighbor_ambiguity": rel(NN_CSV),
            "promotion_contamination_curve": rel(PROMOTION_CSV),
            "ambiguous_case_pairs": rel(CASE_JSONL),
            "audit_md": rel(AUDIT_MD),
            "figures": [
                rel(BUCKET_FIGURE_PDF),
                rel(NN_FIGURE_PDF),
                rel(PROMOTION_FIGURE_PDF),
                rel(COMPOSITE_FIGURE_PDF),
            ],
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    write_audit_md(report)


if __name__ == "__main__":
    main()
