#!/usr/bin/env python3
"""Audit whether Stage 10.6 quality buckets are prewriteback-triggerable."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

STAGE10_6_ACTION_TABLE = ROOT / "outputs" / "stage10_6_quality_split_action_table.json"
STAGE10_6_TARGETED_VETO_AUDIT = ROOT / "outputs" / "stage10_6_targeted_veto_probe_audit.json"
STAGE10_6_REPORT = ROOT / "outputs" / "stage10_6_quality_split_and_targeted_veto_report.json"

TRIGGER_AUDIT = ROOT / "outputs" / "stage10_7_quality_bucket_prewriteback_trigger_audit.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
BUCKETS = (
    "R0_safe_accept",
    "quality_candidate",
    "secondary_risk_defer",
    "risk_conflict_defer",
)

FEATURES = (
    "multicam_positive_v6_1",
    "safe_transition_support",
    "target_structure_support",
    "num_positive_cameras",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "front_risk_tail",
    "max_camera_risk_tail",
    "max_nonfront_risk",
    "front_top1_risk",
    "front_risk_sweep_repeat_fraction",
    "front_free_space_crossing_tail",
    "front_boundary_damage_tail",
    "max_nonfront_free_space_tail",
    "max_nonfront_boundary_damage_tail",
    "max_support_gain",
    "max_target_gain",
    "max_free_space_gain",
    "low_confidence_semantic_ratio",
    "best_projected_points",
    "support_camera_count_ge_0_10",
)

FEATURE_DESCRIPTIONS = {
    "multicam_positive_v6_1": "multi-camera positive evidence strength",
    "safe_transition_support": "safe transition support",
    "target_structure_support": "target/structure support",
    "num_positive_cameras": "number of positive cameras",
    "positive_camera_entropy": "positive evidence camera dispersion",
    "best_camera_positive_share": "single-camera positive dominance",
    "front_risk_tail": "CAM_FRONT risk tail",
    "max_camera_risk_tail": "maximum camera-wise risk tail",
    "max_nonfront_risk": "non-front camera risk tail",
    "front_top1_risk": "CAM_FRONT top risk token",
    "front_risk_sweep_repeat_fraction": "CAM_FRONT repeated risk fraction",
    "front_free_space_crossing_tail": "CAM_FRONT free-space damage tail",
    "front_boundary_damage_tail": "CAM_FRONT boundary damage tail",
    "max_nonfront_free_space_tail": "non-front free-space damage tail",
    "max_nonfront_boundary_damage_tail": "non-front boundary damage tail",
    "max_support_gain": "best camera support gain",
    "max_target_gain": "best camera target/structure gain",
    "max_free_space_gain": "best camera free-space gain",
    "low_confidence_semantic_ratio": "low-confidence semantic ratio",
    "best_projected_points": "best projected LiDAR support",
    "support_camera_count_ge_0_10": "camera support count",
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def num(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def round_float(value: Any, digits: int = 6) -> float | None:
    result = num(value)
    if not math.isfinite(result):
        return None
    return round(result, digits)


def field(row: dict[str, Any], key: str) -> float:
    for source in (
        row,
        row.get("stage10_4_feature_snapshot") or {},
        row.get("primary_evidence") or {},
    ):
        if isinstance(source, dict) and key in source:
            value = num(source.get(key))
            if math.isfinite(value):
                return value
    return math.nan


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(label(row) for row in rows)
    return {item: int(counter.get(item, 0)) for item in LABELS}


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    return {
        "rows": len(rows),
        "label_counts": counts,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
    }


def percentile(values: list[float], q: float) -> float | None:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return None
    if len(clean) == 1:
        return round_float(clean[0])
    pos = (len(clean) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return round_float(clean[low])
    weight = pos - low
    return round_float(clean[low] * (1.0 - weight) + clean[high] * weight)


def stats(values: list[float]) -> dict[str, Any]:
    clean = [value for value in values if math.isfinite(value)]
    return {
        "count": len(clean),
        "median": percentile(clean, 0.50),
        "p25": percentile(clean, 0.25),
        "p75": percentile(clean, 0.75),
        "min": round_float(min(clean)) if clean else None,
        "max": round_float(max(clean)) if clean else None,
    }


def group_counts(values: list[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(str(item) for item in values).items())}


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "stage10_6_bucket": row.get("stage10_6_bucket"),
        "R0_label_for_audit": row.get("R0_label_for_audit"),
        "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
        "stage10_4_reason": row.get("stage10_4_reason"),
        "stage10_6_reason": row.get("stage10_6_reason"),
        "feature_snapshot": {
            key: round_float(field(row, key))
            for key in (
                "safe_transition_support",
                "target_structure_support",
                "multicam_positive_v6_1",
                "num_positive_cameras",
                "positive_camera_entropy",
                "front_risk_tail",
                "max_camera_risk_tail",
                "max_nonfront_risk",
                "front_free_space_crossing_tail",
                "front_boundary_damage_tail",
                "max_target_gain",
                "low_confidence_semantic_ratio",
            )
        },
    }


def bucket_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_bucket[str(row.get("stage10_6_bucket"))].append(row)
    return {
        bucket: {
            **metric(by_bucket.get(bucket, [])),
            "features": {
                key: stats([field(row, key) for row in by_bucket.get(bucket, [])])
                for key in FEATURES
            },
            "risk_tail_status_counts": group_counts([row.get("risk_tail_status") for row in by_bucket.get(bucket, [])]),
            "low_confidence_status_counts": group_counts(
                [row.get("low_confidence_status") for row in by_bucket.get(bucket, [])]
            ),
            "example_rows": [compact_row(row) for row in by_bucket.get(bucket, [])[:8]],
        }
        for bucket in BUCKETS
    }


def auc(pos_values: list[float], neg_values: list[float]) -> float | None:
    pos = [value for value in pos_values if math.isfinite(value)]
    neg = [value for value in neg_values if math.isfinite(value)]
    if not pos or not neg:
        return None
    wins = 0.0
    for pos_value in pos:
        for neg_value in neg:
            if pos_value > neg_value:
                wins += 1.0
            elif pos_value == neg_value:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def best_threshold(pos_rows: list[dict[str, Any]], neg_rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    values = sorted(
        {
            field(row, key)
            for row in [*pos_rows, *neg_rows]
            if math.isfinite(field(row, key))
        }
    )
    if not values:
        return None
    thresholds: list[float] = [values[0] - 1e-9, values[-1] + 1e-9]
    thresholds.extend((values[index] + values[index + 1]) / 2.0 for index in range(len(values) - 1))
    best: dict[str, Any] | None = None
    for direction in (">=", "<="):
        for threshold in thresholds:
            pos_hits = [row for row in pos_rows if feature_passes(row, (key, direction, threshold))]
            neg_hits = [row for row in neg_rows if feature_passes(row, (key, direction, threshold))]
            recall = len(pos_hits) / max(1, len(pos_rows))
            specificity = (len(neg_rows) - len(neg_hits)) / max(1, len(neg_rows))
            precision = len(pos_hits) / max(1, len(pos_hits) + len(neg_hits))
            item = {
                "feature": key,
                "description": FEATURE_DESCRIPTIONS.get(key, key),
                "direction": direction,
                "threshold": round_float(threshold),
                "balanced_accuracy": round_float((recall + specificity) / 2.0),
                "precision_for_left_bucket": round_float(precision),
                "left_recall": round_float(recall),
                "right_specificity": round_float(specificity),
                "left_rows_selected": len(pos_hits),
                "right_rows_absorbed": len(neg_hits),
            }
            if best is None or (item["balanced_accuracy"] or 0.0) > (best["balanced_accuracy"] or 0.0):
                best = item
    return best


def pairwise_separation(
    rows: list[dict[str, Any]],
    left_bucket: str,
    right_bucket: str,
    question: str,
) -> dict[str, Any]:
    left = [row for row in rows if row.get("stage10_6_bucket") == left_bucket]
    right = [row for row in rows if row.get("stage10_6_bucket") == right_bucket]
    feature_rows: list[dict[str, Any]] = []
    for key in FEATURES:
        raw_auc = auc([field(row, key) for row in left], [field(row, key) for row in right])
        threshold = best_threshold(left, right, key)
        if raw_auc is None or threshold is None:
            continue
        abs_auc = max(raw_auc, 1.0 - raw_auc)
        feature_rows.append(
            {
                "feature": key,
                "description": FEATURE_DESCRIPTIONS.get(key, key),
                "auc_left_higher": round_float(raw_auc),
                "absolute_auc": round_float(abs_auc),
                "left_tends": "higher" if raw_auc >= 0.5 else "lower",
                "best_single_feature_rule": threshold,
            }
        )
    feature_rows = sorted(
        feature_rows,
        key=lambda item: (
            item["best_single_feature_rule"]["balanced_accuracy"] or 0.0,
            item["absolute_auc"] or 0.0,
        ),
        reverse=True,
    )
    best = feature_rows[0] if feature_rows else {}
    best_balanced = ((best.get("best_single_feature_rule") or {}).get("balanced_accuracy")) or 0.0
    best_auc = best.get("absolute_auc") or 0.0
    single_case_limit = len(left) < 2 or len(right) < 2
    if single_case_limit and best_balanced >= 0.80:
        separability = "yes_single_case_limit"
    elif best_balanced >= 0.75 and best_auc >= 0.70:
        separability = "yes"
    elif best_balanced >= 0.60 or best_auc >= 0.60:
        separability = "weak"
    else:
        separability = "no"
    return {
        "question": question,
        "left_bucket": left_bucket,
        "right_bucket": right_bucket,
        "left_rows": len(left),
        "right_rows": len(right),
        "separability": separability,
        "best_features": feature_rows[:10],
        "primary_prewriteback_evidence": [
            item["description"] for item in feature_rows[:4]
        ],
        "labels_used_only_to_define_audit_buckets": True,
    }


def feature_passes(row: dict[str, Any], condition: tuple[str, str, float]) -> bool:
    key, op, threshold = condition
    value = field(row, key)
    if not math.isfinite(value):
        return False
    if op == ">=":
        return value >= threshold
    return value <= threshold


def condition_text(condition: tuple[str, str, float]) -> str:
    key, op, threshold = condition
    return f"{key}{op}{threshold:g}"


def candidate_conditions() -> list[tuple[str, str, float]]:
    specs = [
        ("safe_transition_support", ">=", (0.40, 0.45, 0.50, 0.55, 0.60)),
        ("target_structure_support", ">=", (0.35, 0.40, 0.45, 0.50)),
        ("multicam_positive_v6_1", ">=", (0.22, 0.25, 0.30, 0.35)),
        ("num_positive_cameras", ">=", (2.0, 3.0, 4.0)),
        ("positive_camera_entropy", "<=", (0.94, 0.95, 0.96)),
        ("front_risk_tail", "<=", (0.85, 0.88, 0.90)),
        ("max_camera_risk_tail", "<=", (0.75, 0.80, 0.85, 0.90)),
        ("max_nonfront_risk", "<=", (0.15, 0.20, 0.30, 0.40)),
        ("front_boundary_damage_tail", "<=", (0.50, 0.75, 1.00)),
        ("front_free_space_crossing_tail", "<=", (0.70, 0.90, 1.00)),
        ("low_confidence_semantic_ratio", "<=", (0.04, 0.05, 0.06)),
        ("max_target_gain", ">=", (0.015, 0.020, 0.030)),
    ]
    return [(key, op, float(threshold)) for key, op, thresholds in specs for threshold in thresholds]


def evaluate_quality_trigger(rows: list[dict[str, Any]], conditions: tuple[tuple[str, str, float], ...]) -> dict[str, Any]:
    selected = [row for row in rows if all(feature_passes(row, condition) for condition in conditions)]
    by_bucket = {bucket: [row for row in selected if row.get("stage10_6_bucket") == bucket] for bucket in BUCKETS}
    quality = by_bucket["quality_candidate"]
    secondary = by_bucket["secondary_risk_defer"]
    r0_safe = by_bucket["R0_safe_accept"]
    risk_conflict = by_bucket["risk_conflict_defer"]
    return {
        "name": " & ".join(condition_text(condition) for condition in conditions),
        "conditions": [
            {
                "feature": key,
                "description": FEATURE_DESCRIPTIONS.get(key, key),
                "op": op,
                "threshold": round_float(threshold),
            }
            for key, op, threshold in conditions
        ],
        "selected_rows": len(selected),
        "quality_candidate_rows": len(quality),
        "secondary_risk_rows_absorbed": len(secondary),
        "R0_safe_rows_absorbed": len(r0_safe),
        "risk_conflict_rows_absorbed": len(risk_conflict),
        "precision_vs_secondary": round_float(len(quality) / max(1, len(quality) + len(secondary))),
        "precision_among_all_stage10_6_buckets": round_float(len(quality) / max(1, len(selected))),
        "quality_recall": round_float(len(quality) / max(1, sum(1 for row in rows if row.get("stage10_6_bucket") == "quality_candidate"))),
        "bucket_counts": {bucket: metric(items) for bucket, items in by_bucket.items()},
        "example_rows": [compact_row(row) for row in quality[:8]],
        "rule_inputs_are_prewriteback": True,
        "labels_used_for_rule_execution": False,
        "labels_used_for_threshold_selection_in_this_audit": True,
    }


def trigger_rank(item: dict[str, Any]) -> tuple[int, int, float, float, int, int, int]:
    return (
        -int(item["secondary_risk_rows_absorbed"]),
        int(item["quality_candidate_rows"]),
        float(item["precision_vs_secondary"] or 0.0),
        float(item["quality_recall"] or 0.0),
        -int(item["R0_safe_rows_absorbed"]),
        -int(item["risk_conflict_rows_absorbed"]),
        -len(item["conditions"]),
    )


def balanced_trigger_rank(item: dict[str, Any]) -> tuple[int, float, int, int, int]:
    return (
        int(item["quality_candidate_rows"]),
        float(item["precision_vs_secondary"] or 0.0),
        -int(item["secondary_risk_rows_absorbed"]),
        -int(item["R0_safe_rows_absorbed"]),
        -int(item["risk_conflict_rows_absorbed"]),
    )


def build_quality_trigger_scan(rows: list[dict[str, Any]]) -> dict[str, Any]:
    conditions = candidate_conditions()
    evaluated: list[dict[str, Any]] = []
    for size in (1, 2, 3, 4):
        for combo in itertools.combinations(conditions, size):
            keys = [condition[0] for condition in combo]
            if len(keys) != len(set(keys)):
                continue
            result = evaluate_quality_trigger(rows, combo)
            if result["quality_candidate_rows"] > 0:
                evaluated.append(result)
    ranked = sorted(evaluated, key=trigger_rank, reverse=True)
    secondary_limited = [item for item in evaluated if item["secondary_risk_rows_absorbed"] <= 5]
    balanced = sorted(secondary_limited, key=balanced_trigger_rank, reverse=True)
    best_conservative = ranked[0] if ranked else {}
    best_balanced = balanced[0] if balanced else {}
    return {
        "schema_version": "calibguard.stage10_7_quality_trigger_scan.v1",
        "ready": True,
        "search_space": {
            "conditions": len(conditions),
            "evaluated_conjunctions": len(evaluated),
            "max_rule_size": 4,
            "features_are_prewriteback": True,
        },
        "best_conservative_quality_trigger": best_conservative,
        "best_balanced_quality_trigger_allowing_up_to_5_secondary": best_balanced,
        "top_conservative_candidates": ranked[:12],
        "top_balanced_candidates": balanced[:12],
        "interpretation": {
            "conservative_trigger_clean": bool(
                best_conservative
                and best_conservative.get("quality_candidate_rows", 0) > 0
                and best_conservative.get("secondary_risk_rows_absorbed") == 0
                and best_conservative.get("risk_conflict_rows_absorbed") == 0
            ),
            "conservative_trigger_recovers_majority_of_quality_bucket": bool(
                best_conservative and float(best_conservative.get("quality_recall") or 0.0) >= 0.50
            ),
            "balanced_trigger_absorbs_secondary_risk": bool(
                best_balanced and int(best_balanced.get("secondary_risk_rows_absorbed", 0) or 0) > 0
            ),
        },
        "labels_used_for_trigger_execution": False,
        "labels_used_for_audit_ranking": True,
    }


def build_report(rows: list[dict[str, Any]], stage10_6_veto: dict[str, Any], stage10_6_report: dict[str, Any]) -> dict[str, Any]:
    profile = bucket_profile(rows)
    comparisons = [
        pairwise_separation(
            rows,
            "quality_candidate",
            "secondary_risk_defer",
            "Can quality candidates be separated from secondary-risk no-risk rows using only prewriteback evidence?",
        ),
        pairwise_separation(
            rows,
            "quality_candidate",
            "R0_safe_accept",
            "Do quality candidates have a distinct evidence shape from R0-safe accepts?",
        ),
        pairwise_separation(
            rows,
            "R0_safe_accept",
            "risk_conflict_defer",
            "Does the targeted veto separate R0-safe accept from the remaining risk-conflict row?",
        ),
    ]
    trigger_scan = build_quality_trigger_scan(rows)
    best = trigger_scan.get("best_conservative_quality_trigger") or {}
    quality_vs_secondary = comparisons[0]
    r0_vs_quality = comparisons[1]
    r0_vs_conflict = comparisons[2]
    targeted_triggered = stage10_6_veto.get("triggered_current_stage10_4_accept") or {}
    targeted_small_retained = int(stage10_6_veto.get("small_v6_retained_if_added_after_stage10_4", 0) or 0)
    prewriteback_subset_found = (
        bool(best)
        and int(best.get("quality_candidate_rows", 0) or 0) > 0
        and int(best.get("secondary_risk_rows_absorbed", 0) or 0) == 0
        and int(best.get("risk_conflict_rows_absorbed", 0) or 0) == 0
    )
    majority_quality_found = bool(best) and float(best.get("quality_recall") or 0.0) >= 0.50
    stable_quality_vs_secondary = quality_vs_secondary.get("separability") == "yes"
    exact_bucket_online_ready = stable_quality_vs_secondary and majority_quality_found
    return {
        "schema_version": "calibguard.stage10_7_quality_bucket_prewriteback_trigger_audit.v1",
        "ready": True,
        "stage": "stage10_7_quality_bucket_prewriteback_trigger_audit",
        "scope": "stage10_6_111_action_rows_only",
        "inputs": {
            "stage10_6_action_table": rel(STAGE10_6_ACTION_TABLE),
            "stage10_6_targeted_veto_audit": rel(STAGE10_6_TARGETED_VETO_AUDIT),
            "stage10_6_report": rel(STAGE10_6_REPORT),
        },
        "input_stage10_6_reference": {
            "stage10_6_topline": stage10_6_report.get("stage10_6_topline"),
            "claim_boundary": stage10_6_report.get("claim_boundary"),
        },
        "bucket_profile": profile,
        "pairwise_prewriteback_separability": comparisons,
        "quality_trigger_scan": trigger_scan,
        "stage10_7_topline": {
            "quality_vs_secondary_risk": {
                "separability": quality_vs_secondary.get("separability"),
                "best_prewriteback_features": quality_vs_secondary.get("primary_prewriteback_evidence"),
            },
            "quality_vs_R0_safe": {
                "separability": r0_vs_quality.get("separability"),
                "best_prewriteback_features": r0_vs_quality.get("primary_prewriteback_evidence"),
            },
            "R0_safe_vs_risk_conflict": {
                "separability": r0_vs_conflict.get("separability"),
                "best_prewriteback_features": r0_vs_conflict.get("primary_prewriteback_evidence"),
                "single_harmful_case_limit": True,
            },
            "conservative_quality_trigger": {
                "quality_candidate_rows": best.get("quality_candidate_rows"),
                "secondary_risk_rows_absorbed": best.get("secondary_risk_rows_absorbed"),
                "R0_safe_rows_absorbed": best.get("R0_safe_rows_absorbed"),
                "risk_conflict_rows_absorbed": best.get("risk_conflict_rows_absorbed"),
                "quality_recall": best.get("quality_recall"),
                "conditions": best.get("conditions"),
            },
            "targeted_veto_context": {
                "triggered_current_stage10_4_accept": targeted_triggered,
                "small_v6_retained_if_added_after_stage10_4": targeted_small_retained,
            },
        },
        "pass_fail_against_stage10_7_bar": {
            "exact_43_quality_bucket_label_oracle_free": exact_bucket_online_ready,
            "conservative_quality_subset_prewriteback_trigger_found": prewriteback_subset_found,
            "quality_vs_secondary_risk_stably_separable": stable_quality_vs_secondary,
            "quality_trigger_recovers_majority_of_43": majority_quality_found,
            "targeted_veto_still_narrow_on_stage10_6_inputs": (
                int((targeted_triggered.get("label_counts") or {}).get("harmful", 0) or 0) == 1
                and targeted_small_retained == 15
            ),
            "uses_only_prewriteback_features_for_trigger_execution": True,
        },
        "claim_boundary": {
            "stage10_7_supports_quality_bucket_as_online_action": False,
            "stage10_7_supports_conservative_quality_subset_candidate": prewriteback_subset_found,
            "quality_bucket_is_not_pure_label_hallucination": prewriteback_subset_found,
            "exact_43_quality_candidate_bucket_still_audit_only": not exact_bucket_online_ready,
            "stage10_8_final_policy_table_freeze_ready": False,
            "ordinary_safe_gate_complete": False,
            "deployable_full_policy_ready": False,
            "do_not_start_full_68298": True,
            "do_not_start_oof_learning": True,
            "do_not_start_deepsets": True,
            "labels_used_for_trigger_execution": False,
            "labels_used_for_audit_bucket_definitions_and_threshold_ranking": True,
            "why_not_final": [
                "Quality-vs-secondary separation is weak in single-feature and simple-rule audits.",
                "The clean prewriteback quality trigger recovers only a subset of the 43 quality candidates.",
                "The risk-conflict veto check has only one harmful row in this Stage 10.6 scope.",
            ],
        },
        "status_note": (
            "freeze Stage 10.8 only with quality as audit/subset candidate, or run a controlled wider slice "
            "before promoting quality_candidate to an online action"
        ),
        "outputs": {
            "quality_bucket_prewriteback_trigger_audit": rel(TRIGGER_AUDIT),
        },
    }


def main() -> None:
    action_table = read_json(STAGE10_6_ACTION_TABLE)
    stage10_6_veto = read_json(STAGE10_6_TARGETED_VETO_AUDIT)
    stage10_6_report = read_json(STAGE10_6_REPORT)
    rows = list(action_table.get("rows") or [])
    failures: list[str] = []
    if not action_table.get("ready") or not rows:
        failures.append(f"missing Stage 10.6 action table: {rel(STAGE10_6_ACTION_TABLE)}")
    if not stage10_6_veto.get("ready"):
        failures.append(f"missing Stage 10.6 targeted veto audit: {rel(STAGE10_6_TARGETED_VETO_AUDIT)}")
    if not stage10_6_report.get("ready"):
        failures.append(f"missing Stage 10.6 report: {rel(STAGE10_6_REPORT)}")
    if failures:
        payload = {
            "ready": False,
            "stage": "stage10_7_quality_bucket_prewriteback_trigger_audit",
            "failures": failures,
        }
        write_json(TRIGGER_AUDIT, payload)
        raise SystemExit(1)

    report = build_report(rows, stage10_6_veto, stage10_6_report)
    write_json(TRIGGER_AUDIT, report)
    print(
        json.dumps(
            {
                "ready": True,
                "stage": report["stage"],
                "stage10_7_topline": report["stage10_7_topline"],
                "pass_fail_against_stage10_7_bar": report["pass_fail_against_stage10_7_bar"],
                "claim_boundary": report["claim_boundary"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
