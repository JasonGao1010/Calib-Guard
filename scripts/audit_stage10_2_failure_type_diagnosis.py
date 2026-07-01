#!/usr/bin/env python3
"""Diagnose Stage 10.2 Gate F failure types after ordinary-1950 expansion."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_1_ordinary_1950_multicam_expansion as stage10_1  # noqa: E402
import audit_stage9_v6_1_veto_preserving_multicam_gate as v6_1  # noqa: E402


ORDINARY_DECISION_TABLE = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_table.json"
ORDINARY_REPORT = ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_expansion_report.json"
ORDINARY_COVERAGE = ROOT / "outputs" / "stage10_1_ordinary_1950_coverage_decomposition.json"
ORDINARY_THRESHOLD = ROOT / "outputs" / "stage10_1_ordinary_1950_threshold_sensitivity.json"
ORDINARY_ABLATION = ROOT / "outputs" / "stage10_1_ordinary_1950_ablation_controls.json"
ORDINARY_BOOTSTRAP = ROOT / "outputs" / "stage10_1_ordinary_1950_bootstrap_uncertainty.json"
SMALL_DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"

HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_2_harmful_accept_autopsy.json"
NO_RISK_DECOMPOSITION = ROOT / "outputs" / "stage10_2_no_risk_accept_decomposition.json"
SHIFT_AUDIT = ROOT / "outputs" / "stage10_2_small_vs_ordinary_shift_audit.json"
COMPONENT_FAILURE = ROOT / "outputs" / "stage10_2_gate_f_component_failure_audit.json"
STATUS_NOTE_PATH = ROOT / "outputs" / "stage10_2_design_status.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
RWISE = ("R1", "R2", "R3", "R4", "R5")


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


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return round(result, digits)


def percentile(values: list[float], q: float) -> float | None:
    clean = sorted(float(value) for value in values if math.isfinite(float(value)))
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


def stats(values: list[Any]) -> dict[str, Any]:
    clean = [num(value, math.nan) for value in values]
    clean = [value for value in clean if math.isfinite(value)]
    if not clean:
        return {"count": 0, "median": None, "p25": None, "p75": None, "min": None, "max": None}
    return {
        "count": len(clean),
        "median": percentile(clean, 0.50),
        "p25": percentile(clean, 0.25),
        "p75": percentile(clean, 0.75),
        "min": round_float(min(clean)),
        "max": round_float(max(clean)),
    }


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def group_counts(values: list[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(str(item) for item in values).items())}


def primary(row: dict[str, Any], key: str) -> Any:
    return (row.get("primary_evidence") or {}).get(key)


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    return {key: str((row.get("R1_R5_labels_for_audit") or {}).get(key) or "missing") for key in RWISE}


def has_r1_or_r5_beneficial(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial"


def has_secondary_harm(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return any(labels.get(key) == "harmful" for key in RWISE)


def is_all_secondary_neutral(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return all(labels.get(key) == "no_risk_change" for key in RWISE)


def enriched_rows() -> dict[str, dict[str, Any]]:
    raw_rows = stage10_1.read_jsonl(stage10_1.DEFAULT_V6_ROWS)
    v53_rows = v6_1.load_v53(stage10_1.DEFAULT_V53_DATASET)
    rwise = stage10_1.load_rwise_labels(stage10_1.DEFAULT_STAGE5_LABELS)
    compact_rows = stage10_1.build_policy_rows(raw_rows, v53_rows, rwise)

    rows = v6_1.v6_positive.attach_features(raw_rows, v6_1.PositiveArgs())
    rows = v6_1.v6_risk.attach_risk(rows, v53_rows, v6_1.RiskArgs())
    rows = v6_1.attach_v6_1_features(rows, v53_rows)
    full_by_id = {str(row.get("candidate_id") or ""): row for row in rows}

    result: dict[str, dict[str, Any]] = {}
    for row in compact_rows:
        candidate_id = str(row.get("candidate_id") or "")
        full = full_by_id.get(candidate_id) or {}
        row = dict(row)
        row["positive_source_cameras"] = (full.get("stage9_v6_1_positive") or {}).get("positive_source_cameras") or []
        row["raw_camera_features"] = full.get("camera_features") or []
        result[candidate_id] = row
    return result


def top_positive_cameras(enriched: dict[str, Any], threshold: float = 0.20) -> list[dict[str, Any]]:
    cameras = list(enriched.get("positive_source_cameras") or [])
    selected = [
        {
            "camera": item.get("camera"),
            "positive_score": round_float(item.get("positive_score")),
        }
        for item in cameras
        if num(item.get("positive_score")) >= threshold
    ]
    if selected:
        return selected
    return [
        {
            "camera": item.get("camera"),
            "positive_score": round_float(item.get("positive_score")),
        }
        for item in cameras[:2]
    ]


def nonfront_risk_summary(enriched: dict[str, Any]) -> dict[str, Any]:
    tails = list(enriched.get("nonfront_tails") or [])
    ordered = sorted(tails, key=lambda item: num(item.get("top1_risk")), reverse=True)
    return {
        "max_nonfront_risk_tail": round_float(enriched.get("max_nonfront_risk")),
        "high_nonfront_tail_cameras": [
            {
                "camera": item.get("camera_name"),
                "top1_risk": round_float(item.get("top1_risk")),
                "free_space_crossing_tail": round_float(item.get("free_space_crossing_tail")),
                "boundary_damage_tail": round_float(item.get("boundary_damage_tail")),
            }
            for item in ordered
            if num(item.get("top1_risk")) >= 0.35
            or num(item.get("free_space_crossing_tail")) >= 1.0
            or num(item.get("boundary_damage_tail")) >= 0.50
        ],
    }


def risk_captured(row: dict[str, Any], enriched: dict[str, Any]) -> bool:
    return (
        str(row.get("risk_tail_status")) != "no_clear_risk_tail"
        or str(row.get("coverage_category")) == "true_harmful_like"
        or num(primary(row, "front_risk_tail")) >= 0.90
        or num(primary(row, "max_camera_risk_tail")) >= 0.90
        or num(enriched.get("max_nonfront_risk")) >= 0.35
        or num(enriched.get("front_free_space_crossing_tail")) >= 1.0
        or num(enriched.get("front_boundary_damage_tail")) >= 0.50
    )


def classify_harmful(row: dict[str, Any], enriched: dict[str, Any]) -> tuple[str, list[str]]:
    secondary: list[str] = []
    if risk_captured(row, enriched):
        secondary.append("risk_tail_captured")
    else:
        secondary.append("risk_tail_blind")
    if num(primary(row, "safe_transition_support")) >= 0.33:
        secondary.append("positive_transition_overrode_risk")
    if has_r1_or_r5_beneficial(row):
        return "D_r_conflict_harmful", secondary
    if risk_captured(row, enriched):
        return "B_risk_tail_captured_but_gate_ignored", secondary
    if num(primary(row, "multicam_positive_v6_1")) >= 0.18 or int(primary(row, "num_positive_cameras") or 0) >= 2:
        return "C_positive_evidence_misleading", secondary
    return "A_risk_tail_blind_spot", secondary


def build_harmful_autopsy(
    ordinary_rows: list[dict[str, Any]],
    enriched_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    harmful_accept = [
        row
        for row in ordinary_rows
        if row.get("decision") == "accept" and row.get("R0_label_for_audit") == "harmful"
    ]
    autopsy_rows: list[dict[str, Any]] = []
    for row in harmful_accept:
        candidate_id = str(row.get("candidate_id") or "")
        enriched = enriched_by_id.get(candidate_id) or {}
        failure_type, secondary = classify_harmful(row, enriched)
        front_tail = {
            "front_risk_tail": round_float(primary(row, "front_risk_tail")),
            "front_top1_risk": round_float(enriched.get("front_top1_risk")),
            "front_top10_risk_mass": round_float(enriched.get("front_top10_risk_mass")),
            "front_risk_token_fraction": round_float(enriched.get("front_risk_token_fraction")),
            "front_risk_sweep_repeat_fraction": round_float(enriched.get("front_risk_sweep_repeat_fraction")),
            "front_free_space_crossing_tail": round_float(enriched.get("front_free_space_crossing_tail")),
            "front_boundary_damage_tail": round_float(enriched.get("front_boundary_damage_tail")),
            "front_semantic_damage_tail": round_float(enriched.get("front_semantic_damage_tail")),
        }
        autopsy_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "failure_type": failure_type,
                "secondary_signals": secondary,
                "why_gate_f_passed": {
                    "gate_e_pass": row.get("gate_e_pass"),
                    "gate_f_pass": row.get("gate_f_pass"),
                    "decision_reason": row.get("decision_reason"),
                    "risk_tail_status": row.get("risk_tail_status"),
                    "positive_status": row.get("positive_status"),
                    "low_confidence_status": row.get("low_confidence_status"),
                    "threshold_sensitivity_status": row.get("threshold_sensitivity_status"),
                },
                "multicam_positive_sources": {
                    "num_positive_cameras": int(primary(row, "num_positive_cameras") or 0),
                    "positive_cameras_ge_0_20": top_positive_cameras(enriched),
                    "all_camera_positive_scores": [
                        {
                            "camera": item.get("camera"),
                            "positive_score": round_float(item.get("positive_score")),
                        }
                        for item in list(enriched.get("positive_source_cameras") or [])
                    ],
                    "multicam_positive_v6_1": round_float(primary(row, "multicam_positive_v6_1")),
                    "safe_transition_support": round_float(primary(row, "safe_transition_support")),
                    "target_structure_support": round_float(primary(row, "target_structure_support")),
                },
                "risk_tail_checks": {
                    "cam_front": front_tail,
                    "nonfront": nonfront_risk_summary(enriched),
                    "risk_tail_captured": risk_captured(row, enriched),
                },
                "semantic_and_conflict_checks": {
                    "low_confidence_semantic_ratio": round_float(primary(row, "low_confidence_semantic_ratio")),
                    "low_confidence_filter_triggered": row.get("low_confidence_status") != "within_gate_e_threshold",
                    "free_space_boundary_depth_conflict_observed": bool(
                        num(enriched.get("front_free_space_crossing_tail")) >= 1.0
                        or num(enriched.get("front_boundary_damage_tail")) >= 0.50
                        or any(num(item.get("depth_conflict_tail")) > 0.0 for item in enriched.get("nonfront_tails") or [])
                    ),
                },
                "rwise_check": {
                    "R0": row.get("R0_label_for_audit"),
                    **rlabels(row),
                    "r_conflict_harmful": has_r1_or_r5_beneficial(row),
                },
                "labels_used_only_for_audit": True,
            }
        )
    type_counts = group_counts([row["failure_type"] for row in autopsy_rows])
    return {
        "schema_version": "calibguard.stage10_2_harmful_accept_autopsy.v1",
        "ready": True,
        "stage": "stage10_2_failure_type_diagnosis",
        "scope": "ordinary_1950_gate_f_accept_harmful_only",
        "harmful_accept_count": len(autopsy_rows),
        "failure_type_counts": type_counts,
        "summary": {
            "risk_captured_rows": sum(1 for row in autopsy_rows if row["risk_tail_checks"]["risk_tail_captured"]),
            "risk_blind_or_positive_misleading_rows": sum(1 for row in autopsy_rows if not row["risk_tail_checks"]["risk_tail_captured"]),
            "r_conflict_rows": sum(1 for row in autopsy_rows if row["rwise_check"]["r_conflict_harmful"]),
            "low_confidence_filter_triggered_rows": sum(
                1 for row in autopsy_rows if row["semantic_and_conflict_checks"]["low_confidence_filter_triggered"]
            ),
        },
        "rows": autopsy_rows,
        "interpretation": (
            "Most harmful accepts are not coverage failures. They either already carry risk-tail evidence that Gate F "
            "did not use strongly enough, or they expose positive evidence that remains R0-misaligned."
        ),
    }


def no_risk_bucket(row: dict[str, Any]) -> str:
    if has_r1_or_r5_beneficial(row):
        return "R1_R5_beneficial_no_risk"
    if has_secondary_harm(row):
        return "secondary_risk_no_risk"
    if is_all_secondary_neutral(row):
        return "true_neutral_no_risk"
    return "ambiguous_low_observable_no_risk"


def feature_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "num_positive_cameras": stats([primary(row, "num_positive_cameras") for row in rows]),
        "multicam_positive_v6_1": stats([primary(row, "multicam_positive_v6_1") for row in rows]),
        "safe_transition_support": stats([primary(row, "safe_transition_support") for row in rows]),
        "front_risk_tail": stats([primary(row, "front_risk_tail") for row in rows]),
        "max_camera_risk_tail": stats([primary(row, "max_camera_risk_tail") for row in rows]),
        "low_confidence_semantic_ratio": stats([primary(row, "low_confidence_semantic_ratio") for row in rows]),
        "best_projected_points": stats([primary(row, "best_projected_points") for row in rows]),
        "coverage_category_counts": group_counts([row.get("coverage_category") for row in rows]),
        "risk_tail_status_counts": group_counts([row.get("risk_tail_status") for row in rows]),
    }


def build_no_risk_decomposition(ordinary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [
        row
        for row in ordinary_rows
        if row.get("decision") == "accept" and row.get("R0_label_for_audit") == "no_risk_change"
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[no_risk_bucket(row)].append(row)

    examples = {
        bucket: [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "coverage_category": row.get("coverage_category"),
                "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
                "primary_evidence": row.get("primary_evidence"),
                "risk_tail_status": row.get("risk_tail_status"),
            }
            for row in items[:12]
        ]
        for bucket, items in sorted(grouped.items())
    }
    return {
        "schema_version": "calibguard.stage10_2_no_risk_accept_decomposition.v1",
        "ready": True,
        "stage": "stage10_2_failure_type_diagnosis",
        "scope": "ordinary_1950_gate_f_accept_no_risk_only",
        "no_risk_accept_count": len(rows),
        "bucket_counts": {
            bucket: {
                "rows": len(items),
                "fraction_of_no_risk_accept": round_float(len(items) / max(1, len(rows))),
                "feature_summary": feature_summary(items),
            }
            for bucket, items in sorted(grouped.items())
        },
        "rwise_summary": {
            key: group_counts([rlabels(row).get(key) for row in rows])
            for key in RWISE
        },
        "examples": examples,
        "interpretation": (
            "The no-risk accept problem is not pure neutral noise. A minority is R1/R5-beneficial, while a larger "
            "part is secondary-risk no-risk and is not merged into an R0-safe accept claim."
        ),
        "labels_used_only_for_audit": True,
    }


def accept_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("decision") == "accept"]


def table_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = accept_rows(rows)
    return {
        "candidate_rows": len(rows),
        "accept_rows": len(accepted),
        "accept_label_counts": label_counts(accepted),
        "accept_rate": round_float(len(accepted) / max(1, len(rows))),
        "accept_feature_summary": feature_summary(accepted),
    }


def build_shift_audit(ordinary_rows: list[dict[str, Any]], small_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordinary_accept = accept_rows(ordinary_rows)
    small_accept = accept_rows(small_rows)
    ordinary_ids = {str(row.get("candidate_id") or "") for row in ordinary_accept}
    small_ids = {str(row.get("candidate_id") or "") for row in small_accept}
    overlap_ids = ordinary_ids & small_ids
    new_accept = [row for row in ordinary_accept if str(row.get("candidate_id") or "") not in small_ids]
    overlap_accept = [row for row in ordinary_accept if str(row.get("candidate_id") or "") in overlap_ids]
    no_risk_accept = [row for row in ordinary_accept if row.get("R0_label_for_audit") == "no_risk_change"]
    harmful_accept = [row for row in ordinary_accept if row.get("R0_label_for_audit") == "harmful"]
    return {
        "schema_version": "calibguard.stage10_2_small_vs_ordinary_shift_audit.v1",
        "ready": True,
        "stage": "stage10_2_failure_type_diagnosis",
        "comparison": {
            "small_v6_scope": table_summary(small_rows),
            "ordinary_1950": table_summary(ordinary_rows),
            "ordinary_accept_overlap_with_small_accept": {
                "rows": len(overlap_accept),
                "label_counts": label_counts(overlap_accept),
            },
            "ordinary_new_accept_outside_small_accept": {
                "rows": len(new_accept),
                "label_counts": label_counts(new_accept),
                "feature_summary": feature_summary(new_accept),
            },
        },
        "ordinary_failure_focus": {
            "harmful_accept_by_coverage_category": group_counts([row.get("coverage_category") for row in harmful_accept]),
            "no_risk_accept_by_coverage_category": group_counts([row.get("coverage_category") for row in no_risk_accept]),
            "ordinary_no_risk_decomposition_counts": group_counts([no_risk_bucket(row) for row in no_risk_accept]),
        },
        "shift_tests": {
            "small_accepts_retained_in_ordinary_table": len(overlap_ids),
            "new_accepts_are_mostly_no_risk": label_counts(new_accept).get("no_risk_change", 0) > label_counts(new_accept).get("beneficial", 0),
            "ordinary_positive_camera_count_not_obviously_lower": (
                feature_summary(ordinary_accept)["num_positive_cameras"]["median"]
                >= feature_summary(small_accept)["num_positive_cameras"]["median"]
            ),
            "ordinary_no_risk_front_conflict_common": group_counts([row.get("coverage_category") for row in no_risk_accept]).get(
                "risk_conflict", 0
            )
            > group_counts([row.get("coverage_category") for row in no_risk_accept]).get("positive_but_R0_no_risk", 0),
        },
        "interpretation": (
            "The small-scope accept bucket largely survives, but ordinary expansion adds many easy-looking accepts "
            "whose positive evidence is not R0-aligned. This is a selection-distribution shift, not a cache failure."
        ),
    }


def count_rows(rows: list[dict[str, Any]], predicate: Any) -> int:
    return sum(1 for row in rows if predicate(row))


def build_component_failure(
    ordinary_rows: list[dict[str, Any]],
    harmful_autopsy: dict[str, Any],
    no_risk_decomp: dict[str, Any],
    report: dict[str, Any],
    coverage: dict[str, Any],
    threshold: dict[str, Any],
    ablation: dict[str, Any],
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    accepted = accept_rows(ordinary_rows)
    harmful = [row for row in accepted if row.get("R0_label_for_audit") == "harmful"]
    no_risk = [row for row in accepted if row.get("R0_label_for_audit") == "no_risk_change"]
    harmful_type_counts = harmful_autopsy.get("failure_type_counts") or {}
    no_risk_counts = {
        bucket: int((payload or {}).get("rows", 0))
        for bucket, payload in (no_risk_decomp.get("bucket_counts") or {}).items()
    }
    strict_only = ablation.get("gate_e_without_strict_gate_f_defer_rules") or {}
    positive_only = ablation.get("no_risk_tail_v6_positive_only") or {}
    actual = ablation.get("actual_gate_f") or {}
    return {
        "schema_version": "calibguard.stage10_2_gate_f_component_failure_audit.v1",
        "ready": True,
        "stage": "stage10_2_failure_type_diagnosis",
        "scope": "ordinary_1950_gate_f_components",
        "component_summary": {
            "coverage_component": {
                "verdict": "not_primary_failure",
                "coverage_failure_ratio": coverage.get("coverage_failure_ratio"),
                "inputs_ready": report.get("inputs_ready"),
            },
            "positive_side": {
                "verdict": "primary_failure",
                "accepted_not_R0_beneficial": len(harmful) + len(no_risk),
                "no_risk_accept_count": len(no_risk),
                "secondary_risk_no_risk_count": no_risk_counts.get("secondary_risk_no_risk", 0),
                "R1_R5_beneficial_no_risk_count": no_risk_counts.get("R1_R5_beneficial_no_risk", 0),
                "true_neutral_no_risk_count": no_risk_counts.get("true_neutral_no_risk", 0),
            },
            "risk_tail_side": {
                "verdict": "partial_failure",
                "harmful_accept_count": len(harmful),
                "risk_tail_captured_rows": (harmful_autopsy.get("summary") or {}).get("risk_captured_rows"),
                "risk_blind_or_positive_misleading_rows": (harmful_autopsy.get("summary") or {}).get(
                    "risk_blind_or_positive_misleading_rows"
                ),
                "risk_tail_captured_but_gate_ignored": harmful_type_counts.get(
                    "B_risk_tail_captured_but_gate_ignored", 0
                ),
            },
            "low_confidence_side": {
                "verdict": "not_primary_failure",
                "accepted_above_low_confidence_threshold": count_rows(
                    accepted, lambda row: row.get("low_confidence_status") != "within_gate_e_threshold"
                ),
                "harmful_above_low_confidence_threshold": count_rows(
                    harmful, lambda row: row.get("low_confidence_status") != "within_gate_e_threshold"
                ),
            },
            "safe_transition_side": {
                "verdict": "weak_secondary_filter",
                "harmful_accept_safe_transition_below_0_33": count_rows(
                    harmful, lambda row: num(primary(row, "safe_transition_support")) < 0.33
                ),
                "no_risk_accept_safe_transition_below_0_33": count_rows(
                    no_risk, lambda row: num(primary(row, "safe_transition_support")) < 0.33
                ),
                "threshold_local_effect": (threshold.get("sensitivity_summary") or {}).get(
                    "weak_transition_defer_safe_transition_threshold"
                ),
            },
            "strict_defer_rules": {
                "actual_gate_f": actual,
                "without_strict_gate_f_defer_rules": strict_only,
                "positive_only_without_risk_tail": positive_only,
                "ablation_interpretation": ablation.get("interpretation"),
            },
        },
        "bootstrap_context": bootstrap.get("bootstrap_gate_f_ci"),
        "interpretation": (
            "Gate F still uses meaningful multicam and risk-tail evidence, but the ordinary failure is dominated by "
            "positive-side semantic misalignment and a risk-tail combination rule that is too weak for captured harmful rows."
        ),
    }


def build_status_note(
    harmful_autopsy: dict[str, Any],
    no_risk_decomp: dict[str, Any],
    shift_audit: dict[str, Any],
    component_failure: dict[str, Any],
) -> dict[str, Any]:
    harmful_summary = harmful_autopsy.get("summary") or {}
    no_risk_counts = {
        bucket: int((payload or {}).get("rows", 0))
        for bucket, payload in (no_risk_decomp.get("bucket_counts") or {}).items()
    }
    risk_captured = int(harmful_summary.get("risk_captured_rows") or 0)
    harmful_total = int(harmful_autopsy.get("harmful_accept_count") or 0)
    r_aware_no_risk = no_risk_counts.get("R1_R5_beneficial_no_risk", 0)
    secondary_no_risk = no_risk_counts.get("secondary_risk_no_risk", 0)
    true_neutral = no_risk_counts.get("true_neutral_no_risk", 0)
    if secondary_no_risk >= r_aware_no_risk:
        next_design = "rewrite_positive_with_secondary_risk_defer_and_r_aware_split"
    elif risk_captured >= max(1, harmful_total // 2):
        next_design = "add_veto_then_split_r0_accept_from_confidence_quality_accept"
    else:
        next_design = "return_to_positive_evidence_redesign_before_any_policy_learning"
    return {
        "schema_version": "calibguard.stage10_2_design_status.v1",
        "ready": True,
        "stage": "stage10_2_failure_type_diagnosis",
        "design_judgment": next_design,
        "claim_boundary": (
            "Stage 10.1 is written as a failure-boundary result: Gate F is high-precision inside the v6 small "
            "scope, but ordinary expansion exposes R0-alignment failure in positive evidence."
        ),
        "evidence_basis": {
            "harmful_accept_total": harmful_total,
            "harmful_risk_captured_rows": risk_captured,
            "no_risk_R1_R5_beneficial_rows": r_aware_no_risk,
            "no_risk_secondary_risk_rows": secondary_no_risk,
            "no_risk_true_neutral_rows": true_neutral,
            "small_vs_ordinary": (shift_audit.get("comparison") or {}),
            "component_verdicts": {
                key: value.get("verdict")
                for key, value in (component_failure.get("component_summary") or {}).items()
                if isinstance(value, dict) and "verdict" in value
            },
        },
        "status_notes": [
            {
                "action": "add_prewriteback_veto_for_captured_risk_tail",
                "why": "most harmful accepts already show risk-tail or true-harmful-like evidence",
                "claim_role": "safety cleanup, not a new positive result",
            },
            {
                "action": "split_R0_safe_accept_from_R1_R5_confidence_quality_accept",
                "why": "R1/R5 beneficial no-risk rows cannot be counted as R0 beneficial",
                "claim_role": "R-aware explanation boundary",
            },
            {
                "action": "defer_secondary_risk_no_risk_rows_before_accept",
                "why": "secondary-risk no-risk rows dominate the no-risk accept bucket",
                "claim_role": "ordinary-distribution pollution control",
            },
            {
                "action": "rewrite_positive_evidence_if_secondary_risk_defer_does_not_reduce_no_risk_accept",
                "why": "the positive side currently rewards semantic visibility/change more than R0-safe improvement",
                "claim_role": "method redesign trigger",
            },
        ],
        "blocked_actions": [
            "do_not_retune_thresholds_as_the_main_result",
            "do_not_train_deepsets_before_component_diagnosis_passes",
            "do_not_write_ordinary_198_accept_as_safe_gate_success",
            "do_not_merge_R1_R5_beneficial_with_R0_beneficial",
        ],
    }


def main() -> None:
    ordinary_table = read_json(ORDINARY_DECISION_TABLE)
    small_table = read_json(SMALL_DECISION_TABLE)
    report = read_json(ORDINARY_REPORT)
    coverage = read_json(ORDINARY_COVERAGE)
    threshold = read_json(ORDINARY_THRESHOLD)
    ablation = read_json(ORDINARY_ABLATION)
    bootstrap = read_json(ORDINARY_BOOTSTRAP)
    ordinary_rows = list(ordinary_table.get("rows") or [])
    small_rows = list(small_table.get("rows") or [])
    failures: list[str] = []
    if not ordinary_rows:
        failures.append(f"missing ordinary decision rows: {rel(ORDINARY_DECISION_TABLE)}")
    if not small_rows:
        failures.append(f"missing small-scope decision rows: {rel(SMALL_DECISION_TABLE)}")
    if failures:
        payload = {"ready": False, "stage": "stage10_2_failure_type_diagnosis", "failures": failures}
        for path in (HARMFUL_AUTOPSY, NO_RISK_DECOMPOSITION, SHIFT_AUDIT, COMPONENT_FAILURE, STATUS_NOTE_PATH):
            write_json(path, payload)
        raise SystemExit(1)

    enriched_by_id = enriched_rows()
    harmful = build_harmful_autopsy(ordinary_rows, enriched_by_id)
    no_risk = build_no_risk_decomposition(ordinary_rows)
    shift = build_shift_audit(ordinary_rows, small_rows)
    component = build_component_failure(ordinary_rows, harmful, no_risk, report, coverage, threshold, ablation, bootstrap)
    status_note = build_status_note(harmful, no_risk, shift, component)

    write_json(HARMFUL_AUTOPSY, harmful)
    write_json(NO_RISK_DECOMPOSITION, no_risk)
    write_json(SHIFT_AUDIT, shift)
    write_json(COMPONENT_FAILURE, component)
    write_json(STATUS_NOTE_PATH, status_note)

    print(
        json.dumps(
            {
                "ready": True,
                "stage": "stage10_2_failure_type_diagnosis",
                "harmful_failure_type_counts": harmful["failure_type_counts"],
                "no_risk_bucket_counts": {
                    key: value["rows"] for key, value in no_risk["bucket_counts"].items()
                },
                "design_judgment": status_note["design_judgment"],
                "outputs": {
                    "harmful_accept_autopsy": rel(HARMFUL_AUTOPSY),
                    "no_risk_accept_decomposition": rel(NO_RISK_DECOMPOSITION),
                    "small_vs_ordinary_shift_audit": rel(SHIFT_AUDIT),
                    "gate_f_component_failure_audit": rel(COMPONENT_FAILURE),
                    "design_status_note": rel(STATUS_NOTE_PATH),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
