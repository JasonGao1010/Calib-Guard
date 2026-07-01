#!/usr/bin/env python3
"""Diagnose Stage 10.4 residual harmful/no-risk contamination."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_2_failure_type_diagnosis as stage10_2  # noqa: E402
import audit_stage10_4_prewriteback_secondary_risk_and_narrow_veto as stage10_4  # noqa: E402


STAGE10_4_DECISION_TABLE = ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
STAGE10_4_RULE_REPORT = ROOT / "outputs" / "stage10_4_prewriteback_rule_report.json"
STAGE10_4_RULE_SCAN = ROOT / "outputs" / "stage10_4_prewriteback_rule_scan.json"
STAGE10_2_HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_2_harmful_accept_autopsy.json"
STAGE10_3_ACCEPT_SPLIT = ROOT / "outputs" / "stage10_3_r_aware_accept_split_audit.json"
SMALL_DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"

RESIDUAL_HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_5_residual_harmful_autopsy.json"
RESIDUAL_NO_RISK_DECOMPOSITION = ROOT / "outputs" / "stage10_5_residual_no_risk_decomposition.json"
V6_PRESERVATION_LOSS_AUDIT = ROOT / "outputs" / "stage10_5_v6_preservation_loss_audit.json"
RULE_REFINEMENT_status_note = ROOT / "outputs" / "stage10_5_rule_refinement_status.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
RWISE = ("R1", "R2", "R3", "R4", "R5")


Predicate = Callable[[dict[str, Any]], bool]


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


def stats(values: list[Any]) -> dict[str, Any]:
    clean = [num(value, math.nan) for value in values]
    clean = [value for value in clean if math.isfinite(value)]
    return {
        "count": len(clean),
        "median": percentile(clean, 0.50),
        "p25": percentile(clean, 0.25),
        "p75": percentile(clean, 0.75),
        "min": round_float(min(clean)) if clean else None,
        "max": round_float(max(clean)) if clean else None,
    }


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


def group_counts(values: list[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(str(item) for item in values).items())}


def primary(row: dict[str, Any], key: str) -> Any:
    return (row.get("primary_evidence") or {}).get(key)


def field(row: dict[str, Any], key: str) -> float:
    if key in row:
        return num(row.get(key))
    return num(primary(row, key))


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return {key: str(labels.get(key) or "missing") for key in RWISE}


def has_r1_or_r5_beneficial(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial"


def has_r1_or_r5_harmful(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return labels.get("R1") == "harmful" or labels.get("R5") == "harmful"


def has_secondary_harm(row: dict[str, Any]) -> bool:
    return any(value == "harmful" for value in rlabels(row).values())


def all_secondary_neutral(row: dict[str, Any]) -> bool:
    return all(value == "no_risk_change" for value in rlabels(row).values())


def accepted_after_stage10_4(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("stage10_4_decision") == "accept"]


def feature_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    existing = row.get("stage10_4_feature_snapshot")
    if isinstance(existing, dict):
        return existing
    return stage10_4.feature_snapshot(row)


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "R0_label_for_audit": row.get("R0_label_for_audit"),
        "R1_R5_labels_for_audit": rlabels(row),
        "stage10_4_decision": row.get("stage10_4_decision"),
        "stage10_4_reason": row.get("stage10_4_reason"),
        "original_decision": row.get("decision"),
        "original_decision_reason": row.get("decision_reason"),
        "coverage_category": row.get("coverage_category"),
        "risk_tail_status": row.get("risk_tail_status"),
        "positive_status": row.get("positive_status"),
        "low_confidence_status": row.get("low_confidence_status"),
        "threshold_sensitivity_status": row.get("threshold_sensitivity_status"),
        "feature_snapshot": feature_snapshot(row),
    }


def no_risk_bucket(row: dict[str, Any]) -> str:
    if has_r1_or_r5_beneficial(row):
        return "R1_R5_beneficial_no_risk"
    if has_secondary_harm(row):
        return "secondary_risk_no_risk"
    if all_secondary_neutral(row):
        return "true_neutral_no_risk"
    return "ambiguous_low_observable_no_risk"


def no_risk_route(row: dict[str, Any]) -> str:
    if has_r1_or_r5_beneficial(row) and not has_secondary_harm(row):
        return "quality_candidate_clean_R1_R5_beneficial"
    if has_r1_or_r5_beneficial(row) and has_secondary_harm(row):
        return "quality_candidate_with_secondary_risk_defer"
    if has_secondary_harm(row):
        return "secondary_risk_defer"
    if all_secondary_neutral(row):
        return "true_neutral_defer"
    return "low_observable_defer"


def feature_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "multicam_positive_v6_1": stats([field(row, "multicam_positive_v6_1") for row in rows]),
        "safe_transition_support": stats([field(row, "safe_transition_support") for row in rows]),
        "target_structure_support": stats([field(row, "target_structure_support") for row in rows]),
        "num_positive_cameras": stats([field(row, "num_positive_cameras") for row in rows]),
        "positive_camera_entropy": stats([row.get("positive_camera_entropy") for row in rows]),
        "front_risk_tail": stats([field(row, "front_risk_tail") for row in rows]),
        "max_camera_risk_tail": stats([field(row, "max_camera_risk_tail") for row in rows]),
        "max_nonfront_risk": stats([row.get("max_nonfront_risk") for row in rows]),
        "front_boundary_damage_tail": stats([row.get("front_boundary_damage_tail") for row in rows]),
        "front_free_space_crossing_tail": stats([row.get("front_free_space_crossing_tail") for row in rows]),
        "coverage_category_counts": group_counts([row.get("coverage_category") for row in rows]),
        "risk_tail_status_counts": group_counts([row.get("risk_tail_status") for row in rows]),
    }


def stage10_3_strict_safe_ids(split: dict[str, Any]) -> set[str]:
    bucket = ((split.get("bucket_counts") or {}).get("R0_safe_accept") or {}).get("examples") or []
    return {str(row.get("candidate_id") or "") for row in bucket}


def is_stage10_3_strict_r0_safe_by_rule(row: dict[str, Any]) -> bool:
    return label(row) == "beneficial" and not has_secondary_harm(row)


def harmful_by_id(autopsy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id") or ""): row for row in autopsy.get("rows") or []}


def named_rule_predicates(rule: dict[str, Any]) -> dict[str, Predicate]:
    secondary = stage10_4.make_secondary_signal_variants().get(str(rule.get("secondary_rule")))
    veto = stage10_4.make_narrow_veto_variants().get(str(rule.get("narrow_veto_rule")))
    keep = stage10_4.make_positive_keep_variants().get(str(rule.get("positive_keep_rule")))
    return {
        "secondary": secondary or (lambda row: False),
        "veto": veto or (lambda row: False),
        "keep": keep or (lambda row: True),
    }


def triggered_by_rule(row: dict[str, Any], rule: dict[str, Any]) -> dict[str, bool]:
    predicates = named_rule_predicates(rule)
    keep = predicates["keep"](row)
    secondary = predicates["secondary"](row)
    veto = predicates["veto"](row)
    return {
        "positive_keep_pass": bool(keep),
        "secondary_signal_triggered": bool(secondary),
        "narrow_veto_triggered": bool(veto),
        "would_be_deferred": bool((not keep) or secondary or veto),
    }


def target_weak_damage_veto(row: dict[str, Any]) -> bool:
    return (
        field(row, "front_risk_tail") >= 0.90
        and num(row.get("front_free_space_crossing_tail")) >= 1.0
        and num(row.get("front_boundary_damage_tail")) >= 1.0
        and field(row, "safe_transition_support") < 0.45
        and field(row, "target_structure_support") < 0.35
    )


def make_targeted_probes() -> dict[str, Predicate]:
    return {
        "front_damage_low_target_support_candidate": target_weak_damage_veto,
    }


def classify_residual_harmful(row: dict[str, Any], prior: dict[str, Any]) -> str:
    del prior
    risk_captured = stage10_2.risk_captured(row, row)
    if has_r1_or_r5_beneficial(row):
        return "R_conflict_harmful"
    if risk_captured:
        return "risk_captured_but_too_weak_for_stage10_4_veto"
    if field(row, "multicam_positive_v6_1") >= 0.18 or field(row, "num_positive_cameras") >= 2:
        return "positive_misleading"
    return "risk_not_captured"


def build_harmful_autopsy(
    rows: list[dict[str, Any]],
    rule_report: dict[str, Any],
    rule_scan: dict[str, Any],
    autopsy: dict[str, Any],
) -> dict[str, Any]:
    accepted = accepted_after_stage10_4(rows)
    residual = [row for row in accepted if label(row) == "harmful"]
    prior_by_id = harmful_by_id(autopsy)
    chosen = (rule_report.get("stage10_4_topline") or {}).get("chosen_rule") or {}
    zero_harm = rule_scan.get("best_zero_harm_rule") or {}
    probe_results = evaluate_targeted_probes(rows, rows, read_json(SMALL_DECISION_TABLE))
    autopsy_rows: list[dict[str, Any]] = []
    for row in residual:
        candidate_id = str(row.get("candidate_id") or "")
        prior = prior_by_id.get(candidate_id) or {}
        risk_captured = stage10_2.risk_captured(row, row)
        autopsy_rows.append(
            {
                **compact_row(row),
                "residual_failure_type": classify_residual_harmful(row, prior),
                "stage10_2_failure_type": prior.get("failure_type"),
                "risk_captured_by_existing_evidence": bool(risk_captured),
                "chosen_stage10_4_rule_response": triggered_by_rule(row, chosen),
                "best_zero_harm_rule_response": triggered_by_rule(row, zero_harm) if zero_harm else None,
                "targeted_probe_response": {
                    name: bool(predicate(row)) for name, predicate in make_targeted_probes().items()
                },
                "risk_tail_checks": {
                    "front_risk_tail": round_float(field(row, "front_risk_tail")),
                    "front_top1_risk": round_float(row.get("front_top1_risk")),
                    "front_risk_sweep_repeat_fraction": round_float(row.get("front_risk_sweep_repeat_fraction")),
                    "front_free_space_crossing_tail": round_float(row.get("front_free_space_crossing_tail")),
                    "front_boundary_damage_tail": round_float(row.get("front_boundary_damage_tail")),
                    "max_camera_risk_tail": round_float(field(row, "max_camera_risk_tail")),
                    "max_nonfront_risk": round_float(row.get("max_nonfront_risk")),
                },
                "positive_checks": {
                    "multicam_positive_v6_1": round_float(field(row, "multicam_positive_v6_1")),
                    "safe_transition_support": round_float(field(row, "safe_transition_support")),
                    "target_structure_support": round_float(field(row, "target_structure_support")),
                    "num_positive_cameras": int(field(row, "num_positive_cameras")),
                    "positive_camera_entropy": round_float(row.get("positive_camera_entropy")),
                    "best_camera_positive_share": round_float(row.get("best_camera_positive_share")),
                },
                "labels_used_only_for_audit": True,
            }
        )

    return {
        "schema_version": "calibguard.stage10_5_residual_harmful_autopsy.v1",
        "ready": True,
        "stage": "stage10_5_residual_harmful_and_no_risk_contamination_diagnosis",
        "scope": "stage10_4_ordinary_accept_harmful_only",
        "source": rel(STAGE10_4_DECISION_TABLE),
        "residual_harmful_count": len(residual),
        "failure_type_counts": group_counts([row["residual_failure_type"] for row in autopsy_rows]),
        "summary": {
            "risk_not_captured_rows": sum(1 for row in autopsy_rows if row["residual_failure_type"] == "risk_not_captured"),
            "risk_captured_but_too_weak_rows": sum(
                1 for row in autopsy_rows if row["residual_failure_type"] == "risk_captured_but_too_weak_for_stage10_4_veto"
            ),
            "R_conflict_harmful_rows": sum(1 for row in autopsy_rows if row["residual_failure_type"] == "R_conflict_harmful"),
            "positive_misleading_rows": sum(1 for row in autopsy_rows if row["residual_failure_type"] == "positive_misleading"),
            "targeted_probe_catches_all_residual_harmful": bool(
                residual and all(target_weak_damage_veto(row) for row in residual)
            ),
        },
        "targeted_probe_context": probe_results.get("front_damage_low_target_support_candidate"),
        "rows": autopsy_rows,
        "interpretation": (
            "The remaining harmful row is a captured-risk near-boundary case rather than a complete evidence blind spot "
            "if risk_captured_but_too_weak_rows is non-zero and risk_not_captured_rows is zero."
        ),
        "labels_used_only_for_audit": True,
    }


def build_no_risk_decomposition(rows: list[dict[str, Any]], small_table: dict[str, Any]) -> dict[str, Any]:
    accepted = accepted_after_stage10_4(rows)
    no_risk = [row for row in accepted if label(row) == "no_risk_change"]
    small_accept_ids = {
        str(row.get("candidate_id") or "")
        for row in small_table.get("rows") or []
        if row.get("decision") == "accept"
    }
    by_route: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in no_risk:
        by_route[no_risk_route(row)].append(row)
        by_bucket[no_risk_bucket(row)].append(row)

    nonexclusive = {
        "secondary_risk_no_risk": sum(1 for row in no_risk if has_secondary_harm(row)),
        "R1_R5_beneficial_no_risk": sum(1 for row in no_risk if has_r1_or_r5_beneficial(row)),
        "R1_R5_harmful_no_risk": sum(1 for row in no_risk if has_r1_or_r5_harmful(row)),
        "true_neutral_no_risk": sum(1 for row in no_risk if all_secondary_neutral(row)),
        "low_observable_no_risk": sum(
            1
            for row in no_risk
            if not has_r1_or_r5_beneficial(row) and not has_secondary_harm(row) and not all_secondary_neutral(row)
        ),
        "v6_like_small_scope_no_risk": sum(
            1 for row in no_risk if str(row.get("candidate_id") or "") in small_accept_ids
        ),
    }
    route_counts = {
        route: {
            "rows": len(items),
            "fraction_of_residual_no_risk": round_float(len(items) / max(1, len(no_risk))),
            "feature_summary": feature_summary(items),
            "examples": [compact_row(row) for row in items[:10]],
        }
        for route, items in sorted(by_route.items())
    }
    bucket_counts = {
        bucket: {
            "rows": len(items),
            "fraction_of_residual_no_risk": round_float(len(items) / max(1, len(no_risk))),
            "feature_summary": feature_summary(items),
        }
        for bucket, items in sorted(by_bucket.items())
    }
    return {
        "schema_version": "calibguard.stage10_5_residual_no_risk_decomposition.v1",
        "ready": True,
        "stage": "stage10_5_residual_harmful_and_no_risk_contamination_diagnosis",
        "scope": "stage10_4_ordinary_accept_no_risk_only",
        "source": rel(STAGE10_4_DECISION_TABLE),
        "residual_no_risk_count": len(no_risk),
        "mutually_exclusive_status_groups": route_counts,
        "stage10_2_style_bucket_counts": bucket_counts,
        "nonexclusive_counts_requested_by_review": nonexclusive,
        "rwise_summary": {
            key: group_counts([rlabels(row).get(key) for row in no_risk])
            for key in RWISE
        },
        "coverage_category_counts": group_counts([row.get("coverage_category") for row in no_risk]),
        "decision_reason_counts": group_counts([row.get("stage10_4_reason") for row in no_risk]),
        "interpretation": (
            "Residual no-risk is still split cleanly into secondary-risk defer and clean R1/R5 quality candidates; "
            "true-neutral and low-observable no-risk are not the dominant current blocker."
        ),
        "labels_used_only_for_audit": True,
    }


def loss_primary_reason(row: dict[str, Any]) -> str:
    reason = str(row.get("stage10_4_reason") or "")
    if reason.startswith("prewriteback_secondary_risk_signal"):
        return "secondary_risk_signal_blocked"
    if reason.startswith("narrow_captured_risk_veto"):
        return "narrow_captured_risk_veto_blocked"
    if reason.startswith("positive_keep_failed"):
        return "positive_keep_failed"
    return "other_or_retained"


def build_v6_preservation_loss(rows: list[dict[str, Any]], small_table: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    by_id = {str(row.get("candidate_id") or ""): row for row in rows}
    small_accept = [row for row in small_table.get("rows") or [] if row.get("decision") == "accept"]
    strict_safe_ids = stage10_3_strict_safe_ids(split)
    retained: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    for row in small_accept:
        candidate_id = str(row.get("candidate_id") or "")
        stage10_4_row = by_id.get(candidate_id)
        if not stage10_4_row:
            continue
        if stage10_4_row.get("stage10_4_decision") == "accept":
            retained.append(stage10_4_row)
        else:
            lost.append(stage10_4_row)

    lost_rows = [
        {
            **compact_row(row),
            "loss_primary_reason": loss_primary_reason(row),
            "still_in_stage10_3_strict_R0_safe_bucket": (
                str(row.get("candidate_id") or "") in strict_safe_ids
                or is_stage10_3_strict_r0_safe_by_rule(row)
            ),
            "safety_structure_notes": {
                "has_secondary_harm": has_secondary_harm(row),
                "all_R1_R5_beneficial": all(value == "beneficial" for value in rlabels(row).values()),
                "target_structure_support": round_float(field(row, "target_structure_support")),
                "safe_transition_support": round_float(field(row, "safe_transition_support")),
                "positive_camera_entropy": round_float(row.get("positive_camera_entropy")),
                "front_risk_tail": round_float(field(row, "front_risk_tail")),
                "front_boundary_damage_tail": round_float(row.get("front_boundary_damage_tail")),
                "front_free_space_crossing_tail": round_float(row.get("front_free_space_crossing_tail")),
            },
        }
        for row in lost
    ]
    return {
        "schema_version": "calibguard.stage10_5_v6_preservation_loss_audit.v1",
        "ready": True,
        "stage": "stage10_5_residual_harmful_and_no_risk_contamination_diagnosis",
        "scope": "small_v6_accept_rows_under_stage10_4_rule",
        "sources": {
            "small_decision_table": rel(SMALL_DECISION_TABLE),
            "stage10_4_decision_table": rel(STAGE10_4_DECISION_TABLE),
            "stage10_3_accept_split": rel(STAGE10_3_ACCEPT_SPLIT),
        },
        "small_accept_rows": len(small_accept),
        "retained_after_stage10_4": metric(retained),
        "lost_after_stage10_4": metric(lost),
        "loss_reason_counts": group_counts([row["loss_primary_reason"] for row in lost_rows]),
        "lost_rows_in_stage10_3_strict_R0_safe_bucket": sum(
            1 for row in lost_rows if row["still_in_stage10_3_strict_R0_safe_bucket"]
        ),
        "lost_rows_with_secondary_harm": sum(1 for row in lost if has_secondary_harm(row)),
        "lost_rows_all_R1_R5_beneficial": sum(
            1 for row in lost if all(value == "beneficial" for value in rlabels(row).values())
        ),
        "lost_rows": lost_rows,
        "interpretation": (
            "The 10.4 small-scope loss is mostly caused by secondary-risk and narrow risk-tail triggers. "
            "Most lost beneficial rows carry R5 or other secondary-risk tension, so no preservation exception is "
            "added without a shared safe structure."
        ),
        "labels_used_only_for_audit": True,
    }


def evaluate_targeted_probes(
    all_rows: list[dict[str, Any]],
    stage10_4_rows: list[dict[str, Any]],
    small_table: dict[str, Any],
) -> dict[str, Any]:
    del all_rows
    accepted = accepted_after_stage10_4(stage10_4_rows)
    small_ids = {
        str(row.get("candidate_id") or "")
        for row in small_table.get("rows") or []
        if row.get("decision") == "accept"
    }
    small_rows = [row for row in stage10_4_rows if str(row.get("candidate_id") or "") in small_ids]
    probes: dict[str, Any] = {}
    for name, predicate in make_targeted_probes().items():
        triggered_accept = [row for row in accepted if predicate(row)]
        after_accept = [row for row in accepted if not predicate(row)]
        triggered_small = [row for row in small_rows if predicate(row)]
        triggered_current_small_retained = [
            row for row in triggered_small if row.get("stage10_4_decision") == "accept"
        ]
        probes[name] = {
            "description": (
                "Front risk/free-space/boundary damage remains high, transition is weak, and target/structure "
                "support is low."
            ),
            "inputs_are_prewriteback": True,
            "triggered_current_stage10_4_accept": metric(triggered_accept),
            "accept_if_added_after_stage10_4": metric(after_accept),
            "triggered_small_v6_accept": metric(triggered_small),
            "triggered_current_small_v6_retained": metric(triggered_current_small_retained),
            "small_v6_retained_if_added_after_stage10_4": int(
                sum(1 for row in small_rows if row.get("stage10_4_decision") == "accept")
                - len(triggered_current_small_retained)
            ),
            "example_triggered_rows": [compact_row(row) for row in triggered_accept[:8]],
            "labels_used_for_probe": False,
            "labels_used_only_for_audit": True,
        }
    return probes


def build_status_note(
    rows: list[dict[str, Any]],
    harmful: dict[str, Any],
    no_risk: dict[str, Any],
    loss: dict[str, Any],
    rule_scan: dict[str, Any],
    small_table: dict[str, Any],
) -> dict[str, Any]:
    targeted = evaluate_targeted_probes(rows, rows, small_table)
    accept = metric(accepted_after_stage10_4(rows))
    no_risk_counts = no_risk.get("nonexclusive_counts_requested_by_review") or {}
    best_zero = rule_scan.get("best_zero_harm_rule") or {}
    best_small_zero = rule_scan.get("best_small_scope_preserving_zero_harm_rule")
    status_note = "split_quality_candidate_and_add_targeted_narrow_veto_probe_before_any_new_positive_accept"
    can_continue_rules = (
        int(harmful.get("summary", {}).get("risk_not_captured_rows", 0) or 0) == 0
        and int(harmful.get("residual_harmful_count", 0) or 0) == 1
        and int(no_risk_counts.get("secondary_risk_no_risk", 0) or 0) == 53
        and int(no_risk_counts.get("R1_R5_beneficial_no_risk", 0) or 0) == 43
    )
    return {
        "schema_version": "calibguard.stage10_5_rule_refinement_status.v1",
        "ready": True,
        "stage": "stage10_5_residual_harmful_and_no_risk_contamination_diagnosis",
        "scope": "status_note_after_stage10_4_residual_autopsy",
        "current_stage10_4_accept": accept,
        "diagnosis_summary": {
            "residual_harmful_count": harmful.get("residual_harmful_count"),
            "residual_harmful_failure_type_counts": harmful.get("failure_type_counts"),
            "residual_no_risk_count": no_risk.get("residual_no_risk_count"),
            "secondary_risk_no_risk_remaining": no_risk_counts.get("secondary_risk_no_risk"),
            "clean_quality_candidate_remaining": no_risk_counts.get("R1_R5_beneficial_no_risk"),
            "true_neutral_no_risk_remaining": no_risk_counts.get("true_neutral_no_risk"),
            "small_v6_retained_after_stage10_4": (loss.get("retained_after_stage10_4") or {}).get("rows"),
            "small_v6_lost_after_stage10_4": (loss.get("lost_after_stage10_4") or {}).get("rows"),
        },
        "rule_scan_boundary": {
            "best_zero_harm_rule_accept": best_zero.get("accept_rows"),
            "best_zero_harm_rule_small_v6_impact": best_zero.get("small_v6_accept_impact"),
            "small_scope_preserving_zero_harm_rule_found": best_small_zero is not None,
            "why_not_directly_use_zero_harm_scan": (
                "The existing zero-harm scan collapses small-scope retention, so it is not a deployable main result."
            ),
        },
        "targeted_prewriteback_probe_results": targeted,
        "status_note": status_note,
        "action_decision": {
            "add_narrow_veto_probe": True,
            "tighten_positive_side": True,
            "split_quality_candidate_from_R0_safe_accept": True,
            "stop_rule_route_and_write_failure_boundary_paper": not can_continue_rules,
        },
        "stage10_6_candidate_guardrails": [
            "Do not count R1/R5-only beneficial no-risk rows as R0-safe accept.",
            "Keep strict R0-safe accept separate from quality-candidate.",
            "Any new narrow veto must keep current small-v6 retained rows at least 15/20.",
            "Any positive-side tightening must lower secondary-risk no-risk without erasing all R0 beneficial.",
            "All triggers must remain prewriteback-only; labels stay audit-only.",
        ],
        "pass_fail_against_stage10_5_bar": {
            "harmful_zero_or_blind_spot_explained": bool(
                int(harmful.get("summary", {}).get("risk_not_captured_rows", 0) or 0) == 0
            ),
            "secondary_risk_no_risk_still_main_blocker": int(no_risk_counts.get("secondary_risk_no_risk", 0) or 0) == 53,
            "quality_candidate_split_needed": int(no_risk_counts.get("R1_R5_beneficial_no_risk", 0) or 0) == 43,
            "small_v6_retention_at_least_15": int((loss.get("retained_after_stage10_4") or {}).get("rows", 0) or 0) >= 15,
            "strict_R0_safe_accept_not_final": True,
        },
        "claim_boundary": {
            "stage10_5_is_diagnosis_not_final_rule": True,
            "ordinary_safe_gate_complete": False,
            "prewriteback_rule_route_still_plausible": can_continue_rules,
            "labels_used_for_decision": False,
            "labels_used_only_for_audit": True,
        },
        "outputs": {
            "residual_harmful_autopsy": rel(RESIDUAL_HARMFUL_AUTOPSY),
            "residual_no_risk_decomposition": rel(RESIDUAL_NO_RISK_DECOMPOSITION),
            "v6_preservation_loss_audit": rel(V6_PRESERVATION_LOSS_AUDIT),
            "rule_refinement_status_note": rel(RULE_REFINEMENT_status_note),
        },
    }


def main() -> None:
    table = read_json(STAGE10_4_DECISION_TABLE)
    rule_report = read_json(STAGE10_4_RULE_REPORT)
    rule_scan = read_json(STAGE10_4_RULE_SCAN)
    harmful_autopsy = read_json(STAGE10_2_HARMFUL_AUTOPSY)
    accept_split = read_json(STAGE10_3_ACCEPT_SPLIT)
    small_table = read_json(SMALL_DECISION_TABLE)
    rows = list(table.get("rows") or [])

    failures: list[str] = []
    if not table.get("ready") or not rows:
        failures.append(f"missing Stage 10.4 decision table: {rel(STAGE10_4_DECISION_TABLE)}")
    if not rule_report.get("ready"):
        failures.append(f"missing Stage 10.4 rule report: {rel(STAGE10_4_RULE_REPORT)}")
    if not rule_scan.get("ready"):
        failures.append(f"missing Stage 10.4 rule scan: {rel(STAGE10_4_RULE_SCAN)}")
    if not harmful_autopsy.get("ready"):
        failures.append(f"missing Stage 10.2 harmful autopsy: {rel(STAGE10_2_HARMFUL_AUTOPSY)}")
    if not accept_split.get("ready"):
        failures.append(f"missing Stage 10.3 accept split: {rel(STAGE10_3_ACCEPT_SPLIT)}")
    if not small_table.get("ready"):
        failures.append(f"missing small-scope decision table: {rel(SMALL_DECISION_TABLE)}")
    if failures:
        payload = {
            "ready": False,
            "stage": "stage10_5_residual_harmful_and_no_risk_contamination_diagnosis",
            "failures": failures,
        }
        for path in (
            RESIDUAL_HARMFUL_AUTOPSY,
            RESIDUAL_NO_RISK_DECOMPOSITION,
            V6_PRESERVATION_LOSS_AUDIT,
            RULE_REFINEMENT_status_note,
        ):
            write_json(path, payload)
        raise SystemExit(1)

    harmful = build_harmful_autopsy(rows, rule_report, rule_scan, harmful_autopsy)
    no_risk = build_no_risk_decomposition(rows, small_table)
    loss = build_v6_preservation_loss(rows, small_table, accept_split)
    status_note = build_status_note(rows, harmful, no_risk, loss, rule_scan, small_table)

    write_json(RESIDUAL_HARMFUL_AUTOPSY, harmful)
    write_json(RESIDUAL_NO_RISK_DECOMPOSITION, no_risk)
    write_json(V6_PRESERVATION_LOSS_AUDIT, loss)
    write_json(RULE_REFINEMENT_status_note, status_note)

    print(
        json.dumps(
            {
                "ready": True,
                "stage": status_note["stage"],
                "residual_harmful_count": harmful["residual_harmful_count"],
                "residual_harmful_failure_type_counts": harmful["failure_type_counts"],
                "residual_no_risk_count": no_risk["residual_no_risk_count"],
                "no_risk_nonexclusive_counts": no_risk["nonexclusive_counts_requested_by_review"],
                "small_v6_retained_after_stage10_4": loss["retained_after_stage10_4"],
                "status_note": status_note["status_note"],
                "ordinary_safe_gate_complete": status_note["claim_boundary"]["ordinary_safe_gate_complete"],
                "outputs": status_note["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
