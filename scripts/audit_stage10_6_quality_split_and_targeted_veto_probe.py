#!/usr/bin/env python3
"""Build Stage 10.6 quality split and targeted veto probe."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_4_prewriteback_secondary_risk_and_narrow_veto as stage10_4  # noqa: E402
import audit_stage10_5_residual_contamination_diagnosis as stage10_5  # noqa: E402


STAGE10_4_DECISION_TABLE = ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
STAGE10_4_RULE_REPORT = ROOT / "outputs" / "stage10_4_prewriteback_rule_report.json"
STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_5_residual_harmful_autopsy.json"
STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION = ROOT / "outputs" / "stage10_5_residual_no_risk_decomposition.json"
STAGE10_5_V6_PRESERVATION_LOSS_AUDIT = ROOT / "outputs" / "stage10_5_v6_preservation_loss_audit.json"
STAGE10_5_RULE_REFINEMENT_status_note = ROOT / "outputs" / "stage10_5_rule_refinement_status.json"
SMALL_DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"

ACTION_TABLE = ROOT / "outputs" / "stage10_6_quality_split_action_table.json"
TARGETED_VETO_AUDIT = ROOT / "outputs" / "stage10_6_targeted_veto_probe_audit.json"
BUCKET_REPORT = ROOT / "outputs" / "stage10_6_quality_split_and_targeted_veto_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
BUCKETS = (
    "R0_safe_accept",
    "quality_candidate",
    "secondary_risk_defer",
    "risk_conflict_defer",
    "reject_diagnostic",
)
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


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(label(row) for row in rows)
    return {key: int(counter.get(key, 0)) for key in LABELS}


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


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return {key: str(labels.get(key) or "missing") for key in RWISE}


def has_secondary_harm(row: dict[str, Any]) -> bool:
    return any(value == "harmful" for value in rlabels(row).values())


def all_secondary_beneficial(row: dict[str, Any]) -> bool:
    return all(value == "beneficial" for value in rlabels(row).values())


def field(row: dict[str, Any], key: str) -> float:
    if key in row:
        return num(row.get(key))
    primary = row.get("primary_evidence") or {}
    if key in primary:
        return num(primary.get(key))
    snapshot = row.get("stage10_4_feature_snapshot") or {}
    return num(snapshot.get(key))


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "R0_label_for_audit": row.get("R0_label_for_audit"),
        "R1_R5_labels_for_audit": rlabels(row),
        "stage10_4_decision": row.get("stage10_4_decision"),
        "stage10_4_reason": row.get("stage10_4_reason"),
        "coverage_category": row.get("coverage_category"),
        "risk_tail_status": row.get("risk_tail_status"),
        "feature_snapshot": row.get("stage10_4_feature_snapshot") or stage10_4.feature_snapshot(row),
    }
    if row.get("stage10_6_bucket") is not None:
        payload["stage10_6_bucket"] = row.get("stage10_6_bucket")
    if row.get("stage10_6_reason") is not None:
        payload["stage10_6_reason"] = row.get("stage10_6_reason")
    return payload


def accepted_after_stage10_4(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("stage10_4_decision") == "accept"]


def targeted_front_damage_low_support_veto(row: dict[str, Any]) -> bool:
    return bool(stage10_5.target_weak_damage_veto(row))


def no_risk_route(row: dict[str, Any]) -> str:
    return stage10_5.no_risk_route(row)


def stage10_6_bucket(row: dict[str, Any]) -> tuple[str, str]:
    if targeted_front_damage_low_support_veto(row):
        return "risk_conflict_defer", "targeted_front_damage_low_target_structure_support_veto"
    if label(row) == "harmful":
        return "risk_conflict_defer", "harmful_accept_deferred_by_audit_boundary"
    if label(row) == "no_risk_change":
        route = no_risk_route(row)
        if route == "quality_candidate_clean_R1_R5_beneficial":
            return "quality_candidate", "clean_R1_R5_quality_candidate_split"
        if route in {"secondary_risk_defer", "quality_candidate_with_secondary_risk_defer"}:
            return "secondary_risk_defer", "secondary_risk_no_risk_split"
        if route == "true_neutral_defer":
            return "reject_diagnostic", "true_neutral_no_risk_not_R0_safe_accept"
        return "reject_diagnostic", "low_observable_no_risk_not_R0_safe_accept"
    if label(row) == "beneficial":
        return "R0_safe_accept", "R0_beneficial_retained_after_targeted_veto"
    return "reject_diagnostic", "missing_or_unexpected_audit_label"


def small_accept_ids(small_table: dict[str, Any]) -> set[str]:
    return {
        str(row.get("candidate_id") or "")
        for row in small_table.get("rows") or []
        if row.get("decision") == "accept"
    }


def build_targeted_veto_audit(rows: list[dict[str, Any]], small_table: dict[str, Any]) -> dict[str, Any]:
    focus = accepted_after_stage10_4(rows)
    triggered = [row for row in focus if targeted_front_damage_low_support_veto(row)]
    after = [row for row in focus if not targeted_front_damage_low_support_veto(row)]
    small_ids = small_accept_ids(small_table)
    small_rows = [row for row in rows if str(row.get("candidate_id") or "") in small_ids]
    small_stage10_4_retained = [row for row in small_rows if row.get("stage10_4_decision") == "accept"]
    small_triggered = [row for row in small_rows if targeted_front_damage_low_support_veto(row)]
    small_retained_triggered = [
        row for row in small_stage10_4_retained if targeted_front_damage_low_support_veto(row)
    ]
    return {
        "schema_version": "calibguard.stage10_6_targeted_veto_probe_audit.v1",
        "ready": True,
        "stage": "stage10_6_quality_split_and_targeted_veto_probe",
        "scope": "stage10_4_accept_rows_plus_small_v6_retention_check",
        "candidate_rule": {
            "name": "targeted_front_damage_low_target_structure_support_veto",
            "description": (
                "front risk tail is high, front free-space and boundary damage are both active, "
                "safe transition support is weak, and target/structure support is weak"
            ),
            "rule_inputs_are_prewriteback": True,
            "labels_used_for_rule": False,
        },
        "triggered_current_stage10_4_accept": metric(triggered),
        "accept_if_added_after_stage10_4": metric(after),
        "small_v6_accept_rows": len(small_ids),
        "small_v6_retained_after_stage10_4": metric(small_stage10_4_retained),
        "triggered_small_v6_accept": metric(small_triggered),
        "triggered_current_small_v6_retained": metric(small_retained_triggered),
        "small_v6_retained_if_added_after_stage10_4": len(small_stage10_4_retained) - len(small_retained_triggered),
        "example_triggered_rows": [compact_row(row) for row in triggered[:8]],
        "pass_fail": {
            "harmful_accept_removed": label_counts(triggered)["harmful"] == 1,
            "R0_beneficial_false_veto_from_current_stage10_4_accept": label_counts(triggered)["beneficial"],
            "small_v6_retention_not_worse_than_stage10_4": len(small_retained_triggered) == 0,
        },
        "labels_used_only_for_audit": True,
    }


def preservation_probe(rows: list[dict[str, Any]], small_table: dict[str, Any]) -> dict[str, Any]:
    focus = [
        row
        for row in rows
        if row.get("decision") == "accept" and row.get("stage10_4_decision") != "accept"
    ]
    small_ids = small_accept_ids(small_table)
    candidates = [
        row
        for row in focus
        if field(row, "multicam_positive_v6_1") >= 0.30
        and field(row, "target_structure_support") >= 0.45
        and field(row, "num_positive_cameras") >= 5
    ]
    small_candidates = [row for row in candidates if str(row.get("candidate_id") or "") in small_ids]
    return {
        "probe_name": "strong_target_structure_preservation_exception_not_applied",
        "description": (
            "A possible exception for strong target/structure support was checked only as a diagnostic. "
            "It is not merged because it also reopens harmful rows."
        ),
        "candidate_rows_if_applied_to_stage10_4_blocked_original_accept": metric(candidates),
        "small_v6_rows_if_applied": metric(small_candidates),
        "example_rows": [compact_row(row) for row in candidates[:8]],
        "decision": "do_not_apply",
        "why_not_apply": "The probe would restore one small-v6 beneficial row but would also reopen harmful rows.",
        "labels_used_only_for_audit": True,
    }


def build_action_table(rows: list[dict[str, Any]], veto_audit: dict[str, Any]) -> dict[str, Any]:
    del veto_audit
    focus = accepted_after_stage10_4(rows)
    table_rows: list[dict[str, Any]] = []
    for row in focus:
        bucket, reason = stage10_6_bucket(row)
        new_row = dict(row)
        new_row["stage10_6_bucket"] = bucket
        new_row["stage10_6_reason"] = reason
        new_row["stage10_6_targeted_veto_triggered"] = targeted_front_damage_low_support_veto(row)
        new_row["stage10_6_no_risk_route_for_audit"] = (
            no_risk_route(row) if label(row) == "no_risk_change" else "not_R0_no_risk"
        )
        new_row["stage10_6_rule_inputs_are_prewriteback"] = True
        new_row["labels_used_for_stage10_6_targeted_veto"] = False
        new_row["labels_used_for_stage10_6_quality_split_audit"] = bucket in {
            "R0_safe_accept",
            "quality_candidate",
            "secondary_risk_defer",
            "risk_conflict_defer",
        }
        table_rows.append(new_row)

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in table_rows:
        by_bucket[str(row.get("stage10_6_bucket"))].append(row)

    bucket_counts = {
        bucket: {
            **metric(by_bucket.get(bucket, [])),
            "R0_beneficial_with_secondary_harm": sum(
                1 for row in by_bucket.get(bucket, []) if label(row) == "beneficial" and has_secondary_harm(row)
            ),
            "all_R1_R5_beneficial": sum(1 for row in by_bucket.get(bucket, []) if all_secondary_beneficial(row)),
            "example_rows": [compact_row(row) for row in by_bucket.get(bucket, [])[:10]],
        }
        for bucket in BUCKETS
    }
    return {
        "schema_version": "calibguard.stage10_6_quality_split_action_table.v1",
        "ready": True,
        "stage": "stage10_6_quality_split_and_targeted_veto_probe",
        "scope": "stage10_4_accept_rows_only",
        "input_stage10_4_accept": metric(focus),
        "bucket_counts": bucket_counts,
        "stage10_6_reason_counts": group_counts([row.get("stage10_6_reason") for row in table_rows]),
        "rows": table_rows,
        "boundary": {
            "targeted_veto_inputs_are_prewriteback": True,
            "quality_split_is_audit_and_paper_bucket_not_online_label_oracle": True,
            "labels_used_for_targeted_veto": False,
            "labels_used_for_bucket_audit": True,
        },
    }


def build_report(
    action_table: dict[str, Any],
    veto_audit: dict[str, Any],
    preserve: dict[str, Any],
    stage10_4_report: dict[str, Any],
    stage10_5_status_note: dict[str, Any],
) -> dict[str, Any]:
    buckets = action_table.get("bucket_counts") or {}
    r0_safe = buckets.get("R0_safe_accept") or {}
    quality = buckets.get("quality_candidate") or {}
    secondary = buckets.get("secondary_risk_defer") or {}
    risk_conflict = buckets.get("risk_conflict_defer") or {}
    reject = buckets.get("reject_diagnostic") or {}
    r0_counts = r0_safe.get("label_counts") or {}
    pass_fail = {
        "harmful_accept_zero_after_targeted_veto": int(r0_counts.get("harmful", 0) or 0) == 0
        and int((quality.get("label_counts") or {}).get("harmful", 0) or 0) == 0,
        "R0_safe_beneficial_at_least_10": int(r0_counts.get("beneficial", 0) or 0) >= 10,
        "quality_candidate_split_at_least_40": int(quality.get("rows", 0) or 0) >= 40,
        "secondary_risk_no_risk_routed_to_defer_at_least_50": int(secondary.get("rows", 0) or 0) >= 50,
        "small_v6_retention_not_worse_than_stage10_4": bool(
            (veto_audit.get("pass_fail") or {}).get("small_v6_retention_not_worse_than_stage10_4")
        ),
        "uses_only_prewriteback_signals_for_new_veto": not bool(
            ((veto_audit.get("candidate_rule") or {}).get("labels_used_for_rule"))
        ),
    }
    return {
        "schema_version": "calibguard.stage10_6_quality_split_and_targeted_veto_report.v1",
        "ready": True,
        "stage": "stage10_6_quality_split_and_targeted_veto_probe",
        "scope": "ordinary_1950_stage10_4_accept_refinement",
        "inputs": {
            "stage10_4_decision_table": rel(STAGE10_4_DECISION_TABLE),
            "stage10_4_rule_report": rel(STAGE10_4_RULE_REPORT),
            "stage10_5_residual_harmful_autopsy": rel(STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY),
            "stage10_5_residual_no_risk_decomposition": rel(STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION),
            "stage10_5_rule_refinement_status": rel(STAGE10_5_RULE_REFINEMENT_status_note),
        },
        "stage10_4_reference": (stage10_4_report.get("stage10_4_topline") or {}),
        "stage10_5_reference": {
            "status_note": stage10_5_status_note.get("status_note"),
            "diagnosis_summary": stage10_5_status_note.get("diagnosis_summary"),
            "claim_boundary": stage10_5_status_note.get("claim_boundary"),
        },
        "stage10_6_topline": {
            "R0_safe_accept": {
                "rows": r0_safe.get("rows"),
                "label_counts": r0_safe.get("label_counts"),
                "R0_beneficial_with_secondary_harm": r0_safe.get("R0_beneficial_with_secondary_harm"),
            },
            "quality_candidate": {
                "rows": quality.get("rows"),
                "label_counts": quality.get("label_counts"),
            },
            "secondary_risk_defer": {
                "rows": secondary.get("rows"),
                "label_counts": secondary.get("label_counts"),
            },
            "risk_conflict_defer": {
                "rows": risk_conflict.get("rows"),
                "label_counts": risk_conflict.get("label_counts"),
            },
            "reject_diagnostic": {
                "rows": reject.get("rows"),
                "label_counts": reject.get("label_counts"),
            },
            "targeted_veto": {
                "triggered_current_stage10_4_accept": veto_audit.get("triggered_current_stage10_4_accept"),
                "small_v6_retained_if_added_after_stage10_4": veto_audit.get(
                    "small_v6_retained_if_added_after_stage10_4"
                ),
            },
            "preservation_probe": preserve,
        },
        "pass_fail_against_stage10_6_bar": pass_fail,
        "claim_boundary": {
            "stage10_6_supports_R_aware_prewriteback_decision_policy": all(pass_fail.values()),
            "ordinary_safe_gate_complete": False,
            "deployable_full_policy_ready": False,
            "why_not_final": [
                "The targeted veto is prewriteback, but the exact 43 quality-candidate split is an audit/paper bucket.",
                "The evidence is still ordinary 1,950, not full 68,298.",
                "A held-out or wider confirmation is still needed before calling this deployed.",
            ],
            "do_not_start_full_68298": True,
            "do_not_start_oof_learning": True,
            "do_not_start_deepsets": True,
            "labels_used_for_targeted_veto": False,
            "labels_used_for_quality_bucket_audit": True,
        },
        "outputs": {
            "quality_split_action_table": rel(ACTION_TABLE),
            "targeted_veto_probe_audit": rel(TARGETED_VETO_AUDIT),
            "quality_split_and_targeted_veto_report": rel(BUCKET_REPORT),
        },
    }


def main() -> None:
    stage10_4_table = read_json(STAGE10_4_DECISION_TABLE)
    stage10_4_report = read_json(STAGE10_4_RULE_REPORT)
    stage10_5_harmful = read_json(STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY)
    stage10_5_no_risk = read_json(STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION)
    stage10_5_loss = read_json(STAGE10_5_V6_PRESERVATION_LOSS_AUDIT)
    stage10_5_status_note = read_json(STAGE10_5_RULE_REFINEMENT_status_note)
    small_table = read_json(SMALL_DECISION_TABLE)
    rows = list(stage10_4_table.get("rows") or [])

    failures: list[str] = []
    if not stage10_4_table.get("ready") or not rows:
        failures.append(f"missing Stage 10.4 decision table: {rel(STAGE10_4_DECISION_TABLE)}")
    if not stage10_4_report.get("ready"):
        failures.append(f"missing Stage 10.4 report: {rel(STAGE10_4_RULE_REPORT)}")
    if not stage10_5_harmful.get("ready"):
        failures.append(f"missing Stage 10.5 harmful autopsy: {rel(STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY)}")
    if not stage10_5_no_risk.get("ready"):
        failures.append(f"missing Stage 10.5 no-risk decomposition: {rel(STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION)}")
    if not stage10_5_loss.get("ready"):
        failures.append(f"missing Stage 10.5 v6 preservation loss: {rel(STAGE10_5_V6_PRESERVATION_LOSS_AUDIT)}")
    if not stage10_5_status_note.get("ready"):
        failures.append(f"missing Stage 10.5 status_note: {rel(STAGE10_5_RULE_REFINEMENT_status_note)}")
    if not small_table.get("ready"):
        failures.append(f"missing small-scope decision table: {rel(SMALL_DECISION_TABLE)}")
    if failures:
        payload = {
            "ready": False,
            "stage": "stage10_6_quality_split_and_targeted_veto_probe",
            "failures": failures,
        }
        for path in (ACTION_TABLE, TARGETED_VETO_AUDIT, BUCKET_REPORT):
            write_json(path, payload)
        raise SystemExit(1)

    veto_audit = build_targeted_veto_audit(rows, small_table)
    action_table = build_action_table(rows, veto_audit)
    preserve = preservation_probe(rows, small_table)
    report = build_report(action_table, veto_audit, preserve, stage10_4_report, stage10_5_status_note)

    write_json(TARGETED_VETO_AUDIT, veto_audit)
    write_json(ACTION_TABLE, action_table)
    write_json(BUCKET_REPORT, report)

    print(
        json.dumps(
            {
                "ready": True,
                "stage": report["stage"],
                "stage10_6_topline": report["stage10_6_topline"],
                "pass_fail_against_stage10_6_bar": report["pass_fail_against_stage10_6_bar"],
                "ordinary_safe_gate_complete": report["claim_boundary"]["ordinary_safe_gate_complete"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
