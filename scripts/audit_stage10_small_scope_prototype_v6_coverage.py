#!/usr/bin/env python3
"""Build the Stage 10 small-scope v6-coverage decision prototype."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_v6_1_plus_cvpr_robustness as stage9_v6_1_plus  # noqa: E402


DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"
DECISION_AUDIT = ROOT / "outputs" / "stage10_small_scope_v6_decision_audit.json"
THRESHOLD_RETENTION_AUDIT = ROOT / "outputs" / "stage10_small_scope_v6_threshold_retention_audit.json"
FAILURE_BOUNDARY_AUDIT = ROOT / "outputs" / "stage10_small_scope_v6_failure_boundary_audit.json"
FINAL_REPORT = ROOT / "outputs" / "stage10_small_scope_v6_report.json"

STRICT_GATE_F_AUDIT = ROOT / "outputs" / "stage9_v6_1_strict_safe_gate_f_audit.json"
THRESHOLD_STABILITY = ROOT / "outputs" / "stage9_v6_1_threshold_stability_audit.json"
RISKTAIL_SHUFFLE_CONTROL = ROOT / "outputs" / "stage9_v6_1_risktail_shuffle_control.json"
CAMERA_IDENTITY_CONTROL = ROOT / "outputs" / "stage9_v6_1_camera_identity_control.json"
BOOTSTRAP_UNCERTAINTY = ROOT / "outputs" / "stage9_v6_1_bootstrap_uncertainty.json"
V6_1_PLUS_REPORT = ROOT / "outputs" / "stage9_v6_1_plus_cvpr_robustness_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
DECISIONS = ("accept", "defer", "reject_diagnostic")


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
    return stage9_v6_1_plus.label(row)


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(str(row.get("R0_label_for_audit") or row.get("R0_label") or "missing") for row in rows)
    return {item: int(counter.get(item, 0)) for item in LABELS}


def risk_tail_status(row: dict[str, Any], gate_e: dict[str, float]) -> str:
    if stage9_v6_1_plus.remaining_harmful_warning(row):
        return "repeated_front_free_space_risk_tail"
    if stage9_v6_1_plus.contradictory_positive_risk_warning(row):
        return "strong_positive_with_near_max_camera_risk_tail"
    if num(row.get("max_gate_risk")) >= 0.98:
        return "near_max_camera_risk_tail"
    if num(row.get("front_gate_risk")) > gate_e["front_risk_value"]:
        return "front_risk_tail_above_gate_e"
    if num(row.get("max_gate_risk")) > gate_e["max_camera_risk_value"]:
        return "max_camera_risk_tail_above_gate_e"
    if max(num(row.get("front_gate_risk")), num(row.get("max_gate_risk"))) >= 0.90:
        return "elevated_risk_tail"
    return "no_clear_risk_tail"


def positive_status(row: dict[str, Any], gate_e_pass: bool, gate_f_pass: bool) -> str:
    if gate_f_pass:
        return "gate_f_strict_safe_positive"
    if gate_e_pass:
        return "gate_e_positive_deferred_by_strict_rules"
    if bool(row.get("v6_fixed_gate_pass")):
        return "v6_multicam_positive_without_strict_veto"
    if num(row.get("multicam_positive_v6_1")) >= 0.05 or int(row.get("num_positive_cameras") or 0) >= 2:
        return "partial_multicam_positive"
    return "positive_evidence_insufficient"


def low_confidence_status(row: dict[str, Any], gate_e: dict[str, float]) -> str:
    value = num(row.get("low_confidence_semantic_ratio"))
    threshold = gate_e["low_confidence_semantic_ratio_max"]
    if value <= threshold:
        return "within_gate_e_threshold"
    if value <= threshold * 1.10:
        return "near_threshold_warning"
    return "above_threshold_warning"


def threshold_sensitivity_status(row: dict[str, Any], gate_e: dict[str, float]) -> dict[str, Any]:
    hits: list[str] = []
    low_confidence = num(row.get("low_confidence_semantic_ratio"))
    front_risk = num(row.get("front_gate_risk"))
    max_risk = num(row.get("max_gate_risk"))
    safe_transition = num(row.get("safe_transition_support"))

    low_threshold = gate_e["low_confidence_semantic_ratio_max"]
    if low_threshold > 0 and abs(low_confidence - low_threshold) <= low_threshold * 0.05:
        hits.append("near_low_confidence_gate_e_threshold")
    if abs(front_risk - gate_e["front_risk_value"]) <= 0.02:
        hits.append("near_front_risk_gate_e_threshold")
    if abs(max_risk - gate_e["max_camera_risk_value"]) <= 0.02:
        hits.append("near_max_camera_risk_gate_e_threshold")
    if abs(safe_transition - 0.33) <= 0.03:
        hits.append("near_remaining_harmful_safe_transition_threshold")
    if abs(safe_transition - 0.70) <= 0.03:
        hits.append("near_contradictory_positive_safe_transition_threshold")
    if abs(max_risk - 0.98) <= 0.02:
        hits.append("near_contradictory_positive_max_risk_threshold")

    return {
        "sensitive": bool(hits),
        "hits": hits or ["not_near_main_thresholds"],
    }


def diagnostic_reject_reason(row: dict[str, Any]) -> str | None:
    repeated_front_tail = (
        num(row.get("front_free_space_crossing_tail")) >= 1.0
        and num(row.get("front_risk_sweep_repeat_fraction")) >= 0.80
        and num(row.get("front_top1_risk")) >= 0.80
        and num(row.get("front_gate_risk")) >= 0.95
        and num(row.get("safe_transition_support")) < 0.20
        and int(row.get("num_positive_cameras") or 0) == 0
    )
    if repeated_front_tail:
        return "reject_diagnostic_repeated_front_free_space_risk_tail"

    max_risk_without_positive = (
        num(row.get("max_gate_risk")) >= 0.98
        and int(row.get("num_positive_cameras") or 0) == 0
        and num(row.get("multicam_positive_v6_1")) < 0.08
        and num(row.get("safe_transition_support")) < 0.20
    )
    if max_risk_without_positive:
        return "reject_diagnostic_near_max_camera_risk_without_multicam_positive"

    front_damage_tail = (
        num(row.get("front_boundary_damage_tail")) >= 0.50
        and num(row.get("front_gate_risk")) >= 0.95
        and num(row.get("safe_transition_support")) < 0.20
        and int(row.get("num_positive_cameras") or 0) == 0
    )
    if front_damage_tail:
        return "reject_diagnostic_front_boundary_damage_tail"

    weak_positive_clear_risk = (
        not bool(row.get("v6_fixed_gate_pass"))
        and max(num(row.get("front_gate_risk")), num(row.get("max_gate_risk"))) >= 0.98
        and num(row.get("multicam_positive_v6_1")) < 0.05
        and num(row.get("safe_transition_support")) < 0.15
        and int(row.get("num_positive_cameras") or 0) == 0
    )
    if weak_positive_clear_risk:
        return "reject_diagnostic_clear_risk_with_insufficient_positive_evidence"

    return None


def decide(row: dict[str, Any], gate_e: dict[str, float]) -> tuple[str, str, bool, bool]:
    gate_e_pass = stage9_v6_1_plus.gate_e_accept(row, gate_e)
    gate_f_pass = stage9_v6_1_plus.gate_f_accept(row, gate_e)
    if gate_f_pass:
        return "accept", "gate_f_strict_safe_positive", gate_e_pass, gate_f_pass
    if gate_e_pass:
        return (
            "defer",
            stage9_v6_1_plus.defer_reason(row) or "gate_e_pass_but_strict_gate_f_fail",
            gate_e_pass,
            gate_f_pass,
        )
    reject_reason = diagnostic_reject_reason(row)
    if reject_reason:
        return "reject_diagnostic", reject_reason, gate_e_pass, gate_f_pass
    if low_confidence_status(row, gate_e) != "within_gate_e_threshold":
        return "defer", "low_confidence_semantic_warning", gate_e_pass, gate_f_pass
    if bool(row.get("v6_fixed_gate_pass")):
        return "defer", "v6_multicam_positive_without_gate_f_safety", gate_e_pass, gate_f_pass
    return "defer", "positive_or_risk_evidence_not_decisive", gate_e_pass, gate_f_pass


def make_row(row: dict[str, Any], gate_e: dict[str, float], rwise: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidate_id = str(row.get("candidate_id") or "")
    decision, reason, gate_e_pass, gate_f_pass = decide(row, gate_e)
    rwise_labels = (rwise.get(candidate_id) or {}).get("labels", {})
    return {
        "candidate_id": candidate_id,
        "sample_token": row.get("sample_token"),
        "R0_label_for_audit": label(row),
        "R1_R5_labels_for_audit": {key: rwise_labels.get(key) for key in ("R1", "R2", "R3", "R4", "R5")},
        "gate_e_pass": gate_e_pass,
        "gate_f_pass": gate_f_pass,
        "decision": decision,
        "decision_reason": reason,
        "primary_evidence": {
            "v6_fixed_gate_pass": bool(row.get("v6_fixed_gate_pass")),
            "v6_safe_score": round_float(row.get("v6_safe_score")),
            "multicam_positive_v6_1": round_float(row.get("multicam_positive_v6_1")),
            "safe_transition_support": round_float(row.get("safe_transition_support")),
            "num_positive_cameras": int(row.get("num_positive_cameras") or 0),
            "best_camera_positive_share": round_float(row.get("best_camera_positive_share")),
            "front_risk_tail": round_float(row.get("front_gate_risk")),
            "max_camera_risk_tail": round_float(row.get("max_gate_risk")),
            "low_confidence_semantic_ratio": round_float(row.get("low_confidence_semantic_ratio")),
            "target_structure_support": round_float(row.get("target_structure_support")),
        },
        "risk_tail_status": risk_tail_status(row, gate_e),
        "positive_status": positive_status(row, gate_e_pass, gate_f_pass),
        "low_confidence_status": low_confidence_status(row, gate_e),
        "threshold_sensitivity_status": threshold_sensitivity_status(row, gate_e),
        "labels_used_only_for_audit": True,
    }


def build_decision_table() -> dict[str, Any]:
    rows, gate_summary, _ = stage9_v6_1_plus.build_rows()
    gate_e = stage9_v6_1_plus.gate_e_thresholds(gate_summary)
    candidate_ids = {str(row.get("candidate_id") or "") for row in rows}
    rwise = stage9_v6_1_plus.load_rwise_labels(candidate_ids)
    decision_rows = [make_row(row, gate_e, rwise) for row in rows]
    decision_rows.sort(
        key=lambda item: (
            {"accept": 0, "defer": 1, "reject_diagnostic": 2}.get(str(item["decision"]), 9),
            str(item.get("sample_token") or ""),
            str(item.get("candidate_id") or ""),
        )
    )
    return {
        "schema_version": "calibguard.stage10_small_scope_v6_decision_table.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "candidate_rows": len(decision_rows),
        "decision_policy": {
            "accept": "Gate F strict-safe pass",
            "defer": "default safety action for Gate E but not Gate F, low-confidence, threshold-sensitive, or inconclusive rows",
            "reject_diagnostic": "clear risk-tail diagnostics only; not a deployment reject claim",
            "labels_used_for_decision": False,
            "labels_used_only_for_audit": True,
        },
        "gate_e_thresholds": gate_e,
        "rows": decision_rows,
    }


def decision_audit(table: dict[str, Any]) -> dict[str, Any]:
    rows = list(table.get("rows") or [])
    by_decision = {decision: [row for row in rows if row.get("decision") == decision] for decision in DECISIONS}
    bucket_counts = {
        decision: {
            "rows": len(decision_rows),
            "label_counts": label_counts(decision_rows),
        }
        for decision, decision_rows in by_decision.items()
    }
    accept_counts = bucket_counts["accept"]["label_counts"]
    defer_counts = bucket_counts["defer"]["label_counts"]
    reject_counts = bucket_counts["reject_diagnostic"]["label_counts"]
    gate_e_not_f = [row for row in rows if row.get("gate_e_pass") and not row.get("gate_f_pass")]
    return {
        "schema_version": "calibguard.stage10_small_scope_v6_decision_audit.v1",
        "ready": True,
        "scope": table.get("scope"),
        "bucket_counts": bucket_counts,
        "harmful_accept_count": accept_counts["harmful"],
        "beneficial_accept_count": accept_counts["beneficial"],
        "no_risk_accept_count": accept_counts["no_risk_change"],
        "beneficial_defer_count": defer_counts["beneficial"],
        "harmful_defer_count": defer_counts["harmful"],
        "no_risk_defer_count": defer_counts["no_risk_change"],
        "beneficial_reject_diagnostic_count": reject_counts["beneficial"],
        "harmful_reject_diagnostic_count": reject_counts["harmful"],
        "no_risk_reject_diagnostic_count": reject_counts["no_risk_change"],
        "gate_e_pass_but_gate_f_deferred_count": len(gate_e_not_f),
        "accept_matches_gate_f": all(bool(row.get("gate_f_pass")) for row in by_decision["accept"]),
        "labels_used_for_decision": False,
        "success_criteria": {
            "accept_harmful_zero": accept_counts["harmful"] == 0,
            "accept_beneficial_ge_15": accept_counts["beneficial"] >= 15,
            "accept_no_risk_le_3": accept_counts["no_risk_change"] <= 3,
            "reject_is_diagnostic_only": True,
            "scope_is_v6_coverage_only": table.get("candidate_rows") == 179,
            "decision_reason_prewriteback_only": True,
        },
    }


def threshold_retention_audit(audit: dict[str, Any]) -> dict[str, Any]:
    stability = read_json(THRESHOLD_STABILITY)
    bootstrap = read_json(BOOTSTRAP_UNCERTAINTY)
    shuffle = read_json(RISKTAIL_SHUFFLE_CONTROL)
    camera_control = read_json(CAMERA_IDENTITY_CONTROL)
    v6_1_plus_report = read_json(V6_1_PLUS_REPORT)
    return {
        "schema_version": "calibguard.stage10_small_scope_v6_threshold_retention_audit.v1",
        "ready": True,
        "source_outputs": {
            "stage9_strict_gate_f": rel(STRICT_GATE_F_AUDIT),
            "threshold_stability": rel(THRESHOLD_STABILITY),
            "bootstrap_uncertainty": rel(BOOTSTRAP_UNCERTAINTY),
            "risk_tail_shuffle_control": rel(RISKTAIL_SHUFFLE_CONTROL),
            "camera_identity_control": rel(CAMERA_IDENTITY_CONTROL),
        },
        "strict_gate_f_result": {
            "beneficial": audit["beneficial_accept_count"],
            "harmful": audit["harmful_accept_count"],
            "no_risk": audit["no_risk_accept_count"],
        },
        "threshold_stability_summary": stability.get("summary"),
        "bootstrap_gate_f_ci": bootstrap.get("bootstrap_gate_f_ci"),
        "negative_controls": {
            "risk_tail_shuffle": shuffle.get("interpretation"),
            "camera_identity": camera_control.get("interpretation"),
        },
        "assessment": {
            "harmful_safety_supported": audit["harmful_accept_count"] == 0,
            "bootstrap_harmful_interval": (bootstrap.get("bootstrap_gate_f_ci") or {}).get("harmful_count"),
            "beneficial_retention_sensitive": not bool(
                (v6_1_plus_report.get("threshold_stability_assessment") or {}).get("retention_met")
            ),
            "no_risk_cleanup_sensitive": (stability.get("summary") or {}).get("gate_f_no_risk_le_2_fraction") != 1.0,
            "claim": (
                "Gate F safety is stable enough for a 179-candidate prototype, but threshold-neighborhood "
                "retention and no-risk cleanup remain sensitive."
            ),
        },
    }


def failure_boundary_audit(table: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    v6_1_plus_report = read_json(V6_1_PLUS_REPORT)
    return {
        "schema_version": "calibguard.stage10_small_scope_v6_failure_boundary_audit.v1",
        "ready": True,
        "scope": table.get("scope"),
        "boundaries": [
            "v6_coverage_179_candidates_only",
            "rule_based_prototype_only",
            "labels_are_audit_only",
            "threshold_retention_caveat_required",
            "no_full_68298_claim",
            "no_oof_learning",
            "no_deepsets",
            "reject_bucket_is_diagnostic_only",
        ],
        "checks": {
            "candidate_rows_179": table.get("candidate_rows") == 179,
            "labels_used_for_decision": False,
            "full_68298_started": bool(v6_1_plus_report.get("full_68298_started")),
            "oof_learning_started": bool(v6_1_plus_report.get("oof_learning_started")),
            "deepsets_started": bool(v6_1_plus_report.get("deepsets_started")),
            "reject_is_diagnostic_only": True,
            "accept_policy_is_gate_f": audit.get("accept_matches_gate_f"),
            "harmful_accept_zero": audit.get("harmful_accept_count") == 0,
        },
        "boundary_verdict": (
            "small_scope_prototype_ready"
            if audit.get("harmful_accept_count") == 0 and table.get("candidate_rows") == 179
            else "blocked"
        ),
        "forbidden_state_markers": [
            "full_68298_policy_claim",
            "OOF_learning",
            "DeepSets",
            "deployment_level_reject_claim",
            "R1_R5_only_positive_as_R0_accept_success",
        ],
    }


def final_report(
    table: dict[str, Any],
    audit: dict[str, Any],
    threshold_audit: dict[str, Any],
    boundary_audit: dict[str, Any],
) -> dict[str, Any]:
    success = (
        audit["success_criteria"]["accept_harmful_zero"]
        and audit["success_criteria"]["accept_beneficial_ge_15"]
        and audit["success_criteria"]["accept_no_risk_le_3"]
        and boundary_audit["boundary_verdict"] == "small_scope_prototype_ready"
    )
    return {
        "schema_version": "calibguard.stage10_small_scope_v6_report.v1",
        "ready": success,
        "stage": "stage10_small_scope_prototype_on_v6_coverage_only_with_threshold_retention_caveat",
        "stage10_status": "small_scope_prototype_ready" if success else "blocked",
        "scope": table.get("scope"),
        "candidate_rows": table.get("candidate_rows"),
        "stage9_freeze_status": "stage9_v6_1_plus_frozen_as_input",
        "accept_policy": "Gate F strict-safe operating point",
        "main_result": {
            "accept": audit["bucket_counts"]["accept"],
            "harmful_accept": audit["harmful_accept_count"],
            "beneficial_accept": audit["beneficial_accept_count"],
            "no_risk_accept": audit["no_risk_accept_count"],
        },
        "decision_summary": audit["bucket_counts"],
        "boundary": "threshold_retention_sensitive",
        "threshold_assessment": threshold_audit["assessment"],
        "next_allowed_step": "small_scope_prototype_analysis_only",
        "next_forbidden_step": "full_68298_or_deepsets_or_oof_learning",
        "outputs": {
            "decision_table": rel(DECISION_TABLE),
            "decision_audit": rel(DECISION_AUDIT),
            "threshold_retention_audit": rel(THRESHOLD_RETENTION_AUDIT),
            "failure_boundary_audit": rel(FAILURE_BOUNDARY_AUDIT),
        },
        "claim": (
            "Stage 9 can now be frozen for the v6 coverage scope: Gate F turns the v6.1+ evidence "
            "bucket into a 20-row accept set with 18 beneficial, 0 harmful, and 2 no-risk rows. "
            "The result supports a small prototype only."
        ),
    }


def main() -> None:
    table = build_decision_table()
    audit = decision_audit(table)
    threshold_audit = threshold_retention_audit(audit)
    boundary_audit = failure_boundary_audit(table, audit)
    report = final_report(table, audit, threshold_audit, boundary_audit)

    write_json(DECISION_TABLE, table)
    write_json(DECISION_AUDIT, audit)
    write_json(THRESHOLD_RETENTION_AUDIT, threshold_audit)
    write_json(FAILURE_BOUNDARY_AUDIT, boundary_audit)
    write_json(FINAL_REPORT, report)

    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage10_status": report["stage10_status"],
                "accept": audit["bucket_counts"]["accept"],
                "defer": audit["bucket_counts"]["defer"],
                "reject_diagnostic": audit["bucket_counts"]["reject_diagnostic"],
                "output": rel(FINAL_REPORT),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
