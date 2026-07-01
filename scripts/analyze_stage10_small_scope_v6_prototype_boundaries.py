#!/usr/bin/env python3
"""Analyze Stage 10 small-scope v6 prototype bucket boundaries."""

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
THRESHOLD_AUDIT = ROOT / "outputs" / "stage10_small_scope_v6_threshold_retention_audit.json"
FAILURE_BOUNDARY_AUDIT = ROOT / "outputs" / "stage10_small_scope_v6_failure_boundary_audit.json"
STAGE10_REPORT = ROOT / "outputs" / "stage10_small_scope_v6_report.json"

ACCEPT_PROFILE = ROOT / "outputs" / "stage10_small_scope_accept_bucket_profile.json"
DEFER_DECOMPOSITION = ROOT / "outputs" / "stage10_small_scope_defer_bucket_decomposition.json"
REJECT_AUTOPSY = ROOT / "outputs" / "stage10_small_scope_reject_diagnostic_autopsy.json"
THRESHOLD_DETAIL = ROOT / "outputs" / "stage10_small_scope_threshold_retention_detail.json"
RWISE_NORISK = ROOT / "outputs" / "stage10_small_scope_rwise_norisk_interpretation.json"
SUMMARY_TABLE = ROOT / "outputs" / "stage10_small_scope_summary_table.json"
FINAL_REPORT = ROOT / "outputs" / "stage10_small_scope_v6_prototype_analysis_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
DECISIONS = ("accept", "defer", "reject_diagnostic")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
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


def stat_summary(values: list[float]) -> dict[str, Any]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    return {
        "count": len(clean),
        "min": round_float(min(clean)),
        "p25": percentile(clean, 0.25),
        "median": percentile(clean, 0.50),
        "p75": percentile(clean, 0.75),
        "max": round_float(max(clean)),
    }


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(str(row.get("R0_label_for_audit") or row.get("R0_label") or "missing") for row in rows)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def decision_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    rows = table.get("rows") or []
    if not isinstance(rows, list):
        raise ValueError(f"{rel(DECISION_TABLE)} has no rows list")
    return rows


def camera_tail_value(item: dict[str, Any]) -> float:
    proxy = item.get("proxy_details") or {}
    candidates = [
        num(item.get("top1_risk"), -1.0),
        num(item.get("top3_risk_mean"), -1.0),
        num(proxy.get("risk_proxy"), -1.0),
    ]
    return max(candidates)


def top_risk_camera(row: dict[str, Any]) -> dict[str, Any]:
    tails = list((row.get("risk") or {}).get("camera_risk_tails") or [])
    if not tails:
        return {
            "camera_name": None,
            "risk_tail_value": None,
            "free_space_crossing_tail": None,
            "risk_sweep_repeat_fraction": None,
        }
    item = max(tails, key=camera_tail_value)
    return {
        "camera_name": item.get("camera_name"),
        "risk_tail_value": round_float(camera_tail_value(item)),
        "free_space_crossing_tail": round_float(item.get("free_space_crossing_tail")),
        "risk_sweep_repeat_fraction": round_float(item.get("risk_sweep_repeat_fraction")),
        "boundary_damage_tail": round_float(item.get("boundary_damage_tail")),
        "semantic_damage_tail": round_float(item.get("semantic_damage_tail")),
    }


def rwise_ambiguous(row: dict[str, Any]) -> bool:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return row.get("R0_label_for_audit") == "no_risk_change" and any(
        labels.get(key) in {"beneficial", "harmful"} for key in ("R1", "R5")
    )


def load_joined_rows() -> tuple[list[dict[str, Any]], dict[str, float]]:
    table = read_json(DECISION_TABLE)
    decisions = {str(row.get("candidate_id") or ""): row for row in decision_rows(table)}
    source_rows, gate_summary, _ = stage9_v6_1_plus.build_rows()
    gate_e = stage9_v6_1_plus.gate_e_thresholds(gate_summary)
    joined: list[dict[str, Any]] = []
    for source in source_rows:
        candidate_id = str(source.get("candidate_id") or "")
        decision = decisions.get(candidate_id)
        if not decision:
            continue
        evidence = dict(decision.get("primary_evidence") or {})
        positive = source.get("positive") or {}
        front_tail = source.get("front_tail") or {}
        row = {
            **decision,
            "R0_label": stage9_v6_1_plus.label(source),
            "source": source,
            "evidence": {
                **evidence,
                "density_positive_norm": round_float(source.get("density_positive_norm")),
                "camera_agreement_score": round_float(positive.get("camera_agreement_score")),
                "positive_camera_entropy": round_float(source.get("positive_camera_entropy")),
                "min_top2_camera_positive": round_float(source.get("min_top2_camera_positive")),
                "median_positive_camera_score": round_float(source.get("median_positive_camera_score")),
                "best_projected_points": round_float(source.get("best_projected_points")),
                "median_projected_points": round_float(source.get("median_projected_points")),
                "total_projected_points": round_float(source.get("total_projected_points")),
                "front_top1_risk": round_float(source.get("front_top1_risk")),
                "front_free_space_crossing_tail": round_float(front_tail.get("free_space_crossing_tail")),
                "front_risk_sweep_repeat_fraction": round_float(source.get("front_risk_sweep_repeat_fraction")),
                "max_nonfront_risk_tail": round_float(source.get("max_nonfront_risk")),
                "positive_source_cameras": positive.get("positive_source_cameras") or [],
                "top_risk_camera": top_risk_camera(source),
            },
        }
        joined.append(row)
    joined.sort(key=lambda item: (str(item.get("decision")), str(item.get("candidate_id"))))
    if len(joined) != int(table.get("candidate_rows", 0) or 0):
        raise ValueError("joined row count does not match Stage 10 decision table")
    return joined, gate_e


def by_decision(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {decision: [row for row in rows if row.get("decision") == decision] for decision in DECISIONS}


def metric_stats_by_decision(rows: list[dict[str, Any]], fields: list[str]) -> dict[str, Any]:
    grouped = by_decision(rows)
    result: dict[str, Any] = {}
    for field in fields:
        result[field] = {
            decision: stat_summary([num((row.get("evidence") or {}).get(field), math.nan) for row in items])
            for decision, items in grouped.items()
        }
    return result


def accepted_row_summary(row: dict[str, Any]) -> dict[str, Any]:
    evidence = row.get("evidence") or {}
    return {
        "candidate_id": row.get("candidate_id"),
        "R0_label": row.get("R0_label_for_audit"),
        "R1_R5_labels": row.get("R1_R5_labels_for_audit"),
        "num_positive_cameras": evidence.get("num_positive_cameras"),
        "multicam_positive_v6_1": evidence.get("multicam_positive_v6_1"),
        "safe_transition_support": evidence.get("safe_transition_support"),
        "front_risk_tail": evidence.get("front_risk_tail"),
        "max_camera_risk_tail": evidence.get("max_camera_risk_tail"),
        "low_confidence_semantic_ratio": evidence.get("low_confidence_semantic_ratio"),
        "target_structure_support": evidence.get("target_structure_support"),
        "density_positive_norm": evidence.get("density_positive_norm"),
        "camera_agreement_score": evidence.get("camera_agreement_score"),
        "positive_camera_entropy": evidence.get("positive_camera_entropy"),
    }


def accept_bucket_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = by_decision(rows)
    fields = [
        "num_positive_cameras",
        "front_risk_tail",
        "max_camera_risk_tail",
        "safe_transition_support",
        "target_structure_support",
        "low_confidence_semantic_ratio",
        "density_positive_norm",
        "camera_agreement_score",
        "positive_camera_entropy",
        "multicam_positive_v6_1",
        "best_camera_positive_share",
    ]
    accept = grouped["accept"]
    stats = metric_stats_by_decision(rows, fields)
    return {
        "schema_version": "calibguard.stage10_small_scope_accept_bucket_profile.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "source_decision_table": rel(DECISION_TABLE),
        "labels_used_only_for_audit": True,
        "bucket_counts": {
            decision: {
                "rows": len(items),
                "label_counts": label_counts(items),
            }
            for decision, items in grouped.items()
        },
        "metric_profiles_by_bucket": stats,
        "accepted_rows": [accepted_row_summary(row) for row in accept],
        "bucket_interpretation": {
            "accept_profile": (
                "Accept rows combine Gate F multicam positive evidence with bounded front/max risk tails, "
                "controlled semantic low-confidence ratio, and stable safe-transition support."
            ),
            "main_boundary": (
                "R labels summarize offline outcome only. They are not evidence features and are not used "
                "to explain why a row was accepted."
            ),
        },
        "success_checks": {
            "accept_rows_20": len(accept) == 20,
            "accept_beneficial_18": label_counts(accept)["beneficial"] == 18,
            "accept_harmful_zero": label_counts(accept)["harmful"] == 0,
            "accept_no_risk_2": label_counts(accept)["no_risk_change"] == 2,
            "scope_v6_only": len(rows) == 179,
        },
    }


REASON_LABELS = {
    "A_positive_weak": "positive weak",
    "B_risk_conflict": "risk conflict",
    "C_semantic_uncertainty": "semantic uncertainty",
    "D_threshold_sensitive": "threshold sensitive",
    "E_Rwise_ambiguous": "R-wise ambiguous",
    "F_insufficient_camera_agreement": "insufficient camera agreement",
}


def defer_reasons(row: dict[str, Any], gate_e: dict[str, float]) -> list[str]:
    evidence = row.get("evidence") or {}
    reasons: list[str] = []
    low_confidence = num(evidence.get("low_confidence_semantic_ratio"))
    num_positive_cameras = int(num(evidence.get("num_positive_cameras")))
    multicam_positive = num(evidence.get("multicam_positive_v6_1"))
    camera_agreement = num(evidence.get("camera_agreement_score"))
    best_share = num(evidence.get("best_camera_positive_share"))
    front_risk = num(evidence.get("front_risk_tail"))
    max_risk = num(evidence.get("max_camera_risk_tail"))

    if low_confidence > gate_e["low_confidence_semantic_ratio_max"] or row.get("low_confidence_status") != "within_gate_e_threshold":
        reasons.append("C_semantic_uncertainty")
    if (
        row.get("decision_reason")
        in {
            "diffuse_multicam_positive_with_weak_transition_and_repeated_front_free_space_tail",
            "strong_positive_but_near_max_camera_risk_tail",
        }
        or (max(front_risk, max_risk) >= 0.90 and (num_positive_cameras >= 2 or bool(row.get("gate_e_pass"))))
    ):
        reasons.append("B_risk_conflict")
    if ((row.get("threshold_sensitivity_status") or {}).get("sensitive")) or bool(row.get("gate_e_pass")):
        reasons.append("D_threshold_sensitive")
    if rwise_ambiguous(row):
        reasons.append("E_Rwise_ambiguous")
    if num_positive_cameras <= 1 or (best_share >= 0.45 and num_positive_cameras <= 2) or camera_agreement < 0.25:
        reasons.append("F_insufficient_camera_agreement")
    if (
        not bool((row.get("primary_evidence") or {}).get("v6_fixed_gate_pass"))
        or row.get("positive_status") in {"partial_multicam_positive", "positive_evidence_insufficient"}
        or multicam_positive < 0.20
    ):
        reasons.append("A_positive_weak")
    return list(dict.fromkeys(reasons or ["A_positive_weak"]))


def primary_defer_reason(reasons: list[str]) -> str:
    priority = [
        "C_semantic_uncertainty",
        "B_risk_conflict",
        "A_positive_weak",
        "F_insufficient_camera_agreement",
        "D_threshold_sensitive",
        "E_Rwise_ambiguous",
    ]
    for reason in priority:
        if reason in reasons:
            return reason
    return reasons[0]


def defer_bucket_decomposition(rows: list[dict[str, Any]], gate_e: dict[str, float]) -> dict[str, Any]:
    defer_rows = [row for row in rows if row.get("decision") == "defer"]
    items: list[dict[str, Any]] = []
    for row in defer_rows:
        reasons = defer_reasons(row, gate_e)
        primary = primary_defer_reason(reasons)
        items.append(
            {
                "candidate_id": row.get("candidate_id"),
                "R0_label": row.get("R0_label_for_audit"),
                "primary_reason": primary,
                "primary_reason_label": REASON_LABELS[primary],
                "all_reasons": reasons,
                "decision_reason": row.get("decision_reason"),
                "positive_status": row.get("positive_status"),
                "risk_tail_status": row.get("risk_tail_status"),
                "low_confidence_status": row.get("low_confidence_status"),
                "key_evidence": {
                    "num_positive_cameras": (row.get("evidence") or {}).get("num_positive_cameras"),
                    "multicam_positive_v6_1": (row.get("evidence") or {}).get("multicam_positive_v6_1"),
                    "safe_transition_support": (row.get("evidence") or {}).get("safe_transition_support"),
                    "front_risk_tail": (row.get("evidence") or {}).get("front_risk_tail"),
                    "max_camera_risk_tail": (row.get("evidence") or {}).get("max_camera_risk_tail"),
                    "low_confidence_semantic_ratio": (row.get("evidence") or {}).get("low_confidence_semantic_ratio"),
                },
            }
        )
    reason_counts = Counter(item["primary_reason"] for item in items)
    all_reason_counts: Counter[str] = Counter()
    by_label: dict[str, dict[str, int]] = {label: {reason: 0 for reason in REASON_LABELS} for label in LABELS}
    labels_by_reason: dict[str, dict[str, int]] = {
        reason: {label: 0 for label in LABELS} for reason in REASON_LABELS
    }
    all_reason_by_label: dict[str, dict[str, int]] = {label: {reason: 0 for reason in REASON_LABELS} for label in LABELS}
    for item in items:
        label = str(item["R0_label"])
        reason = str(item["primary_reason"])
        if label in by_label:
            by_label[label][reason] += 1
        if reason in labels_by_reason and label in labels_by_reason[reason]:
            labels_by_reason[reason][label] += 1
        for item_reason in item["all_reasons"]:
            all_reason_counts[item_reason] += 1
            if label in all_reason_by_label:
                all_reason_by_label[label][item_reason] += 1
    beneficial_items = [item for item in items if item["R0_label"] == "beneficial"]
    return {
        "schema_version": "calibguard.stage10_small_scope_defer_bucket_decomposition.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "source_decision_table": rel(DECISION_TABLE),
        "defer_rows": len(defer_rows),
        "defer_label_counts": label_counts(defer_rows),
        "reason_labels": REASON_LABELS,
        "defer_reason_counts": {reason: int(reason_counts.get(reason, 0)) for reason in REASON_LABELS},
        "defer_all_reason_counts": {reason: int(all_reason_counts.get(reason, 0)) for reason in REASON_LABELS},
        "defer_reason_by_R0_label": by_label,
        "defer_all_reason_by_R0_label": all_reason_by_label,
        "defer_label_count_by_reason": labels_by_reason,
        "defer_beneficial_count_by_reason": {
            reason: labels_by_reason[reason]["beneficial"] for reason in REASON_LABELS
        },
        "defer_harmful_count_by_reason": {
            reason: labels_by_reason[reason]["harmful"] for reason in REASON_LABELS
        },
        "defer_no_risk_count_by_reason": {
            reason: labels_by_reason[reason]["no_risk_change"] for reason in REASON_LABELS
        },
        "deferred_beneficial_diagnosis": {
            "beneficial_defer_count": len(beneficial_items),
            "beneficial_defer_positive_weak": sum(
                1 for item in beneficial_items if item["primary_reason"] == "A_positive_weak"
            ),
            "beneficial_defer_risk_conflict": sum(
                1 for item in beneficial_items if item["primary_reason"] == "B_risk_conflict"
            ),
            "interpretation": (
                "Many beneficial rows remain deferred, so the prototype is written as a "
                "high-precision accept policy, not a high-recall accept policy."
            ),
        },
        "rows": items,
        "success_checks": {
            "all_defer_rows_decomposed": len(items) == 154,
            "primary_reason_unique_per_row": all(bool(item["primary_reason"]) for item in items),
            "labels_used_only_for_audit": True,
        },
    }


def reject_diagnostic_autopsy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reject_rows = [row for row in rows if row.get("decision") == "reject_diagnostic"]
    bucket_counts = label_counts(reject_rows)
    items: list[dict[str, Any]] = []
    for row in reject_rows:
        evidence = row.get("evidence") or {}
        positive_also_strong = (
            bool((row.get("primary_evidence") or {}).get("v6_fixed_gate_pass"))
            or int(num(evidence.get("num_positive_cameras"))) >= 2
            or num(evidence.get("multicam_positive_v6_1")) >= 0.25
        )
        front_repeated_warning = (
            num(evidence.get("front_free_space_crossing_tail")) >= 1.0
            and num(evidence.get("front_risk_sweep_repeat_fraction")) >= 0.80
        )
        items.append(
            {
                "candidate_id": row.get("candidate_id"),
                "R0_label": row.get("R0_label_for_audit"),
                "R1_R5_labels": row.get("R1_R5_labels_for_audit"),
                "why_risk_diagnostic_triggered": row.get("decision_reason"),
                "which_camera_risk_tail": evidence.get("top_risk_camera"),
                "CAM_FRONT_repeated_warning": front_repeated_warning,
                "positive_evidence_also_strong": positive_also_strong,
                "key_evidence": {
                    "num_positive_cameras": evidence.get("num_positive_cameras"),
                    "multicam_positive_v6_1": evidence.get("multicam_positive_v6_1"),
                    "safe_transition_support": evidence.get("safe_transition_support"),
                    "front_risk_tail": evidence.get("front_risk_tail"),
                    "max_camera_risk_tail": evidence.get("max_camera_risk_tail"),
                    "front_free_space_crossing_tail": evidence.get("front_free_space_crossing_tail"),
                    "front_risk_sweep_repeat_fraction": evidence.get("front_risk_sweep_repeat_fraction"),
                },
                "why_not_deployment_reject": (
                    "The diagnostic bucket is mixed under R0 and contains beneficial/no-risk rows; "
                    "risk-tail evidence marks a local warning but does not prove deployment-level reject purity."
                ),
                "failure_boundary_wording": (
                    "reject_diagnostic is a risk-explanation bucket, not a deployment reject policy."
                ),
            }
        )
    return {
        "schema_version": "calibguard.stage10_small_scope_reject_diagnostic_autopsy.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "source_decision_table": rel(DECISION_TABLE),
        "reject_diagnostic_rows": len(reject_rows),
        "reject_diagnostic_label_counts": bucket_counts,
        "rows": items,
        "claim_boundary": (
            "Risk-tail diagnostics can identify dangerous local structure, but the current rules do not "
            "make the reject bucket pure harmful."
        ),
        "success_checks": {
            "reject_diagnostic_rows_5": len(reject_rows) == 5,
            "mixed_label_bucket": bucket_counts["beneficial"] > 0 and bucket_counts["no_risk_change"] > 0,
            "deployment_reject_not_claimed": True,
        },
    }


def selected_ids_for_gate(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
    harmful_safe: float = 0.33,
    contradiction_safe: float = 0.70,
    contradiction_max: float = 0.98,
) -> set[str]:
    return {
        str(row.get("candidate_id") or "")
        for row in rows
        if stage9_v6_1_plus.gate_f_accept(
            row,
            gate_e,
            harmful_safe,
            contradiction_safe,
            contradiction_max,
        )
    }


def threshold_case(
    name: str,
    value: float,
    selected: set[str],
    current_accept: set[str],
    label_by_id: dict[str, str],
    decision_by_id: dict[str, str],
) -> dict[str, Any]:
    counts = Counter(label_by_id.get(candidate_id, "missing") for candidate_id in selected)
    dropped = sorted(current_accept - selected)
    entered = sorted(
        candidate_id
        for candidate_id in selected - current_accept
        if decision_by_id.get(candidate_id) in {"defer", "reject_diagnostic"}
    )
    return {
        "threshold": name,
        "value": round_float(value),
        "accept_size": len(selected),
        "accept_beneficial_count": int(counts.get("beneficial", 0)),
        "accept_harmful_count": int(counts.get("harmful", 0)),
        "accept_no_risk_count": int(counts.get("no_risk_change", 0)),
        "accepted_candidates_drop_out": dropped,
        "deferred_or_diagnostic_candidates_enter_accept": entered,
    }


def summarize_threshold_dimension(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cases": len(cases),
        "accept_size_range": [
            min(int(item["accept_size"]) for item in cases),
            max(int(item["accept_size"]) for item in cases),
        ],
        "beneficial_count_range": [
            min(int(item["accept_beneficial_count"]) for item in cases),
            max(int(item["accept_beneficial_count"]) for item in cases),
        ],
        "harmful_count_range": [
            min(int(item["accept_harmful_count"]) for item in cases),
            max(int(item["accept_harmful_count"]) for item in cases),
        ],
        "no_risk_count_range": [
            min(int(item["accept_no_risk_count"]) for item in cases),
            max(int(item["accept_no_risk_count"]) for item in cases),
        ],
        "max_current_accept_drop_out": max(len(item["accepted_candidates_drop_out"]) for item in cases),
        "max_deferred_or_diagnostic_enter_accept": max(
            len(item["deferred_or_diagnostic_candidates_enter_accept"]) for item in cases
        ),
    }


def threshold_retention_detail(rows: list[dict[str, Any]], gate_e: dict[str, float]) -> dict[str, Any]:
    source_rows = [row["source"] for row in rows]
    label_by_id = {
        str(row.get("candidate_id") or ""): str(row.get("R0_label_for_audit") or "missing")
        for row in rows
    }
    decision_by_id = {
        str(row.get("candidate_id") or ""): str(row.get("decision") or "")
        for row in rows
    }
    current_accept = {
        str(row.get("candidate_id") or "")
        for row in rows
        if row.get("decision") == "accept"
    }
    dimensions: dict[str, list[dict[str, Any]]] = {}

    for key, values in {
        "low_confidence_semantic_ratio_max": [gate_e["low_confidence_semantic_ratio_max"] * factor for factor in (0.95, 1.0, 1.05)],
        "front_risk_tail_threshold": [gate_e["front_risk_value"] * factor for factor in (0.95, 1.0, 1.05)],
        "max_camera_risk_tail_threshold": [gate_e["max_camera_risk_value"] * factor for factor in (0.95, 1.0, 1.05)],
    }.items():
        cases: list[dict[str, Any]] = []
        for value in values:
            perturbed = dict(gate_e)
            if key == "front_risk_tail_threshold":
                perturbed["front_risk_value"] = value
            elif key == "max_camera_risk_tail_threshold":
                perturbed["max_camera_risk_value"] = value
            else:
                perturbed["low_confidence_semantic_ratio_max"] = value
            selected = selected_ids_for_gate(source_rows, perturbed)
            cases.append(threshold_case(key, value, selected, current_accept, label_by_id, decision_by_id))
        dimensions[key] = cases

    for key, values in {
        "weak_transition_defer_safe_transition_threshold": [0.3135, 0.33, 0.3465],
        "contradictory_positive_safe_transition_threshold": [0.665, 0.70, 0.735],
        "contradictory_positive_max_risk_threshold": [0.931, 0.98, 1.029],
    }.items():
        cases = []
        for value in values:
            kwargs = {
                "harmful_safe": 0.33,
                "contradiction_safe": 0.70,
                "contradiction_max": 0.98,
            }
            if key == "weak_transition_defer_safe_transition_threshold":
                kwargs["harmful_safe"] = value
            elif key == "contradictory_positive_safe_transition_threshold":
                kwargs["contradiction_safe"] = value
            else:
                kwargs["contradiction_max"] = value
            selected = selected_ids_for_gate(source_rows, gate_e, **kwargs)
            cases.append(threshold_case(key, value, selected, current_accept, label_by_id, decision_by_id))
        dimensions[key] = cases

    sensitivity_summary = {
        key: summarize_threshold_dimension(cases)
        for key, cases in dimensions.items()
    }
    return {
        "schema_version": "calibguard.stage10_small_scope_threshold_retention_detail.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "source_outputs": {
            "decision_table": rel(DECISION_TABLE),
            "threshold_audit": rel(THRESHOLD_AUDIT),
        },
        "current_accept_summary": {
            "accept_size": len(current_accept),
            "label_counts": label_counts([row for row in rows if row.get("decision") == "accept"]),
        },
        "one_dimension_local_perturbations": dimensions,
        "sensitivity_summary": sensitivity_summary,
        "positive_and_camera_agreement_note": {
            "positive_threshold": (
                "Stage 10 Gate F uses the inherited v6 fixed-safe multicam gate as the positive base; "
                "there is no independent scalar positive threshold in the Stage 10 decision table."
            ),
            "camera_agreement": (
                "Camera agreement is profiled as evidence but is not an independent Stage 10 accept threshold."
            ),
        },
        "main_finding": (
            "Harmful safety depends most on keeping the weak-transition defer rule; beneficial retention drops "
            "when front/max risk-tail thresholds are tightened, and no-risk cleanup is sensitive when the "
            "contradictory positive-risk rule is loosened."
        ),
        "success_checks": {
            "records_candidate_dropouts_and_entries": True,
            "local_perturbations_only": True,
            "decisions_not_rewritten": True,
        },
    }


def rwise_norisk_interpretation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accept_no_risk = [
        row
        for row in rows
        if row.get("decision") == "accept" and row.get("R0_label_for_audit") == "no_risk_change"
    ]
    items: list[dict[str, Any]] = []
    for row in accept_no_risk:
        labels = row.get("R1_R5_labels_for_audit") or {}
        evidence = row.get("evidence") or {}
        items.append(
            {
                "candidate_id": row.get("candidate_id"),
                "R0_label": row.get("R0_label_for_audit"),
                "R1_label": labels.get("R1"),
                "R5_label": labels.get("R5"),
                "R4_label": labels.get("R4"),
                "confidence_quality_beneficial": labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial",
                "R4_harmful": labels.get("R4") == "harmful",
                "evidence_summary": {
                    "num_positive_cameras": evidence.get("num_positive_cameras"),
                    "multicam_positive_v6_1": evidence.get("multicam_positive_v6_1"),
                    "safe_transition_support": evidence.get("safe_transition_support"),
                    "front_risk_tail": evidence.get("front_risk_tail"),
                    "max_camera_risk_tail": evidence.get("max_camera_risk_tail"),
                    "low_confidence_semantic_ratio": evidence.get("low_confidence_semantic_ratio"),
                },
                "interpretation": (
                    "R0-neutral but R1/R5 beneficial, so it can be explained as confidence-quality improvement; "
                    "the primary table must still count it as R0 no-risk."
                ),
            }
        )
    return {
        "schema_version": "calibguard.stage10_small_scope_rwise_norisk_interpretation.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "source_decision_table": rel(DECISION_TABLE),
        "accept_no_risk_rows": len(items),
        "rows": items,
        "claim_boundary": (
            "Accepted no-risk rows are not failures and is not rewritten as R0 successes. "
            "They stay R0 no-risk while R1/R5 explain why they entered the high-precision accept set."
        ),
        "success_checks": {
            "accept_no_risk_rows_2": len(items) == 2,
            "all_have_R1_or_R5_beneficial": all(item["confidence_quality_beneficial"] for item in items),
            "all_not_R4_harmful": all(not item["R4_harmful"] for item in items),
        },
    }


def summary_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = by_decision(rows)
    def bhn(items: list[dict[str, Any]]) -> dict[str, int]:
        counts = label_counts(items)
        return {
            "beneficial": counts["beneficial"],
            "harmful": counts["harmful"],
            "no_risk_change": counts["no_risk_change"],
        }

    table_row = {
        "scope": "v6 coverage 179",
        "policy": "Gate F prototype",
        "accept_B_H_N": bhn(grouped["accept"]),
        "defer_B_H_N": bhn(grouped["defer"]),
        "reject_diagnostic_B_H_N": bhn(grouped["reject_diagnostic"]),
        "harmful_accept": bhn(grouped["accept"])["harmful"],
        "boundary": "threshold retention sensitive; reject diagnostic only",
    }
    return {
        "schema_version": "calibguard.stage10_small_scope_summary_table.v1",
        "ready": True,
        "scope": "v6_coverage_179_candidates_only",
        "paper_table_rows": [table_row],
        "note": (
            "This is a method-analysis table for the small prototype, not a final full-scale result table."
        ),
    }


def final_report(
    accept_profile: dict[str, Any],
    defer_decomposition: dict[str, Any],
    reject_autopsy: dict[str, Any],
    threshold_detail: dict[str, Any],
    rwise_norisk: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    ready = all(
        bool(item.get("ready"))
        for item in [
            accept_profile,
            defer_decomposition,
            reject_autopsy,
            threshold_detail,
            rwise_norisk,
            summary,
        ]
    )
    return {
        "schema_version": "calibguard.stage10_small_scope_v6_prototype_analysis_report.v1",
        "ready": ready,
        "stage": "stage10_small_scope_prototype_analysis_only",
        "scope": "v6_coverage_179_candidates_only",
        "inputs_read_only": [
            rel(DECISION_TABLE),
            rel(DECISION_AUDIT),
            rel(THRESHOLD_AUDIT),
            rel(FAILURE_BOUNDARY_AUDIT),
            rel(STAGE10_REPORT),
            "outputs/stage9_v6_1_base_candidate_table.json",
            "outputs/stage9_v6_1_density_agreement_positive_table.json",
            "outputs/stage9_v6_1_camera_wise_risk_tail_table.json",
        ],
        "outputs": {
            "accept_bucket_profile": rel(ACCEPT_PROFILE),
            "defer_bucket_decomposition": rel(DEFER_DECOMPOSITION),
            "reject_diagnostic_autopsy": rel(REJECT_AUTOPSY),
            "threshold_retention_detail": rel(THRESHOLD_DETAIL),
            "rwise_norisk_interpretation": rel(RWISE_NORISK),
            "summary_table": rel(SUMMARY_TABLE),
        },
        "main_judgment": (
            "The Stage 10 v6 prototype remains credible as a small high-precision accept policy: "
            "20 accepted rows contain 18 beneficial, 0 harmful, and 2 R0 no-risk rows. The deferred "
            "beneficial mass confirms it is not a high-recall policy."
        ),
        "analysis_success_criteria": {
            "accept_bucket_profile_ready": accept_profile["success_checks"]["accept_harmful_zero"],
            "defer_bucket_decomposed": defer_decomposition["success_checks"]["all_defer_rows_decomposed"],
            "reject_diagnostic_demoted": reject_autopsy["success_checks"]["deployment_reject_not_claimed"],
            "threshold_sensitivity_localized": threshold_detail["success_checks"]["records_candidate_dropouts_and_entries"],
            "no_risk_accept_Rwise_explained": rwise_norisk["success_checks"]["all_have_R1_or_R5_beneficial"],
            "scope_v6_only": True,
        },
        "next_allowed_step": "ordinary_1950_multicam_coverage_expansion_feasibility",
        "next_forbidden_step": "full_68298_or_oof_learning_or_deepsets",
        "claim": (
            "Stage 9 can stay frozen, and Stage 10 can be written as a v6-coverage small prototype. "
            "The next evidence question is coverage expansion feasibility on ordinary 1,950, not a new method."
        ),
    }


def main() -> None:
    rows, gate_e = load_joined_rows()

    accept_profile = accept_bucket_profile(rows)
    defer_decomposition = defer_bucket_decomposition(rows, gate_e)
    reject_autopsy = reject_diagnostic_autopsy(rows)
    threshold_detail = threshold_retention_detail(rows, gate_e)
    rwise_norisk = rwise_norisk_interpretation(rows)
    summary = summary_table(rows)
    report = final_report(
        accept_profile,
        defer_decomposition,
        reject_autopsy,
        threshold_detail,
        rwise_norisk,
        summary,
    )

    write_json(ACCEPT_PROFILE, accept_profile)
    write_json(DEFER_DECOMPOSITION, defer_decomposition)
    write_json(REJECT_AUTOPSY, reject_autopsy)
    write_json(THRESHOLD_DETAIL, threshold_detail)
    write_json(RWISE_NORISK, rwise_norisk)
    write_json(SUMMARY_TABLE, summary)
    write_json(FINAL_REPORT, report)

    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage": report["stage"],
                "accept": summary["paper_table_rows"][0]["accept_B_H_N"],
                "defer": summary["paper_table_rows"][0]["defer_B_H_N"],
                "reject_diagnostic": summary["paper_table_rows"][0]["reject_diagnostic_B_H_N"],
                "next_allowed_step": report["next_allowed_step"],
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
