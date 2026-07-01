#!/usr/bin/env python3
"""Audit Stage 10.1 ordinary-1950 multicam coverage expansion."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_small_scope_prototype_v6_coverage as stage10_small  # noqa: E402
import audit_stage9_v6_1_plus_cvpr_robustness as gate_f  # noqa: E402
import audit_stage9_v6_1_veto_preserving_multicam_gate as v6_1  # noqa: E402


DEFAULT_V6_ROWS = ROOT / "outputs" / "stage10_1_ordinary_1950_visibility_guided_probe.jsonl"
DEFAULT_CACHE_REPORT = ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_semantic_cache_report.json"
DEFAULT_QUALITY_AUDIT = ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_semantic_cache_quality_audit.json"
DEFAULT_VISIBILITY_AUDIT = ROOT / "outputs" / "stage10_1_ordinary_1950_visibility_guided_probe_audit.json"
DEFAULT_V53_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_GATE_SUMMARY = ROOT / "outputs" / "stage9_v6_1_gate_threshold_scan_summary.json"
DEFAULT_V54_REFERENCE = ROOT / "outputs" / "stage9_v5_4_veto_preserving_gate_audit.json"

DECISION_TABLE = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_table.json"
DECISION_AUDIT = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_audit.json"
COVERAGE_DECOMPOSITION = ROOT / "outputs" / "stage10_1_ordinary_1950_coverage_decomposition.json"
THRESHOLD_SENSITIVITY = ROOT / "outputs" / "stage10_1_ordinary_1950_threshold_sensitivity.json"
ABLATION_CONTROLS = ROOT / "outputs" / "stage10_1_ordinary_1950_ablation_controls.json"
BOOTSTRAP_UNCERTAINTY = ROOT / "outputs" / "stage10_1_ordinary_1950_bootstrap_uncertainty.json"
FINAL_REPORT = ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_expansion_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
DECISIONS = ("accept", "defer", "reject_diagnostic")
RISK_IDS = ("R0", "R1", "R2", "R3", "R4", "R5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-rows", type=Path, default=DEFAULT_V6_ROWS)
    parser.add_argument("--cache-report", type=Path, default=DEFAULT_CACHE_REPORT)
    parser.add_argument("--quality-audit", type=Path, default=DEFAULT_QUALITY_AUDIT)
    parser.add_argument("--visibility-audit", type=Path, default=DEFAULT_VISIBILITY_AUDIT)
    parser.add_argument("--v5-3-token-set", type=Path, default=DEFAULT_V53_DATASET)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--gate-summary", type=Path, default=DEFAULT_GATE_SUMMARY)
    parser.add_argument("--v5-4-reference", type=Path, default=DEFAULT_V54_REFERENCE)
    parser.add_argument("--control-iters", type=int, default=500)
    parser.add_argument("--bootstrap-iters", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260618)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def interval(values: list[float]) -> dict[str, Any]:
    return {
        "p02_5": percentile(values, 0.025),
        "median": percentile(values, 0.50),
        "p97_5": percentile(values, 0.975),
    }


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(str(row.get("R0_label_for_audit") or row.get("R0_label") or "missing") for row in rows)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def decision_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {decision: [row for row in rows if row.get("decision") == decision] for decision in DECISIONS}


def load_rwise_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        risk_labels: dict[str, str] = {}
        risk_deltas: dict[str, float] = {}
        for key, payload in (row.get("risk_optimal_labels") or {}).items():
            risk_id = str(key).split("_", 1)[0]
            if risk_id in RISK_IDS and isinstance(payload, dict):
                risk_labels[risk_id] = str(payload.get("label") or "")
                risk_deltas[risk_id] = num(payload.get("risk_delta"))
        labels[candidate_id] = {
            "primary": row.get("stage5_primary_effect_label"),
            "labels": risk_labels,
            "deltas": {key: round_float(value) for key, value in risk_deltas.items()},
        }
    return labels


def compact_source_row(row: dict[str, Any], rwise: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidate_id = str(row.get("candidate_id") or "")
    positive = row.get("stage9_v6_1_positive") or {}
    risk_tail = row.get("stage9_v6_1_candidate_risk_tail") or {}
    front_tail = (row.get("stage9_v6_1_camera_risk_tails") or [{}])[0]
    labels = (rwise.get(candidate_id) or {}).get("labels", {})
    evidence = row.get("v6_visibility_guided_scores") or {}
    return {
        "candidate_id": candidate_id,
        "sample_token": row.get("sample_token"),
        "cohort": row.get("cohort"),
        "R0_label": v6_1.label(row),
        "R0_label_for_audit": v6_1.label(row),
        "R1_R5_labels_for_audit": {key: labels.get(key) for key in ("R1", "R2", "R3", "R4", "R5")},
        "risk_deltas_for_audit": (rwise.get(candidate_id) or {}).get("deltas", {}),
        "v6_fixed_gate_pass": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
        "v6_safe_score": round_float(v6_1.v6_score(row)),
        "multicam_positive_v6_1": round_float(positive.get("multicam_positive_v6_1")),
        "safe_transition_support": round_float(positive.get("safe_transition_support")),
        "target_structure_support": round_float(positive.get("target_structure_support")),
        "num_positive_cameras": int(num(positive.get("num_positive_cameras"))),
        "best_camera_positive_share": round_float(positive.get("best_camera_positive_share")),
        "positive_camera_entropy": round_float(positive.get("positive_camera_entropy")),
        "front_gate_risk": round_float(v6_1.front_risk(row)),
        "max_gate_risk": round_float(v6_1.max_camera_risk(row)),
        "max_nonfront_risk": round_float(num(risk_tail.get("max_nonfront_risk_tail"))),
        "front_top1_risk": round_float(front_tail.get("top1_risk")),
        "front_top10_risk_mass": round_float(front_tail.get("top10_risk_mass")),
        "front_risk_token_fraction": round_float(front_tail.get("risk_token_fraction")),
        "front_risk_sweep_repeat_fraction": round_float(front_tail.get("risk_sweep_repeat_fraction")),
        "front_free_space_crossing_tail": round_float(front_tail.get("free_space_crossing_tail")),
        "front_boundary_damage_tail": round_float(front_tail.get("boundary_damage_tail")),
        "front_semantic_damage_tail": round_float(front_tail.get("semantic_damage_tail")),
        "low_confidence_semantic_ratio": round_float(v6_1.low_confidence(row)),
        "camera_count": int(num(row.get("camera_count"))),
        "best_projected_points": round_float(v6_1.agreement_feature(row, "best_projected_points")),
        "median_projected_points": round_float(v6_1.agreement_feature(row, "median_projected_points")),
        "total_projected_points": round_float(v6_1.agreement_feature(row, "total_projected_points")),
        "support_camera_count_ge_0_10": int(num(evidence.get("support_camera_count_ge_0_10"))),
        "support_camera_count_ge_0_20": int(num(evidence.get("support_camera_count_ge_0_20"))),
        "max_candidate_support_fraction": round_float(evidence.get("max_candidate_support_fraction")),
        "max_candidate_target_fraction": round_float(evidence.get("max_candidate_target_fraction")),
        "max_support_gain": round_float(evidence.get("max_support_gain")),
        "max_target_gain": round_float(evidence.get("max_target_gain")),
        "max_free_space_gain": round_float(evidence.get("max_free_space_gain")),
        "camera_risk_tails": row.get("stage9_v6_1_camera_risk_tails") or [],
        "nonfront_tails": [
            item
            for item in row.get("stage9_v6_1_camera_risk_tails") or []
            if item.get("camera_name") != "CAM_FRONT"
        ],
        "labels_used_only_for_audit": True,
    }


def build_policy_rows(raw_rows: list[dict[str, Any]], v53_rows: dict[str, dict[str, Any]], rwise: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = v6_1.v6_positive.attach_features(raw_rows, v6_1.PositiveArgs())
    rows = v6_1.v6_risk.attach_risk(rows, v53_rows, v6_1.RiskArgs())
    rows = v6_1.attach_v6_1_features(rows, v53_rows)
    return [compact_source_row(row, rwise) for row in rows]


def is_semantic_weak(row: dict[str, Any]) -> bool:
    return (
        int(row.get("camera_count") or 0) < 5
        or num(row.get("best_projected_points")) < 900.0
        or num(row.get("low_confidence_semantic_ratio")) > 0.12
        or int(row.get("support_camera_count_ge_0_10") or 0) < 2
    )


def has_strong_positive(row: dict[str, Any]) -> bool:
    return (
        bool(row.get("v6_fixed_gate_pass"))
        or num(row.get("multicam_positive_v6_1")) >= 0.20
        or int(row.get("num_positive_cameras") or 0) >= 2
    )


def is_risk_conflict(row: dict[str, Any]) -> bool:
    return has_strong_positive(row) and (
        gate_f.remaining_harmful_warning(row)
        or gate_f.contradictory_positive_risk_warning(row)
        or max(num(row.get("front_gate_risk")), num(row.get("max_gate_risk"))) >= 0.90
    )


def is_positive_r0_no_risk(row: dict[str, Any]) -> bool:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return (
        row.get("R0_label_for_audit") == "no_risk_change"
        and has_strong_positive(row)
        and (labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial")
    )


def is_true_harmful_like(row: dict[str, Any]) -> bool:
    return row.get("R0_label_for_audit") == "harmful" and (
        max(num(row.get("front_gate_risk")), num(row.get("max_gate_risk"))) >= 0.90
        or num(row.get("max_nonfront_risk")) >= 0.35
        or num(row.get("front_free_space_crossing_tail")) >= 1.0
        or num(row.get("front_boundary_damage_tail")) >= 0.50
    )


def coverage_category(row: dict[str, Any]) -> str:
    if is_semantic_weak(row):
        return "semantic_unavailable_or_weak"
    if is_true_harmful_like(row):
        return "true_harmful_like"
    if is_risk_conflict(row):
        return "risk_conflict"
    if is_positive_r0_no_risk(row):
        return "positive_but_R0_no_risk"
    return "v6_like_covered"


def make_decision_row(row: dict[str, Any], gate_e: dict[str, float]) -> dict[str, Any]:
    decision, reason, gate_e_pass, gate_f_pass = stage10_small.decide(row, gate_e)
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "cohort": row.get("cohort"),
        "R0_label_for_audit": row.get("R0_label_for_audit"),
        "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
        "gate_e_pass": gate_e_pass,
        "gate_f_pass": gate_f_pass,
        "decision": decision,
        "decision_reason": reason,
        "coverage_category": coverage_category(row),
        "primary_evidence": {
            "v6_fixed_gate_pass": bool(row.get("v6_fixed_gate_pass")),
            "v6_safe_score": row.get("v6_safe_score"),
            "multicam_positive_v6_1": row.get("multicam_positive_v6_1"),
            "safe_transition_support": row.get("safe_transition_support"),
            "num_positive_cameras": row.get("num_positive_cameras"),
            "front_risk_tail": row.get("front_gate_risk"),
            "max_camera_risk_tail": row.get("max_gate_risk"),
            "low_confidence_semantic_ratio": row.get("low_confidence_semantic_ratio"),
            "best_projected_points": row.get("best_projected_points"),
            "support_camera_count_ge_0_10": row.get("support_camera_count_ge_0_10"),
            "target_structure_support": row.get("target_structure_support"),
        },
        "risk_tail_status": stage10_small.risk_tail_status(row, gate_e),
        "positive_status": stage10_small.positive_status(row, gate_e_pass, gate_f_pass),
        "low_confidence_status": stage10_small.low_confidence_status(row, gate_e),
        "threshold_sensitivity_status": stage10_small.threshold_sensitivity_status(row, gate_e),
        "labels_used_only_for_audit": True,
    }


def build_decision_table(rows: list[dict[str, Any]], gate_e: dict[str, float], args: argparse.Namespace) -> dict[str, Any]:
    decision_rows = [make_decision_row(row, gate_e) for row in rows]
    decision_rows.sort(
        key=lambda item: (
            {"accept": 0, "defer": 1, "reject_diagnostic": 2}.get(str(item["decision"]), 9),
            str(item.get("sample_token") or ""),
            str(item.get("candidate_id") or ""),
        )
    )
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_decision_table.v1",
        "ready": True,
        "stage": "stage10_1_ordinary_1950_multicam_coverage_expansion_feasibility",
        "scope": "ordinary_1950_candidates",
        "candidate_rows": len(decision_rows),
        "decision_policy": {
            "accept": "unchanged v6.1+ Gate F strict-safe pass",
            "defer": "default writeback-safe action for weak, conflicting, low-confidence, or inconclusive rows",
            "reject_diagnostic": "risk-tail diagnostic only; not a deployment reject claim",
            "labels_used_for_decision": False,
            "labels_used_only_for_audit": True,
        },
        "gate_e_thresholds_reused_from_v6_1": gate_e,
        "inputs": {
            "v6_rows": rel(args.v6_rows),
            "cache_report": rel(args.cache_report),
            "quality_audit": rel(args.quality_audit),
            "visibility_audit": rel(args.visibility_audit),
            "gate_summary": rel(args.gate_summary),
        },
        "rows": decision_rows,
    }


def build_decision_audit(table: dict[str, Any]) -> dict[str, Any]:
    rows = list(table.get("rows") or [])
    grouped = decision_groups(rows)
    bucket_counts = {
        decision: {"rows": len(items), "label_counts": label_counts(items)}
        for decision, items in grouped.items()
    }
    accept_counts = bucket_counts["accept"]["label_counts"]
    defer_counts = bucket_counts["defer"]["label_counts"]
    reject_counts = bucket_counts["reject_diagnostic"]["label_counts"]
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_decision_audit.v1",
        "ready": True,
        "scope": table.get("scope"),
        "candidate_rows": len(rows),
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
        "accept_matches_gate_f": all(bool(row.get("gate_f_pass")) for row in grouped["accept"]),
        "labels_used_for_decision": False,
        "minimum_paper_standard": {
            "accept_harmful_zero": accept_counts["harmful"] == 0,
            "beneficial_accept_exceeds_v6_fixed_179_beneficial_21": accept_counts["beneficial"] > 21,
            "beneficial_accept_exceeds_v5_4_fixed_beneficial_6": accept_counts["beneficial"] > 6,
        },
    }


def build_coverage_decomposition(rows: list[dict[str, Any]], decision_rows: list[dict[str, Any]]) -> dict[str, Any]:
    decision_by_id = {str(row.get("candidate_id") or ""): row for row in decision_rows}
    categories = Counter(coverage_category(row) for row in rows)
    category_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        category_rows.setdefault(coverage_category(row), []).append(row)
    category_counts = {
        category: {
            "rows": len(items),
            "fraction": round_float(len(items) / max(1, len(rows))),
            "label_counts": label_counts(items),
            "decision_counts": dict(Counter(str((decision_by_id.get(str(item.get("candidate_id") or "")) or {}).get("decision") or "missing") for item in items)),
        }
        for category, items in sorted(category_rows.items())
    }
    semantic_weak = category_rows.get("semantic_unavailable_or_weak", [])
    defer_beneficial = [
        row
        for row in rows
        if row.get("R0_label_for_audit") == "beneficial"
        and (decision_by_id.get(str(row.get("candidate_id") or "")) or {}).get("decision") == "defer"
    ]
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_coverage_decomposition.v1",
        "ready": True,
        "scope": "ordinary_1950_candidates",
        "category_definitions": {
            "v6_like_covered": "semantic projection quality is adequate and no stronger conflict/no-risk/harmful-like diagnosis dominates",
            "semantic_unavailable_or_weak": "missing/weak camera coverage, projected points, support cameras, or low-confidence semantic quality",
            "risk_conflict": "multicam positive evidence exists, but CAM_FRONT or another camera has strong risk-tail evidence",
            "positive_but_R0_no_risk": "R0 no-risk with positive evidence and R1/R5 beneficial interpretation",
            "true_harmful_like": "R0 harmful with repeated or high camera-wise risk-tail evidence",
        },
        "category_counts": category_counts,
        "coverage_failure_ratio": round_float(len(semantic_weak) / max(1, len(rows))),
        "deferred_beneficial_loss": {
            "beneficial_defer_count": len(defer_beneficial),
            "by_coverage_category": dict(Counter(coverage_category(row) for row in defer_beneficial)),
        },
        "examples": {
            category: [
                {
                    "candidate_id": item.get("candidate_id"),
                    "R0_label": item.get("R0_label_for_audit"),
                    "decision": (decision_by_id.get(str(item.get("candidate_id") or "")) or {}).get("decision"),
                    "v6_fixed_gate_pass": item.get("v6_fixed_gate_pass"),
                    "num_positive_cameras": item.get("num_positive_cameras"),
                    "front_risk_tail": item.get("front_gate_risk"),
                    "max_camera_risk_tail": item.get("max_gate_risk"),
                    "low_confidence": item.get("low_confidence_semantic_ratio"),
                }
                for item in items[:8]
            ]
            for category, items in sorted(category_rows.items())
        },
    }


def selected_by_gate_f(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
    harmful_safe: float = 0.33,
    contradiction_safe: float = 0.70,
    contradiction_max: float = 0.98,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if gate_f.gate_f_accept(row, gate_e, harmful_safe, contradiction_safe, contradiction_max)
    ]


def threshold_case(name: str, value: float, selected: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(selected)
    return {
        "threshold": name,
        "value": round_float(value),
        "accept_size": len(selected),
        "accept_label_counts": counts,
        "accept_beneficial_count": counts["beneficial"],
        "accept_harmful_count": counts["harmful"],
        "accept_no_risk_count": counts["no_risk_change"],
    }


def range_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cases": len(cases),
        "accept_size_range": [min(item["accept_size"] for item in cases), max(item["accept_size"] for item in cases)],
        "beneficial_count_range": [min(item["accept_beneficial_count"] for item in cases), max(item["accept_beneficial_count"] for item in cases)],
        "harmful_count_range": [min(item["accept_harmful_count"] for item in cases), max(item["accept_harmful_count"] for item in cases)],
        "no_risk_count_range": [min(item["accept_no_risk_count"] for item in cases), max(item["accept_no_risk_count"] for item in cases)],
    }


def build_threshold_sensitivity(rows: list[dict[str, Any]], gate_e: dict[str, float]) -> dict[str, Any]:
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
            cases.append(threshold_case(key, value, selected_by_gate_f(rows, perturbed)))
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
            cases.append(threshold_case(key, value, selected_by_gate_f(rows, gate_e, **kwargs)))
        dimensions[key] = cases
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_threshold_sensitivity.v1",
        "ready": True,
        "local_perturbations": dimensions,
        "sensitivity_summary": {key: range_summary(cases) for key, cases in dimensions.items()},
        "thresholds_reused_from_v6_1_gate_f": gate_e,
        "decisions_not_retuned": True,
    }


def metric_summary(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    return {
        "name": name,
        "rows": len(rows),
        "label_counts": counts,
        "beneficial_count": counts["beneficial"],
        "harmful_count": counts["harmful"],
        "no_risk_count": counts["no_risk_change"],
    }


def risk_bundle(row: dict[str, Any]) -> dict[str, float]:
    return {
        "front_gate_risk": num(row.get("front_gate_risk")),
        "max_gate_risk": num(row.get("max_gate_risk")),
        "front_top1_risk": num(row.get("front_top1_risk")),
        "front_risk_sweep_repeat_fraction": num(row.get("front_risk_sweep_repeat_fraction")),
        "front_free_space_crossing_tail": num(row.get("front_free_space_crossing_tail")),
    }


def clone_with_risk(row: dict[str, Any], source: dict[str, float]) -> dict[str, Any]:
    cloned = dict(row)
    cloned.update(source)
    return cloned


def fake_front_bundle(row: dict[str, Any], rng: random.Random) -> dict[str, float]:
    candidates = row.get("nonfront_tails") or []
    chosen = rng.choice(candidates) if candidates else {}
    top1 = num(chosen.get("top1_risk"))
    return {
        "front_gate_risk": top1,
        "max_gate_risk": max(num(row.get("max_nonfront_risk")), top1),
        "front_top1_risk": top1,
        "front_risk_sweep_repeat_fraction": num(chosen.get("risk_sweep_repeat_fraction")),
        "front_free_space_crossing_tail": num(chosen.get("free_space_crossing_tail")),
    }


def randomized_interval(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "accept_size": interval([num(item.get("rows")) for item in metrics]),
        "beneficial_count": interval([num(item.get("beneficial_count")) for item in metrics]),
        "harmful_count": interval([num(item.get("harmful_count")) for item in metrics]),
        "no_risk_count": interval([num(item.get("no_risk_count")) for item in metrics]),
    }


def build_ablation_controls(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
    v54_reference: dict[str, Any],
    iterations: int,
    rng: random.Random,
) -> dict[str, Any]:
    actual = selected_by_gate_f(rows, gate_e)
    no_risk_tail = [row for row in rows if row.get("v6_fixed_gate_pass")]
    gate_e_only = [row for row in rows if gate_f.gate_e_accept(row, gate_e)]
    bundles = [risk_bundle(row) for row in rows]
    shuffle_metrics: list[dict[str, Any]] = []
    identity_metrics: list[dict[str, Any]] = []
    for _ in range(iterations):
        shuffled = bundles[:]
        rng.shuffle(shuffled)
        perturbed = [clone_with_risk(row, source) for row, source in zip(rows, shuffled)]
        shuffle_metrics.append(metric_summary("risk_tail_shuffle_gate_f", selected_by_gate_f(perturbed, gate_e)))
        identity_rows = [clone_with_risk(row, fake_front_bundle(row, rng)) for row in rows]
        identity_metrics.append(metric_summary("cam_front_identity_control_gate_f", selected_by_gate_f(identity_rows, gate_e)))
    v54_counts = (
        ((v54_reference.get("fixed_veto_preserving_gate") or {}).get("R0_effect_counts"))
        or ((v54_reference.get("baseline_comparison") or {}).get("v5_4_fixed_safe_positive_gate_R0_effect_counts"))
        or {}
    )
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_ablation_controls.v1",
        "ready": True,
        "iterations": iterations,
        "actual_gate_f": metric_summary("actual_v6_1_plus_gate_f", actual),
        "no_risk_tail_v6_positive_only": metric_summary("no_risk_tail_v6_fixed_positive_only", no_risk_tail),
        "gate_e_without_strict_gate_f_defer_rules": metric_summary("gate_e_without_gate_f_defer_rules", gate_e_only),
        "no_multicam_reference_v5_4_front_dense_only": {
            "source": rel(DEFAULT_V54_REFERENCE),
            "rows": int(sum(int(v54_counts.get(label, 0)) for label in LABELS)),
            "label_counts": {label: int(v54_counts.get(label, 0)) for label in LABELS},
            "note": "ordinary-1950 front/dense-token reference from the frozen v5.4 audit",
        },
        "risk_tail_shuffle_gate_f_summary": randomized_interval(shuffle_metrics),
        "cam_front_identity_control_gate_f_summary": randomized_interval(identity_metrics),
        "interpretation": {
            "risk_tail_needed": label_counts(no_risk_tail)["harmful"] > label_counts(actual)["harmful"],
            "strict_defer_rules_needed": label_counts(gate_e_only)["harmful"] > label_counts(actual)["harmful"],
            "multicam_positive_needed": int(v54_counts.get("beneficial", 0)) < label_counts(actual)["beneficial"],
            "cam_front_identity_matters": num(randomized_interval(identity_metrics)["harmful_count"]["median"]) > label_counts(actual)["harmful"],
            "risk_tail_assignment_matters": num(randomized_interval(shuffle_metrics)["harmful_count"]["median"]) > label_counts(actual)["harmful"],
        },
    }


def build_bootstrap(rows: list[dict[str, Any]], gate_e: dict[str, float], iterations: int, rng: random.Random) -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []
    for _ in range(iterations):
        sample = [rng.choice(rows) for _ in rows]
        metrics.append(metric_summary("gate_f_bootstrap", selected_by_gate_f(sample, gate_e)))
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_bootstrap_uncertainty.v1",
        "ready": True,
        "iterations": iterations,
        "sampled_population": len(rows),
        "bootstrap_gate_f_ci": randomized_interval(metrics),
        "claim_boundary": "Bootstrap is over the ordinary-1950 feasibility set, not full 68,298 deployment evidence.",
    }


def build_final_report(
    table: dict[str, Any],
    audit: dict[str, Any],
    coverage: dict[str, Any],
    threshold: dict[str, Any],
    ablation: dict[str, Any],
    bootstrap: dict[str, Any],
    cache_report: dict[str, Any],
    quality_audit: dict[str, Any],
    visibility_audit: dict[str, Any],
) -> dict[str, Any]:
    table_rows = list(table.get("rows") or [])
    accept = audit["bucket_counts"]["accept"]["label_counts"]
    no_risk_accept_rows = [
        row
        for row in table_rows
        if row.get("decision") == "accept" and row.get("R0_label_for_audit") == "no_risk_change"
    ]
    harmful_accept_rows = [
        row
        for row in table_rows
        if row.get("decision") == "accept" and row.get("R0_label_for_audit") == "harmful"
    ]
    beneficial_defer_rows = [
        row
        for row in table_rows
        if row.get("decision") == "defer" and row.get("R0_label_for_audit") == "beneficial"
    ]
    explained_no_risk = sum(
        1
        for row in no_risk_accept_rows
        if (row.get("R1_R5_labels_for_audit") or {}).get("R1") == "beneficial"
        or (row.get("R1_R5_labels_for_audit") or {}).get("R5") == "beneficial"
    )
    bootstrap_harmful = ((bootstrap.get("bootstrap_gate_f_ci") or {}).get("harmful_count") or {})
    minimum_standard = (
        accept["harmful"] == 0
        and accept["beneficial"] > 21
        and explained_no_risk == accept["no_risk_change"]
    )
    strong_standard = (
        minimum_standard
        and num(bootstrap_harmful.get("p97_5"), 999) <= 1
        and all(bool(value) for value in (ablation.get("interpretation") or {}).values())
    )
    if strong_standard:
        verdict = "strong_cvpr_feasibility"
        state_marker = "add_lightweight_calibration_and_formal_ablations_after_freezing_stage10_1"
    elif minimum_standard:
        verdict = "minimum_paper_feasibility"
        state_marker = "analyze_remaining_deferred_beneficial_and_add_stability_checks"
    else:
        verdict = "ordinary_expansion_not_yet_sufficient"
        state_marker = "diagnose_failure_types_before_any_threshold_or_learning_change"
    return {
        "schema_version": "calibguard.stage10_1_ordinary_1950_multicam_expansion_report.v1",
        "ready": True,
        "stage": "stage10_1_ordinary_1950_multicam_coverage_expansion_feasibility",
        "scope": "ordinary_1950_candidates",
        "candidate_rows": table.get("candidate_rows"),
        "gate_policy": "v6.1+ Gate F reused without threshold retuning",
        "inputs_ready": {
            "cache_report_ready": bool(cache_report.get("ready")),
            "quality_audit_ready": bool(quality_audit.get("ready")),
            "visibility_audit_ready": bool(visibility_audit.get("ready")),
        },
        "main_result": {
            "accept": audit["bucket_counts"]["accept"],
            "defer": audit["bucket_counts"]["defer"],
            "reject_diagnostic": audit["bucket_counts"]["reject_diagnostic"],
            "harmful_accept": accept["harmful"],
            "beneficial_accept": accept["beneficial"],
            "no_risk_accept": accept["no_risk_change"],
            "accepted_no_risk_explained_by_R1_or_R5_beneficial": explained_no_risk,
        },
        "coverage_summary": {
            "coverage_failure_ratio": coverage.get("coverage_failure_ratio"),
            "category_counts": coverage.get("category_counts"),
        },
        "failure_focus": {
            "harmful_accept_by_category": dict(Counter(str(row.get("coverage_category") or "missing") for row in harmful_accept_rows)),
            "no_risk_accept_by_category": dict(Counter(str(row.get("coverage_category") or "missing") for row in no_risk_accept_rows)),
            "beneficial_defer_by_category": dict(Counter(str(row.get("coverage_category") or "missing") for row in beneficial_defer_rows)),
            "harmful_accept_examples": [
                {
                    "candidate_id": row.get("candidate_id"),
                    "coverage_category": row.get("coverage_category"),
                    "risk_tail_status": row.get("risk_tail_status"),
                    "threshold_sensitive": (row.get("threshold_sensitivity_status") or {}).get("sensitive"),
                    "primary_evidence": row.get("primary_evidence"),
                }
                for row in harmful_accept_rows[:12]
            ],
            "interpretation": (
                "The ordinary expansion failure is not a cache-coverage failure. Most accepted rows are R0 no-risk, "
                "and harmful accepts mostly come from ordinary true-harmful-like rows whose risk tails remain below "
                "or just inside the v6.1+ small-scope thresholds."
            ),
        },
        "threshold_sensitivity_summary": threshold.get("sensitivity_summary"),
        "ablation_interpretation": ablation.get("interpretation"),
        "bootstrap_gate_f_ci": bootstrap.get("bootstrap_gate_f_ci"),
        "cvpr_feasibility_verdict": verdict,
        "paper_standard_checks": {
            "minimum_writeable_standard_met": minimum_standard,
            "strong_cvpr_standard_met": strong_standard,
            "harmful_accept_zero": accept["harmful"] == 0,
            "beneficial_accept_exceeds_v6_fixed_179_beneficial_21": accept["beneficial"] > 21,
            "no_risk_accept_all_R1_or_R5_explained": explained_no_risk == accept["no_risk_change"],
        },
        "boundaries": [
            "not full 68,298",
            "not OOF learning",
            "not DeepSets",
            "reject_diagnostic is not a deployment reject claim",
            "labels are audit-only",
        ],
        "outputs": {
            "decision_table": rel(DECISION_TABLE),
            "decision_audit": rel(DECISION_AUDIT),
            "coverage_decomposition": rel(COVERAGE_DECOMPOSITION),
            "threshold_sensitivity": rel(THRESHOLD_SENSITIVITY),
            "ablation_controls": rel(ABLATION_CONTROLS),
            "bootstrap_uncertainty": rel(BOOTSTRAP_UNCERTAINTY),
        },
        "state_marker": state_marker,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    raw_rows = read_jsonl(args.v6_rows)
    cache_report = read_json(args.cache_report)
    quality_audit = read_json(args.quality_audit)
    visibility_audit = read_json(args.visibility_audit)
    gate_summary = read_json(args.gate_summary)
    v54_reference = read_json(args.v5_4_reference)
    v53_rows = v6_1.load_v53(args.v5_3_token_set)
    rwise = load_rwise_labels(args.stage5_labels)
    if not raw_rows:
        failures.append(f"missing ordinary v6 rows: {rel(args.v6_rows)}")
    if not cache_report.get("ready"):
        failures.append(f"cache report is not ready: {rel(args.cache_report)}")
    if not quality_audit.get("ready"):
        failures.append(f"quality audit is not ready: {rel(args.quality_audit)}")
    if not visibility_audit.get("ready"):
        failures.append(f"visibility audit is not ready: {rel(args.visibility_audit)}")
    if not gate_summary.get("ready"):
        failures.append(f"v6.1 gate summary is not ready: {rel(args.gate_summary)}")
    if not v53_rows:
        failures.append(f"missing v5.3 token-set rows: {rel(args.v5_3_token_set)}")
    if not rwise:
        failures.append(f"missing Stage 5 labels: {rel(args.stage5_labels)}")
    if failures:
        write_json(FINAL_REPORT, {"ready": False, "stage": "stage10_1_ordinary_1950_multicam_coverage_expansion_feasibility", "failures": failures})
        raise SystemExit(1)

    gate_e = gate_f.gate_e_thresholds(gate_summary)
    policy_rows = build_policy_rows(raw_rows, v53_rows, rwise)
    table = build_decision_table(policy_rows, gate_e, args)
    audit = build_decision_audit(table)
    coverage = build_coverage_decomposition(policy_rows, list(table.get("rows") or []))
    threshold = build_threshold_sensitivity(policy_rows, gate_e)
    rng = random.Random(args.seed)
    ablation = build_ablation_controls(policy_rows, gate_e, v54_reference, args.control_iters, rng)
    bootstrap = build_bootstrap(policy_rows, gate_e, args.bootstrap_iters, rng)
    report = build_final_report(table, audit, coverage, threshold, ablation, bootstrap, cache_report, quality_audit, visibility_audit)

    write_json(DECISION_TABLE, table)
    write_json(DECISION_AUDIT, audit)
    write_json(COVERAGE_DECOMPOSITION, coverage)
    write_json(THRESHOLD_SENSITIVITY, threshold)
    write_json(ABLATION_CONTROLS, ablation)
    write_json(BOOTSTRAP_UNCERTAINTY, bootstrap)
    write_json(FINAL_REPORT, report)

    print(
        json.dumps(
            {
                "ready": report["ready"],
                "verdict": report["cvpr_feasibility_verdict"],
                "accept": audit["bucket_counts"]["accept"],
                "defer": audit["bucket_counts"]["defer"],
                "reject_diagnostic": audit["bucket_counts"]["reject_diagnostic"],
                "coverage_failure_ratio": coverage["coverage_failure_ratio"],
                "output": rel(FINAL_REPORT),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
