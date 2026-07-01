#!/usr/bin/env python3
"""Inspect Stage 9 v3.1 strong raw-positive clusters before any Stage 10 retry.

This inspection reads existing Stage 9 v3.1 raw evidence and Stage 5 labels.
It does not regenerate evidence and it does not use labels before scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402
import audit_stage9_v3_raw_geometric_evidence as raw_audit  # noqa: E402


DEFAULT_RAW_EVIDENCE = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
DEFAULT_RAW_AUDIT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_audit.json"
DEFAULT_SOURCE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v3_raw_geometric_positive_cluster_inspection.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
ADVANTAGE_GAP = 0.03

FEATURE_SPECS = [
    ("raw_positive_score", "raw_scores.raw_positive_score", "higher", "positive"),
    ("raw_r0_safe_margin", "raw_scores.raw_r0_safe_margin", "higher", "positive"),
    ("perturbation_stable_positive_score", "raw_scores.perturbation_stable_positive_score", "higher", "stability"),
    ("positive_stability_radius", "perturbation_stability.positive_stability_radius", "higher", "stability"),
    ("hazard_sensitivity", "perturbation_stability.hazard_sensitivity", "lower", "hazard"),
    ("evidence_margin_min", "perturbation_stability.evidence_margin_min", "higher", "stability"),
    ("target_support_delta_score", "cluster_evidence.target_support_delta_score", "higher", "cluster"),
    ("connected_support_ratio", "cluster_evidence.connected_support_ratio", "higher", "cluster"),
    ("orphan_point_ratio", "cluster_evidence.orphan_point_ratio", "lower", "cluster"),
    ("pixel_shift_pressure", "pixel_shift_evidence.pixel_shift_pressure", "lower", "pixel_shift"),
    ("free_space_pressure", "free_space_evidence.free_space_pressure", "lower", "free_space"),
    ("depth_boundary_alignment_score", "depth_evidence.depth_boundary_alignment_score", "higher", "depth"),
    ("target_loss_score", "target_support_evidence.target_loss_score", "lower", "target_support"),
    ("raw_temporal_positive_score", "temporal_raw_evidence.raw_temporal_positive_score", "higher", "temporal"),
    ("raw_temporal_hazard_score", "temporal_raw_evidence.raw_temporal_hazard_score", "lower", "temporal"),
    ("obs_score", "observability.obs_score", "higher", "observability"),
]

CORE_POSITIVE_FEATURES = {
    "raw_positive_score",
    "raw_r0_safe_margin",
    "perturbation_stable_positive_score",
    "positive_stability_radius",
    "evidence_margin_min",
    "connected_support_ratio",
    "raw_temporal_positive_score",
}

TARGET_GROUPS = {"target_object"}
STRUCTURE_GROUPS = {"target_adjacent_geometry"}
LOW_VALUE_GROUPS = {"background_low_value"}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-evidence", type=Path, default=DEFAULT_RAW_EVIDENCE)
    parser.add_argument("--raw-audit", type=Path, default=DEFAULT_RAW_AUDIT)
    parser.add_argument("--source-evidence", type=Path, default=DEFAULT_SOURCE_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or math.isnan(value):
        return None
    return round(float(value), digits)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(ordered[int(pos)])
    return float(ordered[lower] * (upper - pos) + ordered[upper] * (pos - lower))


def value_stats(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": round_float(min(values)) if values else None,
        "p25": round_float(quantile(values, 0.25)),
        "median": round_float(median(values)),
        "mean": round_float(mean(values)),
        "p75": round_float(quantile(values, 0.75)),
        "max": round_float(max(values)) if values else None,
    }


def load_source_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            rows[candidate_id] = row
    return rows


def semantic_group(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    return str(semantic.get("dominant_group") or "uncertain")


def token_family(token: dict[str, Any]) -> str:
    group = semantic_group(token)
    if group in TARGET_GROUPS:
        return "target"
    if group in STRUCTURE_GROUPS:
        return "structure"
    if group in LOW_VALUE_GROUPS:
        return "free_space"
    return "weak"


def semantic_class(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    return str(token.get("component_class") or semantic.get("dominant_class") or "unknown")


def candidate_semantic_signature(row: dict[str, Any], source_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    source = source_rows.get(str(row.get("candidate_id") or "")) or {}
    tokens = [token for token in source.get("top_local_tokens") or [] if isinstance(token, dict)]
    families = Counter(token_family(token) for token in tokens)
    classes_by_family: dict[str, Counter[str]] = defaultdict(Counter)
    groups = Counter()
    for token in tokens:
        family = token_family(token)
        classes_by_family[family][semantic_class(token)] += 1
        groups[semantic_group(token)] += 1
    target_classes = classes_by_family.get("target", Counter())
    all_classes = Counter()
    for counter in classes_by_family.values():
        all_classes.update(counter)
    return {
        "token_count": len(tokens),
        "family_counts": {key: int(families.get(key, 0)) for key in ["target", "structure", "free_space", "weak"]},
        "dominant_target_class": target_classes.most_common(1)[0][0] if target_classes else None,
        "dominant_target_class_count": target_classes.most_common(1)[0][1] if target_classes else 0,
        "dominant_class": all_classes.most_common(1)[0][0] if all_classes else None,
        "dominant_group": groups.most_common(1)[0][0] if groups else None,
    }


def semantic_cluster_summary(rows: list[dict[str, Any]], source_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    family_counts = Counter()
    target_classes = Counter()
    dominant_classes = Counter()
    dominant_groups = Counter()
    missing_source_rows = 0
    signatures: list[dict[str, Any]] = []
    for row in rows:
        signature = candidate_semantic_signature(row, source_rows)
        signatures.append(signature)
        if signature["token_count"] == 0:
            missing_source_rows += 1
        family_counts.update(signature["family_counts"])
        if signature["dominant_target_class"]:
            target_classes[str(signature["dominant_target_class"])] += 1
        if signature["dominant_class"]:
            dominant_classes[str(signature["dominant_class"])] += 1
        if signature["dominant_group"]:
            dominant_groups[str(signature["dominant_group"])] += 1
    target_top = target_classes.most_common(1)
    dominant_top = dominant_classes.most_common(1)
    group_top = dominant_groups.most_common(1)
    total = max(1, len(rows))
    return {
        "rows": len(rows),
        "missing_source_rows": missing_source_rows,
        "aggregate_token_family_counts": dict(family_counts),
        "dominant_target_class_counts": dict(target_classes),
        "dominant_candidate_class_counts": dict(dominant_classes),
        "dominant_candidate_group_counts": dict(dominant_groups),
        "top_target_class_share": round_float(target_top[0][1] / total) if target_top else 0.0,
        "top_candidate_class_share": round_float(dominant_top[0][1] / total) if dominant_top else 0.0,
        "top_candidate_group_share": round_float(group_top[0][1] / total) if group_top else 0.0,
    }


def rows_by_r0_label(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label in grouped:
            grouped[label].append(row)
    return grouped


def feature_contrast_table(gate_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    grouped = rows_by_r0_label(gate_rows)
    table: list[dict[str, Any]] = []
    beneficial_advantage_features: list[str] = []
    harmful_matches_or_exceeds_core_features: list[str] = []
    for name, path, direction, family in FEATURE_SPECS:
        stats_by_label = {
            label: value_stats([raw_audit.value_at(row, path) for row in grouped[label]])
            for label in LABELS
        }
        beneficial_mean = stats_by_label["beneficial"]["mean"]
        harmful_mean = stats_by_label["harmful"]["mean"]
        no_risk_mean = stats_by_label["no_risk_change"]["mean"]
        has_advantage = False
        if beneficial_mean is not None and harmful_mean is not None and no_risk_mean is not None:
            if direction == "higher":
                has_advantage = (
                    beneficial_mean >= harmful_mean + ADVANTAGE_GAP
                    and beneficial_mean >= no_risk_mean + ADVANTAGE_GAP
                )
                if name in CORE_POSITIVE_FEATURES and harmful_mean >= beneficial_mean:
                    harmful_matches_or_exceeds_core_features.append(name)
            else:
                has_advantage = (
                    beneficial_mean <= harmful_mean - ADVANTAGE_GAP
                    and beneficial_mean <= no_risk_mean - ADVANTAGE_GAP
                )
                if name in CORE_POSITIVE_FEATURES and harmful_mean <= beneficial_mean:
                    harmful_matches_or_exceeds_core_features.append(name)
        if has_advantage:
            beneficial_advantage_features.append(name)
        table.append(
            {
                "feature": name,
                "path": path,
                "family": family,
                "beneficial_direction": direction,
                "stats_by_R0_label": stats_by_label,
                "beneficial_has_clear_advantage": has_advantage,
            }
        )
    return table, beneficial_advantage_features, harmful_matches_or_exceeds_core_features


def risk_label_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_risk: dict[str, dict[str, int]] = {}
    for risk_id in RISK_IDS:
        counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
        by_risk[risk_id] = {label: int(counts.get(label, 0)) for label in LABELS}
    exact_patterns = Counter()
    for row in rows:
        labels = row.get("risk_labels_by_id") or {}
        pattern = ",".join(f"{risk_id}:{labels.get(risk_id, '')}" for risk_id in RISK_IDS)
        exact_patterns[pattern] += 1
    return {
        "rows": len(rows),
        "label_counts_by_risk": by_risk,
        "top_exact_R0_R5_patterns": [
            {"pattern": pattern, "count": int(count)}
            for pattern, count in exact_patterns.most_common(8)
        ],
    }


def classify_harmful_reason(row: dict[str, Any]) -> list[str]:
    labels = row.get("risk_labels_by_id") or {}
    reasons: list[str] = []
    if raw_audit.value_at(row, "raw_scores.raw_positive_score") >= 0.60 and raw_audit.value_at(
        row, "raw_scores.raw_r0_safe_margin"
    ) >= 0.45:
        reasons.append("raw_positive_margin_also_high")
    if raw_audit.value_at(row, "target_support_evidence.target_loss_score") > 0.0:
        reasons.append("target_support_loss_not_excluded")
    if raw_audit.value_at(row, "pixel_shift_evidence.pixel_shift_pressure") >= 0.18:
        reasons.append("pixel_shift_pressure_misread_as_alignment")
    if raw_audit.value_at(row, "perturbation_stability.hazard_sensitivity") >= 0.20:
        reasons.append("stress_hazard_sensitivity_remains_visible")
    if raw_audit.value_at(row, "perturbation_stability.evidence_margin_min") < 0.08:
        reasons.append("minimum_stress_margin_thin")
    if raw_audit.value_at(row, "cluster_evidence.target_support_delta_score") >= 0.12:
        reasons.append("target_support_gain_hides_R0_harm")
    if any(labels.get(risk_id) == "beneficial" for risk_id in ["R1", "R5"]):
        reasons.append("confidence_quality_risk_disagrees_with_R0")
    if not reasons:
        reasons.append("raw_gate_thresholds_do_not_explain_this_harmful_row")
    return reasons


def harmful_contamination_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reason_counts = Counter()
    examples: list[dict[str, Any]] = []
    for row in rows:
        reasons = classify_harmful_reason(row)
        reason_counts.update(reasons)
        examples.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_R5_labels": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
                "raw_positive_score": round_float(raw_audit.value_at(row, "raw_scores.raw_positive_score")),
                "raw_r0_safe_margin": round_float(raw_audit.value_at(row, "raw_scores.raw_r0_safe_margin")),
                "raw_hazard_score": round_float(raw_audit.value_at(row, "raw_scores.raw_hazard_score")),
                "target_support_delta_score": round_float(
                    raw_audit.value_at(row, "cluster_evidence.target_support_delta_score")
                ),
                "target_loss_score": round_float(raw_audit.value_at(row, "target_support_evidence.target_loss_score")),
                "pixel_shift_pressure": round_float(raw_audit.value_at(row, "pixel_shift_evidence.pixel_shift_pressure")),
                "hazard_sensitivity": round_float(raw_audit.value_at(row, "perturbation_stability.hazard_sensitivity")),
                "evidence_margin_min": round_float(raw_audit.value_at(row, "perturbation_stability.evidence_margin_min")),
                "reason_tags": reasons,
            }
        )
    examples.sort(key=lambda item: (item["raw_positive_score"] or 0.0), reverse=True)
    return {
        "rows": len(rows),
        "reason_counts": dict(reason_counts),
        "R_wise_profile": risk_label_profile(rows),
        "examples": examples,
    }


def no_risk_split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    any_r1_r5_beneficial = [
        row for row in rows if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in ["R1", "R5"])
    ]
    any_r1_r5_harmful = [
        row for row in rows if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in ["R1", "R5"])
    ]
    any_secondary_harmful = [
        row
        for row in rows
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in ["R1", "R2", "R3", "R4", "R5"])
    ]
    total = max(1, len(rows))
    if any_r1_r5_beneficial and any_secondary_harmful:
        interpretation = "R0 no-risk rows split mainly along confidence-quality risks; raw-positive gate is not an R0-beneficial selector."
    elif any_r1_r5_beneficial:
        interpretation = "Some R0 no-risk rows look positive only under confidence-quality risks, not under the primary R0 objective."
    elif any_secondary_harmful:
        interpretation = "Some R0 no-risk rows hide secondary harmful pressure."
    else:
        interpretation = "R0 no-risk rows are mostly insensitive under the available secondary risks."
    return {
        "rows": len(rows),
        "R_wise_profile": risk_label_profile(rows),
        "any_R1_R5_beneficial_rows": len(any_r1_r5_beneficial),
        "any_R1_R5_beneficial_fraction": round_float(len(any_r1_r5_beneficial) / total),
        "any_R1_R5_harmful_rows": len(any_r1_r5_harmful),
        "any_R1_R5_harmful_fraction": round_float(len(any_r1_r5_harmful) / total),
        "any_secondary_harmful_rows": len(any_secondary_harmful),
        "any_secondary_harmful_fraction": round_float(len(any_secondary_harmful) / total),
        "interpretation": interpretation,
    }


def beneficial_cluster_summary(
    rows: list[dict[str, Any]],
    source_rows: dict[str, dict[str, Any]],
    beneficial_advantage_features: list[str],
    harmful_matches_or_exceeds_core_features: list[str],
) -> dict[str, Any]:
    semantic_summary = semantic_cluster_summary(rows, source_rows)
    count_ok = len(rows) >= 5
    semantic_homogeneous = float(semantic_summary.get("top_target_class_share") or 0.0) >= 0.50
    feature_separable = len(beneficial_advantage_features) >= 2
    harmful_overlap = len(harmful_matches_or_exceeds_core_features) >= 3
    structured = count_ok and semantic_homogeneous and feature_separable and not harmful_overlap
    if structured:
        judgment = "beneficial rows show a candidate structure that could justify a targeted v3.2 gate."
    elif count_ok and semantic_homogeneous and not feature_separable:
        judgment = "beneficial rows are semantically concentrated but not separable from harmful/no-risk raw geometry."
    elif count_ok:
        judgment = "beneficial rows exist, but they do not form a reliable shared raw-geometric cluster."
    else:
        judgment = "too few beneficial rows entered the strong raw gate to define a usable cluster."
    return {
        "rows": len(rows),
        "count_threshold_met": count_ok,
        "semantic_cluster_summary": semantic_summary,
        "beneficial_advantage_features": beneficial_advantage_features,
        "harmful_matches_or_exceeds_core_positive_features": harmful_matches_or_exceeds_core_features,
        "semantic_homogeneous": semantic_homogeneous,
        "feature_separable_from_harmful_and_no_risk": feature_separable,
        "beneficial_cluster_structured": structured,
        "judgment": judgment,
        "examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_R5_labels": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
                "raw_positive_score": round_float(raw_audit.value_at(row, "raw_scores.raw_positive_score")),
                "raw_r0_safe_margin": round_float(raw_audit.value_at(row, "raw_scores.raw_r0_safe_margin")),
                "connected_support_ratio": round_float(raw_audit.value_at(row, "cluster_evidence.connected_support_ratio")),
                "semantic_signature": candidate_semantic_signature(row, source_rows),
            }
            for row in sorted(rows, key=lambda item: raw_audit.value_at(item, "raw_scores.raw_positive_score"), reverse=True)
        ],
    }


def status_note(
    beneficial_summary: dict[str, Any],
    harmful_summary: dict[str, Any],
    no_risk_summary: dict[str, Any],
) -> dict[str, Any]:
    harmful_rows = int(harmful_summary.get("rows", 0) or 0)
    no_risk_secondary_harmful_fraction = float(no_risk_summary.get("any_secondary_harmful_fraction") or 0.0)
    beneficial_structured = bool(beneficial_summary.get("beneficial_cluster_structured"))
    harmful_filterable = harmful_rows <= 1 and no_risk_secondary_harmful_fraction <= 0.20
    if beneficial_structured and harmful_filterable:
        state_marker = "design_stage9_v3_2_targeted_raw_gate"
        judgment = "targeted v3.2 is justified because beneficial structure exists and contamination is small."
    else:
        state_marker = "do_not_run_stage10_or_blind_true_extrinsic_resampling_without_new_structure"
        judgment = (
            "Stage 9 v3.1 remains a stronger exclusion result: raw geometric fields see motion, "
            "but the strong-positive cluster does not isolate R0 beneficial writeback."
        )
    return {
        "stage10_unblocked": False,
        "true_extrinsic_resampling_worth_doing_now": beneficial_structured and harmful_filterable,
        "state_marker": state_marker,
        "judgment": judgment,
        "rules": {
            "v3_2_targeted_gate_allowed_only_if": [
                "beneficial strong-raw rows form a separable shared structure",
                "harmful contamination is at most one row or has a clear filter",
                "R0 no-risk rows are not dominated by secondary harmful pressure",
            ],
            "blocked_if": [
                "harmful rows match or exceed beneficial rows on core raw-positive features",
                "no-risk rows split strongly under R1/R5 rather than R0",
                "inspection only shows semantic concentration without raw-feature separation",
            ],
        },
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    raw_report = read_json(args.raw_audit)
    if not raw_report.get("ready"):
        failures.append(f"raw Stage 9 v3.1 audit is not ready: {rel(args.raw_audit)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = raw_audit.load_rows(args.raw_evidence, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no raw evidence rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")

    source_rows = load_source_rows(args.source_evidence)
    if not source_rows:
        failures.append(f"source Stage 9 v2 evidence is missing or empty: {rel(args.source_evidence)}")

    gate_rows = [row for row in rows if raw_audit.strong_raw_gate(row)]
    grouped = rows_by_r0_label(gate_rows)
    contrast_table, beneficial_advantage_features, harmful_matches_core = feature_contrast_table(gate_rows)
    beneficial = beneficial_cluster_summary(
        grouped["beneficial"],
        source_rows,
        beneficial_advantage_features,
        harmful_matches_core,
    )
    harmful = harmful_contamination_summary(grouped["harmful"])
    no_risk = no_risk_split_summary(grouped["no_risk_change"])
    rec = status_note(beneficial, harmful, no_risk)
    ready = bool(rows) and bool(gate_rows) and not failures
    result = {
        "schema_version": "calibguard.stage9_v3_raw_geometric_positive_cluster_inspection.v1",
        "ready": ready,
        "status": "stage9_v3_1_raw_positive_cluster_inspected",
        "stage": "Stage 9 v3.1 Raw Geometric Positive Cluster Inspection",
        "claim_boundary": (
            "This is an after-the-fact inspection of the frozen Stage 9 v3.1 raw evidence. "
            "It reads Stage 5 R0-R5 labels only for evaluation, reads Stage 9 v2 tokens only for cluster description, "
            "does not regenerate evidence, does not tune Stage 10, and does not run true extrinsic resampling."
        ),
        "inputs": {
            "raw_evidence": rel(args.raw_evidence),
            "raw_audit": rel(args.raw_audit),
            "source_stage9_v2_evidence": rel(args.source_evidence),
            "labels": rel(args.labels),
        },
        "raw_audit_context": {
            "stage10_unblocked": (raw_report.get("target_readiness") or {}).get("stage10_unblocked"),
            "best_raw_or_stability_R0_beneficial_auc": (raw_report.get("target_readiness") or {}).get(
                "best_raw_or_stability_R0_beneficial_auc"
            ),
            "strong_raw_gate_label_counts": (raw_report.get("target_readiness") or {}).get(
                "strong_raw_gate_label_counts"
            ),
            "state_marker": raw_report.get("state_marker"),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "strong_raw_gate": {
            "rows": len(gate_rows),
            "R0_label_counts": raw_audit.label_counts(gate_rows),
            "R_wise_profile": risk_label_profile(gate_rows),
        },
        "beneficial_cluster_summary": beneficial,
        "harmful_contamination_summary": harmful,
        "no_risk_rwise_split_summary": no_risk,
        "feature_contrast_table": contrast_table,
        "status_note": rec,
        "stage10_unblocked": False,
        "state_marker": rec["state_marker"],
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "strong_raw_gate": result["strong_raw_gate"]["R0_label_counts"],
                "beneficial_cluster_structured": beneficial["beneficial_cluster_structured"],
                "beneficial_advantage_features": beneficial["beneficial_advantage_features"],
                "harmful_rows": harmful["rows"],
                "no_risk_any_R1_R5_beneficial_fraction": no_risk["any_R1_R5_beneficial_fraction"],
                "no_risk_any_secondary_harmful_fraction": no_risk["any_secondary_harmful_fraction"],
                "stage10_unblocked": False,
                "state_marker": result["state_marker"],
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
