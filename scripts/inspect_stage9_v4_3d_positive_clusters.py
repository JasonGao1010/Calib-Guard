#!/usr/bin/env python3
"""Inspect Stage 9 v4 strong 3D positive clusters before any Stage 10 attempt."""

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
import audit_stage9_v4_multisweep_3d_occupancy_evidence as v4_audit  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
DEFAULT_AUDIT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_audit.json"
DEFAULT_SOURCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v4_3d_positive_cluster_inspection.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
ADVANTAGE_GAP = 0.025

FEATURE_SPECS = [
    ("raw_3d_safe_margin", "raw_3d_scores.raw_3d_safe_margin", "higher", "raw_3d"),
    ("raw_3d_positive_score", "raw_3d_scores.raw_3d_positive_score", "higher", "raw_3d"),
    ("occupancy_stable_positive_score", "raw_3d_scores.occupancy_stable_positive_score", "higher", "raw_3d"),
    ("occupancy_consistency_score", "multi_sweep_occupancy_consistency.occupancy_consistency_score", "higher", "occupancy"),
    ("candidate_temporal_stability_score", "multi_sweep_occupancy_consistency.candidate_temporal_stability_score", "higher", "occupancy"),
    ("candidate_pairwise_sweep_overlap", "multi_sweep_occupancy_consistency.candidate_pairwise_sweep_overlap", "higher", "occupancy"),
    ("cluster_compactness_score", "cluster_compactness_3d.cluster_compactness_score", "higher", "cluster"),
    ("cluster_density_gain_score", "cluster_compactness_3d.cluster_density_gain_score", "higher", "cluster"),
    ("candidate_largest_component_fraction", "cluster_compactness_3d.candidate.largest_component_fraction", "higher", "cluster"),
    ("candidate_fragmentation_score", "cluster_compactness_3d.candidate.fragmentation_score", "lower", "cluster"),
    ("ghost_smear_score", "ghost_smear_proxy_3d.ghost_smear_score", "lower", "ghost"),
    ("candidate_only_sparse_tail_fraction", "ghost_smear_proxy_3d.candidate_only_sparse_tail_fraction", "lower", "ghost"),
    ("cross_sweep_disagreement", "ghost_smear_proxy_3d.cross_sweep_disagreement", "lower", "ghost"),
    ("free_space_violation_score", "free_space_violation_3d.free_space_violation_score", "lower", "free_space"),
    ("persistent_free_space_violation_fraction", "free_space_violation_3d.persistent_free_space_violation_fraction", "lower", "free_space"),
    ("raw_3d_hazard_score", "raw_3d_scores.raw_3d_hazard_score", "lower", "raw_3d"),
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--source-evidence", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or math.isnan(value):
        return None
    return round(float(value), digits)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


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
        "median": round_float(quantile(values, 0.50)),
        "mean": round_float(mean(values)),
        "p75": round_float(quantile(values, 0.75)),
        "max": round_float(max(values)) if values else None,
    }


def load_source_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        str(row.get("candidate_id") or ""): row
        for _, row in iter_jsonl(path)
        if row.get("candidate_id")
    }


def semantic_group(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    return str(semantic.get("dominant_group") or "uncertain")


def semantic_class(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    return str(token.get("component_class") or semantic.get("dominant_class") or "unknown")


def semantic_signature(row: dict[str, Any], source_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    source = source_rows.get(str(row.get("candidate_id") or "")) or {}
    tokens = [token for token in source.get("top_local_tokens") or [] if isinstance(token, dict)]
    groups = Counter(semantic_group(token) for token in tokens)
    classes = Counter(semantic_class(token) for token in tokens)
    target_classes = Counter(
        semantic_class(token)
        for token in tokens
        if semantic_group(token) == "target_object"
    )
    return {
        "token_count": len(tokens),
        "dominant_group": groups.most_common(1)[0][0] if groups else None,
        "dominant_class": classes.most_common(1)[0][0] if classes else None,
        "dominant_target_class": target_classes.most_common(1)[0][0] if target_classes else None,
        "group_counts": dict(groups),
        "target_class_counts": dict(target_classes),
    }


def semantic_cluster_summary(rows: list[dict[str, Any]], source_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    groups = Counter()
    classes = Counter()
    target_classes = Counter()
    missing_source = 0
    for row in rows:
        signature = semantic_signature(row, source_rows)
        if not signature["token_count"]:
            missing_source += 1
        if signature["dominant_group"]:
            groups[str(signature["dominant_group"])] += 1
        if signature["dominant_class"]:
            classes[str(signature["dominant_class"])] += 1
        if signature["dominant_target_class"]:
            target_classes[str(signature["dominant_target_class"])] += 1
    total = max(1, len(rows))
    top_group = groups.most_common(1)
    top_class = classes.most_common(1)
    top_target = target_classes.most_common(1)
    return {
        "rows": len(rows),
        "missing_source_rows": missing_source,
        "dominant_group_counts": dict(groups),
        "dominant_class_counts": dict(classes),
        "dominant_target_class_counts": dict(target_classes),
        "top_group_share": round_float(top_group[0][1] / total) if top_group else 0.0,
        "top_class_share": round_float(top_class[0][1] / total) if top_class else 0.0,
        "top_target_class_share": round_float(top_target[0][1] / total) if top_target else 0.0,
    }


def rows_by_r0(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label in grouped:
            grouped[label].append(row)
    return grouped


def feature_contrast_table(gate_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    grouped = rows_by_r0(gate_rows)
    table: list[dict[str, Any]] = []
    beneficial_advantage_features: list[str] = []
    harmful_overlap_features: list[str] = []
    for name, path, direction, family in FEATURE_SPECS:
        stats_by_label = {
            label: value_stats([v4_audit.value_at(row, path) for row in grouped[label]])
            for label in LABELS
        }
        b = stats_by_label["beneficial"]["mean"]
        h = stats_by_label["harmful"]["mean"]
        n = stats_by_label["no_risk_change"]["mean"]
        has_advantage = False
        harmful_overlaps = False
        if b is not None and h is not None and n is not None:
            if direction == "higher":
                has_advantage = b >= h + ADVANTAGE_GAP and b >= n + ADVANTAGE_GAP
                harmful_overlaps = h >= b - ADVANTAGE_GAP
            else:
                has_advantage = b <= h - ADVANTAGE_GAP and b <= n - ADVANTAGE_GAP
                harmful_overlaps = h <= b + ADVANTAGE_GAP
        if has_advantage:
            beneficial_advantage_features.append(name)
        if harmful_overlaps and family in {"raw_3d", "occupancy", "cluster"}:
            harmful_overlap_features.append(name)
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
    return table, beneficial_advantage_features, harmful_overlap_features


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_risk: dict[str, dict[str, int]] = {}
    for risk_id in RISK_IDS:
        counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
        by_risk[risk_id] = {label: int(counts.get(label, 0)) for label in LABELS}
    return {"rows": len(rows), "label_counts_by_risk": by_risk}


def contamination_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reason_counts = Counter()
    examples: list[dict[str, Any]] = []
    for row in rows:
        reasons: list[str] = []
        if v4_audit.value_at(row, "ghost_smear_proxy_3d.ghost_smear_score") <= 0.30:
            reasons.append("ghost_smear_not_filtering")
        if v4_audit.value_at(row, "free_space_violation_3d.free_space_violation_score") <= 0.30:
            reasons.append("free_space_violation_not_filtering")
        if v4_audit.value_at(row, "cluster_compactness_3d.cluster_compactness_score") >= 0.45:
            reasons.append("harmful_also_cluster_compact")
        if v4_audit.value_at(row, "multi_sweep_occupancy_consistency.occupancy_consistency_score") >= 0.45:
            reasons.append("harmful_also_occupancy_consistent")
        if not reasons:
            reasons.append("harmful_has_no_simple_3d_filter")
        reason_counts.update(reasons)
        examples.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_R5": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
                "raw_3d_safe_margin": round_float(v4_audit.value_at(row, "raw_3d_scores.raw_3d_safe_margin")),
                "occupancy_consistency_score": round_float(v4_audit.value_at(row, "multi_sweep_occupancy_consistency.occupancy_consistency_score")),
                "cluster_compactness_score": round_float(v4_audit.value_at(row, "cluster_compactness_3d.cluster_compactness_score")),
                "ghost_smear_score": round_float(v4_audit.value_at(row, "ghost_smear_proxy_3d.ghost_smear_score")),
                "free_space_violation_score": round_float(v4_audit.value_at(row, "free_space_violation_3d.free_space_violation_score")),
                "reason_tags": reasons,
            }
        )
    examples.sort(key=lambda item: item["raw_3d_safe_margin"] or 0.0, reverse=True)
    return {"rows": len(rows), "reason_counts": dict(reason_counts), "risk_profile": risk_profile(rows), "examples": examples}


def no_risk_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    any_r1_r5_beneficial = [
        row for row in rows if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in ["R1", "R5"])
    ]
    any_secondary_harmful = [
        row
        for row in rows
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in ["R1", "R2", "R3", "R4", "R5"])
    ]
    total = max(1, len(rows))
    return {
        "rows": len(rows),
        "risk_profile": risk_profile(rows),
        "any_R1_R5_beneficial_rows": len(any_r1_r5_beneficial),
        "any_R1_R5_beneficial_fraction": round_float(len(any_r1_r5_beneficial) / total),
        "any_secondary_harmful_rows": len(any_secondary_harmful),
        "any_secondary_harmful_fraction": round_float(len(any_secondary_harmful) / total),
    }


def beneficial_cluster_summary(
    rows: list[dict[str, Any]],
    source_rows: dict[str, dict[str, Any]],
    beneficial_advantage_features: list[str],
    harmful_overlap_features: list[str],
) -> dict[str, Any]:
    semantic = semantic_cluster_summary(rows, source_rows)
    count_ok = len(rows) > 8
    semantic_ok = float(semantic.get("top_target_class_share") or semantic.get("top_class_share") or 0.0) >= 0.50
    feature_ok = len(beneficial_advantage_features) >= 2
    harmful_overlap = len(harmful_overlap_features) >= 3
    structured = count_ok and semantic_ok and feature_ok and not harmful_overlap
    if structured:
        judgment = "beneficial rows show a shared 3D structure worth turning into a bounded Stage 10 candidate policy."
    elif len(rows) == 0:
        judgment = "no beneficial rows enter the strong 3D diagnostic gate."
    elif not feature_ok:
        judgment = "beneficial rows enter the gate, but they do not separate from harmful/no-risk on the 3D fields."
    else:
        judgment = "beneficial rows show partial structure, but contamination still needs explanation before Stage 10."
    return {
        "rows": len(rows),
        "count_above_v3_1_reference_8": len(rows) > 8,
        "semantic_cluster_summary": semantic,
        "beneficial_advantage_features": beneficial_advantage_features,
        "harmful_overlap_core_3d_features": harmful_overlap_features,
        "semantic_homogeneous": semantic_ok,
        "feature_separable_from_harmful_and_no_risk": feature_ok,
        "beneficial_cluster_structured": structured,
        "judgment": judgment,
        "examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_R5": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
                "raw_3d_safe_margin": round_float(v4_audit.value_at(row, "raw_3d_scores.raw_3d_safe_margin")),
                "occupancy_consistency_score": round_float(v4_audit.value_at(row, "multi_sweep_occupancy_consistency.occupancy_consistency_score")),
                "cluster_compactness_score": round_float(v4_audit.value_at(row, "cluster_compactness_3d.cluster_compactness_score")),
                "semantic_signature": semantic_signature(row, source_rows),
            }
            for row in sorted(rows, key=lambda item: v4_audit.value_at(item, "raw_3d_scores.raw_3d_safe_margin"), reverse=True)[:20]
        ],
    }


def status_note(beneficial: dict[str, Any], harmful: dict[str, Any], no_risk: dict[str, Any], numeric_unblocked: bool) -> dict[str, Any]:
    harmful_rows = int(harmful.get("rows", 0) or 0)
    no_risk_fraction = float(no_risk.get("any_secondary_harmful_fraction") or 0.0)
    structured = bool(beneficial.get("beneficial_cluster_structured"))
    stage10_unblocked = numeric_unblocked and structured and harmful_rows <= 1
    if stage10_unblocked:
        state_marker = "stage10_v4_bounded_3d_occupancy_policy"
        judgment = "Stage 9 v4 has both numeric movement and a structured beneficial cluster; Stage 10 can be attempted as a bounded policy experiment."
    else:
        state_marker = "continue_stage9_v4_3d_positive_cluster_analysis_not_stage10"
        judgment = "Stage 9 v4 remains in feasibility analysis; do not start Stage 10 until beneficial structure and contamination both move."
    return {
        "stage10_unblocked": stage10_unblocked,
        "state_marker": state_marker,
        "judgment": judgment,
        "blocking_conditions": {
            "numeric_unblocked": numeric_unblocked,
            "beneficial_cluster_structured": structured,
            "harmful_rows_le_1": harmful_rows <= 1,
            "no_risk_secondary_harmful_fraction": no_risk_fraction,
        },
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    audit = read_json(args.audit)
    if not audit.get("ready"):
        failures.append(f"v4 audit is not ready: {rel(args.audit)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = v4_audit.load_rows(args.evidence, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v4 evidence rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")

    source_rows = load_source_rows(args.source_evidence)
    gate_rows = v4_audit.strong_3d_gate_rows(rows)
    grouped = rows_by_r0(gate_rows)
    contrast_table, beneficial_features, harmful_overlap = feature_contrast_table(gate_rows)
    beneficial = beneficial_cluster_summary(grouped["beneficial"], source_rows, beneficial_features, harmful_overlap)
    harmful = contamination_summary(grouped["harmful"])
    no_risk = no_risk_summary(grouped["no_risk_change"])
    numeric_unblocked = bool((audit.get("target_readiness") or {}).get("stage10_numeric_unblocked_before_cluster_inspection"))
    rec = status_note(beneficial, harmful, no_risk, numeric_unblocked)
    ready = bool(rows) and bool(gate_rows) and not failures
    result = {
        "schema_version": "calibguard.stage9_v4_3d_positive_cluster_inspection.v1",
        "ready": ready,
        "status": "stage9_v4_3d_positive_cluster_inspected",
        "stage": "Stage 9 v4 Multi-Sweep 3D Positive Cluster Inspection",
        "claim_boundary": (
            "This is an after-the-fact inspection of v4 pre-writeback evidence. Labels are used only for evaluation; "
            "no Stage 10 policy is tuned here."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "audit": rel(args.audit),
            "source_stage9_v2_evidence": rel(args.source_evidence),
            "labels": rel(args.labels),
        },
        "audit_context": {
            "best_R0_beneficial_auc": (audit.get("target_readiness") or {}).get("best_R0_beneficial_auc"),
            "strong_3d_gate_label_counts": (audit.get("target_readiness") or {}).get("strong_3d_gate_label_counts"),
            "stage10_numeric_unblocked_before_cluster_inspection": numeric_unblocked,
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "strong_3d_gate": {
            "rows": len(gate_rows),
            "definition": v4_audit.gate_summary(rows).get("definition"),
            "R0_label_counts": v4_audit.label_counts(gate_rows),
            "risk_profile": risk_profile(gate_rows),
        },
        "beneficial_cluster_summary": beneficial,
        "harmful_contamination_summary": harmful,
        "no_risk_rwise_split_summary": no_risk,
        "feature_contrast_table": contrast_table,
        "status_note": rec,
        "stage10_unblocked": rec["stage10_unblocked"],
        "state_marker": rec["state_marker"],
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "strong_3d_gate": result["strong_3d_gate"]["R0_label_counts"],
                "beneficial_cluster_structured": beneficial["beneficial_cluster_structured"],
                "harmful_rows": harmful["rows"],
                "stage10_unblocked": rec["stage10_unblocked"],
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
