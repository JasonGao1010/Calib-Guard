#!/usr/bin/env python3
"""Inspect Stage 9 v5 full-sensor positive clusters before any Stage 10 work."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_FEATURES = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_AUDIT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_full_sensor_positive_cluster_inspection.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
ADVANTAGE_GAP = 0.025

FEATURE_SPECS = [
    ("beneficial_oof", "audit_scores.beneficial_oof", "higher", "learned"),
    ("harmful_oof", "audit_scores.harmful_oof", "lower", "learned"),
    ("full_sensor_oof_margin", "audit_scores.full_sensor_oof_margin", "higher", "learned"),
    ("heuristic_full_sensor_margin", "v5_heuristic_scores.full_sensor_margin", "higher", "heuristic"),
    ("image_support_score", "v5_heuristic_scores.image_support_score", "higher", "image"),
    ("pointcloud_support_score", "v5_heuristic_scores.pointcloud_support_score", "higher", "pointcloud"),
    ("paired_delta_support_score", "v5_heuristic_scores.paired_delta_support_score", "higher", "projection_pair"),
    ("v4_occupancy_consistency", "frozen_feature_vector.v4.occupancy_consistency_score", "higher", "pointcloud"),
    ("v4_cluster_compactness", "frozen_feature_vector.v4.cluster_compactness_score", "higher", "pointcloud"),
    ("v4_ghost_smear", "frozen_feature_vector.v4.ghost_smear_score", "lower", "pointcloud"),
    ("v4_free_space_violation", "frozen_feature_vector.v4.free_space_violation_score", "lower", "pointcloud"),
    ("v31_connected_support", "frozen_feature_vector.v31.connected_support_ratio", "higher", "front_view_geometry"),
    ("v31_pixel_shift_pressure", "frozen_feature_vector.v31.pixel_shift_pressure", "lower", "front_view_geometry"),
    ("v2_target_gain", "frozen_feature_vector.v2.target_gain", "higher", "projection_pair"),
    ("v2_damage_hazard", "frozen_feature_vector.v2.damage_hazard", "lower", "projection_pair"),
    ("target_edge_density", "frozen_feature_vector.image.target.edge_density", "higher", "image"),
    ("target_texture_entropy", "frozen_feature_vector.image.target.texture_entropy", "higher", "image"),
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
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
    if value is None or not math.isfinite(float(value)):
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


def load_rows(features: Path, risk_labels: dict[str, dict[str, Any]], prediction_map: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing_labels = 0
    for line_no, row in iter_jsonl(features):
        if row.get("evidence_version") != "stage9_v5_full_sensor_prewrite_features.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v5 evidence_version")
        candidate_id = str(row.get("candidate_id") or "")
        label_info = risk_labels.get(candidate_id)
        if not label_info:
            missing_labels += 1
            continue
        pred = prediction_map.get(candidate_id)
        if not pred:
            continue
        item = dict(row)
        item["risk_labels_by_id"] = dict(label_info["labels_by_id"])
        item["risk_deltas_by_id"] = dict(label_info["deltas_by_id"])
        item["audit_scores"] = {
            "beneficial_oof": float(pred.get("beneficial_oof") or 0.0),
            "harmful_oof": float(pred.get("harmful_oof") or 0.0),
            "full_sensor_oof_margin": float(pred.get("full_sensor_oof_margin") or 0.0),
        }
        rows.append(item)
    return rows, failures, missing_labels


def rows_by_r0(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        effect = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if effect in grouped:
            grouped[effect].append(row)
    return grouped


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def feature_contrast_table(gate_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    grouped = rows_by_r0(gate_rows)
    table: list[dict[str, Any]] = []
    beneficial_advantage: list[str] = []
    harmful_overlap: list[str] = []
    for name, path, direction, family in FEATURE_SPECS:
        stats_by_effect = {
            effect: value_stats([v5_audit.num(row, path) for row in grouped[effect]])
            for effect in LABELS
        }
        b = stats_by_effect["beneficial"]["mean"]
        h = stats_by_effect["harmful"]["mean"]
        n = stats_by_effect["no_risk_change"]["mean"]
        has_advantage = False
        overlaps = False
        if b is not None and h is not None and n is not None:
            if direction == "higher":
                has_advantage = b >= h + ADVANTAGE_GAP and b >= n + ADVANTAGE_GAP
                overlaps = h >= b - ADVANTAGE_GAP
            else:
                has_advantage = b <= h - ADVANTAGE_GAP and b <= n - ADVANTAGE_GAP
                overlaps = h <= b + ADVANTAGE_GAP
        if has_advantage:
            beneficial_advantage.append(name)
        if overlaps and family in {"learned", "pointcloud", "projection_pair"}:
            harmful_overlap.append(name)
        table.append({
            "feature": name,
            "path": path,
            "family": family,
            "beneficial_direction": direction,
            "stats_by_R0_effect": stats_by_effect,
            "beneficial_has_clear_advantage": has_advantage,
        })
    return table, beneficial_advantage, harmful_overlap


def semantic_cluster_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = Counter()
    target_counts = []
    semantic_conf = []
    image_available = 0
    for row in rows:
        summary = row.get("semantic_region_summary") or {}
        for group, count in (summary.get("group_counts") or {}).items():
            groups[str(group)] += int(count or 0)
        target_counts.append(float(summary.get("target_token_count") or 0.0))
        semantic_conf.append(float(summary.get("semantic_confidence_mean") or 0.0))
        if bool((row.get("image_feature_summary") or {}).get("image_available")):
            image_available += 1
    return {
        "rows": len(rows),
        "image_available_rows": image_available,
        "dominant_semantic_group_counts": dict(groups),
        "target_token_count_stats": value_stats(target_counts),
        "semantic_confidence_stats": value_stats(semantic_conf),
    }


def harmful_contamination_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reason_counts = Counter()
    examples: list[dict[str, Any]] = []
    for row in rows:
        reasons: list[str] = []
        if v5_audit.num(row, "audit_scores.harmful_oof") <= 0.50:
            reasons.append("learned_harm_head_did_not_filter")
        if v5_audit.num(row, "frozen_feature_vector.v4.ghost_smear_score") <= 0.35:
            reasons.append("ghost_smear_low")
        if v5_audit.num(row, "frozen_feature_vector.v4.free_space_violation_score") <= 0.35:
            reasons.append("free_space_low")
        if v5_audit.num(row, "v5_heuristic_scores.pointcloud_support_score") >= 0.45:
            reasons.append("harmful_also_has_pointcloud_support")
        if v5_audit.num(row, "v5_heuristic_scores.image_support_score") >= 0.45:
            reasons.append("harmful_also_has_image_support")
        if not reasons:
            reasons.append("no_simple_full_sensor_filter")
        reason_counts.update(reasons)
        examples.append({
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_R5": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
            "full_sensor_oof_margin": round_float(v5_audit.num(row, "audit_scores.full_sensor_oof_margin")),
            "beneficial_oof": round_float(v5_audit.num(row, "audit_scores.beneficial_oof")),
            "harmful_oof": round_float(v5_audit.num(row, "audit_scores.harmful_oof")),
            "reason_tags": reasons,
        })
    examples.sort(key=lambda item: item["full_sensor_oof_margin"] or 0.0, reverse=True)
    return {
        "rows": len(rows),
        "reason_counts": dict(reason_counts),
        "risk_profile": risk_profile(rows),
        "examples": examples[:20],
    }


def no_risk_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    any_r1_r5_beneficial = [
        row for row in rows
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in ["R1", "R5"])
    ]
    any_secondary_harmful = [
        row for row in rows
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
    beneficial_advantage_features: list[str],
    harmful_overlap_features: list[str],
) -> dict[str, Any]:
    semantic = semantic_cluster_summary(rows)
    count_ok = len(rows) >= 9
    feature_ok = len(beneficial_advantage_features) >= 3
    harmful_overlap = len(harmful_overlap_features) >= 3
    structured = count_ok and feature_ok and not harmful_overlap
    if structured:
        judgment = "v5 top-ranked beneficial rows show a shared full-sensor structure, but full-data validation is still required."
    elif len(rows) == 0:
        judgment = "no beneficial rows enter the v5 strong sensor gate."
    elif not count_ok:
        judgment = "too few beneficial rows enter the v5 strong sensor gate."
    elif not feature_ok:
        judgment = "beneficial rows enter the v5 gate, but their feature contrast is still weak."
    else:
        judgment = "beneficial rows show partial structure, but harmful overlap remains too high."
    return {
        "rows": len(rows),
        "count_above_v4_reference_4": len(rows) > 4,
        "count_above_v3_1_reference_8": len(rows) > 8,
        "semantic_cluster_summary": semantic,
        "beneficial_advantage_features": beneficial_advantage_features,
        "harmful_overlap_core_features": harmful_overlap_features,
        "beneficial_cluster_structured": structured,
        "judgment": judgment,
        "examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_R5": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
                "full_sensor_oof_margin": round_float(v5_audit.num(row, "audit_scores.full_sensor_oof_margin")),
                "image_support_score": round_float(v5_audit.num(row, "v5_heuristic_scores.image_support_score")),
                "pointcloud_support_score": round_float(v5_audit.num(row, "v5_heuristic_scores.pointcloud_support_score")),
                "paired_delta_support_score": round_float(v5_audit.num(row, "v5_heuristic_scores.paired_delta_support_score")),
            }
            for row in sorted(rows, key=lambda item: v5_audit.num(item, "audit_scores.full_sensor_oof_margin"), reverse=True)[:20]
        ],
    }


def status_note(beneficial: dict[str, Any], harmful: dict[str, Any], no_risk: dict[str, Any], ordinary_unblocked: bool) -> dict[str, Any]:
    harmful_rows = int(harmful.get("rows", 0) or 0)
    structured = bool(beneficial.get("beneficial_cluster_structured"))
    stage10_unblocked = False
    if ordinary_unblocked and structured and harmful_rows <= 1:
        state_marker = "scale_stage9_v5_full_sensor_evidence_to_full_68298_before_stage10"
        judgment = "ordinary v5 evidence is strong enough to justify full-data validation; Stage 10 still waits for full 68,298-row evidence."
    else:
        state_marker = "redesign_stage9_v5_full_sensor_representation_before_stage10"
        judgment = "v5 ordinary evidence does not yet justify Stage 10; inspect representation limits before scaling or policy tuning."
    return {
        "stage10_unblocked": stage10_unblocked,
        "state_marker": state_marker,
        "judgment": judgment,
        "blocking_conditions": {
            "ordinary_unblocked": ordinary_unblocked,
            "beneficial_cluster_structured": structured,
            "harmful_rows_le_1": harmful_rows <= 1,
            "no_risk_secondary_harmful_fraction": no_risk.get("any_secondary_harmful_fraction"),
        },
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    audit = read_json(args.audit)
    if not audit.get("ready"):
        failures.append(f"v5 audit is not ready: {rel(args.audit)}")
    predictions = {
        str(item.get("candidate_id") or ""): item
        for item in audit.get("oof_predictions") or []
        if item.get("candidate_id")
    }
    if not predictions:
        failures.append("v5 audit has no out-of-fold predictions")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_rows(args.features, risk_labels, predictions)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v5 feature rows joined with labels and predictions")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")

    gate_rows = v5_audit.strong_sensor_gate(rows) if rows else []
    grouped = rows_by_r0(gate_rows)
    contrast_table, beneficial_features, harmful_overlap = feature_contrast_table(gate_rows)
    beneficial = beneficial_cluster_summary(grouped["beneficial"], beneficial_features, harmful_overlap)
    harmful = harmful_contamination_summary(grouped["harmful"])
    no_risk = no_risk_summary(grouped["no_risk_change"])
    ordinary_unblocked = bool((audit.get("target_readiness") or {}).get("ordinary_feasibility_unblocked"))
    rec = status_note(beneficial, harmful, no_risk, ordinary_unblocked)
    ready = bool(rows) and bool(gate_rows) and not failures
    result = {
        "schema_version": "calibguard.stage9_v5_full_sensor_positive_cluster_inspection.v1",
        "ready": ready,
        "status": "stage9_v5_full_sensor_positive_cluster_inspected",
        "stage": "Stage 9 v5 Full-Sensor Positive Cluster Inspection",
        "claim_boundary": (
            "This is an after-the-fact inspection of v5 pre-writeback features. Labels and out-of-fold predictions "
            "are used only for evaluation; no Stage 10 policy is tuned here."
        ),
        "inputs": {
            "features": rel(args.features),
            "audit": rel(args.audit),
            "labels": rel(args.labels),
        },
        "audit_context": {
            "best_R0_beneficial_auc": (audit.get("target_readiness") or {}).get("best_R0_beneficial_auc"),
            "oof_full_sensor_margin_R0_beneficial_auc": (audit.get("target_readiness") or {}).get(
                "oof_full_sensor_margin_R0_beneficial_auc"
            ),
            "strong_sensor_gate_label_counts": (audit.get("target_readiness") or {}).get(
                "strong_sensor_gate_label_counts"
            ),
            "ordinary_feasibility_unblocked": ordinary_unblocked,
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "strong_sensor_gate": {
            "rows": len(gate_rows),
            "definition": "top-128 by v5 out-of-fold full-sensor margin after harmful and uncertainty caps; diagnostic only",
            "R0_effect_counts": label_counts(gate_rows),
            "risk_profile": risk_profile(gate_rows),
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
    print(json.dumps({
        "ready": ready,
        "strong_sensor_gate": result["strong_sensor_gate"]["R0_effect_counts"],
        "beneficial_cluster_structured": beneficial["beneficial_cluster_structured"],
        "harmful_rows": harmful["rows"],
        "stage10_unblocked": False,
        "state_marker": result["state_marker"],
        "failures": failures,
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
