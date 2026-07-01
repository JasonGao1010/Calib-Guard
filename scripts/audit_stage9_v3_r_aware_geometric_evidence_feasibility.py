#!/usr/bin/env python3
"""Audit Stage 9 v3 R-aware geometric evidence feasibility.

This is a feasibility audit, not a Stage 10 policy. It derives detector-agnostic
geometric and stability proxy heads from the frozen Stage 9 v2 region-frame
evidence, then joins Stage 5 labels only for evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_beneficial_rescue_signal as rescue  # noqa: E402
import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_RWISE_AUDIT = ROOT / "outputs" / "stage9_rwise_evidence_alignment_audit.json"
DEFAULT_FREEZE_AUDIT = ROOT / "outputs" / "stage9_repaired_positive_interface_freeze_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v3_r_aware_geometric_evidence_feasibility_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
TARGETS = {
    "ordinary_zero_harm_beneficial_before_first_harmful": 5,
    "strong_rescue_rows": 5,
    "R0_beneficial_auc": 0.65,
    "harmful_before_accepted_beneficial": 0,
}


HEAD_SPECS = [
    {
        "name": "depth_edge_alignment_proxy",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2", "R3"],
        "meaning": "candidate moves LiDAR support toward target or structural boundaries without target damage.",
    },
    {
        "name": "bev_occupancy_consistency_proxy",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2", "R5"],
        "meaning": "local region support is directionally stable across the temporal window.",
    },
    {
        "name": "point_region_compactness_proxy",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2"],
        "meaning": "candidate increases compact target-region support rather than structure-only support.",
    },
    {
        "name": "margin_to_current_proxy",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2", "R3"],
        "meaning": "candidate has a positive pre-writeback evidence margin over current.",
    },
    {
        "name": "perturbation_positive_stability_proxy",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R1", "R2", "R5"],
        "meaning": "positive evidence has temporal and local margin that survives small perturbations.",
    },
    {
        "name": "geometric_positive_composite",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2", "R3"],
        "meaning": "fixed v3 positive interface from geometric, occupancy, compactness, and stability proxies.",
    },
    {
        "name": "free_space_violation_proxy",
        "target_label": "harmful",
        "expected_risks": ["R4", "R0"],
        "meaning": "candidate creates background, weak-region, or local projection pressure.",
    },
    {
        "name": "perturbation_hazard_sensitivity_proxy",
        "target_label": "harmful",
        "expected_risks": ["R0", "R3", "R4"],
        "meaning": "small local or temporal changes are likely to expose hazard.",
    },
    {
        "name": "r0_safe_geometric_margin",
        "target_label": "beneficial",
        "expected_risks": ["R0"],
        "meaning": "positive geometric evidence after pre-writeback hazard, free-space, and uncertainty penalties.",
    },
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--rwise-audit", type=Path, default=DEFAULT_RWISE_AUDIT)
    parser.add_argument("--freeze-audit", type=Path, default=DEFAULT_FREEZE_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-learned-upper-bound", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def pstdev(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0


def stability(values: list[float]) -> float:
    if not values:
        return 0.0
    value_mean = mean(values)
    return clip01(1.0 - pstdev(values) / (abs(value_mean) + 0.05))


def is_group(unit: dict[str, Any], groups: set[str]) -> bool:
    return str(unit.get("risk_group") or "") in groups


def unit_values(row: dict[str, Any], groups: set[str], field: str) -> list[float]:
    values: list[float] = []
    for unit in row.get("region_frame_units") or []:
        if not isinstance(unit, dict) or not is_group(unit, groups):
            continue
        value = unit.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def unit_sum(row: dict[str, Any], groups: set[str], field: str) -> float:
    return float(sum(unit_values(row, groups, field)))


def unit_mean(row: dict[str, Any], groups: set[str], field: str) -> float:
    return mean(unit_values(row, groups, field))


def unit_count(row: dict[str, Any], groups: set[str]) -> int:
    return sum(
        1
        for unit in row.get("region_frame_units") or []
        if isinstance(unit, dict) and is_group(unit, groups)
    )


def geometry_heads(row: dict[str, Any]) -> dict[str, float]:
    target = {"target"}
    structure = {"structure"}
    useful = {"target", "structure"}
    low_value = {"background", "weak"}

    target_recovery = unit_sum(row, target, "recovery_gain")
    target_damage = unit_sum(row, target, "damage_hazard")
    target_alignment = unit_sum(row, target, "center_alignment_gain") + unit_sum(row, target, "boundary_gain")
    structure_alignment = unit_sum(row, structure, "center_alignment_gain") + unit_sum(row, structure, "boundary_gain")
    target_stay = unit_mean(row, target, "stay_ratio")
    structure_stay = unit_mean(row, structure, "stay_ratio")
    target_points = sum(
        float(unit.get("current_count") or 0.0) + float(unit.get("candidate_count") or 0.0)
        for unit in row.get("region_frame_units") or []
        if isinstance(unit, dict) and is_group(unit, target)
    )
    target_support = clip01(math.log1p(target_points) / 7.0)
    useful_deltas = unit_values(row, useful, "paired_quality_delta")
    gain_values = [float(value) for value in (rescue.nested(row, "temporal_evidence.gain_values", []) or [])]
    hazard_values = [float(value) for value in (rescue.nested(row, "temporal_evidence.hazard_values", []) or [])]
    gain_stability = stability(gain_values)
    hazard_stability = stability(hazard_values)

    depth_edge_alignment = clip01(
        0.55 * target_alignment
        + 0.25 * structure_alignment
        + 0.20 * rescue.num(row, "paired_projection_evidence.alignment_gain")
        - 0.45 * target_damage
    )
    bev_occupancy_consistency = clip01(
        0.42 * rescue.num(row, "temporal_evidence.temporal_gain_consistency")
        + 0.22 * rescue.num(row, "temporal_evidence.gain_sign_consistency", 1.0)
        + 0.18 * stability(useful_deltas)
        + 0.18 * mean([target_stay, structure_stay])
        - 0.35 * rescue.num(row, "temporal_evidence.temporal_conflict_score")
    )
    point_region_compactness = clip01(
        0.33 * target_recovery
        + 0.22 * target_alignment
        + 0.20 * target_stay
        + 0.15 * target_support
        + 0.10 * rescue.num(row, "paired_projection_evidence.target_gain_share")
        - 0.34 * target_damage
    )
    free_space_violation = clip01(
        0.45 * rescue.num(row, "paired_projection_evidence.paired_hazard_background")
        + 0.25 * unit_sum(row, low_value, "damage_hazard")
        + 0.18 * rescue.num(row, "paired_projection_evidence.max_local_hazard")
        + 0.12 * rescue.num(row, "paired_projection_evidence.paired_hazard_structure")
    )
    margin_to_current = clip01(
        0.45 * max(0.0, rescue.num(row, "paired_projection_evidence.paired_delta_margin"))
        + 0.35 * max(0.0, rescue.num(row, "paired_projection_evidence.recovery_delta_margin"))
        + 0.20 * rescue.num(row, "positive_evidence_interface.qualified_positive_evidence")
    )
    perturbation_positive_stability = clip01(
        0.32 * bev_occupancy_consistency
        + 0.22 * margin_to_current
        + 0.18 * point_region_compactness
        + 0.16 * gain_stability
        + 0.12 * rescue.num(row, "observability.obs_score")
    )
    perturbation_hazard_sensitivity = clip01(
        0.30 * rescue.num(row, "temporal_evidence.temporal_hazard_consistency")
        + 0.22 * rescue.num(row, "paired_projection_evidence.max_local_hazard")
        + 0.18 * rescue.num(row, "temporal_evidence.temporal_conflict_score")
        + 0.16 * target_damage
        + 0.14 * (1.0 - hazard_stability)
    )
    geometric_positive = clip01(
        0.23 * depth_edge_alignment
        + 0.20 * bev_occupancy_consistency
        + 0.20 * point_region_compactness
        + 0.22 * perturbation_positive_stability
        + 0.15 * margin_to_current
    )
    safe_margin = (
        geometric_positive
        - 0.65 * perturbation_hazard_sensitivity
        - 0.45 * free_space_violation
        - 0.30 * rescue.num(row, "Uncertainty_v2")
    )
    return {
        "depth_edge_alignment_proxy": round(depth_edge_alignment, 6),
        "bev_occupancy_consistency_proxy": round(bev_occupancy_consistency, 6),
        "point_region_compactness_proxy": round(point_region_compactness, 6),
        "free_space_violation_proxy": round(free_space_violation, 6),
        "margin_to_current_proxy": round(margin_to_current, 6),
        "perturbation_positive_stability_proxy": round(perturbation_positive_stability, 6),
        "perturbation_hazard_sensitivity_proxy": round(perturbation_hazard_sensitivity, 6),
        "geometric_positive_composite": round(geometric_positive, 6),
        "r0_safe_geometric_margin": round(safe_margin, 6),
        "target_region_units": float(unit_count(row, target)),
        "useful_region_units": float(unit_count(row, useful)),
        "gain_value_stability": round(gain_stability, 6),
        "hazard_value_stability": round(hazard_stability, 6),
    }


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def head_value(row: dict[str, Any], head: str) -> float:
    heads = row.get("stage9_v3_proxy_heads") or {}
    value = heads.get(head)
    return float(value) if isinstance(value, (int, float)) else 0.0


def evidence_alignment(rows: list[dict[str, Any]], risk_ids: list[str]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for spec in HEAD_SPECS:
        name = str(spec["name"])
        target_label = str(spec["target_label"])
        auc_by_risk: dict[str, float | None] = {}
        support_by_risk: dict[str, dict[str, int]] = {}
        for risk_id in risk_ids:
            values: list[tuple[float, bool]] = []
            counts: Counter[str] = Counter()
            for row in rows:
                label = str((row.get("risk_labels_by_id") or {}).get(risk_id) or "")
                if label not in LABELS:
                    continue
                counts[label] += 1
                values.append((head_value(row, name), label == target_label))
            auc_by_risk[risk_id] = rwise.auc(values)
            support_by_risk[risk_id] = {
                "rows": sum(counts.values()),
                "target_label_rows": int(counts.get(target_label, 0)),
                "other_rows": sum(counts.values()) - int(counts.get(target_label, 0)),
            }
        available = [(risk_id, value) for risk_id, value in auc_by_risk.items() if value is not None]
        best_risk, best_auc = max(available, key=lambda item: item[1]) if available else (None, None)
        r0_auc = auc_by_risk.get("R0")
        table.append(
            {
                "head": name,
                "target_label": target_label,
                "expected_risks": list(spec["expected_risks"]),
                "meaning": spec["meaning"],
                "auc_by_risk": auc_by_risk,
                "support_by_risk": support_by_risk,
                "best_risk": best_risk,
                "best_auc": best_auc,
                "R0_auc": r0_auc,
                "best_matches_theory": None if best_risk is None else best_risk in set(spec["expected_risks"]),
            }
        )
    return table


def ranking_summary(rows: list[dict[str, Any]], score_name: str) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: head_value(row, score_name), reverse=True)
    first_harmful_rank: int | None = None
    beneficial_before = 0
    no_risk_before = 0
    for rank, row in enumerate(ranked, start=1):
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label == "harmful":
            first_harmful_rank = rank
            break
        if label == "beneficial":
            beneficial_before += 1
        if label == "no_risk_change":
            no_risk_before += 1
    top50 = Counter(str((row.get("risk_labels_by_id") or {}).get("R0") or "") for row in ranked[:50])
    examples = []
    for row in ranked[:8]:
        examples.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_label": (row.get("risk_labels_by_id") or {}).get("R0"),
                "score": round(head_value(row, score_name), 6),
                "geometric_positive_composite": head_value(row, "geometric_positive_composite"),
                "perturbation_hazard_sensitivity_proxy": head_value(row, "perturbation_hazard_sensitivity_proxy"),
                "free_space_violation_proxy": head_value(row, "free_space_violation_proxy"),
            }
        )
    return {
        "score": score_name,
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top50_label_counts": {label: int(top50.get(label, 0)) for label in LABELS},
        "top_examples": examples,
    }


def strong_geometric_gate(row: dict[str, Any]) -> bool:
    heads = row.get("stage9_v3_proxy_heads") or {}
    return (
        float(heads.get("geometric_positive_composite") or 0.0) >= 0.50
        and float(heads.get("margin_to_current_proxy") or 0.0) >= 0.15
        and float(heads.get("point_region_compactness_proxy") or 0.0) >= 0.25
        and float(heads.get("perturbation_hazard_sensitivity_proxy") or 0.0) <= 0.10
        and float(heads.get("free_space_violation_proxy") or 0.0) <= 0.10
        and rescue.num(row, "temporal_evidence.temporal_conflict_score") <= 0.16
        and rescue.num(row, "observability.obs_score") >= 0.85
    )


def ambiguity_summary(rows: list[dict[str, Any]], gate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    secondary = ["R1", "R2", "R3", "R4", "R5"]
    no_risk_gate = [
        row
        for row in gate_rows
        if (row.get("risk_labels_by_id") or {}).get("R0") == "no_risk_change"
    ]
    any_secondary_harmful = [
        row
        for row in no_risk_gate
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in secondary)
    ]
    any_secondary_beneficial = [
        row
        for row in no_risk_gate
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in secondary)
    ]
    return {
        "gate_rows": len(gate_rows),
        "gate_R0_label_counts": label_counts(gate_rows),
        "gate_R0_no_risk_rows": len(no_risk_gate),
        "gate_R0_no_risk_any_R1_R5_beneficial_rows": len(any_secondary_beneficial),
        "gate_R0_no_risk_any_R1_R5_harmful_rows": len(any_secondary_harmful),
        "gate_R0_no_risk_any_R1_R5_harmful_fraction": round(
            len(any_secondary_harmful) / max(1, len(no_risk_gate)), 6
        ),
        "overall_R0_label_counts": label_counts(rows),
    }


def numeric_features(row: dict[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}

    def collect(value: Any, prefix: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {
                    "region_frame_units",
                    "notes",
                    "risk_labels_by_id",
                    "risk_deltas_by_id",
                    "evaluation_effect",
                }:
                    continue
                collect(child, f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(value, bool):
            features[prefix] = 1.0 if value else 0.0
        elif isinstance(value, (int, float)):
            features[prefix] = float(value)

    collect(row)
    unit_fields = [
        "inside_gain",
        "inside_loss",
        "boundary_gain",
        "boundary_loss",
        "coverage_gain",
        "coverage_loss",
        "center_alignment_gain",
        "semantic_switch_loss",
        "recovery_gain",
        "damage_hazard",
        "paired_quality_delta",
        "region_gain_raw",
        "region_hazard_raw",
        "region_uncertainty_raw",
        "stay_ratio",
        "current_count",
        "candidate_count",
        "risk_weight",
        "semantic_confidence",
        "low_confidence_ratio",
    ]
    groups = {
        "target": {"target"},
        "structure": {"structure"},
        "target_structure": {"target", "structure"},
        "all": {"target", "structure", "background", "weak"},
    }
    for group_name, groupset in groups.items():
        features[f"count_{group_name}"] = float(unit_count(row, groupset))
        for field in unit_fields:
            values = unit_values(row, groupset, field)
            features[f"sum_{group_name}_{field}"] = float(sum(values)) if values else 0.0
            features[f"mean_{group_name}_{field}"] = mean(values)
            features[f"max_{group_name}_{field}"] = max(values) if values else 0.0
            features[f"std_{group_name}_{field}"] = pstdev(values)
    return features


def learned_upper_bound(rows: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
    except Exception as exc:  # pragma: no cover - dependency fallback
        return {
            "available": False,
            "reason": f"sklearn upper-bound audit unavailable: {exc}",
        }

    labels = [str((row.get("risk_labels_by_id") or {}).get("R0") or "") for row in rows]
    y = np.asarray([1 if label == "beneficial" else 0 for label in labels], dtype=int)
    feature_dicts = [numeric_features(row) for row in rows]
    keys = sorted(set().union(*(item.keys() for item in feature_dicts)))
    x = np.asarray([[item.get(key, 0.0) for key in keys] for item in feature_dicts], dtype=float)
    models = {
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=20260617,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.04,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=20260617,
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260617)
    results: dict[str, Any] = {}
    for name, model in models.items():
        scores = np.zeros(len(rows), dtype=float)
        for train_index, test_index in cv.split(x, y):
            model.fit(x[train_index], y[train_index])
            scores[test_index] = model.predict_proba(x[test_index])[:, 1]
        auc_value = float(roc_auc_score(y, scores))
        ordered = sorted(range(len(rows)), key=lambda index: float(scores[index]), reverse=True)
        first_harmful_rank: int | None = None
        beneficial_before = 0
        no_risk_before = 0
        for rank, index in enumerate(ordered, start=1):
            label = labels[index]
            if label == "harmful":
                first_harmful_rank = rank
                break
            if label == "beneficial":
                beneficial_before += 1
            if label == "no_risk_change":
                no_risk_before += 1
        top50 = Counter(labels[index] for index in ordered[:50])
        results[name] = {
            "cross_validated_R0_beneficial_auc": round(auc_value, 6),
            "first_harmful_rank": first_harmful_rank,
            "beneficial_before_first_harmful": beneficial_before,
            "no_risk_before_first_harmful": no_risk_before,
            "top50_label_counts": {label: int(top50.get(label, 0)) for label in LABELS},
        }
    best_name, best_payload = max(
        results.items(),
        key=lambda item: float(item[1]["cross_validated_R0_beneficial_auc"]),
    )
    return {
        "available": True,
        "purpose": "offline cross-validated separability upper bound only; not an online policy and not used as pre-writeback input",
        "feature_count": len(keys),
        "positive_rows": int(y.sum()),
        "negative_rows": int(len(y) - y.sum()),
        "models": results,
        "best_model": best_name,
        "best": best_payload,
    }


def feasibility_judgment(
    alignment: list[dict[str, Any]],
    rankings: dict[str, Any],
    strong_gate_rows: list[dict[str, Any]],
    upper: dict[str, Any],
) -> dict[str, Any]:
    fixed_positive = [row for row in alignment if row["target_label"] == "beneficial"]
    best_fixed_auc = max(
        (float(row["R0_auc"]) for row in fixed_positive if row.get("R0_auc") is not None),
        default=0.0,
    )
    best_fixed_head = next(
        (
            row["head"]
            for row in sorted(fixed_positive, key=lambda item: float(item.get("R0_auc") or 0.0), reverse=True)
        ),
        None,
    )
    best_fixed_zero_harm = max(
        int(payload.get("beneficial_before_first_harmful") or 0)
        for payload in rankings.values()
    ) if rankings else 0
    upper_best = upper.get("best") if upper.get("available") else {}
    upper_auc = float((upper_best or {}).get("cross_validated_R0_beneficial_auc") or 0.0)
    upper_zero_harm = int((upper_best or {}).get("beneficial_before_first_harmful") or 0)
    strong_counts = label_counts(strong_gate_rows)
    fixed_auc_target_met = best_fixed_auc >= TARGETS["R0_beneficial_auc"]
    zero_harm_target_met = best_fixed_zero_harm >= TARGETS["ordinary_zero_harm_beneficial_before_first_harmful"]
    strong_target_met = (
        strong_counts.get("beneficial", 0) >= TARGETS["strong_rescue_rows"]
        and strong_counts.get("harmful", 0) == TARGETS["harmful_before_accepted_beneficial"]
    )
    upper_bound_promising = upper_auc >= TARGETS["R0_beneficial_auc"]
    stage10_unblocked = fixed_auc_target_met and zero_harm_target_met and strong_target_met
    if stage10_unblocked:
        judgment = "Stage 9 v3 fixed proxy heads meet the minimum feasibility gates; Stage 10 v3 policy can be attempted."
        state_marker = "build_stage10_v3_candidate_policy"
    elif upper_bound_promising:
        judgment = (
            "There is some learnable signal in the current writeback-before fields, but fixed v3 proxy heads still do "
            "not create a zero-harm beneficial accept pool. Export raw depth/cluster geometry and true perturbation "
            "stability before any Stage 10 policy."
        )
        state_marker = "export_raw_depth_cluster_and_true_perturbation_stability_for_stage9_v3"
    else:
        judgment = (
            "The current compressed v2 evidence fields do not contain enough geometric separability for v3. "
            "Stage 10 remains blocked until richer raw 3D/BEV evidence is generated."
        )
        state_marker = "generate_richer_stage9_v3_raw_geometric_evidence_before_stage10"
    return {
        "targets": TARGETS,
        "best_fixed_proxy_R0_beneficial_auc": round(best_fixed_auc, 6),
        "best_fixed_proxy_head": best_fixed_head,
        "best_fixed_proxy_zero_harm_beneficial_before_first_harmful": best_fixed_zero_harm,
        "strong_geometric_gate_label_counts": strong_counts,
        "learned_upper_bound_R0_beneficial_auc": round(upper_auc, 6),
        "learned_upper_bound_zero_harm_beneficial_before_first_harmful": upper_zero_harm,
        "fixed_auc_target_met": fixed_auc_target_met,
        "zero_harm_target_met": zero_harm_target_met,
        "strong_rescue_target_met": strong_target_met,
        "learned_upper_bound_promising": upper_bound_promising,
        "stage10_unblocked": stage10_unblocked,
        "judgment": judgment,
        "state_marker": state_marker,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    risk_labels, risk_keys, label_row_count = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = rwise.load_rows(args.evidence, risk_labels)
    failures.extend(row_failures)
    risk_ids = sorted(risk_keys, key=rwise.risk_sort_key)
    for row in rows:
        row["stage9_v3_proxy_heads"] = geometry_heads(row)
    if not rows:
        failures.append("no Stage 9 rows joined with Stage 5 labels")
    if any(risk_id not in risk_ids for risk_id in ["R0", "R1", "R2", "R3", "R4", "R5"]):
        failures.append("missing one or more R0-R5 Stage 5 risk labels")

    alignment = evidence_alignment(rows, risk_ids) if rows else []
    ranking_scores = [
        "depth_edge_alignment_proxy",
        "point_region_compactness_proxy",
        "margin_to_current_proxy",
        "perturbation_positive_stability_proxy",
        "geometric_positive_composite",
        "r0_safe_geometric_margin",
    ]
    rankings = {score: ranking_summary(rows, score) for score in ranking_scores} if rows else {}
    strong_gate_rows = [row for row in rows if strong_geometric_gate(row)] if rows else []
    ambiguity = ambiguity_summary(rows, strong_gate_rows) if rows else {}
    upper = {"available": False, "reason": "skipped by argument"}
    if rows and not args.skip_learned_upper_bound:
        upper = learned_upper_bound(rows)
    judgment = feasibility_judgment(alignment, rankings, strong_gate_rows, upper) if rows else {}
    rwise_audit = read_json(args.rwise_audit)
    freeze_audit = read_json(args.freeze_audit)
    ready = bool(rows) and not failures
    result = {
        "schema_version": "calibguard.stage9_v3_r_aware_geometric_evidence_feasibility.v1",
        "ready": ready,
        "stage": "Stage 9 v3 R-aware geometric evidence feasibility",
        "claim_boundary": (
            "Feasibility audit only. The v3 proxy heads are derived from pre-writeback Stage 9 v2 region-frame evidence. "
            "Stage 5 labels are joined only after evidence extraction for evaluation. This output does not unblock "
            "Stage 10 unless the feasibility targets are met."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "labels": rel(args.labels),
            "rwise_audit": rel(args.rwise_audit),
            "freeze_audit": rel(args.freeze_audit),
        },
        "source_limitations": {
            "uses_compressed_v2_region_frame_fields": True,
            "does_not_yet_export_raw_depth_iqr_cluster_or_pixel_shift_fields": True,
            "perturbation_stability_is_proxy_not_true_extrinsic_resampling": True,
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "stage5_label_rows": label_row_count,
        "risk_ids": risk_ids,
        "R0_effect_counts": label_counts(rows),
        "v2_baseline_context": {
            "rwise_state_marker": rwise_audit.get("state_marker"),
            "rwise_judgment": (rwise_audit.get("diagnosis") or {}).get("judgment"),
            "v2_beneficial_before_first_harmful": (freeze_audit.get("ranking_summary") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "v2_strong_rescue_rows": (freeze_audit.get("positive_interface_summary") or {}).get(
                "strong_rescue_rows"
            ),
        },
        "tables": {
            "v3_proxy_head_alignment": alignment,
            "zero_harm_rankings": rankings,
            "strong_geometric_gate": ambiguity,
        },
        "learned_separability_upper_bound": upper,
        "target_readiness": judgment,
        "state_marker": judgment.get("state_marker") or "stage9_v3_r_aware_geometric_evidence_feasibility",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "rows_joined": len(rows),
                "best_fixed_proxy_R0_beneficial_auc": judgment.get("best_fixed_proxy_R0_beneficial_auc"),
                "best_fixed_proxy_zero_harm_beneficial_before_first_harmful": judgment.get(
                    "best_fixed_proxy_zero_harm_beneficial_before_first_harmful"
                ),
                "learned_upper_bound_R0_beneficial_auc": judgment.get("learned_upper_bound_R0_beneficial_auc"),
                "stage10_unblocked": judgment.get("stage10_unblocked"),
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
