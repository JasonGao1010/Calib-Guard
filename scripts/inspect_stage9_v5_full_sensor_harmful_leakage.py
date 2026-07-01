#!/usr/bin/env python3
"""Inspect harmful leakage in the Stage 9 v5 full-sensor gate.

This is an offline diagnosis. Stage 5 R0-R5 labels and out-of-fold scores are
used only after the v5 pre-writeback feature cache has already been generated.
"""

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
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_full_sensor_harmful_leakage_inspection.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]

CORE_FEATURES = [
    ("beneficial_oof", "audit_scores.beneficial_oof", "higher", "learned"),
    ("harmful_oof", "audit_scores.harmful_oof", "higher", "learned_harm"),
    ("full_sensor_oof_margin", "audit_scores.full_sensor_oof_margin", "higher", "learned"),
    ("image_support_score", "v5_heuristic_scores.image_support_score", "higher", "image"),
    ("pointcloud_support_score", "v5_heuristic_scores.pointcloud_support_score", "higher", "pointcloud"),
    ("paired_delta_support_score", "v5_heuristic_scores.paired_delta_support_score", "higher", "projection_pair"),
    ("v4_ghost_smear", "frozen_feature_vector.v4.ghost_smear_score", "higher", "harm_proxy"),
    ("v4_free_space_violation", "frozen_feature_vector.v4.free_space_violation_score", "higher", "harm_proxy"),
    ("v31_free_space_pressure", "frozen_feature_vector.v31.free_space_pressure", "higher", "harm_proxy"),
    ("v31_pixel_shift_pressure", "frozen_feature_vector.v31.pixel_shift_pressure", "higher", "shift_proxy"),
    ("v2_target_gain", "frozen_feature_vector.v2.target_gain", "higher", "projection_pair"),
    ("v2_damage_hazard", "frozen_feature_vector.v2.damage_hazard", "higher", "projection_pair"),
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
    if value is None:
        return None
    if not math.isfinite(float(value)):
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


def stats(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": round_float(min(values)) if values else None,
        "p25": round_float(quantile(values, 0.25)),
        "median": round_float(quantile(values, 0.50)),
        "mean": round_float(mean(values)),
        "p75": round_float(quantile(values, 0.75)),
        "max": round_float(max(values)) if values else None,
    }


def load_rows(
    features: Path,
    risk_labels: dict[str, dict[str, Any]],
    prediction_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], int]:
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
        prediction = prediction_map.get(candidate_id)
        if not prediction:
            continue
        item = dict(row)
        item["risk_labels_by_id"] = dict(label_info["labels_by_id"])
        item["risk_deltas_by_id"] = dict(label_info["deltas_by_id"])
        item["audit_scores"] = {
            "beneficial_oof": float(prediction.get("beneficial_oof") or 0.0),
            "harmful_oof": float(prediction.get("harmful_oof") or 0.0),
            "full_sensor_oof_margin": float(prediction.get("full_sensor_oof_margin") or 0.0),
        }
        rows.append(item)
    return rows, failures, missing_labels


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def group_by_r0(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label in grouped:
            grouped[label].append(row)
    return grouped


def feature_contrast(rows_by_label: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for name, path, direction, family in CORE_FEATURES:
        row = {
            "feature": name,
            "path": path,
            "family": family,
            "direction": direction,
            "stats_by_R0_effect": {
                label: stats([v5_audit.num(item, path) for item in rows_by_label[label]])
                for label in LABELS
            },
        }
        b_mean = row["stats_by_R0_effect"]["beneficial"]["mean"]
        h_mean = row["stats_by_R0_effect"]["harmful"]["mean"]
        if b_mean is None or h_mean is None:
            row["harmful_overlaps_beneficial"] = None
        elif direction == "higher":
            row["harmful_overlaps_beneficial"] = h_mean >= b_mean - 0.025
        else:
            row["harmful_overlaps_beneficial"] = h_mean <= b_mean + 0.025
        table.append(row)
    return table


def rank_lookup(rows: list[dict[str, Any]], path: str, reverse: bool = True) -> dict[str, int]:
    ranked = sorted(rows, key=lambda row: v5_audit.num(row, path), reverse=reverse)
    return {str(row.get("candidate_id") or ""): rank for rank, row in enumerate(ranked, start=1)}


def inspect_harmful_rows(rows: list[dict[str, Any]], harmful_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    harmful_rank = rank_lookup(rows, "audit_scores.harmful_oof")
    beneficial_rank = rank_lookup(rows, "audit_scores.beneficial_oof")
    margin_rank = rank_lookup(rows, "audit_scores.full_sensor_oof_margin")
    examples: list[dict[str, Any]] = []
    for row in sorted(harmful_rows, key=lambda item: v5_audit.num(item, "audit_scores.full_sensor_oof_margin"), reverse=True):
        candidate_id = str(row.get("candidate_id") or "")
        ghost = v5_audit.num(row, "frozen_feature_vector.v4.ghost_smear_score")
        free_space = v5_audit.num(row, "frozen_feature_vector.v4.free_space_violation_score")
        harm_head = v5_audit.num(row, "audit_scores.harmful_oof")
        tags: list[str] = []
        if harm_head <= 0.55:
            tags.append("harm_head_low")
        if ghost <= 0.35:
            tags.append("ghost_smear_low")
        if free_space <= 0.35:
            tags.append("free_space_low")
        if v5_audit.num(row, "v5_heuristic_scores.image_support_score") >= 0.45:
            tags.append("image_support_high")
        if v5_audit.num(row, "v5_heuristic_scores.pointcloud_support_score") >= 0.45:
            tags.append("pointcloud_support_high")
        if v5_audit.num(row, "v5_heuristic_scores.paired_delta_support_score") >= 0.45:
            tags.append("paired_delta_support_high")
        examples.append({
            "candidate_id": candidate_id,
            "sample_token": row.get("sample_token"),
            "R0_R5": {risk_id: (row.get("risk_labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
            "rank_by_full_sensor_margin": margin_rank.get(candidate_id),
            "rank_by_beneficial_oof": beneficial_rank.get(candidate_id),
            "rank_by_harmful_oof": harmful_rank.get(candidate_id),
            "beneficial_oof": round_float(v5_audit.num(row, "audit_scores.beneficial_oof")),
            "harmful_oof": round_float(harm_head),
            "full_sensor_oof_margin": round_float(v5_audit.num(row, "audit_scores.full_sensor_oof_margin")),
            "image_support_score": round_float(v5_audit.num(row, "v5_heuristic_scores.image_support_score")),
            "pointcloud_support_score": round_float(v5_audit.num(row, "v5_heuristic_scores.pointcloud_support_score")),
            "paired_delta_support_score": round_float(v5_audit.num(row, "v5_heuristic_scores.paired_delta_support_score")),
            "ghost_smear_score": round_float(ghost),
            "free_space_violation_score": round_float(free_space),
            "reason_tags": tags,
        })
    return examples


def top_positive_feature_values(audit: dict[str, Any], rows_by_label: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    top = (
        ((audit.get("model") or {}).get("beneficial_full_fit_summary") or {}).get("top_positive_weights")
        or []
    )[:12]
    result: list[dict[str, Any]] = []
    for item in top:
        feature = str(item.get("feature") or "")
        if not feature:
            continue
        path = f"frozen_feature_vector.{feature}"
        result.append({
            "feature": feature,
            "weight": item.get("weight"),
            "stats_by_R0_effect_in_gate": {
                label: stats([v5_audit.num(row, path) for row in rows_by_label[label]])
                for label in LABELS
            },
        })
    return result


def diagnosis(
    gate_counts: dict[str, int],
    harmful_examples: list[dict[str, Any]],
    no_risk_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    tag_counts = Counter(tag for item in harmful_examples for tag in item.get("reason_tags", []))
    no_risk_r1_r5_beneficial = [
        row for row in no_risk_rows
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in ["R1", "R5"])
    ]
    no_risk_secondary_harmful = [
        row for row in no_risk_rows
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in ["R1", "R2", "R3", "R4", "R5"])
    ]
    harmful_rows = gate_counts.get("harmful", 0)
    if harmful_rows:
        judgment = (
            "v5 positive scoring is rewarding visible sensor change, but the current harm head and 3D residual proxies "
            "do not reliably separate safe improvement from harmful change."
        )
    else:
        judgment = "no R0 harmful row entered the v5 strong sensor gate."
    return {
        "judgment": judgment,
        "harmful_reason_counts": dict(tag_counts),
        "no_risk_split": {
            "rows": len(no_risk_rows),
            "any_R1_R5_beneficial_rows": len(no_risk_r1_r5_beneficial),
            "any_secondary_harmful_rows": len(no_risk_secondary_harmful),
            "any_R1_R5_beneficial_fraction": round_float(len(no_risk_r1_r5_beneficial) / max(1, len(no_risk_rows))),
            "any_secondary_harmful_fraction": round_float(len(no_risk_secondary_harmful) / max(1, len(no_risk_rows))),
        },
        "status_note": "generate_stage9_v5_1_local_alignment_feature_cache",
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    audit = read_json(args.audit)
    if not audit.get("ready"):
        failures.append(f"v5 audit is not ready: {rel(args.audit)}")
    prediction_map = {
        str(item.get("candidate_id") or ""): item
        for item in audit.get("oof_predictions") or []
        if item.get("candidate_id")
    }
    if not prediction_map:
        failures.append("v5 audit has no out-of-fold predictions")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_rows(args.features, risk_labels, prediction_map)
    failures.extend(row_failures)
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if not rows:
        failures.append("no v5 rows joined with labels and predictions")

    gate_rows = v5_audit.strong_sensor_gate(rows) if rows else []
    grouped = group_by_r0(gate_rows)
    harmful_examples = inspect_harmful_rows(rows, grouped["harmful"]) if rows else []
    result = {
        "schema_version": "calibguard.stage9_v5_full_sensor_harmful_leakage_inspection.v1",
        "ready": bool(rows) and bool(gate_rows) and not failures,
        "stage": "Stage 9 v5 Full-Sensor Harmful Leakage Inspection",
        "claim_boundary": (
            "This is an offline leakage diagnosis for v5. Stage 5 labels and out-of-fold scores are used only "
            "after the pre-writeback feature cache has been generated; no Stage 10 policy is tuned here."
        ),
        "inputs": {
            "features": rel(args.features),
            "audit": rel(args.audit),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "audit_context": {
            "best_R0_beneficial_auc": (audit.get("target_readiness") or {}).get("best_R0_beneficial_auc"),
            "beneficial_before_first_harmful": (audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "strong_sensor_gate_label_counts": (audit.get("target_readiness") or {}).get(
                "strong_sensor_gate_label_counts"
            ),
            "ordinary_feasibility_unblocked": bool(audit.get("ordinary_feasibility_unblocked")),
        },
        "strong_sensor_gate": {
            "rows": len(gate_rows),
            "definition": "top-128 by v5 out-of-fold full-sensor margin after harmful and uncertainty caps; diagnostic only",
            "R0_effect_counts": label_counts(gate_rows),
            "risk_profile": risk_profile(gate_rows),
        },
        "harmful_leakage_examples": harmful_examples,
        "feature_contrast_table": feature_contrast(grouped),
        "beneficial_full_fit_top_positive_feature_values": top_positive_feature_values(audit, grouped),
        "diagnosis": diagnosis(label_counts(gate_rows), harmful_examples, grouped["no_risk_change"]),
        "stage10_unblocked": False,
        "state_marker": "generate_stage9_v5_1_local_alignment_feature_cache",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "ready": result["ready"],
        "strong_sensor_gate": result["strong_sensor_gate"]["R0_effect_counts"],
        "harmful_reason_counts": result["diagnosis"]["harmful_reason_counts"],
        "state_marker": result["state_marker"],
        "failures": failures,
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
