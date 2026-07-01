#!/usr/bin/env python3
"""Audit a transparent Stage 9 v5.2 safe dense gate without training."""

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


DEFAULT_FEATURES = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl"
DEFAULT_DENSE_AUDIT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_alignment_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_2_safe_dense_gate_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TOPK = 128
TARGETS = {
    "beneficial_min": 11,
    "beneficial_preferred": 16,
    "harmful_max": 3,
    "no_risk_max": 100,
    "beneficial_before_first_harmful_min": 5,
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--dense-audit", type=Path, default=DEFAULT_DENSE_AUDIT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--topk", type=int, default=TOPK)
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


def load_rows(path: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    missing = 0
    if not path.exists():
        return rows, missing
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        label_info = risk_labels.get(candidate_id)
        if not label_info:
            missing += 1
            continue
        item = dict(row)
        item["risk_labels_by_id"] = dict(label_info["labels_by_id"])
        item["risk_deltas_by_id"] = dict(label_info["deltas_by_id"])
        rows.append(item)
    return rows, missing


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def safe_gate_score(row: dict[str, Any]) -> float:
    positive = v5_audit.num(row, "v5_2_heuristic_scores.positive_dense_margin_score")
    temporal = v5_audit.num(row, "v5_2_heuristic_scores.temporal_dense_consistency_score")
    free = v5_audit.num(row, "v5_2_heuristic_scores.free_space_crossing_score")
    damage = v5_audit.num(row, "v5_2_heuristic_scores.target_damage_score")
    depth = v5_audit.num(row, "v5_2_heuristic_scores.depth_conflict_score")
    uncertainty = v5_audit.num(row, "v5_2_heuristic_scores.dense_uncertainty_score")
    no_change = 1.0 - min(1.0, abs(v5_audit.num(row, "frozen_feature_vector.dense.score.margin_mean")) * 8.0)
    return positive + 0.20 * temporal - 0.86 * free - 0.72 * damage - 0.35 * depth - 0.18 * uncertainty - 0.12 * no_change


def eligible(row: dict[str, Any]) -> bool:
    return (
        v5_audit.num(row, "v5_2_heuristic_scores.positive_dense_margin_score") >= 0.02
        and v5_audit.num(row, "v5_2_heuristic_scores.free_space_crossing_score") <= 0.62
        and v5_audit.num(row, "v5_2_heuristic_scores.target_damage_score") <= 0.58
        and v5_audit.num(row, "v5_2_heuristic_scores.depth_conflict_score") <= 0.88
        and v5_audit.num(row, "v5_2_heuristic_scores.temporal_dense_consistency_score") >= 0.30
        and v5_audit.num(row, "v5_2_heuristic_scores.dense_uncertainty_score") <= 0.92
    )


def ranking_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=safe_gate_score, reverse=True)
    beneficial_before = 0
    no_risk_before = 0
    first_harmful_rank: int | None = None
    for rank, row in enumerate(ranked, start=1):
        effect = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if effect == "harmful":
            first_harmful_rank = rank
            break
        if effect == "beneficial":
            beneficial_before += 1
        elif effect == "no_risk_change":
            no_risk_before += 1
    return {
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top50_label_counts": label_counts(ranked[:50]),
        "top_examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_effect": (row.get("risk_labels_by_id") or {}).get("R0"),
                "safe_dense_gate_score": round_float(safe_gate_score(row)),
                "positive_dense_margin": row.get("v5_2_heuristic_scores", {}).get("positive_dense_margin_score"),
                "free_space_crossing": row.get("v5_2_heuristic_scores", {}).get("free_space_crossing_score"),
                "target_damage": row.get("v5_2_heuristic_scores", {}).get("target_damage_score"),
                "depth_conflict": row.get("v5_2_heuristic_scores", {}).get("depth_conflict_score"),
            }
            for row in ranked[:8]
        ],
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    dense_audit = read_json(args.dense_audit)
    if not dense_audit.get("ready"):
        failures.append(f"dense alignment audit is not ready: {rel(args.dense_audit)}")
    risk_labels, _, label_rows = rwise.load_risk_labels(args.labels)
    rows, missing = load_rows(args.features, risk_labels)
    if not rows:
        failures.append(f"no dense feature rows available: {rel(args.features)}")
    candidates = [row for row in rows if eligible(row)]
    ranked_gate = sorted(candidates, key=safe_gate_score, reverse=True)[: max(1, int(args.topk))]
    gate_counts = label_counts(ranked_gate)
    ranking = ranking_summary(rows)
    targets_met = {
        "beneficial_min_met": gate_counts.get("beneficial", 0) >= TARGETS["beneficial_min"],
        "beneficial_preferred_met": gate_counts.get("beneficial", 0) >= TARGETS["beneficial_preferred"],
        "harmful_met": gate_counts.get("harmful", 0) <= TARGETS["harmful_max"],
        "no_risk_met": gate_counts.get("no_risk_change", 0) < TARGETS["no_risk_max"],
        "first_harmful_met": int(ranking.get("beneficial_before_first_harmful") or 0) >= TARGETS[
            "beneficial_before_first_harmful_min"
        ],
    }
    first_round_target_met = all(targets_met[key] for key in ["beneficial_min_met", "harmful_met", "no_risk_met", "first_harmful_met"])
    result = {
        "schema_version": "calibguard.stage9_v5_2_safe_dense_gate_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.2 Safe Dense Gate Audit",
        "claim_boundary": (
            "This is a transparent diagnostic gate over pre-writeback dense correspondence evidence. Stage 5 labels are "
            "joined only after scoring to count beneficial/harmful/no-risk outcomes; this is not a deployed Stage 10 policy."
        ),
        "inputs": {
            "features": rel(args.features),
            "dense_audit": rel(args.dense_audit),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing,
        "gate_definition": {
            "score": "positive_dense_margin + temporal_consistency - free_space_crossing - target_damage - depth_conflict - uncertainty - no_change_pressure",
            "eligible_caps": {
                "positive_dense_margin_min": 0.02,
                "free_space_crossing_max": 0.62,
                "target_damage_max": 0.58,
                "depth_conflict_max": 0.88,
                "temporal_dense_consistency_min": 0.30,
                "dense_uncertainty_max": 0.92,
            },
            "topk": int(args.topk),
        },
        "eligible_rows": len(candidates),
        "safe_dense_gate": {
            "rows": len(ranked_gate),
            "R0_effect_counts": gate_counts,
            "risk_profile": risk_profile(ranked_gate),
        },
        "zero_harm_ranking": ranking,
        "targets": TARGETS,
        "targets_met": targets_met,
        "first_round_target_met": first_round_target_met,
        "stage10_unblocked": False,
        "state_marker": (
            "inspect_stage9_v5_2_dense_positive_cluster_before_full_68298"
            if first_round_target_met
            else "inspect_dense_compression_loss_before_token_set_aggregator"
        ),
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "eligible_rows": len(candidates),
                "safe_dense_gate_counts": gate_counts,
                "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
                "first_round_target_met": first_round_target_met,
                "state_marker": result["state_marker"],
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
