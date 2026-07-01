#!/usr/bin/env python3
"""Replay harmful leakage from v5/v5.1 with v5.2 dense risk evidence."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402
import audit_stage9_v5_2_dense_correspondence_alignment as dense_audit  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_DENSE_FEATURES = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl"
DEFAULT_DENSE_AUDIT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_alignment_audit.json"
DEFAULT_V5_FEATURES = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_V5_AUDIT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"
DEFAULT_V51_FEATURES = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl"
DEFAULT_V51_AUDIT = ROOT / "outputs" / "stage9_v5_1_local_alignment_and_harm_suppression_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_2_harmful_leakage_replay.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TOPK = 128


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-features", type=Path, default=DEFAULT_DENSE_FEATURES)
    parser.add_argument("--dense-audit", type=Path, default=DEFAULT_DENSE_AUDIT)
    parser.add_argument("--v5-features", type=Path, default=DEFAULT_V5_FEATURES)
    parser.add_argument("--v5-audit", type=Path, default=DEFAULT_V5_AUDIT)
    parser.add_argument("--v5-1-features", type=Path, default=DEFAULT_V51_FEATURES)
    parser.add_argument("--v5-1-audit", type=Path, default=DEFAULT_V51_AUDIT)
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


def load_feature_index(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("candidate_id") or ""): row
        for _, row in iter_jsonl(path)
        if row.get("candidate_id")
    } if path.exists() else {}


def prediction_index(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("candidate_id") or ""): row
        for row in audit.get("oof_predictions") or []
        if row.get("candidate_id")
    }


def v5_gate_harmful(v5_features: dict[str, dict[str, Any]], v5_predictions: dict[str, dict[str, Any]]) -> list[str]:
    rows: list[dict[str, Any]] = []
    for candidate_id, pred in v5_predictions.items():
        feat = v5_features.get(candidate_id)
        if not feat:
            continue
        row = {**feat, "audit_scores": {
            "harmful_oof": float(pred.get("harmful_oof") or 0.0),
            "full_sensor_oof_margin": float(pred.get("full_sensor_oof_margin") or 0.0),
        }, "R0_effect": pred.get("R0_effect")}
        if v5_audit.num(row, "audit_scores.harmful_oof") <= 0.55 and v5_audit.num(row, "v5_heuristic_scores.uncertainty_sensor_score") <= 0.88:
            rows.append(row)
    ranked = sorted(rows, key=lambda item: v5_audit.num(item, "audit_scores.full_sensor_oof_margin"), reverse=True)[:TOPK]
    return [str(row.get("candidate_id") or "") for row in ranked if row.get("R0_effect") == "harmful"]


def v51_gate_harmful(v51_features: dict[str, dict[str, Any]], v51_predictions: dict[str, dict[str, Any]]) -> list[str]:
    rows: list[dict[str, Any]] = []
    for candidate_id, pred in v51_predictions.items():
        feat = v51_features.get(candidate_id)
        if not feat:
            continue
        row = {**feat, "audit_scores": {
            "r0_harmful_oof": float(pred.get("r0_harmful_oof") or 0.0),
            "r4_pressure_oof": float(pred.get("r4_pressure_oof") or 0.0),
            "no_change_oof": float(pred.get("no_change_oof") or 0.0),
            "v5_1_accept_score": float(pred.get("v5_1_accept_score") or 0.0),
        }, "R0_effect": pred.get("R0_effect")}
        if (
            v5_audit.num(row, "audit_scores.r0_harmful_oof") <= 0.55
            and v5_audit.num(row, "audit_scores.r4_pressure_oof") <= 0.62
            and v5_audit.num(row, "audit_scores.no_change_oof") <= 0.94
            and v5_audit.num(row, "v5_1_heuristic_scores.local_uncertainty_score") <= 0.88
        ):
            rows.append(row)
    ranked = sorted(rows, key=lambda item: v5_audit.num(item, "audit_scores.v5_1_accept_score"), reverse=True)[:TOPK]
    return [str(row.get("candidate_id") or "") for row in ranked if row.get("R0_effect") == "harmful"]


def dense_tags(row: dict[str, Any], pred: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    if v5_audit.num(row, "v5_2_heuristic_scores.free_space_crossing_score") >= 0.30:
        tags.append("free_space_crossing")
    if v5_audit.num(row, "v5_2_heuristic_scores.target_damage_score") >= 0.30:
        tags.append("target_damage_transition")
    if v5_audit.num(row, "v5_2_heuristic_scores.depth_conflict_score") >= 0.58:
        tags.append("depth_order_conflict")
    if v5_audit.num(row, "frozen_feature_vector.dense.transition.target_to_background_rate") >= 0.015:
        tags.append("target_to_background")
    if v5_audit.num(row, "frozen_feature_vector.dense.transition.object_to_free_rate") >= 0.015:
        tags.append("object_to_free_space")
    if v5_audit.num(row, "frozen_feature_vector.dense.risk.dense_risk_p95") >= 0.28:
        tags.append("high_tail_dense_risk")
    if v5_audit.num(pred, "r0_harmful_oof") >= 0.55:
        tags.append("dense_harmful_head_high")
    return tags


def inspect_ids(ids: list[str], dense_features: dict[str, dict[str, Any]], dense_predictions: dict[str, dict[str, Any]], risk_labels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for candidate_id in ids:
        row = dense_features.get(candidate_id)
        pred = dense_predictions.get(candidate_id, {})
        label = risk_labels.get(candidate_id, {})
        if not row:
            examples.append({"candidate_id": candidate_id, "available_in_dense_cache": False})
            continue
        tags = dense_tags(row, pred)
        examples.append({
            "candidate_id": candidate_id,
            "sample_token": row.get("sample_token"),
            "available_in_dense_cache": True,
            "R0_R5": {risk_id: (label.get("labels_by_id") or {}).get(risk_id) for risk_id in RISK_IDS},
            "dense_risk_tags": tags,
            "dense_explains_harmful_leakage": bool(tags),
            "positive_dense_margin_score": row.get("v5_2_heuristic_scores", {}).get("positive_dense_margin_score"),
            "free_space_crossing_score": row.get("v5_2_heuristic_scores", {}).get("free_space_crossing_score"),
            "target_damage_score": row.get("v5_2_heuristic_scores", {}).get("target_damage_score"),
            "depth_conflict_score": row.get("v5_2_heuristic_scores", {}).get("depth_conflict_score"),
            "temporal_dense_consistency_score": row.get("v5_2_heuristic_scores", {}).get("temporal_dense_consistency_score"),
            "r0_harmful_oof": pred.get("r0_harmful_oof"),
            "dense_accept_score": pred.get("dense_accept_score"),
        })
    return examples


def summarize(examples: list[dict[str, Any]]) -> dict[str, Any]:
    available = [row for row in examples if row.get("available_in_dense_cache")]
    explained = [row for row in available if row.get("dense_explains_harmful_leakage")]
    tag_counts: dict[str, int] = {}
    for row in explained:
        for tag in row.get("dense_risk_tags") or []:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    return {
        "leaked_harmful_count": len(examples),
        "available_in_dense_cache": len(available),
        "dense_explained_count": len(explained),
        "dense_explained_fraction": round_float(len(explained) / max(1, len(available))),
        "tag_counts": dict(sorted(tag_counts.items())),
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    risk_labels, _, _ = rwise.load_risk_labels(args.labels)
    dense_features = load_feature_index(args.dense_features)
    dense = read_json(args.dense_audit)
    if not dense.get("ready"):
        failures.append(f"dense audit is not ready: {rel(args.dense_audit)}")
    dense_predictions = prediction_index(dense)
    v5_features = load_feature_index(args.v5_features)
    v51_features = load_feature_index(args.v5_1_features)
    v5 = read_json(args.v5_audit)
    v51 = read_json(args.v5_1_audit)
    v5_ids = v5_gate_harmful(v5_features, prediction_index(v5))
    v51_ids = v51_gate_harmful(v51_features, prediction_index(v51))
    union_ids = sorted(set(v5_ids) | set(v51_ids))
    v5_examples = inspect_ids(v5_ids, dense_features, dense_predictions, risk_labels)
    v51_examples = inspect_ids(v51_ids, dense_features, dense_predictions, risk_labels)
    union_examples = inspect_ids(union_ids, dense_features, dense_predictions, risk_labels)
    result = {
        "schema_version": "calibguard.stage9_v5_2_harmful_leakage_replay.v1",
        "ready": bool(dense_features) and not failures,
        "stage": "Stage 9 v5.2 Harmful Leakage Replay",
        "claim_boundary": (
            "This replay uses Stage 5 labels only after v5/v5.1/v5.2 evidence caches and audits exist. It diagnoses "
            "whether dense pre-writeback risk signals explain harmful rows that earlier gates admitted."
        ),
        "inputs": {
            "dense_features": rel(args.dense_features),
            "dense_audit": rel(args.dense_audit),
            "v5_features": rel(args.v5_features),
            "v5_audit": rel(args.v5_audit),
            "v5_1_features": rel(args.v5_1_features),
            "v5_1_audit": rel(args.v5_1_audit),
            "labels": rel(args.labels),
        },
        "v5_leaked_harmful_ids": v5_ids,
        "v5_1_leaked_harmful_ids": v51_ids,
        "summary": {
            "v5": summarize(v5_examples),
            "v5_1": summarize(v51_examples),
            "union": summarize(union_examples),
        },
        "examples": {
            "v5": v5_examples,
            "v5_1": v51_examples,
            "union": union_examples,
        },
        "state_marker": "audit_stage9_v5_2_safe_dense_gate" if not failures else "fix_dense_alignment_audit_before_replay",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "v5_leaked_harmful": len(v5_ids),
                "v5_1_leaked_harmful": len(v51_ids),
                "union_explained_fraction": result["summary"]["union"]["dense_explained_fraction"],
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
