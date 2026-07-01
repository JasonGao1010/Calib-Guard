#!/usr/bin/env python3
"""Inspect missed R0-beneficial visibility before multi-camera expansion."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_v5_4_safe_positive_token_scoring as v54  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
DEFAULT_TOPK_AUDIT = ROOT / "outputs" / "stage9_v5_3_topk_risk_veto_aggregator_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_V5_FEATURES = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_V5_AUDIT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"
DEFAULT_V52_AUDIT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_alignment_audit.json"
DEFAULT_V54_AUDIT = ROOT / "outputs" / "stage9_v5_4_veto_preserving_gate_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_5_beneficial_visibility_attribution.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--topk-audit", type=Path, default=DEFAULT_TOPK_AUDIT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--stage9-v5", type=Path, default=DEFAULT_V5_FEATURES)
    parser.add_argument("--v5-audit", type=Path, default=DEFAULT_V5_AUDIT)
    parser.add_argument("--v5-2-audit", type=Path, default=DEFAULT_V52_AUDIT)
    parser.add_argument("--v5-4-audit", type=Path, default=DEFAULT_V54_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--topk-risk", type=int, default=16)
    parser.add_argument("--topk-positive", type=int, default=24)
    parser.add_argument("--gate-topk", type=int, default=128)
    parser.add_argument("--cluster-radius-px", type=float, default=48.0)
    parser.add_argument("--min-positive-score", type=float, default=0.018)
    parser.add_argument("--min-dense-margin", type=float, default=0.025)
    parser.add_argument("--max-token-risk", type=float, default=0.16)
    parser.add_argument("--max-free-pressure", type=float, default=0.18)
    parser.add_argument("--max-depth-conflict", type=float, default=0.08)
    parser.add_argument("--fixed-cluster-threshold", type=float, default=0.18)
    parser.add_argument("--fixed-veto-threshold", type=float, default=0.58)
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


def load_index(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id") or ""): row for _, row in iter_jsonl(path)} if path.exists() else {}


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p25": None, "p75": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p25": round_float(float(np.quantile(arr, 0.25))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
    }


def label(row: dict[str, Any]) -> str:
    return str((row.get("risk_labels_by_id") or {}).get("R0") or "")


def top_v5_early_beneficial_ids(path: Path) -> set[str]:
    payload = read_json(path)
    predictions = list(payload.get("oof_predictions") or [])
    predictions.sort(key=lambda row: float(row.get("full_sensor_oof_margin") or 0.0), reverse=True)
    selected: set[str] = set()
    for row in predictions:
        effect = str(row.get("R0_effect") or "")
        if effect == "harmful":
            break
        if effect == "beneficial":
            selected.add(str(row.get("candidate_id") or ""))
    return selected


def top_v52_accepted_beneficial_ids(path: Path, topk: int) -> set[str]:
    payload = read_json(path)
    predictions = list(payload.get("oof_predictions") or [])
    predictions.sort(key=lambda row: float(row.get("dense_accept_score") or 0.0), reverse=True)
    return {
        str(row.get("candidate_id") or "")
        for row in predictions[:topk]
        if str(row.get("R0_effect") or "") == "beneficial"
    }


def safe_rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / max(1.0, float(denominator))


def token_visibility(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    token_set = row.get("dense_token_set") or {}
    tokens = list(token_set.get("tokens") or [])
    scores = row.get("v5_4_safe_positive_scores") or {}
    positive_transition = 0
    low_risk_positive = 0
    safe_positive = 0
    support_tokens = 0
    target_tokens = 0
    risk_tokens = 0
    positive_scores: list[float] = []
    dense_margins: list[float] = []
    dense_risks: list[float] = []
    transitions = Counter()
    for token in tokens:
        components = v54.token_components(token, args)
        positive_transition += int(bool(components["positive_transition"]))
        low_risk_positive += int(bool(components["positive_transition"] and components["low_risk_token"]))
        safe_positive += int(bool(components["safe_positive"]))
        groups = {str(token.get("current_group") or ""), str(token.get("candidate_group") or "")}
        support_tokens += int(bool(groups & {"target", "structure"}))
        target_tokens += int("target" in groups)
        risk_tokens += int(float(token.get("dense_risk") or 0.0) > 0.30)
        positive_scores.append(float(token.get("positive_score") or 0.0))
        dense_margins.append(float(token.get("dense_margin") or 0.0))
        dense_risks.append(float(token.get("dense_risk") or 0.0))
        transitions[f"{token.get('current_group')}_to_{token.get('candidate_group')}"] += 1
    token_count = int(token_set.get("token_count") or len(tokens))
    shared_points = int(token_set.get("source_shared_projected_points") or 0)
    front_visible = (
        shared_points >= 700
        and token_count >= 250
        and (
            float(scores.get("best_safe_positive_cluster_score") or 0.0) >= 0.18
            or safe_rate(positive_transition, token_count) >= 0.025
            or safe_rate(support_tokens, token_count) >= 0.08
        )
    )
    front_scoring_available = (
        float(scores.get("best_safe_positive_cluster_score") or 0.0) >= 0.18
        and float(scores.get("topk_risk_veto_score") or 0.0) <= 0.58
    )
    return {
        "shared_projected_points": shared_points,
        "token_count": token_count,
        "token_to_shared_rate": round_float(safe_rate(token_count, shared_points)),
        "support_token_rate": round_float(safe_rate(support_tokens, token_count)),
        "target_token_rate": round_float(safe_rate(target_tokens, token_count)),
        "positive_transition_rate": round_float(safe_rate(positive_transition, token_count)),
        "low_risk_positive_transition_rate": round_float(safe_rate(low_risk_positive, token_count)),
        "safe_positive_token_rate": round_float(safe_rate(safe_positive, token_count)),
        "risk_token_rate": round_float(safe_rate(risk_tokens, token_count)),
        "positive_score_p95": round_float(float(np.quantile(positive_scores, 0.95)) if positive_scores else 0.0),
        "dense_margin_p95": round_float(float(np.quantile(dense_margins, 0.95)) if dense_margins else 0.0),
        "dense_risk_p95": round_float(float(np.quantile(dense_risks, 0.95)) if dense_risks else 0.0),
        "safe_cluster_score": round_float(float(scores.get("best_safe_positive_cluster_score") or 0.0)),
        "safe_accept_score": round_float(float(scores.get("safe_positive_accept_score") or 0.0)),
        "risk_veto_score": round_float(float(scores.get("topk_risk_veto_score") or 0.0)),
        "safe_positive_token_count": int(scores.get("safe_positive_token_count") or 0),
        "front_visible": bool(front_visible),
        "front_scoring_available": bool(front_scoring_available),
        "top_transitions": [{"transition": key, "count": int(value)} for key, value in transitions.most_common(6)],
    }


def bev_visibility(v5_row: dict[str, Any] | None) -> dict[str, Any]:
    row = v5_row or {}
    vector = row.get("frozen_feature_vector") or {}
    scores = row.get("v5_heuristic_scores") or {}
    get = lambda key: float(vector.get(key) or scores.get(key) or 0.0)
    candidate_target_points = get("v4.candidate_target_points")
    candidate_support_sweeps = get("v4.candidate_support_sweeps")
    pointcloud_support = float(scores.get("pointcloud_support_score") or vector.get("v5_2.inherited.v5_pointcloud_support_score") or 0.0)
    raw_3d_positive = get("v4.raw_3d_positive_score")
    occupancy = get("v4.occupancy_consistency_score")
    cluster = get("v4.cluster_compactness_score")
    ghost = get("v4.ghost_smear_score")
    free = get("v4.free_space_violation_score")
    temporal_delta = get("v4.temporal_stability_delta_score")
    bev_positive = max(pointcloud_support, raw_3d_positive, occupancy, cluster)
    bev_risk = max(ghost, free)
    bev_strong = (
        pointcloud_support >= 0.45
        or raw_3d_positive >= 0.38
        or candidate_target_points >= 10
        or candidate_support_sweeps >= 6
    )
    return {
        "pointcloud_support_score": round_float(pointcloud_support),
        "raw_3d_positive_score": round_float(raw_3d_positive),
        "occupancy_consistency_score": round_float(occupancy),
        "cluster_compactness_score": round_float(cluster),
        "candidate_target_points": round_float(candidate_target_points),
        "candidate_support_sweeps": round_float(candidate_support_sweeps),
        "temporal_stability_delta_score": round_float(temporal_delta),
        "ghost_smear_score": round_float(ghost),
        "free_space_violation_score": round_float(free),
        "bev_positive_proxy": round_float(bev_positive),
        "bev_risk_proxy": round_float(bev_risk),
        "bev_visible": bool(bev_strong),
    }


def bucket(front: dict[str, Any], bev: dict[str, Any]) -> str:
    if front["front_visible"] and bev["bev_visible"]:
        return "front_visible_and_bev_visible"
    if front["front_visible"] and not bev["bev_visible"]:
        return "front_visible_bev_weak"
    if not front["front_visible"] and bev["bev_visible"]:
        return "front_weak_bev_visible"
    return "front_weak_and_bev_weak"


def group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0}
    keys = [
        "front.shared_projected_points",
        "front.token_count",
        "front.support_token_rate",
        "front.positive_transition_rate",
        "front.safe_cluster_score",
        "front.risk_veto_score",
        "bev.pointcloud_support_score",
        "bev.raw_3d_positive_score",
        "bev.candidate_target_points",
        "bev.candidate_support_sweeps",
        "bev.bev_positive_proxy",
        "bev.bev_risk_proxy",
    ]
    stats = {}
    for key in keys:
        section, name = key.split(".", 1)
        stats[key] = value_stats([float((row.get(section) or {}).get(name) or 0.0) for row in rows])
    counts = Counter(str(row.get("visibility_bucket") or "") for row in rows)
    return {
        "rows": len(rows),
        "visibility_bucket_counts": dict(counts),
        "front_visible_fraction": round_float(sum(1 for row in rows if row["front"]["front_visible"]) / len(rows)),
        "bev_visible_fraction": round_float(sum(1 for row in rows if row["bev"]["bev_visible"]) / len(rows)),
        "stats": stats,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    for name, path in [
        ("v5.3 dataset report", args.dataset_report),
        ("v5.3 top-k audit", args.topk_audit),
        ("v5 audit", args.v5_audit),
        ("v5.2 audit", args.v5_2_audit),
        ("v5.4 audit", args.v5_4_audit),
    ]:
        payload = read_json(path)
        if not payload.get("ready"):
            failures.append(f"{name} is not ready: {rel(path)}")
    rows, row_failures, missing_labels, missing_risks, label_rows = v54.load_scored_rows(args)
    failures.extend(row_failures)
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if missing_labels:
        failures.append(f"missing R0 labels for {missing_labels} v5.3 rows")
    if not rows:
        failures.append("no rows joined for v5.5 attribution")
    v5_index = load_index(args.stage9_v5)
    if not v5_index:
        failures.append(f"missing v5 feature index: {rel(args.stage9_v5)}")

    fixed_gate = v54.gate(rows, args.fixed_cluster_threshold, args.fixed_veto_threshold, args.gate_topk) if rows else []
    all_beneficial_ids = {str(row.get("candidate_id") or "") for row in rows if label(row) == "beneficial"}
    v54_fixed_beneficial_ids = {str(row.get("candidate_id") or "") for row in fixed_gate if label(row) == "beneficial"}
    v5_early_beneficial_ids = top_v5_early_beneficial_ids(args.v5_audit)
    v52_accepted_beneficial_ids = top_v52_accepted_beneficial_ids(args.v5_2_audit, args.gate_topk)
    rescued_like_ids = v54_fixed_beneficial_ids | v5_early_beneficial_ids | v52_accepted_beneficial_ids
    missed_ids = all_beneficial_ids - rescued_like_ids

    groups = {
        "missed_by_v5_v5_2_v5_4_R0_beneficial": missed_ids,
        "v5_early_before_first_harmful_beneficial": v5_early_beneficial_ids & all_beneficial_ids,
        "v5_4_fixed_gate_beneficial": v54_fixed_beneficial_ids,
    }
    row_by_id = {str(row.get("candidate_id") or ""): row for row in rows}
    attribution_rows: list[dict[str, Any]] = []
    for group_name, ids in groups.items():
        for candidate_id in sorted(ids):
            row = row_by_id.get(candidate_id)
            if row is None:
                continue
            front = token_visibility(row, args)
            bev = bev_visibility(v5_index.get(candidate_id))
            attribution_rows.append(
                {
                    "candidate_id": candidate_id,
                    "sample_token": row.get("sample_token"),
                    "group": group_name,
                    "R0_effect": label(row),
                    "front": front,
                    "bev": bev,
                    "visibility_bucket": bucket(front, bev),
                }
            )

    group_summaries = {
        name: group_stats([row for row in attribution_rows if row.get("group") == name])
        for name in groups
    }
    missed_rows = [row for row in attribution_rows if row.get("group") == "missed_by_v5_v5_2_v5_4_R0_beneficial"]
    missed_bucket_counts = Counter(row["visibility_bucket"] for row in missed_rows)
    missed_front_weak_bev_visible_fraction = (
        missed_bucket_counts.get("front_weak_bev_visible", 0) / max(1, len(missed_rows))
    )
    if missed_front_weak_bev_visible_fraction >= 0.25:
        decision = "full_pointcloud_or_bev_token_evidence_should_be_tested_before_more_cam_front_scoring"
    elif missed_bucket_counts.get("front_visible_bev_weak", 0) >= missed_bucket_counts.get("front_weak_bev_visible", 0):
        decision = "cam_front_scoring_remains_plausible_but_needs_non_shallow_positive_structure"
    else:
        decision = "visibility_is_mixed_need_multicam_probe_before_model_change"

    result = {
        "schema_version": "calibguard.stage9_v5_5_beneficial_visibility_attribution.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.5 Beneficial Visibility Attribution Before Multicam",
        "claim_boundary": (
            "This is an offline attribution audit. Stage 5 R0 labels are joined only after v5.3/v5.4 pre-writeback "
            "scores are computed. It does not start DeepSets, Stage 10, or a multi-camera model."
        ),
        "inputs": {
            "dataset": rel(args.dataset),
            "dataset_report": rel(args.dataset_report),
            "topk_audit": rel(args.topk_audit),
            "stage9_v5": rel(args.stage9_v5),
            "v5_audit": rel(args.v5_audit),
            "v5_2_audit": rel(args.v5_2_audit),
            "v5_4_audit": rel(args.v5_4_audit),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "R0_beneficial_rows": len(all_beneficial_ids),
        "comparison_groups": {
            "missed_by_v5_v5_2_v5_4_R0_beneficial": len(missed_ids),
            "v5_early_before_first_harmful_beneficial": len(v5_early_beneficial_ids & all_beneficial_ids),
            "v5_2_top_accept_beneficial_used_for_missed_filter": len(v52_accepted_beneficial_ids & all_beneficial_ids),
            "v5_4_fixed_gate_beneficial": len(v54_fixed_beneficial_ids),
        },
        "group_summaries": group_summaries,
        "missed_beneficial_visibility_judgment": {
            "bucket_counts": dict(missed_bucket_counts),
            "front_weak_bev_visible_fraction": round_float(missed_front_weak_bev_visible_fraction),
            "decision": decision,
            "stage10_unblocked": False,
            "deepsets_preconditions_met": False,
        },
        "attribution_rows": attribution_rows,
        "state_marker": "audit_stage9_v5_5_front_vs_bev_visibility_gap",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "R0_beneficial_rows": len(all_beneficial_ids),
                "comparison_groups": result["comparison_groups"],
                "missed_bucket_counts": dict(missed_bucket_counts),
                "decision": decision,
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
