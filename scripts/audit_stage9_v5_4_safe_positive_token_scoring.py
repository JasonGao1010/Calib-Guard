#!/usr/bin/env python3
"""Audit Stage 9 v5.4 safe-positive token scoring before DeepSets."""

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

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402
import audit_stage9_v5_3_topk_risk_veto_aggregator as topk_audit  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
DEFAULT_TOPK_AUDIT = ROOT / "outputs" / "stage9_v5_3_topk_risk_veto_aggregator_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_4_safe_positive_token_scoring_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
OBJECT_GROUPS = {"target", "structure"}
TARGETS = {
    "R0_beneficial_auc_min": 0.62,
    "beneficial_before_first_harmful_min": 5,
    "fixed_gate_beneficial_min": 8,
    "fixed_gate_harmful_max": 3,
    "fixed_gate_no_risk_max": 90,
    "best_gate_beneficial_min": 11,
    "best_gate_harmful_max": 3,
}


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


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def round_tree(value: Any) -> Any:
    if isinstance(value, float):
        return round_float(value)
    if isinstance(value, dict):
        return {key: round_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_tree(item) for item in value]
    return value


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def token_num(token: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = token.get(key, default)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def token_group(token: dict[str, Any], key: str) -> str:
    return str(token.get(key) or "other")


def token_uv(token: dict[str, Any]) -> tuple[float, float] | None:
    uv = token.get("candidate_uv") or token.get("current_uv")
    if not isinstance(uv, list) or len(uv) != 2:
        return None
    return float(uv[0]), float(uv[1])


def transition_key(token: dict[str, Any]) -> str:
    return f"{token_group(token, 'current_group')}_to_{token_group(token, 'candidate_group')}"


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "mean": None, "median": None, "p75": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round_float(float(np.mean(arr))),
        "median": round_float(float(np.median(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "max": round_float(float(np.max(arr))),
    }


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def token_components(token: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    dense_margin = max(0.0, token_num(token, "dense_margin"))
    positive_score = max(0.0, token_num(token, "positive_score"))
    target_gain = max(0.0, token_num(token, "target_core_margin")) + 0.60 * max(
        0.0, token_num(token, "target_distance_margin")
    )
    support_gain = max(0.0, token_num(token, "support_margin")) + 0.60 * max(
        0.0, token_num(token, "support_distance_margin")
    )
    edge_gain = max(0.0, token_num(token, "edge_margin")) + 0.50 * max(
        0.0, token_num(token, "confidence_margin")
    )
    dense_risk = max(0.0, token_num(token, "dense_risk"))
    free_pressure = max(0.0, token_num(token, "free_space_margin")) + 0.50 * max(
        0.0, token_num(token, "free_distance_margin")
    )
    depth_conflict = max(0.0, token_num(token, "depth_conflict_delta"))
    displacement_px = token_num(token, "displacement_px")
    current_group = token_group(token, "current_group")
    candidate_group = token_group(token, "candidate_group")
    object_to_free = current_group in OBJECT_GROUPS and candidate_group == "free_space"
    target_to_background = current_group == "target" and candidate_group not in OBJECT_GROUPS
    uncertain_target = candidate_group == "uncertain" or current_group == "uncertain"
    high_change_neutral = displacement_px > 60.0 and positive_score < 0.04 and dense_margin < 0.04
    positive_transition = (
        (dense_margin >= args.min_dense_margin or positive_score >= args.min_positive_score)
        and (target_gain + support_gain + edge_gain) >= 0.015
        and candidate_group != "free_space"
        and not uncertain_target
    )
    low_risk_token = (
        dense_risk <= args.max_token_risk
        and free_pressure <= args.max_free_pressure
        and depth_conflict <= args.max_depth_conflict
        and not object_to_free
        and not target_to_background
        and not high_change_neutral
    )
    safe_positive = positive_transition and low_risk_token
    token_score = 0.0
    if safe_positive:
        token_score = clip01(
            0.26 * min(1.0, positive_score / 0.18)
            + 0.22 * min(1.0, dense_margin / 0.15)
            + 0.18 * min(1.0, target_gain / 0.20)
            + 0.16 * min(1.0, support_gain / 0.20)
            + 0.08 * min(1.0, edge_gain / 0.18)
            + 0.10 * (1.0 - min(1.0, dense_risk / max(1e-9, args.max_token_risk)))
        )
    return {
        "safe_positive": bool(safe_positive),
        "token_score": token_score,
        "positive_transition": bool(positive_transition),
        "low_risk_token": bool(low_risk_token),
        "target_gain": target_gain,
        "support_gain": support_gain,
        "edge_gain": edge_gain,
        "dense_margin": dense_margin,
        "positive_score": positive_score,
        "dense_risk": dense_risk,
        "free_pressure": free_pressure,
        "depth_conflict": depth_conflict,
        "object_to_free": bool(object_to_free),
        "target_to_background": bool(target_to_background),
        "high_change_neutral": bool(high_change_neutral),
        "transition": f"{current_group}_to_{candidate_group}",
    }


def safe_positive_tokens(row: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for token in (row.get("dense_token_set") or {}).get("tokens") or []:
        components = token_components(token, args)
        if not components["safe_positive"] or token_uv(token) is None:
            continue
        item = dict(token)
        item["safe_positive_components"] = components
        scored.append(item)
    scored.sort(key=lambda token: token["safe_positive_components"]["token_score"], reverse=True)
    return scored


def cluster_tokens(tokens: list[dict[str, Any]], radius_px: float) -> list[list[dict[str, Any]]]:
    clusters: list[list[dict[str, Any]]] = []
    for token in tokens:
        uv = token_uv(token)
        if uv is None:
            continue
        signature = transition_key(token)
        best_index: int | None = None
        best_distance = float("inf")
        for index, cluster in enumerate(clusters):
            if transition_key(cluster[0]) != signature:
                continue
            points = [token_uv(item) for item in cluster]
            points = [point for point in points if point is not None]
            if not points:
                continue
            cx = float(np.mean([point[0] for point in points]))
            cy = float(np.mean([point[1] for point in points]))
            distance = math.hypot(uv[0] - cx, uv[1] - cy)
            if distance <= radius_px and distance < best_distance:
                best_index = index
                best_distance = distance
        if best_index is None:
            clusters.append([token])
        else:
            clusters[best_index].append(token)
    return clusters


def cluster_summary(cluster: list[dict[str, Any]], used_sweeps: float) -> dict[str, Any]:
    components = [token["safe_positive_components"] for token in cluster]
    scores = [float(item["token_score"]) for item in components]
    risks = [float(item["dense_risk"]) for item in components]
    free_pressures = [float(item["free_pressure"]) for item in components]
    positive_scores = [float(item["positive_score"]) for item in components]
    sweeps = {int(token_num(token, "sweep_id")) for token in cluster}
    points = [token_uv(token) for token in cluster]
    points = [point for point in points if point is not None]
    if points:
        cx = float(np.mean([point[0] for point in points]))
        cy = float(np.mean([point[1] for point in points]))
        radius = max(math.hypot(point[0] - cx, point[1] - cy) for point in points)
    else:
        radius = 0.0
    mass = float(sum(scores))
    max_score = max(scores) if scores else 0.0
    sweep_fraction = len(sweeps) / max(1.0, used_sweeps)
    compactness = 1.0 - min(1.0, radius / 96.0)
    mean_risk = mean(risks)
    mean_free = mean(free_pressures)
    temporally_supported = len(sweeps) >= 2 or sweep_fraction >= 0.20
    cluster_score = clip01(
        0.30 * min(1.0, mass / 4.0)
        + 0.18 * min(1.0, max_score / 0.60)
        + 0.16 * min(1.0, len(cluster) / 20.0)
        + 0.16 * sweep_fraction
        + 0.10 * compactness
        + 0.10 * min(1.0, mean(positive_scores) / 0.18)
        - 0.10 * min(1.0, mean_risk / 0.16)
        - 0.06 * min(1.0, mean_free / 0.18)
    )
    if not temporally_supported:
        cluster_score *= 0.82
    return {
        "transition": transition_key(cluster[0]) if cluster else "empty",
        "token_count": len(cluster),
        "safe_positive_mass": mass,
        "max_token_score": max_score,
        "mean_token_score": mean(scores),
        "mean_risk": mean_risk,
        "mean_free_pressure": mean_free,
        "sweep_count": len(sweeps),
        "sweep_fraction": sweep_fraction,
        "temporally_supported": bool(temporally_supported),
        "radius_px": radius,
        "compactness": compactness,
        "cluster_score": cluster_score,
    }


def row_pressure_summary(row: dict[str, Any], args: argparse.Namespace) -> dict[str, float]:
    tokens = (row.get("dense_token_set") or {}).get("tokens") or []
    if not tokens:
        return {"high_change_neutral_rate": 0.0, "secondary_risk_rate": 0.0}
    positive_tokens = sorted(tokens, key=lambda token: token_num(token, "dense_margin"), reverse=True)[: max(1, args.topk_positive)]
    high_change_neutral = 0
    secondary_risk = 0
    for token in positive_tokens:
        components = token_components(token, args)
        high_change_neutral += int(bool(components["high_change_neutral"]))
        secondary_risk += int(bool(components["object_to_free"] or components["target_to_background"]))
    denom = max(1, len(positive_tokens))
    return {
        "high_change_neutral_rate": high_change_neutral / denom,
        "secondary_risk_rate": secondary_risk / denom,
    }


def score_row(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    topk_scores = topk_audit.score_row(row, args)
    used_sweeps = v5_audit.num(row, "dense_correspondence_summary.point_context.used_sweeps", default=10.0)
    safe_tokens = safe_positive_tokens(row, args)
    clusters = cluster_tokens(safe_tokens, args.cluster_radius_px)
    summaries = [cluster_summary(cluster, used_sweeps) for cluster in clusters]
    summaries.sort(key=lambda item: float(item.get("cluster_score") or 0.0), reverse=True)
    best = summaries[0] if summaries else {}
    best_score = float(best.get("cluster_score") or 0.0)
    pressure = row_pressure_summary(row, args)
    no_cluster_pressure = 1.0 - min(1.0, float(best.get("token_count") or 0) / 18.0)
    uncertainty = v5_audit.num(row, "v5_2_heuristic_scores.dense_uncertainty_score")
    accept = (
        best_score
        + 0.10 * float(topk_scores.get("topk_positive_support_score") or 0.0)
        - 1.00 * float(topk_scores.get("topk_risk_veto_score") or 0.0)
        - 0.10 * uncertainty
        - 0.08 * pressure["high_change_neutral_rate"]
        - 0.06 * pressure["secondary_risk_rate"]
        - 0.08 * no_cluster_pressure
    )
    return {
        "best_safe_positive_cluster_score": best_score,
        "safe_positive_accept_score": accept,
        "safe_positive_token_count": len(safe_tokens),
        "safe_positive_cluster_count": len(summaries),
        "safe_positive_token_rate": len(safe_tokens)
        / max(1.0, float((row.get("dense_token_set") or {}).get("token_count") or len(safe_tokens) or 1)),
        "topk_risk_veto_score": float(topk_scores.get("topk_risk_veto_score") or 0.0),
        "topk_positive_support_score": float(topk_scores.get("topk_positive_support_score") or 0.0),
        "high_change_neutral_rate": pressure["high_change_neutral_rate"],
        "secondary_risk_rate": pressure["secondary_risk_rate"],
        "no_cluster_pressure": no_cluster_pressure,
        "best_cluster": best,
        "top_clusters": summaries[:5],
    }


def attach_scores(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    for row in rows:
        row["v5_4_safe_positive_scores"] = round_tree(score_row(row, args))


def load_scored_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str], int, list[str], int]:
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = topk_audit.load_rows(args.dataset, risk_labels)
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if rows:
        attach_scores(rows, args)
    return rows, row_failures, missing_labels, missing_risks, label_rows


def auc_for(rows: list[dict[str, Any]], score_key: str, target_risk: str, target_label: str) -> float | None:
    pairs = []
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get(target_risk) or "")
        if label in LABELS:
            pairs.append((v5_audit.num(row, f"v5_4_safe_positive_scores.{score_key}"), label == target_label))
    return rwise.auc(pairs)


def ranking_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: v5_audit.num(row, "v5_4_safe_positive_scores.safe_positive_accept_score"), reverse=True)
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
                "accept_score": row.get("v5_4_safe_positive_scores", {}).get("safe_positive_accept_score"),
                "safe_cluster_score": row.get("v5_4_safe_positive_scores", {}).get(
                    "best_safe_positive_cluster_score"
                ),
                "veto_score": row.get("v5_4_safe_positive_scores", {}).get("topk_risk_veto_score"),
                "safe_token_count": row.get("v5_4_safe_positive_scores", {}).get("safe_positive_token_count"),
                "best_cluster": row.get("v5_4_safe_positive_scores", {}).get("best_cluster"),
            }
            for row in ranked[:8]
        ],
    }


def gate(rows: list[dict[str, Any]], cluster_threshold: float, veto_threshold: float, topk: int) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if v5_audit.num(row, "v5_4_safe_positive_scores.best_safe_positive_cluster_score") >= cluster_threshold
        and v5_audit.num(row, "v5_4_safe_positive_scores.topk_risk_veto_score") <= veto_threshold
    ]
    return sorted(
        eligible,
        key=lambda row: v5_audit.num(row, "v5_4_safe_positive_scores.safe_positive_accept_score"),
        reverse=True,
    )[:topk]


def threshold_sweep(rows: list[dict[str, Any]], topk: int) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for cluster_threshold in [0.08, 0.12, 0.16, 0.18, 0.22, 0.26, 0.30]:
        for veto_threshold in [0.45, 0.50, 0.55, 0.58, 0.62, 0.68]:
            selected = gate(rows, cluster_threshold, veto_threshold, topk)
            counts = label_counts(selected)
            table.append(
                {
                    "cluster_threshold": cluster_threshold,
                    "veto_threshold": veto_threshold,
                    "rows": len(selected),
                    "R0_effect_counts": counts,
                    "risk_profile": risk_profile(selected),
                    "target_flags": {
                        "beneficial_min_met": counts.get("beneficial", 0) >= TARGETS["best_gate_beneficial_min"],
                        "harmful_met": counts.get("harmful", 0) <= TARGETS["best_gate_harmful_max"],
                        "no_risk_met": counts.get("no_risk_change", 0) < TARGETS["fixed_gate_no_risk_max"],
                    },
                }
            )
    return table


def choose_best_gate(sweep: list[dict[str, Any]], min_rows: int) -> dict[str, Any]:
    if not sweep:
        return {}
    candidates = [item for item in sweep if int(item.get("rows") or 0) >= min_rows]
    if not candidates:
        candidates = sweep
    return sorted(
        candidates,
        key=lambda item: (
            int((item.get("R0_effect_counts") or {}).get("harmful", 0)),
            -int((item.get("R0_effect_counts") or {}).get("beneficial", 0)),
            int((item.get("R0_effect_counts") or {}).get("no_risk_change", 0)),
            -int(item.get("rows") or 0),
        ),
    )[0]


def cluster_contrast(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label in grouped:
            grouped[label].append(row)
    keys = [
        "best_safe_positive_cluster_score",
        "safe_positive_accept_score",
        "safe_positive_token_count",
        "safe_positive_token_rate",
        "topk_risk_veto_score",
        "high_change_neutral_rate",
        "secondary_risk_rate",
    ]
    stats = {
        label: {
            key: value_stats([v5_audit.num(row, f"v5_4_safe_positive_scores.{key}") for row in items])
            for key in keys
        }
        for label, items in grouped.items()
    }
    b = stats["beneficial"]["best_safe_positive_cluster_score"]["median"]
    h = stats["harmful"]["best_safe_positive_cluster_score"]["median"]
    n = stats["no_risk_change"]["best_safe_positive_cluster_score"]["median"]
    structured = bool(b is not None and h is not None and n is not None and b >= h + 0.03 and b >= n + 0.03)
    return {
        "stats_by_R0_effect": stats,
        "safe_positive_cluster_structured": structured,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    dataset_report = read_json(args.dataset_report)
    if not dataset_report.get("ready"):
        failures.append(f"v5.3 token-set dataset report is not ready: {rel(args.dataset_report)}")
    topk_report = read_json(args.topk_audit)
    if not topk_report.get("ready"):
        failures.append(f"v5.3 top-k risk veto audit is not ready: {rel(args.topk_audit)}")
    rows, row_failures, missing_labels, missing_risks, label_rows = load_scored_rows(args)
    failures.extend(row_failures)
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if not rows:
        failures.append("no v5.3 token-set rows joined with Stage 5 labels")

    ranking = ranking_summary(rows) if rows else {}
    fixed_gate = gate(rows, args.fixed_cluster_threshold, args.fixed_veto_threshold, args.gate_topk) if rows else []
    sweep = threshold_sweep(rows, args.gate_topk) if rows else []
    best_gate = choose_best_gate(sweep, min_rows=min(int(args.gate_topk), 64))
    accept_auc = auc_for(rows, "safe_positive_accept_score", "R0", "beneficial") if rows else None
    cluster_auc = auc_for(rows, "best_safe_positive_cluster_score", "R0", "beneficial") if rows else None
    veto_harm_auc = auc_for(rows, "topk_risk_veto_score", "R0", "harmful") if rows else None
    fixed_counts = label_counts(fixed_gate)
    best_counts = best_gate.get("R0_effect_counts") or {}
    contrast = cluster_contrast(rows) if rows else {}
    readiness = {
        "targets": TARGETS,
        "R0_beneficial_accept_auc": round_float(accept_auc),
        "R0_beneficial_safe_cluster_auc": round_float(cluster_auc),
        "R0_harmful_veto_auc": round_float(veto_harm_auc),
        "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
        "first_harmful_rank": ranking.get("first_harmful_rank"),
        "fixed_gate_R0_effect_counts": fixed_counts,
        "best_threshold_gate": best_gate,
        "safe_positive_cluster_structured": bool(contrast.get("safe_positive_cluster_structured")),
        "auc_target_met": bool(accept_auc is not None and accept_auc >= TARGETS["R0_beneficial_auc_min"]),
        "first_harmful_target_met": int(ranking.get("beneficial_before_first_harmful") or 0)
        >= TARGETS["beneficial_before_first_harmful_min"],
        "fixed_gate_beneficial_target_met": fixed_counts.get("beneficial", 0)
        >= TARGETS["fixed_gate_beneficial_min"],
        "fixed_gate_harmful_target_met": fixed_counts.get("harmful", 0) <= TARGETS["fixed_gate_harmful_max"],
        "fixed_gate_no_risk_target_met": fixed_counts.get("no_risk_change", 0) < TARGETS["fixed_gate_no_risk_max"],
        "best_gate_beneficial_target_met": int(best_counts.get("beneficial", 0))
        >= TARGETS["best_gate_beneficial_min"],
        "best_gate_harmful_target_met": int(best_counts.get("harmful", 0)) <= TARGETS["best_gate_harmful_max"],
        "stage10_unblocked": False,
    }
    result = {
        "schema_version": "calibguard.stage9_v5_4_safe_positive_token_scoring_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.4 Safe Positive Token Scoring",
        "claim_boundary": (
            "Stage 5 labels are joined only after v5.4 scoring for offline audit. The score uses v5.3 "
            "pre-writeback dense token sets and preserves the top-k risk veto boundary; it is not Stage 10."
        ),
        "inputs": {
            "dataset": rel(args.dataset),
            "dataset_report": rel(args.dataset_report),
            "topk_audit": rel(args.topk_audit),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "R0_effect_counts": label_counts(rows),
        "risk_profile": risk_profile(rows),
        "safe_positive_definition": {
            "positive_transition": "dense_margin or positive_score is positive and target/support/edge evidence increases",
            "low_risk_token": "dense risk, free-space pressure, depth conflict, object-to-free, target-to-background, and high-change-neutral pressure stay low",
            "temporal_support": "cluster score rewards repeated safe-positive tokens across sweeps",
            "not_high_change_neutral": "large pixel displacement without positive support is penalized",
        },
        "aggregator": {
            "type": "safe positive token clusters under preserved top-k risk veto",
            "cluster_radius_px": float(args.cluster_radius_px),
            "min_positive_score": float(args.min_positive_score),
            "min_dense_margin": float(args.min_dense_margin),
            "max_token_risk": float(args.max_token_risk),
            "max_free_pressure": float(args.max_free_pressure),
            "max_depth_conflict": float(args.max_depth_conflict),
            "fixed_cluster_threshold": float(args.fixed_cluster_threshold),
            "fixed_veto_threshold": float(args.fixed_veto_threshold),
            "gate_topk": int(args.gate_topk),
        },
        "tables": {
            "head_alignment": [
                {"head": "safe_positive_accept_score", "target_label": "beneficial", "R0_auc": round_float(accept_auc)},
                {
                    "head": "best_safe_positive_cluster_score",
                    "target_label": "beneficial",
                    "R0_auc": round_float(cluster_auc),
                },
                {"head": "topk_risk_veto_score", "target_label": "harmful", "R0_auc": round_float(veto_harm_auc)},
            ],
            "zero_harm_ranking": ranking,
            "fixed_safe_positive_gate": {
                "rows": len(fixed_gate),
                "R0_effect_counts": fixed_counts,
                "risk_profile": risk_profile(fixed_gate),
            },
            "safe_positive_threshold_sweep": sweep,
        },
        "safe_positive_interpretability": contrast,
        "target_readiness": readiness,
        "stage10_unblocked": False,
        "state_marker": "inspect_stage9_v5_4_rwise_token_alignment",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "R0_beneficial_accept_auc": readiness["R0_beneficial_accept_auc"],
                "R0_beneficial_safe_cluster_auc": readiness["R0_beneficial_safe_cluster_auc"],
                "beneficial_before_first_harmful": readiness["beneficial_before_first_harmful"],
                "fixed_gate_counts": fixed_counts,
                "best_threshold_gate_counts": best_counts,
                "safe_positive_cluster_structured": readiness["safe_positive_cluster_structured"],
                "stage10_unblocked": False,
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
