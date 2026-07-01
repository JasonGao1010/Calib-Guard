#!/usr/bin/env python3
"""Audit Stage 9 v5.3 positive-cluster token-set aggregator feasibility."""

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
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_3_positive_cluster_aggregator_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TARGETS = {
    "R0_beneficial_auc_min": 0.65,
    "beneficial_before_first_harmful_min": 5,
    "strong_gate_beneficial_min": 11,
    "strong_gate_harmful_max": 3,
    "strong_gate_no_risk_max": 100,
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
    parser.add_argument("--cluster-radius-px", type=float, default=48.0)
    parser.add_argument("--min-positive-margin", type=float, default=0.025)
    parser.add_argument("--max-token-risk", type=float, default=0.22)
    parser.add_argument("--topk-risk", type=int, default=16)
    parser.add_argument("--topk-positive", type=int, default=24)
    parser.add_argument("--gate-topk", type=int, default=128)
    parser.add_argument("--fixed-cluster-threshold", type=float, default=0.18)
    parser.add_argument("--fixed-veto-threshold", type=float, default=0.62)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def token_num(token: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = token.get(key, default)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def token_uv(token: dict[str, Any]) -> tuple[float, float] | None:
    uv = token.get("candidate_uv") or token.get("current_uv")
    if not isinstance(uv, list) or len(uv) != 2:
        return None
    return float(uv[0]), float(uv[1])


def transition_key(token: dict[str, Any]) -> str:
    return f"{token.get('current_group') or 'other'}_to_{token.get('candidate_group') or 'other'}"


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


def positive_tokens(row: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    tokens = (row.get("dense_token_set") or {}).get("tokens") or []
    out = []
    for token in tokens:
        if token_num(token, "dense_margin") < args.min_positive_margin:
            continue
        if token_num(token, "dense_risk") > args.max_token_risk:
            continue
        if token_uv(token) is None:
            continue
        out.append(token)
    return sorted(out, key=lambda token: token_num(token, "dense_margin"), reverse=True)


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
    margins = [max(0.0, token_num(token, "dense_margin")) for token in cluster]
    risks = [max(0.0, token_num(token, "dense_risk")) for token in cluster]
    target_margins = [max(0.0, token_num(token, "target_core_margin")) for token in cluster]
    support_margins = [max(0.0, token_num(token, "support_margin")) for token in cluster]
    edge_margins = [max(0.0, token_num(token, "edge_margin")) for token in cluster]
    sweeps = {int(token_num(token, "sweep_id")) for token in cluster}
    points = [token_uv(token) for token in cluster]
    points = [point for point in points if point is not None]
    if points:
        cx = float(np.mean([point[0] for point in points]))
        cy = float(np.mean([point[1] for point in points]))
        radius = max(math.hypot(point[0] - cx, point[1] - cy) for point in points)
    else:
        radius = 0.0
    mass = float(sum(margins))
    max_margin = max(margins) if margins else 0.0
    sweep_fraction = len(sweeps) / max(1.0, used_sweeps)
    mean_risk = mean(risks)
    compactness = 1.0 - min(1.0, radius / 96.0)
    score = clip01(
        0.30 * min(1.0, mass / 1.20)
        + 0.20 * min(1.0, max_margin / 0.20)
        + 0.18 * min(1.0, len(cluster) / 24.0)
        + 0.14 * sweep_fraction
        + 0.08 * compactness
        + 0.05 * min(1.0, mean(target_margins) / 0.12)
        + 0.05 * min(1.0, (mean(support_margins) + mean(edge_margins)) / 0.18)
        - 0.12 * min(1.0, mean_risk / 0.20)
    )
    return {
        "transition": transition_key(cluster[0]) if cluster else "empty",
        "token_count": len(cluster),
        "positive_mass": mass,
        "max_margin": max_margin,
        "mean_margin": mean(margins),
        "mean_risk": mean_risk,
        "sweep_fraction": sweep_fraction,
        "radius_px": radius,
        "compactness": compactness,
        "target_margin_mean": mean(target_margins),
        "support_edge_margin_mean": mean(support_margins) + mean(edge_margins),
        "cluster_score": score,
    }


def score_row(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    topk_scores = topk_audit.score_row(row, args)
    used_sweeps = v5_audit.num(row, "dense_correspondence_summary.point_context.used_sweeps", default=10.0)
    clusters = cluster_tokens(positive_tokens(row, args), args.cluster_radius_px)
    summaries = [cluster_summary(cluster, used_sweeps) for cluster in clusters]
    summaries.sort(key=lambda item: float(item.get("cluster_score") or 0.0), reverse=True)
    best = summaries[0] if summaries else {}
    cluster_score = float(best.get("cluster_score") or 0.0)
    no_cluster_pressure = 1.0 - min(1.0, float(best.get("token_count") or 0) / 18.0)
    accept = (
        cluster_score
        + 0.12 * float(topk_scores.get("topk_positive_support_score") or 0.0)
        - 0.86 * float(topk_scores.get("topk_risk_veto_score") or 0.0)
        - 0.12 * no_cluster_pressure
    )
    return {
        "best_positive_cluster_score": cluster_score,
        "positive_cluster_accept_score": accept,
        "positive_cluster_count": len(summaries),
        "no_cluster_pressure": no_cluster_pressure,
        "topk_risk_veto_score": float(topk_scores.get("topk_risk_veto_score") or 0.0),
        "topk_positive_support_score": float(topk_scores.get("topk_positive_support_score") or 0.0),
        "best_cluster": best,
        "top_clusters": summaries[:5],
    }


def attach_scores(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    for row in rows:
        scores = score_row(row, args)
        row["v5_3_positive_cluster_scores"] = {
            key: round_float(value) if isinstance(value, (int, float)) else value
            for key, value in scores.items()
        }


def auc_for(rows: list[dict[str, Any]], score_key: str, target_risk: str, target_label: str) -> float | None:
    pairs = []
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get(target_risk) or "")
        if label in LABELS:
            pairs.append((v5_audit.num(row, f"v5_3_positive_cluster_scores.{score_key}"), label == target_label))
    return rwise.auc(pairs)


def ranking_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: v5_audit.num(row, "v5_3_positive_cluster_scores.positive_cluster_accept_score"), reverse=True)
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
                "accept_score": row.get("v5_3_positive_cluster_scores", {}).get("positive_cluster_accept_score"),
                "cluster_score": row.get("v5_3_positive_cluster_scores", {}).get("best_positive_cluster_score"),
                "veto_score": row.get("v5_3_positive_cluster_scores", {}).get("topk_risk_veto_score"),
                "best_cluster": row.get("v5_3_positive_cluster_scores", {}).get("best_cluster"),
            }
            for row in ranked[:8]
        ],
    }


def gate(rows: list[dict[str, Any]], cluster_threshold: float, veto_threshold: float, topk: int) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if v5_audit.num(row, "v5_3_positive_cluster_scores.best_positive_cluster_score") >= cluster_threshold
        and v5_audit.num(row, "v5_3_positive_cluster_scores.topk_risk_veto_score") <= veto_threshold
    ]
    return sorted(
        eligible,
        key=lambda row: v5_audit.num(row, "v5_3_positive_cluster_scores.positive_cluster_accept_score"),
        reverse=True,
    )[:topk]


def threshold_sweep(rows: list[dict[str, Any]], topk: int) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for cluster_threshold in [0.08, 0.12, 0.16, 0.18, 0.22, 0.26]:
        for veto_threshold in [0.50, 0.58, 0.62, 0.68, 0.74]:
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
                        "beneficial_min_met": counts.get("beneficial", 0) >= TARGETS["strong_gate_beneficial_min"],
                        "harmful_met": counts.get("harmful", 0) <= TARGETS["strong_gate_harmful_max"],
                        "no_risk_met": counts.get("no_risk_change", 0) < TARGETS["strong_gate_no_risk_max"],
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
        "best_positive_cluster_score",
        "positive_cluster_accept_score",
        "positive_cluster_count",
        "topk_risk_veto_score",
        "no_cluster_pressure",
    ]
    stats = {
        label: {
            key: value_stats([v5_audit.num(row, f"v5_3_positive_cluster_scores.{key}") for row in items])
            for key in keys
        }
        for label, items in grouped.items()
    }
    b = stats["beneficial"]["best_positive_cluster_score"]["median"]
    h = stats["harmful"]["best_positive_cluster_score"]["median"]
    n = stats["no_risk_change"]["best_positive_cluster_score"]["median"]
    structured = bool(b is not None and h is not None and n is not None and b >= h + 0.03 and b >= n + 0.03)
    return {
        "stats_by_R0_effect": stats,
        "beneficial_cluster_structured": structured,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    dataset_report = read_json(args.dataset_report)
    if not dataset_report.get("ready"):
        failures.append(f"v5.3 token-set dataset report is not ready: {rel(args.dataset_report)}")
    topk_report = read_json(args.topk_audit)
    if not topk_report.get("ready"):
        failures.append(f"top-k risk veto audit is not ready: {rel(args.topk_audit)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = topk_audit.load_rows(args.dataset, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v5.3 token-set rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if rows:
        attach_scores(rows, args)
    ranking = ranking_summary(rows) if rows else {}
    fixed_gate = gate(rows, args.fixed_cluster_threshold, args.fixed_veto_threshold, args.gate_topk) if rows else []
    sweep = threshold_sweep(rows, args.gate_topk) if rows else []
    best_gate = choose_best_gate(sweep, min_rows=min(int(args.gate_topk), 64))
    accept_auc = auc_for(rows, "positive_cluster_accept_score", "R0", "beneficial") if rows else None
    cluster_auc = auc_for(rows, "best_positive_cluster_score", "R0", "beneficial") if rows else None
    veto_harm_auc = auc_for(rows, "topk_risk_veto_score", "R0", "harmful") if rows else None
    fixed_counts = label_counts(fixed_gate)
    best_counts = best_gate.get("R0_effect_counts") or {}
    contrast = cluster_contrast(rows) if rows else {}
    readiness = {
        "targets": TARGETS,
        "R0_beneficial_accept_auc": round_float(accept_auc),
        "R0_beneficial_cluster_auc": round_float(cluster_auc),
        "R0_harmful_veto_auc": round_float(veto_harm_auc),
        "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
        "first_harmful_rank": ranking.get("first_harmful_rank"),
        "fixed_gate_R0_effect_counts": fixed_counts,
        "best_threshold_gate": best_gate,
        "beneficial_cluster_structured": bool(contrast.get("beneficial_cluster_structured")),
        "auc_target_met": bool(accept_auc is not None and accept_auc >= TARGETS["R0_beneficial_auc_min"]),
        "first_harmful_target_met": int(ranking.get("beneficial_before_first_harmful") or 0) >= TARGETS["beneficial_before_first_harmful_min"],
        "best_gate_harmful_target_met": int(best_counts.get("harmful", 0)) <= TARGETS["strong_gate_harmful_max"],
        "best_gate_beneficial_target_met": int(best_counts.get("beneficial", 0)) >= TARGETS["strong_gate_beneficial_min"],
        "best_gate_no_risk_target_met": int(best_counts.get("no_risk_change", 0)) < TARGETS["strong_gate_no_risk_max"],
        "stage10_unblocked": False,
    }
    result = {
        "schema_version": "calibguard.stage9_v5_3_positive_cluster_aggregator_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.3 Positive Cluster Aggregator",
        "claim_boundary": (
            "Stage 5 labels are joined only after scoring for offline audit. This tests whether v5.3 token sets "
            "contain stable beneficial clusters under a top-k risk veto; it is not a Stage 10 policy."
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
        "aggregator": {
            "type": "greedy spatial semantic positive cluster over dense token set with top-k risk veto",
            "cluster_radius_px": float(args.cluster_radius_px),
            "min_positive_margin": float(args.min_positive_margin),
            "max_token_risk": float(args.max_token_risk),
            "fixed_cluster_threshold": float(args.fixed_cluster_threshold),
            "fixed_veto_threshold": float(args.fixed_veto_threshold),
            "gate_topk": int(args.gate_topk),
        },
        "tables": {
            "head_alignment": [
                {"head": "positive_cluster_accept_score", "target_label": "beneficial", "R0_auc": round_float(accept_auc)},
                {"head": "best_positive_cluster_score", "target_label": "beneficial", "R0_auc": round_float(cluster_auc)},
                {"head": "topk_risk_veto_score", "target_label": "harmful", "R0_auc": round_float(veto_harm_auc)},
            ],
            "zero_harm_ranking": ranking,
            "fixed_positive_cluster_gate": {
                "rows": len(fixed_gate),
                "R0_effect_counts": fixed_counts,
                "risk_profile": risk_profile(fixed_gate),
            },
            "positive_cluster_threshold_sweep": sweep,
        },
        "cluster_interpretability": contrast,
        "target_readiness": readiness,
        "stage10_unblocked": False,
        "state_marker": (
            "inspect_stage9_v5_3_gate_failure_modes"
            if not all(
                [
                    readiness["auc_target_met"],
                    readiness["first_harmful_target_met"],
                    readiness["best_gate_harmful_target_met"],
                    readiness["best_gate_beneficial_target_met"],
                    readiness["best_gate_no_risk_target_met"],
                    readiness["beneficial_cluster_structured"],
                ]
            )
            else "consider_stage9_v5_3_deepsets_aggregator"
        ),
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
                "R0_beneficial_cluster_auc": readiness["R0_beneficial_cluster_auc"],
                "beneficial_before_first_harmful": readiness["beneficial_before_first_harmful"],
                "fixed_gate_counts": fixed_counts,
                "best_threshold_gate_counts": best_counts,
                "beneficial_cluster_structured": readiness["beneficial_cluster_structured"],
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
