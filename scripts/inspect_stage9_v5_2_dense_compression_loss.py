#!/usr/bin/env python3
"""Inspect compression loss in Stage 9 v5.2 dense correspondence evidence.

This inspection does not regenerate dense evidence and does not train a Stage
10 policy. It reads the frozen v5.2 dense-derived cache, then joins Stage 5
labels only for offline diagnosis.
"""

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
import audit_stage9_v5_2_safe_dense_gate as safe_gate  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_FEATURES = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl"
DEFAULT_FEATURE_REPORT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048_report.json"
DEFAULT_DENSE_AUDIT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_alignment_audit.json"
DEFAULT_SAFE_GATE = ROOT / "outputs" / "stage9_v5_2_safe_dense_gate_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_2_dense_compression_loss_inspection.json"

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
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--feature-report", type=Path, default=DEFAULT_FEATURE_REPORT)
    parser.add_argument("--dense-audit", type=Path, default=DEFAULT_DENSE_AUDIT)
    parser.add_argument("--safe-gate", type=Path, default=DEFAULT_SAFE_GATE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cluster-radius-px", type=float, default=48.0)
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


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def load_rows(path: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    missing = 0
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


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "mean": None, "median": None, "p75": None, "p90": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round_float(float(np.mean(arr))),
        "median": round_float(float(np.median(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "p90": round_float(float(np.quantile(arr, 0.90))),
        "max": round_float(float(np.max(arr))),
    }


def gini(values: list[float]) -> float | None:
    clean = np.asarray([max(0.0, float(value)) for value in values if math.isfinite(float(value))], dtype=np.float64)
    if len(clean) == 0 or float(np.sum(clean)) <= 0.0:
        return None
    sorted_values = np.sort(clean)
    n = len(sorted_values)
    index = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * index - n - 1.0) * sorted_values) / (n * np.sum(sorted_values)))


def entropy01(values: list[float]) -> float | None:
    clean = np.asarray([max(0.0, float(value)) for value in values if math.isfinite(float(value))], dtype=np.float64)
    total = float(np.sum(clean))
    if len(clean) <= 1 or total <= 0.0:
        return None
    probs = clean / total
    entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
    return entropy / math.log(len(clean))


def token_values(row: dict[str, Any], key: str, field: str) -> list[float]:
    tokens = ((row.get("dense_token_examples") or {}).get(key) or [])
    values: list[float] = []
    for token in tokens:
        value = token.get(field)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def token_sweep_fraction(row: dict[str, Any], key: str) -> float:
    tokens = ((row.get("dense_token_examples") or {}).get(key) or [])
    sweeps = {int(token.get("sweep_id")) for token in tokens if token.get("sweep_id") is not None}
    used_sweeps = v5_audit.num(row, "dense_correspondence_summary.point_context.used_sweeps")
    return len(sweeps) / max(1.0, used_sweeps)


def spatial_cluster_count(row: dict[str, Any], key: str, radius: float) -> int:
    tokens = ((row.get("dense_token_examples") or {}).get(key) or [])
    centers: list[tuple[float, float]] = []
    for token in tokens:
        uv = token.get("candidate_uv") or token.get("current_uv")
        if not isinstance(uv, list) or len(uv) != 2:
            continue
        centers.append((float(uv[0]), float(uv[1])))
    clusters: list[list[tuple[float, float]]] = []
    for point in centers:
        assigned = False
        for cluster in clusters:
            cx = sum(item[0] for item in cluster) / len(cluster)
            cy = sum(item[1] for item in cluster) / len(cluster)
            if math.hypot(point[0] - cx, point[1] - cy) <= radius:
                cluster.append(point)
                assigned = True
                break
        if not assigned:
            clusters.append([point])
    return len(clusters)


def row_compression_metrics(row: dict[str, Any], cluster_radius: float) -> dict[str, Any]:
    risk_values = token_values(row, "top_risk_tokens", "dense_risk")
    positive_values = [max(0.0, value) for value in token_values(row, "top_positive_tokens", "dense_margin")]
    shared_points = v5_audit.num(row, "dense_correspondence_summary.observability.shared_projected_points")
    risk_mean = v5_audit.num(row, "dense_correspondence_summary.dense_risk.mean")
    risk_p95 = v5_audit.num(row, "dense_correspondence_summary.dense_risk.p95")
    dense_margin_mean = v5_audit.num(row, "dense_correspondence_summary.dense_margin.mean")
    dense_margin_p95 = v5_audit.num(row, "dense_correspondence_summary.dense_margin.p95")
    total_risk_mass = max(1e-9, risk_mean * max(1.0, shared_points))
    top_risk_mass = sum(max(0.0, value) for value in risk_values)
    top_positive_mass = sum(positive_values)
    max_risk = max(risk_values) if risk_values else 0.0
    max_positive = max(positive_values) if positive_values else 0.0
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "R0_effect": (row.get("risk_labels_by_id") or {}).get("R0"),
        "shared_projected_points": int(shared_points),
        "top10_risk_mass_fraction_of_total_risk": round_float(top_risk_mass / total_risk_mass),
        "top10_risk_mass": round_float(top_risk_mass),
        "stored_top10_risk_gini": round_float(gini(risk_values)),
        "stored_top10_risk_entropy01": round_float(entropy01(risk_values)),
        "max_risk_to_mean_risk": round_float(max_risk / max(1e-9, risk_mean)),
        "risk_p95_to_mean_risk": round_float(risk_p95 / max(1e-9, risk_mean)),
        "top_risk_spatial_cluster_count": spatial_cluster_count(row, "top_risk_tokens", cluster_radius),
        "top_risk_sweep_fraction": round_float(token_sweep_fraction(row, "top_risk_tokens")),
        "risk_token_rate": round_float(v5_audit.num(row, "frozen_feature_vector.dense.score.risk_token_rate")),
        "top10_positive_mass": round_float(top_positive_mass),
        "max_positive_margin_to_mean_margin": round_float(max_positive / max(1e-9, abs(dense_margin_mean))),
        "positive_p95_to_mean_margin": round_float(dense_margin_p95 / max(1e-9, abs(dense_margin_mean))),
        "top_positive_spatial_cluster_count": spatial_cluster_count(row, "top_positive_tokens", cluster_radius),
        "top_positive_sweep_fraction": round_float(token_sweep_fraction(row, "top_positive_tokens")),
        "positive_token_rate": round_float(v5_audit.num(row, "frozen_feature_vector.dense.score.positive_token_rate")),
        "temporal_positive_sweep_fraction": round_float(v5_audit.num(row, "frozen_feature_vector.dense.temporal.positive_sweep_fraction")),
        "temporal_harmful_sweep_fraction": round_float(v5_audit.num(row, "frozen_feature_vector.dense.temporal.harmful_sweep_fraction")),
        "temporal_sign_consistency": round_float(v5_audit.num(row, "frozen_feature_vector.dense.temporal.sign_consistency")),
        "temporal_margin_std": round_float(v5_audit.num(row, "frozen_feature_vector.dense.temporal.margin_std")),
        "safe_dense_gate_score": round_float(safe_gate.safe_gate_score(row)),
        "positive_dense_margin_score": round_float(v5_audit.num(row, "v5_2_heuristic_scores.positive_dense_margin_score")),
        "free_space_crossing_score": round_float(v5_audit.num(row, "v5_2_heuristic_scores.free_space_crossing_score")),
        "target_damage_score": round_float(v5_audit.num(row, "v5_2_heuristic_scores.target_damage_score")),
        "depth_conflict_score": round_float(v5_audit.num(row, "v5_2_heuristic_scores.depth_conflict_score")),
    }


def group_rows(rows: list[dict[str, Any]], metrics: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        candidate_id = str(row.get("candidate_id") or "")
        if label in grouped and candidate_id in metrics:
            grouped[label].append(metrics[candidate_id])
    return grouped


def summarize_metric_groups(grouped: dict[str, list[dict[str, Any]]], keys: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label, items in grouped.items():
        result[label] = {
            key: value_stats([float(item.get(key) or 0.0) for item in items])
            for key in keys
        }
    return result


def aggregate_transition_histogram(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = {label: [] for label in LABELS}
    all_keys: set[str] = set()
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label not in grouped:
            continue
        transitions = row.get("dense_correspondence_summary", {}).get("transition_rates") or {}
        all_keys.update(transitions)
        grouped[label].append(transitions)
    out: dict[str, Any] = {}
    for label, items in grouped.items():
        table: dict[str, Any] = {}
        for key in sorted(all_keys):
            table[key] = value_stats([float(item.get(key) or 0.0) for item in items])
        out[label] = table
    return out


def pick_examples(rows: list[dict[str, Any]], metrics: dict[str, dict[str, Any]], label: str, key: str, n: int = 8) -> list[dict[str, Any]]:
    candidates = [
        metrics[str(row.get("candidate_id") or "")]
        for row in rows
        if (row.get("risk_labels_by_id") or {}).get("R0") == label
        and str(row.get("candidate_id") or "") in metrics
    ]
    ranked = sorted(candidates, key=lambda item: float(item.get(key) or 0.0), reverse=True)
    fields = [
        "candidate_id",
        "sample_token",
        "R0_effect",
        key,
        "top10_risk_mass_fraction_of_total_risk",
        "top_risk_spatial_cluster_count",
        "top_risk_sweep_fraction",
        "positive_token_rate",
        "risk_token_rate",
        "safe_dense_gate_score",
    ]
    return [{field: item.get(field) for field in fields if field in item} for item in ranked[:n]]


def compression_judgment(
    all_grouped: dict[str, list[dict[str, Any]]],
    safe_grouped: dict[str, list[dict[str, Any]]],
    safe_counts: dict[str, int],
) -> dict[str, Any]:
    harmful_safe = safe_grouped.get("harmful", [])
    beneficial_safe = safe_grouped.get("beneficial", [])
    no_risk_safe = safe_grouped.get("no_risk_change", [])
    harmful_top_mass = float(value_stats([float(item.get("top10_risk_mass_fraction_of_total_risk") or 0.0) for item in harmful_safe])["median"] or 0.0)
    harmful_cluster = float(value_stats([float(item.get("top_risk_spatial_cluster_count") or 0.0) for item in harmful_safe])["median"] or 0.0)
    harmful_sweep = float(value_stats([float(item.get("top_risk_sweep_fraction") or 0.0) for item in harmful_safe])["median"] or 0.0)
    beneficial_positive_rate = float(value_stats([float(item.get("positive_token_rate") or 0.0) for item in beneficial_safe])["median"] or 0.0)
    no_risk_positive_rate = float(value_stats([float(item.get("positive_token_rate") or 0.0) for item in no_risk_safe])["median"] or 0.0)
    sparse_harmful_veto = bool(harmful_safe) and harmful_top_mass >= 0.04 and harmful_cluster <= 4.0
    repeated_harmful_tail = bool(harmful_safe) and harmful_sweep >= 0.5
    weak_positive_separation = bool(beneficial_safe and no_risk_safe) and beneficial_positive_rate <= no_risk_positive_rate + 0.002
    gate_failed = safe_counts.get("harmful", 0) > 3 or safe_counts.get("no_risk_change", 0) >= 100
    compression_loss_supported = gate_failed and (sparse_harmful_veto or repeated_harmful_tail or weak_positive_separation)
    return {
        "compression_loss_supported": compression_loss_supported,
        "gate_failed": gate_failed,
        "sparse_harmful_veto_tokens_present": sparse_harmful_veto,
        "harmful_risk_repeats_across_sweeps": repeated_harmful_tail,
        "beneficial_positive_tokens_not_cleanly_separated_from_no_risk": weak_positive_separation,
        "safe_gate_R0_counts": safe_counts,
        "diagnostic_values": {
            "harmful_safe_median_top10_risk_mass_fraction": round_float(harmful_top_mass),
            "harmful_safe_median_top_risk_cluster_count": round_float(harmful_cluster),
            "harmful_safe_median_top_risk_sweep_fraction": round_float(harmful_sweep),
            "beneficial_safe_median_positive_token_rate": round_float(beneficial_positive_rate),
            "no_risk_safe_median_positive_token_rate": round_float(no_risk_positive_rate),
        },
        "judgment": (
            "v5.2 dense information is useful at generation time, but the 66-dimensional summary is losing token-level "
            "structure needed for a safe accept region."
            if compression_loss_supported
            else "v5.2 is still blocked, but this cache-level inspection does not by itself prove token compression loss."
        ),
        "state_marker": (
            "stage9_v5_3_dense_token_set_aggregator_feasibility"
            if compression_loss_supported
            else "inspect_dense_tokens_with_larger_token_dump_before_v5_3"
        ),
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    feature_report = read_json(args.feature_report)
    dense_audit = read_json(args.dense_audit)
    safe_gate_audit = read_json(args.safe_gate)
    if not feature_report.get("ready"):
        failures.append(f"v5.2 dense feature report is not ready: {rel(args.feature_report)}")
    if not dense_audit.get("ready"):
        failures.append(f"v5.2 dense alignment audit is not ready: {rel(args.dense_audit)}")
    if not safe_gate_audit.get("ready"):
        failures.append(f"v5.2 safe dense gate audit is not ready: {rel(args.safe_gate)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, missing_labels = load_rows(args.features, risk_labels)
    if not rows:
        failures.append(f"no v5.2 dense rows loaded from {rel(args.features)}")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")

    metrics = {
        str(row.get("candidate_id") or ""): row_compression_metrics(row, args.cluster_radius_px)
        for row in rows
    }
    safe_candidates = [row for row in rows if safe_gate.eligible(row)]
    safe_ranked = sorted(safe_candidates, key=safe_gate.safe_gate_score, reverse=True)[: max(1, int(args.topk))]
    all_grouped = group_rows(rows, metrics)
    safe_grouped = group_rows(safe_ranked, metrics)
    safe_counts = label_counts(safe_ranked)
    metric_keys = [
        "top10_risk_mass_fraction_of_total_risk",
        "stored_top10_risk_gini",
        "stored_top10_risk_entropy01",
        "max_risk_to_mean_risk",
        "risk_p95_to_mean_risk",
        "top_risk_spatial_cluster_count",
        "top_risk_sweep_fraction",
        "risk_token_rate",
        "positive_token_rate",
        "top_positive_sweep_fraction",
        "temporal_positive_sweep_fraction",
        "temporal_harmful_sweep_fraction",
        "temporal_sign_consistency",
        "temporal_margin_std",
    ]
    judgment = compression_judgment(all_grouped, safe_grouped, safe_counts)
    result = {
        "schema_version": "calibguard.stage9_v5_2_dense_compression_loss_inspection.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.2 Dense Compression Loss Inspection",
        "claim_boundary": (
            "v5.2 is dense-derived compressed evidence. Dense point correspondences are generated from full-resolution "
            "image/semantic context and subsampled 10-sweep LiDAR, but the final representation remains a 66-dimensional "
            "statistical summary plus a few token examples. Stage 5 labels are joined only in this offline inspection."
        ),
        "inputs": {
            "features": rel(args.features),
            "feature_report": rel(args.feature_report),
            "dense_audit": rel(args.dense_audit),
            "safe_gate": rel(args.safe_gate),
            "labels": rel(args.labels),
        },
        "representation_boundary": {
            "dense_generation_context": {
                "image": "raw CAM_FRONT plus frozen semantic cache in original image coordinates",
                "point_cloud": "nuScenes 10-sweep LiDAR with max_points_per_sweep from cache generation",
                "correspondence": "LiDAR point current/candidate projection context",
            },
            "compressed_final_form": {
                "feature_count": feature_report.get("feature_count"),
                "rows": len(rows),
                "token_examples_only": True,
                "not_full_resolution_end_to_end": True,
                "not_full_token_sequence_model": True,
            },
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "R0_effect_counts": label_counts(rows),
        "risk_profile": risk_profile(rows),
        "safe_dense_gate_replay": {
            "rows": len(safe_ranked),
            "eligible_rows": len(safe_candidates),
            "R0_effect_counts": safe_counts,
            "risk_profile": risk_profile(safe_ranked),
        },
        "token_risk_concentration": {
            "all_rows_by_R0": summarize_metric_groups(all_grouped, metric_keys),
            "safe_gate_by_R0": summarize_metric_groups(safe_grouped, metric_keys),
        },
        "semantic_transition_histogram": aggregate_transition_histogram(rows),
        "examples": {
            "safe_gate_harmful_high_top10_risk_mass": pick_examples(
                safe_ranked, metrics, "harmful", "top10_risk_mass_fraction_of_total_risk"
            ),
            "safe_gate_beneficial_high_positive_rate": pick_examples(
                safe_ranked, metrics, "beneficial", "positive_token_rate"
            ),
            "safe_gate_no_risk_high_positive_rate": pick_examples(
                safe_ranked, metrics, "no_risk_change", "positive_token_rate"
            ),
        },
        "diagnosis": judgment,
        "stage10_unblocked": False,
        "state_marker": judgment["state_marker"],
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "safe_gate_counts": safe_counts,
                "compression_loss_supported": judgment["compression_loss_supported"],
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
