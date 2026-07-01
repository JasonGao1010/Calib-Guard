#!/usr/bin/env python3
"""Generate Stage 9 v5.1 local image-pointcloud alignment features.

v5.1 keeps the pre-writeback boundary, but changes the representation from
global full-sensor summaries to patch-level local alignment pooling over the
frozen semantic regions and current/candidate projection pairs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage9_v5_full_sensor_feature_cache as v5_gen  # noqa: E402
from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DEFAULT_STAGE9_V2 = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_STAGE9_V31 = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
DEFAULT_STAGE9_V4 = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
DEFAULT_STAGE9_V5 = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048_report.json"

TARGET_GROUPS = {"target_object"}
STRUCTURE_GROUPS = {"target_adjacent_geometry"}
FREE_SPACE_GROUPS = {"background_low_value"}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage9-v2", type=Path, default=DEFAULT_STAGE9_V2)
    parser.add_argument("--stage9-v31", type=Path, default=DEFAULT_STAGE9_V31)
    parser.add_argument("--stage9-v4", type=Path, default=DEFAULT_STAGE9_V4)
    parser.add_argument("--stage9-v5", type=Path, default=DEFAULT_STAGE9_V5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all Stage 9 v2 rows")
    return parser.parse_args()


def nested(payload: dict[str, Any], dotted: str, default: Any = 0.0) -> Any:
    value: Any = payload
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return default if value is None else value


def num(payload: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    value = nested(payload, dotted, default)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def round_float(value: float | None, digits: int = 6) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return round(float(value), digits)


def load_rows(path: Path, max_rows: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for _, row in v5_gen.iter_jsonl(path):
        if max_rows and len(rows) >= max_rows:
            break
        rows.append(row)
    return rows


def load_index(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        str(row.get("candidate_id") or ""): row
        for _, row in v5_gen.iter_jsonl(path)
        if row.get("candidate_id")
    }


def semantic_group(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    group = semantic.get("dominant_group")
    if group:
        return str(group)
    risk_group = str(token.get("risk_group") or "")
    if risk_group == "target":
        return "target_object"
    if risk_group == "structure":
        return "target_adjacent_geometry"
    if risk_group == "free_space":
        return "background_low_value"
    return "uncertain"


def token_bucket(token: dict[str, Any]) -> str:
    group = semantic_group(token)
    if group in TARGET_GROUPS:
        return "target"
    if group in STRUCTURE_GROUPS:
        return "structure"
    if group in FREE_SPACE_GROUPS:
        return "free_space"
    return "other"


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def std(values: list[float]) -> float:
    return float(np.std(values)) if values else 0.0


def q(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile)) if values else 0.0


def token_values(tokens: list[dict[str, Any]], key: str) -> list[float]:
    return [num(token, key) for token in tokens]


def patch_pool(tokens: list[dict[str, Any]], prefix: str, features: dict[str, float]) -> dict[str, Any]:
    current = token_values(tokens, "current_count")
    candidate = token_values(tokens, "candidate_count")
    shared = token_values(tokens, "shared_count")
    enter = token_values(tokens, "enter_count")
    exit_ = token_values(tokens, "exit_count")
    transition = [max(1.0, num(token, "transition_count")) for token in tokens]
    current_sum = sum(current)
    candidate_sum = sum(candidate)
    shared_sum = sum(shared)
    enter_sum = sum(enter)
    exit_sum = sum(exit_)
    transition_sum = sum(transition)
    support_delta = candidate_sum - current_sum
    support_base = max(1.0, current_sum + candidate_sum)
    max_support_sum = sum(max(c, d) for c, d in zip(current, candidate))
    summary = {
        "count": len(tokens),
        "current_sum": current_sum,
        "candidate_sum": candidate_sum,
        "shared_sum": shared_sum,
        "support_delta": support_delta,
        "support_delta_ratio": support_delta / support_base,
        "shared_ratio": shared_sum / max(1.0, max_support_sum),
        "enter_exit_balance": (enter_sum - exit_sum) / max(1.0, transition_sum),
        "stay_ratio_mean": mean(token_values(tokens, "stay_ratio")),
        "enter_ratio_mean": mean(token_values(tokens, "enter_ratio")),
        "exit_ratio_mean": mean(token_values(tokens, "exit_ratio")),
        "candidate_support_delta_mean": mean(token_values(tokens, "candidate_support_delta")),
        "depth_quality_mean": mean(token_values(tokens, "depth_quality")),
        "depth_ambiguity_mean": mean(token_values(tokens, "depth_ambiguity")),
        "depth_iqr_ratio_mean": mean(token_values(tokens, "depth_iqr_ratio")),
        "cluster_support_mean": mean(token_values(tokens, "cluster_support")),
        "body_support_mean": mean(token_values(tokens, "body_support")),
        "body_quality_delta_mean": mean(token_values(tokens, "body_quality_delta")),
        "boundary_flow_consistency_mean": mean(token_values(tokens, "boundary_flow_consistency")),
        "boundary_flow_support_mean": mean(token_values(tokens, "boundary_flow_support")),
        "crossing_shift_p90_mean_px": mean(token_values(tokens, "crossing_shift_p90_px")),
        "crossing_shift_p90_q90_px": q(token_values(tokens, "crossing_shift_p90_px"), 0.90),
        "shift_p90_mean_px": mean(token_values(tokens, "shift_p90_px")),
        "shift_p90_q90_px": q(token_values(tokens, "shift_p90_px"), 0.90),
        "region_gain_mean": mean(token_values(tokens, "region_gain")),
        "region_hazard_mean": mean(token_values(tokens, "region_hazard")),
        "region_uncertainty_mean": mean(token_values(tokens, "region_uncertainty")),
        "damage_hazard_mean": mean(token_values(tokens, "damage_hazard")),
        "semantic_confidence_mean": mean([num(token, "semantic.semantic_confidence") for token in tokens]),
        "area_ratio_sum": sum(token_values(tokens, "area_ratio")),
        "target_relevance_mean": mean(token_values(tokens, "target_relevance")),
    }
    for key, value in summary.items():
        if key == "count":
            features[f"local.{prefix}.count_norm"] = clip01(float(value) / 12.0)
        else:
            features[f"local.{prefix}.{key}"] = round_float(value)
    features[f"local.{prefix}.stable_alignment_support"] = round_float(
        mean([
            num(token, "stay_ratio")
            * num(token, "cluster_support")
            * num(token, "depth_quality")
            * num(token, "boundary_flow_consistency")
            for token in tokens
        ])
    )
    features[f"local.{prefix}.positive_delta_support"] = round_float(
        mean([
            max(0.0, num(token, "candidate_support_delta"))
            * num(token, "body_support")
            * num(token, "semantic.semantic_confidence")
            for token in tokens
        ])
    )
    features[f"local.{prefix}.loss_pressure"] = round_float(
        clip01(
            0.35 * mean(token_values(tokens, "exit_ratio"))
            + 0.25 * mean(token_values(tokens, "damage_hazard"))
            + 0.20 * mean(token_values(tokens, "region_hazard"))
            + 0.20 * max(0.0, -summary["support_delta_ratio"])
        )
    )
    return summary


def temporal_summary(tokens: list[dict[str, Any]], prefix: str, features: dict[str, float]) -> dict[str, float]:
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for token in tokens:
        by_frame[int(token.get("frame_offset") or 0)].append(token)
    margins: list[float] = []
    support: list[float] = []
    hazards: list[float] = []
    for frame_tokens in by_frame.values():
        gains = token_values(frame_tokens, "region_gain")
        harm = [max(num(token, "region_hazard"), num(token, "damage_hazard")) for token in frame_tokens]
        margins.append(mean(gains) - mean(harm))
        support.append(mean(token_values(frame_tokens, "cluster_support")))
        hazards.append(mean(harm))
    positive_frames = sum(1 for value in margins if value > 0.0)
    negative_frames = sum(1 for value in margins if value < 0.0)
    sign_consistency = max(positive_frames, negative_frames) / max(1, len(margins))
    result = {
        "frame_count_norm": clip01(len(by_frame) / 3.0),
        "margin_mean": mean(margins),
        "margin_min": min(margins) if margins else 0.0,
        "margin_std": std(margins),
        "support_mean": mean(support),
        "support_std": std(support),
        "hazard_mean": mean(hazards),
        "hazard_max": max(hazards) if hazards else 0.0,
        "sign_consistency": sign_consistency,
    }
    for key, value in result.items():
        features[f"local.temporal_{prefix}.{key}"] = round_float(value)
    return result


def image_stats(v5: dict[str, Any], region: str, key: str) -> float:
    return num(v5, f"image_feature_summary.{region}.{key}")


def build_features(v2: dict[str, Any], v31: dict[str, Any], v4: dict[str, Any], v5: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    tokens = [token for token in v2.get("top_local_tokens") or [] if isinstance(token, dict)]
    center_tokens = [token for token in tokens if int(token.get("frame_offset") or 0) == 0]
    buckets: dict[str, list[dict[str, Any]]] = {"target": [], "structure": [], "free_space": [], "other": []}
    center_buckets: dict[str, list[dict[str, Any]]] = {"target": [], "structure": [], "free_space": [], "other": []}
    for token in tokens:
        buckets[token_bucket(token)].append(token)
    for token in center_tokens:
        center_buckets[token_bucket(token)].append(token)

    features: dict[str, float] = {}
    summary: dict[str, Any] = {
        "token_count": len(tokens),
        "center_token_count": len(center_tokens),
        "bucket_counts": {key: len(value) for key, value in buckets.items()},
        "center_bucket_counts": {key: len(value) for key, value in center_buckets.items()},
    }
    pooled: dict[str, Any] = {}
    for name in ["target", "structure", "free_space"]:
        pooled[name] = patch_pool(buckets[name], name, features)
        pooled[f"center_{name}"] = patch_pool(center_buckets[name], f"center_{name}", features)
        temporal_summary(buckets[name], name, features)
    summary["pooled_patch_summary"] = pooled

    target = pooled["target"]
    structure = pooled["structure"]
    center_target = pooled["center_target"]
    target_edge = image_stats(v5, "target", "edge_density")
    target_texture = image_stats(v5, "target", "texture_entropy")
    structure_edge = image_stats(v5, "structure", "edge_density")
    free_edge = image_stats(v5, "free_space", "edge_density")
    target_depth_quality = float(target.get("depth_quality_mean", 0.0) or 0.0)
    target_cluster = float(target.get("cluster_support_mean", 0.0) or 0.0)
    target_delta = float(target.get("support_delta_ratio", 0.0) or 0.0)
    structure_loss = features.get("local.structure.loss_pressure", 0.0)
    target_loss = features.get("local.target.loss_pressure", 0.0)
    ghost = num(v4, "ghost_smear_proxy_3d.ghost_smear_score")
    free_space_3d = num(v4, "free_space_violation_3d.free_space_violation_score")
    free_space_front = num(v31, "free_space_evidence.free_space_pressure")
    crossing_pressure = clip01(float(target.get("crossing_shift_p90_q90_px", 0.0) or 0.0) / 32.0)
    local_alignment = clip01(
        0.24 * features.get("local.target.stable_alignment_support", 0.0)
        + 0.20 * features.get("local.target.positive_delta_support", 0.0)
        + 0.16 * clip01(max(0.0, target_delta) * 4.0)
        + 0.14 * target_edge * target_depth_quality
        + 0.12 * target_texture * target_cluster
        + 0.08 * num(v4, "multi_sweep_occupancy_consistency.occupancy_consistency_score")
        + 0.06 * num(v31, "cluster_evidence.connected_support_ratio")
    )
    harm_pressure = clip01(
        0.24 * target_loss
        + 0.20 * structure_loss
        + 0.16 * ghost
        + 0.16 * free_space_3d
        + 0.10 * free_space_front
        + 0.08 * crossing_pressure
        + 0.06 * num(v2, "temporal_evidence.temporal_conflict_score")
    )
    quality_change = clip01(
        0.25 * max(0.0, float(center_target.get("body_quality_delta_mean", 0.0) or 0.0))
        + 0.22 * max(0.0, num(v2, "paired_projection_evidence.recovery_gain"))
        + 0.18 * target_edge
        + 0.15 * target_texture
        + 0.12 * features.get("local.temporal_target.sign_consistency", 0.0)
        + 0.08 * features.get("local.target.semantic_confidence_mean", 0.0)
    )
    r4_pressure = clip01(
        0.32 * free_space_3d
        + 0.24 * ghost
        + 0.18 * max(0.0, -float(structure.get("support_delta_ratio", 0.0) or 0.0))
        + 0.14 * features.get("local.structure.loss_pressure", 0.0)
        + 0.12 * free_space_front
    )
    no_change_pressure = clip01(
        0.30 * float(target.get("shared_ratio", 0.0) or 0.0)
        + 0.22 * float(target.get("stay_ratio_mean", 0.0) or 0.0)
        + 0.18 * (1.0 - clip01(abs(target_delta) * 6.0))
        + 0.14 * (1.0 - clip01(num(v2, "paired_projection_evidence.paired_delta_margin") + 0.5))
        + 0.10 * (1.0 - quality_change)
        + 0.06 * (1.0 - harm_pressure)
    )
    uncertainty = clip01(
        0.22 * (1.0 - clip01(len(buckets["target"]) / 4.0))
        + 0.18 * (1.0 - features.get("local.target.semantic_confidence_mean", 0.0))
        + 0.18 * float(target.get("depth_ambiguity_mean", 0.0) or 0.0)
        + 0.14 * num(v2, "Uncertainty_v2")
        + 0.12 * num(v4, "raw_3d_scores.raw_3d_uncertainty_score")
        + 0.08 * (1.0 - max(target_edge, structure_edge, free_edge))
        + 0.08 * features.get("local.temporal_target.margin_std", 0.0)
    )
    features.update({
        "local.cross.target_image_edge_x_depth_quality": round_float(target_edge * target_depth_quality),
        "local.cross.target_image_texture_x_cluster": round_float(target_texture * target_cluster),
        "local.cross.target_delta_x_image_edge": round_float(max(0.0, target_delta) * target_edge),
        "local.cross.structure_loss_x_ghost": round_float(structure_loss * ghost),
        "local.cross.free_space_pressure_max": round_float(max(free_space_3d, free_space_front)),
        "local.cross.target_vs_structure_edge": round_float(target_edge - structure_edge),
        "v5_1.inherited.v5_image_support_score": num(v5, "v5_heuristic_scores.image_support_score"),
        "v5_1.inherited.v5_pointcloud_support_score": num(v5, "v5_heuristic_scores.pointcloud_support_score"),
        "v5_1.inherited.v5_paired_delta_support_score": num(v5, "v5_heuristic_scores.paired_delta_support_score"),
        "v5_1.inherited.v31_connected_support_ratio": num(v31, "cluster_evidence.connected_support_ratio"),
        "v5_1.inherited.v4_occupancy_consistency_score": num(
            v4, "multi_sweep_occupancy_consistency.occupancy_consistency_score"
        ),
        "v5_1.inherited.v4_cluster_compactness_score": num(v4, "cluster_compactness_3d.cluster_compactness_score"),
    })
    heuristic = {
        "local_alignment_score": round_float(local_alignment),
        "local_harm_pressure_score": round_float(harm_pressure),
        "r1_r5_quality_change_score": round_float(quality_change),
        "r4_pressure_score": round_float(r4_pressure),
        "local_no_change_pressure_score": round_float(no_change_pressure),
        "local_uncertainty_score": round_float(uncertainty),
        "local_accept_margin": round_float(local_alignment + 0.20 * quality_change - 0.85 * harm_pressure - 0.35 * r4_pressure - 0.20 * no_change_pressure - 0.18 * uncertainty),
    }
    summary["representation_notes"] = [
        "patch_level_pooling_from_frozen_semantic_regions",
        "current_candidate_projection_pair_local_alignment",
        "image_edge_texture_crossed_with_point_support",
        "explicit_harm_no_change_and_r4_pressure_heads_for_audit",
    ]
    return {key: round_float(value) for key, value in sorted(features.items())}, {
        "local_patch_summary": summary,
        "v5_1_heuristic_scores": heuristic,
    }


def build_payload(v2: dict[str, Any], v31: dict[str, Any], v4: dict[str, Any], v5: dict[str, Any]) -> dict[str, Any]:
    features, extra = build_features(v2, v31, v4, v5)
    payload = {
        "schema_version": "calibguard.stage9_v5_1_local_alignment_feature_cache.v1",
        "evidence_version": "stage9_v5_1_local_alignment_prewrite_features.v1",
        "candidate_id": v2.get("candidate_id"),
        "sample_token": v2.get("sample_token"),
        "split": v2.get("split"),
        "source_evidence_versions": {
            "stage9_v2": v2.get("evidence_version"),
            "stage9_v3_1": v31.get("evidence_version"),
            "stage9_v4": v4.get("evidence_version"),
            "stage9_v5": v5.get("evidence_version"),
        },
        "source_boundary": (
            "pre-writeback v5.1 local alignment features from frozen semantic patches, CAM_FRONT image statistics, "
            "current/candidate projection-pair fields, Stage 9 v3.1 raw geometry, and Stage 9 v4 10-sweep LiDAR "
            "evidence only; no Stage 5 labels, GT boxes, downstream metrics, detector internals, or upstream scores"
        ),
        "representation": {
            "stage": "Stage 9 v5.1 Local Image-Pointcloud Alignment Representation",
            "unit": "semantic_patch_x_temporal_frame_x_current_candidate_projection_pair",
            "purpose": "separate safe local alignment improvement from harmful visible sensor change before any Stage 10 policy tuning",
        },
        **extra,
        "frozen_feature_vector": features,
    }
    assert_no_prewriteback_leakage(payload, context="Stage 9 v5.1 local alignment feature cache")
    return payload


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    v2_rows = load_rows(args.stage9_v2, args.max_rows)
    v31_index = load_index(args.stage9_v31)
    v4_index = load_index(args.stage9_v4)
    v5_index = load_index(args.stage9_v5)
    rows: list[dict[str, Any]] = []
    missing_v31 = 0
    missing_v4 = 0
    missing_v5 = 0
    for index, v2 in enumerate(v2_rows, start=1):
        candidate_id = str(v2.get("candidate_id") or "")
        v31 = v31_index.get(candidate_id)
        v4 = v4_index.get(candidate_id)
        v5 = v5_index.get(candidate_id)
        if v31 is None:
            missing_v31 += 1
            continue
        if v4 is None:
            missing_v4 += 1
            continue
        if v5 is None:
            missing_v5 += 1
            continue
        try:
            rows.append(build_payload(v2, v31, v4, v5))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"row {index} {candidate_id}: {type(exc).__name__}: {exc}")
            if len(failures) >= 12:
                break
    written = write_jsonl(args.output, rows)
    feature_names = sorted((rows[0].get("frozen_feature_vector") or {}).keys()) if rows else []
    report = {
        "schema_version": "calibguard.stage9_v5_1_local_alignment_feature_cache_report.v1",
        "ready": written > 0 and not failures and missing_v31 == 0 and missing_v4 == 0 and missing_v5 == 0,
        "stage": "Stage 9 v5.1 Local Image-Pointcloud Alignment Representation",
        "claim_boundary": (
            "This generator creates pre-writeback local patch-pair features only. It does not train with Stage 5 labels "
            "and does not read GT boxes, downstream detector outputs, downstream metrics, detector internals, or upstream scores."
        ),
        "inputs": {
            "stage9_v2": rel(args.stage9_v2),
            "stage9_v3_1": rel(args.stage9_v31),
            "stage9_v4": rel(args.stage9_v4),
            "stage9_v5": rel(args.stage9_v5),
        },
        "output": rel(args.output),
        "rows_requested": len(v2_rows),
        "rows_written": written,
        "unique_samples": len({row.get("sample_token") for row in rows}),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "missing_stage9_v3_1_rows": missing_v31,
        "missing_stage9_v4_rows": missing_v4,
        "missing_stage9_v5_rows": missing_v5,
        "representation_components": [
            "semantic_patch_level_pooling",
            "current_candidate_local_support_delta",
            "image_edge_texture_x_point_support",
            "temporal_patch_consistency",
            "explicit_harm_no_change_and_r4_pressure_proxies",
        ],
        "state_marker": "audit_stage9_v5_1_local_alignment_and_harm_suppression",
        "failures": failures,
    }
    write_json(args.report, report)
    print(json.dumps({
        "ready": report["ready"],
        "rows_written": written,
        "unique_samples": report["unique_samples"],
        "feature_count": report["feature_count"],
        "failure_count": len(failures),
        "state_marker": report["state_marker"],
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    print(f"wrote {rel(args.report)}")
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
