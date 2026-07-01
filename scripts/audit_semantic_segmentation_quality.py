#!/usr/bin/env python3
"""Audit frozen semantic segmentation quality before downstream fusion.

The audit only reads pre-writeback inputs and existing target-semantic evidence
sample tokens. It does not load effect targets, detector outputs, GT boxes, or
downstream metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_target_semantic_temporal_evidence as temporal  # noqa: E402
from calibguard.io import iter_jsonl, write_json  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "semantic_segmentation_quality_audit.json"
GROUPS = ("target_object", "target_adjacent_geometry", "background_low_value", "uncertain")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataroot", type=Path, default=temporal.NUSCENES_ROOT)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--disable-semantic-cache", action="store_true")
    parser.add_argument("--semantic-local-files-only", action="store_true", default=True)
    parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--semantic-min-confidence", type=float, default=0.35)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--component-min-area-ratio", type=float, default=0.00015)
    parser.add_argument("--tiny-component-area-ratio", type=float, default=0.00004)
    parser.add_argument("--low-confidence-warn-ratio", type=float, default=0.45)
    parser.add_argument("--fragmented-component-warn-count", type=int, default=24)
    parser.add_argument("--weak-target-warn-ratio", type=float, default=0.002)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def collect_sample_tokens(evidence_path: Path) -> list[str]:
    tokens: set[str] = set()
    for row in iter_jsonl(evidence_path):
        sample_token = str(row.get("sample_token") or "")
        if sample_token:
            tokens.add(sample_token)
        token_summary = row.get("token_summary", {})
        if not isinstance(token_summary, dict):
            continue
        frame_summaries = token_summary.get("frame_summaries", [])
        if not isinstance(frame_summaries, list):
            continue
        for frame in frame_summaries:
            if isinstance(frame, dict) and frame.get("sample_token"):
                tokens.add(str(frame["sample_token"]))
    return sorted(tokens)


def group_masks(
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    min_confidence: float,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    high_confidence = confidence_map >= float(min_confidence)
    masks = {group: np.zeros(class_map.shape, dtype=bool) for group in GROUPS}
    masks["uncertain"] |= ~high_confidence
    for class_id in sorted(int(value) for value in np.unique(class_map)):
        class_name = id_to_name.get(class_id, f"class_{class_id}")
        group = temporal.class_group(class_name)
        masks[group] |= (class_map == class_id) & high_confidence
    return masks, high_confidence


def connected_component_stats(mask: np.ndarray, image_area: int, args: argparse.Namespace) -> dict[str, Any]:
    import cv2

    binary = np.asarray(mask, dtype=np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = [int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)]
    min_area = max(1, int(args.component_min_area_ratio * image_area))
    tiny_area = max(1, int(args.tiny_component_area_ratio * image_area))
    usable = [area for area in areas if area >= min_area]
    tiny = [area for area in areas if area < tiny_area]
    area_sum = sum(areas)
    return {
        "component_count": len(areas),
        "usable_component_count": len(usable),
        "tiny_component_count": len(tiny),
        "tiny_component_ratio": round(len(tiny) / max(1, len(areas)), 6),
        "largest_area_ratio": round(max(areas, default=0) / max(1, image_area), 6),
        "mean_component_area_ratio": round(mean([area / max(1, image_area) for area in areas]), 6),
        "total_area_ratio": round(area_sum / max(1, image_area), 6),
    }


def summarize_classes(
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    min_confidence: float,
    total: int,
) -> list[dict[str, Any]]:
    high_confidence = confidence_map >= float(min_confidence)
    counts: Counter[int] = Counter(int(value) for value in class_map[high_confidence])
    rows = []
    for class_id, count in counts.most_common(8):
        class_name = id_to_name.get(class_id, f"class_{class_id}")
        rows.append(
            {
                "class_name": class_name,
                "group": temporal.class_group(class_name),
                "pixel_ratio": round(count / max(1, total), 6),
            }
        )
    low_count = int((~high_confidence).sum())
    if low_count:
        rows.append(
            {
                "class_name": "low_confidence_uncertain",
                "group": "uncertain",
                "pixel_ratio": round(low_count / max(1, total), 6),
            }
        )
    return rows


def summarize_frame(
    sample_token: str,
    image_path: Path,
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    total = int(class_map.size)
    masks, high_confidence = group_masks(class_map, confidence_map, id_to_name, args.semantic_min_confidence)
    group_ratios = {
        group: round(int(masks[group].sum()) / max(1, total), 6)
        for group in GROUPS
    }
    target_stats = connected_component_stats(masks["target_object"], total, args)
    geometry_stats = connected_component_stats(masks["target_adjacent_geometry"], total, args)
    low_confidence_ratio = int((~high_confidence).sum()) / max(1, total)
    warnings: list[str] = []
    if low_confidence_ratio >= args.low_confidence_warn_ratio:
        warnings.append("high_low_confidence_ratio")
    if target_stats["component_count"] >= args.fragmented_component_warn_count and target_stats["total_area_ratio"] >= args.weak_target_warn_ratio:
        warnings.append("target_fragmentation_risk")
    if target_stats["total_area_ratio"] < args.weak_target_warn_ratio:
        warnings.append("weak_or_absent_target_semantics")
    if target_stats["tiny_component_ratio"] >= 0.50 and target_stats["component_count"] >= 8:
        warnings.append("many_tiny_target_components")
    return {
        "sample_token": sample_token,
        "image_path": str(image_path),
        "image_shape": [int(class_map.shape[0]), int(class_map.shape[1])],
        "semantic_confidence_mean": round(float(np.mean(confidence_map)), 6),
        "semantic_confidence_p10": round(quantile([float(value) for value in confidence_map.reshape(-1)], 0.10), 6),
        "low_confidence_ratio": round(float(low_confidence_ratio), 6),
        "group_ratios": group_ratios,
        "target_components": target_stats,
        "geometry_components": geometry_stats,
        "top_class_names": summarize_classes(class_map, confidence_map, id_to_name, args.semantic_min_confidence, total),
        "warnings": warnings,
    }


def aggregate_frames(frames: list[dict[str, Any]]) -> dict[str, Any]:
    low_conf = [float(frame["low_confidence_ratio"]) for frame in frames]
    target_area = [float(frame["target_components"]["total_area_ratio"]) for frame in frames]
    target_counts = [float(frame["target_components"]["component_count"]) for frame in frames]
    tiny_ratios = [float(frame["target_components"]["tiny_component_ratio"]) for frame in frames]
    group_values = {
        group: [float(frame["group_ratios"][group]) for frame in frames]
        for group in GROUPS
    }
    warning_counts = Counter(warning for frame in frames for warning in frame["warnings"])
    return {
        "frames_analyzed": len(frames),
        "low_confidence_ratio_mean": round(mean(low_conf), 6),
        "low_confidence_ratio_p90": round(quantile(low_conf, 0.90), 6),
        "low_confidence_ratio_max": round(max(low_conf, default=0.0), 6),
        "target_area_ratio_mean": round(mean(target_area), 6),
        "target_area_ratio_p10": round(quantile(target_area, 0.10), 6),
        "target_area_ratio_p90": round(quantile(target_area, 0.90), 6),
        "target_component_count_mean": round(mean(target_counts), 6),
        "target_component_count_p90": round(quantile(target_counts, 0.90), 6),
        "target_tiny_component_ratio_mean": round(mean(tiny_ratios), 6),
        "group_ratio_means": {
            group: round(mean(values), 6)
            for group, values in group_values.items()
        },
        "warning_counts": dict(sorted(warning_counts.items())),
    }


def pick_examples(frames: list[dict[str, Any]], warning: str, limit: int = 8) -> list[dict[str, Any]]:
    rows = [frame for frame in frames if warning in frame["warnings"]]
    if warning == "high_low_confidence_ratio":
        rows.sort(key=lambda frame: float(frame["low_confidence_ratio"]), reverse=True)
    elif warning == "target_fragmentation_risk":
        rows.sort(key=lambda frame: int(frame["target_components"]["component_count"]), reverse=True)
    else:
        rows.sort(key=lambda frame: float(frame["target_components"]["total_area_ratio"]))
    return [
        {
            "sample_token": row["sample_token"],
            "low_confidence_ratio": row["low_confidence_ratio"],
            "target_area_ratio": row["target_components"]["total_area_ratio"],
            "target_component_count": row["target_components"]["component_count"],
            "target_tiny_component_ratio": row["target_components"]["tiny_component_ratio"],
            "top_class_names": row["top_class_names"][:4],
        }
        for row in rows[:limit]
    ]


def main() -> None:
    args = parse_args()
    sample_tokens = collect_sample_tokens(args.evidence)
    if args.max_samples > 0:
        sample_tokens = sample_tokens[: args.max_samples]
    _, sensors_by_sample, _ = temporal.load_metadata(args.dataroot)
    segmenter = temporal.build_segmenter(args)

    frames: list[dict[str, Any]] = []
    missing_samples: list[str] = []
    failures: list[str] = []
    for sample_token in sample_tokens:
        sensor = sensors_by_sample.get(sample_token, {}).get("CAM_FRONT")
        if sensor is None or not sensor.image_path.exists():
            missing_samples.append(sample_token)
            continue
        try:
            class_map, confidence_map = temporal.segment_image(sensor.image_path, segmenter, args)
            frames.append(
                summarize_frame(
                    sample_token,
                    sensor.image_path,
                    class_map,
                    confidence_map,
                    segmenter.id_to_name,
                    args,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{sample_token}: {type(exc).__name__}: {exc}")

    aggregate = aggregate_frames(frames)
    warning_counts = aggregate.get("warning_counts", {})
    high_low_conf = int(warning_counts.get("high_low_confidence_ratio", 0) or 0)
    fragment_risk = int(warning_counts.get("target_fragmentation_risk", 0) or 0)
    weak_target = int(warning_counts.get("weak_or_absent_target_semantics", 0) or 0)
    analyzed = max(1, len(frames))
    fusion_ready = (
        bool(frames)
        and not failures
        and high_low_conf / analyzed <= 0.35
        and fragment_risk / analyzed <= 0.35
    )
    result = {
        "schema_version": "calibguard.semantic_segmentation_quality_audit.v1",
        "ready": bool(frames) and not failures,
        "active_mainline": "Stage 9 visibility-guided semantic-temporal evidence route",
        "claim_boundary": (
            "pre-writeback frozen semantic segmentation quality audit only; no effect targets, "
            "GT boxes, detector outputs, or downstream metrics are loaded"
        ),
        "input_evidence": rel(args.evidence),
        "semantic_model": args.semantic_model,
        "semantic_model_source": segmenter.model_id,
        "semantic_model_dir": str(args.semantic_model_dir),
        "semantic_model_dir_ready": temporal.semantic_model_dir_ready(args.semantic_model_dir),
        "semantic_cache_dir": str(args.semantic_cache_dir),
        "semantic_min_confidence": args.semantic_min_confidence,
        "confidence_gating": {
            "low_confidence_pixels_route_to": "uncertain",
            "high_confidence_pixels_keep_class_names": True,
        },
        "samples_requested": len(sample_tokens),
        "frames_analyzed": len(frames),
        "missing_samples": missing_samples[:20],
        "failure_count": len(failures),
        "failures": failures[:20],
        "aggregate": aggregate,
        "risk_examples": {
            "high_low_confidence_ratio": pick_examples(frames, "high_low_confidence_ratio"),
            "target_fragmentation_risk": pick_examples(frames, "target_fragmentation_risk"),
            "weak_or_absent_target_semantics": pick_examples(frames, "weak_or_absent_target_semantics"),
            "many_tiny_target_components": pick_examples(frames, "many_tiny_target_components"),
        },
        "fusion_readiness": {
            "ready_for_fusion_with_visible_warnings": fusion_ready,
            "high_low_confidence_frame_fraction": round(high_low_conf / analyzed, 6),
            "target_fragmentation_frame_fraction": round(fragment_risk / analyzed, 6),
            "weak_target_frame_fraction": round(weak_target / analyzed, 6),
            "standalone_decision_status": "not_claimed_by_this_audit",
        },
        "state_marker": (
            "keep_frozen_semantics_and_run_stage9_v6_multicam_semantic_cache_and_visibility_guided_dense_probe"
            if fusion_ready
            else "inspect_risk_examples_then_tighten_semantic_region_merging_or_confidence_thresholds"
        ),
    }
    assert_no_prewriteback_leakage(result, context="semantic segmentation quality audit")
    write_json(args.output, result)
    print(json.dumps({"ready": result["ready"], "fusion_ready": fusion_ready, "frames_analyzed": len(frames)}, indent=2, ensure_ascii=False))
    if failures or not frames:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
