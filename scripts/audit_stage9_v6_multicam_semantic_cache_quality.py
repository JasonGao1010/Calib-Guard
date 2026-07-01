#!/usr/bin/env python3
"""Audit Stage 9 v6 non-front semantic-cache quality."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe_report.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_quality_audit.json"

NON_FRONT_CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--probe-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-cache-coverage", type=float, default=0.95)
    parser.add_argument("--min-majority-usable", type=float, default=0.50)
    parser.add_argument("--max-median-low-confidence", type=float, default=0.90)
    parser.add_argument("--min-median-support-projected-fraction", type=float, default=0.001)
    parser.add_argument("--support-camera-threshold", type=float, default=0.005)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def fraction(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round_float(numerator / denominator)


def nested(row: dict[str, Any], *keys: str) -> Any:
    value: Any = row
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def value_stats(values: list[float | None]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p75": None, "p90": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "p90": round_float(float(np.quantile(arr, 0.90))),
    }


def summarize_group(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    support_fractions = [
        as_float(nested(row, "projected_semantics", "shared_candidate", "support_fraction")) for row in rows
    ]
    target_fractions = [
        as_float(nested(row, "projected_semantics", "shared_candidate", "target_fraction")) for row in rows
    ]
    structure_fractions = [
        as_float(nested(row, "projected_semantics", "shared_candidate", "structure_fraction")) for row in rows
    ]
    low_conf_projected = [
        as_float(nested(row, "projected_semantics", "shared_candidate", "low_confidence_fraction")) for row in rows
    ]
    low_conf_image = [as_float(nested(row, "semantic_quality", "low_confidence_ratio")) for row in rows]
    target_components = [as_float(nested(row, "semantic_quality", "components", "target", "component_count")) for row in rows]
    structure_components = [
        as_float(nested(row, "semantic_quality", "components", "structure", "component_count")) for row in rows
    ]
    support_components = [as_float(nested(row, "semantic_quality", "components", "support", "component_count")) for row in rows]
    projected_points = [as_float(nested(row, "projection", "candidate_projected_points")) for row in rows]
    return {
        "rows": len(rows),
        "image_readable_fraction": fraction(sum(1 for row in rows if row.get("image_readable")), len(rows)),
        "cache_ready_fraction": fraction(sum(1 for row in rows if row.get("cache_ready")), len(rows)),
        "projection_aligned_fraction": fraction(sum(1 for row in rows if row.get("projection_aligned")), len(rows)),
        "usable_projected_semantics_fraction": fraction(
            sum(1 for row in rows if row.get("usable_projected_semantics")), len(rows)
        ),
        "candidate_projected_points": value_stats(projected_points),
        "shared_candidate_support_fraction": value_stats(support_fractions),
        "shared_candidate_target_fraction": value_stats(target_fractions),
        "shared_candidate_structure_fraction": value_stats(structure_fractions),
        "shared_candidate_low_confidence_fraction": value_stats(low_conf_projected),
        "image_low_confidence_ratio": value_stats(low_conf_image),
        "component_counts": {
            "target": value_stats(target_components),
            "structure": value_stats(structure_components),
            "support": value_stats(support_components),
        },
        "supportful_rows_fraction": fraction(
            sum(1 for value in support_fractions if value is not None and value >= args.support_camera_threshold),
            len(rows),
        ),
    }


def cross_camera_summary(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("candidate_id") or "")].append(row)
    candidate_summaries: list[dict[str, Any]] = []
    for candidate_id, items in sorted(grouped.items()):
        support_items = []
        for item in items:
            support_fraction = as_float(
                nested(item, "projected_semantics", "shared_candidate", "support_fraction")
            )
            candidate_points = as_float(nested(item, "projection", "candidate_projected_points")) or 0.0
            support_items.append((support_fraction or 0.0, candidate_points, str(item.get("camera") or "")))
        support_items.sort(reverse=True)
        best_support, best_points, best_camera = support_items[0] if support_items else (0.0, 0.0, "")
        support_camera_count = sum(
            1 for support_fraction, _, _ in support_items if support_fraction >= args.support_camera_threshold
        )
        cache_ready_count = sum(1 for item in items if item.get("cache_ready"))
        usable_count = sum(1 for item in items if item.get("usable_projected_semantics"))
        candidate_summaries.append(
            {
                "candidate_id": candidate_id,
                "cohort": str(items[0].get("cohort") or ""),
                "camera_rows": len(items),
                "cache_ready_camera_count": cache_ready_count,
                "usable_camera_count": usable_count,
                "support_camera_count": support_camera_count,
                "best_support_camera": best_camera,
                "best_support_fraction": round_float(best_support),
                "best_candidate_projected_points": round_float(best_points),
            }
        )
    missed = [item for item in candidate_summaries if item["cohort"] == "missed_beneficial"]
    primary = missed if missed else candidate_summaries
    primary_name = "missed_beneficial" if missed else "all_candidates"
    return {
        "candidate_count": len(candidate_summaries),
        "missed_beneficial_candidate_count": len(missed),
        "primary_quality_cohort": primary_name,
        "all_candidates": {
            "any_cache_ready_fraction": fraction(
                sum(1 for item in candidate_summaries if item["cache_ready_camera_count"] > 0),
                len(candidate_summaries),
            ),
            "any_usable_fraction": fraction(
                sum(1 for item in candidate_summaries if item["usable_camera_count"] > 0),
                len(candidate_summaries),
            ),
            "two_or_more_support_cameras_fraction": fraction(
                sum(1 for item in candidate_summaries if item["support_camera_count"] >= 2),
                len(candidate_summaries),
            ),
        },
        "missed_beneficial": {
            "any_cache_ready_fraction": fraction(
                sum(1 for item in missed if item["cache_ready_camera_count"] > 0),
                len(missed),
            ),
            "any_usable_fraction": fraction(sum(1 for item in missed if item["usable_camera_count"] > 0), len(missed)),
            "two_or_more_support_cameras_fraction": fraction(
                sum(1 for item in missed if item["support_camera_count"] >= 2),
                len(missed),
            ),
            "support_camera_count": value_stats([float(item["support_camera_count"]) for item in missed]),
            "best_support_fraction": value_stats([float(item["best_support_fraction"] or 0.0) for item in missed]),
            "best_candidate_projected_points": value_stats(
                [float(item["best_candidate_projected_points"] or 0.0) for item in missed]
            ),
        },
        "primary_quality_candidates": {
            "candidate_count": len(primary),
            "any_cache_ready_fraction": fraction(
                sum(1 for item in primary if item["cache_ready_camera_count"] > 0),
                len(primary),
            ),
            "any_usable_fraction": fraction(sum(1 for item in primary if item["usable_camera_count"] > 0), len(primary)),
            "two_or_more_support_cameras_fraction": fraction(
                sum(1 for item in primary if item["support_camera_count"] >= 2),
                len(primary),
            ),
            "support_camera_count": value_stats([float(item["support_camera_count"]) for item in primary]),
            "best_support_fraction": value_stats([float(item["best_support_fraction"] or 0.0) for item in primary]),
            "best_candidate_projected_points": value_stats(
                [float(item["best_candidate_projected_points"] or 0.0) for item in primary]
            ),
        },
        "best_camera_counts": dict(Counter(item["best_support_camera"] for item in missed if item["best_support_camera"])),
        "candidate_examples": candidate_summaries[:12],
    }


def main() -> None:
    args = parse_args()
    rows = iter_jsonl(args.rows)
    probe_report = read_json(args.probe_report)
    failures: list[str] = []
    if not probe_report.get("ready"):
        failures.append("v6 semantic-cache minimum loop report is not ready")
    if not rows:
        failures.append("v6 semantic-cache camera rows are missing")

    by_cohort = defaultdict(list)
    by_camera = defaultdict(list)
    for row in rows:
        by_cohort[str(row.get("cohort") or "")].append(row)
        by_camera[str(row.get("camera") or "")].append(row)

    cohort_quality = {cohort: summarize_group(items, args) for cohort, items in sorted(by_cohort.items())}
    camera_quality = {camera: summarize_group(by_camera.get(camera, []), args) for camera in NON_FRONT_CAMERAS}
    global_quality = summarize_group(rows, args)
    cross_camera = cross_camera_summary(rows, args)

    cache_loop_ready = bool(
        probe_report.get("ready")
        and (global_quality.get("cache_ready_fraction") or 0.0) >= args.min_cache_coverage
        and all((camera_quality[camera].get("cache_ready_fraction") or 0.0) >= args.min_cache_coverage for camera in NON_FRONT_CAMERAS)
    )
    primary_any_usable = (
        cross_camera.get("primary_quality_candidates") or {}
    ).get("any_usable_fraction")
    support_median = (global_quality.get("shared_candidate_support_fraction") or {}).get("median")
    low_conf_median = (global_quality.get("image_low_confidence_ratio") or {}).get("median")
    semantic_region_quality_ready = bool(
        cache_loop_ready
        and primary_any_usable is not None
        and primary_any_usable >= args.min_majority_usable
        and support_median is not None
        and support_median >= args.min_median_support_projected_fraction
        and low_conf_median is not None
        and low_conf_median <= args.max_median_low_confidence
    )
    if not cache_loop_ready:
        failures.append("non-front semantic cache coverage is not ready enough for v6")
    if cache_loop_ready and not semantic_region_quality_ready:
        failures.append("semantic regions are cached but not yet usable enough for visibility-guided dense correspondence")

    audit = {
        "schema_version": "calibguard.stage9_v6_multicam_semantic_cache_quality_audit.v1",
        "ready": bool(semantic_region_quality_ready and not failures),
        "stage": "Stage 9 v6 Multicam Semantic Cache Quality Audit",
        "claim_boundary": (
            "This audit checks whether non-front projection visibility has usable frozen semantic context. "
            "It is not Stage 10, not DeepSets, and not evidence that multicam improves ordinary retention by itself."
        ),
        "inputs": {
            "camera_rows": rel(args.rows),
            "probe_report": rel(args.probe_report),
        },
        "thresholds": {
            "min_cache_coverage": args.min_cache_coverage,
            "min_majority_usable": args.min_majority_usable,
            "max_median_low_confidence": args.max_median_low_confidence,
            "min_median_support_projected_fraction": args.min_median_support_projected_fraction,
            "support_camera_threshold": args.support_camera_threshold,
        },
        "cache_loop_ready": cache_loop_ready,
        "semantic_region_quality_ready": semantic_region_quality_ready,
        "global_quality": global_quality,
        "cohort_quality": cohort_quality,
        "camera_quality": camera_quality,
        "cross_camera_consistency": cross_camera,
        "stage10_unblocked": False,
        "deepsets_started": False,
        "failure_count": len(failures),
        "failures": failures,
        "state_marker": (
            "run_stage9_v6_visibility_guided_dense_correspondence_probe"
            if semantic_region_quality_ready and not failures
            else "inspect_or_repair_stage9_v6_multicam_semantic_region_quality"
        ),
    }
    write_json(args.output, audit)


if __name__ == "__main__":
    main()
