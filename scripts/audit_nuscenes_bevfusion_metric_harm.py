#!/usr/bin/env python3
"""Audit official 10-sweep BEVFusion metric-harm manifest/results."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_MANIFEST = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
DEFAULT_RESULTS = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_audit.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Audit official 10-sweep BEVFusion metric harm")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-rows", type=int, default=1)
    parser.add_argument("--allow-partial-results", action="store_true")
    parser.add_argument("--require-formal-ready", action="store_true")
    parser.add_argument("--claim-boundary", type=str, default="official_10sweep_bevfusion_sample_metric_harm")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                rows.append({"__json_error__": f"{path}:{line_no}: {exc}"})
    return rows


def ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(row.get("candidate_id")) for row in rows if row.get("candidate_id")}


def has_semantic_fields(row: dict[str, Any]) -> bool:
    metrics = row.get("effect_metrics_by_match_distance_m")
    current_metric = row.get("current_metric", {})
    candidate_metric = row.get("candidate_metric", {})
    if not isinstance(metrics, dict) or not metrics:
        return False
    if not isinstance(current_metric.get("per_class_matched_gt"), dict):
        return False
    if not isinstance(candidate_metric.get("per_class_matched_gt"), dict):
        return False
    for bundle in metrics.values():
        if not isinstance(bundle, dict):
            return False
        current_bundle = bundle.get("current_metric", {})
        candidate_bundle = bundle.get("candidate_metric", {})
        if not isinstance(current_bundle.get("per_class_matched_gt"), dict):
            return False
        if not isinstance(candidate_bundle.get("per_class_matched_gt"), dict):
            return False
    return True


def legacy_stage4_label_fields(row: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    for key in ("metric_label", "label_rule", "effect_label_protocol"):
        if key in row:
            fields.append(key)
    metrics = row.get("effect_metrics_by_match_distance_m")
    if isinstance(metrics, dict):
        for distance, bundle in metrics.items():
            if isinstance(bundle, dict) and "semantic_effect_label" in bundle:
                fields.append(f"effect_metrics_by_match_distance_m.{distance}.semantic_effect_label")
    return fields


def index_ranges(indices: list[int], manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranges: list[dict[str, Any]] = []
    if not indices:
        return ranges
    start = prev = indices[0]
    for index in indices[1:]:
        if index == prev + 1:
            prev = index
            continue
        ranges.append(
            {
                "start_index": start,
                "end_index": prev,
                "count": prev - start + 1,
                "start_candidate_id": manifest[start].get("candidate_id"),
                "end_candidate_id": manifest[prev].get("candidate_id"),
            }
        )
        start = prev = index
    ranges.append(
        {
            "start_index": start,
            "end_index": prev,
            "count": prev - start + 1,
            "start_candidate_id": manifest[start].get("candidate_id"),
            "end_candidate_id": manifest[prev].get("candidate_id"),
        }
    )
    return ranges


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidates = read_jsonl(args.candidates)
    manifest = read_jsonl(args.manifest)
    results = read_jsonl(args.results)

    failures: list[str] = []
    for name, rows in (("manifest", manifest), ("results", results)):
        errors = [row["__json_error__"] for row in rows if "__json_error__" in row]
        failures.extend(errors[:5])
        duplicate_count = len([row for row in rows if row.get("candidate_id")]) - len(ids(rows))
        if duplicate_count:
            failures.append(f"{name} has duplicate candidate IDs: {duplicate_count}")

    candidate_ids = ids(candidates)
    manifest_ids = ids(manifest)
    result_ids = ids(results)
    result_by_id = {str(row.get("candidate_id")): row for row in results if row.get("candidate_id")}
    missing_candidate = sorted((manifest_ids | result_ids) - candidate_ids)
    missing_results = sorted(manifest_ids - result_ids)
    extra_results = sorted(result_ids - manifest_ids)
    if missing_candidate:
        failures.append(f"rows absent from candidate cache: {len(missing_candidate)}")
    if missing_results and not args.allow_partial_results:
        failures.append(f"manifest rows without metric result: {len(missing_results)}")
    if extra_results:
        failures.append(f"result rows absent from manifest: {len(extra_results)}")
    order_mismatches: list[dict[str, Any]] = []
    if len(results) == len(manifest):
        for index, (manifest_row, result_row) in enumerate(zip(manifest, results, strict=True)):
            manifest_id = str(manifest_row.get("candidate_id"))
            result_id = str(result_row.get("candidate_id"))
            if manifest_id != result_id:
                order_mismatches.append(
                    {
                        "index": index,
                        "manifest_candidate_id": manifest_id,
                        "result_candidate_id": result_id,
                    }
                )
                if len(order_mismatches) >= 5:
                    break
    if order_mismatches:
        failures.append("result row order does not match manifest order")

    result_required = {
        "current_metric",
        "candidate_metric",
        "metric_delta",
        "metric_route",
        "claim_boundary",
    }
    legacy_label_field_rows = 0
    first_legacy_label_fields: list[dict[str, Any]] = []
    for row in results:
        if "__json_error__" in row:
            continue
        missing = sorted(result_required - set(row))
        if missing:
            failures.append(f"{row.get('candidate_id')}: missing result fields {missing}")
            continue
        if args.claim_boundary not in str(row.get("claim_boundary", "")):
            failures.append(f"{row.get('candidate_id')}: unexpected claim boundary {row.get('claim_boundary')}")
        try:
            float(row.get("metric_delta"))
        except (TypeError, ValueError):
            failures.append(f"{row.get('candidate_id')}: non-finite metric_delta")
        legacy_fields = legacy_stage4_label_fields(row)
        if legacy_fields:
            legacy_label_field_rows += 1
            if len(first_legacy_label_fields) < 5:
                first_legacy_label_fields.append(
                    {
                        "candidate_id": row.get("candidate_id"),
                        "fields": legacy_fields,
                    }
                )

    split_counts = Counter(str(row.get("split")) for row in results if row.get("split"))
    semantic_missing_indices = [
        index
        for index, row in enumerate(manifest)
        if str(row.get("candidate_id")) in result_by_id and not has_semantic_fields(result_by_id[str(row.get("candidate_id"))])
    ]
    if legacy_label_field_rows:
        failures.append(f"Stage 4 raw results still contain legacy label fields: {legacy_label_field_rows} rows")
    full_manifest_result_ready = not missing_results and not extra_results
    semantic_protocol_ready = not semantic_missing_indices and full_manifest_result_ready
    formal_ready = len(results) >= 3000 and split_counts.get("test", 0) >= 1000 and not failures
    if args.require_formal_ready and not formal_ready:
        failures.append("formal official 10-sweep metric-harm subset is not ready")
    ready = len(results) >= args.min_rows and not failures

    if ready and full_manifest_result_ready and semantic_protocol_ready:
        state_marker = "build_stage5_risk_optimal_effect_labels"
    elif ready and full_manifest_result_ready:
        state_marker = "run_or_backfill_multithreshold_semantic_effect_metrics"
    elif ready and missing_results:
        state_marker = "run_remaining_full_metric_harm_queue"
    elif ready and not formal_ready:
        state_marker = "scale_metric_harm_subset_to_3000"
    else:
        state_marker = "repair_metric_harm_results"

    output = {
        "schema_version": "calibguard.nuscenes_bevfusion_metric_harm_audit.v1",
        "ready": ready,
        "formal_ready": formal_ready,
        "claim_boundary": args.claim_boundary,
        "manifest_rows": len(manifest),
        "result_rows": len(results),
        "missing_result_rows": len(missing_results),
        "full_manifest_result_ready": full_manifest_result_ready,
        "manifest_order_ready": not order_mismatches,
        "first_manifest_order_mismatches": order_mismatches,
        "semantic_protocol_ready": semantic_protocol_ready,
        "multi_threshold_fields_ready": semantic_protocol_ready,
        "semantic_missing_rows": len(semantic_missing_indices),
        "semantic_missing_manifest_ranges": index_ranges(semantic_missing_indices, manifest),
        "legacy_label_field_rows": legacy_label_field_rows,
        "first_legacy_label_fields": first_legacy_label_fields,
        "result_completion_fraction": float(len(results) / max(1, len(manifest))),
        "allow_partial_results": bool(args.allow_partial_results),
        "split_counts": dict(split_counts),
        "failures": failures,
        "state_marker": state_marker,
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": ready, "formal_ready": formal_ready, "result_rows": len(results), "failures": failures[:5]}, indent=2))
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
