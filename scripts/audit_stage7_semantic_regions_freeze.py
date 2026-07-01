#!/usr/bin/env python3
"""Freeze audit for Stage 7 semantic region extraction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibguard.io import iter_jsonl, read_json, write_json  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402

OUTPUT = ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json"
SMOKE_QUALITY = ROOT / "outputs" / "semantic_segmentation_quality_audit.json"
ORDINARY_QUALITY = ROOT / "outputs" / "semantic_segmentation_quality_audit_ordinary_256.json"
SMOKE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
ORDINARY_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
ORDINARY_W5_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w5.jsonl"
ORDINARY_W7_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w7.jsonl"
SMOKE_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
ORDINARY_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"
ORDINARY_W5_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w5_report.json"
ORDINARY_W7_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w7_report.json"

MIN_SMOKE_FRAMES = 300
MIN_ORDINARY_FRAMES = 256
MAX_LOW_CONFIDENCE_FRAME_FRACTION = 0.05
MAX_FRAGMENTATION_FRAME_FRACTION = 0.05
MAX_WEAK_TARGET_FRAME_FRACTION = 0.20
MIN_ROWS_WITH_SEMANTIC_TOKENS_RATIO = 0.95
MIN_SEMANTIC_TOKENS = 500
REQUIRED_GROUPS = {"target_object", "target_adjacent_geometry"}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def require_quality(
    path: Path,
    *,
    min_frames: int,
    failures: list[str],
) -> dict[str, Any]:
    audit = read_json(path)
    if not audit:
        failures.append(f"missing semantic quality audit: {rel(path)}")
        return {}

    try:
        assert_no_prewriteback_leakage(audit, context=rel(path))
    except ValueError as exc:
        failures.append(str(exc))

    frames = int(audit.get("frames_analyzed", 0) or 0)
    fusion = audit.get("fusion_readiness", {})
    aggregate = audit.get("aggregate", {})
    if not audit.get("ready"):
        failures.append(f"{rel(path)} is not ready")
    if frames < min_frames:
        failures.append(f"{rel(path)} analyzed too few frames: {frames} < {min_frames}")
    if not audit.get("semantic_model_dir_ready"):
        failures.append(f"{rel(path)} does not confirm the frozen semantic model directory")
    if int(audit.get("failure_count", 0) or 0) != 0:
        failures.append(f"{rel(path)} has segmentation failures")
    if not fusion.get("ready_for_fusion_with_visible_warnings"):
        failures.append(f"{rel(path)} is not ready for fusion with visible warnings")

    low_conf = float(fusion.get("high_low_confidence_frame_fraction", 1.0) or 0.0)
    fragmentation = float(fusion.get("target_fragmentation_frame_fraction", 1.0) or 0.0)
    weak_target = float(fusion.get("weak_target_frame_fraction", 1.0) or 0.0)
    if low_conf > MAX_LOW_CONFIDENCE_FRAME_FRACTION:
        failures.append(f"{rel(path)} low-confidence frame fraction is too high: {low_conf}")
    if fragmentation > MAX_FRAGMENTATION_FRAME_FRACTION:
        failures.append(f"{rel(path)} target fragmentation fraction is too high: {fragmentation}")
    if weak_target > MAX_WEAK_TARGET_FRAME_FRACTION:
        failures.append(f"{rel(path)} weak-target frame fraction is too high: {weak_target}")

    cache_dir = Path(str(audit.get("semantic_cache_dir") or ""))
    cache_npz_count = len(list(cache_dir.rglob("*.npz"))) if cache_dir.exists() else 0
    if cache_npz_count < frames:
        failures.append(
            f"{rel(path)} semantic cache has fewer cached maps than analyzed frames: {cache_npz_count} < {frames}"
        )

    return {
        "path": rel(path),
        "ready": bool(audit.get("ready")),
        "frames_analyzed": frames,
        "semantic_model_source": audit.get("semantic_model_source"),
        "semantic_model_dir_ready": bool(audit.get("semantic_model_dir_ready")),
        "semantic_cache_dir": str(cache_dir),
        "semantic_cache_npz_count": cache_npz_count,
        "low_confidence_frame_fraction": low_conf,
        "target_fragmentation_frame_fraction": fragmentation,
        "weak_target_frame_fraction": weak_target,
        "low_confidence_ratio_mean": aggregate.get("low_confidence_ratio_mean"),
        "target_area_ratio_mean": aggregate.get("target_area_ratio_mean"),
        "target_component_count_p90": aggregate.get("target_component_count_p90"),
        "warning_counts": aggregate.get("warning_counts", {}),
        "state_marker": audit.get("state_marker"),
    }


def scan_evidence(path: Path, report_path: Path, failures: list[str]) -> dict[str, Any]:
    report = read_json(report_path)
    expected_rows = int(report.get("rows_written", 0) or 0)
    actual_rows = count_jsonl(path)
    if expected_rows <= 0 or actual_rows <= 0:
        failures.append(f"{rel(path)} has no semantic evidence rows")
    if expected_rows != actual_rows:
        failures.append(f"{rel(path)} row count does not match report: {actual_rows} != {expected_rows}")

    rows = 0
    rows_with_semantic_tokens = 0
    semantic_tokens = 0
    group_counts: dict[str, int] = {}
    dominant_classes: dict[str, int] = {}
    bad_rows: list[str] = []
    leakage_rows: list[str] = []

    for row in iter_jsonl(path):
        rows += 1
        candidate_id = str(row.get("candidate_id") or f"row_{rows}")
        try:
            assert_no_prewriteback_leakage(row, context=f"{rel(path)}:{candidate_id}")
        except ValueError as exc:
            leakage_rows.append(str(exc))
            continue

        context = row.get("global_context", {})
        notes = row.get("notes", [])
        if context.get("proposal_source") != "frozen_semantic_segmentation_connected_components":
            bad_rows.append(f"{candidate_id}: proposal_source drift")
        if context.get("region_source") != "semantic_components":
            bad_rows.append(f"{candidate_id}: region_source drift")
        if context.get("semantic_source") != "frozen_cityscapes_semantic_segmenter":
            bad_rows.append(f"{candidate_id}: semantic_source drift")
        if context.get("no_writeback_detector_outputs") is not True:
            bad_rows.append(f"{candidate_id}: detector-output guard missing")
        if "semantic_components_only" not in notes:
            bad_rows.append(f"{candidate_id}: semantic_components_only note missing")

        tokens = row.get("top_local_tokens", [])
        row_semantic_tokens = 0
        if isinstance(tokens, list):
            for token in tokens:
                if not isinstance(token, dict):
                    continue
                semantic = token.get("semantic", {})
                if token.get("proposal_source") != "semantic_component" or not isinstance(semantic, dict):
                    continue
                row_semantic_tokens += 1
                semantic_tokens += 1
                group = str(semantic.get("dominant_group") or "")
                if group:
                    group_counts[group] = group_counts.get(group, 0) + 1
                class_name = str(semantic.get("dominant_class") or "")
                if class_name:
                    dominant_classes[class_name] = dominant_classes.get(class_name, 0) + 1
                if not isinstance(semantic.get("semantic_confidence"), (int, float)):
                    bad_rows.append(f"{candidate_id}: semantic confidence missing")
        if row_semantic_tokens > 0:
            rows_with_semantic_tokens += 1

    if leakage_rows:
        failures.append(f"{rel(path)} has forbidden pre-writeback fields: {leakage_rows[:3]}")
    if bad_rows:
        failures.append(f"{rel(path)} has semantic-region drift: {bad_rows[:8]}")
    row_ratio = rows_with_semantic_tokens / max(1, rows)
    if row_ratio < MIN_ROWS_WITH_SEMANTIC_TOKENS_RATIO:
        failures.append(f"{rel(path)} rows with semantic tokens are too few: {row_ratio:.6f}")
    if semantic_tokens < MIN_SEMANTIC_TOKENS:
        failures.append(f"{rel(path)} has too few semantic connected-component tokens: {semantic_tokens}")
    missing_groups = sorted(REQUIRED_GROUPS - set(group_counts))
    if missing_groups:
        failures.append(f"{rel(path)} lacks required semantic groups: {missing_groups}")

    return {
        "path": rel(path),
        "report": rel(report_path),
        "rows": rows,
        "report_rows": expected_rows,
        "rows_with_semantic_tokens": rows_with_semantic_tokens,
        "rows_with_semantic_tokens_ratio": round(row_ratio, 6),
        "semantic_component_tokens": semantic_tokens,
        "dominant_group_counts": dict(sorted(group_counts.items())),
        "top_dominant_classes": dict(sorted(dominant_classes.items(), key=lambda item: (-item[1], item[0]))[:12]),
    }


def main() -> None:
    failures: list[str] = []
    smoke_quality = require_quality(SMOKE_QUALITY, min_frames=MIN_SMOKE_FRAMES, failures=failures)
    ordinary_quality = require_quality(ORDINARY_QUALITY, min_frames=MIN_ORDINARY_FRAMES, failures=failures)
    smoke_evidence = scan_evidence(SMOKE_EVIDENCE, SMOKE_REPORT, failures)
    ordinary_evidence = scan_evidence(ORDINARY_EVIDENCE, ORDINARY_REPORT, failures)
    ordinary_w5_evidence = scan_evidence(ORDINARY_W5_EVIDENCE, ORDINARY_W5_REPORT, failures)
    ordinary_w7_evidence = scan_evidence(ORDINARY_W7_EVIDENCE, ORDINARY_W7_REPORT, failures)

    result = {
        "schema_version": "calibguard.stage7.semantic_regions_freeze.v1",
        "ready": not failures,
        "frozen": not failures,
        "stage": "Stage 7 semantic region extraction",
        "claim": (
            "Stage 7 is frozen as frozen semantic segmentation connected-component extraction for "
            "target objects and adjacent structures before write-back."
        ),
        "boundary": (
            "The semantic regions come from raw images and frozen SegFormer outputs only. Low-confidence, "
            "fragmented, or weak-target regions remain visible warnings and are absorbed by Uncertainty."
        ),
        "quality_audits": {
            "smoke": smoke_quality,
            "ordinary_256": ordinary_quality,
        },
        "evidence_scans": {
            "smoke": smoke_evidence,
            "ordinary_2048": ordinary_evidence,
            "ordinary_2048_w5": ordinary_w5_evidence,
            "ordinary_2048_w7": ordinary_w7_evidence,
        },
        "thresholds": {
            "min_smoke_frames": MIN_SMOKE_FRAMES,
            "min_ordinary_frames": MIN_ORDINARY_FRAMES,
            "max_low_confidence_frame_fraction": MAX_LOW_CONFIDENCE_FRAME_FRACTION,
            "max_fragmentation_frame_fraction": MAX_FRAGMENTATION_FRAME_FRACTION,
            "max_weak_target_frame_fraction": MAX_WEAK_TARGET_FRAME_FRACTION,
            "min_rows_with_semantic_tokens_ratio": MIN_ROWS_WITH_SEMANTIC_TOKENS_RATIO,
            "min_semantic_tokens": MIN_SEMANTIC_TOKENS,
        },
        "allowed_use": [
            "target and adjacent-structure semantic connected components",
            "confidence and area filtering",
            "semantic regions used by LiDAR projection and temporal stability evidence",
            "semantic regions used by Stage 9 v2 current-vs-candidate paired comparison",
        ],
        "not_claimed": [
            "semantic segmentation is a standalone detector",
            "weak or fragmented regions are automatically safe",
            "Stage 7 uses GT boxes, effect labels, detector outputs, or downstream metrics",
        ],
        "state_marker": (
            "keep Stage 7 frozen and audit Stage 9 v2 paired evidence"
            if not failures
            else "repair semantic-region extraction before Stage 9/10 claims"
        ),
        "failures": failures,
    }
    write_json(OUTPUT, result)
    print(json.dumps({"ready": result["ready"], "frozen": result["frozen"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
