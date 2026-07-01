#!/usr/bin/env python3
"""Freeze audit for Stage 8 temporal keyframe windows."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import median
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibguard.io import iter_jsonl, read_json, write_json  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"

OUTPUT = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"
TEMPORAL_READINESS = ROOT / "outputs" / "temporal_window_readiness.json"
TEN_SWEEP_AUDIT = ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json"
SMOKE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
SMOKE_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
ORDINARY_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
ORDINARY_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"

MIN_SAMPLE_ROWS = 34149
MIN_SCENE_ROWS = 850
MIN_CANDIDATE_ROWS = 68298
MIN_RADIUS1_COVERAGE = 0.95
MIN_RADIUS2_COVERAGE = 0.90
MIN_RADIUS3_COVERAGE = 0.85
EXPECTED_WINDOW_RADIUS = 1
EXPECTED_WINDOW_FRAMES = 3


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_json_list(path: Path, failures: list[str]) -> list[dict[str, Any]]:
    if not path.exists():
        failures.append(f"missing nuScenes metadata: {path}")
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        failures.append(f"nuScenes metadata is not a list: {path}")
        return []
    return [row for row in data if isinstance(row, dict)]


def read_candidate_sample_tokens(path: Path, failures: list[str]) -> tuple[int, set[str]]:
    rows = 0
    sample_tokens: set[str] = set()
    if not path.exists():
        failures.append(f"missing candidate cache: {path}")
        return rows, sample_tokens
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            sample = row.get("sample") or {}
            token = str(sample.get("sample_token") or row.get("sample_token") or "")
            if token:
                sample_tokens.add(token)
    return rows, sample_tokens


def trace_window(token: str, samples: dict[str, dict[str, Any]], radius: int) -> list[str] | None:
    if token not in samples:
        return None
    prev_tokens: list[str] = []
    cur = token
    for _ in range(radius):
        prev_token = str(samples[cur].get("prev") or "")
        if not prev_token or prev_token not in samples:
            return None
        prev_tokens.append(prev_token)
        cur = prev_token

    next_tokens: list[str] = []
    cur = token
    for _ in range(radius):
        next_token = str(samples[cur].get("next") or "")
        if not next_token or next_token not in samples:
            return None
        next_tokens.append(next_token)
        cur = next_token

    return list(reversed(prev_tokens)) + [token] + next_tokens


def compute_temporal_summary(
    samples_list: list[dict[str, Any]],
    scenes_list: list[dict[str, Any]],
    candidate_sample_tokens: set[str],
    failures: list[str],
) -> dict[str, Any]:
    samples = {str(row.get("token")): row for row in samples_list if row.get("token")}
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in samples_list:
        by_scene.setdefault(str(row.get("scene_token") or ""), []).append(row)
    for rows in by_scene.values():
        rows.sort(key=lambda row: int(row.get("timestamp") or 0))

    scene_lengths = [len(rows) for rows in by_scene.values()]
    deltas_us: list[int] = []
    for rows in by_scene.values():
        timestamps = [int(row.get("timestamp") or 0) for row in rows]
        deltas_us.extend(b - a for a, b in zip(timestamps, timestamps[1:]) if b > a)

    rows_with_prev = sum(1 for row in samples_list if row.get("prev"))
    rows_with_next = sum(1 for row in samples_list if row.get("next"))
    rows_with_prev_or_next = sum(1 for row in samples_list if row.get("prev") or row.get("next"))
    if rows_with_prev_or_next != len(samples_list):
        failures.append("not every sample has a previous or next keyframe")

    radius_summary: dict[str, dict[str, Any]] = {}
    cross_scene_windows: list[str] = []
    for radius in (1, 2, 3):
        full_tokens: set[str] = set()
        for token in samples:
            window = trace_window(token, samples, radius)
            if window is None:
                continue
            scene_tokens = {str(samples[item].get("scene_token") or "") for item in window}
            if len(scene_tokens) != 1:
                cross_scene_windows.append(token)
                continue
            full_tokens.add(token)
        candidate_full = candidate_sample_tokens & full_tokens
        radius_summary[str(radius)] = {
            "window_size_frames": 2 * radius + 1,
            "sample_count": len(full_tokens),
            "sample_fraction": round(len(full_tokens) / len(samples), 6) if samples else 0.0,
            "candidate_sample_count": len(candidate_full),
            "candidate_sample_fraction": (
                round(len(candidate_full) / len(candidate_sample_tokens), 6)
                if candidate_sample_tokens
                else 0.0
            ),
            "dropped_endpoint_samples": len(samples) - len(full_tokens),
        }

    if cross_scene_windows:
        failures.append(f"temporal windows cross scene boundaries: {cross_scene_windows[:5]}")

    radius1 = float(radius_summary.get("1", {}).get("candidate_sample_fraction", 0.0) or 0.0)
    radius2 = float(radius_summary.get("2", {}).get("candidate_sample_fraction", 0.0) or 0.0)
    radius3 = float(radius_summary.get("3", {}).get("candidate_sample_fraction", 0.0) or 0.0)
    if radius1 < MIN_RADIUS1_COVERAGE:
        failures.append(f"3-frame candidate coverage too low: {radius1}")
    if radius2 < MIN_RADIUS2_COVERAGE:
        failures.append(f"5-frame candidate coverage too low: {radius2}")
    if radius3 < MIN_RADIUS3_COVERAGE:
        failures.append(f"7-frame candidate coverage too low: {radius3}")

    return {
        "sample_rows": len(samples_list),
        "scene_rows": len(scenes_list),
        "unique_scene_tokens_in_samples": len(by_scene),
        "rows_with_prev": rows_with_prev,
        "rows_with_next": rows_with_next,
        "rows_with_prev_or_next": rows_with_prev_or_next,
        "scene_sample_count_min": min(scene_lengths) if scene_lengths else 0,
        "scene_sample_count_median": median(scene_lengths) if scene_lengths else 0,
        "scene_sample_count_max": max(scene_lengths) if scene_lengths else 0,
        "keyframe_delta_s_median": round(median(deltas_us) / 1_000_000, 6) if deltas_us else 0.0,
        "window_radius_summary": radius_summary,
        "cross_scene_window_count": len(cross_scene_windows),
    }


def compare_readiness(
    readiness: dict[str, Any],
    recomputed: dict[str, Any],
    candidate_rows: int,
    candidate_sample_tokens: set[str],
    failures: list[str],
) -> dict[str, Any]:
    if not readiness:
        failures.append(f"missing temporal readiness output: {rel(TEMPORAL_READINESS)}")
        return {}
    if not readiness.get("ready") or not readiness.get("temporal_window_supported"):
        failures.append("temporal readiness is not ready")

    data = readiness.get("data") or {}
    for key in ["sample_rows", "scene_rows", "rows_with_prev", "rows_with_next", "rows_with_prev_or_next"]:
        if int(data.get(key, -1) or -1) != int(recomputed.get(key, -2) or -2):
            failures.append(f"temporal readiness drift for {key}: {data.get(key)} != {recomputed.get(key)}")

    recorded = readiness.get("window_radius_summary") or {}
    for radius, current in (recomputed.get("window_radius_summary") or {}).items():
        prior = recorded.get(radius) or {}
        for key in [
            "window_size_frames",
            "sample_count",
            "sample_fraction",
            "candidate_sample_count",
            "candidate_sample_fraction",
            "dropped_endpoint_samples",
        ]:
            if prior.get(key) != current.get(key):
                failures.append(f"temporal readiness drift for radius {radius} {key}: {prior.get(key)} != {current.get(key)}")

    cache = readiness.get("candidate_cache") or {}
    if int(cache.get("candidate_rows", 0) or 0) != candidate_rows:
        failures.append("candidate row count in temporal readiness is stale")
    if int(cache.get("unique_candidate_sample_tokens", 0) or 0) != len(candidate_sample_tokens):
        failures.append("candidate sample-token count in temporal readiness is stale")
    if float(cache.get("candidate_sample_coverage_fraction", 0.0) or 0.0) != 1.0:
        failures.append("candidate cache does not cover all nuScenes samples")

    boundary = str(readiness.get("method_boundary") or "")
    if "does not prove" not in boundary:
        failures.append("temporal readiness does not preserve the method boundary")

    return {
        "path": rel(TEMPORAL_READINESS),
        "ready": bool(readiness.get("ready")),
        "temporal_window_supported": bool(readiness.get("temporal_window_supported")),
        "recorded_window_radius_summary": recorded,
        "candidate_cache": cache,
        "method_boundary": boundary,
    }


def check_ten_sweep_context(failures: list[str]) -> dict[str, Any]:
    ten_sweep = read_json(TEN_SWEEP_AUDIT)
    if not ten_sweep:
        failures.append(f"missing 10-sweep audit: {rel(TEN_SWEEP_AUDIT)}")
        return {}
    ready = bool(ten_sweep.get("official_10sweep_ready"))
    missing = int((ten_sweep.get("data") or {}).get("missing_lidar_sweep_refs", 0) or 0)
    if not ready or missing:
        failures.append("official 10-sweep audit is not ready")
    return {
        "path": rel(TEN_SWEEP_AUDIT),
        "official_10sweep_ready": ready,
        "missing_lidar_sweep_refs": missing,
        "boundary": "10-sweep is per-keyframe LiDAR support; Stage 8 is neighboring-keyframe temporal support.",
    }


def scan_temporal_evidence(path: Path, report_path: Path, failures: list[str]) -> dict[str, Any]:
    report = read_json(report_path)
    if not report:
        failures.append(f"missing Stage 9 report that consumes Stage 8: {rel(report_path)}")
        return {}
    if not report.get("ready"):
        failures.append(f"{rel(report_path)} is not ready")
    if int(report.get("window_radius", -1) or -1) != EXPECTED_WINDOW_RADIUS:
        failures.append(f"{rel(report_path)} does not use radius-1 temporal windows")
    if int(report.get("window_size_frames", -1) or -1) != EXPECTED_WINDOW_FRAMES:
        failures.append(f"{rel(report_path)} does not use 3-frame temporal windows")

    expected_rows = int(report.get("rows_written", 0) or 0)
    rows = 0
    complete_rows = 0
    bad_rows: list[str] = []
    frame_offsets: dict[str, int] = {}
    for row in iter_jsonl(path):
        rows += 1
        candidate_id = str(row.get("candidate_id") or f"row_{rows}")
        context = row.get("global_context") or {}
        summary = row.get("token_summary") or {}
        if context.get("temporal_window_frames") != EXPECTED_WINDOW_FRAMES:
            bad_rows.append(f"{candidate_id}: temporal_window_frames drift")
        if context.get("window_radius") != EXPECTED_WINDOW_RADIUS:
            bad_rows.append(f"{candidate_id}: window_radius drift")
        if summary.get("frame_count") != EXPECTED_WINDOW_FRAMES:
            bad_rows.append(f"{candidate_id}: frame_count drift")
        if summary.get("complete_window") is not True:
            bad_rows.append(f"{candidate_id}: incomplete temporal window")
        else:
            complete_rows += 1
        offsets = []
        for item in summary.get("frame_summaries") or []:
            if isinstance(item, dict):
                offsets.append(item.get("frame_offset"))
        if sorted(offsets) != [-1, 0, 1]:
            bad_rows.append(f"{candidate_id}: frame offsets are not [-1, 0, 1]")
        for offset in offsets:
            frame_offsets[str(offset)] = frame_offsets.get(str(offset), 0) + 1

    if rows != expected_rows:
        failures.append(f"{rel(path)} row count does not match report: {rows} != {expected_rows}")
    if bad_rows:
        failures.append(f"{rel(path)} has temporal-window drift: {bad_rows[:8]}")
    if rows <= 0:
        failures.append(f"{rel(path)} has no rows")

    return {
        "path": rel(path),
        "report": rel(report_path),
        "report_ready": bool(report.get("ready")),
        "rows": rows,
        "report_rows": expected_rows,
        "complete_window_rows": complete_rows,
        "window_radius": report.get("window_radius"),
        "window_size_frames": report.get("window_size_frames"),
        "skipped_no_temporal_window": int(report.get("skipped_no_temporal_window", 0) or 0),
        "frame_offsets": dict(sorted(frame_offsets.items())),
    }


def main() -> None:
    failures: list[str] = []
    sample_path = NUSCENES_ROOT / "v1.0-trainval" / "sample.json"
    scene_path = NUSCENES_ROOT / "v1.0-trainval" / "scene.json"
    samples_list = load_json_list(sample_path, failures)
    scenes_list = load_json_list(scene_path, failures)
    candidate_rows, candidate_sample_tokens = read_candidate_sample_tokens(CANDIDATES, failures)

    if len(samples_list) < MIN_SAMPLE_ROWS:
        failures.append(f"nuScenes sample rows too few: {len(samples_list)} < {MIN_SAMPLE_ROWS}")
    if len(scenes_list) < MIN_SCENE_ROWS:
        failures.append(f"nuScenes scene rows too few: {len(scenes_list)} < {MIN_SCENE_ROWS}")
    if candidate_rows < MIN_CANDIDATE_ROWS:
        failures.append(f"candidate rows too few: {candidate_rows} < {MIN_CANDIDATE_ROWS}")

    recomputed = compute_temporal_summary(samples_list, scenes_list, candidate_sample_tokens, failures)
    readiness = compare_readiness(
        read_json(TEMPORAL_READINESS),
        recomputed,
        candidate_rows,
        candidate_sample_tokens,
        failures,
    )
    ten_sweep = check_ten_sweep_context(failures)
    smoke = scan_temporal_evidence(SMOKE_EVIDENCE, SMOKE_REPORT, failures)
    ordinary = scan_temporal_evidence(ORDINARY_EVIDENCE, ORDINARY_REPORT, failures)

    result = {
        "schema_version": "calibguard.stage8.temporal_window_freeze.v1",
        "ready": not failures,
        "frozen": not failures,
        "stage": "Stage 8 temporal keyframe window support",
        "claim": (
            "Stage 8 is frozen as same-scene temporal keyframe availability for Stage 9 v2 paired "
            "semantic-temporal CalibGuard evidence. The default method window is three frames: previous, current, next."
        ),
        "boundary": (
            "Stage 8 only proves temporal data support and same-scene window coverage. It does not prove "
            "that the Stage 10 policy improves harmful accept rate or beneficial retention."
        ),
        "thresholds": {
            "min_sample_rows": MIN_SAMPLE_ROWS,
            "min_scene_rows": MIN_SCENE_ROWS,
            "min_candidate_rows": MIN_CANDIDATE_ROWS,
            "min_radius1_candidate_coverage": MIN_RADIUS1_COVERAGE,
            "min_radius2_candidate_coverage": MIN_RADIUS2_COVERAGE,
            "min_radius3_candidate_coverage": MIN_RADIUS3_COVERAGE,
            "expected_window_radius": EXPECTED_WINDOW_RADIUS,
            "expected_window_frames": EXPECTED_WINDOW_FRAMES,
        },
        "recomputed_temporal_summary": recomputed,
        "temporal_readiness": readiness,
        "candidate_cache": {
            "path": str(CANDIDATES),
            "candidate_rows": candidate_rows,
            "unique_candidate_sample_tokens": len(candidate_sample_tokens),
        },
        "ten_sweep_context": ten_sweep,
        "stage9_consumers": {
            "smoke": smoke,
            "ordinary_2048": ordinary,
        },
        "not_claimed": [
            "temporal windows alone make CalibGuard safe",
            "10-sweep LiDAR support is the same thing as temporal keyframe evidence",
            "Stage 8 proves harmful accept rate or beneficial retention",
        ],
        "state_marker": "keep Stage 8 frozen and audit Stage 9 v2 paired evidence" if not failures else "repair temporal window support",
        "failures": failures,
    }
    write_json(OUTPUT, result)
    print(json.dumps({"ready": result["ready"], "frozen": result["frozen"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
