#!/usr/bin/env python3
"""Audit whether nuScenes can support temporal-window CalibGuard evidence."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
TEN_SWEEP_AUDIT = ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json"
OUTPUT = ROOT / "outputs" / "temporal_window_readiness.json"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_candidate_sample_tokens(path: Path) -> tuple[int, set[str]]:
    rows = 0
    sample_tokens: set[str] = set()
    if not path.exists():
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


def main() -> None:
    sample_path = NUSCENES_ROOT / "v1.0-trainval" / "sample.json"
    scene_path = NUSCENES_ROOT / "v1.0-trainval" / "scene.json"
    failures: list[str] = []
    if not sample_path.exists():
        failures.append(f"missing nuScenes sample metadata: {sample_path}")
    if not scene_path.exists():
        failures.append(f"missing nuScenes scene metadata: {scene_path}")

    samples_list = load_json(sample_path) if sample_path.exists() else []
    scenes_list = load_json(scene_path) if scene_path.exists() else []
    samples = {str(row["token"]): row for row in samples_list}
    scene_tokens = {str(row["token"]) for row in scenes_list}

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

    radius_counts: dict[str, dict[str, int | float]] = {}
    for radius in (1, 2, 3):
        full_tokens = {
            token
            for token in samples
            if trace_window(token, samples, radius) is not None
        }
        radius_counts[str(radius)] = {
            "window_size_frames": 2 * radius + 1,
            "sample_count": len(full_tokens),
            "sample_fraction": round(len(full_tokens) / len(samples), 6) if samples else 0.0,
        }

    candidate_rows, candidate_sample_tokens = read_candidate_sample_tokens(CANDIDATES)
    for radius in (1, 2, 3):
        full_sample_count = int(radius_counts[str(radius)]["sample_count"])
        full_tokens = {
            token
            for token in samples
            if trace_window(token, samples, radius) is not None
        }
        candidate_full = candidate_sample_tokens & full_tokens
        radius_counts[str(radius)]["candidate_sample_count"] = len(candidate_full)
        radius_counts[str(radius)]["candidate_sample_fraction"] = (
            round(len(candidate_full) / len(candidate_sample_tokens), 6)
            if candidate_sample_tokens
            else 0.0
        )
        radius_counts[str(radius)]["dropped_endpoint_samples"] = len(samples) - full_sample_count

    ten_sweep = load_json(TEN_SWEEP_AUDIT) if TEN_SWEEP_AUDIT.exists() else {}
    ten_sweep_ready = bool(ten_sweep.get("official_10sweep_ready"))
    missing_sweeps = int((ten_sweep.get("data") or {}).get("missing_lidar_sweep_refs", 0) or 0)
    if not ten_sweep_ready or missing_sweeps:
        failures.append("official 10-sweep audit is not ready")

    temporal_window_supported = (
        bool(samples)
        and bool(scenes_list)
        and rows_with_prev_or_next == len(samples)
        and bool(radius_counts["1"]["candidate_sample_count"])
    )
    ready = not failures and temporal_window_supported

    result = {
        "schema_version": "calibguard.temporal_window_readiness.v1",
        "ready": ready,
        "temporal_window_supported": temporal_window_supported,
        "data": {
            "sample_rows": len(samples),
            "scene_rows": len(scenes_list),
            "unique_scene_tokens_in_samples": len(by_scene),
            "scene_metadata_tokens": len(scene_tokens),
            "rows_with_prev": rows_with_prev,
            "rows_with_next": rows_with_next,
            "rows_with_prev_or_next": rows_with_prev_or_next,
            "scene_sample_count_min": min(scene_lengths) if scene_lengths else 0,
            "scene_sample_count_median": median(scene_lengths) if scene_lengths else 0,
            "scene_sample_count_max": max(scene_lengths) if scene_lengths else 0,
            "keyframe_delta_us_median": median(deltas_us) if deltas_us else 0,
            "keyframe_delta_s_median": round(median(deltas_us) / 1_000_000, 6) if deltas_us else 0.0,
            "keyframe_delta_us_min": min(deltas_us) if deltas_us else 0,
            "keyframe_delta_us_max": max(deltas_us) if deltas_us else 0,
        },
        "candidate_cache": {
            "path": str(CANDIDATES),
            "exists": CANDIDATES.exists(),
            "candidate_rows": candidate_rows,
            "unique_candidate_sample_tokens": len(candidate_sample_tokens),
            "candidate_sample_coverage_fraction": (
                round(len(candidate_sample_tokens) / len(samples), 6) if samples else 0.0
            ),
        },
        "window_radius_summary": radius_counts,
        "ten_sweep_context": {
            "path": str(TEN_SWEEP_AUDIT),
            "official_10sweep_ready": ten_sweep_ready,
            "missing_lidar_sweep_refs": missing_sweeps,
            "meaning": "10-sweep is per-keyframe LiDAR support; temporal windows use neighboring keyframes.",
        },
        "method_boundary": (
            "This audit only proves temporal data availability. It does not prove that "
            "temporal CalibGuard evidence improves harmful accept rate or beneficial retention."
        ),
        "state_marker": "stage9_v6_multicam_semantic_cache_and_visibility_guided_dense_probe",
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": ready, "state_marker": result["state_marker"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
