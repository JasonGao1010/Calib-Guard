#!/usr/bin/env python3
"""Build the Stage 14 SSL training manifest without label or policy leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE13_5_REPORT = OUTPUTS / "stage13_5_calibguard_rule_baseline_freeze_report.json"
TEMPORAL_EVIDENCE = OUTPUTS / "stage10_12_full_68298_stage9_v2.jsonl"
MULTICAM_CACHE = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
DENSE_TOKEN_SET = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"
DENSE_TOKEN_REPORT = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json"

MANIFEST = OUTPUTS / "stage14_ssl_manifest.jsonl"
REPORT = OUTPUTS / "stage14_ssl_manifest_report.json"
LEAKAGE_AUDIT = OUTPUTS / "stage14_ssl_leakage_audit.json"

FORBIDDEN_KEY_PATTERNS = (
    "label",
    "r0",
    "r1",
    "r2",
    "r3",
    "r4",
    "r5",
    "policy",
    "decision",
    "effect",
    "downstream",
    "gt",
    "annotation",
    "bevfusion",
    "map",
    "nds",
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{rel(path)}:{line_number} is not valid JSONL") from exc


def stable_scene_fold(sample_token: str) -> str:
    digest = hashlib.sha1(sample_token.encode("utf-8")).hexdigest()
    return f"scene_split_{'ABCD'[int(digest[:8], 16) % 4]}"


def collect_temporal_complete(path: Path) -> set[str]:
    complete: set[str] = set()
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        token_summary = row.get("token_summary") or {}
        if candidate_id and bool(token_summary.get("complete_window")):
            complete.add(candidate_id)
    return complete


def collect_multicam_complete(path: Path, min_usable_cameras: int) -> dict[str, int]:
    usable_counts: dict[str, int] = defaultdict(int)
    seen_cameras: set[tuple[str, str]] = set()
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        camera = str(row.get("camera") or "")
        if not candidate_id or not camera:
            continue
        if not (
            bool(row.get("image_readable"))
            and bool(row.get("cache_ready"))
            and bool(row.get("projection_aligned"))
            and bool(row.get("usable_projected_semantics"))
        ):
            continue
        key = (candidate_id, camera)
        if key in seen_cameras:
            continue
        seen_cameras.add(key)
        usable_counts[candidate_id] += 1
    return {
        candidate_id: count
        for candidate_id, count in usable_counts.items()
        if count >= min_usable_cameras
    }


def manifest_key_hits(row: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    for key in row:
        lowered = key.lower()
        if any(pattern in lowered for pattern in FORBIDDEN_KEY_PATTERNS):
            hits.append(key)
    return sorted(hits)


def build_manifest(max_candidates: int, min_usable_cameras: int) -> tuple[int, dict[str, Any]]:
    temporal_complete = collect_temporal_complete(TEMPORAL_EVIDENCE)
    multicam_complete = collect_multicam_complete(MULTICAM_CACHE, min_usable_cameras)
    eligible_ids = temporal_complete & set(multicam_complete)

    rows_written = 0
    duplicate_candidates = 0
    seen: set[str] = set()
    fold_counts: Counter[str] = Counter()
    token_counts: list[int] = []
    forbidden_hits: dict[str, list[str]] = {}

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as output:
        for _, row in iter_jsonl(DENSE_TOKEN_SET):
            candidate_id = str(row.get("candidate_id") or "")
            if not candidate_id or candidate_id not in eligible_ids:
                continue
            if candidate_id in seen:
                duplicate_candidates += 1
                continue
            token_set = row.get("dense_token_set") or {}
            token_count = int(token_set.get("token_count", 0) or 0)
            if token_count <= 0:
                continue
            sample_token = str(row.get("sample_token") or "")
            fold = stable_scene_fold(sample_token)
            item = {
                "schema_version": "calibguard.stage14_ssl_manifest.v1",
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "scene_fold": fold,
                "dense_token_row_available": True,
                "temporal_window_complete": True,
                "usable_multicam_rows": int(multicam_complete[candidate_id]),
                "token_count": token_count,
                "source_shared_projected_points": int(
                    token_set.get("source_shared_projected_points", 0) or 0
                ),
                "candidate_magnitude_proxy_px": (
                    (row.get("compressed_feature_vector_for_provenance") or {}).get(
                        "dense.displacement.mean_px"
                    )
                ),
                "source_evidence_files": {
                    "dense_token_set": rel(DENSE_TOKEN_SET),
                    "temporal_evidence": rel(TEMPORAL_EVIDENCE),
                    "multicam_cache": rel(MULTICAM_CACHE),
                },
            }
            hits = manifest_key_hits(item)
            if hits:
                forbidden_hits[candidate_id] = hits
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            seen.add(candidate_id)
            fold_counts[fold] += 1
            token_counts.append(token_count)
            rows_written += 1
            if max_candidates > 0 and rows_written >= max_candidates:
                break

    stats = {
        "temporal_complete_candidates": len(temporal_complete),
        "multicam_complete_candidates": len(multicam_complete),
        "eligible_intersection_candidates": len(eligible_ids),
        "manifest_rows": rows_written,
        "duplicate_candidates_skipped": duplicate_candidates,
        "scene_fold_counts": dict(sorted(fold_counts.items())),
        "token_count_summary": {
            "min": min(token_counts) if token_counts else 0,
            "median": sorted(token_counts)[len(token_counts) // 2] if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
        },
        "manifest_scope": "full" if max_candidates <= 0 else f"smoke_{max_candidates}",
        "max_candidates": max_candidates,
        "min_usable_cameras": min_usable_cameras,
        "forbidden_key_hits": forbidden_hits,
    }
    return rows_written, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=1024)
    parser.add_argument("--min-usable-cameras", type=int, default=3)
    args = parser.parse_args()

    failures: list[str] = []
    freeze = read_json(STAGE13_5_REPORT)
    dense_report = read_json(DENSE_TOKEN_REPORT)
    if not bool(freeze.get("ready")):
        failures.append("Stage 13.5 rule baseline freeze is not ready")
    if not bool(dense_report.get("ready")):
        failures.append("full dense token report is not ready")
    for path in (TEMPORAL_EVIDENCE, MULTICAM_CACHE, DENSE_TOKEN_SET):
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")

    rows_written = 0
    stats: dict[str, Any] = {}
    if not failures:
        rows_written, stats = build_manifest(args.max_candidates, args.min_usable_cameras)
        if rows_written <= 0:
            failures.append("no Stage 14 SSL manifest rows were written")
        if stats.get("forbidden_key_hits"):
            failures.append("manifest contains forbidden training fields")

    leakage_audit = {
        "schema_version": "calibguard.stage14_ssl_leakage_audit.v1",
        "ready": not bool(stats.get("forbidden_key_hits")) and rows_written > 0,
        "manifest": rel(MANIFEST),
        "checked_rows": rows_written,
        "forbidden_key_patterns": list(FORBIDDEN_KEY_PATTERNS),
        "forbidden_key_hits": stats.get("forbidden_key_hits", {}),
        "training_boundary": {
            "labels_present_in_manifest": False,
            "policy_action_present_in_manifest": False,
            "downstream_outputs_present_in_manifest": False,
            "gt_or_annotations_present_in_manifest": False,
        },
    }
    write_json(LEAKAGE_AUDIT, leakage_audit)

    report = {
        "schema_version": "calibguard.stage14_ssl_manifest.v1",
        "stage": "stage14_ssl_risk_representation_manifest",
        "ready": not failures,
        "inputs": {
            "stage13_5_report": rel(STAGE13_5_REPORT),
            "dense_token_report": rel(DENSE_TOKEN_REPORT),
            "dense_token_set": rel(DENSE_TOKEN_SET),
            "temporal_evidence": rel(TEMPORAL_EVIDENCE),
            "multicam_cache": rel(MULTICAM_CACHE),
        },
        "outputs": {
            "manifest": rel(MANIFEST),
            "leakage_audit": rel(LEAKAGE_AUDIT),
        },
        "stats": stats,
        "claim_boundary": {
            "manifest_contains_training_labels": False,
            "manifest_contains_policy_action": False,
            "manifest_contains_downstream_outputs": False,
            "ssl_route_is_parallel_to_stage13": True,
            "manifest_is_smoke_unless_scope_full": stats.get("manifest_scope") != "full",
        },
        "research_judgment": (
            "Stage 14 SSL has a leakage-audited evidence-complete manifest. "
            "It is not an accept policy and does not change CalibGuard-Rule."
        ),
        "status_note": "train_stage14_ssl_encoder_on_manifest_smoke_then_full",
        "failures": failures,
    }
    write_json(REPORT, report)


if __name__ == "__main__":
    main()
