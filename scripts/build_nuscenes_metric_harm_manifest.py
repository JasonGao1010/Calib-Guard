#!/usr/bin/env python3
"""Build a train/val manifest for official 10-sweep BEVFusion metric-harm runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_PROJECTION_HARM = DATA_ROOT / "cache" / "projection_harm" / "bevcalib_projection_harm_nuscenes_trainval.jsonl"
DEFAULT_FUSION_GRID_HARM = DATA_ROOT / "cache" / "fusion_grid_harm" / "bevcalib_fusion_grid_harm_nuscenes_trainval.jsonl"
DEFAULT_TRAIN_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_VAL_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build official 10-sweep BEVFusion metric-harm manifest")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--projection-harm", type=Path, default=DEFAULT_PROJECTION_HARM)
    parser.add_argument("--fusion-grid-harm", type=Path, default=DEFAULT_FUSION_GRID_HARM)
    parser.add_argument("--info-pkl", type=Path, action="append", default=None)
    parser.add_argument("--val-info", type=Path, default=DEFAULT_VAL_INFO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-candidates", type=int, default=0, help="0 means all eligible candidates")
    parser.add_argument("--min-test-rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument(
        "--claim-boundary",
        type=str,
        default="official_10sweep_bevfusion_sample_metric_harm_manifest",
    )
    return parser.parse_args()


def info_paths(args: argparse.Namespace) -> list[Path]:
    if args.info_pkl:
        return args.info_pkl
    return [DEFAULT_TRAIN_INFO, args.val_info]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def read_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["candidate_id"]): row for row in read_jsonl(path)}


def stable_split(sample_token: str) -> str:
    digest = hashlib.sha256(sample_token.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    if bucket < 6:
        return "train"
    if bucket < 8:
        return "val"
    return "test"


def quantile_bin(value: float, quantiles: list[float]) -> str:
    if value <= quantiles[0]:
        return "q0"
    if value <= quantiles[1]:
        return "q1"
    if value <= quantiles[2]:
        return "q2"
    return "q3"


def upstream_score(candidate: dict[str, Any]) -> float:
    scores = candidate.get("upstream_scores", {})
    values = [float(value) for value in scores.values() if isinstance(value, int | float)]
    if not values:
        return 0.0
    return float(np.mean(values))


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    candidates = read_map(args.candidates)
    projection = read_map(args.projection_harm)
    fusion = read_map(args.fusion_grid_harm)
    source_infos: dict[str, str] = {}
    source_counts: dict[str, int] = {}
    for info_path in info_paths(args):
        rows = pickle.loads(info_path.read_bytes())
        source_counts[info_path.name] = len(rows)
        for info in rows:
            source_infos[str(info["token"])] = info_path.name

    common_ids = sorted(set(candidates) & set(projection) & set(fusion))
    eligible: list[dict[str, Any]] = []
    failures: list[str] = []
    for candidate_id in common_ids:
        candidate = candidates[candidate_id]
        sample_token = str(candidate.get("sample", {}).get("sample_token"))
        if sample_token not in source_infos:
            continue
        proj = projection[candidate_id]
        fgrid = fusion[candidate_id]
        if proj.get("sample_token") != sample_token or fgrid.get("sample_token") != sample_token:
            failures.append(f"sample token mismatch: {candidate_id}")
            continue
        eligible.append(
            {
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "projection_label": str(proj.get("label")),
                "fusion_grid_label": str(fgrid.get("label")),
                "projection_delta_median_px": proj.get("delta_metrics", {}).get("median_projection_shift_px"),
                "fusion_grid_delta": fgrid.get("delta_metrics", {}).get("writeback_minus_keep_current"),
                "upstream_score": upstream_score(candidate),
                "split": stable_split(sample_token),
                "source_info": source_infos[sample_token],
            }
        )

    scores = [float(row["upstream_score"]) for row in eligible]
    quantiles = np.quantile(scores, [0.25, 0.5, 0.75]).astype(float).tolist() if scores else [0.0, 0.0, 0.0]
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        row["upstream_score_bin"] = quantile_bin(float(row["upstream_score"]), quantiles)
        buckets[(row["projection_label"], row["fusion_grid_label"], row["upstream_score_bin"])].append(row)

    target_candidates = len(eligible) if args.max_candidates <= 0 else args.max_candidates
    rng = np.random.default_rng(args.seed)
    selected: list[dict[str, Any]] = []
    per_bucket_target = max(1, int(np.ceil(target_candidates / max(1, len(buckets)))))
    for key in sorted(buckets):
        rows = buckets[key]
        order = rng.permutation(len(rows))
        selected.extend(rows[int(index)] for index in order[:per_bucket_target])

    if len(selected) < target_candidates:
        selected_ids = {row["candidate_id"] for row in selected}
        remaining = [row for row in eligible if row["candidate_id"] not in selected_ids]
        order = rng.permutation(len(remaining))
        selected.extend(remaining[int(index)] for index in order[: target_candidates - len(selected)])
    selected = selected[:target_candidates]
    selected_ids = {row["candidate_id"] for row in selected}
    test_count = sum(1 for row in selected if row["split"] == "test")
    if test_count < args.min_test_rows:
        test_remaining = [
            row for row in eligible
            if row["split"] == "test" and row["candidate_id"] not in selected_ids
        ]
        order = rng.permutation(len(test_remaining))
        need = args.min_test_rows - test_count
        for index in order[:need]:
            row = test_remaining[int(index)]
            selected.append(row)
            selected_ids.add(row["candidate_id"])
    selected.sort(key=lambda row: (row["split"], row["sample_token"], row["candidate_id"]))

    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(selected):
            out = {
                "schema_version": "calibguard.nuscenes_bevfusion_metric_harm_manifest.v1",
                "manifest_index": index,
                **row,
                "metric_route": "OpenPCDet-BEVFusion official MAX_SWEEPS=10",
                "claim_boundary": args.claim_boundary,
            }
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")

    split_counts: dict[str, int] = defaultdict(int)
    combo_counts: dict[str, int] = defaultdict(int)
    for row in selected:
        split_counts[row["split"]] += 1
        combo_counts[f"{row['projection_label']}|{row['fusion_grid_label']}|{row['upstream_score_bin']}"] += 1

    ready = bool(selected) and not failures and split_counts.get("test", 0) > 0
    report = {
        "schema_version": "calibguard.nuscenes_bevfusion_metric_harm_manifest_report.v1",
        "ready": ready,
        "formal_ready": False,
        "claim_boundary": args.claim_boundary,
        "route": "official_10sweep_bevfusion_sample_metric_harm",
        "candidates": str(args.candidates),
        "projection_harm": str(args.projection_harm),
        "fusion_grid_harm": str(args.fusion_grid_harm),
        "info_pkls": [str(path) for path in info_paths(args)],
        "info_source_counts": source_counts,
        "output": str(args.output),
        "eligible_candidates": len(eligible),
        "eligible_val_candidates": len(eligible),
        "rows_written": len(selected),
        "base_max_candidates": args.max_candidates,
        "target_candidates": target_candidates,
        "min_test_rows": args.min_test_rows,
        "split_counts": dict(split_counts),
        "strata_counts": dict(sorted(combo_counts.items())),
        "upstream_score_quantiles": quantiles,
        "failures": failures,
        "state_marker": "run_nuscenes_bevfusion_metric_harm",
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": ready, "rows_written": len(selected), "split_counts": dict(split_counts), "failures": failures}, indent=2))
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
