#!/usr/bin/env python3
"""Resume candidate-only OpenPCDet metric-harm chunks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run missing OpenPCDet candidate-only metric-harm chunks")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--current-metric-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-prefix", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--quality-delta-threshold", type=float, default=0.0)
    parser.add_argument("--effect-match-distance-m", type=float, action="append", default=None)
    parser.add_argument("--route-name", type=str, default="OpenPCDet-BEVFusion")
    parser.add_argument("--claim-boundary", type=str, required=True)
    parser.add_argument("--cfg-file", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def contiguous_chunks(indexes: list[int], chunk_size: int) -> list[tuple[int, int]]:
    if not indexes:
        return []
    chunks: list[tuple[int, int]] = []
    start = prev = indexes[0]
    for index in indexes[1:]:
        if index == prev + 1 and index - start + 1 <= chunk_size:
            prev = index
            continue
        chunks.append((start, prev - start + 1))
        start = prev = index
    chunks.append((start, prev - start + 1))
    return chunks


def main() -> None:
    args = parse_args()
    manifest_rows = read_jsonl(args.manifest)
    result_ids = {str(row.get("candidate_id")) for row in read_jsonl(args.output) if row.get("candidate_id")}
    missing = [
        index
        for index, row in enumerate(manifest_rows)
        if str(row.get("candidate_id")) not in result_ids
    ]
    chunks = contiguous_chunks(missing, args.chunk_size)
    print(
        json.dumps(
            {
                "manifest_rows": len(manifest_rows),
                "existing_results": len(result_ids),
                "missing": len(missing),
                "chunks": len(chunks),
                "first_chunks": chunks[:8],
                "current_metric_source": str(args.current_metric_source),
            },
            indent=2,
        ),
        flush=True,
    )
    run_chunks = chunks[: args.max_chunks] if args.max_chunks is not None else chunks
    for chunk_index, (start, count) in enumerate(run_chunks, start=1):
        report = args.report_prefix.with_name(
            f"{args.report_prefix.name}_{start}_{start + count - 1}.json"
        )
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_nuscenes_bevfusion_metric_harm_candidate_only.py"),
            "--candidates",
            str(args.candidates),
            "--manifest",
            str(args.manifest),
            "--current-metric-source",
            str(args.current_metric_source),
            "--output",
            str(args.output),
            "--report",
            str(report),
            "--start-index",
            str(start),
            "--max-rows",
            str(count),
            "--append",
            "--route-name",
            args.route_name,
            "--claim-boundary",
            args.claim_boundary,
            "--quality-delta-threshold",
            str(args.quality_delta_threshold),
            "--batch-size",
            str(args.batch_size),
            "--workers",
            str(args.workers),
        ]
        if args.cfg_file is not None:
            cmd.extend(["--cfg-file", str(args.cfg_file)])
        if args.ckpt is not None:
            cmd.extend(["--ckpt", str(args.ckpt)])
        for distance in args.effect_match_distance_m or []:
            cmd.extend(["--effect-match-distance-m", str(distance)])
        print(
            json.dumps(
                {
                    "chunk": chunk_index,
                    "total_chunks": len(run_chunks),
                    "remaining_chunks": max(0, len(chunks) - len(run_chunks)),
                    "start": start,
                    "rows": count,
                    "report": str(report),
                    "candidate_only": True,
                }
            ),
            flush=True,
        )
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
