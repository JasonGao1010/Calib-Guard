#!/usr/bin/env python3
"""Compatibility CLI for Stage 10.12 frozen transfer.

This wrapper keeps the user-facing Stage 10.12 command stable while delegating
all work to the low-disk runner. It does not alter the frozen Stage 10.8 policy.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOW_DISK_RUNNER = ROOT / "scripts" / "run_stage10_12_full_frozen_transfer_low_disk.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--low-disk-mode", action="store_true")
    parser.add_argument("--no-semantic-cache-write", action="store_true")
    parser.add_argument("--missing-evidence-action", choices=("defer",), default="defer")
    parser.add_argument("--limit", type=int, default=68298)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--heartbeat-s", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.low_disk_mode:
        raise SystemExit("Stage 10.12 must run with --low-disk-mode in this workspace.")
    if not args.no_semantic_cache_write:
        raise SystemExit("Stage 10.12 frozen transfer must use --no-semantic-cache-write.")
    if args.limit <= 0:
        raise SystemExit("--limit must be positive.")

    command = [
        sys.executable,
        str(LOW_DISK_RUNNER),
        "--target-rows",
        str(args.limit),
        "--chunk-size",
        str(args.chunk_size),
        "--parallel-chunks",
        str(args.batch_size),
        "--missing-evidence-action",
        args.missing_evidence_action,
        "--semantic-device",
        args.device,
        "--heartbeat-s",
        str(args.heartbeat_s),
    ]
    print(
        "[stage10.12] compatibility runner: "
        f"device={args.device} limit={args.limit} "
        f"batch_size={args.batch_size} missing_evidence_action=defer",
        flush=True,
    )
    print("[stage10.12] note: semantic cache writes remain disabled.", flush=True)
    raise SystemExit(subprocess.run(command, cwd=ROOT, check=False).returncode)


if __name__ == "__main__":
    main()
