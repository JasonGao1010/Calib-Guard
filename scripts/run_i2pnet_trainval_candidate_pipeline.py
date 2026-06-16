#!/usr/bin/env python3
"""Run two I2PNet trainval eval seeds and build a 68,298-row candidate cache."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
I2PNET_ROOT = ROOT / "external" / "I2PNet"
LOG_DIR = Path("/home/jasongao/Data/CalibGuard/checkpoints/i2pnet/nus_large/log_nus_corr_proj_raw_xyzcenter")
OUTPUT = ROOT / "outputs" / "i2pnet_trainval_candidate_pipeline_report.json"
SEEDS = (7, 11)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run I2PNet trainval candidate pipeline")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(json.dumps({"cmd": cmd, "cwd": str(cwd) if cwd else None}), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    args = parse_args()
    run(
        [
            sys.executable,
            str(ROOT / "scripts" / "prepare_i2pnet_nuscenes_split.py"),
            "--test-source",
            "trainval",
            "--output",
            str(ROOT / "outputs" / "i2pnet_nuscenes_trainval_split_report.json"),
        ]
    )
    if not args.skip_eval:
        for seed in SEEDS:
            run(
                [
                    sys.executable,
                    "evaluation_proj.py",
                    "--batch_size",
                    "4",
                    "--num_workers",
                    "4",
                    "--gpu",
                    "0",
                    "--dataset",
                    "nus_corr_nolidar",
                    "--log_dir",
                    str(LOG_DIR),
                    "--checkpoint_path",
                    "model_rotation_best.pt",
                    "--network",
                    "modellearn_proj_center",
                    "--modelcfg",
                    "config_proj_lidarcenter_nus",
                    "--rot_test",
                    "10",
                    "--eval_seed",
                    str(seed),
                ],
                cwd=I2PNET_ROOT,
            )
    candidate_path = Path("/home/jasongao/Data/CalibGuard/cache/candidates/i2pnet_candidates_nuscenes_trainval.jsonl")
    manifest_path = ROOT / "outputs" / "nuscenes_i2pnet_trainval_direct_metric_harm_manifest.jsonl"
    report_paths = []
    for index, seed in enumerate(SEEDS):
        report = ROOT / "outputs" / f"i2pnet_trainval_candidate_cache_seed{seed}.json"
        report_paths.append(str(report))
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "build_i2pnet_nuscenes_candidate_cache.py"),
            "--info-pkl",
            str(Path("/home/jasongao/Data/CalibGuard/nuscenes/nuscenes_infos_10sweeps_train.pkl")),
            "--info-pkl",
            str(Path("/home/jasongao/Data/CalibGuard/nuscenes/nuscenes_infos_10sweeps_val.pkl")),
            "--output",
            str(candidate_path),
            "--manifest",
            str(manifest_path),
            "--report",
            str(report),
            "--section",
            str(-len(SEEDS) + index),
            "--candidate-suffix",
            f"seed{seed}",
        ]
        if index:
            cmd.append("--append")
        # The I2PNet trainval test split is train rows followed by val rows; use the
        # combined split report to map indices, not the train-only default.
        run(cmd)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "ready": True,
                "seeds": list(SEEDS),
                "candidate_path": str(candidate_path),
                "manifest_path": str(manifest_path),
                "candidate_reports": report_paths,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"ready": True, "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
