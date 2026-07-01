#!/usr/bin/env python3
"""Build nuScenes candidate rows from the latest I2PNet prediction section."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
I2PNET_ROOT = DATA_ROOT / "checkpoints" / "i2pnet" / "nus_large" / "log_nus_corr_proj_raw_xyzcenter"
DEFAULT_PREDICTION = I2PNET_ROOT / "info_test" / "prediction.txt"
DEFAULT_VAL_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_OUTPUT = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
DEFAULT_MANIFEST = ROOT / "outputs" / "nuscenes_i2pnet_direct_metric_harm_manifest.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "nuscenes_i2pnet_candidate_cache_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build I2PNet nuScenes candidate cache")
    parser.add_argument("--prediction", type=Path, default=DEFAULT_PREDICTION)
    parser.add_argument("--val-info", type=Path, default=DEFAULT_VAL_INFO)
    parser.add_argument("--info-pkl", type=Path, action="append", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--section", type=int, default=-1, help="-1 means latest section")
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all rows in section")
    parser.add_argument("--expected-rows", type=int, default=0, help="0 disables section row-count validation")
    parser.add_argument("--candidate-suffix", type=str, default="seed0")
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def read_sections(path: Path) -> list[list[str]]:
    sections: list[list[str]] = []
    current: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("[section sign]"):
                if current:
                    sections.append(current)
                current = [line]
            else:
                current.append(line)
    if current:
        sections.append(current)
    return sections


def matrix3x4(line: str) -> np.ndarray:
    values = [float(item) for item in line.split()]
    if len(values) != 12:
        raise ValueError(f"expected 12 matrix values, got {len(values)}")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :4] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    return mat


def parse_index(line: str) -> int:
    compact = "".join(line.split())
    if not compact.isdigit():
        raise ValueError(f"invalid I2PNet index line: {line}")
    return int(compact)


def parse_section(lines: list[str]) -> tuple[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]]:
    header = lines[0]
    body = lines[1:]
    if len(body) % 4 != 0:
        raise ValueError(f"section has non-4-line row body: {len(body)}")
    rows = []
    for offset in range(0, len(body), 4):
        sample_index = parse_index(body[offset])
        current = matrix3x4(body[offset + 1])
        proposed = matrix3x4(body[offset + 2])
        reference = matrix3x4(body[offset + 3])
        rows.append((sample_index, current, proposed, reference))
    return header, rows


def read_infos(path: Path) -> list[dict[str, Any]]:
    data = pickle.loads(path.read_bytes())
    if isinstance(data, dict):
        return list(data.get("infos", data.get("data_list", [])))
    return list(data)


def info_paths(args: argparse.Namespace) -> list[Path]:
    if args.info_pkl:
        return args.info_pkl
    return [args.val_info]


def main() -> None:
    args = parse_args()
    sections = read_sections(args.prediction)
    if not sections:
        raise RuntimeError(f"no prediction sections found: {args.prediction}")
    section = sections[args.section]
    header, parsed = parse_section(section)
    if args.max_rows > 0:
        parsed = parsed[: args.max_rows]
    if args.expected_rows and len(parsed) != args.expected_rows:
        raise RuntimeError(
            f"prediction section has {len(parsed)} rows, expected {args.expected_rows}; "
            "rerun I2PNet inference after preparing the matching split"
        )
    infos: list[dict[str, Any]] = []
    for info_path in info_paths(args):
        infos.extend(read_infos(info_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    manifest_offset = 0
    if args.append and args.manifest.exists():
        with args.manifest.open(encoding="utf-8") as handle:
            manifest_offset = sum(1 for line in handle if line.strip())

    failures: list[str] = []
    rows_written = 0
    mode = "a" if args.append else "w"
    with args.output.open(mode, encoding="utf-8") as out, args.manifest.open(mode, encoding="utf-8") as manifest:
        for manifest_index, (sample_index, current, proposed, reference) in enumerate(parsed):
            if sample_index >= len(infos):
                failures.append(f"sample index outside val info: {sample_index}")
                continue
            info = infos[sample_index]
            sample_token = str(info["token"])
            candidate_id = f"nuscenes_{sample_token}_camfront_i2pnet_{args.candidate_suffix}_idx{sample_index:05d}"
            row = {
                "schema_version": "calibguard.nuscenes_candidate.v1",
                "candidate_id": candidate_id,
                "dataset": "nuScenes",
                "version": "v1.0-trainval",
                "dataset_index": sample_index,
                "sample": {
                    "sample_index": sample_index,
                    "sample_token": sample_token,
                    "cam_front_path": info["cams"]["CAM_FRONT"]["data_path"],
                    "lidar_top_path": info["lidar_path"],
                },
                "source_model": "I2PNet",
                "source_checkpoint": {
                    "path": str(I2PNET_ROOT / "checkpoints_new" / "run_00005"),
                },
                "extrinsic_convention": "lidar_to_camera",
                "reference_extrinsic": reference.tolist(),
                "current_extrinsic": current.tolist(),
                "initial_extrinsic": current.tolist(),
                "candidate_extrinsic": proposed.tolist(),
                "upstream_scores": {},
                "evidence": True,
                "claim_boundary": "i2pnet_direct_prediction_candidate_cache_from_latest_local_val_run",
            }
            manifest_row = {
                "schema_version": "calibguard.nuscenes_direct_metric_harm_manifest.v1",
                "manifest_index": manifest_offset + manifest_index,
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "split": "i2pnet_val",
                "source_info": "+".join(path.name for path in info_paths(args)),
                "metric_route": "direct_upstream_writeback_no_calibguard",
                "claim_boundary": "i2pnet_direct_pairing_manifest_no_calibguard",
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
            rows_written += 1

    ready = rows_written > 0 and not failures
    report = {
        "schema_version": "calibguard.i2pnet_candidate_cache_report.v1",
        "ready": ready,
        "prediction": str(args.prediction),
        "section_header": header,
        "info_pkls": [str(path) for path in info_paths(args)],
        "output": str(args.output),
        "manifest": str(args.manifest),
        "rows_written": rows_written,
        "expected_rows": args.expected_rows,
        "append": bool(args.append),
        "candidate_suffix": args.candidate_suffix,
        "failures": failures,
        "claim_boundary": "i2pnet_candidates_for_direct_pairing_no_calibguard",
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": ready, "rows_written": rows_written, "failures": failures[:5]}, indent=2))
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
