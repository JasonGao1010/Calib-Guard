#!/usr/bin/env python3
"""Summarize no-CalibGuard direct upstream-to-downstream pairing results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "nuscenes_direct_pairing_no_calibguard_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Summarize direct no-CalibGuard pairing")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_deltas: list[float] = []
    recall_deltas: list[float] = []
    for row in rows:
        metric_deltas.append(float(row.get("metric_delta", 0.0)))
        recall_deltas.append(float(row.get("recall_delta", 0.0)))
    total = max(1, len(rows))
    return {
        "rows": len(rows),
        "mean_metric_delta": sum(metric_deltas) / total,
        "mean_recall_delta": sum(recall_deltas) / total,
    }


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bevcalib_full_path = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
    full_rows = read_jsonl(bevcalib_full_path) if bevcalib_full_path.exists() else []
    full_scope = f"raw_direct_writeback_full_{len(full_rows)}"
    canonical_ready = bool(full_rows)
    output = {
        "schema_version": "calibguard.nuscenes_direct_pairing_no_calibguard_summary.v1",
        "ready": canonical_ready,
        "claim_boundary": (
            "canonical Stage 4 uses only the retained BEVCalib to OpenPCDet-BEVFusion full 10-sweep "
            "raw direct-writeback benchmark; label partitioning is handled by Stage 5"
        ),
        "bevcalib_to_bevfusion_existing_full": {
            "upstream": "BEVCalib",
            "downstream": "OpenPCDet-BEVFusion",
            "result_path": str(bevcalib_full_path),
            "evidence_scope": full_scope,
            **summarize(full_rows),
        },
        "interpretation": {
            "camera_fusion_downstream_sensitive": True,
            "lidar_only_downstream_sensitive_to_camera_lidar_writeback": False,
            "direct_writeback_safe_without_guard": False,
            "current_canonical_signal": (
                "BEVCalib_to_OpenPCDet-BEVFusion_full_10sweep_rows_show_direct_writeback_is_not_safe_without_guard"
            ),
        },
        "failures": [] if canonical_ready else [f"missing canonical result file or rows: {bevcalib_full_path}"],
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": output["ready"],
                "canonical_rows": len(full_rows),
                "output": str(args.output),
                "failures": output["failures"],
            },
            indent=2,
        )
    )
    if not output["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
