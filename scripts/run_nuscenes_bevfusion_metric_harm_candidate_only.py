#!/usr/bin/env python3
"""Run BEVFusion candidate-side metric harm with cached current metrics.

Stage22-C I2PNet rank1 uses the same per-sample current extrinsic as Stage18H
rank0. This runner keeps the Stage5 metric-harm schema while avoiding a second
OpenPCDet pass over the unchanged current side.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_nuscenes_bevfusion_metric_harm as base  # noqa: E402


DEFAULT_CURRENT_METRIC_SOURCE = (
    ROOT / "outputs" / "stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run BEVFusion metric harm with cached current metrics")
    parser.add_argument("--cfg-file", type=Path, default=base.DEFAULT_CFG)
    parser.add_argument("--ckpt", type=Path, default=base.DEFAULT_CKPT)
    parser.add_argument("--swint-pretrain", type=Path, default=base.DEFAULT_SWINT)
    parser.add_argument("--candidates", type=Path, default=base.DEFAULT_CANDIDATES)
    parser.add_argument("--manifest", type=Path, default=base.DEFAULT_MANIFEST)
    parser.add_argument("--current-metric-source", type=Path, default=DEFAULT_CURRENT_METRIC_SOURCE)
    parser.add_argument("--info-pkl", type=Path, action="append", default=None)
    parser.add_argument("--val-info", type=Path, default=base.DEFAULT_VAL_INFO)
    parser.add_argument("--output", type=Path, default=base.DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=base.DEFAULT_REPORT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--match-distance-m", type=float, default=2.0)
    parser.add_argument("--effect-match-distance-m", type=float, action="append", default=None)
    parser.add_argument("--quality-delta-threshold", type=float, default=0.0)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--claim-boundary", type=str, required=True)
    parser.add_argument("--route-name", type=str, default="OpenPCDet-BEVFusion")
    return parser.parse_args()


def load_current_metric_lookup(path: Path, effect_distances: list[float]) -> dict[str, dict[str, Any]]:
    rows = base.read_jsonl(path)
    lookup: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for row in rows:
        sample_token = str(row.get("sample_token") or "")
        if not sample_token:
            continue
        effect_metrics = row.get("effect_metrics_by_match_distance_m") or {}
        for distance in effect_distances:
            key = str(float(distance))
            current_effect = (effect_metrics.get(key) or {}).get("current_metric")
            if current_effect is None:
                missing.append(f"{sample_token}:{key}")
        current_metric = row.get("current_metric")
        if current_metric is None:
            missing.append(f"{sample_token}:match")
            continue
        existing = lookup.get(sample_token)
        if existing is not None and existing.get("current_metric") != current_metric:
            raise RuntimeError(f"conflicting cached current metrics for sample {sample_token}")
        lookup[sample_token] = row
    if missing:
        raise RuntimeError(f"current metric source is incomplete: {missing[:5]}")
    return lookup


def cached_current_effect(row: dict[str, Any], distance: float) -> dict[str, Any]:
    key = str(float(distance))
    effect_metrics = row.get("effect_metrics_by_match_distance_m") or {}
    current_metric = (effect_metrics.get(key) or {}).get("current_metric")
    if current_metric is None:
        raise RuntimeError(f"missing cached current effect metric for {row.get('sample_token')} distance {key}")
    return current_metric


def main() -> None:
    args = parse_args()
    effect_distances = sorted(set(args.effect_match_distance_m or [1.0, args.match_distance_m, 4.0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.overwrite and not args.append:
        raise SystemExit(f"refusing to overwrite existing output without --overwrite: {args.output}")
    required = [
        args.cfg_file,
        args.ckpt,
        args.swint_pretrain,
        args.candidates,
        args.manifest,
        args.current_metric_source,
        *base.info_paths(args),
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    manifest_all = base.read_jsonl(args.manifest)
    manifest_rows = manifest_all[args.start_index : args.start_index + args.max_rows]
    if args.append:
        seen = base.existing_result_ids(args.output)
        manifest_rows = [row for row in manifest_rows if str(row.get("candidate_id")) not in seen]
    if not manifest_rows:
        raise RuntimeError("no runnable manifest rows")

    current_by_sample = load_current_metric_lookup(args.current_metric_source, effect_distances)
    missing_current = [
        str(row.get("sample_token"))
        for row in manifest_rows
        if str(row.get("sample_token") or "") not in current_by_sample
    ]
    if missing_current:
        raise RuntimeError(f"missing cached current metrics for samples: {missing_current[:5]}")

    candidates = base.read_map(args.candidates)
    info_rows: list[dict[str, Any]] = []
    for info_path in base.info_paths(args):
        import pickle

        info_rows.extend(pickle.loads(info_path.read_bytes()))
    infos = {str(info["token"]): info for info in info_rows}
    _, candidate_path, run_rows = base.write_info_pair(manifest_rows, candidates, infos)

    cfg = base.prepare_openpcdet(args.cfg_file, args.swint_pretrain, args.max_sweeps)
    from pcdet.utils import common_utils

    logger = common_utils.create_logger(args.report.with_suffix(".log"))
    candidate_dataset, candidate_loader = base.build_loader(
        cfg,
        candidate_path.name,
        args.batch_size,
        args.workers,
        logger,
    )
    model = base.build_model(cfg, args.ckpt, logger, candidate_dataset)
    candidate_annos = base.infer_annos(model, candidate_loader, cfg.CLASS_NAMES)

    if len(candidate_annos) != len(run_rows):
        raise RuntimeError("prediction row count mismatch")

    output_mode = "a" if args.append else "w"
    with args.output.open(output_mode, encoding="utf-8") as handle:
        for row, info, candidate_anno in zip(run_rows, candidate_dataset.infos, candidate_annos, strict=True):
            sample_token = str(row["sample_token"])
            cached = current_by_sample[sample_token]
            current_metric = cached["current_metric"]
            candidate_metric = base.detection_quality(info, candidate_anno, args.match_distance_m)
            effect_metrics_by_distance: dict[str, dict[str, Any]] = {}
            for distance in effect_distances:
                current_effect_metric = cached_current_effect(cached, distance)
                candidate_effect_metric = base.detection_quality(info, candidate_anno, distance)
                effect_metrics_by_distance[str(float(distance))] = {
                    "current_metric": current_effect_metric,
                    "candidate_metric": candidate_effect_metric,
                    "matched_gt_delta": int(candidate_effect_metric["matched_gt"])
                    - int(current_effect_metric["matched_gt"]),
                }
            delta = float(candidate_metric["quality"] - float(current_metric["quality"]))
            recall_delta = float(candidate_metric["recall"] - float(current_metric["recall"]))
            out = {
                "schema_version": "calibguard.nuscenes_openpcdet_metric_harm.v1",
                "candidate_id": row["candidate_id"],
                "sample_token": sample_token,
                "split": row.get("split"),
                "projection_label": row.get("projection_label"),
                "fusion_grid_label": row.get("fusion_grid_label"),
                "metric_route": f"{args.route_name} MAX_SWEEPS={args.max_sweeps} sample_detection_quality",
                "current_metric": current_metric,
                "candidate_metric": candidate_metric,
                "metric_delta": delta,
                "recall_delta": recall_delta,
                "match_distance_m": args.match_distance_m,
                "effect_metrics_by_match_distance_m": effect_metrics_by_distance,
                "claim_boundary": args.claim_boundary,
                "evidence": True,
                "cached_current_metric_source": str(args.current_metric_source),
                "cached_current_source_candidate_id": cached.get("candidate_id"),
                "cached_current_source_claim_boundary": cached.get("claim_boundary"),
            }
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")

    report = {
        "schema_version": "calibguard.nuscenes_openpcdet_metric_harm_candidate_only_report.v1",
        "ready": True,
        "formal_ready": False,
        "claim_boundary": args.claim_boundary,
        "route": f"{args.route_name}_candidate_side_metric_harm_with_cached_current",
        "rows": len(run_rows),
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "append": bool(args.append),
        "current_metric_source": str(args.current_metric_source),
        "candidate_info": str(candidate_path),
        "output": str(args.output),
        "state_marker": "stage22c_candidate_only_metric_harm_cached_current",
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": True, "rows": len(run_rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
