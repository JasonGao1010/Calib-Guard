#!/usr/bin/env python3
"""Run OpenPCDet metric harm on a manifest subset."""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OPENPCDET_ROOT = ROOT / "external" / "OpenPCDet"
OPENPCDET_TOOLS = OPENPCDET_ROOT / "tools"
DEFAULT_CFG = OPENPCDET_TOOLS / "cfgs" / "nuscenes_models" / "bevfusion.yaml"
DEFAULT_CKPT = DATA_ROOT / "checkpoints" / "openpcdet_bevfusion" / "openpcdet-bevfusion.pth"
DEFAULT_SWINT = DATA_ROOT / "checkpoints" / "openpcdet_bevfusion" / "swint-nuimages-pretrained.pth"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_MANIFEST = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
DEFAULT_TRAIN_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_VAL_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_report.json"
INFO_CURRENT_NAME = "calibguard_metric_harm_current.pkl"
INFO_CANDIDATE_NAME = "calibguard_metric_harm_candidate.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run BEVFusion metric harm")
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--swint-pretrain", type=Path, default=DEFAULT_SWINT)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--info-pkl", type=Path, action="append", default=None)
    parser.add_argument("--val-info", type=Path, default=DEFAULT_VAL_INFO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--match-distance-m", type=float, default=2.0)
    parser.add_argument(
        "--effect-match-distance-m",
        type=float,
        action="append",
        default=None,
        help="Distance threshold for semantic effect metrics. Repeat for multiple thresholds.",
    )
    parser.add_argument("--quality-delta-threshold", type=float, default=0.0)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--claim-boundary",
        type=str,
        default="official_10sweep_bevfusion_sample_metric_harm",
    )
    parser.add_argument("--route-name", type=str, default="OpenPCDet-BEVFusion")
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


def existing_result_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row.get("candidate_id")) for row in read_jsonl(path) if row.get("candidate_id")}


def matrix(value: Any) -> np.ndarray:
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"expected 4x4 extrinsic, got {mat.shape}")
    return mat


def set_cam_front_lidar_to_camera(info: dict[str, Any], lidar_to_camera: np.ndarray) -> dict[str, Any]:
    patched = copy.deepcopy(info)
    cam = patched["cams"]["CAM_FRONT"]
    rotation = lidar_to_camera[:3, :3]
    translation = lidar_to_camera[:3, 3]
    sensor2lidar_rotation = np.linalg.inv(rotation)
    sensor2lidar_translation = (-translation.reshape(1, 3) @ np.linalg.inv(rotation.T)).reshape(3)
    cam["sensor2lidar_rotation"] = sensor2lidar_rotation.astype(np.float64)
    cam["sensor2lidar_translation"] = sensor2lidar_translation.astype(np.float64)
    return patched


def openpcdet_lidar_to_camera(cam: dict[str, Any]) -> np.ndarray:
    lidar2camera_r = np.linalg.inv(cam["sensor2lidar_rotation"])
    lidar2camera_t = cam["sensor2lidar_translation"] @ lidar2camera_r.T
    lidar2camera_rt = np.eye(4).astype(np.float64)
    lidar2camera_rt[:3, :3] = lidar2camera_r.T
    lidar2camera_rt[3, :3] = -lidar2camera_t
    return lidar2camera_rt.T


def write_info_pair(
    manifest_rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    val_infos: dict[str, dict[str, Any]],
) -> tuple[Path, Path, list[dict[str, Any]]]:
    current_infos: list[dict[str, Any]] = []
    candidate_infos: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for row in manifest_rows:
        candidate_id = str(row["candidate_id"])
        candidate = candidates.get(candidate_id)
        if candidate is None:
            failures.append(f"missing candidate: {candidate_id}")
            continue
        sample_token = str(candidate.get("sample", {}).get("sample_token"))
        info = val_infos.get(sample_token)
        if info is None:
            failures.append(f"candidate not in val info: {candidate_id}")
            continue
        current = matrix(candidate["current_extrinsic"])
        proposed = matrix(candidate["candidate_extrinsic"])
        current_info = set_cam_front_lidar_to_camera(info, current)
        proposed_info = set_cam_front_lidar_to_camera(info, proposed)

        # Verify the OpenPCDet conversion reconstructs the requested transform.
        current_error = float(np.max(np.abs(openpcdet_lidar_to_camera(current_info["cams"]["CAM_FRONT"]) - current)))
        proposed_error = float(np.max(np.abs(openpcdet_lidar_to_camera(proposed_info["cams"]["CAM_FRONT"]) - proposed)))
        if current_error > 1e-5 or proposed_error > 1e-5:
            failures.append(f"extrinsic conversion error {candidate_id}: {current_error}, {proposed_error}")
            continue

        current_infos.append(current_info)
        candidate_infos.append(proposed_info)
        run_rows.append({**row, "sample_token": sample_token})

    if failures:
        raise RuntimeError("; ".join(failures[:5]))
    current_path = DATA_ROOT / "nuscenes" / INFO_CURRENT_NAME
    candidate_path = DATA_ROOT / "nuscenes" / INFO_CANDIDATE_NAME
    current_path.write_bytes(pickle.dumps(current_infos))
    candidate_path.write_bytes(pickle.dumps(candidate_infos))
    return current_path, candidate_path, run_rows


def prepare_openpcdet(cfg_file: Path, swint_pretrain: Path, max_sweeps: int):
    sys.path.insert(0, str(OPENPCDET_ROOT))
    sys.path.insert(0, str(OPENPCDET_TOOLS))
    import _init_path  # noqa: F401
    from pcdet.config import cfg, cfg_from_yaml_file

    old_cwd = Path.cwd()
    try:
        os.chdir(OPENPCDET_TOOLS)
        cfg_from_yaml_file(str(cfg_file), cfg)
    finally:
        os.chdir(old_cwd)
    cfg.DATA_CONFIG.DATA_PATH = str(OPENPCDET_ROOT / "data" / "nuscenes")
    cfg.DATA_CONFIG.MAX_SWEEPS = max(1, max_sweeps)
    cfg.DATA_CONFIG.INFO_PATH["test"] = [INFO_CURRENT_NAME]
    cfg.DATA_CONFIG.DATA_PROCESSOR[1].SHUFFLE_ENABLED["test"] = False
    if hasattr(cfg.MODEL, "IMAGE_BACKBONE"):
        cfg.MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint = str(swint_pretrain)
    return cfg


def build_loader(cfg: Any, info_name: str, batch_size: int, workers: int, logger: Any):
    from pcdet.datasets import build_dataloader

    cfg.DATA_CONFIG.INFO_PATH["test"] = [info_name]
    dataset, loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=batch_size,
        dist=False,
        workers=workers,
        logger=logger,
        training=False,
    )
    return dataset, loader


def build_model(cfg: Any, ckpt: Path, logger: Any, dataset: Any):
    from pcdet.models import build_network

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(ckpt), logger=logger, to_cpu=False)
    model.cuda()
    model.eval()
    return model


def infer_annos(model: Any, loader: Any, class_names: list[str]) -> list[dict[str, Any]]:
    from pcdet.models import load_data_to_gpu

    annos: list[dict[str, Any]] = []
    dataset = loader.dataset
    with torch.no_grad():
        for batch_dict in loader:
            load_data_to_gpu(batch_dict)
            pred_dicts, _ = model(batch_dict)
            annos.extend(dataset.generate_prediction_dicts(batch_dict, pred_dicts, class_names))
    return annos


def detection_quality(info: dict[str, Any], anno: dict[str, Any], match_distance_m: float) -> dict[str, Any]:
    gt_boxes = np.asarray(info.get("gt_boxes", []), dtype=np.float64)
    gt_names = np.asarray(info.get("gt_names", []))
    pred_boxes = np.asarray(anno.get("boxes_lidar", []), dtype=np.float64)
    pred_names = np.asarray(anno.get("name", []))
    pred_scores = np.asarray(anno.get("score", []), dtype=np.float64)
    if len(gt_boxes) == 0:
        return {
            "gt_count": 0,
            "pred_count": int(len(pred_boxes)),
            "matched_gt": 0,
            "recall": 0.0,
            "quality": 0.0,
            "per_class_gt": {},
            "per_class_matched_gt": {},
        }
    used_gt: set[int] = set()
    matched_scores: list[float] = []
    per_class_gt = {str(name): int(np.sum(gt_names == name)) for name in sorted(set(gt_names.tolist()))}
    per_class_matched: dict[str, int] = {}
    order = np.argsort(-pred_scores) if len(pred_scores) else []
    for pred_index in order:
        same_class = np.flatnonzero(gt_names == pred_names[pred_index])
        candidates = [int(index) for index in same_class if int(index) not in used_gt]
        if not candidates:
            continue
        distances = np.linalg.norm(gt_boxes[candidates, :2] - pred_boxes[pred_index, :2], axis=1)
        best_pos = int(np.argmin(distances))
        if float(distances[best_pos]) <= match_distance_m:
            gt_index = candidates[best_pos]
            used_gt.add(gt_index)
            gt_name = str(gt_names[gt_index])
            per_class_matched[gt_name] = per_class_matched.get(gt_name, 0) + 1
            matched_scores.append(float(pred_scores[pred_index]))
    matched = len(used_gt)
    return {
        "gt_count": int(len(gt_boxes)),
        "pred_count": int(len(pred_boxes)),
        "matched_gt": int(matched),
        "recall": float(matched / max(1, len(gt_boxes))),
        "quality": float(sum(matched_scores) / max(1, len(gt_boxes))),
        "matched_score_sum": float(sum(matched_scores)),
        "per_class_gt": per_class_gt,
        "per_class_matched_gt": per_class_matched,
    }


def main() -> None:
    args = parse_args()
    effect_distances = sorted(set(args.effect_match_distance_m or [1.0, args.match_distance_m, 4.0]))
    sys.path.insert(0, str(OPENPCDET_ROOT))
    sys.path.insert(0, str(OPENPCDET_TOOLS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.overwrite and not args.append:
        raise SystemExit(f"refusing to overwrite existing output without --overwrite: {args.output}")
    for required in (args.cfg_file, args.ckpt, args.swint_pretrain, args.candidates, args.manifest, *info_paths(args)):
        if not required.exists():
            raise FileNotFoundError(required)

    manifest_all = read_jsonl(args.manifest)
    manifest_rows = manifest_all[args.start_index : args.start_index + args.max_rows]
    if args.append:
        seen = existing_result_ids(args.output)
        manifest_rows = [row for row in manifest_rows if str(row.get("candidate_id")) not in seen]
    candidates = read_map(args.candidates)
    info_rows: list[dict[str, Any]] = []
    for info_path in info_paths(args):
        info_rows.extend(pickle.loads(info_path.read_bytes()))
    infos = {str(info["token"]): info for info in info_rows}
    current_path, candidate_path, run_rows = write_info_pair(manifest_rows, candidates, infos)
    if not run_rows:
        raise RuntimeError("no runnable manifest rows")

    import _init_path  # noqa: F401
    from pcdet.utils import common_utils

    logger = common_utils.create_logger(args.report.with_suffix(".log"))
    cfg = prepare_openpcdet(args.cfg_file, args.swint_pretrain, args.max_sweeps)
    current_dataset, current_loader = build_loader(cfg, current_path.name, args.batch_size, args.workers, logger)
    model = build_model(cfg, args.ckpt, logger, current_dataset)
    current_annos = infer_annos(model, current_loader, cfg.CLASS_NAMES)
    _, candidate_loader = build_loader(cfg, candidate_path.name, args.batch_size, args.workers, logger)
    candidate_annos = infer_annos(model, candidate_loader, cfg.CLASS_NAMES)

    if len(current_annos) != len(run_rows) or len(candidate_annos) != len(run_rows):
        raise RuntimeError("prediction row count mismatch")

    output_mode = "a" if args.append else "w"
    with args.output.open(output_mode, encoding="utf-8") as handle:
        for row, info, current_anno, candidate_anno in zip(run_rows, current_dataset.infos, current_annos, candidate_annos, strict=True):
            current_metric = detection_quality(info, current_anno, args.match_distance_m)
            candidate_metric = detection_quality(info, candidate_anno, args.match_distance_m)
            effect_metrics_by_distance: dict[str, dict[str, Any]] = {}
            for distance in effect_distances:
                current_effect_metric = detection_quality(info, current_anno, distance)
                candidate_effect_metric = detection_quality(info, candidate_anno, distance)
                effect_metrics_by_distance[str(distance)] = {
                    "current_metric": current_effect_metric,
                    "candidate_metric": candidate_effect_metric,
                    "matched_gt_delta": int(candidate_effect_metric["matched_gt"]) - int(current_effect_metric["matched_gt"]),
                }
            delta = float(candidate_metric["quality"] - current_metric["quality"])
            recall_delta = float(candidate_metric["recall"] - current_metric["recall"])
            out = {
                "schema_version": "calibguard.nuscenes_openpcdet_metric_harm.v1",
                "candidate_id": row["candidate_id"],
                "sample_token": row["sample_token"],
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
            }
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")

    report = {
        "schema_version": "calibguard.nuscenes_openpcdet_metric_harm_report.v1",
        "ready": True,
        "formal_ready": False,
        "claim_boundary": args.claim_boundary,
        "route": f"{args.route_name}_sample_metric_harm",
        "rows": len(run_rows),
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "append": bool(args.append),
        "current_info": str(current_path),
        "candidate_info": str(candidate_path),
        "output": str(args.output),
        "state_marker": "audit_metric_harm_then_scale_subset",
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": True, "rows": len(run_rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
