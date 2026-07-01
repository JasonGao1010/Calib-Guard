#!/usr/bin/env python3
"""Generate Stage 9 v5.2 dense current-candidate correspondence evidence.

This generator keeps the Stage 6 pre-writeback boundary. It reads raw
CAM_FRONT images, frozen semantic segmentation cache, nuScenes 10-sweep LiDAR,
current/candidate extrinsics, and frozen Stage 9 evidence summaries. It does
not read Stage 5 labels, GT boxes, downstream detector outputs, detector
internals, or upstream confidence scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage9_v4_multisweep_3d_occupancy_evidence as v4_gen  # noqa: E402
import generate_stage9_v5_1_local_alignment_feature_cache as v51_gen  # noqa: E402
import generate_stage9_v5_full_sensor_feature_cache as v5_gen  # noqa: E402
import run_target_semantic_temporal_evidence as temporal  # noqa: E402
from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_SOURCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_STAGE9_V5 = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_STAGE9_V51 = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048_report.json"

GROUP_NAMES = {
    0: "other",
    1: "target",
    2: "structure",
    3: "free_space",
    4: "uncertain",
}
GROUP_TO_CODE = {name: code for code, name in GROUP_NAMES.items()}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-evidence", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--stage9-v5", type=Path, default=DEFAULT_STAGE9_V5)
    parser.add_argument("--stage9-v5-1", type=Path, default=DEFAULT_STAGE9_V51)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--info-pkl", type=Path, default=DEFAULT_INFO)
    parser.add_argument("--fallback-info-pkl", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--semantic-local-files-only", dest="semantic_local_files_only", action="store_true", default=True)
    parser.add_argument("--semantic-allow-remote", dest="semantic_local_files_only", action="store_false")
    parser.add_argument(
        "--semantic-on-the-fly-no-cache",
        action="store_true",
        help="If a CAM_FRONT semantic cache is missing, compute it in memory without writing a new .npz cache.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all source rows")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--max-points-per-sweep", type=int, default=1600)
    parser.add_argument("--patch-radius-px", type=int, default=5)
    parser.add_argument("--depth-bin-px", type=int, default=24)
    parser.add_argument("--cache-samples", type=int, default=4)
    parser.add_argument("--cache-images", type=int, default=8)
    parser.add_argument("--max-token-examples", type=int, default=10)
    return parser.parse_args()


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def round_float(value: float | None, digits: int = 6) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return round(float(value), digits)


def safe_mean(values: np.ndarray | list[float], default: float = 0.0) -> float:
    if len(values) == 0:
        return default
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def safe_std(values: np.ndarray | list[float], default: float = 0.0) -> float:
    if len(values) <= 1:
        return default
    return float(np.std(np.asarray(values, dtype=np.float64)))


def q(values: np.ndarray | list[float], quantile: float, default: float = 0.0) -> float:
    if len(values) == 0:
        return default
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def model_source(args: argparse.Namespace) -> str:
    if temporal.semantic_model_dir_ready(args.semantic_model_dir):
        return str(args.semantic_model_dir)
    return str(args.semantic_model)


def load_id_to_name(args: argparse.Namespace) -> dict[int, str]:
    config_path = args.semantic_model_dir / "config.json"
    if config_path.exists():
        config = load_json(config_path)
        labels = config.get("id2label") or {}
        return {int(key): str(value) for key, value in labels.items()}
    return {}


def class_to_group_code(class_name: str) -> int:
    group = temporal.class_group(class_name)
    if group == "target_object":
        return GROUP_TO_CODE["target"]
    if group == "target_adjacent_geometry":
        return GROUP_TO_CODE["structure"]
    if group == "background_low_value":
        return GROUP_TO_CODE["free_space"]
    return GROUP_TO_CODE["uncertain"]


def group_lookup_array(class_map: np.ndarray, id_to_name: dict[int, str]) -> np.ndarray:
    max_id = int(np.max(class_map)) if class_map.size else 0
    lookup = np.full((max_id + 1,), GROUP_TO_CODE["uncertain"], dtype=np.int16)
    for class_id in range(max_id + 1):
        lookup[class_id] = class_to_group_code(id_to_name.get(class_id, ""))
    return lookup[np.clip(class_map.astype(np.int64), 0, max_id)]


def safe_distance_maps(mask: np.ndarray, fallback_distance: float = 64.0) -> tuple[np.ndarray, np.ndarray]:
    mask_bool = np.asarray(mask, dtype=bool)
    if not bool(mask_bool.any()):
        shape = mask_bool.shape
        return np.zeros(shape, dtype=np.float64), np.full(shape, fallback_distance, dtype=np.float64)
    if bool(mask_bool.all()):
        shape = mask_bool.shape
        return np.full(shape, fallback_distance, dtype=np.float64), np.zeros(shape, dtype=np.float64)
    return temporal.distance_maps(mask_bool)


def integral_image(values: np.ndarray) -> np.ndarray:
    return np.pad(values.astype(np.float64), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)


def window_mean(integral: np.ndarray, pixels: np.ndarray, radius: int, image_shape: tuple[int, int]) -> np.ndarray:
    if len(pixels) == 0:
        return np.zeros((0,), dtype=np.float64)
    height, width = image_shape
    x = np.rint(pixels[:, 0]).astype(np.int64)
    y = np.rint(pixels[:, 1]).astype(np.int64)
    x1 = np.clip(x - radius, 0, width - 1)
    x2 = np.clip(x + radius + 1, 0, width)
    y1 = np.clip(y - radius, 0, height - 1)
    y2 = np.clip(y + radius + 1, 0, height)
    area = np.maximum(1, (x2 - x1) * (y2 - y1)).astype(np.float64)
    sums = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    return sums / area


def pixel_lookup(values: np.ndarray, pixels: np.ndarray, default: float = 0.0) -> np.ndarray:
    if len(pixels) == 0:
        return np.zeros((0,), dtype=np.float64)
    height, width = values.shape[:2]
    x = np.rint(pixels[:, 0]).astype(np.int64)
    y = np.rint(pixels[:, 1]).astype(np.int64)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = np.full((len(pixels),), default, dtype=np.float64)
    result[valid] = values[y[valid], x[valid]]
    return result


def edge_map_from_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    edge = np.clip((gx + gy) / 0.22, 0.0, 1.0)
    return gray, edge


def load_image_context(
    image_path: Path,
    args: argparse.Namespace,
    id_to_name: dict[int, str],
    cache: OrderedDict[str, dict[str, Any]],
) -> dict[str, Any]:
    key = str(image_path)
    if key in cache:
        item = cache.pop(key)
        cache[key] = item
        return item

    source = model_source(args)
    semantic_path = temporal.semantic_cache_path(image_path, source, args.semantic_cache_dir)
    if semantic_path.exists():
        payload = np.load(semantic_path)
        class_map = payload["classes"].astype(np.int16)
        confidence = payload["confidence"].astype(np.float32)
        semantic_source = "cache"
    elif bool(getattr(args, "semantic_on_the_fly_no_cache", False)):
        segmenter = getattr(args, "_semantic_segmenter", None)
        if segmenter is None:
            segmenter = temporal.build_segmenter(args)
            args._semantic_segmenter = segmenter
        segment_args = argparse.Namespace(**vars(args))
        segment_args.disable_semantic_cache = True
        class_map, confidence = temporal.segment_image(image_path, segmenter, segment_args)
        semantic_source = "on_the_fly_no_cache"
    else:
        raise FileNotFoundError(f"missing semantic cache: {semantic_path}")
    with Image.open(image_path) as image:
        gray, edge = edge_map_from_image(image)
    group_codes = group_lookup_array(class_map, id_to_name)
    image_shape = (int(class_map.shape[0]), int(class_map.shape[1]))
    target = (group_codes == GROUP_TO_CODE["target"]).astype(np.float64)
    structure = (group_codes == GROUP_TO_CODE["structure"]).astype(np.float64)
    free_space = (group_codes == GROUP_TO_CODE["free_space"]).astype(np.float64)
    uncertain = (group_codes == GROUP_TO_CODE["uncertain"]).astype(np.float64)
    target_inside, target_outside = safe_distance_maps(target > 0.5)
    support_inside, support_outside = safe_distance_maps((target + structure) > 0.5)
    free_inside, free_outside = safe_distance_maps(free_space > 0.5)
    item = {
        "image_shape": image_shape,
        "semantic_cache_path": semantic_path,
        "semantic_source": semantic_source,
        "class_map": class_map,
        "confidence": confidence.astype(np.float64),
        "group_codes": group_codes,
        "edge": edge,
        "gray": gray,
        "distance_maps": {
            "target_inside": target_inside,
            "target_outside": target_outside,
            "support_inside": support_inside,
            "support_outside": support_outside,
            "free_inside": free_inside,
            "free_outside": free_outside,
        },
        "integrals": {
            "target": integral_image(target),
            "structure": integral_image(structure),
            "free_space": integral_image(free_space),
            "uncertain": integral_image(uncertain),
            "confidence": integral_image(confidence),
            "edge": integral_image(edge),
            "target_conf": integral_image(target * confidence),
            "free_conf": integral_image(free_space * confidence),
        },
    }
    cache[key] = item
    while len(cache) > max(1, int(args.cache_images)):
        cache.popitem(last=False)
    return item


def sample_context(context: dict[str, Any], pixels: np.ndarray, radius: int) -> dict[str, np.ndarray]:
    shape = context["image_shape"]
    integrals = context["integrals"]
    distances = context["distance_maps"]
    group_direct = pixel_lookup(context["group_codes"], pixels, default=GROUP_TO_CODE["uncertain"]).astype(np.int16)
    confidence = pixel_lookup(context["confidence"], pixels, default=0.0)
    edge = window_mean(integrals["edge"], pixels, radius, shape)
    target_density = window_mean(integrals["target"], pixels, radius, shape)
    structure_density = window_mean(integrals["structure"], pixels, radius, shape)
    free_density = window_mean(integrals["free_space"], pixels, radius, shape)
    uncertain_density = window_mean(integrals["uncertain"], pixels, radius, shape)
    target_conf = window_mean(integrals["target_conf"], pixels, radius, shape)
    free_conf = window_mean(integrals["free_conf"], pixels, radius, shape)
    target_core = np.clip(0.65 * target_density + 0.35 * target_conf, 0.0, 1.0)
    free_score = np.clip(0.70 * free_density + 0.30 * free_conf, 0.0, 1.0)
    support_score = np.clip(target_core + 0.45 * structure_density, 0.0, 1.0)
    target_inside_distance = pixel_lookup(distances["target_inside"], pixels, default=0.0)
    target_outside_distance = pixel_lookup(distances["target_outside"], pixels, default=64.0)
    support_inside_distance = pixel_lookup(distances["support_inside"], pixels, default=0.0)
    support_outside_distance = pixel_lookup(distances["support_outside"], pixels, default=64.0)
    free_inside_distance = pixel_lookup(distances["free_inside"], pixels, default=0.0)
    free_outside_distance = pixel_lookup(distances["free_outside"], pixels, default=64.0)
    target_signed_distance_score = np.where(
        target_density > 0.35,
        np.clip(target_inside_distance / 14.0, 0.0, 1.0),
        -np.clip(target_outside_distance / 36.0, 0.0, 1.0),
    )
    support_signed_distance_score = np.where(
        (target_density + structure_density) > 0.35,
        np.clip(support_inside_distance / 18.0, 0.0, 1.0),
        -np.clip(support_outside_distance / 42.0, 0.0, 1.0),
    )
    free_signed_distance_score = np.where(
        free_density > 0.35,
        np.clip(free_inside_distance / 18.0, 0.0, 1.0),
        -np.clip(free_outside_distance / 42.0, 0.0, 1.0),
    )
    return {
        "group": group_direct,
        "confidence": confidence,
        "edge": edge,
        "target_density": target_density,
        "structure_density": structure_density,
        "free_density": free_density,
        "uncertain_density": uncertain_density,
        "target_core": target_core,
        "free_score": free_score,
        "support_score": support_score,
        "target_signed_distance_score": target_signed_distance_score,
        "support_signed_distance_score": support_signed_distance_score,
        "free_signed_distance_score": free_signed_distance_score,
        "target_inside_distance": target_inside_distance,
        "target_outside_distance": target_outside_distance,
        "free_inside_distance": free_inside_distance,
        "free_outside_distance": free_outside_distance,
    }


def project_with_depth(
    points: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    camera = (extrinsic @ homogeneous.T).T[:, :3]
    in_front = camera[:, 2] > 1e-6
    front_idx = np.flatnonzero(in_front)
    if len(front_idx) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    camera_front = camera[front_idx]
    pixels_h = (intrinsic @ camera_front.T).T
    pixels = pixels_h[:, :2] / np.maximum(pixels_h[:, 2:3], 1e-6)
    height, width = image_shape
    in_image = (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    kept = front_idx[in_image].astype(np.int64)
    return kept, pixels[in_image], camera_front[in_image, 2]


def load_multisweep_cached(
    sample_token: str,
    sample: dict[str, Any],
    args: argparse.Namespace,
    sample_cache: OrderedDict[str, dict[str, Any]],
) -> dict[str, Any]:
    if sample_token in sample_cache:
        item = sample_cache.pop(sample_token)
        sample_cache[sample_token] = item
        return item
    item = v4_gen.load_multisweep_points(
        sample,
        args.dataroot,
        max_sweeps=args.max_sweeps,
        max_points_per_sweep=args.max_points_per_sweep,
    )
    sample_cache[sample_token] = item
    while len(sample_cache) > max(1, int(args.cache_samples)):
        sample_cache.popitem(last=False)
    return item


def intrinsic_from_sample(sample: dict[str, Any]) -> np.ndarray:
    cam = (sample.get("cams") or {}).get("CAM_FRONT") or {}
    intrinsic_payload = cam.get("camera_intrinsics")
    if intrinsic_payload is None:
        intrinsic_payload = sample.get("cam_intrinsic")
    intrinsic = np.asarray(intrinsic_payload, dtype=np.float64)
    if intrinsic.shape != (3, 3):
        raise ValueError("missing CAM_FRONT intrinsic")
    return intrinsic


def image_path_from_sample(sample: dict[str, Any], candidate: dict[str, Any], dataroot: Path) -> Path:
    cam = (sample.get("cams") or {}).get("CAM_FRONT") or {}
    data_path = cam.get("data_path") or (candidate.get("sample") or {}).get("cam_front_path")
    if not data_path:
        raise ValueError("missing CAM_FRONT image path")
    return dataroot / str(data_path)


def depth_conflict(pixels: np.ndarray, depths: np.ndarray, image_shape: tuple[int, int], bin_px: int) -> np.ndarray:
    if len(pixels) == 0:
        return np.zeros((0,), dtype=np.float64)
    height, width = image_shape
    bx = np.clip((pixels[:, 0] // bin_px).astype(np.int64), 0, max(0, width // bin_px))
    by = np.clip((pixels[:, 1] // bin_px).astype(np.int64), 0, max(0, height // bin_px))
    bin_ids = by * (width // bin_px + 2) + bx
    result = np.zeros((len(pixels),), dtype=np.float64)
    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        vals = depths[mask]
        if len(vals) < 3:
            continue
        med = float(np.median(vals))
        spread = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
        scale = max(2.5, spread, 0.20 * max(1.0, med))
        result[mask] = np.clip(np.abs(vals - med) / scale, 0.0, 1.0)
    return result


def stats_block(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": round_float(safe_mean(values)),
        "p50": round_float(q(values, 0.50)),
        "p75": round_float(q(values, 0.75)),
        "p90": round_float(q(values, 0.90)),
        "p95": round_float(q(values, 0.95)),
        "max": round_float(float(np.max(values)) if len(values) else 0.0),
    }


def transition_key(current: int, candidate: int) -> str:
    return f"{GROUP_NAMES.get(int(current), 'other')}_to_{GROUP_NAMES.get(int(candidate), 'other')}"


def temporal_dense_summary(sweep_ids: np.ndarray, margin: np.ndarray, risk: np.ndarray) -> dict[str, float]:
    if len(margin) == 0:
        return {
            "sweep_count": 0.0,
            "margin_mean": 0.0,
            "margin_min": 0.0,
            "margin_std": 0.0,
            "positive_sweep_fraction": 0.0,
            "harmful_sweep_fraction": 0.0,
            "sign_consistency": 0.0,
            "risk_max": 0.0,
        }
    sweep_margins: list[float] = []
    sweep_risks: list[float] = []
    for sweep_id in sorted(set(int(value) for value in sweep_ids.tolist())):
        mask = sweep_ids == sweep_id
        if not bool(mask.any()):
            continue
        sweep_margins.append(float(np.mean(margin[mask])))
        sweep_risks.append(float(np.mean(risk[mask])))
    positives = sum(1 for value in sweep_margins if value > 0.0)
    negatives = sum(1 for value in sweep_margins if value < 0.0)
    count = max(1, len(sweep_margins))
    return {
        "sweep_count": float(len(sweep_margins)),
        "margin_mean": safe_mean(sweep_margins),
        "margin_min": min(sweep_margins) if sweep_margins else 0.0,
        "margin_std": safe_std(sweep_margins),
        "positive_sweep_fraction": positives / count,
        "harmful_sweep_fraction": sum(1 for value in sweep_risks if value > 0.35) / count,
        "sign_consistency": max(positives, negatives) / count,
        "risk_max": max(sweep_risks) if sweep_risks else 0.0,
    }


def token_examples(
    shared: np.ndarray,
    sweep_ids: np.ndarray,
    current_pixels: np.ndarray,
    candidate_pixels: np.ndarray,
    depths: np.ndarray,
    cur_group: np.ndarray,
    cand_group: np.ndarray,
    displacement: np.ndarray,
    target_margin: np.ndarray,
    free_margin: np.ndarray,
    edge_margin: np.ndarray,
    depth_delta: np.ndarray,
    dense_margin: np.ndarray,
    dense_risk: np.ndarray,
    limit: int,
) -> dict[str, list[dict[str, Any]]]:
    def make(indices: np.ndarray) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pos in indices[: max(0, limit)]:
            rows.append(
                {
                    "point_index": int(shared[pos]),
                    "sweep_id": int(sweep_ids[pos]),
                    "current_group": GROUP_NAMES.get(int(cur_group[pos]), "other"),
                    "candidate_group": GROUP_NAMES.get(int(cand_group[pos]), "other"),
                    "depth_m": round_float(float(depths[pos])),
                    "current_uv": [round_float(float(current_pixels[pos, 0])), round_float(float(current_pixels[pos, 1]))],
                    "candidate_uv": [round_float(float(candidate_pixels[pos, 0])), round_float(float(candidate_pixels[pos, 1]))],
                    "displacement_px": round_float(float(displacement[pos])),
                    "target_core_margin": round_float(float(target_margin[pos])),
                    "free_space_margin": round_float(float(free_margin[pos])),
                    "edge_margin": round_float(float(edge_margin[pos])),
                    "depth_conflict_delta": round_float(float(depth_delta[pos])),
                    "dense_margin": round_float(float(dense_margin[pos])),
                    "dense_risk": round_float(float(dense_risk[pos])),
                }
            )
        return rows

    if len(shared) == 0:
        return {"top_positive_tokens": [], "top_risk_tokens": []}
    positive_order = np.argsort(-dense_margin)
    risk_order = np.argsort(-dense_risk)
    return {
        "top_positive_tokens": make(positive_order),
        "top_risk_tokens": make(risk_order),
    }


def ranked_positions(values: np.ndarray, limit: int, mask: np.ndarray | None = None) -> np.ndarray:
    if limit <= 0 or len(values) == 0:
        return np.empty((0,), dtype=np.int64)
    valid = np.ones((len(values),), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    positions = np.flatnonzero(valid)
    if len(positions) == 0:
        return np.empty((0,), dtype=np.int64)
    order = positions[np.argsort(-values[positions], kind="mergesort")]
    return order[:limit].astype(np.int64)


def deterministic_stratified_positions(
    candidate_id: str,
    sweep_ids: np.ndarray,
    cur_group: np.ndarray,
    cand_group: np.ndarray,
    dense_margin: np.ndarray,
    dense_risk: np.ndarray,
    limit: int,
) -> np.ndarray:
    if limit <= 0 or len(sweep_ids) == 0:
        return np.empty((0,), dtype=np.int64)
    background = np.flatnonzero(
        (dense_risk <= 0.08)
        & (np.abs(dense_margin) <= 0.05)
        & (cur_group == cand_group)
    )
    if len(background) == 0:
        background = np.arange(len(sweep_ids), dtype=np.int64)
    seed = int(hashlib.sha1(candidate_id.encode("utf-8")).hexdigest()[:8], 16)
    keyed: list[tuple[tuple[int, int, float], int]] = []
    for pos in background.tolist():
        key = (
            int(sweep_ids[pos]),
            int(cur_group[pos]),
            ((pos * 2654435761 + seed) % 1_000_003) / 1_000_003.0,
        )
        keyed.append((key, int(pos)))
    keyed.sort(key=lambda item: item[0])
    if len(keyed) <= limit:
        return np.asarray([pos for _, pos in keyed], dtype=np.int64)
    step = len(keyed) / float(limit)
    picked = [keyed[min(len(keyed) - 1, int(i * step))][1] for i in range(limit)]
    return np.asarray(picked, dtype=np.int64)


def temporal_inconsistent_positions(
    sweep_ids: np.ndarray,
    dense_margin: np.ndarray,
    dense_risk: np.ndarray,
    limit: int,
) -> np.ndarray:
    if limit <= 0 or len(sweep_ids) == 0:
        return np.empty((0,), dtype=np.int64)
    overall = safe_mean(dense_margin)
    overall_sign = 1 if overall > 0.0 else -1 if overall < 0.0 else 0
    keep_sweeps: set[int] = set()
    for sweep_id in sorted(set(int(value) for value in sweep_ids.tolist())):
        mask = sweep_ids == sweep_id
        if not bool(mask.any()):
            continue
        sweep_margin = safe_mean(dense_margin[mask])
        sweep_risk = safe_mean(dense_risk[mask])
        sweep_sign = 1 if sweep_margin > 0.0 else -1 if sweep_margin < 0.0 else 0
        if (overall_sign and sweep_sign and sweep_sign != overall_sign) or sweep_risk > 0.18:
            keep_sweeps.add(sweep_id)
    if not keep_sweeps:
        return np.empty((0,), dtype=np.int64)
    mask = np.asarray([int(value) in keep_sweeps for value in sweep_ids.tolist()], dtype=bool)
    score = np.maximum(dense_risk, np.abs(dense_margin))
    return ranked_positions(score, limit, mask)


def dense_token_set_payload(
    candidate_id: str,
    shared: np.ndarray,
    sweep_ids: np.ndarray,
    current_pixels: np.ndarray,
    candidate_pixels: np.ndarray,
    depths: np.ndarray,
    cur_group: np.ndarray,
    cand_group: np.ndarray,
    displacement: np.ndarray,
    target_margin: np.ndarray,
    support_margin: np.ndarray,
    free_margin: np.ndarray,
    edge_margin: np.ndarray,
    confidence_margin: np.ndarray,
    target_distance_margin: np.ndarray,
    support_distance_margin: np.ndarray,
    free_distance_margin: np.ndarray,
    depth_delta: np.ndarray,
    positive: np.ndarray,
    dense_margin: np.ndarray,
    dense_risk: np.ndarray,
    time_lags: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    max_tokens = int(getattr(args, "max_token_set_tokens", 0) or 0)
    if max_tokens <= 0 or len(shared) == 0:
        return {
            "max_tokens": max_tokens,
            "tokens": [],
            "token_count": 0,
            "source_shared_projected_points": int(len(shared)),
        }

    quotas = {
        "top_positive": int(getattr(args, "top_positive_tokens", 128)),
        "top_risk": int(getattr(args, "top_risk_tokens", 128)),
        "high_displacement": int(getattr(args, "top_displacement_tokens", 64)),
        "semantic_transition": int(getattr(args, "transition_tokens", 96)),
        "temporal_inconsistent": int(getattr(args, "temporal_inconsistent_tokens", 64)),
        "stratified_background": int(getattr(args, "stratified_background_tokens", 96)),
    }
    selected: dict[int, set[str]] = {}

    def add(reason: str, positions: np.ndarray) -> None:
        for pos in positions.tolist():
            selected.setdefault(int(pos), set()).add(reason)

    add("top_positive", ranked_positions(dense_margin, quotas["top_positive"], dense_margin > 0.0))
    add("top_risk", ranked_positions(dense_risk, quotas["top_risk"], dense_risk > 0.0))
    add("high_displacement", ranked_positions(displacement, quotas["high_displacement"]))
    transition_mask = cur_group != cand_group
    transition_score = np.maximum(np.abs(dense_margin), displacement / 80.0)
    add("semantic_transition", ranked_positions(transition_score, quotas["semantic_transition"], transition_mask))
    add("temporal_inconsistent", temporal_inconsistent_positions(sweep_ids, dense_margin, dense_risk, quotas["temporal_inconsistent"]))
    add(
        "stratified_background",
        deterministic_stratified_positions(
            candidate_id,
            sweep_ids,
            cur_group,
            cand_group,
            dense_margin,
            dense_risk,
            quotas["stratified_background"],
        ),
    )

    reason_priority = {
        "top_risk": 0,
        "top_positive": 1,
        "semantic_transition": 2,
        "temporal_inconsistent": 3,
        "high_displacement": 4,
        "stratified_background": 5,
    }

    def position_key(pos: int) -> tuple[int, float, int]:
        best_priority = min(reason_priority.get(reason, 99) for reason in selected[pos])
        strength = max(float(dense_risk[pos]), max(0.0, float(dense_margin[pos])), float(displacement[pos]) / 100.0)
        return best_priority, -strength, int(shared[pos])

    kept = sorted(selected, key=position_key)[:max_tokens]
    reason_counts = Counter(reason for pos in kept for reason in selected[pos])
    tokens: list[dict[str, Any]] = []
    reason_order = sorted(reason_priority, key=reason_priority.get)
    for pos in kept:
        tokens.append(
            {
                "point_index": int(shared[pos]),
                "sweep_id": int(sweep_ids[pos]),
                "time_lag_s": round_float(float(time_lags[pos])),
                "current_group": GROUP_NAMES.get(int(cur_group[pos]), "other"),
                "candidate_group": GROUP_NAMES.get(int(cand_group[pos]), "other"),
                "depth_m": round_float(float(depths[pos])),
                "current_uv": [round_float(float(current_pixels[pos, 0])), round_float(float(current_pixels[pos, 1]))],
                "candidate_uv": [round_float(float(candidate_pixels[pos, 0])), round_float(float(candidate_pixels[pos, 1]))],
                "displacement_px": round_float(float(displacement[pos])),
                "target_core_margin": round_float(float(target_margin[pos])),
                "support_margin": round_float(float(support_margin[pos])),
                "free_space_margin": round_float(float(free_margin[pos])),
                "edge_margin": round_float(float(edge_margin[pos])),
                "confidence_margin": round_float(float(confidence_margin[pos])),
                "target_distance_margin": round_float(float(target_distance_margin[pos])),
                "support_distance_margin": round_float(float(support_distance_margin[pos])),
                "free_distance_margin": round_float(float(free_distance_margin[pos])),
                "depth_conflict_delta": round_float(float(depth_delta[pos])),
                "positive_score": round_float(float(positive[pos])),
                "dense_margin": round_float(float(dense_margin[pos])),
                "dense_risk": round_float(float(dense_risk[pos])),
                "selection_reasons": [reason for reason in reason_order if reason in selected[pos]],
            }
        )

    return {
        "max_tokens": max_tokens,
        "token_count": len(tokens),
        "source_shared_projected_points": int(len(shared)),
        "selection_policy": {
            "description": "deterministic mixed tail-preserving token selection over pre-writeback dense correspondence tokens",
            "quotas": quotas,
            "cap_priority": reason_order,
        },
        "selection_reason_counts": {key: int(reason_counts.get(key, 0)) for key in reason_order},
        "token_feature_names": [
            "sweep_id",
            "time_lag_s",
            "current_group",
            "candidate_group",
            "depth_m",
            "current_uv",
            "candidate_uv",
            "displacement_px",
            "target_core_margin",
            "support_margin",
            "free_space_margin",
            "edge_margin",
            "confidence_margin",
            "target_distance_margin",
            "support_distance_margin",
            "free_distance_margin",
            "depth_conflict_delta",
            "positive_score",
            "dense_margin",
            "dense_risk",
            "selection_reasons",
        ],
        "tokens": tokens,
    }


def build_dense_payload(
    v2: dict[str, Any],
    candidate: dict[str, Any],
    sample: dict[str, Any],
    v5: dict[str, Any],
    v51: dict[str, Any],
    args: argparse.Namespace,
    id_to_name: dict[int, str],
    sample_cache: OrderedDict[str, dict[str, Any]],
    image_cache: OrderedDict[str, dict[str, Any]],
) -> dict[str, Any]:
    sample_token = str(v2.get("sample_token") or "")
    points_blob = load_multisweep_cached(sample_token, sample, args, sample_cache)
    points = points_blob["points"]
    sweep_ids_all = points_blob["sweep_ids"]
    time_lags_all = points_blob["time_lags"]
    intrinsic = intrinsic_from_sample(sample)
    image_path = image_path_from_sample(sample, candidate, args.dataroot)
    context = load_image_context(image_path, args, id_to_name, image_cache)
    image_shape = context["image_shape"]
    current = v4_gen.matrix(candidate["current_extrinsic"])
    proposed = v4_gen.matrix(candidate["candidate_extrinsic"])
    cur_idx, cur_pixels, cur_depth = project_with_depth(points, current, intrinsic, image_shape)
    cand_idx, cand_pixels, cand_depth = project_with_depth(points, proposed, intrinsic, image_shape)
    shared, cur_pos, cand_pos = np.intersect1d(cur_idx, cand_idx, assume_unique=True, return_indices=True)
    if len(shared) == 0:
        raise ValueError(f"no shared current/candidate projected points for {sample_token}")

    cur_pixels_s = cur_pixels[cur_pos]
    cand_pixels_s = cand_pixels[cand_pos]
    cur_depth_s = cur_depth[cur_pos]
    cand_depth_s = cand_depth[cand_pos]
    sweep_ids = sweep_ids_all[shared]
    time_lags = time_lags_all[shared]
    cur_ctx = sample_context(context, cur_pixels_s, args.patch_radius_px)
    cand_ctx = sample_context(context, cand_pixels_s, args.patch_radius_px)

    displacement = np.linalg.norm(cand_pixels_s - cur_pixels_s, axis=1)
    cur_conflict = depth_conflict(cur_pixels_s, cur_depth_s, image_shape, args.depth_bin_px)
    cand_conflict = depth_conflict(cand_pixels_s, cand_depth_s, image_shape, args.depth_bin_px)
    depth_delta = cand_conflict - cur_conflict

    target_margin = cand_ctx["target_core"] - cur_ctx["target_core"]
    support_margin = cand_ctx["support_score"] - cur_ctx["support_score"]
    free_margin = cand_ctx["free_score"] - cur_ctx["free_score"]
    edge_margin = cand_ctx["edge"] - cur_ctx["edge"]
    confidence_margin = cand_ctx["confidence"] - cur_ctx["confidence"]
    target_distance_margin = cand_ctx["target_signed_distance_score"] - cur_ctx["target_signed_distance_score"]
    support_distance_margin = cand_ctx["support_signed_distance_score"] - cur_ctx["support_signed_distance_score"]
    free_distance_margin = cand_ctx["free_signed_distance_score"] - cur_ctx["free_signed_distance_score"]
    target_damage = (cur_ctx["target_core"] > 0.35) & (cand_ctx["target_core"] < cur_ctx["target_core"] - 0.18)
    free_crossing = (cand_ctx["free_score"] > 0.45) & (cand_ctx["free_score"] > cur_ctx["free_score"] + 0.12)
    free_distance_crossing = free_distance_margin > 0.20
    target_core_entry = (cand_ctx["target_core"] > 0.55) & (cur_ctx["target_core"] <= 0.45)
    boundary_to_core = (
        (cur_ctx["target_core"] > 0.15)
        & (cur_ctx["target_core"] <= 0.55)
        & ((cand_ctx["target_core"] > cur_ctx["target_core"] + 0.18) | (target_distance_margin > 0.18))
    )
    target_to_background = (
        (cur_ctx["group"] == GROUP_TO_CODE["target"])
        & ~np.isin(cand_ctx["group"], [GROUP_TO_CODE["target"], GROUP_TO_CODE["structure"]])
    )
    background_to_target = (
        ~np.isin(cur_ctx["group"], [GROUP_TO_CODE["target"], GROUP_TO_CODE["structure"]])
        & (cand_ctx["group"] == GROUP_TO_CODE["target"])
    )
    object_to_free = (
        np.isin(cur_ctx["group"], [GROUP_TO_CODE["target"], GROUP_TO_CODE["structure"]])
        & (cand_ctx["group"] == GROUP_TO_CODE["free_space"])
    )
    free_to_object = (
        (cur_ctx["group"] == GROUP_TO_CODE["free_space"])
        & np.isin(cand_ctx["group"], [GROUP_TO_CODE["target"], GROUP_TO_CODE["structure"]])
    )

    positive = np.clip(
        0.38 * np.maximum(0.0, target_margin)
        + 0.18 * np.maximum(0.0, target_distance_margin)
        + 0.16 * np.maximum(0.0, support_margin)
        + 0.11 * np.maximum(0.0, support_distance_margin)
        + 0.11 * np.maximum(0.0, edge_margin)
        + 0.08 * np.maximum(0.0, confidence_margin)
        + 0.10 * target_core_entry.astype(np.float64)
        + 0.08 * boundary_to_core.astype(np.float64),
        0.0,
        1.0,
    )
    risk = np.clip(
        0.36 * np.maximum(0.0, free_margin)
        + 0.18 * np.maximum(0.0, free_distance_margin)
        + 0.22 * target_damage.astype(np.float64)
        + 0.14 * object_to_free.astype(np.float64)
        + 0.06 * free_distance_crossing.astype(np.float64)
        + 0.10 * np.maximum(0.0, depth_delta)
        + 0.04 * np.clip((displacement - 35.0) / 55.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    dense_margin = positive - risk
    temporal_summary = temporal_dense_summary(sweep_ids, dense_margin, risk)

    transitions = Counter(
        transition_key(int(left), int(right))
        for left, right in zip(cur_ctx["group"].tolist(), cand_ctx["group"].tolist())
    )
    transition_rates = {
        key: round_float(value / max(1, len(shared)))
        for key, value in sorted(transitions.items())
    }
    dense_feature_vector = {
        "dense.observability.total_points": float(len(points)),
        "dense.observability.current_projected_points": float(len(cur_idx)),
        "dense.observability.candidate_projected_points": float(len(cand_idx)),
        "dense.observability.shared_projected_points": float(len(shared)),
        "dense.observability.shared_projected_ratio": len(shared) / max(1, len(points)),
        "dense.displacement.mean_px": safe_mean(displacement),
        "dense.displacement.p50_px": q(displacement, 0.50),
        "dense.displacement.p90_px": q(displacement, 0.90),
        "dense.displacement.p95_px": q(displacement, 0.95),
        "dense.transition.background_to_target_rate": float(background_to_target.mean()) if len(shared) else 0.0,
        "dense.transition.target_to_background_rate": float(target_to_background.mean()) if len(shared) else 0.0,
        "dense.transition.free_to_object_rate": float(free_to_object.mean()) if len(shared) else 0.0,
        "dense.transition.object_to_free_rate": float(object_to_free.mean()) if len(shared) else 0.0,
        "dense.transition.target_core_entry_rate": float(target_core_entry.mean()) if len(shared) else 0.0,
        "dense.transition.boundary_to_core_rate": float(boundary_to_core.mean()) if len(shared) else 0.0,
        "dense.margin.target_core_mean": safe_mean(target_margin),
        "dense.margin.target_core_p75": q(target_margin, 0.75),
        "dense.margin.target_core_p95": q(target_margin, 0.95),
        "dense.boundary.target_signed_margin_mean": safe_mean(target_distance_margin),
        "dense.boundary.target_signed_margin_p75": q(target_distance_margin, 0.75),
        "dense.boundary.target_signed_margin_p95": q(target_distance_margin, 0.95),
        "dense.boundary.support_signed_margin_mean": safe_mean(support_distance_margin),
        "dense.boundary.support_signed_margin_p75": q(support_distance_margin, 0.75),
        "dense.boundary.target_boundary_approach_rate": float((target_distance_margin > 0.12).mean()) if len(shared) else 0.0,
        "dense.margin.support_mean": safe_mean(support_margin),
        "dense.margin.edge_mean": safe_mean(edge_margin),
        "dense.margin.confidence_mean": safe_mean(confidence_margin),
        "dense.risk.free_space_crossing_rate": float((free_crossing | free_distance_crossing).mean()) if len(shared) else 0.0,
        "dense.risk.free_space_margin_p95": q(free_margin, 0.95),
        "dense.risk.free_space_signed_margin_mean": safe_mean(free_distance_margin),
        "dense.risk.free_space_signed_margin_p95": q(free_distance_margin, 0.95),
        "dense.risk.free_space_distance_crossing_rate": float(free_distance_crossing.mean()) if len(shared) else 0.0,
        "dense.risk.target_damage_rate": float(target_damage.mean()) if len(shared) else 0.0,
        "dense.risk.dense_risk_mean": safe_mean(risk),
        "dense.risk.dense_risk_p95": q(risk, 0.95),
        "dense.depth.current_conflict_mean": safe_mean(cur_conflict),
        "dense.depth.candidate_conflict_mean": safe_mean(cand_conflict),
        "dense.depth.conflict_delta_mean": safe_mean(depth_delta),
        "dense.depth.conflict_delta_p95": q(depth_delta, 0.95),
        "dense.depth.improvement_rate": float((depth_delta < -0.05).mean()) if len(depth_delta) else 0.0,
        "dense.temporal.sweep_count": temporal_summary["sweep_count"],
        "dense.temporal.margin_mean": temporal_summary["margin_mean"],
        "dense.temporal.margin_min": temporal_summary["margin_min"],
        "dense.temporal.margin_std": temporal_summary["margin_std"],
        "dense.temporal.positive_sweep_fraction": temporal_summary["positive_sweep_fraction"],
        "dense.temporal.harmful_sweep_fraction": temporal_summary["harmful_sweep_fraction"],
        "dense.temporal.sign_consistency": temporal_summary["sign_consistency"],
        "dense.temporal.risk_max": temporal_summary["risk_max"],
        "dense.score.positive_mean": safe_mean(positive),
        "dense.score.positive_p95": q(positive, 0.95),
        "dense.score.margin_mean": safe_mean(dense_margin),
        "dense.score.margin_p75": q(dense_margin, 0.75),
        "dense.score.margin_p95": q(dense_margin, 0.95),
        "dense.score.positive_token_rate": float((dense_margin > 0.08).mean()) if len(shared) else 0.0,
        "dense.score.risk_token_rate": float((risk > 0.30).mean()) if len(shared) else 0.0,
        "v5_2.inherited.v5_image_support_score": v51_gen.num(v5, "v5_heuristic_scores.image_support_score"),
        "v5_2.inherited.v5_pointcloud_support_score": v51_gen.num(v5, "v5_heuristic_scores.pointcloud_support_score"),
        "v5_2.inherited.v5_1_local_alignment_score": v51_gen.num(v51, "v5_1_heuristic_scores.local_alignment_score"),
        "v5_2.inherited.v5_1_local_harm_pressure_score": v51_gen.num(v51, "v5_1_heuristic_scores.local_harm_pressure_score"),
    }
    positive_dense_margin = clip01(
        0.22 * np.maximum(0.0, dense_feature_vector["dense.margin.target_core_p75"]) * 4.0
        + 0.22 * np.maximum(0.0, dense_feature_vector["dense.boundary.target_signed_margin_p75"]) * 3.0
        + 0.15 * dense_feature_vector["dense.boundary.target_boundary_approach_rate"] * 4.0
        + 0.14 * dense_feature_vector["dense.transition.background_to_target_rate"] * 8.0
        + 0.11 * dense_feature_vector["dense.transition.target_core_entry_rate"] * 6.0
        + 0.08 * np.maximum(0.0, dense_feature_vector["dense.margin.edge_mean"]) * 3.0
        + 0.08 * dense_feature_vector["dense.score.positive_token_rate"] * 4.0
    )
    free_space_crossing_score = clip01(
        0.34 * dense_feature_vector["dense.risk.free_space_crossing_rate"] * 8.0
        + 0.22 * np.maximum(0.0, dense_feature_vector["dense.risk.free_space_margin_p95"]) * 3.0
        + 0.22 * np.maximum(0.0, dense_feature_vector["dense.risk.free_space_signed_margin_p95"]) * 2.4
        + 0.14 * dense_feature_vector["dense.transition.object_to_free_rate"] * 8.0
        + 0.08 * temporal_summary["harmful_sweep_fraction"]
    )
    target_damage_score = clip01(
        0.42 * dense_feature_vector["dense.risk.target_damage_rate"] * 8.0
        + 0.24 * dense_feature_vector["dense.transition.target_to_background_rate"] * 8.0
        + 0.18 * np.maximum(0.0, -dense_feature_vector["dense.margin.target_core_mean"]) * 4.0
        + 0.16 * dense_feature_vector["dense.risk.dense_risk_p95"]
    )
    depth_conflict_score = clip01(
        0.50 * np.maximum(0.0, dense_feature_vector["dense.depth.conflict_delta_mean"]) * 3.0
        + 0.30 * np.maximum(0.0, dense_feature_vector["dense.depth.conflict_delta_p95"]) * 2.0
        + 0.20 * (1.0 - dense_feature_vector["dense.depth.improvement_rate"])
    )
    temporal_consistency = clip01(
        0.38 * temporal_summary["positive_sweep_fraction"]
        + 0.32 * temporal_summary["sign_consistency"]
        + 0.18 * (1.0 - min(1.0, temporal_summary["margin_std"] * 5.0))
        + 0.12 * (1.0 - temporal_summary["harmful_sweep_fraction"])
    )
    dense_uncertainty = clip01(
        0.32 * (1.0 - min(1.0, dense_feature_vector["dense.observability.shared_projected_points"] / 1200.0))
        + 0.20 * float(len(id_to_name) == 0)
        + 0.18 * (1.0 - min(1.0, dense_feature_vector["dense.observability.shared_projected_ratio"] * 6.0))
        + 0.16 * (1.0 - min(1.0, temporal_summary["sweep_count"] / max(1, args.max_sweeps)))
        + 0.14 * min(1.0, dense_feature_vector["dense.displacement.p95_px"] / 80.0)
    )
    safe_dense_accept_score = (
        positive_dense_margin
        + 0.18 * temporal_consistency
        - 0.88 * free_space_crossing_score
        - 0.76 * target_damage_score
        - 0.40 * depth_conflict_score
        - 0.18 * dense_uncertainty
    )
    dense_feature_vector.update(
        {
            "dense.heuristic.positive_dense_margin_score": positive_dense_margin,
            "dense.heuristic.free_space_crossing_score": free_space_crossing_score,
            "dense.heuristic.target_damage_score": target_damage_score,
            "dense.heuristic.depth_conflict_score": depth_conflict_score,
            "dense.heuristic.temporal_dense_consistency_score": temporal_consistency,
            "dense.heuristic.dense_uncertainty_score": dense_uncertainty,
            "dense.heuristic.safe_dense_accept_score": safe_dense_accept_score,
        }
    )
    feature_vector = {key: round_float(value) for key, value in sorted(dense_feature_vector.items())}
    examples = token_examples(
        shared,
        sweep_ids,
        cur_pixels_s,
        cand_pixels_s,
        cur_depth_s,
        cur_ctx["group"],
        cand_ctx["group"],
        displacement,
        target_margin,
        free_margin,
        edge_margin,
        depth_delta,
        dense_margin,
        risk,
        args.max_token_examples,
    )
    payload = {
        "schema_version": "calibguard.stage9_v5_2_dense_correspondence_tokens.v1",
        "evidence_version": "stage9_v5_2_dense_current_candidate_correspondence.v1",
        "candidate_id": v2.get("candidate_id"),
        "sample_token": sample_token,
        "split": v2.get("split"),
        "source_evidence_versions": {
            "stage9_v2": v2.get("evidence_version"),
            "stage9_v5": v5.get("evidence_version"),
            "stage9_v5_1": v51.get("evidence_version"),
        },
        "source_boundary": (
            "pre-writeback dense point correspondence from raw CAM_FRONT image, frozen semantic cache, "
            "raw nuScenes 10-sweep LiDAR, camera intrinsics, and current/candidate extrinsics only; "
            "no Stage 5 labels, GT boxes, downstream metrics, detector internals, or upstream scores"
        ),
        "representation": {
            "stage": "Stage 9 v5.2 Dense Current-Candidate Correspondence",
            "unit": "LiDAR point with paired current and candidate image contexts",
            "purpose": "preserve point-level movement direction, semantic transition, free-space crossing, depth conflict, and temporal dense consistency before Stage 10",
            "cache_is_full_resolution_context_not_full_token_dump": True,
        },
        "dense_correspondence_summary": {
            "point_context": {
                "image_shape": {"height": image_shape[0], "width": image_shape[1]},
                "semantic_cache_path": str(context["semantic_cache_path"]),
                "semantic_source": str(context.get("semantic_source") or "cache"),
                "patch_radius_px": int(args.patch_radius_px),
                "depth_bin_px": int(args.depth_bin_px),
                "max_sweeps": int(args.max_sweeps),
                "used_sweeps": int(len(points_blob["paths"])),
                "max_points_per_sweep": int(args.max_points_per_sweep),
                "time_lag_min": round_float(float(np.min(time_lags_all)) if len(time_lags_all) else 0.0),
                "time_lag_max": round_float(float(np.max(time_lags_all)) if len(time_lags_all) else 0.0),
            },
            "observability": {
                "total_points": int(len(points)),
                "current_projected_points": int(len(cur_idx)),
                "candidate_projected_points": int(len(cand_idx)),
                "shared_projected_points": int(len(shared)),
                "shared_projected_ratio": round_float(len(shared) / max(1, len(points))),
            },
            "transition_rates": transition_rates,
            "target_core_margin": stats_block(target_margin),
            "free_space_margin": stats_block(free_margin),
            "dense_margin": stats_block(dense_margin),
            "dense_risk": stats_block(risk),
            "temporal_dense_consistency": {key: round_float(value) for key, value in temporal_summary.items()},
        },
        "v5_2_heuristic_scores": {
            "positive_dense_margin_score": round_float(positive_dense_margin),
            "free_space_crossing_score": round_float(free_space_crossing_score),
            "target_damage_score": round_float(target_damage_score),
            "depth_conflict_score": round_float(depth_conflict_score),
            "temporal_dense_consistency_score": round_float(temporal_consistency),
            "dense_uncertainty_score": round_float(dense_uncertainty),
            "safe_dense_accept_score": round_float(safe_dense_accept_score),
        },
        "dense_token_examples": examples,
        "frozen_feature_vector": feature_vector,
    }
    if bool(getattr(args, "include_token_set", False)):
        payload["dense_token_set"] = dense_token_set_payload(
            str(v2.get("candidate_id") or ""),
            shared,
            sweep_ids,
            cur_pixels_s,
            cand_pixels_s,
            cur_depth_s,
            cur_ctx["group"],
            cand_ctx["group"],
            displacement,
            target_margin,
            support_margin,
            free_margin,
            edge_margin,
            confidence_margin,
            target_distance_margin,
            support_distance_margin,
            free_distance_margin,
            depth_delta,
            positive,
            dense_margin,
            risk,
            time_lags,
            args,
        )
    assert_no_prewriteback_leakage(payload, context="Stage 9 v5.2 dense correspondence tokens")
    return payload


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    source_rows = v4_gen.load_source_rows(args.source_evidence, args.max_rows)
    needed_ids = {str(row.get("candidate_id") or "") for row in source_rows if row.get("candidate_id")}
    needed_samples = {str(row.get("sample_token") or "") for row in source_rows if row.get("sample_token")}
    candidates = v4_gen.load_candidate_map(args.candidates, needed_ids)
    infos = v4_gen.load_info_subset(args.info_pkl, needed_samples)
    missing_after_primary = needed_samples - set(infos)
    if missing_after_primary:
        infos.update(v4_gen.load_info_subset(args.fallback_info_pkl, missing_after_primary))
    v5_index = v5_gen.load_index(args.stage9_v5)
    v51_index = v5_gen.load_index(args.stage9_v5_1)
    missing_candidates = sorted(needed_ids - set(candidates))
    missing_infos = sorted(needed_samples - set(infos))
    missing_v5 = sorted(needed_ids - set(v5_index))
    missing_v51 = sorted(needed_ids - set(v51_index))
    if missing_candidates:
        failures.append(f"missing candidate rows: {missing_candidates[:5]}")
    if missing_infos:
        failures.append(f"missing nuScenes info rows: {missing_infos[:5]}")
    if missing_v5:
        failures.append(f"missing v5 rows: {missing_v5[:5]}")
    if missing_v51:
        failures.append(f"missing v5.1 rows: {missing_v51[:5]}")

    id_to_name = load_id_to_name(args)
    if not id_to_name:
        failures.append("missing semantic id2label config for dense semantic context")

    rows: list[dict[str, Any]] = []
    sample_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    image_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for index, row in enumerate(source_rows, start=1):
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        candidate = candidates.get(candidate_id)
        sample = infos.get(sample_token)
        v5 = v5_index.get(candidate_id)
        v51 = v51_index.get(candidate_id)
        if candidate is None or sample is None or v5 is None or v51 is None:
            continue
        try:
            rows.append(build_dense_payload(row, candidate, sample, v5, v51, args, id_to_name, sample_cache, image_cache))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"row {index} {candidate_id}: {type(exc).__name__}: {exc}")
            if len(failures) >= 12:
                break

    written = write_jsonl(args.output, rows)
    feature_names = sorted((rows[0].get("frozen_feature_vector") or {}).keys()) if rows else []
    report = {
        "schema_version": "calibguard.stage9_v5_2_dense_correspondence_tokens_report.v1",
        "ready": written > 0 and not failures and not missing_candidates and not missing_infos and not missing_v5 and not missing_v51,
        "stage": "Stage 9 v5.2 Dense Current-Candidate Correspondence",
        "claim_boundary": (
            "This generator creates pre-writeback dense point correspondence evidence only. It does not read Stage 5 labels, "
            "GT boxes, downstream detector outputs, downstream metrics, detector internals, or upstream scores."
        ),
        "inputs": {
            "source_evidence": rel(args.source_evidence),
            "stage9_v5": rel(args.stage9_v5),
            "stage9_v5_1": rel(args.stage9_v5_1),
            "candidates": str(args.candidates),
            "info_pkl": str(args.info_pkl),
            "fallback_info_pkl": str(args.fallback_info_pkl),
            "semantic_cache_dir": str(args.semantic_cache_dir),
            "semantic_model_source": model_source(args),
            "semantic_on_the_fly_no_cache": bool(getattr(args, "semantic_on_the_fly_no_cache", False)),
        },
        "output": rel(args.output),
        "rows_requested": len(source_rows),
        "rows_written": written,
        "unique_samples": len({row.get("sample_token") for row in rows}),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "max_sweeps": args.max_sweeps,
        "max_points_per_sweep": args.max_points_per_sweep,
        "patch_radius_px": args.patch_radius_px,
        "depth_bin_px": args.depth_bin_px,
        "representation_components": [
            "point_level_current_candidate_projection_pair",
            "frozen_semantic_context_at_current_and_candidate_pixels",
            "full_resolution_image_edge_context",
            "semantic_transition_matrix",
            "free_space_crossing_and_target_damage_tokens",
            "local_depth_order_conflict_delta",
            "multi_sweep_temporal_dense_consistency",
        ],
        "state_marker": "audit_stage9_v5_2_dense_correspondence_alignment",
        "failures": failures,
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "rows_written": written,
                "unique_samples": report["unique_samples"],
                "feature_count": report["feature_count"],
                "failure_count": len(failures),
                "state_marker": report["state_marker"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    print(f"wrote {rel(args.report)}")
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
