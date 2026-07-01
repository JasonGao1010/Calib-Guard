#!/usr/bin/env python3
"""Build Stage 9 v2 paired semantic-temporal CalibGuard evidence.

The evidence unit is a semantic connected component in one frame, compared
under current and candidate extrinsics. The script uses only pre-writeback
inputs: raw images, LiDAR points, current/candidate extrinsics, a frozen
semantic segmenter, and neighboring nuScenes keyframes. Evaluation targets are
not loaded here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402
from calibguard.schemas import LocalPairEvidenceRecord  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_MANIFEST = ROOT / "outputs" / "local_pair_conflict_probe_manifest.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
DEFAULT_SEMANTIC_CACHE_DIR = DATA_ROOT / "cache" / "semantic_segmentation" / "segformer_cityscapes_b0"
DEFAULT_SEMANTIC_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
DEFAULT_SEMANTIC_MODEL_DIR = DATA_ROOT / "models" / "segformer_cityscapes_b0"

TARGET_CLASSES = {
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
}
TARGET_GEOMETRY_CLASSES = {
    "sidewalk",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
}
LOW_VALUE_CLASSES = {
    "road",
    "building",
    "vegetation",
    "terrain",
    "sky",
}
RIGID_TARGET_CLASSES = {"car", "truck", "bus", "train"}
SMALL_DYNAMIC_TARGET_CLASSES = {"person", "rider", "motorcycle", "bicycle"}
GEOMETRY_TARGET_RELEVANCE_WEIGHT = 0.48
UNCERTAIN_TARGET_RELEVANCE_WEIGHT = 0.10
GEOMETRY_HAZARD_SHIFT_WEIGHT = 0.36
BOUNDARY_NEAR_PX = 18.0
INTERIOR_STABLE_PX = 5.0
POINT_CLUSTER_RADIUS_M = 1.45
POINT_CLUSTER_GOOD_NEIGHBORS = 3
SEMANTIC_SOFT_SUPPORT_WEIGHT = 0.5
SUPPORT_SIGNAL_FRAME_THRESHOLD = 0.012
LOW_HAZARD_SUPPORT_THRESHOLD = 0.085


@dataclass
class FrameSensor:
    sample_token: str
    relative_index: int
    image_path: Path
    lidar_path: Path
    cam_token: str
    timestamp: int


@dataclass
class SemanticSegmenter:
    model_id: str
    processor: Any
    model: Any
    device: str
    id_to_name: dict[int, str]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def load_candidate_map(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id", ""))
        if candidate_id in needed:
            found[candidate_id] = row
            if len(found) == len(needed):
                break
    missing = sorted(needed - set(found))
    if missing:
        raise RuntimeError(f"missing candidate rows: {missing[:5]}")
    return found


def matrix(value: Any) -> np.ndarray:
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"expected 4x4 matrix, got {mat.shape}")
    return mat


def rotation_delta_deg(left: np.ndarray, right: np.ndarray) -> float:
    rot = right[:3, :3] @ left[:3, :3].T
    trace = float(np.trace(rot))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return float(math.degrees(math.acos(cos_theta)))


def image_shape(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
    return int(height), int(width)


def load_points(path: Path, max_points: int) -> np.ndarray:
    points = np.fromfile(path, dtype=np.float32)
    feature_dim = 5 if points.size % 5 == 0 else 4
    points = points.reshape(-1, feature_dim)[:, :3].astype(np.float64)
    if max_points > 0 and len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points = points[indices]
    return points


def project(
    points: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    camera = (extrinsic @ homogeneous.T).T[:, :3]
    in_front = camera[:, 2] > 1e-6
    camera_front = camera[in_front]
    if len(camera_front) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    pixels_h = (intrinsic @ camera_front.T).T
    pixels = pixels_h[:, :2] / np.maximum(pixels_h[:, 2:3], 1e-6)
    height, width = shape
    in_image = (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    indices = np.flatnonzero(in_front)[in_image]
    return indices.astype(np.int64), pixels[in_image], camera_front[in_image, 2]


def mask_lookup(mask: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    if len(pixels) == 0:
        return np.zeros((0,), dtype=bool)
    height, width = mask.shape
    xs = np.rint(pixels[:, 0]).astype(np.int64)
    ys = np.rint(pixels[:, 1]).astype(np.int64)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    result = np.zeros((len(pixels),), dtype=bool)
    result[inside] = mask[ys[inside], xs[inside]]
    return result


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def decide(gain: float, hazard: float, uncertainty: float, token_count: int) -> tuple[str, str]:
    if token_count < 3:
        return "defer", "too_few_local_tokens"
    if hazard >= 0.38 and hazard >= gain * 1.18:
        return "reject", "hazard_dominates_gain"
    if uncertainty >= 0.46:
        return "defer", "uncertainty_high"
    if gain >= 0.20 and gain >= hazard * 1.18:
        return "accept", "gain_dominates_hazard"
    return "defer", "margin_not_reliable"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=8)
    parser.add_argument("--window-radius", type=int, default=1)
    parser.add_argument("--max-points-per-frame", type=int, default=12000)
    parser.add_argument("--top-tokens", type=int, default=12)
    parser.add_argument("--semantic-component-min-area-ratio", type=float, default=0.0003)
    parser.add_argument("--semantic-component-max-area-ratio", type=float, default=0.20)
    parser.add_argument("--semantic-component-max-regions", type=int, default=64)
    parser.add_argument("--proposal-min-area-ratio", type=float, default=0.0005)
    parser.add_argument("--proposal-max-area-ratio", type=float, default=0.35)
    parser.add_argument("--semantic-model", default=DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--disable-semantic-cache", action="store_true")
    parser.add_argument("--semantic-local-files-only", action="store_true")
    parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--semantic-min-confidence", type=float, default=0.35)
    return parser.parse_args()


def load_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata(dataroot: Path) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, FrameSensor]],
    dict[str, np.ndarray],
]:
    trainval = dataroot / "v1.0-trainval"
    samples = {str(row["token"]): row for row in load_json(trainval / "sample.json")}
    sensors = {str(row["token"]): row for row in load_json(trainval / "sensor.json")}
    sample_data = load_json(trainval / "sample_data.json")
    calibrated = {str(row["token"]): row for row in load_json(trainval / "calibrated_sensor.json")}
    by_sample: dict[str, dict[str, FrameSensor]] = {}
    intrinsics: dict[str, np.ndarray] = {}
    for row in sample_data:
        if not row.get("is_key_frame", False):
            continue
        calib = calibrated.get(str(row.get("calibrated_sensor_token") or ""), {})
        sensor = sensors.get(str(calib.get("sensor_token") or ""), {})
        channel = str(sensor.get("channel") or "")
        sample_token = str(row.get("sample_token") or "")
        if not channel or not sample_token:
            continue
        if channel == "CAM_FRONT" and calib.get("camera_intrinsic"):
            intrinsics[str(row["token"])] = np.asarray(calib["camera_intrinsic"], dtype=np.float64)
        if channel in {"CAM_FRONT", "LIDAR_TOP"}:
            by_sample.setdefault(sample_token, {})
            if channel == "CAM_FRONT":
                by_sample[sample_token][channel] = FrameSensor(
                    sample_token=sample_token,
                    relative_index=0,
                    image_path=dataroot / str(row["filename"]),
                    lidar_path=Path(),
                    cam_token=str(row["token"]),
                    timestamp=int(row.get("timestamp") or 0),
                )
            else:
                existing = by_sample[sample_token].get(channel)
                image_path = existing.image_path if existing else Path()
                cam_token = existing.cam_token if existing else ""
                by_sample[sample_token][channel] = FrameSensor(
                    sample_token=sample_token,
                    relative_index=0,
                    image_path=image_path,
                    lidar_path=dataroot / str(row["filename"]),
                    cam_token=cam_token,
                    timestamp=int(row.get("timestamp") or 0),
                )

    merged: dict[str, dict[str, FrameSensor]] = {}
    for sample_token, channels in by_sample.items():
        cam = channels.get("CAM_FRONT")
        lidar = channels.get("LIDAR_TOP")
        if cam is None or lidar is None:
            continue
        merged[sample_token] = {
            "CAM_FRONT": FrameSensor(
                sample_token=sample_token,
                relative_index=0,
                image_path=cam.image_path,
                lidar_path=lidar.lidar_path,
                cam_token=cam.cam_token,
                timestamp=cam.timestamp,
            )
        }
    return samples, merged, intrinsics


def trace_window(
    center_token: str,
    samples: dict[str, dict[str, Any]],
    sensors_by_sample: dict[str, dict[str, FrameSensor]],
    radius: int,
) -> list[FrameSensor] | None:
    tokens = [center_token]
    cur = center_token
    prev_tokens: list[str] = []
    for _ in range(radius):
        prev_token = str(samples[cur].get("prev") or "")
        if not prev_token or prev_token not in samples:
            return None
        prev_tokens.append(prev_token)
        cur = prev_token
    cur = center_token
    next_tokens: list[str] = []
    for _ in range(radius):
        next_token = str(samples[cur].get("next") or "")
        if not next_token or next_token not in samples:
            return None
        next_tokens.append(next_token)
        cur = next_token
    tokens = list(reversed(prev_tokens)) + tokens + next_tokens
    frames: list[FrameSensor] = []
    for relative_index, token in enumerate(tokens, start=-radius):
        sensor = sensors_by_sample.get(token, {}).get("CAM_FRONT")
        if sensor is None or not sensor.image_path.exists() or not sensor.lidar_path.exists():
            return None
        frames.append(
            FrameSensor(
                sample_token=token,
                relative_index=relative_index,
                image_path=sensor.image_path,
                lidar_path=sensor.lidar_path,
                cam_token=sensor.cam_token,
                timestamp=sensor.timestamp,
            )
        )
    return frames


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def semantic_cache_path(image_path: Path, model_id: str, cache_dir: Path) -> Path:
    payload = {
        "image_path": str(image_path.resolve()),
        "model_id": model_id,
        "mtime_ns": image_path.stat().st_mtime_ns if image_path.exists() else 0,
    }
    key = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return cache_dir / sanitize_name(model_id) / f"{key}.npz"


def build_segmenter(args: argparse.Namespace) -> SemanticSegmenter:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    if args.semantic_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.semantic_device
    model_source = str(args.semantic_model_dir) if semantic_model_dir_ready(args.semantic_model_dir) else args.semantic_model
    processor = AutoImageProcessor.from_pretrained(
        model_source,
        local_files_only=args.semantic_local_files_only,
        use_fast=False,
    )
    model = AutoModelForSemanticSegmentation.from_pretrained(
        model_source,
        local_files_only=args.semantic_local_files_only,
    )
    model.to(device)
    model.eval()
    id_to_name = {int(key): str(value) for key, value in model.config.id2label.items()}
    return SemanticSegmenter(model_source, processor, model, device, id_to_name)


def semantic_model_dir_ready(path: Path) -> bool:
    if not path.exists():
        return False
    has_configs = all((path / name).exists() for name in ("preprocessor_config.json", "config.json"))
    has_weights = (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()
    return has_configs and has_weights


def write_blocked_report(args: argparse.Namespace, *, status: str, failure: str) -> None:
    report = {
        "schema_version": "calibguard.stage9_paired_semantic_temporal_fusion_report.v2",
        "ready": False,
        "active_mainline": "risk-aware paired semantic-temporal evidence fusion",
        "evidence_version": "stage9_paired_semantic_temporal.v2",
        "stage9_variant": "paired_semantic_temporal_fusion_v2",
        "claim_boundary": (
            "pre-writeback frozen semantic segmentation, LiDAR projection, current-vs-candidate paired geometry, "
            "and same-scene temporal stability only; effect targets are not used here"
        ),
        "status": status,
        "rows_requested": 0,
        "rows_written": 0,
        "skipped_no_temporal_window": 0,
        "window_radius": args.window_radius,
        "window_size_frames": 2 * args.window_radius + 1,
        "semantic_model": args.semantic_model,
        "semantic_model_dir": str(args.semantic_model_dir),
        "semantic_model_dir_ready": semantic_model_dir_ready(args.semantic_model_dir),
        "semantic_cache_dir": str(args.semantic_cache_dir),
        "semantic_local_files_only": bool(args.semantic_local_files_only),
        "max_points_per_frame": args.max_points_per_frame,
        "failures": [failure],
        "failure_count": 1,
        "state_marker": "place_frozen_model_files_in_local_model_dir_or_restore_hf_cache_then_rerun_smoke",
    }
    write_json(args.report, report)


def segment_image(
    image_path: Path,
    segmenter: SemanticSegmenter,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    cache_path = semantic_cache_path(image_path, segmenter.model_id, args.semantic_cache_dir)
    if not args.disable_semantic_cache and cache_path.exists():
        payload = np.load(cache_path)
        return payload["classes"].astype(np.int16), payload["confidence"].astype(np.float32)

    import torch
    import torch.nn.functional as F

    with Image.open(image_path) as image:
        image_rgb = image.convert("RGB")
        width, height = image_rgb.size
        inputs = segmenter.processor(images=image_rgb, return_tensors="pt")
    inputs = {key: value.to(segmenter.device) for key, value in inputs.items()}
    with torch.no_grad():
        logits = segmenter.model(**inputs).logits
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        probs = torch.softmax(logits, dim=1)
        confidence, classes = torch.max(probs, dim=1)
    class_map = classes[0].detach().cpu().numpy().astype(np.int16)
    confidence_map = confidence[0].detach().cpu().numpy().astype(np.float32)
    if not args.disable_semantic_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, classes=class_map, confidence=confidence_map)
    return class_map, confidence_map


def class_group(class_name: str) -> str:
    name = class_name.lower().strip()
    if name in TARGET_CLASSES:
        return "target_object"
    if name in TARGET_GEOMETRY_CLASSES:
        return "target_adjacent_geometry"
    if name in LOW_VALUE_CLASSES:
        return "background_low_value"
    return "uncertain"


def lookup_pixels(
    array: np.ndarray,
    pixels: np.ndarray,
    default: int | float = 0,
) -> np.ndarray:
    if len(pixels) == 0:
        return np.zeros((0,), dtype=array.dtype)
    height, width = array.shape
    xs = np.rint(pixels[:, 0]).astype(np.int64)
    ys = np.rint(pixels[:, 1]).astype(np.int64)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    result = np.full((len(pixels),), default, dtype=array.dtype)
    result[inside] = array[ys[inside], xs[inside]]
    return result


def semantic_groups_for_pixels(
    class_map: np.ndarray,
    id_to_name: dict[int, str],
    pixels: np.ndarray,
) -> list[str]:
    labels = lookup_pixels(class_map, pixels, default=-1).astype(np.int64)
    return [class_group(id_to_name.get(int(label), "unknown")) for label in labels]


def distance_maps(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    inside = np.asarray(mask, dtype=np.uint8)
    outside = (1 - inside).astype(np.uint8)
    inside_distance = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    outside_distance = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    return inside_distance.astype(np.float64), outside_distance.astype(np.float64)


def safe_mean(values: np.ndarray | list[float], default: float = 0.0) -> float:
    if len(values) == 0:
        return default
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def clipped01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def depth_plausibility(
    depths: np.ndarray,
    bbox: list[float],
    area_ratio: float,
    image_shape_value: tuple[int, int],
) -> dict[str, float]:
    if len(depths) == 0:
        return {
            "depth_median_m": 0.0,
            "depth_iqr_m": 0.0,
            "depth_iqr_ratio": 1.0,
            "depth_quality": 0.20,
            "depth_ambiguity": 0.80,
            "scale_depth_mismatch": 0.0,
        }
    values = np.asarray(depths, dtype=np.float64)
    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    iqr = float(q75 - q25)
    iqr_ratio = iqr / max(5.0, median)
    height, _ = image_shape_value
    bbox_h = float(bbox[3]) if len(bbox) >= 4 else 0.0
    height_ratio = bbox_h / max(1.0, float(height))
    large_near_object = area_ratio >= 0.018 or height_ratio >= 0.18
    tiny_far_object = area_ratio <= 0.0012 or height_ratio <= 0.035
    mismatch = 0.0
    if large_near_object and median > 58.0:
        mismatch = max(mismatch, min(1.0, (median - 58.0) / 42.0))
    if tiny_far_object and 0.0 < median < 7.0:
        mismatch = max(mismatch, min(1.0, (7.0 - median) / 7.0))
    dispersion = clipped01(iqr_ratio / 0.75)
    ambiguity = clipped01(0.72 * dispersion + 0.55 * mismatch)
    quality = clipped01(1.0 - ambiguity)
    return {
        "depth_median_m": round(median, 6),
        "depth_iqr_m": round(iqr, 6),
        "depth_iqr_ratio": round(float(iqr_ratio), 6),
        "depth_quality": round(quality, 6),
        "depth_ambiguity": round(ambiguity, 6),
        "scale_depth_mismatch": round(float(mismatch), 6),
    }


def point_cluster_scores(points: np.ndarray, selected_indices: list[int]) -> dict[int, float]:
    unique_indices = sorted(set(int(index) for index in selected_indices))
    if len(unique_indices) < 2:
        return {index: 0.0 for index in unique_indices}
    xyz = points[unique_indices]
    deltas = xyz[:, None, :] - xyz[None, :, :]
    distances = np.linalg.norm(deltas, axis=2)
    neighbor_counts = ((distances > 1e-9) & (distances <= POINT_CLUSTER_RADIUS_M)).sum(axis=1)
    return {
        index: clipped01(float(count) / POINT_CLUSTER_GOOD_NEIGHBORS)
        for index, count in zip(unique_indices, neighbor_counts, strict=True)
    }


def masked_mean(values: np.ndarray, mask: np.ndarray, default: float = 0.0) -> float:
    if len(values) == 0 or int(mask.sum()) == 0:
        return default
    return float(np.mean(values[mask]))


def masked_count(mask: np.ndarray) -> int:
    return int(np.asarray(mask, dtype=bool).sum())


def direction_consistency(vectors: np.ndarray, mask: np.ndarray) -> float:
    if len(vectors) == 0 or masked_count(mask) < 2:
        return 0.0
    selected = vectors[np.asarray(mask, dtype=bool)]
    norms = np.linalg.norm(selected, axis=1)
    valid = norms > 1e-6
    if int(valid.sum()) < 2:
        return 0.0
    units = selected[valid] / norms[valid, None]
    return clipped01(float(np.linalg.norm(np.mean(units, axis=0))))


def support_ratio(count: int, target: float) -> float:
    return clipped01(float(count) / max(1.0, float(target)))


def proposal_semantics(
    mask: np.ndarray,
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    semantic_min_confidence: float = 0.35,
) -> dict[str, Any]:
    inside = np.asarray(mask, dtype=bool)
    total = int(inside.sum())
    if total == 0:
        return {
            "dominant_class": "none",
            "dominant_group": "uncertain",
            "semantic_confidence": 0.0,
            "high_confidence_mean": 0.0,
            "low_confidence_ratio": 1.0,
            "confidence_threshold": round(float(semantic_min_confidence), 6),
            "class_distribution": {},
            "group_ratios": {
                "target_object": 0.0,
                "target_adjacent_geometry": 0.0,
                "background_low_value": 0.0,
                "uncertain": 1.0,
            },
        }
    labels = class_map[inside]
    conf = confidence_map[inside]
    high_confidence = conf >= float(semantic_min_confidence)
    low_confidence_count = int((~high_confidence).sum())
    confident_labels = labels[high_confidence]
    counts = Counter(int(value) for value in confident_labels)
    if counts:
        dominant_id, dominant_count = counts.most_common(1)[0]
        dominant_class = id_to_name.get(dominant_id, f"class_{dominant_id}")
        dominant_group = class_group(dominant_class)
        dominant_class_ratio = dominant_count / total
    else:
        dominant_class = "low_confidence_uncertain"
        dominant_group = "uncertain"
        dominant_class_ratio = 0.0
    class_distribution = {
        id_to_name.get(class_id, f"class_{class_id}"): round(count / total, 6)
        for class_id, count in counts.most_common(5)
    }
    if low_confidence_count:
        class_distribution["low_confidence_uncertain"] = round(low_confidence_count / total, 6)
    group_counts: Counter[str] = Counter()
    for class_id, count in counts.items():
        group_counts[class_group(id_to_name.get(class_id, f"class_{class_id}"))] += count
    group_counts["uncertain"] += low_confidence_count
    group_ratios = {
        group: round(group_counts.get(group, 0) / total, 6)
        for group in ("target_object", "target_adjacent_geometry", "background_low_value", "uncertain")
    }
    high_confidence_mean = float(np.mean(conf[high_confidence])) if int(high_confidence.sum()) else 0.0
    return {
        "dominant_class": dominant_class,
        "dominant_group": dominant_group,
        "semantic_confidence": round(float(np.mean(conf)), 6),
        "high_confidence_mean": round(high_confidence_mean, 6),
        "low_confidence_ratio": round(low_confidence_count / total, 6),
        "confidence_threshold": round(float(semantic_min_confidence), 6),
        "dominant_class_ratio": round(dominant_class_ratio, 6),
        "class_distribution": class_distribution,
        "group_ratios": group_ratios,
    }


def semantic_component_proposals(
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    import cv2

    height, width = class_map.shape
    image_area = max(1, height * width)
    proposals: list[dict[str, Any]] = []
    min_area = max(1, int(args.semantic_component_min_area_ratio * image_area))
    max_area = max(1, int(args.semantic_component_max_area_ratio * image_area))
    confident_pixels = confidence_map >= float(args.semantic_min_confidence)

    for class_id in sorted(int(value) for value in np.unique(class_map)):
        class_name = id_to_name.get(class_id, f"class_{class_id}")
        group = class_group(class_name)
        if group not in {"target_object", "target_adjacent_geometry", "uncertain"}:
            continue
        binary = ((class_map == class_id) & confident_pixels).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for component_id in range(1, count):
            x, y, w, h, area = [int(value) for value in stats[component_id]]
            if area < min_area or area > max_area:
                continue
            mask = labels == component_id
            area_ratio = area / image_area
            component_confidence = float(np.mean(confidence_map[mask])) if area else 0.0
            compactness = min(1.0, area / max(1.0, w * h))
            area_focus = min(1.0, area_ratio / 0.018) * min(1.0, 0.12 / max(area_ratio, 1e-9))
            group_weight = {
                "target_object": 1.0,
                "target_adjacent_geometry": 0.78,
                "uncertain": 0.42,
            }.get(group, 0.3)
            objectness = max(
                0.0,
                min(
                    1.0,
                    group_weight * (0.62 * component_confidence + 0.23 * compactness + 0.15 * area_focus),
                ),
            )
            proposals.append(
                {
                    "segmentation": mask,
                    "area": area,
                    "area_ratio": float(area_ratio),
                    "bbox": [round(float(x), 3), round(float(y), 3), round(float(w), 3), round(float(h), 3)],
                    "predicted_iou": component_confidence,
                    "stability_score": component_confidence,
                    "compactness": compactness,
                    "objectness": objectness,
                    "semantic_component_class": class_name,
                    "semantic_component_group": group,
                }
            )

    proposals.sort(key=lambda item: float(item["objectness"]), reverse=True)
    return proposals[: max(1, int(args.semantic_component_max_regions))]

def frame_region_evidence(
    frame: FrameSensor,
    current: np.ndarray,
    candidate: np.ndarray,
    intrinsic: np.ndarray,
    args: argparse.Namespace,
    segmenter: SemanticSegmenter,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
    shape = image_shape(frame.image_path)
    points = load_points(frame.lidar_path, args.max_points_per_frame)
    class_map, confidence_map = segment_image(frame.image_path, segmenter, args)
    proposals = semantic_component_proposals(class_map, confidence_map, segmenter.id_to_name, args)
    raw_proposal_count = len(proposals)
    current_idx, current_pixels, current_depths = project(points, current, intrinsic, shape)
    candidate_idx, candidate_pixels, _ = project(points, candidate, intrinsic, shape)
    current_pos = {int(index): pos for pos, index in enumerate(current_idx)}
    candidate_pos = {int(index): pos for pos, index in enumerate(candidate_idx)}
    shared = sorted(set(current_pos) & set(candidate_pos))
    shared_current_pixels = np.asarray([current_pixels[current_pos[index]] for index in shared], dtype=np.float64)
    shared_candidate_pixels = np.asarray([candidate_pixels[candidate_pos[index]] for index in shared], dtype=np.float64)
    shared_current_depths = np.asarray([current_depths[current_pos[index]] for index in shared], dtype=np.float64)
    shared_shifts = (
        np.linalg.norm(shared_current_pixels - shared_candidate_pixels, axis=1)
        if len(shared)
        else np.zeros((0,), dtype=np.float64)
    )

    region_rows: list[dict[str, Any]] = []
    for index, proposal in enumerate(proposals):
        mask = np.asarray(proposal["segmentation"], dtype=bool)
        semantic = proposal_semantics(
            mask,
            class_map,
            confidence_map,
            segmenter.id_to_name,
            args.semantic_min_confidence,
        )
        ratios = semantic["group_ratios"]
        target_ratio = float(ratios["target_object"])
        geometry_ratio = float(ratios["target_adjacent_geometry"])
        low_value_ratio = float(ratios["background_low_value"])
        uncertain_ratio = float(ratios["uncertain"])
        low_confidence_ratio = float(semantic.get("low_confidence_ratio", 0.0))
        semantic_confidence = float(semantic.get("high_confidence_mean") or semantic["semantic_confidence"])
        confidence_quality = max(0.0, 1.0 - low_confidence_ratio)
        target_relevance = (
            target_ratio
            + GEOMETRY_TARGET_RELEVANCE_WEIGHT * geometry_ratio
            + UNCERTAIN_TARGET_RELEVANCE_WEIGHT * uncertain_ratio * confidence_quality
        )
        low_value_gate = low_value_ratio * max(0.0, 1.0 - target_ratio)

        current_inside = mask_lookup(mask, current_pixels)
        candidate_inside = mask_lookup(mask, candidate_pixels)
        shared_current_inside = mask_lookup(mask, shared_current_pixels)
        shared_candidate_inside = mask_lookup(mask, shared_candidate_pixels)
        stay_inside = shared_current_inside & shared_candidate_inside
        exit_inside = shared_current_inside & ~shared_candidate_inside
        enter_inside = ~shared_current_inside & shared_candidate_inside
        touched_points = shared_current_inside | shared_candidate_inside
        current_count = int(current_inside.sum())
        candidate_count = int(candidate_inside.sum())
        shared_support_count = int(shared_current_inside.sum())
        touched = current_count + candidate_count + shared_support_count
        if touched == 0:
            continue

        stay_count = int(stay_inside.sum())
        exit_count = int(exit_inside.sum())
        enter_count = int(enter_inside.sum())
        support = min(1.0, math.log1p(touched + stay_count) / 7.2)
        min_support_points = 1
        support_gate = 1.0
        objectness = float(proposal["objectness"])
        quality = max(
            0.0,
            min(
                1.0,
                0.43 * objectness
                + 0.34 * support
                + 0.17 * semantic_confidence
                + 0.06 * confidence_quality,
            ),
        )
        count_denominator = max(1, current_count)
        transition_count = stay_count + exit_count + enter_count
        crossing_denominator = max(1, shared_support_count)
        transition_denominator = max(1, transition_count)
        count_delta_ratio = (candidate_count - current_count) / count_denominator
        enter_magnitude = enter_count / crossing_denominator
        exit_magnitude = exit_count / crossing_denominator
        enter_ratio = enter_count / transition_denominator
        exit_ratio = exit_count / transition_denominator
        stay_ratio = stay_count / crossing_denominator
        shift_values = [float(value) for value in shared_shifts[shared_current_inside | shared_candidate_inside]]
        crossing_values = [float(value) for value in shared_shifts[exit_inside | enter_inside]]
        shift_median = quantile(shift_values, 50)
        shift_p90 = quantile(shift_values, 90)
        crossing_shift_p90 = quantile(crossing_values, 90)
        depth_values = np.asarray(shared_current_depths[touched_points], dtype=np.float64)
        depth_stats = depth_plausibility(
            depth_values,
            [float(value) for value in proposal["bbox"]],
            float(proposal["area_ratio"]),
            shape,
        )
        depth_median = float(depth_stats["depth_median_m"])
        depth_quality = float(depth_stats["depth_quality"])
        near_weight = 1.0 / (1.0 + depth_median / 35.0) if len(depth_values) else 0.5
        shift_risk = 0.60 * min(3.0, shift_p90 / 55.0) + 0.40 * min(3.0, crossing_shift_p90 / 45.0)

        inside_distance, outside_distance = distance_maps(mask)
        current_outside_distance = lookup_pixels(outside_distance, shared_current_pixels, default=BOUNDARY_NEAR_PX)
        candidate_outside_distance = lookup_pixels(outside_distance, shared_candidate_pixels, default=BOUNDARY_NEAR_PX)
        candidate_inside_distance = lookup_pixels(inside_distance, shared_candidate_pixels, default=0.0)
        current_inside_distance = lookup_pixels(inside_distance, shared_current_pixels, default=0.0)
        boundary_quality = np.asarray(
            [clipped01(1.0 - float(value) / BOUNDARY_NEAR_PX) for value in current_outside_distance],
            dtype=np.float64,
        )
        candidate_interior_quality = np.asarray(
            [clipped01(float(value) / INTERIOR_STABLE_PX) for value in candidate_inside_distance],
            dtype=np.float64,
        )
        stable_current_quality = np.asarray(
            [clipped01(float(value) / INTERIOR_STABLE_PX) for value in current_inside_distance],
            dtype=np.float64,
        )
        shift_quality = np.asarray([clipped01(1.0 - float(value) / 48.0) for value in shared_shifts], dtype=np.float64)
        shift_break_risk = np.asarray([clipped01((float(value) - 24.0) / 56.0) for value in shared_shifts], dtype=np.float64)
        flow_vectors = (
            shared_candidate_pixels - shared_current_pixels
            if len(shared)
            else np.zeros((0, 2), dtype=np.float64)
        )
        current_boundary_band = (
            (shared_current_inside & (current_inside_distance <= BOUNDARY_NEAR_PX))
            | (~shared_current_inside & (current_outside_distance <= BOUNDARY_NEAR_PX))
        )
        candidate_boundary_band = (
            (shared_candidate_inside & (candidate_inside_distance <= BOUNDARY_NEAR_PX))
            | (~shared_candidate_inside & (candidate_outside_distance <= BOUNDARY_NEAR_PX))
        )
        boundary_flow_points = touched_points & (current_boundary_band | candidate_boundary_band)

        touch_indices = [int(shared[pos]) for pos in np.flatnonzero(touched_points)]
        cluster_by_index = point_cluster_scores(points, touch_indices)
        cluster_values = np.asarray(
            [cluster_by_index.get(int(index), 0.0) for index in shared],
            dtype=np.float64,
        )
        cluster_support = masked_mean(cluster_values, touched_points, default=0.0)

        if len(depth_values) and depth_median > 0.0:
            point_depth_quality = np.asarray(
                [
                    clipped01(1.0 - abs(float(depth) - depth_median) / max(8.0, depth_median * 0.35))
                    for depth in shared_current_depths
                ],
                dtype=np.float64,
            )
        else:
            point_depth_quality = np.full((len(shared_current_depths),), depth_quality, dtype=np.float64)

        candidate_groups = semantic_groups_for_pixels(class_map, segmenter.id_to_name, shared_candidate_pixels)
        candidate_low_value = np.asarray([group == "background_low_value" for group in candidate_groups], dtype=bool)
        candidate_uncertain = np.asarray([group == "uncertain" for group in candidate_groups], dtype=bool)
        component_class = str(proposal.get("semantic_component_class") or semantic["dominant_class"]).lower().strip()
        is_rigid_target = component_class in RIGID_TARGET_CLASSES
        is_small_dynamic_target = component_class in SMALL_DYNAMIC_TARGET_CLASSES
        rigid_weight = 1.0 if is_rigid_target else 0.22 if is_small_dynamic_target else 0.0
        semantic_point_quality = clipped01(0.55 + 0.45 * semantic_confidence) * confidence_quality

        enter_reliability = (
            boundary_quality
            * candidate_interior_quality
            * shift_quality
            * cluster_values
            * point_depth_quality
            * semantic_point_quality
        )
        exit_reliability = (
            stable_current_quality
            * cluster_values
            * point_depth_quality
            * semantic_point_quality
        )
        enter_support = min(1.0, enter_count / 4.0)
        exit_support = min(1.0, exit_count / 4.0)
        mean_enter_reliability = masked_mean(enter_reliability, enter_inside, default=0.0)
        mean_exit_reliability = masked_mean(exit_reliability, exit_inside, default=0.0)
        exit_low_value_ratio = (
            float((candidate_low_value[exit_inside] | candidate_uncertain[exit_inside]).sum()) / max(1, exit_count)
            if len(candidate_low_value)
            else 0.0
        )
        stable_shift_break = masked_mean(
            stable_current_quality * cluster_values * shift_break_risk,
            shared_current_inside,
            default=0.0,
        )
        evidence_coverage = min(1.0, (stay_count + enter_count + exit_count) / 6.0)

        body_point_quality = candidate_interior_quality * point_depth_quality * (0.55 + 0.45 * cluster_values)
        candidate_body_quality = masked_mean(body_point_quality, shared_candidate_inside, default=0.0)
        current_body_quality = masked_mean(
            stable_current_quality * point_depth_quality * (0.55 + 0.45 * cluster_values),
            shared_current_inside,
            default=0.0,
        )
        body_quality_delta = max(0.0, candidate_body_quality - current_body_quality)
        candidate_support_delta = support_ratio(max(0, candidate_count - current_count), max(3, current_count))
        body_support = support_ratio(stay_count + enter_count, 6.0)
        stay_body_support = support_ratio(stay_count, 4.0)
        cluster_depth_support = cluster_support * (0.65 + 0.35 * depth_quality) * evidence_coverage

        rigid_gain = quality * rigid_weight * target_ratio * mean_enter_reliability * enter_support
        in_object_cluster_gain = (
            quality
            * rigid_weight
            * target_ratio
            * body_support
            * (
                0.34 * body_quality_delta
                + 0.28 * cluster_depth_support
                + 0.20 * candidate_support_delta
                + 0.18 * stay_body_support * candidate_body_quality
            )
        )

        outside_improvement = np.maximum(0.0, current_outside_distance - candidate_outside_distance)
        inside_improvement = np.maximum(0.0, candidate_inside_distance - current_inside_distance)
        inward_improvement = np.maximum(outside_improvement, 0.55 * inside_improvement)
        flow_magnitude_quality = np.asarray(
            [clipped01(1.0 - max(0.0, float(value) - 60.0) / 90.0) for value in shared_shifts],
            dtype=np.float64,
        )
        flow_point_quality = (
            np.asarray([clipped01(float(value) / BOUNDARY_NEAR_PX) for value in inward_improvement], dtype=np.float64)
            * flow_magnitude_quality
            * point_depth_quality
            * (0.50 + 0.50 * cluster_values)
        )
        flow_inward_mean = masked_mean(flow_point_quality, boundary_flow_points, default=0.0)
        flow_consistency = direction_consistency(flow_vectors, boundary_flow_points)
        boundary_flow_support = support_ratio(masked_count(boundary_flow_points), 5.0)
        boundary_flow_gain = (
            quality
            * rigid_weight
            * target_ratio
            * flow_inward_mean
            * (0.55 + 0.45 * flow_consistency)
            * boundary_flow_support
        )

        rigid_hazard = (
            quality
            * max(rigid_weight, target_ratio)
            * (
                0.88 * mean_exit_reliability * exit_support * (1.0 + 0.45 * exit_low_value_ratio)
                + 0.28 * stable_shift_break
            )
            * (0.75 + 0.25 * near_weight)
        )
        geometry_hazard = quality * (
            GEOMETRY_HAZARD_SHIFT_WEIGHT * geometry_ratio * shift_risk + 0.08 * low_value_gate * shift_risk
        ) * (0.75 + 0.25 * near_weight)
        nonrigid_gain_ambiguity = (
            min(1.0, enter_count / 3.0) * target_ratio
            if is_small_dynamic_target or (target_ratio > 0.0 and not is_rigid_target)
            else 0.0
        )
        gain_strict = rigid_gain
        gain_soft = in_object_cluster_gain + boundary_flow_gain
        gain = gain_strict + SEMANTIC_SOFT_SUPPORT_WEIGHT * gain_soft
        hazard = rigid_hazard + geometry_hazard
        conflict = 1.0 if gain > 0.030 and hazard > 0.060 else 0.0
        uncertainty = (
            float(depth_stats["depth_ambiguity"]) * 0.30
            + (1.0 - cluster_support) * 0.20
            + (1.0 - evidence_coverage) * 0.18
            + max(0.0, args.semantic_min_confidence - semantic_confidence) * 0.30
            + low_confidence_ratio * 0.18
            + (1.0 - target_relevance) * 0.12
            + nonrigid_gain_ambiguity * 0.22
            + min(1.0, abs(enter_magnitude - exit_magnitude)) * 0.08
            + conflict * 0.22
        )
        region_rows.append(
            {
                "token": f"frame{frame.relative_index:+d}_region_{index:03d}",
                "frame_offset": int(frame.relative_index),
                "sample_token": frame.sample_token,
                "proposal_index": int(index),
                "proposal_source": "semantic_component",
                "bbox": proposal["bbox"],
                "area_ratio": round(float(proposal["area_ratio"]), 6),
                "objectness": round(objectness, 6),
                "semantic": semantic,
                "target_relevance": round(float(target_relevance), 6),
                "support": round(float(support), 6),
                "support_gate": round(float(support_gate), 6),
                "min_support_points": int(min_support_points),
                "quality": round(float(quality), 6),
                "current_count": current_count,
                "candidate_count": candidate_count,
                "shared_count": shared_support_count,
                "transition_count": transition_count,
                "stay_count": stay_count,
                "exit_count": exit_count,
                "enter_count": enter_count,
                "stay_ratio": round(float(stay_ratio), 6),
                "exit_ratio": round(float(exit_ratio), 6),
                "enter_ratio": round(float(enter_ratio), 6),
                "exit_magnitude": round(float(exit_magnitude), 6),
                "enter_magnitude": round(float(enter_magnitude), 6),
                "shift_median_px": round(float(shift_median), 6),
                "shift_p90_px": round(float(shift_p90), 6),
                "crossing_shift_p90_px": round(float(crossing_shift_p90), 6),
                "depth_median_m": round(float(depth_median), 6),
                "depth_iqr_m": depth_stats["depth_iqr_m"],
                "depth_iqr_ratio": depth_stats["depth_iqr_ratio"],
                "depth_quality": depth_stats["depth_quality"],
                "depth_ambiguity": depth_stats["depth_ambiguity"],
                "scale_depth_mismatch": depth_stats["scale_depth_mismatch"],
                "component_class": component_class,
                "is_rigid_target": bool(is_rigid_target),
                "is_small_dynamic_target": bool(is_small_dynamic_target),
                "cluster_support": round(float(cluster_support), 6),
                "evidence_coverage": round(float(evidence_coverage), 6),
                "mean_enter_reliability": round(float(mean_enter_reliability), 6),
                "mean_exit_reliability": round(float(mean_exit_reliability), 6),
                "exit_low_value_ratio": round(float(exit_low_value_ratio), 6),
                "stable_shift_break": round(float(stable_shift_break), 6),
                "candidate_body_quality": round(float(candidate_body_quality), 6),
                "current_body_quality": round(float(current_body_quality), 6),
                "body_quality_delta": round(float(body_quality_delta), 6),
                "body_support": round(float(body_support), 6),
                "candidate_support_delta": round(float(candidate_support_delta), 6),
                "flow_inward_mean": round(float(flow_inward_mean), 6),
                "boundary_flow_consistency": round(float(flow_consistency), 6),
                "boundary_flow_support": round(float(boundary_flow_support), 6),
                "gain_strict": round(float(gain_strict), 6),
                "gain_soft_cluster": round(float(in_object_cluster_gain), 6),
                "gain_boundary_flow": round(float(boundary_flow_gain), 6),
                "gain_soft": round(float(gain_soft), 6),
                "rigid_gain": round(float(rigid_gain), 6),
                "rigid_hazard": round(float(rigid_hazard), 6),
                "geometry_hazard": round(float(geometry_hazard), 6),
                "nonrigid_gain_ambiguity": round(float(nonrigid_gain_ambiguity), 6),
                "region_gain": round(float(gain), 6),
                "region_hazard": round(float(hazard), 6),
                "region_uncertainty": round(float(uncertainty), 6),
                "region_conflict": round(float(conflict), 6),
            }
        )

    gains = [float(row["region_gain"]) for row in region_rows]
    hazards = [float(row["region_hazard"]) for row in region_rows]
    uncertainties = [float(row["region_uncertainty"]) for row in region_rows]
    rigid_gains = [float(row["rigid_gain"]) for row in region_rows]
    rigid_hazards = [float(row["rigid_hazard"]) for row in region_rows]
    gain_stricts = [float(row["gain_strict"]) for row in region_rows]
    gain_soft_clusters = [float(row["gain_soft_cluster"]) for row in region_rows]
    gain_boundary_flows = [float(row["gain_boundary_flow"]) for row in region_rows]
    gain_softs = [float(row["gain_soft"]) for row in region_rows]
    depth_ambiguities = [float(row["depth_ambiguity"]) for row in region_rows]
    cluster_supports = [float(row["cluster_support"]) for row in region_rows]
    evidence_coverages = [float(row["evidence_coverage"]) for row in region_rows]
    nonrigid_ambiguities = [float(row["nonrigid_gain_ambiguity"]) for row in region_rows]
    target_relevances = [float(row["target_relevance"]) for row in region_rows]
    top_k = max(1, min(len(region_rows), max(5, len(region_rows) // 8))) if region_rows else 1
    sorted_gains = sorted(gains, reverse=True)
    sorted_hazards = sorted(hazards, reverse=True)
    sorted_uncertainties = sorted(uncertainties, reverse=True)
    target_region_count = sum(1 for row in region_rows if float(row["target_relevance"]) >= 0.35)
    support_signal_count = sum(
        1
        for row in region_rows
        if float(row["gain_strict"]) + float(row["gain_soft"]) >= SUPPORT_SIGNAL_FRAME_THRESHOLD
        and float(row["rigid_hazard"]) <= LOW_HAZARD_SUPPORT_THRESHOLD
    )
    region_coverage = min(
        1.0,
        sum(int(row["current_count"]) for row in region_rows if float(row["target_relevance"]) >= 0.20)
        / max(1, len(current_idx)),
    )
    summary = {
        "frame_offset": int(frame.relative_index),
        "sample_token": frame.sample_token,
        "token_count": len(region_rows),
        "proposal_count_raw": int(raw_proposal_count),
        "target_region_count": int(target_region_count),
        "total_points": int(len(points)),
        "current_in_image_points": int(len(current_idx)),
        "candidate_in_image_points": int(len(candidate_idx)),
        "shared_projected_points": int(len(shared)),
        "current_valid_ratio": round(float(len(current_idx) / max(1, len(points))), 6),
        "candidate_valid_ratio": round(float(len(candidate_idx) / max(1, len(points))), 6),
        "valid_ratio_delta": round(float((len(candidate_idx) - len(current_idx)) / max(1, len(points))), 6),
        "target_region_coverage": round(float(region_coverage), 6),
        "target_relevance_mean": round(float(np.mean(target_relevances)) if target_relevances else 0.0, 6),
        "gain_top_mean": round(float(np.mean(sorted_gains[:top_k])) if gains else 0.0, 6),
        "hazard_top_mean": round(float(np.mean(sorted_hazards[:top_k])) if hazards else 0.0, 6),
        "uncertainty_top_mean": round(float(np.mean(sorted_uncertainties[:top_k])) if uncertainties else 0.0, 6),
        "gain_mean": round(float(np.mean(gains)) if gains else 0.0, 6),
        "hazard_mean": round(float(np.mean(hazards)) if hazards else 0.0, 6),
        "uncertainty_mean": round(float(np.mean(uncertainties)) if uncertainties else 0.0, 6),
        "rigid_gain_top_mean": round(float(np.mean(sorted(rigid_gains, reverse=True)[:top_k])) if rigid_gains else 0.0, 6),
        "rigid_hazard_top_mean": round(
            float(np.mean(sorted(rigid_hazards, reverse=True)[:top_k])) if rigid_hazards else 0.0,
            6,
        ),
        "gain_strict_top_mean": round(
            float(np.mean(sorted(gain_stricts, reverse=True)[:top_k])) if gain_stricts else 0.0,
            6,
        ),
        "gain_soft_cluster_top_mean": round(
            float(np.mean(sorted(gain_soft_clusters, reverse=True)[:top_k])) if gain_soft_clusters else 0.0,
            6,
        ),
        "gain_boundary_flow_top_mean": round(
            float(np.mean(sorted(gain_boundary_flows, reverse=True)[:top_k])) if gain_boundary_flows else 0.0,
            6,
        ),
        "gain_soft_top_mean": round(
            float(np.mean(sorted(gain_softs, reverse=True)[:top_k])) if gain_softs else 0.0,
            6,
        ),
        "support_signal_count": int(support_signal_count),
        "support_signal_ratio": round(float(support_signal_count / max(1, target_region_count)), 6),
        "depth_ambiguity_mean": round(float(np.mean(depth_ambiguities)) if depth_ambiguities else 0.0, 6),
        "cluster_support_mean": round(float(np.mean(cluster_supports)) if cluster_supports else 0.0, 6),
        "evidence_coverage_mean": round(float(np.mean(evidence_coverages)) if evidence_coverages else 0.0, 6),
        "nonrigid_gain_ambiguity_mean": round(
            float(np.mean(nonrigid_ambiguities)) if nonrigid_ambiguities else 0.0,
            6,
        ),
        "conflict_ratio": round(
            sum(1 for row in region_rows if float(row["region_conflict"]) > 0.0)
            / max(1, len(region_rows)),
            6,
        ),
    }
    top = sorted(
        region_rows,
        key=lambda row: max(float(row["region_hazard"]), float(row["region_gain"])),
        reverse=True,
    )[: args.top_tokens]
    aggregate = {
        "gain_strict": float(summary["gain_strict_top_mean"]),
        "gain_soft_cluster": float(summary["gain_soft_cluster_top_mean"]),
        "gain_boundary_flow": float(summary["gain_boundary_flow_top_mean"]),
        "gain_soft": float(summary["gain_soft_top_mean"]),
        "support_signal_ratio": float(summary["support_signal_ratio"]),
        "rigid_gain": float(summary["rigid_gain_top_mean"]),
        "rigid_hazard": float(summary["rigid_hazard_top_mean"]),
        "depth_ambiguity": float(summary["depth_ambiguity_mean"]),
        "cluster_support": float(summary["cluster_support_mean"]),
        "evidence_coverage": float(summary["evidence_coverage_mean"]),
        "nonrigid_gain_ambiguity": float(summary["nonrigid_gain_ambiguity_mean"]),
        "gain_core": float(summary["gain_top_mean"]) + max(0.0, float(summary["valid_ratio_delta"])) * 0.25,
        "hazard_core": float(summary["hazard_top_mean"]) + max(0.0, -float(summary["valid_ratio_delta"])) * 0.40,
        "uncertainty_core": (
            0.60 * float(summary["uncertainty_mean"])
            + 0.35 * float(summary["uncertainty_top_mean"])
            + 0.30 * float(summary["conflict_ratio"])
            + max(0.0, 0.15 - float(summary["target_region_coverage"])) * 0.55
        ),
    }
    return summary, top, aggregate


def stability(values: list[float]) -> float:
    if not values:
        return 0.0
    mean_value = float(np.mean(values))
    std_value = float(np.std(values))
    return max(0.0, 1.0 - std_value / (abs(mean_value) + 1e-6))


def semantic_risk_group(token: dict[str, Any]) -> str:
    group = str((token.get("semantic") or {}).get("dominant_group") or "uncertain")
    class_name = str(token.get("component_class") or (token.get("semantic") or {}).get("dominant_class") or "").lower()
    if group == "target_object":
        return "target"
    if group == "target_adjacent_geometry":
        return "structure"
    if group == "background_low_value":
        return "background"
    if class_name in TARGET_CLASSES:
        return "target"
    if class_name in TARGET_GEOMETRY_CLASSES:
        return "structure"
    if class_name in LOW_VALUE_CLASSES:
        return "background"
    return "weak"


def semantic_risk_weight(token: dict[str, Any]) -> float:
    risk_group = semantic_risk_group(token)
    semantic = token.get("semantic") or {}
    confidence = float(semantic.get("high_confidence_mean") or semantic.get("semantic_confidence") or 0.0)
    low_conf = float(semantic.get("low_confidence_ratio") or 0.0)
    confidence_gate = clipped01(0.35 + 0.65 * confidence) * clipped01(1.0 - low_conf)
    base = {
        "target": 1.0,
        "structure": 0.62,
        "background": 0.18,
        "weak": 0.10,
    }.get(risk_group, 0.10)
    return clipped01(base * confidence_gate)


def mean_or_zero(values: list[float]) -> float:
    return round(float(np.mean(values)) if values else 0.0, 6)


def sum_values(values: list[float]) -> float:
    return round(float(sum(values)), 6)


def build_region_frame_units(top_regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for token in top_regions:
        quality = float(token.get("quality") or 0.0)
        current_count = int(token.get("current_count") or 0)
        candidate_count = int(token.get("candidate_count") or 0)
        count_denominator = max(1, current_count, candidate_count)
        enter_magnitude = float(token.get("enter_magnitude") or 0.0)
        exit_magnitude = float(token.get("exit_magnitude") or 0.0)
        stay_ratio = float(token.get("stay_ratio") or 0.0)
        boundary_gain = float(token.get("gain_boundary_flow") or 0.0)
        cluster_gain = float(token.get("gain_soft_cluster") or 0.0)
        stable_shift_break = float(token.get("stable_shift_break") or 0.0)
        body_quality_delta = float(token.get("body_quality_delta") or 0.0)
        exit_low_value_ratio = float(token.get("exit_low_value_ratio") or 0.0)
        shift_p90 = float(token.get("shift_p90_px") or 0.0)
        risk_weight = semantic_risk_weight(token)
        risk_group = semantic_risk_group(token)

        inside_gain = clipped01(enter_magnitude * quality * risk_weight)
        inside_loss = clipped01(exit_magnitude * quality * risk_weight)
        coverage_delta = (candidate_count - current_count) / count_denominator
        coverage_gain = clipped01(max(0.0, coverage_delta) * quality * risk_weight)
        coverage_loss = clipped01(max(0.0, -coverage_delta) * quality * risk_weight)
        center_alignment_gain = clipped01((body_quality_delta + cluster_gain) * risk_weight)
        boundary_loss = clipped01((stable_shift_break + max(0.0, shift_p90 - 18.0) / 70.0) * quality * risk_weight)
        semantic_switch_loss = clipped01(exit_magnitude * exit_low_value_ratio * quality * risk_weight)
        recovery_gain = clipped01(0.34 * inside_gain + 0.24 * coverage_gain + 0.24 * center_alignment_gain + 0.18 * boundary_gain)
        damage_hazard = clipped01(0.42 * inside_loss + 0.26 * coverage_loss + 0.22 * semantic_switch_loss + 0.10 * boundary_loss)
        paired_quality_delta = recovery_gain - damage_hazard

        unit = {
            "unit_id": token.get("token"),
            "frame_offset": int(token.get("frame_offset") or 0),
            "sample_token": token.get("sample_token"),
            "semantic_class": (token.get("semantic") or {}).get("dominant_class"),
            "semantic_group": (token.get("semantic") or {}).get("dominant_group"),
            "risk_group": risk_group,
            "risk_weight": round(float(risk_weight), 6),
            "semantic_confidence": round(float((token.get("semantic") or {}).get("semantic_confidence") or 0.0), 6),
            "low_confidence_ratio": round(float((token.get("semantic") or {}).get("low_confidence_ratio") or 0.0), 6),
            "current_count": current_count,
            "candidate_count": candidate_count,
            "stay_ratio": round(float(stay_ratio), 6),
            "inside_gain": round(float(inside_gain), 6),
            "inside_loss": round(float(inside_loss), 6),
            "boundary_gain": round(float(boundary_gain), 6),
            "boundary_loss": round(float(boundary_loss), 6),
            "coverage_gain": round(float(coverage_gain), 6),
            "coverage_loss": round(float(coverage_loss), 6),
            "center_alignment_gain": round(float(center_alignment_gain), 6),
            "semantic_switch_loss": round(float(semantic_switch_loss), 6),
            "recovery_gain": round(float(recovery_gain), 6),
            "damage_hazard": round(float(damage_hazard), 6),
            "paired_quality_delta": round(float(paired_quality_delta), 6),
            "region_gain_raw": round(float(token.get("region_gain") or 0.0), 6),
            "region_hazard_raw": round(float(token.get("region_hazard") or 0.0), 6),
            "region_uncertainty_raw": round(float(token.get("region_uncertainty") or 0.0), 6),
        }
        units.append(unit)
    return units


def support_tier(point_count: int, semantic_confidence: float) -> str:
    weighted_support = point_count * semantic_confidence
    if point_count <= 4 or weighted_support < 4.0:
        return "weak"
    if point_count >= 8 and semantic_confidence >= 0.50 and weighted_support >= 4.0:
        return "strong"
    return "medium"


def support_transition_evidence(units: list[dict[str, Any]]) -> dict[str, Any]:
    transitions: list[dict[str, Any]] = []
    transition_gain = 0.0
    for unit in units:
        if unit.get("risk_group") != "target":
            continue
        semantic_confidence = float(unit.get("semantic_confidence") or 0.0)
        current_count = int(unit.get("current_count") or 0)
        candidate_count = int(unit.get("candidate_count") or 0)
        paired_quality_delta = float(unit.get("paired_quality_delta") or 0.0)
        recovery_gain = float(unit.get("recovery_gain") or 0.0)
        current_tier = support_tier(current_count, semantic_confidence)
        candidate_tier = support_tier(candidate_count, semantic_confidence)
        is_rescue_transition = (
            current_tier == "weak"
            and candidate_tier == "strong"
            and paired_quality_delta > 0.035
            and recovery_gain > 0.0
        )
        if not is_rescue_transition:
            continue
        contribution = recovery_gain * max(0.20, semantic_confidence)
        transition_gain += contribution
        if len(transitions) < 12:
            transitions.append(
                {
                    "unit_id": unit.get("unit_id"),
                    "frame_offset": unit.get("frame_offset"),
                    "semantic_class": unit.get("semantic_class"),
                    "current_support_tier": current_tier,
                    "candidate_support_tier": candidate_tier,
                    "current_count": current_count,
                    "candidate_count": candidate_count,
                    "semantic_confidence": round(float(semantic_confidence), 6),
                    "paired_quality_delta": round(float(paired_quality_delta), 6),
                    "support_transition_gain": round(float(contribution), 6),
                }
            )
    return {
        "support_transition_gain": round(float(transition_gain), 6),
        "support_transition_count": len(transitions),
        "support_transition_units": transitions,
    }


def build_stage9_v2_package(
    *,
    frame_summaries: list[dict[str, Any]],
    top_regions: list[dict[str, Any]],
    gain_values: list[float],
    hazard_values: list[float],
    uncertainty_values: list[float],
    gain_sign_consistency: float,
    sign_flip_rate: float,
    center_only_gain: float,
    multi_frame_hazard: float,
    temporal_disagreement: float,
    motion_prior_risk: float,
    expected_frame_count: int,
) -> dict[str, Any]:
    units = build_region_frame_units(top_regions)
    valid_frame_count = sum(1 for frame in frame_summaries if int(frame.get("token_count") or 0) > 0)
    valid_region_count = sum(int(frame.get("token_count") or 0) for frame in frame_summaries)
    target_region_count = sum(int(frame.get("target_region_count") or 0) for frame in frame_summaries)
    lidar_point_count = sum(int(frame.get("shared_projected_points") or 0) for frame in frame_summaries)
    shift_values = [float(token.get("shift_p90_px") or 0.0) for token in top_regions]
    max_shift = max(shift_values) if shift_values else 0.0
    candidate_shift_visible = max_shift >= 2.0 or motion_prior_risk >= 0.08
    temporal_coverage = valid_frame_count / max(1, expected_frame_count)
    region_score = clipped01(valid_region_count / 36.0)
    target_score = clipped01(target_region_count / 18.0)
    point_score = clipped01(lidar_point_count / 2400.0)
    shift_score = clipped01(max_shift / 12.0) if candidate_shift_visible else 0.0
    obs_score = clipped01(0.26 * region_score + 0.24 * target_score + 0.24 * point_score + 0.18 * temporal_coverage + 0.08 * shift_score)
    obs_failures: list[str] = []
    if valid_frame_count < expected_frame_count:
        obs_failures.append("incomplete_temporal_window")
    if valid_region_count < 6:
        obs_failures.append("few_valid_semantic_regions")
    if target_region_count < 3:
        obs_failures.append("few_target_or_structure_regions")
    if lidar_point_count < 450:
        obs_failures.append("sparse_lidar_projection")
    if not candidate_shift_visible:
        obs_failures.append("candidate_current_shift_not_visible")

    by_group = {
        "target": {"gain": [], "hazard": []},
        "structure": {"gain": [], "hazard": []},
        "background": {"gain": [], "hazard": []},
        "weak": {"gain": [], "hazard": []},
    }
    semantic_uncertainty_terms: list[float] = []
    point_uncertainty_terms: list[float] = []
    for unit in units:
        group = str(unit["risk_group"])
        by_group.setdefault(group, {"gain": [], "hazard": []})
        by_group[group]["gain"].append(float(unit["recovery_gain"]))
        by_group[group]["hazard"].append(float(unit["damage_hazard"]))
        semantic_uncertainty_terms.append(float(unit["low_confidence_ratio"]) + (0.45 if group == "weak" else 0.0))
        total_points = max(1, int(unit["current_count"]) + int(unit["candidate_count"]))
        point_uncertainty_terms.append(1.0 / (1.0 + total_points))

    paired_gain_target = sum_values(by_group["target"]["gain"])
    paired_gain_structure = sum_values(by_group["structure"]["gain"])
    paired_gain_background = sum_values(by_group["background"]["gain"])
    paired_hazard_target = sum_values(by_group["target"]["hazard"])
    paired_hazard_structure = sum_values(by_group["structure"]["hazard"])
    paired_hazard_background = sum_values(by_group["background"]["hazard"])
    recovery_gain = sum_values([float(unit["recovery_gain"]) for unit in units])
    alignment_gain = sum_values([float(unit["center_alignment_gain"]) + float(unit["boundary_gain"]) for unit in units])
    damage_hazard = sum_values([float(unit["damage_hazard"]) for unit in units])
    max_local_hazard = round(max([float(unit["damage_hazard"]) for unit in units] or [0.0]), 6)
    max_target_hazard = round(max(by_group["target"]["hazard"] or [0.0]), 6)

    positive_frames = sum(1 for gain, hazard in zip(gain_values, hazard_values, strict=True) if gain > hazard + 0.018)
    hazard_frames = sum(1 for gain, hazard in zip(gain_values, hazard_values, strict=True) if hazard > gain + 0.018 or hazard > 0.08)
    temporal_gain_consistency = positive_frames / max(1, len(gain_values))
    temporal_hazard_consistency = hazard_frames / max(1, len(hazard_values))
    single_frame_hazard = 1.0 if any(value > 0.12 for value in hazard_values) else 0.0
    temporal_conflict_score = clipped01(0.55 * sign_flip_rate + 0.30 * min(1.0, temporal_disagreement) + 0.15 * center_only_gain)

    semantic_uncertainty = clipped01(mean_or_zero(semantic_uncertainty_terms))
    point_uncertainty = clipped01(mean_or_zero(point_uncertainty_terms) + max(0.0, 0.15 - point_score))
    temporal_uncertainty = clipped01((1.0 - temporal_coverage) + temporal_conflict_score + 0.20 * center_only_gain)
    shift_uncertainty = clipped01(1.0 - shift_score if not candidate_shift_visible else max(0.0, 0.10 - shift_score))

    structure_only_gain_flag = bool(paired_gain_structure + paired_gain_background > paired_gain_target * 1.8 and paired_gain_target < 0.08)
    weak_semantic_flag = bool(
        sum_values(by_group["weak"]["gain"]) + paired_gain_background > paired_gain_target + paired_gain_structure
        or semantic_uncertainty > 0.35
    )
    target_damage_flag = bool(max_target_hazard >= 0.10 or paired_hazard_target >= 0.18)
    center_only_gain_flag = bool(center_only_gain >= 1.0)
    single_frame_hazard_flag = bool(single_frame_hazard >= 1.0)

    raw_gain_base = paired_gain_target + 0.52 * paired_gain_structure + 0.12 * paired_gain_background + 0.18 * alignment_gain
    raw_gain_temporal_gate = 0.58 + 0.42 * temporal_gain_consistency
    raw_gain_penalty = 0.18 * float(structure_only_gain_flag) + 0.12 * float(weak_semantic_flag)
    raw_positive_evidence = clipped01(raw_gain_base * raw_gain_temporal_gate * (0.55 + 0.45 * obs_score) - raw_gain_penalty)

    positive_frame_count = positive_frames
    negative_frame_count = hazard_frames
    total_semantic_gain = paired_gain_target + paired_gain_structure + paired_gain_background
    target_gain_share = paired_gain_target / max(1e-9, total_semantic_gain)
    paired_delta_margin = paired_gain_target - paired_hazard_target
    recovery_delta_margin = recovery_gain - damage_hazard
    target_region_gate = bool(target_region_count >= 3 and paired_gain_target >= 0.35)
    paired_delta_margin_gate = bool(paired_delta_margin >= 0.30 and recovery_delta_margin >= 0.38)
    temporal_consistency_gate = bool(
        positive_frame_count >= 2
        and negative_frame_count == 0
        and gain_sign_consistency >= 0.67
        and temporal_conflict_score <= 0.16
        and not center_only_gain_flag
    )
    low_local_risk_gate = bool(paired_hazard_target <= 0.25 and max_local_hazard <= 0.16 and not target_damage_flag)
    target_dominates_structure_gate = bool(target_gain_share >= 0.56 and not weak_semantic_flag)
    positive_qualification_gate_pass = bool(
        target_region_gate
        and paired_delta_margin_gate
        and temporal_consistency_gate
        and low_local_risk_gate
        and target_dominates_structure_gate
    )

    support_transition = support_transition_evidence(units)
    strong_rescue_gate_pass = bool(
        positive_qualification_gate_pass
        and int(support_transition["support_transition_count"]) >= 1
        and float(support_transition["support_transition_gain"]) >= 0.09
        and paired_gain_target >= 0.70
        and recovery_gain >= 0.75
    )
    strong_rescue_evidence = (
        clipped01(
            0.95
            + 0.05
            * clipped01(
                0.62 * (float(support_transition["support_transition_gain"]) / 0.30)
                + 0.20 * (paired_gain_target / 1.00)
                + 0.18 * temporal_gain_consistency
            )
        )
        if strong_rescue_gate_pass
        else 0.0
    )

    unqualified_positive_residual = raw_positive_evidence
    if center_only_gain_flag:
        unqualified_positive_residual *= 0.65
    if temporal_conflict_score > 0.16 or gain_sign_consistency < 0.67 or negative_frame_count > 0:
        unqualified_positive_residual *= 0.70
    if not target_dominates_structure_gate:
        unqualified_positive_residual *= 0.75
    if not low_local_risk_gate:
        unqualified_positive_residual *= 0.75
    unqualified_positive_residual = min(0.88, clipped01(unqualified_positive_residual))

    qualified_positive_evidence = (
        min(0.94, raw_positive_evidence) if positive_qualification_gate_pass else 0.0
    )
    gain_v2 = max(qualified_positive_evidence, strong_rescue_evidence, unqualified_positive_residual)

    hazard_v2 = clipped01(
        max(max_local_hazard, max_target_hazard)
        + 0.48 * paired_hazard_target
        + 0.30 * paired_hazard_structure
        + 0.14 * temporal_hazard_consistency
        + 0.10 * float(single_frame_hazard_flag)
    )
    uncertainty_v2 = clipped01(
        0.26 * (1.0 - obs_score)
        + 0.23 * semantic_uncertainty
        + 0.17 * point_uncertainty
        + 0.22 * temporal_uncertainty
        + 0.12 * shift_uncertainty
    )
    stage10_interface_score = round(float(gain_v2 - hazard_v2 - 0.35 * uncertainty_v2), 6)

    return {
        "stage9_v2": {
            "method_name": "Risk-Aware Paired Semantic-Temporal Evidence Fusion",
            "minimal_unit": "semantic_region_x_frame_x_current_candidate_pair",
            "fusion_rule": "Raw positive evidence is retained for diagnosis; high-confidence Gain is qualified by target-region support, paired improvement margin, temporal consistency, local risk, and target-dominance gates. Strong rescue additionally requires current-weak to candidate-strong target support transition.",
        },
        "observability": {
            "obs_valid_region_count": int(valid_region_count),
            "obs_target_region_count": int(target_region_count),
            "obs_lidar_point_count": int(lidar_point_count),
            "obs_temporal_coverage": round(float(temporal_coverage), 6),
            "obs_candidate_shift_visible": bool(candidate_shift_visible),
            "obs_score": round(float(obs_score), 6),
            "obs_failure_type": obs_failures or ["observable"],
            "valid_frame_count": int(valid_frame_count),
            "valid_region_count": int(valid_region_count),
        },
        "paired_projection_evidence": {
            "paired_gain_target": round(float(paired_gain_target), 6),
            "paired_gain_structure": round(float(paired_gain_structure), 6),
            "paired_gain_background": round(float(paired_gain_background), 6),
            "recovery_gain": round(float(recovery_gain), 6),
            "alignment_gain": round(float(alignment_gain), 6),
            "paired_hazard_target": round(float(paired_hazard_target), 6),
            "paired_hazard_structure": round(float(paired_hazard_structure), 6),
            "paired_hazard_background": round(float(paired_hazard_background), 6),
            "damage_hazard": round(float(damage_hazard), 6),
            "max_local_hazard": round(float(max_local_hazard), 6),
            "paired_delta_margin": round(float(paired_delta_margin), 6),
            "recovery_delta_margin": round(float(recovery_delta_margin), 6),
            "target_gain_share": round(float(target_gain_share), 6),
        },
        "semantic_risk_weighting": {
            "target_gain_sum": round(float(paired_gain_target), 6),
            "structure_gain_sum": round(float(paired_gain_structure), 6),
            "background_gain_sum": round(float(paired_gain_background), 6),
            "target_hazard_sum": round(float(paired_hazard_target), 6),
            "structure_hazard_sum": round(float(paired_hazard_structure), 6),
            "background_hazard_sum": round(float(paired_hazard_background), 6),
            "max_target_hazard": round(float(max_target_hazard), 6),
            "structure_only_gain_flag": structure_only_gain_flag,
            "weak_semantic_flag": weak_semantic_flag,
            "target_damage_flag": target_damage_flag,
        },
        "positive_evidence_interface": {
            "raw_positive_evidence": round(float(raw_positive_evidence), 6),
            "qualified_positive_evidence": round(float(qualified_positive_evidence), 6),
            "strong_rescue_evidence": round(float(strong_rescue_evidence), 6),
            "unqualified_positive_residual": round(float(unqualified_positive_residual), 6),
            "positive_qualification_gate_pass": positive_qualification_gate_pass,
            "strong_rescue_gate_pass": strong_rescue_gate_pass,
            "target_region_gate": target_region_gate,
            "paired_delta_margin_gate": paired_delta_margin_gate,
            "temporal_consistency_gate": temporal_consistency_gate,
            "low_local_risk_gate": low_local_risk_gate,
            "target_dominates_structure_gate": target_dominates_structure_gate,
            "support_transition_required_for_strong_rescue": True,
            "support_transition_evidence": support_transition,
        },
        "temporal_evidence": {
            "temporal_gain_consistency": round(float(temporal_gain_consistency), 6),
            "temporal_hazard_consistency": round(float(temporal_hazard_consistency), 6),
            "positive_frame_count": int(positive_frame_count),
            "negative_frame_count": int(negative_frame_count),
            "center_only_gain_flag": center_only_gain_flag,
            "single_frame_hazard_flag": single_frame_hazard_flag,
            "temporal_conflict_score": round(float(temporal_conflict_score), 6),
            "temporal_observability": round(float(temporal_coverage), 6),
            "gain_values": [round(float(value), 6) for value in gain_values],
            "hazard_values": [round(float(value), 6) for value in hazard_values],
            "uncertainty_values": [round(float(value), 6) for value in uncertainty_values],
            "gain_sign_consistency": round(float(gain_sign_consistency), 6),
            "multi_frame_hazard": bool(multi_frame_hazard >= 1.0),
        },
        "uncertainty_decomposition": {
            "semantic_uncertainty": round(float(semantic_uncertainty), 6),
            "point_uncertainty": round(float(point_uncertainty), 6),
            "temporal_uncertainty": round(float(temporal_uncertainty), 6),
            "shift_uncertainty": round(float(shift_uncertainty), 6),
        },
        "explanation_flags": {
            "structure_only_gain_flag": structure_only_gain_flag,
            "center_only_gain_flag": center_only_gain_flag,
            "weak_semantic_flag": weak_semantic_flag,
            "target_damage_flag": target_damage_flag,
        },
        "stage10_interface": {
            "hazard_veto_fields": ["max_local_hazard", "paired_hazard_target", "target_damage_flag"],
            "defer_fields": ["obs_score", "temporal_conflict_score", "weak_semantic_flag"],
            "accept_fields": ["paired_gain_target", "recovery_gain", "temporal_gain_consistency"],
            "stage10_interface_score": stage10_interface_score,
        },
        "Gain_v2": round(float(gain_v2), 6),
        "Hazard_v2": round(float(hazard_v2), 6),
        "Uncertainty_v2": round(float(uncertainty_v2), 6),
        "region_frame_units": units,
    }


def build_temporal_evidence(
    manifest_row: dict[str, Any],
    candidate_row: dict[str, Any],
    frames: list[FrameSensor],
    intrinsics: dict[str, np.ndarray],
    args: argparse.Namespace,
    segmenter: SemanticSegmenter,
) -> dict[str, Any]:
    current = matrix(candidate_row["current_extrinsic"])
    candidate = matrix(candidate_row["candidate_extrinsic"])
    translation_delta = float(np.linalg.norm(candidate[:3, 3] - current[:3, 3]))
    rotation_delta = rotation_delta_deg(current, candidate)
    frame_summaries: list[dict[str, Any]] = []
    top_regions: list[dict[str, Any]] = []
    aggregates: list[dict[str, float]] = []
    for frame in frames:
        summary, top, aggregate = frame_region_evidence(
            frame,
            current,
            candidate,
            intrinsics[frame.cam_token],
            args,
            segmenter,
        )
        frame_summaries.append(summary)
        top_regions.extend(top)
        aggregates.append(aggregate)

    gain_values = [float(item["gain_core"]) for item in aggregates]
    hazard_values = [float(item["hazard_core"]) for item in aggregates]
    uncertainty_values = [float(item["uncertainty_core"]) for item in aggregates]
    gain_stability = stability(gain_values)
    hazard_stability = stability(hazard_values)
    margin_values = [gain - hazard for gain, hazard in zip(gain_values, hazard_values, strict=True)]
    margin_signs = [1 if value > 0.012 else -1 if value < -0.012 else 0 for value in margin_values]
    nonzero_signs = [sign for sign in margin_signs if sign != 0]
    if nonzero_signs:
        gain_sign_consistency = max(nonzero_signs.count(1), nonzero_signs.count(-1)) / len(nonzero_signs)
        sign_flip_rate = 1.0 - gain_sign_consistency
    else:
        gain_sign_consistency = 0.0
        sign_flip_rate = 1.0
    center_index = len(gain_values) // 2 if gain_values else 0
    side_gain_values = [value for idx, value in enumerate(gain_values) if idx != center_index]
    center_only_gain = (
        1.0
        if gain_values
        and gain_values[center_index] > 0.025
        and side_gain_values
        and gain_values[center_index] > max(side_gain_values) * 1.65
        else 0.0
    )
    multi_frame_hazard = 1.0 if sum(1 for value in hazard_values if value > 0.040) >= 2 else 0.0
    temporal_disagreement = float(np.std(margin_values)) if margin_values else 0.0
    pose_hazard = min(1.5, translation_delta * 4.0 + rotation_delta / 6.0)
    motion_prior_risk = min(1.0, pose_hazard / 1.5)
    complete_window = len(frames) == 2 * args.window_radius + 1
    missing_penalty = 0.0 if complete_window else 0.35

    gain_core = float(np.mean(gain_values)) if gain_values else 0.0
    hazard_core = float(np.mean(hazard_values)) if hazard_values else 0.0
    uncertainty_core = float(np.mean(uncertainty_values)) if uncertainty_values else 1.0
    gain_score = max(
        0.0,
        gain_core
        * (0.70 + 0.30 * gain_stability)
        * (0.75 + 0.25 * gain_sign_consistency)
        - 0.025 * motion_prior_risk,
    )
    hazard_score = (
        hazard_core * (0.70 + 0.30 * hazard_stability)
        + 0.12 * motion_prior_risk
        + 0.08 * multi_frame_hazard
    )
    uncertainty_score = (
        0.68 * uncertainty_core
        + 0.25 * sign_flip_rate
        + 0.18 * center_only_gain
        + 0.18 * min(1.0, temporal_disagreement)
        + missing_penalty
    )
    accept_score = gain_score - hazard_score - 0.20 * uncertainty_score
    reject_score = hazard_score + 0.40 * uncertainty_score
    decision, reason = decide(gain_score, hazard_score, uncertainty_score, sum(int(row["token_count"]) for row in frame_summaries))
    token_summary = {
        "token_count": sum(int(row["token_count"]) for row in frame_summaries),
        "frame_count": len(frame_summaries),
        "window_radius": int(args.window_radius),
        "complete_window": bool(complete_window),
        "frame_summaries": frame_summaries,
        "temporal": {
            "gain_values": [round(float(value), 6) for value in gain_values],
            "hazard_values": [round(float(value), 6) for value in hazard_values],
            "uncertainty_values": [round(float(value), 6) for value in uncertainty_values],
            "gain_stability": round(float(gain_stability), 6),
            "hazard_stability": round(float(hazard_stability), 6),
            "gain_sign_consistency": round(float(gain_sign_consistency), 6),
            "sign_flip_rate": round(float(sign_flip_rate), 6),
            "center_only_gain": round(float(center_only_gain), 6),
            "multi_frame_hazard": round(float(multi_frame_hazard), 6),
            "margin_std": round(float(temporal_disagreement), 6),
            "motion_prior_risk": round(float(motion_prior_risk), 6),
        },
    }
    top_regions = sorted(
        top_regions,
        key=lambda row: max(float(row["region_hazard"]), float(row["region_gain"])),
        reverse=True,
    )[: args.top_tokens]
    stage9_v2_payload = build_stage9_v2_package(
        frame_summaries=frame_summaries,
        top_regions=top_regions,
        gain_values=gain_values,
        hazard_values=hazard_values,
        uncertainty_values=uncertainty_values,
        gain_sign_consistency=gain_sign_consistency,
        sign_flip_rate=sign_flip_rate,
        center_only_gain=center_only_gain,
        multi_frame_hazard=multi_frame_hazard,
        temporal_disagreement=temporal_disagreement,
        motion_prior_risk=motion_prior_risk,
        expected_frame_count=2 * args.window_radius + 1,
    )
    gain_v2 = float(stage9_v2_payload["Gain_v2"])
    hazard_v2 = float(stage9_v2_payload["Hazard_v2"])
    uncertainty_v2 = float(stage9_v2_payload["Uncertainty_v2"])
    accept_score_v2 = float(stage9_v2_payload["stage10_interface"]["stage10_interface_score"])
    reject_score_v2 = round(float(hazard_v2 + 0.35 * uncertainty_v2), 6)
    decision, reason = decide(gain_v2, hazard_v2, uncertainty_v2, sum(int(row["token_count"]) for row in frame_summaries))
    record = LocalPairEvidenceRecord(
        candidate_id=str(manifest_row["candidate_id"]),
        sample_token=str(manifest_row.get("sample_token") or candidate_row["sample"].get("sample_token")),
        split=manifest_row.get("split"),
        evidence_version="stage9_paired_semantic_temporal.v2",
        token_count=int(token_summary["token_count"]),
        gain_score=round(float(gain_v2), 6),
        hazard_score=round(float(hazard_v2), 6),
        uncertainty_score=round(float(uncertainty_v2), 6),
        accept_score=round(float(accept_score_v2), 6),
        reject_score=round(float(reject_score_v2), 6),
        decision=decision,  # type: ignore[arg-type]
        decision_reason=reason,
        global_context={
            "camera": "CAM_FRONT",
            "translation_delta_m": round(translation_delta, 6),
            "rotation_delta_deg": round(rotation_delta, 6),
            "point_source": "single_lidar_frame_per_temporal_keyframe",
            "variant": "paired_semantic_temporal_fusion_v2",
            "proposal_source": "frozen_semantic_segmentation_connected_components",
            "region_source": "semantic_components",
            "semantic_source": "frozen_cityscapes_semantic_segmenter",
            "semantic_geometry_target_relevance_weight": GEOMETRY_TARGET_RELEVANCE_WEIGHT,
            "semantic_uncertain_target_relevance_weight": UNCERTAIN_TARGET_RELEVANCE_WEIGHT,
            "semantic_geometry_hazard_shift_weight": GEOMETRY_HAZARD_SHIFT_WEIGHT,
            "semantic_model_id": segmenter.model_id,
            "temporal_window_frames": len(frames),
            "window_radius": int(args.window_radius),
            "no_writeback_detector_outputs": True,
        },
        token_summary=token_summary,
        top_local_tokens=top_regions,
        notes=[
            "risk_aware_paired_semantic_temporal_evidence_fusion",
            "semantic_region_frame_current_candidate_pair_units",
            "no_gt_no_effect_targets_no_downstream_detector_features",
            "semantic_segmenter_is_frozen_prewriteback_input",
            "semantic_components_only",
        ],
    )
    payload = record.to_dict()
    payload.update(stage9_v2_payload)
    assert_no_prewriteback_leakage(payload, context="Stage 9 v2 paired semantic-temporal evidence")
    return payload


def main() -> None:
    args = parse_args()
    samples, sensors_by_sample, intrinsics = load_metadata(args.dataroot)
    manifest_all = list(iter_jsonl(args.manifest))
    selected = manifest_all[args.start_index : args.start_index + args.max_rows]
    needed = {str(row["candidate_id"]) for row in selected}
    candidates = load_candidate_map(args.candidates, needed)
    try:
        segmenter = build_segmenter(args)
    except Exception as exc:  # noqa: BLE001
        failure = f"semantic_model_setup: {type(exc).__name__}: {exc}"
        write_blocked_report(args, status="blocked_semantic_model_unavailable", failure=failure)
        print(
            json.dumps(
                {
                    "ready": False,
                    "rows_written": 0,
                    "failure_count": 1,
                    "status": "blocked_semantic_model_unavailable",
                    "output": rel(args.report),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        raise SystemExit(1) from exc

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    skipped_no_window = 0
    for offset, manifest_row in enumerate(selected):
        candidate_id = str(manifest_row["candidate_id"])
        sample_token = str(manifest_row.get("sample_token") or candidates[candidate_id]["sample"].get("sample_token"))
        frames = trace_window(sample_token, samples, sensors_by_sample, args.window_radius)
        if frames is None:
            skipped_no_window += 1
            continue
        try:
            record = build_temporal_evidence(
                manifest_row,
                candidates[candidate_id],
                frames,
                intrinsics,
                args,
                segmenter,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{args.start_index + offset}:{candidate_id}: {type(exc).__name__}: {exc}")
            continue
        rows.append(record)

    written = write_jsonl(args.output, rows)
    report = {
        "schema_version": "calibguard.stage9_paired_semantic_temporal_fusion_report.v2",
        "ready": written > 0 and not failures,
        "active_mainline": "risk-aware paired semantic-temporal evidence fusion",
        "evidence_version": "stage9_paired_semantic_temporal.v2",
        "stage9_variant": "paired_semantic_temporal_fusion_v2",
        "claim_boundary": (
            "pre-writeback frozen semantic segmentation, LiDAR projection, current-vs-candidate paired geometry, "
            "and same-scene temporal stability only; effect targets are not used here"
        ),
        "minimal_evidence_unit": "semantic_region_x_frame_x_current_candidate_pair",
        "stage9_v2_modules": [
            "observability_gating",
            "paired_projection_evidence",
            "semantic_risk_weighting",
            "qualified_positive_evidence_interface",
            "temporal_evidence_fusion",
            "evidence_packaging",
        ],
        "stage10_interface_fields": [
            "max_local_hazard",
            "paired_hazard_target",
            "obs_score",
            "temporal_conflict_score",
            "paired_gain_target",
            "temporal_gain_consistency",
            "structure_only_gain_flag",
            "recovery_gain",
            "weak_semantic_flag",
            "qualified_positive_evidence",
            "strong_rescue_evidence",
        ],
        "input_manifest": rel(args.manifest),
        "input_candidates": str(args.candidates),
        "output": rel(args.output),
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "rows_requested": len(selected),
        "rows_written": written,
        "skipped_no_temporal_window": skipped_no_window,
        "window_radius": args.window_radius,
        "window_size_frames": 2 * args.window_radius + 1,
        "semantic_model": args.semantic_model,
        "semantic_model_dir": str(args.semantic_model_dir),
        "semantic_model_dir_ready": semantic_model_dir_ready(args.semantic_model_dir),
        "semantic_model_source": segmenter.model_id,
        "semantic_cache_dir": str(args.semantic_cache_dir),
        "semantic_min_confidence": args.semantic_min_confidence,
        "region_source": "semantic_components",
        "semantic_component_min_area_ratio": args.semantic_component_min_area_ratio,
        "semantic_component_max_area_ratio": args.semantic_component_max_area_ratio,
        "semantic_component_max_regions": args.semantic_component_max_regions,
        "semantic_geometry_target_relevance_weight": GEOMETRY_TARGET_RELEVANCE_WEIGHT,
        "semantic_uncertain_target_relevance_weight": UNCERTAIN_TARGET_RELEVANCE_WEIGHT,
        "semantic_geometry_hazard_shift_weight": GEOMETRY_HAZARD_SHIFT_WEIGHT,
        "max_points_per_frame": args.max_points_per_frame,
        "failures": failures[:20],
        "failure_count": len(failures),
        "state_marker": "audit_stage9_paired_semantic_temporal_fusion"
        if written
        else "repair_stage9_paired_semantic_temporal_fusion",
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "rows_written": written,
                "skipped_no_temporal_window": skipped_no_window,
                "failure_count": len(failures),
                "output": rel(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if failures or written == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
