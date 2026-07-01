#!/usr/bin/env python3
"""Generate Stage 9 v5 full-sensor pre-writeback feature cache.

The cache is still pre-writeback evidence. It combines frozen Stage 9 v2
semantic-temporal evidence, Stage 9 v3.1 raw front-view geometry, Stage 9 v4
multi-sweep 3D occupancy evidence, and lightweight frozen image statistics from
the original CAM_FRONT frame. It does not read Stage 5 labels, GT boxes,
downstream detector outputs, detector internals, or upstream confidence scores.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage9_v4_multisweep_3d_occupancy_evidence as v4_gen  # noqa: E402
from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_STAGE9_V2 = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_STAGE9_V31 = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
DEFAULT_STAGE9_V4 = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
DEFAULT_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048_report.json"

IMAGE_DOWNSAMPLE = (320, 180)
TARGET_GROUPS = {"target_object"}
STRUCTURE_GROUPS = {"target_adjacent_geometry"}
FREE_SPACE_GROUPS = {"background_low_value"}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage9-v2", type=Path, default=DEFAULT_STAGE9_V2)
    parser.add_argument("--stage9-v31", type=Path, default=DEFAULT_STAGE9_V31)
    parser.add_argument("--stage9-v4", type=Path, default=DEFAULT_STAGE9_V4)
    parser.add_argument("--info-pkl", type=Path, default=DEFAULT_INFO)
    parser.add_argument("--fallback-info-pkl", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all Stage 9 v2 rows")
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def load_rows(path: Path, max_rows: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for _, row in iter_jsonl(path):
        if max_rows and len(rows) >= max_rows:
            break
        rows.append(row)
    return rows


def load_index(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        str(row.get("candidate_id") or ""): row
        for _, row in iter_jsonl(path)
        if row.get("candidate_id")
    }


def load_info_subset(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    if not path.exists() or not needed:
        return {}
    payload = pickle.loads(path.read_bytes())
    infos = payload.get("infos", payload) if isinstance(payload, dict) else payload
    found: dict[str, dict[str, Any]] = {}
    for info in infos:
        token = str(info.get("token") or "")
        if token in needed:
            found[token] = info
            if len(found) == len(needed):
                break
    return found


def nested(payload: dict[str, Any], dotted: str, default: Any = 0.0) -> Any:
    value: Any = payload
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return default if value is None else value


def num(payload: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    value = nested(payload, dotted, default)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def round_float(value: float, digits: int = 6) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    return round(float(value), digits)


def semantic_group(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    return str(semantic.get("dominant_group") or "")


def bbox_from_token(token: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = token.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    x, y, w, h = [float(item) for item in bbox]
    if w <= 0 or h <= 0:
        return None
    return x, y, x + w, y + h


def region_bboxes(row: dict[str, Any], image_shape: tuple[int, int]) -> dict[str, Any]:
    tokens = [token for token in row.get("top_local_tokens") or [] if isinstance(token, dict)]
    center = [token for token in tokens if int(token.get("frame_offset") or 0) == 0]
    use_tokens = center if center else tokens
    boxes = {"target": [], "structure": [], "free_space": []}
    for token in use_tokens:
        group = semantic_group(token)
        bbox = bbox_from_token(token)
        if bbox is None:
            continue
        if group in TARGET_GROUPS:
            boxes["target"].append(bbox)
        elif group in STRUCTURE_GROUPS:
            boxes["structure"].append(bbox)
        elif group in FREE_SPACE_GROUPS:
            boxes["free_space"].append(bbox)
    height, width = image_shape
    default_free = False
    if not boxes["free_space"]:
        boxes["free_space"].append((0.0, height * 0.62, float(width), float(height)))
        default_free = True
    if not boxes["target"] and boxes["structure"]:
        boxes["target"] = list(boxes["structure"][:4])
    return {
        "target": boxes["target"][:12],
        "structure": boxes["structure"][:12],
        "free_space": boxes["free_space"][:8],
        "default_free_space_floor_band_used": default_free,
    }


def image_path_from_info(info: dict[str, Any], dataroot: Path) -> Path | None:
    cam = (info.get("cams") or {}).get("CAM_FRONT") or {}
    data_path = cam.get("data_path")
    if not data_path:
        return None
    path = dataroot / str(data_path)
    return path if path.exists() else None


def edge_density(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    mag = gx + gy
    return float(np.mean(mag > 0.08))


def entropy(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    hist, _ = np.histogram(gray, bins=32, range=(0.0, 1.0), density=False)
    probs = hist.astype(np.float64) / max(1, int(hist.sum()))
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)) / 5.0)


def crop_from_boxes(image: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    if not boxes:
        return np.empty((0, 0, 3), dtype=np.float64)
    height, width = image.shape[:2]
    crops: list[np.ndarray] = []
    for x1, y1, x2, y2 in boxes:
        left = max(0, min(width, int(round(x1))))
        right = max(0, min(width, int(round(x2))))
        top = max(0, min(height, int(round(y1))))
        bottom = max(0, min(height, int(round(y2))))
        if right <= left or bottom <= top:
            continue
        crop = image[top:bottom, left:right]
        if crop.size:
            crops.append(crop.reshape(-1, 3))
    if not crops:
        return np.empty((0, 3), dtype=np.float64)
    return np.concatenate(crops, axis=0)


def region_image_stats(image: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> dict[str, float]:
    pixels = crop_from_boxes(image, boxes)
    if pixels.size == 0:
        return {
            "mean_luma": 0.0,
            "std_luma": 0.0,
            "mean_saturation": 0.0,
            "edge_density": 0.0,
            "texture_entropy": 0.0,
            "coverage": 0.0,
        }
    luma = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    max_rgb = np.max(pixels, axis=1)
    min_rgb = np.min(pixels, axis=1)
    saturation = (max_rgb - min_rgb) / np.maximum(max_rgb, 1e-6)
    # Edge density is computed on the union crop bounding box for speed.
    height, width = image.shape[:2]
    box_area = sum(max(0.0, x2 - x1) * max(0.0, y2 - y1) for x1, y1, x2, y2 in boxes)
    gray = luma.reshape(-1, 1)
    return {
        "mean_luma": float(np.mean(luma)),
        "std_luma": float(np.std(luma)),
        "mean_saturation": float(np.mean(saturation)),
        "edge_density": edge_density(gray),
        "texture_entropy": entropy(luma),
        "coverage": float(min(1.0, box_area / max(1.0, height * width))),
    }


def full_image_features(image_path: Path | None, regions: dict[str, Any]) -> dict[str, Any]:
    if image_path is None:
        return {
            "image_available": False,
            "global": {},
            "target": {},
            "structure": {},
            "free_space": {},
            "contrast": {},
        }
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        original_shape = (int(img.size[1]), int(img.size[0]))
        small = img.resize(IMAGE_DOWNSAMPLE, Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float64) / 255.0
    scale_x = IMAGE_DOWNSAMPLE[0] / original_shape[1]
    scale_y = IMAGE_DOWNSAMPLE[1] / original_shape[0]
    scaled_regions = {
        key: [(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y) for x1, y1, x2, y2 in regions.get(key, [])]
        for key in ["target", "structure", "free_space"]
    }
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    global_stats = {
        "mean_luma": float(np.mean(gray)),
        "std_luma": float(np.std(gray)),
        "edge_density": edge_density(gray),
        "texture_entropy": entropy(gray),
        "red_mean": float(np.mean(arr[:, :, 0])),
        "green_mean": float(np.mean(arr[:, :, 1])),
        "blue_mean": float(np.mean(arr[:, :, 2])),
    }
    target = region_image_stats(arr, scaled_regions["target"])
    structure = region_image_stats(arr, scaled_regions["structure"])
    free_space = region_image_stats(arr, scaled_regions["free_space"])
    contrast = {
        "target_vs_free_luma": target["mean_luma"] - free_space["mean_luma"],
        "target_vs_structure_luma": target["mean_luma"] - structure["mean_luma"],
        "target_edge_minus_free": target["edge_density"] - free_space["edge_density"],
        "structure_edge_minus_free": structure["edge_density"] - free_space["edge_density"],
        "target_texture_minus_free": target["texture_entropy"] - free_space["texture_entropy"],
    }
    return {
        "image_available": True,
        "original_shape": {"height": original_shape[0], "width": original_shape[1]},
        "downsample_shape": {"height": IMAGE_DOWNSAMPLE[1], "width": IMAGE_DOWNSAMPLE[0]},
        "global": {key: round_float(value) for key, value in global_stats.items()},
        "target": {key: round_float(value) for key, value in target.items()},
        "structure": {key: round_float(value) for key, value in structure.items()},
        "free_space": {key: round_float(value) for key, value in free_space.items()},
        "contrast": {key: round_float(value) for key, value in contrast.items()},
    }


def token_stats(row: dict[str, Any]) -> dict[str, Any]:
    tokens = [token for token in row.get("top_local_tokens") or [] if isinstance(token, dict)]
    groups = Counter(semantic_group(token) or "uncertain" for token in tokens)
    center = [token for token in tokens if int(token.get("frame_offset") or 0) == 0]
    semantic_conf = [num(token, "semantic.semantic_confidence") for token in tokens]
    target = [token for token in tokens if semantic_group(token) in TARGET_GROUPS]
    structure = [token for token in tokens if semantic_group(token) in STRUCTURE_GROUPS]
    return {
        "token_count": len(tokens),
        "center_token_count": len(center),
        "group_counts": dict(groups),
        "target_token_count": len(target),
        "structure_token_count": len(structure),
        "semantic_confidence_mean": round_float(float(np.mean(semantic_conf)) if semantic_conf else 0.0),
        "target_area_ratio_sum": round_float(sum(num(token, "area_ratio") for token in target)),
        "structure_area_ratio_sum": round_float(sum(num(token, "area_ratio") for token in structure)),
        "target_cluster_support_mean": round_float(float(np.mean([num(token, "cluster_support") for token in target])) if target else 0.0),
        "structure_cluster_support_mean": round_float(float(np.mean([num(token, "cluster_support") for token in structure])) if structure else 0.0),
    }


def flatten_features(prefix: str, payload: dict[str, Any], out: dict[str, float]) -> None:
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flatten_features(name, value, out)
        elif isinstance(value, bool):
            out[name] = 1.0 if value else 0.0
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            out[name] = float(value)


def build_feature_vector(v2: dict[str, Any], v31: dict[str, Any], v4: dict[str, Any], image: dict[str, Any], tokens: dict[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}
    selected_paths = {
        "v2.Gain_v2": num(v2, "Gain_v2"),
        "v2.Hazard_v2": num(v2, "Hazard_v2"),
        "v2.Uncertainty_v2": num(v2, "Uncertainty_v2"),
        "v2.target_gain": num(v2, "paired_projection_evidence.paired_gain_target"),
        "v2.structure_gain": num(v2, "paired_projection_evidence.paired_gain_structure"),
        "v2.recovery_gain": num(v2, "paired_projection_evidence.recovery_gain"),
        "v2.damage_hazard": num(v2, "paired_projection_evidence.damage_hazard"),
        "v2.target_hazard": num(v2, "paired_projection_evidence.paired_hazard_target"),
        "v2.max_local_hazard": num(v2, "paired_projection_evidence.max_local_hazard"),
        "v2.temporal_gain_consistency": num(v2, "temporal_evidence.temporal_gain_consistency"),
        "v2.temporal_hazard_consistency": num(v2, "temporal_evidence.temporal_hazard_consistency"),
        "v2.temporal_conflict_score": num(v2, "temporal_evidence.temporal_conflict_score"),
        "v2.obs_score": num(v2, "observability.obs_score"),
        "v31.raw_positive_score": num(v31, "raw_scores.raw_positive_score"),
        "v31.raw_hazard_score": num(v31, "raw_scores.raw_hazard_score"),
        "v31.raw_safe_margin": num(v31, "raw_scores.raw_r0_safe_margin"),
        "v31.perturbation_stable_positive_score": num(v31, "raw_scores.perturbation_stable_positive_score"),
        "v31.connected_support_ratio": num(v31, "cluster_evidence.connected_support_ratio"),
        "v31.target_support_delta_score": num(v31, "cluster_evidence.target_support_delta_score"),
        "v31.pixel_shift_pressure": num(v31, "pixel_shift_evidence.pixel_shift_pressure"),
        "v31.free_space_pressure": num(v31, "free_space_evidence.free_space_pressure"),
        "v31.raw_temporal_positive_score": num(v31, "temporal_raw_evidence.raw_temporal_positive_score"),
        "v31.raw_temporal_hazard_score": num(v31, "temporal_raw_evidence.raw_temporal_hazard_score"),
        "v4.raw_3d_positive_score": num(v4, "raw_3d_scores.raw_3d_positive_score"),
        "v4.raw_3d_hazard_score": num(v4, "raw_3d_scores.raw_3d_hazard_score"),
        "v4.raw_3d_uncertainty_score": num(v4, "raw_3d_scores.raw_3d_uncertainty_score"),
        "v4.raw_3d_safe_margin": num(v4, "raw_3d_scores.raw_3d_safe_margin"),
        "v4.occupancy_stable_positive_score": num(v4, "raw_3d_scores.occupancy_stable_positive_score"),
        "v4.occupancy_consistency_score": num(v4, "multi_sweep_occupancy_consistency.occupancy_consistency_score"),
        "v4.temporal_stability_delta_score": num(v4, "multi_sweep_occupancy_consistency.temporal_stability_delta_score"),
        "v4.cluster_compactness_score": num(v4, "cluster_compactness_3d.cluster_compactness_score"),
        "v4.ghost_smear_score": num(v4, "ghost_smear_proxy_3d.ghost_smear_score"),
        "v4.free_space_violation_score": num(v4, "free_space_violation_3d.free_space_violation_score"),
        "v4.candidate_target_points": num(v4, "observability_3d.candidate_target_points"),
        "v4.candidate_support_sweeps": num(v4, "observability_3d.candidate_support_sweeps"),
        "tokens.target_token_count": float(tokens.get("target_token_count", 0) or 0),
        "tokens.structure_token_count": float(tokens.get("structure_token_count", 0) or 0),
        "tokens.semantic_confidence_mean": float(tokens.get("semantic_confidence_mean", 0.0) or 0.0),
        "tokens.target_area_ratio_sum": float(tokens.get("target_area_ratio_sum", 0.0) or 0.0),
        "tokens.target_cluster_support_mean": float(tokens.get("target_cluster_support_mean", 0.0) or 0.0),
    }
    features.update(selected_paths)
    flatten_features("image.global", image.get("global") or {}, features)
    flatten_features("image.target", image.get("target") or {}, features)
    flatten_features("image.structure", image.get("structure") or {}, features)
    flatten_features("image.free_space", image.get("free_space") or {}, features)
    flatten_features("image.contrast", image.get("contrast") or {}, features)
    return {key: round_float(value) for key, value in sorted(features.items())}


def heuristic_scores(features: dict[str, float]) -> dict[str, float]:
    image_support = clip01(
        0.34 * features.get("image.target.edge_density", 0.0)
        + 0.22 * features.get("image.target.texture_entropy", 0.0)
        + 0.20 * max(0.0, features.get("image.contrast.target_edge_minus_free", 0.0))
        + 0.14 * features.get("tokens.semantic_confidence_mean", 0.0)
        + 0.10 * clip01(features.get("tokens.target_token_count", 0.0) / 4.0)
    )
    point_support = clip01(
        0.28 * features.get("v4.occupancy_consistency_score", 0.0)
        + 0.24 * features.get("v4.cluster_compactness_score", 0.0)
        + 0.18 * features.get("v31.connected_support_ratio", 0.0)
        + 0.16 * features.get("v31.target_support_delta_score", 0.0)
        + 0.14 * clip01(features.get("v4.candidate_support_sweeps", 0.0) / 10.0)
    )
    pair_support = clip01(
        0.30 * features.get("v2.target_gain", 0.0)
        + 0.24 * features.get("v2.recovery_gain", 0.0)
        + 0.18 * features.get("v2.temporal_gain_consistency", 0.0)
        + 0.16 * features.get("v31.raw_temporal_positive_score", 0.0)
        + 0.12 * features.get("v4.occupancy_stable_positive_score", 0.0)
    )
    beneficial = clip01(0.36 * point_support + 0.32 * pair_support + 0.22 * image_support + 0.10 * features.get("v31.raw_positive_score", 0.0))
    harmful = clip01(
        0.24 * features.get("v2.Hazard_v2", 0.0)
        + 0.20 * features.get("v4.raw_3d_hazard_score", 0.0)
        + 0.16 * features.get("v31.raw_hazard_score", 0.0)
        + 0.14 * features.get("v4.ghost_smear_score", 0.0)
        + 0.14 * features.get("v4.free_space_violation_score", 0.0)
        + 0.07 * features.get("v31.pixel_shift_pressure", 0.0)
        + 0.05 * features.get("v2.temporal_conflict_score", 0.0)
    )
    uncertainty = clip01(
        0.26 * features.get("v2.Uncertainty_v2", 0.0)
        + 0.22 * features.get("v4.raw_3d_uncertainty_score", 0.0)
        + 0.18 * (1.0 - features.get("v2.obs_score", 0.0))
        + 0.14 * (1.0 - image_support)
        + 0.12 * (1.0 - point_support)
        + 0.08 * features.get("v31.free_space_pressure", 0.0)
    )
    return {
        "image_support_score": round_float(image_support),
        "pointcloud_support_score": round_float(point_support),
        "paired_delta_support_score": round_float(pair_support),
        "beneficial_sensor_score": round_float(beneficial),
        "harmful_sensor_score": round_float(harmful),
        "uncertainty_sensor_score": round_float(uncertainty),
        "full_sensor_margin": round_float(beneficial - harmful - 0.20 * uncertainty),
    }


def build_payload(v2: dict[str, Any], v31: dict[str, Any], v4: dict[str, Any], info: dict[str, Any], dataroot: Path) -> dict[str, Any]:
    image_path = image_path_from_info(info, dataroot)
    image_shape = (900, 1600)
    if image_path is not None:
        with Image.open(image_path) as image:
            image_shape = (int(image.size[1]), int(image.size[0]))
    regions = region_bboxes(v2, image_shape)
    image = full_image_features(image_path, regions)
    tokens = token_stats(v2)
    features = build_feature_vector(v2, v31, v4, image, tokens)
    scores = heuristic_scores(features)
    payload = {
        "schema_version": "calibguard.stage9_v5_full_sensor_feature_cache.v1",
        "evidence_version": "stage9_v5_full_sensor_prewrite_features.v1",
        "candidate_id": v2.get("candidate_id"),
        "sample_token": v2.get("sample_token"),
        "split": v2.get("split"),
        "source_evidence_versions": {
            "stage9_v2": v2.get("evidence_version"),
            "stage9_v3_1": v31.get("evidence_version"),
            "stage9_v4": v4.get("evidence_version"),
        },
        "source_boundary": (
            "pre-writeback full sensor features from original CAM_FRONT image, current/candidate projection evidence, "
            "frozen semantic regions, Stage 9 v3.1 raw geometry, and Stage 9 v4 10-sweep LiDAR occupancy cache only; "
            "no Stage 5 labels, GT boxes, downstream metrics, detector internals, or upstream confidence scores"
        ),
        "sensor_sources": {
            "image": "nuScenes CAM_FRONT raster, downsampled frozen statistics",
            "pointcloud": "nuScenes official 10-sweep LiDAR features from Stage 9 v4 cache",
            "semantic_regions": "frozen Stage 9 v2 connected components",
            "projection_pair": "current/candidate pre-writeback projection deltas",
        },
        "region_context": {
            "target_box_count": len(regions["target"]),
            "structure_box_count": len(regions["structure"]),
            "free_space_box_count": len(regions["free_space"]),
            "default_free_space_floor_band_used": bool(regions["default_free_space_floor_band_used"]),
        },
        "semantic_region_summary": tokens,
        "image_feature_summary": image,
        "frozen_feature_vector": features,
        "v5_heuristic_scores": scores,
    }
    assert_no_prewriteback_leakage(payload, context="Stage 9 v5 full sensor feature cache")
    return payload


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    v2_rows = load_rows(args.stage9_v2, args.max_rows)
    v31_index = load_index(args.stage9_v31)
    v4_index = load_index(args.stage9_v4)
    needed_samples = {str(row.get("sample_token") or "") for row in v2_rows if row.get("sample_token")}
    infos = load_info_subset(args.info_pkl, needed_samples)
    missing_after_primary = needed_samples - set(infos)
    if missing_after_primary:
        infos.update(load_info_subset(args.fallback_info_pkl, missing_after_primary))

    rows: list[dict[str, Any]] = []
    missing_v31 = 0
    missing_v4 = 0
    missing_info = 0
    for index, v2 in enumerate(v2_rows, start=1):
        candidate_id = str(v2.get("candidate_id") or "")
        sample_token = str(v2.get("sample_token") or "")
        v31 = v31_index.get(candidate_id)
        v4 = v4_index.get(candidate_id)
        info = infos.get(sample_token)
        if v31 is None:
            missing_v31 += 1
            continue
        if v4 is None:
            missing_v4 += 1
            continue
        if info is None:
            missing_info += 1
            continue
        try:
            rows.append(build_payload(v2, v31, v4, info, args.dataroot))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"row {index} {candidate_id}: {type(exc).__name__}: {exc}")
            if len(failures) >= 12:
                break
    written = write_jsonl(args.output, rows)
    feature_names = sorted((rows[0].get("frozen_feature_vector") or {}).keys()) if rows else []
    report = {
        "schema_version": "calibguard.stage9_v5_full_sensor_feature_cache_report.v1",
        "ready": written > 0 and not failures and missing_v31 == 0 and missing_v4 == 0 and missing_info == 0,
        "stage": "Stage 9 v5 Full-Sensor Pre-Writeback Evidence Feasibility",
        "claim_boundary": (
            "This generator creates a frozen pre-writeback feature cache only. It does not train with Stage 5 labels "
            "and does not read GT boxes, downstream detector outputs, downstream metrics, detector internals, or "
            "upstream scores."
        ),
        "inputs": {
            "stage9_v2": rel(args.stage9_v2),
            "stage9_v3_1": rel(args.stage9_v31),
            "stage9_v4": rel(args.stage9_v4),
            "info_pkl": str(args.info_pkl),
            "fallback_info_pkl": str(args.fallback_info_pkl),
        },
        "output": rel(args.output),
        "rows_requested": len(v2_rows),
        "rows_written": written,
        "unique_samples": len({row.get("sample_token") for row in rows}),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "missing_stage9_v3_1_rows": missing_v31,
        "missing_stage9_v4_rows": missing_v4,
        "missing_nuscenes_info_rows": missing_info,
        "full_sensor_components": [
            "image_region_statistics",
            "semantic_region_summary",
            "current_candidate_projection_pair_features",
            "front_view_raw_geometry",
            "multi_sweep_3d_occupancy_and_cluster_features",
        ],
        "state_marker": "audit_stage9_v5_full_sensor_pairwise_evidence",
        "failures": failures,
    }
    write_json(args.report, report)
    print(json.dumps({
        "ready": report["ready"],
        "rows_written": written,
        "unique_samples": report["unique_samples"],
        "feature_count": report["feature_count"],
        "failure_count": len(failures),
        "state_marker": report["state_marker"],
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    print(f"wrote {rel(args.report)}")
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
