#!/usr/bin/env python3
"""Generate Stage 9 v4 multi-sweep 3D occupancy evidence.

This is a pre-writeback evidence dump. It reads frozen Stage 9 v2 ordinary
rows, BEVCalib current/candidate extrinsics, nuScenes 10-sweep info files, and
raw LiDAR sweeps. It does not read Stage 5 labels, GT boxes, downstream metrics,
detector outputs, detector internals, or upstream confidence scores.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter, OrderedDict, deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_SOURCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048_report.json"

TARGET_GROUPS = {"target_object"}
STRUCTURE_GROUPS = {"target_adjacent_geometry"}
FREE_SPACE_GROUPS = {"background_low_value"}
IMAGE_SHAPE_DEFAULT = (900, 1600)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-evidence", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--info-pkl", type=Path, default=DEFAULT_INFO)
    parser.add_argument("--fallback-info-pkl", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all source rows")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--max-points-per-sweep", type=int, default=1600)
    parser.add_argument("--cell-size-m", type=float, default=0.55)
    parser.add_argument("--cache-samples", type=int, default=4)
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


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def safe_mean(values: list[float] | np.ndarray, default: float = 0.0) -> float:
    if len(values) == 0:
        return default
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def safe_std(values: list[float] | np.ndarray, default: float = 0.0) -> float:
    if len(values) <= 1:
        return default
    return float(np.std(np.asarray(values, dtype=np.float64)))


def matrix(value: Any) -> np.ndarray:
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"expected 4x4 matrix, got {mat.shape}")
    return mat


def load_source_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, row in iter_jsonl(path):
        if max_rows and len(rows) >= max_rows:
            break
        rows.append(row)
    return rows


def load_candidate_map(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in needed:
            found[candidate_id] = row
            if len(found) == len(needed):
                break
    return found


def load_info_subset(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    if not path.exists() or not needed:
        return {}
    payload = pickle.loads(path.read_bytes())
    infos = payload.get("infos", payload) if isinstance(payload, dict) else payload
    result: dict[str, dict[str, Any]] = {}
    for info in infos:
        token = str(info.get("token") or "")
        if token in needed:
            result[token] = info
            if len(result) == len(needed):
                break
    return result


def read_points(path: Path, max_points: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    feature_dim = 5 if raw.size % 5 == 0 else 4
    points = raw.reshape(-1, feature_dim)[:, :3].astype(np.float64)
    if max_points > 0 and len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
    return points


def transform_points(points: np.ndarray, transform: Any) -> np.ndarray:
    if transform is None or len(points) == 0:
        return points
    mat = np.asarray(transform, dtype=np.float64)
    if mat.shape != (4, 4):
        return points
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    return (mat @ homogeneous.T).T[:, :3]


def load_multisweep_points(
    info: dict[str, Any],
    dataroot: Path,
    *,
    max_sweeps: int,
    max_points_per_sweep: int,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = [
        {"lidar_path": info.get("lidar_path"), "transform_matrix": None, "time_lag": 0.0, "kind": "current"}
    ]
    for sweep in info.get("sweeps") or []:
        if len(entries) >= max_sweeps:
            break
        entries.append({**sweep, "kind": "sweep"})

    points_parts: list[np.ndarray] = []
    sweep_ids: list[np.ndarray] = []
    time_lags: list[np.ndarray] = []
    used_paths: list[str] = []
    seen: set[tuple[str, str]] = set()
    for sweep_index, entry in enumerate(entries):
        raw_path = str(entry.get("lidar_path") or "")
        if not raw_path:
            continue
        transform = entry.get("transform_matrix")
        key = (raw_path, "identity" if transform is None else f"sweep_{sweep_index}")
        if key in seen:
            continue
        seen.add(key)
        path = dataroot / raw_path
        if not path.exists():
            continue
        points = transform_points(read_points(path, max_points_per_sweep), transform)
        if len(points) == 0:
            continue
        time_lag = float(entry.get("time_lag") or 0.0)
        points_parts.append(points)
        sweep_ids.append(np.full((len(points),), len(points_parts) - 1, dtype=np.int16))
        time_lags.append(np.full((len(points),), time_lag, dtype=np.float64))
        used_paths.append(raw_path)
    if not points_parts:
        return {
            "points": np.empty((0, 3), dtype=np.float64),
            "sweep_ids": np.empty((0,), dtype=np.int16),
            "time_lags": np.empty((0,), dtype=np.float64),
            "paths": [],
        }
    return {
        "points": np.concatenate(points_parts, axis=0),
        "sweep_ids": np.concatenate(sweep_ids, axis=0),
        "time_lags": np.concatenate(time_lags, axis=0),
        "paths": used_paths,
    }


def project(points: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray, image_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.float64)
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    camera = (extrinsic @ homogeneous.T).T[:, :3]
    in_front = camera[:, 2] > 1e-6
    indices_front = np.flatnonzero(in_front)
    if len(indices_front) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.float64)
    camera_front = camera[indices_front]
    pixels_h = (intrinsic @ camera_front.T).T
    pixels = pixels_h[:, :2] / np.maximum(pixels_h[:, 2:3], 1e-6)
    height, width = image_shape
    in_image = (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    return indices_front[in_image].astype(np.int64), pixels[in_image]


def group_name(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    group = str(semantic.get("dominant_group") or "")
    if group in TARGET_GROUPS:
        return "target"
    if group in STRUCTURE_GROUPS:
        return "structure"
    if group in FREE_SPACE_GROUPS:
        return "free_space"
    return "weak"


def bbox_from_token(token: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = token.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    x, y, w, h = [float(value) for value in bbox]
    if w <= 0.0 or h <= 0.0:
        return None
    return (x, y, x + w, y + h)


def region_bboxes(row: dict[str, Any], image_shape: tuple[int, int]) -> dict[str, Any]:
    tokens = [token for token in row.get("top_local_tokens") or [] if isinstance(token, dict)]
    center_tokens = [token for token in tokens if int(token.get("frame_offset") or 0) == 0]
    use_tokens = center_tokens if center_tokens else tokens
    boxes: dict[str, list[tuple[float, float, float, float]]] = {"target": [], "structure": [], "free_space": []}
    for token in use_tokens:
        family = group_name(token)
        bbox = bbox_from_token(token)
        if family not in boxes or bbox is None:
            continue
        boxes[family].append(bbox)
    height, width = image_shape
    default_free_space_used = False
    if not boxes["free_space"]:
        boxes["free_space"].append((0.0, height * 0.62, float(width), float(height)))
        default_free_space_used = True
    if not boxes["target"] and boxes["structure"]:
        boxes["target"] = list(boxes["structure"][:4])
    return {
        "target": boxes["target"][:12],
        "structure": boxes["structure"][:12],
        "free_space": boxes["free_space"][:8],
        "center_frame_region_count": len(center_tokens),
        "all_temporal_region_count": len(tokens),
        "default_free_space_floor_band_used": default_free_space_used,
    }


def mask_from_bboxes(indices: np.ndarray, pixels: np.ndarray, total_points: int, bboxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    mask = np.zeros((total_points,), dtype=bool)
    if len(indices) == 0 or not bboxes:
        return mask
    local = np.zeros((len(indices),), dtype=bool)
    x = pixels[:, 0]
    y = pixels[:, 1]
    for x1, y1, x2, y2 in bboxes:
        local |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    mask[indices] = local
    return mask


def cell_counter(points: np.ndarray, cell_size: float) -> Counter[tuple[int, int, int]]:
    if len(points) == 0:
        return Counter()
    cells = np.floor(points / cell_size).astype(np.int32)
    return Counter(map(tuple, cells.tolist()))


def cell_set(points: np.ndarray, cell_size: float) -> set[tuple[int, int, int]]:
    return set(cell_counter(points, cell_size))


def jaccard(left: set[Any], right: set[Any]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / max(1, len(left | right))


def sweep_cell_sets(points: np.ndarray, sweep_ids: np.ndarray, cell_size: float) -> list[set[tuple[int, int, int]]]:
    result: list[set[tuple[int, int, int]]] = []
    for sweep_id in sorted(set(int(value) for value in sweep_ids.tolist())):
        mask = sweep_ids == sweep_id
        result.append(cell_set(points[mask], cell_size))
    return result


def pairwise_jaccard(sets: list[set[Any]]) -> float:
    valid = [item for item in sets if item]
    if len(valid) < 2:
        return 0.0
    values: list[float] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            values.append(jaccard(valid[i], valid[j]))
    return safe_mean(values)


def temporal_stability(points: np.ndarray, sweep_ids: np.ndarray, cell_size: float) -> dict[str, float]:
    sets = sweep_cell_sets(points, sweep_ids, cell_size)
    counts = [len(item) for item in sets]
    mean_count = safe_mean(counts)
    cv = safe_std(counts) / (mean_count + 1.0)
    overlap = pairwise_jaccard(sets)
    persistence = sum(1 for item in cell_counter(points, cell_size).values() if item >= 2) / max(
        1, len(cell_set(points, cell_size))
    )
    return {
        "mean_cells_per_sweep": mean_count,
        "cell_count_cv": cv,
        "pairwise_sweep_overlap": overlap,
        "persistent_cell_fraction": persistence,
        "score": clip01(0.45 * overlap + 0.35 * persistence + 0.20 * (1.0 - cv)),
    }


def connected_components_xy(cells: set[tuple[int, int, int]]) -> tuple[int, float]:
    xy = {(x, y) for x, y, _ in cells}
    if not xy:
        return 0, 0.0
    remaining = set(xy)
    sizes: list[int] = []
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while remaining:
        start = remaining.pop()
        queue = deque([start])
        size = 1
        while queue:
            x, y = queue.popleft()
            for dx, dy in neighbors:
                nxt = (x + dx, y + dy)
                if nxt in remaining:
                    remaining.remove(nxt)
                    queue.append(nxt)
                    size += 1
        sizes.append(size)
    return len(sizes), max(sizes) / max(1, sum(sizes))


def covariance_shape(points: np.ndarray) -> dict[str, float]:
    if len(points) < 4:
        return {"elongation": 1.0, "vertical_spread_m": 0.0, "horizontal_spread_m": 0.0, "compactness": 0.0}
    centered = points - np.mean(points, axis=0, keepdims=True)
    cov = np.cov(centered.T)
    eig = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-8))
    elongation = float(math.sqrt(eig[-1] / eig[0]))
    vertical = float(np.percentile(points[:, 2], 90) - np.percentile(points[:, 2], 10))
    horizontal = float(np.percentile(np.linalg.norm(points[:, :2] - np.mean(points[:, :2], axis=0), axis=1), 90))
    compactness = clip01(0.50 * (1.0 - min(elongation, 8.0) / 8.0) + 0.25 * (1.0 - min(vertical, 4.0) / 4.0) + 0.25 * (1.0 - min(horizontal, 8.0) / 8.0))
    return {
        "elongation": elongation,
        "vertical_spread_m": vertical,
        "horizontal_spread_m": horizontal,
        "compactness": compactness,
    }


def centroid_smear(points: np.ndarray, sweep_ids: np.ndarray) -> float:
    centroids: list[np.ndarray] = []
    for sweep_id in sorted(set(int(value) for value in sweep_ids.tolist())):
        mask = sweep_ids == sweep_id
        if int(mask.sum()) >= 3:
            centroids.append(np.mean(points[mask], axis=0))
    if len(centroids) < 2:
        return 0.0
    global_center = np.mean(np.vstack(centroids), axis=0)
    distances = [float(np.linalg.norm(center[:2] - global_center[:2])) for center in centroids]
    return clip01(safe_mean(distances) / 3.0)


def support_summary(points: np.ndarray, cells: set[tuple[int, int, int]]) -> dict[str, float]:
    density = len(points) / max(1, len(cells))
    component_count, largest_fraction = connected_components_xy(cells)
    shape = covariance_shape(points)
    fragmentation = clip01((component_count - 1) / 8.0)
    density_score = clip01(density / 7.0)
    compactness_score = clip01(
        0.36 * density_score
        + 0.28 * shape["compactness"]
        + 0.22 * largest_fraction
        + 0.14 * (1.0 - fragmentation)
    )
    return {
        "point_count": float(len(points)),
        "cell_count": float(len(cells)),
        "points_per_cell": density,
        "component_count": float(component_count),
        "largest_component_fraction": largest_fraction,
        "fragmentation_score": fragmentation,
        "density_score": density_score,
        "elongation": shape["elongation"],
        "vertical_spread_m": shape["vertical_spread_m"],
        "horizontal_spread_m": shape["horizontal_spread_m"],
        "compactness_score": compactness_score,
    }


def build_evidence(
    row: dict[str, Any],
    candidate: dict[str, Any],
    sample: dict[str, Any],
    *,
    cell_size: float,
    max_sweeps: int,
    max_points_per_sweep: int,
    dataroot: Path,
    sample_cache: OrderedDict[str, dict[str, Any]],
    cache_limit: int,
) -> dict[str, Any]:
    sample_token = str(row.get("sample_token") or "")
    if sample_token in sample_cache:
        cached = sample_cache.pop(sample_token)
        sample_cache[sample_token] = cached
    else:
        cached = load_multisweep_points(
            sample,
            dataroot,
            max_sweeps=max_sweeps,
            max_points_per_sweep=max_points_per_sweep,
        )
        sample_cache[sample_token] = cached
        while len(sample_cache) > cache_limit:
            sample_cache.popitem(last=False)

    points = cached["points"]
    sweep_ids = cached["sweep_ids"]
    time_lags = cached["time_lags"]
    cam = (sample.get("cams") or {}).get("CAM_FRONT") or {}
    intrinsic_payload = cam.get("camera_intrinsics")
    if intrinsic_payload is None:
        intrinsic_payload = sample.get("cam_intrinsic")
    intrinsic = np.asarray(intrinsic_payload, dtype=np.float64)
    if intrinsic.shape != (3, 3):
        raise ValueError(f"missing CAM_FRONT intrinsic for {sample_token}")
    image_path = dataroot / str(cam.get("data_path") or candidate.get("sample", {}).get("cam_front_path") or "")
    if image_path.exists():
        with Image.open(image_path) as image:
            image_shape = (int(image.size[1]), int(image.size[0]))
    else:
        image_shape = IMAGE_SHAPE_DEFAULT
    regions = region_bboxes(row, image_shape)

    current = matrix(candidate["current_extrinsic"])
    proposed = matrix(candidate["candidate_extrinsic"])
    cur_idx, cur_pixels = project(points, current, intrinsic, image_shape)
    cand_idx, cand_pixels = project(points, proposed, intrinsic, image_shape)
    total_points = len(points)
    cur_target = mask_from_bboxes(cur_idx, cur_pixels, total_points, regions["target"])
    cand_target = mask_from_bboxes(cand_idx, cand_pixels, total_points, regions["target"])
    cur_structure = mask_from_bboxes(cur_idx, cur_pixels, total_points, regions["structure"])
    cand_structure = mask_from_bboxes(cand_idx, cand_pixels, total_points, regions["structure"])
    cur_free = mask_from_bboxes(cur_idx, cur_pixels, total_points, regions["free_space"])
    cand_free = mask_from_bboxes(cand_idx, cand_pixels, total_points, regions["free_space"])

    cur_support_mask = cur_target | cur_structure
    cand_support_mask = cand_target | cand_structure
    cand_only_target = cand_target & ~cur_target
    cur_only_target = cur_target & ~cand_target
    cand_only_free = cand_free & ~cur_free

    cur_target_points = points[cur_target]
    cand_target_points = points[cand_target]
    cur_support_points = points[cur_support_mask]
    cand_support_points = points[cand_support_mask]
    cand_only_points = points[cand_only_target]
    cand_free_points = points[cand_free]
    cand_only_free_points = points[cand_only_free]

    cur_cells = cell_set(cur_support_points, cell_size)
    cand_cells = cell_set(cand_support_points, cell_size)
    cur_target_cells = cell_set(cur_target_points, cell_size)
    cand_target_cells = cell_set(cand_target_points, cell_size)
    cand_only_cells = cand_target_cells - cur_target_cells
    cand_free_cells = cell_set(cand_free_points, cell_size)
    cand_only_free_cells = cell_set(cand_only_free_points, cell_size)

    cur_stability = temporal_stability(cur_support_points, sweep_ids[cur_support_mask], cell_size)
    cand_stability = temporal_stability(cand_support_points, sweep_ids[cand_support_mask], cell_size)
    occupied_delta = (len(cand_cells) - len(cur_cells)) / max(1, len(cur_cells))
    target_delta = (len(cand_target_cells) - len(cur_target_cells)) / max(1, len(cur_target_cells))
    stability_delta = cand_stability["score"] - cur_stability["score"]
    overlap = jaccard(cur_cells, cand_cells)
    target_overlap = jaccard(cur_target_cells, cand_target_cells)
    occupied_delta_score = clip01(max(0.0, occupied_delta) / 0.60)
    stability_delta_score = clip01((stability_delta + 0.10) / 0.35)
    occupancy_score = clip01(
        0.30 * cand_stability["score"]
        + 0.22 * stability_delta_score
        + 0.20 * occupied_delta_score
        + 0.16 * target_overlap
        + 0.12 * overlap
    )

    cur_cluster = support_summary(cur_target_points, cur_target_cells)
    cand_cluster = support_summary(cand_target_points, cand_target_cells)
    density_gain = cand_cluster["points_per_cell"] - cur_cluster["points_per_cell"]
    density_gain_score = clip01((density_gain + 0.5) / 3.5)
    cluster_score = clip01(
        0.48 * cand_cluster["compactness_score"]
        + 0.24 * density_gain_score
        + 0.18 * cand_cluster["largest_component_fraction"]
        + 0.10 * (1.0 - cand_cluster["fragmentation_score"])
    )

    cand_only_counter = cell_counter(cand_only_points, cell_size)
    sparse_tail_fraction = sum(1 for count in cand_only_counter.values() if count <= 1) / max(1, len(cand_only_counter))
    cand_only_fraction = len(cand_only_cells) / max(1, len(cand_target_cells))
    cross_sweep_disagreement = 1.0 - cand_stability["score"]
    smear = centroid_smear(cand_target_points, sweep_ids[cand_target])
    ghost_score = clip01(
        0.34 * sparse_tail_fraction
        + 0.28 * cross_sweep_disagreement
        + 0.22 * smear
        + 0.16 * clip01(cand_only_fraction / 0.65)
    )

    free_counter = cell_counter(cand_only_free_points, cell_size)
    free_persistent = sum(1 for count in free_counter.values() if count >= 2) / max(1, len(free_counter))
    ground_free_fraction = float(np.mean(cand_only_free_points[:, 2] < -1.15)) if len(cand_only_free_points) else 0.0
    free_delta = (len(cand_only_free_cells)) / max(1, len(cand_free_cells | cell_set(points[cur_free], cell_size)))
    free_score = clip01(
        0.34 * clip01(free_delta / 0.50)
        + 0.26 * ground_free_fraction
        + 0.24 * free_persistent
        + 0.16 * regions["default_free_space_floor_band_used"]
    )

    target_loss_score = clip01(max(0.0, -target_delta) / 0.50)
    point_support = clip01(len(cand_target_points) / 180.0)
    sweep_support = len(set(int(v) for v in sweep_ids[cand_support_mask].tolist())) / max(1, len(set(sweep_ids.tolist())))
    uncertainty = clip01(
        0.34 * (1.0 - point_support)
        + 0.22 * (1.0 - sweep_support)
        + 0.20 * cand_cluster["fragmentation_score"]
        + 0.14 * abs(min(0.0, occupied_delta))
        + 0.10 * float(not bool(regions["target"]))
    )
    raw_positive = clip01(0.36 * occupancy_score + 0.34 * cluster_score + 0.18 * point_support + 0.12 * stability_delta_score)
    raw_hazard = clip01(0.40 * ghost_score + 0.34 * free_score + 0.18 * target_loss_score + 0.08 * uncertainty)
    raw_margin = raw_positive - raw_hazard - 0.22 * uncertainty
    stable_positive = clip01(0.44 * raw_positive + 0.28 * cand_stability["score"] + 0.18 * cluster_score - 0.24 * raw_hazard - 0.12 * uncertainty)

    payload = {
        "schema_version": "calibguard.stage9_v4_multisweep_3d_occupancy_evidence.v1",
        "evidence_version": "stage9_v4_multisweep_3d_occupancy.v1",
        "candidate_id": row.get("candidate_id"),
        "sample_token": sample_token,
        "split": row.get("split"),
        "source_evidence_version": row.get("evidence_version"),
        "source_boundary": (
            "pre-writeback Stage 9 v2 semantic regions, current/candidate extrinsics, nuScenes 10-sweep LiDAR "
            "and CAM_FRONT intrinsics only; no Stage 5 labels, GT boxes, downstream metrics, detector internals, "
            "or upstream confidence scores"
        ),
        "global_context": {
            "camera": "CAM_FRONT",
            "point_source": "nuScenes official 10-sweep LiDAR files",
            "region_source": "frozen Stage 9 v2 semantic connected-component boxes",
            "max_sweeps": max_sweeps,
            "used_sweeps": len(cached["paths"]),
            "max_points_per_sweep": max_points_per_sweep,
            "multi_sweep_point_count": int(len(points)),
            "cell_size_m": cell_size,
            "image_shape": {"height": image_shape[0], "width": image_shape[1]},
        },
        "region_context": {
            "target_box_count": len(regions["target"]),
            "structure_box_count": len(regions["structure"]),
            "free_space_box_count": len(regions["free_space"]),
            "center_frame_region_count": regions["center_frame_region_count"],
            "all_temporal_region_count": regions["all_temporal_region_count"],
            "default_free_space_floor_band_used": bool(regions["default_free_space_floor_band_used"]),
        },
        "observability_3d": {
            "projected_current_points": int(len(cur_idx)),
            "projected_candidate_points": int(len(cand_idx)),
            "current_target_points": int(len(cur_target_points)),
            "candidate_target_points": int(len(cand_target_points)),
            "candidate_support_sweeps": int(len(set(int(v) for v in sweep_ids[cand_support_mask].tolist()))),
            "time_lag_min": round(float(np.min(time_lags)) if len(time_lags) else 0.0, 6),
            "time_lag_max": round(float(np.max(time_lags)) if len(time_lags) else 0.0, 6),
        },
        "multi_sweep_occupancy_consistency": {
            "occupied_cell_overlap": round(overlap, 6),
            "target_cell_overlap": round(target_overlap, 6),
            "current_support_cell_count": int(len(cur_cells)),
            "candidate_support_cell_count": int(len(cand_cells)),
            "current_target_cell_count": int(len(cur_target_cells)),
            "candidate_target_cell_count": int(len(cand_target_cells)),
            "candidate_current_occupied_delta_ratio": round(occupied_delta, 6),
            "candidate_current_target_cell_delta_ratio": round(target_delta, 6),
            "current_temporal_stability_score": round(cur_stability["score"], 6),
            "candidate_temporal_stability_score": round(cand_stability["score"], 6),
            "candidate_current_temporal_stability_delta": round(stability_delta, 6),
            "candidate_temporal_cell_count_cv": round(cand_stability["cell_count_cv"], 6),
            "candidate_pairwise_sweep_overlap": round(cand_stability["pairwise_sweep_overlap"], 6),
            "candidate_persistent_cell_fraction": round(cand_stability["persistent_cell_fraction"], 6),
            "occupied_delta_score": round(occupied_delta_score, 6),
            "temporal_stability_delta_score": round(stability_delta_score, 6),
            "occupancy_consistency_score": round(occupancy_score, 6),
        },
        "cluster_compactness_3d": {
            "current": {key: round(value, 6) for key, value in cur_cluster.items()},
            "candidate": {key: round(value, 6) for key, value in cand_cluster.items()},
            "cluster_density_gain": round(density_gain, 6),
            "cluster_density_gain_score": round(density_gain_score, 6),
            "cluster_compactness_score": round(cluster_score, 6),
        },
        "ghost_smear_proxy_3d": {
            "candidate_only_target_cell_count": int(len(cand_only_cells)),
            "candidate_only_target_cell_fraction": round(cand_only_fraction, 6),
            "candidate_only_sparse_tail_fraction": round(sparse_tail_fraction, 6),
            "cross_sweep_disagreement": round(cross_sweep_disagreement, 6),
            "motion_smear_score": round(smear, 6),
            "ghost_smear_score": round(ghost_score, 6),
        },
        "free_space_violation_3d": {
            "candidate_free_space_cell_count": int(len(cand_free_cells)),
            "candidate_only_free_space_cell_count": int(len(cand_only_free_cells)),
            "candidate_only_free_space_delta": round(free_delta, 6),
            "ground_free_space_occupied_fraction": round(ground_free_fraction, 6),
            "persistent_free_space_violation_fraction": round(free_persistent, 6),
            "free_space_violation_score": round(free_score, 6),
        },
        "raw_3d_scores": {
            "raw_3d_positive_score": round(raw_positive, 6),
            "raw_3d_hazard_score": round(raw_hazard, 6),
            "raw_3d_uncertainty_score": round(uncertainty, 6),
            "raw_3d_safe_margin": round(raw_margin, 6),
            "occupancy_stable_positive_score": round(stable_positive, 6),
        },
    }
    assert_no_prewriteback_leakage(payload, context="Stage 9 v4 multi-sweep 3D occupancy evidence")
    return payload


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    source_rows = load_source_rows(args.source_evidence, args.max_rows)
    needed_ids = {str(row.get("candidate_id") or "") for row in source_rows if row.get("candidate_id")}
    needed_samples = {str(row.get("sample_token") or "") for row in source_rows if row.get("sample_token")}
    candidates = load_candidate_map(args.candidates, needed_ids)
    infos = load_info_subset(args.info_pkl, needed_samples)
    missing_after_primary = needed_samples - set(infos)
    if missing_after_primary:
        infos.update(load_info_subset(args.fallback_info_pkl, missing_after_primary))
    missing_candidates = sorted(needed_ids - set(candidates))
    missing_infos = sorted(needed_samples - set(infos))
    if missing_candidates:
        failures.append(f"missing candidate rows: {missing_candidates[:5]}")
    if missing_infos:
        failures.append(f"missing nuScenes info rows: {missing_infos[:5]}")

    rows: list[dict[str, Any]] = []
    sample_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for index, row in enumerate(source_rows, start=1):
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        candidate = candidates.get(candidate_id)
        sample = infos.get(sample_token)
        if candidate is None or sample is None:
            continue
        try:
            rows.append(
                build_evidence(
                    row,
                    candidate,
                    sample,
                    cell_size=args.cell_size_m,
                    max_sweeps=args.max_sweeps,
                    max_points_per_sweep=args.max_points_per_sweep,
                    dataroot=args.dataroot,
                    sample_cache=sample_cache,
                    cache_limit=max(1, args.cache_samples),
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"row {index} {candidate_id}: {type(exc).__name__}: {exc}")
            if len(failures) >= 12:
                break

    written = write_jsonl(args.output, rows)
    report = {
        "schema_version": "calibguard.stage9_v4_multisweep_3d_occupancy_evidence_report.v1",
        "ready": written > 0 and not failures and not missing_candidates and not missing_infos,
        "stage": "Stage 9 v4 Multi-Sweep 3D Occupancy Evidence Feasibility",
        "claim_boundary": (
            "This generator creates detector-agnostic pre-writeback 3D evidence from current/candidate extrinsics, "
            "frozen semantic regions, raw multi-sweep LiDAR, and camera intrinsics. It does not read Stage 5 labels, "
            "GT boxes, downstream results, detector internals, or upstream scores."
        ),
        "inputs": {
            "source_evidence": rel(args.source_evidence),
            "candidates": str(args.candidates),
            "info_pkl": str(args.info_pkl),
            "fallback_info_pkl": str(args.fallback_info_pkl),
        },
        "output": rel(args.output),
        "rows_requested": len(source_rows),
        "rows_written": written,
        "unique_samples": len(needed_samples),
        "max_sweeps": args.max_sweeps,
        "max_points_per_sweep": args.max_points_per_sweep,
        "cell_size_m": args.cell_size_m,
        "raw_evidence_families": [
            "multi_sweep_occupancy_consistency",
            "cluster_compactness_3d",
            "ghost_smear_proxy_3d",
            "free_space_violation_3d",
        ],
        "state_marker": "audit_stage9_v4_multisweep_3d_occupancy_evidence",
        "failures": failures,
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "rows_written": written,
                "unique_samples": len(needed_samples),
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
