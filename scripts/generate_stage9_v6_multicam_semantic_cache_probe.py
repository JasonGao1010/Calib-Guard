#!/usr/bin/env python3
"""Build the Stage 9 v6 non-front semantic-cache minimum loop.

This script intentionally stops at cache generation plus pre-writeback quality
signals. Stage 5 labels are used only to select audit cohorts, not to create
semantic features.
"""

from __future__ import annotations

import argparse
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
import generate_stage9_v5_2_dense_correspondence_tokens as v52_gen  # noqa: E402
import run_target_semantic_temporal_evidence as temporal  # noqa: E402
from calibguard.io import iter_jsonl, write_json, write_jsonl  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_ATTRIBUTION = ROOT / "outputs" / "stage9_v5_5_beneficial_visibility_attribution.json"
DEFAULT_ORDINARY = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe_report.json"

NON_FRONT_CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]

GROUP_CODES = v52_gen.GROUP_TO_CODE
SUPPORT_CODES = {GROUP_CODES["target"], GROUP_CODES["structure"]}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, default=DEFAULT_ATTRIBUTION)
    parser.add_argument("--ordinary-token-set", type=Path, default=DEFAULT_ORDINARY)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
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
    parser.add_argument("--disable-semantic-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--selection-mode",
        choices=("v5_5_missed_with_controls", "ordinary_all"),
        default="v5_5_missed_with_controls",
    )
    parser.add_argument("--max-missed-beneficial", type=int, default=0, help="0 means all v5.5 missed beneficial rows")
    parser.add_argument("--max-ordinary-rows", type=int, default=0, help="0 means all ordinary token-set rows")
    parser.add_argument("--control-per-label", type=int, default=32)
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--max-points-per-sweep", type=int, default=1600)
    parser.add_argument("--patch-radius-px", type=int, default=5)
    parser.add_argument("--cache-samples", type=int, default=4)
    parser.add_argument("--cache-images", type=int, default=8)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.50)
    parser.add_argument("--min-usable-projected-points", type=int, default=256)
    parser.add_argument("--min-support-projected-fraction", type=float, default=0.005)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def safe_fraction(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round_float(numerator / denominator)


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p75": None, "p90": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "p90": round_float(float(np.quantile(arr, 0.90))),
    }


def load_stage5_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    if not path.exists():
        return labels
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        label = str(row.get("stage5_primary_effect_label") or "")
        if candidate_id and label:
            labels[candidate_id] = label
    return labels


def select_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    failures: list[str] = []
    stage5_labels = load_stage5_labels(args.stage5_labels)
    if args.selection_mode == "ordinary_all":
        selected: list[dict[str, Any]] = []
        if not args.ordinary_token_set.exists():
            failures.append(f"ordinary token-set is missing: {rel(args.ordinary_token_set)}")
        else:
            for row in iter_jsonl(args.ordinary_token_set):
                candidate_id = str(row.get("candidate_id") or "")
                sample_token = str(row.get("sample_token") or "")
                if not candidate_id or not sample_token:
                    continue
                label = stage5_labels.get(candidate_id, "missing")
                selected.append(
                    {
                        "candidate_id": candidate_id,
                        "sample_token": sample_token,
                        "cohort": f"ordinary_{label}",
                        "selection_label": label,
                        "selection_source": "ordinary_token_set_all_rows_no_label_filter",
                    }
                )
                if args.max_ordinary_rows and len(selected) >= args.max_ordinary_rows:
                    break
        if not selected:
            failures.append("no ordinary rows selected")
        selection = {
            "selection_mode": args.selection_mode,
            "ordinary_rows_selected": len(selected),
            "ordinary_token_set_rows_capped": bool(args.max_ordinary_rows),
            "ordinary_label_counts_for_audit": dict(Counter(row["selection_label"] for row in selected)),
            "stage5_labels_used_for_selection": False,
            "stage5_labels_attached_only_for_audit": True,
        }
        return selected, selection, failures

    attribution = read_json(args.attribution)
    if not attribution.get("ready"):
        failures.append(f"v5.5 attribution is not ready: {rel(args.attribution)}")

    missed: list[dict[str, Any]] = []
    for row in attribution.get("attribution_rows") or []:
        if row.get("group") != "missed_by_v5_v5_2_v5_4_R0_beneficial":
            continue
        missed.append(
            {
                "candidate_id": str(row.get("candidate_id") or ""),
                "sample_token": str(row.get("sample_token") or ""),
                "cohort": "missed_beneficial",
                "selection_label": "beneficial",
                "selection_source": "stage9_v5_5_missed_beneficial_attribution",
            }
        )
    if args.max_missed_beneficial:
        missed = missed[: args.max_missed_beneficial]

    excluded = {row["candidate_id"] for row in missed}
    controls: list[dict[str, Any]] = []
    control_counts = Counter()
    control_targets = {"harmful": "control_harmful", "no_risk_change": "control_no_risk_change"}
    if args.control_per_label > 0 and args.ordinary_token_set.exists():
        for row in iter_jsonl(args.ordinary_token_set):
            candidate_id = str(row.get("candidate_id") or "")
            if not candidate_id or candidate_id in excluded:
                continue
            label = stage5_labels.get(candidate_id)
            if label not in control_targets:
                continue
            if control_counts[label] >= args.control_per_label:
                continue
            controls.append(
                {
                    "candidate_id": candidate_id,
                    "sample_token": str(row.get("sample_token") or ""),
                    "cohort": control_targets[label],
                    "selection_label": label,
                    "selection_source": "stage5_label_used_only_for_control_selection",
                }
            )
            control_counts[label] += 1
            if all(control_counts[key] >= args.control_per_label for key in control_targets):
                break

    selected = [row for row in missed + controls if row.get("candidate_id") and row.get("sample_token")]
    selection = {
        "selection_mode": args.selection_mode,
        "missed_beneficial_rows": len(missed),
        "control_rows": len(controls),
        "control_counts": dict(control_counts),
        "rows_selected": len(selected),
        "stage5_labels_used_only_for_control_selection": True,
    }
    if not missed:
        failures.append("no missed beneficial rows selected")
    if args.control_per_label > 0 and len(controls) < 2 * args.control_per_label:
        failures.append(
            f"control rows incomplete: requested {2 * args.control_per_label}, selected {len(controls)}"
        )
    return selected, selection, failures


def matrix_from_cam(cam: dict[str, Any]) -> np.ndarray:
    rotation = np.asarray(cam.get("sensor2lidar_rotation"), dtype=np.float64)
    translation = np.asarray(cam.get("sensor2lidar_translation"), dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("missing camera sensor2lidar transform")
    cam_to_lidar = np.eye(4, dtype=np.float64)
    cam_to_lidar[:3, :3] = rotation
    cam_to_lidar[:3, 3] = translation
    return np.linalg.inv(cam_to_lidar)


def intrinsic_from_cam(cam: dict[str, Any]) -> np.ndarray:
    intrinsic = np.asarray(cam.get("camera_intrinsics"), dtype=np.float64)
    if intrinsic.shape != (3, 3):
        raise ValueError("missing camera intrinsic")
    return intrinsic


def open_image_shape(path: Path) -> tuple[int, int, bool, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        return int(height), int(width), True, None
    except Exception as exc:  # noqa: BLE001
        return 0, 0, False, f"{type(exc).__name__}: {exc}"


def connected_component_summary(mask: np.ndarray) -> dict[str, Any]:
    mask_u8 = np.asarray(mask, dtype=np.uint8)
    pixel_count = int(mask_u8.sum())
    if pixel_count == 0:
        return {
            "pixel_count": 0,
            "component_count": 0,
            "largest_component_pixels": 0,
            "largest_component_fraction": None,
        }
    try:
        import cv2

        count, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        sizes = stats[1:, cv2.CC_STAT_AREA] if count > 1 else np.asarray([], dtype=np.int64)
    except Exception:  # noqa: BLE001
        sizes = np.asarray([pixel_count], dtype=np.int64)
    largest = int(np.max(sizes)) if len(sizes) else pixel_count
    return {
        "pixel_count": pixel_count,
        "component_count": int(len(sizes)) if len(sizes) else 1,
        "largest_component_pixels": largest,
        "largest_component_fraction": round_float(largest / max(1, pixel_count)),
    }


def semantic_quality(
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    group_codes = v52_gen.group_lookup_array(class_map, id_to_name)
    pixel_total = int(group_codes.size)
    target = group_codes == GROUP_CODES["target"]
    structure = group_codes == GROUP_CODES["structure"]
    free_space = group_codes == GROUP_CODES["free_space"]
    uncertain = group_codes == GROUP_CODES["uncertain"]
    support = target | structure
    quality = {
        "image_pixels": pixel_total,
        "target_coverage": round_float(float(np.mean(target)) if pixel_total else 0.0),
        "structure_coverage": round_float(float(np.mean(structure)) if pixel_total else 0.0),
        "support_coverage": round_float(float(np.mean(support)) if pixel_total else 0.0),
        "free_space_coverage": round_float(float(np.mean(free_space)) if pixel_total else 0.0),
        "uncertain_coverage": round_float(float(np.mean(uncertain)) if pixel_total else 0.0),
        "low_confidence_ratio": round_float(
            float(np.mean(confidence_map < args.low_confidence_threshold)) if confidence_map.size else 1.0
        ),
        "confidence_mean": round_float(float(np.mean(confidence_map)) if confidence_map.size else 0.0),
        "components": {
            "target": connected_component_summary(target),
            "structure": connected_component_summary(structure),
            "support": connected_component_summary(support),
        },
    }
    return group_codes, quality


def rate(values: np.ndarray) -> float | None:
    if len(values) == 0:
        return None
    return round_float(float(np.mean(values)))


def projected_semantic_rates(
    pixels: np.ndarray,
    group_codes: np.ndarray,
    confidence_map: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    groups = v52_gen.pixel_lookup(group_codes, pixels, default=GROUP_CODES["uncertain"]).astype(np.int16)
    confidence = v52_gen.pixel_lookup(confidence_map, pixels, default=0.0)
    return {
        "points": int(len(pixels)),
        "target_fraction": rate(groups == GROUP_CODES["target"]),
        "structure_fraction": rate(groups == GROUP_CODES["structure"]),
        "support_fraction": rate(np.isin(groups, list(SUPPORT_CODES))),
        "free_space_fraction": rate(groups == GROUP_CODES["free_space"]),
        "uncertain_fraction": rate(groups == GROUP_CODES["uncertain"]),
        "low_confidence_fraction": rate(confidence < args.low_confidence_threshold),
        "confidence_mean": round_float(float(np.mean(confidence)) if len(confidence) else 0.0),
    }


def build_camera_row(
    selected_row: dict[str, Any],
    candidate: dict[str, Any],
    sample: dict[str, Any],
    camera_name: str,
    segmenter: temporal.SemanticSegmenter,
    args: argparse.Namespace,
    sample_cache: OrderedDict[str, dict[str, Any]],
) -> dict[str, Any]:
    cams = sample.get("cams") or {}
    cam = cams.get(camera_name) or {}
    if not cam:
        raise ValueError(f"missing {camera_name} camera info")

    image_path = args.dataroot / str(cam.get("data_path") or "")
    height, width, readable, image_error = open_image_shape(image_path)
    if not readable:
        return {
            "schema_version": "calibguard.stage9_v6_multicam_semantic_cache_probe.v1",
            "candidate_id": selected_row["candidate_id"],
            "sample_token": selected_row["sample_token"],
            "cohort": selected_row["cohort"],
            "selection_label": selected_row["selection_label"],
            "selection_source": selected_row["selection_source"],
            "camera": camera_name,
            "image_path": str(image_path),
            "image_readable": False,
            "image_error": image_error,
            "cache_ready": False,
            "projection_aligned": False,
            "usable_projected_semantics": False,
        }

    cache_path = temporal.semantic_cache_path(image_path, segmenter.model_id, args.semantic_cache_dir)
    cache_existed_before = cache_path.exists()
    class_map, confidence_map = temporal.segment_image(image_path, segmenter, args)
    cache_ready = bool(cache_path.exists()) if not args.disable_semantic_cache else class_map.size > 0
    group_codes, quality = semantic_quality(class_map, confidence_map, segmenter.id_to_name, args)

    points_blob = v52_gen.load_multisweep_cached(selected_row["sample_token"], sample, args, sample_cache)
    points = points_blob["points"]
    current_front = v4_gen.matrix(candidate["current_extrinsic"])
    candidate_front = v4_gen.matrix(candidate["candidate_extrinsic"])
    lidar_delta = np.linalg.inv(current_front) @ candidate_front
    current_extrinsic = matrix_from_cam(cam)
    candidate_extrinsic = current_extrinsic @ lidar_delta
    intrinsic = intrinsic_from_cam(cam)
    image_shape = (height, width)
    cur_idx, cur_pixels, _ = v52_gen.project_with_depth(points, current_extrinsic, intrinsic, image_shape)
    cand_idx, cand_pixels, _ = v52_gen.project_with_depth(points, candidate_extrinsic, intrinsic, image_shape)
    shared, cur_pos, cand_pos = np.intersect1d(cur_idx, cand_idx, assume_unique=True, return_indices=True)
    cur_shared_pixels = cur_pixels[cur_pos] if len(shared) else np.empty((0, 2), dtype=np.float64)
    cand_shared_pixels = cand_pixels[cand_pos] if len(shared) else np.empty((0, 2), dtype=np.float64)

    current_rates = projected_semantic_rates(cur_pixels, group_codes, confidence_map, args)
    candidate_rates = projected_semantic_rates(cand_pixels, group_codes, confidence_map, args)
    shared_current_rates = projected_semantic_rates(cur_shared_pixels, group_codes, confidence_map, args)
    shared_candidate_rates = projected_semantic_rates(cand_shared_pixels, group_codes, confidence_map, args)
    projection_aligned = bool(len(cand_idx) > 0 and len(cur_idx) > 0 and len(shared) > 0)
    support_fraction = shared_candidate_rates.get("support_fraction")
    usable = bool(
        cache_ready
        and projection_aligned
        and len(cand_idx) >= args.min_usable_projected_points
        and support_fraction is not None
        and float(support_fraction) >= args.min_support_projected_fraction
    )
    return {
        "schema_version": "calibguard.stage9_v6_multicam_semantic_cache_probe.v1",
        "candidate_id": selected_row["candidate_id"],
        "sample_token": selected_row["sample_token"],
        "cohort": selected_row["cohort"],
        "selection_label": selected_row["selection_label"],
        "selection_source": selected_row["selection_source"],
        "camera": camera_name,
        "image_path": str(image_path),
        "image_readable": True,
        "image_error": None,
        "image_shape": {"height": height, "width": width},
        "semantic_cache_path": str(cache_path),
        "cache_existed_before": bool(cache_existed_before),
        "cache_ready": bool(cache_ready),
        "projection_aligned": projection_aligned,
        "usable_projected_semantics": usable,
        "projection": {
            "total_points": int(len(points)),
            "used_sweeps": int(len(points_blob.get("paths") or [])),
            "current_projected_points": int(len(cur_idx)),
            "candidate_projected_points": int(len(cand_idx)),
            "shared_projected_points": int(len(shared)),
            "candidate_projected_fraction_of_points": round_float(len(cand_idx) / max(1, len(points))),
            "shared_projected_fraction_of_points": round_float(len(shared) / max(1, len(points))),
        },
        "semantic_quality": quality,
        "projected_semantics": {
            "current_all": current_rates,
            "candidate_all": candidate_rates,
            "shared_current": shared_current_rates,
            "shared_candidate": shared_candidate_rates,
        },
        "boundary": (
            "Non-front frozen semantic cache, raw nuScenes image, raw LiDAR, camera intrinsics, "
            "and current/candidate extrinsics only. Selection labels are cohort metadata for audit."
        ),
    }


def summarize(rows: list[dict[str, Any]], selected: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    expected = len(selected) * len(NON_FRONT_CAMERAS)
    by_cohort = Counter(str(row.get("cohort") or "") for row in rows)
    by_camera = Counter(str(row.get("camera") or "") for row in rows)
    cache_ready = sum(1 for row in rows if row.get("cache_ready"))
    readable = sum(1 for row in rows if row.get("image_readable"))
    aligned = sum(1 for row in rows if row.get("projection_aligned"))
    usable = sum(1 for row in rows if row.get("usable_projected_semantics"))
    created = sum(1 for row in rows if row.get("cache_ready") and not row.get("cache_existed_before"))

    row_groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        row_groups.setdefault(str(row.get("candidate_id") or ""), []).append(row)
    missed_ids = {row["candidate_id"] for row in selected if row["cohort"] == "missed_beneficial"}
    missed_any_cache = sum(1 for candidate_id in missed_ids if any(item.get("cache_ready") for item in row_groups.get(candidate_id, [])))
    missed_any_usable = sum(
        1 for candidate_id in missed_ids if any(item.get("usable_projected_semantics") for item in row_groups.get(candidate_id, []))
    )
    camera_support = {}
    for camera in NON_FRONT_CAMERAS:
        cam_rows = [row for row in rows if row.get("camera") == camera]
        camera_support[camera] = {
            "rows": len(cam_rows),
            "cache_ready_fraction": safe_fraction(sum(1 for row in cam_rows if row.get("cache_ready")), len(cam_rows)),
            "projection_aligned_fraction": safe_fraction(sum(1 for row in cam_rows if row.get("projection_aligned")), len(cam_rows)),
            "usable_fraction": safe_fraction(sum(1 for row in cam_rows if row.get("usable_projected_semantics")), len(cam_rows)),
            "candidate_projected_points": value_stats(
                [float(((row.get("projection") or {}).get("candidate_projected_points") or 0.0)) for row in cam_rows]
            ),
            "support_projected_fraction": value_stats(
                [
                    float((((row.get("projected_semantics") or {}).get("shared_candidate") or {}).get("support_fraction") or 0.0))
                    for row in cam_rows
                    if (((row.get("projected_semantics") or {}).get("shared_candidate") or {}).get("support_fraction") is not None)
                ]
            ),
        }

    return {
        "expected_camera_rows": expected,
        "camera_rows_written": len(rows),
        "cohort_counts": dict(by_cohort),
        "camera_counts": dict(by_camera),
        "unique_candidates": len(row_groups),
        "unique_samples": len({row.get("sample_token") for row in rows}),
        "image_readable_fraction": safe_fraction(readable, expected),
        "cache_ready_fraction": safe_fraction(cache_ready, expected),
        "cache_created_rows": created,
        "projection_aligned_fraction": safe_fraction(aligned, expected),
        "usable_projected_semantics_fraction": safe_fraction(usable, expected),
        "missed_beneficial_rows": len(missed_ids),
        "missed_beneficial_any_non_front_cache_fraction": safe_fraction(missed_any_cache, len(missed_ids)),
        "missed_beneficial_any_usable_non_front_semantics_fraction": safe_fraction(missed_any_usable, len(missed_ids)),
        "camera_support": camera_support,
        "thresholds": {
            "low_confidence_threshold": args.low_confidence_threshold,
            "min_usable_projected_points": args.min_usable_projected_points,
            "min_support_projected_fraction": args.min_support_projected_fraction,
        },
    }


def main() -> None:
    args = parse_args()
    selected, selection, failures = select_rows(args)
    needed_ids = {row["candidate_id"] for row in selected}
    needed_samples = {row["sample_token"] for row in selected}
    candidates = v4_gen.load_candidate_map(args.candidates, needed_ids)
    infos = v4_gen.load_info_subset(args.info_pkl, needed_samples)
    missing_after_primary = needed_samples - set(infos)
    if missing_after_primary:
        infos.update(v4_gen.load_info_subset(args.fallback_info_pkl, missing_after_primary))
    missing_candidates = sorted(needed_ids - set(candidates))
    missing_infos = sorted(needed_samples - set(infos))
    if missing_candidates:
        failures.append(f"missing candidate rows: {missing_candidates[:5]}")
    if missing_infos:
        failures.append(f"missing nuScenes info rows: {missing_infos[:5]}")
    if not temporal.semantic_model_dir_ready(args.semantic_model_dir):
        failures.append(f"semantic model dir is not ready: {args.semantic_model_dir}")

    rows: list[dict[str, Any]] = []
    if not failures:
        segmenter = temporal.build_segmenter(args)
        sample_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for index, selected_row in enumerate(selected, start=1):
            candidate = candidates.get(selected_row["candidate_id"])
            sample = infos.get(selected_row["sample_token"])
            if candidate is None or sample is None:
                continue
            for camera_name in NON_FRONT_CAMERAS:
                try:
                    rows.append(build_camera_row(selected_row, candidate, sample, camera_name, segmenter, args, sample_cache))
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        f"row {index} {selected_row['candidate_id']} {camera_name}: {type(exc).__name__}: {exc}"
                    )
                    if len(failures) >= 12:
                        break
            if len(failures) >= 12:
                break

    written = write_jsonl(args.output, rows)
    summary = summarize(rows, selected, args)
    expected = summary["expected_camera_rows"]
    ready = (
        written == expected
        and not failures
        and summary.get("image_readable_fraction") == 1.0
        and summary.get("cache_ready_fraction") == 1.0
        and (summary.get("projection_aligned_fraction") or 0.0) >= 0.95
    )
    report = {
        "schema_version": "calibguard.stage9_v6_multicam_semantic_cache_probe_report.v1",
        "ready": bool(ready),
        "stage": "Stage 9 v6 Non-front Semantic Cache Minimum Loop",
        "claim_boundary": (
            "This is a cache and pre-writeback observability probe. It does not claim multicam semantic evidence "
            "is beneficial-effective, and it does not start Stage 10 or DeepSets."
        ),
        "inputs": {
            "attribution": rel(args.attribution),
            "ordinary_token_set": rel(args.ordinary_token_set),
            "stage5_labels": rel(args.stage5_labels),
            "stage5_labels_used_only_for_control_selection": True,
            "candidates": str(args.candidates),
            "info_pkl": str(args.info_pkl),
            "fallback_info_pkl": str(args.fallback_info_pkl),
            "semantic_cache_dir": str(args.semantic_cache_dir),
            "semantic_model_source": v52_gen.model_source(args),
        },
        "outputs": {
            "camera_rows": rel(args.output),
            "report": rel(args.report),
        },
        "selection": selection,
        "non_front_cameras": NON_FRONT_CAMERAS,
        "summary": summary,
        "failure_count": len(failures),
        "failures": failures,
        "stage10_unblocked": False,
        "deepsets_started": False,
        "state_marker": (
            "audit_stage9_v6_multicam_semantic_cache_quality"
            if ready
            else "repair_stage9_v6_multicam_semantic_cache_minimum_loop"
        ),
    }
    write_json(args.report, report)


if __name__ == "__main__":
    main()
