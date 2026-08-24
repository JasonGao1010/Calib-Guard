#!/usr/bin/env python3
"""Prepare paired detector replays and measure their offline effect."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import numbers
import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from data import (
    Candidate,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    load_candidates,
    read_jsonl,
    validate_sha256,
)
from geometry import (
    openpcdet_camera_to_ego,
    openpcdet_lidar_to_camera,
    patch_openpcdet_camera,
    transform_sha256,
)


QUALITY_DEFINITION = "classwise_optimal_center_match_proxy_v1"
SUPPORTED_BOX_FRAME = "reference_lidar"
ACTIONS = {"keep_current", "write_candidate"}

# Positive allowlists for the official OpenPCDet nuScenes test-time info.
INFO_KEYS = {
    "token",
    "lidar_path",
    "sweeps",
    "cams",
    "ref_from_car",
    "car_from_global",
    "timestamp",
    "cam_front_path",
    "cam_intrinsic",
    "frame_id",
    "sample_idx",
}
CAMERA_KEYS = {
    "data_path",
    "type",
    "sample_data_token",
    "sensor2ego_translation",
    "sensor2ego_rotation",
    "ego2global_translation",
    "ego2global_rotation",
    "timestamp",
    "sensor2lidar_rotation",
    "sensor2lidar_translation",
    "camera_intrinsics",
    "cam_intrinsic",
}
SWEEP_KEYS = {
    "lidar_path",
    "data_path",
    "sample_data_token",
    "transform_matrix",
    "time_lag",
    "global_from_car",
    "car_from_current",
    "sensor2ego_translation",
    "sensor2ego_rotation",
    "ego2global_translation",
    "ego2global_rotation",
    "timestamp",
    "sensor2lidar_rotation",
    "sensor2lidar_translation",
}
ANNOTATION_NAMES = {
    "ann_info",
    "ann_infos",
    "annos",
    "annotations",
    "instances",
    "labels",
    "num_lidar_pts",
    "num_radar_pts",
    "valid_flag",
}
DETECTOR_FIELDS = (
    "detector_id",
    "detector_config_sha256",
    "detector_checkpoint_sha256",
    "class_map_id",
    "box_frame",
)


def _required_text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _paths_alias(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def _assert_distinct_paths(outputs: Iterable[Path], inputs: Iterable[Path]) -> None:
    output_paths = list(outputs)
    input_paths = list(inputs)
    for index, output in enumerate(output_paths):
        if any(_paths_alias(output, other) for other in output_paths[index + 1 :]):
            raise ValueError("output paths must be distinct")
        if any(_paths_alias(output, input_path) for input_path in input_paths):
            raise ValueError("an output path aliases an input path")


def annotation_paths(value: Any, prefix: str = "") -> list[str]:
    """Report common annotation containers independently of the allowlist."""
    paths: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key).lower()
            path = f"{prefix}.{key}" if prefix else str(key)
            if (
                name in ANNOTATION_NAMES
                or name.startswith("gt_")
                or "bbox" in name
                or name.endswith("_label_3d")
            ):
                paths.append(path)
            paths.extend(annotation_paths(item, path))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            paths.extend(annotation_paths(item, f"{prefix}[{index}]"))
    return paths


def clean_openpcdet_info(info: dict[str, Any]) -> dict[str, Any]:
    """Construct an annotation-free official OpenPCDet nuScenes info row."""
    if not isinstance(info, dict):
        raise ValueError("OpenPCDet info row must be an object")
    token = _required_text(info, "token")
    _required_text(info, "lidar_path")
    sweeps = info.get("sweeps")
    cams = info.get("cams")
    if not isinstance(sweeps, list):
        raise ValueError(f"OpenPCDet info {token} must contain a sweeps list")
    if not isinstance(cams, dict) or not cams:
        raise ValueError(f"OpenPCDet info {token} must contain camera records")

    clean = {
        key: copy.deepcopy(info[key])
        for key in INFO_KEYS - {"sweeps", "cams"}
        if key in info
    }
    clean["sweeps"] = [
        {key: copy.deepcopy(sweep[key]) for key in SWEEP_KEYS if key in sweep}
        for sweep in sweeps
        if isinstance(sweep, dict)
    ]
    if len(clean["sweeps"]) != len(sweeps):
        raise ValueError(f"OpenPCDet info {token} contains a malformed sweep")
    for sweep in clean["sweeps"]:
        missing = {"lidar_path", "transform_matrix", "time_lag"} - set(sweep)
        if missing:
            raise ValueError(
                f"OpenPCDet info {token} sweep is missing {sorted(missing)}"
            )
        _required_text(sweep, "lidar_path")
        time_lag = sweep["time_lag"]
        if (
            isinstance(time_lag, bool)
            or not isinstance(time_lag, numbers.Real)
            or not math.isfinite(float(time_lag))
            or float(time_lag) < 0.0
        ):
            raise ValueError(f"OpenPCDet info {token} sweep has invalid time_lag")
        transform = sweep["transform_matrix"]
        if transform is not None:
            matrix = np.asarray(transform, dtype=np.float64)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(
                    f"OpenPCDet info {token} sweep has invalid transform_matrix"
                )
    clean["cams"] = {}
    for camera, camera_info in cams.items():
        if (
            not isinstance(camera, str)
            or not camera
            or not isinstance(camera_info, dict)
        ):
            raise ValueError(f"OpenPCDet info {token} contains a malformed camera")
        clean["cams"][camera] = {
            key: copy.deepcopy(camera_info[key])
            for key in CAMERA_KEYS
            if key in camera_info
        }
        required = {
            "data_path",
            "sensor2ego_rotation",
            "sensor2ego_translation",
            "sensor2lidar_rotation",
            "sensor2lidar_translation",
            "camera_intrinsics",
            "sample_data_token",
            "timestamp",
        }
        missing = required - set(clean["cams"][camera])
        if missing:
            raise ValueError(f"OpenPCDet camera {camera} is missing {sorted(missing)}")
        _required_text(clean["cams"][camera], "data_path")
        _required_text(clean["cams"][camera], "sample_data_token")
        _camera_timestamp_us(clean["cams"][camera], token)
        openpcdet_camera_to_ego(clean["cams"][camera])
        openpcdet_lidar_to_camera(clean["cams"][camera])
        intrinsic = np.asarray(
            clean["cams"][camera]["camera_intrinsics"], dtype=np.float64
        )
        if (
            intrinsic.shape != (3, 3)
            or not np.isfinite(intrinsic).all()
            or not np.allclose(intrinsic[2], [0.0, 0.0, 1.0], atol=1e-8)
            or intrinsic[0, 0] <= 0.0
            or intrinsic[1, 1] <= 0.0
        ):
            raise ValueError(f"OpenPCDet camera {camera} has invalid intrinsics")
    residual = annotation_paths(clean)
    if residual:
        raise RuntimeError(f"annotation-free construction failed: {residual[:5]}")
    return clean


def _point_timestamp_us(info: dict[str, Any], sample_token: str) -> int:
    value = info.get("timestamp")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"OpenPCDet info has no numeric timestamp for {sample_token}")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"OpenPCDet timestamp is invalid for {sample_token}")
    return int(round(seconds * 1_000_000.0))


def _camera_timestamp_us(camera: dict[str, Any], sample_token: str) -> int:
    value = camera.get("timestamp")
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(
            f"OpenPCDet camera timestamp must be a positive integer for {sample_token}"
        )
    return int(value)


def _info_rows(path: Path) -> list[dict[str, Any]]:
    payload = pickle.loads(path.read_bytes())
    if isinstance(payload, dict):
        rows = payload.get("infos", payload.get("data_list"))
        if rows is None:
            raise ValueError(f"cannot find info rows in {path}")
    else:
        rows = payload
    if not isinstance(rows, (list, tuple)) or not all(
        isinstance(row, dict) for row in rows
    ):
        raise ValueError(f"OpenPCDet info payload is not a list of objects: {path}")
    return list(rows)


def _info_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in _info_rows(path):
        token = _required_text(row, "token")
        if token in index:
            raise ValueError(f"duplicate info token: {token}")
        index[token] = row
    return index


def _candidate_identity(candidate: Candidate, action: str) -> dict[str, Any]:
    if action not in ACTIONS:
        raise ValueError(f"invalid action: {action}")
    transform = (
        candidate.T_current if action == "keep_current" else candidate.T_candidate
    )
    return {
        "candidate_id": candidate.candidate_id,
        "sample_token": candidate.sample_token,
        "scene_id": candidate.scene_id,
        "camera": candidate.camera,
        "backend": candidate.backend,
        "split": candidate.split,
        "split_manifest_sha256": candidate.split_manifest_sha256,
        "sample_manifest_sha256": candidate.sample_manifest_sha256,
        "lidar_sample_data_token": candidate.lidar_sample_data_token,
        "camera_sample_data_token": candidate.camera_sample_data_token,
        "point_timestamp_us": candidate.point_timestamp_us,
        "image_timestamp_us": candidate.image_timestamp_us,
        "action": action,
        "replay_token": replay_token(candidate, action),
        "transform_semantics": candidate.transform_semantics,
        "transform_sha256": transform_sha256(transform),
    }


def replay_token(candidate: Candidate, action: str) -> str:
    """Return the arm-specific token propagated by OpenPCDet metadata."""
    if action not in ACTIONS:
        raise ValueError(f"invalid action: {action}")
    transform = (
        candidate.T_current if action == "keep_current" else candidate.T_candidate
    )
    payload = {
        "candidate_id": candidate.candidate_id,
        "sample_token": candidate.sample_token,
        "scene_id": candidate.scene_id,
        "camera": candidate.camera,
        "backend": candidate.backend,
        "split": candidate.split,
        "split_manifest_sha256": candidate.split_manifest_sha256,
        "sample_manifest_sha256": candidate.sample_manifest_sha256,
        "lidar_sample_data_token": candidate.lidar_sample_data_token,
        "camera_sample_data_token": candidate.camera_sample_data_token,
        "point_timestamp_us": candidate.point_timestamp_us,
        "image_timestamp_us": candidate.image_timestamp_us,
        "transform_semantics": candidate.transform_semantics,
        "action": action,
        "transform_sha256": transform_sha256(transform),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def prepare_replay_infos(
    candidates: Iterable[Candidate], infos: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create identical detector inputs that differ only in one candidate transform."""
    current_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        source = infos.get(candidate.sample_token)
        if source is None:
            raise ValueError(f"missing detector info for {candidate.sample_token}")
        clean = clean_openpcdet_info(source)
        if candidate.camera not in clean["cams"]:
            raise ValueError(
                f"camera {candidate.camera} is absent for {candidate.sample_token}"
            )
        camera_info = clean["cams"][candidate.camera]
        if camera_info["sample_data_token"] != candidate.camera_sample_data_token:
            raise ValueError(
                f"camera sample-data token mismatch for {candidate.candidate_id}"
            )
        if (
            _point_timestamp_us(clean, candidate.sample_token)
            != candidate.point_timestamp_us
        ):
            raise ValueError(f"point timestamp mismatch for {candidate.candidate_id}")
        if (
            _camera_timestamp_us(camera_info, candidate.sample_token)
            != candidate.image_timestamp_us
        ):
            raise ValueError(f"image timestamp mismatch for {candidate.candidate_id}")

        current = patch_openpcdet_camera(
            clean, candidate.T_current, camera=candidate.camera
        )
        proposed = patch_openpcdet_camera(
            clean, candidate.T_candidate, camera=candidate.camera
        )
        current.update(_candidate_identity(candidate, "keep_current"))
        proposed.update(_candidate_identity(candidate, "write_candidate"))
        # OpenPCDet propagates info['token'] as prediction metadata.token.
        current["token"] = current["replay_token"]
        proposed["token"] = proposed["replay_token"]

        current_recovered = openpcdet_lidar_to_camera(current["cams"][candidate.camera])
        candidate_recovered = openpcdet_lidar_to_camera(
            proposed["cams"][candidate.camera]
        )
        if not np.allclose(current_recovered, candidate.T_current, atol=1e-7):
            raise RuntimeError(
                f"current transform changed for {candidate.candidate_id}"
            )
        if not np.allclose(candidate_recovered, candidate.T_candidate, atol=1e-7):
            raise RuntimeError(
                f"candidate transform changed for {candidate.candidate_id}"
            )
        current_rows.append(current)
        candidate_rows.append(proposed)
    if not current_rows:
        raise ValueError("no replay candidates were supplied")
    return current_rows, candidate_rows


def read_prediction_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() in {".pkl", ".pickle"}:
        payload = pickle.loads(path.read_bytes())
        if isinstance(payload, dict):
            payload = payload.get("predictions", payload.get("det_annos"))
        if not isinstance(payload, (list, tuple)):
            raise ValueError(f"prediction pickle must contain a list: {path}")
        rows = list(payload)
    else:
        rows = list(read_jsonl(path))
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"prediction input is not a non-empty list of objects: {path}")
    return rows


def _prediction_replay_token(row: dict[str, Any]) -> str:
    direct = row.get("replay_token")
    direct = direct.strip() if isinstance(direct, str) else ""
    metadata = row.get("metadata")
    nested = metadata.get("token") if isinstance(metadata, dict) else None
    nested = nested.strip() if isinstance(nested, str) else ""
    if direct and nested and direct != nested:
        raise ValueError("prediction replay_token conflicts with metadata.token")
    token = direct or nested
    if not token:
        raise ValueError("prediction requires replay_token or metadata.token")
    return token


def _boxes(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        if array.shape == (0,):
            return np.empty((0, 7), dtype=np.float64)
        if array.ndim == 2 and array.shape[0] == 0 and array.shape[1] >= 3:
            return array
        raise ValueError(f"{name} has an invalid empty shape: {array.shape}")
    if array.ndim != 2 or array.shape[1] < 3:
        raise ValueError(f"{name} must have shape (N, >=3), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    return array


def _names(value: Any, *, count: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=object)
    if array.ndim != 1 or len(array) != count:
        raise ValueError(f"{name} must contain exactly one class per box")
    if any(not isinstance(item, str) or not item.strip() for item in array.tolist()):
        raise ValueError(f"{name} must contain non-empty strings")
    return np.asarray([item.strip() for item in array.tolist()], dtype=str)


def _prediction_arrays(
    row: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    canonical = {"boxes", "names", "scores"}
    openpcdet = {"boxes_lidar", "name", "score"}
    canonical_present = canonical & set(row)
    openpcdet_present = openpcdet & set(row)
    if canonical_present and openpcdet_present:
        raise ValueError("prediction mixes canonical and OpenPCDet box fields")
    if canonical_present == canonical:
        box_key, name_key, score_key = "boxes", "names", "scores"
    elif openpcdet_present == openpcdet:
        box_key, name_key, score_key = "boxes_lidar", "name", "score"
    else:
        raise ValueError(
            "prediction must contain exactly boxes/names/scores or "
            "boxes_lidar/name/score"
        )
    boxes = _boxes(row[box_key], name="prediction boxes")
    names = _names(row[name_key], count=len(boxes), name="prediction names")
    scores = np.asarray(row[score_key], dtype=np.float64)
    if scores.ndim != 1 or len(scores) != len(boxes):
        raise ValueError("prediction scores must contain exactly one value per box")
    if not np.isfinite(scores).all():
        raise ValueError("prediction scores contain a non-finite value")
    return boxes, names, scores


def adapt_predictions(
    candidates: Iterable[Candidate],
    rows: Iterable[dict[str, Any]],
    *,
    action: str,
    detector_id: str,
    detector_config_sha256: str,
    detector_checkpoint_sha256: str,
    class_map_id: str,
    box_frame: str,
    run_id: str,
) -> list[dict[str, Any]]:
    """Bind native predictions to replay identities and normalize their fields."""
    if action not in ACTIONS:
        raise ValueError(f"invalid action: {action}")
    if box_frame != SUPPORTED_BOX_FRAME:
        raise ValueError(f"unsupported prediction box frame: {box_frame}")
    detector_id = detector_id.strip()
    class_map_id = class_map_id.strip()
    run_id = run_id.strip()
    if not detector_id or not class_map_id or not run_id:
        raise ValueError("detector_id, class_map_id, and run_id must be non-empty")
    config_hash = validate_sha256(detector_config_sha256, name="detector_config_sha256")
    checkpoint_hash = validate_sha256(
        detector_checkpoint_sha256, name="detector_checkpoint_sha256"
    )

    candidate_list = list(candidates)
    by_replay = {
        replay_token(candidate, action): candidate for candidate in candidate_list
    }
    if len(by_replay) != len(candidate_list):
        raise ValueError("candidate replay identities are not unique")
    raw: dict[str, dict[str, Any]] = {}
    for row in rows:
        token = _prediction_replay_token(row)
        if token in raw:
            raise ValueError(f"duplicate prediction replay_token: {token}")
        raw[token] = row
    if set(raw) != set(by_replay):
        raise ValueError("prediction replay identities do not match candidates exactly")

    normalized: list[dict[str, Any]] = []
    for candidate in candidate_list:
        row = raw[replay_token(candidate, action)]
        expected = _candidate_identity(candidate, action)
        for key, value in expected.items():
            if key in row and row[key] != value:
                raise ValueError(
                    f"prediction {key} mismatch for {candidate.candidate_id}"
                )
        boxes, names, scores = _prediction_arrays(row)
        normalized.append(
            {
                **expected,
                "detector_id": detector_id,
                "detector_config_sha256": config_hash,
                "detector_checkpoint_sha256": checkpoint_hash,
                "class_map_id": class_map_id,
                "box_frame": box_frame,
                "run_id": run_id,
                "boxes": boxes.tolist(),
                "names": names.tolist(),
                "scores": scores.tolist(),
            }
        )
    return normalized


def _ground_truth_arrays(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    canonical = {"boxes", "names"}
    openpcdet = {"gt_boxes", "gt_names"}
    canonical_present = canonical & set(row)
    openpcdet_present = openpcdet & set(row)
    if canonical_present and openpcdet_present:
        raise ValueError("ground truth mixes canonical and OpenPCDet box fields")
    if canonical_present == canonical:
        box_key, name_key = "boxes", "names"
    elif openpcdet_present == openpcdet:
        box_key, name_key = "gt_boxes", "gt_names"
    else:
        raise ValueError("ground truth requires boxes/names or gt_boxes/gt_names")
    boxes = _boxes(row[box_key], name="ground-truth boxes")
    names = _names(row[name_key], count=len(boxes), name="ground-truth names")
    return boxes, names


def _quality_parameters(
    max_distance_m: float,
    score_threshold: float,
    false_positive_weight: float,
) -> None:
    values = np.asarray(
        [max_distance_m, score_threshold, false_positive_weight], dtype=np.float64
    )
    if not np.isfinite(values).all():
        raise ValueError("quality parameters must be finite")
    if max_distance_m <= 0.0:
        raise ValueError("max_distance_m must be positive")
    if score_threshold < 0.0:
        raise ValueError("score_threshold must be non-negative")
    if false_positive_weight < 0.0:
        raise ValueError("false_positive_weight must be non-negative")


def detection_quality(
    ground_truth: dict[str, Any],
    prediction: dict[str, Any],
    *,
    max_distance_m: float,
    score_threshold: float,
    false_positive_weight: float,
) -> dict[str, Any]:
    """Compute an order-invariant, detector-specific sample quality proxy."""
    _quality_parameters(max_distance_m, score_threshold, false_positive_weight)
    gt_boxes, gt_names = _ground_truth_arrays(ground_truth)
    pred_boxes, pred_names, pred_scores = _prediction_arrays(prediction)
    selected = pred_scores >= score_threshold
    pred_boxes = pred_boxes[selected]
    pred_names = pred_names[selected]
    gt_count, pred_count = len(gt_boxes), len(pred_boxes)

    matched_distances: list[float] = []
    if gt_count and pred_count:
        # One invalid edge costs more than every valid edge combined. This makes
        # matching maximize valid cardinality before minimizing center distance.
        large = (min(gt_count, pred_count) + 1) * max_distance_m + 1.0
        cost = np.full((gt_count, pred_count), large, dtype=np.float64)
        for gt_index in range(gt_count):
            same_class = pred_names == gt_names[gt_index]
            if np.any(same_class):
                distances = np.linalg.norm(
                    pred_boxes[same_class, :3] - gt_boxes[gt_index, :3], axis=1
                )
                cost[gt_index, np.flatnonzero(same_class)] = np.where(
                    distances <= max_distance_m, distances, large
                )
        rows, columns = linear_sum_assignment(cost)
        matched_distances = [
            float(cost[row, column])
            for row, column in zip(rows, columns, strict=True)
            if cost[row, column] <= max_distance_m
        ]

    matched = len(matched_distances)
    misses = gt_count - matched
    false_positives = pred_count - matched
    localization_credit = sum(
        max(0.0, 1.0 - distance / max_distance_m) for distance in matched_distances
    )
    quality = (localization_credit - false_positive_weight * false_positives) / max(
        1, gt_count
    )
    return {
        "quality": float(quality),
        "gt_count": int(gt_count),
        "prediction_count": int(pred_count),
        "matched": int(matched),
        "misses": int(misses),
        "false_positives": int(false_positives),
        "mean_matched_distance_m": (
            float(np.mean(matched_distances)) if matched_distances else None
        ),
    }


def effect_label(raw_effect: float, margin: float) -> str:
    if not np.isfinite([raw_effect, margin]).all() or margin < 0.0:
        raise ValueError(
            "effect and margin must be finite; margin must be non-negative"
        )
    if raw_effect > margin:
        return "beneficial"
    if raw_effect < -margin:
        return "harmful"
    return "no_reliable_effect"


def practical_effect(raw_effect: float, margin: float) -> float:
    return 0.0 if abs(raw_effect) <= margin else float(raw_effect)


def _unique_index(
    rows: Iterable[dict[str, Any]], key: str, *, source: str
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = _required_text(row, key)
        if identity in index:
            raise ValueError(f"duplicate {key} in {source}: {identity}")
        index[identity] = row
    if not index:
        raise ValueError(f"{source} is empty")
    return index


def _prediction_protocol(row: dict[str, Any]) -> dict[str, str]:
    protocol = {field: _required_text(row, field) for field in DETECTOR_FIELDS}
    validate_sha256(protocol["detector_config_sha256"], name="detector_config_sha256")
    validate_sha256(
        protocol["detector_checkpoint_sha256"], name="detector_checkpoint_sha256"
    )
    if protocol["box_frame"] != SUPPORTED_BOX_FRAME:
        raise ValueError(f"unsupported prediction box frame: {protocol['box_frame']}")
    return protocol


def _validate_prediction(
    candidate: Candidate,
    row: dict[str, Any],
    *,
    action: str,
    protocol: dict[str, str],
) -> None:
    expected = _candidate_identity(candidate, action)
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"prediction {key} mismatch for {candidate.candidate_id}")
    if _prediction_protocol(row) != protocol:
        raise ValueError("prediction detector protocols differ")
    _prediction_arrays(row)


def _effect_protocol(
    prediction_protocol: dict[str, str],
    *,
    ground_truth_box_frame: str,
    max_distance_m: float,
    score_threshold: float,
    false_positive_weight: float,
) -> dict[str, Any]:
    _quality_parameters(max_distance_m, score_threshold, false_positive_weight)
    if ground_truth_box_frame != prediction_protocol["box_frame"]:
        raise ValueError("prediction and ground-truth boxes use different frames")
    return {
        "quality_definition": QUALITY_DEFINITION,
        "max_distance_m": float(max_distance_m),
        "score_threshold": float(score_threshold),
        "false_positive_weight": float(false_positive_weight),
        "detector_id": prediction_protocol["detector_id"],
        "detector_config_sha256": prediction_protocol["detector_config_sha256"],
        "detector_checkpoint_sha256": prediction_protocol["detector_checkpoint_sha256"],
        "class_map_id": prediction_protocol["class_map_id"],
        "prediction_box_frame": prediction_protocol["box_frame"],
        "ground_truth_box_frame": ground_truth_box_frame,
    }


def build_effects(
    candidates: Iterable[Candidate],
    current_predictions: Iterable[dict[str, Any]],
    candidate_predictions: Iterable[dict[str, Any]],
    ground_truth_rows: Iterable[dict[str, Any]],
    *,
    margin: float,
    max_distance_m: float,
    score_threshold: float,
    false_positive_weight: float,
) -> list[dict[str, Any]]:
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("effect margin must be finite and non-negative")
    candidate_list = list(candidates)
    if not candidate_list:
        raise ValueError("effect construction has no candidates")
    required_ids = {candidate.candidate_id for candidate in candidate_list}
    required_samples = {candidate.sample_token for candidate in candidate_list}
    current = _unique_index(current_predictions, "candidate_id", source="current")
    proposed = _unique_index(candidate_predictions, "candidate_id", source="candidate")
    ground_truth = _unique_index(
        ground_truth_rows, "sample_token", source="ground truth"
    )
    if set(current) != required_ids:
        raise ValueError(
            "current predictions do not match candidate identities exactly"
        )
    if set(proposed) != required_ids:
        raise ValueError(
            "candidate predictions do not match candidate identities exactly"
        )
    if set(ground_truth) != required_samples:
        raise ValueError(
            "ground-truth sample identities do not match candidates exactly"
        )

    first_id = candidate_list[0].candidate_id
    prediction_protocol = _prediction_protocol(current[first_id])
    if _prediction_protocol(proposed[first_id]) != prediction_protocol:
        raise ValueError("current and candidate detector protocols differ")
    paired_run_ids = {
        _required_text(row, "run_id") for row in [*current.values(), *proposed.values()]
    }
    if len(paired_run_ids) != 1:
        raise ValueError("current and candidate predictions must share one run_id")
    class_map_id = prediction_protocol["class_map_id"]
    ground_truth_frames: set[str] = set()
    for sample_token, truth in ground_truth.items():
        if _required_text(truth, "class_map_id") != class_map_id:
            raise ValueError(f"ground-truth class map mismatch for {sample_token}")
        ground_truth_frames.add(_required_text(truth, "box_frame"))
        _ground_truth_arrays(truth)
    if len(ground_truth_frames) != 1:
        raise ValueError("ground-truth rows use different box frames")
    protocol = _effect_protocol(
        prediction_protocol,
        ground_truth_box_frame=next(iter(ground_truth_frames)),
        max_distance_m=max_distance_m,
        score_threshold=score_threshold,
        false_positive_weight=false_positive_weight,
    )

    effects: list[dict[str, Any]] = []
    for candidate in candidate_list:
        current_row = current[candidate.candidate_id]
        proposed_row = proposed[candidate.candidate_id]
        _validate_prediction(
            candidate,
            current_row,
            action="keep_current",
            protocol=prediction_protocol,
        )
        _validate_prediction(
            candidate,
            proposed_row,
            action="write_candidate",
            protocol=prediction_protocol,
        )
        truth = ground_truth[candidate.sample_token]
        current_quality = detection_quality(
            truth,
            current_row,
            max_distance_m=max_distance_m,
            score_threshold=score_threshold,
            false_positive_weight=false_positive_weight,
        )
        candidate_quality = detection_quality(
            truth,
            proposed_row,
            max_distance_m=max_distance_m,
            score_threshold=score_threshold,
            false_positive_weight=false_positive_weight,
        )
        raw_effect = float(candidate_quality["quality"] - current_quality["quality"])
        effects.append(
            {
                **_candidate_identity(candidate, "write_candidate"),
                "current_transform_sha256": transform_sha256(candidate.T_current),
                "candidate_transform_sha256": transform_sha256(candidate.T_candidate),
                "raw_effect": raw_effect,
                "practical_effect": practical_effect(raw_effect, margin),
                "effect_label": effect_label(raw_effect, margin),
                "effect_margin": float(margin),
                "effect_protocol": protocol,
                "paired_run_id": next(iter(paired_run_ids)),
                "current_quality": current_quality,
                "candidate_quality": candidate_quality,
                "offline_only": True,
            }
        )
    return effects


def repeated_inference_noise(
    candidates: Iterable[Candidate],
    ground_truth_rows: Iterable[dict[str, Any]],
    current_a: Iterable[dict[str, Any]],
    candidate_a: Iterable[dict[str, Any]],
    current_b: Iterable[dict[str, Any]],
    candidate_b: Iterable[dict[str, Any]],
    *,
    quantile: float,
    max_distance_m: float,
    score_threshold: float,
    false_positive_weight: float,
) -> dict[str, Any]:
    if not np.isfinite(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError("noise quantile must lie strictly between zero and one")
    candidate_list = list(candidates)
    if not candidate_list:
        raise ValueError("noise study has no candidates")
    splits = {candidate.split for candidate in candidate_list}
    if len(splits) != 1 or next(iter(splits)) not in {"train", "development"}:
        raise ValueError("noise study must use one train or development split")
    current_first = _unique_index(current_a, "candidate_id", source="current A")
    candidate_first = _unique_index(candidate_a, "candidate_id", source="candidate A")
    current_second = _unique_index(current_b, "candidate_id", source="current B")
    candidate_second = _unique_index(candidate_b, "candidate_id", source="candidate B")
    truth = _unique_index(ground_truth_rows, "sample_token", source="ground truth")
    required_ids = {candidate.candidate_id for candidate in candidate_list}
    required_samples = {candidate.sample_token for candidate in candidate_list}
    prediction_sets = (
        current_first,
        candidate_first,
        current_second,
        candidate_second,
    )
    if any(set(rows) != required_ids for rows in prediction_sets):
        raise ValueError("repeated prediction identities do not match candidates")
    if set(truth) != required_samples:
        raise ValueError("noise ground-truth identities do not match candidates")

    first_id = candidate_list[0].candidate_id
    prediction_protocol = _prediction_protocol(current_first[first_id])
    if any(
        _prediction_protocol(rows[first_id]) != prediction_protocol
        for rows in prediction_sets
    ):
        raise ValueError("repeated detector protocols differ")
    run_a = {
        _required_text(row, "run_id")
        for rows in (current_first, candidate_first)
        for row in rows.values()
    }
    run_b = {
        _required_text(row, "run_id")
        for rows in (current_second, candidate_second)
        for row in rows.values()
    }
    if len(run_a) != 1 or len(run_b) != 1 or run_a == run_b:
        raise ValueError("noise study requires two distinct paired run_id values")
    frames = {_required_text(row, "box_frame") for row in truth.values()}
    class_maps = {_required_text(row, "class_map_id") for row in truth.values()}
    if frames != {prediction_protocol["box_frame"]}:
        raise ValueError("noise prediction and ground-truth frames differ")
    if class_maps != {prediction_protocol["class_map_id"]}:
        raise ValueError("noise prediction and ground-truth class maps differ")
    protocol = _effect_protocol(
        prediction_protocol,
        ground_truth_box_frame=next(iter(frames)),
        max_distance_m=max_distance_m,
        score_threshold=score_threshold,
        false_positive_weight=false_positive_weight,
    )

    differences: list[float] = []
    for candidate in candidate_list:
        rows = (
            (current_first[candidate.candidate_id], "keep_current"),
            (candidate_first[candidate.candidate_id], "write_candidate"),
            (current_second[candidate.candidate_id], "keep_current"),
            (candidate_second[candidate.candidate_id], "write_candidate"),
        )
        for row, action in rows:
            _validate_prediction(
                candidate, row, action=action, protocol=prediction_protocol
            )
        ground_truth = truth[candidate.sample_token]
        qualities = [
            detection_quality(
                ground_truth,
                row,
                max_distance_m=max_distance_m,
                score_threshold=score_threshold,
                false_positive_weight=false_positive_weight,
            )["quality"]
            for row, _ in rows
        ]
        effect_a = float(qualities[1]) - float(qualities[0])
        effect_b = float(qualities[3]) - float(qualities[2])
        differences.append(abs(effect_b - effect_a))
    return {
        "rows": len(differences),
        "split": next(iter(splits)),
        "paired_run_ids": sorted([next(iter(run_a)), next(iter(run_b))]),
        "quantile": float(quantile),
        "absolute_paired_effect_difference_quantile": float(
            np.quantile(differences, quantile)
        ),
        "maximum_absolute_paired_effect_difference": float(max(differences)),
        "effect_protocol": protocol,
        "boundary": "noise estimate only; the practical margin remains predeclared",
    }


def _select_candidates(path: Path, splits: list[str]) -> list[Candidate]:
    requested = set(splits)
    candidates = [
        candidate for candidate in load_candidates(path) if candidate.split in requested
    ]
    present = {candidate.split for candidate in candidates}
    if present != requested:
        raise ValueError(
            f"requested splits have no candidates: {sorted(requested - present)}"
        )
    return candidates


def _add_split(parser: argparse.ArgumentParser, *, noise: bool = False) -> None:
    choices = (
        ["train", "development"]
        if noise
        else [
            "train",
            "development",
            "confirmation",
        ]
    )
    parser.add_argument("--split", nargs="+", choices=choices, required=True)


def _add_quality(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-distance", type=float, default=2.0)
    parser.add_argument("--score-threshold", type=float, default=0.1)
    parser.add_argument("--false-positive-weight", type=float, default=0.25)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="build paired OpenPCDet infos")
    prepare.add_argument("--candidates", type=Path, required=True)
    prepare.add_argument("--info", type=Path, required=True)
    prepare.add_argument("--current-out", type=Path, required=True)
    prepare.add_argument("--candidate-out", type=Path, required=True)
    _add_split(prepare)

    adapt = subparsers.add_parser("adapt", help="normalize native detector output")
    adapt.add_argument("--candidates", type=Path, required=True)
    adapt.add_argument("--prediction", type=Path, required=True)
    adapt.add_argument("--action", choices=sorted(ACTIONS), required=True)
    adapt.add_argument("--detector-id", required=True)
    adapt.add_argument("--detector-config", type=Path, required=True)
    adapt.add_argument("--detector-checkpoint", type=Path, required=True)
    adapt.add_argument("--class-map-id", required=True)
    adapt.add_argument("--box-frame", choices=[SUPPORTED_BOX_FRAME], required=True)
    adapt.add_argument("--run-id", required=True)
    adapt.add_argument("--output", type=Path, required=True)
    _add_split(adapt)

    label = subparsers.add_parser("label", help="measure paired offline effects")
    label.add_argument("--candidates", type=Path, required=True)
    label.add_argument("--current-pred", type=Path, required=True)
    label.add_argument("--candidate-pred", type=Path, required=True)
    label.add_argument("--ground-truth", type=Path, required=True)
    label.add_argument("--output", type=Path, required=True)
    label.add_argument("--margin", type=float, required=True)
    _add_quality(label)
    _add_split(label)

    noise = subparsers.add_parser("noise", help="estimate repeated-inference noise")
    noise.add_argument("--candidates", type=Path, required=True)
    noise.add_argument("--current-a", type=Path, required=True)
    noise.add_argument("--candidate-a", type=Path, required=True)
    noise.add_argument("--current-b", type=Path, required=True)
    noise.add_argument("--candidate-b", type=Path, required=True)
    noise.add_argument("--ground-truth", type=Path, required=True)
    noise.add_argument("--output", type=Path, required=True)
    noise.add_argument("--quantile", type=float, default=0.95)
    _add_quality(noise)
    _add_split(noise, noise=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        _assert_distinct_paths(
            [args.current_out, args.candidate_out],
            [args.candidates, args.info],
        )
    elif args.command == "adapt":
        _assert_distinct_paths(
            [args.output],
            [
                args.candidates,
                args.prediction,
                args.detector_config,
                args.detector_checkpoint,
            ],
        )
    elif args.command == "label":
        _assert_distinct_paths(
            [args.output],
            [
                args.candidates,
                args.current_pred,
                args.candidate_pred,
                args.ground_truth,
            ],
        )
    else:
        _assert_distinct_paths(
            [args.output],
            [
                args.candidates,
                args.current_a,
                args.candidate_a,
                args.current_b,
                args.candidate_b,
                args.ground_truth,
            ],
        )
    candidates = _select_candidates(args.candidates, args.split)
    if args.command == "prepare":
        current, proposed = prepare_replay_infos(candidates, _info_index(args.info))
        atomic_write_bytes(args.current_out, pickle.dumps(current))
        atomic_write_bytes(args.candidate_out, pickle.dumps(proposed))
        print(f"prepared {len(candidates)} paired replay rows")
        return

    if args.command == "adapt":
        rows = adapt_predictions(
            candidates,
            read_prediction_rows(args.prediction),
            action=args.action,
            detector_id=args.detector_id,
            detector_config_sha256=file_sha256(args.detector_config),
            detector_checkpoint_sha256=file_sha256(args.detector_checkpoint),
            class_map_id=args.class_map_id,
            box_frame=args.box_frame,
            run_id=args.run_id,
        )
        atomic_write_jsonl(args.output, rows)
        print(f"wrote {len(rows)} identity-bound predictions to {args.output}")
        return

    if args.command == "label":
        effects = build_effects(
            candidates,
            read_jsonl(args.current_pred),
            read_jsonl(args.candidate_pred),
            read_jsonl(args.ground_truth),
            margin=args.margin,
            max_distance_m=args.max_distance,
            score_threshold=args.score_threshold,
            false_positive_weight=args.false_positive_weight,
        )
        atomic_write_jsonl(args.output, effects)
        print(f"wrote {len(effects)} paired offline effects to {args.output}")
        return

    if len(args.split) != 1:
        raise ValueError("noise study requires exactly one split")
    report = repeated_inference_noise(
        candidates,
        read_jsonl(args.ground_truth),
        read_jsonl(args.current_a),
        read_jsonl(args.candidate_a),
        read_jsonl(args.current_b),
        read_jsonl(args.candidate_b),
        quantile=args.quantile,
        max_distance_m=args.max_distance,
        score_threshold=args.score_threshold,
        false_positive_weight=args.false_positive_weight,
    )
    atomic_write_json(args.output, report)
    print(f"wrote repeated-inference noise summary to {args.output}")


if __name__ == "__main__":
    main()
