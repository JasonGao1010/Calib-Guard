#!/usr/bin/env python3
"""Extract fixed pre-writeback evidence from raw observations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from data import (
    OnlineCandidate,
    atomic_write_json,
    atomic_write_jsonl,
    load_candidates,
    read_jsonl,
    validate_sha256,
)
from geometry import (
    TRANSFORM_SEMANTICS,
    project_points,
    transform_sha256,
    update_magnitude,
)


POINT_FRAME = "reference_lidar"
FEATURE_SCHEMA_VERSION = "prewriteback_projection_v1"


@dataclass(frozen=True)
class FeatureLineage:
    source_objects: tuple[str, ...]
    available_phase: str
    transform_role: str
    uses_ground_truth: bool = False
    uses_effect_label: bool = False
    uses_postwrite_detector: bool = False
    uses_future_frame: bool = False
    fit_split: str = "none"


def _lineage(*sources: str, transform_role: str) -> FeatureLineage:
    return FeatureLineage(
        source_objects=tuple(sources),
        available_phase="pre_writeback",
        transform_role=transform_role,
    )


FEATURE_LINEAGE = {
    "update_rotation_deg": _lineage(
        "T_current", "T_candidate", transform_role="relative_update"
    ),
    "update_translation_m": _lineage(
        "T_current", "T_candidate", transform_role="relative_update"
    ),
    "current_visible_ratio": _lineage(
        "point_cloud", "intrinsic", "T_current", transform_role="current"
    ),
    "candidate_visible_ratio": _lineage(
        "point_cloud", "intrinsic", "T_candidate", transform_role="candidate"
    ),
    "visible_ratio_delta": _lineage(
        "point_cloud",
        "intrinsic",
        "T_current",
        "T_candidate",
        transform_role="candidate_minus_current",
    ),
    "current_edge_score": _lineage(
        "image", "point_cloud", "intrinsic", "T_current", transform_role="current"
    ),
    "candidate_edge_score": _lineage(
        "image",
        "point_cloud",
        "intrinsic",
        "T_candidate",
        transform_role="candidate",
    ),
    "edge_score_delta": _lineage(
        "image",
        "point_cloud",
        "intrinsic",
        "T_current",
        "T_candidate",
        transform_role="candidate_minus_current",
    ),
    "current_depth_coherence": _lineage(
        "point_cloud", "intrinsic", "T_current", transform_role="current"
    ),
    "candidate_depth_coherence": _lineage(
        "point_cloud", "intrinsic", "T_candidate", transform_role="candidate"
    ),
    "depth_coherence_delta": _lineage(
        "point_cloud",
        "intrinsic",
        "T_current",
        "T_candidate",
        transform_role="candidate_minus_current",
    ),
}
FEATURE_NAMES = tuple(FEATURE_LINEAGE)


def validate_feature_schema() -> None:
    if len(FEATURE_NAMES) != len(set(FEATURE_NAMES)):
        raise ValueError("feature schema contains a duplicate name")
    for name, lineage in FEATURE_LINEAGE.items():
        if lineage.available_phase != "pre_writeback":
            raise ValueError(f"feature {name} is unavailable before writeback")
        if (
            lineage.uses_ground_truth
            or lineage.uses_effect_label
            or lineage.uses_postwrite_detector
            or lineage.uses_future_frame
        ):
            raise ValueError(f"feature {name} has prohibited value lineage")
        if lineage.fit_split == "confirmation":
            raise ValueError(f"feature {name} was fitted on confirmation data")


@dataclass(frozen=True)
class RawObservation:
    sample_token: str
    camera: str
    sample_manifest_sha256: str
    lidar_sample_data_token: str
    camera_sample_data_token: str
    point_timestamp_us: int
    image_timestamp_us: int
    image_path: Path
    point_path: Path
    intrinsic: np.ndarray
    point_frame: str
    intrinsic_size: tuple[int, int]
    point_width: int = 5


def _required_text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _positive_int(row: dict[str, Any], key: str) -> int:
    value = row.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _intrinsic(value: Any, *, identity: tuple[str, str]) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"invalid intrinsic for {identity}")
    if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"intrinsic is not normalized for {identity}")
    if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
        raise ValueError(f"intrinsic focal lengths are invalid for {identity}")
    return matrix


def _intrinsic_size(value: Any, *, identity: tuple[str, str]) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"intrinsic_size must be [width, height] for {identity}")
    width, height = value
    if width <= 0 or height <= 0:
        raise ValueError(f"intrinsic_size must be positive for {identity}")
    return int(width), int(height)


def _resolved(base: Path, value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"raw observation is missing {field}")
    path = Path(value.strip())
    return path if path.is_absolute() else (base / path).resolve()


def load_observations(path: Path) -> dict[tuple[str, str], RawObservation]:
    observations: dict[tuple[str, str], RawObservation] = {}
    for row in read_jsonl(path):
        sample_token = _required_text(row, "sample_token")
        camera = _required_text(row, "camera")
        identity = (sample_token, camera)
        intrinsic = _intrinsic(row.get("intrinsic"), identity=identity)
        point_frame = _required_text(row, "point_frame")
        if point_frame != POINT_FRAME:
            raise ValueError(f"unsupported point_frame for {identity}: {point_frame}")
        point_width = row.get("point_width", 5)
        if type(point_width) is not int or point_width < 3:
            raise ValueError("point_width must be an integer of at least three")
        observation = RawObservation(
            sample_token=sample_token,
            camera=camera,
            sample_manifest_sha256=validate_sha256(
                row.get("sample_manifest_sha256"), name="sample_manifest_sha256"
            ),
            lidar_sample_data_token=_required_text(row, "lidar_sample_data_token"),
            camera_sample_data_token=_required_text(row, "camera_sample_data_token"),
            point_timestamp_us=_positive_int(row, "point_timestamp_us"),
            image_timestamp_us=_positive_int(row, "image_timestamp_us"),
            image_path=_resolved(
                path.parent, row.get("image_path"), field="image_path"
            ),
            point_path=_resolved(
                path.parent, row.get("point_path"), field="point_path"
            ),
            intrinsic=intrinsic,
            point_frame=point_frame,
            intrinsic_size=_intrinsic_size(
                row.get("intrinsic_size"), identity=identity
            ),
            point_width=point_width,
        )
        key = (sample_token, camera)
        if key in observations:
            raise ValueError(f"duplicate raw observation: {key}")
        observations[key] = observation
    if not observations:
        raise ValueError("raw observation manifest is empty")
    return observations


def load_points(observation: RawObservation) -> np.ndarray:
    if type(observation.point_width) is not int or observation.point_width < 3:
        raise ValueError("point_width must be an integer of at least three")
    if observation.point_path.suffix.lower() == ".npy":
        points = np.load(observation.point_path, allow_pickle=False)
    else:
        flat = np.fromfile(observation.point_path, dtype=np.float32)
        if len(flat) % observation.point_width:
            raise ValueError(
                f"point file size is not divisible by width {observation.point_width}: "
                f"{observation.point_path}"
            )
        points = flat.reshape(-1, observation.point_width)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"point array has invalid shape: {points.shape}")
    if not len(points):
        raise ValueError(f"point array is empty: {observation.point_path}")
    if not np.isfinite(points[:, :3]).all():
        raise ValueError(
            f"point array contains a non-finite value: {observation.point_path}"
        )
    return points[:, :3]


def load_gray_image(path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != expected_size:
            raise ValueError(
                f"image size {image.size} differs from intrinsic_size "
                f"{expected_size}: {path}"
            )
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def edge_map(image: np.ndarray) -> np.ndarray:
    if image.ndim != 2 or min(image.shape) < 2:
        raise ValueError(f"grayscale image has invalid shape: {image.shape}")
    gradient_y, gradient_x = np.gradient(image)
    magnitude = np.hypot(gradient_x, gradient_y)
    positive = magnitude[magnitude > 0.0]
    scale = float(np.quantile(positive, 0.95)) if len(positive) else 1.0
    return np.clip(magnitude / max(scale, 1e-12), 0.0, 1.0)


def depth_coherence(pixels: np.ndarray, depths: np.ndarray, cell_size: int) -> float:
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    if not len(depths):
        return 0.0
    cells = np.floor(pixels / cell_size).astype(np.int64)
    groups: dict[tuple[int, int], list[float]] = {}
    for cell, depth in zip(cells, depths, strict=True):
        groups.setdefault((int(cell[0]), int(cell[1])), []).append(float(depth))

    relative_spreads: list[float] = []
    for values in groups.values():
        if len(values) < 2:
            continue
        array = np.asarray(values, dtype=np.float64)
        median = float(np.median(array))
        relative_spreads.append(
            float(np.median(np.abs(array - median)) / max(abs(median), 1e-6))
        )
    if not relative_spreads:
        return 0.0
    return float(1.0 / (1.0 + np.median(relative_spreads)))


def projection_summary(
    points: np.ndarray,
    image_edges: np.ndarray,
    transform: np.ndarray,
    intrinsic: np.ndarray,
    *,
    cell_size: int,
) -> dict[str, float]:
    projection = project_points(points, transform, intrinsic, image_edges.shape)
    finite_points = int(np.isfinite(points).all(axis=1).sum())
    visible_ratio = len(projection.indices) / max(1, finite_points)
    if len(projection.pixels):
        rounded = np.rint(projection.pixels).astype(np.int64)
        rounded[:, 0] = np.clip(rounded[:, 0], 0, image_edges.shape[1] - 1)
        rounded[:, 1] = np.clip(rounded[:, 1], 0, image_edges.shape[0] - 1)
        edge_score = float(np.mean(image_edges[rounded[:, 1], rounded[:, 0]]))
    else:
        edge_score = 0.0
    return {
        "visible_ratio": float(visible_ratio),
        "edge_score": edge_score,
        "depth_coherence": depth_coherence(
            projection.pixels, projection.depths, cell_size
        ),
    }


def _validate_observation_identity(
    candidate: OnlineCandidate, observation: RawObservation
) -> None:
    for source, record in (
        ("candidate", candidate),
        ("raw-observation", observation),
    ):
        validate_sha256(
            record.sample_manifest_sha256, name=f"{source} sample_manifest_sha256"
        )
        for name in ("lidar_sample_data_token", "camera_sample_data_token"):
            value = getattr(record, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{source} {name} must be a non-empty string")
        for name in ("point_timestamp_us", "image_timestamp_us"):
            value = getattr(record, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{source} {name} must be a positive integer")

    identity_fields = (
        "sample_token",
        "camera",
        "sample_manifest_sha256",
        "lidar_sample_data_token",
        "camera_sample_data_token",
        "point_timestamp_us",
        "image_timestamp_us",
    )
    for name in identity_fields:
        if getattr(candidate, name) != getattr(observation, name):
            raise ValueError(f"candidate and raw-observation {name} differ")


def candidate_features(
    candidate: OnlineCandidate,
    observation: RawObservation,
    *,
    cell_size: int = 8,
) -> dict[str, float]:
    _validate_observation_identity(candidate, observation)
    if candidate.transform_semantics != TRANSFORM_SEMANTICS:
        raise ValueError("candidate transform semantics are unsupported")
    if observation.point_frame != POINT_FRAME:
        raise ValueError("observation points are not in the reference LiDAR frame")
    if type(cell_size) is not int or cell_size <= 0:
        raise ValueError("cell_size must be a positive integer")
    validate_feature_schema()
    points = load_points(observation)
    edges = edge_map(
        load_gray_image(observation.image_path, observation.intrinsic_size)
    )
    current = projection_summary(
        points,
        edges,
        candidate.T_current,
        observation.intrinsic,
        cell_size=cell_size,
    )
    proposed = projection_summary(
        points,
        edges,
        candidate.T_candidate,
        observation.intrinsic,
        cell_size=cell_size,
    )
    rotation_deg, translation_m = update_magnitude(
        candidate.T_current, candidate.T_candidate
    )
    features = {
        "update_rotation_deg": rotation_deg,
        "update_translation_m": translation_m,
        "current_visible_ratio": current["visible_ratio"],
        "candidate_visible_ratio": proposed["visible_ratio"],
        "visible_ratio_delta": proposed["visible_ratio"] - current["visible_ratio"],
        "current_edge_score": current["edge_score"],
        "candidate_edge_score": proposed["edge_score"],
        "edge_score_delta": proposed["edge_score"] - current["edge_score"],
        "current_depth_coherence": current["depth_coherence"],
        "candidate_depth_coherence": proposed["depth_coherence"],
        "depth_coherence_delta": (
            proposed["depth_coherence"] - current["depth_coherence"]
        ),
    }
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("runtime feature order differs from the frozen schema")
    if not np.isfinite(list(features.values())).all():
        raise ValueError(f"non-finite feature for {candidate.candidate_id}")
    return {key: float(value) for key, value in features.items()}


def evidence_rows(
    candidates: list[OnlineCandidate],
    observations: dict[tuple[str, str], RawObservation],
    *,
    cell_size: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        key = (candidate.sample_token, candidate.camera)
        observation = observations.get(key)
        if observation is None:
            raise ValueError(f"missing raw observation for {key}")
        _validate_observation_identity(candidate, observation)
        observation_identity = {
            "sample_manifest_sha256": observation.sample_manifest_sha256,
            "lidar_sample_data_token": observation.lidar_sample_data_token,
            "camera_sample_data_token": observation.camera_sample_data_token,
            "point_timestamp_us": observation.point_timestamp_us,
            "image_timestamp_us": observation.image_timestamp_us,
        }
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "sample_token": candidate.sample_token,
                "scene_id": candidate.scene_id,
                "camera": candidate.camera,
                "backend": candidate.backend,
                "split": candidate.split,
                "split_manifest_sha256": candidate.split_manifest_sha256,
                **observation_identity,
                "transform_semantics": candidate.transform_semantics,
                "current_transform_sha256": transform_sha256(candidate.T_current),
                "candidate_transform_sha256": transform_sha256(candidate.T_candidate),
                "feature_config": {
                    "schema_version": FEATURE_SCHEMA_VERSION,
                    "cell_size_px": cell_size,
                    "point_frame": POINT_FRAME,
                    "transform_semantics": TRANSFORM_SEMANTICS,
                },
                "features": candidate_features(
                    candidate, observation, cell_size=cell_size
                ),
                "baselines": {
                    "backend_confidence": candidate.backend_confidence,
                },
            }
        )
    return rows


def feature_schema_payload(cell_size: int) -> dict[str, Any]:
    validate_feature_schema()
    if type(cell_size) is not int or cell_size <= 0:
        raise ValueError("cell_size must be a positive integer")
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "decision_time": "after_candidate_generation_before_writeback",
        "cell_size_px": cell_size,
        "point_frame": POINT_FRAME,
        "transform_semantics": TRANSFORM_SEMANTICS,
        "feature_names": list(FEATURE_NAMES),
        "lineage": {name: asdict(lineage) for name, lineage in FEATURE_LINEAGE.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema-output", type=Path, required=True)
    parser.add_argument("--cell-size", type=int, default=8)
    parser.add_argument(
        "--split",
        nargs="+",
        choices=["train", "development", "confirmation"],
        required=True,
    )
    return parser.parse_args()


def _paths_alias(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def _validate_io_paths(
    candidates: Path, observations: Path, output: Path, schema_output: Path
) -> None:
    inputs = {"candidates": candidates, "observations": observations}
    outputs = {"output": output, "schema-output": schema_output}
    for output_name, output_path in outputs.items():
        for input_name, input_path in inputs.items():
            if _paths_alias(output_path, input_path):
                raise ValueError(f"{output_name} must not alias the {input_name} input")
    if _paths_alias(output, schema_output):
        raise ValueError("output and schema-output must be different files")


def main() -> None:
    args = parse_args()
    _validate_io_paths(
        args.candidates, args.observations, args.output, args.schema_output
    )
    requested = set(args.split)
    candidates = [
        candidate.online()
        for candidate in load_candidates(args.candidates)
        if candidate.split in requested
    ]
    if {candidate.split for candidate in candidates} != requested:
        raise ValueError("one or more requested splits have no candidates")
    rows = evidence_rows(
        candidates,
        load_observations(args.observations),
        cell_size=args.cell_size,
    )
    atomic_write_jsonl(args.output, rows)
    atomic_write_json(args.schema_output, feature_schema_payload(args.cell_size))
    print(f"wrote {len(rows)} pre-writeback evidence rows to {args.output}")


if __name__ == "__main__":
    main()
