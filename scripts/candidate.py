#!/usr/bin/env python3
"""Normalize backend outputs into the single candidate manifest."""

from __future__ import annotations

import argparse
import math
import numbers
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data import (
    Candidate,
    apply_scene_split,
    file_sha256,
    load_scene_split,
    load_scene_universe,
    read_jsonl,
    split_scenes,
    validate_candidates,
    write_candidates,
    write_scene_split,
)
from geometry import (
    MATRIX_CONVENTION,
    TRANSFORM_SEMANTICS,
    as_se3,
    openpcdet_lidar_to_camera,
    transform_sha256,
)


def _required_text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"loader sample {key} must be a non-empty string")
    return value.strip()


def _positive_integer(row: dict[str, Any], key: str) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"loader sample {key} must be a positive integer")
    return value


def read_i2pnet_sections(path: Path) -> list[list[str]]:
    sections: list[list[str]] = []
    current: list[str] = []
    with path.open(encoding="utf-8", errors="strict") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[section sign]"):
                if current:
                    sections.append(current)
                current = [line]
            elif not current:
                raise ValueError("I2PNet output starts before a section header")
            else:
                current.append(line)
    if current:
        sections.append(current)
    if not sections:
        raise ValueError(f"no I2PNet sections found: {path}")
    return sections


def matrix3x4(line: str, *, name: str) -> np.ndarray:
    try:
        values = [float(item) for item in line.split()]
    except ValueError as exc:
        raise ValueError(f"{name} contains a non-numeric matrix value") from exc
    if len(values) != 12:
        raise ValueError(f"{name} must contain 12 matrix values, got {len(values)}")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :4] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    return as_se3(matrix, name=name)


def parse_i2pnet_index(line: str) -> int:
    compact = "".join(line.split())
    if not compact.isdigit():
        raise ValueError(f"invalid I2PNet sample index: {line!r}")
    return int(compact)


def parse_i2pnet_section(
    lines: list[str],
) -> tuple[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]]:
    if not lines or not lines[0].startswith("[section sign]"):
        raise ValueError("invalid I2PNet section header")
    body = lines[1:]
    if len(body) % 4:
        raise ValueError(f"I2PNet section body has {len(body)} lines, not 4 per row")

    parsed: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_indices: set[int] = set()
    for offset in range(0, len(body), 4):
        backend_index = parse_i2pnet_index(body[offset])
        if backend_index in seen_indices:
            raise ValueError(f"duplicate I2PNet index in section: {backend_index}")
        seen_indices.add(backend_index)
        parsed.append(
            (
                backend_index,
                matrix3x4(body[offset + 1], name="T_artificial_init"),
                matrix3x4(body[offset + 2], name="T_candidate"),
                matrix3x4(body[offset + 3], name="T_reference_offline"),
            )
        )
    return lines[0], parsed


def sample_index(path: Path) -> dict[int, dict[str, Any]]:
    samples: dict[int, dict[str, Any]] = {}
    sample_tokens: set[str] = set()
    lidar_tokens: set[str] = set()
    camera_tokens: set[str] = set()
    for row in read_jsonl(path):
        backend_index = row.get("backend_index")
        if (
            isinstance(backend_index, bool)
            or not isinstance(backend_index, int)
            or backend_index < 0
        ):
            raise ValueError(
                "loader sample backend_index must be a non-negative integer"
            )
        if backend_index in samples:
            raise ValueError(f"duplicate backend_index: {backend_index}")
        sample_token = _required_text(row, "sample_token")
        scene_id = _required_text(row, "scene_id")
        camera = _required_text(row, "camera")
        if camera != "CAM_FRONT":
            raise ValueError("the I2PNet adapter supports only CAM_FRONT")
        lidar_token = _required_text(row, "lidar_sample_data_token")
        camera_token = _required_text(row, "camera_sample_data_token")
        point_timestamp_us = _positive_integer(row, "point_timestamp_us")
        image_timestamp_us = _positive_integer(row, "image_timestamp_us")
        if sample_token in sample_tokens:
            raise ValueError(f"duplicate loader sample_token: {sample_token}")
        if lidar_token in lidar_tokens:
            raise ValueError(f"duplicate lidar_sample_data_token: {lidar_token}")
        if camera_token in camera_tokens:
            raise ValueError(f"duplicate camera_sample_data_token: {camera_token}")
        sample_tokens.add(sample_token)
        lidar_tokens.add(lidar_token)
        camera_tokens.add(camera_token)
        samples[backend_index] = {
            "sample_token": sample_token,
            "scene_id": scene_id,
            "camera": camera,
            "lidar_sample_data_token": lidar_token,
            "camera_sample_data_token": camera_token,
            "point_timestamp_us": point_timestamp_us,
            "image_timestamp_us": image_timestamp_us,
        }
    if not samples:
        raise ValueError("loader sample manifest is empty")
    return samples


def openpcdet_info_index(path: Path) -> dict[str, dict[str, Any]]:
    payload = pickle.loads(path.read_bytes())
    if isinstance(payload, dict):
        payload = payload.get("infos", payload.get("data_list"))
    if not isinstance(payload, (list, tuple)):
        raise ValueError(f"OpenPCDet info must contain a row list: {path}")
    index: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            raise ValueError(f"OpenPCDet info contains a non-object row: {path}")
        token = row.get("token")
        if not isinstance(token, str) or not token.strip():
            raise ValueError(f"OpenPCDet info row has no sample token: {path}")
        token = token.strip()
        if token in index:
            raise ValueError(f"duplicate OpenPCDet sample token: {token}")
        index[token] = row
    if not index:
        raise ValueError(f"OpenPCDet info is empty: {path}")
    return index


def _openpcdet_point_timestamp_us(info: dict[str, Any], sample_token: str) -> int:
    """Convert OpenPCDet's official top-level timestamp in seconds to microseconds."""
    value = info.get("timestamp")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"OpenPCDet info has no numeric timestamp for {sample_token}")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"OpenPCDet timestamp is invalid for {sample_token}")
    return int(round(seconds * 1_000_000.0))


def _openpcdet_image_timestamp_us(
    camera_info: dict[str, Any], sample_token: str
) -> int:
    value = camera_info.get("timestamp")
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(
            f"OpenPCDet camera timestamp must be a positive integer for {sample_token}"
        )
    return int(value)


def i2pnet_candidates(
    prediction: Path,
    samples: Path,
    info: Path,
    *,
    section: int,
    backend: str = "I2PNet",
    input_convention: str,
    transform_semantics: str,
) -> list[Candidate]:
    if input_convention != MATRIX_CONVENTION:
        raise ValueError(f"unsupported I2PNet input convention: {input_convention}")
    if transform_semantics != TRANSFORM_SEMANTICS:
        raise ValueError(
            f"unsupported I2PNet transform semantics: {transform_semantics}"
        )
    if section < 0:
        raise ValueError("I2PNet section index must be non-negative")
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("backend must be a non-empty string")
    backend = backend.strip()
    sections = read_i2pnet_sections(prediction)
    try:
        header, predictions = parse_i2pnet_section(sections[section])
    except IndexError as exc:
        raise ValueError(f"I2PNet section index is out of range: {section}") from exc
    identities = sample_index(samples)
    sample_manifest_sha256 = file_sha256(samples)
    natural_infos = openpcdet_info_index(info)
    prediction_indices = {backend_index for backend_index, *_ in predictions}
    if prediction_indices != set(identities):
        missing = sorted(set(identities) - prediction_indices)
        unexpected = sorted(prediction_indices - set(identities))
        raise ValueError(
            "I2PNet indices and loader manifest must match exactly; "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    candidates: list[Candidate] = []
    for backend_index, artificial_init, proposed, reference in predictions:
        identity = identities.get(backend_index)
        if identity is None:
            raise ValueError(
                f"I2PNet index {backend_index} has no explicit loader identity"
            )
        sample_token = identity["sample_token"]
        camera = identity["camera"]
        natural_info = natural_infos.get(sample_token)
        if natural_info is None:
            raise ValueError(f"OpenPCDet info is missing sample {sample_token}")
        camera_info = natural_info.get("cams", {}).get(camera)
        if not isinstance(camera_info, dict):
            raise ValueError(
                f"OpenPCDet info is missing camera {camera} for {sample_token}"
            )
        camera_token = camera_info.get("sample_data_token")
        if camera_token != identity["camera_sample_data_token"]:
            raise ValueError(
                f"OpenPCDet camera token differs from loader identity for {sample_token}"
            )
        point_timestamp_us = _openpcdet_point_timestamp_us(natural_info, sample_token)
        if point_timestamp_us != identity["point_timestamp_us"]:
            raise ValueError(
                f"OpenPCDet point timestamp differs from loader identity for {sample_token}"
            )
        image_timestamp_us = _openpcdet_image_timestamp_us(camera_info, sample_token)
        if image_timestamp_us != identity["image_timestamp_us"]:
            raise ValueError(
                f"OpenPCDet image timestamp differs from loader identity for {sample_token}"
            )
        current = openpcdet_lidar_to_camera(camera_info)
        if not np.allclose(reference, current, rtol=1e-6, atol=1e-5):
            raise ValueError(
                f"I2PNet reference differs from the natural current transform for {sample_token}"
            )
        row = {
            "candidate_id": f"{sample_token}:{camera}:{backend}:{backend_index}",
            "sample_token": sample_token,
            "scene_id": identity["scene_id"],
            "camera": camera,
            "backend": backend,
            "sample_manifest_sha256": sample_manifest_sha256,
            "lidar_sample_data_token": identity["lidar_sample_data_token"],
            "camera_sample_data_token": identity["camera_sample_data_token"],
            "point_timestamp_us": identity["point_timestamp_us"],
            "image_timestamp_us": identity["image_timestamp_us"],
            "matrix_convention": MATRIX_CONVENTION,
            "transform_semantics": TRANSFORM_SEMANTICS,
            "T_current": current.tolist(),
            "T_candidate": proposed.tolist(),
            "T_reference_offline": reference.tolist(),
            "metadata": {
                "backend_index": backend_index,
                "source_section": header,
                "natural_current_source": "OpenPCDet_info",
                "artificial_init_excluded": True,
                "artificial_init_sha256": transform_sha256(artificial_init),
            },
        }
        candidates.append(Candidate.from_dict(row))
    return validate_candidates(candidates)


def normalized_candidates(path: Path) -> list[Candidate]:
    """Load the canonical candidate schema."""
    return validate_candidates(Candidate.from_dict(row) for row in read_jsonl(path))


def _paths_alias(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def frozen_scene_split(
    candidates: list[Candidate],
    path: Path,
    *,
    create: bool,
    seed: int,
    scene_universe: Path | None,
) -> list[Candidate]:
    if path.exists():
        if create:
            raise FileExistsError(f"refusing to replace existing scene split: {path}")
        assignments = load_scene_split(path)
    else:
        if not create:
            raise FileNotFoundError(
                f"scene split does not exist; create it explicitly once: {path}"
            )
        if scene_universe is None:
            raise ValueError(
                "--scene-universe is required when creating the split manifest"
            )
        universe = load_scene_universe(scene_universe)
        missing = sorted(
            {candidate.scene_id for candidate in candidates} - set(universe)
        )
        if missing:
            raise ValueError(
                f"scene universe is missing candidate scenes: {missing[:5]}"
            )
        assignments = split_scenes(universe, seed=seed)
        write_scene_split(path, assignments, seed=seed)
    return apply_scene_split(candidates, assignments, file_sha256(path))


def add_split_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument(
        "--create-split-manifest",
        action="store_true",
        help="create the split once; existing files are never overwritten",
    )
    parser.add_argument("--split-seed", type=int, default=20260824)
    parser.add_argument(
        "--scene-universe",
        type=Path,
        help="complete scene population; required only when the split is created",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    normalize = subparsers.add_parser("normalize", help="validate canonical JSONL")
    normalize.add_argument("--input", type=Path, required=True)
    normalize.add_argument("--output", type=Path, required=True)
    add_split_arguments(normalize)

    i2pnet = subparsers.add_parser("i2pnet", help="parse an I2PNet text section")
    i2pnet.add_argument("--prediction", type=Path, required=True)
    i2pnet.add_argument("--samples", type=Path, required=True)
    i2pnet.add_argument(
        "--info",
        type=Path,
        required=True,
        help="OpenPCDet infos supplying the deployed natural current transform",
    )
    i2pnet.add_argument("--output", type=Path, required=True)
    i2pnet.add_argument("--section", type=int, required=True)
    i2pnet.add_argument("--backend", default="I2PNet")
    i2pnet.add_argument(
        "--input-convention",
        required=True,
        choices=[MATRIX_CONVENTION],
        help="verified convention of all three matrices in prediction.txt",
    )
    i2pnet.add_argument(
        "--transform-semantics",
        required=True,
        choices=[TRANSFORM_SEMANTICS],
        help="meaning of all three transforms after any ego-motion composition",
    )
    add_split_arguments(i2pnet)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs: list[Path] = []
    outputs = [args.output]
    if args.command == "normalize":
        inputs.append(args.input)
    else:
        inputs.extend([args.prediction, args.samples, args.info])
    if args.create_split_manifest:
        outputs.append(args.split_manifest)
        if args.scene_universe is not None:
            inputs.append(args.scene_universe)
    else:
        inputs.append(args.split_manifest)
    if any(
        _paths_alias(output, other)
        for index, output in enumerate(outputs)
        for other in outputs[index + 1 :]
    ):
        raise ValueError("candidate and split outputs must use different paths")
    conflicts = [
        path
        for path in outputs
        if any(_paths_alias(path, input_path) for input_path in inputs)
    ]
    if conflicts:
        raise ValueError(
            f"output path must differ from every input path: {conflicts[0]}"
        )
    if args.command == "normalize":
        candidates = normalized_candidates(args.input)
    else:
        candidates = i2pnet_candidates(
            args.prediction,
            args.samples,
            args.info,
            section=args.section,
            backend=args.backend,
            input_convention=args.input_convention,
            transform_semantics=args.transform_semantics,
        )
    candidates = frozen_scene_split(
        candidates,
        args.split_manifest,
        create=args.create_split_manifest,
        seed=args.split_seed,
        scene_universe=args.scene_universe,
    )
    count = write_candidates(args.output, candidates)
    split_counts = {
        split: sum(candidate.split == split for candidate in candidates)
        for split in ("train", "development", "confirmation")
    }
    print(
        f"wrote {count} validated candidates to {args.output} "
        f"with split counts {split_counts}"
    )


if __name__ == "__main__":
    main()
