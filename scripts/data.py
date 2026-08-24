"""Canonical candidate records, atomic files, and the scene split."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
import numbers
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal

import numpy as np

from geometry import MATRIX_CONVENTION, TRANSFORM_SEMANTICS, as_se3


Split = Literal["train", "development", "confirmation"]
VALID_SPLITS = {"train", "development", "confirmation"}


def _required_text(row: dict[str, Any], key: str) -> str:
    raw = row.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{key} must be non-empty")
    return raw.strip()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def validate_sha256(value: Any, *, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a SHA-256 digest")
    normalized = value.lower()
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise ValueError(f"{name} must be a hexadecimal SHA-256 digest")
    return normalized


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _readonly_se3(value: Any, *, name: str) -> np.ndarray:
    matrix = as_se3(value, name=name)
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class OnlineCandidate:
    """The candidate view available after proposal and before writeback."""

    candidate_id: str
    sample_token: str
    scene_id: str
    camera: str
    backend: str
    split: Split
    split_manifest_sha256: str
    sample_manifest_sha256: str
    lidar_sample_data_token: str
    camera_sample_data_token: str
    point_timestamp_us: int
    image_timestamp_us: int
    transform_semantics: str
    T_current: np.ndarray = field(repr=False)
    T_candidate: np.ndarray = field(repr=False)
    backend_confidence: float | None = None


@dataclass(frozen=True)
class Candidate:
    """A complete record whose reference transform is offline-only."""

    candidate_id: str
    sample_token: str
    scene_id: str
    camera: str
    backend: str
    split: Split | None
    split_manifest_sha256: str | None
    sample_manifest_sha256: str
    lidar_sample_data_token: str
    camera_sample_data_token: str
    point_timestamp_us: int
    image_timestamp_us: int
    transform_semantics: str
    T_current: np.ndarray = field(repr=False)
    T_candidate: np.ndarray = field(repr=False)
    T_reference_offline: np.ndarray | None = field(default=None, repr=False)
    backend_confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Candidate":
        convention = row.get("matrix_convention")
        if convention != MATRIX_CONVENTION:
            raise ValueError(f"unsupported matrix_convention: {convention}")
        semantics = row.get("transform_semantics")
        if semantics != TRANSFORM_SEMANTICS:
            raise ValueError(f"unsupported transform_semantics: {semantics}")
        split = row.get("split")
        if split is not None and split not in VALID_SPLITS:
            raise ValueError(f"invalid split: {split}")
        split_digest = row.get("split_manifest_sha256")
        if split is None:
            if split_digest is not None:
                raise ValueError("an unsplit candidate cannot name a split manifest")
        else:
            split_digest = validate_sha256(split_digest, name="split_manifest_sha256")

        confidence = row.get("backend_confidence")
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, numbers.Real):
                raise ValueError("backend_confidence must be numeric")
            confidence = float(confidence)
            if not np.isfinite(confidence):
                raise ValueError("backend_confidence must be finite")

        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")

        timestamps: dict[str, int] = {}
        for key in ("point_timestamp_us", "image_timestamp_us"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
            timestamps[key] = value

        reference = row.get("T_reference_offline")
        return cls(
            candidate_id=_required_text(row, "candidate_id"),
            sample_token=_required_text(row, "sample_token"),
            scene_id=_required_text(row, "scene_id"),
            camera=_required_text(row, "camera"),
            backend=_required_text(row, "backend"),
            split=split,
            split_manifest_sha256=split_digest,
            sample_manifest_sha256=validate_sha256(
                row.get("sample_manifest_sha256"), name="sample_manifest_sha256"
            ),
            lidar_sample_data_token=_required_text(row, "lidar_sample_data_token"),
            camera_sample_data_token=_required_text(row, "camera_sample_data_token"),
            point_timestamp_us=timestamps["point_timestamp_us"],
            image_timestamp_us=timestamps["image_timestamp_us"],
            transform_semantics=semantics,
            T_current=_readonly_se3(row.get("T_current"), name="T_current"),
            T_candidate=_readonly_se3(row.get("T_candidate"), name="T_candidate"),
            T_reference_offline=(
                None
                if reference is None
                else _readonly_se3(reference, name="T_reference_offline")
            ),
            backend_confidence=confidence,
            metadata=dict(metadata),
        )

    def with_split(self, split: Split, split_manifest_sha256: str) -> "Candidate":
        if split not in VALID_SPLITS:
            raise ValueError(f"invalid split: {split}")
        digest = validate_sha256(split_manifest_sha256, name="split_manifest_sha256")
        return replace(
            self,
            split=split,
            split_manifest_sha256=digest,
        )

    def online(self) -> OnlineCandidate:
        if self.split is None:
            raise ValueError(f"candidate {self.candidate_id} has no scene split")
        # Free-form metadata and T_reference are absent by construction.
        return OnlineCandidate(
            candidate_id=self.candidate_id,
            sample_token=self.sample_token,
            scene_id=self.scene_id,
            camera=self.camera,
            backend=self.backend,
            split=self.split,
            split_manifest_sha256=self.split_manifest_sha256,
            sample_manifest_sha256=self.sample_manifest_sha256,
            lidar_sample_data_token=self.lidar_sample_data_token,
            camera_sample_data_token=self.camera_sample_data_token,
            point_timestamp_us=self.point_timestamp_us,
            image_timestamp_us=self.image_timestamp_us,
            transform_semantics=self.transform_semantics,
            T_current=self.T_current,
            T_candidate=self.T_candidate,
            backend_confidence=self.backend_confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "sample_token": self.sample_token,
            "scene_id": self.scene_id,
            "camera": self.camera,
            "backend": self.backend,
            "split": self.split,
            "split_manifest_sha256": self.split_manifest_sha256,
            "sample_manifest_sha256": self.sample_manifest_sha256,
            "lidar_sample_data_token": self.lidar_sample_data_token,
            "camera_sample_data_token": self.camera_sample_data_token,
            "point_timestamp_us": self.point_timestamp_us,
            "image_timestamp_us": self.image_timestamp_us,
            "matrix_convention": MATRIX_CONVENTION,
            "transform_semantics": self.transform_semantics,
            "T_current": self.T_current.tolist(),
            "T_candidate": self.T_candidate.tolist(),
        }
        if self.T_reference_offline is not None:
            row["T_reference_offline"] = self.T_reference_offline.tolist()
        if self.backend_confidence is not None:
            row["backend_confidence"] = self.backend_confidence
        if self.metadata:
            row["metadata"] = self.metadata
        return row


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row at {path}:{line_number} is not an object")
            yield row


def _atomic_path(path: Path) -> tuple[Path, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    return Path(temporary), descriptor


def atomic_write_json(path: Path, payload: Any) -> None:
    temporary, descriptor = _atomic_path(path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    temporary, descriptor = _atomic_path(path)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    temporary, descriptor = _atomic_path(path)
    count = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def split_scenes(
    scene_ids: Iterable[str],
    *,
    seed: int = 20260824,
    train_fraction: float = 0.6,
    development_fraction: float = 0.2,
) -> dict[str, Split]:
    """Assign each scene once without reading candidate effects or labels."""
    scenes = sorted({str(scene).strip() for scene in scene_ids if str(scene).strip()})
    if len(scenes) < 3:
        raise ValueError("at least three scenes are required for isolated splits")
    if not 0.0 < train_fraction < 1.0 or not 0.0 < development_fraction < 1.0:
        raise ValueError("split fractions must lie strictly between zero and one")
    if train_fraction + development_fraction >= 1.0:
        raise ValueError("train and development fractions leave no confirmation set")

    # Digest ordering is stable across Python and NumPy versions.
    shuffled = sorted(
        scenes,
        key=lambda scene: hashlib.sha256(f"{seed}:{scene}".encode()).digest(),
    )
    scene_count = len(shuffled)
    train_count = max(1, int(np.floor(scene_count * train_fraction)))
    development_count = max(1, int(np.floor(scene_count * development_fraction)))
    if train_count + development_count >= scene_count:
        train_count = scene_count - 2
        development_count = 1

    assignments: dict[str, Split] = {}
    for scene in shuffled[:train_count]:
        assignments[str(scene)] = "train"
    for scene in shuffled[train_count : train_count + development_count]:
        assignments[str(scene)] = "development"
    for scene in shuffled[train_count + development_count :]:
        assignments[str(scene)] = "confirmation"
    return assignments


def validate_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    rows = list(candidates)
    if not rows:
        raise ValueError("candidate manifest is empty")

    candidate_ids: set[str] = set()
    sample_tokens: set[str] = set()
    scene_splits: dict[str, str] = {}
    split_digests: set[str] = set()
    sample_digests: set[str] = set()
    for candidate in rows:
        if candidate.candidate_id in candidate_ids:
            raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
        candidate_ids.add(candidate.candidate_id)

        if candidate.sample_token in sample_tokens:
            raise ValueError(
                "one manifest may contain only one candidate per sample_token: "
                f"{candidate.sample_token}"
            )
        sample_tokens.add(candidate.sample_token)
        sample_digests.add(candidate.sample_manifest_sha256)

        if candidate.split is not None:
            if candidate.split_manifest_sha256 is None:
                raise ValueError("split candidate has no split manifest digest")
            split_digests.add(candidate.split_manifest_sha256)
            previous_split = scene_splits.setdefault(
                candidate.scene_id, candidate.split
            )
            if previous_split != candidate.split:
                raise ValueError(
                    f"scene {candidate.scene_id} appears in multiple splits"
                )
    if len(split_digests) > 1:
        raise ValueError("candidate rows name different split manifests")
    if len(sample_digests) > 1:
        raise ValueError("candidate rows name different sample manifests")
    return rows


def write_scene_split(path: Path, assignments: dict[str, Split], *, seed: int) -> None:
    if not assignments or set(assignments.values()) != VALID_SPLITS:
        raise ValueError(
            "scene split must contain train, development, and confirmation"
        )
    atomic_write_json(
        path,
        {
            "seed": seed,
            "assignments": dict(sorted(assignments.items())),
        },
    )


def load_scene_split(path: Path) -> dict[str, Split]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid scene split JSON: {path}") from exc
    assignments = payload.get("assignments") if isinstance(payload, dict) else None
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError(f"scene split has no assignments: {path}")
    normalized: dict[str, Split] = {}
    for scene_id, split in assignments.items():
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise ValueError("scene split contains an empty scene identity")
        if split not in VALID_SPLITS:
            raise ValueError(f"invalid split for scene {scene_id}: {split}")
        normalized_scene = scene_id.strip()
        if normalized_scene in normalized:
            raise ValueError(f"duplicate normalized scene identity: {normalized_scene}")
        normalized[normalized_scene] = split
    if set(normalized.values()) != VALID_SPLITS:
        raise ValueError(
            "scene split must contain train, development, and confirmation"
        )
    return normalized


def apply_scene_split(
    candidates: Iterable[Candidate],
    assignments: dict[str, Split],
    split_manifest_sha256: str,
) -> list[Candidate]:
    rows = validate_candidates(candidates)
    missing = sorted({row.scene_id for row in rows} - set(assignments))
    if missing:
        raise ValueError(f"scene split is missing scenes: {missing[:5]}")
    assigned: list[Candidate] = []
    for row in rows:
        split = assignments[row.scene_id]
        if row.split is not None and row.split != split:
            raise ValueError(
                f"candidate {row.candidate_id} conflicts with the frozen scene split"
            )
        if (
            row.split_manifest_sha256 is not None
            and row.split_manifest_sha256 != split_manifest_sha256
        ):
            raise ValueError(
                f"candidate {row.candidate_id} names a different split manifest"
            )
        assigned.append(row.with_split(split, split_manifest_sha256))
    return validate_candidates(assigned)


def load_scene_universe(path: Path) -> list[str]:
    """Load the predeclared complete scene population used for one split."""
    scenes: list[str] = []
    seen: set[str] = set()
    for row in read_jsonl(path):
        scene_id = _required_text(row, "scene_id")
        if scene_id in seen:
            raise ValueError(f"duplicate scene_id in scene universe: {scene_id}")
        seen.add(scene_id)
        scenes.append(scene_id)
    if not scenes:
        raise ValueError("scene universe is empty")
    return scenes


def load_candidates(path: Path, *, require_split: bool = True) -> list[Candidate]:
    candidates = validate_candidates(
        Candidate.from_dict(row) for row in read_jsonl(path)
    )
    if require_split and any(candidate.split is None for candidate in candidates):
        raise ValueError(f"candidate manifest has rows without a split: {path}")
    return candidates


def write_candidates(path: Path, candidates: Iterable[Candidate]) -> int:
    rows = validate_candidates(candidates)
    return atomic_write_jsonl(path, (candidate.to_dict() for candidate in rows))
