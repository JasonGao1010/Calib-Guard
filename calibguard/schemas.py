"""Typed records for the current CalibGuard pipeline."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


Decision = Literal["accept", "defer", "reject"]
EffectLabel = Literal[
    "harmful",
    "beneficial",
    "no_risk_change",
    "no_reliable_effect",
    "pending",
]
GeneralizationLevel = Literal[
    "G3_frozen_zero_shot",
    "G2_calibrated_transfer",
    "G1_adapter_compatible",
    "G0_blocker",
]
MatrixConvention = Literal["column_vector_lidar_to_camera_SE3"]
ReproductionLabel = Literal[
    "official_or_near_official_reproduction",
    "engineering_reconstruction",
    "recovery_benchmark_only",
    "not_reproduced",
    "pending",
]

_REPRODUCTION_LABELS = {
    "official_or_near_official_reproduction",
    "engineering_reconstruction",
    "recovery_benchmark_only",
    "not_reproduced",
    "pending",
}


def _validated_se3(value: Any, *, field_name: str) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{field_name} must be a 4x4 SE(3) matrix")
    matrix: list[list[float]] = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"{field_name} must be a 4x4 SE(3) matrix")
        numeric_row = [float(item) for item in row]
        if not all(math.isfinite(item) for item in numeric_row):
            raise ValueError(f"{field_name} contains a non-finite value")
        matrix.append(numeric_row)

    expected_bottom = (0.0, 0.0, 0.0, 1.0)
    if max(abs(matrix[3][index] - expected_bottom[index]) for index in range(4)) > 1e-6:
        raise ValueError(f"{field_name} has an invalid homogeneous bottom row")

    rotation = [row[:3] for row in matrix[:3]]
    for left in range(3):
        for right in range(3):
            dot = sum(rotation[index][left] * rotation[index][right] for index in range(3))
            target = 1.0 if left == right else 0.0
            if abs(dot - target) > 1e-4:
                raise ValueError(f"{field_name} rotation is not orthonormal")
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(determinant - 1.0) > 1e-4:
        raise ValueError(f"{field_name} rotation determinant is not +1")
    return matrix


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    sample_token: str | None = None
    split: str | None = None
    upstream_source: str | None = None
    source_info: str | None = None
    current_extrinsic: list[list[float]] | None = None
    candidate_extrinsic: list[list[float]] | None = None
    sensor_context: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: dict[str, Any]) -> "CandidateRecord":
        return cls(
            candidate_id=str(row.get("candidate_id", "")),
            sample_token=row.get("sample_token"),
            split=row.get("split"),
            upstream_source=row.get("upstream_source") or row.get("upstream") or "unknown",
            source_info=row.get("source_info"),
            current_extrinsic=row.get("current_extrinsic"),
            candidate_extrinsic=row.get("candidate_extrinsic"),
            sensor_context={
                key: row[key]
                for key in ("camera", "lidar", "sweeps", "timestamp")
                if key in row
            },
            metadata={
                key: row[key]
                for key in ("manifest_index",)
                if key in row
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UpstreamCandidateManifestRecord:
    candidate_id: str
    sample_token: str
    upstream_source: str
    protocol: str
    reproduction_label: ReproductionLabel
    T_base: list[list[float]]
    T_prop: list[list[float]]
    T_ref: list[list[float]]
    matrix_convention: MatrixConvention = "column_vector_lidar_to_camera_SE3"
    candidate_source_file: str | None = None
    convention_selection_uses_labels: bool = False
    convention_selection_uses_downstream_metrics: bool = False
    reference_used_for_policy_execution: bool = False
    labels_used_for_policy_execution: bool = False
    downstream_used_for_policy_execution: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("candidate_id", "sample_token", "upstream_source", "protocol"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must be non-empty")
        if self.reproduction_label not in _REPRODUCTION_LABELS:
            raise ValueError(f"invalid reproduction_label: {self.reproduction_label}")
        if self.matrix_convention != "column_vector_lidar_to_camera_SE3":
            raise ValueError(f"invalid matrix_convention: {self.matrix_convention}")
        for field_name in ("T_base", "T_prop", "T_ref"):
            _validated_se3(getattr(self, field_name), field_name=field_name)

    @classmethod
    def from_candidate_row(
        cls,
        row: dict[str, Any],
        *,
        upstream_source: str,
        protocol: str,
        reproduction_label: ReproductionLabel,
        candidate_source_file: str | None = None,
    ) -> "UpstreamCandidateManifestRecord":
        sample = row.get("sample") if isinstance(row.get("sample"), dict) else {}
        return cls(
            candidate_id=str(row.get("candidate_id", "")),
            sample_token=str(row.get("sample_token") or sample.get("sample_token") or ""),
            upstream_source=upstream_source,
            protocol=protocol,
            reproduction_label=reproduction_label,
            T_base=row.get("T_base") or row.get("current_extrinsic"),
            T_prop=row.get("T_prop") or row.get("candidate_extrinsic"),
            T_ref=row.get("T_ref") or row.get("reference_extrinsic"),
            candidate_source_file=candidate_source_file,
            convention_selection_uses_labels=bool(row.get("convention_selection_uses_labels", False)),
            convention_selection_uses_downstream_metrics=bool(
                row.get("convention_selection_uses_downstream_metrics", False)
            ),
            reference_used_for_policy_execution=bool(row.get("reference_used_for_policy_execution", False)),
            labels_used_for_policy_execution=bool(row.get("labels_used_for_policy_execution", False)),
            downstream_used_for_policy_execution=bool(row.get("downstream_used_for_policy_execution", False)),
            metadata={
                key: row[key]
                for key in (
                    "dataset",
                    "dataset_index",
                    "source_model",
                    "source_checkpoint",
                    "extrinsic_convention",
                )
                if key in row
            },
        )

    def policy_input_view(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "sample_token": self.sample_token,
            "upstream_source": self.upstream_source,
            "protocol": self.protocol,
            "T_base": self.T_base,
            "T_prop": self.T_prop,
            "matrix_convention": self.matrix_convention,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceRecord:
    candidate_id: str
    sample_token: str | None = None
    split: str | None = None
    evidence_version: str = "prewriteback_evidence.v1"
    energy_current: float | None = None
    energy_candidate: float | None = None
    margin: float | None = None
    bootstrap_mean_margin: float | None = None
    bootstrap_lower_margin: float | None = None
    bootstrap_upper_margin: float | None = None
    per_camera_margin: dict[str, float] = field(default_factory=dict)
    per_sweep_margin: dict[str, float] = field(default_factory=dict)
    disagreement: float | None = None
    observability: dict[str, Any] = field(default_factory=dict)
    sensitivity: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalPairEvidenceRecord:
    candidate_id: str
    sample_token: str | None = None
    split: str | None = None
    evidence_version: str = "local_pair_trisafe.v1"
    token_count: int = 0
    gain_strict_score: float = 0.0
    gain_soft_score: float = 0.0
    gain_temporal_score: float = 0.0
    confirm_score: float = 0.0
    gain_score: float = 0.0
    hazard_score: float = 0.0
    uncertainty_score: float = 0.0
    accept_score: float = 0.0
    reject_score: float = 0.0
    decision: Decision = "defer"
    decision_reason: str = "not_evaluated"
    global_context: dict[str, Any] = field(default_factory=dict)
    token_summary: dict[str, Any] = field(default_factory=dict)
    top_local_tokens: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EffectLabelRecord:
    candidate_id: str
    effect_label: EffectLabel
    sample_token: str | None = None
    split: str | None = None
    class_aware_loss: dict[str, Any] = field(default_factory=dict)
    class_aware_gain: dict[str, Any] = field(default_factory=dict)
    threshold_stability: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyDecision:
    candidate_id: str
    decision: Decision
    reason: str
    sample_token: str | None = None
    split: str | None = None
    evidence_version: str = "prewriteback_policy.v1"
    policy_score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
