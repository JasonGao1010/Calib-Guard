"""Typed records for the current CalibGuard pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


Decision = Literal["accept", "defer", "reject"]
EffectLabel = Literal["harmful", "beneficial", "no_reliable_effect", "pending"]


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
                for key in ("manifest_index", "upstream_score", "upstream_score_bin")
                if key in row
            },
        )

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
