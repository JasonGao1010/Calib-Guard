"""Policy decisions from local paired evidence."""

from __future__ import annotations

from .schemas import LocalPairEvidenceRecord, PolicyDecision


def decide_from_local_pair_evidence(
    evidence: LocalPairEvidenceRecord,
    *,
    min_gain: float = 0.08,
    max_uncertainty: float = 0.85,
    hazard_margin: float = 1.15,
) -> PolicyDecision:
    if evidence.token_count < 3:
        decision = "defer"
        reason = "too_few_local_tokens"
    elif evidence.uncertainty_score > max_uncertainty:
        decision = "defer"
        reason = "local_evidence_conflict"
    elif evidence.hazard_score > 0.65 and evidence.hazard_score > evidence.gain_score * hazard_margin:
        decision = "reject"
        reason = "local_hazard_dominates"
    elif (
        evidence.gain_score > min_gain
        and evidence.gain_score > evidence.hazard_score + 0.15
        and evidence.uncertainty_score < 0.65
    ):
        decision = "accept"
        reason = "stable_local_gain"
    else:
        decision = "defer"
        reason = "insufficient_gain_hazard_margin"
    return PolicyDecision(
        candidate_id=evidence.candidate_id,
        sample_token=evidence.sample_token,
        split=evidence.split,
        evidence_version="local_pair_trisafe_policy.v1",
        decision=decision,  # type: ignore[arg-type]
        reason=reason,
        policy_score=evidence.accept_score,
        details={
            "gain_score": evidence.gain_score,
            "hazard_score": evidence.hazard_score,
            "uncertainty_score": evidence.uncertainty_score,
            "reject_score": evidence.reject_score,
        },
    )
