from __future__ import annotations

from calibguard.historical_invalidation import (
    HISTORICAL_INVALIDATED_FAMILIES,
    PRESERVED_EVIDENCE_BOUNDARIES,
    classify_label_leakage_incident,
    is_invalidated_artifact_reference,
    is_invalidated_obligation,
    partition_legacy_failures,
)
from scripts import audit_mathematical_claim_contract as claim_contract


def valid_incident() -> dict[str, object]:
    return {
        "schema_version": "calibguard.aaai27.p3_label_leakage_incident.v1",
        "leakage_confirmed": True,
        "old_p3_results_valid": False,
        "root_cause": "coverage_category reads R0 and R1/R5 offline labels",
        "repair_checks": {
            "source_definition_directly_reads_offline_labels": True,
            "label_permutation_changes_coverage_category": True,
        },
    }


def test_incident_classification_is_fail_closed() -> None:
    assert classify_label_leakage_incident(valid_incident())["recognized"] is True

    malformed = valid_incident()
    malformed["old_p3_results_valid"] = True
    state = classify_label_leakage_incident(malformed)
    assert state["recognized"] is False
    assert state["historical_invalidated_families"] == []
    assert classify_label_leakage_incident(["not", "a", "mapping"])["recognized"] is False


def test_all_requested_legacy_families_are_recorded() -> None:
    joined = "\n".join(HISTORICAL_INVALIDATED_FAMILIES)
    for family in (
        "Stage10.6",
        "332-row",
        "Stage11.1",
        "Stage18A",
        "Stage18B",
        "Stage23-C",
        "Stage23-C2",
        "Stage23-C3",
        "Stage23-C4",
        "Stage23-L",
        "Stage23-QA",
        "Stage24-0",
        "Stage24-A",
        "Stage24-B",
        "Stage24-B2",
    ):
        assert family in joined


def test_p1_p2_counts_and_stage22_oracle_remain_supported_boundaries() -> None:
    joined = "\n".join(PRESERVED_EVIDENCE_BOUNDARIES)
    assert "P1" in joined
    assert "P2" in joined
    assert "sample and effect-label counts" in joined
    assert "outcome-selected historical artifact" in joined
    assert "Stage22 label-aware oracle" in joined

    assert is_invalidated_obligation(
        "Stage24-A confirms a diagnostic observability gap"
    )
    assert not is_invalidated_obligation(
        "Stage22-C materializes a label-aware offline oracle"
    )


def test_invalidated_artifacts_and_failures_are_excluded_only_when_active() -> None:
    assert is_invalidated_artifact_reference(
        "outputs/stage11_1_policy_distillation_surrogate_report.json"
    )
    assert is_invalidated_artifact_reference(
        "outputs/stage23c_rank0_moat_ranker_report.json"
    )
    assert not is_invalidated_artifact_reference(
        "outputs/stage22c_topm_oracle_method_table.csv"
    )

    failures = [
        "Stage18B learning baselines strictly dominate the frozen rule",
        "artifact_index.md references missing output: "
        "outputs/stage24b2_go_nogo_report.json",
        "Stage22-C label-aware oracle report is missing",
    ]
    current, historical = partition_legacy_failures(
        failures,
        invalidation_active=True,
    )
    assert current == ["Stage22-C label-aware oracle report is missing"]
    assert len(historical) == 2

    current_without_incident, historical_without_incident = (
        partition_legacy_failures(failures, invalidation_active=False)
    )
    assert current_without_incident == failures
    assert historical_without_incident == []


def test_mathematical_gate_marks_legacy_obligations_non_current() -> None:
    obligations = [
        {
            "name": "Stage24-A confirms the old AUC gap",
            "passed": True,
            "severity_if_failed": "P0",
            "evidence": {"heldout_auc": 0.9804},
        },
        {
            "name": "Stage22-C label-aware oracle remains audit-only",
            "passed": True,
            "severity_if_failed": "P0",
            "evidence": {"beneficial": 6280},
        },
    ]
    incident_state = classify_label_leakage_incident(valid_incident())
    names = claim_contract.invalidate_legacy_obligations(
        obligations,
        incident_state,
    )

    assert names == ["Stage24-A confirms the old AUC gap"]
    invalidated, preserved = obligations
    assert invalidated["passed"] is None
    assert invalidated["status"] == "historical-invalidated"
    assert invalidated["counts_toward_ready"] is False
    assert "heldout_auc" not in invalidated["evidence"]
    assert preserved["passed"] is True
    assert "beneficial" in preserved["evidence"]
