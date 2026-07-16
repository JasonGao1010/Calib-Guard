"""Fail-closed classification of legacy results invalidated by label leakage."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any


INCIDENT_SCHEMA = "calibguard.aaai27.p3_label_leakage_incident.v1"

HISTORICAL_INVALIDATED_FAMILIES = (
    "Stage10.6--10.19 controller/policy family whose bucket path reads R0 labels",
    "historical 332-row R0_safe_accept controller, recall, and safety claims",
    "Stage11.1 policy-distillation surrogate",
    "Stage18A CVPR closure learning comparisons",
    "Stage18B reviewer-risk learning comparisons",
    "Stage23-C rank0 moat ranker",
    "Stage23-C2 contamination autopsy derived from Stage23-C scores",
    "Stage23-C3 split-stable no-gain head",
    "Stage23-C4 representation-bottleneck audit",
    "Stage23-L label-objective sensitivity derived from contaminated scores",
    "Stage23-QA substrate audit that cleared the contaminated feature schema",
    "Stage24-0 substrate review",
    "Stage24-A observability-gap audit",
    "Stage24-B targeted-utility evidence",
    "Stage24-B2 utility-realization redesign",
)

PRESERVED_EVIDENCE_BOUNDARIES = (
    "P1 effect-label recovery",
    "P2 metric and margin sensitivity",
    "frozen sample and effect-label counts",
    "the 332-row materialized set as an outcome-selected historical artifact only",
    "Stage22 label-aware oracle as an offline upper bound only",
)

_INVALIDATED_ARTIFACT_PREFIXES = (
    "outputs/stage10_6_",
    "outputs/stage10_7_",
    "outputs/stage10_8_",
    "outputs/stage10_9_",
    "outputs/stage10_12_",
    "outputs/stage10_17_",
    "outputs/stage10_18_",
    "outputs/stage10_19_",
    "outputs/stage11_1_",
    "outputs/stage18a_",
    "outputs/stage18b_",
    "outputs/stage23c_",
    "outputs/stage23c2_",
    "outputs/stage23c3_",
    "outputs/stage23c4_",
    "outputs/stage23l_",
    "outputs/stage23qa_",
    "outputs/stage24_0_",
    "outputs/stage24a_",
    "outputs/stage24b_",
    "outputs/stage24b2_",
)

_INVALIDATED_OBLIGATION_PREFIXES = (
    "stage106",
    "stage107",
    "stage108",
    "stage109",
    "stage1012",
    "stage1017",
    "stage1018",
    "stage1019",
    "stage111",
    "stage18a",
    "stage18b",
    "stage23c",
    "stage23qa",
    "stage23l",
    "stage240",
    "stage24a",
    "stage24b",
)


def classify_label_leakage_incident(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a strict incident classification suitable for gating legacy results."""

    data = dict(payload) if isinstance(payload, Mapping) else {}
    raw_checks = data.get("repair_checks")
    checks = raw_checks if isinstance(raw_checks, Mapping) else {}
    required_facts = {
        "schema_matches": data.get("schema_version") == INCIDENT_SCHEMA,
        "leakage_confirmed": data.get("leakage_confirmed") is True,
        "old_p3_results_invalid": data.get("old_p3_results_valid") is False,
        "root_cause_names_coverage_category": (
            "coverage_category" in str(data.get("root_cause") or "")
        ),
        "source_reads_offline_labels": (
            checks.get("source_definition_directly_reads_offline_labels") is True
        ),
        "label_invariance_failed": (
            checks.get("label_permutation_changes_coverage_category") is True
        ),
    }
    active = all(required_facts.values())
    return {
        "recognized": active,
        "status": "historical-invalidated" if active else "incident-unclassified",
        "required_facts": required_facts,
        "incident_schema": data.get("schema_version"),
        "invalidating_feature": "coverage_category",
        "old_p3_results_valid": data.get("old_p3_results_valid"),
        "historical_invalidated_families": (
            list(HISTORICAL_INVALIDATED_FAMILIES) if active else []
        ),
        "preserved_evidence_boundaries": list(PRESERVED_EVIDENCE_BOUNDARIES),
    }


def is_invalidated_artifact_reference(reference: str) -> bool:
    normalized = reference.replace("\\", "/")
    return any(prefix in normalized for prefix in _INVALIDATED_ARTIFACT_PREFIXES)


def is_invalidated_obligation(name: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return compact.startswith(_INVALIDATED_OBLIGATION_PREFIXES)


def partition_legacy_failures(
    failures: Iterable[str],
    *,
    invalidation_active: bool,
) -> tuple[list[str], list[str]]:
    """Remove invalidated legacy checks from current failures without hiding others."""

    current: list[str] = []
    historical: list[str] = []
    for failure in failures:
        compact = re.sub(r"[^a-z0-9]", "", failure.lower())
        invalidated = (
            is_invalidated_artifact_reference(failure)
            or compact.startswith(_INVALIDATED_OBLIGATION_PREFIXES)
        )
        if invalidation_active and invalidated:
            historical.append(failure)
        else:
            current.append(failure)
    return current, historical
