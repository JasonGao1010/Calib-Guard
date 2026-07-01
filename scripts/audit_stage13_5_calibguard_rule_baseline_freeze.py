#!/usr/bin/env python3
"""Freeze the current rule baseline before starting SSL representation work."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE10_12_SUMMARY = OUTPUTS / "stage10_12_full_68298_final_audit_summary.json"
STAGE10_17_BASELINES = OUTPUTS / "stage10_17_paper_ablation_and_baseline_report.json"
STAGE12_2_METHOD = OUTPUTS / "stage12_2_method_formalization_report.json"
STAGE13_ADDENDUM = OUTPUTS / "stage13_generalization_addendum_report.json"

REPORT = OUTPUTS / "stage13_5_calibguard_rule_baseline_freeze_report.json"
BASELINE_TABLE = OUTPUTS / "stage13_5_calibguard_rule_baseline_table.csv"
POLICY_CONTRACT = OUTPUTS / "stage13_5_calibguard_rule_policy_contract.md"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    s10_12 = read_json(STAGE10_12_SUMMARY)
    s10_17 = read_json(STAGE10_17_BASELINES)
    s12_2 = read_json(STAGE12_2_METHOD)
    s13 = read_json(STAGE13_ADDENDUM)

    failures: list[str] = []
    bucket_counts = s10_12.get("overall_policy_bucket_counts") or {}
    accept = bucket_counts.get("R0_safe_accept") or {}
    hard_checks = s10_12.get("overall_hard_checks") or {}
    baseline_rows = s10_17.get("paper_ready_rows") or {}
    method_contract = s12_2.get("method_contract") or {}
    stage13_status = str(s13.get("stage13_status") or "")

    main_result_ok = (
        int(accept.get("beneficial", 0) or 0) == 332
        and int(accept.get("harmful", 0) or 0) == 0
        and int(accept.get("no_risk_change", 0) or 0) == 0
    )
    if not bool(s10_12.get("ready")) or not main_result_ok:
        failures.append("Stage 10.12 frozen 332/0/0 summary is not ready")
    if not bool(hard_checks.get("rules_not_changed")):
        failures.append("Stage 10.12 rules_not_changed check is not true")
    if not bool(hard_checks.get("missing_evidence_forced_to_defer")):
        failures.append("missing evidence is not locked to defer")
    if not bool(s10_17.get("ready")) or len(baseline_rows) < 4:
        failures.append("Stage 10.17 baseline/ablation table is not ready")
    if not bool(s12_2.get("ready")):
        failures.append("Stage 12.2 method contract is not ready")
    if "stage13" not in stage13_status:
        failures.append("Stage 13 addendum status is not visible")

    table_rows: list[dict[str, Any]] = []
    for key, row in baseline_rows.items():
        table_rows.append(
            {
                "baseline_key": key,
                "method": row.get("method"),
                "scope": row.get("scope"),
                "accepted_rows": row.get("accepted_rows"),
                "beneficial": row.get("beneficial"),
                "harmful": row.get("harmful"),
                "no_risk_change": row.get("no_risk_change"),
                "contaminated": row.get("contaminated"),
                "policy_role": row.get("policy_role"),
                "interpretation": row.get("interpretation"),
            }
        )
    write_csv(BASELINE_TABLE, table_rows)

    POLICY_CONTRACT.write_text(
        "\n".join(
            [
                "# CalibGuard-Rule Frozen Policy Contract",
                "",
                "CalibGuard-Rule is the frozen defer-first baseline for the SSL route.",
                "",
                "## Action Contract",
                "",
                "- accept: only the Stage 10.8/10.12 R0-safe bucket, fixed at 332 beneficial / 0 harmful / 0 no-risk.",
                "- defer: missing evidence, hard risk/conflict, secondary-risk, low-confidence or generic uncertain evidence.",
                "- quality bucket: audit only; it is not an online accept action.",
                "- reject_diagnostic: diagnosis only; it is not promoted to a deployment reject claim.",
                "",
                "## Training Boundary",
                "",
                "Stage 14 SSL training may use only pre-writeback evidence. It must not read R0-R5 labels, Stage 5 effect labels, GT boxes, downstream outputs, detector internals, or frozen policy actions.",
                "",
                "## Claim Boundary",
                "",
                "The baseline is a high-precision, low-recall pre-writeback risk-control baseline. It is not a deployment-grade high-recall online update system, and it is not a learned policy success.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    claim_boundary = {
        "calibguard_rule_baseline_frozen": not failures,
        "main_result_remains_332_0_0": main_result_ok,
        "policy_changed": False,
        "accept_rows_changed": False,
        "stage13_kept_as_generalization_addendum": stage13_status
        == "stage13_i2pnet_and_second_downstream_generalization_blocked",
        "ssl_route_is_parallel_extension": True,
        "ssl_may_not_replace_rule_baseline": True,
        "ssl_training_labels_forbidden": True,
    }

    report = {
        "schema_version": "calibguard.stage13_5_rule_baseline_freeze.v1",
        "stage": "stage13_5_calibguard_rule_baseline_freeze",
        "ready": not failures,
        "inputs": {
            "stage10_12_summary": rel(STAGE10_12_SUMMARY),
            "stage10_17_baselines": rel(STAGE10_17_BASELINES),
            "stage12_2_method": rel(STAGE12_2_METHOD),
            "stage13_addendum": rel(STAGE13_ADDENDUM),
        },
        "outputs": {
            "baseline_table": rel(BASELINE_TABLE),
            "policy_contract": rel(POLICY_CONTRACT),
        },
        "policy_contract": {
            "baseline_name": "CalibGuard-Rule",
            "action_semantics": {
                "accept": "R0-safe accept only",
                "defer": "missing evidence, risk conflict, secondary risk, low-confidence, or generic uncertainty",
                "quality_bucket": "audit_only",
                "reject_diagnostic": "diagnostic_only",
            },
            "main_result": {
                "accepted_rows": int(accept.get("rows", 0) or 0),
                "beneficial": int(accept.get("beneficial", 0) or 0),
                "harmful": int(accept.get("harmful", 0) or 0),
                "no_risk_change": int(accept.get("no_risk_change", 0) or 0),
            },
            "allowed_inputs": method_contract.get("allowed_inputs", []),
            "forbidden_training_inputs": [
                "R0-R5 labels",
                "Stage 5 effect labels",
                "GT boxes or sample annotations",
                "downstream detection output",
                "downstream detector internals",
                "Stage 10 frozen policy action",
            ],
        },
        "baseline_table_rows": table_rows,
        "claim_boundary": claim_boundary,
        "research_judgment": (
            "CalibGuard-Rule is frozen as the high-precision baseline. Stage 14 SSL is "
            "allowed only as a parallel representation study under this contract."
        ),
        "status_note": "build_stage14_ssl_manifest_with_leakage_audit_before_training",
        "failures": failures,
    }
    write_json(REPORT, report)


if __name__ == "__main__":
    main()
