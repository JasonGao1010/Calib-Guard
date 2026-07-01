#!/usr/bin/env python3
"""Formalize the frozen CalibGuard policy as a paper-facing method contract."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE6_BOUNDARY = OUTPUTS / "stage6_prewriteback_boundary_audit.json"
STAGE10_18 = OUTPUTS / "stage10_18_paper_table_consolidation_report.json"
STAGE11_1 = OUTPUTS / "stage11_1_policy_distillation_surrogate_report.json"
STAGE12_1 = OUTPUTS / "stage12_1_risk_coverage_curves.json"

REPORT = OUTPUTS / "stage12_2_method_formalization_report.json"
TABLE = OUTPUTS / "stage12_2_method_formalization_table.csv"
METHOD_MD = OUTPUTS / "stage12_2_method_contract.md"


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
    stage6 = read_json(STAGE6_BOUNDARY)
    stage10 = read_json(STAGE10_18)
    stage11 = read_json(STAGE11_1)
    stage12_1 = read_json(STAGE12_1)
    main_result = ((stage10.get("paper_main_claim") or {}).get("frozen_policy_full_transfer") or {})

    failures: list[str] = []
    if not stage6.get("ready"):
        failures.append("Stage 6 pre-writeback boundary is not ready")
    if not stage10.get("ready"):
        failures.append("Stage 10.18 paper consolidation is not ready")
    if not stage11.get("ready"):
        failures.append("Stage 11.1 policy distillation boundary is not ready")
    if not stage12_1.get("ready"):
        failures.append("Stage 12.1 risk-coverage audit is not ready")
    if int(main_result.get("beneficial", 0) or 0) != 332:
        failures.append("main result does not remain 332 beneficial accepts")

    rows = [
        {
            "component": "problem_setting",
            "paper_role": "Define pre-writeback risk control before online extrinsic updates enter the vehicle system.",
            "deploy_time_input": "candidate extrinsic plus raw sensor evidence before writeback",
            "training_or_audit_input": "effect labels and downstream metrics are audit-only",
            "boundary": "does not generate calibration candidates and does not modify the detector",
        },
        {
            "component": "allowed_evidence",
            "paper_role": "Constrain the method to information visible before writeback.",
            "deploy_time_input": "; ".join(stage6.get("allowed_inputs", [])),
            "training_or_audit_input": "none for policy execution",
            "boundary": "forbidden inputs remain excluded",
        },
        {
            "component": "defer_first_policy",
            "paper_role": "Accept only candidates that pass positive support and risk-veto constraints.",
            "deploy_time_input": "multi-camera semantic support, local risk tail, observability and temporal stability",
            "training_or_audit_input": "labels only measure accepted bucket after execution",
            "boundary": "low recall is explicit and not promoted to deployment-level automation",
        },
        {
            "component": "learning_boundary",
            "paper_role": "Show that a light learned surrogate does not yet replace the frozen policy.",
            "deploy_time_input": "scene-held-out surrogate features are audit-only",
            "training_or_audit_input": "frozen policy action as distillation target",
            "boundary": "learned accept is not merged into the main table",
        },
    ]
    write_csv(TABLE, rows)

    method_text = [
        "# Stage 12.2 Method Contract",
        "",
        "## Core Claim",
        "",
        "CalibGuard is a constrained selective risk controller placed before online LiDAR-camera extrinsic writeback. It accepts only a high-confidence safe subset and defers the rest.",
        "",
        "## Inputs At Writeback Time",
        "",
        *(f"- {item}" for item in stage6.get("allowed_inputs", [])),
        "",
        "## Explicitly Excluded",
        "",
        *(f"- {item}" for item in stage6.get("forbidden_inputs", [])),
        "",
        "## Frozen Decision Contract",
        "",
        "- The full-pool main result remains 332 beneficial / 0 harmful / 0 no-risk.",
        "- Split metadata, effect labels, downstream detector results and learned surrogate predictions are audit-only.",
        "- Defer is a first-class safety action, not a failed accept.",
        "",
        "## Paper Wording Boundary",
        "",
        "Use: high-precision safe writeback subset under a strict pre-writeback information boundary.",
        "",
        "Avoid: deployed online calibration system, high-recall automatic update, learned policy replacement, or cross-source generalization unless later evidence passes.",
        "",
    ]
    METHOD_MD.write_text("\n".join(method_text), encoding="utf-8")

    report = {
        "schema_version": "calibguard.stage12_2_method_formalization.v1",
        "ready": not failures,
        "stage": "stage12_2_method_formalization",
        "inputs": {
            "stage6_boundary": rel(STAGE6_BOUNDARY),
            "stage10_18": rel(STAGE10_18),
            "stage11_1": rel(STAGE11_1),
            "stage12_1": rel(STAGE12_1),
        },
        "outputs": {
            "report": rel(REPORT),
            "method_table": rel(TABLE),
            "method_contract": rel(METHOD_MD),
        },
        "method_contract": {
            "method_name": "constrained_selective_prewriteback_risk_control",
            "action_space": ["accept", "defer", "reject_diagnostic"],
            "main_result": {
                "beneficial": int(main_result.get("beneficial", 0) or 0),
                "harmful": int(main_result.get("harmful", 0) or 0),
                "no_risk_change": int(main_result.get("no_risk_change", 0) or 0),
            },
            "allowed_inputs": stage6.get("allowed_inputs", []),
            "forbidden_inputs": stage6.get("forbidden_inputs", []),
        },
        "stage12_2_checks": {
            "stage6_boundary_ready": bool(stage6.get("ready")),
            "stage10_18_ready": bool(stage10.get("ready")),
            "stage11_1_boundary_ready": bool(stage11.get("ready")),
            "risk_coverage_ready": bool(stage12_1.get("ready")),
            "main_result_remains_332_0_0": int(main_result.get("beneficial", 0) or 0) == 332
            and int(main_result.get("harmful", 0) or 0) == 0
            and int(main_result.get("no_risk_change", 0) or 0) == 0,
            "policy_changed": False,
            "learned_accept_added_to_main_table": False,
        },
        "claim_boundary": {
            "paper_method_formalization_only": True,
            "policy_changed": False,
            "accept_rows_changed": False,
            "labels_used_for_policy_execution": False,
        },
        "status_note": "stage12_3_i2pnet_candidate_source_transfer_preflight",
        "failures": failures,
    }
    write_json(REPORT, report)
    print(json.dumps({"ready": report["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
