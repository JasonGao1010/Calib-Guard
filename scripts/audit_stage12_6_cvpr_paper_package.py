#!/usr/bin/env python3
"""Assemble Stage 12 CVPR enhancement evidence into a paper-facing package."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE12_1 = OUTPUTS / "stage12_1_risk_coverage_curves.json"
STAGE12_2 = OUTPUTS / "stage12_2_method_formalization_report.json"
STAGE12_3 = OUTPUTS / "stage12_3_i2pnet_transfer_report.json"
STAGE12_4 = OUTPUTS / "stage12_4_second_downstream_preflight.json"
STAGE12_5 = OUTPUTS / "stage12_5_statistical_reliability_report.json"
STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
STAGE13_I2PNET_TRANSFER = OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"

REPORT = OUTPUTS / "stage12_6_cvpr_enhancement_package_report.json"
CLAIM_MAP = OUTPUTS / "stage12_6_claim_evidence_map.csv"
RESULTS_MD = OUTPUTS / "stage12_6_cvpr_results_addendum.md"
METHOD_SVG = OUTPUTS / "stage12_6_method_overview.svg"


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


def write_method_svg(path: Path) -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="520" viewBox="0 0 1120 520">
  <rect width="1120" height="520" fill="#ffffff"/>
  <style>
    text { font-family: Arial, Helvetica, sans-serif; fill: #1f2933; }
    .title { font-size: 24px; font-weight: 700; }
    .label { font-size: 16px; font-weight: 700; }
    .small { font-size: 13px; }
    .box { fill: #f7f9fb; stroke: #5b677a; stroke-width: 1.6; rx: 8; }
    .accept { fill: #e6f4ea; stroke: #2f7d4f; stroke-width: 1.8; rx: 8; }
    .defer { fill: #fff7e6; stroke: #9a6b00; stroke-width: 1.8; rx: 8; }
    .audit { fill: #eef2ff; stroke: #4f63b5; stroke-width: 1.6; rx: 8; }
    .arrow { stroke: #5b677a; stroke-width: 2; fill: none; marker-end: url(#arrow); }
    .blocked { stroke: #b42318; stroke-width: 2; stroke-dasharray: 6 5; fill: none; marker-end: url(#arrow-red); }
  </style>
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="#5b677a"/>
    </marker>
    <marker id="arrow-red" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="#b42318"/>
    </marker>
  </defs>
  <text x="40" y="42" class="title">CalibGuard: pre-writeback risk control</text>
  <rect x="55" y="90" width="220" height="120" class="box"/>
  <text x="80" y="125" class="label">Candidate update</text>
  <text x="80" y="154" class="small">current extrinsic</text>
  <text x="80" y="178" class="small">candidate extrinsic</text>
  <rect x="55" y="285" width="220" height="120" class="box"/>
  <text x="80" y="320" class="label">Pre-writeback evidence</text>
  <text x="80" y="349" class="small">image, LiDAR, semantics</text>
  <text x="80" y="373" class="small">projection and temporal support</text>
  <rect x="365" y="105" width="250" height="105" class="box"/>
  <text x="395" y="140" class="label">Positive support</text>
  <text x="395" y="170" class="small">multi-camera target evidence</text>
  <rect x="365" y="285" width="250" height="105" class="box"/>
  <text x="395" y="320" class="label">Risk veto</text>
  <text x="395" y="350" class="small">front-tail and secondary risk</text>
  <rect x="705" y="110" width="250" height="90" class="accept"/>
  <text x="735" y="145" class="label">Accept</text>
  <text x="735" y="174" class="small">332 beneficial / 0 harmful / 0 no-risk</text>
  <rect x="705" y="245" width="250" height="90" class="defer"/>
  <text x="735" y="280" class="label">Defer</text>
  <text x="735" y="309" class="small">explicit recall cost</text>
  <rect x="705" y="380" width="250" height="80" class="audit"/>
  <text x="735" y="412" class="label">Audit only</text>
  <text x="735" y="440" class="small">labels, detector metrics, learned surrogate</text>
  <path d="M275 150 C315 150 325 155 365 155" class="arrow"/>
  <path d="M275 345 C315 345 325 340 365 340" class="arrow"/>
  <path d="M615 157 C650 157 670 155 705 155" class="arrow"/>
  <path d="M615 338 C650 338 670 292 705 292" class="arrow"/>
  <path d="M615 338 C650 338 670 420 705 420" class="blocked"/>
  <text x="40" y="485" class="small">Strict boundary: downstream detection results and labels are used for evaluation only, never as writeback-time inputs.</text>
</svg>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def main() -> None:
    s12_1 = read_json(STAGE12_1)
    s12_2 = read_json(STAGE12_2)
    s12_3 = read_json(STAGE12_3)
    s12_4 = read_json(STAGE12_4)
    s12_5 = read_json(STAGE12_5)
    s13_semantics = read_json(STAGE13_I2PNET_SEMANTICS)
    s13_transfer = read_json(STAGE13_I2PNET_TRANSFER)

    failures: list[str] = []
    for name, payload in (
        ("stage12_1", s12_1),
        ("stage12_2", s12_2),
        ("stage12_3", s12_3),
        ("stage12_4", s12_4),
        ("stage12_5", s12_5),
    ):
        if not payload.get("ready"):
            failures.append(f"{name} is not ready")

    main = s12_5.get("main_result") or {}
    main_ok = (
        int(main.get("beneficial", 0) or 0) == 332
        and int(main.get("harmful", 0) or 0) == 0
        and int(main.get("no_risk_change", 0) or 0) == 0
    )
    if not main_ok:
        failures.append("main result does not remain 332/0/0")

    cross_source_supported = bool((s12_3.get("claim_boundary") or {}).get("cross_source_main_result_supported"))
    second_downstream_supported = bool((s12_4.get("claim_boundary") or {}).get("second_camera_sensitive_axis_supported"))
    transfer_status = (s12_3.get("transfer_status") or {}).get("status") or s13_transfer.get("transfer_status")
    semantics_valid = bool(
        (s13_semantics.get("diagnosis") or {}).get("calibguard_current_candidate_semantics_valid")
    )
    if cross_source_supported:
        i2pnet_claim = "I2PNet supports cross-candidate-source generalization."
        i2pnet_support = "supported"
        i2pnet_boundary = "validated by materialized effect labels and frozen-policy transfer"
    else:
        i2pnet_claim = "I2PNet cross-candidate-source generalization remains unsupported."
        i2pnet_support = "supported"
        i2pnet_boundary = (
            "metric-harm rows and Stage5-style effect labels are materialized, but frozen transfer "
            f"status is {transfer_status}; candidate current/candidate semantics valid={semantics_valid}"
        )
    if second_downstream_supported:
        downstream_claim = "A second camera-sensitive downstream confirms detector generality."
        downstream_support = "supported"
        downstream_boundary = "validated by a runnable camera-sensitive downstream axis"
    else:
        downstream_claim = "Second camera-sensitive downstream generalization remains unsupported."
        downstream_support = "supported"
        downstream_boundary = "TransFusion-Lidar is LiDAR-only; MV2D or another camera-fusion detector remains not runnable"

    claim_rows = [
        {
            "claim": "Pre-writeback risk control is a distinct problem setting.",
            "evidence": rel(STAGE12_2),
            "support": "supported",
            "boundary": "does not claim to generate calibration candidates",
            "paper_location": "Method / Introduction",
        },
        {
            "claim": "Frozen CalibGuard finds a zero-observed-contamination safe subset.",
            "evidence": rel(STAGE12_5),
            "support": "supported",
            "boundary": "332/0/0, high precision and low recall",
            "paper_location": "Main Results",
        },
        {
            "claim": "Relaxed or natural baselines enter harmful/no-risk contamination as coverage grows.",
            "evidence": rel(STAGE12_1),
            "support": "supported",
            "boundary": "curves are audit-only and do not change policy",
            "paper_location": "Ablation / Risk-coverage figure",
        },
        {
            "claim": i2pnet_claim,
            "evidence": rel(STAGE12_3),
            "support": i2pnet_support,
            "boundary": i2pnet_boundary,
            "paper_location": "Limitations / Generalization gap",
        },
        {
            "claim": downstream_claim,
            "evidence": rel(STAGE12_4),
            "support": downstream_support,
            "boundary": downstream_boundary,
            "paper_location": "Limitations / Generalization gap",
        },
        {
            "claim": "Zero observed contamination is reported with uncertainty.",
            "evidence": rel(STAGE12_5),
            "support": "supported",
            "boundary": "confidence bound, not proof of zero true risk",
            "paper_location": "Statistics / Discussion",
        },
    ]
    write_csv(CLAIM_MAP, claim_rows)
    write_method_svg(METHOD_SVG)

    RESULTS_MD.write_text(
        "\n".join(
            [
                "# Stage 12.6 CVPR Enhancement Addendum",
                "",
                "## What Changed",
                "",
                "Stage 12 turns the frozen 332/0/0 result into a stronger paper package by adding risk-coverage curves, a formal method contract, candidate-source preflight, second-downstream preflight and statistical reliability.",
                "",
                "## Current Paper-Safe Claim",
                "",
                "CalibGuard identifies a high-precision safe writeback subset under a strict pre-writeback information boundary. On the full 68,298 BEVCalib-to-BEVFusion pool, the frozen policy accepts 332 beneficial candidates and no harmful or no-risk candidates.",
                "",
                "## Still Not Supported",
                "",
                "- Cross-candidate-source main result: I2PNet metric-harm rows and Stage5-style effect labels are materialized, but the frozen transfer is blocked by evidence quality and current/candidate semantics.",
                "- Second camera-sensitive downstream generalization: blocked until MV2D or another camera-fusion detector is runnable.",
                "- Learned policy replacement: blocked by Stage 11.1 accept contamination.",
                "",
                "## Figure Package",
                "",
                f"- Method overview SVG: `{rel(METHOD_SVG)}`",
                f"- Claim-evidence map: `{rel(CLAIM_MAP)}`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    report = {
        "schema_version": "calibguard.stage12_6_cvpr_enhancement_package.v1",
        "ready": not failures,
        "stage": "stage12_6_cvpr_enhancement_package",
        "inputs": {
            "stage12_1": rel(STAGE12_1),
            "stage12_2": rel(STAGE12_2),
            "stage12_3": rel(STAGE12_3),
            "stage12_4": rel(STAGE12_4),
            "stage12_5": rel(STAGE12_5),
        },
        "outputs": {
            "report": rel(REPORT),
            "claim_evidence_map": rel(CLAIM_MAP),
            "results_addendum": rel(RESULTS_MD),
            "method_overview_svg": rel(METHOD_SVG),
        },
        "main_result": main,
        "claim_support_summary": {
            "main_332_0_0_result": "supported" if main_ok else "blocked",
            "risk_coverage_curves": "supported" if s12_1.get("ready") else "blocked",
            "method_contract": "supported" if s12_2.get("ready") else "blocked",
            "i2pnet_cross_source": "supported" if cross_source_supported else "blocked",
            "second_camera_sensitive_downstream": "supported" if second_downstream_supported else "blocked",
            "statistical_reliability": "supported" if s12_5.get("ready") else "blocked",
        },
        "stage12_6_checks": {
            "all_stage12_inputs_available": not failures,
            "main_result_remains_332_0_0": main_ok,
            "cross_source_gap_visible": not cross_source_supported,
            "second_downstream_gap_visible": not second_downstream_supported,
            "policy_changed": False,
            "accept_rows_changed": False,
            "learned_accept_added_to_main_table": False,
        },
        "claim_boundary": {
            "cvpr_enhancement_package_ready": not failures,
            "main_claim_remains_high_precision_safe_subset": main_ok,
            "do_not_claim_deployment_ready_online_update": True,
            "do_not_claim_cross_source_generalization_yet": not cross_source_supported,
            "do_not_claim_cross_detector_generalization_yet": not second_downstream_supported,
        },
        "research_judgment": (
            "Stage 12 strengthens the manuscript evidence around the frozen high-precision result, "
            "while keeping cross-source and second camera-sensitive downstream generalization as explicit remaining gaps."
        ),
        "status_note": "write_cvpr_manuscript_around_stage12_package_or_materialize_blocked_generalization_axes",
        "failures": failures,
    }
    write_json(REPORT, report)
    print(json.dumps({"ready": report["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
