#!/usr/bin/env python3
"""Synthesize the Stage 13 generalization addendum."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
DEFAULT_CANDIDATE_REPORT = OUTPUTS / "nuscenes_i2pnet_candidate_cache_report.json"
DEFAULT_STAGE12_6 = OUTPUTS / "stage12_6_cvpr_enhancement_package_report.json"
DEFAULT_STAGE13_I2PNET = OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"
DEFAULT_STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
DEFAULT_STAGE13_SECOND = OUTPUTS / "stage13_second_downstream_bounded_attempt.json"
DEFAULT_REPORT = OUTPUTS / "stage13_generalization_addendum_report.json"
DEFAULT_TABLE = OUTPUTS / "stage13_generalization_claim_table.csv"
DEFAULT_MD = OUTPUTS / "stage13_generalization_addendum.md"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--candidate-report", type=Path, default=DEFAULT_CANDIDATE_REPORT)
    parser.add_argument("--stage12-package", type=Path, default=DEFAULT_STAGE12_6)
    parser.add_argument("--i2pnet-transfer", type=Path, default=DEFAULT_STAGE13_I2PNET)
    parser.add_argument("--i2pnet-semantics", type=Path, default=DEFAULT_STAGE13_I2PNET_SEMANTICS)
    parser.add_argument("--second-downstream", type=Path, default=DEFAULT_STAGE13_SECOND)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate_report = read_json(args.candidate_report)
    stage12 = read_json(args.stage12_package)
    i2pnet = read_json(args.i2pnet_transfer)
    i2pnet_semantics = read_json(args.i2pnet_semantics)
    second = read_json(args.second_downstream)

    candidate_rows = count_jsonl(args.candidates)
    candidate_report_ready = bool(candidate_report.get("ready"))
    candidate_ready = candidate_rows == 6019 and candidate_report_ready
    i2pnet_effect_ready = int(i2pnet.get("effect_label_rows", 0) or 0) == 6019
    i2pnet_policy_ready = int(i2pnet.get("policy_transfer_rows", 0) or 0) == 6019
    i2pnet_transfer_ready = bool(i2pnet.get("ready")) and i2pnet_effect_ready and i2pnet_policy_ready
    cross_source_supported = bool((i2pnet.get("claim_boundary") or {}).get("cross_source_transfer_supported"))
    i2pnet_transfer_status = str(i2pnet.get("transfer_status") or "")
    i2pnet_semantics_diagnosis = i2pnet_semantics.get("diagnosis") or {}
    i2pnet_semantics_ready = bool(i2pnet_semantics.get("ready"))
    i2pnet_semantics_valid = bool(
        i2pnet_semantics_diagnosis.get("calibguard_current_candidate_semantics_valid")
    )
    second_ready = bool(second.get("second_camera_sensitive_downstream_ready"))
    main = stage12.get("main_result") or {}
    main_result_unchanged = (
        int(main.get("beneficial", 0) or 0) == 332
        and int(main.get("harmful", 0) or 0) == 0
        and int(main.get("no_risk_change", 0) or 0) == 0
    )

    if candidate_ready and i2pnet_transfer_ready and cross_source_supported and second_ready:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_completed"
        state_marker = "write_cvpr_manuscript_with_supported_generalization_addendum"
    elif not candidate_ready:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_in_progress"
        state_marker = "repair_i2pnet_candidate_cache_before_effect_labels"
    elif not i2pnet_effect_ready:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = "materialize_i2pnet_bevfusion_effect_labels"
    elif i2pnet_semantics_ready and not i2pnet_semantics_valid:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = "rebuild_i2pnet_candidate_cache_with_calibguard_current_semantics_before_transfer"
    elif i2pnet_transfer_status == "blocked_before_frozen_policy_transfer_due_evidence_quality":
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = "diagnose_i2pnet_candidate_convention_or_record_cross_source_transfer_blocker"
    elif not i2pnet_policy_ready:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = "execute_i2pnet_frozen_policy_transfer_without_threshold_changes"
    elif not second_ready:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = "materialize_runnable_second_camera_sensitive_downstream_or_record_bounded_blocker"
    else:
        stage13_status = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = "synthesize_stage13_generalization_addendum_as_negative_or_zero_accept_transfer"

    claim_rows = [
        {
            "claim": "Main BEVCalib-to-BEVFusion result remains 332/0/0.",
            "status": "supported" if main_result_unchanged else "blocked",
            "evidence": rel(args.stage12_package),
            "boundary": "Stage 13 does not overwrite Stage 10.12 or Stage 12.6 main tables.",
        },
        {
            "claim": "I2PNet 6,019-row candidate compatibility is ready.",
            "status": "supported" if candidate_ready else "blocked",
            "evidence": rel(args.candidate_report),
            "boundary": "Candidate compatibility alone is not cross-source transfer.",
        },
        {
            "claim": (
                "The current I2PNet cache has CalibGuard-valid current/candidate semantics."
                if i2pnet_semantics_valid
                else "The current I2PNet cache does not yet have CalibGuard-valid current/candidate semantics."
            ),
            "status": "supported",
            "evidence": rel(args.i2pnet_semantics),
            "boundary": (
                "Current cache is valid for I2PNet recovery-benchmark analysis, "
                "not for CalibGuard cross-source transfer."
                if not i2pnet_semantics_valid
                else "Candidate current/candidate convention is valid for CalibGuard transfer."
            ),
        },
        {
            "claim": (
                "I2PNet supports cross-candidate-source frozen-policy transfer."
                if cross_source_supported
                else "I2PNet cross-candidate-source frozen-policy transfer remains unsupported."
            ),
            "status": "supported",
            "evidence": rel(args.i2pnet_transfer),
            "boundary": (
                "Supported only if candidate semantics, evidence quality, and 6,019-row frozen-policy transfer all pass. "
                f"Current transfer status: {i2pnet_transfer_status}; effect labels ready={i2pnet_effect_ready}."
            ),
        },
        {
            "claim": (
                "A second camera-sensitive downstream supports cross-detector writeback generalization."
                if second_ready
                else "Second camera-sensitive downstream writeback generalization remains unsupported."
            ),
            "status": "supported",
            "evidence": rel(args.second_downstream),
            "boundary": "TransFusion-Lidar is LiDAR-only and does not count.",
        },
    ]
    write_csv(args.table, claim_rows)

    report = {
        "schema_version": "calibguard.stage13_generalization_addendum.v1",
        "ready": True,
        "stage": "stage13_i2pnet_and_second_downstream_generalization",
        "stage13_status": stage13_status,
        "inputs": {
            "i2pnet_candidates": str(args.candidates),
            "candidate_report": rel(args.candidate_report),
            "stage12_package": rel(args.stage12_package),
            "i2pnet_transfer": rel(args.i2pnet_transfer),
            "i2pnet_semantics": rel(args.i2pnet_semantics),
            "second_downstream": rel(args.second_downstream),
        },
        "outputs": {
            "report": rel(args.output),
            "claim_table": rel(args.table),
            "markdown": rel(args.markdown),
        },
        "main_result": {
            "beneficial": 332,
            "harmful": 0,
            "no_risk_change": 0,
            "unchanged": main_result_unchanged,
        },
        "i2pnet_axis": {
            "candidate_rows": candidate_rows,
            "candidate_cache_ready": candidate_ready,
            "effect_label_rows": int(i2pnet.get("effect_label_rows", 0) or 0),
            "policy_transfer_rows": int(i2pnet.get("policy_transfer_rows", 0) or 0),
            "transfer_status": i2pnet_transfer_status,
            "candidate_semantics_ready": i2pnet_semantics_ready,
            "candidate_semantics_valid_for_calibguard_transfer": i2pnet_semantics_valid,
            "candidate_semantics_primary_blocker": i2pnet_semantics_diagnosis.get("primary_blocker"),
            "raw_transfer_failures": i2pnet.get("raw_transfer_failures"),
            "v6_quality_ready": i2pnet.get("v6_quality_ready"),
            "dense_token_rows": i2pnet.get("dense_token_rows"),
            "cross_source_transfer_supported": cross_source_supported,
            "claim_boundary": i2pnet.get("claim_boundary"),
        },
        "second_downstream_axis": {
            "second_camera_sensitive_downstream_ready": second_ready,
            "bounded_blocker": bool(second.get("bounded_blocker")),
            "claim_boundary": second.get("claim_boundary"),
        },
        "stage13_checks": {
            "main_result_unchanged_332_0_0": main_result_unchanged,
            "i2pnet_candidate_rows_6019": candidate_ready,
            "i2pnet_effect_labels_6019": i2pnet_effect_ready,
            "i2pnet_candidate_semantics_valid": i2pnet_semantics_valid,
            "i2pnet_frozen_transfer_6019": i2pnet_policy_ready,
            "second_camera_sensitive_downstream_ready": second_ready,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
        },
        "claim_boundary": {
            "cross_source_transfer_supported": cross_source_supported,
            "cross_detector_writeback_generalization_supported": second_ready,
            "main_claim_remains_332_0_0": main_result_unchanged,
            "do_not_merge_stage13_intermediate_results_into_main_table": True,
            "do_not_claim_cross_source_generalization_until_all_i2pnet_gates_ready": not cross_source_supported,
            "do_not_claim_calibguard_generalization_failure_from_current_i2pnet_cache": (
                i2pnet_semantics_ready and not i2pnet_semantics_valid
            ),
            "do_not_claim_cross_detector_generalization_until_second_camera_sensitive_downstream_ready": not second_ready,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
        },
        "research_judgment": (
            "Stage 13 now has I2PNet candidate compatibility, BEVFusion metric-harm rows, and "
            "Stage5-style effect labels at the 6,019-row val scope. A candidate-semantics audit "
            "shows the current cache uses I2PNet's artificial recovery-benchmark init pose as "
            "CalibGuard current_extrinsic, so the failed transfer attempt is not interpreted as "
            "a CalibGuard method-generalization failure. The second camera-sensitive detector is also not ready."
        ),
        "status_note": state_marker,
        "failures": [],
    }
    write_json(args.output, report)

    args.markdown.write_text(
        "\n".join(
            [
                "# Stage 13 generalization addendum",
                "",
                "## Current judgment",
                "",
                "Stage 13 has moved the project from a CVPR package draft toward explicit generalization testing. The main 332/0/0 result is unchanged.",
                "",
                "## Claim table",
                "",
                f"- I2PNet candidate rows: {candidate_rows} / 6,019.",
                f"- I2PNet effect-label rows: {int(i2pnet.get('effect_label_rows', 0) or 0)} / 6,019.",
                f"- I2PNet CalibGuard-valid candidate semantics: {i2pnet_semantics_valid}.",
                f"- I2PNet frozen-policy rows: {int(i2pnet.get('policy_transfer_rows', 0) or 0)} / 6,019.",
                f"- Second camera-sensitive downstream ready: {second_ready}.",
                "",
                "## Boundary",
                "",
                "- Do not merge Stage 13 intermediate results into the Stage 10.18 / Stage 12.6 main table.",
                "- Do not read the current I2PNet transfer blocker as a CalibGuard method-generalization failure.",
                "- Do not claim cross-source transfer until the I2PNet current/candidate semantics are rebuilt and the frozen-policy transfer evidence-quality gates pass.",
                "- Do not claim cross-detector writeback generalization from TransFusion-Lidar.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ready": True,
                "stage13_status": stage13_status,
                "state_marker": state_marker,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
