#!/usr/bin/env python3
"""Audit Stage 6 pre-writeback input boundary."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"

SMOKE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
SMOKE_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
ORDINARY_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
ORDINARY_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"
ORDINARY_W5_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w5.jsonl"
ORDINARY_W5_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w5_report.json"
ORDINARY_W7_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w7.jsonl"
ORDINARY_W7_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w7_report.json"
STAGE9_V31_EVIDENCE = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
STAGE9_V31_REPORT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048_report.json"
STAGE9_V4_EVIDENCE = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
STAGE9_V4_REPORT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048_report.json"
STAGE9_V5_EVIDENCE = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
STAGE9_V5_REPORT = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048_report.json"
RUN_SCRIPT = ROOT / "scripts" / "run_target_semantic_temporal_evidence.py"
LEAKAGE_HELPER = ROOT / "calibguard" / "leakage.py"

EXPECTED_EVIDENCE_FILES = [
    (SMOKE_EVIDENCE, SMOKE_REPORT, 216),
    (ORDINARY_EVIDENCE, ORDINARY_REPORT, 1950),
    (ORDINARY_W5_EVIDENCE, ORDINARY_W5_REPORT, 1842),
    (ORDINARY_W7_EVIDENCE, ORDINARY_W7_REPORT, 1744),
]

ADDITIONAL_PREWRITEBACK_EVIDENCE_FILES = [
    (STAGE9_V31_EVIDENCE, STAGE9_V31_REPORT, 1950, "stage9_v3_raw_geometric.v1"),
    (STAGE9_V4_EVIDENCE, STAGE9_V4_REPORT, 1950, "stage9_v4_multisweep_3d_occupancy.v1"),
    (STAGE9_V5_EVIDENCE, STAGE9_V5_REPORT, 1950, "stage9_v5_full_sensor_prewrite_features.v1"),
]

REQUIRED_TOP_LEVEL_KEYS = {
    "candidate_id",
    "sample_token",
    "split",
    "evidence_version",
    "gain_score",
    "hazard_score",
    "uncertainty_score",
    "accept_score",
    "reject_score",
    "decision",
    "decision_reason",
    "global_context",
    "token_summary",
    "top_local_tokens",
    "notes",
    "Gain_v2",
    "Hazard_v2",
    "Uncertainty_v2",
    "observability",
    "paired_projection_evidence",
    "semantic_risk_weighting",
    "temporal_evidence",
    "uncertainty_decomposition",
    "region_frame_units",
}

ALLOWED_INPUTS = [
    "current extrinsic",
    "candidate extrinsic",
    "raw image",
    "raw LiDAR point cloud",
    "frozen semantic segmentation output",
    "high-confidence semantic connected components",
    "LiDAR-to-image projection geometry",
    "same-scene temporal keyframes",
]

FORBIDDEN_INPUTS = [
    "downstream detection metrics after writeback",
    "Stage 5 effect labels",
    "GT boxes or sample annotations as guard inputs",
    "downstream detector internal features",
    "upstream confidence score as guard evidence",
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            yield line_no, json.loads(line)


def require_text(path: Path, phrases: list[str], failures: list[str]) -> None:
    if not path.exists():
        failures.append(f"missing document: {rel(path)}")
        return
    text = path.read_text(encoding="utf-8")
    for phrase in phrases:
        if phrase not in text:
            failures.append(f"{rel(path)} missing phrase: {phrase}")


def audit_evidence(path: Path, expected_rows: int) -> dict[str, Any]:
    from calibguard.leakage import find_forbidden_prewriteback_keys

    if not path.exists():
        return {
            "path": rel(path),
            "exists": False,
            "rows": 0,
            "expected_rows": expected_rows,
            "ready": False,
            "failures": [f"missing evidence file: {rel(path)}"],
        }

    rows = 0
    forbidden_rows = 0
    first_forbidden_hits: list[dict[str, Any]] = []
    missing_required_rows: list[dict[str, Any]] = []
    bad_versions: list[dict[str, Any]] = []

    for line_no, row in iter_jsonl(path):
        rows += 1
        missing = sorted(REQUIRED_TOP_LEVEL_KEYS - set(row))
        if missing and len(missing_required_rows) < 5:
            missing_required_rows.append({"line": line_no, "missing": missing})
        if row.get("evidence_version") != "stage9_paired_semantic_temporal.v2" and len(bad_versions) < 5:
            bad_versions.append({"line": line_no, "evidence_version": row.get("evidence_version")})
        matches = find_forbidden_prewriteback_keys(row)
        if matches:
            forbidden_rows += 1
            if len(first_forbidden_hits) < 5:
                first_forbidden_hits.append(
                    {
                        "line": line_no,
                        "candidate_id": row.get("candidate_id"),
                        "matches": matches[:20],
                    }
                )

    failures: list[str] = []
    if rows != expected_rows:
        failures.append(f"{rel(path)} row count drifted: {rows} != {expected_rows}")
    if forbidden_rows:
        failures.append(f"{rel(path)} has forbidden pre-writeback fields in {forbidden_rows} rows")
    if missing_required_rows:
        failures.append(f"{rel(path)} rows missing required evidence fields")
    if bad_versions:
        failures.append(f"{rel(path)} has noncanonical evidence_version rows")

    return {
        "path": rel(path),
        "exists": True,
        "rows": rows,
        "expected_rows": expected_rows,
        "forbidden_key_rows": forbidden_rows,
        "first_forbidden_hits": first_forbidden_hits,
        "missing_required_rows": missing_required_rows,
        "bad_versions": bad_versions,
        "ready": not failures,
        "failures": failures,
    }


def audit_report(path: Path, evidence_path: Path) -> dict[str, Any]:
    report = read_json(path)
    failures: list[str] = []
    if not report:
        failures.append(f"missing evidence report: {rel(path)}")
    if not report.get("ready"):
        failures.append(f"{rel(path)} is not ready")
    boundary = str(report.get("claim_boundary", ""))
    if "pre-writeback" not in boundary or "effect targets are not used here" not in boundary:
        failures.append(f"{rel(path)} does not state the Stage 6 boundary")
    if report.get("output") != rel(evidence_path):
        failures.append(f"{rel(path)} output does not match {rel(evidence_path)}")
    if int(report.get("failure_count", 0) or 0) != 0:
        failures.append(f"{rel(path)} has recorded failures")
    return {
        "path": rel(path),
        "ready": not failures,
        "rows_written": int(report.get("rows_written", 0) or 0),
        "claim_boundary": report.get("claim_boundary"),
        "failures": failures,
    }


def audit_additional_prewriteback_evidence(
    path: Path,
    report_path: Path,
    expected_rows: int,
    expected_version: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from calibguard.leakage import find_forbidden_prewriteback_keys

    evidence_failures: list[str] = []
    rows = 0
    forbidden_rows = 0
    bad_versions: list[dict[str, Any]] = []
    first_forbidden_hits: list[dict[str, Any]] = []
    if not path.exists():
        evidence_failures.append(f"missing evidence file: {rel(path)}")
    else:
        for line_no, row in iter_jsonl(path):
            rows += 1
            if row.get("evidence_version") != expected_version and len(bad_versions) < 5:
                bad_versions.append({"line": line_no, "evidence_version": row.get("evidence_version")})
            matches = find_forbidden_prewriteback_keys(row)
            if matches:
                forbidden_rows += 1
                if len(first_forbidden_hits) < 5:
                    first_forbidden_hits.append(
                        {
                            "line": line_no,
                            "candidate_id": row.get("candidate_id"),
                            "matches": matches[:20],
                        }
                    )
    if rows != expected_rows:
        evidence_failures.append(f"{rel(path)} row count drifted: {rows} != {expected_rows}")
    if bad_versions:
        evidence_failures.append(f"{rel(path)} has noncanonical evidence_version rows")
    if forbidden_rows:
        evidence_failures.append(f"{rel(path)} has forbidden pre-writeback fields in {forbidden_rows} rows")

    report = read_json(report_path)
    report_failures: list[str] = []
    if not report:
        report_failures.append(f"missing evidence report: {rel(report_path)}")
    if not report.get("ready"):
        report_failures.append(f"{rel(report_path)} is not ready")
    boundary = str(report.get("claim_boundary", ""))
    if "pre-writeback" not in boundary or "Stage 5" not in boundary or "downstream" not in boundary:
        report_failures.append(f"{rel(report_path)} does not state the Stage 6 boundary")
    if report.get("output") and report.get("output") != rel(path):
        report_failures.append(f"{rel(report_path)} output does not match {rel(path)}")
    if report.get("failures"):
        report_failures.append(f"{rel(report_path)} has recorded failures")

    evidence_check = {
        "path": rel(path),
        "exists": path.exists(),
        "rows": rows,
        "expected_rows": expected_rows,
        "expected_evidence_version": expected_version,
        "forbidden_key_rows": forbidden_rows,
        "first_forbidden_hits": first_forbidden_hits,
        "bad_versions": bad_versions,
        "ready": not evidence_failures,
        "failures": evidence_failures,
    }
    report_check = {
        "path": rel(report_path),
        "ready": not report_failures,
        "rows_written": int(report.get("rows_written", 0) or 0),
        "claim_boundary": report.get("claim_boundary"),
        "failures": report_failures,
    }
    return evidence_check, report_check


def audit_code() -> dict[str, Any]:
    failures: list[str] = []
    if not RUN_SCRIPT.exists():
        failures.append(f"missing evidence builder: {rel(RUN_SCRIPT)}")
    else:
        text = RUN_SCRIPT.read_text(encoding="utf-8")
        required = [
            "assert_no_prewriteback_leakage(payload",
            "effect targets are not used here",
            "no_gt_no_effect_targets_no_downstream_detector_features",
            "stage9_paired_semantic_temporal.v2",
        ]
        for phrase in required:
            if phrase not in text:
                failures.append(f"{rel(RUN_SCRIPT)} missing code boundary marker: {phrase}")
        if "upstream_score" in text:
            failures.append(f"{rel(RUN_SCRIPT)} still writes upstream_score into pre-writeback evidence")

    if not LEAKAGE_HELPER.exists():
        failures.append(f"missing leakage helper: {rel(LEAKAGE_HELPER)}")
    else:
        helper_text = LEAKAGE_HELPER.read_text(encoding="utf-8")
        for phrase in ["FORBIDDEN_PREWRITEBACK_KEYS", "FORBIDDEN_UPSTREAM_SCORE_KEYS", "risk_optimal_labels"]:
            if phrase not in helper_text:
                failures.append(f"{rel(LEAKAGE_HELPER)} missing forbidden-key guard: {phrase}")

    return {
        "ready": not failures,
        "evidence_builder": rel(RUN_SCRIPT),
        "leakage_helper": rel(LEAKAGE_HELPER),
        "failures": failures,
    }


def main() -> None:
    failures: list[str] = []

    require_text(
        ROOT / "README.md",
        [
            "## 阶段 6：规定 CalibGuard 的写回前输入边界",
            "允许使用的写回前证据包括",
            "禁止使用的内容包括",
            "Stage 6 已冻结",
        ],
        failures,
    )
    require_text(
        ROOT / "state.md",
        [
            "Stage 6 已冻结",
            "不能读取写回后的检测结果、GT box、effect labels 或下游模型内部特征",
        ],
        failures,
    )
    require_text(
        ROOT / "artifact_index.md",
        [
            "Stage 6 已冻结",
            "outputs/stage6_prewriteback_boundary_audit.json",
            "scripts/audit_stage6_prewriteback_boundary.py",
        ],
        failures,
    )
    evidence_checks = []
    report_checks = []
    for evidence_path, report_path, expected_rows in EXPECTED_EVIDENCE_FILES:
        evidence_check = audit_evidence(evidence_path, expected_rows)
        report_check = audit_report(report_path, evidence_path)
        evidence_checks.append(evidence_check)
        report_checks.append(report_check)
        failures.extend(evidence_check["failures"])
        failures.extend(report_check["failures"])

    additional_evidence_checks = []
    additional_report_checks = []
    for evidence_path, report_path, expected_rows, expected_version in ADDITIONAL_PREWRITEBACK_EVIDENCE_FILES:
        evidence_check, report_check = audit_additional_prewriteback_evidence(
            evidence_path,
            report_path,
            expected_rows,
            expected_version,
        )
        additional_evidence_checks.append(evidence_check)
        additional_report_checks.append(report_check)
        failures.extend(evidence_check["failures"])
        failures.extend(report_check["failures"])

    code_check = audit_code()
    failures.extend(code_check["failures"])

    result = {
        "schema_version": "calibguard.stage6_prewriteback_boundary.v1",
        "ready": not failures,
        "frozen": not failures,
        "freeze_label": "stage6_prewriteback_input_boundary_frozen_2026_06_16",
        "claim": (
            "Stage 6 is frozen as the pre-writeback input boundary: CalibGuard evidence may use only raw "
            "image/LiDAR, current and candidate extrinsics, frozen semantic segmentation, projection geometry, "
            "and same-scene temporal stability."
        ),
        "allowed_inputs": ALLOWED_INPUTS,
        "forbidden_inputs": FORBIDDEN_INPUTS,
        "evidence_checks": evidence_checks,
        "report_checks": report_checks,
        "additional_prewriteback_evidence_checks": additional_evidence_checks,
        "additional_prewriteback_report_checks": additional_report_checks,
        "code_check": code_check,
        "boundary": [
            "Stage 5 labels remain evaluation-only.",
            "Downstream detection metrics and GT annotations do not enter Stage 9 evidence.",
            "Upstream confidence scores are not retained in pre-writeback evidence payloads.",
            "Stage 10 may join labels only after frozen evidence extraction for evaluation and threshold audit.",
        ],
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "frozen": result["frozen"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
