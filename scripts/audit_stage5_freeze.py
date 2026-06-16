#!/usr/bin/env python3
"""Freeze audit for Stage 5 risk-optimal effect labels."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "stage5_freeze_audit.json"
LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
REPORT = ROOT / "outputs" / "stage5_risk_optimal_effect_labels_report.json"

EXPECTED_ROWS = 68298
EXPECTED_PRIMARY_RISK = "R0_nuscenes_match_uniform"
EXPECTED_RISKS = (
    "R0_nuscenes_match_uniform",
    "R1_nuscenes_nds_recall_quality_proxy",
    "R2_strict_localization",
    "R3_vru_safety",
    "R4_precision_pressure",
    "R5_confidence_quality",
)
EXPECTED_PRIMARY_COUNTS = {
    "harmful": 4334,
    "beneficial": 5229,
    "no_risk_change": 58735,
}
OUTDATED_STAGE4_5_ARTIFACTS = [
    ROOT / "outputs" / "stage4_auxiliary_effect_labels.jsonl",
    ROOT / "outputs" / "stage4_auxiliary_effect_labels_report.json",
    ROOT / "outputs" / "stage4_risk_optimal_labels.jsonl",
    ROOT / "outputs" / "stage4_risk_optimal_labels_report.json",
    ROOT / "outputs" / "nuscenes_bevfusion_semantic_effect_labels.jsonl",
    ROOT / "outputs" / "nuscenes_bevfusion_semantic_effect_labels_report.json",
    ROOT / "outputs" / "detection_semantic_effect_label_protocol_audit.json",
    ROOT / "outputs" / "effect_distance_coverage_audit.json",
]
OUTDATED_STAGE4_5_SCRIPTS = [
    ROOT / "scripts" / "build_stage4_auxiliary_effect_labels.py",
    ROOT / "scripts" / "build_stage4_risk_optimal_labels.py",
    ROOT / "scripts" / "build_detection_semantic_effect_labels.py",
    ROOT / "scripts" / "audit_detection_semantic_effect_label_protocol.py",
    ROOT / "scripts" / "audit_effect_distance_coverage.py",
]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def require_text(path: Path, phrases: list[str], failures: list[str]) -> None:
    if not path.exists():
        failures.append(f"missing document: {path.relative_to(ROOT)}")
        return
    text = path.read_text(encoding="utf-8")
    for phrase in phrases:
        if phrase not in text:
            failures.append(f"{path.relative_to(ROOT)} missing phrase: {phrase}")


def label_from_delta(delta: float) -> str:
    if delta > 1e-12:
        return "harmful"
    if delta < -1e-12:
        return "beneficial"
    return "no_risk_change"


def expected_action(label: str) -> str:
    if label == "harmful":
        return "keep_current"
    if label == "beneficial":
        return "write_candidate"
    return "indifferent"


def audit_label_rows() -> tuple[int, dict[str, Counter[str]], list[dict[str, Any]]]:
    counts: dict[str, Counter[str]] = {name: Counter() for name in EXPECTED_RISKS}
    failures: list[dict[str, Any]] = []
    rows = 0
    if not LABELS.exists():
        return rows, counts, [{"reason": "missing labels file", "path": str(LABELS.relative_to(ROOT))}]
    with LABELS.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            risks = row.get("risk_optimal_labels")
            if not isinstance(risks, dict):
                failures.append({"line": line_no, "reason": "missing risk_optimal_labels"})
                continue
            primary = row.get("stage5_primary_effect_label")
            r0 = risks.get(EXPECTED_PRIMARY_RISK, {})
            if primary != r0.get("label") or row.get("semantic_effect_label") != primary:
                failures.append(
                    {
                        "line": line_no,
                        "candidate_id": row.get("candidate_id"),
                        "reason": "primary label mismatch",
                    }
                )
            for risk_name in EXPECTED_RISKS:
                item = risks.get(risk_name)
                if not isinstance(item, dict):
                    failures.append({"line": line_no, "candidate_id": row.get("candidate_id"), "reason": f"missing {risk_name}"})
                    continue
                label = str(item.get("label"))
                expected = label_from_delta(float(item.get("risk_delta", 0.0)))
                counts[risk_name][label] += 1
                if label != expected:
                    failures.append(
                        {
                            "line": line_no,
                            "candidate_id": row.get("candidate_id"),
                            "risk": risk_name,
                            "label": label,
                            "expected": expected,
                            "risk_delta": item.get("risk_delta"),
                        }
                    )
                if item.get("optimal_action") != expected_action(label):
                    failures.append(
                        {
                            "line": line_no,
                            "candidate_id": row.get("candidate_id"),
                            "risk": risk_name,
                            "reason": "bad optimal_action",
                        }
                    )
    return rows, counts, failures


def main() -> None:
    failures: list[str] = []
    report = read_json(REPORT)
    rows_on_disk, row_counts, row_failures = audit_label_rows()
    outdated_artifacts = [str(path.relative_to(ROOT)) for path in OUTDATED_STAGE4_5_ARTIFACTS if path.exists()]
    outdated_scripts = [str(path.relative_to(ROOT)) for path in OUTDATED_STAGE4_5_SCRIPTS if path.exists()]

    require_text(
        ROOT / "README.md",
        [
            "## 阶段 5：构建风险最优化效果标签",
            "Stage 5 冻结口径",
            "R0 下 harmful 4,334 行、beneficial 5,229 行、no risk change 58,735 行",
            "只保留风险最优化多 R 划分",
        ],
        failures,
    )
    require_text(
        ROOT / "task_plan.md",
        [
            "Stage 5 已冻结",
            "风险最优化多 R effect labels",
            "R1 到 R5 只做置信质量、严格定位、VRU 安全、误检压力等敏感性分析",
        ],
        failures,
    )
    require_text(
        ROOT / "artifact_index.md",
        [
            "Stage 5 已冻结",
            "outputs/stage5_freeze_audit.json",
            "outputs/stage5_risk_optimal_effect_labels_report.json",
            "scripts/build_stage5_risk_optimal_effect_labels.py",
            "scripts/audit_stage5_freeze.py",
        ],
        failures,
    )

    if not report.get("ready"):
        failures.append("Stage 5 risk-optimal report is not ready")
    if int(report.get("row_count", 0) or 0) != EXPECTED_ROWS:
        failures.append(f"Stage 5 report row count drifted: {report.get('row_count')}")
    if rows_on_disk != EXPECTED_ROWS:
        failures.append(f"Stage 5 label rows drifted: {rows_on_disk}")
    if report.get("recommended_primary_risk") != EXPECTED_PRIMARY_RISK:
        failures.append(f"Stage 5 primary risk drifted: {report.get('recommended_primary_risk')}")
    if report.get("primary_effect_label_counts") != EXPECTED_PRIMARY_COUNTS:
        failures.append(f"Stage 5 primary label counts drifted: {report.get('primary_effect_label_counts')}")
    for risk_name in EXPECTED_RISKS:
        if dict(row_counts[risk_name]) != report.get("risk_label_counts", {}).get(risk_name, {}):
            failures.append(f"Stage 5 row/report count mismatch for {risk_name}")
    if row_failures:
        failures.append(f"Stage 5 label sign/action failures: {row_failures[:5]}")
    if outdated_artifacts:
        failures.append(f"outdated Stage 4/5 artifacts still present: {outdated_artifacts}")
    if outdated_scripts:
        failures.append(f"outdated Stage 4/5 scripts still present: {outdated_scripts}")

    result = {
        "schema_version": "calibguard.stage5_freeze.v1",
        "ready": not failures,
        "frozen": not failures,
        "freeze_label": "stage5_risk_optimal_effect_labels_frozen_2026_06_16",
        "claim": (
            "Stage 5 is frozen as the risk-optimal effect-label layer. Labels are assigned by the sign "
            "of Delta R under explicit risk functions, with R0 as the paper-facing primary split."
        ),
        "checks": {
            "report_ready": bool(report.get("ready")),
            "rows_on_disk": rows_on_disk,
            "recommended_primary_risk": report.get("recommended_primary_risk"),
            "primary_effect_label_counts": report.get("primary_effect_label_counts"),
            "risk_label_counts": report.get("risk_label_counts", {}),
            "outdated_artifacts": outdated_artifacts,
            "outdated_scripts": outdated_scripts,
        },
        "canonical_artifacts": {
            "risk_optimal_effect_labels": "outputs/stage5_risk_optimal_effect_labels.jsonl",
            "risk_optimal_effect_label_report": "outputs/stage5_risk_optimal_effect_labels_report.json",
        },
        "boundary": [
            "Stage 5 labels are evaluation-only.",
            "There is no unique mathematical optimum before choosing R.",
            "R0 is the primary split; R1-R5 are sensitivity views.",
            "Only the frozen R0-R5 risk-optimal label family is canonical.",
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
