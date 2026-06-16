#!/usr/bin/env python3
"""Freeze audit for Stage 4 raw direct-writeback benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "stage4_freeze_audit.json"

DIRECT_AUDIT = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_audit.json"
DIRECT_SUMMARY = ROOT / "outputs" / "nuscenes_direct_pairing_no_calibguard_summary.json"
GATES = ROOT / "outputs" / "reproduction_gate_readiness.json"
RESULTS = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"

EXPECTED_ROWS = 68298
EXPECTED_SPLITS = {
    "train": 41116,
    "val": 13602,
    "test": 13580,
}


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


def require_order(path: Path, phrases: list[str], failures: list[str]) -> None:
    if not path.exists():
        failures.append(f"missing document: {path.relative_to(ROOT)}")
        return
    text = path.read_text(encoding="utf-8")
    cursor = -1
    for phrase in phrases:
        index = text.find(phrase)
        if index < 0:
            failures.append(f"{path.relative_to(ROOT)} missing ordered phrase: {phrase}")
            return
        if index <= cursor:
            failures.append(f"{path.relative_to(ROOT)} has misplaced Stage 4 phrase: {phrase}")
            return
        cursor = index


def main() -> None:
    failures: list[str] = []
    direct_audit = read_json(DIRECT_AUDIT)
    direct_summary = read_json(DIRECT_SUMMARY)
    gates = read_json(GATES).get("routes", {})
    direct_gate = gates.get("direct_writeback_benchmark_gate", {})
    full_summary = direct_summary.get("bevcalib_to_bevfusion_existing_full", {})
    interpretation = direct_summary.get("interpretation", {})
    result_rows_on_disk = count_jsonl(RESULTS)

    require_text(
        ROOT / "README.md",
        [
            "阶段 4：建立直接写回风险基准",
            "Stage 4 冻结口径",
            "68,298 行 current-vs-candidate 原始比较",
            "标签划分只交给 Stage 5",
        ],
        failures,
    )
    require_order(
        ROOT / "README.md",
        [
            "## 阶段 4：建立直接写回风险基准",
            "## Stage 4 冻结口径",
            "## 阶段 5：构建风险最优化效果标签",
        ],
        failures,
    )
    require_text(
        ROOT / "task_plan.md",
        [
            "Stage 4 已冻结",
            "68,298 行 current-vs-candidate 原始比较",
            "Stage 4 原始结果只保留数值指标和多阈值匹配统计",
        ],
        failures,
    )
    require_text(
        ROOT / "artifact_index.md",
        [
            "Stage 4 已冻结",
            "outputs/stage4_freeze_audit.json",
            "scripts/audit_stage4_freeze.py",
            "outputs/nuscenes_bevfusion_metric_harm_10sweep.jsonl",
        ],
        failures,
    )
    require_text(
        ROOT / "docs" / "nuscenes_route.md",
        [
            "Stage 4 已冻结",
            "current-vs-candidate 原始比较",
            "标签划分交给 Stage 5",
        ],
        failures,
    )

    checks: dict[str, Any] = {
        "direct_audit_ready": bool(direct_audit.get("ready")),
        "direct_audit_formal_ready": bool(direct_audit.get("formal_ready")),
        "full_manifest_result_ready": bool(direct_audit.get("full_manifest_result_ready")),
        "manifest_order_ready": bool(direct_audit.get("manifest_order_ready")),
        "multi_threshold_fields_ready": bool(direct_audit.get("semantic_protocol_ready")),
        "legacy_label_field_rows": int(direct_audit.get("legacy_label_field_rows", 0) or 0),
        "result_rows": int(direct_audit.get("result_rows", 0) or 0),
        "manifest_rows": int(direct_audit.get("manifest_rows", 0) or 0),
        "missing_result_rows": int(direct_audit.get("missing_result_rows", 0) or 0),
        "result_rows_on_disk": result_rows_on_disk,
        "direct_summary_ready": bool(direct_summary.get("ready")),
        "canonical_summary_rows": int(full_summary.get("rows", 0) or 0),
        "split_counts": direct_audit.get("split_counts", {}),
        "direct_writeback_safe_without_guard": interpretation.get("direct_writeback_safe_without_guard"),
        "camera_fusion_downstream_sensitive": interpretation.get("camera_fusion_downstream_sensitive"),
        "gate_status": direct_gate.get("status"),
        "gate_next_action": direct_gate.get("next_action"),
        "summary_claim_boundary": direct_summary.get("claim_boundary"),
        "full_evidence_scope": full_summary.get("evidence_scope"),
    }

    if not checks["direct_audit_ready"]:
        failures.append("Stage 4 direct metric-harm audit is not ready")
    if not checks["direct_audit_formal_ready"]:
        failures.append("Stage 4 direct metric-harm audit is not formal-ready")
    if not checks["full_manifest_result_ready"]:
        failures.append("Stage 4 direct writeback results do not cover the full manifest")
    if not checks["manifest_order_ready"]:
        failures.append("Stage 4 result order drifted from the manifest")
    if not checks["multi_threshold_fields_ready"]:
        failures.append("Stage 4 rows are missing multi-threshold fields needed by Stage 5")
    if checks["legacy_label_field_rows"] != 0:
        failures.append(f"Stage 4 raw rows still contain legacy label fields: {checks['legacy_label_field_rows']}")
    for field in ("result_rows", "manifest_rows", "result_rows_on_disk", "canonical_summary_rows"):
        if checks[field] != EXPECTED_ROWS:
            failures.append(f"Stage 4 {field} drifted: {checks[field]}")
    if checks["missing_result_rows"] != 0:
        failures.append(f"Stage 4 has missing result rows: {checks['missing_result_rows']}")
    if not checks["direct_summary_ready"]:
        failures.append("Stage 4 direct pairing summary is not ready")
    if {key: int(value) for key, value in checks["split_counts"].items()} != EXPECTED_SPLITS:
        failures.append(f"Stage 4 split counts drifted: {checks['split_counts']}")
    if checks["direct_writeback_safe_without_guard"] is not False:
        failures.append("Stage 4 interpretation must say direct writeback is unsafe without a guard")
    if checks["camera_fusion_downstream_sensitive"] is not True:
        failures.append("Stage 4 interpretation must keep camera-fusion downstream sensitivity")
    if checks["gate_status"] != "ready" or checks["gate_next_action"] != "lock_raw_direct_writeback_results":
        failures.append(
            f"Stage 4 gate drifted: status={checks['gate_status']} next_action={checks['gate_next_action']}"
        )
    if "raw direct-writeback benchmark" not in str(checks["summary_claim_boundary"]):
        failures.append("Stage 4 summary must describe the raw direct-writeback benchmark")
    if "full_68298" not in str(checks["full_evidence_scope"]):
        failures.append(f"Stage 4 canonical evidence scope drifted: {checks['full_evidence_scope']}")

    result = {
        "schema_version": "calibguard.stage4_freeze.v2",
        "ready": not failures,
        "frozen": not failures,
        "freeze_label": "stage4_raw_direct_writeback_benchmark_frozen_2026_06_16",
        "claim": (
            "Stage 4 is frozen as the raw direct-writeback benchmark: BEVCalib candidate extrinsics "
            "are written into the OpenPCDet-BEVFusion official 10-sweep evaluation path and compared "
            "against the current extrinsic baseline."
        ),
        "evidence": [
            "The canonical direct-writeback result has 68,298 current-vs-candidate rows.",
            "The result covers the full manifest with zero missing rows.",
            "Each row retains the multi-threshold match fields needed by Stage 5 risk-optimal labels.",
            "Legacy label fields have been removed from the raw Stage 4 rows.",
        ],
        "boundary": [
            "Stage 4 stores raw current-vs-candidate downstream evidence only.",
            "Stage 4 no longer owns label partitioning; label partitioning is frozen in Stage 5.",
            "Downstream results remain evaluation-only and must not enter pre-writeback CalibGuard inputs.",
        ],
        "checks": checks,
        "canonical_artifacts": {
            "direct_metric_harm_results": "outputs/nuscenes_bevfusion_metric_harm_10sweep.jsonl",
            "direct_metric_harm_manifest": "outputs/nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl",
            "direct_metric_harm_audit": "outputs/nuscenes_bevfusion_metric_harm_audit.json",
            "direct_pairing_summary": "outputs/nuscenes_direct_pairing_no_calibguard_summary.json",
            "reproduction_gates": "outputs/reproduction_gate_readiness.json",
        },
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
