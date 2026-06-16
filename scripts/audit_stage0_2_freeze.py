#!/usr/bin/env python3
"""Freeze audit for CalibGuard Stage 0-2 foundation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OUTPUT = ROOT / "outputs" / "stage0_2_freeze_audit.json"
CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"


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
            failures.append(f"{path.relative_to(ROOT)} has misplaced freeze phrase: {phrase}")
            return
        cursor = index


def main() -> None:
    failures: list[str] = []
    trainval = read_json(ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json")
    ten_sweep = read_json(ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json")
    temporal = read_json(ROOT / "outputs" / "temporal_window_readiness.json")
    bevcalib_full = read_json(ROOT / "outputs" / "bevcalib_nuscenes_official_eval_full_b1_seed20260606.json")
    bevcalib_compare = read_json(ROOT / "outputs" / "bevcalib_nuscenes_paper_reproduction_comparison.json")
    upstream = read_json(ROOT / "outputs" / "nuscenes_upstream_sota_reproduction.json")
    i2pnet_split = read_json(ROOT / "outputs" / "i2pnet_nuscenes_split_report.json")
    i2pnet_audit = read_json(ROOT / "outputs" / "i2pnet_feasibility_audit.json")
    gates = read_json(ROOT / "outputs" / "reproduction_gate_readiness.json").get("routes", {})
    governance = read_json(ROOT / "outputs" / "workspace_data_governance_audit.json")
    candidate_rows = count_jsonl(CANDIDATES)

    require_text(
        ROOT / "README.md",
        [
            "阶段 0：确定研究对象和系统位置",
            "阶段 1：固定真实数据和样本范围",
            "阶段 2：生成候选外参",
            "Stage 0 冻结口径",
            "Stage 1 冻结口径",
            "Stage 2 冻结口径",
            "Stage 1 不再作为开放问题反复改口",
            "选定上游候选来源已复现、可审计",
            "不能扩写成所有上游方法都已完整复现",
        ],
        failures,
    )
    require_order(
        ROOT / "README.md",
        [
            "## 阶段 0：确定研究对象和系统位置",
            "## Stage 0 冻结口径",
            "## 阶段 1：固定真实数据和样本范围",
            "## Stage 1 冻结口径",
            "## 阶段 2：生成候选外参",
            "## Stage 2 冻结口径",
            "## 阶段 3：复现下游检测作为评估对象",
        ],
        failures,
    )
    require_text(
        ROOT / "task_plan.md",
        [
            "Stage 0 已冻结",
            "Stage 1 已冻结",
            "Stage 2 已冻结",
            "选定上游候选来源可复现、可审计",
            "不能声明所有上游方法都完整复现",
        ],
        failures,
    )
    require_text(
        ROOT / "artifact_index.md",
        [
            "Stage 0 / Stage 1 / Stage 2 拆分冻结审计",
            "outputs/stage0_2_freeze_audit.json",
        ],
        failures,
    )
    require_text(
        ROOT / "docs" / "nuscenes_route.md",
        [
            "Stage 0 已冻结",
            "Stage 1 已冻结",
            "Stage 2 已冻结",
            "选定上游候选来源已经可复现、可审计",
        ],
        failures,
    )

    checks = {
        "stage0_position_frozen": True,
        "stage1_trainval_ready": bool(trainval.get("ready_for_full_trainval")),
        "stage1_official_10sweep_ready": bool(ten_sweep.get("official_10sweep_ready")),
        "stage1_temporal_window_ready": bool(temporal.get("ready")),
        "stage2_candidate_rows": candidate_rows,
        "stage2_bevcalib_full_eval_ready": bool(bevcalib_full.get("ready")),
        "stage2_bevcalib_eval_rows": int(bevcalib_full.get("counts", {}).get("rows_evaluated", 0) or 0),
        "stage2_bevcalib_batch_size": int(bevcalib_full.get("protocol", {}).get("batch_size", 0) or 0),
        "stage2_bevcalib_reported_precision_match": bool(bevcalib_compare.get("reported_precision_match")),
        "stage2_bevcalib_exact_hidden_values_claimed": bool(bevcalib_compare.get("exact_table_match")),
        "stage2_i2pnet_split_ready": bool(i2pnet_split.get("ready")),
        "stage2_i2pnet_val_rows": int(i2pnet_split.get("val_rows", 0) or 0),
        "stage2_i2pnet_second_axis_ready": bool(i2pnet_audit.get("ready_as_second_upstream_reproduction")),
        "data_gate_status": gates.get("nuscenes_data_gate", {}).get("status"),
        "upstream_gate_status": gates.get("nuscenes_upstream_gate", {}).get("status"),
        "workspace_data_governance_ready": bool(governance.get("ready")),
        "all_candidate_upstreams_reproduced": bool(upstream.get("all_candidate_upstreams_reproduced")),
    }

    if not checks["stage1_trainval_ready"]:
        failures.append("Stage 1 trainval data is not ready")
    if not checks["stage1_official_10sweep_ready"]:
        failures.append("Stage 1 official 10-sweep input is not ready")
    if not checks["stage1_temporal_window_ready"]:
        failures.append("Stage 1 temporal window evidence is not ready")
    if checks["stage2_candidate_rows"] != 68298:
        failures.append(f"Stage 2 candidate cache rows drifted: {checks['stage2_candidate_rows']}")
    if not checks["stage2_bevcalib_full_eval_ready"]:
        failures.append("Stage 2 BEVCalib full eval is not ready")
    if checks["stage2_bevcalib_eval_rows"] != 6830:
        failures.append(f"Stage 2 BEVCalib eval rows drifted: {checks['stage2_bevcalib_eval_rows']}")
    if checks["stage2_bevcalib_batch_size"] != 1:
        failures.append(f"Stage 2 BEVCalib eval must stay on upstream default batch=1, got {checks['stage2_bevcalib_batch_size']}")
    if not checks["stage2_bevcalib_reported_precision_match"]:
        failures.append("Stage 2 BEVCalib paper-table reported precision match is not ready")
    if checks["stage2_bevcalib_exact_hidden_values_claimed"]:
        failures.append("Stage 2 must not claim hidden unrounded BEVCalib values are exactly identical")
    if not checks["stage2_i2pnet_split_ready"] or checks["stage2_i2pnet_val_rows"] != 6019:
        failures.append(f"Stage 2 I2PNet val split drifted: ready={checks['stage2_i2pnet_split_ready']} rows={checks['stage2_i2pnet_val_rows']}")
    if not checks["stage2_i2pnet_second_axis_ready"]:
        failures.append("Stage 2 I2PNet second upstream axis is not ready")
    if checks["data_gate_status"] != "ready" or checks["upstream_gate_status"] != "ready":
        failures.append(f"Stage 0-2 gate status drifted: data={checks['data_gate_status']} upstream={checks['upstream_gate_status']}")
    if not checks["workspace_data_governance_ready"]:
        failures.append("Workspace data governance is not ready")
    if checks["all_candidate_upstreams_reproduced"]:
        failures.append("Stage 2 boundary drift: all upstream methods must not be claimed as fully reproduced")

    result = {
        "schema_version": "calibguard.stage0_2_freeze.v2",
        "ready": not failures,
        "frozen": not failures,
        "split_freeze": True,
        "freeze_label": "stage0_2_foundation_frozen_2026_06_15",
        "stages": {
            "stage0": {
                "claim": "CalibGuard is frozen as the pre-writeback safety gate for candidate extrinsic updates.",
                "evidence": [
                    "README and route docs keep CalibGuard at the pre-writeback decision point.",
                    "The fixed output actions are accept, defer, and reject.",
                ],
                "boundary": [
                    "Do not turn CalibGuard into a new calibration network.",
                    "Do not turn CalibGuard into a new detector.",
                    "Do not use downstream metrics, effect labels, or GT boxes as pre-writeback inputs.",
                ],
                "checks": {
                    "stage0_position_frozen": checks["stage0_position_frozen"],
                },
            },
            "stage1": {
                "claim": "nuScenes trainval, official 10-sweep inputs, candidate cache, and 3-frame windows are ready.",
                "evidence": [
                    "nuScenes trainval is ready.",
                    "Official 10-sweep inputs are ready.",
                    "3-frame same-scene windows are ready.",
                ],
                "boundary": [
                    "Do not claim cross-dataset generalization from this data gate.",
                    "Do not reopen single-keyframe, low-sweep, or diagnostic batches as the current data foundation.",
                ],
                "checks": {
                    "stage1_trainval_ready": checks["stage1_trainval_ready"],
                    "stage1_official_10sweep_ready": checks["stage1_official_10sweep_ready"],
                    "stage1_temporal_window_ready": checks["stage1_temporal_window_ready"],
                    "data_gate_status": checks["data_gate_status"],
                },
            },
            "stage2": {
                "claim": "Selected upstream candidate sources are reproduced and auditable at paper-table reported precision.",
                "evidence": [
                    "BEVCalib candidate cache has 68,298 rows.",
                    "BEVCalib full-val evaluation has 6,830 rows and matches the paper table at reported precision.",
                    "I2PNet val split has 6,019 rows and is retained as the second upstream axis.",
                ],
                "boundary": [
                    "Do not claim hidden unrounded BEVCalib numbers are bit-identical to the paper.",
                    "Do not claim every upstream calibration method has been fully reproduced.",
                    "Do not reopen batch=16 or diagnostic artifacts as active Stage 2 evidence.",
                ],
                "checks": {
                    "stage2_candidate_rows": checks["stage2_candidate_rows"],
                    "stage2_bevcalib_full_eval_ready": checks["stage2_bevcalib_full_eval_ready"],
                    "stage2_bevcalib_eval_rows": checks["stage2_bevcalib_eval_rows"],
                    "stage2_bevcalib_batch_size": checks["stage2_bevcalib_batch_size"],
                    "stage2_bevcalib_reported_precision_match": checks["stage2_bevcalib_reported_precision_match"],
                    "stage2_bevcalib_exact_hidden_values_claimed": checks["stage2_bevcalib_exact_hidden_values_claimed"],
                    "stage2_i2pnet_split_ready": checks["stage2_i2pnet_split_ready"],
                    "stage2_i2pnet_val_rows": checks["stage2_i2pnet_val_rows"],
                    "stage2_i2pnet_second_axis_ready": checks["stage2_i2pnet_second_axis_ready"],
                    "upstream_gate_status": checks["upstream_gate_status"],
                    "all_candidate_upstreams_reproduced": checks["all_candidate_upstreams_reproduced"],
                },
            },
        },
        "claim": {
            "stage0": "CalibGuard is the pre-writeback safety gate for candidate extrinsic updates.",
            "stage1": "nuScenes trainval, official 10-sweep inputs, candidate cache, and 3-frame windows are ready.",
            "stage2": "Selected upstream candidate sources are reproduced and auditable at paper-table reported precision.",
        },
        "boundary": [
            "Do not claim hidden unrounded BEVCalib numbers are bit-identical to the paper.",
            "Do not claim every upstream calibration method has been fully reproduced.",
            "Do not reopen batch=16 or diagnostic artifacts as active Stage 2 evidence.",
        ],
        "checks": checks,
        "canonical_artifacts": {
            "bevcalib_full_eval": "outputs/bevcalib_nuscenes_official_eval_full_b1_seed20260606.json",
            "bevcalib_paper_comparison": "outputs/bevcalib_nuscenes_paper_reproduction_comparison.json",
            "i2pnet_split": "outputs/i2pnet_nuscenes_split_report.json",
            "upstream_route": "outputs/nuscenes_upstream_sota_reproduction.json",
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
