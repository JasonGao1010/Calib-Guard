#!/usr/bin/env python3
"""Freeze audit for CalibGuard Stage 3 downstream evaluation foundation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "stage3_freeze_audit.json"

DOWNSTREAM = ROOT / "outputs" / "nuscenes_downstream_sota_reproduction.json"
GATES = ROOT / "outputs" / "reproduction_gate_readiness.json"

EXPECTED_ROUTES = {
    "OpenPCDet-BEVFusion-official-10sweep",
    "OpenPCDet-TransFusion-Lidar-official-10sweep",
}
EXPECTED_MODELS = {
    "OpenPCDet-BEVFusion",
    "OpenPCDet-TransFusion-Lidar",
}
EXPECTED_METRICS = {
    "openpcdet_bevfusion": {
        "mean_ap": 0.6775394035550371,
        "nd_score": 0.7097998604167182,
        "val_samples": 6019,
        "max_sweeps": 10,
    },
    "openpcdet_transfusion_lidar": {
        "mean_ap": 0.6456352684759985,
        "nd_score": 0.6943506434922179,
        "val_samples": 6019,
        "max_sweeps": 10,
    },
}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def require_text(path: Path, phrases: list[str], failures: list[str]) -> None:
    if not path.exists():
        failures.append(f"missing document: {path.relative_to(ROOT)}")
        return
    text = path.read_text(encoding="utf-8")
    for phrase in phrases:
        if phrase not in text:
            failures.append(f"{path.relative_to(ROOT)} missing phrase: {phrase}")


def close_enough(actual: Any, expected: float, tolerance: float = 1e-9) -> bool:
    try:
        return abs(float(actual) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def metric_block(downstream: dict[str, Any], name: str) -> dict[str, Any]:
    return (
        downstream.get("evidence", {})
        .get(name, {})
        .get("official_10sweep_metrics", {})
    )


def main() -> None:
    failures: list[str] = []
    downstream = read_json(DOWNSTREAM)
    gates = read_json(GATES).get("routes", {})
    downstream_gate = gates.get("nuscenes_downstream_gate", {})

    require_text(
        ROOT / "README.md",
        [
            "阶段 3：复现下游检测作为评估对象",
            "Stage 3 冻结口径",
            "BEVFusion 和 TransFusion-Lidar",
            "只用于事后 evaluation",
            "当前不声明 MV2D 或 SparseLIF 路线已经复现",
        ],
        failures,
    )
    require_text(
        ROOT / "task_plan.md",
        [
            "Stage 3 已冻结",
            "BEVFusion 和 TransFusion-Lidar 的 10-sweep full val 公开权重评估已复核",
        ],
        failures,
    )
    require_text(
        ROOT / "artifact_index.md",
        [
            "Stage 3 冻结审计",
            "outputs/stage3_freeze_audit.json",
        ],
        failures,
    )
    require_text(
        ROOT / "docs" / "nuscenes_route.md",
        [
            "Stage 3 已冻结",
            "不进入写回前判断",
            "不声明 MV2D 或 SparseLIF 已复现",
        ],
        failures,
    )

    selected_models = set(downstream.get("selected_models", []))
    reproduced_routes = set(downstream.get("reproduced_downstream_routes", []))
    blockers = downstream.get("blockers", [])
    non_selected_route_gaps = downstream.get("non_selected_route_gaps", [])

    checks: dict[str, Any] = {
        "downstream_ready": bool(downstream.get("ready")),
        "runtime_assets_ready": bool(downstream.get("runtime_assets_ready")),
        "official_10sweep_data_ready": bool(downstream.get("official_10sweep_data_ready")),
        "official_10sweep_eval_ready": bool(downstream.get("official_10sweep_eval_ready")),
        "downstream_two_route_ready": bool(downstream.get("downstream_two_route_ready")),
        "selected_models": sorted(selected_models),
        "reproduced_downstream_routes": sorted(reproduced_routes),
        "blockers": blockers,
        "non_selected_route_gaps": non_selected_route_gaps,
        "gate_status": downstream_gate.get("status"),
        "gate_next_action": downstream_gate.get("next_action"),
    }

    if not checks["downstream_ready"]:
        failures.append("Stage 3 downstream route is not ready")
    if not checks["runtime_assets_ready"]:
        failures.append("Stage 3 runtime assets are not ready")
    if not checks["official_10sweep_data_ready"]:
        failures.append("Stage 3 official 10-sweep data is not ready")
    if not checks["official_10sweep_eval_ready"]:
        failures.append("Stage 3 official 10-sweep evaluation is not ready")
    if not checks["downstream_two_route_ready"]:
        failures.append("Stage 3 needs both selected downstream routes ready")
    if selected_models != EXPECTED_MODELS:
        failures.append(f"Stage 3 selected models drifted: {sorted(selected_models)}")
    if reproduced_routes != EXPECTED_ROUTES:
        failures.append(f"Stage 3 reproduced routes drifted: {sorted(reproduced_routes)}")
    if blockers:
        failures.append(f"Stage 3 selected-route blockers are not empty: {blockers}")
    required_boundary_bits = ("MV2D", "SparseLIF")
    if not all(any(bit in str(item) for item in non_selected_route_gaps) for bit in required_boundary_bits):
        failures.append("Stage 3 non-selected MV2D/SparseLIF boundary is not recorded")
    if checks["gate_status"] != "ready" or checks["gate_next_action"] != "lock_downstream_models":
        failures.append(
            f"Stage 3 gate drifted: status={checks['gate_status']} next_action={checks['gate_next_action']}"
        )

    metrics: dict[str, dict[str, Any]] = {}
    for name, expected in EXPECTED_METRICS.items():
        block = metric_block(downstream, name)
        metrics[name] = {
            "mean_ap": block.get("mean_ap"),
            "nd_score": block.get("nd_score"),
            "val_samples": block.get("val_samples"),
            "max_sweeps": block.get("max_sweeps"),
            "path": block.get("path"),
            "claim_boundary": block.get("claim_boundary"),
        }
        if not block.get("exists"):
            failures.append(f"Stage 3 {name} metrics file is missing")
        for metric_name in ("mean_ap", "nd_score"):
            if not close_enough(block.get(metric_name), expected[metric_name]):
                failures.append(
                    f"Stage 3 {name} {metric_name} drifted: {block.get(metric_name)}"
                )
        for field in ("val_samples", "max_sweeps"):
            if int(block.get(field, 0) or 0) != int(expected[field]):
                failures.append(
                    f"Stage 3 {name} {field} drifted: {block.get(field)}"
                )
        if "not_training_from_scratch" not in str(block.get("claim_boundary", "")):
            failures.append(f"Stage 3 {name} must keep public-checkpoint boundary")

    result = {
        "schema_version": "calibguard.stage3_freeze.v1",
        "ready": not failures,
        "frozen": not failures,
        "freeze_label": "stage3_downstream_evaluation_frozen_2026_06_15",
        "claim": (
            "Stage 3 is frozen as a downstream evaluation foundation using "
            "OpenPCDet-BEVFusion and OpenPCDet-TransFusion-Lidar official "
            "10-sweep full-val public-checkpoint metrics."
        ),
        "boundary": [
            "These downstream results are evaluation-only and must not enter pre-writeback CalibGuard inputs.",
            "Do not claim MV2D or SparseLIF has been reproduced in this workspace.",
            "Do not claim detector training-from-scratch reproduction; this is released-checkpoint evaluation.",
        ],
        "checks": checks,
        "metrics": metrics,
        "canonical_artifacts": {
            "downstream_route": "outputs/nuscenes_downstream_sota_reproduction.json",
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
