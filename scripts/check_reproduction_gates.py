#!/usr/bin/env python3
"""Check nuScenes reproduction and CalibGuard route readiness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from semantic_temporal_readiness_common import build_state, gate_status, write_result


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OUTPUT = ROOT / "outputs" / "reproduction_gate_readiness.json"
TRAINVAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> None:
    state = build_state()
    trainval = read_json(ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json")
    ten_sweep = read_json(ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json")
    upstream = read_json(ROOT / "outputs" / "nuscenes_upstream_sota_reproduction.json")
    downstream = read_json(ROOT / "outputs" / "nuscenes_downstream_sota_reproduction.json")
    i2pnet = read_json(ROOT / "outputs" / "i2pnet_feasibility_audit.json")
    direct_audit = read_json(ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_audit.json")
    direct_summary = read_json(ROOT / "outputs" / "nuscenes_direct_pairing_no_calibguard_summary.json")
    stage5_freeze = read_json(ROOT / "outputs" / "stage5_freeze_audit.json")
    stage5_report = read_json(ROOT / "outputs" / "stage5_risk_optimal_effect_labels_report.json")
    stage6_boundary = read_json(ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json")

    candidate_rows = count_jsonl(TRAINVAL_CANDIDATES)
    data_ready = bool(trainval.get("ready_for_full_trainval")) and bool(ten_sweep.get("official_10sweep_ready"))
    upstream_two_route_ready = bool(upstream.get("upstream_two_route_ready")) or bool(
        i2pnet.get("ready_as_second_upstream_reproduction")
    )
    upstream_ready = bool(upstream.get("ready")) and candidate_rows > 0 and upstream_two_route_ready
    downstream_ready = bool(downstream.get("ready")) and bool(downstream.get("downstream_two_route_ready"))
    direct_ready = (
        bool(direct_audit.get("ready"))
        and bool(direct_audit.get("full_manifest_result_ready"))
        and bool(direct_summary.get("ready"))
    )
    effect_ready = bool(stage5_freeze.get("ready")) and bool(stage5_freeze.get("frozen")) and bool(
        stage5_report.get("ready")
    )

    routes = {
        "nuscenes_data_gate": {
            "status": gate_status(data_ready),
            "checks": {
                "ready_for_full_trainval": bool(trainval.get("ready_for_full_trainval")),
                "official_10sweep_ready": bool(ten_sweep.get("official_10sweep_ready")),
                "temporal_window_ready": state["temporal_window"]["ready"],
            },
            "next_action": "lock_data" if data_ready else "repair_or_mount_nuscenes_trainval_data",
        },
        "nuscenes_upstream_gate": {
            "status": gate_status(upstream_ready, bool(upstream.get("ready")) or candidate_rows > 0),
            "checks": {
                "candidate_rows": candidate_rows,
                "upstream_two_route_ready": upstream_two_route_ready,
                "i2pnet_ready_as_second_upstream": bool(i2pnet.get("ready_as_second_upstream_reproduction")),
            },
            "next_action": "lock_upstream_sources" if upstream_ready else "repair_upstream_reproduction",
        },
        "nuscenes_downstream_gate": {
            "status": gate_status(downstream_ready),
            "checks": {
                "downstream_two_route_ready": bool(downstream.get("downstream_two_route_ready")),
                "official_10sweep_eval_ready": bool(downstream.get("official_10sweep_eval_ready")),
            },
            "next_action": "lock_downstream_models" if downstream_ready else "repair_downstream_reproduction",
        },
        "direct_writeback_benchmark_gate": {
            "status": gate_status(direct_ready, bool(direct_audit.get("ready"))),
            "checks": {
                "raw_current_candidate_comparison_ready": direct_ready,
                "result_rows": int(direct_audit.get("result_rows", 0) or 0),
                "missing_rows": int(direct_audit.get("missing_result_rows", 0) or 0),
                "direct_pairing_summary_ready": bool(direct_summary.get("ready")),
            },
            "next_action": "lock_raw_direct_writeback_results" if direct_ready else "repair_direct_writeback_benchmark",
        },
        "semantic_effect_benchmark_gate": {
            "status": gate_status(effect_ready, bool(stage5_report.get("ready"))),
            "checks": {
                "stage5_frozen": effect_ready,
                "classified_rows": int(stage5_report.get("row_count", 0) or 0),
                "recommended_primary_risk": stage5_report.get("recommended_primary_risk"),
                "primary_effect_label_counts": stage5_report.get("primary_effect_label_counts", {}),
            },
            "next_action": "lock_stage5_risk_optimal_effect_labels" if effect_ready else "finish_stage5_risk_optimal_effect_labels",
        },
        "calibguard_method_gate": {
            "status": gate_status(state["ready"], bool(state["smoke_evidence"]["rows_written"])),
            "checks": {
                "current_stage": state["current_stage"],
                "temporal_window_ready": state["temporal_window"]["ready"],
                "smoke_rows": state["smoke_evidence"]["rows_written"],
                "smoke_pairwise_ready": state["smoke_evidence"]["pairwise_ready"],
                "smoke_safety_ready": state["smoke_evidence"]["safety_ready"],
                "ordinary_2048_rows": state["ordinary_evidence"]["rows_written"],
                "ordinary_2048_ready": state["ordinary_evidence"]["safety_ready"],
                "semantic_quality_ready": (
                    state["semantic_quality"]["smoke_ready"]
                    and state["semantic_quality"]["ordinary_ready"]
                ),
                "stage6_prewriteback_boundary_ready": bool(stage6_boundary.get("ready"))
                and bool(stage6_boundary.get("frozen")),
                "stage7_semantic_regions_ready": state["stage7_semantic_regions"]["ready"],
                "stage8_temporal_window_ready": state["stage8_temporal_window"]["ready"],
                "stage8_text_clean": state["stage8_temporal_window"]["clean"],
                "stage8_radius1_candidate_coverage": state["stage8_temporal_window"]["radius1_candidate_coverage"],
                "stage10_policy_ready": state["stage10_policy"]["ready"],
                "stage10_selected_profile": state["stage10_policy"]["selected_profile"],
                "stage10_harmful_accept_rate": state["stage10_policy"]["harmful_accept_rate"],
                "stage10_beneficial_retention": state["stage10_policy"]["beneficial_retention"],
            },
            "next_action": state["next_phase"],
        },
    }

    foundation_ready = data_ready and upstream_ready and downstream_ready and direct_ready and effect_ready
    recommended_next_phase = state["next_phase"] if foundation_ready else "repair_reproduction_foundation"
    result = {
        "schema_version": "calibguard.reproduction_gates.semantic_temporal.v1",
        "routes": routes,
        "recommended_next_phase": recommended_next_phase,
        "method_state": state,
    }
    write_result(OUTPUT, result)
    print(json.dumps({name: route["status"] for name, route in routes.items()}, indent=2, ensure_ascii=False))
    print(f"recommended_next_phase: {recommended_next_phase}")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
