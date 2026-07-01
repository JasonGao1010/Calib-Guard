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
            "state_marker": "lock_data" if data_ready else "repair_or_mount_nuscenes_trainval_data",
        },
        "nuscenes_upstream_gate": {
            "status": gate_status(upstream_ready, bool(upstream.get("ready")) or candidate_rows > 0),
            "checks": {
                "candidate_rows": candidate_rows,
                "upstream_two_route_ready": upstream_two_route_ready,
                "i2pnet_ready_as_second_upstream": bool(i2pnet.get("ready_as_second_upstream_reproduction")),
            },
            "state_marker": "lock_upstream_sources" if upstream_ready else "repair_upstream_reproduction",
        },
        "nuscenes_downstream_gate": {
            "status": gate_status(downstream_ready),
            "checks": {
                "downstream_two_route_ready": bool(downstream.get("downstream_two_route_ready")),
                "official_10sweep_eval_ready": bool(downstream.get("official_10sweep_eval_ready")),
            },
            "state_marker": "lock_downstream_models" if downstream_ready else "repair_downstream_reproduction",
        },
        "direct_writeback_benchmark_gate": {
            "status": gate_status(direct_ready, bool(direct_audit.get("ready"))),
            "checks": {
                "raw_current_candidate_comparison_ready": direct_ready,
                "result_rows": int(direct_audit.get("result_rows", 0) or 0),
                "missing_rows": int(direct_audit.get("missing_result_rows", 0) or 0),
                "direct_pairing_summary_ready": bool(direct_summary.get("ready")),
            },
            "state_marker": "lock_raw_direct_writeback_results" if direct_ready else "repair_direct_writeback_benchmark",
        },
        "semantic_effect_benchmark_gate": {
            "status": gate_status(effect_ready, bool(stage5_report.get("ready"))),
            "checks": {
                "stage5_frozen": effect_ready,
                "classified_rows": int(stage5_report.get("row_count", 0) or 0),
                "selected_primary_risk": stage5_report.get("selected_primary_risk"),
                "primary_effect_label_counts": stage5_report.get("primary_effect_label_counts", {}),
            },
            "state_marker": "lock_stage5_risk_optimal_effect_labels" if effect_ready else "finish_stage5_risk_optimal_effect_labels",
        },
        "calibguard_method_gate": {
            "status": gate_status(state["ready"], bool(state["smoke_evidence"]["rows_written"])),
            "checks": {
                "current_stage": state["current_stage"],
                "temporal_window_ready": state["temporal_window"]["ready"],
                "stage9_v2_smoke_rows": state["smoke_evidence"]["rows_written"],
                "stage9_v2_smoke_ready": state["smoke_evidence"]["audit_ready"],
                "stage9_v2_ordinary_2048_rows": state["ordinary_evidence"]["rows_written"],
                "stage9_v2_ordinary_2048_ready": state["ordinary_evidence"]["audit_ready"],
                "stage9_v2_audit_ready": state["stage9_v2_audit"]["ready"],
                "stage9_beneficial_rescue_audit_ready": state["beneficial_rescue_audit"]["ready"],
                "stage9_beneficial_before_first_harmful": state["beneficial_rescue_audit"][
                    "beneficial_before_first_harmful"
                ],
                "stage9_score_compression_observable_audit_ready": state["score_compression_observable_audit"][
                    "ready"
                ],
                "stage9_repaired_positive_interface_frozen": state["positive_interface_freeze_audit"]["frozen"],
                "stage9_longer_window_temporal_accumulation_ready": state[
                    "longer_window_temporal_accumulation_audit"
                ]["ready"],
                "stage9_longer_window_rescue_effective": state["longer_window_temporal_accumulation_audit"][
                    "longer_window_rescue_effective"
                ],
                "stage9_rwise_evidence_alignment_ready": state["rwise_evidence_alignment_audit"]["ready"],
                "stage9_rwise_label_objective_mismatch_present": state["rwise_evidence_alignment_audit"][
                    "label_objective_mismatch_present"
                ],
                "stage9_rwise_observable_positive_R0_no_risk_to_R1_R5_beneficial_fraction": state[
                    "rwise_evidence_alignment_audit"
                ]["observable_positive_R0_no_risk_any_R1_R5_beneficial_fraction"],
                "stage9_v3_geometric_feasibility_ready": state["stage9_v3_geometric_feasibility_audit"]["ready"],
                "stage9_v3_stage10_unblocked": state["stage9_v3_geometric_feasibility_audit"]["stage10_unblocked"],
                "stage9_v3_best_fixed_proxy_R0_beneficial_auc": state["stage9_v3_geometric_feasibility_audit"][
                    "best_fixed_proxy_R0_beneficial_auc"
                ],
                "stage9_v3_best_fixed_proxy_zero_harm_beneficial_before_first_harmful": state[
                    "stage9_v3_geometric_feasibility_audit"
                ]["best_fixed_proxy_zero_harm_beneficial_before_first_harmful"],
                "stage9_v3_learned_upper_bound_R0_beneficial_auc": state["stage9_v3_geometric_feasibility_audit"][
                    "learned_upper_bound_R0_beneficial_auc"
                ],
                "stage9_v3_1_raw_geometric_evidence_ready": state["stage9_v3_raw_geometric_evidence"]["ready"],
                "stage9_v3_1_raw_rows": state["stage9_v3_raw_geometric_evidence"]["rows_written"],
                "stage9_v3_1_stage10_unblocked": state["stage9_v3_raw_geometric_evidence"]["stage10_unblocked"],
                "stage9_v3_1_best_raw_or_stability_R0_beneficial_auc": state["stage9_v3_raw_geometric_evidence"][
                    "best_raw_or_stability_R0_beneficial_auc"
                ],
                "stage9_v3_1_best_zero_harm_beneficial_before_first_harmful": state[
                    "stage9_v3_raw_geometric_evidence"
                ]["best_zero_harm_beneficial_before_first_harmful"],
                "stage9_v3_1_strong_raw_gate_label_counts": state["stage9_v3_raw_geometric_evidence"][
                    "strong_raw_gate_label_counts"
                ],
                "stage9_v3_1_raw_positive_cluster_inspection_ready": state[
                    "stage9_v3_raw_positive_cluster_inspection"
                ]["ready"],
                "stage9_v3_1_beneficial_cluster_structured": state[
                    "stage9_v3_raw_positive_cluster_inspection"
                ]["beneficial_cluster_structured"],
                "stage9_v3_1_harmful_rows_in_strong_raw_gate": state[
                    "stage9_v3_raw_positive_cluster_inspection"
                ]["harmful_rows"],
                "stage9_v3_1_no_risk_any_R1_R5_beneficial_fraction": state[
                    "stage9_v3_raw_positive_cluster_inspection"
                ]["no_risk_any_R1_R5_beneficial_fraction"],
                "stage9_v3_1_no_risk_any_secondary_harmful_fraction": state[
                    "stage9_v3_raw_positive_cluster_inspection"
                ]["no_risk_any_secondary_harmful_fraction"],
                "stage9_v4_multisweep_3d_occupancy_ready": state["stage9_v4_3d_occupancy_evidence"]["ready"],
                "stage9_v4_rows": state["stage9_v4_3d_occupancy_evidence"]["rows_written"],
                "stage9_v4_best_R0_beneficial_auc": state["stage9_v4_3d_occupancy_evidence"][
                    "best_R0_beneficial_auc"
                ],
                "stage9_v4_best_zero_harm_beneficial_before_first_harmful": state[
                    "stage9_v4_3d_occupancy_evidence"
                ]["best_zero_harm_beneficial_before_first_harmful"],
                "stage9_v4_strong_3d_gate_label_counts": state["stage9_v4_3d_occupancy_evidence"][
                    "strong_3d_gate_label_counts"
                ],
                "stage9_v4_3d_positive_cluster_inspection_ready": state[
                    "stage9_v4_3d_positive_cluster_inspection"
                ]["ready"],
                "stage9_v4_beneficial_cluster_structured": state[
                    "stage9_v4_3d_positive_cluster_inspection"
                ]["beneficial_cluster_structured"],
                "stage9_v4_harmful_rows_in_strong_3d_gate": state[
                    "stage9_v4_3d_positive_cluster_inspection"
                ]["harmful_rows"],
                "stage9_v4_stage10_unblocked": state["stage9_v4_3d_positive_cluster_inspection"][
                    "stage10_unblocked"
                ],
                "stage9_v5_full_sensor_feature_cache_ready": state["stage9_v5_full_sensor_feature_cache"]["ready"],
                "stage9_v5_rows": state["stage9_v5_full_sensor_feature_cache"]["rows_written"],
                "stage9_v5_feature_count": state["stage9_v5_full_sensor_feature_cache"]["feature_count"],
                "stage9_v5_full_sensor_pairwise_evidence_ready": state[
                    "stage9_v5_full_sensor_pairwise_evidence"
                ]["ready"],
                "stage9_v5_best_R0_beneficial_auc": state["stage9_v5_full_sensor_pairwise_evidence"][
                    "best_R0_beneficial_auc"
                ],
                "stage9_v5_oof_full_sensor_margin_R0_beneficial_auc": state[
                    "stage9_v5_full_sensor_pairwise_evidence"
                ]["oof_full_sensor_margin_R0_beneficial_auc"],
                "stage9_v5_beneficial_before_first_harmful": state[
                    "stage9_v5_full_sensor_pairwise_evidence"
                ]["beneficial_before_first_harmful"],
                "stage9_v5_strong_sensor_gate_label_counts": state[
                    "stage9_v5_full_sensor_pairwise_evidence"
                ]["strong_sensor_gate_label_counts"],
                "stage9_v5_ordinary_feasibility_unblocked": state[
                    "stage9_v5_full_sensor_pairwise_evidence"
                ]["ordinary_feasibility_unblocked"],
                "stage9_v5_full_sensor_positive_cluster_inspection_ready": state[
                    "stage9_v5_full_sensor_positive_cluster_inspection"
                ]["ready"],
                "stage9_v5_beneficial_cluster_structured": state[
                    "stage9_v5_full_sensor_positive_cluster_inspection"
                ]["beneficial_cluster_structured"],
                "stage9_v5_harmful_rows_in_strong_sensor_gate": state[
                    "stage9_v5_full_sensor_positive_cluster_inspection"
                ]["harmful_rows"],
                "stage9_v5_stage10_unblocked": state["stage9_v5_full_sensor_positive_cluster_inspection"][
                    "stage10_unblocked"
                ],
                "stage9_v5_full_sensor_harmful_leakage_inspection_ready": state[
                    "stage9_v5_full_sensor_harmful_leakage_inspection"
                ]["ready"],
                "stage9_v5_harmful_leakage_reason_counts": state[
                    "stage9_v5_full_sensor_harmful_leakage_inspection"
                ]["harmful_reason_counts"],
                "stage9_v5_1_local_alignment_feature_cache_ready": state[
                    "stage9_v5_1_local_alignment_feature_cache"
                ]["ready"],
                "stage9_v5_1_rows": state["stage9_v5_1_local_alignment_feature_cache"]["rows_written"],
                "stage9_v5_1_feature_count": state["stage9_v5_1_local_alignment_feature_cache"]["feature_count"],
                "stage9_v5_1_local_alignment_and_harm_suppression_ready": state[
                    "stage9_v5_1_local_alignment_and_harm_suppression"
                ]["ready"],
                "stage9_v5_1_best_R0_beneficial_auc": state[
                    "stage9_v5_1_local_alignment_and_harm_suppression"
                ]["best_R0_beneficial_auc"],
                "stage9_v5_1_beneficial_before_first_harmful": state[
                    "stage9_v5_1_local_alignment_and_harm_suppression"
                ]["beneficial_before_first_harmful"],
                "stage9_v5_1_strong_gate_label_counts": state[
                    "stage9_v5_1_local_alignment_and_harm_suppression"
                ]["strong_v5_1_gate_label_counts"],
                "stage9_v5_1_first_round_target_met": state[
                    "stage9_v5_1_local_alignment_and_harm_suppression"
                ]["first_round_target_met"],
                "stage9_v5_1_stage10_unblocked": state[
                    "stage9_v5_1_local_alignment_and_harm_suppression"
                ]["stage10_unblocked"],
                "stage9_v5_2_dense_correspondence_feature_cache_ready": state[
                    "stage9_v5_2_dense_correspondence_feature_cache"
                ]["ready"],
                "stage9_v5_2_rows": state["stage9_v5_2_dense_correspondence_feature_cache"]["rows_written"],
                "stage9_v5_2_feature_count": state[
                    "stage9_v5_2_dense_correspondence_feature_cache"
                ]["feature_count"],
                "stage9_v5_2_dense_correspondence_alignment_ready": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["ready"],
                "stage9_v5_2_best_R0_beneficial_auc": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["best_R0_beneficial_auc"],
                "stage9_v5_2_beneficial_before_first_harmful": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["beneficial_before_first_harmful"],
                "stage9_v5_2_strong_gate_label_counts": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["strong_v5_2_gate_label_counts"],
                "stage9_v5_2_auc_target_met": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["auc_target_met"],
                "stage9_v5_2_first_round_target_met": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["first_round_target_met"],
                "stage9_v5_2_harmful_leakage_replay_ready": state[
                    "stage9_v5_2_harmful_leakage_replay"
                ]["ready"],
                "stage9_v5_2_safe_dense_gate_ready": state[
                    "stage9_v5_2_safe_dense_gate"
                ]["ready"],
                "stage9_v5_2_safe_dense_gate_counts": state[
                    "stage9_v5_2_safe_dense_gate"
                ]["safe_dense_gate_counts"],
                "stage9_v5_2_dense_compression_loss_inspection_ready": state[
                    "stage9_v5_2_dense_compression_loss_inspection"
                ]["ready"],
                "stage9_v5_2_dense_compression_loss_supported": state[
                    "stage9_v5_2_dense_compression_loss_inspection"
                ]["compression_loss_supported"],
                "stage9_v5_2_dense_compression_diagnostic_values": state[
                    "stage9_v5_2_dense_compression_loss_inspection"
                ]["diagnostic_values"],
                "stage9_v5_2_stage10_unblocked": state[
                    "stage9_v5_2_dense_correspondence_alignment"
                ]["stage10_unblocked"],
                "stage9_v5_3_dense_token_set_dataset_ready": state[
                    "stage9_v5_3_dense_token_set_dataset"
                ]["ready"],
                "stage9_v5_3_rows": state[
                    "stage9_v5_3_dense_token_set_dataset"
                ]["rows_written"],
                "stage9_v5_3_token_count_stats": state[
                    "stage9_v5_3_dense_token_set_dataset"
                ]["token_count_stats"],
                "stage9_v5_3_topk_risk_veto_ready": state[
                    "stage9_v5_3_topk_risk_veto"
                ]["ready"],
                "stage9_v5_3_topk_fixed_gate_counts": state[
                    "stage9_v5_3_topk_risk_veto"
                ]["fixed_gate_R0_effect_counts"],
                "stage9_v5_3_topk_beneficial_before_first_harmful": state[
                    "stage9_v5_3_topk_risk_veto"
                ]["beneficial_before_first_harmful"],
                "stage9_v5_3_positive_cluster_ready": state[
                    "stage9_v5_3_positive_cluster"
                ]["ready"],
                "stage9_v5_3_positive_cluster_fixed_gate_counts": state[
                    "stage9_v5_3_positive_cluster"
                ]["fixed_gate_R0_effect_counts"],
                "stage9_v5_3_beneficial_cluster_structured": state[
                    "stage9_v5_3_positive_cluster"
                ]["beneficial_cluster_structured"],
                "stage9_v5_3_failure_modes_ready": state[
                    "stage9_v5_3_failure_modes"
                ]["ready"],
                "stage9_v5_3_current_judgment": state[
                    "stage9_v5_3_failure_modes"
                ]["current_judgment"],
                "stage9_v5_3_stage10_unblocked": state[
                    "stage9_v5_3_failure_modes"
                ]["stage10_unblocked"],
                "stage9_v5_4_safe_positive_ready": state[
                    "stage9_v5_4_safe_positive"
                ]["ready"],
                "stage9_v5_4_safe_positive_fixed_gate_counts": state[
                    "stage9_v5_4_safe_positive"
                ]["fixed_gate_R0_effect_counts"],
                "stage9_v5_4_safe_positive_auc": state[
                    "stage9_v5_4_safe_positive"
                ]["R0_beneficial_accept_auc"],
                "stage9_v5_4_rwise_token_alignment_ready": state[
                    "stage9_v5_4_rwise_token_alignment"
                ]["ready"],
                "stage9_v5_4_rwise_judgment": state[
                    "stage9_v5_4_rwise_token_alignment"
                ]["judgment"],
                "stage9_v5_4_veto_preserving_gate_ready": state[
                    "stage9_v5_4_veto_preserving_gate"
                ]["ready"],
                "stage9_v5_4_risk_veto_preserved": state[
                    "stage9_v5_4_veto_preserving_gate"
                ]["risk_veto_preserved"],
                "stage9_v5_4_beneficial_retention_opened": state[
                    "stage9_v5_4_veto_preserving_gate"
                ]["beneficial_retention_opened"],
                "stage9_v5_4_deepsets_preconditions_met": state[
                    "stage9_v5_4_veto_preserving_gate"
                ]["deepsets_preconditions_met"],
                "stage9_v5_4_stage10_unblocked": state[
                    "stage9_v5_4_veto_preserving_gate"
                ]["stage10_unblocked"],
                "stage9_v5_5_beneficial_visibility_attribution_ready": state[
                    "stage9_v5_5_beneficial_visibility_attribution"
                ]["ready"],
                "stage9_v5_5_comparison_groups": state[
                    "stage9_v5_5_beneficial_visibility_attribution"
                ]["comparison_groups"],
                "stage9_v5_5_missed_visibility_judgment": state[
                    "stage9_v5_5_beneficial_visibility_attribution"
                ]["missed_beneficial_visibility_judgment"],
                "stage9_v5_5_front_vs_bev_ready": state[
                    "stage9_v5_5_front_vs_bev_visibility_gap"
                ]["ready"],
                "stage9_v5_5_front_vs_bev_route_decision": state[
                    "stage9_v5_5_front_vs_bev_visibility_gap"
                ]["route_decision"],
                "stage9_v5_5_multicam_probe_ready": state[
                    "stage9_v5_5_multicam_visibility_probe"
                ]["ready"],
                "stage9_v5_5_multicam_route_decision": state[
                    "stage9_v5_5_multicam_visibility_probe"
                ]["route_decision"],
                "stage9_v5_5_multicam_model_started": state[
                    "stage9_v5_5_multicam_visibility_probe"
                ]["multicam_model_started"],
                "stage9_v5_5_stage10_unblocked": state[
                    "stage9_v5_5_multicam_visibility_probe"
                ]["stage10_unblocked"],
                "stage9_v6_multicam_semantic_cache_ready": state[
                    "stage9_v6_multicam_semantic_cache"
                ]["ready"],
                "stage9_v6_multicam_semantic_cache_quality_ready": state[
                    "stage9_v6_multicam_semantic_cache_quality"
                ]["ready"],
                "stage9_v6_visibility_guided_dense_probe_ready": state[
                    "stage9_v6_visibility_guided_dense_probe"
                ]["ready"],
                "stage9_v6_fixed_safe_gate_counts": (
                    state["stage9_v6_visibility_guided_dense_probe"].get("fixed_safe_multicam_gate") or {}
                ).get("label_counts"),
                "stage9_v6_rank_summary": state[
                    "stage9_v6_visibility_guided_dense_probe"
                ]["rank_summary"],
                "stage9_v6_target_verdict": state[
                    "stage9_v6_visibility_guided_dense_probe"
                ]["target_verdict"],
                "stage9_v6_stage10_unblocked": state[
                    "stage9_v6_visibility_guided_dense_probe"
                ]["stage10_unblocked"],
                "stage9_v6_multicam_gate_contamination_ready": state[
                    "stage9_v6_multicam_gate_contamination"
                ]["ready"],
                "stage9_v6_multicam_gate_contamination_diagnosis": state[
                    "stage9_v6_multicam_gate_contamination"
                ]["main_diagnosis"],
                "stage9_v6_camera_agreement_density_ready": state[
                    "stage9_v6_camera_agreement_density"
                ]["ready"],
                "stage9_v6_camera_agreement_density_diagnosis": state[
                    "stage9_v6_camera_agreement_density"
                ]["main_diagnosis"],
                "stage9_v6_camerawise_risk_veto_ready": state[
                    "stage9_v6_camerawise_risk_veto"
                ]["ready"],
                "stage9_v6_camerawise_risk_veto_diagnosis": state[
                    "stage9_v6_camerawise_risk_veto"
                ]["main_diagnosis"],
                "stage9_v6_1_veto_preserving_multicam_gate_ready": state[
                    "stage9_v6_1_veto_preserving_multicam_gate"
                ]["ready"],
                "stage9_v6_1_best_gate": state[
                    "stage9_v6_1_veto_preserving_multicam_gate"
                ]["best_v6_1_gate"],
                "stage9_v6_1_stage10_status_note": state[
                    "stage9_v6_1_veto_preserving_multicam_gate"
                ]["stage10_status_note"],
                "stage9_v6_1_stage10_ready": state[
                    "stage9_v6_1_veto_preserving_multicam_gate"
                ]["stage10_ready"],
                "stage9_v6_1_plus_cvpr_robustness_ready": state[
                    "stage9_v6_1_plus_cvpr_robustness"
                ]["ready"],
                "stage9_v6_1_plus_strict_gate_f": state[
                    "stage9_v6_1_plus_cvpr_robustness"
                ]["strict_gate_f"],
                "stage9_v6_1_plus_threshold_stability_assessment": state[
                    "stage9_v6_1_plus_cvpr_robustness"
                ]["threshold_stability_assessment"],
                "stage9_v6_1_plus_stage10_status_note": state[
                    "stage9_v6_1_plus_cvpr_robustness"
                ]["stage10_status_note"],
                "stage10_small_scope_v6_ready": state[
                    "stage10_small_scope_v6_prototype"
                ]["ready"],
                "stage10_small_scope_v6_status": state[
                    "stage10_small_scope_v6_prototype"
                ]["stage10_status"],
                "stage10_small_scope_v6_scope": state[
                    "stage10_small_scope_v6_prototype"
                ]["scope"],
                "stage10_small_scope_v6_main_result": state[
                    "stage10_small_scope_v6_prototype"
                ]["main_result"],
                "stage10_small_scope_v6_threshold_assessment": state[
                    "stage10_small_scope_v6_prototype"
                ]["threshold_assessment"],
                "stage10_small_scope_v6_prototype_analysis_ready": state[
                    "stage10_small_scope_v6_prototype_analysis"
                ]["ready"],
                "stage10_small_scope_v6_prototype_analysis_recorded_status": state[
                    "stage10_small_scope_v6_prototype_analysis"
                ]["recorded_status"],
                "stage10_small_scope_v6_prototype_analysis_summary": state[
                    "stage10_small_scope_v6_prototype_analysis"
                ]["paper_table_rows"],
                "stage10_1_ordinary_1950_multicam_expansion_ready": state[
                    "stage10_1_ordinary_1950_multicam_expansion"
                ]["ready"],
                "stage10_1_ordinary_1950_verdict": state[
                    "stage10_1_ordinary_1950_multicam_expansion"
                ]["cvpr_feasibility_verdict"],
                "stage10_1_ordinary_1950_main_result": state[
                    "stage10_1_ordinary_1950_multicam_expansion"
                ]["main_result"],
                "stage10_1_ordinary_1950_coverage_summary": state[
                    "stage10_1_ordinary_1950_multicam_expansion"
                ]["coverage_summary"],
                "stage10_1_ordinary_1950_paper_standard_checks": state[
                    "stage10_1_ordinary_1950_multicam_expansion"
                ]["paper_standard_checks"],
                "stage10_1_ordinary_1950_state_marker": state[
                    "stage10_1_ordinary_1950_multicam_expansion"
                ].get("state_marker")
                or state["stage10_1_ordinary_1950_multicam_expansion"].get("historical_status_marker"),
                "stage10_2_failure_type_diagnosis_ready": state[
                    "stage10_2_failure_type_diagnosis"
                ]["ready"],
                "stage10_2_harmful_failure_type_counts": state[
                    "stage10_2_failure_type_diagnosis"
                ]["harmful_failure_type_counts"],
                "stage10_2_no_risk_bucket_counts": state[
                    "stage10_2_failure_type_diagnosis"
                ]["no_risk_bucket_counts"],
                "stage10_2_design_judgment": state[
                    "stage10_2_failure_type_diagnosis"
                ]["design_judgment"],
                "stage10_3_r_aware_secondary_risk_defer_gate_ready": state[
                    "stage10_3_r_aware_secondary_risk_defer_gate"
                ]["ready"],
                "stage10_3_strict_R0_safe_accept": state[
                    "stage10_3_r_aware_secondary_risk_defer_gate"
                ]["r_aware_split"]["strict_R0_safe_accept"],
                "stage10_3_secondary_risk_defer": state[
                    "stage10_3_r_aware_secondary_risk_defer_gate"
                ]["secondary_risk_defer"],
                "stage10_3_deployable_rule_ready": (
                    state["stage10_3_r_aware_secondary_risk_defer_gate"]["claim_boundary"] or {}
                ).get("deployable_rule_ready"),
                "stage10_4_prewriteback_rule_ready": state[
                    "stage10_4_prewriteback_secondary_risk_and_narrow_veto"
                ]["ready"],
                "stage10_4_accept_after_prewriteback_rule": state[
                    "stage10_4_prewriteback_secondary_risk_and_narrow_veto"
                ]["ordinary_accept_after_stage10_4"],
                "stage10_4_candidate_passes_user_bar": (
                    state["stage10_4_prewriteback_secondary_risk_and_narrow_veto"]["claim_boundary"] or {}
                ).get("stage10_4_candidate_passes_user_bar"),
                "stage10_6_quality_split_ready": state[
                    "stage10_6_quality_split_and_targeted_veto_probe"
                ]["ready"],
                "stage10_6_R0_safe_accept": state[
                    "stage10_6_quality_split_and_targeted_veto_probe"
                ]["R0_safe_accept"],
                "stage10_6_quality_candidate": state[
                    "stage10_6_quality_split_and_targeted_veto_probe"
                ]["quality_candidate"],
                "stage10_6_secondary_risk_defer": state[
                    "stage10_6_quality_split_and_targeted_veto_probe"
                ]["secondary_risk_defer"],
                "stage10_6_risk_conflict_defer": state[
                    "stage10_6_quality_split_and_targeted_veto_probe"
                ]["risk_conflict_defer"],
                "stage10_7_quality_bucket_trigger_ready": state[
                    "stage10_7_quality_bucket_prewriteback_trigger_audit"
                ]["ready"],
                "stage10_7_quality_vs_secondary_risk": state[
                    "stage10_7_quality_bucket_prewriteback_trigger_audit"
                ]["quality_vs_secondary_risk"],
                "stage10_7_conservative_quality_trigger": state[
                    "stage10_7_quality_bucket_prewriteback_trigger_audit"
                ]["conservative_quality_trigger"],
                "stage10_7_exact_43_quality_bucket_online_ready": (
                    state["stage10_7_quality_bucket_prewriteback_trigger_audit"]["claim_boundary"] or {}
                ).get("stage10_7_supports_quality_bucket_as_online_action"),
                "stage10_8_final_policy_table_freeze_ready": state[
                    "stage10_8_final_policy_table_freeze"
                ]["ready"],
                "stage10_8_R0_safe_accept": state[
                    "stage10_8_final_policy_table_freeze"
                ]["R0_safe_accept"],
                "stage10_8_high_conf_quality_candidate": state[
                    "stage10_8_final_policy_table_freeze"
                ]["high_conf_quality_candidate"],
                "stage10_8_quality_audit_bucket": state[
                    "stage10_8_final_policy_table_freeze"
                ]["quality_audit_bucket"],
                "stage10_8_full_43_quality_bucket_online_ready": (
                    state["stage10_8_final_policy_table_freeze"]["ready"]
                    and not (
                        state["stage10_8_final_policy_table_freeze"]["claim_boundary"] or {}
                    ).get("full_43_quality_candidate_bucket_is_audit_only")
                ),
                "stage10_10_paper_table_defer_cost_ready": state[
                    "stage10_10_paper_table_and_defer_cost"
                ]["ready"],
                "stage10_10_generic_defer_beneficial_cost": state[
                    "stage10_10_paper_table_and_defer_cost"
                ]["generic_defer_beneficial_cost"],
                "stage10_10_beneficial_defer_primary_reasons": state[
                    "stage10_10_paper_table_and_defer_cost"
                ]["beneficial_defer_primary_reason_counts"],
                "stage10_10_safe_recall_expansion_rule_ready": (
                    state["stage10_10_paper_table_and_defer_cost"]["claim_boundary"] or {}
                ).get("safe_recall_expansion_rule_ready"),
                "stage10_12_full_68298_frozen_transfer_ready": state[
                    "stage10_12_full_68298_frozen_transfer"
                ]["ready"],
                "stage10_12_validation_rows": state[
                    "stage10_12_full_68298_frozen_transfer"
                ]["validation_rows"],
                "stage10_12_overall_policy_bucket_counts": state[
                    "stage10_12_full_68298_frozen_transfer"
                ]["overall_policy_bucket_counts"],
                "stage10_12_overall_hard_checks": state[
                    "stage10_12_full_68298_frozen_transfer"
                ]["overall_hard_checks"],
                "stage10_13_full_defer_taxonomy_ready": state[
                    "stage10_13_full_defer_taxonomy"
                ]["ready"],
                "stage10_13_recovery_target_purity": state[
                    "stage10_13_full_defer_taxonomy"
                ]["recovery_target_purity"],
                "stage10_13_safe_recovery_rule_ready": (
                    state["stage10_13_full_defer_taxonomy"]["claim_boundary"] or {}
                ).get("safe_recovery_rule_ready"),
                "stage10_14_recovery_evidence_ready": state[
                    "stage10_14_recovery_evidence_redesign"
                ]["ready"],
                "stage10_14_harmful_autopsy_summary": state[
                    "stage10_14_recovery_evidence_redesign"
                ]["harmful_autopsy_summary"],
                "stage10_14_no_risk_decomposition_summary": state[
                    "stage10_14_recovery_evidence_redesign"
                ]["no_risk_decomposition_summary"],
                "stage10_14_candidate_rule_scan_summary": state[
                    "stage10_14_recovery_evidence_redesign"
                ]["candidate_rule_scan_summary"],
                "stage10_15a_evidence_design_ready": state["stage10_15a_evidence_design"][
                    "ready"
                ],
                "stage10_15a_secondary_risk_proxy_summary": state[
                    "stage10_15a_evidence_design"
                ]["secondary_risk_proxy_summary"],
                "stage10_15a_front_tail_override_summary": state[
                    "stage10_15a_evidence_design"
                ]["front_tail_override_summary"],
                "stage10_15a_beneficial_preservation_summary": state[
                    "stage10_15a_evidence_design"
                ]["beneficial_preservation_summary"],
                "stage10_15a_candidate_subspace_scan_summary": state[
                    "stage10_15a_evidence_design"
                ]["candidate_subspace_scan_summary"],
                "stage10_15_recovery_scorer_ready": (
                    state["stage10_15a_evidence_design"]["claim_boundary"]
                    or {}
                ).get("stage10_15b_recovery_scorer_ready"),
                "stage10_16_split_robustness_ready": state[
                    "stage10_16_full_split_robustness"
                ]["ready"],
                "stage10_16_split_robustness_checks": state[
                    "stage10_16_full_split_robustness"
                ]["stage10_16_checks"],
                "stage10_17_paper_ablation_baseline_ready": state[
                    "stage10_17_paper_ablation_baseline"
                ]["ready"],
                "stage10_17_paper_ready_rows": state[
                    "stage10_17_paper_ablation_baseline"
                ]["paper_ready_rows"],
                "stage10_17_claim_boundary": state[
                    "stage10_17_paper_ablation_baseline"
                ]["claim_boundary"],
                "stage10_18_paper_table_consolidation_ready": state[
                    "stage10_18_paper_table_consolidation"
                ]["ready"],
                "stage10_18_paper_main_claim": state[
                    "stage10_18_paper_table_consolidation"
                ]["paper_main_claim"],
                "stage10_18_recovery_boundary": state[
                    "stage10_18_paper_table_consolidation"
                ]["recovery_boundary"],
                "stage11_0_learning_readiness_ready": state["stage11_0_learning_readiness"][
                    "ready"
                ],
                "stage11_0_topk_recovery_ranking_summary": state[
                    "stage11_0_learning_readiness"
                ]["topk_recovery_ranking_summary"],
                "stage11_0_learned_recovery_extension_ready": (
                    state["stage11_0_learning_readiness"]["claim_boundary"]
                    or {}
                ).get("stage11_1_ready"),
                "stage11_1_policy_distillation_ready": state[
                    "stage11_1_policy_distillation"
                ]["ready"],
                "stage11_1_policy_distillation_metrics": state[
                    "stage11_1_policy_distillation"
                ]["distillation_metrics"],
                "stage11_1_accept_surrogate_summary": state[
                    "stage11_1_policy_distillation"
                ]["accept_surrogate_summary"],
                "stage12_cvpr_package_ready": state["stage12_cvpr_enhancement"][
                    "stage12_6_cvpr_package"
                ]["ready"],
                "stage13_status": state["stage13_generalization"]["stage13_status"],
                "stage13_addendum_ready": state["stage13_generalization"]["addendum"]["ready"],
                "stage13_i2pnet_audit_ready": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["audit_ready"],
                "stage13_i2pnet_transfer_status": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["transfer_status"],
                "stage13_i2pnet_metric_harm_rows": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["metric_harm_rows"],
                "stage13_i2pnet_effect_label_rows": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["effect_label_rows"],
                "stage13_i2pnet_policy_transfer_rows": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["policy_transfer_rows"],
                "stage13_i2pnet_raw_transfer_ready": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["raw_transfer_ready"],
                "stage13_i2pnet_v6_quality_ready": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["v6_quality_ready"],
                "stage13_i2pnet_dense_token_rows": state["stage13_generalization"][
                    "i2pnet_frozen_policy_transfer"
                ]["dense_token_rows"],
                "stage13_second_camera_sensitive_downstream_ready": state[
                    "stage13_generalization"
                ]["second_downstream"]["second_camera_sensitive_downstream_ready"],
                "stage13_5_rule_baseline_ready": state["stage13_5_rule_baseline"][
                    "ready"
                ],
                "stage13_5_rule_baseline_main_result": state[
                    "stage13_5_rule_baseline"
                ]["main_result"],
                "stage14_ssl_manifest_ready": state["stage14_ssl"]["manifest"][
                    "ready"
                ],
                "stage14_ssl_manifest_rows": state["stage14_ssl"]["manifest"][
                    "stats"
                ].get("manifest_rows"),
                "stage14_ssl_training_ready": state["stage14_ssl"]["training"][
                    "ready"
                ],
                "stage14_ssl_training_rows": state["stage14_ssl"]["training"][
                    "training"
                ].get("training_rows"),
                "stage14_ssl_representation_ready": state["stage14_ssl"][
                    "representation_audit"
                ]["ready"],
                "stage15_ssl_extension_ready": state["stage15_ssl"]["ready"],
                "stage15_ssl_extension_verdict": state["stage15_ssl"].get(
                    "extension_verdict"
                ),
                "stage15_ssl_first_harmful_rank": state["stage15_ssl"][
                    "zero_harmful_topk_audit"
                ].get("first_harmful_rank"),
                "stage15_ssl_max_zero_harm_zero_no_risk_beneficial": state[
                    "stage15_ssl"
                ]["zero_harmful_topk_audit"].get(
                    "max_zero_harm_zero_no_risk_beneficial"
                ),
                "stage18a_cvpr_closure_ready": state["stage18a_cvpr_closure"]["ready"],
                "stage18a_main_result": state["stage18a_cvpr_closure"].get("main_result"),
                "stage18b_reviewer_risk_ready": state["stage18b_reviewer_risk_reduction"]["ready"],
                "stage18b_main_result": state["stage18b_reviewer_risk_reduction"].get("main_result"),
                "stage18b_i2pnet_source_axis_status": (
                    state["stage18b_reviewer_risk_reduction"].get("summaries") or {}
                ).get("i2pnet_source_axis_status"),
                "stage18b_policy_changed": (
                    state["stage18b_reviewer_risk_reduction"].get("checks") or {}
                ).get("policy_changed"),
                "stage18b_labels_used_for_policy_execution": (
                    state["stage18b_reviewer_risk_reduction"].get("checks") or {}
                ).get("labels_used_for_policy_execution"),
                "stage9_gain_saturation_by_label": state["score_compression_observable_audit"][
                    "gain_saturation_by_label"
                ],
                "stage9_observable_beneficial_count": (
                    state["score_compression_observable_audit"].get("observable_subset") or {}
                ).get("count"),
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
            "state_marker": state.get("state_marker") or state.get("historical_status_marker"),
        },
    }

    foundation_ready = data_ready and upstream_ready and downstream_ready and direct_ready and effect_ready
    state_marker = (state.get("state_marker") or state.get("historical_status_marker")) if foundation_ready else "repair_reproduction_foundation"
    result = {
        "schema_version": "calibguard.reproduction_gates.semantic_temporal.v1",
        "routes": routes,
        "state_marker": state_marker,
        "method_state": state,
    }
    write_result(OUTPUT, result)
    print(json.dumps({name: route["status"] for name, route in routes.items()}, indent=2, ensure_ascii=False))
    print(f"state_marker: {state_marker}")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
