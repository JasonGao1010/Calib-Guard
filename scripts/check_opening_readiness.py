#!/usr/bin/env python3
"""Check whether the current CalibGuard opening is coherent."""

from __future__ import annotations

import json
from pathlib import Path

from semantic_temporal_readiness_common import build_state, write_result


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "opening_readiness.json"


def main() -> None:
    state = build_state()
    result = {
        "schema_version": "calibguard.opening.semantic_temporal.v1",
        "gate": {
            "opening_docs_present": not state["docs"]["missing_docs"],
            "opening_core_patterns_present": not state["docs"]["missing_phrases"],
            "active_docs_clean": not state["docs"]["forbidden_hits"],
            "code_entries_present": state["code"]["ready"],
            "temporal_window_ready": state["temporal_window"]["ready"],
            "stage9_v2_smoke_evidence_ready": (
                state["smoke_evidence"]["report_ready"]
                and state["smoke_evidence"]["audit_ready"]
            ),
            "stage9_v2_ordinary_2048_ready": (
                state["ordinary_evidence"]["report_ready"]
                and state["ordinary_evidence"]["audit_ready"]
            ),
            "stage9_beneficial_rescue_audit_ready": state["beneficial_rescue_audit"]["ready"],
            "stage9_score_compression_observable_audit_ready": state["score_compression_observable_audit"]["ready"],
            "stage9_repaired_positive_interface_frozen": state["positive_interface_freeze_audit"]["frozen"],
            "stage9_longer_window_temporal_accumulation_ready": state["longer_window_temporal_accumulation_audit"]["ready"],
            "stage9_rwise_evidence_alignment_ready": state["rwise_evidence_alignment_audit"]["ready"],
            "stage9_v3_geometric_feasibility_ready": state["stage9_v3_geometric_feasibility_audit"]["ready"],
            "stage9_v3_stage10_unblocked": state["stage9_v3_geometric_feasibility_audit"]["stage10_unblocked"],
            "stage9_v3_1_raw_geometric_evidence_ready": state["stage9_v3_raw_geometric_evidence"]["ready"],
            "stage9_v3_1_stage10_unblocked": state["stage9_v3_raw_geometric_evidence"]["stage10_unblocked"],
            "stage9_v3_1_raw_positive_cluster_inspection_ready": state[
                "stage9_v3_raw_positive_cluster_inspection"
            ]["ready"],
            "stage9_v3_1_raw_positive_cluster_stage10_unblocked": state[
                "stage9_v3_raw_positive_cluster_inspection"
            ]["stage10_unblocked"],
            "stage9_v4_multisweep_3d_occupancy_ready": state["stage9_v4_3d_occupancy_evidence"]["ready"],
            "stage9_v4_stage10_unblocked": state["stage9_v4_3d_occupancy_evidence"]["stage10_unblocked"],
            "stage9_v4_3d_positive_cluster_inspection_ready": state[
                "stage9_v4_3d_positive_cluster_inspection"
            ]["ready"],
            "stage9_v4_3d_positive_cluster_stage10_unblocked": state[
                "stage9_v4_3d_positive_cluster_inspection"
            ]["stage10_unblocked"],
            "stage9_v5_full_sensor_feature_cache_ready": state[
                "stage9_v5_full_sensor_feature_cache"
            ]["ready"],
            "stage9_v5_full_sensor_pairwise_evidence_ready": state[
                "stage9_v5_full_sensor_pairwise_evidence"
            ]["ready"],
            "stage9_v5_ordinary_feasibility_unblocked": state[
                "stage9_v5_full_sensor_pairwise_evidence"
            ]["ordinary_feasibility_unblocked"],
            "stage9_v5_full_sensor_positive_cluster_inspection_ready": state[
                "stage9_v5_full_sensor_positive_cluster_inspection"
            ]["ready"],
            "stage9_v5_full_sensor_positive_cluster_stage10_unblocked": state[
                "stage9_v5_full_sensor_positive_cluster_inspection"
            ]["stage10_unblocked"],
            "stage9_v5_full_sensor_harmful_leakage_inspection_ready": state[
                "stage9_v5_full_sensor_harmful_leakage_inspection"
            ]["ready"],
            "stage9_v5_1_local_alignment_feature_cache_ready": state[
                "stage9_v5_1_local_alignment_feature_cache"
            ]["ready"],
            "stage9_v5_1_local_alignment_and_harm_suppression_ready": state[
                "stage9_v5_1_local_alignment_and_harm_suppression"
            ]["ready"],
            "stage9_v5_1_first_round_target_met": state[
                "stage9_v5_1_local_alignment_and_harm_suppression"
            ]["first_round_target_met"],
            "stage9_v5_1_stage10_unblocked": state[
                "stage9_v5_1_local_alignment_and_harm_suppression"
            ]["stage10_unblocked"],
            "stage9_v5_2_dense_correspondence_feature_cache_ready": state[
                "stage9_v5_2_dense_correspondence_feature_cache"
            ]["ready"],
            "stage9_v5_2_dense_correspondence_alignment_ready": state[
                "stage9_v5_2_dense_correspondence_alignment"
            ]["ready"],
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
            "stage9_v5_2_dense_compression_loss_inspection_ready": state[
                "stage9_v5_2_dense_compression_loss_inspection"
            ]["ready"],
            "stage9_v5_2_dense_compression_loss_supported": state[
                "stage9_v5_2_dense_compression_loss_inspection"
            ]["compression_loss_supported"],
            "stage9_v5_2_stage10_unblocked": state[
                "stage9_v5_2_dense_correspondence_alignment"
            ]["stage10_unblocked"],
            "stage9_v5_3_dense_token_set_dataset_ready": state[
                "stage9_v5_3_dense_token_set_dataset"
            ]["ready"],
            "stage9_v5_3_topk_risk_veto_ready": state[
                "stage9_v5_3_topk_risk_veto"
            ]["ready"],
            "stage9_v5_3_positive_cluster_ready": state[
                "stage9_v5_3_positive_cluster"
            ]["ready"],
            "stage9_v5_3_failure_modes_ready": state[
                "stage9_v5_3_failure_modes"
            ]["ready"],
            "stage9_v5_3_stage10_unblocked": state[
                "stage9_v5_3_failure_modes"
            ]["stage10_unblocked"],
            "stage9_v5_4_safe_positive_ready": state[
                "stage9_v5_4_safe_positive"
            ]["ready"],
            "stage9_v5_4_rwise_token_alignment_ready": state[
                "stage9_v5_4_rwise_token_alignment"
            ]["ready"],
            "stage9_v5_4_veto_preserving_gate_ready": state[
                "stage9_v5_4_veto_preserving_gate"
            ]["ready"],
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
            "stage9_v5_5_front_vs_bev_visibility_gap_ready": state[
                "stage9_v5_5_front_vs_bev_visibility_gap"
            ]["ready"],
            "stage9_v5_5_multicam_visibility_probe_ready": state[
                "stage9_v5_5_multicam_visibility_probe"
            ]["ready"],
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
            "stage9_v6_positive_cluster_interpretable": (
                state["stage9_v6_visibility_guided_dense_probe"].get("target_verdict") or {}
            ).get("positive_cluster_interpretable"),
            "stage9_v6_first_harmful_target_met": (
                state["stage9_v6_visibility_guided_dense_probe"].get("target_verdict") or {}
            ).get("first_harmful_before_beneficial_target_met"),
            "stage9_v6_stage10_unblocked": state[
                "stage9_v6_visibility_guided_dense_probe"
            ]["stage10_unblocked"],
            "stage9_v6_multicam_gate_contamination_ready": state[
                "stage9_v6_multicam_gate_contamination"
            ]["ready"],
            "stage9_v6_contamination_single_camera_primary": (
                state["stage9_v6_multicam_gate_contamination"].get("main_diagnosis") or {}
            ).get("single_camera_false_positive_is_primary"),
            "stage9_v6_camera_agreement_density_ready": state[
                "stage9_v6_camera_agreement_density"
            ]["ready"],
            "stage9_v6_density_only_explanation_supported": (
                state["stage9_v6_camera_agreement_density"].get("main_diagnosis") or {}
            ).get("density_only_explanation_supported"),
            "stage9_v6_camerawise_risk_veto_ready": state[
                "stage9_v6_camerawise_risk_veto"
            ]["ready"],
            "stage9_v6_veto_preserving_multicam_gate_needed": (
                state["stage9_v6_camerawise_risk_veto"].get("main_diagnosis") or {}
            ).get("needs_v6_1_veto_preserving_multicam_gate"),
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
            "stage10_small_scope_v6_prototype_ready": state[
                "stage10_small_scope_v6_prototype"
            ]["ready"],
            "stage10_small_scope_v6_status": state[
                "stage10_small_scope_v6_prototype"
            ]["stage10_status"],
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
            "stage10_1_ordinary_1950_multicam_expansion_ready": state[
                "stage10_1_ordinary_1950_multicam_expansion"
            ]["ready"],
            "stage10_1_ordinary_1950_verdict": state[
                "stage10_1_ordinary_1950_multicam_expansion"
            ]["cvpr_feasibility_verdict"],
            "stage10_1_ordinary_1950_main_result": state[
                "stage10_1_ordinary_1950_multicam_expansion"
            ]["main_result"],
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
                state["stage10_15a_evidence_design"]["claim_boundary"] or {}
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
                state["stage11_0_learning_readiness"]["claim_boundary"] or {}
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
            "stage12_i2pnet_transfer_preflight_ready": state["stage12_cvpr_enhancement"][
                "stage12_3_i2pnet_transfer_preflight"
            ]["ready"],
            "stage12_second_downstream_preflight_ready": state["stage12_cvpr_enhancement"][
                "stage12_4_second_downstream_preflight"
            ]["ready"],
            "stage13_status": state["stage13_generalization"]["stage13_status"],
            "stage13_addendum_ready": state["stage13_generalization"]["addendum"]["ready"],
            "stage13_i2pnet_audit_ready": state["stage13_generalization"][
                "i2pnet_frozen_policy_transfer"
            ]["audit_ready"],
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
            "semantic_quality_ready": (
                state["semantic_quality"]["smoke_ready"]
                and state["semantic_quality"]["ordinary_ready"]
            ),
            "stage7_semantic_regions_ready": state["stage7_semantic_regions"]["ready"],
            "stage8_temporal_window_ready": state["stage8_temporal_window"]["ready"],
            "stage8_text_clean": state["stage8_temporal_window"]["clean"],
            "stage10_policy_ready": state["stage10_policy"]["ready"],
            "ready_for_state_lock": state["ready"],
            "current_stage": state["current_stage"],
            "state_marker": state.get("state_marker") or state.get("historical_status_marker"),
        },
        "state": state,
    }
    write_result(OUTPUT, result)
    print(json.dumps(result["gate"], indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if not state["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
