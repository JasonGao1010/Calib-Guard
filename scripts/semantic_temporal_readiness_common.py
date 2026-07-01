#!/usr/bin/env python3
"""Shared readiness checks for the current CalibGuard route."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

STAGE9_V2_STATUS_MARKER = "freeze_stage9_repaired_positive_interface"
STAGE9_FROZEN_STATE = "audit_longer_window_temporal_rescue_potential"
TEMPORAL_WINDOW_READINESS = ROOT / "outputs" / "temporal_window_readiness.json"
SMOKE_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
SMOKE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
ORDINARY_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"
ORDINARY_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
STAGE9_V2_AUDIT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_audit.json"
BENEFICIAL_RESCUE_AUDIT = ROOT / "outputs" / "stage9_beneficial_rescue_signal_audit.json"
SCORE_COMPRESSION_OBSERVABLE_AUDIT = ROOT / "outputs" / "stage9_score_compression_observable_beneficial_audit.json"
STAGE9_POSITIVE_INTERFACE_FREEZE_AUDIT = ROOT / "outputs" / "stage9_repaired_positive_interface_freeze_audit.json"
LONGER_WINDOW_TEMPORAL_AUDIT = ROOT / "outputs" / "stage9_longer_window_temporal_accumulation_audit.json"
STAGE9_RWISE_ALIGNMENT_AUDIT = ROOT / "outputs" / "stage9_rwise_evidence_alignment_audit.json"
STAGE9_V3_GEOMETRIC_FEASIBILITY_AUDIT = (
    ROOT / "outputs" / "stage9_v3_r_aware_geometric_evidence_feasibility_audit.json"
)
STAGE9_V3_RAW_GEOMETRIC_EVIDENCE = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
STAGE9_V3_RAW_GEOMETRIC_REPORT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048_report.json"
STAGE9_V3_RAW_GEOMETRIC_AUDIT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_audit.json"
STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION = (
    ROOT / "outputs" / "stage9_v3_raw_geometric_positive_cluster_inspection.json"
)
STAGE9_V4_3D_OCCUPANCY_EVIDENCE = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
STAGE9_V4_3D_OCCUPANCY_REPORT = (
    ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048_report.json"
)
STAGE9_V4_3D_OCCUPANCY_AUDIT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_audit.json"
STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION = ROOT / "outputs" / "stage9_v4_3d_positive_cluster_inspection.json"
STAGE9_V5_FULL_SENSOR_FEATURE_CACHE = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
STAGE9_V5_FULL_SENSOR_REPORT = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048_report.json"
STAGE9_V5_FULL_SENSOR_AUDIT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"
STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION = ROOT / "outputs" / "stage9_v5_full_sensor_positive_cluster_inspection.json"
STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION = (
    ROOT / "outputs" / "stage9_v5_full_sensor_harmful_leakage_inspection.json"
)
STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE = (
    ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl"
)
STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT = (
    ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048_report.json"
)
STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT = (
    ROOT / "outputs" / "stage9_v5_1_local_alignment_and_harm_suppression_audit.json"
)
STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE = (
    ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl"
)
STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT = (
    ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048_report.json"
)
STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT = (
    ROOT / "outputs" / "stage9_v5_2_dense_correspondence_alignment_audit.json"
)
STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY = ROOT / "outputs" / "stage9_v5_2_harmful_leakage_replay.json"
STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT = ROOT / "outputs" / "stage9_v5_2_safe_dense_gate_audit.json"
STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION = (
    ROOT / "outputs" / "stage9_v5_2_dense_compression_loss_inspection.json"
)
STAGE9_V5_3_DENSE_TOKEN_SET_DATASET = (
    ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
)
STAGE9_V5_3_DENSE_TOKEN_SET_REPORT = (
    ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
)
STAGE9_V5_3_TOPK_RISK_VETO_AUDIT = ROOT / "outputs" / "stage9_v5_3_topk_risk_veto_aggregator_audit.json"
STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT = ROOT / "outputs" / "stage9_v5_3_positive_cluster_aggregator_audit.json"
STAGE9_V5_3_FAILURE_MODES_INSPECTION = ROOT / "outputs" / "stage9_v5_3_gate_failure_modes_inspection.json"
STAGE9_V5_4_SAFE_POSITIVE_AUDIT = ROOT / "outputs" / "stage9_v5_4_safe_positive_token_scoring_audit.json"
STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION = ROOT / "outputs" / "stage9_v5_4_rwise_token_alignment_inspection.json"
STAGE9_V5_4_VETO_PRESERVING_AUDIT = ROOT / "outputs" / "stage9_v5_4_veto_preserving_gate_audit.json"
STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION = (
    ROOT / "outputs" / "stage9_v5_5_beneficial_visibility_attribution.json"
)
STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP = ROOT / "outputs" / "stage9_v5_5_front_vs_bev_visibility_gap.json"
STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE = (
    ROOT / "outputs" / "stage9_v5_5_multicam_candidate_visibility_probe.json"
)
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_ROWS = (
    ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe.jsonl"
)
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT = (
    ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe_report.json"
)
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY_AUDIT = (
    ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_quality_audit.json"
)
STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_ROWS = (
    ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe.jsonl"
)
STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT = (
    ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe_audit.json"
)
STAGE9_V6_CONTAMINATION_INSPECTION = (
    ROOT / "outputs" / "stage9_v6_multicam_gate_contamination_inspection.json"
)
STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT = (
    ROOT / "outputs" / "stage9_v6_camera_agreement_and_density_normalization_audit.json"
)
STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT = (
    ROOT / "outputs" / "stage9_v6_camerawise_risk_veto_audit.json"
)
STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT = (
    ROOT / "outputs" / "stage9_v6_1_veto_preserving_multicam_gate_report.json"
)
STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT = (
    ROOT / "outputs" / "stage9_v6_1_plus_cvpr_robustness_report.json"
)
STAGE10_SMALL_SCOPE_DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"
STAGE10_SMALL_SCOPE_DECISION_AUDIT = ROOT / "outputs" / "stage10_small_scope_v6_decision_audit.json"
STAGE10_SMALL_SCOPE_THRESHOLD_RETENTION_AUDIT = (
    ROOT / "outputs" / "stage10_small_scope_v6_threshold_retention_audit.json"
)
STAGE10_SMALL_SCOPE_FAILURE_BOUNDARY_AUDIT = (
    ROOT / "outputs" / "stage10_small_scope_v6_failure_boundary_audit.json"
)
STAGE10_SMALL_SCOPE_REPORT = ROOT / "outputs" / "stage10_small_scope_v6_report.json"
STAGE10_SMALL_SCOPE_ACCEPT_PROFILE = ROOT / "outputs" / "stage10_small_scope_accept_bucket_profile.json"
STAGE10_SMALL_SCOPE_DEFER_DECOMPOSITION = ROOT / "outputs" / "stage10_small_scope_defer_bucket_decomposition.json"
STAGE10_SMALL_SCOPE_REJECT_AUTOPSY = ROOT / "outputs" / "stage10_small_scope_reject_diagnostic_autopsy.json"
STAGE10_SMALL_SCOPE_THRESHOLD_DETAIL = ROOT / "outputs" / "stage10_small_scope_threshold_retention_detail.json"
STAGE10_SMALL_SCOPE_RWISE_NORISK = ROOT / "outputs" / "stage10_small_scope_rwise_norisk_interpretation.json"
STAGE10_SMALL_SCOPE_SUMMARY_TABLE = ROOT / "outputs" / "stage10_small_scope_summary_table.json"
STAGE10_SMALL_SCOPE_ANALYSIS_REPORT = (
    ROOT / "outputs" / "stage10_small_scope_v6_prototype_analysis_report.json"
)
STAGE10_1_MULTICAM_SEMANTIC_CACHE_ROWS = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_semantic_cache.jsonl"
)
STAGE10_1_MULTICAM_SEMANTIC_CACHE_REPORT = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_semantic_cache_report.json"
)
STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY_AUDIT = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_semantic_cache_quality_audit.json"
)
STAGE10_1_VISIBILITY_GUIDED_PROBE_ROWS = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_visibility_guided_probe.jsonl"
)
STAGE10_1_VISIBILITY_GUIDED_PROBE_AUDIT = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_visibility_guided_probe_audit.json"
)
STAGE10_1_DECISION_TABLE = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_table.json"
STAGE10_1_DECISION_AUDIT = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_audit.json"
STAGE10_1_COVERAGE_DECOMPOSITION = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_coverage_decomposition.json"
)
STAGE10_1_THRESHOLD_SENSITIVITY = ROOT / "outputs" / "stage10_1_ordinary_1950_threshold_sensitivity.json"
STAGE10_1_ABLATION_CONTROLS = ROOT / "outputs" / "stage10_1_ordinary_1950_ablation_controls.json"
STAGE10_1_BOOTSTRAP_UNCERTAINTY = ROOT / "outputs" / "stage10_1_ordinary_1950_bootstrap_uncertainty.json"
STAGE10_1_MULTICAM_EXPANSION_REPORT = (
    ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_expansion_report.json"
)
STAGE10_2_HARMFUL_ACCEPT_AUTOPSY = ROOT / "outputs" / "stage10_2_harmful_accept_autopsy.json"
STAGE10_2_NO_RISK_ACCEPT_DECOMPOSITION = ROOT / "outputs" / "stage10_2_no_risk_accept_decomposition.json"
STAGE10_2_SMALL_VS_ORDINARY_SHIFT_AUDIT = ROOT / "outputs" / "stage10_2_small_vs_ordinary_shift_audit.json"
STAGE10_2_GATE_F_COMPONENT_FAILURE_AUDIT = ROOT / "outputs" / "stage10_2_gate_f_component_failure_audit.json"
STAGE10_2_DESIGN_STATUS = ROOT / "outputs" / "stage10_2_design_status.json"
STAGE10_3_RISK_TAIL_VETO_REWRITE_AUDIT = (
    ROOT / "outputs" / "stage10_3_risk_tail_veto_rewrite_audit.json"
)
STAGE10_3_SECONDARY_RISK_DEFER_AUDIT = (
    ROOT / "outputs" / "stage10_3_secondary_risk_defer_audit.json"
)
STAGE10_3_R_AWARE_ACCEPT_SPLIT_AUDIT = (
    ROOT / "outputs" / "stage10_3_r_aware_accept_split_audit.json"
)
STAGE10_3_ORDINARY_DECISION_REWRITE_REPORT = (
    ROOT / "outputs" / "stage10_3_ordinary_decision_rewrite_report.json"
)
STAGE10_4_SECONDARY_RISK_SIGNAL_AUDIT = ROOT / "outputs" / "stage10_4_secondary_risk_signal_audit.json"
STAGE10_4_NARROW_CAPTURED_RISK_VETO_AUDIT = ROOT / "outputs" / "stage10_4_narrow_captured_risk_veto_audit.json"
STAGE10_4_PREWRITEBACK_RULE_SCAN = ROOT / "outputs" / "stage10_4_prewriteback_rule_scan.json"
STAGE10_4_ORDINARY_PREWRITEBACK_DECISION_TABLE = (
    ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
)
STAGE10_4_PREWRITEBACK_RULE_REPORT = ROOT / "outputs" / "stage10_4_prewriteback_rule_report.json"
STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_5_residual_harmful_autopsy.json"
STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION = (
    ROOT / "outputs" / "stage10_5_residual_no_risk_decomposition.json"
)
STAGE10_5_V6_PRESERVATION_LOSS_AUDIT = ROOT / "outputs" / "stage10_5_v6_preservation_loss_audit.json"
STAGE10_5_RULE_REFINEMENT_status_note = (
    ROOT / "outputs" / "stage10_5_rule_refinement_status.json"
)
STAGE10_6_QUALITY_SPLIT_ACTION_TABLE = (
    ROOT / "outputs" / "stage10_6_quality_split_action_table.json"
)
STAGE10_6_TARGETED_VETO_PROBE_AUDIT = (
    ROOT / "outputs" / "stage10_6_targeted_veto_probe_audit.json"
)
STAGE10_6_QUALITY_SPLIT_REPORT = (
    ROOT / "outputs" / "stage10_6_quality_split_and_targeted_veto_report.json"
)
STAGE10_7_QUALITY_BUCKET_TRIGGER_AUDIT = (
    ROOT / "outputs" / "stage10_7_quality_bucket_prewriteback_trigger_audit.json"
)
STAGE10_8_FINAL_POLICY_TABLE_FREEZE = (
    ROOT / "outputs" / "stage10_8_final_policy_table_freeze_report.json"
)
STAGE10_9_CONTROLLED_WIDER_VALIDATION_PREFLIGHT = (
    ROOT / "outputs" / "stage10_9_controlled_wider_validation_preflight_report.json"
)
STAGE10_9_CONTROLLED_WIDER_VALIDATION_MANIFEST = (
    ROOT / "outputs" / "stage10_9_controlled_wider_validation_manifest_report.json"
)
STAGE10_9_CONTROLLED_WIDER_VALIDATION_STRATIFIED_SMOKE = (
    ROOT / "outputs" / "stage10_9_controlled_wider_validation_report_stratified_smoke.json"
)
STAGE10_9_CONTROLLED_WIDER_VALIDATION_REPORT = (
    ROOT / "outputs" / "stage10_9_controlled_wider_validation_report.json"
)
STAGE10_9_LOW_DISK_VALIDATION_RUN_REPORT = (
    ROOT / "outputs" / "stage10_9_low_disk_validation_run_report.json"
)
STAGE10_10_PAPER_TABLE_AND_DEFER_COST = (
    ROOT / "outputs" / "stage10_10_paper_table_and_defer_cost_report.json"
)
STAGE10_11_FULL_RUN_READINESS = ROOT / "outputs" / "stage10_11_full_run_readiness.json"
STAGE10_12_LOW_DISK_RUN_REPORT = (
    ROOT / "outputs" / "stage10_12_full_68298_low_disk_run_report.json"
)
STAGE10_12_FROZEN_TRANSFER_REPORT = (
    ROOT / "outputs" / "stage10_12_full_68298_frozen_transfer_report.json"
)
STAGE10_12_FINAL_AUDIT_SUMMARY = (
    ROOT / "outputs" / "stage10_12_full_68298_final_audit_summary.json"
)
STAGE10_12_FROZEN_POLICY_TABLE = (
    ROOT / "outputs" / "stage10_12_full_68298_frozen_policy_table.json"
)
STAGE10_13_FULL_DEFER_TAXONOMY = (
    ROOT / "outputs" / "stage10_13_full_defer_taxonomy_report.json"
)
STAGE10_13_FULL_DEFER_TAXONOMY_TABLE = (
    ROOT / "outputs" / "stage10_13_full_defer_taxonomy_table.csv"
)
STAGE10_13_LOW_RISK_RECOVERY_CANDIDATES = (
    ROOT / "outputs" / "stage10_13_low_risk_recovery_candidates.csv"
)
STAGE10_13_FULL_DEFER_TAXONOMY_AUDIT_MD = (
    ROOT / "outputs" / "stage10_13_full_defer_taxonomy_audit.md"
)
STAGE10_14_RECOVERY_POOL_AUTOPSY = (
    ROOT / "outputs" / "stage10_14_recovery_pool_autopsy_report.json"
)
STAGE10_14_RECOVERY_POOL_FEATURE_CONTRAST = (
    ROOT / "outputs" / "stage10_14_recovery_pool_feature_contrast.csv"
)
STAGE10_14_HARMFUL_RECOVERY_POOL_AUTOPSY = (
    ROOT / "outputs" / "stage10_14_harmful_recovery_pool_autopsy.csv"
)
STAGE10_14_NO_RISK_RWISE_DECOMPOSITION = (
    ROOT / "outputs" / "stage10_14_no_risk_rwise_decomposition.csv"
)
STAGE10_14_CANDIDATE_RECOVERY_EVIDENCE_RULES = (
    ROOT / "outputs" / "stage10_14_candidate_recovery_evidence_rules.csv"
)
STAGE10_14_RECOVERY_EVIDENCE_AUDIT_MD = (
    ROOT / "outputs" / "stage10_14_recovery_evidence_audit.md"
)
STAGE10_15A_EVIDENCE_DESIGN_REPORT = (
    ROOT / "outputs" / "stage10_15a_evidence_design_report.json"
)
STAGE10_15A_SECONDARY_RISK_PROXY_AUDIT = (
    ROOT / "outputs" / "stage10_15a_secondary_risk_proxy_audit.csv"
)
STAGE10_15A_FRONT_TAIL_OVERRIDE_AUDIT = (
    ROOT / "outputs" / "stage10_15a_front_tail_override_audit.csv"
)
STAGE10_15A_BENEFICIAL_PRESERVATION_AUDIT = (
    ROOT / "outputs" / "stage10_15a_beneficial_preservation_audit.csv"
)
STAGE10_15A_CANDIDATE_SUBSPACE_SCAN = (
    ROOT / "outputs" / "stage10_15a_candidate_subspace_scan.csv"
)
STAGE10_15A_EVIDENCE_DESIGN_AUDIT_MD = (
    ROOT / "outputs" / "stage10_15a_evidence_design_audit.md"
)
STAGE10_16_FULL_SPLIT_ROBUSTNESS_REPORT = (
    ROOT / "outputs" / "stage10_16_full_split_robustness_report.json"
)
STAGE10_16_FULL_SPLIT_ROBUSTNESS_TABLE = (
    ROOT / "outputs" / "stage10_16_full_split_robustness_table.csv"
)
STAGE10_16_FULL_SPLIT_ROBUSTNESS_AUDIT_MD = (
    ROOT / "outputs" / "stage10_16_full_split_robustness_audit.md"
)
STAGE10_17_PAPER_ABLATION_BASELINE_REPORT = (
    ROOT / "outputs" / "stage10_17_paper_ablation_and_baseline_report.json"
)
STAGE10_17_FULL_BASELINE_ABLATION_TABLE = (
    ROOT / "outputs" / "stage10_17_full_baseline_ablation_table.csv"
)
STAGE10_17_COMPONENT_CONTROL_TABLE = (
    ROOT / "outputs" / "stage10_17_component_control_table.csv"
)
STAGE10_17_PAPER_ABLATION_BASELINE_AUDIT_MD = (
    ROOT / "outputs" / "stage10_17_paper_ablation_and_baseline_audit.md"
)
STAGE10_18_PAPER_TABLE_CONSOLIDATION_REPORT = (
    ROOT / "outputs" / "stage10_18_paper_table_consolidation_report.json"
)
STAGE10_18_CONSOLIDATED_PAPER_MAIN_TABLE = (
    ROOT / "outputs" / "stage10_18_consolidated_paper_main_table.csv"
)
STAGE10_18_RESULTS_SECTION_DRAFT = (
    ROOT / "outputs" / "stage10_18_results_section_draft.md"
)
STAGE10_18_PAPER_TABLE_CONSOLIDATION_AUDIT_MD = (
    ROOT / "outputs" / "stage10_18_paper_table_consolidation_audit.md"
)
STAGE11_0_LEARNING_READINESS_REPORT = (
    ROOT / "outputs" / "stage11_0_learning_readiness_report.json"
)
STAGE11_0_SCENE_SPLIT_MANIFEST = ROOT / "outputs" / "stage11_0_scene_split_manifest.csv"
STAGE11_0_OOF_RISK_DECOMPOSITION_BASELINE = (
    ROOT / "outputs" / "stage11_0_oof_risk_decomposition_baseline.csv"
)
STAGE11_0_TOPK_RECOVERY_RANKING_AUDIT = (
    ROOT / "outputs" / "stage11_0_topk_recovery_ranking_audit.csv"
)
STAGE11_0_LEARNING_BOUNDARY_AUDIT_MD = (
    ROOT / "outputs" / "stage11_0_learning_boundary_audit.md"
)
STAGE11_1_POLICY_DISTILLATION_REPORT = (
    ROOT / "outputs" / "stage11_1_policy_distillation_surrogate_report.json"
)
STAGE11_1_POLICY_DISTILLATION_OOF = (
    ROOT / "outputs" / "stage11_1_policy_distillation_oof_predictions.csv"
)
STAGE11_1_POLICY_DISTILLATION_CONFUSION = (
    ROOT / "outputs" / "stage11_1_policy_distillation_action_confusion.csv"
)
STAGE11_1_POLICY_DISTILLATION_THRESHOLD_AUDIT = (
    ROOT / "outputs" / "stage11_1_policy_distillation_accept_threshold_audit.csv"
)
STAGE11_1_POLICY_DISTILLATION_FEATURE_IMPORTANCE = (
    ROOT / "outputs" / "stage11_1_policy_distillation_feature_importance.csv"
)
STAGE11_1_POLICY_DISTILLATION_AUDIT_MD = (
    ROOT / "outputs" / "stage11_1_policy_distillation_surrogate_audit.md"
)
STAGE12_1_RISK_COVERAGE_REPORT = ROOT / "outputs" / "stage12_1_risk_coverage_curves.json"
STAGE12_1_RISK_COVERAGE_TABLE = ROOT / "outputs" / "stage12_1_risk_coverage_curves.csv"
STAGE12_1_RISK_COVERAGE_AUDIT_MD = ROOT / "outputs" / "stage12_1_risk_coverage_curves.md"
STAGE12_2_METHOD_FORMALIZATION_REPORT = (
    ROOT / "outputs" / "stage12_2_method_formalization_report.json"
)
STAGE12_2_METHOD_FORMALIZATION_TABLE = (
    ROOT / "outputs" / "stage12_2_method_formalization_table.csv"
)
STAGE12_2_METHOD_CONTRACT = ROOT / "outputs" / "stage12_2_method_contract.md"
STAGE12_3_I2PNET_TRANSFER_REPORT = ROOT / "outputs" / "stage12_3_i2pnet_transfer_report.json"
STAGE12_3_I2PNET_TRANSFER_TABLE = ROOT / "outputs" / "stage12_3_i2pnet_transfer_table.csv"
STAGE12_3_I2PNET_TRANSFER_AUDIT_MD = ROOT / "outputs" / "stage12_3_i2pnet_transfer_audit.md"
STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_REPORT = (
    ROOT / "outputs" / "stage12_4_second_downstream_preflight.json"
)
STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_TABLE = (
    ROOT / "outputs" / "stage12_4_second_downstream_preflight_table.csv"
)
STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_AUDIT_MD = (
    ROOT / "outputs" / "stage12_4_second_downstream_preflight_audit.md"
)
STAGE12_5_STATISTICAL_RELIABILITY_REPORT = (
    ROOT / "outputs" / "stage12_5_statistical_reliability_report.json"
)
STAGE12_5_STATISTICAL_RELIABILITY_TABLE = (
    ROOT / "outputs" / "stage12_5_statistical_reliability_table.csv"
)
STAGE12_5_STATISTICAL_RELIABILITY_AUDIT_MD = (
    ROOT / "outputs" / "stage12_5_statistical_reliability_audit.md"
)
STAGE12_6_CVPR_PACKAGE_REPORT = (
    ROOT / "outputs" / "stage12_6_cvpr_enhancement_package_report.json"
)
STAGE12_6_CLAIM_EVIDENCE_MAP = ROOT / "outputs" / "stage12_6_claim_evidence_map.csv"
STAGE12_6_RESULTS_ADDENDUM = ROOT / "outputs" / "stage12_6_cvpr_results_addendum.md"
STAGE12_6_METHOD_OVERVIEW_SVG = ROOT / "outputs" / "stage12_6_method_overview.svg"
STAGE13_I2PNET_FROZEN_TRANSFER_REPORT = (
    ROOT / "outputs" / "stage13_i2pnet_frozen_policy_transfer_report.json"
)
STAGE13_I2PNET_POLICY_BUCKET_TABLE = (
    ROOT / "outputs" / "stage13_i2pnet_policy_bucket_table.csv"
)
STAGE13_I2PNET_FROZEN_TRANSFER_AUDIT_MD = (
    ROOT / "outputs" / "stage13_i2pnet_frozen_policy_transfer_audit.md"
)
STAGE13_I2PNET_TRANSFER_RUN_REPORT = (
    ROOT / "outputs" / "stage13_i2pnet_frozen_transfer_run_report.json"
)
STAGE13_I2PNET_CANDIDATE_SEMANTICS_REPORT = (
    ROOT / "outputs" / "stage13_i2pnet_candidate_semantics_audit.json"
)
STAGE13_I2PNET_CANDIDATE_SEMANTICS_AUDIT_MD = (
    ROOT / "outputs" / "stage13_i2pnet_candidate_semantics_audit.md"
)
STAGE13_SECOND_DOWNSTREAM_REPORT = (
    ROOT / "outputs" / "stage13_second_downstream_bounded_attempt.json"
)
STAGE13_SECOND_DOWNSTREAM_TABLE = (
    ROOT / "outputs" / "stage13_second_downstream_route_table.csv"
)
STAGE13_SECOND_DOWNSTREAM_AUDIT_MD = (
    ROOT / "outputs" / "stage13_second_downstream_bounded_attempt.md"
)
STAGE13_GENERALIZATION_ADDENDUM_REPORT = (
    ROOT / "outputs" / "stage13_generalization_addendum_report.json"
)
STAGE13_GENERALIZATION_CLAIM_TABLE = (
    ROOT / "outputs" / "stage13_generalization_claim_table.csv"
)
STAGE13_GENERALIZATION_ADDENDUM_MD = (
    ROOT / "outputs" / "stage13_generalization_addendum.md"
)
STAGE13_5_RULE_BASELINE_FREEZE_REPORT = (
    ROOT / "outputs" / "stage13_5_calibguard_rule_baseline_freeze_report.json"
)
STAGE13_5_RULE_BASELINE_TABLE = (
    ROOT / "outputs" / "stage13_5_calibguard_rule_baseline_table.csv"
)
STAGE13_5_RULE_POLICY_CONTRACT = (
    ROOT / "outputs" / "stage13_5_calibguard_rule_policy_contract.md"
)
STAGE14_SSL_MANIFEST_REPORT = ROOT / "outputs" / "stage14_ssl_manifest_report.json"
STAGE14_SSL_MANIFEST = ROOT / "outputs" / "stage14_ssl_manifest.jsonl"
STAGE14_SSL_LEAKAGE_AUDIT = ROOT / "outputs" / "stage14_ssl_leakage_audit.json"
STAGE14_SSL_TRAINING_REPORT = ROOT / "outputs" / "stage14_ssl_training_report.json"
STAGE14_SSL_EMBEDDINGS = ROOT / "outputs" / "stage14_ssl_candidate_embeddings.npz"
STAGE14_SSL_EMBEDDING_INDEX = ROOT / "outputs" / "stage14_ssl_candidate_embedding_index.csv"
STAGE14_SSL_REPRESENTATION_AUDIT = ROOT / "outputs" / "stage14_ssl_representation_audit.json"
STAGE15_SSL_EXTENSION_REPORT = (
    ROOT / "outputs" / "stage15_ssl_baseline_preserving_extension_report.json"
)
STAGE15_SSL_RETRIEVAL_TABLE = ROOT / "outputs" / "stage15_ssl_retrieval_audit.csv"
STAGE15_SSL_TOPK_TABLE = ROOT / "outputs" / "stage15_ssl_topk_extension_audit.csv"
STAGE16_OBSERVABLE_MANIFEST_REPORT = ROOT / "outputs" / "stage16_observable_manifest_report.json"
STAGE16_OBSERVABLE_MANIFEST = ROOT / "outputs" / "stage16_observable_manifest.jsonl"
STAGE16_COMPLEMENT_INDEX_FREEZE = ROOT / "outputs" / "stage16_complement_index_freeze.json"
STAGE16_UTILITY_NORMALIZATION_AUDIT = ROOT / "outputs" / "stage16_utility_normalization_audit.json"
STAGE16_INVARIANCE_SENSITIVITY_REPORT = ROOT / "outputs" / "stage16_invariance_sensitivity_report.json"
STAGE16_MASK_ALIGNMENT_AUDIT = ROOT / "outputs" / "stage16_mask_alignment_audit.json"
STAGE16_TRAINING_REPORT = ROOT / "outputs" / "stage16_training_report.json"
STAGE16_EXPANSION_CURVE = ROOT / "outputs" / "stage16_rule_complement_expansion_curve.csv"
STAGE16_FINAL_AUDIT_REPORT = ROOT / "outputs" / "stage16_final_audit_report.json"
STAGE16_2_FREEDOM_REPORT = ROOT / "outputs" / "stage16_2_freedom_identifiability_report.json"
STAGE16_2_FREEDOM_EXPANSION_CURVE = ROOT / "outputs" / "stage16_2_freedom_expansion_curve.csv"
STAGE16_2_WITHIN_BUCKET_TABLE = ROOT / "outputs" / "stage16_2_within_bucket_residual_audit.csv"
STAGE16_2_RANK_TRANSFORM_TABLE = ROOT / "outputs" / "stage16_2_rank_transform_audit.csv"
STAGE17_ACCEPTANCE_FIELD_REPORT = ROOT / "outputs" / "stage17_acceptance_field_report.json"
STAGE17_ACCEPTANCE_FIELD_ABLATION = ROOT / "outputs" / "stage17_acceptance_field_ablation.csv"
STAGE17_ACCEPTANCE_FIELD_GEOMETRY = ROOT / "outputs" / "stage17_acceptance_field_geometry_audit.csv"
STAGE17_ACCEPTANCE_FIELD_CALIBRATION = ROOT / "outputs" / "stage17_acceptance_field_calibration_curve.csv"
STAGE18A_CVPR_CLOSURE_REPORT = ROOT / "outputs" / "stage18a_cvpr_closure_report.json"
STAGE18A_SAFETY_BASIN_REPORT = ROOT / "outputs" / "stage18a_safety_basin_stability_report.json"
STAGE18A_SAFETY_RECALL_PARETO = ROOT / "outputs" / "stage18a_safety_recall_pareto.csv"
STAGE18A_BOUNDARY_STRESS_CURVE = ROOT / "outputs" / "stage18a_boundary_stress_curve.csv"
STAGE18A_RECOVERY_DECOMPOSITION_CURVE = ROOT / "outputs" / "stage18a_recovery_decomposition_curve.csv"
STAGE18A_CLOSURE_AUDIT_MD = ROOT / "outputs" / "stage18a_cvpr_closure_audit.md"
STAGE18B_CVPR_REVIEWER_RISK_REPORT = ROOT / "outputs" / "stage18b_cvpr_reviewer_risk_reduction_report.json"
STAGE18B_CROSS_DISTRIBUTION = ROOT / "outputs" / "stage18b_cross_distribution_stability.csv"
STAGE18B_MINIMAL_SUFFICIENCY = ROOT / "outputs" / "stage18b_minimal_sufficiency_ablation.csv"
STAGE18B_STRONG_LEARNING = ROOT / "outputs" / "stage18b_strong_learning_baselines.csv"
STAGE18B_CONFIDENCE_CALIBRATION = ROOT / "outputs" / "stage18b_confidence_calibration_curve.csv"
STAGE18B_CONFIDENCE_CALIBRATION_SUMMARY = ROOT / "outputs" / "stage18b_confidence_calibration_summary.csv"
STAGE18B_ACCEPT_CONFIDENCE_HISTOGRAM = ROOT / "outputs" / "stage18b_accept_confidence_histogram.csv"
STAGE18B_BOUNDARY_HARDNESS = ROOT / "outputs" / "stage18b_boundary_hardness_curve.csv"
STAGE18B_BASIN_GEOMETRY_PROJECTION = ROOT / "outputs" / "stage18b_basin_geometry_projection.csv"
STAGE18B_BASIN_GEOMETRY_SUMMARY = ROOT / "outputs" / "stage18b_basin_geometry_summary.csv"
STAGE18B_AUDIT_MD = ROOT / "outputs" / "stage18b_cvpr_reviewer_risk_reduction_audit.md"
STAGE18C_GENERALIZATION_CLOSURE_REPORT = ROOT / "outputs" / "stage18c_generalization_closure_report.json"
STAGE18C_DOWNSTREAM2_REPORT = ROOT / "outputs" / "stage18c_downstream2_report.json"
STAGE18C_I2PNET_TRANSFER_REPORT = ROOT / "outputs" / "stage18c_i2pnet_transfer_report.json"
STAGE18C_MV2D_CONTRACT = ROOT / "outputs" / "stage18c_mv2d_calibration_contract.csv"
STAGE18C_MV2D_SMOKE = ROOT / "outputs" / "stage18c_mv2d_extrinsic_sensitivity_smoke.csv"
STAGE18C_DOWNSTREAM2_NOISE = ROOT / "outputs" / "stage18c_downstream2_metric_noise_floor.csv"
STAGE18C_DOWNSTREAM2_MANIFEST = ROOT / "outputs" / "stage18c_downstream2_candidate_manifest.csv"
STAGE18C_DOWNSTREAM2_LABELS = ROOT / "outputs" / "stage18c_downstream2_effect_labels.csv"
STAGE18C_DOWNSTREAM2_AUDIT = ROOT / "outputs" / "stage18c_downstream2_transfer_audit.csv"
STAGE18C_I2PNET_CONTRACT = ROOT / "outputs" / "stage18c_i2pnet_candidate_contract.csv"
STAGE18C_I2PNET_COMPATIBLE = ROOT / "outputs" / "stage18c_i2pnet_compatible_subset_manifest.csv"
STAGE18C_AUDIT_MD = ROOT / "outputs" / "stage18c_generalization_closure_audit.md"
STAGE18D_SIMULATED_UPDATE_REPORT = ROOT / "outputs" / "stage18d_simulated_update_selection_report.json"
STAGE18D_I2PNET_REPORT = ROOT / "outputs" / "stage18d_i2pnet_sim_transfer_report.json"
STAGE18D_GTPERTURB_REPORT = ROOT / "outputs" / "stage18d_gtperturb_transfer_report.json"
STAGE18D_I2PNET_CONTRACT = ROOT / "outputs" / "stage18d_i2pnet_sim_candidate_contract.csv"
STAGE18D_I2PNET_BINS = ROOT / "outputs" / "stage18d_i2pnet_sim_magnitude_bins.csv"
STAGE18D_I2PNET_POLICY = ROOT / "outputs" / "stage18d_i2pnet_sim_policy_audit.csv"
STAGE18D_GTPERTURB_MANIFEST = ROOT / "outputs" / "stage18d_gtperturb_candidate_manifest.csv"
STAGE18D_GTPERTURB_LABELS = ROOT / "outputs" / "stage18d_gtperturb_effect_labels.csv"
STAGE18D_GTPERTURB_POLICY = ROOT / "outputs" / "stage18d_gtperturb_policy_audit.csv"
STAGE18D_GTPERTURB_BINS = ROOT / "outputs" / "stage18d_gtperturb_magnitude_bins.csv"
STAGE18D_UNIFIED_AUDIT = ROOT / "outputs" / "stage18d_unified_natural_simulated_audit.csv"
SEMANTIC_QUALITY_AUDIT = ROOT / "outputs" / "semantic_segmentation_quality_audit.json"
SEMANTIC_QUALITY_AUDIT_ORDINARY = ROOT / "outputs" / "semantic_segmentation_quality_audit_ordinary_256.json"
STAGE6_BOUNDARY_AUDIT = ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"
STAGE7_SEMANTIC_REGIONS_AUDIT = ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json"
STAGE8_TEMPORAL_WINDOW_AUDIT = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"
STAGE8_CLEANLINESS_AUDIT = ROOT / "outputs" / "stage8_cleanliness_audit.json"
STAGE10_POLICY_TUNING = ROOT / "outputs" / "stage10_policy_from_stage9_v2_tuning.json"
STAGE10_POLICY_DECISIONS = ROOT / "outputs" / "stage10_policy_from_stage9_v2_decisions_ordinary_2048.jsonl"

ACTIVE_DOCS = [
    ROOT / "README.md",
    ROOT / "state.md",
    ROOT / "artifact_index.md",
    ROOT / "worklog.md",
]

REQUIRED_CODE = [
    ROOT / "calibguard" / "schemas.py",
    ROOT / "calibguard" / "leakage.py",
    ROOT / "calibguard" / "policy.py",
    ROOT / "scripts" / "run_target_semantic_temporal_evidence.py",
    ROOT / "scripts" / "audit_stage9_paired_semantic_temporal_fusion.py",
    ROOT / "scripts" / "audit_stage9_beneficial_rescue_signal.py",
    ROOT / "scripts" / "audit_stage9_score_compression_and_observable_beneficial.py",
    ROOT / "scripts" / "repair_stage9_positive_interface_artifact.py",
    ROOT / "scripts" / "audit_stage9_repaired_positive_interface_freeze.py",
    ROOT / "scripts" / "audit_stage9_longer_window_temporal_accumulation.py",
    ROOT / "scripts" / "audit_stage9_rwise_evidence_alignment.py",
    ROOT / "scripts" / "audit_stage9_v3_r_aware_geometric_evidence_feasibility.py",
    ROOT / "scripts" / "generate_stage9_v3_raw_geometric_evidence.py",
    ROOT / "scripts" / "audit_stage9_v3_raw_geometric_evidence.py",
    ROOT / "scripts" / "inspect_stage9_v3_raw_geometric_positive_clusters.py",
    ROOT / "scripts" / "generate_stage9_v4_multisweep_3d_occupancy_evidence.py",
    ROOT / "scripts" / "audit_stage9_v4_multisweep_3d_occupancy_evidence.py",
    ROOT / "scripts" / "inspect_stage9_v4_3d_positive_clusters.py",
    ROOT / "scripts" / "generate_stage9_v5_full_sensor_feature_cache.py",
    ROOT / "scripts" / "audit_stage9_v5_full_sensor_pairwise_evidence.py",
    ROOT / "scripts" / "inspect_stage9_v5_full_sensor_positive_clusters.py",
    ROOT / "scripts" / "inspect_stage9_v5_full_sensor_harmful_leakage.py",
    ROOT / "scripts" / "generate_stage9_v5_1_local_alignment_feature_cache.py",
    ROOT / "scripts" / "audit_stage9_v5_1_local_alignment_and_harm_suppression.py",
    ROOT / "scripts" / "generate_stage9_v5_2_dense_correspondence_tokens.py",
    ROOT / "scripts" / "audit_stage9_v5_2_dense_correspondence_alignment.py",
    ROOT / "scripts" / "inspect_stage9_v5_2_harmful_leakage_replay.py",
    ROOT / "scripts" / "audit_stage9_v5_2_safe_dense_gate.py",
    ROOT / "scripts" / "inspect_stage9_v5_2_dense_compression_loss.py",
    ROOT / "scripts" / "generate_stage9_v5_3_dense_token_set_dataset.py",
    ROOT / "scripts" / "audit_stage9_v5_3_topk_risk_veto_aggregator.py",
    ROOT / "scripts" / "audit_stage9_v5_3_positive_cluster_aggregator.py",
    ROOT / "scripts" / "inspect_stage9_v5_3_gate_failure_modes.py",
    ROOT / "scripts" / "audit_stage9_v5_4_safe_positive_token_scoring.py",
    ROOT / "scripts" / "inspect_stage9_v5_4_rwise_token_alignment.py",
    ROOT / "scripts" / "audit_stage9_v5_4_veto_preserving_gate.py",
    ROOT / "scripts" / "inspect_stage9_v5_5_beneficial_visibility_attribution.py",
    ROOT / "scripts" / "audit_stage9_v5_5_front_vs_bev_visibility_gap.py",
    ROOT / "scripts" / "audit_stage9_v5_5_multicam_candidate_visibility_probe.py",
    ROOT / "scripts" / "generate_stage9_v6_multicam_semantic_cache_probe.py",
    ROOT / "scripts" / "audit_stage9_v6_multicam_semantic_cache_quality.py",
    ROOT / "scripts" / "audit_stage9_v6_visibility_guided_dense_correspondence_probe.py",
    ROOT / "scripts" / "inspect_stage9_v6_multicam_gate_contamination.py",
    ROOT / "scripts" / "audit_stage9_v6_camera_agreement_and_density_normalization.py",
    ROOT / "scripts" / "audit_stage9_v6_camerawise_risk_veto.py",
    ROOT / "scripts" / "audit_stage9_v6_1_veto_preserving_multicam_gate.py",
    ROOT / "scripts" / "audit_stage9_v6_1_plus_cvpr_robustness.py",
    ROOT / "scripts" / "audit_stage10_small_scope_prototype_v6_coverage.py",
    ROOT / "scripts" / "analyze_stage10_small_scope_v6_prototype_boundaries.py",
    ROOT / "scripts" / "audit_stage10_1_ordinary_1950_multicam_expansion.py",
    ROOT / "scripts" / "audit_stage10_2_failure_type_diagnosis.py",
    ROOT / "scripts" / "audit_stage10_3_r_aware_secondary_risk_defer_gate.py",
    ROOT / "scripts" / "audit_stage10_4_prewriteback_secondary_risk_and_narrow_veto.py",
    ROOT / "scripts" / "audit_stage10_5_residual_contamination_diagnosis.py",
    ROOT / "scripts" / "audit_stage10_6_quality_split_and_targeted_veto_probe.py",
    ROOT / "scripts" / "audit_stage10_7_quality_bucket_prewriteback_trigger_audit.py",
    ROOT / "scripts" / "audit_stage10_8_final_policy_table_freeze.py",
    ROOT / "scripts" / "audit_stage10_9_controlled_wider_validation.py",
    ROOT / "scripts" / "materialize_stage10_9_controlled_wider_slice_manifest.py",
    ROOT / "scripts" / "run_stage10_9_controlled_wider_low_disk_validation.py",
    ROOT / "scripts" / "audit_stage10_9_controlled_wider_policy_transfer.py",
    ROOT / "scripts" / "audit_stage10_10_paper_table_and_defer_cost.py",
    ROOT / "scripts" / "audit_stage10_11_full_run_readiness.py",
    ROOT / "scripts" / "run_stage10_12_full_frozen_transfer_low_disk.py",
    ROOT / "scripts" / "audit_stage10_13_full_defer_taxonomy.py",
    ROOT / "scripts" / "audit_stage10_14_recovery_evidence_redesign.py",
    ROOT / "scripts" / "audit_stage10_15a_secondary_risk_and_front_tail_evidence_design.py",
    ROOT / "scripts" / "audit_stage10_16_full_split_robustness.py",
    ROOT / "scripts" / "audit_stage10_17_paper_ablation_and_baseline.py",
    ROOT / "scripts" / "audit_stage10_18_paper_table_consolidation.py",
    ROOT / "scripts" / "audit_stage11_0_learning_readiness_and_oof_risk_decomposition.py",
    ROOT / "scripts" / "audit_stage11_1_policy_distillation_surrogate.py",
    ROOT / "scripts" / "audit_stage12_1_risk_coverage_curves.py",
    ROOT / "scripts" / "audit_stage12_2_method_formalization.py",
    ROOT / "scripts" / "audit_stage12_3_i2pnet_transfer.py",
    ROOT / "scripts" / "audit_stage12_4_second_downstream_preflight.py",
    ROOT / "scripts" / "audit_stage12_5_statistical_reliability.py",
    ROOT / "scripts" / "audit_stage12_6_cvpr_paper_package.py",
    ROOT / "scripts" / "run_stage13_i2pnet_frozen_transfer.py",
    ROOT / "scripts" / "audit_stage13_i2pnet_candidate_semantics.py",
    ROOT / "scripts" / "audit_stage13_i2pnet_frozen_policy_transfer.py",
    ROOT / "scripts" / "audit_stage13_second_downstream_bounded_attempt.py",
    ROOT / "scripts" / "audit_stage13_generalization_addendum.py",
    ROOT / "scripts" / "audit_stage13_5_calibguard_rule_baseline_freeze.py",
    ROOT / "scripts" / "build_stage14_ssl_risk_representation_manifest.py",
    ROOT / "scripts" / "train_stage14_ssl_risk_representation.py",
    ROOT / "scripts" / "audit_stage14_ssl_representation.py",
    ROOT / "scripts" / "audit_stage15_ssl_offline_extension.py",
    ROOT / "scripts" / "build_stage16_observable_manifest.py",
    ROOT / "scripts" / "train_stage16_observable_manifold.py",
    ROOT / "scripts" / "audit_stage16_rule_complement_expansion.py",
    ROOT / "scripts" / "audit_stage16_2_freedom_identifiability.py",
    ROOT / "scripts" / "audit_stage17_acceptance_field.py",
    ROOT / "scripts" / "audit_stage18a_cvpr_closure_package.py",
    ROOT / "scripts" / "audit_stage18b_cvpr_reviewer_risk_reduction.py",
    ROOT / "scripts" / "audit_stage18c_generalization_closure.py",
    ROOT / "scripts" / "audit_stage18d_simulated_writeback_generalization.py",
    ROOT / "scripts" / "audit_semantic_segmentation_quality.py",
    ROOT / "scripts" / "audit_stage6_prewriteback_boundary.py",
    ROOT / "scripts" / "audit_stage0_7_cleanliness.py",
    ROOT / "scripts" / "audit_stage7_semantic_regions_freeze.py",
    ROOT / "scripts" / "audit_stage8_temporal_window_freeze.py",
    ROOT / "scripts" / "audit_stage8_cleanliness.py",
    ROOT / "scripts" / "audit_temporal_window_readiness.py",
    ROOT / "scripts" / "visualize_readme_stage_real_scene_examples.py",
]

REQUIRED_DOC_PHRASES = {
    ROOT / "README.md": ["Stage 10", "Stage 9 v6", "非前视语义", "冻结失败诊断基线", "Gain_v2", "accept / defer / reject"],
    ROOT / "state.md": ["Stage 10", "Stage 9 v6", "非前视语义", "Stage 9 v2", "Gain_v2"],
    ROOT / "artifact_index.md": ["Stage 10", "Stage 9 v6", "非前视语义", "Stage 9 v2", "写回前"],
}

FORBIDDEN_DOC_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"strong-generalization",
        r"mini-transfer",
        r"keyframe-only",
        r"low(?:er)?-sweep",
        r"maxsweep1",
        r"\bGate\s+C\b",
        r"bridge\s*(?:complete|完成)",
        r"(?:完成|已完成).*bridge",
        r"zero-shot[^。\n]*(?:generalization|泛化)",
    ]
]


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


def gate_status(ok: bool, partial: bool = False) -> str:
    if ok:
        return "ready"
    if partial:
        return "partial"
    return "blocked"


def mark_historical_actions(value: Any) -> Any:
    """Disambiguate source-artifact actions from the current route action."""
    if isinstance(value, dict):
        converted = {key: mark_historical_actions(item) for key, item in value.items()}
        if "state_marker" in converted:
            converted["historical_status_marker"] = converted.pop("state_marker")
        return converted
    if isinstance(value, list):
        return [mark_historical_actions(item) for item in value]
    return value


def check_docs() -> dict[str, Any]:
    missing_docs: list[str] = []
    missing_phrases: dict[str, list[str]] = {}
    forbidden_hits: dict[str, list[str]] = {}
    for path in ACTIVE_DOCS:
        if not path.exists() or path.stat().st_size == 0:
            missing_docs.append(rel(path))
            continue
        text = path.read_text(encoding="utf-8")
        required = REQUIRED_DOC_PHRASES.get(path, [])
        misses = [phrase for phrase in required if phrase not in text]
        if misses:
            missing_phrases[rel(path)] = misses
        hits = [pattern.pattern for pattern in FORBIDDEN_DOC_PATTERNS if pattern.search(text)]
        if hits:
            forbidden_hits[rel(path)] = hits
    return {
        "ready": not missing_docs and not missing_phrases and not forbidden_hits,
        "active_docs": [rel(path) for path in ACTIVE_DOCS],
        "missing_docs": missing_docs,
        "missing_phrases": missing_phrases,
        "forbidden_hits": forbidden_hits,
    }


def check_code() -> dict[str, Any]:
    missing = [rel(path) for path in REQUIRED_CODE if not path.exists()]
    return {
        "ready": not missing,
        "required_code_entries": [rel(path) for path in REQUIRED_CODE],
        "missing_code_entries": missing,
    }


def build_state() -> dict[str, Any]:
    docs = check_docs()
    code = check_code()
    temporal = read_json(TEMPORAL_WINDOW_READINESS)
    smoke_report = read_json(SMOKE_REPORT)
    ordinary_report = read_json(ORDINARY_REPORT)
    stage9_v2_audit = read_json(STAGE9_V2_AUDIT)
    beneficial_rescue_audit = read_json(BENEFICIAL_RESCUE_AUDIT)
    score_compression_audit = read_json(SCORE_COMPRESSION_OBSERVABLE_AUDIT)
    freeze_audit = read_json(STAGE9_POSITIVE_INTERFACE_FREEZE_AUDIT)
    longer_window_audit = read_json(LONGER_WINDOW_TEMPORAL_AUDIT)
    rwise_alignment_audit = read_json(STAGE9_RWISE_ALIGNMENT_AUDIT)
    v3_geometric_feasibility_audit = read_json(STAGE9_V3_GEOMETRIC_FEASIBILITY_AUDIT)
    v3_raw_geometric_report = read_json(STAGE9_V3_RAW_GEOMETRIC_REPORT)
    v3_raw_geometric_audit = read_json(STAGE9_V3_RAW_GEOMETRIC_AUDIT)
    v3_raw_positive_cluster_inspection = read_json(STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION)
    v4_3d_occupancy_report = read_json(STAGE9_V4_3D_OCCUPANCY_REPORT)
    v4_3d_occupancy_audit = read_json(STAGE9_V4_3D_OCCUPANCY_AUDIT)
    v4_3d_positive_cluster_inspection = read_json(STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION)
    v5_full_sensor_report = read_json(STAGE9_V5_FULL_SENSOR_REPORT)
    v5_full_sensor_audit = read_json(STAGE9_V5_FULL_SENSOR_AUDIT)
    v5_full_sensor_positive_cluster_inspection = read_json(STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION)
    v5_full_sensor_harmful_leakage_inspection = read_json(STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION)
    v5_1_local_alignment_report = read_json(STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT)
    v5_1_local_alignment_audit = read_json(STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT)
    v5_2_dense_correspondence_report = read_json(STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT)
    v5_2_dense_correspondence_audit = read_json(STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT)
    v5_2_harmful_leakage_replay = read_json(STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY)
    v5_2_safe_dense_gate_audit = read_json(STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT)
    v5_2_dense_compression_loss_inspection = read_json(STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION)
    v5_3_dense_token_set_report = read_json(STAGE9_V5_3_DENSE_TOKEN_SET_REPORT)
    v5_3_topk_risk_veto_audit = read_json(STAGE9_V5_3_TOPK_RISK_VETO_AUDIT)
    v5_3_positive_cluster_audit = read_json(STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT)
    v5_3_failure_modes_inspection = read_json(STAGE9_V5_3_FAILURE_MODES_INSPECTION)
    v5_4_safe_positive_audit = read_json(STAGE9_V5_4_SAFE_POSITIVE_AUDIT)
    v5_4_rwise_alignment_inspection = read_json(STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION)
    v5_4_veto_preserving_audit = read_json(STAGE9_V5_4_VETO_PRESERVING_AUDIT)
    v5_5_beneficial_visibility_attribution = read_json(STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION)
    v5_5_front_vs_bev_visibility_gap = read_json(STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP)
    v5_5_multicam_visibility_probe = read_json(STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE)
    v6_multicam_semantic_cache_report = read_json(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT)
    v6_multicam_semantic_cache_quality = read_json(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY_AUDIT)
    v6_visibility_guided_dense_probe = read_json(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT)
    v6_contamination_inspection = read_json(STAGE9_V6_CONTAMINATION_INSPECTION)
    v6_camera_agreement_density_audit = read_json(STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT)
    v6_camerawise_risk_veto_audit = read_json(STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT)
    v6_1_veto_preserving_gate_report = read_json(STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT)
    v6_1_plus_robustness_report = read_json(STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT)
    stage10_small_scope_decision_table = read_json(STAGE10_SMALL_SCOPE_DECISION_TABLE)
    stage10_small_scope_decision_audit = read_json(STAGE10_SMALL_SCOPE_DECISION_AUDIT)
    stage10_small_scope_threshold_retention = read_json(STAGE10_SMALL_SCOPE_THRESHOLD_RETENTION_AUDIT)
    stage10_small_scope_failure_boundary = read_json(STAGE10_SMALL_SCOPE_FAILURE_BOUNDARY_AUDIT)
    stage10_small_scope_report = read_json(STAGE10_SMALL_SCOPE_REPORT)
    stage10_small_scope_accept_profile = read_json(STAGE10_SMALL_SCOPE_ACCEPT_PROFILE)
    stage10_small_scope_defer_decomposition = read_json(STAGE10_SMALL_SCOPE_DEFER_DECOMPOSITION)
    stage10_small_scope_reject_autopsy = read_json(STAGE10_SMALL_SCOPE_REJECT_AUTOPSY)
    stage10_small_scope_threshold_detail = read_json(STAGE10_SMALL_SCOPE_THRESHOLD_DETAIL)
    stage10_small_scope_rwise_norisk = read_json(STAGE10_SMALL_SCOPE_RWISE_NORISK)
    stage10_small_scope_summary_table = read_json(STAGE10_SMALL_SCOPE_SUMMARY_TABLE)
    stage10_small_scope_analysis_report = read_json(STAGE10_SMALL_SCOPE_ANALYSIS_REPORT)
    stage10_1_multicam_semantic_cache_report = read_json(STAGE10_1_MULTICAM_SEMANTIC_CACHE_REPORT)
    stage10_1_multicam_semantic_cache_quality = read_json(STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY_AUDIT)
    stage10_1_visibility_guided_probe = read_json(STAGE10_1_VISIBILITY_GUIDED_PROBE_AUDIT)
    stage10_1_decision_table = read_json(STAGE10_1_DECISION_TABLE)
    stage10_1_decision_audit = read_json(STAGE10_1_DECISION_AUDIT)
    stage10_1_coverage_decomposition = read_json(STAGE10_1_COVERAGE_DECOMPOSITION)
    stage10_1_threshold_sensitivity = read_json(STAGE10_1_THRESHOLD_SENSITIVITY)
    stage10_1_ablation_controls = read_json(STAGE10_1_ABLATION_CONTROLS)
    stage10_1_bootstrap_uncertainty = read_json(STAGE10_1_BOOTSTRAP_UNCERTAINTY)
    stage10_1_multicam_expansion_report = read_json(STAGE10_1_MULTICAM_EXPANSION_REPORT)
    stage10_2_harmful_autopsy = read_json(STAGE10_2_HARMFUL_ACCEPT_AUTOPSY)
    stage10_2_no_risk_decomposition = read_json(STAGE10_2_NO_RISK_ACCEPT_DECOMPOSITION)
    stage10_2_shift_audit = read_json(STAGE10_2_SMALL_VS_ORDINARY_SHIFT_AUDIT)
    stage10_2_component_failure = read_json(STAGE10_2_GATE_F_COMPONENT_FAILURE_AUDIT)
    stage10_2_next_design = read_json(STAGE10_2_DESIGN_STATUS)
    stage10_3_risk_tail_veto = read_json(STAGE10_3_RISK_TAIL_VETO_REWRITE_AUDIT)
    stage10_3_secondary_defer = read_json(STAGE10_3_SECONDARY_RISK_DEFER_AUDIT)
    stage10_3_r_aware_split = read_json(STAGE10_3_R_AWARE_ACCEPT_SPLIT_AUDIT)
    stage10_3_rewrite_report = read_json(STAGE10_3_ORDINARY_DECISION_REWRITE_REPORT)
    stage10_4_secondary_signal = read_json(STAGE10_4_SECONDARY_RISK_SIGNAL_AUDIT)
    stage10_4_narrow_veto = read_json(STAGE10_4_NARROW_CAPTURED_RISK_VETO_AUDIT)
    stage10_4_rule_scan = read_json(STAGE10_4_PREWRITEBACK_RULE_SCAN)
    stage10_4_decision_table = read_json(STAGE10_4_ORDINARY_PREWRITEBACK_DECISION_TABLE)
    stage10_4_rule_report = read_json(STAGE10_4_PREWRITEBACK_RULE_REPORT)
    stage10_5_residual_harmful = read_json(STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY)
    stage10_5_residual_no_risk = read_json(STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION)
    stage10_5_v6_loss = read_json(STAGE10_5_V6_PRESERVATION_LOSS_AUDIT)
    stage10_5_status_note = read_json(STAGE10_5_RULE_REFINEMENT_status_note)
    stage10_6_action_table = read_json(STAGE10_6_QUALITY_SPLIT_ACTION_TABLE)
    stage10_6_veto_audit = read_json(STAGE10_6_TARGETED_VETO_PROBE_AUDIT)
    stage10_6_report = read_json(STAGE10_6_QUALITY_SPLIT_REPORT)
    stage10_7_quality_trigger = read_json(STAGE10_7_QUALITY_BUCKET_TRIGGER_AUDIT)
    stage10_8_policy_freeze = read_json(STAGE10_8_FINAL_POLICY_TABLE_FREEZE)
    stage10_9_preflight = read_json(STAGE10_9_CONTROLLED_WIDER_VALIDATION_PREFLIGHT)
    stage10_9_manifest = read_json(STAGE10_9_CONTROLLED_WIDER_VALIDATION_MANIFEST)
    stage10_9_stratified_smoke = read_json(STAGE10_9_CONTROLLED_WIDER_VALIDATION_STRATIFIED_SMOKE)
    stage10_9_validation = read_json(STAGE10_9_CONTROLLED_WIDER_VALIDATION_REPORT)
    stage10_9_low_disk_run = read_json(STAGE10_9_LOW_DISK_VALIDATION_RUN_REPORT)
    stage10_10_paper_table_defer_cost = read_json(STAGE10_10_PAPER_TABLE_AND_DEFER_COST)
    stage10_11_full_run_readiness = read_json(STAGE10_11_FULL_RUN_READINESS)
    stage10_12_low_disk_run = read_json(STAGE10_12_LOW_DISK_RUN_REPORT)
    stage10_12_frozen_transfer = read_json(STAGE10_12_FROZEN_TRANSFER_REPORT)
    stage10_12_final_audit = read_json(STAGE10_12_FINAL_AUDIT_SUMMARY)
    stage10_13_full_defer_taxonomy = read_json(STAGE10_13_FULL_DEFER_TAXONOMY)
    stage10_14_recovery_evidence = read_json(STAGE10_14_RECOVERY_POOL_AUTOPSY)
    stage10_15a_evidence_design = read_json(STAGE10_15A_EVIDENCE_DESIGN_REPORT)
    stage10_16_split_robustness = read_json(STAGE10_16_FULL_SPLIT_ROBUSTNESS_REPORT)
    stage10_17_ablation_baseline = read_json(STAGE10_17_PAPER_ABLATION_BASELINE_REPORT)
    stage10_18_paper_consolidation = read_json(STAGE10_18_PAPER_TABLE_CONSOLIDATION_REPORT)
    stage11_0_learning_readiness = read_json(STAGE11_0_LEARNING_READINESS_REPORT)
    stage11_1_policy_distillation = read_json(STAGE11_1_POLICY_DISTILLATION_REPORT)
    stage12_1_risk_coverage = read_json(STAGE12_1_RISK_COVERAGE_REPORT)
    stage12_2_method_formalization = read_json(STAGE12_2_METHOD_FORMALIZATION_REPORT)
    stage12_3_i2pnet_transfer = read_json(STAGE12_3_I2PNET_TRANSFER_REPORT)
    stage12_4_second_downstream = read_json(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_REPORT)
    stage12_5_statistical_reliability = read_json(STAGE12_5_STATISTICAL_RELIABILITY_REPORT)
    stage12_6_cvpr_package = read_json(STAGE12_6_CVPR_PACKAGE_REPORT)
    stage13_i2pnet_transfer = read_json(STAGE13_I2PNET_FROZEN_TRANSFER_REPORT)
    stage13_i2pnet_semantics = read_json(STAGE13_I2PNET_CANDIDATE_SEMANTICS_REPORT)
    stage13_second_downstream = read_json(STAGE13_SECOND_DOWNSTREAM_REPORT)
    stage13_generalization = read_json(STAGE13_GENERALIZATION_ADDENDUM_REPORT)
    stage13_5_rule_freeze = read_json(STAGE13_5_RULE_BASELINE_FREEZE_REPORT)
    stage14_ssl_manifest = read_json(STAGE14_SSL_MANIFEST_REPORT)
    stage14_ssl_leakage = read_json(STAGE14_SSL_LEAKAGE_AUDIT)
    stage14_ssl_training = read_json(STAGE14_SSL_TRAINING_REPORT)
    stage14_ssl_audit = read_json(STAGE14_SSL_REPRESENTATION_AUDIT)
    stage15_ssl_extension = read_json(STAGE15_SSL_EXTENSION_REPORT)
    stage16_manifest = read_json(STAGE16_OBSERVABLE_MANIFEST_REPORT)
    stage16_complement = read_json(STAGE16_COMPLEMENT_INDEX_FREEZE)
    stage16_utility = read_json(STAGE16_UTILITY_NORMALIZATION_AUDIT)
    stage16_invariance = read_json(STAGE16_INVARIANCE_SENSITIVITY_REPORT)
    stage16_mask = read_json(STAGE16_MASK_ALIGNMENT_AUDIT)
    stage16_training = read_json(STAGE16_TRAINING_REPORT)
    stage16_final = read_json(STAGE16_FINAL_AUDIT_REPORT)
    stage16_2_freedom = read_json(STAGE16_2_FREEDOM_REPORT)
    stage17_acceptance_field = read_json(STAGE17_ACCEPTANCE_FIELD_REPORT)
    stage18a_cvpr_closure = read_json(STAGE18A_CVPR_CLOSURE_REPORT)
    stage18b_reviewer_risk = read_json(STAGE18B_CVPR_REVIEWER_RISK_REPORT)
    stage18c_generalization_closure = read_json(STAGE18C_GENERALIZATION_CLOSURE_REPORT)
    stage18c_downstream2 = read_json(STAGE18C_DOWNSTREAM2_REPORT)
    stage18c_i2pnet_transfer = read_json(STAGE18C_I2PNET_TRANSFER_REPORT)
    stage18d_simulated_update = read_json(STAGE18D_SIMULATED_UPDATE_REPORT)
    stage18d_i2pnet = read_json(STAGE18D_I2PNET_REPORT)
    stage18d_gtperturb = read_json(STAGE18D_GTPERTURB_REPORT)
    quality = read_json(SEMANTIC_QUALITY_AUDIT)
    quality_ordinary = read_json(SEMANTIC_QUALITY_AUDIT_ORDINARY)
    stage6_boundary = read_json(STAGE6_BOUNDARY_AUDIT)
    stage7_semantic_regions = read_json(STAGE7_SEMANTIC_REGIONS_AUDIT)
    stage8_temporal_window = read_json(STAGE8_TEMPORAL_WINDOW_AUDIT)
    stage8_cleanliness = read_json(STAGE8_CLEANLINESS_AUDIT)
    stage10_policy = read_json(STAGE10_POLICY_TUNING)

    temporal_ready = bool(temporal.get("ready")) and bool(temporal.get("temporal_window_supported", True))
    smoke_rows = int(smoke_report.get("rows_written", 0) or 0)
    ordinary_rows = int(ordinary_report.get("rows_written", 0) or 0)
    stage9_audit_ready = bool(stage9_v2_audit.get("ready"))
    stage9_state_marker = str(stage9_v2_audit.get("state_marker") or STAGE9_V2_STATUS_MARKER)
    needs_beneficial_rescue = (
        stage9_state_marker == "repair_stage9_v2_beneficial_rescue_before_stage10"
        or not bool((stage9_v2_audit.get("target_assessment") or {}).get("high_target_met"))
    )
    beneficial_rescue_ready = bool(beneficial_rescue_audit.get("ready"))
    score_compression_ready = bool(score_compression_audit.get("ready"))
    score_compression_repaired = bool((score_compression_audit.get("target_readiness") or {}).get("repair_targets_met"))
    positive_interface_frozen = bool(freeze_audit.get("ready")) and bool(freeze_audit.get("frozen"))
    longer_window_ready = bool(longer_window_audit.get("ready"))
    rwise_alignment_ready = bool(rwise_alignment_audit.get("ready"))
    v3_geometric_feasibility_ready = bool(v3_geometric_feasibility_audit.get("ready"))
    v3_raw_rows = int(v3_raw_geometric_report.get("rows_written", 0) or 0)
    v3_raw_evidence_ready = (
        bool(v3_raw_geometric_report.get("ready"))
        and v3_raw_rows > 0
        and count_jsonl(STAGE9_V3_RAW_GEOMETRIC_EVIDENCE) == v3_raw_rows
    )
    v3_raw_geometric_ready = bool(v3_raw_geometric_audit.get("ready")) and v3_raw_evidence_ready
    v3_raw_positive_cluster_inspected = (
        bool(v3_raw_positive_cluster_inspection.get("ready"))
        and bool(v3_raw_positive_cluster_inspection.get("beneficial_cluster_summary"))
    )
    v4_3d_rows = int(v4_3d_occupancy_report.get("rows_written", 0) or 0)
    v4_3d_evidence_ready = (
        bool(v4_3d_occupancy_report.get("ready"))
        and v4_3d_rows > 0
        and count_jsonl(STAGE9_V4_3D_OCCUPANCY_EVIDENCE) == v4_3d_rows
    )
    v4_3d_occupancy_ready = bool(v4_3d_occupancy_audit.get("ready")) and v4_3d_evidence_ready
    v4_3d_positive_cluster_inspected = (
        bool(v4_3d_positive_cluster_inspection.get("ready"))
        and bool(v4_3d_positive_cluster_inspection.get("beneficial_cluster_summary"))
    )
    v5_full_sensor_rows = int(v5_full_sensor_report.get("rows_written", 0) or 0)
    v5_full_sensor_cache_ready = (
        bool(v5_full_sensor_report.get("ready"))
        and v5_full_sensor_rows > 0
        and count_jsonl(STAGE9_V5_FULL_SENSOR_FEATURE_CACHE) == v5_full_sensor_rows
    )
    v5_full_sensor_audit_ready = bool(v5_full_sensor_audit.get("ready")) and v5_full_sensor_cache_ready
    v5_full_sensor_positive_cluster_inspected = (
        bool(v5_full_sensor_positive_cluster_inspection.get("ready"))
        and bool(v5_full_sensor_positive_cluster_inspection.get("beneficial_cluster_summary"))
    )
    v5_full_sensor_harmful_leakage_inspected = bool(v5_full_sensor_harmful_leakage_inspection.get("ready"))
    v5_1_local_alignment_rows = int(v5_1_local_alignment_report.get("rows_written", 0) or 0)
    v5_1_local_alignment_cache_ready = (
        bool(v5_1_local_alignment_report.get("ready"))
        and v5_1_local_alignment_rows > 0
        and count_jsonl(STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE) == v5_1_local_alignment_rows
    )
    v5_1_local_alignment_audit_ready = (
        bool(v5_1_local_alignment_audit.get("ready"))
        and v5_1_local_alignment_cache_ready
    )
    v5_2_dense_correspondence_rows = int(v5_2_dense_correspondence_report.get("rows_written", 0) or 0)
    v5_2_dense_correspondence_cache_ready = (
        bool(v5_2_dense_correspondence_report.get("ready"))
        and v5_2_dense_correspondence_rows > 0
        and count_jsonl(STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE) == v5_2_dense_correspondence_rows
    )
    v5_2_dense_correspondence_audit_ready = (
        bool(v5_2_dense_correspondence_audit.get("ready"))
        and v5_2_dense_correspondence_cache_ready
    )
    v5_2_harmful_leakage_replay_ready = (
        bool(v5_2_harmful_leakage_replay.get("ready"))
        and v5_2_dense_correspondence_audit_ready
    )
    v5_2_safe_dense_gate_ready = (
        bool(v5_2_safe_dense_gate_audit.get("ready"))
        and v5_2_dense_correspondence_audit_ready
    )
    v5_2_dense_compression_loss_ready = (
        bool(v5_2_dense_compression_loss_inspection.get("ready"))
        and v5_2_safe_dense_gate_ready
    )
    v5_3_dense_token_set_rows = int(v5_3_dense_token_set_report.get("rows_written", 0) or 0)
    v5_3_dense_token_set_ready = (
        bool(v5_3_dense_token_set_report.get("ready"))
        and v5_3_dense_token_set_rows > 0
        and count_jsonl(STAGE9_V5_3_DENSE_TOKEN_SET_DATASET) == v5_3_dense_token_set_rows
    )
    v5_3_topk_risk_veto_ready = (
        bool(v5_3_topk_risk_veto_audit.get("ready"))
        and v5_3_dense_token_set_ready
    )
    v5_3_positive_cluster_ready = (
        bool(v5_3_positive_cluster_audit.get("ready"))
        and v5_3_topk_risk_veto_ready
    )
    v5_3_failure_modes_ready = (
        bool(v5_3_failure_modes_inspection.get("ready"))
        and v5_3_positive_cluster_ready
    )
    v5_4_safe_positive_ready = bool(v5_4_safe_positive_audit.get("ready")) and v5_3_failure_modes_ready
    v5_4_rwise_alignment_ready = (
        bool(v5_4_rwise_alignment_inspection.get("ready"))
        and v5_4_safe_positive_ready
    )
    v5_4_veto_preserving_ready = (
        bool(v5_4_veto_preserving_audit.get("ready"))
        and v5_4_rwise_alignment_ready
    )
    v5_5_beneficial_visibility_ready = (
        bool(v5_5_beneficial_visibility_attribution.get("ready"))
        and v5_4_veto_preserving_ready
    )
    v5_5_front_vs_bev_ready = (
        bool(v5_5_front_vs_bev_visibility_gap.get("ready"))
        and v5_5_beneficial_visibility_ready
    )
    v5_5_multicam_probe_ready = (
        bool(v5_5_multicam_visibility_probe.get("ready"))
        and v5_5_front_vs_bev_ready
    )
    v6_cache_expected_rows = int(
        (v6_multicam_semantic_cache_report.get("summary") or {}).get("expected_camera_rows", 0)
        or 0
    )
    v6_multicam_semantic_cache_ready = (
        bool(v6_multicam_semantic_cache_report.get("ready"))
        and v6_cache_expected_rows > 0
        and count_jsonl(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_ROWS) == v6_cache_expected_rows
        and v5_5_multicam_probe_ready
    )
    v6_multicam_semantic_cache_quality_ready = (
        bool(v6_multicam_semantic_cache_quality.get("ready"))
        and bool(v6_multicam_semantic_cache_quality.get("cache_loop_ready"))
        and bool(v6_multicam_semantic_cache_quality.get("semantic_region_quality_ready"))
        and v6_multicam_semantic_cache_ready
    )
    v6_dense_rows = int(v6_visibility_guided_dense_probe.get("rows_written", 0) or 0)
    v6_visibility_guided_dense_probe_ready = (
        bool(v6_visibility_guided_dense_probe.get("ready"))
        and v6_dense_rows > 0
        and count_jsonl(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_ROWS) == v6_dense_rows
        and v6_multicam_semantic_cache_quality_ready
    )
    v6_contamination_inspection_ready = (
        bool(v6_contamination_inspection.get("ready"))
        and v6_visibility_guided_dense_probe_ready
    )
    v6_camera_agreement_density_ready = (
        bool(v6_camera_agreement_density_audit.get("ready"))
        and v6_contamination_inspection_ready
    )
    v6_camerawise_risk_veto_ready = (
        bool(v6_camerawise_risk_veto_audit.get("ready"))
        and v6_camera_agreement_density_ready
    )
    v6_1_veto_preserving_gate_ready = (
        bool(v6_1_veto_preserving_gate_report.get("ready"))
        and v6_camerawise_risk_veto_ready
    )
    v6_1_plus_robustness_ready = (
        bool(v6_1_plus_robustness_report.get("ready"))
        and v6_1_veto_preserving_gate_ready
    )
    stage10_small_scope_ready = (
        bool(stage10_small_scope_report.get("ready"))
        and bool(stage10_small_scope_decision_table.get("ready"))
        and bool(stage10_small_scope_decision_audit.get("ready"))
        and bool(stage10_small_scope_threshold_retention.get("ready"))
        and bool(stage10_small_scope_failure_boundary.get("ready"))
        and int(stage10_small_scope_decision_table.get("candidate_rows", 0) or 0) == 179
        and v6_1_plus_robustness_ready
    )
    stage10_small_scope_analysis_ready = (
        bool(stage10_small_scope_analysis_report.get("ready"))
        and bool(stage10_small_scope_accept_profile.get("ready"))
        and bool(stage10_small_scope_defer_decomposition.get("ready"))
        and bool(stage10_small_scope_reject_autopsy.get("ready"))
        and bool(stage10_small_scope_threshold_detail.get("ready"))
        and bool(stage10_small_scope_rwise_norisk.get("ready"))
        and bool(stage10_small_scope_summary_table.get("ready"))
        and (
            stage10_small_scope_analysis_report.get("scope")
            == "v6_coverage_179_candidates_only"
        )
        and stage10_small_scope_ready
    )
    stage10_1_cache_expected_rows = int(
        (stage10_1_multicam_semantic_cache_report.get("summary") or {}).get("expected_camera_rows", 0)
        or 0
    )
    stage10_1_multicam_semantic_cache_ready = (
        bool(stage10_1_multicam_semantic_cache_report.get("ready"))
        and stage10_1_cache_expected_rows > 0
        and count_jsonl(STAGE10_1_MULTICAM_SEMANTIC_CACHE_ROWS) == stage10_1_cache_expected_rows
        and stage10_small_scope_analysis_ready
    )
    stage10_1_multicam_semantic_cache_quality_ready = (
        bool(stage10_1_multicam_semantic_cache_quality.get("ready"))
        and bool(stage10_1_multicam_semantic_cache_quality.get("cache_loop_ready"))
        and bool(stage10_1_multicam_semantic_cache_quality.get("semantic_region_quality_ready"))
        and stage10_1_multicam_semantic_cache_ready
    )
    stage10_1_visibility_rows = int(stage10_1_visibility_guided_probe.get("rows_written", 0) or 0)
    stage10_1_visibility_guided_probe_ready = (
        bool(stage10_1_visibility_guided_probe.get("ready"))
        and stage10_1_visibility_rows > 0
        and count_jsonl(STAGE10_1_VISIBILITY_GUIDED_PROBE_ROWS) == stage10_1_visibility_rows
        and stage10_1_multicam_semantic_cache_quality_ready
    )
    stage10_1_multicam_expansion_ready = (
        bool(stage10_1_multicam_expansion_report.get("ready"))
        and bool(stage10_1_decision_table.get("ready"))
        and bool(stage10_1_decision_audit.get("ready"))
        and bool(stage10_1_coverage_decomposition.get("ready"))
        and bool(stage10_1_threshold_sensitivity.get("ready"))
        and bool(stage10_1_ablation_controls.get("ready"))
        and bool(stage10_1_bootstrap_uncertainty.get("ready"))
        and int(stage10_1_multicam_expansion_report.get("candidate_rows", 0) or 0) == 1950
        and int(stage10_1_decision_audit.get("candidate_rows", 0) or 0) == 1950
        and stage10_1_visibility_guided_probe_ready
    )
    stage10_2_failure_type_diagnosis_ready = (
        bool(stage10_2_harmful_autopsy.get("ready"))
        and bool(stage10_2_no_risk_decomposition.get("ready"))
        and bool(stage10_2_shift_audit.get("ready"))
        and bool(stage10_2_component_failure.get("ready"))
        and bool(stage10_2_next_design.get("ready"))
        and int(stage10_2_harmful_autopsy.get("harmful_accept_count", 0) or 0) == 9
        and int(stage10_2_no_risk_decomposition.get("no_risk_accept_count", 0) or 0) == 170
        and stage10_1_multicam_expansion_ready
    )
    stage10_3_risk_topline = (stage10_3_rewrite_report.get("stage10_3_rewrite_topline") or {})
    stage10_3_split_topline = stage10_3_risk_topline.get("r_aware_split") or {}
    stage10_3_secondary_topline = stage10_3_risk_topline.get("secondary_risk_defer") or {}
    stage10_3_strict_r0_safe = stage10_3_split_topline.get("strict_R0_safe_accept") or {}
    stage10_3_claim_boundary = stage10_3_rewrite_report.get("claim_boundary") or {}
    stage10_3_rule_rewrite_ready = (
        bool(stage10_3_risk_tail_veto.get("ready"))
        and bool(stage10_3_secondary_defer.get("ready"))
        and bool(stage10_3_r_aware_split.get("ready"))
        and bool(stage10_3_rewrite_report.get("ready"))
        and bool(stage10_3_claim_boundary.get("mechanism_supported"))
        and int(stage10_3_strict_r0_safe.get("beneficial", 0) or 0) == 9
        and int(stage10_3_strict_r0_safe.get("harmful", 0) or 0) == 0
        and int(stage10_3_strict_r0_safe.get("no_risk_change", 0) or 0) == 0
        and int(stage10_3_secondary_topline.get("secondary_risk_no_risk_deferred", 0) or 0) == 96
        and int(stage10_3_secondary_topline.get("confidence_quality_candidates", 0) or 0) == 74
        and stage10_2_failure_type_diagnosis_ready
    )
    stage10_4_topline = stage10_4_rule_report.get("stage10_4_topline") or {}
    stage10_4_accept = stage10_4_topline.get("ordinary_accept_after_stage10_4") or {}
    stage10_4_accept_counts = stage10_4_accept.get("label_counts") or {}
    stage10_4_small_impact = stage10_4_topline.get("small_v6_accept_impact") or {}
    stage10_4_claim_boundary = stage10_4_rule_report.get("claim_boundary") or {}
    stage10_4_ready = (
        bool(stage10_4_secondary_signal.get("ready"))
        and bool(stage10_4_narrow_veto.get("ready"))
        and bool(stage10_4_rule_scan.get("ready"))
        and bool(stage10_4_decision_table.get("ready"))
        and bool(stage10_4_rule_report.get("ready"))
        and int(stage10_4_accept_counts.get("beneficial", 0) or 0) == 14
        and int(stage10_4_accept_counts.get("harmful", 0) or 0) == 1
        and int(stage10_4_accept_counts.get("no_risk_change", 0) or 0) == 96
        and int(stage10_4_topline.get("captured_risk_harmful_blocked", 0) or 0) == 6
        and int(stage10_4_topline.get("secondary_risk_no_risk_blocked", 0) or 0) == 29
        and int(stage10_4_small_impact.get("retained_rows", 0) or 0) == 15
        and not bool(stage10_4_claim_boundary.get("stage10_4_candidate_passes_user_bar"))
        and stage10_3_rule_rewrite_ready
    )
    stage10_5_no_risk_counts = stage10_5_residual_no_risk.get(
        "nonexclusive_counts_requested_by_review"
    ) or {}
    stage10_5_claim_boundary = stage10_5_status_note.get("claim_boundary") or {}
    stage10_5_ready = (
        bool(stage10_5_residual_harmful.get("ready"))
        and bool(stage10_5_residual_no_risk.get("ready"))
        and bool(stage10_5_v6_loss.get("ready"))
        and bool(stage10_5_status_note.get("ready"))
        and int(stage10_5_residual_harmful.get("residual_harmful_count", 0) or 0) == 1
        and int(stage10_5_residual_no_risk.get("residual_no_risk_count", 0) or 0) == 96
        and int(stage10_5_no_risk_counts.get("secondary_risk_no_risk", 0) or 0) == 53
        and int(stage10_5_no_risk_counts.get("R1_R5_beneficial_no_risk", 0) or 0) == 43
        and int((stage10_5_v6_loss.get("retained_after_stage10_4") or {}).get("rows", 0) or 0) == 15
        and not bool(stage10_5_claim_boundary.get("ordinary_safe_gate_complete"))
        and stage10_4_ready
    )
    stage10_6_buckets = stage10_6_report.get("stage10_6_topline") or {}
    stage10_6_r0_safe = stage10_6_buckets.get("R0_safe_accept") or {}
    stage10_6_quality = stage10_6_buckets.get("quality_candidate") or {}
    stage10_6_secondary = stage10_6_buckets.get("secondary_risk_defer") or {}
    stage10_6_risk_conflict = stage10_6_buckets.get("risk_conflict_defer") or {}
    stage10_6_veto = stage10_6_buckets.get("targeted_veto") or {}
    stage10_6_pass_fail = stage10_6_report.get("pass_fail_against_stage10_6_bar") or {}
    stage10_6_claim_boundary = stage10_6_report.get("claim_boundary") or {}
    stage10_6_ready = (
        bool(stage10_6_action_table.get("ready"))
        and bool(stage10_6_veto_audit.get("ready"))
        and bool(stage10_6_report.get("ready"))
        and int(stage10_6_r0_safe.get("rows", 0) or 0) == 14
        and int((stage10_6_r0_safe.get("label_counts") or {}).get("beneficial", 0) or 0) == 14
        and int((stage10_6_r0_safe.get("label_counts") or {}).get("harmful", 0) or 0) == 0
        and int((stage10_6_r0_safe.get("label_counts") or {}).get("no_risk_change", 0) or 0) == 0
        and int(stage10_6_quality.get("rows", 0) or 0) == 43
        and int(stage10_6_secondary.get("rows", 0) or 0) == 53
        and int(stage10_6_risk_conflict.get("rows", 0) or 0) == 1
        and int(
            ((stage10_6_veto.get("triggered_current_stage10_4_accept") or {}).get("label_counts") or {}).get(
                "harmful", 0
            )
            or 0
        )
        == 1
        and int(stage10_6_veto.get("small_v6_retained_if_added_after_stage10_4", 0) or 0) == 15
        and all(bool(value) for value in stage10_6_pass_fail.values())
        and not bool(stage10_6_claim_boundary.get("ordinary_safe_gate_complete"))
        and stage10_5_ready
    )
    stage10_7_topline = stage10_7_quality_trigger.get("stage10_7_topline") or {}
    stage10_7_quality_vs_secondary = stage10_7_topline.get("quality_vs_secondary_risk") or {}
    stage10_7_quality_trigger_candidate = stage10_7_topline.get("conservative_quality_trigger") or {}
    stage10_7_pass_fail = stage10_7_quality_trigger.get("pass_fail_against_stage10_7_bar") or {}
    stage10_7_claim_boundary = stage10_7_quality_trigger.get("claim_boundary") or {}
    stage10_7_ready = (
        bool(stage10_7_quality_trigger.get("ready"))
        and str(stage10_7_quality_trigger.get("stage")) == "stage10_7_quality_bucket_prewriteback_trigger_audit"
        and str(stage10_7_quality_vs_secondary.get("separability")) == "weak"
        and int(stage10_7_quality_trigger_candidate.get("quality_candidate_rows", 0) or 0) == 9
        and int(stage10_7_quality_trigger_candidate.get("secondary_risk_rows_absorbed", 0) or 0) == 0
        and int(stage10_7_quality_trigger_candidate.get("R0_safe_rows_absorbed", 0) or 0) == 0
        and int(stage10_7_quality_trigger_candidate.get("risk_conflict_rows_absorbed", 0) or 0) == 0
        and not bool(stage10_7_pass_fail.get("exact_43_quality_bucket_label_oracle_free"))
        and bool(stage10_7_pass_fail.get("conservative_quality_subset_prewriteback_trigger_found"))
        and bool(stage10_7_pass_fail.get("targeted_veto_still_narrow_on_stage10_6_inputs"))
        and not bool(stage10_7_claim_boundary.get("stage10_8_final_policy_table_freeze_ready"))
        and stage10_6_ready
    )
    stage10_8_policy_table = stage10_8_policy_freeze.get("final_policy_table") or {}
    stage10_8_r0_safe = (stage10_8_policy_table.get("R0_safe_accept") or {}).get("current_result") or {}
    stage10_8_high_conf_quality = (
        (stage10_8_policy_table.get("high_conf_quality_candidate") or {}).get("current_result") or {}
    )
    stage10_8_quality_audit = (
        (stage10_8_policy_table.get("quality_audit_bucket") or {}).get("current_result") or {}
    )
    stage10_8_secondary = (
        (stage10_8_policy_table.get("secondary_risk_defer") or {}).get("current_result") or {}
    )
    stage10_8_risk_conflict = (
        (stage10_8_policy_table.get("risk_conflict_defer") or {}).get("current_result") or {}
    )
    stage10_8_freeze_checks = stage10_8_policy_freeze.get("freeze_checks") or {}
    stage10_8_claim_boundary = stage10_8_policy_freeze.get("claim_boundary") or {}
    stage10_8_ready = (
        bool(stage10_8_policy_freeze.get("ready"))
        and str(stage10_8_policy_freeze.get("stage")) == "stage10_8_final_policy_table_freeze"
        and int(stage10_8_r0_safe.get("rows", 0) or 0) == 14
        and int((stage10_8_r0_safe.get("label_counts") or {}).get("beneficial", 0) or 0) == 14
        and int((stage10_8_r0_safe.get("label_counts") or {}).get("harmful", 0) or 0) == 0
        and int((stage10_8_r0_safe.get("label_counts") or {}).get("no_risk_change", 0) or 0) == 0
        and int(stage10_8_high_conf_quality.get("rows", 0) or 0) == 9
        and int((stage10_8_high_conf_quality.get("label_counts") or {}).get("no_risk_change", 0) or 0) == 9
        and int(stage10_8_quality_audit.get("rows", 0) or 0) == 34
        and int(stage10_8_secondary.get("rows", 0) or 0) == 53
        and int(stage10_8_risk_conflict.get("rows", 0) or 0) == 1
        and all(bool(value) for value in stage10_8_freeze_checks.values())
        and bool(stage10_8_claim_boundary.get("stage10_8_final_policy_table_freeze_ready"))
        and bool(stage10_8_claim_boundary.get("ordinary_1950_policy_table_frozen"))
        and not bool(stage10_8_claim_boundary.get("full_68298_validation_complete"))
        and not bool(stage10_8_claim_boundary.get("deployable_full_policy_ready"))
        and stage10_7_ready
    )
    stage10_9_checks = stage10_9_preflight.get("overall_hard_checks") or {}
    stage10_9_boundary = stage10_9_preflight.get("claim_boundary") or {}
    stage10_9_preflight_ready = (
        bool(stage10_9_preflight.get("ready"))
        and str(stage10_9_preflight.get("stage")) == "stage10_9_controlled_wider_validation"
        and str(stage10_9_preflight.get("source_scope")) == "ordinary_1950_preflight"
        and int(stage10_9_preflight.get("unique_validation_rows", 0) or 0) > 0
        and bool(stage10_9_checks.get("R0_safe_accept_harmful_zero"))
        and bool(stage10_9_checks.get("R0_safe_accept_no_risk_zero"))
        and bool(stage10_9_checks.get("high_conf_quality_secondary_risk_absorbed_zero"))
        and bool(stage10_9_checks.get("risk_conflict_harmful_deferred"))
        and bool(stage10_9_checks.get("rules_not_changed"))
        and bool(stage10_9_boundary.get("frozen_rule_transfer_preflight_ready"))
        and not bool(stage10_9_boundary.get("controlled_wider_validation_complete"))
        and bool(stage10_9_boundary.get("ordinary_1950_preflight_only"))
        and stage10_8_ready
    )
    stage10_9_validation_checks = stage10_9_validation.get("overall_hard_checks") or {}
    stage10_9_validation_boundary = stage10_9_validation.get("claim_boundary") or {}
    stage10_9_controlled_wider_complete = (
        bool(stage10_9_validation.get("ready"))
        and str(stage10_9_validation.get("stage")) == "stage10_9_controlled_wider_validation"
        and str(stage10_9_validation.get("source_scope")) == "controlled_wider_validation"
        and int(stage10_9_validation.get("validation_rows", 0) or 0) >= 2000
        and bool(stage10_9_validation_boundary.get("controlled_wider_validation_complete"))
        and bool(stage10_9_validation_boundary.get("new_evidence_materialized"))
        and not bool(stage10_9_validation_boundary.get("smoke_only"))
        and bool(stage10_9_validation_checks.get("R0_safe_accept_harmful_zero"))
        and bool(stage10_9_validation_checks.get("R0_safe_accept_no_risk_zero"))
        and bool(stage10_9_validation_checks.get("high_conf_quality_secondary_risk_absorbed_zero"))
        and bool(stage10_9_validation_checks.get("risk_conflict_harmful_deferred"))
        and bool(stage10_9_validation_checks.get("rules_not_changed"))
        and bool(stage10_9_validation_checks.get("source_is_controlled_wider_not_ordinary_preflight"))
        and bool(stage10_9_validation_checks.get("no_evidence_leakage_or_label_rule_execution"))
        and bool(stage10_9_low_disk_run.get("ready"))
        and int(stage10_9_low_disk_run.get("semantic_cache_file_delta", 1) or 0) == 0
        and stage10_8_ready
    )
    stage10_10_defer_cost = stage10_10_paper_table_defer_cost.get("defer_cost_decomposition") or {}
    stage10_10_transfer_claim = stage10_10_paper_table_defer_cost.get("transfer_claim") or {}
    stage10_10_claim_boundary = stage10_10_paper_table_defer_cost.get("claim_boundary") or {}
    stage10_10_ready = (
        bool(stage10_10_paper_table_defer_cost.get("ready"))
        and str(stage10_10_paper_table_defer_cost.get("stage")) == "stage10_10_paper_table_and_defer_cost"
        and bool(stage10_10_claim_boundary.get("controlled_wider_transfer_claim_ready"))
        and bool(stage10_10_claim_boundary.get("stage10_10_is_interpretation_only"))
        and not bool(stage10_10_claim_boundary.get("full_68298_validation_complete"))
        and not bool(stage10_10_claim_boundary.get("deployable_full_policy_ready"))
        and not bool(stage10_10_claim_boundary.get("learning_started"))
        and not bool(stage10_10_claim_boundary.get("safe_recall_expansion_rule_ready"))
        and str(stage10_10_transfer_claim.get("support")) == "supported"
        and int(((stage10_10_defer_cost.get("generic_defer_bucket") or {}).get("rows") or 0)) == 1858
        and int(
            ((stage10_10_defer_cost.get("generic_defer_beneficial_cost") or {}).get("rows") or 0)
        ) == 307
        and stage10_9_controlled_wider_complete
    )
    stage10_11_checks = stage10_11_full_run_readiness.get("readiness_checks") or {}
    stage10_11_boundary = stage10_11_full_run_readiness.get("claim_boundary") or {}
    stage10_11_attempted = str(stage10_11_full_run_readiness.get("stage")) == "stage10_11_full_run_readiness"
    stage10_11_full_run_ready = (
        bool(stage10_11_full_run_readiness.get("ready"))
        and stage10_11_attempted
        and all(bool(value) for value in stage10_11_checks.values())
        and bool(stage10_11_boundary.get("readiness_only"))
        and not bool(stage10_11_boundary.get("full_68298_validation_complete"))
        and not bool(stage10_11_boundary.get("full_policy_results_generated"))
        and not bool(stage10_11_boundary.get("safe_recall_learning_started"))
        and stage10_10_ready
    )
    stage10_12_checks = stage10_12_frozen_transfer.get("overall_hard_checks") or {}
    stage10_12_boundary = stage10_12_frozen_transfer.get("claim_boundary") or {}
    stage10_12_final_checks = stage10_12_final_audit.get("overall_hard_checks") or {}
    stage10_12_final_boundary = stage10_12_final_audit.get("claim_boundary") or {}
    stage10_12_low_disk_stage_reports = stage10_12_low_disk_run.get("stage_reports") or {}
    stage10_12_stage_reports_ready = bool(stage10_12_low_disk_stage_reports) and all(
        bool(report.get("ready"))
        for report in stage10_12_low_disk_stage_reports.values()
        if isinstance(report, dict)
    )
    stage10_12_low_disk_ready = (
        bool(stage10_12_low_disk_run.get("ready"))
        and str(stage10_12_low_disk_run.get("stage")) == "stage10_12_full_68298_frozen_transfer"
        and int(stage10_12_low_disk_run.get("target_rows", 0) or 0) == 68298
        and int(stage10_12_low_disk_run.get("validation_rows", 0) or 0) == 68298
        and int(stage10_12_low_disk_run.get("semantic_cache_file_delta", 1) or 0) == 0
        and bool(stage10_12_stage_reports_ready)
    )
    stage10_12_full_transfer_ready = (
        bool(stage10_12_frozen_transfer.get("ready"))
        and str(stage10_12_frozen_transfer.get("stage")) == "stage10_12_full_68298_frozen_transfer"
        and str(stage10_12_frozen_transfer.get("source_scope")) == "full_68298_frozen_transfer"
        and int(stage10_12_frozen_transfer.get("validation_rows", 0) or 0) == 68298
        and bool(stage10_12_boundary.get("full_68298_validation_complete"))
        and not bool(stage10_12_boundary.get("learning_started"))
        and not bool(stage10_12_boundary.get("smoke_only"))
        and all(bool(value) for value in stage10_12_checks.values())
        and bool(stage10_12_final_audit.get("ready"))
        and int(stage10_12_final_audit.get("validation_rows", 0) or 0) == 68298
        and bool(stage10_12_final_boundary.get("full_68298_validation_complete"))
        and all(bool(value) for value in stage10_12_final_checks.values())
        and bool(STAGE10_12_FROZEN_POLICY_TABLE.exists())
        and stage10_12_low_disk_ready
        and stage10_10_ready
    )
    stage10_13_checks = stage10_13_full_defer_taxonomy.get("stage10_13_checks") or {}
    stage10_13_boundary = stage10_13_full_defer_taxonomy.get("claim_boundary") or {}
    stage10_13_recovery_purity = stage10_13_full_defer_taxonomy.get("recovery_target_purity") or {}
    stage10_13_full_defer_taxonomy_ready = (
        bool(stage10_13_full_defer_taxonomy.get("ready"))
        and str(stage10_13_full_defer_taxonomy.get("stage")) == "stage10_13_full_defer_taxonomy"
        and int(stage10_13_full_defer_taxonomy.get("full_rows", 0) or 0) == 68298
        and bool(stage10_13_checks.get("source_is_stage10_12_full_transfer"))
        and bool(stage10_13_checks.get("taxonomy_assigns_every_policy_defer_row"))
        and bool(stage10_13_checks.get("defer_coverage_ge_95_percent"))
        and bool(stage10_13_checks.get("missing_evidence_rows_preserved_as_defer"))
        and not bool(stage10_13_checks.get("accept_rows_changed"))
        and not bool(stage10_13_boundary.get("policy_changed"))
        and not bool(stage10_13_boundary.get("rule_search_or_threshold_relaxation_started"))
        and bool(STAGE10_13_FULL_DEFER_TAXONOMY_TABLE.exists())
        and bool(STAGE10_13_LOW_RISK_RECOVERY_CANDIDATES.exists())
        and bool(STAGE10_13_FULL_DEFER_TAXONOMY_AUDIT_MD.exists())
        and stage10_12_full_transfer_ready
    )
    stage10_14_checks = stage10_14_recovery_evidence.get("stage10_14_checks") or {}
    stage10_14_boundary = stage10_14_recovery_evidence.get("claim_boundary") or {}
    stage10_14_rule_summary = stage10_14_recovery_evidence.get("candidate_rule_scan_summary") or {}
    stage10_14_harmful_summary = stage10_14_recovery_evidence.get("harmful_autopsy_summary") or {}
    stage10_14_no_risk_summary = stage10_14_recovery_evidence.get("no_risk_decomposition_summary") or {}
    stage10_14_recovery_evidence_ready = (
        bool(stage10_14_recovery_evidence.get("ready"))
        and str(stage10_14_recovery_evidence.get("stage")) == "stage10_14_recovery_evidence_redesign"
        and bool(stage10_14_checks.get("recovery_pool_counts_match_stage10_13"))
        and bool(stage10_14_checks.get("harmful_autopsy_25plus_explainable"))
        and bool(stage10_14_checks.get("no_risk_rwise_decomposition_ready"))
        and bool(stage10_14_checks.get("candidate_rule_inputs_identified"))
        and not bool(stage10_14_checks.get("accept_policy_changed"))
        and not bool(stage10_14_checks.get("labels_used_for_policy_execution"))
        and not bool(stage10_14_boundary.get("policy_changed"))
        and not bool(stage10_14_boundary.get("accept_rows_changed"))
        and not bool(stage10_14_boundary.get("rule_relaxation_started"))
        and not bool(stage10_14_boundary.get("recovery_scorer_training_started"))
        and bool(STAGE10_14_RECOVERY_POOL_FEATURE_CONTRAST.exists())
        and bool(STAGE10_14_HARMFUL_RECOVERY_POOL_AUTOPSY.exists())
        and bool(STAGE10_14_NO_RISK_RWISE_DECOMPOSITION.exists())
        and bool(STAGE10_14_CANDIDATE_RECOVERY_EVIDENCE_RULES.exists())
        and bool(STAGE10_14_RECOVERY_EVIDENCE_AUDIT_MD.exists())
        and stage10_13_full_defer_taxonomy_ready
    )
    stage10_15a_checks = stage10_15a_evidence_design.get("stage10_15a_checks") or {}
    stage10_15a_boundary = stage10_15a_evidence_design.get("claim_boundary") or {}
    stage10_15a_candidate_summary = (
        stage10_15a_evidence_design.get("candidate_subspace_scan_summary") or {}
    )
    stage10_15a_evidence_design_ready = (
        bool(stage10_15a_evidence_design.get("ready"))
        and str(stage10_15a_evidence_design.get("stage"))
        == "stage10_15a_secondary_risk_and_front_tail_evidence_design"
        and bool(stage10_15a_checks.get("recovery_pool_counts_match_stage10_14"))
        and bool(stage10_15a_checks.get("secondary_risk_proxy_audit_ready"))
        and bool(stage10_15a_checks.get("front_tail_override_audit_ready"))
        and bool(stage10_15a_checks.get("beneficial_preservation_audit_ready"))
        and bool(stage10_15a_checks.get("candidate_subspace_scan_ready"))
        and bool(stage10_15a_checks.get("secondary_risk_no_risk_explained_200plus"))
        and bool(stage10_15a_checks.get("harmful_front_tail_explained_30plus"))
        and bool(stage10_15a_checks.get("beneficial_preserved_20plus"))
        and not bool(stage10_15a_checks.get("accept_policy_changed"))
        and not bool(stage10_15a_checks.get("labels_used_for_policy_execution"))
        and not bool(stage10_15a_checks.get("recovery_scorer_training_started"))
        and not bool(stage10_15a_boundary.get("policy_changed"))
        and not bool(stage10_15a_boundary.get("accept_rows_changed"))
        and not bool(stage10_15a_boundary.get("rule_relaxation_started"))
        and not bool(stage10_15a_boundary.get("recovery_scorer_training_started"))
        and bool(stage10_15a_boundary.get("stage10_15a_is_evidence_design"))
        and not bool(stage10_15a_boundary.get("stage10_15a_is_accept_expansion"))
        and bool(STAGE10_15A_SECONDARY_RISK_PROXY_AUDIT.exists())
        and bool(STAGE10_15A_FRONT_TAIL_OVERRIDE_AUDIT.exists())
        and bool(STAGE10_15A_BENEFICIAL_PRESERVATION_AUDIT.exists())
        and bool(STAGE10_15A_CANDIDATE_SUBSPACE_SCAN.exists())
        and bool(STAGE10_15A_EVIDENCE_DESIGN_AUDIT_MD.exists())
        and stage10_14_recovery_evidence_ready
    )
    stage10_16_checks = stage10_16_split_robustness.get("stage10_16_checks") or {}
    stage10_16_boundary = stage10_16_split_robustness.get("claim_boundary") or {}
    stage10_16_split_robustness_ready = (
        bool(stage10_16_split_robustness.get("ready"))
        and str(stage10_16_split_robustness.get("stage"))
        == "stage10_16_full_split_robustness_package"
        and bool(stage10_16_checks.get("source_is_stage10_12_full_transfer"))
        and bool(stage10_16_checks.get("full_rows_match_expected"))
        and bool(stage10_16_checks.get("full_all_matches_332_0_0"))
        and bool(stage10_16_checks.get("all_nonempty_accept_splits_zero_contamination"))
        and not bool(stage10_16_checks.get("labels_used_for_policy_execution"))
        and not bool(stage10_16_checks.get("accept_policy_changed"))
        and not bool(stage10_16_checks.get("defer_recovery_started"))
        and not bool(stage10_16_boundary.get("policy_changed"))
        and not bool(stage10_16_boundary.get("accept_rows_changed"))
        and not bool(stage10_16_boundary.get("recovery_accepts_added"))
        and not bool(stage10_16_boundary.get("rule_search_or_threshold_relaxation_started"))
        and not bool(stage10_16_boundary.get("labels_used_for_policy_execution"))
        and bool(stage10_16_boundary.get("main_claim_remains_332_0_0"))
        and bool(stage10_16_boundary.get("stage10_16_is_robustness_table_not_recovery"))
        and bool(STAGE10_16_FULL_SPLIT_ROBUSTNESS_TABLE.exists())
        and bool(STAGE10_16_FULL_SPLIT_ROBUSTNESS_AUDIT_MD.exists())
        and stage10_15a_evidence_design_ready
    )
    stage10_17_checks = stage10_17_ablation_baseline.get("stage10_17_checks") or {}
    stage10_17_boundary = stage10_17_ablation_baseline.get("claim_boundary") or {}
    stage10_17_paper_rows = stage10_17_ablation_baseline.get("paper_ready_rows") or {}
    stage10_17_main = stage10_17_paper_rows.get("frozen_policy_full_transfer") or {}
    stage10_17_accept_all = stage10_17_paper_rows.get("direct_writeback_accept_all") or {}
    stage10_17_naive = stage10_17_paper_rows.get("naive_gate_f_transfer") or {}
    stage10_17_intermediate = stage10_17_paper_rows.get("stage10_4_intermediate") or {}
    stage10_17_ablation_baseline_ready = (
        bool(stage10_17_ablation_baseline.get("ready"))
        and str(stage10_17_ablation_baseline.get("stage"))
        == "stage10_17_paper_ablation_and_baseline_package"
        and bool(stage10_17_checks.get("stage10_16_ready_before_ablation"))
        and bool(stage10_17_checks.get("main_result_unchanged_332_0_0"))
        and bool(stage10_17_checks.get("accept_all_matches_full_label_pool_5229_4334_58735"))
        and bool(stage10_17_checks.get("naive_gate_f_is_contaminated"))
        and bool(stage10_17_checks.get("stage10_4_full_transfer_is_contaminated"))
        and bool(stage10_17_checks.get("full_relaxed_policies_show_contamination"))
        and bool(stage10_17_checks.get("direct_writeback_summary_says_not_safe_without_guard"))
        and bool(stage10_17_checks.get("direct_writeback_scope_full_68298"))
        and bool(stage10_17_checks.get("ordinary_controls_ready"))
        and bool(stage10_17_checks.get("no_labels_used_for_policy_execution"))
        and bool(stage10_17_checks.get("no_policy_change"))
        and bool(stage10_17_checks.get("main_accept_rows_unchanged"))
        and int(stage10_17_main.get("beneficial", 0) or 0) == 332
        and int(stage10_17_main.get("harmful", 0) or 0) == 0
        and int(stage10_17_main.get("no_risk_change", 0) or 0) == 0
        and int(stage10_17_accept_all.get("beneficial", 0) or 0) == 5229
        and int(stage10_17_accept_all.get("harmful", 0) or 0) == 4334
        and int(stage10_17_accept_all.get("no_risk_change", 0) or 0) == 58735
        and int(stage10_17_naive.get("harmful", 0) or 0) > 0
        and int(stage10_17_naive.get("no_risk_change", 0) or 0) > 0
        and int(stage10_17_intermediate.get("harmful", 0) or 0) > 0
        and int(stage10_17_intermediate.get("no_risk_change", 0) or 0) > 0
        and not bool(stage10_17_boundary.get("policy_changed"))
        and not bool(stage10_17_boundary.get("accept_rows_changed"))
        and bool(stage10_17_boundary.get("main_claim_remains_332_0_0"))
        and not bool(stage10_17_boundary.get("labels_used_for_policy_execution"))
        and bool(stage10_17_boundary.get("baselines_are_audit_only"))
        and bool(stage10_17_boundary.get("ordinary_controls_not_promoted_to_full_claim"))
        and not bool(stage10_17_boundary.get("recovery_accepts_added"))
        and not bool(stage10_17_boundary.get("learning_started"))
        and bool(STAGE10_17_FULL_BASELINE_ABLATION_TABLE.exists())
        and bool(STAGE10_17_COMPONENT_CONTROL_TABLE.exists())
        and bool(STAGE10_17_PAPER_ABLATION_BASELINE_AUDIT_MD.exists())
        and stage10_16_split_robustness_ready
    )
    stage10_18_checks = stage10_18_paper_consolidation.get("stage10_18_checks") or {}
    stage10_18_boundary = stage10_18_paper_consolidation.get("claim_boundary") or {}
    stage10_18_main_claim = stage10_18_paper_consolidation.get("paper_main_claim") or {}
    stage10_18_main = stage10_18_main_claim.get("frozen_policy_full_transfer") or {}
    stage10_18_paper_consolidation_ready = (
        bool(stage10_18_paper_consolidation.get("ready"))
        and str(stage10_18_paper_consolidation.get("stage"))
        == "stage10_18_paper_table_consolidation"
        and bool(stage10_18_checks.get("stage10_12_full_transfer_ready"))
        and bool(stage10_18_checks.get("stage10_16_split_ready"))
        and bool(stage10_18_checks.get("stage10_17_ablation_ready"))
        and bool(stage10_18_checks.get("main_result_remains_332_0_0"))
        and bool(stage10_18_checks.get("direct_writeback_is_contaminated"))
        and bool(stage10_18_checks.get("naive_transfer_is_contaminated"))
        and bool(stage10_18_checks.get("recovery_pool_not_clean"))
        and bool(stage10_18_checks.get("best_recovery_subspace_not_acceptable"))
        and bool(stage10_18_checks.get("no_policy_change"))
        and bool(stage10_18_checks.get("no_learning_started"))
        and int(stage10_18_main.get("beneficial", 0) or 0) == 332
        and int(stage10_18_main.get("harmful", 0) or 0) == 0
        and int(stage10_18_main.get("no_risk_change", 0) or 0) == 0
        and bool(stage10_18_boundary.get("main_claim_remains_332_0_0"))
        and not bool(stage10_18_boundary.get("policy_changed"))
        and not bool(stage10_18_boundary.get("accept_rows_changed"))
        and bool(stage10_18_boundary.get("split_metadata_used_only_for_audit"))
        and bool(stage10_18_boundary.get("baseline_rows_used_only_for_audit"))
        and not bool(stage10_18_boundary.get("recovery_accepts_added"))
        and not bool(stage10_18_boundary.get("learning_started"))
        and bool(stage10_18_boundary.get("stage11_optional_only"))
        and bool(STAGE10_18_CONSOLIDATED_PAPER_MAIN_TABLE.exists())
        and bool(STAGE10_18_RESULTS_SECTION_DRAFT.exists())
        and bool(STAGE10_18_PAPER_TABLE_CONSOLIDATION_AUDIT_MD.exists())
        and stage10_17_ablation_baseline_ready
    )
    stage11_0_checks = stage11_0_learning_readiness.get("stage11_0_checks") or {}
    stage11_0_boundary = stage11_0_learning_readiness.get("claim_boundary") or {}
    stage11_0_topk = stage11_0_learning_readiness.get("topk_recovery_ranking_summary") or {}
    stage11_0_main = stage11_0_learning_readiness.get("main_result") or {}
    stage11_0_learning_readiness_ready = (
        bool(stage11_0_learning_readiness.get("ready"))
        and str(stage11_0_learning_readiness.get("stage"))
        == "stage11_0_learning_readiness_and_oof_risk_decomposition"
        and bool(stage11_0_checks.get("stage10_18_ready_before_learning_readiness"))
        and bool(stage11_0_checks.get("full_feature_coverage_ready"))
        and bool(stage11_0_checks.get("scene_level_split_ready"))
        and bool(stage11_0_checks.get("oof_no_scene_leakage"))
        and bool(stage11_0_checks.get("recovery_pool_counts_match_stage10_13"))
        and bool(stage11_0_checks.get("risk_decomposition_targets_have_samples"))
        and bool(stage11_0_checks.get("oof_risk_baseline_ready"))
        and not bool(stage11_0_checks.get("accept_policy_changed"))
        and not bool(stage11_0_checks.get("recovery_accepts_added"))
        and not bool(stage11_0_checks.get("direct_beneficial_accept_classifier_trained"))
        and not bool(stage11_0_checks.get("deepsets_started"))
        and not bool(stage11_0_checks.get("labels_used_for_policy_execution"))
        and int(stage11_0_main.get("beneficial", 0) or 0) == 332
        and int(stage11_0_main.get("harmful", 0) or 0) == 0
        and int(stage11_0_main.get("no_risk_change", 0) or 0) == 0
        and not bool(stage11_0_boundary.get("policy_changed"))
        and not bool(stage11_0_boundary.get("accept_rows_changed"))
        and not bool(stage11_0_boundary.get("recovery_accepts_added"))
        and not bool(stage11_0_boundary.get("direct_beneficial_accept_classifier_trained"))
        and bool(stage11_0_boundary.get("risk_decomposition_only"))
        and bool(stage11_0_boundary.get("scene_held_out_oof_only"))
        and not bool(stage11_0_boundary.get("labels_used_for_policy_execution"))
        and bool(stage11_0_boundary.get("main_claim_remains_332_0_0"))
        and bool(STAGE11_0_SCENE_SPLIT_MANIFEST.exists())
        and bool(STAGE11_0_OOF_RISK_DECOMPOSITION_BASELINE.exists())
        and bool(STAGE11_0_TOPK_RECOVERY_RANKING_AUDIT.exists())
        and bool(STAGE11_0_LEARNING_BOUNDARY_AUDIT_MD.exists())
        and stage10_18_paper_consolidation_ready
    )
    stage11_1_checks = stage11_1_policy_distillation.get("stage11_1_checks") or {}
    stage11_1_boundary = stage11_1_policy_distillation.get("claim_boundary") or {}
    stage11_1_main = stage11_1_policy_distillation.get("main_result") or {}
    stage11_1_accept_summary = (
        stage11_1_policy_distillation.get("accept_surrogate_summary") or {}
    )
    stage11_1_policy_distillation_ready = (
        bool(stage11_1_policy_distillation.get("ready"))
        and str(stage11_1_policy_distillation.get("stage"))
        == "stage11_1_learned_surrogate_of_frozen_defer_first_policy"
        and bool(stage11_1_checks.get("stage10_18_ready_before_distillation"))
        and bool(stage11_1_checks.get("stage11_0_learning_boundary_available"))
        and bool(stage11_1_checks.get("full_policy_table_ready"))
        and bool(stage11_1_checks.get("scene_level_oof_ready"))
        and bool(stage11_1_checks.get("distillation_target_is_policy_action"))
        and not bool(stage11_1_checks.get("direct_beneficial_accept_classifier_trained"))
        and not bool(stage11_1_checks.get("recovery_accepts_added"))
        and not bool(stage11_1_checks.get("deepsets_started"))
        and not bool(stage11_1_checks.get("forbidden_label_fields_used_as_features"))
        and not bool(stage11_1_checks.get("frozen_policy_changed"))
        and bool(stage11_1_checks.get("main_result_remains_332_0_0"))
        and int(stage11_1_main.get("beneficial", 0) or 0) == 332
        and int(stage11_1_main.get("harmful", 0) or 0) == 0
        and int(stage11_1_main.get("no_risk_change", 0) or 0) == 0
        and not bool(stage11_1_boundary.get("policy_changed"))
        and not bool(stage11_1_boundary.get("accept_rows_changed"))
        and not bool(stage11_1_boundary.get("recovery_accepts_added"))
        and bool(stage11_1_boundary.get("learned_surrogate_only"))
        and bool(stage11_1_boundary.get("scene_held_out_oof_only"))
        and bool(stage11_1_boundary.get("target_is_frozen_policy_action"))
        and bool(stage11_1_boundary.get("target_is_not_R0_label"))
        and not bool(stage11_1_boundary.get("direct_beneficial_accept_classifier_trained"))
        and not bool(stage11_1_boundary.get("deepsets_started"))
        and not bool(stage11_1_boundary.get("labels_used_for_policy_execution"))
        and bool(stage11_1_boundary.get("learned_accept_not_in_main_table"))
        and bool(stage11_1_boundary.get("main_claim_remains_332_0_0"))
        and bool(STAGE11_1_POLICY_DISTILLATION_OOF.exists())
        and bool(STAGE11_1_POLICY_DISTILLATION_CONFUSION.exists())
        and bool(STAGE11_1_POLICY_DISTILLATION_THRESHOLD_AUDIT.exists())
        and bool(STAGE11_1_POLICY_DISTILLATION_FEATURE_IMPORTANCE.exists())
        and bool(STAGE11_1_POLICY_DISTILLATION_AUDIT_MD.exists())
        and stage11_0_learning_readiness_ready
    )
    stage12_1_checks = stage12_1_risk_coverage.get("stage12_1_checks") or {}
    stage12_1_boundary = stage12_1_risk_coverage.get("claim_boundary") or {}
    stage12_1_main = stage12_1_risk_coverage.get("main_result") or {}
    stage12_1_risk_coverage_ready = (
        bool(stage12_1_risk_coverage.get("ready"))
        and str(stage12_1_risk_coverage.get("stage")) == "stage12_1_risk_coverage_curves"
        and bool(stage12_1_checks.get("full_policy_table_ready"))
        and bool(stage12_1_checks.get("stage10_17_baselines_ready"))
        and bool(stage12_1_checks.get("stage11_1_surrogate_ready"))
        and bool(stage12_1_checks.get("main_result_remains_332_0_0"))
        and bool(stage12_1_checks.get("labels_used_only_for_audit"))
        and not bool(stage12_1_checks.get("policy_changed"))
        and not bool(stage12_1_checks.get("accept_rows_changed"))
        and not bool(stage12_1_checks.get("learned_accept_added_to_main_table"))
        and int(stage12_1_main.get("beneficial", 0) or 0) == 332
        and int(stage12_1_main.get("harmful", 0) or 0) == 0
        and int(stage12_1_main.get("no_risk_change", 0) or 0) == 0
        and bool(stage12_1_boundary.get("curves_are_audit_only"))
        and bool(stage12_1_boundary.get("main_claim_remains_332_0_0"))
        and bool(stage12_1_boundary.get("surrogate_thresholds_not_promoted"))
        and bool(STAGE12_1_RISK_COVERAGE_TABLE.exists())
        and bool(STAGE12_1_RISK_COVERAGE_AUDIT_MD.exists())
        and stage11_1_policy_distillation_ready
    )
    stage12_2_checks = stage12_2_method_formalization.get("stage12_2_checks") or {}
    stage12_2_boundary = stage12_2_method_formalization.get("claim_boundary") or {}
    stage12_2_method_formalization_ready = (
        bool(stage12_2_method_formalization.get("ready"))
        and str(stage12_2_method_formalization.get("stage")) == "stage12_2_method_formalization"
        and bool(stage12_2_checks.get("stage6_boundary_ready"))
        and bool(stage12_2_checks.get("stage10_18_ready"))
        and bool(stage12_2_checks.get("stage11_1_boundary_ready"))
        and bool(stage12_2_checks.get("risk_coverage_ready"))
        and bool(stage12_2_checks.get("main_result_remains_332_0_0"))
        and not bool(stage12_2_checks.get("policy_changed"))
        and not bool(stage12_2_checks.get("learned_accept_added_to_main_table"))
        and bool(stage12_2_boundary.get("paper_method_formalization_only"))
        and not bool(stage12_2_boundary.get("policy_changed"))
        and not bool(stage12_2_boundary.get("accept_rows_changed"))
        and not bool(stage12_2_boundary.get("labels_used_for_policy_execution"))
        and bool(STAGE12_2_METHOD_FORMALIZATION_TABLE.exists())
        and bool(STAGE12_2_METHOD_CONTRACT.exists())
        and stage12_1_risk_coverage_ready
    )
    stage12_3_checks = stage12_3_i2pnet_transfer.get("stage12_3_checks") or {}
    stage12_3_boundary = stage12_3_i2pnet_transfer.get("claim_boundary") or {}
    stage12_3_transfer_status = stage12_3_i2pnet_transfer.get("transfer_status") or {}
    stage12_3_i2pnet_preflight_ready = (
        bool(stage12_3_i2pnet_transfer.get("ready"))
        and str(stage12_3_i2pnet_transfer.get("stage"))
        == "stage12_3_i2pnet_candidate_source_transfer_preflight"
        and bool(stage12_3_checks.get("stage12_2_method_ready"))
        and not bool(stage12_3_checks.get("policy_changed"))
        and not bool(stage12_3_checks.get("accept_rows_changed"))
        and not bool(stage12_3_checks.get("labels_used_for_policy_execution"))
        and not bool(stage12_3_boundary.get("policy_changed"))
        and not bool(stage12_3_boundary.get("cross_source_main_result_supported"))
        and bool(stage12_3_boundary.get("blocked_result_must_not_be_claimed_as_generalization"))
        and str(stage12_3_transfer_status.get("status"))
        in {
            "blocked_before_full_effect_labels",
            "blocked_before_frozen_policy_transfer",
            "blocked_before_frozen_policy_transfer_due_evidence_quality",
        }
        and bool(STAGE12_3_I2PNET_TRANSFER_TABLE.exists())
        and bool(STAGE12_3_I2PNET_TRANSFER_AUDIT_MD.exists())
        and stage12_2_method_formalization_ready
    )
    stage12_4_second_downstream_checks = (
        stage12_4_second_downstream.get("stage12_4_checks") or {}
    )
    stage12_4_second_downstream_boundary = (
        stage12_4_second_downstream.get("claim_boundary") or {}
    )
    stage12_4_second_downstream_preflight_ready = (
        bool(stage12_4_second_downstream.get("ready"))
        and str(stage12_4_second_downstream.get("stage"))
        == "stage12_4_second_camera_sensitive_downstream_preflight"
        and bool(stage12_4_second_downstream_checks.get("stage12_3_preflight_available"))
        and bool(stage12_4_second_downstream_checks.get("transfusion_lidar_ready_but_not_camera_sensitive"))
        and not bool(stage12_4_second_downstream_checks.get("second_camera_sensitive_downstream_ready"))
        and bool(stage12_4_second_downstream_checks.get("residual_gap_recorded"))
        and bool(
            stage12_4_second_downstream_boundary.get(
                "transfusion_lidar_is_not_writeback_generalization_evidence"
            )
        )
        and not bool(stage12_4_second_downstream_boundary.get("second_camera_sensitive_axis_supported"))
        and bool(stage12_4_second_downstream_boundary.get("residual_downstream_gap"))
        and bool(
            stage12_4_second_downstream_boundary.get(
                "do_not_claim_cross_detector_writeback_generalization"
            )
        )
        and bool(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_TABLE.exists())
        and bool(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_AUDIT_MD.exists())
        and stage12_3_i2pnet_preflight_ready
    )
    stage12_5_checks = stage12_5_statistical_reliability.get("stage12_5_checks") or {}
    stage12_5_boundary = stage12_5_statistical_reliability.get("claim_boundary") or {}
    stage12_5_main = stage12_5_statistical_reliability.get("main_result") or {}
    stage12_5_statistical_reliability_ready = (
        bool(stage12_5_statistical_reliability.get("ready"))
        and str(stage12_5_statistical_reliability.get("stage")) == "stage12_5_statistical_reliability"
        and bool(stage12_5_checks.get("main_result_remains_332_0_0"))
        and bool(stage12_5_checks.get("scene_metadata_available"))
        and bool(stage12_5_checks.get("split_level_zero_contamination"))
        and bool(stage12_5_checks.get("stage12_4_preflight_available"))
        and not bool(stage12_5_checks.get("policy_changed"))
        and not bool(stage12_5_checks.get("accept_rows_changed"))
        and not bool(stage12_5_checks.get("labels_used_for_policy_execution"))
        and int(stage12_5_main.get("beneficial", 0) or 0) == 332
        and int(stage12_5_main.get("harmful", 0) or 0) == 0
        and int(stage12_5_main.get("no_risk_change", 0) or 0) == 0
        and bool(stage12_5_boundary.get("statistical_audit_only"))
        and bool(stage12_5_boundary.get("main_claim_remains_332_0_0"))
        and bool(STAGE12_5_STATISTICAL_RELIABILITY_TABLE.exists())
        and bool(STAGE12_5_STATISTICAL_RELIABILITY_AUDIT_MD.exists())
        and stage12_4_second_downstream_preflight_ready
    )
    stage12_6_checks = stage12_6_cvpr_package.get("stage12_6_checks") or {}
    stage12_6_boundary = stage12_6_cvpr_package.get("claim_boundary") or {}
    stage12_6_main = stage12_6_cvpr_package.get("main_result") or {}
    stage12_6_cvpr_package_ready = (
        bool(stage12_6_cvpr_package.get("ready"))
        and str(stage12_6_cvpr_package.get("stage")) == "stage12_6_cvpr_enhancement_package"
        and bool(stage12_6_checks.get("all_stage12_inputs_available"))
        and bool(stage12_6_checks.get("main_result_remains_332_0_0"))
        and bool(stage12_6_checks.get("cross_source_gap_visible"))
        and bool(stage12_6_checks.get("second_downstream_gap_visible"))
        and not bool(stage12_6_checks.get("policy_changed"))
        and not bool(stage12_6_checks.get("accept_rows_changed"))
        and not bool(stage12_6_checks.get("learned_accept_added_to_main_table"))
        and int(stage12_6_main.get("beneficial", 0) or 0) == 332
        and int(stage12_6_main.get("harmful", 0) or 0) == 0
        and int(stage12_6_main.get("no_risk_change", 0) or 0) == 0
        and bool(stage12_6_boundary.get("cvpr_enhancement_package_ready"))
        and bool(stage12_6_boundary.get("main_claim_remains_high_precision_safe_subset"))
        and bool(stage12_6_boundary.get("do_not_claim_deployment_ready_online_update"))
        and bool(stage12_6_boundary.get("do_not_claim_cross_source_generalization_yet"))
        and bool(stage12_6_boundary.get("do_not_claim_cross_detector_generalization_yet"))
        and bool(STAGE12_6_CLAIM_EVIDENCE_MAP.exists())
        and bool(STAGE12_6_RESULTS_ADDENDUM.exists())
        and bool(STAGE12_6_METHOD_OVERVIEW_SVG.exists())
        and stage12_5_statistical_reliability_ready
    )
    stage13_i2pnet_checks = stage13_i2pnet_transfer.get("stage13_checks") or {}
    stage13_i2pnet_boundary = stage13_i2pnet_transfer.get("claim_boundary") or {}
    stage13_i2pnet_audit_ready = bool(stage13_i2pnet_transfer.get("audit_ready"))
    stage13_i2pnet_semantics_diagnosis = (
        stage13_i2pnet_semantics.get("diagnosis") or {}
    )
    stage13_i2pnet_semantics_ready = (
        bool(stage13_i2pnet_semantics.get("ready"))
        and bool(STAGE13_I2PNET_CANDIDATE_SEMANTICS_AUDIT_MD.exists())
    )
    stage13_i2pnet_semantics_valid = bool(
        stage13_i2pnet_semantics_diagnosis.get(
            "calibguard_current_candidate_semantics_valid"
        )
    )
    stage13_i2pnet_materialized = (
        bool(stage13_i2pnet_transfer.get("ready"))
        and int(stage13_i2pnet_transfer.get("candidate_rows", 0) or 0) == 6019
        and int(stage13_i2pnet_transfer.get("effect_label_rows", 0) or 0) == 6019
        and int(stage13_i2pnet_transfer.get("policy_transfer_rows", 0) or 0) == 6019
        and not bool(stage13_i2pnet_checks.get("policy_changed"))
        and not bool(stage13_i2pnet_checks.get("labels_used_for_policy_execution"))
        and not bool(stage13_i2pnet_boundary.get("policy_changed"))
        and not bool(stage13_i2pnet_boundary.get("labels_used_for_policy_execution"))
        and bool(STAGE13_I2PNET_POLICY_BUCKET_TABLE.exists())
        and bool(STAGE13_I2PNET_FROZEN_TRANSFER_AUDIT_MD.exists())
    )
    stage13_second_checks = stage13_second_downstream.get("stage13_checks") or {}
    stage13_second_boundary = stage13_second_downstream.get("claim_boundary") or {}
    stage13_second_attempt_ready = (
        bool(stage13_second_downstream.get("ready"))
        and bool(stage13_second_checks.get("transfusion_lidar_not_counted_as_writeback_generalization"))
        and bool(STAGE13_SECOND_DOWNSTREAM_TABLE.exists())
        and bool(STAGE13_SECOND_DOWNSTREAM_AUDIT_MD.exists())
    )
    stage13_generalization_checks = stage13_generalization.get("stage13_checks") or {}
    stage13_generalization_boundary = stage13_generalization.get("claim_boundary") or {}
    stage13_generalization_status = str(stage13_generalization.get("stage13_status") or "")
    stage13_generalization_addendum_ready = (
        bool(stage13_generalization.get("ready"))
        and str(stage13_generalization.get("stage"))
        == "stage13_i2pnet_and_second_downstream_generalization"
        and bool(stage13_generalization_checks.get("main_result_unchanged_332_0_0"))
        and not bool(stage13_generalization_checks.get("policy_changed"))
        and not bool(stage13_generalization_checks.get("labels_used_for_policy_execution"))
        and bool(stage13_generalization_boundary.get("do_not_merge_stage13_intermediate_results_into_main_table"))
        and "i2pnet_candidate_semantics_valid" in stage13_generalization_checks
        and bool(stage13_generalization_checks.get("i2pnet_candidate_semantics_valid"))
        == stage13_i2pnet_semantics_valid
        and (
            stage13_i2pnet_semantics_valid
            or bool(
                stage13_generalization_boundary.get(
                    "do_not_claim_calibguard_generalization_failure_from_current_i2pnet_cache"
                )
            )
        )
        and bool(STAGE13_GENERALIZATION_CLAIM_TABLE.exists())
        and bool(STAGE13_GENERALIZATION_ADDENDUM_MD.exists())
        and stage12_6_cvpr_package_ready
        and stage13_i2pnet_audit_ready
        and stage13_i2pnet_semantics_ready
        and stage13_second_attempt_ready
    )
    stage13_generalization_completed = (
        stage13_generalization_addendum_ready
        and stage13_i2pnet_materialized
        and bool(stage13_i2pnet_boundary.get("cross_source_transfer_supported"))
        and bool(stage13_second_downstream.get("second_camera_sensitive_downstream_ready"))
        and stage13_generalization_status
        == "stage13_i2pnet_and_second_downstream_generalization_completed"
    )
    stage13_generalization_blocked = (
        stage13_generalization_addendum_ready
        and stage13_generalization_status
        == "stage13_i2pnet_and_second_downstream_generalization_blocked"
    )
    stage13_5_boundary = stage13_5_rule_freeze.get("claim_boundary") or {}
    stage13_5_contract = stage13_5_rule_freeze.get("policy_contract") or {}
    stage13_5_rule_freeze_ready = (
        bool(stage13_5_rule_freeze.get("ready"))
        and str(stage13_5_rule_freeze.get("stage"))
        == "stage13_5_calibguard_rule_baseline_freeze"
        and bool(stage13_5_boundary.get("main_result_remains_332_0_0"))
        and not bool(stage13_5_boundary.get("policy_changed"))
        and not bool(stage13_5_boundary.get("accept_rows_changed"))
        and bool(stage13_5_boundary.get("stage13_kept_as_generalization_addendum"))
        and bool(stage13_5_boundary.get("ssl_route_is_parallel_extension"))
        and bool(stage13_5_boundary.get("ssl_may_not_replace_rule_baseline"))
        and int((stage13_5_contract.get("main_result") or {}).get("beneficial", 0) or 0)
        == 332
        and int((stage13_5_contract.get("main_result") or {}).get("harmful", 0) or 0)
        == 0
        and int(
            (stage13_5_contract.get("main_result") or {}).get("no_risk_change", 0)
            or 0
        )
        == 0
        and bool(STAGE13_5_RULE_BASELINE_TABLE.exists())
        and bool(STAGE13_5_RULE_POLICY_CONTRACT.exists())
        and stage12_6_cvpr_package_ready
        and stage13_generalization_addendum_ready
    )
    stage14_manifest_stats = stage14_ssl_manifest.get("stats") or {}
    stage14_manifest_boundary = stage14_ssl_manifest.get("claim_boundary") or {}
    stage14_leakage_boundary = stage14_ssl_leakage.get("training_boundary") or {}
    stage14_ssl_manifest_ready = (
        bool(stage14_ssl_manifest.get("ready"))
        and str(stage14_ssl_manifest.get("stage"))
        == "stage14_ssl_risk_representation_manifest"
        and int(stage14_manifest_stats.get("manifest_rows", 0) or 0) > 0
        and bool(stage14_ssl_leakage.get("ready"))
        and not bool(stage14_manifest_boundary.get("manifest_contains_training_labels"))
        and not bool(stage14_manifest_boundary.get("manifest_contains_policy_action"))
        and not bool(stage14_manifest_boundary.get("manifest_contains_downstream_outputs"))
        and not bool(stage14_leakage_boundary.get("labels_present_in_manifest"))
        and not bool(stage14_leakage_boundary.get("policy_action_present_in_manifest"))
        and bool(STAGE14_SSL_MANIFEST.exists())
        and stage13_5_rule_freeze_ready
    )
    stage14_training_claim = stage14_ssl_training.get("claim_boundary") or {}
    stage14_training_payload = stage14_ssl_training.get("training") or {}
    stage14_ssl_training_ready = (
        bool(stage14_ssl_training.get("ready"))
        and str(stage14_ssl_training.get("stage"))
        == "stage14_ssl_risk_representation_training"
        and int(stage14_training_payload.get("training_rows", 0) or 0) > 0
        and not bool(stage14_training_claim.get("trained_action_policy"))
        and not bool(stage14_training_claim.get("labels_used_for_training"))
        and not bool(stage14_training_claim.get("policy_action_used_for_training"))
        and not bool(stage14_training_claim.get("downstream_outputs_used_for_training"))
        and bool(stage14_training_claim.get("does_not_change_calibguard_rule"))
        and bool(STAGE14_SSL_EMBEDDINGS.exists())
        and bool(STAGE14_SSL_EMBEDDING_INDEX.exists())
        and stage14_ssl_manifest_ready
    )
    stage14_audit_boundary = stage14_ssl_audit.get("claim_boundary") or {}
    stage14_ssl_representation_ready = (
        bool(stage14_ssl_audit.get("ready"))
        and str(stage14_ssl_audit.get("stage")) == "stage14_ssl_representation_audit"
        and bool(stage14_audit_boundary.get("representation_only"))
        and not bool(stage14_audit_boundary.get("labels_used_for_this_audit"))
        and not bool(stage14_audit_boundary.get("policy_action_used_for_this_audit"))
        and not bool(stage14_audit_boundary.get("accept_rows_added"))
        and not bool(stage14_audit_boundary.get("calibguard_rule_changed"))
        and stage14_ssl_training_ready
    )
    stage15_boundary = stage15_ssl_extension.get("claim_boundary") or {}
    stage15_topk = stage15_ssl_extension.get("zero_harmful_topk_audit") or {}
    stage15_ssl_extension_ready = (
        bool(stage15_ssl_extension.get("ready"))
        and str(stage15_ssl_extension.get("stage"))
        == "stage15_ssl_baseline_preserving_extension_audit"
        and bool(stage15_boundary.get("labels_used_only_for_offline_audit"))
        and bool(stage15_boundary.get("baseline_preserving_only"))
        and not bool(stage15_boundary.get("original_332_accept_removed"))
        and not bool(stage15_boundary.get("risk_conflict_relaxed"))
        and not bool(stage15_boundary.get("secondary_risk_relaxed"))
        and not bool(stage15_boundary.get("missing_evidence_relaxed"))
        and not bool(stage15_boundary.get("new_accepts_merged_to_main_table"))
        and not bool(stage15_boundary.get("calibguard_rule_changed"))
        and "first_harmful_rank" in stage15_topk
        and bool(STAGE15_SSL_RETRIEVAL_TABLE.exists())
        and bool(STAGE15_SSL_TOPK_TABLE.exists())
        and stage14_ssl_representation_ready
    )
    stage16_manifest_boundary = stage16_manifest.get("claim_boundary") or {}
    stage16_complement_stats = stage16_complement.get("stats") or {}
    stage16_training_boundary = stage16_training.get("claim_boundary") or {}
    stage16_locks = stage16_final.get("hard_lock_checks") or {}
    stage16_final_boundary = stage16_final.get("claim_boundary") or {}
    stage16_expansion = stage16_final.get("rule_complement_expansion") or {}
    stage16_observable_manifest_ready = (
        bool(stage16_manifest.get("ready"))
        and str(stage16_manifest.get("stage"))
        == "stage16_observable_risk_manifold_manifest"
        and bool(STAGE16_OBSERVABLE_MANIFEST.exists())
        and bool(stage16_complement.get("ready"))
        and bool(stage16_utility.get("ready"))
        and bool(stage16_mask.get("ready"))
        and not bool(stage16_manifest_boundary.get("stage5_labels_used"))
        and not bool(stage16_manifest_boundary.get("gt_or_downstream_used"))
        and not bool(stage16_manifest_boundary.get("rule_decision_used_as_supervision"))
        and not bool(stage16_manifest_boundary.get("calibguard_rule_changed"))
        and not bool(stage16_manifest_boundary.get("new_accepts_merged_to_main_table"))
        and int(stage16_complement_stats.get("rule_complement_rows", 0) or 0) >= 0
        and stage15_ssl_extension_ready
    )
    stage16_training_ready = (
        bool(stage16_training.get("ready"))
        and str(stage16_training.get("stage")) == "stage16_observable_risk_manifold_training"
        and bool(stage16_invariance.get("ready"))
        and not bool(stage16_training_boundary.get("labels_used_for_training"))
        and not bool(stage16_training_boundary.get("gt_or_downstream_used_for_training"))
        and not bool(stage16_training_boundary.get("calibguard_rule_changed"))
        and not bool(stage16_training_boundary.get("new_accepts_merged_to_main_table"))
        and stage16_observable_manifest_ready
    )
    stage16_final_audit_ready = (
        bool(stage16_final.get("ready"))
        and str(stage16_final.get("stage")) == "stage16_rule_complement_expansion_audit"
        and bool(STAGE16_EXPANSION_CURVE.exists())
        and all(bool(value) for value in stage16_locks.values())
        and bool(stage16_final_boundary.get("labels_used_only_for_final_audit"))
        and bool(stage16_final_boundary.get("offline_side_route_only"))
        and not bool(stage16_final_boundary.get("calibguard_rule_changed"))
        and not bool(stage16_final_boundary.get("new_accepts_merged_to_main_table"))
        and not bool(stage16_final_boundary.get("full_audit_threshold_tuned"))
        and not bool(stage16_final_boundary.get("original_332_accept_removed"))
        and stage16_training_ready
    )
    stage16_2_boundary = stage16_2_freedom.get("claim_boundary") or {}
    stage16_2_verdict = stage16_2_freedom.get("verdict") or {}
    stage16_2_freedom_ready = (
        bool(stage16_2_freedom.get("ready"))
        and str(stage16_2_freedom.get("stage"))
        == "stage16_2_freedom_identifiability_audit"
        and bool(STAGE16_2_FREEDOM_EXPANSION_CURVE.exists())
        and bool(STAGE16_2_WITHIN_BUCKET_TABLE.exists())
        and bool(STAGE16_2_RANK_TRANSFORM_TABLE.exists())
        and bool(stage16_2_boundary.get("audit_only_no_policy_merge"))
        and bool(stage16_2_boundary.get("labels_used_only_for_final_audit"))
        and bool(stage16_2_boundary.get("projection_baseline_uses_no_labels"))
        and bool(
            stage16_2_boundary.get(
                "rank_transforms_preserve_rule_distance_utility_magnitude_and_scene_fold"
            )
        )
        and not bool(stage16_2_boundary.get("calibguard_rule_changed"))
        and not bool(stage16_2_boundary.get("new_accepts_merged_to_main_table"))
        and not bool(stage16_2_boundary.get("original_332_accept_removed"))
        and bool(stage16_2_verdict.get("abc"))
        and stage16_final_audit_ready
    )
    stage17_boundary = stage17_acceptance_field.get("claim_boundary") or {}
    stage17_hard_gate = ((stage17_acceptance_field.get("results") or {}).get("hard_gate") or {})
    stage17_acceptance_field_ready = (
        bool(stage17_acceptance_field.get("ready"))
        and str(stage17_acceptance_field.get("stage"))
        == "stage17_constrained_level_set_acceptance_field"
        and bool(STAGE17_ACCEPTANCE_FIELD_ABLATION.exists())
        and bool(STAGE17_ACCEPTANCE_FIELD_GEOMETRY.exists())
        and bool(STAGE17_ACCEPTANCE_FIELD_CALIBRATION.exists())
        and str(stage17_acceptance_field.get("verdict")) == "not_ready_to_replace_mainline"
        and not bool(stage17_hard_gate.get("full_accepted_beneficial_ge_332"))
        and bool(stage17_boundary.get("do_not_replace_frozen_332_0_0_mainline_unless_hard_gate_passes"))
        and not bool(stage17_boundary.get("calibguard_rule_changed"))
        and not bool(stage17_boundary.get("new_accepts_merged_to_main_table"))
        and stage16_2_freedom_ready
    )
    stage18a_checks = stage18a_cvpr_closure.get("checks") or {}
    stage18a_pareto = stage18a_cvpr_closure.get("pareto_summary") or {}
    stage18a_boundary_summary = stage18a_cvpr_closure.get("boundary_summary") or {}
    stage18a_claim_boundary = stage18a_cvpr_closure.get("claim_boundary") or {}
    stage18a_cvpr_closure_ready = (
        bool(stage18a_cvpr_closure.get("ready"))
        and str(stage18a_cvpr_closure.get("stage")) == "stage18a_cvpr_reviewer_risk_closure"
        and bool(STAGE18A_SAFETY_BASIN_REPORT.exists())
        and bool(STAGE18A_SAFETY_RECALL_PARETO.exists())
        and bool(STAGE18A_BOUNDARY_STRESS_CURVE.exists())
        and bool(STAGE18A_RECOVERY_DECOMPOSITION_CURVE.exists())
        and bool(STAGE18A_CLOSURE_AUDIT_MD.exists())
        and bool(stage18a_checks.get("main_result_unchanged_332_0_0"))
        and bool(stage18a_checks.get("labels_used_for_training_calibration_and_audit_only"))
        and not bool(stage18a_checks.get("policy_changed"))
        and not bool(stage18a_checks.get("accept_rows_added"))
        and bool(stage18a_pareto.get("no_same_feature_learning_point_dominates_rule"))
        and str(stage18a_pareto.get("verdict")) == "rule_non_dominated_in_audited_safety_regime"
        and str(stage18a_boundary_summary.get("verdict")) == "no_smooth_recovery_path_observed"
        and bool(stage18a_claim_boundary.get("finite_candidate_pool_only"))
        and bool(stage18a_claim_boundary.get("audited_model_family_only"))
        and bool(stage18a_claim_boundary.get("do_not_claim_global_optimality"))
        and bool(stage18a_claim_boundary.get("do_not_claim_universal_non_learnability"))
        and stage17_acceptance_field_ready
    )
    stage18b_checks = stage18b_reviewer_risk.get("checks") or {}
    stage18b_ready_conditions = stage18b_reviewer_risk.get("ready_conditions") or {}
    stage18b_claim_boundary = stage18b_reviewer_risk.get("claim_boundary") or {}
    stage18b_summaries = stage18b_reviewer_risk.get("summaries") or {}
    stage18b_outputs_exist = all(
        path.exists()
        for path in [
            STAGE18B_CROSS_DISTRIBUTION,
            STAGE18B_MINIMAL_SUFFICIENCY,
            STAGE18B_STRONG_LEARNING,
            STAGE18B_CONFIDENCE_CALIBRATION,
            STAGE18B_CONFIDENCE_CALIBRATION_SUMMARY,
            STAGE18B_ACCEPT_CONFIDENCE_HISTOGRAM,
            STAGE18B_BOUNDARY_HARDNESS,
            STAGE18B_BASIN_GEOMETRY_PROJECTION,
            STAGE18B_BASIN_GEOMETRY_SUMMARY,
            STAGE18B_AUDIT_MD,
        ]
    )
    stage18b_reviewer_risk_ready = (
        bool(stage18b_reviewer_risk.get("ready"))
        and str(stage18b_reviewer_risk.get("stage")) == "stage18b_cvpr_reviewer_risk_reduction"
        and stage18b_outputs_exist
        and bool(stage18b_checks.get("main_result_unchanged_332_0_0"))
        and not bool(stage18b_checks.get("policy_changed"))
        and not bool(stage18b_checks.get("accept_rows_added"))
        and not bool(stage18b_checks.get("labels_used_for_policy_execution"))
        and bool(stage18b_checks.get("labels_used_for_training_calibration_and_audit_only"))
        and bool(stage18b_checks.get("i2pnet_blocked_or_validated_before_source_shift_claim"))
        and bool(stage18b_checks.get("strong_learning_does_not_dominate_rule"))
        and all(bool(value) for value in stage18b_ready_conditions.values())
        and bool(stage18b_claim_boundary.get("reviewer_risk_reduction_only"))
        and bool(stage18b_claim_boundary.get("finite_candidate_pool_only"))
        and bool(stage18b_claim_boundary.get("audit_only_no_policy_merge"))
        and bool(stage18b_claim_boundary.get("do_not_claim_global_optimality"))
        and bool(stage18b_claim_boundary.get("do_not_claim_true_zero_risk"))
        and bool(stage18b_claim_boundary.get("do_not_claim_universal_non_learnability"))
        and bool(stage18b_claim_boundary.get("do_not_claim_deployment_grade_high_recall"))
        and bool(stage18b_claim_boundary.get("metadata_splits_are_audit_only"))
        and bool(stage18b_claim_boundary.get("no_risk_counts_as_contamination"))
        and stage18a_cvpr_closure_ready
    )
    stage18c_outputs_exist = all(
        path.exists()
        for path in [
            STAGE18C_DOWNSTREAM2_REPORT,
            STAGE18C_I2PNET_TRANSFER_REPORT,
            STAGE18C_MV2D_CONTRACT,
            STAGE18C_MV2D_SMOKE,
            STAGE18C_DOWNSTREAM2_NOISE,
            STAGE18C_DOWNSTREAM2_MANIFEST,
            STAGE18C_DOWNSTREAM2_LABELS,
            STAGE18C_DOWNSTREAM2_AUDIT,
            STAGE18C_I2PNET_CONTRACT,
            STAGE18C_I2PNET_COMPATIBLE,
            STAGE18C_AUDIT_MD,
        ]
    )
    stage18c_downstream_d0 = stage18c_downstream2.get("d0") or {}
    stage18c_downstream_d1 = stage18c_downstream2.get("d1") or {}
    stage18c_i2pnet_boundary = stage18c_i2pnet_transfer.get("claim_boundary") or {}
    stage18c_claim_boundary = stage18c_generalization_closure.get("claim_boundary") or {}
    stage18c_generalization_ready = (
        bool(stage18c_generalization_closure.get("ready"))
        and str(stage18c_generalization_closure.get("stage")) == "stage18c_generalization_closure"
        and stage18c_outputs_exist
        and not bool(stage18c_generalization_closure.get("policy_changed"))
        and not bool(stage18c_generalization_closure.get("threshold_retuned"))
        and not bool(stage18c_generalization_closure.get("labels_used_for_policy_execution"))
        and not bool(stage18c_generalization_closure.get("stage18c_accept_merged_into_main_table"))
        and bool(stage18c_generalization_closure.get("candidate_semantics_checked"))
        and bool(stage18c_generalization_closure.get("i2pnet_projection_magnitude_checked"))
        and str(stage18c_generalization_closure.get("generalization_claim_level"))
        in {"blocker", "preliminary", "validated"}
        and bool(stage18c_downstream2.get("ready"))
        and str(stage18c_downstream_d0.get("gate")) in {"D0-F", "D0-M", "D0-S"}
        and bool(stage18c_downstream_d0.get("geometry_tensor_changes"))
        and "metric_noise_floor_estimated" in stage18c_downstream_d1
        and bool(stage18c_i2pnet_transfer.get("ready"))
        and str(stage18c_i2pnet_transfer.get("transfer_status"))
        in {
            "blocked_candidate_semantics_contract",
            "blocked_compatible_subset_below_min_rows",
            "ready_for_frozen_rule_transfer",
        }
        and bool(stage18c_i2pnet_boundary.get("do_not_claim_calibguard_generalization_failure"))
        and bool(stage18c_claim_boundary.get("no_cross_downstream_claim_without_downstream2_extrinsic_sensitive"))
        and bool(stage18c_claim_boundary.get("no_cross_source_claim_without_i2pnet_coordinate_contract_and_compatible_subset"))
        and bool(stage18c_claim_boundary.get("blocked_axes_must_not_be_written_as_calibguard_method_failure"))
        and stage18b_reviewer_risk_ready
    )
    stage18d_outputs_exist = all(
        path.exists()
        for path in [
            STAGE18D_SIMULATED_UPDATE_REPORT,
            STAGE18D_I2PNET_REPORT,
            STAGE18D_GTPERTURB_REPORT,
            STAGE18D_I2PNET_CONTRACT,
            STAGE18D_I2PNET_BINS,
            STAGE18D_I2PNET_POLICY,
            STAGE18D_GTPERTURB_MANIFEST,
            STAGE18D_GTPERTURB_LABELS,
            STAGE18D_GTPERTURB_POLICY,
            STAGE18D_GTPERTURB_BINS,
            STAGE18D_UNIFIED_AUDIT,
        ]
    )
    stage18d_boundary = stage18d_simulated_update.get("claim_boundary") or {}
    stage18d_reference_boundary = stage18d_simulated_update.get("reference_boundary") or {}
    stage18d_main_result = stage18d_simulated_update.get("main_result_unchanged") or {}
    stage18d_protocols = stage18d_simulated_update.get("protocol_summaries") or {}
    stage18d_natural = stage18d_protocols.get("BEVCalib-natural") or {}
    stage18d_i2pnet_summary = stage18d_protocols.get("I2PNet-sim") or {}
    stage18d_gtperturb_summary = stage18d_protocols.get("GT-perturb-sim") or {}
    stage18d_generalization_ready = (
        bool(stage18d_simulated_update.get("ready"))
        and bool(stage18d_simulated_update.get("full_audit"))
        and str(stage18d_simulated_update.get("stage"))
        == "stage18d_controlled_simulated_update_selection"
        and stage18d_outputs_exist
        and bool(stage18d_i2pnet.get("ready"))
        and bool(stage18d_i2pnet.get("full_audit"))
        and bool(stage18d_gtperturb.get("ready"))
        and bool(stage18d_gtperturb.get("full_audit"))
        and not bool(stage18d_simulated_update.get("policy_changed"))
        and not bool(stage18d_simulated_update.get("threshold_retuned"))
        and not bool(stage18d_simulated_update.get("labels_used_for_policy_execution"))
        and not bool(stage18d_simulated_update.get("stage18d_accept_merged_into_main_table"))
        and not bool(stage18d_reference_boundary.get("reference_used_for_policy_execution"))
        and not bool(stage18d_reference_boundary.get("downstream_used_for_policy_execution"))
        and not bool(stage18d_reference_boundary.get("labels_used_for_policy_execution"))
        and not bool(stage18d_reference_boundary.get("policy_changed"))
        and not bool(stage18d_reference_boundary.get("threshold_retuned"))
        and not bool(stage18d_reference_boundary.get("stage18d_accept_merged_into_main_table"))
        and stage18d_main_result.get("accepted_beneficial") == 332
        and stage18d_main_result.get("accepted_harmful") == 0
        and stage18d_main_result.get("accepted_no_risk") == 0
        and str(stage18d_natural.get("claim_level")) == "main"
        and str(stage18d_i2pnet_summary.get("claim_level"))
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and str(stage18d_gtperturb_summary.get("claim_level"))
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and bool(stage18d_boundary.get("simulated_protocols_are_extensions_not_main_table"))
        and bool(stage18d_boundary.get("natural_protocol_remains_main_result"))
        and bool(stage18d_boundary.get("do_not_claim_real_online_deployment_from_simulated_protocol"))
        and bool(stage18d_boundary.get("do_not_use_gt_or_effect_labels_for_policy_execution"))
        and stage18c_generalization_ready
    )
    stage10_9_manifest_counts = stage10_9_manifest.get("selected_by_planned_stratum") or {}
    stage10_9_manifest_ready = (
        bool(stage10_9_manifest.get("ready"))
        and str(stage10_9_manifest.get("stage")) == "stage10_9_controlled_wider_validation"
        and str(stage10_9_manifest.get("scope")) == "new_controlled_wider_slice_manifest"
        and int(stage10_9_manifest.get("rows_written", 0) or 0) >= 2000
        and int(stage10_9_manifest.get("unique_samples", 0) or 0) > 0
        and bool(stage10_9_manifest.get("planned_strata_are_sampling_only"))
        and int(stage10_9_manifest_counts.get("R0_harmful_rich", 0) or 0) > 0
        and int(stage10_9_manifest_counts.get("R0_beneficial_rich", 0) or 0) > 0
        and int(stage10_9_manifest_counts.get("quality_like_R1_R5_beneficial", 0) or 0) > 0
        and int(stage10_9_manifest_counts.get("secondary_risk_like_no_risk", 0) or 0) > 0
        and stage10_9_preflight_ready
    )
    stage10_9_smoke_checks = stage10_9_stratified_smoke.get("overall_hard_checks") or {}
    stage10_9_smoke_boundary = stage10_9_stratified_smoke.get("claim_boundary") or {}
    stage10_9_stratified_smoke_ready = (
        bool(stage10_9_stratified_smoke.get("ready"))
        and str(stage10_9_stratified_smoke.get("stage")) == "stage10_9_controlled_wider_validation"
        and str(stage10_9_stratified_smoke.get("source_scope")) == "controlled_wider_validation_stratified_smoke"
        and int(stage10_9_stratified_smoke.get("validation_rows", 0) or 0) >= 50
        and bool(stage10_9_smoke_checks.get("R0_safe_accept_harmful_zero"))
        and bool(stage10_9_smoke_checks.get("R0_safe_accept_no_risk_zero"))
        and bool(stage10_9_smoke_checks.get("high_conf_quality_secondary_risk_absorbed_zero"))
        and bool(stage10_9_smoke_checks.get("risk_conflict_harmful_deferred"))
        and bool(stage10_9_smoke_checks.get("rules_not_changed"))
        and bool(stage10_9_smoke_checks.get("source_is_controlled_wider_not_ordinary_preflight"))
        and bool(stage10_9_smoke_checks.get("no_evidence_leakage_or_label_rule_execution"))
        and bool(stage10_9_smoke_boundary.get("new_evidence_materialized"))
        and bool(stage10_9_smoke_boundary.get("smoke_only"))
        and not bool(stage10_9_smoke_boundary.get("controlled_wider_validation_complete"))
        and stage10_9_manifest_ready
    )
    smoke_audit_ready = bool((stage9_v2_audit.get("smoke_evidence") or {}).get("ready"))
    ordinary_audit_ready = bool((stage9_v2_audit.get("ordinary_evidence") or {}).get("ready"))
    smoke_ready = bool(smoke_report.get("ready")) and smoke_rows > 0 and smoke_audit_ready
    ordinary_ready = bool(ordinary_report.get("ready")) and ordinary_rows > 0 and ordinary_audit_ready
    quality_ready = bool(quality.get("ready")) and bool(quality_ordinary.get("ready"))
    stage6_ready = bool(stage6_boundary.get("ready")) and bool(stage6_boundary.get("frozen"))
    stage7_ready = bool(stage7_semantic_regions.get("ready")) and bool(stage7_semantic_regions.get("frozen"))
    stage8_ready = bool(stage8_temporal_window.get("ready")) and bool(stage8_temporal_window.get("frozen"))
    stage8_clean = bool(stage8_cleanliness.get("ready"))
    stage10_ready = (
        bool(stage10_policy.get("ready"))
        and STAGE10_POLICY_DECISIONS.exists()
        and count_jsonl(STAGE10_POLICY_DECISIONS) > 0
    )

    stage9_v5_5_route_ready = (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
        and v5_2_harmful_leakage_replay_ready
        and v5_2_safe_dense_gate_ready
        and v5_2_dense_compression_loss_ready
        and v5_3_dense_token_set_ready
        and v5_3_topk_risk_veto_ready
        and v5_3_positive_cluster_ready
        and v5_3_failure_modes_ready
        and v5_4_safe_positive_ready
        and v5_4_rwise_alignment_ready
        and v5_4_veto_preserving_ready
        and v5_5_beneficial_visibility_ready
        and v5_5_front_vs_bev_ready
        and v5_5_multicam_probe_ready
    )
    stage12_6_route_ready = (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
        and stage10_16_split_robustness_ready
        and stage10_17_ablation_baseline_ready
        and stage10_18_paper_consolidation_ready
        and stage11_0_learning_readiness_ready
        and stage11_1_policy_distillation_ready
        and stage12_1_risk_coverage_ready
        and stage12_2_method_formalization_ready
        and stage12_3_i2pnet_preflight_ready
        and stage12_4_second_downstream_preflight_ready
        and stage12_5_statistical_reliability_ready
        and stage12_6_cvpr_package_ready
    )

    if stage12_6_route_ready and stage18d_generalization_ready:
        current_stage = "stage18d_controlled_simulated_update_selection_completed"
        state_marker = "write_stage18d_controlled_simulated_update_selection_as_extension_without_main_table_merge"
    elif stage12_6_route_ready and stage18c_generalization_ready:
        current_stage = "stage18c_generalization_closure_blocker_audit_completed"
        state_marker = str(
            stage18c_generalization_closure.get("status_note")
            or "repair_mv2d_runtime_or_accept_downstream2_blocker_then_continue_i2pnet_semantics_repair"
        )
    elif stage12_6_route_ready and stage18b_reviewer_risk_ready:
        current_stage = "stage18b_cvpr_reviewer_risk_reduction_completed"
        state_marker = "write_stage18b_reviewer_risk_reduction_into_main_figures_and_supplement_without_policy_change"
    elif stage12_6_route_ready and stage18a_cvpr_closure_ready:
        current_stage = "stage18a_cvpr_reviewer_risk_closure_completed"
        state_marker = "write_stage18a_closure_into_cvpr_manuscript_and_supplement_without_policy_change"
    elif stage12_6_route_ready and stage17_acceptance_field_ready:
        current_stage = "stage17_acceptance_field_audit_completed"
        state_marker = "keep_bounded_controller_mainline_or_redesign_deep_field_before_any_paper_replacement"
    elif stage12_6_route_ready and stage16_2_freedom_ready:
        current_stage = "stage16_2_freedom_identifiability_audit_completed"
        state_marker = str(
            stage16_2_freedom.get("status_note")
            or "route_stage16_2_verdict_to_paper_claim_boundary_without_policy_merge"
        )
    elif stage12_6_route_ready and stage16_final_audit_ready:
        current_stage = "stage16_observable_manifold_smoke_completed"
        state_marker = str(
            stage16_final.get("status_note")
            or "scale_stage16_strict_complement_build_or_keep_stage16_as_smoke_boundary"
        )
    elif stage12_6_route_ready and stage15_ssl_extension_ready:
        current_stage = (
            "stage15_1_full_scale_ssl_baseline_preserving_audit_completed"
            if str(stage14_manifest_stats.get("manifest_scope") or "") == "full"
            else "stage15_ssl_baseline_preserving_extension_audit_smoke_completed"
        )
        state_marker = str(
            stage15_ssl_extension.get("status_note")
            or "freeze_stage15_1_full_ssl_audit_result_or_keep_ssl_as_representation_boundary"
        )
    elif stage12_6_route_ready and stage14_ssl_representation_ready:
        current_stage = "stage14_ssl_risk_representation_smoke_completed"
        state_marker = str(
            stage14_ssl_audit.get("status_note")
            or "run_stage15_label_based_offline_audit_without_policy_merge"
        )
    elif stage12_6_route_ready and stage14_ssl_manifest_ready:
        current_stage = "stage14_ssl_manifest_leakage_audit_ready"
        state_marker = str(
            stage14_ssl_manifest.get("status_note")
            or "train_stage14_ssl_encoder_on_manifest_smoke_then_full"
        )
    elif stage12_6_route_ready and stage13_5_rule_freeze_ready:
        current_stage = "stage13_5_calibguard_rule_baseline_frozen_for_ssl"
        state_marker = str(
            stage13_5_rule_freeze.get("status_note")
            or "build_stage14_ssl_manifest_with_leakage_audit_before_training"
        )
    elif stage12_6_route_ready and stage13_generalization_completed:
        current_stage = "stage13_i2pnet_and_second_downstream_generalization_completed"
        state_marker = str(
            stage13_generalization.get("status_note")
            or "write_cvpr_manuscript_with_supported_generalization_addendum"
        )
    elif stage12_6_route_ready and stage13_generalization_blocked:
        current_stage = "stage13_i2pnet_and_second_downstream_generalization_blocked"
        state_marker = str(
            stage13_generalization.get("status_note")
            or "execute_i2pnet_frozen_policy_transfer_without_threshold_changes"
        )
    elif stage12_6_route_ready:
        current_stage = "stage12_6_cvpr_enhancement_package_completed"
        state_marker = str(
            stage12_6_cvpr_package.get("status_note")
            or "write_cvpr_manuscript_around_stage12_package_or_materialize_blocked_generalization_axes"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
        and stage10_16_split_robustness_ready
        and stage10_17_ablation_baseline_ready
        and stage10_18_paper_consolidation_ready
        and stage11_0_learning_readiness_ready
        and stage11_1_policy_distillation_ready
    ):
        current_stage = "stage11_1_learned_surrogate_policy_distillation_completed"
        state_marker = str(
            stage11_1_policy_distillation.get("status_note")
            or "write_stage11_1_distillation_as_structural_validation_without_accept_expansion"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
        and stage10_16_split_robustness_ready
        and stage10_17_ablation_baseline_ready
        and stage10_18_paper_consolidation_ready
        and stage11_0_learning_readiness_ready
    ):
        current_stage = "stage11_0_learning_readiness_and_oof_risk_decomposition_completed"
        state_marker = str(
            stage11_0_learning_readiness.get("status_note")
            or "hold_stage10_18_main_result_and_do_not_start_learned_accept_extension"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
        and stage10_16_split_robustness_ready
        and stage10_17_ablation_baseline_ready
        and stage10_18_paper_consolidation_ready
    ):
        current_stage = "stage10_18_paper_table_consolidation_completed"
        state_marker = str(
            stage10_18_paper_consolidation.get("status_note")
            or "stage11_0_learning_readiness_and_oof_risk_decomposition_optional"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
        and stage10_16_split_robustness_ready
        and stage10_17_ablation_baseline_ready
    ):
        current_stage = "stage10_17_paper_ablation_and_baseline_package_completed"
        state_marker = str(
            stage10_17_ablation_baseline.get("status_note")
            or "stage10_18_paper_table_consolidation"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
        and stage10_16_split_robustness_ready
    ):
        current_stage = "stage10_16_full_split_robustness_package_completed"
        state_marker = str(
            stage10_16_split_robustness.get("status_note")
            or "stage10_17_paper_ablation_and_baseline_package"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
        and stage10_15a_evidence_design_ready
    ):
        current_stage = "stage10_15a_secondary_risk_and_front_tail_evidence_design_completed"
        state_marker = "stage10_16_full_split_robustness_package"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
        and stage10_14_recovery_evidence_ready
    ):
        current_stage = "stage10_14_recovery_evidence_redesign_completed"
        state_marker = str(
            stage10_14_recovery_evidence.get("status_note")
            or "stage10_15a_secondary_risk_and_front_tail_evidence_design"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
        and stage10_13_full_defer_taxonomy_ready
    ):
        current_stage = "stage10_13_full_defer_taxonomy_completed"
        state_marker = str(
            stage10_13_full_defer_taxonomy.get("status_note")
            or "redesign_stage10_14_recovery_evidence_before_accept_expansion"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_12_full_transfer_ready
    ):
        current_stage = "stage10_12_full_68298_frozen_transfer_completed"
        state_marker = "interpret_stage10_12_full_transfer_result_without_rule_changes"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_11_full_run_ready
    ):
        current_stage = "stage10_11_full_run_readiness_completed"
        state_marker = "run_stage10_12_full_68298_frozen_transfer_without_rule_changes"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
        and stage10_11_attempted
        and not stage10_11_full_run_ready
    ):
        current_stage = "stage10_11_full_run_readiness_blocked"
        state_marker = str(
            stage10_11_full_run_readiness.get("status_note")
            or "free_E_drive_before_stage10_12_full_transfer"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
        and stage10_10_ready
    ):
        current_stage = "stage10_10_paper_table_and_defer_cost_interpretation_completed"
        state_marker = "run_stage10_11_full_run_readiness_before_full_frozen_transfer"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_controlled_wider_complete
    ):
        current_stage = "stage10_9_controlled_wider_validation_completed"
        state_marker = "run_stage10_10_paper_table_and_defer_cost_interpretation"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_stratified_smoke_ready
    ):
        current_stage = "stage10_9_controlled_wider_validation_new_slice_smoke_ready"
        state_marker = "run_full_2000_controlled_wider_validation_without_rule_changes"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_manifest_ready
    ):
        current_stage = "stage10_9_controlled_wider_manifest_ready"
        state_marker = "materialize_stage10_9_evidence_chain_for_manifest_without_rule_changes"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
        and stage10_9_preflight_ready
    ):
        current_stage = "stage10_9_controlled_wider_validation_preflight_ready"
        state_marker = "materialize_new_controlled_wider_slice_evidence_without_rule_changes"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
        and stage10_8_ready
    ):
        current_stage = "stage10_8_final_policy_table_freeze_completed"
        state_marker = "run_stage10_9_controlled_wider_validation_without_rule_changes"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
        and stage10_7_ready
    ):
        current_stage = "stage10_7_quality_bucket_prewriteback_trigger_audit_completed"
        state_marker = "limit_quality_bucket_to_audit_or_high_confidence_subset_before_stage10_8"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
        and stage10_6_ready
    ):
        current_stage = "stage10_6_quality_split_and_targeted_veto_probe_completed"
        state_marker = "confirm_stage10_6_quality_bucket_without_label_oracle_before_full_scale"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
        and stage10_5_ready
    ):
        current_stage = "stage10_5_residual_contamination_diagnosis_completed"
        state_marker = str(
            stage10_5_status_note.get("status_note")
            or "split_quality_candidate_and_add_targeted_narrow_veto_probe_before_any_new_positive_accept"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
        and stage10_4_ready
    ):
        current_stage = "stage10_4_prewriteback_rule_candidate_first_pass_completed"
        state_marker = "diagnose_stage10_4_remaining_harmful_and_no_risk_before_full_scale"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
        and stage10_3_rule_rewrite_ready
    ):
        current_stage = "stage10_3_r_aware_secondary_risk_defer_gate_completed"
        state_marker = "define_prewriteback_secondary_risk_signal_and_refine_captured_risk_veto"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
        and stage10_2_failure_type_diagnosis_ready
    ):
        current_stage = "stage10_2_failure_type_diagnosis_completed"
        state_marker = str(
            stage10_2_next_design.get("design_judgment")
            or "rewrite_positive_with_secondary_risk_defer_and_r_aware_split"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_expansion_ready
    ):
        current_stage = "stage10_1_ordinary_1950_multicam_expansion_diagnosed"
        state_marker = str(
            stage10_1_multicam_expansion_report.get("state_marker")
            or "diagnose_failure_types_before_any_threshold_or_learning_change"
        )
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_visibility_guided_probe_ready
    ):
        current_stage = "stage10_1_ordinary_1950_visibility_probe_ready"
        state_marker = "audit_stage10_1_ordinary_1950_multicam_expansion"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_semantic_cache_quality_ready
    ):
        current_stage = "stage10_1_ordinary_1950_semantic_cache_quality_ready"
        state_marker = "audit_stage10_1_ordinary_1950_visibility_guided_probe"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
        and stage10_1_multicam_semantic_cache_ready
    ):
        current_stage = "stage10_1_ordinary_1950_multicam_semantic_cache_ready"
        state_marker = "audit_stage10_1_ordinary_1950_multicam_semantic_cache_quality"
    elif (
        stage9_v5_5_route_ready
        and v6_1_plus_robustness_ready
        and stage10_small_scope_analysis_ready
    ):
        current_stage = "stage10_small_scope_prototype_analysis_ready"
        state_marker = str(
            stage10_small_scope_analysis_report.get("recorded_status")
            or stage10_small_scope_analysis_report.get("next_allowed_step")
            or "ordinary_1950_multicam_coverage_expansion_feasibility"
        )
    elif stage9_v5_5_route_ready and v6_1_plus_robustness_ready and stage10_small_scope_ready:
        current_stage = "stage10_small_scope_prototype_ready"
        state_marker = str(
            stage10_small_scope_report.get("recorded_status")
            or stage10_small_scope_report.get("next_allowed_step")
            or "small_scope_prototype_analysis_only"
        )
    elif stage9_v5_5_route_ready and v6_1_plus_robustness_ready:
        current_stage = "stage9_v6_1_plus_cvpr_robustness_complete"
        state_marker = str(
            v6_1_plus_robustness_report.get("stage10_status_note")
            or "stage10_small_scope_prototype_on_v6_coverage_only_with_threshold_retention_caveat"
        )
    elif stage9_v5_5_route_ready and v6_1_veto_preserving_gate_ready:
        current_stage = "stage9_v6_1_veto_preserving_multicam_gate_complete"
        state_marker = str(
            v6_1_veto_preserving_gate_report.get("state_marker")
            or "stage10_small_scope_prototype_on_v6_coverage_only"
        )
    elif stage9_v5_5_route_ready and v6_camerawise_risk_veto_ready:
        current_stage = "stage9_v6_top_ranked_contamination_diagnosed"
        state_marker = str(
            v6_camerawise_risk_veto_audit.get("state_marker")
            or "stage9_v6_1_camera_agreement_and_veto_preserving_multicam_gate"
        )
    elif stage9_v5_5_route_ready and v6_camera_agreement_density_ready:
        current_stage = "stage9_v6_camera_agreement_and_density_audited"
        state_marker = "audit_stage9_v6_camerawise_risk_veto"
    elif stage9_v5_5_route_ready and v6_contamination_inspection_ready:
        current_stage = "stage9_v6_multicam_gate_contamination_inspected"
        state_marker = "audit_stage9_v6_camera_agreement_and_density_normalization"
    elif stage9_v5_5_route_ready and v6_visibility_guided_dense_probe_ready:
        current_stage = "stage9_v6_visibility_guided_dense_correspondence_probe_complete"
        state_marker = str(
            v6_visibility_guided_dense_probe.get("state_marker")
            or "do_not_start_stage10_diagnose_top_ranked_harmful_and_no_risk_inside_v6_multicam_subcluster"
        )
    elif stage9_v5_5_route_ready and v6_multicam_semantic_cache_quality_ready:
        current_stage = "stage9_v6_multicam_semantic_cache_quality_ready"
        state_marker = "audit_stage9_v6_visibility_guided_dense_correspondence_probe"
    elif stage9_v5_5_route_ready and v6_multicam_semantic_cache_ready:
        current_stage = "stage9_v6_multicam_semantic_cache_minimum_loop_ready"
        state_marker = "audit_stage9_v6_multicam_semantic_cache_quality"
    elif stage9_v5_5_route_ready:
        current_stage = "stage9_v5_5_beneficial_visibility_attribution_complete"
        state_marker = str(
            v5_5_multicam_visibility_probe.get("state_marker")
            or "stage9_v6_multicam_semantic_cache_and_visibility_guided_dense_probe"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
        and v5_2_harmful_leakage_replay_ready
        and v5_2_safe_dense_gate_ready
        and v5_2_dense_compression_loss_ready
        and v5_3_dense_token_set_ready
        and v5_3_topk_risk_veto_ready
        and v5_3_positive_cluster_ready
        and v5_3_failure_modes_ready
        and v5_4_safe_positive_ready
        and v5_4_rwise_alignment_ready
        and v5_4_veto_preserving_ready
    ):
        current_stage = "stage9_v5_4_safe_positive_token_scoring_complete"
        state_marker = str(
            v5_4_veto_preserving_audit.get("state_marker")
            or "inspect_stage9_v5_5_beneficial_visibility_attribution"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
        and v5_2_harmful_leakage_replay_ready
        and v5_2_safe_dense_gate_ready
        and v5_2_dense_compression_loss_ready
        and v5_3_dense_token_set_ready
        and v5_3_topk_risk_veto_ready
        and v5_3_positive_cluster_ready
        and v5_3_failure_modes_ready
    ):
        current_stage = "stage9_v5_3_token_set_aggregator_first_round_complete"
        state_marker = str(
            v5_3_failure_modes_inspection.get("state_marker")
            or "stage9_v5_3_token_scoring_revision_or_deepsets_feasibility"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
        and v5_2_harmful_leakage_replay_ready
        and v5_2_safe_dense_gate_ready
        and v5_2_dense_compression_loss_ready
    ):
        current_stage = "stage9_v5_2_dense_compression_loss_inspected"
        state_marker = str(
            v5_2_dense_compression_loss_inspection.get("state_marker")
            or "stage9_v5_3_dense_token_set_aggregator_feasibility"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
        and v5_2_harmful_leakage_replay_ready
        and v5_2_safe_dense_gate_ready
    ):
        current_stage = "stage9_v5_2_safe_dense_gate_ready_pending_compression_loss_inspection"
        state_marker = str(
            v5_2_safe_dense_gate_audit.get("state_marker")
            or v5_2_dense_correspondence_audit.get("state_marker")
            or "inspect_dense_compression_loss_before_token_set_aggregator"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
        and v5_2_harmful_leakage_replay_ready
    ):
        current_stage = "stage9_v5_2_harmful_leakage_replayed_pending_safe_gate"
        state_marker = "audit_stage9_v5_2_safe_dense_gate"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
        and v5_2_dense_correspondence_audit_ready
    ):
        current_stage = "stage9_v5_2_dense_correspondence_audited_pending_replay"
        state_marker = str(v5_2_dense_correspondence_audit.get("state_marker") or "inspect_stage9_v5_2_harmful_leakage_replay")
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
        and v5_2_dense_correspondence_cache_ready
    ):
        current_stage = "stage9_v5_2_dense_correspondence_cache_ready_pending_audit"
        state_marker = "audit_stage9_v5_2_dense_correspondence_alignment"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
        and v5_1_local_alignment_audit_ready
    ):
        current_stage = "stage9_v5_1_local_alignment_and_harm_suppression_audited"
        state_marker = str(
            v5_1_local_alignment_audit.get("state_marker")
            or "stage9_v5_2_dense_current_candidate_correspondence"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
        and v5_1_local_alignment_cache_ready
    ):
        current_stage = "stage9_v5_1_local_alignment_feature_cache_ready_pending_audit"
        state_marker = "audit_stage9_v5_1_local_alignment_and_harm_suppression"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
        and v5_full_sensor_harmful_leakage_inspected
    ):
        current_stage = "stage9_v5_full_sensor_harmful_leakage_inspected"
        state_marker = "generate_stage9_v5_1_local_alignment_feature_cache"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
        and v5_full_sensor_positive_cluster_inspected
    ):
        current_stage = "stage9_v5_full_sensor_positive_cluster_inspected"
        state_marker = str(
            v5_full_sensor_positive_cluster_inspection.get("state_marker")
            or "inspect_stage9_v5_full_sensor_harmful_leakage"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
        and v5_full_sensor_audit_ready
    ):
        current_stage = "stage9_v5_full_sensor_pairwise_evidence_audited"
        state_marker = str(
            v5_full_sensor_audit.get("state_marker")
            or "inspect_stage9_v5_full_sensor_positive_clusters"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
        and v5_full_sensor_cache_ready
    ):
        current_stage = "stage9_v5_full_sensor_feature_cache_ready_pending_audit"
        state_marker = "audit_stage9_v5_full_sensor_pairwise_evidence"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
        and v4_3d_positive_cluster_inspected
    ):
        current_stage = "stage9_v4_3d_positive_cluster_inspected"
        state_marker = str(
            v4_3d_positive_cluster_inspection.get("state_marker")
            or "stage9_v5_full_sensor_prewrite_evidence_feasibility"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_occupancy_ready
    ):
        current_stage = "stage9_v4_multisweep_3d_occupancy_evidence_audited"
        state_marker = str(
            v4_3d_occupancy_audit.get("state_marker")
            or "inspect_stage9_v4_3d_positive_clusters"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
        and v4_3d_evidence_ready
    ):
        current_stage = "stage9_v4_multisweep_3d_occupancy_evidence_ready_pending_audit"
        state_marker = "audit_stage9_v4_multisweep_3d_occupancy_evidence"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
        and v3_raw_positive_cluster_inspected
    ):
        current_stage = "stage9_v3_1_raw_positive_cluster_inspected"
        state_marker = str(
            v3_raw_positive_cluster_inspection.get("state_marker")
            or "stage9_v4_multisweep_3d_occupancy_evidence_feasibility"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_geometric_ready
    ):
        current_stage = "stage9_v3_1_raw_geometric_evidence_audited"
        state_marker = str(
            v3_raw_geometric_audit.get("state_marker")
            or "inspect_raw_geometric_positive_clusters_before_true_extrinsic_resampling"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
        and v3_raw_evidence_ready
    ):
        current_stage = "stage9_v3_1_raw_geometric_evidence_ready_pending_audit"
        state_marker = "audit_stage9_v3_raw_geometric_evidence"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
        and v3_geometric_feasibility_ready
    ):
        current_stage = "stage9_v3_r_aware_geometric_evidence_feasibility_audited"
        state_marker = str(
            v3_geometric_feasibility_audit.get("state_marker")
            or "generate_richer_stage9_v3_raw_geometric_evidence_before_stage10"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
        and rwise_alignment_ready
    ):
        current_stage = "stage9_rwise_evidence_alignment_audited"
        state_marker = "stage9_v3_r_aware_geometric_evidence_feasibility"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
        and longer_window_ready
    ):
        current_stage = "stage9_longer_window_temporal_accumulation_audited"
        state_marker = "audit_stage9_rwise_evidence_alignment"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
        and positive_interface_frozen
    ):
        current_stage = "stage9_repaired_positive_interface_frozen"
        state_marker = str(freeze_audit.get("state_marker") or STAGE9_FROZEN_STATE)
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
        and score_compression_repaired
    ):
        current_stage = "stage9_repaired_positive_interface_ready"
        state_marker = str(
            (score_compression_audit.get("target_readiness") or {}).get("state_marker")
            or "freeze_stage9_repaired_positive_interface"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
        and score_compression_ready
    ):
        current_stage = "stage9_score_compression_observable_beneficial_audit_ready"
        state_marker = str(
            (score_compression_audit.get("target_readiness") or {}).get("state_marker")
            or "repair_score_compression_and_temporal_conflict"
        )
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
        and beneficial_rescue_ready
    ):
        current_stage = "stage9_v2_beneficial_rescue_audit_ready"
        state_marker = "audit_stage9_score_compression_and_observable_beneficial"
    elif (
        stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
        and stage9_audit_ready
        and needs_beneficial_rescue
    ):
        current_stage = "stage9_v2_beneficial_rescue_pending_audit"
        state_marker = "audit_stage9_beneficial_rescue_signal"
    elif stage8_ready and stage8_clean and stage7_ready and stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready and stage9_audit_ready:
        current_stage = "stage9_v2_paired_semantic_temporal_fusion_ready"
        state_marker = stage9_state_marker
    elif stage8_ready and stage8_clean and stage7_ready and stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready:
        current_stage = "stage9_v2_evidence_ready_pending_audit"
        state_marker = "audit_stage9_paired_semantic_temporal_fusion"
    elif stage7_ready and stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready:
        current_stage = "stage9_semantic_temporal_stage8_pending_freeze_audit"
        state_marker = "freeze_stage8_temporal_window"
    elif stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready:
        current_stage = "stage9_semantic_temporal_stage7_pending_freeze_audit"
        state_marker = "freeze_stage7_semantic_regions"
    elif ordinary_ready and smoke_ready:
        current_stage = "stage9_semantic_temporal_ordinary_2048_ready_pending_quality_audit"
        state_marker = "refresh_semantic_quality_audit"
    elif smoke_ready:
        current_stage = "stage9_v2_smoke_ready"
        state_marker = "run_stage9_v2_ordinary_2048"
    elif smoke_rows > 0:
        current_stage = "stage9_v2_smoke_ready_pending_audit"
        state_marker = "audit_stage9_paired_semantic_temporal_fusion"
    elif temporal_ready:
        current_stage = "temporal_window_ready_pending_stage9_v2_evidence"
        state_marker = "build_stage9_paired_semantic_temporal_fusion_smoke"
    else:
        current_stage = "semantic_temporal_route_not_ready"
        state_marker = "repair_temporal_window_or_stage9_v2_inputs"

    failures: list[str] = []
    if not docs["ready"]:
        failures.append("active docs are not clean or complete")
    if not code["ready"]:
        failures.append("required code entries are missing")
    if not temporal_ready:
        failures.append("temporal window evidence is not ready")
    if not smoke_ready:
        failures.append("Stage 9 v2 smoke evidence is not fully audited")
    if not ordinary_ready:
        failures.append("Stage 9 v2 ordinary 2048 evidence is not fully audited")
    if not stage9_audit_ready:
        failures.append("Stage 9 v2 separability audit is not ready")
    if stage9_audit_ready and needs_beneficial_rescue and not beneficial_rescue_ready:
        failures.append("Stage 9 v2 beneficial rescue audit is not ready")
    if stage9_audit_ready and needs_beneficial_rescue and beneficial_rescue_ready and not score_compression_ready:
        failures.append("Stage 9 v2 score compression and observable beneficial audit is not ready")
    if score_compression_ready and score_compression_repaired and not positive_interface_frozen:
        failures.append("Stage 9 repaired positive interface freeze audit is not ready")
    if positive_interface_frozen and not longer_window_ready:
        failures.append("Stage 9 longer-window temporal accumulation audit is not ready")
    if longer_window_ready and not rwise_alignment_ready:
        failures.append("Stage 9 R-wise evidence alignment audit is not ready")
    if rwise_alignment_ready and not v3_geometric_feasibility_ready:
        failures.append("Stage 9 v3 R-aware geometric evidence feasibility audit is not ready")
    if v3_geometric_feasibility_ready and not v3_raw_evidence_ready:
        failures.append("Stage 9 v3.1 raw geometric evidence is not ready")
    if v3_raw_evidence_ready and not v3_raw_geometric_ready:
        failures.append("Stage 9 v3.1 raw geometric evidence audit is not ready")
    if v3_raw_geometric_ready and not v3_raw_positive_cluster_inspected:
        failures.append("Stage 9 v3.1 raw positive cluster inspection is not ready")
    if v3_raw_positive_cluster_inspected and not v4_3d_evidence_ready:
        failures.append("Stage 9 v4 multi-sweep 3D occupancy evidence is not ready")
    if v4_3d_evidence_ready and not v4_3d_occupancy_ready:
        failures.append("Stage 9 v4 multi-sweep 3D occupancy audit is not ready")
    if v4_3d_occupancy_ready and not v4_3d_positive_cluster_inspected:
        failures.append("Stage 9 v4 3D positive cluster inspection is not ready")
    if v4_3d_positive_cluster_inspected and not v5_full_sensor_cache_ready:
        failures.append("Stage 9 v5 full-sensor feature cache is not ready")
    if v5_full_sensor_cache_ready and not v5_full_sensor_audit_ready:
        failures.append("Stage 9 v5 full-sensor pairwise evidence audit is not ready")
    if v5_full_sensor_audit_ready and not v5_full_sensor_positive_cluster_inspected:
        failures.append("Stage 9 v5 full-sensor positive cluster inspection is not ready")
    if v5_full_sensor_positive_cluster_inspected and not v5_full_sensor_harmful_leakage_inspected:
        failures.append("Stage 9 v5 full-sensor harmful leakage inspection is not ready")
    if v5_full_sensor_harmful_leakage_inspected and not v5_1_local_alignment_cache_ready:
        failures.append("Stage 9 v5.1 local alignment feature cache is not ready")
    if v5_1_local_alignment_cache_ready and not v5_1_local_alignment_audit_ready:
        failures.append("Stage 9 v5.1 local alignment and harm suppression audit is not ready")
    if v5_1_local_alignment_audit_ready and not v5_2_dense_correspondence_cache_ready:
        failures.append("Stage 9 v5.2 dense correspondence cache is not ready")
    if v5_2_dense_correspondence_cache_ready and not v5_2_dense_correspondence_audit_ready:
        failures.append("Stage 9 v5.2 dense correspondence alignment audit is not ready")
    if v5_2_dense_correspondence_audit_ready and not v5_2_harmful_leakage_replay_ready:
        failures.append("Stage 9 v5.2 harmful leakage replay is not ready")
    if v5_2_harmful_leakage_replay_ready and not v5_2_safe_dense_gate_ready:
        failures.append("Stage 9 v5.2 safe dense gate audit is not ready")
    if v5_2_safe_dense_gate_ready and not v5_2_dense_compression_loss_ready:
        failures.append("Stage 9 v5.2 dense compression loss inspection is not ready")
    if v5_2_dense_compression_loss_ready and not v5_3_dense_token_set_ready:
        failures.append("Stage 9 v5.3 dense token-set dataset is not ready")
    if v5_3_dense_token_set_ready and not v5_3_topk_risk_veto_ready:
        failures.append("Stage 9 v5.3 top-k risk veto audit is not ready")
    if v5_3_topk_risk_veto_ready and not v5_3_positive_cluster_ready:
        failures.append("Stage 9 v5.3 positive cluster audit is not ready")
    if v5_3_positive_cluster_ready and not v5_3_failure_modes_ready:
        failures.append("Stage 9 v5.3 gate failure-mode inspection is not ready")
    if v5_3_failure_modes_ready and not v5_4_safe_positive_ready:
        failures.append("Stage 9 v5.4 safe-positive token scoring audit is not ready")
    if v5_4_safe_positive_ready and not v5_4_rwise_alignment_ready:
        failures.append("Stage 9 v5.4 R-wise token alignment inspection is not ready")
    if v5_4_rwise_alignment_ready and not v5_4_veto_preserving_ready:
        failures.append("Stage 9 v5.4 veto-preserving gate audit is not ready")
    if v5_4_veto_preserving_ready and not v5_5_beneficial_visibility_ready:
        failures.append("Stage 9 v5.5 beneficial visibility attribution is not ready")
    if v5_5_beneficial_visibility_ready and not v5_5_front_vs_bev_ready:
        failures.append("Stage 9 v5.5 front-vs-BEV visibility gap audit is not ready")
    if v5_5_front_vs_bev_ready and not v5_5_multicam_probe_ready:
        failures.append("Stage 9 v5.5 multicam visibility probe is not ready")
    if v5_5_multicam_probe_ready and not v6_multicam_semantic_cache_ready:
        failures.append("Stage 9 v6 multicam semantic cache minimum loop is not ready")
    if v6_multicam_semantic_cache_ready and not v6_multicam_semantic_cache_quality_ready:
        failures.append("Stage 9 v6 multicam semantic cache quality audit is not ready")
    if v6_multicam_semantic_cache_quality_ready and not v6_visibility_guided_dense_probe_ready:
        failures.append("Stage 9 v6 visibility-guided dense correspondence probe is not ready")
    if v6_visibility_guided_dense_probe_ready and not v6_contamination_inspection_ready:
        failures.append("Stage 9 v6 multicam gate contamination inspection is not ready")
    if v6_contamination_inspection_ready and not v6_camera_agreement_density_ready:
        failures.append("Stage 9 v6 camera agreement and density audit is not ready")
    if v6_camera_agreement_density_ready and not v6_camerawise_risk_veto_ready:
        failures.append("Stage 9 v6 camera-wise risk veto audit is not ready")
    if v6_camerawise_risk_veto_ready and not v6_1_veto_preserving_gate_ready:
        failures.append("Stage 9 v6.1 veto-preserving multicam gate report is not ready")
    if v6_1_veto_preserving_gate_ready and not v6_1_plus_robustness_ready:
        failures.append("Stage 9 v6.1+ CVPR robustness report is not ready")
    if v6_1_plus_robustness_ready and not stage10_small_scope_ready:
        failures.append("Stage 10 small-scope v6 prototype report is not ready")
    if stage10_small_scope_ready and not stage10_small_scope_analysis_ready:
        failures.append("Stage 10 small-scope v6 prototype boundary analysis is not ready")
    if stage10_small_scope_analysis_ready and not stage10_1_multicam_semantic_cache_ready:
        failures.append("Stage 10.1 ordinary 1,950 multicam semantic cache is not ready")
    if stage10_1_multicam_semantic_cache_ready and not stage10_1_multicam_semantic_cache_quality_ready:
        failures.append("Stage 10.1 ordinary 1,950 multicam semantic cache quality audit is not ready")
    if stage10_1_multicam_semantic_cache_quality_ready and not stage10_1_visibility_guided_probe_ready:
        failures.append("Stage 10.1 ordinary 1,950 visibility-guided dense probe is not ready")
    if stage10_1_visibility_guided_probe_ready and not stage10_1_multicam_expansion_ready:
        failures.append("Stage 10.1 ordinary 1,950 multicam expansion audit is not ready")
    if stage10_1_multicam_expansion_ready and not stage10_2_failure_type_diagnosis_ready:
        failures.append("Stage 10.2 failure-type diagnosis is not ready")
    if stage10_2_failure_type_diagnosis_ready and not stage10_3_rule_rewrite_ready:
        failures.append("Stage 10.3 R-aware secondary-risk defer gate is not ready")
    if stage10_3_rule_rewrite_ready and not stage10_4_ready:
        failures.append("Stage 10.4 prewriteback secondary-risk and narrow veto audit is not ready")
    if stage10_4_ready and not stage10_5_ready:
        failures.append("Stage 10.5 residual contamination diagnosis is not ready")
    if stage10_5_ready and not stage10_6_ready:
        failures.append("Stage 10.6 quality split and targeted veto probe is not ready")
    if stage10_6_ready and not stage10_7_ready:
        failures.append("Stage 10.7 quality bucket prewriteback trigger audit is not ready")
    if stage10_7_ready and not stage10_8_ready:
        failures.append("Stage 10.8 final policy table freeze is not ready")
    if stage10_8_ready and not stage10_9_preflight_ready and not stage10_9_controlled_wider_complete:
        failures.append("Stage 10.9 frozen-policy transfer preflight is not ready")
    if stage10_9_controlled_wider_complete and not stage10_10_ready:
        failures.append("Stage 10.10 paper table and defer-cost interpretation is not ready")
    if stage10_10_ready and not stage10_11_full_run_ready and not stage10_12_full_transfer_ready:
        failures.append("Stage 10.11 full-run readiness is not ready")
    if stage10_11_full_run_ready and not stage10_12_full_transfer_ready:
        failures.append("Stage 10.12 full 68,298 frozen transfer is not ready")
    if stage10_12_full_transfer_ready and not stage10_13_full_defer_taxonomy_ready:
        failures.append("Stage 10.13 full defer taxonomy is not ready")
    if stage10_13_full_defer_taxonomy_ready and not stage10_14_recovery_evidence_ready:
        failures.append("Stage 10.14 recovery evidence redesign audit is not ready")
    if (
        stage10_14_recovery_evidence_ready
        and STAGE10_15A_EVIDENCE_DESIGN_REPORT.exists()
        and not stage10_15a_evidence_design_ready
    ):
        failures.append("Stage 10.15A evidence design audit is not ready")
    if (
        stage10_15a_evidence_design_ready
        and STAGE10_16_FULL_SPLIT_ROBUSTNESS_REPORT.exists()
        and not stage10_16_split_robustness_ready
    ):
        failures.append("Stage 10.16 full split robustness package is not ready")
    if (
        stage10_16_split_robustness_ready
        and STAGE10_17_PAPER_ABLATION_BASELINE_REPORT.exists()
        and not stage10_17_ablation_baseline_ready
    ):
        failures.append("Stage 10.17 paper ablation and baseline package is not ready")
    if (
        stage10_17_ablation_baseline_ready
        and STAGE10_18_PAPER_TABLE_CONSOLIDATION_REPORT.exists()
        and not stage10_18_paper_consolidation_ready
    ):
        failures.append("Stage 10.18 paper table consolidation is not ready")
    if not quality_ready:
        failures.append("semantic segmentation quality audit is not ready")
    if not stage6_ready:
        failures.append("Stage 6 pre-writeback boundary audit is not ready")
    if not stage7_ready:
        failures.append("Stage 7 semantic region freeze audit is not ready")
    if not stage8_ready:
        failures.append("Stage 8 temporal window freeze audit is not ready")
    if not stage8_clean:
        failures.append("Stage 8 route text cleanliness audit is not ready")

    ready = not failures
    state = {
        "schema_version": "calibguard.stage13_generalization_route_state.v1",
        "ready": ready,
        "current_stage": current_stage,
        "state_marker": state_marker,
        "active_mainline": (
            "The full 332/0/0 R0-safe accept result stays frozen as CalibGuard-Rule. "
            "Stage 13 remains a blocked generalization addendum when present, while "
            "Stage 14/15/16 may run as parallel learning or observable-manifold audits "
            "under the same safety contract. None of these side routes changes the main "
            "policy table."
        ),
        "docs": docs,
        "code": code,
        "temporal_window": {
            "path": rel(TEMPORAL_WINDOW_READINESS),
            "ready": temporal_ready,
            "window_radius_summary": temporal.get("window_radius_summary"),
            "state_marker": temporal.get("state_marker"),
        },
        "smoke_evidence": {
            "evidence": rel(SMOKE_EVIDENCE),
            "report": rel(SMOKE_REPORT),
            "stage9_v2_audit": rel(STAGE9_V2_AUDIT),
            "rows_written": smoke_rows,
            "evidence_rows": count_jsonl(SMOKE_EVIDENCE),
            "report_ready": bool(smoke_report.get("ready")),
            "audit_ready": smoke_audit_ready,
            "feature_separability": (stage9_v2_audit.get("feature_separability_table") or {}).get("smoke"),
        },
        "ordinary_evidence": {
            "evidence": rel(ORDINARY_EVIDENCE),
            "report": rel(ORDINARY_REPORT),
            "stage9_v2_audit": rel(STAGE9_V2_AUDIT),
            "rows_written": ordinary_rows,
            "evidence_rows": count_jsonl(ORDINARY_EVIDENCE),
            "report_ready": bool(ordinary_report.get("ready")),
            "audit_ready": ordinary_audit_ready,
            "feature_separability": (stage9_v2_audit.get("feature_separability_table") or {}).get("ordinary_2048"),
        },
        "stage9_v2_audit": {
            "audit": rel(STAGE9_V2_AUDIT),
            "ready": stage9_audit_ready,
            "state_marker": stage9_v2_audit.get("state_marker"),
        },
        "beneficial_rescue_audit": {
            "audit": rel(BENEFICIAL_RESCUE_AUDIT),
            "ready": beneficial_rescue_ready,
            "state_marker": (beneficial_rescue_audit.get("target_readiness") or {}).get("state_marker"),
            "first_harmful_rank": (beneficial_rescue_audit.get("ranking_summary") or {}).get("first_harmful_rank"),
            "beneficial_before_first_harmful": (beneficial_rescue_audit.get("ranking_summary") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "top20_deferred_beneficial_failures": (
                (beneficial_rescue_audit.get("audit_groups") or {})
                .get("top20_deferred_beneficial_after_first_harmful", {})
                .get("failure_type_counts")
            ),
        },
        "score_compression_observable_audit": {
            "audit": rel(SCORE_COMPRESSION_OBSERVABLE_AUDIT),
            "ready": score_compression_ready,
            "state_marker": (score_compression_audit.get("target_readiness") or {}).get("state_marker"),
            "score_compression_confirmed": (score_compression_audit.get("diagnosis") or {}).get(
                "score_compression_confirmed"
            ),
            "temporal_inconsistency_is_major_blocker": (score_compression_audit.get("diagnosis") or {}).get(
                "temporal_inconsistency_is_major_blocker"
            ),
            "gain_saturation_by_label": (score_compression_audit.get("diagnosis") or {}).get(
                "gain_saturation_by_label"
            ),
            "repair_targets_met": (score_compression_audit.get("diagnosis") or {}).get("repair_targets_met"),
            "repair_targets": (score_compression_audit.get("diagnosis") or {}).get("repair_targets"),
            "positive_interface_purity_summary": (score_compression_audit.get("diagnosis") or {}).get(
                "positive_interface_purity_summary"
            ),
            "observable_subset": (
                ((score_compression_audit.get("tables") or {}).get("observable_beneficial_subset") or {}).get("rows")
                or {}
            ).get("observable_beneficial"),
            "temporally_consistent_subset": (
                ((score_compression_audit.get("tables") or {}).get("observable_beneficial_subset") or {}).get("rows")
                or {}
            ).get("temporally_consistent_beneficial"),
        },
        "positive_interface_freeze_audit": {
            "audit": rel(STAGE9_POSITIVE_INTERFACE_FREEZE_AUDIT),
            "ready": bool(freeze_audit.get("ready")),
            "frozen": bool(freeze_audit.get("frozen")),
            "state_marker": freeze_audit.get("state_marker"),
            "beneficial_before_first_harmful": (freeze_audit.get("ranking_summary") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "first_harmful_rank": (freeze_audit.get("ranking_summary") or {}).get("first_harmful_rank"),
            "strong_rescue_rows": (freeze_audit.get("positive_interface_summary") or {}).get("strong_rescue_rows"),
        },
        "longer_window_temporal_accumulation_audit": {
            "audit": rel(LONGER_WINDOW_TEMPORAL_AUDIT),
            "ready": longer_window_ready,
            "state_marker": (
                "superseded_by_stage9_v3_geometric_feasibility"
                if v3_geometric_feasibility_ready
                else (
                    "superseded_by_stage9_rwise_evidence_alignment"
                    if rwise_alignment_ready
                    else longer_window_audit.get("state_marker")
                )
            ),
            "longer_window_rescue_effective": (longer_window_audit.get("effectiveness_judgment") or {}).get(
                "longer_window_rescue_effective"
            ),
            "temporal_accumulation_upper_bound_table": longer_window_audit.get(
                "temporal_accumulation_upper_bound_table"
            ),
            "recovery_only_qualified_positive_table": longer_window_audit.get(
                "recovery_only_qualified_positive_table"
            ),
        },
        "rwise_evidence_alignment_audit": {
            "audit": rel(STAGE9_RWISE_ALIGNMENT_AUDIT),
            "ready": rwise_alignment_ready,
            "state_marker": rwise_alignment_audit.get("state_marker"),
            "label_objective_mismatch_present": (rwise_alignment_audit.get("diagnosis") or {}).get(
                "label_objective_mismatch_present_in_positive_interface"
            ),
            "observable_positive_R0_no_risk_any_R1_R5_beneficial_fraction": (
                rwise_alignment_audit.get("diagnosis") or {}
            ).get("observable_positive_R0_no_risk_any_R1_R5_beneficial_fraction"),
            "beneficial_heads_with_best_R_not_R0_and_auc_gap_ge_0_05": (
                rwise_alignment_audit.get("diagnosis") or {}
            ).get("beneficial_heads_with_best_R_not_R0_and_auc_gap_ge_0_05"),
            "judgment": (rwise_alignment_audit.get("diagnosis") or {}).get("judgment"),
        },
        "stage9_v3_geometric_feasibility_audit": {
            "audit": rel(STAGE9_V3_GEOMETRIC_FEASIBILITY_AUDIT),
            "ready": v3_geometric_feasibility_ready,
            "state_marker": v3_geometric_feasibility_audit.get("state_marker"),
            "stage10_unblocked": (v3_geometric_feasibility_audit.get("target_readiness") or {}).get(
                "stage10_unblocked"
            ),
            "best_fixed_proxy_R0_beneficial_auc": (
                v3_geometric_feasibility_audit.get("target_readiness") or {}
            ).get("best_fixed_proxy_R0_beneficial_auc"),
            "best_fixed_proxy_zero_harm_beneficial_before_first_harmful": (
                v3_geometric_feasibility_audit.get("target_readiness") or {}
            ).get("best_fixed_proxy_zero_harm_beneficial_before_first_harmful"),
            "learned_upper_bound_R0_beneficial_auc": (
                v3_geometric_feasibility_audit.get("target_readiness") or {}
            ).get("learned_upper_bound_R0_beneficial_auc"),
            "learned_upper_bound_zero_harm_beneficial_before_first_harmful": (
                v3_geometric_feasibility_audit.get("target_readiness") or {}
            ).get("learned_upper_bound_zero_harm_beneficial_before_first_harmful"),
            "strong_geometric_gate_label_counts": (
                v3_geometric_feasibility_audit.get("target_readiness") or {}
            ).get("strong_geometric_gate_label_counts"),
            "judgment": (v3_geometric_feasibility_audit.get("target_readiness") or {}).get("judgment"),
        },
        "stage9_v3_raw_geometric_evidence": {
            "evidence": rel(STAGE9_V3_RAW_GEOMETRIC_EVIDENCE),
            "report": rel(STAGE9_V3_RAW_GEOMETRIC_REPORT),
            "audit": rel(STAGE9_V3_RAW_GEOMETRIC_AUDIT),
            "evidence_ready": v3_raw_evidence_ready,
            "ready": v3_raw_geometric_ready,
            "rows_written": v3_raw_rows,
            "evidence_rows": count_jsonl(STAGE9_V3_RAW_GEOMETRIC_EVIDENCE),
            "state_marker": v3_raw_geometric_audit.get("state_marker"),
            "stage10_unblocked": (v3_raw_geometric_audit.get("target_readiness") or {}).get(
                "stage10_unblocked"
            ),
            "best_raw_or_stability_R0_beneficial_auc": (
                v3_raw_geometric_audit.get("target_readiness") or {}
            ).get("best_raw_or_stability_R0_beneficial_auc"),
            "best_zero_harm_beneficial_before_first_harmful": (
                v3_raw_geometric_audit.get("target_readiness") or {}
            ).get("best_zero_harm_beneficial_before_first_harmful"),
            "strong_raw_gate_label_counts": (
                v3_raw_geometric_audit.get("target_readiness") or {}
            ).get("strong_raw_gate_label_counts"),
            "stable_positive_label_counts": (
                v3_raw_geometric_audit.get("target_readiness") or {}
            ).get("stable_positive_label_counts"),
            "judgment": (v3_raw_geometric_audit.get("target_readiness") or {}).get("judgment"),
        },
        "stage9_v3_raw_positive_cluster_inspection": {
            "inspection": rel(STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION),
            "ready": v3_raw_positive_cluster_inspected,
            "stage10_unblocked": bool(v3_raw_positive_cluster_inspection.get("stage10_unblocked")),
            "state_marker": v3_raw_positive_cluster_inspection.get("state_marker"),
            "beneficial_cluster_structured": (
                v3_raw_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("beneficial_cluster_structured"),
            "beneficial_advantage_features": (
                v3_raw_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("beneficial_advantage_features"),
            "harmful_rows": (
                v3_raw_positive_cluster_inspection.get("harmful_contamination_summary") or {}
            ).get("rows"),
            "no_risk_any_R1_R5_beneficial_fraction": (
                v3_raw_positive_cluster_inspection.get("no_risk_rwise_split_summary") or {}
            ).get("any_R1_R5_beneficial_fraction"),
            "no_risk_any_secondary_harmful_fraction": (
                v3_raw_positive_cluster_inspection.get("no_risk_rwise_split_summary") or {}
            ).get("any_secondary_harmful_fraction"),
            "judgment": (v3_raw_positive_cluster_inspection.get("status_note") or {}).get("judgment"),
        },
        "stage9_v4_3d_occupancy_evidence": {
            "evidence": rel(STAGE9_V4_3D_OCCUPANCY_EVIDENCE),
            "report": rel(STAGE9_V4_3D_OCCUPANCY_REPORT),
            "audit": rel(STAGE9_V4_3D_OCCUPANCY_AUDIT),
            "evidence_ready": v4_3d_evidence_ready,
            "ready": v4_3d_occupancy_ready,
            "rows_written": v4_3d_rows,
            "evidence_rows": count_jsonl(STAGE9_V4_3D_OCCUPANCY_EVIDENCE),
            "unique_samples": v4_3d_occupancy_report.get("unique_samples"),
            "max_sweeps": v4_3d_occupancy_report.get("max_sweeps"),
            "state_marker": v4_3d_occupancy_audit.get("state_marker"),
            "stage10_unblocked": bool(v4_3d_occupancy_audit.get("stage10_unblocked")),
            "stage10_numeric_unblocked_before_cluster_inspection": (
                v4_3d_occupancy_audit.get("target_readiness") or {}
            ).get("stage10_numeric_unblocked_before_cluster_inspection"),
            "best_R0_beneficial_auc": (v4_3d_occupancy_audit.get("target_readiness") or {}).get(
                "best_R0_beneficial_auc"
            ),
            "best_zero_harm_beneficial_before_first_harmful": (
                v4_3d_occupancy_audit.get("target_readiness") or {}
            ).get("best_zero_harm_beneficial_before_first_harmful"),
            "strong_3d_gate_label_counts": (v4_3d_occupancy_audit.get("target_readiness") or {}).get(
                "strong_3d_gate_label_counts"
            ),
            "strong_3d_gate_no_risk_fraction": (v4_3d_occupancy_audit.get("target_readiness") or {}).get(
                "strong_3d_gate_no_risk_fraction"
            ),
            "judgment": (v4_3d_occupancy_audit.get("target_readiness") or {}).get("judgment"),
        },
        "stage9_v4_3d_positive_cluster_inspection": {
            "inspection": rel(STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION),
            "ready": v4_3d_positive_cluster_inspected,
            "stage10_unblocked": bool(v4_3d_positive_cluster_inspection.get("stage10_unblocked")),
            "state_marker": v4_3d_positive_cluster_inspection.get("state_marker"),
            "beneficial_cluster_structured": (
                v4_3d_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("beneficial_cluster_structured"),
            "beneficial_rows": (
                v4_3d_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("rows"),
            "harmful_rows": (
                v4_3d_positive_cluster_inspection.get("harmful_contamination_summary") or {}
            ).get("rows"),
            "no_risk_any_R1_R5_beneficial_rows": (
                v4_3d_positive_cluster_inspection.get("no_risk_rwise_split_summary") or {}
            ).get("any_R1_R5_beneficial_rows"),
            "no_risk_any_secondary_harmful_rows": (
                v4_3d_positive_cluster_inspection.get("no_risk_rwise_split_summary") or {}
            ).get("any_secondary_harmful_rows"),
            "judgment": (v4_3d_positive_cluster_inspection.get("status_note") or {}).get("judgment"),
        },
        "stage9_v5_full_sensor_feature_cache": {
            "cache": rel(STAGE9_V5_FULL_SENSOR_FEATURE_CACHE),
            "report": rel(STAGE9_V5_FULL_SENSOR_REPORT),
            "ready": v5_full_sensor_cache_ready,
            "rows_written": v5_full_sensor_rows,
            "cache_rows": count_jsonl(STAGE9_V5_FULL_SENSOR_FEATURE_CACHE),
            "unique_samples": v5_full_sensor_report.get("unique_samples"),
            "feature_count": v5_full_sensor_report.get("feature_count"),
            "full_sensor_components": v5_full_sensor_report.get("full_sensor_components"),
            "state_marker": v5_full_sensor_report.get("state_marker"),
        },
        "stage9_v5_full_sensor_pairwise_evidence": {
            "audit": rel(STAGE9_V5_FULL_SENSOR_AUDIT),
            "ready": v5_full_sensor_audit_ready,
            "state_marker": v5_full_sensor_audit.get("state_marker"),
            "ordinary_feasibility_unblocked": bool(v5_full_sensor_audit.get("ordinary_feasibility_unblocked")),
            "stage10_unblocked": bool(v5_full_sensor_audit.get("stage10_unblocked")),
            "best_R0_beneficial_auc": (v5_full_sensor_audit.get("target_readiness") or {}).get(
                "best_R0_beneficial_auc"
            ),
            "oof_full_sensor_margin_R0_beneficial_auc": (
                v5_full_sensor_audit.get("target_readiness") or {}
            ).get("oof_full_sensor_margin_R0_beneficial_auc"),
            "beneficial_before_first_harmful": (v5_full_sensor_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "first_harmful_rank": (v5_full_sensor_audit.get("target_readiness") or {}).get("first_harmful_rank"),
            "strong_sensor_gate_label_counts": (v5_full_sensor_audit.get("target_readiness") or {}).get(
                "strong_sensor_gate_label_counts"
            ),
            "strong_sensor_gate_no_risk_fraction": (v5_full_sensor_audit.get("target_readiness") or {}).get(
                "strong_sensor_gate_no_risk_fraction"
            ),
            "judgment": (v5_full_sensor_audit.get("target_readiness") or {}).get("judgment"),
        },
        "stage9_v5_full_sensor_positive_cluster_inspection": {
            "inspection": rel(STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION),
            "ready": v5_full_sensor_positive_cluster_inspected,
            "stage10_unblocked": bool(v5_full_sensor_positive_cluster_inspection.get("stage10_unblocked")),
            "state_marker": v5_full_sensor_positive_cluster_inspection.get("state_marker"),
            "beneficial_cluster_structured": (
                v5_full_sensor_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("beneficial_cluster_structured"),
            "beneficial_rows": (
                v5_full_sensor_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("rows"),
            "beneficial_advantage_features": (
                v5_full_sensor_positive_cluster_inspection.get("beneficial_cluster_summary") or {}
            ).get("beneficial_advantage_features"),
            "harmful_rows": (
                v5_full_sensor_positive_cluster_inspection.get("harmful_contamination_summary") or {}
            ).get("rows"),
            "no_risk_any_R1_R5_beneficial_rows": (
                v5_full_sensor_positive_cluster_inspection.get("no_risk_rwise_split_summary") or {}
            ).get("any_R1_R5_beneficial_rows"),
            "no_risk_any_secondary_harmful_rows": (
                v5_full_sensor_positive_cluster_inspection.get("no_risk_rwise_split_summary") or {}
            ).get("any_secondary_harmful_rows"),
            "judgment": (v5_full_sensor_positive_cluster_inspection.get("status_note") or {}).get(
                "judgment"
            ),
        },
        "stage9_v5_full_sensor_harmful_leakage_inspection": {
            "inspection": rel(STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION),
            "ready": v5_full_sensor_harmful_leakage_inspected,
            "stage10_unblocked": bool(v5_full_sensor_harmful_leakage_inspection.get("stage10_unblocked")),
            "state_marker": v5_full_sensor_harmful_leakage_inspection.get("state_marker"),
            "strong_sensor_gate_label_counts": (
                v5_full_sensor_harmful_leakage_inspection.get("strong_sensor_gate") or {}
            ).get("R0_effect_counts"),
            "harmful_reason_counts": (
                v5_full_sensor_harmful_leakage_inspection.get("diagnosis") or {}
            ).get("harmful_reason_counts"),
            "no_risk_split": (
                v5_full_sensor_harmful_leakage_inspection.get("diagnosis") or {}
            ).get("no_risk_split"),
            "judgment": (v5_full_sensor_harmful_leakage_inspection.get("diagnosis") or {}).get("judgment"),
        },
        "stage9_v5_1_local_alignment_feature_cache": {
            "cache": rel(STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE),
            "report": rel(STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT),
            "ready": v5_1_local_alignment_cache_ready,
            "rows_written": v5_1_local_alignment_rows,
            "cache_rows": count_jsonl(STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE),
            "unique_samples": v5_1_local_alignment_report.get("unique_samples"),
            "feature_count": v5_1_local_alignment_report.get("feature_count"),
            "representation_components": v5_1_local_alignment_report.get("representation_components"),
            "state_marker": v5_1_local_alignment_report.get("state_marker"),
        },
        "stage9_v5_1_local_alignment_and_harm_suppression": {
            "audit": rel(STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT),
            "ready": v5_1_local_alignment_audit_ready,
            "state_marker": v5_1_local_alignment_audit.get("state_marker"),
            "first_round_target_met": bool(v5_1_local_alignment_audit.get("first_round_target_met")),
            "stage10_unblocked": bool(v5_1_local_alignment_audit.get("stage10_unblocked")),
            "best_R0_beneficial_auc": (v5_1_local_alignment_audit.get("target_readiness") or {}).get(
                "best_R0_beneficial_auc"
            ),
            "accept_score_R0_beneficial_auc": (v5_1_local_alignment_audit.get("target_readiness") or {}).get(
                "accept_score_R0_beneficial_auc"
            ),
            "beneficial_before_first_harmful": (v5_1_local_alignment_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "first_harmful_rank": (v5_1_local_alignment_audit.get("target_readiness") or {}).get(
                "first_harmful_rank"
            ),
            "strong_v5_1_gate_label_counts": (v5_1_local_alignment_audit.get("target_readiness") or {}).get(
                "strong_v5_1_gate_label_counts"
            ),
            "beneficial_cluster_structured": (v5_1_local_alignment_audit.get("target_readiness") or {}).get(
                "beneficial_cluster_structured"
            ),
            "judgment": (v5_1_local_alignment_audit.get("target_readiness") or {}).get("judgment"),
        },
        "stage9_v5_2_dense_correspondence_feature_cache": {
            "cache": rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE),
            "report": rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT),
            "ready": v5_2_dense_correspondence_cache_ready,
            "rows_written": v5_2_dense_correspondence_rows,
            "cache_rows": count_jsonl(STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE),
            "unique_samples": v5_2_dense_correspondence_report.get("unique_samples"),
            "feature_count": v5_2_dense_correspondence_report.get("feature_count"),
            "representation_components": v5_2_dense_correspondence_report.get("representation_components"),
            "state_marker": v5_2_dense_correspondence_report.get("state_marker"),
        },
        "stage9_v5_2_dense_correspondence_alignment": {
            "audit": rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT),
            "ready": v5_2_dense_correspondence_audit_ready,
            "state_marker": v5_2_dense_correspondence_audit.get("state_marker"),
            "first_round_target_met": bool(v5_2_dense_correspondence_audit.get("first_round_target_met")),
            "stage10_unblocked": bool(v5_2_dense_correspondence_audit.get("stage10_unblocked")),
            "best_R0_beneficial_auc": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get(
                "best_R0_beneficial_auc"
            ),
            "accept_score_R0_beneficial_auc": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get(
                "accept_score_R0_beneficial_auc"
            ),
            "beneficial_before_first_harmful": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "first_harmful_rank": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get(
                "first_harmful_rank"
            ),
            "strong_v5_2_gate_label_counts": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get(
                "strong_v5_2_gate_label_counts"
            ),
            "auc_target_met": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get("auc_target_met"),
            "beneficial_cluster_structured": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get(
                "beneficial_cluster_structured"
            ),
            "judgment": (v5_2_dense_correspondence_audit.get("target_readiness") or {}).get("judgment"),
        },
        "stage9_v5_2_harmful_leakage_replay": {
            "audit": rel(STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY),
            "ready": v5_2_harmful_leakage_replay_ready,
            "summary": v5_2_harmful_leakage_replay.get("summary"),
            "state_marker": v5_2_harmful_leakage_replay.get("state_marker"),
        },
        "stage9_v5_2_safe_dense_gate": {
            "audit": rel(STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT),
            "ready": v5_2_safe_dense_gate_ready,
            "eligible_rows": v5_2_safe_dense_gate_audit.get("eligible_rows"),
            "safe_dense_gate_counts": (v5_2_safe_dense_gate_audit.get("safe_dense_gate") or {}).get("R0_effect_counts"),
            "beneficial_before_first_harmful": (v5_2_safe_dense_gate_audit.get("zero_harm_ranking") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "first_round_target_met": bool(v5_2_safe_dense_gate_audit.get("first_round_target_met")),
            "stage10_unblocked": bool(v5_2_safe_dense_gate_audit.get("stage10_unblocked")),
            "state_marker": v5_2_safe_dense_gate_audit.get("state_marker"),
        },
        "stage9_v5_2_dense_compression_loss_inspection": {
            "inspection": rel(STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION),
            "ready": v5_2_dense_compression_loss_ready,
            "compression_loss_supported": (v5_2_dense_compression_loss_inspection.get("diagnosis") or {}).get(
                "compression_loss_supported"
            ),
            "safe_gate_counts": (v5_2_dense_compression_loss_inspection.get("safe_dense_gate_replay") or {}).get(
                "R0_effect_counts"
            ),
            "diagnostic_values": (v5_2_dense_compression_loss_inspection.get("diagnosis") or {}).get(
                "diagnostic_values"
            ),
            "stage10_unblocked": bool(v5_2_dense_compression_loss_inspection.get("stage10_unblocked")),
            "state_marker": v5_2_dense_compression_loss_inspection.get("state_marker"),
        },
        "stage9_v5_3_dense_token_set_dataset": {
            "dataset": rel(STAGE9_V5_3_DENSE_TOKEN_SET_DATASET),
            "report": rel(STAGE9_V5_3_DENSE_TOKEN_SET_REPORT),
            "ready": v5_3_dense_token_set_ready,
            "rows_written": v5_3_dense_token_set_rows,
            "dataset_rows": count_jsonl(STAGE9_V5_3_DENSE_TOKEN_SET_DATASET),
            "unique_samples": v5_3_dense_token_set_report.get("unique_samples"),
            "max_token_set_tokens": v5_3_dense_token_set_report.get("max_token_set_tokens"),
            "token_count_stats": v5_3_dense_token_set_report.get("token_count_stats"),
            "state_marker": v5_3_dense_token_set_report.get("state_marker"),
        },
        "stage9_v5_3_topk_risk_veto": {
            "audit": rel(STAGE9_V5_3_TOPK_RISK_VETO_AUDIT),
            "ready": v5_3_topk_risk_veto_ready,
            "R0_beneficial_accept_auc": (v5_3_topk_risk_veto_audit.get("target_readiness") or {}).get(
                "R0_beneficial_accept_auc"
            ),
            "R0_harmful_veto_auc": (v5_3_topk_risk_veto_audit.get("target_readiness") or {}).get(
                "R0_harmful_veto_auc"
            ),
            "beneficial_before_first_harmful": (v5_3_topk_risk_veto_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "fixed_gate_R0_effect_counts": (v5_3_topk_risk_veto_audit.get("target_readiness") or {}).get(
                "fixed_gate_R0_effect_counts"
            ),
            "best_threshold_gate": (v5_3_topk_risk_veto_audit.get("target_readiness") or {}).get(
                "best_threshold_gate"
            ),
            "stage10_unblocked": bool(v5_3_topk_risk_veto_audit.get("stage10_unblocked")),
            "state_marker": v5_3_topk_risk_veto_audit.get("state_marker"),
        },
        "stage9_v5_3_positive_cluster": {
            "audit": rel(STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT),
            "ready": v5_3_positive_cluster_ready,
            "R0_beneficial_accept_auc": (v5_3_positive_cluster_audit.get("target_readiness") or {}).get(
                "R0_beneficial_accept_auc"
            ),
            "R0_beneficial_cluster_auc": (v5_3_positive_cluster_audit.get("target_readiness") or {}).get(
                "R0_beneficial_cluster_auc"
            ),
            "beneficial_before_first_harmful": (v5_3_positive_cluster_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "fixed_gate_R0_effect_counts": (v5_3_positive_cluster_audit.get("target_readiness") or {}).get(
                "fixed_gate_R0_effect_counts"
            ),
            "best_threshold_gate": (v5_3_positive_cluster_audit.get("target_readiness") or {}).get(
                "best_threshold_gate"
            ),
            "beneficial_cluster_structured": (v5_3_positive_cluster_audit.get("target_readiness") or {}).get(
                "beneficial_cluster_structured"
            ),
            "stage10_unblocked": bool(v5_3_positive_cluster_audit.get("stage10_unblocked")),
            "state_marker": v5_3_positive_cluster_audit.get("state_marker"),
        },
        "stage9_v5_3_failure_modes": {
            "inspection": rel(STAGE9_V5_3_FAILURE_MODES_INSPECTION),
            "ready": v5_3_failure_modes_ready,
            "current_judgment": v5_3_failure_modes_inspection.get("current_judgment"),
            "topk_summary": v5_3_failure_modes_inspection.get("topk_summary"),
            "positive_cluster_summary": v5_3_failure_modes_inspection.get("positive_cluster_summary"),
            "stage10_unblocked": bool(v5_3_failure_modes_inspection.get("stage10_unblocked")),
            "state_marker": v5_3_failure_modes_inspection.get("state_marker"),
        },
        "stage9_v5_4_safe_positive": {
            "audit": rel(STAGE9_V5_4_SAFE_POSITIVE_AUDIT),
            "ready": v5_4_safe_positive_ready,
            "R0_beneficial_accept_auc": (v5_4_safe_positive_audit.get("target_readiness") or {}).get(
                "R0_beneficial_accept_auc"
            ),
            "R0_beneficial_safe_cluster_auc": (v5_4_safe_positive_audit.get("target_readiness") or {}).get(
                "R0_beneficial_safe_cluster_auc"
            ),
            "beneficial_before_first_harmful": (v5_4_safe_positive_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "fixed_gate_R0_effect_counts": (v5_4_safe_positive_audit.get("target_readiness") or {}).get(
                "fixed_gate_R0_effect_counts"
            ),
            "best_threshold_gate": (v5_4_safe_positive_audit.get("target_readiness") or {}).get(
                "best_threshold_gate"
            ),
            "safe_positive_cluster_structured": (v5_4_safe_positive_audit.get("target_readiness") or {}).get(
                "safe_positive_cluster_structured"
            ),
            "stage10_unblocked": bool(v5_4_safe_positive_audit.get("stage10_unblocked")),
            "state_marker": v5_4_safe_positive_audit.get("state_marker"),
        },
        "stage9_v5_4_rwise_token_alignment": {
            "inspection": rel(STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION),
            "ready": v5_4_rwise_alignment_ready,
            "fixed_gate_R0_counts": (
                (v5_4_rwise_alignment_inspection.get("fixed_safe_positive_gate") or {}).get("risk_profile") or {}
            ).get("R0"),
            "safe_accept_alignment": (
                v5_4_rwise_alignment_inspection.get("alignment_summary") or {}
            ).get("safe_accept_alignment"),
            "safe_cluster_alignment": (
                v5_4_rwise_alignment_inspection.get("alignment_summary") or {}
            ).get("safe_cluster_alignment"),
            "judgment": (v5_4_rwise_alignment_inspection.get("alignment_summary") or {}).get("judgment"),
            "stage10_unblocked": bool(v5_4_rwise_alignment_inspection.get("stage10_unblocked")),
            "state_marker": v5_4_rwise_alignment_inspection.get("state_marker"),
        },
        "stage9_v5_4_veto_preserving_gate": {
            "audit": rel(STAGE9_V5_4_VETO_PRESERVING_AUDIT),
            "ready": v5_4_veto_preserving_ready,
            "fixed_gate_R0_effect_counts": (
                v5_4_veto_preserving_audit.get("fixed_veto_preserving_gate") or {}
            ).get("R0_effect_counts"),
            "risk_veto_preserved": (v5_4_veto_preserving_audit.get("target_readiness") or {}).get(
                "risk_veto_preserved"
            ),
            "beneficial_retention_opened": (v5_4_veto_preserving_audit.get("target_readiness") or {}).get(
                "beneficial_retention_opened"
            ),
            "deepsets_preconditions_met": (v5_4_veto_preserving_audit.get("target_readiness") or {}).get(
                "deepsets_preconditions_met"
            ),
            "current_judgment": v5_4_veto_preserving_audit.get("current_judgment"),
            "stage10_unblocked": bool(v5_4_veto_preserving_audit.get("stage10_unblocked")),
            "state_marker": v5_4_veto_preserving_audit.get("state_marker"),
        },
        "stage9_v5_5_beneficial_visibility_attribution": {
            "audit": rel(STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION),
            "ready": v5_5_beneficial_visibility_ready,
            "R0_beneficial_rows": v5_5_beneficial_visibility_attribution.get("R0_beneficial_rows"),
            "comparison_groups": v5_5_beneficial_visibility_attribution.get("comparison_groups"),
            "missed_beneficial_visibility_judgment": v5_5_beneficial_visibility_attribution.get(
                "missed_beneficial_visibility_judgment"
            ),
            "stage10_unblocked": bool(
                (
                    v5_5_beneficial_visibility_attribution.get("missed_beneficial_visibility_judgment")
                    or {}
                ).get("stage10_unblocked")
            ),
            "state_marker": v5_5_beneficial_visibility_attribution.get("state_marker"),
        },
        "stage9_v5_5_front_vs_bev_visibility_gap": {
            "audit": rel(STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP),
            "ready": v5_5_front_vs_bev_ready,
            "missed_R0_beneficial_rows": v5_5_front_vs_bev_visibility_gap.get("missed_R0_beneficial_rows"),
            "bucket_counts": v5_5_front_vs_bev_visibility_gap.get("bucket_counts"),
            "front_weak_bev_visible_fraction": v5_5_front_vs_bev_visibility_gap.get(
                "front_weak_bev_visible_fraction"
            ),
            "route_decision": (v5_5_front_vs_bev_visibility_gap.get("target_readiness") or {}).get(
                "route_decision"
            ),
            "stage10_unblocked": bool(
                (v5_5_front_vs_bev_visibility_gap.get("target_readiness") or {}).get("stage10_unblocked")
            ),
            "state_marker": v5_5_front_vs_bev_visibility_gap.get("state_marker"),
        },
        "stage9_v5_5_multicam_visibility_probe": {
            "audit": rel(STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE),
            "ready": v5_5_multicam_probe_ready,
            "rows_probed": v5_5_multicam_visibility_probe.get("rows_probed"),
            "summary": v5_5_multicam_visibility_probe.get("summary"),
            "route_decision": (v5_5_multicam_visibility_probe.get("route_decision") or {}).get("decision"),
            "stage10_unblocked": bool(
                (v5_5_multicam_visibility_probe.get("route_decision") or {}).get("stage10_unblocked")
            ),
            "multicam_model_started": bool(
                (v5_5_multicam_visibility_probe.get("route_decision") or {}).get("multicam_model_started")
            ),
            "state_marker": v5_5_multicam_visibility_probe.get("state_marker"),
        },
        "stage9_v6_multicam_semantic_cache": {
            "rows": rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_ROWS),
            "report": rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT),
            "ready": v6_multicam_semantic_cache_ready,
            "selection": v6_multicam_semantic_cache_report.get("selection"),
            "summary": v6_multicam_semantic_cache_report.get("summary"),
            "stage10_unblocked": bool(v6_multicam_semantic_cache_report.get("stage10_unblocked")),
            "deepsets_started": bool(v6_multicam_semantic_cache_report.get("deepsets_started")),
            "state_marker": v6_multicam_semantic_cache_report.get("state_marker"),
        },
        "stage9_v6_multicam_semantic_cache_quality": {
            "audit": rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY_AUDIT),
            "ready": v6_multicam_semantic_cache_quality_ready,
            "cache_loop_ready": bool(v6_multicam_semantic_cache_quality.get("cache_loop_ready")),
            "semantic_region_quality_ready": bool(
                v6_multicam_semantic_cache_quality.get("semantic_region_quality_ready")
            ),
            "global_quality": v6_multicam_semantic_cache_quality.get("global_quality"),
            "cross_camera_consistency": v6_multicam_semantic_cache_quality.get("cross_camera_consistency"),
            "stage10_unblocked": bool(v6_multicam_semantic_cache_quality.get("stage10_unblocked")),
            "deepsets_started": bool(v6_multicam_semantic_cache_quality.get("deepsets_started")),
            "state_marker": v6_multicam_semantic_cache_quality.get("state_marker"),
        },
        "stage9_v6_visibility_guided_dense_probe": {
            "rows": rel(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_ROWS),
            "audit": rel(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT),
            "ready": v6_visibility_guided_dense_probe_ready,
            "rows_written": v6_visibility_guided_dense_probe.get("rows_written"),
            "label_counts": v6_visibility_guided_dense_probe.get("label_counts"),
            "fixed_safe_multicam_gate": v6_visibility_guided_dense_probe.get("fixed_safe_multicam_gate"),
            "rank_summary": v6_visibility_guided_dense_probe.get("rank_summary"),
            "target_verdict": v6_visibility_guided_dense_probe.get("target_verdict"),
            "stage10_unblocked": bool(v6_visibility_guided_dense_probe.get("stage10_unblocked")),
            "deepsets_started": bool(v6_visibility_guided_dense_probe.get("deepsets_started")),
            "oof_learning_started": bool(v6_visibility_guided_dense_probe.get("oof_learning_started")),
            "full_68298_started": bool(v6_visibility_guided_dense_probe.get("full_68298_started")),
            "state_marker": v6_visibility_guided_dense_probe.get("state_marker"),
        },
        "stage9_v6_multicam_gate_contamination": {
            "inspection": rel(STAGE9_V6_CONTAMINATION_INSPECTION),
            "ready": v6_contamination_inspection_ready,
            "fixed_gate_summary": v6_contamination_inspection.get("fixed_gate_summary"),
            "rank_summary": v6_contamination_inspection.get("rank_summary"),
            "main_diagnosis": v6_contamination_inspection.get("main_diagnosis"),
            "stage10_unblocked": bool(v6_contamination_inspection.get("stage10_unblocked")),
            "state_marker": v6_contamination_inspection.get("state_marker"),
        },
        "stage9_v6_camera_agreement_density": {
            "audit": rel(STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT),
            "ready": v6_camera_agreement_density_ready,
            "score_density_correlations": v6_camera_agreement_density_audit.get("score_density_correlations"),
            "diagnostic_gate_variants": v6_camera_agreement_density_audit.get("diagnostic_gate_variants"),
            "main_diagnosis": v6_camera_agreement_density_audit.get("main_diagnosis"),
            "stage10_unblocked": bool(v6_camera_agreement_density_audit.get("stage10_unblocked")),
            "state_marker": v6_camera_agreement_density_audit.get("state_marker"),
        },
        "stage9_v6_camerawise_risk_veto": {
            "audit": rel(STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT),
            "ready": v6_camerawise_risk_veto_ready,
            "fixed_gate": v6_camerawise_risk_veto_audit.get("fixed_gate"),
            "main_diagnosis": v6_camerawise_risk_veto_audit.get("main_diagnosis"),
            "veto_threshold_sweep_on_original_fixed_gate": v6_camerawise_risk_veto_audit.get(
                "veto_threshold_sweep_on_original_fixed_gate"
            ),
            "v6_1_rule_status_note": v6_camerawise_risk_veto_audit.get("v6_1_rule_status_note"),
            "stage10_unblocked": bool(v6_camerawise_risk_veto_audit.get("stage10_unblocked")),
            "deepsets_started": bool(v6_camerawise_risk_veto_audit.get("deepsets_started")),
            "full_68298_started": bool(v6_camerawise_risk_veto_audit.get("full_68298_started")),
            "state_marker": v6_camerawise_risk_veto_audit.get("state_marker"),
        },
        "stage9_v6_1_veto_preserving_multicam_gate": {
            "report": rel(STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT),
            "ready": v6_1_veto_preserving_gate_ready,
            "sanity_check": v6_1_veto_preserving_gate_report.get("sanity_check"),
            "best_v6_1_gate": v6_1_veto_preserving_gate_report.get("best_v6_1_gate"),
            "contamination_explained": v6_1_veto_preserving_gate_report.get("contamination_explained"),
            "beneficial_preservation": v6_1_veto_preserving_gate_report.get("beneficial_preservation"),
            "stage10_status_note": v6_1_veto_preserving_gate_report.get("stage10_status_note"),
            "stage10_ready": bool(v6_1_veto_preserving_gate_report.get("stage10_ready")),
            "decision_probe_only": bool(v6_1_veto_preserving_gate_report.get("decision_probe_only")),
            "deepsets_started": bool(v6_1_veto_preserving_gate_report.get("deepsets_started")),
            "oof_learning_started": bool(v6_1_veto_preserving_gate_report.get("oof_learning_started")),
            "full_68298_started": bool(v6_1_veto_preserving_gate_report.get("full_68298_started")),
            "state_marker": v6_1_veto_preserving_gate_report.get("state_marker"),
        },
        "stage9_v6_1_plus_cvpr_robustness": {
            "report": rel(STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT),
            "ready": v6_1_plus_robustness_ready,
            "balanced_gate_e": v6_1_plus_robustness_report.get("balanced_gate_e"),
            "strict_gate_f": v6_1_plus_robustness_report.get("strict_gate_f"),
            "remaining_harmful": v6_1_plus_robustness_report.get("remaining_harmful"),
            "no_risk_decomposition": v6_1_plus_robustness_report.get("no_risk_decomposition"),
            "threshold_stability_assessment": v6_1_plus_robustness_report.get("threshold_stability_assessment"),
            "negative_controls": v6_1_plus_robustness_report.get("negative_controls"),
            "strict_operating_point_met": bool(v6_1_plus_robustness_report.get("strict_operating_point_met")),
            "robustness_targets_met": bool(v6_1_plus_robustness_report.get("robustness_targets_met")),
            "stage9_stop_condition": v6_1_plus_robustness_report.get("stage9_stop_condition"),
            "stage10_status_note": v6_1_plus_robustness_report.get("stage10_status_note"),
            "stage10_ready": bool(v6_1_plus_robustness_report.get("stage10_ready")),
            "deepsets_started": bool(v6_1_plus_robustness_report.get("deepsets_started")),
            "oof_learning_started": bool(v6_1_plus_robustness_report.get("oof_learning_started")),
            "full_68298_started": bool(v6_1_plus_robustness_report.get("full_68298_started")),
        },
        "stage10_small_scope_v6_prototype": {
            "decision_table": rel(STAGE10_SMALL_SCOPE_DECISION_TABLE),
            "decision_audit": rel(STAGE10_SMALL_SCOPE_DECISION_AUDIT),
            "threshold_retention_audit": rel(STAGE10_SMALL_SCOPE_THRESHOLD_RETENTION_AUDIT),
            "failure_boundary_audit": rel(STAGE10_SMALL_SCOPE_FAILURE_BOUNDARY_AUDIT),
            "report": rel(STAGE10_SMALL_SCOPE_REPORT),
            "ready": stage10_small_scope_ready,
            "stage10_status": stage10_small_scope_report.get("stage10_status"),
            "scope": stage10_small_scope_report.get("scope"),
            "candidate_rows": stage10_small_scope_report.get("candidate_rows"),
            "accept_policy": stage10_small_scope_report.get("accept_policy"),
            "main_result": stage10_small_scope_report.get("main_result"),
            "decision_summary": stage10_small_scope_report.get("decision_summary"),
            "threshold_assessment": stage10_small_scope_report.get("threshold_assessment"),
            "boundary_verdict": stage10_small_scope_failure_boundary.get("boundary_verdict"),
            "harmful_accept_count": stage10_small_scope_decision_audit.get("harmful_accept_count"),
            "beneficial_accept_count": stage10_small_scope_decision_audit.get("beneficial_accept_count"),
            "no_risk_accept_count": stage10_small_scope_decision_audit.get("no_risk_accept_count"),
            "recorded_status": stage10_small_scope_report.get("recorded_status")
            or stage10_small_scope_report.get("next_allowed_step"),
            "blocked_status": stage10_small_scope_report.get("blocked_status")
            or stage10_small_scope_report.get("next_forbidden_step"),
        },
        "stage10_small_scope_v6_prototype_analysis": {
            "accept_bucket_profile": rel(STAGE10_SMALL_SCOPE_ACCEPT_PROFILE),
            "defer_bucket_decomposition": rel(STAGE10_SMALL_SCOPE_DEFER_DECOMPOSITION),
            "reject_diagnostic_autopsy": rel(STAGE10_SMALL_SCOPE_REJECT_AUTOPSY),
            "threshold_retention_detail": rel(STAGE10_SMALL_SCOPE_THRESHOLD_DETAIL),
            "rwise_norisk_interpretation": rel(STAGE10_SMALL_SCOPE_RWISE_NORISK),
            "summary_table": rel(STAGE10_SMALL_SCOPE_SUMMARY_TABLE),
            "report": rel(STAGE10_SMALL_SCOPE_ANALYSIS_REPORT),
            "ready": stage10_small_scope_analysis_ready,
            "stage": stage10_small_scope_analysis_report.get("stage"),
            "scope": stage10_small_scope_analysis_report.get("scope"),
            "main_judgment": stage10_small_scope_analysis_report.get("main_judgment"),
            "analysis_success_criteria": stage10_small_scope_analysis_report.get("analysis_success_criteria"),
            "paper_table_rows": stage10_small_scope_summary_table.get("paper_table_rows"),
            "accept_success_checks": stage10_small_scope_accept_profile.get("success_checks"),
            "deferred_beneficial_diagnosis": stage10_small_scope_defer_decomposition.get(
                "deferred_beneficial_diagnosis"
            ),
            "reject_diagnostic_label_counts": stage10_small_scope_reject_autopsy.get(
                "reject_diagnostic_label_counts"
            ),
            "threshold_sensitivity_summary": stage10_small_scope_threshold_detail.get(
                "threshold_sensitivity_summary"
            ),
            "no_risk_interpretation": stage10_small_scope_rwise_norisk.get("interpretation"),
            "recorded_status": (
                "completed_by_stage10_1_ordinary_1950_multicam_expansion"
                if stage10_1_multicam_expansion_ready
                else stage10_small_scope_analysis_report.get("recorded_status")
                or stage10_small_scope_analysis_report.get("next_allowed_step")
            ),
            "blocked_status": stage10_small_scope_analysis_report.get("blocked_status")
            or stage10_small_scope_analysis_report.get("next_forbidden_step"),
        },
        "stage10_1_ordinary_1950_multicam_expansion": {
            "semantic_cache_rows": rel(STAGE10_1_MULTICAM_SEMANTIC_CACHE_ROWS),
            "semantic_cache_report": rel(STAGE10_1_MULTICAM_SEMANTIC_CACHE_REPORT),
            "semantic_cache_quality_audit": rel(STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY_AUDIT),
            "visibility_guided_probe_rows": rel(STAGE10_1_VISIBILITY_GUIDED_PROBE_ROWS),
            "visibility_guided_probe_audit": rel(STAGE10_1_VISIBILITY_GUIDED_PROBE_AUDIT),
            "decision_table": rel(STAGE10_1_DECISION_TABLE),
            "decision_audit": rel(STAGE10_1_DECISION_AUDIT),
            "coverage_decomposition": rel(STAGE10_1_COVERAGE_DECOMPOSITION),
            "threshold_sensitivity": rel(STAGE10_1_THRESHOLD_SENSITIVITY),
            "ablation_controls": rel(STAGE10_1_ABLATION_CONTROLS),
            "bootstrap_uncertainty": rel(STAGE10_1_BOOTSTRAP_UNCERTAINTY),
            "report": rel(STAGE10_1_MULTICAM_EXPANSION_REPORT),
            "ready": stage10_1_multicam_expansion_ready,
            "cache_ready": stage10_1_multicam_semantic_cache_ready,
            "cache_quality_ready": stage10_1_multicam_semantic_cache_quality_ready,
            "visibility_probe_ready": stage10_1_visibility_guided_probe_ready,
            "candidate_rows": stage10_1_multicam_expansion_report.get("candidate_rows"),
            "camera_rows": (stage10_1_multicam_semantic_cache_report.get("summary") or {}).get(
                "camera_rows_written"
            ),
            "usable_projected_semantics_fraction": (
                (stage10_1_multicam_semantic_cache_report.get("summary") or {}).get(
                    "usable_projected_semantics_fraction"
                )
            ),
            "cvpr_feasibility_verdict": stage10_1_multicam_expansion_report.get(
                "cvpr_feasibility_verdict"
            ),
            "main_result": stage10_1_multicam_expansion_report.get("main_result"),
            "coverage_summary": stage10_1_multicam_expansion_report.get("coverage_summary"),
            "paper_standard_checks": stage10_1_multicam_expansion_report.get("paper_standard_checks"),
            "threshold_sensitivity_summary": stage10_1_multicam_expansion_report.get(
                "threshold_sensitivity_summary"
            ),
            "ablation_interpretation": stage10_1_multicam_expansion_report.get(
                "ablation_interpretation"
            ),
            "bootstrap_gate_f_ci": stage10_1_multicam_expansion_report.get("bootstrap_gate_f_ci"),
            "failure_focus": stage10_1_multicam_expansion_report.get("failure_focus"),
            "boundaries": stage10_1_multicam_expansion_report.get("boundaries"),
            "state_marker": stage10_1_multicam_expansion_report.get("state_marker"),
        },
        "stage10_2_failure_type_diagnosis": {
            "harmful_accept_autopsy": rel(STAGE10_2_HARMFUL_ACCEPT_AUTOPSY),
            "no_risk_accept_decomposition": rel(STAGE10_2_NO_RISK_ACCEPT_DECOMPOSITION),
            "small_vs_ordinary_shift_audit": rel(STAGE10_2_SMALL_VS_ORDINARY_SHIFT_AUDIT),
            "gate_f_component_failure_audit": rel(STAGE10_2_GATE_F_COMPONENT_FAILURE_AUDIT),
            "design_status_note": rel(STAGE10_2_DESIGN_STATUS),
            "ready": stage10_2_failure_type_diagnosis_ready,
            "harmful_accept_count": stage10_2_harmful_autopsy.get("harmful_accept_count"),
            "harmful_failure_type_counts": stage10_2_harmful_autopsy.get("failure_type_counts"),
            "harmful_summary": stage10_2_harmful_autopsy.get("summary"),
            "no_risk_accept_count": stage10_2_no_risk_decomposition.get("no_risk_accept_count"),
            "no_risk_bucket_counts": {
                key: value.get("rows")
                for key, value in (stage10_2_no_risk_decomposition.get("bucket_counts") or {}).items()
                if isinstance(value, dict)
            },
            "small_vs_ordinary_shift_tests": stage10_2_shift_audit.get("shift_tests"),
            "component_summary": stage10_2_component_failure.get("component_summary"),
            "design_judgment": stage10_2_next_design.get("design_judgment"),
            "claim_boundary": stage10_2_next_design.get("claim_boundary"),
            "status_notes": stage10_2_next_design.get("status_notes"),
            "blocked_actions": stage10_2_next_design.get("blocked_actions"),
        },
        "stage10_3_r_aware_secondary_risk_defer_gate": {
            "risk_tail_veto_rewrite_audit": rel(STAGE10_3_RISK_TAIL_VETO_REWRITE_AUDIT),
            "secondary_risk_defer_audit": rel(STAGE10_3_SECONDARY_RISK_DEFER_AUDIT),
            "r_aware_accept_split_audit": rel(STAGE10_3_R_AWARE_ACCEPT_SPLIT_AUDIT),
            "ordinary_decision_rewrite_report": rel(STAGE10_3_ORDINARY_DECISION_REWRITE_REPORT),
            "ready": stage10_3_rule_rewrite_ready,
            "risk_tail_veto_primary_label_free": stage10_3_risk_topline.get(
                "risk_tail_veto_primary_label_free"
            ),
            "secondary_risk_defer": stage10_3_secondary_topline,
            "r_aware_split": stage10_3_split_topline,
            "bootstrap_rewrite_context": stage10_3_rewrite_report.get("bootstrap_rewrite_context"),
            "claim_boundary": stage10_3_rewrite_report.get("claim_boundary"),
            "status_note": stage10_3_rewrite_report.get("status_note"),
            "labels_used_only_for_audit": stage10_3_rewrite_report.get("labels_used_only_for_audit"),
        },
        "stage10_4_prewriteback_secondary_risk_and_narrow_veto": {
            "secondary_risk_signal_audit": rel(STAGE10_4_SECONDARY_RISK_SIGNAL_AUDIT),
            "narrow_captured_risk_veto_audit": rel(STAGE10_4_NARROW_CAPTURED_RISK_VETO_AUDIT),
            "prewriteback_rule_scan": rel(STAGE10_4_PREWRITEBACK_RULE_SCAN),
            "ordinary_1950_prewriteback_decision_table": rel(STAGE10_4_ORDINARY_PREWRITEBACK_DECISION_TABLE),
            "prewriteback_rule_report": rel(STAGE10_4_PREWRITEBACK_RULE_REPORT),
            "ready": stage10_4_ready,
            "chosen_rule": stage10_4_topline.get("chosen_rule"),
            "ordinary_accept_after_stage10_4": stage10_4_accept,
            "deferred_from_original_accept": stage10_4_topline.get("deferred_from_original_accept"),
            "secondary_risk_no_risk_blocked": stage10_4_topline.get("secondary_risk_no_risk_blocked"),
            "secondary_risk_no_risk_remaining": stage10_4_topline.get("secondary_risk_no_risk_remaining"),
            "captured_risk_harmful_blocked": stage10_4_topline.get("captured_risk_harmful_blocked"),
            "captured_risk_harmful_remaining": stage10_4_topline.get("captured_risk_harmful_remaining"),
            "small_v6_accept_impact": stage10_4_small_impact,
            "claim_boundary": stage10_4_claim_boundary,
            "labels_used_for_decision": stage10_4_claim_boundary.get("labels_used_for_decision"),
            "labels_used_for_ranking_audit": stage10_4_claim_boundary.get("labels_used_for_ranking_audit"),
        },
        "stage10_5_residual_contamination_diagnosis": {
            "residual_harmful_autopsy": rel(STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY),
            "residual_no_risk_decomposition": rel(STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION),
            "v6_preservation_loss_audit": rel(STAGE10_5_V6_PRESERVATION_LOSS_AUDIT),
            "rule_refinement_status_note": rel(STAGE10_5_RULE_REFINEMENT_status_note),
            "ready": stage10_5_ready,
            "residual_harmful_count": stage10_5_residual_harmful.get("residual_harmful_count"),
            "residual_harmful_failure_type_counts": stage10_5_residual_harmful.get("failure_type_counts"),
            "residual_no_risk_count": stage10_5_residual_no_risk.get("residual_no_risk_count"),
            "residual_no_risk_nonexclusive_counts": stage10_5_no_risk_counts,
            "small_v6_retained_after_stage10_4": stage10_5_v6_loss.get("retained_after_stage10_4"),
            "small_v6_lost_after_stage10_4": stage10_5_v6_loss.get("lost_after_stage10_4"),
            "loss_reason_counts": stage10_5_v6_loss.get("loss_reason_counts"),
            "status_note": stage10_5_status_note.get("status_note"),
            "action_decision": stage10_5_status_note.get("action_decision"),
            "claim_boundary": stage10_5_claim_boundary,
        },
        "stage10_6_quality_split_and_targeted_veto_probe": {
            "quality_split_action_table": rel(STAGE10_6_QUALITY_SPLIT_ACTION_TABLE),
            "targeted_veto_probe_audit": rel(STAGE10_6_TARGETED_VETO_PROBE_AUDIT),
            "quality_split_and_targeted_veto_report": rel(STAGE10_6_QUALITY_SPLIT_REPORT),
            "ready": stage10_6_ready,
            "R0_safe_accept": stage10_6_r0_safe,
            "quality_candidate": stage10_6_quality,
            "secondary_risk_defer": stage10_6_secondary,
            "risk_conflict_defer": stage10_6_risk_conflict,
            "targeted_veto": stage10_6_veto,
            "pass_fail_against_stage10_6_bar": stage10_6_pass_fail,
            "claim_boundary": stage10_6_claim_boundary,
        },
        "stage10_7_quality_bucket_prewriteback_trigger_audit": {
            "quality_bucket_prewriteback_trigger_audit": rel(STAGE10_7_QUALITY_BUCKET_TRIGGER_AUDIT),
            "ready": stage10_7_ready,
            "quality_vs_secondary_risk": stage10_7_quality_vs_secondary,
            "quality_vs_R0_safe": stage10_7_topline.get("quality_vs_R0_safe"),
            "R0_safe_vs_risk_conflict": stage10_7_topline.get("R0_safe_vs_risk_conflict"),
            "conservative_quality_trigger": stage10_7_quality_trigger_candidate,
            "pass_fail_against_stage10_7_bar": stage10_7_pass_fail,
            "claim_boundary": stage10_7_claim_boundary,
            "status_note": stage10_7_quality_trigger.get("status_note"),
        },
        "stage10_8_final_policy_table_freeze": {
            "final_policy_table_freeze_report": rel(STAGE10_8_FINAL_POLICY_TABLE_FREEZE),
            "ready": stage10_8_ready,
            "R0_safe_accept": stage10_8_r0_safe,
            "high_conf_quality_candidate": stage10_8_high_conf_quality,
            "quality_audit_bucket": stage10_8_quality_audit,
            "secondary_risk_defer": stage10_8_secondary,
            "risk_conflict_defer": stage10_8_risk_conflict,
            "freeze_checks": stage10_8_freeze_checks,
            "claim_boundary": stage10_8_claim_boundary,
            "paper_result_sentence": stage10_8_policy_freeze.get("paper_result_sentence"),
            "status_note": stage10_8_policy_freeze.get("status_note"),
        },
        "stage10_9_controlled_wider_validation": {
            "preflight_report": rel(STAGE10_9_CONTROLLED_WIDER_VALIDATION_PREFLIGHT),
            "preflight_ready": stage10_9_preflight_ready,
            "manifest_report": rel(STAGE10_9_CONTROLLED_WIDER_VALIDATION_MANIFEST),
            "manifest_ready": stage10_9_manifest_ready,
            "manifest_rows": stage10_9_manifest.get("rows_written"),
            "manifest_selected_by_planned_stratum": stage10_9_manifest_counts,
            "stratified_smoke_report": rel(STAGE10_9_CONTROLLED_WIDER_VALIDATION_STRATIFIED_SMOKE),
            "stratified_smoke_ready": stage10_9_stratified_smoke_ready,
            "stratified_smoke_rows": stage10_9_stratified_smoke.get("validation_rows"),
            "validation_report": rel(STAGE10_9_CONTROLLED_WIDER_VALIDATION_REPORT),
            "validation_rows": stage10_9_validation.get("validation_rows"),
            "low_disk_run_report": rel(STAGE10_9_LOW_DISK_VALIDATION_RUN_REPORT),
            "semantic_cache_file_delta": stage10_9_low_disk_run.get("semantic_cache_file_delta"),
            "controlled_wider_validation_complete": stage10_9_controlled_wider_complete,
            "source_scope": (
                stage10_9_validation.get("source_scope")
                or stage10_9_stratified_smoke.get("source_scope")
                or stage10_9_preflight.get("source_scope")
            ),
            "unique_validation_rows": (
                stage10_9_validation.get("validation_rows")
                or stage10_9_preflight.get("unique_validation_rows")
            ),
            "overall_policy_bucket_counts": (
                stage10_9_validation.get("overall_policy_bucket_counts")
                or stage10_9_stratified_smoke.get("overall_policy_bucket_counts")
                or stage10_9_preflight.get("overall_policy_bucket_counts")
            ),
            "overall_hard_checks": stage10_9_validation_checks or stage10_9_smoke_checks or stage10_9_checks,
            "claim_boundary": stage10_9_validation_boundary or stage10_9_smoke_boundary or stage10_9_boundary,
            "status_note": (
                stage10_9_validation.get("status_note")
                or stage10_9_stratified_smoke.get("status_note")
                or stage10_9_preflight.get("status_note")
            ),
        },
        "stage10_10_paper_table_and_defer_cost": {
            "report": rel(STAGE10_10_PAPER_TABLE_AND_DEFER_COST),
            "ready": stage10_10_ready,
            "paper_main_table": stage10_10_paper_table_defer_cost.get("paper_main_table"),
            "transfer_claim": stage10_10_transfer_claim,
            "generic_defer_bucket": stage10_10_defer_cost.get("generic_defer_bucket"),
            "generic_defer_beneficial_cost": stage10_10_defer_cost.get("generic_defer_beneficial_cost"),
            "beneficial_defer_primary_reason_counts": stage10_10_defer_cost.get(
                "beneficial_defer_primary_reason_counts"
            ),
            "safe_recall_expansion_probe": stage10_10_paper_table_defer_cost.get(
                "safe_recall_expansion_probe"
            ),
            "claim_boundary": stage10_10_claim_boundary,
            "status_note": stage10_10_paper_table_defer_cost.get(
                "status_note"
            ),
        },
        "stage10_11_full_run_readiness": {
            "report": rel(STAGE10_11_FULL_RUN_READINESS),
            "attempted": stage10_11_attempted,
            "ready": stage10_11_full_run_ready,
            "readiness_checks": stage10_11_checks,
            "coverage_estimates": stage10_11_full_run_readiness.get("coverage_estimates"),
            "resource_estimate": stage10_11_full_run_readiness.get("resource_estimate"),
            "missing_evidence_defer_contract": stage10_11_full_run_readiness.get(
                "missing_evidence_defer_contract"
            ),
            "claim_boundary": stage10_11_boundary,
            "status_note": stage10_11_full_run_readiness.get(
                "status_note"
            ),
            "failures": stage10_11_full_run_readiness.get("failures"),
        },
        "stage10_12_full_68298_frozen_transfer": {
            "run_report": rel(STAGE10_12_LOW_DISK_RUN_REPORT),
            "transfer_report": rel(STAGE10_12_FROZEN_TRANSFER_REPORT),
            "final_audit_summary": rel(STAGE10_12_FINAL_AUDIT_SUMMARY),
            "policy_table": rel(STAGE10_12_FROZEN_POLICY_TABLE),
            "ready": stage10_12_full_transfer_ready,
            "validation_rows": stage10_12_frozen_transfer.get("validation_rows"),
            "unique_samples": stage10_12_frozen_transfer.get("unique_samples"),
            "overall_policy_bucket_counts": stage10_12_frozen_transfer.get(
                "overall_policy_bucket_counts"
            ),
            "missing_evidence_handling": stage10_12_frozen_transfer.get(
                "missing_evidence_handling"
            ),
            "overall_hard_checks": stage10_12_checks,
            "claim_boundary": stage10_12_boundary,
            "low_disk_run_ready": stage10_12_low_disk_ready,
            "semantic_cache_file_delta": stage10_12_low_disk_run.get(
                "semantic_cache_file_delta"
            ),
            "stage_reports": stage10_12_low_disk_stage_reports,
            "status_note": stage10_12_frozen_transfer.get(
                "status_note"
            ),
            "failures": stage10_12_frozen_transfer.get("failures"),
        },
        "stage10_13_full_defer_taxonomy": {
            "report": rel(STAGE10_13_FULL_DEFER_TAXONOMY),
            "taxonomy_table": rel(STAGE10_13_FULL_DEFER_TAXONOMY_TABLE),
            "low_risk_recovery_candidates": rel(STAGE10_13_LOW_RISK_RECOVERY_CANDIDATES),
            "audit_markdown": rel(STAGE10_13_FULL_DEFER_TAXONOMY_AUDIT_MD),
            "ready": stage10_13_full_defer_taxonomy_ready,
            "policy_defer_rows": stage10_13_full_defer_taxonomy.get("policy_defer_rows"),
            "full_defer_taxonomy": stage10_13_full_defer_taxonomy.get("full_defer_taxonomy"),
            "beneficial_defer_decomposition": stage10_13_full_defer_taxonomy.get(
                "beneficial_defer_decomposition"
            ),
            "recovery_target_purity": stage10_13_recovery_purity,
            "stage10_13_checks": stage10_13_checks,
            "claim_boundary": stage10_13_boundary,
            "status_note": stage10_13_full_defer_taxonomy.get(
                "status_note"
            ),
            "failures": stage10_13_full_defer_taxonomy.get("failures"),
        },
        "stage10_14_recovery_evidence_redesign": {
            "report": rel(STAGE10_14_RECOVERY_POOL_AUTOPSY),
            "feature_contrast": rel(STAGE10_14_RECOVERY_POOL_FEATURE_CONTRAST),
            "harmful_autopsy": rel(STAGE10_14_HARMFUL_RECOVERY_POOL_AUTOPSY),
            "no_risk_rwise_decomposition": rel(STAGE10_14_NO_RISK_RWISE_DECOMPOSITION),
            "candidate_recovery_evidence_rules": rel(STAGE10_14_CANDIDATE_RECOVERY_EVIDENCE_RULES),
            "audit_markdown": rel(STAGE10_14_RECOVERY_EVIDENCE_AUDIT_MD),
            "ready": stage10_14_recovery_evidence_ready,
            "recovery_pool_metric": stage10_14_recovery_evidence.get("recovery_pool_metric"),
            "harmful_autopsy_summary": stage10_14_harmful_summary,
            "no_risk_decomposition_summary": stage10_14_no_risk_summary,
            "candidate_rule_scan_summary": stage10_14_rule_summary,
            "stage10_14_checks": stage10_14_checks,
            "claim_boundary": stage10_14_boundary,
            "research_judgment": stage10_14_recovery_evidence.get("research_judgment"),
            "status_note": stage10_14_recovery_evidence.get("status_note"),
            "failures": stage10_14_recovery_evidence.get("failures"),
        },
        "stage10_15a_evidence_design": {
            "report": rel(STAGE10_15A_EVIDENCE_DESIGN_REPORT),
            "secondary_risk_proxy_audit": rel(STAGE10_15A_SECONDARY_RISK_PROXY_AUDIT),
            "front_tail_override_audit": rel(STAGE10_15A_FRONT_TAIL_OVERRIDE_AUDIT),
            "beneficial_preservation_audit": rel(STAGE10_15A_BENEFICIAL_PRESERVATION_AUDIT),
            "candidate_subspace_scan": rel(STAGE10_15A_CANDIDATE_SUBSPACE_SCAN),
            "audit_markdown": rel(STAGE10_15A_EVIDENCE_DESIGN_AUDIT_MD),
            "ready": stage10_15a_evidence_design_ready,
            "recovery_pool_metric": stage10_15a_evidence_design.get("recovery_pool_metric"),
            "secondary_risk_proxy_summary": stage10_15a_evidence_design.get(
                "secondary_risk_proxy_summary"
            ),
            "front_tail_override_summary": stage10_15a_evidence_design.get(
                "front_tail_override_summary"
            ),
            "beneficial_preservation_summary": stage10_15a_evidence_design.get(
                "beneficial_preservation_summary"
            ),
            "candidate_subspace_scan_summary": stage10_15a_candidate_summary,
            "stage10_15a_checks": stage10_15a_checks,
            "claim_boundary": stage10_15a_boundary,
            "research_judgment": stage10_15a_evidence_design.get("research_judgment"),
            "status_note": stage10_15a_evidence_design.get(
                "status_note"
            ),
            "failures": stage10_15a_evidence_design.get("failures"),
        },
        "stage10_16_full_split_robustness": {
            "report": rel(STAGE10_16_FULL_SPLIT_ROBUSTNESS_REPORT),
            "split_table": rel(STAGE10_16_FULL_SPLIT_ROBUSTNESS_TABLE),
            "audit_markdown": rel(STAGE10_16_FULL_SPLIT_ROBUSTNESS_AUDIT_MD),
            "ready": stage10_16_split_robustness_ready,
            "stage10_16_checks": stage10_16_checks,
            "claim_boundary": stage10_16_boundary,
            "paper_table_split_names": stage10_16_split_robustness.get(
                "paper_table_split_names"
            ),
            "research_judgment": stage10_16_split_robustness.get("research_judgment"),
            "status_note": stage10_16_split_robustness.get(
                "status_note"
            ),
            "failures": stage10_16_split_robustness.get("failures"),
        },
        "stage10_17_paper_ablation_baseline": {
            "report": rel(STAGE10_17_PAPER_ABLATION_BASELINE_REPORT),
            "full_baseline_ablation_table": rel(STAGE10_17_FULL_BASELINE_ABLATION_TABLE),
            "component_control_table": rel(STAGE10_17_COMPONENT_CONTROL_TABLE),
            "audit_markdown": rel(STAGE10_17_PAPER_ABLATION_BASELINE_AUDIT_MD),
            "ready": stage10_17_ablation_baseline_ready,
            "stage10_17_checks": stage10_17_checks,
            "claim_boundary": stage10_17_boundary,
            "paper_ready_rows": stage10_17_paper_rows,
            "research_judgment": stage10_17_ablation_baseline.get("research_judgment"),
            "status_note": stage10_17_ablation_baseline.get(
                "status_note"
            ),
            "failures": stage10_17_ablation_baseline.get("failures"),
        },
        "stage10_18_paper_table_consolidation": {
            "report": rel(STAGE10_18_PAPER_TABLE_CONSOLIDATION_REPORT),
            "consolidated_main_table": rel(STAGE10_18_CONSOLIDATED_PAPER_MAIN_TABLE),
            "results_draft": rel(STAGE10_18_RESULTS_SECTION_DRAFT),
            "audit_markdown": rel(STAGE10_18_PAPER_TABLE_CONSOLIDATION_AUDIT_MD),
            "ready": stage10_18_paper_consolidation_ready,
            "stage10_18_checks": stage10_18_checks,
            "claim_boundary": stage10_18_boundary,
            "paper_main_claim": stage10_18_main_claim,
            "baseline_contrast": stage10_18_paper_consolidation.get("baseline_contrast"),
            "split_table_summary": stage10_18_paper_consolidation.get(
                "split_table_summary"
            ),
            "recovery_boundary": stage10_18_paper_consolidation.get("recovery_boundary"),
            "status_note": stage10_18_paper_consolidation.get(
                "status_note"
            ),
            "failures": stage10_18_paper_consolidation.get("failures"),
        },
        "stage11_0_learning_readiness": {
            "report": rel(STAGE11_0_LEARNING_READINESS_REPORT),
            "scene_split_manifest": rel(STAGE11_0_SCENE_SPLIT_MANIFEST),
            "oof_risk_decomposition_baseline": rel(STAGE11_0_OOF_RISK_DECOMPOSITION_BASELINE),
            "topk_recovery_ranking_audit": rel(STAGE11_0_TOPK_RECOVERY_RANKING_AUDIT),
            "learning_boundary_audit": rel(STAGE11_0_LEARNING_BOUNDARY_AUDIT_MD),
            "ready": stage11_0_learning_readiness_ready,
            "stage11_0_checks": stage11_0_checks,
            "claim_boundary": stage11_0_boundary,
            "main_result": stage11_0_main,
            "feature_coverage_summary": stage11_0_learning_readiness.get(
                "feature_coverage_summary"
            ),
            "scene_split_summary": stage11_0_learning_readiness.get("scene_split_summary"),
            "recovery_scene_split_summary": stage11_0_learning_readiness.get(
                "recovery_scene_split_summary"
            ),
            "risk_sample_summary": stage11_0_learning_readiness.get("risk_sample_summary"),
            "oof_risk_head_metrics": stage11_0_learning_readiness.get(
                "oof_risk_head_metrics"
            ),
            "topk_recovery_ranking_summary": stage11_0_topk,
            "research_judgment": stage11_0_learning_readiness.get("research_judgment"),
            "status_note": stage11_0_learning_readiness.get(
                "status_note"
            ),
            "failures": stage11_0_learning_readiness.get("failures"),
        },
        "stage11_1_policy_distillation": {
            "report": rel(STAGE11_1_POLICY_DISTILLATION_REPORT),
            "oof_predictions": rel(STAGE11_1_POLICY_DISTILLATION_OOF),
            "action_confusion": rel(STAGE11_1_POLICY_DISTILLATION_CONFUSION),
            "accept_threshold_audit": rel(STAGE11_1_POLICY_DISTILLATION_THRESHOLD_AUDIT),
            "feature_importance": rel(STAGE11_1_POLICY_DISTILLATION_FEATURE_IMPORTANCE),
            "audit_markdown": rel(STAGE11_1_POLICY_DISTILLATION_AUDIT_MD),
            "ready": stage11_1_policy_distillation_ready,
            "stage11_1_checks": stage11_1_checks,
            "claim_boundary": stage11_1_boundary,
            "main_result": stage11_1_main,
            "policy_action_distribution": stage11_1_policy_distillation.get(
                "policy_action_distribution"
            ),
            "distillation_metrics": stage11_1_policy_distillation.get(
                "distillation_metrics"
            ),
            "per_action_metrics": stage11_1_policy_distillation.get("per_action_metrics"),
            "accept_surrogate_summary": stage11_1_accept_summary,
            "research_judgment": stage11_1_policy_distillation.get("research_judgment"),
            "status_note": stage11_1_policy_distillation.get(
                "status_note"
            ),
            "failures": stage11_1_policy_distillation.get("failures"),
        },
        "stage12_cvpr_enhancement": {
            "stage12_1_risk_coverage": {
                "report": rel(STAGE12_1_RISK_COVERAGE_REPORT),
                "table": rel(STAGE12_1_RISK_COVERAGE_TABLE),
                "audit_markdown": rel(STAGE12_1_RISK_COVERAGE_AUDIT_MD),
                "ready": stage12_1_risk_coverage_ready,
                "main_result": stage12_1_main,
                "stage12_1_checks": stage12_1_checks,
                "claim_boundary": stage12_1_boundary,
                "research_judgment": stage12_1_risk_coverage.get("research_judgment"),
            },
            "stage12_2_method_formalization": {
                "report": rel(STAGE12_2_METHOD_FORMALIZATION_REPORT),
                "table": rel(STAGE12_2_METHOD_FORMALIZATION_TABLE),
                "method_contract": rel(STAGE12_2_METHOD_CONTRACT),
                "ready": stage12_2_method_formalization_ready,
                "stage12_2_checks": stage12_2_checks,
                "claim_boundary": stage12_2_boundary,
            },
            "stage12_3_i2pnet_transfer_preflight": {
                "report": rel(STAGE12_3_I2PNET_TRANSFER_REPORT),
                "table": rel(STAGE12_3_I2PNET_TRANSFER_TABLE),
                "audit_markdown": rel(STAGE12_3_I2PNET_TRANSFER_AUDIT_MD),
                "ready": stage12_3_i2pnet_preflight_ready,
                "candidate_compatibility": stage12_3_i2pnet_transfer.get(
                    "candidate_compatibility"
                ),
                "transfer_status": stage12_3_transfer_status,
                "stage12_3_checks": stage12_3_checks,
                "claim_boundary": stage12_3_boundary,
                "research_judgment": stage12_3_i2pnet_transfer.get("research_judgment"),
            },
            "stage12_4_second_downstream_preflight": {
                "report": rel(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_REPORT),
                "table": rel(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_TABLE),
                "audit_markdown": rel(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_AUDIT_MD),
                "ready": stage12_4_second_downstream_preflight_ready,
                "second_camera_sensitive_downstream_ready": bool(
                    stage12_4_second_downstream_checks.get(
                        "second_camera_sensitive_downstream_ready"
                    )
                ),
                "stage12_4_checks": stage12_4_second_downstream_checks,
                "claim_boundary": stage12_4_second_downstream_boundary,
                "research_judgment": stage12_4_second_downstream.get("research_judgment"),
            },
            "stage12_5_statistical_reliability": {
                "report": rel(STAGE12_5_STATISTICAL_RELIABILITY_REPORT),
                "table": rel(STAGE12_5_STATISTICAL_RELIABILITY_TABLE),
                "audit_markdown": rel(STAGE12_5_STATISTICAL_RELIABILITY_AUDIT_MD),
                "ready": stage12_5_statistical_reliability_ready,
                "main_result": stage12_5_main,
                "stage12_5_checks": stage12_5_checks,
                "claim_boundary": stage12_5_boundary,
                "research_judgment": stage12_5_statistical_reliability.get(
                    "research_judgment"
                ),
            },
            "stage12_6_cvpr_package": {
                "report": rel(STAGE12_6_CVPR_PACKAGE_REPORT),
                "claim_evidence_map": rel(STAGE12_6_CLAIM_EVIDENCE_MAP),
                "results_addendum": rel(STAGE12_6_RESULTS_ADDENDUM),
                "method_overview_svg": rel(STAGE12_6_METHOD_OVERVIEW_SVG),
                "ready": stage12_6_cvpr_package_ready,
                "main_result": stage12_6_main,
                "stage12_6_checks": stage12_6_checks,
                "claim_boundary": stage12_6_boundary,
                "research_judgment": stage12_6_cvpr_package.get("research_judgment"),
                "status_note": stage12_6_cvpr_package.get(
                    "status_note"
                ),
            },
        },
        "stage13_generalization": {
            "stage13_status": stage13_generalization_status,
            "addendum": {
                "report": rel(STAGE13_GENERALIZATION_ADDENDUM_REPORT),
                "claim_table": rel(STAGE13_GENERALIZATION_CLAIM_TABLE),
                "markdown": rel(STAGE13_GENERALIZATION_ADDENDUM_MD),
                "ready": stage13_generalization_addendum_ready,
                "stage13_checks": stage13_generalization_checks,
                "claim_boundary": stage13_generalization_boundary,
                "research_judgment": stage13_generalization.get("research_judgment"),
                "status_note": stage13_generalization.get(
                    "status_note"
                ),
            },
            "i2pnet_frozen_policy_transfer": {
                "report": rel(STAGE13_I2PNET_FROZEN_TRANSFER_REPORT),
                "policy_bucket_table": rel(STAGE13_I2PNET_POLICY_BUCKET_TABLE),
                "audit_markdown": rel(STAGE13_I2PNET_FROZEN_TRANSFER_AUDIT_MD),
                "audit_ready": stage13_i2pnet_audit_ready,
                "ready": stage13_i2pnet_materialized,
                "candidate_rows": int(stage13_i2pnet_transfer.get("candidate_rows", 0) or 0),
                "metric_harm_rows": int(stage13_i2pnet_transfer.get("metric_harm_rows", 0) or 0),
                "effect_label_rows": int(stage13_i2pnet_transfer.get("effect_label_rows", 0) or 0),
                "policy_transfer_rows": int(
                    stage13_i2pnet_transfer.get("policy_transfer_rows", 0) or 0
                ),
                "transfer_status": stage13_i2pnet_transfer.get("transfer_status"),
                "raw_transfer_ready": bool(stage13_i2pnet_transfer.get("raw_transfer_ready")),
                "v6_quality_ready": bool(stage13_i2pnet_transfer.get("v6_quality_ready")),
                "dense_token_rows": int(
                    stage13_i2pnet_transfer.get("dense_token_rows", 0) or 0
                ),
                "blockers": stage13_i2pnet_transfer.get("blockers"),
                "raw_transfer_failures": stage13_i2pnet_transfer.get("raw_transfer_failures"),
                "harmful_no_risk_contamination": stage13_i2pnet_transfer.get(
                    "harmful_no_risk_contamination"
                ),
                "stage13_checks": stage13_i2pnet_checks,
                "claim_boundary": stage13_i2pnet_boundary,
            },
            "i2pnet_candidate_semantics": {
                "report": rel(STAGE13_I2PNET_CANDIDATE_SEMANTICS_REPORT),
                "audit_markdown": rel(STAGE13_I2PNET_CANDIDATE_SEMANTICS_AUDIT_MD),
                "ready": stage13_i2pnet_semantics_ready,
                "calibguard_current_candidate_semantics_valid": (
                    stage13_i2pnet_semantics_valid
                ),
                "primary_blocker": stage13_i2pnet_semantics_diagnosis.get(
                    "primary_blocker"
                ),
                "diagnosis": stage13_i2pnet_semantics_diagnosis,
            },
            "second_downstream": {
                "report": rel(STAGE13_SECOND_DOWNSTREAM_REPORT),
                "route_table": rel(STAGE13_SECOND_DOWNSTREAM_TABLE),
                "audit_markdown": rel(STAGE13_SECOND_DOWNSTREAM_AUDIT_MD),
                "ready": stage13_second_attempt_ready,
                "second_camera_sensitive_downstream_ready": bool(
                    stage13_second_downstream.get("second_camera_sensitive_downstream_ready")
                ),
                "bounded_blocker": bool(stage13_second_downstream.get("bounded_blocker")),
                "stage13_checks": stage13_second_checks,
                "claim_boundary": stage13_second_boundary,
            },
        },
        "stage13_5_rule_baseline": {
            "report": rel(STAGE13_5_RULE_BASELINE_FREEZE_REPORT),
            "baseline_table": rel(STAGE13_5_RULE_BASELINE_TABLE),
            "policy_contract": rel(STAGE13_5_RULE_POLICY_CONTRACT),
            "ready": stage13_5_rule_freeze_ready,
            "main_result": stage13_5_contract.get("main_result"),
            "claim_boundary": stage13_5_boundary,
            "research_judgment": stage13_5_rule_freeze.get("research_judgment"),
            "status_note": stage13_5_rule_freeze.get(
                "status_note"
            ),
        },
        "stage14_ssl": {
            "manifest": {
                "report": rel(STAGE14_SSL_MANIFEST_REPORT),
                "manifest": rel(STAGE14_SSL_MANIFEST),
                "leakage_audit": rel(STAGE14_SSL_LEAKAGE_AUDIT),
                "ready": stage14_ssl_manifest_ready,
                "stats": stage14_manifest_stats,
                "claim_boundary": stage14_manifest_boundary,
            },
            "training": {
                "report": rel(STAGE14_SSL_TRAINING_REPORT),
                "embeddings": rel(STAGE14_SSL_EMBEDDINGS),
                "embedding_index": rel(STAGE14_SSL_EMBEDDING_INDEX),
                "ready": stage14_ssl_training_ready,
                "training": stage14_training_payload,
                "claim_boundary": stage14_training_claim,
            },
            "representation_audit": {
                "report": rel(STAGE14_SSL_REPRESENTATION_AUDIT),
                "ready": stage14_ssl_representation_ready,
                "embedding_stats": stage14_ssl_audit.get("embedding_stats"),
                "claim_boundary": stage14_audit_boundary,
            },
        },
        "stage15_ssl": {
            "report": rel(STAGE15_SSL_EXTENSION_REPORT),
            "retrieval_table": rel(STAGE15_SSL_RETRIEVAL_TABLE),
            "topk_table": rel(STAGE15_SSL_TOPK_TABLE),
            "ready": stage15_ssl_extension_ready,
            "label_coverage": stage15_ssl_extension.get("label_coverage"),
            "zero_harmful_topk_audit": stage15_topk,
            "extension_verdict": stage15_ssl_extension.get("extension_verdict"),
            "claim_boundary": stage15_boundary,
            "research_judgment": stage15_ssl_extension.get("research_judgment"),
            "status_note": stage15_ssl_extension.get(
                "status_note"
            ),
        },
        "stage16_observable_manifold": {
            "manifest_report": rel(STAGE16_OBSERVABLE_MANIFEST_REPORT),
            "manifest": rel(STAGE16_OBSERVABLE_MANIFEST),
            "complement_index_freeze": rel(STAGE16_COMPLEMENT_INDEX_FREEZE),
            "utility_normalization_audit": rel(STAGE16_UTILITY_NORMALIZATION_AUDIT),
            "invariance_sensitivity_report": rel(STAGE16_INVARIANCE_SENSITIVITY_REPORT),
            "mask_alignment_audit": rel(STAGE16_MASK_ALIGNMENT_AUDIT),
            "training_report": rel(STAGE16_TRAINING_REPORT),
            "expansion_curve": rel(STAGE16_EXPANSION_CURVE),
            "final_audit_report": rel(STAGE16_FINAL_AUDIT_REPORT),
            "manifest_ready": stage16_observable_manifest_ready,
            "training_ready": stage16_training_ready,
            "final_audit_ready": stage16_final_audit_ready,
            "manifest_stats": stage16_manifest.get("stats"),
            "complement_source": stage16_expansion.get("complement_source"),
            "strict_complement_rows": stage16_expansion.get("strict_complement_rows"),
            "diagnostic_complement_rows": stage16_expansion.get("diagnostic_complement_rows"),
            "strong_expansion_claim_eligible": stage16_expansion.get(
                "strong_expansion_claim_eligible"
            ),
            "claim_status": stage16_expansion.get("claim_status"),
            "first_harmful_rank": stage16_expansion.get("first_harmful_rank"),
            "hard_lock_checks": stage16_locks,
            "claim_boundary": stage16_final_boundary,
            "research_judgment": stage16_final.get("research_judgment"),
            "status_note": stage16_final.get("status_note"),
        },
        "stage16_2_freedom_identifiability": {
            "report": rel(STAGE16_2_FREEDOM_REPORT),
            "expansion_curve": rel(STAGE16_2_FREEDOM_EXPANSION_CURVE),
            "within_bucket_table": rel(STAGE16_2_WITHIN_BUCKET_TABLE),
            "rank_transform_table": rel(STAGE16_2_RANK_TRANSFORM_TABLE),
            "ready": stage16_2_freedom_ready,
            "verdict": stage16_2_verdict,
            "row_summary": stage16_2_freedom.get("row_summary"),
            "projection_baseline": stage16_2_freedom.get("projection_baseline"),
            "rule_distance_independence": stage16_2_freedom.get(
                "rule_distance_independence"
            ),
            "within_bucket_residual_structure": stage16_2_freedom.get(
                "within_bucket_residual_structure"
            ),
            "rank_invariance_under_rule_preserving_transform": stage16_2_freedom.get(
                "rank_invariance_under_rule_preserving_transform"
            ),
            "claim_boundary": stage16_2_boundary,
            "research_judgment": stage16_2_freedom.get("research_judgment"),
            "status_note": stage16_2_freedom.get(
                "status_note"
            ),
        },
        "stage17_acceptance_field": {
            "report": rel(STAGE17_ACCEPTANCE_FIELD_REPORT),
            "ablation_table": rel(STAGE17_ACCEPTANCE_FIELD_ABLATION),
            "geometry_audit": rel(STAGE17_ACCEPTANCE_FIELD_GEOMETRY),
            "calibration_curve": rel(STAGE17_ACCEPTANCE_FIELD_CALIBRATION),
            "ready": stage17_acceptance_field_ready,
            "verdict": stage17_acceptance_field.get("verdict"),
            "selected_lambda": (stage17_acceptance_field.get("calibration") or {}).get("selected_lambda"),
            "selected_tau": (stage17_acceptance_field.get("calibration") or {}).get("selected_tau"),
            "hard_gate": stage17_hard_gate,
            "full_68298_audit": ((stage17_acceptance_field.get("results") or {}).get("full_68298_audit") or {}),
            "geometry": stage17_acceptance_field.get("geometry"),
            "claim_boundary": stage17_boundary,
        },
        "stage18a_cvpr_closure": {
            "report": rel(STAGE18A_CVPR_CLOSURE_REPORT),
            "safety_basin_report": rel(STAGE18A_SAFETY_BASIN_REPORT),
            "safety_recall_pareto": rel(STAGE18A_SAFETY_RECALL_PARETO),
            "boundary_stress_curve": rel(STAGE18A_BOUNDARY_STRESS_CURVE),
            "recovery_decomposition_curve": rel(STAGE18A_RECOVERY_DECOMPOSITION_CURVE),
            "audit_md": rel(STAGE18A_CLOSURE_AUDIT_MD),
            "ready": stage18a_cvpr_closure_ready,
            "main_result": stage18a_cvpr_closure.get("main_result"),
            "pareto_summary": stage18a_pareto,
            "boundary_summary": stage18a_boundary_summary,
            "checks": stage18a_checks,
            "claim_boundary": stage18a_claim_boundary,
        },
        "stage18b_reviewer_risk_reduction": {
            "report": rel(STAGE18B_CVPR_REVIEWER_RISK_REPORT),
            "cross_distribution_stability": rel(STAGE18B_CROSS_DISTRIBUTION),
            "minimal_sufficiency_ablation": rel(STAGE18B_MINIMAL_SUFFICIENCY),
            "strong_learning_baselines": rel(STAGE18B_STRONG_LEARNING),
            "confidence_calibration_curve": rel(STAGE18B_CONFIDENCE_CALIBRATION),
            "confidence_calibration_summary": rel(STAGE18B_CONFIDENCE_CALIBRATION_SUMMARY),
            "accept_confidence_histogram": rel(STAGE18B_ACCEPT_CONFIDENCE_HISTOGRAM),
            "boundary_hardness_curve": rel(STAGE18B_BOUNDARY_HARDNESS),
            "basin_geometry_projection": rel(STAGE18B_BASIN_GEOMETRY_PROJECTION),
            "basin_geometry_summary": rel(STAGE18B_BASIN_GEOMETRY_SUMMARY),
            "audit_md": rel(STAGE18B_AUDIT_MD),
            "ready": stage18b_reviewer_risk_ready,
            "main_result": stage18b_reviewer_risk.get("main_result"),
            "summaries": stage18b_summaries,
            "checks": stage18b_checks,
            "ready_conditions": stage18b_ready_conditions,
            "claim_boundary": stage18b_claim_boundary,
        },
        "stage18c_generalization_closure": {
            "report": rel(STAGE18C_GENERALIZATION_CLOSURE_REPORT),
            "downstream2_report": rel(STAGE18C_DOWNSTREAM2_REPORT),
            "i2pnet_transfer_report": rel(STAGE18C_I2PNET_TRANSFER_REPORT),
            "mv2d_calibration_contract": rel(STAGE18C_MV2D_CONTRACT),
            "mv2d_extrinsic_sensitivity_smoke": rel(STAGE18C_MV2D_SMOKE),
            "downstream2_metric_noise_floor": rel(STAGE18C_DOWNSTREAM2_NOISE),
            "downstream2_candidate_manifest": rel(STAGE18C_DOWNSTREAM2_MANIFEST),
            "downstream2_effect_labels": rel(STAGE18C_DOWNSTREAM2_LABELS),
            "downstream2_transfer_audit": rel(STAGE18C_DOWNSTREAM2_AUDIT),
            "i2pnet_candidate_contract": rel(STAGE18C_I2PNET_CONTRACT),
            "i2pnet_compatible_subset": rel(STAGE18C_I2PNET_COMPATIBLE),
            "audit_md": rel(STAGE18C_AUDIT_MD),
            "ready": stage18c_generalization_ready,
            "generalization_claim_level": stage18c_generalization_closure.get(
                "generalization_claim_level"
            ),
            "downstream2_extrinsic_sensitive": stage18c_generalization_closure.get(
                "downstream2_extrinsic_sensitive"
            ),
            "downstream2_metric_noise_floor_estimated": stage18c_generalization_closure.get(
                "downstream2_metric_noise_floor_estimated"
            ),
            "i2pnet_coordinate_contract_passed": stage18c_generalization_closure.get(
                "i2pnet_coordinate_contract_passed"
            ),
            "i2pnet_projection_magnitude_checked": stage18c_generalization_closure.get(
                "i2pnet_projection_magnitude_checked"
            ),
            "d0": stage18c_downstream_d0,
            "i2pnet_transfer_status": stage18c_i2pnet_transfer.get("transfer_status"),
            "claim_boundary": stage18c_claim_boundary,
        },
        "stage18d_simulated_update_selection": {
            "report": rel(STAGE18D_SIMULATED_UPDATE_REPORT),
            "i2pnet_transfer_report": rel(STAGE18D_I2PNET_REPORT),
            "gtperturb_transfer_report": rel(STAGE18D_GTPERTURB_REPORT),
            "i2pnet_candidate_contract": rel(STAGE18D_I2PNET_CONTRACT),
            "i2pnet_magnitude_bins": rel(STAGE18D_I2PNET_BINS),
            "i2pnet_policy_audit": rel(STAGE18D_I2PNET_POLICY),
            "gtperturb_candidate_manifest": rel(STAGE18D_GTPERTURB_MANIFEST),
            "gtperturb_effect_labels": rel(STAGE18D_GTPERTURB_LABELS),
            "gtperturb_policy_audit": rel(STAGE18D_GTPERTURB_POLICY),
            "gtperturb_magnitude_bins": rel(STAGE18D_GTPERTURB_BINS),
            "unified_audit": rel(STAGE18D_UNIFIED_AUDIT),
            "ready": stage18d_generalization_ready,
            "full_audit": bool(stage18d_simulated_update.get("full_audit")),
            "main_result_unchanged": stage18d_main_result,
            "protocol_summaries": stage18d_protocols,
            "reference_boundary": stage18d_reference_boundary,
            "claim_boundary": stage18d_boundary,
            "stage18c_relationship": stage18d_simulated_update.get("stage18c_relationship"),
        },
        "semantic_quality": {
            "smoke_audit": rel(SEMANTIC_QUALITY_AUDIT),
            "ordinary_audit": rel(SEMANTIC_QUALITY_AUDIT_ORDINARY),
            "smoke_ready": bool(quality.get("ready")),
            "ordinary_ready": bool(quality_ordinary.get("ready")),
            "smoke_frames": int(quality.get("frames_analyzed", 0) or 0),
            "ordinary_frames": int(quality_ordinary.get("frames_analyzed", 0) or 0),
        },
        "stage6_boundary": {
            "audit": rel(STAGE6_BOUNDARY_AUDIT),
            "ready": stage6_ready,
            "allowed_inputs": stage6_boundary.get("allowed_inputs", []),
            "forbidden_inputs": stage6_boundary.get("forbidden_inputs", []),
        },
        "stage7_semantic_regions": {
            "audit": rel(STAGE7_SEMANTIC_REGIONS_AUDIT),
            "ready": stage7_ready,
            "smoke_frames": stage7_semantic_regions.get("quality_audits", {})
            .get("smoke", {})
            .get("frames_analyzed"),
            "ordinary_frames": stage7_semantic_regions.get("quality_audits", {})
            .get("ordinary_256", {})
            .get("frames_analyzed"),
            "smoke_semantic_component_tokens": stage7_semantic_regions.get("evidence_scans", {})
            .get("smoke", {})
            .get("semantic_component_tokens"),
            "ordinary_semantic_component_tokens": stage7_semantic_regions.get("evidence_scans", {})
            .get("ordinary_2048", {})
            .get("semantic_component_tokens"),
        },
        "stage8_temporal_window": {
            "audit": rel(STAGE8_TEMPORAL_WINDOW_AUDIT),
            "cleanliness_audit": rel(STAGE8_CLEANLINESS_AUDIT),
            "ready": stage8_ready,
            "clean": stage8_clean,
            "radius1_candidate_coverage": stage8_temporal_window.get("recomputed_temporal_summary", {})
            .get("window_radius_summary", {})
            .get("1", {})
            .get("candidate_sample_fraction"),
            "candidate_rows": stage8_temporal_window.get("candidate_cache", {}).get("candidate_rows"),
            "ordinary_complete_window_rows": stage8_temporal_window.get("stage9_consumers", {})
            .get("ordinary_2048", {})
            .get("complete_window_rows"),
            "boundary": stage8_temporal_window.get("boundary"),
        },
        "stage10_policy": {
            "tuning_report": rel(STAGE10_POLICY_TUNING),
            "decision_file": rel(STAGE10_POLICY_DECISIONS),
            "ready": stage10_ready,
            "selected_profile": stage10_policy.get("selected_policy", {}).get("profile"),
            "target_accept_fraction": stage10_policy.get("selected_policy", {}).get("target_accept_fraction"),
            "harmful_accept_rate": stage10_policy.get("selected_policy", {}).get("harmful_accept_rate"),
            "beneficial_retention": stage10_policy.get("selected_policy", {}).get("beneficial_retention"),
            "hard_pair_pairwise_accuracy": stage10_policy.get("selected_policy", {})
            .get("hard_pair_smoke", {})
            .get("pairwise_accuracy"),
        },
        "failures": failures,
    }
    return mark_historical_actions(state)


def write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
