#!/usr/bin/env python3
"""Check CalibGuard workspace consistency for the local-pair route."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.historical_invalidation import (  # noqa: E402
    classify_label_leakage_incident,
    partition_legacy_failures,
)


OUTPUT = ROOT / "outputs" / "workspace_consistency_audit.json"
LABEL_LEAKAGE_INCIDENT = ROOT / "outputs" / "aaai_p3_label_leakage_incident.json"
HYGIENE_SCRIPT = ROOT / "scripts" / "audit_workspace_hygiene.py"
HYGIENE_OUTPUT = ROOT / "outputs" / "workspace_hygiene_audit.json"
VISUALIZATION_AUDIT_SCRIPT = ROOT / "scripts" / "audit_readme_visualization_integrity.py"
VISUALIZATION_AUDIT_OUTPUT = ROOT / "outputs" / "readme_visualization_integrity_audit.json"
STAGE0_2_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage0_2_freeze.py"
STAGE0_2_FREEZE_OUTPUT = ROOT / "outputs" / "stage0_2_freeze_audit.json"
STAGE3_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage3_freeze.py"
STAGE3_FREEZE_OUTPUT = ROOT / "outputs" / "stage3_freeze_audit.json"
STAGE4_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage4_freeze.py"
STAGE4_FREEZE_OUTPUT = ROOT / "outputs" / "stage4_freeze_audit.json"
STAGE5_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage5_freeze.py"
STAGE5_FREEZE_OUTPUT = ROOT / "outputs" / "stage5_freeze_audit.json"
STAGE6_BOUNDARY_SCRIPT = ROOT / "scripts" / "audit_stage6_prewriteback_boundary.py"
STAGE6_BOUNDARY_OUTPUT = ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"
STAGE0_7_CLEANLINESS_SCRIPT = ROOT / "scripts" / "audit_stage0_7_cleanliness.py"
STAGE0_7_CLEANLINESS_OUTPUT = ROOT / "outputs" / "stage0_7_cleanliness_audit.json"
STAGE7_SEMANTIC_REGIONS_SCRIPT = ROOT / "scripts" / "audit_stage7_semantic_regions_freeze.py"
STAGE7_SEMANTIC_REGIONS_OUTPUT = ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json"
STAGE8_TEMPORAL_WINDOW_SCRIPT = ROOT / "scripts" / "audit_stage8_temporal_window_freeze.py"
STAGE8_TEMPORAL_WINDOW_OUTPUT = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"
STAGE8_CLEANLINESS_SCRIPT = ROOT / "scripts" / "audit_stage8_cleanliness.py"
STAGE8_CLEANLINESS_OUTPUT = ROOT / "outputs" / "stage8_cleanliness_audit.json"
STAGE9_INTERFACE_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage9_repaired_positive_interface_freeze.py"
STAGE9_INTERFACE_FREEZE_OUTPUT = ROOT / "outputs" / "stage9_repaired_positive_interface_freeze_audit.json"
STAGE9_LONGER_WINDOW_SCRIPT = ROOT / "scripts" / "audit_stage9_longer_window_temporal_accumulation.py"
STAGE9_LONGER_WINDOW_OUTPUT = ROOT / "outputs" / "stage9_longer_window_temporal_accumulation_audit.json"
STAGE9_RWISE_ALIGNMENT_SCRIPT = ROOT / "scripts" / "audit_stage9_rwise_evidence_alignment.py"
STAGE9_RWISE_ALIGNMENT_OUTPUT = ROOT / "outputs" / "stage9_rwise_evidence_alignment_audit.json"
STAGE9_V3_GEOMETRIC_FEASIBILITY_SCRIPT = ROOT / "scripts" / "audit_stage9_v3_r_aware_geometric_evidence_feasibility.py"
STAGE9_V3_GEOMETRIC_FEASIBILITY_OUTPUT = (
    ROOT / "outputs" / "stage9_v3_r_aware_geometric_evidence_feasibility_audit.json"
)
STAGE9_V3_RAW_GEOMETRIC_GENERATOR = ROOT / "scripts" / "generate_stage9_v3_raw_geometric_evidence.py"
STAGE9_V3_RAW_GEOMETRIC_SCRIPT = ROOT / "scripts" / "audit_stage9_v3_raw_geometric_evidence.py"
STAGE9_V3_RAW_POSITIVE_CLUSTER_SCRIPT = ROOT / "scripts" / "inspect_stage9_v3_raw_geometric_positive_clusters.py"
STAGE9_V3_RAW_GEOMETRIC_EVIDENCE = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
STAGE9_V3_RAW_GEOMETRIC_REPORT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048_report.json"
STAGE9_V3_RAW_GEOMETRIC_AUDIT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_audit.json"
STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION = (
    ROOT / "outputs" / "stage9_v3_raw_geometric_positive_cluster_inspection.json"
)
STAGE9_V4_3D_OCCUPANCY_GENERATOR = ROOT / "scripts" / "generate_stage9_v4_multisweep_3d_occupancy_evidence.py"
STAGE9_V4_3D_OCCUPANCY_SCRIPT = ROOT / "scripts" / "audit_stage9_v4_multisweep_3d_occupancy_evidence.py"
STAGE9_V4_3D_POSITIVE_CLUSTER_SCRIPT = ROOT / "scripts" / "inspect_stage9_v4_3d_positive_clusters.py"
STAGE9_V4_3D_OCCUPANCY_EVIDENCE = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
STAGE9_V4_3D_OCCUPANCY_REPORT = (
    ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048_report.json"
)
STAGE9_V4_3D_OCCUPANCY_AUDIT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_audit.json"
STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION = ROOT / "outputs" / "stage9_v4_3d_positive_cluster_inspection.json"
STAGE9_V5_FULL_SENSOR_GENERATOR = ROOT / "scripts" / "generate_stage9_v5_full_sensor_feature_cache.py"
STAGE9_V5_FULL_SENSOR_AUDIT_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_full_sensor_pairwise_evidence.py"
STAGE9_V5_FULL_SENSOR_CLUSTER_SCRIPT = ROOT / "scripts" / "inspect_stage9_v5_full_sensor_positive_clusters.py"
STAGE9_V5_FULL_SENSOR_FEATURE_CACHE = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
STAGE9_V5_FULL_SENSOR_REPORT = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048_report.json"
STAGE9_V5_FULL_SENSOR_AUDIT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"
STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION = (
    ROOT / "outputs" / "stage9_v5_full_sensor_positive_cluster_inspection.json"
)
STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_SCRIPT = ROOT / "scripts" / "inspect_stage9_v5_full_sensor_harmful_leakage.py"
STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION = (
    ROOT / "outputs" / "stage9_v5_full_sensor_harmful_leakage_inspection.json"
)
STAGE9_V5_1_LOCAL_ALIGNMENT_GENERATOR = ROOT / "scripts" / "generate_stage9_v5_1_local_alignment_feature_cache.py"
STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v5_1_local_alignment_and_harm_suppression.py"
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
STAGE9_V5_2_DENSE_CORRESPONDENCE_GENERATOR = ROOT / "scripts" / "generate_stage9_v5_2_dense_correspondence_tokens.py"
STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_2_dense_correspondence_alignment.py"
STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY_SCRIPT = ROOT / "scripts" / "inspect_stage9_v5_2_harmful_leakage_replay.py"
STAGE9_V5_2_SAFE_DENSE_GATE_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_2_safe_dense_gate.py"
STAGE9_V5_2_DENSE_COMPRESSION_LOSS_SCRIPT = ROOT / "scripts" / "inspect_stage9_v5_2_dense_compression_loss.py"
STAGE9_V5_3_DENSE_TOKEN_SET_GENERATOR = ROOT / "scripts" / "generate_stage9_v5_3_dense_token_set_dataset.py"
STAGE9_V5_3_TOPK_RISK_VETO_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_3_topk_risk_veto_aggregator.py"
STAGE9_V5_3_POSITIVE_CLUSTER_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_3_positive_cluster_aggregator.py"
STAGE9_V5_3_FAILURE_MODES_SCRIPT = ROOT / "scripts" / "inspect_stage9_v5_3_gate_failure_modes.py"
STAGE9_V5_4_SAFE_POSITIVE_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_4_safe_positive_token_scoring.py"
STAGE9_V5_4_RWISE_ALIGNMENT_SCRIPT = ROOT / "scripts" / "inspect_stage9_v5_4_rwise_token_alignment.py"
STAGE9_V5_4_VETO_PRESERVING_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_4_veto_preserving_gate.py"
STAGE9_V5_5_BENEFICIAL_VISIBILITY_SCRIPT = (
    ROOT / "scripts" / "inspect_stage9_v5_5_beneficial_visibility_attribution.py"
)
STAGE9_V5_5_FRONT_VS_BEV_SCRIPT = ROOT / "scripts" / "audit_stage9_v5_5_front_vs_bev_visibility_gap.py"
STAGE9_V5_5_MULTICAM_VISIBILITY_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v5_5_multicam_candidate_visibility_probe.py"
)
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_SCRIPT = (
    ROOT / "scripts" / "generate_stage9_v6_multicam_semantic_cache_probe.py"
)
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v6_multicam_semantic_cache_quality.py"
)
STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v6_visibility_guided_dense_correspondence_probe.py"
)
STAGE9_V6_CONTAMINATION_SCRIPT = ROOT / "scripts" / "inspect_stage9_v6_multicam_gate_contamination.py"
STAGE9_V6_CAMERA_AGREEMENT_DENSITY_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v6_camera_agreement_and_density_normalization.py"
)
STAGE9_V6_CAMERAWISE_RISK_VETO_SCRIPT = ROOT / "scripts" / "audit_stage9_v6_camerawise_risk_veto.py"
STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v6_1_veto_preserving_multicam_gate.py"
)
STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_SCRIPT = (
    ROOT / "scripts" / "audit_stage9_v6_1_plus_cvpr_robustness.py"
)
STAGE10_SMALL_SCOPE_SCRIPT = ROOT / "scripts" / "audit_stage10_small_scope_prototype_v6_coverage.py"
STAGE10_SMALL_SCOPE_ANALYSIS_SCRIPT = (
    ROOT / "scripts" / "analyze_stage10_small_scope_v6_prototype_boundaries.py"
)
STAGE10_1_MULTICAM_EXPANSION_SCRIPT = (
    ROOT / "scripts" / "audit_stage10_1_ordinary_1950_multicam_expansion.py"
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
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT = (
    ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe_report.json"
)
STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY = (
    ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_quality_audit.json"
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
STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY = (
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
STAGE10_3_SECONDARY_RISK_DEFER_AUDIT = ROOT / "outputs" / "stage10_3_secondary_risk_defer_audit.json"
STAGE10_3_R_AWARE_ACCEPT_SPLIT_AUDIT = ROOT / "outputs" / "stage10_3_r_aware_accept_split_audit.json"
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
STAGE10_6_QUALITY_SPLIT_ACTION_TABLE = ROOT / "outputs" / "stage10_6_quality_split_action_table.json"
STAGE10_6_TARGETED_VETO_PROBE_AUDIT = ROOT / "outputs" / "stage10_6_targeted_veto_probe_audit.json"
STAGE10_6_QUALITY_SPLIT_REPORT = (
    ROOT / "outputs" / "stage10_6_quality_split_and_targeted_veto_report.json"
)
STAGE10_7_QUALITY_BUCKET_TRIGGER_AUDIT = (
    ROOT / "outputs" / "stage10_7_quality_bucket_prewriteback_trigger_audit.json"
)
STAGE10_8_FINAL_POLICY_TABLE_FREEZE = (
    ROOT / "outputs" / "stage10_8_final_policy_table_freeze_report.json"
)
STAGE10_10_PAPER_TABLE_AND_DEFER_COST = (
    ROOT / "outputs" / "stage10_10_paper_table_and_defer_cost_report.json"
)
STAGE10_11_FULL_RUN_READINESS = ROOT / "outputs" / "stage10_11_full_run_readiness.json"
STAGE10_12_LOW_DISK_RUN_REPORT = ROOT / "outputs" / "stage10_12_full_68298_low_disk_run_report.json"
STAGE10_12_FROZEN_TRANSFER_REPORT = (
    ROOT / "outputs" / "stage10_12_full_68298_frozen_transfer_report.json"
)
STAGE10_12_FINAL_AUDIT_SUMMARY = (
    ROOT / "outputs" / "stage10_12_full_68298_final_audit_summary.json"
)
STAGE10_13_FULL_DEFER_TAXONOMY = ROOT / "outputs" / "stage10_13_full_defer_taxonomy_report.json"
STAGE10_13_FULL_DEFER_TAXONOMY_TABLE = (
    ROOT / "outputs" / "stage10_13_full_defer_taxonomy_table.csv"
)
STAGE10_13_LOW_RISK_RECOVERY_CANDIDATES = (
    ROOT / "outputs" / "stage10_13_low_risk_recovery_candidates.csv"
)
STAGE10_13_FULL_DEFER_TAXONOMY_AUDIT_MD = (
    ROOT / "outputs" / "stage10_13_full_defer_taxonomy_audit.md"
)
STAGE10_14_RECOVERY_POOL_AUTOPSY = ROOT / "outputs" / "stage10_14_recovery_pool_autopsy_report.json"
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
STAGE10_15A_EVIDENCE_DESIGN_REPORT = ROOT / "outputs" / "stage10_15a_evidence_design_report.json"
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
STAGE13_I2PNET_STAGE9_V2_ROWS = ROOT / "outputs" / "stage13_i2pnet_stage9_v2.jsonl"
STAGE13_I2PNET_STAGE9_V2_REPORT = ROOT / "outputs" / "stage13_i2pnet_stage9_v2_report.json"
STAGE13_I2PNET_V5_3_ROWS = (
    ROOT / "outputs" / "stage13_i2pnet_v5_3_dense_token_set_dataset.jsonl"
)
STAGE13_I2PNET_V5_3_REPORT = (
    ROOT / "outputs" / "stage13_i2pnet_v5_3_dense_token_set_dataset_report.json"
)
STAGE13_I2PNET_V6_ROWS = ROOT / "outputs" / "stage13_i2pnet_multicam_semantic_cache.jsonl"
STAGE13_I2PNET_V6_QUALITY = (
    ROOT / "outputs" / "stage13_i2pnet_multicam_semantic_cache_quality_audit.json"
)
STAGE13_I2PNET_VISIBILITY_ROWS = (
    ROOT / "outputs" / "stage13_i2pnet_visibility_guided_probe.jsonl"
)
STAGE13_I2PNET_VISIBILITY_REPORT = (
    ROOT / "outputs" / "stage13_i2pnet_visibility_guided_probe_audit.json"
)
STAGE13_I2PNET_RAW_TRANSFER_REPORT = (
    ROOT / "outputs" / "stage13_i2pnet_policy_transfer_raw_report.json"
)
STAGE13_I2PNET_METRIC_HARM_RESULTS = (
    ROOT / "outputs" / "i2pnet_bevfusion_metric_harm_10sweep.jsonl"
)
STAGE13_I2PNET_STAGE5_LABELS = (
    ROOT / "outputs" / "i2pnet_stage5_risk_optimal_effect_labels.jsonl"
)
STAGE13_I2PNET_STAGE5_LABEL_REPORT = (
    ROOT / "outputs" / "i2pnet_stage5_risk_optimal_effect_labels_report.json"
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
STAGE18E_MULTI_UPSTREAM_REPORT = ROOT / "outputs" / "stage18e_multi_upstream_generalization_report.json"
STAGE18E_MULTI_UPSTREAM_CONTRACT = ROOT / "outputs" / "stage18e_multi_upstream_contract_audit.csv"
STAGE18E_MULTI_UPSTREAM_LADDER = ROOT / "outputs" / "stage18e_multi_upstream_generalization_ladder.csv"
STAGE18E_MULTI_UPSTREAM_SMOKE_MANIFEST = ROOT / "outputs" / "stage18e_multi_upstream_manifest_smoke.jsonl"
STAGE18F_I2PNET_NATURAL_REPORT = ROOT / "outputs" / "stage18f_i2pnet_natural_transfer_report.json"
STAGE18F_I2PNET_NATURAL_CONTRACT = ROOT / "outputs" / "stage18f_i2pnet_natural_contract_audit.csv"
STAGE18F_I2PNET_NATURAL_COMPATIBLE = ROOT / "outputs" / "stage18f_i2pnet_natural_compatible_subset_manifest.csv"
STAGE18G_UNIVERSAL_POOL_REPORT = ROOT / "outputs" / "stage18g_universal_common_input_protocol_report.json"
STAGE18G_UNIVERSAL_POOL_MANIFEST = ROOT / "outputs" / "stage18g_universal_upstream_pool_manifest.csv"
STAGE18G_COVERAGE_AUDIT = ROOT / "outputs" / "stage18g_upstream_pool_coverage_audit.csv"
STAGE18G_MISSING_SAMPLES = ROOT / "outputs" / "stage18g_upstream_pool_missing_samples.csv"
STAGE18G_COMMON_INPUT_CANDIDATES = ROOT / "outputs" / "stage18g_common_input_candidate_manifest.csv"
STAGE18H_I2PNET_NATURAL_REPORT = ROOT / "outputs" / "stage18h_i2pnet_natural_effect_label_report.json"
STAGE18H_I2PNET_NATURAL_MANIFEST = ROOT / "outputs" / "stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl"
STAGE18H_I2PNET_NATURAL_METRIC_HARM = ROOT / "outputs" / "stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl"
STAGE18H_I2PNET_NATURAL_LABELS = ROOT / "outputs" / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT = ROOT / "outputs" / "stage18h_i2pnet_natural_direct_writeback_audit.csv"
STAGE18H_I2PNET_NATURAL_BINS = ROOT / "outputs" / "stage18h_i2pnet_natural_magnitude_bins.csv"
STAGE18H_I2PNET_NATURAL_COMPATIBLE = ROOT / "outputs" / "stage18h_i2pnet_natural_compatible_subset_diagnostic.csv"
STAGE18H_I2PNET_NATURAL_AUDIT_MD = ROOT / "outputs" / "stage18h_i2pnet_natural_effect_label_audit.md"
STAGE18I_I2PNET_NATURAL_REPORT = ROOT / "outputs" / "stage18i_i2pnet_natural_transfer_report.json"
STAGE18I_I2PNET_NATURAL_RAW_REPORT = ROOT / "outputs" / "stage18i_i2pnet_natural_policy_transfer_raw_report.json"
STAGE18I_I2PNET_NATURAL_TABLE = ROOT / "outputs" / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE18I_I2PNET_NATURAL_AUDIT = ROOT / "outputs" / "stage18i_i2pnet_natural_frozen_policy_audit.csv"
STAGE18I_I2PNET_NATURAL_BUCKETS = ROOT / "outputs" / "stage18i_i2pnet_natural_bucket_composition.csv"
STAGE18I_I2PNET_NATURAL_MAGNITUDE = ROOT / "outputs" / "stage18i_i2pnet_natural_magnitude_evidence_shift.csv"
STAGE18I_I2PNET_NATURAL_COMPATIBLE = ROOT / "outputs" / "stage18i_i2pnet_natural_compatible_diagnostic.csv"
STAGE18I_I2PNET_NATURAL_AUDIT_MD = ROOT / "outputs" / "stage18i_i2pnet_natural_transfer_audit.md"
STAGE21A_CERTIFICATE_COMPILER_REPORT = ROOT / "outputs" / "stage21a_certificate_compiler_report.json"
STAGE21A_PRIMITIVE_LIBRARY = ROOT / "outputs" / "stage21a_primitive_library.csv"
STAGE21A_COMPILED_CERTIFICATES = ROOT / "outputs" / "stage21a_compiled_certificates.csv"
STAGE21A_SCENE_SPLIT_AUDIT = ROOT / "outputs" / "stage21a_scene_split_audit.csv"
STAGE21A_FULL_AUDIT_COMPARISON = ROOT / "outputs" / "stage21a_full_audit_comparison.csv"
STAGE21A_I2PNET_TRANSFER_AUDIT = ROOT / "outputs" / "stage21a_i2pnet_transfer_audit.csv"
STAGE21A_SEARCH_FRONTIER = ROOT / "outputs" / "stage21a_certificate_search_frontier.csv"
STAGE21A_AUDIT_MD = ROOT / "outputs" / "stage21a_certificate_compiler_audit.md"
STAGE21A_TEX_TABLE = ROOT / "paper" / "cvpr2027" / "tables" / "stage21a_compiled_certificate_table.tex"
STAGE21A_FRONTIER_FIGURE = ROOT / "paper" / "cvpr2027" / "figures" / "stage21a_certificate_search_frontier.pdf"
STAGE21B_TOKEN_EVIDENCE_REPORT = ROOT / "outputs" / "stage21b_token_evidence_head_report.json"
STAGE21B_TOKEN_MANIFEST = ROOT / "outputs" / "stage21b_token_manifest.jsonl"
STAGE21B_SPLIT_AUDIT = ROOT / "outputs" / "stage21b_training_split_audit.csv"
STAGE21B_CALIBRATION_CURVE = ROOT / "outputs" / "stage21b_calibration_curve.csv"
STAGE21B_FULL_POLICY_AUDIT = ROOT / "outputs" / "stage21b_full_policy_audit.csv"
STAGE21B_I2PNET_TRANSFER_AUDIT = ROOT / "outputs" / "stage21b_i2pnet_transfer_audit.csv"
STAGE21B_CASE_PANEL = ROOT / "outputs" / "stage21b_token_evidence_case_panel.jsonl"
STAGE21B_AUDIT_MD = ROOT / "outputs" / "stage21b_token_evidence_audit.md"
STAGE21C_CLAUSE_VETO_REPORT = ROOT / "outputs" / "stage21c_clause_veto_induction_report.json"
STAGE21C_POSITIVE_ISLANDS = ROOT / "outputs" / "stage21c_positive_islands.csv"
STAGE21C_VETO_CLAUSES = ROOT / "outputs" / "stage21c_veto_clauses.csv"
STAGE21C_COMPILED_CERTIFICATES = ROOT / "outputs" / "stage21c_compiled_disjunctive_certificates.csv"
STAGE21C_CALIBRATION_AUDIT = ROOT / "outputs" / "stage21c_calibration_audit.csv"
STAGE21C_FULL_AUDIT = ROOT / "outputs" / "stage21c_full_audit.csv"
STAGE21C_I2PNET_AUDIT = ROOT / "outputs" / "stage21c_i2pnet_audit.csv"
STAGE21C_AUDIT_MD = ROOT / "outputs" / "stage21c_clause_veto_audit.md"
STAGE21C_TEX_TABLE = ROOT / "paper" / "cvpr2027" / "tables" / "stage21c_clause_veto_certificate_table.tex"
STAGE21C_FRONTIER_FIGURE = ROOT / "paper" / "cvpr2027" / "figures" / "stage21c_positive_island_veto_frontier.pdf"
STAGE21C_DIAGRAM_FIGURE = ROOT / "paper" / "cvpr2027" / "figures" / "stage21c_disjunctive_certificate_diagram.pdf"
STAGE23C_RANK0_MOAT_REPORT = ROOT / "outputs" / "stage23c_rank0_moat_ranker_report.json"
STAGE23C_RANK0_MOAT_SCORES = ROOT / "outputs" / "stage23c_rank0_moat_scores.csv"
STAGE23C_RANK0_SOURCE_ARBITRATION = ROOT / "outputs" / "stage23c_rank0_source_arbitration.csv"
STAGE23C_RANK0_TOPK_AUDIT = ROOT / "outputs" / "stage23c_rank0_topk_audit.csv"
STAGE23C_RANK0_THRESHOLD_AUDIT = ROOT / "outputs" / "stage23c_rank0_calibration_threshold_audit.csv"
STAGE23C_HARD_PAIR_AUDIT = ROOT / "outputs" / "stage23c_hard_pair_score_audit.csv"
STAGE23C_HARD_TRIPLET_AUDIT = ROOT / "outputs" / "stage23c_hard_triplet_score_audit.csv"
STAGE23C_UNCERTAINTY_AUDIT = ROOT / "outputs" / "stage23c_uncertainty_suppression_audit.csv"
STAGE23C_AUDIT_MD = ROOT / "outputs" / "stage23c_rank0_moat_ranker_audit.md"
STAGE23C2_REPORT = ROOT / "outputs" / "stage23c2_no_risk_contamination_report.json"
STAGE23C2_AUTOPSY = ROOT / "outputs" / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE23C2_CONTRAST = ROOT / "outputs" / "stage23c2_beneficial_vs_norisk_feature_contrast.csv"
STAGE23C2_REASONS = ROOT / "outputs" / "stage23c2_false_moat_reason_table.csv"
STAGE23C2_SPLIT_DISTRIBUTION = ROOT / "outputs" / "stage23c2_split_score_distribution.csv"
STAGE23C2_AUDIT_MD = ROOT / "outputs" / "stage23c2_no_risk_contamination_audit.md"
STAGE23C3_REPORT = ROOT / "outputs" / "stage23c3_split_stability_report.json"
STAGE23C3_SCORES = ROOT / "outputs" / "stage23c3_no_gain_head_scores.csv"
STAGE23C3_ARBITRATION = ROOT / "outputs" / "stage23c3_split_stable_arbitration.csv"
STAGE23C3_CLEAN_PREFIX = ROOT / "outputs" / "stage23c3_clean_prefix_audit.csv"
STAGE23C3_NORISK_SUPPRESSION = ROOT / "outputs" / "stage23c3_norisk_suppression_audit.csv"
STAGE23C3_HARD_PAIR_TRIPLET = ROOT / "outputs" / "stage23c3_hard_pair_triplet_audit.csv"
STAGE23C3_AUDIT_MD = ROOT / "outputs" / "stage23c3_split_stability_audit.md"
STAGE23QA_REPORT = ROOT / "outputs" / "stage23qa_substrate_integrity_report.json"
STAGE23QA_CANDIDATE_ALIGNMENT = ROOT / "outputs" / "stage23qa_candidate_alignment_audit.csv"
STAGE23QA_ARBITRATION_RECONSTRUCTION = ROOT / "outputs" / "stage23qa_arbitration_reconstruction_audit.csv"
STAGE23QA_LABEL_CONSISTENCY = ROOT / "outputs" / "stage23qa_label_consistency_audit.csv"
STAGE23QA_SPLIT_PROTOCOL = ROOT / "outputs" / "stage23qa_split_protocol_audit.csv"
STAGE23QA_FEATURE_LEAKAGE = ROOT / "outputs" / "stage23qa_feature_leakage_audit.csv"
STAGE23QA_DTYPE_BOOL_NUMERIC = ROOT / "outputs" / "stage23qa_dtype_bool_numeric_audit.csv"
STAGE23QA_TOPK_REPRODUCTION = ROOT / "outputs" / "stage23qa_topk_reproduction_audit.csv"
STAGE23QA_COUNTERPART_RELATION = ROOT / "outputs" / "stage23qa_counterpart_relation_audit.csv"
STAGE23QA_POLICY_EVIDENCE_MERGE = ROOT / "outputs" / "stage23qa_policy_evidence_merge_audit.csv"
STAGE23QA_AUDIT_MD = ROOT / "outputs" / "stage23qa_substrate_integrity_audit.md"
STAGE22C_REPORT = ROOT / "outputs" / "stage22c_i2pnet_topm_label_materialization_report.json"
STAGE22C_MANIFEST = ROOT / "outputs" / "stage22c_i2pnet_topm_direct_metric_harm_manifest.jsonl"
STAGE22C_METRIC_HARM = ROOT / "outputs" / "stage22c_i2pnet_topm_bevfusion_metric_harm_10sweep.jsonl"
STAGE22C_METRIC_AUDIT = ROOT / "outputs" / "stage22c_i2pnet_topm_metric_harm_audit.json"
STAGE22C_RANK1_LABELS = ROOT / "outputs" / "stage22c_i2pnet_rank1_effect_labels.csv"
STAGE22C_I2PNET_TOPM_LABELS = ROOT / "outputs" / "stage22c_i2pnet_topm_effect_labels.csv"
STAGE22C_LABEL_AUDIT = ROOT / "outputs" / "stage22c_label_availability_audit.csv"
STAGE22C_METHOD_TABLE = ROOT / "outputs" / "stage22c_topm_oracle_method_table.csv"
STAGE22C_ORACLE_DECISIONS = ROOT / "outputs" / "stage22c_topm_oracle_decisions.jsonl"
STAGE22C_BEST_SOURCE_RANK = ROOT / "outputs" / "stage22c_best_source_rank_oracle.csv"
STAGE22C_SOURCE_RANK_DISAGREEMENT = ROOT / "outputs" / "stage22c_source_rank_disagreement.csv"
STAGE22C_AUDIT_MD = ROOT / "outputs" / "stage22c_i2pnet_topm_label_materialization_audit.md"
STAGE23C4_REPORT = ROOT / "outputs" / "stage23c4_representation_bottleneck_report.json"
STAGE23C4_NEIGHBOR_AUDIT = ROOT / "outputs" / "stage23c4_feature_space_neighbor_audit.csv"
STAGE23C4_SEPARABILITY = ROOT / "outputs" / "stage23c4_feature_family_separability.csv"
STAGE23C4_C3_DELTA = ROOT / "outputs" / "stage23c4_c3_delta_autopsy.csv"
STAGE23C4_ANCHOR_FALSE_MOAT = ROOT / "outputs" / "stage23c4_stage10_anchor_vs_false_moat.csv"
STAGE23C4_CLEAN_PREFIX_UPPER_BOUND = ROOT / "outputs" / "stage23c4_clean_prefix_upper_bound.csv"
STAGE23C4_AUDIT_MD = ROOT / "outputs" / "stage23c4_representation_bottleneck_audit.md"
STAGE23L_REPORT = ROOT / "outputs" / "stage23l_label_objective_sensitivity_report.json"
STAGE23L_METHOD_TABLE = ROOT / "outputs" / "stage23l_label_objective_method_table.csv"
STAGE23L_TOPK_SENSITIVITY = ROOT / "outputs" / "stage23l_topk_objective_sensitivity.csv"
STAGE23L_PREFIX_AUDIT = ROOT / "outputs" / "stage23l_safe_vs_beneficial_prefix_audit.csv"
STAGE23L_NORISK_SEMANTICS = ROOT / "outputs" / "stage23l_norisk_semantics_audit.csv"
STAGE23L_AUDIT_MD = ROOT / "outputs" / "stage23l_label_objective_sensitivity_audit.md"
STAGE24_0_REPORT = ROOT / "outputs" / "stage24_0_workspace_substrate_review_report.json"
STAGE24_0_CANDIDATE_ALIGNMENT = ROOT / "outputs" / "stage24_0_candidate_alignment_audit.csv"
STAGE24_0_LABEL_SOURCE = ROOT / "outputs" / "stage24_0_label_source_audit.csv"
STAGE24_0_FEATURE_LEAKAGE = ROOT / "outputs" / "stage24_0_execution_feature_leakage_audit.csv"
STAGE24_0_SPLIT_INTEGRITY = ROOT / "outputs" / "stage24_0_split_integrity_audit.csv"
STAGE24_0_REMOTE_SYNC = ROOT / "outputs" / "stage24_0_remote_sync_gap_audit.md"
STAGE24A_REPORT = ROOT / "outputs" / "stage24a_observability_gap_report.json"
STAGE24A_PAIRWISE = ROOT / "outputs" / "stage24a_pairwise_separability_table.csv"
STAGE24A_TOPK = ROOT / "outputs" / "stage24a_topk_objective_gap.csv"
STAGE24A_CLEAN_PREFIX = ROOT / "outputs" / "stage24a_clean_prefix_by_task.csv"
STAGE24A_SPLIT_GAP = ROOT / "outputs" / "stage24a_split_gap_table.csv"
STAGE24A_SOURCE_RANK = ROOT / "outputs" / "stage24a_source_rank_observability.csv"
STAGE24A_FALSE_MOAT = ROOT / "outputs" / "stage24a_false_moat_reproduction.csv"
STAGE24A_HARD_BOUNDARY = ROOT / "outputs" / "stage24a_hard_boundary_pair_audit.csv"
STAGE24A_AUDIT_MD = ROOT / "outputs" / "stage24a_observability_gap_audit.md"
STAGE24B_REPORT = ROOT / "outputs" / "stage24b_targeted_utility_evidence_report.json"
STAGE24B_SUPPORT_DELTA = ROOT / "outputs" / "stage24b_support_realization_delta.csv"
STAGE24B_NOOP_PROXY = ROOT / "outputs" / "stage24b_noop_proxy_audit.csv"
STAGE24B_TEMPORAL = ROOT / "outputs" / "stage24b_temporal_utility_persistence.csv"
STAGE24B_MULTICAMERA = ROOT / "outputs" / "stage24b_multicamera_causal_agreement.csv"
STAGE24B_SPATIAL = ROOT / "outputs" / "stage24b_risk_utility_spatial_coupling.csv"
STAGE24B_SOURCE_RANK = ROOT / "outputs" / "stage24b_source_rank_contrast.csv"
STAGE24B_FALSE_MOAT = ROOT / "outputs" / "stage24b_false_moat_suppression_diagnostic.csv"
STAGE24B_AUDIT_MD = ROOT / "outputs" / "stage24b_utility_evidence_audit.md"
STAGE24B2_SOURCE_RANK_REPAIR = ROOT / "outputs" / "stage24b2_source_rank_contrast_repair_report.json"
STAGE24B2_COUNTERFACTUAL_SUPPORT = ROOT / "outputs" / "stage24b2_counterfactual_support_delta.csv"
STAGE24B2_TEMPORAL_NEIGHBOR = ROOT / "outputs" / "stage24b2_temporal_neighbor_persistence.csv"
STAGE24B2_NOOP_MIMIC = ROOT / "outputs" / "stage24b2_noop_mimic_density_audit.csv"
STAGE24B2_SAFETY_FILTERED_TOPK = ROOT / "outputs" / "stage24b2_safety_filtered_utility_topk.csv"
STAGE24B2_GO_NOGO = ROOT / "outputs" / "stage24b2_go_nogo_report.json"
LOCAL_PAIR_WORKSPACE_READINESS = ROOT / "outputs" / "local_pair_workspace_readiness.json"
MATHEMATICAL_CLAIM_CONTRACT_SCRIPT = ROOT / "scripts" / "audit_mathematical_claim_contract.py"
MATHEMATICAL_CLAIM_CONTRACT_REPORT = ROOT / "outputs" / "mathematical_claim_contract_audit.json"
DIRECT_PAIRING_SUMMARY = ROOT / "outputs" / "nuscenes_direct_pairing_no_calibguard_summary.json"

REQUIRED_DOCS: set[str] = set()

OPTIONAL_DOCS: set[str] = set()

ALLOWED_DOCS = REQUIRED_DOCS | OPTIONAL_DOCS

ACTIVE_REFERENCE_FILES = [
    ROOT / "README.md",
    ROOT / "state.md",
    ROOT / "worklog.md",
    ROOT / "artifact_index.md",
]

REFERENCE_FILES = [
    *ACTIVE_REFERENCE_FILES,
]

SCRIPT_RE = re.compile(r"scripts/[A-Za-z0-9_./-]+\.py")
OUTPUT_JSON_RE = re.compile(r"outputs/[A-Za-z0-9_./*-]+\.jsonl?")
REQUIRED_GITIGNORE_ENTRIES = [
    ".venvs/",
    ".vscode/",
    "__pycache__/",
    "*.py[cod]",
    "*.bak",
    "*.log",
    "outputs/",
    "external/",
]

FORBIDDEN_ACTIVE_PATTERNS: list[re.Pattern[str]] = [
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
        r"0\.5m[^。\n]*(?:已|已经)[^。\n]*(?:全量|齐备|锁定|完整)",
        r"(?:完整四阈值|四阈值)[^。\n]*(?:已|已经)[^。\n]*(?:齐备|锁定|完成)",
        r"zero-shot[^。\n]*(?:generalization|泛化)",
        r"labels?[^。\n]*(?:只允许|允许)[^。\n]*(?:训练折|训练)",
        r"更明确的弱语义区域或外部深度边界未物化",
        r"先做弱语义区域或外部深度边界 evidence smoke",
    ]
]

STAGE12_SCRIPT_PATHS = [
    ROOT / "scripts" / "audit_stage12_1_risk_coverage_curves.py",
    ROOT / "scripts" / "audit_stage12_2_method_formalization.py",
    ROOT / "scripts" / "audit_stage12_3_i2pnet_transfer.py",
    ROOT / "scripts" / "audit_stage12_4_second_downstream_preflight.py",
    ROOT / "scripts" / "audit_stage12_5_statistical_reliability.py",
    ROOT / "scripts" / "audit_stage12_6_cvpr_paper_package.py",
]

STAGE13_SCRIPT_PATHS = [
    ROOT / "scripts" / "run_stage13_i2pnet_frozen_transfer.py",
    ROOT / "scripts" / "audit_stage13_i2pnet_candidate_semantics.py",
    ROOT / "scripts" / "audit_stage13_i2pnet_frozen_policy_transfer.py",
    ROOT / "scripts" / "audit_stage13_second_downstream_bounded_attempt.py",
    ROOT / "scripts" / "audit_stage13_generalization_addendum.py",
]

STAGE14_SSL_SCRIPT_PATHS = [
    ROOT / "scripts" / "audit_stage13_5_calibguard_rule_baseline_freeze.py",
    ROOT / "scripts" / "build_stage14_ssl_risk_representation_manifest.py",
    ROOT / "scripts" / "train_stage14_ssl_risk_representation.py",
    ROOT / "scripts" / "audit_stage14_ssl_representation.py",
    ROOT / "scripts" / "audit_stage15_ssl_offline_extension.py",
]

STAGE16_SCRIPT_PATHS = [
    ROOT / "scripts" / "build_stage16_observable_manifest.py",
    ROOT / "scripts" / "train_stage16_observable_manifold.py",
    ROOT / "scripts" / "audit_stage16_rule_complement_expansion.py",
    ROOT / "scripts" / "audit_stage16_2_freedom_identifiability.py",
    MATHEMATICAL_CLAIM_CONTRACT_SCRIPT,
]

STAGE21_SCRIPT_PATHS = [
    ROOT / "scripts" / "audit_stage21a_certificate_compiler.py",
    ROOT / "scripts" / "audit_stage21b_token_evidence_head.py",
    ROOT / "scripts" / "audit_stage21c_clause_veto_induction.py",
]

STAGE12_OUTPUT_PATHS = [
    STAGE12_1_RISK_COVERAGE_REPORT,
    STAGE12_1_RISK_COVERAGE_TABLE,
    STAGE12_1_RISK_COVERAGE_AUDIT_MD,
    STAGE12_2_METHOD_FORMALIZATION_REPORT,
    STAGE12_2_METHOD_FORMALIZATION_TABLE,
    STAGE12_2_METHOD_CONTRACT,
    STAGE12_3_I2PNET_TRANSFER_REPORT,
    STAGE12_3_I2PNET_TRANSFER_TABLE,
    STAGE12_3_I2PNET_TRANSFER_AUDIT_MD,
    STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_REPORT,
    STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_TABLE,
    STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_AUDIT_MD,
    STAGE12_5_STATISTICAL_RELIABILITY_REPORT,
    STAGE12_5_STATISTICAL_RELIABILITY_TABLE,
    STAGE12_5_STATISTICAL_RELIABILITY_AUDIT_MD,
    STAGE12_6_CVPR_PACKAGE_REPORT,
    STAGE12_6_CLAIM_EVIDENCE_MAP,
    STAGE12_6_RESULTS_ADDENDUM,
    STAGE12_6_METHOD_OVERVIEW_SVG,
]

STAGE13_OUTPUT_PATHS = [
    STAGE13_I2PNET_METRIC_HARM_RESULTS,
    STAGE13_I2PNET_STAGE5_LABELS,
    STAGE13_I2PNET_STAGE5_LABEL_REPORT,
    STAGE13_I2PNET_FROZEN_TRANSFER_REPORT,
    STAGE13_I2PNET_POLICY_BUCKET_TABLE,
    STAGE13_I2PNET_FROZEN_TRANSFER_AUDIT_MD,
    STAGE13_I2PNET_TRANSFER_RUN_REPORT,
    STAGE13_I2PNET_CANDIDATE_SEMANTICS_REPORT,
    STAGE13_I2PNET_CANDIDATE_SEMANTICS_AUDIT_MD,
    STAGE13_I2PNET_STAGE9_V2_ROWS,
    STAGE13_I2PNET_STAGE9_V2_REPORT,
    STAGE13_I2PNET_V5_3_ROWS,
    STAGE13_I2PNET_V5_3_REPORT,
    STAGE13_I2PNET_V6_ROWS,
    STAGE13_I2PNET_V6_QUALITY,
    STAGE13_I2PNET_VISIBILITY_ROWS,
    STAGE13_I2PNET_VISIBILITY_REPORT,
    STAGE13_I2PNET_RAW_TRANSFER_REPORT,
    STAGE13_SECOND_DOWNSTREAM_REPORT,
    STAGE13_SECOND_DOWNSTREAM_TABLE,
    STAGE13_SECOND_DOWNSTREAM_AUDIT_MD,
    STAGE13_GENERALIZATION_ADDENDUM_REPORT,
    STAGE13_GENERALIZATION_CLAIM_TABLE,
    STAGE13_GENERALIZATION_ADDENDUM_MD,
]

STAGE14_SSL_OUTPUT_PATHS = [
    STAGE13_5_RULE_BASELINE_FREEZE_REPORT,
    STAGE13_5_RULE_BASELINE_TABLE,
    STAGE13_5_RULE_POLICY_CONTRACT,
    STAGE14_SSL_MANIFEST_REPORT,
    STAGE14_SSL_MANIFEST,
    STAGE14_SSL_LEAKAGE_AUDIT,
    STAGE14_SSL_TRAINING_REPORT,
    STAGE14_SSL_EMBEDDINGS,
    STAGE14_SSL_EMBEDDING_INDEX,
    STAGE14_SSL_REPRESENTATION_AUDIT,
    STAGE15_SSL_EXTENSION_REPORT,
    STAGE15_SSL_RETRIEVAL_TABLE,
    STAGE15_SSL_TOPK_TABLE,
]

STAGE16_OUTPUT_PATHS = [
    STAGE16_OBSERVABLE_MANIFEST_REPORT,
    STAGE16_OBSERVABLE_MANIFEST,
    STAGE16_COMPLEMENT_INDEX_FREEZE,
    STAGE16_UTILITY_NORMALIZATION_AUDIT,
    STAGE16_INVARIANCE_SENSITIVITY_REPORT,
    STAGE16_MASK_ALIGNMENT_AUDIT,
    STAGE16_TRAINING_REPORT,
    STAGE16_EXPANSION_CURVE,
    STAGE16_FINAL_AUDIT_REPORT,
    STAGE16_2_FREEDOM_REPORT,
    STAGE16_2_FREEDOM_EXPANSION_CURVE,
    STAGE16_2_WITHIN_BUCKET_TABLE,
    STAGE16_2_RANK_TRANSFORM_TABLE,
    MATHEMATICAL_CLAIM_CONTRACT_REPORT,
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read_json_or_jsonl(path: Path) -> None:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    json.loads(line)
        return
    json.loads(path.read_text(encoding="utf-8"))


def collect_references() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    script_refs: list[dict[str, str]] = []
    output_refs: list[dict[str, str]] = []
    for path in REFERENCE_FILES:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for match in sorted(set(SCRIPT_RE.findall(text))):
            script_refs.append({"source": rel(path), "reference": match})
        for match in sorted(set(OUTPUT_JSON_RE.findall(text))):
            output_refs.append({"source": rel(path), "reference": match})
    return script_refs, output_refs


def main() -> None:
    failures: list[str] = []
    try:
        label_leakage_incident = (
            json.loads(LABEL_LEAKAGE_INCIDENT.read_text(encoding="utf-8"))
            if LABEL_LEAKAGE_INCIDENT.exists()
            else {}
        )
    except (json.JSONDecodeError, OSError):
        label_leakage_incident = {}
    incident_state = classify_label_leakage_incident(label_leakage_incident)
    if not incident_state["recognized"]:
        failures.append(
            "coverage_category leakage incident is missing or not safely classified"
        )
    if not HYGIENE_SCRIPT.exists():
        failures.append(f"missing workspace hygiene audit script: {rel(HYGIENE_SCRIPT)}")
    if not VISUALIZATION_AUDIT_SCRIPT.exists():
        failures.append(f"missing README visualization integrity audit script: {rel(VISUALIZATION_AUDIT_SCRIPT)}")
    if not STAGE0_2_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 0-2 freeze audit script: {rel(STAGE0_2_FREEZE_SCRIPT)}")
    if not STAGE3_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 3 freeze audit script: {rel(STAGE3_FREEZE_SCRIPT)}")
    if not STAGE4_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 4 freeze audit script: {rel(STAGE4_FREEZE_SCRIPT)}")
    if not STAGE5_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 5 freeze audit script: {rel(STAGE5_FREEZE_SCRIPT)}")
    if not STAGE6_BOUNDARY_SCRIPT.exists():
        failures.append(f"missing Stage 6 boundary audit script: {rel(STAGE6_BOUNDARY_SCRIPT)}")
    if not STAGE0_7_CLEANLINESS_SCRIPT.exists():
        failures.append(f"missing Stage 0-7 cleanliness audit script: {rel(STAGE0_7_CLEANLINESS_SCRIPT)}")
    if not STAGE7_SEMANTIC_REGIONS_SCRIPT.exists():
        failures.append(f"missing Stage 7 semantic region freeze audit script: {rel(STAGE7_SEMANTIC_REGIONS_SCRIPT)}")
    if not STAGE8_TEMPORAL_WINDOW_SCRIPT.exists():
        failures.append(f"missing Stage 8 temporal window freeze audit script: {rel(STAGE8_TEMPORAL_WINDOW_SCRIPT)}")
    if not STAGE8_CLEANLINESS_SCRIPT.exists():
        failures.append(f"missing Stage 8 cleanliness audit script: {rel(STAGE8_CLEANLINESS_SCRIPT)}")
    if not STAGE9_INTERFACE_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 9 positive interface freeze audit script: {rel(STAGE9_INTERFACE_FREEZE_SCRIPT)}")
    if not STAGE9_LONGER_WINDOW_SCRIPT.exists():
        failures.append(f"missing Stage 9 longer-window temporal audit script: {rel(STAGE9_LONGER_WINDOW_SCRIPT)}")
    if not STAGE9_RWISE_ALIGNMENT_SCRIPT.exists():
        failures.append(f"missing Stage 9 R-wise alignment audit script: {rel(STAGE9_RWISE_ALIGNMENT_SCRIPT)}")
    if not STAGE9_V3_GEOMETRIC_FEASIBILITY_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v3 geometric feasibility audit script: {rel(STAGE9_V3_GEOMETRIC_FEASIBILITY_SCRIPT)}"
        )
    if not STAGE9_V3_RAW_GEOMETRIC_GENERATOR.exists():
        failures.append(f"missing Stage 9 v3.1 raw geometric evidence generator: {rel(STAGE9_V3_RAW_GEOMETRIC_GENERATOR)}")
    if not STAGE9_V3_RAW_GEOMETRIC_SCRIPT.exists():
        failures.append(f"missing Stage 9 v3.1 raw geometric evidence audit script: {rel(STAGE9_V3_RAW_GEOMETRIC_SCRIPT)}")
    if not STAGE9_V3_RAW_POSITIVE_CLUSTER_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v3.1 raw positive cluster inspection script: {rel(STAGE9_V3_RAW_POSITIVE_CLUSTER_SCRIPT)}"
        )
    if not STAGE9_V4_3D_OCCUPANCY_GENERATOR.exists():
        failures.append(f"missing Stage 9 v4 3D occupancy evidence generator: {rel(STAGE9_V4_3D_OCCUPANCY_GENERATOR)}")
    if not STAGE9_V4_3D_OCCUPANCY_SCRIPT.exists():
        failures.append(f"missing Stage 9 v4 3D occupancy evidence audit script: {rel(STAGE9_V4_3D_OCCUPANCY_SCRIPT)}")
    if not STAGE9_V4_3D_POSITIVE_CLUSTER_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v4 3D positive cluster inspection script: {rel(STAGE9_V4_3D_POSITIVE_CLUSTER_SCRIPT)}"
        )
    if not STAGE9_V5_FULL_SENSOR_GENERATOR.exists():
        failures.append(f"missing Stage 9 v5 full-sensor feature cache generator: {rel(STAGE9_V5_FULL_SENSOR_GENERATOR)}")
    if not STAGE9_V5_FULL_SENSOR_AUDIT_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5 full-sensor pairwise evidence audit script: {rel(STAGE9_V5_FULL_SENSOR_AUDIT_SCRIPT)}"
        )
    if not STAGE9_V5_FULL_SENSOR_CLUSTER_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5 full-sensor positive cluster inspection script: {rel(STAGE9_V5_FULL_SENSOR_CLUSTER_SCRIPT)}"
        )
    if not STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5 full-sensor harmful leakage inspection script: {rel(STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_SCRIPT)}"
        )
    if not STAGE9_V5_1_LOCAL_ALIGNMENT_GENERATOR.exists():
        failures.append(
            f"missing Stage 9 v5.1 local alignment feature cache generator: {rel(STAGE9_V5_1_LOCAL_ALIGNMENT_GENERATOR)}"
        )
    if not STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.1 local alignment audit script: {rel(STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT_SCRIPT)}"
        )
    if not STAGE9_V5_2_DENSE_CORRESPONDENCE_GENERATOR.exists():
        failures.append(
            f"missing Stage 9 v5.2 dense correspondence generator: {rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_GENERATOR)}"
        )
    if not STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.2 dense correspondence audit script: {rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT_SCRIPT)}"
        )
    if not STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.2 harmful leakage replay script: {rel(STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY_SCRIPT)}"
        )
    if not STAGE9_V5_2_SAFE_DENSE_GATE_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.2 safe dense gate audit script: {rel(STAGE9_V5_2_SAFE_DENSE_GATE_SCRIPT)}"
        )
    if not STAGE9_V5_2_DENSE_COMPRESSION_LOSS_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.2 dense compression loss inspection script: {rel(STAGE9_V5_2_DENSE_COMPRESSION_LOSS_SCRIPT)}"
        )
    if not STAGE9_V5_3_DENSE_TOKEN_SET_GENERATOR.exists():
        failures.append(
            f"missing Stage 9 v5.3 dense token-set generator: {rel(STAGE9_V5_3_DENSE_TOKEN_SET_GENERATOR)}"
        )
    if not STAGE9_V5_3_TOPK_RISK_VETO_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.3 top-k risk veto audit script: {rel(STAGE9_V5_3_TOPK_RISK_VETO_SCRIPT)}"
        )
    if not STAGE9_V5_3_POSITIVE_CLUSTER_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.3 positive cluster audit script: {rel(STAGE9_V5_3_POSITIVE_CLUSTER_SCRIPT)}"
        )
    if not STAGE9_V5_3_FAILURE_MODES_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.3 failure-mode inspection script: {rel(STAGE9_V5_3_FAILURE_MODES_SCRIPT)}"
        )
    if not STAGE9_V5_4_SAFE_POSITIVE_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.4 safe-positive audit script: {rel(STAGE9_V5_4_SAFE_POSITIVE_SCRIPT)}"
        )
    if not STAGE9_V5_4_RWISE_ALIGNMENT_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.4 R-wise token alignment inspection script: {rel(STAGE9_V5_4_RWISE_ALIGNMENT_SCRIPT)}"
        )
    if not STAGE9_V5_4_VETO_PRESERVING_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.4 veto-preserving gate audit script: {rel(STAGE9_V5_4_VETO_PRESERVING_SCRIPT)}"
        )
    if not STAGE9_V5_5_BENEFICIAL_VISIBILITY_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.5 beneficial visibility attribution script: {rel(STAGE9_V5_5_BENEFICIAL_VISIBILITY_SCRIPT)}"
        )
    if not STAGE9_V5_5_FRONT_VS_BEV_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.5 front-vs-BEV visibility gap audit script: {rel(STAGE9_V5_5_FRONT_VS_BEV_SCRIPT)}"
        )
    if not STAGE9_V5_5_MULTICAM_VISIBILITY_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v5.5 multicam visibility probe script: {rel(STAGE9_V5_5_MULTICAM_VISIBILITY_SCRIPT)}"
        )
    if not STAGE9_V6_MULTICAM_SEMANTIC_CACHE_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v6 multicam semantic cache script: {rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_SCRIPT)}"
        )
    if not STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v6 semantic cache quality audit script: {rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY_SCRIPT)}"
        )
    if not STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v6 visibility-guided dense probe script: {rel(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_SCRIPT)}"
        )
    if not STAGE9_V6_CONTAMINATION_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v6 contamination inspection script: {rel(STAGE9_V6_CONTAMINATION_SCRIPT)}"
        )
    if not STAGE9_V6_CAMERA_AGREEMENT_DENSITY_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v6 camera agreement/density audit script: {rel(STAGE9_V6_CAMERA_AGREEMENT_DENSITY_SCRIPT)}"
        )
    if not STAGE9_V6_CAMERAWISE_RISK_VETO_SCRIPT.exists():
        failures.append(
            f"missing Stage 9 v6 camera-wise risk veto audit script: {rel(STAGE9_V6_CAMERAWISE_RISK_VETO_SCRIPT)}"
        )
    if not STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_SCRIPT.exists():
        failures.append(
            "missing Stage 9 v6.1 veto-preserving multicam gate script: "
            f"{rel(STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_SCRIPT)}"
        )
    if not STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_SCRIPT.exists():
        failures.append(
            "missing Stage 9 v6.1+ CVPR robustness script: "
            f"{rel(STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_SCRIPT)}"
        )
    if not STAGE10_SMALL_SCOPE_SCRIPT.exists():
        failures.append(
            "missing Stage 10 small-scope v6 prototype script: "
            f"{rel(STAGE10_SMALL_SCOPE_SCRIPT)}"
        )
    if not STAGE10_SMALL_SCOPE_ANALYSIS_SCRIPT.exists():
        failures.append(
            "missing Stage 10 small-scope v6 prototype boundary analysis script: "
            f"{rel(STAGE10_SMALL_SCOPE_ANALYSIS_SCRIPT)}"
        )
    if not STAGE10_1_MULTICAM_EXPANSION_SCRIPT.exists():
        failures.append(
            "missing Stage 10.1 ordinary 1,950 multicam expansion script: "
            f"{rel(STAGE10_1_MULTICAM_EXPANSION_SCRIPT)}"
        )
    for path in STAGE12_SCRIPT_PATHS:
        if not path.exists():
            failures.append(f"missing Stage 12 CVPR enhancement script: {rel(path)}")
    for path in STAGE12_OUTPUT_PATHS:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing Stage 12 CVPR enhancement output: {rel(path)}")
    for path in STAGE13_SCRIPT_PATHS:
        if not path.exists():
            failures.append(f"missing Stage 13 generalization script: {rel(path)}")
    for path in STAGE13_OUTPUT_PATHS:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing Stage 13 generalization output: {rel(path)}")
    for path in STAGE14_SSL_SCRIPT_PATHS:
        if not path.exists():
            failures.append(f"missing Stage 14 SSL script: {rel(path)}")
    for path in STAGE14_SSL_OUTPUT_PATHS:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing Stage 14/15 SSL output: {rel(path)}")
    for path in STAGE16_SCRIPT_PATHS:
        if not path.exists():
            failures.append(f"missing Stage 16 observable manifold script: {rel(path)}")
    for path in STAGE16_OUTPUT_PATHS:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing Stage 16 observable manifold output: {rel(path)}")
    for path in STAGE21_SCRIPT_PATHS:
        if not path.exists():
            failures.append(f"missing Stage 21 methodization script: {rel(path)}")
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    for entry in REQUIRED_GITIGNORE_ENTRIES:
        if entry not in gitignore:
            failures.append(f".gitignore missing generated-file rule: {entry}")

    script_refs, output_refs = collect_references()
    for item in script_refs:
        if not (ROOT / item["reference"]).exists():
            failures.append(f"{item['source']} references missing script: {item['reference']}")
    for item in output_refs:
        target = ROOT / item["reference"]
        if not target.exists():
            failures.append(f"{item['source']} references missing output: {item['reference']}")
            continue
        try:
            read_json_or_jsonl(target)
        except json.JSONDecodeError as exc:
            failures.append(f"{item['reference']} is not valid JSON/JSONL: {exc}")

    for path in ACTIVE_REFERENCE_FILES:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_ACTIVE_PATTERNS:
            if pattern.search(text):
                failures.append(f"{rel(path)} contains forbidden transition text: {pattern.pattern}")

    routes = json.loads((ROOT / "outputs" / "reproduction_gate_readiness.json").read_text(encoding="utf-8")).get("routes", {}) if (ROOT / "outputs" / "reproduction_gate_readiness.json").exists() else {}
    required = {
        "nuscenes_data_gate",
        "nuscenes_upstream_gate",
        "nuscenes_downstream_gate",
        "direct_writeback_benchmark_gate",
        "semantic_effect_benchmark_gate",
        "calibguard_method_gate",
    }
    missing = sorted(required - set(routes))
    if missing:
        failures.append(f"missing active route gates: {missing}")
    upstream_gate = routes.get("nuscenes_upstream_gate", {})
    if upstream_gate.get("status") == "partial":
        combined_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in ACTIVE_REFERENCE_FILES
            if path.exists()
        )
        if "上游 official eval" not in combined_text or not any(
            phrase in combined_text
            for phrase in ("不是完整主证据", "未完成", "partial", "不完整")
        ):
            failures.append("upstream reproduction is partial but active docs do not state the boundary")
    semantic_gate = routes.get("semantic_effect_benchmark_gate", {})
    semantic_checks = semantic_gate.get("checks", {}) if isinstance(semantic_gate, dict) else {}
    if semantic_gate.get("status") == "ready":
        if not semantic_checks.get("stage5_frozen"):
            failures.append("semantic effect benchmark marked ready without frozen Stage 5 labels")
    state_marker = json.loads((ROOT / "outputs" / "reproduction_gate_readiness.json").read_text(encoding="utf-8")).get(
        "state_marker"
    ) if (ROOT / "outputs" / "reproduction_gate_readiness.json").exists() else None
    opening_state = (
        json.loads((ROOT / "outputs" / "opening_readiness.json").read_text(encoding="utf-8")).get("state", {})
        if (ROOT / "outputs" / "opening_readiness.json").exists()
        else {}
    )
    local_pair_state = (
        json.loads(LOCAL_PAIR_WORKSPACE_READINESS.read_text(encoding="utf-8"))
        if LOCAL_PAIR_WORKSPACE_READINESS.exists()
        else {}
    )
    mathematical_claim_contract = (
        json.loads(MATHEMATICAL_CLAIM_CONTRACT_REPORT.read_text(encoding="utf-8"))
        if MATHEMATICAL_CLAIM_CONTRACT_REPORT.exists()
        else {}
    )
    if local_pair_state and local_pair_state.get("current_stage") != opening_state.get("current_stage"):
        failures.append(
            "local-pair workspace readiness current_stage disagrees with opening readiness"
        )
    if not mathematical_claim_contract.get("ready"):
        failures.append("bounded mathematical claim contract is not ready")
    allowed_current_stages = {
        "stage12_6_cvpr_enhancement_package_completed",
        "stage13_i2pnet_and_second_downstream_generalization_in_progress",
        "stage13_i2pnet_and_second_downstream_generalization_completed",
        "stage13_i2pnet_and_second_downstream_generalization_blocked",
        "stage13_5_calibguard_rule_baseline_frozen_for_ssl",
        "stage14_ssl_manifest_leakage_audit_ready",
        "stage14_ssl_risk_representation_smoke_completed",
        "stage15_ssl_baseline_preserving_extension_audit_smoke_completed",
        "stage15_1_full_scale_ssl_baseline_preserving_audit_completed",
        "stage16_observable_manifold_smoke_completed",
        "stage16_2_freedom_identifiability_audit_completed",
        "stage17_acceptance_field_audit_completed",
        "stage18a_cvpr_reviewer_risk_closure_completed",
        "stage18b_cvpr_reviewer_risk_reduction_completed",
        "stage18c_generalization_closure_blocker_audit_completed",
        "stage18d_controlled_simulated_update_selection_completed",
    }
    if opening_state.get("current_stage") not in allowed_current_stages:
        failures.append("opening readiness current_stage is not in the supported Stage 12.6 through Stage 18D route")
    stage12_state = opening_state.get("stage12_cvpr_enhancement") or {}
    not_ready_stage12 = [
        key for key, value in stage12_state.items()
        if isinstance(value, dict) and not value.get("ready")
    ]
    if not_ready_stage12:
        failures.append(f"Stage 12 readiness blocks are not ready: {not_ready_stage12}")
    stage13_state = opening_state.get("stage13_generalization") or {}
    if opening_state.get("current_stage", "").startswith("stage13_"):
        addendum = stage13_state.get("addendum") or {}
        i2pnet_axis = stage13_state.get("i2pnet_frozen_policy_transfer") or {}
        i2pnet_semantics = stage13_state.get("i2pnet_candidate_semantics") or {}
        second_axis = stage13_state.get("second_downstream") or {}
        if not addendum.get("ready"):
            failures.append("Stage 13 current stage is active but addendum is not ready")
        if not i2pnet_axis.get("audit_ready"):
            failures.append("Stage 13 current stage is active but I2PNet transfer audit is missing")
        if not i2pnet_semantics.get("ready"):
            failures.append("Stage 13 current stage is active but I2PNet candidate semantics audit is missing")
        if not second_axis.get("ready"):
            failures.append("Stage 13 current stage is active but second downstream bounded attempt is missing")
        if addendum.get("claim_boundary", {}).get("cross_source_transfer_supported") and not i2pnet_axis.get("ready"):
            failures.append("Stage 13 claims cross-source support without materialized I2PNet transfer")
        addendum_checks = addendum.get("stage13_checks") or {}
        if "i2pnet_candidate_semantics_valid" not in addendum_checks:
            failures.append("Stage 13 addendum does not expose I2PNet candidate semantics validity")
        elif bool(addendum_checks.get("i2pnet_candidate_semantics_valid")) != bool(
            i2pnet_semantics.get("calibguard_current_candidate_semantics_valid")
        ):
            failures.append("Stage 13 addendum disagrees with I2PNet candidate semantics audit")
    if opening_state.get("current_stage", "").startswith(("stage13_5_", "stage14_", "stage15_", "stage16_", "stage17_", "stage18a_", "stage18b_", "stage18c_", "stage18d_")):
        stage13_5_state = opening_state.get("stage13_5_rule_baseline") or {}
        stage14_state = opening_state.get("stage14_ssl") or {}
        stage15_state = opening_state.get("stage15_ssl") or {}
        stage16_state = opening_state.get("stage16_observable_manifold") or {}
        stage16_2_state = opening_state.get("stage16_2_freedom_identifiability") or {}
        stage17_state = opening_state.get("stage17_acceptance_field") or {}
        if not stage13_5_state.get("ready"):
            failures.append("SSL route is active but Stage 13.5 rule baseline freeze is not ready")
        manifest_state = stage14_state.get("manifest") or {}
        training_state = stage14_state.get("training") or {}
        representation_state = stage14_state.get("representation_audit") or {}
        if opening_state.get("current_stage", "").startswith(("stage14_", "stage15_", "stage16_", "stage17_", "stage18a_", "stage18b_", "stage18c_", "stage18d_")):
            if not manifest_state.get("ready"):
                failures.append("Stage 14 current stage is active but SSL manifest/leakage audit is not ready")
        if opening_state.get("current_stage", "").startswith("stage14_ssl_risk"):
            if not training_state.get("ready") or not representation_state.get("ready"):
                failures.append("Stage 14 representation stage is active but training/audit is not ready")
        if opening_state.get("current_stage", "").startswith(("stage15_", "stage16_", "stage17_", "stage18a_", "stage18b_", "stage18c_", "stage18d_")):
            if not representation_state.get("ready"):
                failures.append("Stage 15 current stage is active but Stage 14 representation audit is not ready")
            if not stage15_state.get("ready"):
                failures.append("Stage 15 current stage is active but SSL extension audit is not ready")
            boundary = stage15_state.get("claim_boundary") or {}
            if boundary.get("new_accepts_merged_to_main_table"):
                failures.append("Stage 15 audit merged new accepts into the main table")
        if opening_state.get("current_stage", "").startswith(("stage16_", "stage17_", "stage18a_", "stage18b_", "stage18c_", "stage18d_")):
            if not stage16_state.get("final_audit_ready"):
                failures.append("Stage 16 current stage is active but final audit is not ready")
            locks = stage16_state.get("hard_lock_checks") or {}
            if not locks or not all(bool(value) for value in locks.values()):
                failures.append("Stage 16 implementation locks are not all passing")
            boundary = stage16_state.get("claim_boundary") or {}
            if boundary.get("calibguard_rule_changed") or boundary.get("new_accepts_merged_to_main_table"):
                failures.append("Stage 16 changed the frozen CalibGuard-Rule policy")
            if stage16_state.get("strong_expansion_claim_eligible") and stage16_state.get("complement_source") != "strict":
                failures.append("Stage 16 reports a strong claim from a non-strict complement source")
            if opening_state.get("current_stage", "").startswith("stage16_2_"):
                if not stage16_2_state.get("ready"):
                    failures.append("Stage 16.2 current stage is active but freedom audit is not ready")
                verdict = stage16_2_state.get("verdict") or {}
                if not verdict.get("abc"):
                    failures.append("Stage 16.2 freedom audit is missing an A/B/C verdict")
                boundary = stage16_2_state.get("claim_boundary") or {}
                if not boundary.get("audit_only_no_policy_merge"):
                    failures.append("Stage 16.2 freedom audit is not marked audit-only")
                if not boundary.get("labels_used_only_for_final_audit"):
                    failures.append("Stage 16.2 freedom audit does not preserve final-audit-only label usage")
                if not boundary.get("projection_baseline_uses_no_labels"):
                    failures.append("Stage 16.2 projection baseline is not marked label-free")
                if boundary.get("calibguard_rule_changed") or boundary.get("new_accepts_merged_to_main_table"):
                    failures.append("Stage 16.2 changed the frozen CalibGuard-Rule policy")
        if opening_state.get("current_stage", "").startswith(("stage17_", "stage18a_", "stage18b_", "stage18c_", "stage18d_")):
            if not stage16_2_state.get("ready"):
                failures.append("Stage 17 current stage is active but Stage 16.2 boundary audit is not ready")
            if not stage17_state.get("ready"):
                failures.append("Stage 17 current stage is active but acceptance-field audit is not ready")
            if stage17_state.get("verdict") != "not_ready_to_replace_mainline":
                failures.append("Stage 17 must not be treated as replacement-ready without a separate paper transition")
            hard_gate = stage17_state.get("hard_gate") or {}
            if hard_gate.get("full_accepted_beneficial_ge_332"):
                failures.append("Stage 17 unexpectedly reports >=332 accepted beneficial")
            boundary = stage17_state.get("claim_boundary") or {}
            if boundary.get("calibguard_rule_changed") or boundary.get("new_accepts_merged_to_main_table"):
                failures.append("Stage 17 changed the frozen CalibGuard-Rule policy")
        if opening_state.get("current_stage", "").startswith(("stage18a_", "stage18b_", "stage18c_", "stage18d_")):
            stage18a_state = opening_state.get("stage18a_cvpr_closure") or {}
            if not stage18a_state.get("ready"):
                failures.append("Stage 18A current stage is active but reviewer-risk closure is not ready")
            checks = stage18a_state.get("checks") or {}
            pareto = stage18a_state.get("pareto_summary") or {}
            boundary = stage18a_state.get("boundary_summary") or {}
            claim_boundary = stage18a_state.get("claim_boundary") or {}
            if not checks.get("main_result_unchanged_332_0_0"):
                failures.append("Stage 18A does not preserve the frozen 332/0/0 main result")
            if checks.get("policy_changed") or checks.get("accept_rows_added"):
                failures.append("Stage 18A changed the frozen policy or added accept rows")
            if not pareto.get("no_same_feature_learning_point_dominates_rule"):
                failures.append("Stage 18A Pareto summary does not preserve rule non-dominance")
            if boundary.get("verdict") != "no_smooth_recovery_path_observed":
                failures.append("Stage 18A boundary summary does not report the audited no-smooth-path result")
            if not claim_boundary.get("do_not_claim_global_optimality"):
                failures.append("Stage 18A claim boundary does not block global optimality wording")
        if opening_state.get("current_stage", "").startswith(("stage18b_", "stage18c_", "stage18d_")):
            stage18b_state = opening_state.get("stage18b_reviewer_risk_reduction") or {}
            if not stage18b_state.get("ready"):
                failures.append("Stage 18B current stage is active but reviewer-risk reduction is not ready")
            checks = stage18b_state.get("checks") or {}
            ready_conditions = stage18b_state.get("ready_conditions") or {}
            claim_boundary = stage18b_state.get("claim_boundary") or {}
            if not checks.get("main_result_unchanged_332_0_0"):
                failures.append("Stage 18B does not preserve the frozen 332/0/0 main result")
            if checks.get("policy_changed") or checks.get("accept_rows_added"):
                failures.append("Stage 18B changed the frozen policy or added accept rows")
            if checks.get("labels_used_for_policy_execution"):
                failures.append("Stage 18B used labels for policy execution")
            if not checks.get("i2pnet_blocked_or_validated_before_source_shift_claim"):
                failures.append("Stage 18B does not block or validate I2PNet before source-shift claims")
            if not checks.get("strong_learning_does_not_dominate_rule"):
                failures.append("Stage 18B learning baselines strictly dominate the frozen rule")
            if ready_conditions and not all(bool(value) for value in ready_conditions.values()):
                failures.append("Stage 18B ready conditions are not all passing")
            for key in [
                "reviewer_risk_reduction_only",
                "finite_candidate_pool_only",
                "audit_only_no_policy_merge",
                "do_not_claim_global_optimality",
                "do_not_claim_true_zero_risk",
                "do_not_claim_universal_non_learnability",
                "do_not_claim_deployment_grade_high_recall",
                "metadata_splits_are_audit_only",
                "no_risk_counts_as_contamination",
            ]:
                if not claim_boundary.get(key):
                    failures.append(f"Stage 18B claim boundary missing {key}")
        if opening_state.get("current_stage", "").startswith(("stage18c_", "stage18d_")):
            stage18c_state = opening_state.get("stage18c_generalization_closure") or {}
            if not stage18c_state.get("ready"):
                failures.append("Stage 18C current stage is active but generalization closure audit is not ready")
            if stage18c_state.get("generalization_claim_level") not in {"blocker", "preliminary", "validated"}:
                failures.append("Stage 18C generalization claim level is invalid")
            if stage18c_state.get("downstream2_extrinsic_sensitive") and not stage18c_state.get(
                "downstream2_metric_noise_floor_estimated"
            ):
                failures.append("Stage 18C claims downstream extrinsic sensitivity without metric noise floor")
            if stage18c_state.get("i2pnet_transfer_status") not in {
                "blocked_candidate_semantics_contract",
                "blocked_compatible_subset_below_min_rows",
                "ready_for_frozen_rule_transfer",
            }:
                failures.append("Stage 18C I2PNet transfer status is unsupported")
            claim_boundary = stage18c_state.get("claim_boundary") or {}
            for key in [
                "no_cross_downstream_claim_without_downstream2_extrinsic_sensitive",
                "no_cross_source_claim_without_i2pnet_coordinate_contract_and_compatible_subset",
                "blocked_axes_must_not_be_written_as_calibguard_method_failure",
            ]:
                if not claim_boundary.get(key):
                    failures.append(f"Stage 18C claim boundary missing {key}")
        if opening_state.get("current_stage", "").startswith("stage18d_"):
            stage18d_state = opening_state.get("stage18d_simulated_update_selection") or {}
            if not stage18d_state.get("ready"):
                failures.append("Stage 18D current stage is active but simulated update-selection audit is not ready")
            if not stage18d_state.get("full_audit"):
                failures.append("Stage 18D current stage is active but only a smoke/sliced audit is present")
            main_result = stage18d_state.get("main_result_unchanged") or {}
            if main_result.get("accepted_beneficial") != 332 or main_result.get("accepted_harmful") != 0 or main_result.get("accepted_no_risk") != 0:
                failures.append("Stage 18D does not preserve the frozen BEVCalib-natural 332/0/0 main result")
            protocols = stage18d_state.get("protocol_summaries") or {}
            natural = protocols.get("BEVCalib-natural") or {}
            i2pnet = protocols.get("I2PNet-sim") or {}
            gtperturb = protocols.get("GT-perturb-sim") or {}
            if natural.get("claim_level") != "main":
                failures.append("Stage 18D unified audit does not keep BEVCalib-natural as the main claim")
            for name, summary in [("I2PNet-sim", i2pnet), ("GT-perturb-sim", gtperturb)]:
                if summary.get("claim_level") not in {
                    "validated_extension",
                    "preliminary_extension",
                    "blocker",
                    "limitation",
                }:
                    failures.append(f"Stage 18D {name} claim level is not an allowed extension/limitation value")
            reference_boundary = stage18d_state.get("reference_boundary") or {}
            for key in [
                "reference_used_for_policy_execution",
                "downstream_used_for_policy_execution",
                "labels_used_for_policy_execution",
                "policy_changed",
                "threshold_retuned",
                "stage18d_accept_merged_into_main_table",
            ]:
                if reference_boundary.get(key):
                    failures.append(f"Stage 18D reference/policy boundary violates {key}=false")
            claim_boundary = stage18d_state.get("claim_boundary") or {}
            for key in [
                "simulated_protocols_are_extensions_not_main_table",
                "natural_protocol_remains_main_result",
                "do_not_claim_real_online_deployment_from_simulated_protocol",
                "do_not_use_gt_or_effect_labels_for_policy_execution",
            ]:
                if not claim_boundary.get(key):
                    failures.append(f"Stage 18D claim boundary missing {key}")
            stage18e_state = (
                json.loads(STAGE18E_MULTI_UPSTREAM_REPORT.read_text(encoding="utf-8"))
                if STAGE18E_MULTI_UPSTREAM_REPORT.exists()
                else {}
            )
            if not stage18e_state.get("ready"):
                failures.append("Stage 18E multi-upstream scaffold report is not ready")
            if stage18e_state.get("real_multi_upstream_generalization_ready"):
                failures.append("Stage 18E is incorrectly marked as real multi-upstream generalization ready")
            if (
                stage18e_state.get("policy_changed")
                or stage18e_state.get("threshold_retuned")
                or stage18e_state.get("stage10_12_main_table_changed")
            ):
                failures.append("Stage 18E changed policy, thresholds, or the Stage10.12 main table")
            ladder_rows = {
                row.get("protocol"): row
                for row in stage18e_state.get("current_ladder_rows") or []
                if isinstance(row, dict)
            }
            bevcalib = ladder_rows.get("BEVCalib-natural") or {}
            i2pnet = ladder_rows.get("I2PNet-natural") or {}
            unicalib = ladder_rows.get("UniCalib-natural") or {}
            if (
                bevcalib.get("level") != "G3_frozen_zero_shot"
                or bevcalib.get("accepted_beneficial") != 332
                or bevcalib.get("accepted_harmful") != 0
                or bevcalib.get("accepted_no_risk") != 0
                or bevcalib.get("claim_level") != "main_anchor"
            ):
                failures.append("Stage 18E does not keep BEVCalib-natural as the 332/0/0 G3 main anchor")
            i2pnet_allowed = (
                (
                    i2pnet.get("level") == "G0_blocker"
                    and i2pnet.get("claim_level") == "blocker"
                )
                or (
                    i2pnet.get("level") == "G1_adapter_compatible"
                    and i2pnet.get("claim_level") == "adapter_ready_needs_effect_labels_and_policy_audit"
                    and i2pnet.get("accepted_beneficial") == 0
                    and i2pnet.get("accepted_harmful") == 0
                    and i2pnet.get("accepted_no_risk") == 0
                )
            )
            if not i2pnet_allowed:
                failures.append("Stage 18E does not keep I2PNet-natural within the G0/G1 non-success boundary")
            if unicalib.get("level") != "G0_blocker" or unicalib.get("claim_level") != "blocker":
                failures.append("Stage 18E does not keep UniCalib-natural as a G0 blocker")
            claim_boundary = stage18e_state.get("claim_boundary") or {}
            for key in [
                "bevcalib_natural_remains_main_anchor",
                "i2pnet_sim_is_not_i2pnet_natural",
                "engineering_reconstruction_is_not_official_reproduction",
                "fixed_downstream_first_stage_only",
                "mv2d_is_deferred_until_upstream_axis_is_valid",
                "do_not_claim_real_multi_upstream_success_until_all_new_upstreams_leave_G0",
            ]:
                if not claim_boundary.get(key):
                    failures.append(f"Stage 18E claim boundary missing {key}")
            for label, path in {
                "Stage18E contract audit": STAGE18E_MULTI_UPSTREAM_CONTRACT,
                "Stage18E generalization ladder": STAGE18E_MULTI_UPSTREAM_LADDER,
                "Stage18E manifest smoke": STAGE18E_MULTI_UPSTREAM_SMOKE_MANIFEST,
            }.items():
                if not path.exists() or path.stat().st_size == 0:
                    failures.append(f"{label} is missing or empty")
            if STAGE18F_I2PNET_NATURAL_REPORT.exists():
                stage18f_state = json.loads(STAGE18F_I2PNET_NATURAL_REPORT.read_text(encoding="utf-8"))
                if (
                    stage18f_state.get("stage") != "stage18f_i2pnet_natural_materialization"
                    or stage18f_state.get("generalization_level") != "G1_adapter_compatible"
                    or stage18f_state.get("policy_changed")
                    or stage18f_state.get("threshold_retuned")
                    or stage18f_state.get("stage10_12_main_table_changed")
                    or stage18f_state.get("labels_used_for_policy_execution")
                    or stage18f_state.get("downstream_used_for_policy_execution")
                    or stage18f_state.get("reference_used_for_policy_execution")
                    or stage18f_state.get("accepted_beneficial") != 0
                    or stage18f_state.get("accepted_harmful") != 0
                    or stage18f_state.get("accepted_no_risk") != 0
                ):
                    failures.append("Stage 18F does not preserve the G1 adapter-compatible non-success boundary")
                for label, path in {
                    "Stage18F contract audit": STAGE18F_I2PNET_NATURAL_CONTRACT,
                    "Stage18F compatible subset": STAGE18F_I2PNET_NATURAL_COMPATIBLE,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            if STAGE18G_UNIVERSAL_POOL_REPORT.exists():
                stage18g_state = json.loads(STAGE18G_UNIVERSAL_POOL_REPORT.read_text(encoding="utf-8"))
                coverage_rows = {
                    row.get("protocol"): row
                    for row in stage18g_state.get("coverage") or []
                    if isinstance(row, dict)
                }
                bevcalib_cov = coverage_rows.get("BEVCalib-natural") or {}
                i2pnet_cov = coverage_rows.get("I2PNet-natural") or {}
                unicalib_cov = coverage_rows.get("UniCalib-natural") or {}
                boundary = stage18g_state.get("claim_boundary") or {}
                if (
                    stage18g_state.get("stage") != "stage18g_universal_common_input_protocol"
                    or stage18g_state.get("target_common_input_pool") != 34149
                    or stage18g_state.get("target_common_input_pool_expected") != 34149
                    or stage18g_state.get("candidate_per_sample_main") != 1
                    or stage18g_state.get("full_common_input_comparison_ready") is not True
                    or stage18g_state.get("current_executable_pool") != 34149
                    or bevcalib_cov.get("admission_level") != "U3_full_common_input_ready"
                    or bevcalib_cov.get("covered_samples") != 34149
                    or bevcalib_cov.get("common_input_main_candidates") != 34149
                    or i2pnet_cov.get("admission_level") != "U3_full_common_input_ready"
                    or i2pnet_cov.get("covered_samples") != 34149
                    or i2pnet_cov.get("missing_samples") != 0
                    or unicalib_cov.get("admission_level") != "U0_blocker"
                    or not boundary.get("target_pool_not_reduced_to_current_second_upstream")
                    or not boundary.get("i2pnet_trainval_pool_requires_real_T_prop_materialization")
                    or not boundary.get("i2pnet_U3_pool_ready_is_not_zero_shot_transfer_success")
                    or not boundary.get("full_upstream_generalization_requires_U3_full_common_input_ready")
                ):
                    failures.append("Stage 18G universal upstream pool protocol is not locked to the 34,149-sample target pool")
                for label, path in {
                    "Stage18G universal pool manifest": STAGE18G_UNIVERSAL_POOL_MANIFEST,
                    "Stage18G coverage audit": STAGE18G_COVERAGE_AUDIT,
                    "Stage18G missing samples": STAGE18G_MISSING_SAMPLES,
                    "Stage18G common input candidates": STAGE18G_COMMON_INPUT_CANDIDATES,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            if STAGE18H_I2PNET_NATURAL_REPORT.exists():
                stage18h_state = json.loads(STAGE18H_I2PNET_NATURAL_REPORT.read_text(encoding="utf-8"))
                counts = stage18h_state.get("primary_effect_label_counts") or {}
                count_sum = sum(int(counts.get(label, 0) or 0) for label in ("beneficial", "harmful", "no_risk_change"))
                full_materialized = stage18h_state.get("full_pool_effect_labels_materialized") is True
                if (
                    stage18h_state.get("audit_ready") is not True
                    or stage18h_state.get("stage") != "stage18h_i2pnet_natural_direct_writeback_effect_labels"
                    or stage18h_state.get("protocol") != "I2PNet-natural"
                    or stage18h_state.get("target_common_input_pool") != 34149
                    or stage18h_state.get("rank0_only") is not True
                    or stage18h_state.get("T_prop_convention") != "fixed_absolute_pred"
                    or stage18h_state.get("labels_used_for_convention_selection") is not False
                    or stage18h_state.get("policy_executed") is not False
                    or stage18h_state.get("threshold_retuned") is not False
                    or stage18h_state.get("stage10_policy_changed") is not False
                    or stage18h_state.get("stage10_12_main_table_changed") is not False
                    or stage18h_state.get("frozen_policy_audit_materialized") is not False
                    or int(stage18h_state.get("effect_label_rows", 0) or 0) <= 0
                    or int(stage18h_state.get("effect_label_rows", 0) or 0) > 34149
                    or int(stage18h_state.get("metric_harm_rows", 0) or 0)
                    != int(stage18h_state.get("effect_label_rows", 0) or 0)
                    or count_sum != int(stage18h_state.get("effect_label_rows", 0) or 0)
                    or (full_materialized and stage18h_state.get("ready") is not True)
                ):
                    failures.append("Stage 18H direct effect-label audit is not locked to rank0 direct-writeback boundaries")
                for label, path in {
                    "Stage18H direct metric manifest": STAGE18H_I2PNET_NATURAL_MANIFEST,
                    "Stage18H metric harm": STAGE18H_I2PNET_NATURAL_METRIC_HARM,
                    "Stage18H effect labels": STAGE18H_I2PNET_NATURAL_LABELS,
                    "Stage18H direct writeback audit": STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT,
                    "Stage18H magnitude bins": STAGE18H_I2PNET_NATURAL_BINS,
                    "Stage18H compatible diagnostic": STAGE18H_I2PNET_NATURAL_COMPATIBLE,
                    "Stage18H audit md": STAGE18H_I2PNET_NATURAL_AUDIT_MD,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            if STAGE18I_I2PNET_NATURAL_REPORT.exists():
                stage18i_state = json.loads(STAGE18I_I2PNET_NATURAL_REPORT.read_text(encoding="utf-8"))
                direct_counts = stage18i_state.get("direct_writeback_counts") or {}
                accepted_counts = stage18i_state.get("accepted_counts") or {}
                claim_boundary = stage18i_state.get("claim_boundary") or {}
                raw_report = (
                    json.loads(STAGE18I_I2PNET_NATURAL_RAW_REPORT.read_text(encoding="utf-8"))
                    if STAGE18I_I2PNET_NATURAL_RAW_REPORT.exists()
                    else {}
                )
                bucket_counts = raw_report.get("overall_policy_bucket_counts") or {}
                r0_counts = bucket_counts.get("R0_safe_accept") or {}
                if (
                    stage18i_state.get("ready") is not True
                    or stage18i_state.get("audit_ready") is not True
                    or stage18i_state.get("stage") != "stage18i_i2pnet_natural_frozen_policy_audit"
                    or stage18i_state.get("protocol") != "I2PNet-natural"
                    or stage18i_state.get("target_common_input_pool") != 34149
                    or stage18i_state.get("canonical_full_pool") != 34149
                    or stage18i_state.get("policy_rows") != 34149
                    or stage18i_state.get("unique_samples") != 34149
                    or stage18i_state.get("rank0_only") is not True
                    or stage18i_state.get("policy_changed") is not False
                    or stage18i_state.get("stage10_policy_changed") is not False
                    or stage18i_state.get("threshold_retuned") is not False
                    or stage18i_state.get("labels_used_for_policy_execution") is not False
                    or stage18i_state.get("stage18h_labels_used_for_audit_only") is not True
                    or stage18i_state.get("stage18i_accept_merged_into_main_table") is not False
                    or stage18i_state.get("accepted_definition") != "R0_safe_accept"
                    or stage18i_state.get("transfer_status") != "clean_transfer_with_supplement_level_coverage"
                    or int(direct_counts.get("rows", 0) or 0) != 34149
                    or int(direct_counts.get("beneficial", 0) or 0) != 2521
                    or int(direct_counts.get("harmful", 0) or 0) != 3848
                    or int(direct_counts.get("no_risk_change", 0) or 0) != 27780
                    or int(accepted_counts.get("rows", 0) or 0) != 186
                    or int(accepted_counts.get("beneficial", 0) or 0) != 186
                    or int(accepted_counts.get("harmful", 0) or 0) != 0
                    or int(accepted_counts.get("no_risk_change", 0) or 0) != 0
                    or int(stage18i_state.get("stage18f_compatible_rows", 0) or 0) != 4918
                    or int(stage18i_state.get("stage18h_rank0_compatible_subset", 0) or 0) != 2463
                    or claim_boundary.get("stage10_main_table_unchanged") is not True
                    or claim_boundary.get("high_conf_quality_buckets_diagnostic_only") is not True
                    or claim_boundary.get("compatible_subset_diagnostic_only") is not True
                    or raw_report.get("ready") is not True
                    or raw_report.get("source_scope") != "stage18i_i2pnet_natural_full_common_input"
                    or int(raw_report.get("validation_rows", 0) or 0) != 34149
                    or int(r0_counts.get("rows", 0) or 0) != 186
                ):
                    failures.append("Stage18I frozen-policy audit is not locked to the 34,149-row supplement-only boundary")
                if STAGE18I_I2PNET_NATURAL_TABLE.exists():
                    table_state = json.loads(STAGE18I_I2PNET_NATURAL_TABLE.read_text(encoding="utf-8"))
                    if (
                        table_state.get("ready") is not True
                        or table_state.get("source_scope") != "stage18i_i2pnet_natural_full_common_input"
                        or len(table_state.get("rows") or []) != 34149
                    ):
                        failures.append("Stage18I frozen policy table is not the full 34,149-row table")
                for label, path in {
                    "Stage18I raw transfer report": STAGE18I_I2PNET_NATURAL_RAW_REPORT,
                    "Stage18I frozen policy table": STAGE18I_I2PNET_NATURAL_TABLE,
                    "Stage18I frozen policy audit": STAGE18I_I2PNET_NATURAL_AUDIT,
                    "Stage18I bucket composition": STAGE18I_I2PNET_NATURAL_BUCKETS,
                    "Stage18I magnitude evidence shift": STAGE18I_I2PNET_NATURAL_MAGNITUDE,
                    "Stage18I compatible diagnostic": STAGE18I_I2PNET_NATURAL_COMPATIBLE,
                    "Stage18I audit md": STAGE18I_I2PNET_NATURAL_AUDIT_MD,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            else:
                failures.append("Stage18I frozen-policy audit report is missing")
            if STAGE21A_CERTIFICATE_COMPILER_REPORT.exists():
                stage21a_state = json.loads(STAGE21A_CERTIFICATE_COMPILER_REPORT.read_text(encoding="utf-8"))
                checks = stage21a_state.get("checks") or {}
                claim_boundary = stage21a_state.get("claim_boundary") or {}
                compiler = stage21a_state.get("compiler") or {}
                if (
                    stage21a_state.get("ready") is not True
                    or stage21a_state.get("stage") != "stage21a_safety_certificate_compiler"
                    or stage21a_state.get("result_level") not in {"A-level", "B-level", "C-level", "Fail"}
                    or int(compiler.get("beam_size", 0) or 0) != 200
                    or int(compiler.get("max_certificate_size", 0) or 0) != 8
                    or int(compiler.get("min_calibration_accept", 0) or 0) != 20
                    or checks.get("policy_changed") is not False
                    or checks.get("stage10_main_table_unchanged") is not True
                    or checks.get("stage10_main_anchor_consistent") is not True
                    or checks.get("labels_used_for_policy_execution") is not False
                    or checks.get("threshold_retuned") is not False
                    or checks.get("full_pool_used_for_compilation") is not False
                    or checks.get("scene_split_overlap") is not False
                    or checks.get("forbidden_leakage_fields_used") != []
                    or claim_boundary.get("methodization_audit") is not True
                    or claim_boundary.get("stage10_main_table_unchanged") is not True
                    or claim_boundary.get("stage21a_accept_merged_into_stage10_main_table") is not False
                    or claim_boundary.get("labels_used_for_policy_execution") is not False
                    or claim_boundary.get("full_pool_used_for_compilation") is not False
                    or claim_boundary.get("heldout_used_for_compilation") is not False
                    or claim_boundary.get("i2pnet_used_for_compilation") is not False
                ):
                    failures.append("Stage21-A certificate compiler is not locked to the methodization-only boundary")
                for label, path in {
                    "Stage21-A primitive library": STAGE21A_PRIMITIVE_LIBRARY,
                    "Stage21-A compiled certificates": STAGE21A_COMPILED_CERTIFICATES,
                    "Stage21-A scene split audit": STAGE21A_SCENE_SPLIT_AUDIT,
                    "Stage21-A full audit comparison": STAGE21A_FULL_AUDIT_COMPARISON,
                    "Stage21-A I2PNet transfer audit": STAGE21A_I2PNET_TRANSFER_AUDIT,
                    "Stage21-A search frontier": STAGE21A_SEARCH_FRONTIER,
                    "Stage21-A audit md": STAGE21A_AUDIT_MD,
                    "Stage21-A tex table": STAGE21A_TEX_TABLE,
                    "Stage21-A frontier figure": STAGE21A_FRONTIER_FIGURE,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            else:
                failures.append("Stage21-A certificate compiler report is missing")
            if STAGE21B_TOKEN_EVIDENCE_REPORT.exists():
                stage21b_state = json.loads(STAGE21B_TOKEN_EVIDENCE_REPORT.read_text(encoding="utf-8"))
                checks = stage21b_state.get("checks") or {}
                claim_boundary = stage21b_state.get("claim_boundary") or {}
                coverage = stage21b_state.get("coverage_audit") or {}
                leakage = stage21b_state.get("leakage_checks") or {}
                audit_findings = stage21b_state.get("audit_findings") or {}
                subthreshold = audit_findings.get("subthreshold_clean_certificate_diagnostic") or {}
                if (
                    stage21b_state.get("ready") is not True
                    or stage21b_state.get("stage") != "stage21b_token_evidence_head"
                    or stage21b_state.get("result_level") not in {"A-level", "B-level", "C-level", "Fail"}
                    or checks.get("policy_changed") is not False
                    or checks.get("stage10_main_table_unchanged") is not True
                    or checks.get("stage10_main_anchor_consistent") is not True
                    or checks.get("labels_used_for_policy_execution") is not False
                    or checks.get("buckets_used_for_policy_execution") is not False
                    or checks.get("threshold_retuned") is not False
                    or checks.get("threshold_source_calibration_only") is not True
                    or checks.get("full_pool_used_for_training") is not False
                    or checks.get("full_pool_used_for_threshold_selection") is not False
                    or checks.get("validation_used_for_threshold_selection") is not False
                    or checks.get("heldout_used_for_threshold_selection") is not False
                    or checks.get("i2pnet_used_for_training") is not False
                    or checks.get("i2pnet_used_for_threshold_selection") is not False
                    or checks.get("scene_split_overlap") is not False
                    or checks.get("forbidden_execution_fields_used") != []
                    or checks.get("compiler_completed") is not True
                    or leakage.get("forbidden_execution_fields_used") != []
                    or leakage.get("labels_or_buckets_in_execution_features") is not False
                    or leakage.get("labels_used_for_policy_execution") is not False
                    or subthreshold.get("diagnostic_only") is not True
                    or subthreshold.get("used_for_decision") is not False
                    or int(subthreshold.get("non_trivial_min_accept", 0) or 0) < 20
                    or claim_boundary.get("methodization_audit") is not True
                    or claim_boundary.get("stage10_main_table_unchanged") is not True
                    or claim_boundary.get("stage21b_accept_merged_into_stage10_main_table") is not False
                    or claim_boundary.get("labels_used_for_policy_execution") is not False
                    or claim_boundary.get("full_pool_used_for_training") is not False
                    or claim_boundary.get("full_pool_used_for_threshold_selection") is not False
                    or claim_boundary.get("heldout_used_for_training") is not False
                    or claim_boundary.get("heldout_used_for_threshold_selection") is not False
                    or claim_boundary.get("i2pnet_used_for_training") is not False
                    or claim_boundary.get("i2pnet_used_for_threshold_selection") is not False
                    or claim_boundary.get("stage21a_remains_boundary_evidence") is not True
                    or int(coverage.get("stage10_policy_rows", 0) or 0) != 68298
                    or int(coverage.get("stage10_token_rows_available", 0) or 0) != 64850
                    or int(coverage.get("i2pnet_policy_rows", 0) or 0) != 34149
                    or int(coverage.get("i2pnet_token_rows_available", 0) or 0) != 32430
                ):
                    failures.append("Stage21-B token evidence head is not locked to the methodization-only boundary")
                for label, path in {
                    "Stage21-B token manifest": STAGE21B_TOKEN_MANIFEST,
                    "Stage21-B split audit": STAGE21B_SPLIT_AUDIT,
                    "Stage21-B calibration curve": STAGE21B_CALIBRATION_CURVE,
                    "Stage21-B full policy audit": STAGE21B_FULL_POLICY_AUDIT,
                    "Stage21-B I2PNet transfer audit": STAGE21B_I2PNET_TRANSFER_AUDIT,
                    "Stage21-B case panel": STAGE21B_CASE_PANEL,
                    "Stage21-B audit md": STAGE21B_AUDIT_MD,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            else:
                failures.append("Stage21-B token evidence head report is missing")
            if STAGE21C_CLAUSE_VETO_REPORT.exists():
                stage21c_state = json.loads(STAGE21C_CLAUSE_VETO_REPORT.read_text(encoding="utf-8"))
                checks = stage21c_state.get("checks") or {}
                claim_boundary = stage21c_state.get("claim_boundary") or {}
                full_counts = stage21c_state.get("full_counts") or {}
                heldout_counts = stage21c_state.get("heldout_counts") or {}
                i2pnet_counts = stage21c_state.get("i2pnet_counts") or {}
                if (
                    stage21c_state.get("ready") is not True
                    or stage21c_state.get("stage") != "stage21c_clause_veto_induction"
                    or stage21c_state.get("result_level") not in {"A-level", "B-level", "C-level", "Fail"}
                    or checks.get("policy_changed") is not False
                    or checks.get("stage10_main_table_unchanged") is not True
                    or checks.get("stage10_main_anchor_consistent") is not True
                    or checks.get("labels_used_for_policy_execution") is not False
                    or checks.get("threshold_retuned") is not False
                    or checks.get("full_pool_used_for_threshold_selection") is not False
                    or checks.get("validation_used_for_threshold_selection") is not False
                    or checks.get("heldout_used_for_threshold_selection") is not False
                    or checks.get("i2pnet_used_for_threshold_selection") is not False
                    or checks.get("stage21b_scores_used_for_execution") is not False
                    or checks.get("forbidden_leakage_fields_used") != []
                    or checks.get("compiler_completed") is not True
                    or claim_boundary.get("methodization_audit") is not True
                    or claim_boundary.get("stage10_main_table_unchanged") is not True
                    or claim_boundary.get("stage21c_accept_merged_into_stage10_main_table") is not False
                    or claim_boundary.get("labels_used_for_policy_execution") is not False
                    or claim_boundary.get("full_pool_used_for_threshold_selection") is not False
                    or claim_boundary.get("heldout_used_for_threshold_selection") is not False
                    or claim_boundary.get("i2pnet_used_for_threshold_selection") is not False
                    or claim_boundary.get("stage21a_remains_boundary_evidence") is not True
                    or claim_boundary.get("stage21b_remains_learning_boundary_evidence") is not True
                    or int(full_counts.get("beneficial", 0) or 0) != 6
                    or int(full_counts.get("harmful", 0) or 0) != 1
                    or int(full_counts.get("no_risk_change", 0) or 0) != 11
                    or int(heldout_counts.get("harmful", 0) or 0) != 1
                    or int(heldout_counts.get("no_risk_change", 0) or 0) != 10
                    or int(i2pnet_counts.get("beneficial", 0) or 0) != 3
                    or int(i2pnet_counts.get("harmful", 0) or 0) != 4
                    or int(i2pnet_counts.get("no_risk_change", 0) or 0) != 17
                ):
                    failures.append("Stage21-C clause/veto induction is not locked to the methodization-only boundary")
                for label, path in {
                    "Stage21-C clause/veto report": STAGE21C_CLAUSE_VETO_REPORT,
                    "Stage21-C positive islands": STAGE21C_POSITIVE_ISLANDS,
                    "Stage21-C veto clauses": STAGE21C_VETO_CLAUSES,
                    "Stage21-C compiled certificates": STAGE21C_COMPILED_CERTIFICATES,
                    "Stage21-C calibration audit": STAGE21C_CALIBRATION_AUDIT,
                    "Stage21-C full audit": STAGE21C_FULL_AUDIT,
                    "Stage21-C I2PNet audit": STAGE21C_I2PNET_AUDIT,
                    "Stage21-C audit md": STAGE21C_AUDIT_MD,
                    "Stage21-C tex table": STAGE21C_TEX_TABLE,
                    "Stage21-C frontier figure": STAGE21C_FRONTIER_FIGURE,
                    "Stage21-C diagram figure": STAGE21C_DIAGRAM_FIGURE,
                }.items():
                    if not path.exists() or path.stat().st_size == 0:
                        failures.append(f"{label} is missing or empty")
            else:
                failures.append("Stage21-C clause/veto induction report is missing")
    if state_marker == "repair_reproduction_foundation":
        combined_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in ACTIVE_REFERENCE_FILES
            if path.exists()
        )
        if "复现基础" not in combined_text and "上游 official eval" not in combined_text:
            failures.append("reproduction gate records repairing foundation but active docs do not state it")
    direct_summary = json.loads(DIRECT_PAIRING_SUMMARY.read_text(encoding="utf-8")) if DIRECT_PAIRING_SUMMARY.exists() else {}
    if not direct_summary.get("ready"):
        failures.append("direct writeback pairing summary is not ready")
    full_summary = direct_summary.get("bevcalib_to_bevfusion_existing_full", {}) if isinstance(direct_summary, dict) else {}
    if direct_summary.get("ready") and int(full_summary.get("rows", 0) or 0) <= 0:
        failures.append("direct writeback pairing summary is ready without retained canonical full rows")
    hygiene = json.loads(HYGIENE_OUTPUT.read_text(encoding="utf-8")) if HYGIENE_OUTPUT.exists() else {}
    if hygiene and not hygiene.get("ready"):
        failures.append("workspace hygiene audit is not ready")
    visualization_audit = json.loads(VISUALIZATION_AUDIT_OUTPUT.read_text(encoding="utf-8")) if VISUALIZATION_AUDIT_OUTPUT.exists() else {}
    if not visualization_audit:
        failures.append("README visualization integrity audit is missing")
    elif not visualization_audit.get("ready"):
        failures.append("README visualization integrity audit is not ready")
    stage0_2_freeze = json.loads(STAGE0_2_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE0_2_FREEZE_OUTPUT.exists() else {}
    if not stage0_2_freeze:
        failures.append("Stage 0-2 freeze audit is missing")
    elif not stage0_2_freeze.get("ready") or not stage0_2_freeze.get("frozen"):
        failures.append("Stage 0-2 freeze audit is not frozen")
    stage3_freeze = json.loads(STAGE3_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE3_FREEZE_OUTPUT.exists() else {}
    if not stage3_freeze:
        failures.append("Stage 3 freeze audit is missing")
    elif not stage3_freeze.get("ready") or not stage3_freeze.get("frozen"):
        failures.append("Stage 3 freeze audit is not frozen")
    stage4_freeze = json.loads(STAGE4_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE4_FREEZE_OUTPUT.exists() else {}
    if not stage4_freeze:
        failures.append("Stage 4 freeze audit is missing")
    elif not stage4_freeze.get("ready") or not stage4_freeze.get("frozen"):
        failures.append("Stage 4 freeze audit is not frozen")
    stage5_freeze = json.loads(STAGE5_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE5_FREEZE_OUTPUT.exists() else {}
    if not stage5_freeze:
        failures.append("Stage 5 freeze audit is missing")
    elif not stage5_freeze.get("ready") or not stage5_freeze.get("frozen"):
        failures.append("Stage 5 freeze audit is not frozen")
    stage6_boundary = json.loads(STAGE6_BOUNDARY_OUTPUT.read_text(encoding="utf-8")) if STAGE6_BOUNDARY_OUTPUT.exists() else {}
    if not stage6_boundary:
        failures.append("Stage 6 pre-writeback boundary audit is missing")
    elif not stage6_boundary.get("ready") or not stage6_boundary.get("frozen"):
        failures.append("Stage 6 pre-writeback boundary audit is not frozen")
    stage0_7_cleanliness = json.loads(STAGE0_7_CLEANLINESS_OUTPUT.read_text(encoding="utf-8")) if STAGE0_7_CLEANLINESS_OUTPUT.exists() else {}
    if not stage0_7_cleanliness:
        failures.append("Stage 0-7 cleanliness audit is missing")
    elif not stage0_7_cleanliness.get("ready"):
        failures.append("Stage 0-7 cleanliness audit is not ready")
    stage7_semantic_regions = json.loads(STAGE7_SEMANTIC_REGIONS_OUTPUT.read_text(encoding="utf-8")) if STAGE7_SEMANTIC_REGIONS_OUTPUT.exists() else {}
    if not stage7_semantic_regions:
        failures.append("Stage 7 semantic region freeze audit is missing")
    elif not stage7_semantic_regions.get("ready") or not stage7_semantic_regions.get("frozen"):
        failures.append("Stage 7 semantic region freeze audit is not frozen")
    stage8_temporal_window = json.loads(STAGE8_TEMPORAL_WINDOW_OUTPUT.read_text(encoding="utf-8")) if STAGE8_TEMPORAL_WINDOW_OUTPUT.exists() else {}
    if not stage8_temporal_window:
        failures.append("Stage 8 temporal window freeze audit is missing")
    elif not stage8_temporal_window.get("ready") or not stage8_temporal_window.get("frozen"):
        failures.append("Stage 8 temporal window freeze audit is not frozen")
    stage8_cleanliness = json.loads(STAGE8_CLEANLINESS_OUTPUT.read_text(encoding="utf-8")) if STAGE8_CLEANLINESS_OUTPUT.exists() else {}
    if not stage8_cleanliness:
        failures.append("Stage 8 cleanliness audit is missing")
    elif not stage8_cleanliness.get("ready"):
        failures.append("Stage 8 cleanliness audit is not ready")
    stage9_interface_freeze = json.loads(STAGE9_INTERFACE_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE9_INTERFACE_FREEZE_OUTPUT.exists() else {}
    if not stage9_interface_freeze:
        failures.append("Stage 9 repaired positive interface freeze audit is missing")
    elif not stage9_interface_freeze.get("ready") or not stage9_interface_freeze.get("frozen"):
        failures.append("Stage 9 repaired positive interface freeze audit is not frozen")
    stage9_longer_window = json.loads(STAGE9_LONGER_WINDOW_OUTPUT.read_text(encoding="utf-8")) if STAGE9_LONGER_WINDOW_OUTPUT.exists() else {}
    if not stage9_longer_window:
        failures.append("Stage 9 longer-window temporal accumulation audit is missing")
    elif not stage9_longer_window.get("ready"):
        failures.append("Stage 9 longer-window temporal accumulation audit is not ready")
    stage9_rwise_alignment = json.loads(STAGE9_RWISE_ALIGNMENT_OUTPUT.read_text(encoding="utf-8")) if STAGE9_RWISE_ALIGNMENT_OUTPUT.exists() else {}
    if not stage9_rwise_alignment:
        failures.append("Stage 9 R-wise evidence alignment audit is missing")
    elif not stage9_rwise_alignment.get("ready"):
        failures.append("Stage 9 R-wise evidence alignment audit is not ready")
    stage9_v3_geometric_feasibility = json.loads(STAGE9_V3_GEOMETRIC_FEASIBILITY_OUTPUT.read_text(encoding="utf-8")) if STAGE9_V3_GEOMETRIC_FEASIBILITY_OUTPUT.exists() else {}
    if not stage9_v3_geometric_feasibility:
        failures.append("Stage 9 v3 geometric feasibility audit is missing")
    elif not stage9_v3_geometric_feasibility.get("ready"):
        failures.append("Stage 9 v3 geometric feasibility audit is not ready")
    stage9_v3_raw_report = json.loads(STAGE9_V3_RAW_GEOMETRIC_REPORT.read_text(encoding="utf-8")) if STAGE9_V3_RAW_GEOMETRIC_REPORT.exists() else {}
    if not STAGE9_V3_RAW_GEOMETRIC_EVIDENCE.exists():
        failures.append("Stage 9 v3.1 raw geometric evidence is missing")
    elif not stage9_v3_raw_report.get("ready"):
        failures.append("Stage 9 v3.1 raw geometric evidence report is not ready")
    stage9_v3_raw_audit = json.loads(STAGE9_V3_RAW_GEOMETRIC_AUDIT.read_text(encoding="utf-8")) if STAGE9_V3_RAW_GEOMETRIC_AUDIT.exists() else {}
    if not stage9_v3_raw_audit:
        failures.append("Stage 9 v3.1 raw geometric evidence audit is missing")
    elif not stage9_v3_raw_audit.get("ready"):
        failures.append("Stage 9 v3.1 raw geometric evidence audit is not ready")
    stage9_v3_raw_positive_cluster = json.loads(STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION.exists() else {}
    if not stage9_v3_raw_positive_cluster:
        failures.append("Stage 9 v3.1 raw positive cluster inspection is missing")
    elif not stage9_v3_raw_positive_cluster.get("ready"):
        failures.append("Stage 9 v3.1 raw positive cluster inspection is not ready")
    stage9_v4_report = json.loads(STAGE9_V4_3D_OCCUPANCY_REPORT.read_text(encoding="utf-8")) if STAGE9_V4_3D_OCCUPANCY_REPORT.exists() else {}
    if not STAGE9_V4_3D_OCCUPANCY_EVIDENCE.exists():
        failures.append("Stage 9 v4 multi-sweep 3D occupancy evidence is missing")
    elif not stage9_v4_report.get("ready"):
        failures.append("Stage 9 v4 multi-sweep 3D occupancy evidence report is not ready")
    stage9_v4_audit = json.loads(STAGE9_V4_3D_OCCUPANCY_AUDIT.read_text(encoding="utf-8")) if STAGE9_V4_3D_OCCUPANCY_AUDIT.exists() else {}
    if not stage9_v4_audit:
        failures.append("Stage 9 v4 multi-sweep 3D occupancy evidence audit is missing")
    elif not stage9_v4_audit.get("ready"):
        failures.append("Stage 9 v4 multi-sweep 3D occupancy evidence audit is not ready")
    stage9_v4_positive_cluster = json.loads(STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION.exists() else {}
    if not stage9_v4_positive_cluster:
        failures.append("Stage 9 v4 3D positive cluster inspection is missing")
    elif not stage9_v4_positive_cluster.get("ready"):
        failures.append("Stage 9 v4 3D positive cluster inspection is not ready")
    stage9_v5_report = json.loads(STAGE9_V5_FULL_SENSOR_REPORT.read_text(encoding="utf-8")) if STAGE9_V5_FULL_SENSOR_REPORT.exists() else {}
    if not STAGE9_V5_FULL_SENSOR_FEATURE_CACHE.exists():
        failures.append("Stage 9 v5 full-sensor feature cache is missing")
    elif not stage9_v5_report.get("ready"):
        failures.append("Stage 9 v5 full-sensor feature cache report is not ready")
    stage9_v5_audit = json.loads(STAGE9_V5_FULL_SENSOR_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_FULL_SENSOR_AUDIT.exists() else {}
    if not stage9_v5_audit:
        failures.append("Stage 9 v5 full-sensor pairwise evidence audit is missing")
    elif not stage9_v5_audit.get("ready"):
        failures.append("Stage 9 v5 full-sensor pairwise evidence audit is not ready")
    stage9_v5_positive_cluster = json.loads(STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION.exists() else {}
    if not stage9_v5_positive_cluster:
        failures.append("Stage 9 v5 full-sensor positive cluster inspection is missing")
    elif not stage9_v5_positive_cluster.get("ready"):
        failures.append("Stage 9 v5 full-sensor positive cluster inspection is not ready")
    stage9_v5_harmful_leakage = json.loads(STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION.exists() else {}
    if not stage9_v5_harmful_leakage:
        failures.append("Stage 9 v5 full-sensor harmful leakage inspection is missing")
    elif not stage9_v5_harmful_leakage.get("ready"):
        failures.append("Stage 9 v5 full-sensor harmful leakage inspection is not ready")
    stage9_v5_1_report = json.loads(STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT.read_text(encoding="utf-8")) if STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT.exists() else {}
    if not STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE.exists():
        failures.append("Stage 9 v5.1 local alignment feature cache is missing")
    elif not stage9_v5_1_report.get("ready"):
        failures.append("Stage 9 v5.1 local alignment feature cache report is not ready")
    stage9_v5_1_audit = json.loads(STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT.exists() else {}
    if not stage9_v5_1_audit:
        failures.append("Stage 9 v5.1 local alignment and harm suppression audit is missing")
    elif not stage9_v5_1_audit.get("ready"):
        failures.append("Stage 9 v5.1 local alignment and harm suppression audit is not ready")
    stage9_v5_2_report = json.loads(STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT.read_text(encoding="utf-8")) if STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT.exists() else {}
    if not STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE.exists():
        failures.append("Stage 9 v5.2 dense correspondence feature cache is missing")
    elif not stage9_v5_2_report.get("ready"):
        failures.append("Stage 9 v5.2 dense correspondence feature cache report is not ready")
    stage9_v5_2_audit = json.loads(STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT.exists() else {}
    if not stage9_v5_2_audit:
        failures.append("Stage 9 v5.2 dense correspondence alignment audit is missing")
    elif not stage9_v5_2_audit.get("ready"):
        failures.append("Stage 9 v5.2 dense correspondence alignment audit is not ready")
    stage9_v5_2_replay = json.loads(STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY.read_text(encoding="utf-8")) if STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY.exists() else {}
    if not stage9_v5_2_replay:
        failures.append("Stage 9 v5.2 harmful leakage replay is missing")
    elif not stage9_v5_2_replay.get("ready"):
        failures.append("Stage 9 v5.2 harmful leakage replay is not ready")
    stage9_v5_2_safe_gate = json.loads(STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT.exists() else {}
    if not stage9_v5_2_safe_gate:
        failures.append("Stage 9 v5.2 safe dense gate audit is missing")
    elif not stage9_v5_2_safe_gate.get("ready"):
        failures.append("Stage 9 v5.2 safe dense gate audit is not ready")
    stage9_v5_2_compression = json.loads(STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION.exists() else {}
    if not stage9_v5_2_compression:
        failures.append("Stage 9 v5.2 dense compression loss inspection is missing")
    elif not stage9_v5_2_compression.get("ready"):
        failures.append("Stage 9 v5.2 dense compression loss inspection is not ready")
    stage9_v5_3_report = json.loads(STAGE9_V5_3_DENSE_TOKEN_SET_REPORT.read_text(encoding="utf-8")) if STAGE9_V5_3_DENSE_TOKEN_SET_REPORT.exists() else {}
    if not STAGE9_V5_3_DENSE_TOKEN_SET_DATASET.exists():
        failures.append("Stage 9 v5.3 dense token-set dataset is missing")
    elif not stage9_v5_3_report.get("ready"):
        failures.append("Stage 9 v5.3 dense token-set dataset report is not ready")
    stage9_v5_3_topk = json.loads(STAGE9_V5_3_TOPK_RISK_VETO_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_3_TOPK_RISK_VETO_AUDIT.exists() else {}
    if not stage9_v5_3_topk:
        failures.append("Stage 9 v5.3 top-k risk veto audit is missing")
    elif not stage9_v5_3_topk.get("ready"):
        failures.append("Stage 9 v5.3 top-k risk veto audit is not ready")
    stage9_v5_3_cluster = json.loads(STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT.exists() else {}
    if not stage9_v5_3_cluster:
        failures.append("Stage 9 v5.3 positive cluster audit is missing")
    elif not stage9_v5_3_cluster.get("ready"):
        failures.append("Stage 9 v5.3 positive cluster audit is not ready")
    stage9_v5_3_failure_modes = json.loads(STAGE9_V5_3_FAILURE_MODES_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V5_3_FAILURE_MODES_INSPECTION.exists() else {}
    if not stage9_v5_3_failure_modes:
        failures.append("Stage 9 v5.3 gate failure-mode inspection is missing")
    elif not stage9_v5_3_failure_modes.get("ready"):
        failures.append("Stage 9 v5.3 gate failure-mode inspection is not ready")
    stage9_v5_4_safe_positive = json.loads(STAGE9_V5_4_SAFE_POSITIVE_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_4_SAFE_POSITIVE_AUDIT.exists() else {}
    if not stage9_v5_4_safe_positive:
        failures.append("Stage 9 v5.4 safe-positive token scoring audit is missing")
    elif not stage9_v5_4_safe_positive.get("ready"):
        failures.append("Stage 9 v5.4 safe-positive token scoring audit is not ready")
    stage9_v5_4_rwise = json.loads(STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION.exists() else {}
    if not stage9_v5_4_rwise:
        failures.append("Stage 9 v5.4 R-wise token alignment inspection is missing")
    elif not stage9_v5_4_rwise.get("ready"):
        failures.append("Stage 9 v5.4 R-wise token alignment inspection is not ready")
    stage9_v5_4_veto = json.loads(STAGE9_V5_4_VETO_PRESERVING_AUDIT.read_text(encoding="utf-8")) if STAGE9_V5_4_VETO_PRESERVING_AUDIT.exists() else {}
    if not stage9_v5_4_veto:
        failures.append("Stage 9 v5.4 veto-preserving gate audit is missing")
    elif not stage9_v5_4_veto.get("ready"):
        failures.append("Stage 9 v5.4 veto-preserving gate audit is not ready")
    stage9_v5_5_visibility = json.loads(STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION.read_text(encoding="utf-8")) if STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION.exists() else {}
    if not stage9_v5_5_visibility:
        failures.append("Stage 9 v5.5 beneficial visibility attribution is missing")
    elif not stage9_v5_5_visibility.get("ready"):
        failures.append("Stage 9 v5.5 beneficial visibility attribution is not ready")
    stage9_v5_5_front_bev = json.loads(STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP.read_text(encoding="utf-8")) if STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP.exists() else {}
    if not stage9_v5_5_front_bev:
        failures.append("Stage 9 v5.5 front-vs-BEV visibility gap audit is missing")
    elif not stage9_v5_5_front_bev.get("ready"):
        failures.append("Stage 9 v5.5 front-vs-BEV visibility gap audit is not ready")
    stage9_v5_5_multicam = json.loads(STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE.read_text(encoding="utf-8")) if STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE.exists() else {}
    if not stage9_v5_5_multicam:
        failures.append("Stage 9 v5.5 multicam visibility probe is missing")
    elif not stage9_v5_5_multicam.get("ready"):
        failures.append("Stage 9 v5.5 multicam visibility probe is not ready")
    stage9_v6_cache = json.loads(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT.read_text(encoding="utf-8")) if STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT.exists() else {}
    if not stage9_v6_cache:
        failures.append("Stage 9 v6 multicam semantic cache report is missing")
    elif not stage9_v6_cache.get("ready"):
        failures.append("Stage 9 v6 multicam semantic cache report is not ready")
    stage9_v6_quality = json.loads(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY.read_text(encoding="utf-8")) if STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY.exists() else {}
    if not stage9_v6_quality:
        failures.append("Stage 9 v6 multicam semantic cache quality audit is missing")
    elif not stage9_v6_quality.get("ready"):
        failures.append("Stage 9 v6 multicam semantic cache quality audit is not ready")
    stage9_v6_dense_probe = json.loads(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT.read_text(encoding="utf-8")) if STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT.exists() else {}
    if not stage9_v6_dense_probe:
        failures.append("Stage 9 v6 visibility-guided dense probe audit is missing")
    elif not stage9_v6_dense_probe.get("ready"):
        failures.append("Stage 9 v6 visibility-guided dense probe audit is not ready")
    stage9_v6_contamination = json.loads(STAGE9_V6_CONTAMINATION_INSPECTION.read_text(encoding="utf-8")) if STAGE9_V6_CONTAMINATION_INSPECTION.exists() else {}
    if not stage9_v6_contamination:
        failures.append("Stage 9 v6 contamination inspection is missing")
    elif not stage9_v6_contamination.get("ready"):
        failures.append("Stage 9 v6 contamination inspection is not ready")
    stage9_v6_camera_density = json.loads(STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT.read_text(encoding="utf-8")) if STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT.exists() else {}
    if not stage9_v6_camera_density:
        failures.append("Stage 9 v6 camera agreement/density audit is missing")
    elif not stage9_v6_camera_density.get("ready"):
        failures.append("Stage 9 v6 camera agreement/density audit is not ready")
    stage9_v6_camerawise_veto = json.loads(STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT.read_text(encoding="utf-8")) if STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT.exists() else {}
    if not stage9_v6_camerawise_veto:
        failures.append("Stage 9 v6 camera-wise risk veto audit is missing")
    elif not stage9_v6_camerawise_veto.get("ready"):
        failures.append("Stage 9 v6 camera-wise risk veto audit is not ready")
    stage9_v6_1_gate = json.loads(STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT.read_text(encoding="utf-8")) if STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT.exists() else {}
    if not stage9_v6_1_gate:
        failures.append("Stage 9 v6.1 veto-preserving multicam gate report is missing")
    elif not stage9_v6_1_gate.get("ready"):
        failures.append("Stage 9 v6.1 veto-preserving multicam gate report is not ready")
    stage9_v6_1_plus = json.loads(STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT.read_text(encoding="utf-8")) if STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT.exists() else {}
    if not stage9_v6_1_plus:
        failures.append("Stage 9 v6.1+ CVPR robustness report is missing")
    elif not stage9_v6_1_plus.get("ready"):
        failures.append("Stage 9 v6.1+ CVPR robustness report is not ready")
    stage10_small_scope = json.loads(STAGE10_SMALL_SCOPE_REPORT.read_text(encoding="utf-8")) if STAGE10_SMALL_SCOPE_REPORT.exists() else {}
    if not stage10_small_scope:
        failures.append("Stage 10 small-scope v6 report is missing")
    elif not stage10_small_scope.get("ready"):
        failures.append("Stage 10 small-scope v6 report is not ready")
    for label, path in {
        "Stage 10 small-scope decision table": STAGE10_SMALL_SCOPE_DECISION_TABLE,
        "Stage 10 small-scope decision audit": STAGE10_SMALL_SCOPE_DECISION_AUDIT,
        "Stage 10 small-scope threshold retention audit": STAGE10_SMALL_SCOPE_THRESHOLD_RETENTION_AUDIT,
        "Stage 10 small-scope failure boundary audit": STAGE10_SMALL_SCOPE_FAILURE_BOUNDARY_AUDIT,
    }.items():
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not payload:
            failures.append(f"{label} is missing")
        elif not payload.get("ready"):
            failures.append(f"{label} is not ready")
    stage10_analysis = json.loads(STAGE10_SMALL_SCOPE_ANALYSIS_REPORT.read_text(encoding="utf-8")) if STAGE10_SMALL_SCOPE_ANALYSIS_REPORT.exists() else {}
    if not stage10_analysis:
        failures.append("Stage 10 small-scope v6 prototype boundary analysis report is missing")
    elif not stage10_analysis.get("ready"):
        failures.append("Stage 10 small-scope v6 prototype boundary analysis report is not ready")
    for label, path in {
        "Stage 10 accept bucket profile": STAGE10_SMALL_SCOPE_ACCEPT_PROFILE,
        "Stage 10 defer bucket decomposition": STAGE10_SMALL_SCOPE_DEFER_DECOMPOSITION,
        "Stage 10 reject diagnostic autopsy": STAGE10_SMALL_SCOPE_REJECT_AUTOPSY,
        "Stage 10 threshold retention detail": STAGE10_SMALL_SCOPE_THRESHOLD_DETAIL,
        "Stage 10 R-wise no-risk interpretation": STAGE10_SMALL_SCOPE_RWISE_NORISK,
        "Stage 10 small-scope summary table": STAGE10_SMALL_SCOPE_SUMMARY_TABLE,
    }.items():
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not payload:
            failures.append(f"{label} is missing")
        elif not payload.get("ready"):
            failures.append(f"{label} is not ready")
    for label, path in {
        "Stage 10.1 ordinary 1,950 multicam semantic cache rows": STAGE10_1_MULTICAM_SEMANTIC_CACHE_ROWS,
        "Stage 10.1 ordinary 1,950 visibility-guided probe rows": STAGE10_1_VISIBILITY_GUIDED_PROBE_ROWS,
    }.items():
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"{label} is missing")
    for label, path in {
        "Stage 10.1 ordinary 1,950 multicam semantic cache report": STAGE10_1_MULTICAM_SEMANTIC_CACHE_REPORT,
        "Stage 10.1 ordinary 1,950 multicam semantic cache quality audit": STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY,
        "Stage 10.1 ordinary 1,950 visibility-guided probe audit": STAGE10_1_VISIBILITY_GUIDED_PROBE_AUDIT,
        "Stage 10.1 ordinary 1,950 decision table": STAGE10_1_DECISION_TABLE,
        "Stage 10.1 ordinary 1,950 decision audit": STAGE10_1_DECISION_AUDIT,
        "Stage 10.1 ordinary 1,950 coverage decomposition": STAGE10_1_COVERAGE_DECOMPOSITION,
        "Stage 10.1 ordinary 1,950 threshold sensitivity": STAGE10_1_THRESHOLD_SENSITIVITY,
        "Stage 10.1 ordinary 1,950 ablation controls": STAGE10_1_ABLATION_CONTROLS,
        "Stage 10.1 ordinary 1,950 bootstrap uncertainty": STAGE10_1_BOOTSTRAP_UNCERTAINTY,
        "Stage 10.1 ordinary 1,950 multicam expansion report": STAGE10_1_MULTICAM_EXPANSION_REPORT,
    }.items():
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not payload:
            failures.append(f"{label} is missing")
        elif not payload.get("ready"):
            failures.append(f"{label} is not ready")

    if STAGE23C_RANK0_MOAT_REPORT.exists():
        stage23c_state = json.loads(STAGE23C_RANK0_MOAT_REPORT.read_text(encoding="utf-8"))
        checks = stage23c_state.get("checks") or {}
        dataset = stage23c_state.get("dataset") or {}
        primary = stage23c_state.get("primary_audit") or {}
        heldout_top500 = primary.get("source_arbitration_top500_heldout") or {}
        claim_boundary = stage23c_state.get("claim_boundary") or {}
        heldout_contamination = int(heldout_top500.get("contamination", 0) or 0)
        if (
            stage23c_state.get("ready") is not True
            or stage23c_state.get("stage") != "stage23c_rank0_moat_ranker_diagnostic"
            or stage23c_state.get("result_level")
            not in {
                "DiagnosticBlockedHeldoutTop500Contaminated",
                "DiagnosticBlockedTop500Contaminated",
                "DiagnosticCleanIslandCandidate",
                "DiagnosticScoreAuditOnly",
            }
            or int(dataset.get("rank0_rows", 0) or 0) != 68298
            or int(dataset.get("rank0_samples", 0) or 0) != 34149
            or int(dataset.get("source_arbitration_rows", 0) or 0) != 34149
            or checks.get("rank0_only_primary_scope") is not True
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("stage10_main_table_unchanged") is not True
            or checks.get("stage18i_supplement_table_unchanged") is not True
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("forbidden_execution_feature_keys") != []
            or claim_boundary.get("stage23c_is_diagnostic_score_audit") is not True
            or claim_boundary.get("stage23c_is_not_executable_policy") is not True
            or claim_boundary.get("stage23c_accept_merged_into_stage10_main_table") is not False
        ):
            failures.append("Stage23-C rank0 moat diagnostic is not locked to the diagnostic-only boundary")
        if heldout_contamination > 0 and stage23c_state.get("result_level") != "DiagnosticBlockedHeldoutTop500Contaminated":
            failures.append("Stage23-C held-out contamination is not reflected in result_level")
        for label, path in {
            "Stage23-C rank0 moat score table": STAGE23C_RANK0_MOAT_SCORES,
            "Stage23-C rank0 source arbitration": STAGE23C_RANK0_SOURCE_ARBITRATION,
            "Stage23-C rank0 top-k audit": STAGE23C_RANK0_TOPK_AUDIT,
            "Stage23-C rank0 threshold audit": STAGE23C_RANK0_THRESHOLD_AUDIT,
            "Stage23-C hard-pair audit": STAGE23C_HARD_PAIR_AUDIT,
            "Stage23-C hard-triplet audit": STAGE23C_HARD_TRIPLET_AUDIT,
            "Stage23-C uncertainty audit": STAGE23C_UNCERTAINTY_AUDIT,
            "Stage23-C audit md": STAGE23C_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage23-C rank0 moat diagnostic report is missing")

    if STAGE23C2_REPORT.exists():
        stage23c2_state = json.loads(STAGE23C2_REPORT.read_text(encoding="utf-8"))
        checks = stage23c2_state.get("checks") or {}
        bucket_counts = stage23c2_state.get("primary_false_moat_bucket_counts") or {}
        heldout_top500 = stage23c2_state.get("heldout_top500_counts") or {}
        validation_top500 = stage23c2_state.get("validation_top500_counts") or {}
        full_top500 = stage23c2_state.get("full_top500_counts") or {}
        if (
            stage23c2_state.get("ready") is not True
            or stage23c2_state.get("stage") != "stage23c2_no_risk_contamination_autopsy"
            or stage23c2_state.get("result_level") != "NoRiskAutopsyReady"
            or int(stage23c2_state.get("heldout_top500_no_risk_count", 0) or 0) != 423
            or int(heldout_top500.get("beneficial", 0) or 0) != 77
            or int(heldout_top500.get("harmful", 0) or 0) != 0
            or int(heldout_top500.get("no_risk_change", 0) or 0) != 423
            or int(validation_top500.get("beneficial", 0) or 0) != 92
            or int(validation_top500.get("harmful", 0) or 0) != 2
            or int(validation_top500.get("no_risk_change", 0) or 0) != 406
            or int(full_top500.get("beneficial", 0) or 0) != 500
            or int(full_top500.get("harmful", 0) or 0) != 0
            or int(full_top500.get("no_risk_change", 0) or 0) != 0
            or int(bucket_counts.get("hazard_score_too_low", 0) or 0) != 423
            or int(bucket_counts.get("split_distribution_shift", 0) or 0) != 423
            or int(bucket_counts.get("positive_evidence_high_but_no_actual_gain", 0) or 0) != 395
            or int(bucket_counts.get("evidence_complete_but_semantically_uninformative", 0) or 0) != 392
            or int(bucket_counts.get("counterpart_relation_misleading", 0) or 0) != 341
            or int(bucket_counts.get("uncertainty_score_too_low", -1)) != 0
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("stage10_main_table_unchanged") is not True
            or checks.get("stage18i_supplement_table_unchanged") is not True
            or checks.get("generated_new_extrinsics") is not False
            or checks.get("downstream_rerun") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("new_selector_trained") is not False
            or checks.get("stage23d_entered") is not False
            or checks.get("stage23c2_is_autopsy_not_selector") is not True
        ):
            failures.append("Stage23-C2 held-out no-risk autopsy is not locked to the diagnostic-only boundary")
        for label, path in {
            "Stage23-C2 held-out no-risk autopsy table": STAGE23C2_AUTOPSY,
            "Stage23-C2 beneficial-vs-no-risk contrast table": STAGE23C2_CONTRAST,
            "Stage23-C2 false moat reason table": STAGE23C2_REASONS,
            "Stage23-C2 split score distribution table": STAGE23C2_SPLIT_DISTRIBUTION,
            "Stage23-C2 audit md": STAGE23C2_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage23-C2 held-out no-risk autopsy report is missing")

    if STAGE23C3_REPORT.exists():
        stage23c3_state = json.loads(STAGE23C3_REPORT.read_text(encoding="utf-8"))
        checks = stage23c3_state.get("checks") or {}
        dataset = stage23c3_state.get("dataset") or {}
        primary = stage23c3_state.get("primary_audit") or {}
        baseline_heldout = primary.get("baseline_heldout_top500") or {}
        c3_heldout = primary.get("primary_heldout_top500") or {}
        delta = primary.get("primary_heldout_top500_delta_vs_baseline") or {}
        claim_boundary = stage23c3_state.get("claim_boundary") or {}
        if (
            stage23c3_state.get("ready") is not True
            or stage23c3_state.get("stage") != "stage23c3_split_stable_no_gain_head_diagnostic"
            or stage23c3_state.get("result_level") != "NoGainHeadDiagnosticMixedStillBlocked"
            or int(dataset.get("rank0_rows", 0) or 0) != 68298
            or int(dataset.get("rank0_samples", 0) or 0) != 34149
            or int(baseline_heldout.get("beneficial", 0) or 0) != 77
            or int(baseline_heldout.get("harmful", 0) or 0) != 0
            or int(baseline_heldout.get("no_risk_change", 0) or 0) != 423
            or int(c3_heldout.get("beneficial", 0) or 0) != 80
            or int(c3_heldout.get("harmful", 0) or 0) != 1
            or int(c3_heldout.get("no_risk_change", 0) or 0) != 419
            or int(delta.get("beneficial_delta", 0) or 0) != 3
            or int(delta.get("harmful_delta", 0) or 0) != 1
            or int(delta.get("no_risk_delta", 0) or 0) != -4
            or int(delta.get("clean_prefix_delta", 0) or 0) != 0
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("stage10_main_table_unchanged") is not True
            or checks.get("stage18i_supplement_table_unchanged") is not True
            or checks.get("generated_new_extrinsics") is not False
            or checks.get("downstream_rerun") is not False
            or checks.get("diagnostic_heads_trained") is not True
            or checks.get("new_executable_selector_trained") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("heldout_used_for_training") is not False
            or checks.get("heldout_used_for_threshold_selection") is not False
            or checks.get("stage23d_entered") is not False
            or checks.get("stage23d_ready") is not False
            or checks.get("forbidden_execution_feature_keys") != []
            or claim_boundary.get("stage23c3_is_diagnostic_head_audit") is not True
            or claim_boundary.get("stage23c3_is_not_executable_policy") is not True
            or claim_boundary.get("stage23c3_accept_merged_into_stage10_main_table") is not False
            or claim_boundary.get("stage23d_not_entered") is not True
        ):
            failures.append("Stage23-C3 split-stable no-gain diagnostic is not locked to the mixed/blocked boundary")
        for label, path in {
            "Stage23-C3 no-gain head score table": STAGE23C3_SCORES,
            "Stage23-C3 split-stable arbitration table": STAGE23C3_ARBITRATION,
            "Stage23-C3 clean-prefix audit": STAGE23C3_CLEAN_PREFIX,
            "Stage23-C3 no-risk suppression audit": STAGE23C3_NORISK_SUPPRESSION,
            "Stage23-C3 hard-pair/triplet audit": STAGE23C3_HARD_PAIR_TRIPLET,
            "Stage23-C3 audit md": STAGE23C3_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage23-C3 split-stable no-gain diagnostic report is missing")

    if STAGE22C_REPORT.exists():
        stage22c_state = json.loads(STAGE22C_REPORT.read_text(encoding="utf-8"))
        boundary = stage22c_state.get("execution_boundary") or {}
        metric_audit = stage22c_state.get("metric_audit") or {}
        rank0_oracle = stage22c_state.get("primary_rank0_bank_oracle") or {}
        topm_oracle = stage22c_state.get("primary_topm_bank_oracle") or {}
        i2pnet_oracle = stage22c_state.get("i2pnet_topm_oracle") or {}
        if (
            stage22c_state.get("ready") is not True
            or stage22c_state.get("stage") != "stage22c_i2pnet_topm_label_materialization"
            or stage22c_state.get("smoke_only") is not False
            or int(stage22c_state.get("sample_rows", 0) or 0) != 34149
            or int(stage22c_state.get("topm_manifest_rows", 0) or 0) != 34149
            or int(stage22c_state.get("metric_harm_rows", 0) or 0) != 34149
            or int(stage22c_state.get("topm_effect_label_rows", 0) or 0) != 34149
            or int(stage22c_state.get("i2pnet_topm_label_table_rows", 0) or 0) != 68298
            or int(stage22c_state.get("label_missing_rows_after_stage22c", -1)) != 0
            or metric_audit.get("ready") is not True
            or int(topm_oracle.get("beneficial", 0) or 0) < int(rank0_oracle.get("beneficial", 0) or 0)
            or int(topm_oracle.get("harmful", -1)) != 0
            or int(topm_oracle.get("no_risk_change", -1)) != 0
            or int(i2pnet_oracle.get("harmful", -1)) != 0
            or int(i2pnet_oracle.get("no_risk_change", -1)) != 0
            or boundary.get("labels_used_for_policy_execution") is not False
            or boundary.get("oracle_used_for_policy_execution") is not False
            or boundary.get("policy_changed") is not False
            or boundary.get("threshold_retuned") is not False
            or boundary.get("stage10_main_table_unchanged") is not True
            or boundary.get("generated_new_extrinsics") is not False
            or boundary.get("downstream_used_for_policy_execution") is not False
        ):
            failures.append("Stage22-C top-m label materialization is not locked to the offline-audit boundary")
        for label, path in {
            "Stage22-C top-m manifest": STAGE22C_MANIFEST,
            "Stage22-C top-m metric harm": STAGE22C_METRIC_HARM,
            "Stage22-C metric audit": STAGE22C_METRIC_AUDIT,
            "Stage22-C rank1 effect labels": STAGE22C_RANK1_LABELS,
            "Stage22-C I2PNet top-m labels": STAGE22C_I2PNET_TOPM_LABELS,
            "Stage22-C label availability audit": STAGE22C_LABEL_AUDIT,
            "Stage22-C top-m oracle method table": STAGE22C_METHOD_TABLE,
            "Stage22-C oracle decisions": STAGE22C_ORACLE_DECISIONS,
            "Stage22-C best source/rank oracle": STAGE22C_BEST_SOURCE_RANK,
            "Stage22-C source/rank disagreement": STAGE22C_SOURCE_RANK_DISAGREEMENT,
            "Stage22-C audit md": STAGE22C_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage22-C top-m label materialization report is missing")

    if STAGE23QA_REPORT.exists():
        stage23qa_state = json.loads(STAGE23QA_REPORT.read_text(encoding="utf-8"))
        checks = stage23qa_state.get("checks") or {}
        candidate_summary = stage23qa_state.get("candidate_alignment_summary") or {}
        arbitration_summary = stage23qa_state.get("arbitration_reconstruction_summary") or {}
        label_summary = stage23qa_state.get("label_consistency_summary") or {}
        split_summary = stage23qa_state.get("split_protocol_summary") or {}
        feature_summary = stage23qa_state.get("feature_leakage_summary") or {}
        dtype_summary = stage23qa_state.get("dtype_bool_numeric_summary") or {}
        topk_summary = stage23qa_state.get("topk_reproduction_summary") or {}
        counterpart_summary = stage23qa_state.get("counterpart_relation_summary") or {}
        policy_summary = stage23qa_state.get("policy_evidence_merge_summary") or {}
        if (
            stage23qa_state.get("ready") is not True
            or stage23qa_state.get("stage") != "stage23qa_substrate_integrity_audit"
            or stage23qa_state.get("result_level") != "MinorIssuesProceedWithCaveats"
            or stage23qa_state.get("main_verdict") != "MinorIssuesProceedWithCaveats"
            or int(stage23qa_state.get("blocking_issue_count", -1)) != 0
            or int(stage23qa_state.get("warning_issue_count", -1)) != 3
            or int(candidate_summary.get("stage23b_rows", 0) or 0) != 136596
            or int(candidate_summary.get("rank0_rows", 0) or 0) != 68298
            or int(candidate_summary.get("rank0_samples", 0) or 0) != 34149
            or int(candidate_summary.get("rank0_samples_with_exact_bevcalib_i2pnet_pair", 0) or 0) != 34149
            or int(arbitration_summary.get("stage23c_recomputed_rows", 0) or 0) != 34149
            or int(arbitration_summary.get("stage23c3_recomputed_rows", 0) or 0) != 34149
            or int(label_summary.get("blocking", 1)) != 0
            or int(split_summary.get("blocking", 1)) != 0
            or int(feature_summary.get("blocking", 1)) != 0
            or int(dtype_summary.get("blocking", 1)) != 0
            or int(topk_summary.get("blocking", 1)) != 0
            or int(counterpart_summary.get("blocking", 1)) != 0
            or int(policy_summary.get("blocking", 1)) != 0
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("stage10_main_table_unchanged") is not True
            or checks.get("stage18i_supplement_table_unchanged") is not True
            or checks.get("generated_new_extrinsics") is not False
            or checks.get("downstream_rerun") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("new_model_trained") is not False
            or checks.get("stage23c4_entered") is not False
            or checks.get("stage23d_entered") is not False
            or checks.get("stage23qa_is_substrate_integrity_evidence") is not True
            or checks.get("stage23qa_is_policy_evidence") is not False
            or checks.get("stage23c3_validation_metrics_are_development_diagnostic") is not True
        ):
            failures.append("Stage23-QA substrate integrity audit is not locked to the pre-C4 caveated-pass boundary")
        for label, path in {
            "Stage23-QA candidate alignment audit": STAGE23QA_CANDIDATE_ALIGNMENT,
            "Stage23-QA arbitration reconstruction audit": STAGE23QA_ARBITRATION_RECONSTRUCTION,
            "Stage23-QA label consistency audit": STAGE23QA_LABEL_CONSISTENCY,
            "Stage23-QA split protocol audit": STAGE23QA_SPLIT_PROTOCOL,
            "Stage23-QA feature leakage audit": STAGE23QA_FEATURE_LEAKAGE,
            "Stage23-QA dtype/bool/numeric audit": STAGE23QA_DTYPE_BOOL_NUMERIC,
            "Stage23-QA top-k reproduction audit": STAGE23QA_TOPK_REPRODUCTION,
            "Stage23-QA counterpart relation audit": STAGE23QA_COUNTERPART_RELATION,
            "Stage23-QA policy evidence merge audit": STAGE23QA_POLICY_EVIDENCE_MERGE,
            "Stage23-QA audit md": STAGE23QA_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage23-QA substrate integrity audit report is missing")

    if STAGE23C4_REPORT.exists():
        stage23c4_state = json.loads(STAGE23C4_REPORT.read_text(encoding="utf-8"))
        checks = stage23c4_state.get("checks") or {}
        dataset = stage23c4_state.get("dataset") or {}
        clean_summary = stage23c4_state.get("clean_prefix_upper_bound_summary") or {}
        c3_summary = stage23c4_state.get("c3_delta_summary") or {}
        claim_boundary = stage23c4_state.get("claim_boundary") or {}
        query_counts = dataset.get("query_group_counts") or {}
        if (
            stage23c4_state.get("ready") is not True
            or stage23c4_state.get("stage") != "stage23c4_legal_feature_separability_audit"
            or stage23c4_state.get("result_level") != "MixedNeedEvidenceAndProtocol"
            or stage23c4_state.get("main_verdict") != "MixedNeedEvidenceAndProtocol"
            or stage23c4_state.get("recommended_next_stage")
            != "Stage23-C5 targeted verifier plus Stage24-A targeted evidence enrichment"
            or stage23c4_state.get("qa_caveat_acknowledged") is not True
            or stage23c4_state.get("validation_treated_as_development_diagnostic") is not True
            or stage23c4_state.get("heldout_audit_only") is not True
            or int(dataset.get("rank0_rows", 0) or 0) != 68298
            or int(dataset.get("rank0_samples", 0) or 0) != 34149
            or int(dataset.get("development_rows", 0) or 0) != 54678
            or int(dataset.get("heldout_rows", 0) or 0) != 13620
            or int(query_counts.get("stage23c_heldout_top500_no_risk_false_moat", 0) or 0) != 423
            or int(query_counts.get("stage23c3_heldout_top500_no_risk_false_moat", 0) or 0) != 419
            or int(query_counts.get("stage10_accepted_332_beneficial_anchors", 0) or 0) != 332
            or int(clean_summary.get("best_heldout_clean_prefix", 0) or 0) != 36
            or int(clean_summary.get("best_heldout_top500_contamination", 0) or 0) != 408
            or int(c3_summary.get("stage23c_heldout_top500_no_risk", 0) or 0) != 423
            or int(c3_summary.get("stage23c3_heldout_top500_no_risk", 0) or 0) != 419
            or int(c3_summary.get("false_moat_suppressed", 0) or 0) != 32
            or int(c3_summary.get("false_moat_remained", 0) or 0) != 391
            or int(c3_summary.get("harmful_introduced_count", 0) or 0) != 1
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("stage10_main_table_unchanged") is not True
            or checks.get("stage18i_supplement_table_unchanged") is not True
            or checks.get("generated_new_extrinsics") is not False
            or checks.get("downstream_rerun") is not False
            or checks.get("new_executable_selector_trained") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("validation_used_as_development_diagnostic") is not True
            or checks.get("validation_used_as_pure_validation") is not False
            or checks.get("heldout_used_for_training") is not False
            or checks.get("heldout_used_for_threshold_selection") is not False
            or checks.get("stage23d_entered") is not False
            or checks.get("stage23d_ready") is not False
            or checks.get("stage23c4_is_representation_bottleneck_audit") is not True
            or checks.get("stage23c4_is_policy_evidence") is not False
            or checks.get("forbidden_execution_feature_keys") != []
            or claim_boundary.get("stage23c4_is_diagnostic_separability_audit") is not True
            or claim_boundary.get("stage23c4_is_not_executable_policy") is not True
            or claim_boundary.get("stage23c4_accept_merged_into_stage10_main_table") is not False
            or claim_boundary.get("stage23d_not_entered") is not True
            or claim_boundary.get("heldout_is_audit_only") is not True
            or claim_boundary.get("validation_metrics_are_development_diagnostic") is not True
        ):
            failures.append("Stage23-C4 representation bottleneck audit is not locked to the mixed diagnostic boundary")
        for label, path in {
            "Stage23-C4 feature-space neighbor audit": STAGE23C4_NEIGHBOR_AUDIT,
            "Stage23-C4 feature-family separability": STAGE23C4_SEPARABILITY,
            "Stage23-C4 C3 delta autopsy": STAGE23C4_C3_DELTA,
            "Stage23-C4 Stage10 anchor vs false moat": STAGE23C4_ANCHOR_FALSE_MOAT,
            "Stage23-C4 clean-prefix upper-bound": STAGE23C4_CLEAN_PREFIX_UPPER_BOUND,
            "Stage23-C4 audit md": STAGE23C4_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage23-C4 representation bottleneck audit report is missing")

    if STAGE23L_REPORT.exists():
        stage23l_state = json.loads(STAGE23L_REPORT.read_text(encoding="utf-8"))
        checks = stage23l_state.get("checks") or {}
        c_re = stage23l_state.get("stage23c_reinterpretation") or {}
        c3_re = stage23l_state.get("stage23c3_reinterpretation") or {}
        semantics = stage23l_state.get("norisk_semantics_summary") or {}
        if (
            stage23l_state.get("ready") is not True
            or stage23l_state.get("stage") != "stage23l_label_objective_sensitivity"
            or stage23l_state.get("result_level") != "ObjectiveMismatchLikely"
            or stage23l_state.get("main_verdict") != "ObjectiveMismatchLikely"
            or int(c_re.get("beneficial", 0) or 0) != 77
            or int(c_re.get("harmful", -1) or 0) != 0
            or int(c_re.get("no_risk_change", 0) or 0) != 423
            or c_re.get("safe_clean") is not True
            or int(c_re.get("safe_rows", 0) or 0) != 500
            or float(c_re.get("benefit_rate", 0) or 0) != 0.154
            or int(c_re.get("safe_nondegrading_prefix_length", 0) or 0) != 603
            or int(c_re.get("first_harmful_rank", 0) or 0) != 604
            or int(c3_re.get("beneficial", 0) or 0) != 80
            or int(c3_re.get("harmful", 0) or 0) != 1
            or int(c3_re.get("no_risk_change", 0) or 0) != 419
            or c3_re.get("safe_clean") is not False
            or int(c3_re.get("safe_nondegrading_prefix_length", 0) or 0) != 441
            or int(c3_re.get("first_harmful_rank", 0) or 0) != 442
            or semantics.get("stage18h_no_risk_actions") != ["indifferent"]
            or float(semantics.get("stage18h_no_risk_max_abs_delta_h", -1)) != 0.0
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("stage10_main_table_unchanged") is not True
            or checks.get("stage18i_supplement_table_unchanged") is not True
            or checks.get("generated_new_extrinsics") is not False
            or checks.get("downstream_rerun") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("objective_changed_for_existing_results") is not False
            or checks.get("stage23l_is_objective_sensitivity_audit") is not True
            or checks.get("stage23l_is_policy_evidence") is not False
            or checks.get("stage23d_entered") is not False
            or checks.get("norisk_semantics_checks_passed") is not True
        ):
            failures.append("Stage23-L label objective sensitivity audit is not locked to the objective-mismatch boundary")
        for label, path in {
            "Stage23-L method table": STAGE23L_METHOD_TABLE,
            "Stage23-L top-k objective sensitivity": STAGE23L_TOPK_SENSITIVITY,
            "Stage23-L safe-vs-beneficial prefix audit": STAGE23L_PREFIX_AUDIT,
            "Stage23-L no-risk semantics audit": STAGE23L_NORISK_SEMANTICS,
            "Stage23-L audit md": STAGE23L_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage23-L label objective sensitivity report is missing")

    if STAGE24_0_REPORT.exists():
        stage24_0_state = json.loads(STAGE24_0_REPORT.read_text(encoding="utf-8"))
        checks = stage24_0_state.get("checks") or {}
        candidate_summary = stage24_0_state.get("candidate_alignment_summary") or {}
        label_summary = stage24_0_state.get("label_source_summary") or {}
        leakage_summary = stage24_0_state.get("execution_feature_leakage_summary") or {}
        split_summary = stage24_0_state.get("split_integrity_summary") or {}
        critical_summary = stage24_0_state.get("critical_number_reproduction_summary") or {}
        remote_summary = stage24_0_state.get("remote_sync_summary") or {}
        stage22c_oracle = critical_summary.get("stage22c_topm_oracle") or {}
        stage23c_heldout = critical_summary.get("stage23c_heldout_top500") or {}
        stage23c3_heldout = critical_summary.get("stage23c3_heldout_top500") or {}
        stage23c4_clean = critical_summary.get("stage23c4_clean_prefix") or {}
        if (
            stage24_0_state.get("ready") is not True
            or stage24_0_state.get("stage") != "stage24_0_workspace_substrate_review"
            or stage24_0_state.get("result_level") != "SubstrateReadyForStage24A"
            or stage24_0_state.get("main_verdict") != "SubstrateReadyForStage24A"
            or stage24_0_state.get("recommended_next_stage") != "Stage24-A observability gap audit"
            or int(stage24_0_state.get("blocking_issue_count", -1)) != 0
            or int(candidate_summary.get("stage23b_rows", 0) or 0) != 136596
            or int(candidate_summary.get("stage23b_samples", 0) or 0) != 34149
            or int(candidate_summary.get("stage22c_i2pnet_topm_label_rows", 0) or 0) != 68298
            or int(label_summary.get("final_label_rows", 0) or 0) != 136596
            or int(label_summary.get("final_label_missing", -1)) != 0
            or int(leakage_summary.get("blocking_leakage_count", -1)) != 0
            or int(split_summary.get("sample_token_split_overlap", -1)) != 0
            or int(split_summary.get("candidate_id_split_overlap", -1)) != 0
            or int(split_summary.get("scene_name_split_overlap", -1)) != 0
            or int(split_summary.get("effective_split_unfilled_rows", -1)) != 0
            or int(stage22c_oracle.get("beneficial", 0) or 0) != 6280
            or int(stage22c_oracle.get("harmful", -1)) != 0
            or int(stage22c_oracle.get("no_risk_change", -1)) != 0
            or int(stage23c_heldout.get("beneficial", 0) or 0) != 77
            or int(stage23c_heldout.get("harmful", -1)) != 0
            or int(stage23c_heldout.get("no_risk_change", 0) or 0) != 423
            or int(stage23c3_heldout.get("beneficial", 0) or 0) != 80
            or int(stage23c3_heldout.get("harmful", 0) or 0) != 1
            or int(stage23c3_heldout.get("no_risk_change", 0) or 0) != 419
            or int(stage23c4_clean.get("best_heldout_clean_prefix", 0) or 0) != 36
            or int(stage23c4_clean.get("best_heldout_top500_contamination", 0) or 0) != 408
            or int(remote_summary.get("blocking_remote_sync_gaps", -1)) != 0
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("new_model_trained") is not False
            or checks.get("ruda_training_started") is not False
            or checks.get("stage24a_entered") is not False
            or checks.get("stage24_0_is_substrate_gate") is not True
            or checks.get("stage24_0_is_policy_evidence") is not False
            or checks.get("stage23d_entered") is not False
            or int(checks.get("final_label_missing", -1)) != 0
            or int(checks.get("split_overlap", -1)) != 0
            or int(checks.get("execution_feature_leakage", -1)) != 0
            or int(checks.get("remote_sync_gaps", -1)) != 0
        ):
            failures.append("Stage24-0 workspace substrate review is not locked to the ready-before-Stage24A boundary")
        for label, path in {
            "Stage24-0 candidate alignment audit": STAGE24_0_CANDIDATE_ALIGNMENT,
            "Stage24-0 label source audit": STAGE24_0_LABEL_SOURCE,
            "Stage24-0 execution feature leakage audit": STAGE24_0_FEATURE_LEAKAGE,
            "Stage24-0 split integrity audit": STAGE24_0_SPLIT_INTEGRITY,
            "Stage24-0 remote sync gap audit": STAGE24_0_REMOTE_SYNC,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage24-0 workspace substrate review report is missing")

    if STAGE24A_REPORT.exists():
        stage24a_state = json.loads(STAGE24A_REPORT.read_text(encoding="utf-8"))
        checks = stage24a_state.get("checks") or {}
        dataset = stage24a_state.get("dataset_summary") or {}
        gap = stage24a_state.get("observability_gap") or {}
        critical = stage24a_state.get("critical_number_reproduction_summary") or {}
        stage22c_oracle = critical.get("stage22c_topm_oracle") or {}
        stage23c_full = critical.get("stage23c_full_top500") or {}
        stage23c_heldout = critical.get("stage23c_heldout_top500") or {}
        stage23c3_heldout = critical.get("stage23c3_heldout_top500") or {}
        stage23c4_clean = critical.get("stage23c4_clean_prefix") or {}
        stage23l_c = critical.get("stage23l_stage23c_reinterpretation") or {}
        forbidden_keys = checks.get("forbidden_execution_feature_keys") or []
        if (
            stage24a_state.get("ready") is not True
            or stage24a_state.get("stage") != "stage24a_observability_gap_audit"
            or stage24a_state.get("result_level") != "ObservabilityGapConfirmedProceedStage24B"
            or stage24a_state.get("main_verdict") != "ObservabilityGapConfirmedProceedStage24B"
            or stage24a_state.get("recommended_next_stage") != "Stage24-B targeted utility evidence"
            or int(dataset.get("candidate_bank_rows", 0) or 0) != 136596
            or int(dataset.get("candidate_bank_samples", 0) or 0) != 34149
            or int(dataset.get("rank0_rows", 0) or 0) != 68298
            or int(dataset.get("rank1_topm_rows", 0) or 0) != 68298
            or int(dataset.get("final_label_missing", -1)) != 0
            or int(critical.get("passed", 0) or 0) != 8
            or int(critical.get("failed", -1)) != 0
            or int(stage22c_oracle.get("beneficial", 0) or 0) != 6280
            or int(stage22c_oracle.get("harmful", -1)) != 0
            or int(stage22c_oracle.get("no_risk_change", -1)) != 0
            or int(stage23c_full.get("beneficial", 0) or 0) != 500
            or int(stage23c_full.get("harmful", -1)) != 0
            or int(stage23c_full.get("no_risk_change", -1)) != 0
            or int(stage23c_heldout.get("beneficial", 0) or 0) != 77
            or int(stage23c_heldout.get("harmful", -1)) != 0
            or int(stage23c_heldout.get("no_risk_change", 0) or 0) != 423
            or int(stage23c3_heldout.get("beneficial", 0) or 0) != 80
            or int(stage23c3_heldout.get("harmful", 0) or 0) != 1
            or int(stage23c3_heldout.get("no_risk_change", 0) or 0) != 419
            or int(stage23c4_clean.get("best_heldout_clean_prefix", 0) or 0) != 36
            or int(stage23l_c.get("safe_nondegrading_prefix_length", 0) or 0) != 603
            or int(stage23l_c.get("first_harmful_rank", 0) or 0) != 604
            or float(gap.get("harmful_vs_safe_heldout_auc", 0.0) or 0.0) < 0.98
            or float(gap.get("beneficial_vs_no_risk_heldout_auc", 1.0) or 1.0) > 0.70
            or float(gap.get("heldout_auc_gap_harmful_minus_utility", 0.0) or 0.0) < 0.29
            or float(gap.get("heldout_ap_gap_harmful_minus_utility", 0.0) or 0.0) < 0.77
            or int(gap.get("heldout_safe_prefix_from_t1", 0) or 0) != 7583
            or int(gap.get("heldout_beneficial_prefix_from_t2", -1)) != 0
            or int(gap.get("stage23c_heldout_false_moat_no_risk", 0) or 0) != 423
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("new_model_trained_for_policy") is not False
            or checks.get("ruda_training_started") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("heldout_used_for_training") is not False
            or checks.get("heldout_used_for_threshold_selection") is not False
            or checks.get("diagnostic_probe_trained") is not True
            or checks.get("stage24a_is_observability_gap_audit") is not True
            or checks.get("stage24a_is_policy_evidence") is not False
            or checks.get("critical_reproduction_failed") is not False
            or bool(forbidden_keys)
        ):
            failures.append("Stage24-A observability gap audit is not locked to the diagnostic risk-utility gap boundary")
        for label, path in {
            "Stage24-A pairwise separability table": STAGE24A_PAIRWISE,
            "Stage24-A top-k objective gap": STAGE24A_TOPK,
            "Stage24-A clean prefix table": STAGE24A_CLEAN_PREFIX,
            "Stage24-A split gap table": STAGE24A_SPLIT_GAP,
            "Stage24-A source-rank observability": STAGE24A_SOURCE_RANK,
            "Stage24-A false moat reproduction": STAGE24A_FALSE_MOAT,
            "Stage24-A hard-boundary pair audit": STAGE24A_HARD_BOUNDARY,
            "Stage24-A audit md": STAGE24A_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage24-A observability gap report is missing")

    if STAGE24B_REPORT.exists():
        stage24b_state = json.loads(STAGE24B_REPORT.read_text(encoding="utf-8"))
        checks = stage24b_state.get("checks") or {}
        dataset = stage24b_state.get("dataset_summary") or {}
        diagnostic = stage24b_state.get("stage24b_diagnostic_summary") or {}
        pass_criteria = stage24b_state.get("pass_criteria") or {}
        top500 = diagnostic.get("heldout_rank0_top500_counts") or {}
        forbidden_keys = checks.get("forbidden_execution_feature_keys") or []
        if (
            stage24b_state.get("ready") is not True
            or stage24b_state.get("stage") != "stage24b_targeted_utility_evidence_audit"
            or stage24b_state.get("result_level") != "TargetedUtilityEvidenceMixedStillBlocked"
            or stage24b_state.get("main_verdict") != "TargetedUtilityEvidenceMixedStillBlocked"
            or stage24b_state.get("recommended_next_stage") != "redesign utility realization evidence before RUDA training"
            or int(dataset.get("candidate_bank_rows", 0) or 0) != 136596
            or int(dataset.get("candidate_bank_samples", 0) or 0) != 34149
            or int(dataset.get("rank0_rows", 0) or 0) != 68298
            or int(dataset.get("rank1_topm_rows", 0) or 0) != 68298
            or int(dataset.get("final_label_missing", -1)) != 0
            or round(float(diagnostic.get("stage24a_beneficial_vs_no_risk_heldout_auc", 0.0) or 0.0), 4) != 0.6861
            or round(float(diagnostic.get("stage24a_beneficial_vs_no_risk_heldout_ap", 0.0) or 0.0), 4) != 0.1457
            or round(float(diagnostic.get("stage24b_beneficial_vs_no_risk_heldout_auc", 0.0) or 0.0), 4) != 0.6882
            or round(float(diagnostic.get("stage24b_beneficial_vs_no_risk_heldout_ap", 0.0) or 0.0), 4) != 0.1496
            or int(diagnostic.get("heldout_all_beneficial_clean_prefix", -1)) != 0
            or int(diagnostic.get("heldout_rank0_beneficial_clean_prefix", -1)) != 0
            or int(top500.get("beneficial", 0) or 0) != 85
            or int(top500.get("harmful", -1)) != 10
            or int(top500.get("no_risk_change", 0) or 0) != 405
            or int(diagnostic.get("stage23c2_false_moat_total", 0) or 0) != 423
            or int(diagnostic.get("stage23c2_false_moat_remaining_in_stage24b_rank0_top500", -1)) != 113
            or int(diagnostic.get("stage23c2_false_moat_suppressed_from_stage24b_rank0_top500", 0) or 0) != 310
            or float(diagnostic.get("stage23c2_false_moat_suppression_rate", 0.0) or 0.0) < 0.73
            or pass_criteria.get("heldout_auc_above_stage24a") is not True
            or pass_criteria.get("heldout_ap_above_stage24a") is not True
            or pass_criteria.get("stage23c2_false_moat_suppression_at_least_50pct") is not True
            or pass_criteria.get("beneficial_clean_prefix_at_least_200") is not False
            or pass_criteria.get("no_harmful_in_heldout_rank0_top500") is not False
            or pass_criteria.get("prewriteback_legality_audit_passed") is not True
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("new_model_trained_for_policy") is not False
            or checks.get("ruda_training_started") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("heldout_used_for_training") is not False
            or checks.get("heldout_used_for_threshold_selection") is not False
            or checks.get("stage24b_is_targeted_utility_evidence_audit") is not True
            or checks.get("stage24b_is_policy_evidence") is not False
            or bool(forbidden_keys)
        ):
            failures.append("Stage24-B targeted utility evidence audit is not locked to the mixed blocked boundary")
        for label, path in {
            "Stage24-B support realization delta": STAGE24B_SUPPORT_DELTA,
            "Stage24-B noop proxy audit": STAGE24B_NOOP_PROXY,
            "Stage24-B temporal utility persistence": STAGE24B_TEMPORAL,
            "Stage24-B multicamera causal agreement": STAGE24B_MULTICAMERA,
            "Stage24-B risk-utility spatial coupling": STAGE24B_SPATIAL,
            "Stage24-B source-rank contrast": STAGE24B_SOURCE_RANK,
            "Stage24-B false moat suppression": STAGE24B_FALSE_MOAT,
            "Stage24-B audit md": STAGE24B_AUDIT_MD,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage24-B targeted utility evidence report is missing")

    if STAGE24B2_GO_NOGO.exists():
        stage24b2_state = json.loads(STAGE24B2_GO_NOGO.read_text(encoding="utf-8"))
        checks = stage24b2_state.get("checks") or {}
        dataset = stage24b2_state.get("dataset_summary") or {}
        dense_summary = dataset.get("dense_summary") or {}
        counterfactual = dataset.get("counterfactual_support_delta") or {}
        temporal = dataset.get("temporal_neighbor_persistence") or {}
        source_rank = stage24b2_state.get("source_rank_contrast_repair") or {}
        diagnostic = stage24b2_state.get("stage24b2_diagnostic_summary") or {}
        pass_criteria = stage24b2_state.get("pass_criteria") or {}
        top500 = diagnostic.get("safety_filtered_heldout_rank0_top500_counts") or {}
        if (
            stage24b2_state.get("ready") is not True
            or stage24b2_state.get("stage") != "stage24b2_utility_realization_redesign_audit"
            or stage24b2_state.get("result_level") != "UtilityRealizationRedesignNoGoRUDABlocked"
            or stage24b2_state.get("go_nogo") != "NO_GO_RUDA"
            or int(dataset.get("candidate_bank_rows", 0) or 0) != 136596
            or int(dataset.get("candidate_bank_samples", 0) or 0) != 34149
            or int(dense_summary.get("dense_rows", 0) or 0) != 97280
            or int(counterfactual.get("dense_summary_available_rows", 0) or 0) != 97280
            or int(counterfactual.get("aggregate_proxy_rows", 0) or 0) != 39316
            or int(temporal.get("rows_with_neighbor", 0) or 0) != 136596
            or int(source_rank.get("row_count", 0) or 0) != 34149
            or source_rank.get("empty_artifact_detected") is not False
            or source_rank.get("b2_legal_contrast_uses_oracle_source_rank") is not False
            or round(float(diagnostic.get("stage24b2_beneficial_vs_no_risk_heldout_auc", 0.0) or 0.0), 4) != 0.7157
            or round(float(diagnostic.get("stage24b2_beneficial_vs_no_risk_heldout_ap", 0.0) or 0.0), 4) != 0.1674
            or round(float(diagnostic.get("stage24b2_harmful_vs_safe_heldout_auc", 0.0) or 0.0), 4) != 0.9808
            or int(top500.get("beneficial", 0) or 0) != 105
            or int(top500.get("harmful", -1)) != 0
            or int(top500.get("no_risk_change", 0) or 0) != 395
            or round(float(diagnostic.get("safety_filtered_heldout_rank0_top500_benefit_rate", 0.0) or 0.0), 3) != 0.210
            or int(diagnostic.get("safety_filtered_heldout_rank0_clean_prefix", -1)) != 0
            or int(diagnostic.get("stage23c2_false_moat_remaining_top500", -1)) != 72
            or pass_criteria.get("source_rank_contrast_file_nonempty") is not True
            or pass_criteria.get("source_rank_contrast_row_count_audited") is not True
            or pass_criteria.get("heldout_harmful_vs_safe_auc_at_least_0_95") is not True
            or pass_criteria.get("safety_filtered_heldout_rank0_top500_harmful_zero") is not True
            or pass_criteria.get("beneficial_vs_no_risk_heldout_auc_at_least_0_70") is not True
            or pass_criteria.get("beneficial_vs_no_risk_heldout_auc_at_least_0_75") is not False
            or pass_criteria.get("benefit_rate_at_least_2x_stage23c") is not False
            or pass_criteria.get("clean_prefix_exceeds_stage23c4_36") is not False
            or checks.get("policy_changed") is not False
            or checks.get("threshold_retuned") is not False
            or checks.get("threshold_selected_for_policy") is not False
            or checks.get("new_accepts") != 0
            or checks.get("new_model_trained_for_policy") is not False
            or checks.get("ruda_training_started") is not False
            or checks.get("labels_used_for_policy_execution") is not False
            or checks.get("heldout_used_for_training") is not False
            or checks.get("heldout_used_for_threshold_selection") is not False
            or checks.get("stage24b2_is_policy_evidence") is not False
        ):
            failures.append("Stage24-B2 utility realization audit is not locked to the No-go RUDA boundary")
        for label, path in {
            "Stage24-B2 source-rank repair report": STAGE24B2_SOURCE_RANK_REPAIR,
            "Stage24-B2 counterfactual support delta": STAGE24B2_COUNTERFACTUAL_SUPPORT,
            "Stage24-B2 temporal neighbor persistence": STAGE24B2_TEMPORAL_NEIGHBOR,
            "Stage24-B2 noop mimic density audit": STAGE24B2_NOOP_MIMIC,
            "Stage24-B2 safety-filtered utility top-k": STAGE24B2_SAFETY_FILTERED_TOPK,
            "Stage24-B2 Go/No-go report": STAGE24B2_GO_NOGO,
        }.items():
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{label} is missing or empty")
    else:
        failures.append("Stage24-B2 utility realization Go/No-go report is missing")

    failures, historical_invalidated_failures = partition_legacy_failures(
        failures,
        invalidation_active=bool(incident_state["recognized"]),
    )
    result = {
        "schema_version": "calibguard.workspace_consistency.leakage_repair.v2",
        "ready": not failures,
        "checked_files": [rel(path) for path in REFERENCE_FILES if path.exists()],
        "script_reference_count": len(script_refs),
        "output_json_reference_count": len(output_refs),
        "hygiene_audit": rel(HYGIENE_OUTPUT) if HYGIENE_OUTPUT.exists() else None,
        "visualization_integrity_audit": rel(VISUALIZATION_AUDIT_OUTPUT) if VISUALIZATION_AUDIT_OUTPUT.exists() else None,
        "stage0_2_freeze_audit": rel(STAGE0_2_FREEZE_OUTPUT) if STAGE0_2_FREEZE_OUTPUT.exists() else None,
        "stage3_freeze_audit": rel(STAGE3_FREEZE_OUTPUT) if STAGE3_FREEZE_OUTPUT.exists() else None,
        "stage4_freeze_audit": rel(STAGE4_FREEZE_OUTPUT) if STAGE4_FREEZE_OUTPUT.exists() else None,
        "stage5_freeze_audit": rel(STAGE5_FREEZE_OUTPUT) if STAGE5_FREEZE_OUTPUT.exists() else None,
        "stage6_boundary_audit": rel(STAGE6_BOUNDARY_OUTPUT) if STAGE6_BOUNDARY_OUTPUT.exists() else None,
        "stage0_7_cleanliness_audit": rel(STAGE0_7_CLEANLINESS_OUTPUT) if STAGE0_7_CLEANLINESS_OUTPUT.exists() else None,
        "stage7_semantic_regions_audit": rel(STAGE7_SEMANTIC_REGIONS_OUTPUT) if STAGE7_SEMANTIC_REGIONS_OUTPUT.exists() else None,
        "stage8_temporal_window_audit": rel(STAGE8_TEMPORAL_WINDOW_OUTPUT) if STAGE8_TEMPORAL_WINDOW_OUTPUT.exists() else None,
        "stage8_cleanliness_audit": rel(STAGE8_CLEANLINESS_OUTPUT) if STAGE8_CLEANLINESS_OUTPUT.exists() else None,
        "stage9_positive_interface_freeze_audit": rel(STAGE9_INTERFACE_FREEZE_OUTPUT) if STAGE9_INTERFACE_FREEZE_OUTPUT.exists() else None,
        "stage9_longer_window_temporal_accumulation_audit": rel(STAGE9_LONGER_WINDOW_OUTPUT) if STAGE9_LONGER_WINDOW_OUTPUT.exists() else None,
        "stage9_rwise_evidence_alignment_audit": rel(STAGE9_RWISE_ALIGNMENT_OUTPUT) if STAGE9_RWISE_ALIGNMENT_OUTPUT.exists() else None,
        "stage9_v3_geometric_feasibility_audit": rel(STAGE9_V3_GEOMETRIC_FEASIBILITY_OUTPUT) if STAGE9_V3_GEOMETRIC_FEASIBILITY_OUTPUT.exists() else None,
        "stage9_v3_raw_geometric_evidence": rel(STAGE9_V3_RAW_GEOMETRIC_EVIDENCE) if STAGE9_V3_RAW_GEOMETRIC_EVIDENCE.exists() else None,
        "stage9_v3_raw_geometric_report": rel(STAGE9_V3_RAW_GEOMETRIC_REPORT) if STAGE9_V3_RAW_GEOMETRIC_REPORT.exists() else None,
        "stage9_v3_raw_geometric_audit": rel(STAGE9_V3_RAW_GEOMETRIC_AUDIT) if STAGE9_V3_RAW_GEOMETRIC_AUDIT.exists() else None,
        "stage9_v3_raw_positive_cluster_inspection": rel(STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION) if STAGE9_V3_RAW_POSITIVE_CLUSTER_INSPECTION.exists() else None,
        "stage9_v4_3d_occupancy_evidence": rel(STAGE9_V4_3D_OCCUPANCY_EVIDENCE) if STAGE9_V4_3D_OCCUPANCY_EVIDENCE.exists() else None,
        "stage9_v4_3d_occupancy_report": rel(STAGE9_V4_3D_OCCUPANCY_REPORT) if STAGE9_V4_3D_OCCUPANCY_REPORT.exists() else None,
        "stage9_v4_3d_occupancy_audit": rel(STAGE9_V4_3D_OCCUPANCY_AUDIT) if STAGE9_V4_3D_OCCUPANCY_AUDIT.exists() else None,
        "stage9_v4_3d_positive_cluster_inspection": rel(STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION) if STAGE9_V4_3D_POSITIVE_CLUSTER_INSPECTION.exists() else None,
        "stage9_v5_full_sensor_feature_cache": rel(STAGE9_V5_FULL_SENSOR_FEATURE_CACHE) if STAGE9_V5_FULL_SENSOR_FEATURE_CACHE.exists() else None,
        "stage9_v5_full_sensor_report": rel(STAGE9_V5_FULL_SENSOR_REPORT) if STAGE9_V5_FULL_SENSOR_REPORT.exists() else None,
        "stage9_v5_full_sensor_audit": rel(STAGE9_V5_FULL_SENSOR_AUDIT) if STAGE9_V5_FULL_SENSOR_AUDIT.exists() else None,
        "stage9_v5_full_sensor_positive_cluster_inspection": rel(STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION) if STAGE9_V5_FULL_SENSOR_POSITIVE_CLUSTER_INSPECTION.exists() else None,
        "stage9_v5_full_sensor_harmful_leakage_inspection": rel(STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION) if STAGE9_V5_FULL_SENSOR_HARMFUL_LEAKAGE_INSPECTION.exists() else None,
        "stage9_v5_1_local_alignment_feature_cache": rel(STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE) if STAGE9_V5_1_LOCAL_ALIGNMENT_FEATURE_CACHE.exists() else None,
        "stage9_v5_1_local_alignment_report": rel(STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT) if STAGE9_V5_1_LOCAL_ALIGNMENT_REPORT.exists() else None,
        "stage9_v5_1_local_alignment_audit": rel(STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT) if STAGE9_V5_1_LOCAL_ALIGNMENT_AUDIT.exists() else None,
        "stage9_v5_2_dense_correspondence_feature_cache": rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE) if STAGE9_V5_2_DENSE_CORRESPONDENCE_FEATURE_CACHE.exists() else None,
        "stage9_v5_2_dense_correspondence_report": rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT) if STAGE9_V5_2_DENSE_CORRESPONDENCE_REPORT.exists() else None,
        "stage9_v5_2_dense_correspondence_audit": rel(STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT) if STAGE9_V5_2_DENSE_CORRESPONDENCE_AUDIT.exists() else None,
        "stage9_v5_2_harmful_leakage_replay": rel(STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY) if STAGE9_V5_2_HARMFUL_LEAKAGE_REPLAY.exists() else None,
        "stage9_v5_2_safe_dense_gate_audit": rel(STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT) if STAGE9_V5_2_SAFE_DENSE_GATE_AUDIT.exists() else None,
        "stage9_v5_2_dense_compression_loss_inspection": rel(STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION) if STAGE9_V5_2_DENSE_COMPRESSION_LOSS_INSPECTION.exists() else None,
        "stage9_v5_3_dense_token_set_dataset": rel(STAGE9_V5_3_DENSE_TOKEN_SET_DATASET) if STAGE9_V5_3_DENSE_TOKEN_SET_DATASET.exists() else None,
        "stage9_v5_3_dense_token_set_report": rel(STAGE9_V5_3_DENSE_TOKEN_SET_REPORT) if STAGE9_V5_3_DENSE_TOKEN_SET_REPORT.exists() else None,
        "stage9_v5_3_topk_risk_veto_audit": rel(STAGE9_V5_3_TOPK_RISK_VETO_AUDIT) if STAGE9_V5_3_TOPK_RISK_VETO_AUDIT.exists() else None,
        "stage9_v5_3_positive_cluster_audit": rel(STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT) if STAGE9_V5_3_POSITIVE_CLUSTER_AUDIT.exists() else None,
        "stage9_v5_3_failure_modes_inspection": rel(STAGE9_V5_3_FAILURE_MODES_INSPECTION) if STAGE9_V5_3_FAILURE_MODES_INSPECTION.exists() else None,
        "stage9_v5_4_safe_positive_audit": rel(STAGE9_V5_4_SAFE_POSITIVE_AUDIT) if STAGE9_V5_4_SAFE_POSITIVE_AUDIT.exists() else None,
        "stage9_v5_4_rwise_alignment_inspection": rel(STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION) if STAGE9_V5_4_RWISE_ALIGNMENT_INSPECTION.exists() else None,
        "stage9_v5_4_veto_preserving_audit": rel(STAGE9_V5_4_VETO_PRESERVING_AUDIT) if STAGE9_V5_4_VETO_PRESERVING_AUDIT.exists() else None,
        "stage9_v5_5_beneficial_visibility_attribution": rel(STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION) if STAGE9_V5_5_BENEFICIAL_VISIBILITY_ATTRIBUTION.exists() else None,
        "stage9_v5_5_front_vs_bev_visibility_gap": rel(STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP) if STAGE9_V5_5_FRONT_VS_BEV_VISIBILITY_GAP.exists() else None,
        "stage9_v5_5_multicam_visibility_probe": rel(STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE) if STAGE9_V5_5_MULTICAM_VISIBILITY_PROBE.exists() else None,
        "stage9_v6_multicam_semantic_cache_report": rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT) if STAGE9_V6_MULTICAM_SEMANTIC_CACHE_REPORT.exists() else None,
        "stage9_v6_multicam_semantic_cache_quality": rel(STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY) if STAGE9_V6_MULTICAM_SEMANTIC_CACHE_QUALITY.exists() else None,
        "stage9_v6_visibility_guided_dense_probe": rel(STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT) if STAGE9_V6_VISIBILITY_GUIDED_DENSE_PROBE_AUDIT.exists() else None,
        "stage9_v6_multicam_gate_contamination": rel(STAGE9_V6_CONTAMINATION_INSPECTION) if STAGE9_V6_CONTAMINATION_INSPECTION.exists() else None,
        "stage9_v6_camera_agreement_density": rel(STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT) if STAGE9_V6_CAMERA_AGREEMENT_DENSITY_AUDIT.exists() else None,
        "stage9_v6_camerawise_risk_veto": rel(STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT) if STAGE9_V6_CAMERAWISE_RISK_VETO_AUDIT.exists() else None,
        "stage9_v6_1_veto_preserving_multicam_gate": rel(STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT) if STAGE9_V6_1_VETO_PRESERVING_MULTICAM_GATE_REPORT.exists() else None,
        "stage9_v6_1_plus_cvpr_robustness": rel(STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT) if STAGE9_V6_1_PLUS_CVPR_ROBUSTNESS_REPORT.exists() else None,
        "stage10_small_scope_v6_decision_table": rel(STAGE10_SMALL_SCOPE_DECISION_TABLE) if STAGE10_SMALL_SCOPE_DECISION_TABLE.exists() else None,
        "stage10_small_scope_v6_decision_audit": rel(STAGE10_SMALL_SCOPE_DECISION_AUDIT) if STAGE10_SMALL_SCOPE_DECISION_AUDIT.exists() else None,
        "stage10_small_scope_v6_threshold_retention_audit": rel(STAGE10_SMALL_SCOPE_THRESHOLD_RETENTION_AUDIT) if STAGE10_SMALL_SCOPE_THRESHOLD_RETENTION_AUDIT.exists() else None,
        "stage10_small_scope_v6_failure_boundary_audit": rel(STAGE10_SMALL_SCOPE_FAILURE_BOUNDARY_AUDIT) if STAGE10_SMALL_SCOPE_FAILURE_BOUNDARY_AUDIT.exists() else None,
        "stage10_small_scope_v6_report": rel(STAGE10_SMALL_SCOPE_REPORT) if STAGE10_SMALL_SCOPE_REPORT.exists() else None,
        "stage10_small_scope_accept_bucket_profile": rel(STAGE10_SMALL_SCOPE_ACCEPT_PROFILE) if STAGE10_SMALL_SCOPE_ACCEPT_PROFILE.exists() else None,
        "stage10_small_scope_defer_bucket_decomposition": rel(STAGE10_SMALL_SCOPE_DEFER_DECOMPOSITION) if STAGE10_SMALL_SCOPE_DEFER_DECOMPOSITION.exists() else None,
        "stage10_small_scope_reject_diagnostic_autopsy": rel(STAGE10_SMALL_SCOPE_REJECT_AUTOPSY) if STAGE10_SMALL_SCOPE_REJECT_AUTOPSY.exists() else None,
        "stage10_small_scope_threshold_retention_detail": rel(STAGE10_SMALL_SCOPE_THRESHOLD_DETAIL) if STAGE10_SMALL_SCOPE_THRESHOLD_DETAIL.exists() else None,
        "stage10_small_scope_rwise_norisk_interpretation": rel(STAGE10_SMALL_SCOPE_RWISE_NORISK) if STAGE10_SMALL_SCOPE_RWISE_NORISK.exists() else None,
        "stage10_small_scope_summary_table": rel(STAGE10_SMALL_SCOPE_SUMMARY_TABLE) if STAGE10_SMALL_SCOPE_SUMMARY_TABLE.exists() else None,
        "stage10_small_scope_v6_prototype_analysis_report": rel(STAGE10_SMALL_SCOPE_ANALYSIS_REPORT) if STAGE10_SMALL_SCOPE_ANALYSIS_REPORT.exists() else None,
        "stage10_1_multicam_semantic_cache_rows": rel(STAGE10_1_MULTICAM_SEMANTIC_CACHE_ROWS) if STAGE10_1_MULTICAM_SEMANTIC_CACHE_ROWS.exists() else None,
        "stage10_1_multicam_semantic_cache_report": rel(STAGE10_1_MULTICAM_SEMANTIC_CACHE_REPORT) if STAGE10_1_MULTICAM_SEMANTIC_CACHE_REPORT.exists() else None,
        "stage10_1_multicam_semantic_cache_quality": rel(STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY) if STAGE10_1_MULTICAM_SEMANTIC_CACHE_QUALITY.exists() else None,
        "stage10_1_visibility_guided_probe_rows": rel(STAGE10_1_VISIBILITY_GUIDED_PROBE_ROWS) if STAGE10_1_VISIBILITY_GUIDED_PROBE_ROWS.exists() else None,
        "stage10_1_visibility_guided_probe_audit": rel(STAGE10_1_VISIBILITY_GUIDED_PROBE_AUDIT) if STAGE10_1_VISIBILITY_GUIDED_PROBE_AUDIT.exists() else None,
        "stage10_1_decision_table": rel(STAGE10_1_DECISION_TABLE) if STAGE10_1_DECISION_TABLE.exists() else None,
        "stage10_1_decision_audit": rel(STAGE10_1_DECISION_AUDIT) if STAGE10_1_DECISION_AUDIT.exists() else None,
        "stage10_1_coverage_decomposition": rel(STAGE10_1_COVERAGE_DECOMPOSITION) if STAGE10_1_COVERAGE_DECOMPOSITION.exists() else None,
        "stage10_1_threshold_sensitivity": rel(STAGE10_1_THRESHOLD_SENSITIVITY) if STAGE10_1_THRESHOLD_SENSITIVITY.exists() else None,
        "stage10_1_ablation_controls": rel(STAGE10_1_ABLATION_CONTROLS) if STAGE10_1_ABLATION_CONTROLS.exists() else None,
        "stage10_1_bootstrap_uncertainty": rel(STAGE10_1_BOOTSTRAP_UNCERTAINTY) if STAGE10_1_BOOTSTRAP_UNCERTAINTY.exists() else None,
        "stage10_1_multicam_expansion_report": rel(STAGE10_1_MULTICAM_EXPANSION_REPORT) if STAGE10_1_MULTICAM_EXPANSION_REPORT.exists() else None,
        "stage10_2_harmful_accept_autopsy": rel(STAGE10_2_HARMFUL_ACCEPT_AUTOPSY) if STAGE10_2_HARMFUL_ACCEPT_AUTOPSY.exists() else None,
        "stage10_2_no_risk_accept_decomposition": rel(STAGE10_2_NO_RISK_ACCEPT_DECOMPOSITION) if STAGE10_2_NO_RISK_ACCEPT_DECOMPOSITION.exists() else None,
        "stage10_2_small_vs_ordinary_shift_audit": rel(STAGE10_2_SMALL_VS_ORDINARY_SHIFT_AUDIT) if STAGE10_2_SMALL_VS_ORDINARY_SHIFT_AUDIT.exists() else None,
        "stage10_2_gate_f_component_failure_audit": rel(STAGE10_2_GATE_F_COMPONENT_FAILURE_AUDIT) if STAGE10_2_GATE_F_COMPONENT_FAILURE_AUDIT.exists() else None,
        "stage10_2_design_status": rel(STAGE10_2_DESIGN_STATUS) if STAGE10_2_DESIGN_STATUS.exists() else None,
        "stage10_3_risk_tail_veto_rewrite_audit": rel(STAGE10_3_RISK_TAIL_VETO_REWRITE_AUDIT) if STAGE10_3_RISK_TAIL_VETO_REWRITE_AUDIT.exists() else None,
        "stage10_3_secondary_risk_defer_audit": rel(STAGE10_3_SECONDARY_RISK_DEFER_AUDIT) if STAGE10_3_SECONDARY_RISK_DEFER_AUDIT.exists() else None,
        "stage10_3_r_aware_accept_split_audit": rel(STAGE10_3_R_AWARE_ACCEPT_SPLIT_AUDIT) if STAGE10_3_R_AWARE_ACCEPT_SPLIT_AUDIT.exists() else None,
        "stage10_3_ordinary_decision_rewrite_report": rel(STAGE10_3_ORDINARY_DECISION_REWRITE_REPORT) if STAGE10_3_ORDINARY_DECISION_REWRITE_REPORT.exists() else None,
        "stage10_4_secondary_risk_signal_audit": rel(STAGE10_4_SECONDARY_RISK_SIGNAL_AUDIT) if STAGE10_4_SECONDARY_RISK_SIGNAL_AUDIT.exists() else None,
        "stage10_4_narrow_captured_risk_veto_audit": rel(STAGE10_4_NARROW_CAPTURED_RISK_VETO_AUDIT) if STAGE10_4_NARROW_CAPTURED_RISK_VETO_AUDIT.exists() else None,
        "stage10_4_prewriteback_rule_scan": rel(STAGE10_4_PREWRITEBACK_RULE_SCAN) if STAGE10_4_PREWRITEBACK_RULE_SCAN.exists() else None,
        "stage10_4_ordinary_1950_prewriteback_decision_table": rel(STAGE10_4_ORDINARY_PREWRITEBACK_DECISION_TABLE) if STAGE10_4_ORDINARY_PREWRITEBACK_DECISION_TABLE.exists() else None,
        "stage10_4_prewriteback_rule_report": rel(STAGE10_4_PREWRITEBACK_RULE_REPORT) if STAGE10_4_PREWRITEBACK_RULE_REPORT.exists() else None,
        "stage10_5_residual_harmful_autopsy": rel(STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY) if STAGE10_5_RESIDUAL_HARMFUL_AUTOPSY.exists() else None,
        "stage10_5_residual_no_risk_decomposition": rel(STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION) if STAGE10_5_RESIDUAL_NO_RISK_DECOMPOSITION.exists() else None,
        "stage10_5_v6_preservation_loss_audit": rel(STAGE10_5_V6_PRESERVATION_LOSS_AUDIT) if STAGE10_5_V6_PRESERVATION_LOSS_AUDIT.exists() else None,
        "stage10_5_rule_refinement_status": rel(STAGE10_5_RULE_REFINEMENT_status_note) if STAGE10_5_RULE_REFINEMENT_status_note.exists() else None,
        "stage10_6_quality_split_action_table": rel(STAGE10_6_QUALITY_SPLIT_ACTION_TABLE) if STAGE10_6_QUALITY_SPLIT_ACTION_TABLE.exists() else None,
        "stage10_6_targeted_veto_probe_audit": rel(STAGE10_6_TARGETED_VETO_PROBE_AUDIT) if STAGE10_6_TARGETED_VETO_PROBE_AUDIT.exists() else None,
        "stage10_6_quality_split_report": rel(STAGE10_6_QUALITY_SPLIT_REPORT) if STAGE10_6_QUALITY_SPLIT_REPORT.exists() else None,
        "stage10_7_quality_bucket_prewriteback_trigger_audit": rel(STAGE10_7_QUALITY_BUCKET_TRIGGER_AUDIT) if STAGE10_7_QUALITY_BUCKET_TRIGGER_AUDIT.exists() else None,
        "stage10_8_final_policy_table_freeze": rel(STAGE10_8_FINAL_POLICY_TABLE_FREEZE) if STAGE10_8_FINAL_POLICY_TABLE_FREEZE.exists() else None,
        "stage10_10_paper_table_and_defer_cost": rel(STAGE10_10_PAPER_TABLE_AND_DEFER_COST) if STAGE10_10_PAPER_TABLE_AND_DEFER_COST.exists() else None,
        "stage10_11_full_run_readiness": rel(STAGE10_11_FULL_RUN_READINESS) if STAGE10_11_FULL_RUN_READINESS.exists() else None,
        "stage10_12_low_disk_run_report": rel(STAGE10_12_LOW_DISK_RUN_REPORT) if STAGE10_12_LOW_DISK_RUN_REPORT.exists() else None,
        "stage10_12_frozen_transfer_report": rel(STAGE10_12_FROZEN_TRANSFER_REPORT) if STAGE10_12_FROZEN_TRANSFER_REPORT.exists() else None,
        "stage10_12_final_audit_summary": rel(STAGE10_12_FINAL_AUDIT_SUMMARY) if STAGE10_12_FINAL_AUDIT_SUMMARY.exists() else None,
        "stage10_13_full_defer_taxonomy": rel(STAGE10_13_FULL_DEFER_TAXONOMY) if STAGE10_13_FULL_DEFER_TAXONOMY.exists() else None,
        "stage10_13_full_defer_taxonomy_table": rel(STAGE10_13_FULL_DEFER_TAXONOMY_TABLE) if STAGE10_13_FULL_DEFER_TAXONOMY_TABLE.exists() else None,
        "stage10_13_low_risk_recovery_candidates": rel(STAGE10_13_LOW_RISK_RECOVERY_CANDIDATES) if STAGE10_13_LOW_RISK_RECOVERY_CANDIDATES.exists() else None,
        "stage10_13_full_defer_taxonomy_audit_md": rel(STAGE10_13_FULL_DEFER_TAXONOMY_AUDIT_MD) if STAGE10_13_FULL_DEFER_TAXONOMY_AUDIT_MD.exists() else None,
        "stage10_14_recovery_pool_autopsy": rel(STAGE10_14_RECOVERY_POOL_AUTOPSY) if STAGE10_14_RECOVERY_POOL_AUTOPSY.exists() else None,
        "stage10_14_recovery_pool_feature_contrast": rel(STAGE10_14_RECOVERY_POOL_FEATURE_CONTRAST) if STAGE10_14_RECOVERY_POOL_FEATURE_CONTRAST.exists() else None,
        "stage10_14_harmful_recovery_pool_autopsy": rel(STAGE10_14_HARMFUL_RECOVERY_POOL_AUTOPSY) if STAGE10_14_HARMFUL_RECOVERY_POOL_AUTOPSY.exists() else None,
        "stage10_14_no_risk_rwise_decomposition": rel(STAGE10_14_NO_RISK_RWISE_DECOMPOSITION) if STAGE10_14_NO_RISK_RWISE_DECOMPOSITION.exists() else None,
        "stage10_14_candidate_recovery_evidence_rules": rel(STAGE10_14_CANDIDATE_RECOVERY_EVIDENCE_RULES) if STAGE10_14_CANDIDATE_RECOVERY_EVIDENCE_RULES.exists() else None,
        "stage10_14_recovery_evidence_audit_md": rel(STAGE10_14_RECOVERY_EVIDENCE_AUDIT_MD) if STAGE10_14_RECOVERY_EVIDENCE_AUDIT_MD.exists() else None,
        "stage10_15a_evidence_design_report": rel(STAGE10_15A_EVIDENCE_DESIGN_REPORT) if STAGE10_15A_EVIDENCE_DESIGN_REPORT.exists() else None,
        "stage10_15a_secondary_risk_proxy_audit": rel(STAGE10_15A_SECONDARY_RISK_PROXY_AUDIT) if STAGE10_15A_SECONDARY_RISK_PROXY_AUDIT.exists() else None,
        "stage10_15a_front_tail_override_audit": rel(STAGE10_15A_FRONT_TAIL_OVERRIDE_AUDIT) if STAGE10_15A_FRONT_TAIL_OVERRIDE_AUDIT.exists() else None,
        "stage10_15a_beneficial_preservation_audit": rel(STAGE10_15A_BENEFICIAL_PRESERVATION_AUDIT) if STAGE10_15A_BENEFICIAL_PRESERVATION_AUDIT.exists() else None,
        "stage10_15a_candidate_subspace_scan": rel(STAGE10_15A_CANDIDATE_SUBSPACE_SCAN) if STAGE10_15A_CANDIDATE_SUBSPACE_SCAN.exists() else None,
        "stage10_15a_evidence_design_audit_md": rel(STAGE10_15A_EVIDENCE_DESIGN_AUDIT_MD) if STAGE10_15A_EVIDENCE_DESIGN_AUDIT_MD.exists() else None,
        "stage10_16_full_split_robustness_report": rel(STAGE10_16_FULL_SPLIT_ROBUSTNESS_REPORT) if STAGE10_16_FULL_SPLIT_ROBUSTNESS_REPORT.exists() else None,
        "stage10_16_full_split_robustness_table": rel(STAGE10_16_FULL_SPLIT_ROBUSTNESS_TABLE) if STAGE10_16_FULL_SPLIT_ROBUSTNESS_TABLE.exists() else None,
        "stage10_16_full_split_robustness_audit_md": rel(STAGE10_16_FULL_SPLIT_ROBUSTNESS_AUDIT_MD) if STAGE10_16_FULL_SPLIT_ROBUSTNESS_AUDIT_MD.exists() else None,
        "stage10_17_paper_ablation_baseline_report": rel(STAGE10_17_PAPER_ABLATION_BASELINE_REPORT) if STAGE10_17_PAPER_ABLATION_BASELINE_REPORT.exists() else None,
        "stage10_17_full_baseline_ablation_table": rel(STAGE10_17_FULL_BASELINE_ABLATION_TABLE) if STAGE10_17_FULL_BASELINE_ABLATION_TABLE.exists() else None,
        "stage10_17_component_control_table": rel(STAGE10_17_COMPONENT_CONTROL_TABLE) if STAGE10_17_COMPONENT_CONTROL_TABLE.exists() else None,
        "stage10_17_paper_ablation_baseline_audit_md": rel(STAGE10_17_PAPER_ABLATION_BASELINE_AUDIT_MD) if STAGE10_17_PAPER_ABLATION_BASELINE_AUDIT_MD.exists() else None,
        "stage10_18_paper_table_consolidation_report": rel(STAGE10_18_PAPER_TABLE_CONSOLIDATION_REPORT) if STAGE10_18_PAPER_TABLE_CONSOLIDATION_REPORT.exists() else None,
        "stage10_18_consolidated_paper_main_table": rel(STAGE10_18_CONSOLIDATED_PAPER_MAIN_TABLE) if STAGE10_18_CONSOLIDATED_PAPER_MAIN_TABLE.exists() else None,
        "stage10_18_results_section_draft": rel(STAGE10_18_RESULTS_SECTION_DRAFT) if STAGE10_18_RESULTS_SECTION_DRAFT.exists() else None,
        "stage10_18_paper_table_consolidation_audit_md": rel(STAGE10_18_PAPER_TABLE_CONSOLIDATION_AUDIT_MD) if STAGE10_18_PAPER_TABLE_CONSOLIDATION_AUDIT_MD.exists() else None,
        "stage12_1_risk_coverage_report": rel(STAGE12_1_RISK_COVERAGE_REPORT) if STAGE12_1_RISK_COVERAGE_REPORT.exists() else None,
        "stage12_1_risk_coverage_table": rel(STAGE12_1_RISK_COVERAGE_TABLE) if STAGE12_1_RISK_COVERAGE_TABLE.exists() else None,
        "stage12_1_risk_coverage_audit_md": rel(STAGE12_1_RISK_COVERAGE_AUDIT_MD) if STAGE12_1_RISK_COVERAGE_AUDIT_MD.exists() else None,
        "stage12_2_method_formalization_report": rel(STAGE12_2_METHOD_FORMALIZATION_REPORT) if STAGE12_2_METHOD_FORMALIZATION_REPORT.exists() else None,
        "stage12_2_method_formalization_table": rel(STAGE12_2_METHOD_FORMALIZATION_TABLE) if STAGE12_2_METHOD_FORMALIZATION_TABLE.exists() else None,
        "stage12_2_method_contract": rel(STAGE12_2_METHOD_CONTRACT) if STAGE12_2_METHOD_CONTRACT.exists() else None,
        "stage12_3_i2pnet_transfer_report": rel(STAGE12_3_I2PNET_TRANSFER_REPORT) if STAGE12_3_I2PNET_TRANSFER_REPORT.exists() else None,
        "stage12_3_i2pnet_transfer_table": rel(STAGE12_3_I2PNET_TRANSFER_TABLE) if STAGE12_3_I2PNET_TRANSFER_TABLE.exists() else None,
        "stage12_3_i2pnet_transfer_audit_md": rel(STAGE12_3_I2PNET_TRANSFER_AUDIT_MD) if STAGE12_3_I2PNET_TRANSFER_AUDIT_MD.exists() else None,
        "stage12_4_second_downstream_preflight_report": rel(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_REPORT) if STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_REPORT.exists() else None,
        "stage12_4_second_downstream_preflight_table": rel(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_TABLE) if STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_TABLE.exists() else None,
        "stage12_4_second_downstream_preflight_audit_md": rel(STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_AUDIT_MD) if STAGE12_4_SECOND_DOWNSTREAM_PREFLIGHT_AUDIT_MD.exists() else None,
        "stage12_5_statistical_reliability_report": rel(STAGE12_5_STATISTICAL_RELIABILITY_REPORT) if STAGE12_5_STATISTICAL_RELIABILITY_REPORT.exists() else None,
        "stage12_5_statistical_reliability_table": rel(STAGE12_5_STATISTICAL_RELIABILITY_TABLE) if STAGE12_5_STATISTICAL_RELIABILITY_TABLE.exists() else None,
        "stage12_5_statistical_reliability_audit_md": rel(STAGE12_5_STATISTICAL_RELIABILITY_AUDIT_MD) if STAGE12_5_STATISTICAL_RELIABILITY_AUDIT_MD.exists() else None,
        "stage12_6_cvpr_enhancement_package_report": rel(STAGE12_6_CVPR_PACKAGE_REPORT) if STAGE12_6_CVPR_PACKAGE_REPORT.exists() else None,
        "stage12_6_claim_evidence_map": rel(STAGE12_6_CLAIM_EVIDENCE_MAP) if STAGE12_6_CLAIM_EVIDENCE_MAP.exists() else None,
        "stage12_6_cvpr_results_addendum": rel(STAGE12_6_RESULTS_ADDENDUM) if STAGE12_6_RESULTS_ADDENDUM.exists() else None,
        "stage12_6_method_overview_svg": rel(STAGE12_6_METHOD_OVERVIEW_SVG) if STAGE12_6_METHOD_OVERVIEW_SVG.exists() else None,
        "stage13_i2pnet_metric_harm_results": rel(STAGE13_I2PNET_METRIC_HARM_RESULTS) if STAGE13_I2PNET_METRIC_HARM_RESULTS.exists() else None,
        "stage13_i2pnet_stage5_labels": rel(STAGE13_I2PNET_STAGE5_LABELS) if STAGE13_I2PNET_STAGE5_LABELS.exists() else None,
        "stage13_i2pnet_stage5_label_report": rel(STAGE13_I2PNET_STAGE5_LABEL_REPORT) if STAGE13_I2PNET_STAGE5_LABEL_REPORT.exists() else None,
        "stage13_i2pnet_frozen_policy_transfer_report": rel(STAGE13_I2PNET_FROZEN_TRANSFER_REPORT) if STAGE13_I2PNET_FROZEN_TRANSFER_REPORT.exists() else None,
        "stage13_i2pnet_policy_bucket_table": rel(STAGE13_I2PNET_POLICY_BUCKET_TABLE) if STAGE13_I2PNET_POLICY_BUCKET_TABLE.exists() else None,
        "stage13_i2pnet_frozen_policy_transfer_audit_md": rel(STAGE13_I2PNET_FROZEN_TRANSFER_AUDIT_MD) if STAGE13_I2PNET_FROZEN_TRANSFER_AUDIT_MD.exists() else None,
        "stage13_i2pnet_frozen_transfer_run_report": rel(STAGE13_I2PNET_TRANSFER_RUN_REPORT) if STAGE13_I2PNET_TRANSFER_RUN_REPORT.exists() else None,
        "stage13_i2pnet_candidate_semantics_report": rel(STAGE13_I2PNET_CANDIDATE_SEMANTICS_REPORT) if STAGE13_I2PNET_CANDIDATE_SEMANTICS_REPORT.exists() else None,
        "stage13_i2pnet_candidate_semantics_audit_md": rel(STAGE13_I2PNET_CANDIDATE_SEMANTICS_AUDIT_MD) if STAGE13_I2PNET_CANDIDATE_SEMANTICS_AUDIT_MD.exists() else None,
        "stage13_i2pnet_stage9_v2_rows": rel(STAGE13_I2PNET_STAGE9_V2_ROWS) if STAGE13_I2PNET_STAGE9_V2_ROWS.exists() else None,
        "stage13_i2pnet_stage9_v2_report": rel(STAGE13_I2PNET_STAGE9_V2_REPORT) if STAGE13_I2PNET_STAGE9_V2_REPORT.exists() else None,
        "stage13_i2pnet_v5_3_rows": rel(STAGE13_I2PNET_V5_3_ROWS) if STAGE13_I2PNET_V5_3_ROWS.exists() else None,
        "stage13_i2pnet_v5_3_report": rel(STAGE13_I2PNET_V5_3_REPORT) if STAGE13_I2PNET_V5_3_REPORT.exists() else None,
        "stage13_i2pnet_v6_rows": rel(STAGE13_I2PNET_V6_ROWS) if STAGE13_I2PNET_V6_ROWS.exists() else None,
        "stage13_i2pnet_v6_quality": rel(STAGE13_I2PNET_V6_QUALITY) if STAGE13_I2PNET_V6_QUALITY.exists() else None,
        "stage13_i2pnet_visibility_rows": rel(STAGE13_I2PNET_VISIBILITY_ROWS) if STAGE13_I2PNET_VISIBILITY_ROWS.exists() else None,
        "stage13_i2pnet_visibility_report": rel(STAGE13_I2PNET_VISIBILITY_REPORT) if STAGE13_I2PNET_VISIBILITY_REPORT.exists() else None,
        "stage13_i2pnet_raw_transfer_report": rel(STAGE13_I2PNET_RAW_TRANSFER_REPORT) if STAGE13_I2PNET_RAW_TRANSFER_REPORT.exists() else None,
        "stage13_second_downstream_report": rel(STAGE13_SECOND_DOWNSTREAM_REPORT) if STAGE13_SECOND_DOWNSTREAM_REPORT.exists() else None,
        "stage13_second_downstream_table": rel(STAGE13_SECOND_DOWNSTREAM_TABLE) if STAGE13_SECOND_DOWNSTREAM_TABLE.exists() else None,
        "stage13_second_downstream_audit_md": rel(STAGE13_SECOND_DOWNSTREAM_AUDIT_MD) if STAGE13_SECOND_DOWNSTREAM_AUDIT_MD.exists() else None,
        "stage13_generalization_addendum_report": rel(STAGE13_GENERALIZATION_ADDENDUM_REPORT) if STAGE13_GENERALIZATION_ADDENDUM_REPORT.exists() else None,
        "stage13_generalization_claim_table": rel(STAGE13_GENERALIZATION_CLAIM_TABLE) if STAGE13_GENERALIZATION_CLAIM_TABLE.exists() else None,
        "stage13_generalization_addendum_md": rel(STAGE13_GENERALIZATION_ADDENDUM_MD) if STAGE13_GENERALIZATION_ADDENDUM_MD.exists() else None,
        "stage13_5_rule_baseline_freeze_report": rel(STAGE13_5_RULE_BASELINE_FREEZE_REPORT) if STAGE13_5_RULE_BASELINE_FREEZE_REPORT.exists() else None,
        "stage13_5_rule_baseline_table": rel(STAGE13_5_RULE_BASELINE_TABLE) if STAGE13_5_RULE_BASELINE_TABLE.exists() else None,
        "stage13_5_rule_policy_contract": rel(STAGE13_5_RULE_POLICY_CONTRACT) if STAGE13_5_RULE_POLICY_CONTRACT.exists() else None,
        "stage14_ssl_manifest_report": rel(STAGE14_SSL_MANIFEST_REPORT) if STAGE14_SSL_MANIFEST_REPORT.exists() else None,
        "stage14_ssl_manifest": rel(STAGE14_SSL_MANIFEST) if STAGE14_SSL_MANIFEST.exists() else None,
        "stage14_ssl_leakage_audit": rel(STAGE14_SSL_LEAKAGE_AUDIT) if STAGE14_SSL_LEAKAGE_AUDIT.exists() else None,
        "stage14_ssl_training_report": rel(STAGE14_SSL_TRAINING_REPORT) if STAGE14_SSL_TRAINING_REPORT.exists() else None,
        "stage14_ssl_embeddings": rel(STAGE14_SSL_EMBEDDINGS) if STAGE14_SSL_EMBEDDINGS.exists() else None,
        "stage14_ssl_embedding_index": rel(STAGE14_SSL_EMBEDDING_INDEX) if STAGE14_SSL_EMBEDDING_INDEX.exists() else None,
        "stage14_ssl_representation_audit": rel(STAGE14_SSL_REPRESENTATION_AUDIT) if STAGE14_SSL_REPRESENTATION_AUDIT.exists() else None,
        "stage15_ssl_extension_report": rel(STAGE15_SSL_EXTENSION_REPORT) if STAGE15_SSL_EXTENSION_REPORT.exists() else None,
        "stage15_ssl_retrieval_table": rel(STAGE15_SSL_RETRIEVAL_TABLE) if STAGE15_SSL_RETRIEVAL_TABLE.exists() else None,
        "stage15_ssl_topk_table": rel(STAGE15_SSL_TOPK_TABLE) if STAGE15_SSL_TOPK_TABLE.exists() else None,
        "stage16_observable_manifest_report": rel(STAGE16_OBSERVABLE_MANIFEST_REPORT) if STAGE16_OBSERVABLE_MANIFEST_REPORT.exists() else None,
        "stage16_observable_manifest": rel(STAGE16_OBSERVABLE_MANIFEST) if STAGE16_OBSERVABLE_MANIFEST.exists() else None,
        "stage16_complement_index_freeze": rel(STAGE16_COMPLEMENT_INDEX_FREEZE) if STAGE16_COMPLEMENT_INDEX_FREEZE.exists() else None,
        "stage16_utility_normalization_audit": rel(STAGE16_UTILITY_NORMALIZATION_AUDIT) if STAGE16_UTILITY_NORMALIZATION_AUDIT.exists() else None,
        "stage16_invariance_sensitivity_report": rel(STAGE16_INVARIANCE_SENSITIVITY_REPORT) if STAGE16_INVARIANCE_SENSITIVITY_REPORT.exists() else None,
        "stage16_mask_alignment_audit": rel(STAGE16_MASK_ALIGNMENT_AUDIT) if STAGE16_MASK_ALIGNMENT_AUDIT.exists() else None,
        "stage16_training_report": rel(STAGE16_TRAINING_REPORT) if STAGE16_TRAINING_REPORT.exists() else None,
        "stage16_expansion_curve": rel(STAGE16_EXPANSION_CURVE) if STAGE16_EXPANSION_CURVE.exists() else None,
        "stage16_final_audit_report": rel(STAGE16_FINAL_AUDIT_REPORT) if STAGE16_FINAL_AUDIT_REPORT.exists() else None,
        "stage16_2_freedom_report": rel(STAGE16_2_FREEDOM_REPORT) if STAGE16_2_FREEDOM_REPORT.exists() else None,
        "stage16_2_freedom_expansion_curve": rel(STAGE16_2_FREEDOM_EXPANSION_CURVE)
        if STAGE16_2_FREEDOM_EXPANSION_CURVE.exists()
        else None,
        "stage16_2_within_bucket_table": rel(STAGE16_2_WITHIN_BUCKET_TABLE)
        if STAGE16_2_WITHIN_BUCKET_TABLE.exists()
        else None,
        "stage16_2_rank_transform_table": rel(STAGE16_2_RANK_TRANSFORM_TABLE)
        if STAGE16_2_RANK_TRANSFORM_TABLE.exists()
        else None,
        "stage17_acceptance_field_report": rel(STAGE17_ACCEPTANCE_FIELD_REPORT)
        if STAGE17_ACCEPTANCE_FIELD_REPORT.exists()
        else None,
        "stage17_acceptance_field_ablation": rel(STAGE17_ACCEPTANCE_FIELD_ABLATION)
        if STAGE17_ACCEPTANCE_FIELD_ABLATION.exists()
        else None,
        "stage17_acceptance_field_geometry": rel(STAGE17_ACCEPTANCE_FIELD_GEOMETRY)
        if STAGE17_ACCEPTANCE_FIELD_GEOMETRY.exists()
        else None,
        "stage17_acceptance_field_calibration": rel(STAGE17_ACCEPTANCE_FIELD_CALIBRATION)
        if STAGE17_ACCEPTANCE_FIELD_CALIBRATION.exists()
        else None,
        "stage18a_cvpr_closure_report": rel(STAGE18A_CVPR_CLOSURE_REPORT)
        if STAGE18A_CVPR_CLOSURE_REPORT.exists()
        else None,
        "stage18a_safety_basin_report": rel(STAGE18A_SAFETY_BASIN_REPORT)
        if STAGE18A_SAFETY_BASIN_REPORT.exists()
        else None,
        "stage18a_safety_recall_pareto": rel(STAGE18A_SAFETY_RECALL_PARETO)
        if STAGE18A_SAFETY_RECALL_PARETO.exists()
        else None,
        "stage18a_boundary_stress_curve": rel(STAGE18A_BOUNDARY_STRESS_CURVE)
        if STAGE18A_BOUNDARY_STRESS_CURVE.exists()
        else None,
        "stage18a_recovery_decomposition_curve": rel(STAGE18A_RECOVERY_DECOMPOSITION_CURVE)
        if STAGE18A_RECOVERY_DECOMPOSITION_CURVE.exists()
        else None,
        "stage18a_closure_audit_md": rel(STAGE18A_CLOSURE_AUDIT_MD)
        if STAGE18A_CLOSURE_AUDIT_MD.exists()
        else None,
        "stage18b_cvpr_reviewer_risk_report": rel(STAGE18B_CVPR_REVIEWER_RISK_REPORT)
        if STAGE18B_CVPR_REVIEWER_RISK_REPORT.exists()
        else None,
        "stage18b_cross_distribution": rel(STAGE18B_CROSS_DISTRIBUTION)
        if STAGE18B_CROSS_DISTRIBUTION.exists()
        else None,
        "stage18b_minimal_sufficiency": rel(STAGE18B_MINIMAL_SUFFICIENCY)
        if STAGE18B_MINIMAL_SUFFICIENCY.exists()
        else None,
        "stage18b_strong_learning": rel(STAGE18B_STRONG_LEARNING)
        if STAGE18B_STRONG_LEARNING.exists()
        else None,
        "stage18b_confidence_calibration": rel(STAGE18B_CONFIDENCE_CALIBRATION)
        if STAGE18B_CONFIDENCE_CALIBRATION.exists()
        else None,
        "stage18b_confidence_calibration_summary": rel(STAGE18B_CONFIDENCE_CALIBRATION_SUMMARY)
        if STAGE18B_CONFIDENCE_CALIBRATION_SUMMARY.exists()
        else None,
        "stage18b_accept_confidence_histogram": rel(STAGE18B_ACCEPT_CONFIDENCE_HISTOGRAM)
        if STAGE18B_ACCEPT_CONFIDENCE_HISTOGRAM.exists()
        else None,
        "stage18b_boundary_hardness": rel(STAGE18B_BOUNDARY_HARDNESS)
        if STAGE18B_BOUNDARY_HARDNESS.exists()
        else None,
        "stage18b_basin_geometry_projection": rel(STAGE18B_BASIN_GEOMETRY_PROJECTION)
        if STAGE18B_BASIN_GEOMETRY_PROJECTION.exists()
        else None,
        "stage18b_basin_geometry_summary": rel(STAGE18B_BASIN_GEOMETRY_SUMMARY)
        if STAGE18B_BASIN_GEOMETRY_SUMMARY.exists()
        else None,
        "stage18b_audit_md": rel(STAGE18B_AUDIT_MD)
        if STAGE18B_AUDIT_MD.exists()
        else None,
        "stage18c_generalization_closure_report": rel(STAGE18C_GENERALIZATION_CLOSURE_REPORT)
        if STAGE18C_GENERALIZATION_CLOSURE_REPORT.exists()
        else None,
        "stage18c_downstream2_report": rel(STAGE18C_DOWNSTREAM2_REPORT)
        if STAGE18C_DOWNSTREAM2_REPORT.exists()
        else None,
        "stage18c_i2pnet_transfer_report": rel(STAGE18C_I2PNET_TRANSFER_REPORT)
        if STAGE18C_I2PNET_TRANSFER_REPORT.exists()
        else None,
        "stage18c_mv2d_calibration_contract": rel(STAGE18C_MV2D_CONTRACT)
        if STAGE18C_MV2D_CONTRACT.exists()
        else None,
        "stage18c_mv2d_extrinsic_sensitivity_smoke": rel(STAGE18C_MV2D_SMOKE)
        if STAGE18C_MV2D_SMOKE.exists()
        else None,
        "stage18c_downstream2_metric_noise_floor": rel(STAGE18C_DOWNSTREAM2_NOISE)
        if STAGE18C_DOWNSTREAM2_NOISE.exists()
        else None,
        "stage18c_downstream2_candidate_manifest": rel(STAGE18C_DOWNSTREAM2_MANIFEST)
        if STAGE18C_DOWNSTREAM2_MANIFEST.exists()
        else None,
        "stage18c_downstream2_effect_labels": rel(STAGE18C_DOWNSTREAM2_LABELS)
        if STAGE18C_DOWNSTREAM2_LABELS.exists()
        else None,
        "stage18c_downstream2_transfer_audit": rel(STAGE18C_DOWNSTREAM2_AUDIT)
        if STAGE18C_DOWNSTREAM2_AUDIT.exists()
        else None,
        "stage18c_i2pnet_candidate_contract": rel(STAGE18C_I2PNET_CONTRACT)
        if STAGE18C_I2PNET_CONTRACT.exists()
        else None,
        "stage18c_i2pnet_compatible_subset_manifest": rel(STAGE18C_I2PNET_COMPATIBLE)
        if STAGE18C_I2PNET_COMPATIBLE.exists()
        else None,
        "stage18c_generalization_closure_audit_md": rel(STAGE18C_AUDIT_MD)
        if STAGE18C_AUDIT_MD.exists()
        else None,
        "stage18d_simulated_update_selection_report": rel(STAGE18D_SIMULATED_UPDATE_REPORT)
        if STAGE18D_SIMULATED_UPDATE_REPORT.exists()
        else None,
        "stage18d_i2pnet_sim_transfer_report": rel(STAGE18D_I2PNET_REPORT)
        if STAGE18D_I2PNET_REPORT.exists()
        else None,
        "stage18d_gtperturb_transfer_report": rel(STAGE18D_GTPERTURB_REPORT)
        if STAGE18D_GTPERTURB_REPORT.exists()
        else None,
        "stage18d_i2pnet_sim_candidate_contract": rel(STAGE18D_I2PNET_CONTRACT)
        if STAGE18D_I2PNET_CONTRACT.exists()
        else None,
        "stage18d_i2pnet_sim_magnitude_bins": rel(STAGE18D_I2PNET_BINS)
        if STAGE18D_I2PNET_BINS.exists()
        else None,
        "stage18d_i2pnet_sim_policy_audit": rel(STAGE18D_I2PNET_POLICY)
        if STAGE18D_I2PNET_POLICY.exists()
        else None,
        "stage18d_gtperturb_candidate_manifest": rel(STAGE18D_GTPERTURB_MANIFEST)
        if STAGE18D_GTPERTURB_MANIFEST.exists()
        else None,
        "stage18d_gtperturb_effect_labels": rel(STAGE18D_GTPERTURB_LABELS)
        if STAGE18D_GTPERTURB_LABELS.exists()
        else None,
        "stage18d_gtperturb_policy_audit": rel(STAGE18D_GTPERTURB_POLICY)
        if STAGE18D_GTPERTURB_POLICY.exists()
        else None,
        "stage18d_gtperturb_magnitude_bins": rel(STAGE18D_GTPERTURB_BINS)
        if STAGE18D_GTPERTURB_BINS.exists()
        else None,
        "stage18d_unified_natural_simulated_audit": rel(STAGE18D_UNIFIED_AUDIT)
        if STAGE18D_UNIFIED_AUDIT.exists()
        else None,
        "stage18e_multi_upstream_generalization_report": rel(STAGE18E_MULTI_UPSTREAM_REPORT)
        if STAGE18E_MULTI_UPSTREAM_REPORT.exists()
        else None,
        "stage18e_multi_upstream_contract_audit": rel(STAGE18E_MULTI_UPSTREAM_CONTRACT)
        if STAGE18E_MULTI_UPSTREAM_CONTRACT.exists()
        else None,
        "stage18e_multi_upstream_generalization_ladder": rel(STAGE18E_MULTI_UPSTREAM_LADDER)
        if STAGE18E_MULTI_UPSTREAM_LADDER.exists()
        else None,
        "stage18e_multi_upstream_manifest_smoke": rel(STAGE18E_MULTI_UPSTREAM_SMOKE_MANIFEST)
        if STAGE18E_MULTI_UPSTREAM_SMOKE_MANIFEST.exists()
        else None,
        "stage18f_i2pnet_natural_transfer_report": rel(STAGE18F_I2PNET_NATURAL_REPORT)
        if STAGE18F_I2PNET_NATURAL_REPORT.exists()
        else None,
        "stage18f_i2pnet_natural_contract_audit": rel(STAGE18F_I2PNET_NATURAL_CONTRACT)
        if STAGE18F_I2PNET_NATURAL_CONTRACT.exists()
        else None,
        "stage18f_i2pnet_natural_compatible_subset": rel(STAGE18F_I2PNET_NATURAL_COMPATIBLE)
        if STAGE18F_I2PNET_NATURAL_COMPATIBLE.exists()
        else None,
        "stage18g_universal_common_input_protocol_report": rel(STAGE18G_UNIVERSAL_POOL_REPORT)
        if STAGE18G_UNIVERSAL_POOL_REPORT.exists()
        else None,
        "stage18g_universal_upstream_pool_manifest": rel(STAGE18G_UNIVERSAL_POOL_MANIFEST)
        if STAGE18G_UNIVERSAL_POOL_MANIFEST.exists()
        else None,
        "stage18g_upstream_pool_coverage_audit": rel(STAGE18G_COVERAGE_AUDIT)
        if STAGE18G_COVERAGE_AUDIT.exists()
        else None,
        "stage18g_upstream_pool_missing_samples": rel(STAGE18G_MISSING_SAMPLES)
        if STAGE18G_MISSING_SAMPLES.exists()
        else None,
        "stage18g_common_input_candidate_manifest": rel(STAGE18G_COMMON_INPUT_CANDIDATES)
        if STAGE18G_COMMON_INPUT_CANDIDATES.exists()
        else None,
        "stage18h_i2pnet_natural_effect_label_report": rel(STAGE18H_I2PNET_NATURAL_REPORT)
        if STAGE18H_I2PNET_NATURAL_REPORT.exists()
        else None,
        "stage18h_i2pnet_natural_direct_metric_harm_manifest": rel(STAGE18H_I2PNET_NATURAL_MANIFEST)
        if STAGE18H_I2PNET_NATURAL_MANIFEST.exists()
        else None,
        "stage18h_i2pnet_natural_metric_harm": rel(STAGE18H_I2PNET_NATURAL_METRIC_HARM)
        if STAGE18H_I2PNET_NATURAL_METRIC_HARM.exists()
        else None,
        "stage18h_i2pnet_natural_effect_labels": rel(STAGE18H_I2PNET_NATURAL_LABELS)
        if STAGE18H_I2PNET_NATURAL_LABELS.exists()
        else None,
        "stage18h_i2pnet_natural_direct_writeback_audit": rel(STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT)
        if STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT.exists()
        else None,
        "stage18h_i2pnet_natural_magnitude_bins": rel(STAGE18H_I2PNET_NATURAL_BINS)
        if STAGE18H_I2PNET_NATURAL_BINS.exists()
        else None,
        "stage18h_i2pnet_natural_compatible_subset_diagnostic": rel(STAGE18H_I2PNET_NATURAL_COMPATIBLE)
        if STAGE18H_I2PNET_NATURAL_COMPATIBLE.exists()
        else None,
        "stage18h_i2pnet_natural_effect_label_audit": rel(STAGE18H_I2PNET_NATURAL_AUDIT_MD)
        if STAGE18H_I2PNET_NATURAL_AUDIT_MD.exists()
        else None,
        "stage18i_i2pnet_natural_transfer_report": rel(STAGE18I_I2PNET_NATURAL_REPORT)
        if STAGE18I_I2PNET_NATURAL_REPORT.exists()
        else None,
        "stage18i_i2pnet_natural_raw_report": rel(STAGE18I_I2PNET_NATURAL_RAW_REPORT)
        if STAGE18I_I2PNET_NATURAL_RAW_REPORT.exists()
        else None,
        "stage18i_i2pnet_natural_frozen_policy_table": rel(STAGE18I_I2PNET_NATURAL_TABLE)
        if STAGE18I_I2PNET_NATURAL_TABLE.exists()
        else None,
        "stage18i_i2pnet_natural_frozen_policy_audit": rel(STAGE18I_I2PNET_NATURAL_AUDIT)
        if STAGE18I_I2PNET_NATURAL_AUDIT.exists()
        else None,
        "stage18i_i2pnet_natural_bucket_composition": rel(STAGE18I_I2PNET_NATURAL_BUCKETS)
        if STAGE18I_I2PNET_NATURAL_BUCKETS.exists()
        else None,
        "stage18i_i2pnet_natural_magnitude_evidence_shift": rel(STAGE18I_I2PNET_NATURAL_MAGNITUDE)
        if STAGE18I_I2PNET_NATURAL_MAGNITUDE.exists()
        else None,
        "stage18i_i2pnet_natural_compatible_diagnostic": rel(STAGE18I_I2PNET_NATURAL_COMPATIBLE)
        if STAGE18I_I2PNET_NATURAL_COMPATIBLE.exists()
        else None,
        "stage18i_i2pnet_natural_transfer_audit": rel(STAGE18I_I2PNET_NATURAL_AUDIT_MD)
        if STAGE18I_I2PNET_NATURAL_AUDIT_MD.exists()
        else None,
        "stage21a_certificate_compiler_report": rel(STAGE21A_CERTIFICATE_COMPILER_REPORT)
        if STAGE21A_CERTIFICATE_COMPILER_REPORT.exists()
        else None,
        "stage21a_primitive_library": rel(STAGE21A_PRIMITIVE_LIBRARY)
        if STAGE21A_PRIMITIVE_LIBRARY.exists()
        else None,
        "stage21a_compiled_certificates": rel(STAGE21A_COMPILED_CERTIFICATES)
        if STAGE21A_COMPILED_CERTIFICATES.exists()
        else None,
        "stage21a_scene_split_audit": rel(STAGE21A_SCENE_SPLIT_AUDIT)
        if STAGE21A_SCENE_SPLIT_AUDIT.exists()
        else None,
        "stage21a_full_audit_comparison": rel(STAGE21A_FULL_AUDIT_COMPARISON)
        if STAGE21A_FULL_AUDIT_COMPARISON.exists()
        else None,
        "stage21a_i2pnet_transfer_audit": rel(STAGE21A_I2PNET_TRANSFER_AUDIT)
        if STAGE21A_I2PNET_TRANSFER_AUDIT.exists()
        else None,
        "stage21a_certificate_search_frontier": rel(STAGE21A_SEARCH_FRONTIER)
        if STAGE21A_SEARCH_FRONTIER.exists()
        else None,
        "stage21a_certificate_compiler_audit": rel(STAGE21A_AUDIT_MD)
        if STAGE21A_AUDIT_MD.exists()
        else None,
        "stage21a_compiled_certificate_table": rel(STAGE21A_TEX_TABLE)
        if STAGE21A_TEX_TABLE.exists()
        else None,
        "stage21a_certificate_search_frontier_figure": rel(STAGE21A_FRONTIER_FIGURE)
        if STAGE21A_FRONTIER_FIGURE.exists()
        else None,
        "stage21b_token_evidence_head_report": rel(STAGE21B_TOKEN_EVIDENCE_REPORT)
        if STAGE21B_TOKEN_EVIDENCE_REPORT.exists()
        else None,
        "stage21b_token_manifest": rel(STAGE21B_TOKEN_MANIFEST)
        if STAGE21B_TOKEN_MANIFEST.exists()
        else None,
        "stage21b_training_split_audit": rel(STAGE21B_SPLIT_AUDIT)
        if STAGE21B_SPLIT_AUDIT.exists()
        else None,
        "stage21b_calibration_curve": rel(STAGE21B_CALIBRATION_CURVE)
        if STAGE21B_CALIBRATION_CURVE.exists()
        else None,
        "stage21b_full_policy_audit": rel(STAGE21B_FULL_POLICY_AUDIT)
        if STAGE21B_FULL_POLICY_AUDIT.exists()
        else None,
        "stage21b_i2pnet_transfer_audit": rel(STAGE21B_I2PNET_TRANSFER_AUDIT)
        if STAGE21B_I2PNET_TRANSFER_AUDIT.exists()
        else None,
        "stage21b_token_evidence_case_panel": rel(STAGE21B_CASE_PANEL)
        if STAGE21B_CASE_PANEL.exists()
        else None,
        "stage21b_token_evidence_audit": rel(STAGE21B_AUDIT_MD)
        if STAGE21B_AUDIT_MD.exists()
        else None,
        "stage21c_clause_veto_induction_report": rel(STAGE21C_CLAUSE_VETO_REPORT)
        if STAGE21C_CLAUSE_VETO_REPORT.exists()
        else None,
        "stage21c_positive_islands": rel(STAGE21C_POSITIVE_ISLANDS)
        if STAGE21C_POSITIVE_ISLANDS.exists()
        else None,
        "stage21c_veto_clauses": rel(STAGE21C_VETO_CLAUSES)
        if STAGE21C_VETO_CLAUSES.exists()
        else None,
        "stage21c_compiled_disjunctive_certificates": rel(STAGE21C_COMPILED_CERTIFICATES)
        if STAGE21C_COMPILED_CERTIFICATES.exists()
        else None,
        "stage21c_calibration_audit": rel(STAGE21C_CALIBRATION_AUDIT)
        if STAGE21C_CALIBRATION_AUDIT.exists()
        else None,
        "stage21c_full_audit": rel(STAGE21C_FULL_AUDIT)
        if STAGE21C_FULL_AUDIT.exists()
        else None,
        "stage21c_i2pnet_audit": rel(STAGE21C_I2PNET_AUDIT)
        if STAGE21C_I2PNET_AUDIT.exists()
        else None,
        "stage21c_clause_veto_audit": rel(STAGE21C_AUDIT_MD)
        if STAGE21C_AUDIT_MD.exists()
        else None,
        "stage21c_clause_veto_certificate_table": rel(STAGE21C_TEX_TABLE)
        if STAGE21C_TEX_TABLE.exists()
        else None,
        "stage21c_positive_island_veto_frontier": rel(STAGE21C_FRONTIER_FIGURE)
        if STAGE21C_FRONTIER_FIGURE.exists()
        else None,
        "stage21c_disjunctive_certificate_diagram": rel(STAGE21C_DIAGRAM_FIGURE)
        if STAGE21C_DIAGRAM_FIGURE.exists()
        else None,
        "stage23c_rank0_moat_ranker_report": rel(STAGE23C_RANK0_MOAT_REPORT)
        if STAGE23C_RANK0_MOAT_REPORT.exists()
        else None,
        "stage23c_rank0_moat_scores": rel(STAGE23C_RANK0_MOAT_SCORES)
        if STAGE23C_RANK0_MOAT_SCORES.exists()
        else None,
        "stage23c_rank0_source_arbitration": rel(STAGE23C_RANK0_SOURCE_ARBITRATION)
        if STAGE23C_RANK0_SOURCE_ARBITRATION.exists()
        else None,
        "stage23c_rank0_topk_audit": rel(STAGE23C_RANK0_TOPK_AUDIT)
        if STAGE23C_RANK0_TOPK_AUDIT.exists()
        else None,
        "stage23c_rank0_calibration_threshold_audit": rel(STAGE23C_RANK0_THRESHOLD_AUDIT)
        if STAGE23C_RANK0_THRESHOLD_AUDIT.exists()
        else None,
        "stage23c_hard_pair_score_audit": rel(STAGE23C_HARD_PAIR_AUDIT)
        if STAGE23C_HARD_PAIR_AUDIT.exists()
        else None,
        "stage23c_hard_triplet_score_audit": rel(STAGE23C_HARD_TRIPLET_AUDIT)
        if STAGE23C_HARD_TRIPLET_AUDIT.exists()
        else None,
        "stage23c_uncertainty_suppression_audit": rel(STAGE23C_UNCERTAINTY_AUDIT)
        if STAGE23C_UNCERTAINTY_AUDIT.exists()
        else None,
        "stage23c_rank0_moat_ranker_audit": rel(STAGE23C_AUDIT_MD)
        if STAGE23C_AUDIT_MD.exists()
        else None,
        "stage23c2_no_risk_contamination_report": rel(STAGE23C2_REPORT)
        if STAGE23C2_REPORT.exists()
        else None,
        "stage23c2_heldout_no_risk_autopsy": rel(STAGE23C2_AUTOPSY)
        if STAGE23C2_AUTOPSY.exists()
        else None,
        "stage23c2_beneficial_vs_norisk_feature_contrast": rel(STAGE23C2_CONTRAST)
        if STAGE23C2_CONTRAST.exists()
        else None,
        "stage23c2_false_moat_reason_table": rel(STAGE23C2_REASONS)
        if STAGE23C2_REASONS.exists()
        else None,
        "stage23c2_split_score_distribution": rel(STAGE23C2_SPLIT_DISTRIBUTION)
        if STAGE23C2_SPLIT_DISTRIBUTION.exists()
        else None,
        "stage23c2_no_risk_contamination_audit": rel(STAGE23C2_AUDIT_MD)
        if STAGE23C2_AUDIT_MD.exists()
        else None,
        "stage23c3_split_stability_report": rel(STAGE23C3_REPORT)
        if STAGE23C3_REPORT.exists()
        else None,
        "stage23c3_no_gain_head_scores": rel(STAGE23C3_SCORES)
        if STAGE23C3_SCORES.exists()
        else None,
        "stage23c3_split_stable_arbitration": rel(STAGE23C3_ARBITRATION)
        if STAGE23C3_ARBITRATION.exists()
        else None,
        "stage23c3_clean_prefix_audit": rel(STAGE23C3_CLEAN_PREFIX)
        if STAGE23C3_CLEAN_PREFIX.exists()
        else None,
        "stage23c3_norisk_suppression_audit": rel(STAGE23C3_NORISK_SUPPRESSION)
        if STAGE23C3_NORISK_SUPPRESSION.exists()
        else None,
        "stage23c3_hard_pair_triplet_audit": rel(STAGE23C3_HARD_PAIR_TRIPLET)
        if STAGE23C3_HARD_PAIR_TRIPLET.exists()
        else None,
        "stage23c3_split_stability_audit": rel(STAGE23C3_AUDIT_MD)
        if STAGE23C3_AUDIT_MD.exists()
        else None,
        "stage23qa_substrate_integrity_report": rel(STAGE23QA_REPORT)
        if STAGE23QA_REPORT.exists()
        else None,
        "stage23qa_candidate_alignment_audit": rel(STAGE23QA_CANDIDATE_ALIGNMENT)
        if STAGE23QA_CANDIDATE_ALIGNMENT.exists()
        else None,
        "stage23qa_arbitration_reconstruction_audit": rel(STAGE23QA_ARBITRATION_RECONSTRUCTION)
        if STAGE23QA_ARBITRATION_RECONSTRUCTION.exists()
        else None,
        "stage23qa_label_consistency_audit": rel(STAGE23QA_LABEL_CONSISTENCY)
        if STAGE23QA_LABEL_CONSISTENCY.exists()
        else None,
        "stage23qa_split_protocol_audit": rel(STAGE23QA_SPLIT_PROTOCOL)
        if STAGE23QA_SPLIT_PROTOCOL.exists()
        else None,
        "stage23qa_feature_leakage_audit": rel(STAGE23QA_FEATURE_LEAKAGE)
        if STAGE23QA_FEATURE_LEAKAGE.exists()
        else None,
        "stage23qa_dtype_bool_numeric_audit": rel(STAGE23QA_DTYPE_BOOL_NUMERIC)
        if STAGE23QA_DTYPE_BOOL_NUMERIC.exists()
        else None,
        "stage23qa_topk_reproduction_audit": rel(STAGE23QA_TOPK_REPRODUCTION)
        if STAGE23QA_TOPK_REPRODUCTION.exists()
        else None,
        "stage23qa_counterpart_relation_audit": rel(STAGE23QA_COUNTERPART_RELATION)
        if STAGE23QA_COUNTERPART_RELATION.exists()
        else None,
        "stage23qa_policy_evidence_merge_audit": rel(STAGE23QA_POLICY_EVIDENCE_MERGE)
        if STAGE23QA_POLICY_EVIDENCE_MERGE.exists()
        else None,
        "stage23qa_substrate_integrity_audit": rel(STAGE23QA_AUDIT_MD)
        if STAGE23QA_AUDIT_MD.exists()
        else None,
        "stage22c_i2pnet_topm_label_materialization_report": rel(STAGE22C_REPORT)
        if STAGE22C_REPORT.exists()
        else None,
        "stage22c_i2pnet_topm_direct_metric_harm_manifest": rel(STAGE22C_MANIFEST)
        if STAGE22C_MANIFEST.exists()
        else None,
        "stage22c_i2pnet_topm_metric_harm": rel(STAGE22C_METRIC_HARM)
        if STAGE22C_METRIC_HARM.exists()
        else None,
        "stage22c_i2pnet_rank1_effect_labels": rel(STAGE22C_RANK1_LABELS)
        if STAGE22C_RANK1_LABELS.exists()
        else None,
        "stage22c_i2pnet_topm_effect_labels": rel(STAGE22C_I2PNET_TOPM_LABELS)
        if STAGE22C_I2PNET_TOPM_LABELS.exists()
        else None,
        "stage22c_label_availability_audit": rel(STAGE22C_LABEL_AUDIT)
        if STAGE22C_LABEL_AUDIT.exists()
        else None,
        "stage22c_topm_oracle_method_table": rel(STAGE22C_METHOD_TABLE)
        if STAGE22C_METHOD_TABLE.exists()
        else None,
        "stage22c_best_source_rank_oracle": rel(STAGE22C_BEST_SOURCE_RANK)
        if STAGE22C_BEST_SOURCE_RANK.exists()
        else None,
        "stage22c_source_rank_disagreement": rel(STAGE22C_SOURCE_RANK_DISAGREEMENT)
        if STAGE22C_SOURCE_RANK_DISAGREEMENT.exists()
        else None,
        "stage23c4_representation_bottleneck_report": rel(STAGE23C4_REPORT)
        if STAGE23C4_REPORT.exists()
        else None,
        "stage23c4_feature_space_neighbor_audit": rel(STAGE23C4_NEIGHBOR_AUDIT)
        if STAGE23C4_NEIGHBOR_AUDIT.exists()
        else None,
        "stage23c4_feature_family_separability": rel(STAGE23C4_SEPARABILITY)
        if STAGE23C4_SEPARABILITY.exists()
        else None,
        "stage23c4_c3_delta_autopsy": rel(STAGE23C4_C3_DELTA)
        if STAGE23C4_C3_DELTA.exists()
        else None,
        "stage23c4_stage10_anchor_vs_false_moat": rel(STAGE23C4_ANCHOR_FALSE_MOAT)
        if STAGE23C4_ANCHOR_FALSE_MOAT.exists()
        else None,
        "stage23c4_clean_prefix_upper_bound": rel(STAGE23C4_CLEAN_PREFIX_UPPER_BOUND)
        if STAGE23C4_CLEAN_PREFIX_UPPER_BOUND.exists()
        else None,
        "stage23c4_representation_bottleneck_audit": rel(STAGE23C4_AUDIT_MD)
        if STAGE23C4_AUDIT_MD.exists()
        else None,
        "stage23l_label_objective_sensitivity_report": rel(STAGE23L_REPORT)
        if STAGE23L_REPORT.exists()
        else None,
        "stage23l_label_objective_method_table": rel(STAGE23L_METHOD_TABLE)
        if STAGE23L_METHOD_TABLE.exists()
        else None,
        "stage23l_topk_objective_sensitivity": rel(STAGE23L_TOPK_SENSITIVITY)
        if STAGE23L_TOPK_SENSITIVITY.exists()
        else None,
        "stage23l_safe_vs_beneficial_prefix_audit": rel(STAGE23L_PREFIX_AUDIT)
        if STAGE23L_PREFIX_AUDIT.exists()
        else None,
        "stage23l_norisk_semantics_audit": rel(STAGE23L_NORISK_SEMANTICS)
        if STAGE23L_NORISK_SEMANTICS.exists()
        else None,
        "stage23l_label_objective_sensitivity_audit": rel(STAGE23L_AUDIT_MD)
        if STAGE23L_AUDIT_MD.exists()
        else None,
        "stage24_0_workspace_substrate_review_report": rel(STAGE24_0_REPORT)
        if STAGE24_0_REPORT.exists()
        else None,
        "stage24_0_candidate_alignment_audit": rel(STAGE24_0_CANDIDATE_ALIGNMENT)
        if STAGE24_0_CANDIDATE_ALIGNMENT.exists()
        else None,
        "stage24_0_label_source_audit": rel(STAGE24_0_LABEL_SOURCE)
        if STAGE24_0_LABEL_SOURCE.exists()
        else None,
        "stage24_0_execution_feature_leakage_audit": rel(STAGE24_0_FEATURE_LEAKAGE)
        if STAGE24_0_FEATURE_LEAKAGE.exists()
        else None,
        "stage24_0_split_integrity_audit": rel(STAGE24_0_SPLIT_INTEGRITY)
        if STAGE24_0_SPLIT_INTEGRITY.exists()
        else None,
        "stage24_0_remote_sync_gap_audit": rel(STAGE24_0_REMOTE_SYNC)
        if STAGE24_0_REMOTE_SYNC.exists()
        else None,
        "stage24a_observability_gap_report": rel(STAGE24A_REPORT)
        if STAGE24A_REPORT.exists()
        else None,
        "stage24a_pairwise_separability_table": rel(STAGE24A_PAIRWISE)
        if STAGE24A_PAIRWISE.exists()
        else None,
        "stage24a_topk_objective_gap": rel(STAGE24A_TOPK)
        if STAGE24A_TOPK.exists()
        else None,
        "stage24a_clean_prefix_by_task": rel(STAGE24A_CLEAN_PREFIX)
        if STAGE24A_CLEAN_PREFIX.exists()
        else None,
        "stage24a_split_gap_table": rel(STAGE24A_SPLIT_GAP)
        if STAGE24A_SPLIT_GAP.exists()
        else None,
        "stage24a_source_rank_observability": rel(STAGE24A_SOURCE_RANK)
        if STAGE24A_SOURCE_RANK.exists()
        else None,
        "stage24a_false_moat_reproduction": rel(STAGE24A_FALSE_MOAT)
        if STAGE24A_FALSE_MOAT.exists()
        else None,
        "stage24a_hard_boundary_pair_audit": rel(STAGE24A_HARD_BOUNDARY)
        if STAGE24A_HARD_BOUNDARY.exists()
        else None,
        "stage24a_observability_gap_audit": rel(STAGE24A_AUDIT_MD)
        if STAGE24A_AUDIT_MD.exists()
        else None,
        "stage24b_targeted_utility_evidence_report": rel(STAGE24B_REPORT)
        if STAGE24B_REPORT.exists()
        else None,
        "stage24b_support_realization_delta": rel(STAGE24B_SUPPORT_DELTA)
        if STAGE24B_SUPPORT_DELTA.exists()
        else None,
        "stage24b_noop_proxy_audit": rel(STAGE24B_NOOP_PROXY)
        if STAGE24B_NOOP_PROXY.exists()
        else None,
        "stage24b_temporal_utility_persistence": rel(STAGE24B_TEMPORAL)
        if STAGE24B_TEMPORAL.exists()
        else None,
        "stage24b_multicamera_causal_agreement": rel(STAGE24B_MULTICAMERA)
        if STAGE24B_MULTICAMERA.exists()
        else None,
        "stage24b_risk_utility_spatial_coupling": rel(STAGE24B_SPATIAL)
        if STAGE24B_SPATIAL.exists()
        else None,
        "stage24b_source_rank_contrast": rel(STAGE24B_SOURCE_RANK)
        if STAGE24B_SOURCE_RANK.exists()
        else None,
        "stage24b_false_moat_suppression_diagnostic": rel(STAGE24B_FALSE_MOAT)
        if STAGE24B_FALSE_MOAT.exists()
        else None,
        "stage24b_utility_evidence_audit": rel(STAGE24B_AUDIT_MD)
        if STAGE24B_AUDIT_MD.exists()
        else None,
        "stage24b2_source_rank_contrast_repair_report": rel(STAGE24B2_SOURCE_RANK_REPAIR)
        if STAGE24B2_SOURCE_RANK_REPAIR.exists()
        else None,
        "stage24b2_counterfactual_support_delta": rel(STAGE24B2_COUNTERFACTUAL_SUPPORT)
        if STAGE24B2_COUNTERFACTUAL_SUPPORT.exists()
        else None,
        "stage24b2_temporal_neighbor_persistence": rel(STAGE24B2_TEMPORAL_NEIGHBOR)
        if STAGE24B2_TEMPORAL_NEIGHBOR.exists()
        else None,
        "stage24b2_noop_mimic_density_audit": rel(STAGE24B2_NOOP_MIMIC)
        if STAGE24B2_NOOP_MIMIC.exists()
        else None,
        "stage24b2_safety_filtered_utility_topk": rel(STAGE24B2_SAFETY_FILTERED_TOPK)
        if STAGE24B2_SAFETY_FILTERED_TOPK.exists()
        else None,
        "stage24b2_go_nogo_report": rel(STAGE24B2_GO_NOGO)
        if STAGE24B2_GO_NOGO.exists()
        else None,
        "local_pair_workspace_readiness": rel(LOCAL_PAIR_WORKSPACE_READINESS)
        if LOCAL_PAIR_WORKSPACE_READINESS.exists()
        else None,
        "mathematical_claim_contract_audit": rel(MATHEMATICAL_CLAIM_CONTRACT_REPORT)
        if MATHEMATICAL_CLAIM_CONTRACT_REPORT.exists()
        else None,
        "current_stage": opening_state.get("current_stage"),
        "label_leakage_incident": {
            **incident_state,
            "incident": (
                rel(LABEL_LEAKAGE_INCIDENT)
                if LABEL_LEAKAGE_INCIDENT.exists()
                else None
            ),
        },
        "historical_invalidated_check_count": len(
            historical_invalidated_failures
        ),
        "historical_invalidated_checks": historical_invalidated_failures,
        "current_support_excludes_historical_invalidated_results": bool(
            incident_state["recognized"]
        ),
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
