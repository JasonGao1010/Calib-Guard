#!/usr/bin/env python3
"""Audit whether the workspace stays lean around the active route."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "workspace_hygiene_audit.json"

CORE_FILES = [
    "README.md",
    "task_plan.md",
    "state.md",
    "artifact_index.md",
    "worklog.md",
]

ALLOWED_ROOT_ENTRIES = {
    ".agents",
    ".codex",
    ".git",
    ".gitignore",
    ".pytest_cache",
    ".venvs",
    ".vscode",
    "AGENTS.md",
    "README.md",
    "artifact_index.md",
    "calibguard",
    "external",
    "outputs",
    "paper",
    "pytest.ini",
    "recovery",
    "reports",
    "scripts",
    "state.md",
    "task_plan.md",
    "tests",
    "worklog.md",
}

REQUIRED_GITIGNORE_ENTRIES = [
    ".venvs/",
    ".vscode/",
    "__pycache__/",
    ".pytest_cache/",
    "*.py[cod]",
    "*.bak",
    "*.log",
    "outputs/",
    "external/",
    "reports/build/",
    "*.aux",
    "*.fls",
    "*.fdb_latexmk",
    "*.out",
    "*.toc",
]

REQUIRED_REPORTS = [
    "reports/advisor_topic_report.tex",
    "reports/advisor_topic_report.pdf",
]

CANONICAL_OUTPUTS = [
    "outputs/opening_readiness.json",
    "outputs/reproduction_gate_readiness.json",
    "outputs/workspace_consistency_audit.json",
    "outputs/local_pair_workspace_readiness.json",
    "outputs/workspace_data_governance_audit.json",
    "outputs/state_only_language_audit.json",
    "outputs/nuscenes_trainval_80gb_feasibility.json",
    "outputs/nuscenes_10sweep_blob_requirement_audit.json",
    "outputs/nuscenes_upstream_sota_reproduction.json",
    "outputs/bevcalib_nuscenes_official_eval_smoke.json",
    "outputs/bevcalib_nuscenes_official_eval_full_b1_seed20260606.json",
    "outputs/bevcalib_nuscenes_paper_reproduction_comparison.json",
    "outputs/i2pnet_nuscenes_split_report.json",
    "outputs/nuscenes_downstream_sota_reproduction.json",
    "outputs/nuscenes_bevfusion_metric_harm_audit.json",
    "outputs/nuscenes_direct_pairing_no_calibguard_summary.json",
    "outputs/stage4_freeze_audit.json",
    "outputs/stage5_freeze_audit.json",
    "outputs/stage6_prewriteback_boundary_audit.json",
    "outputs/stage0_7_cleanliness_audit.json",
    "outputs/stage7_semantic_regions_freeze_audit.json",
    "outputs/stage8_temporal_window_freeze_audit.json",
    "outputs/stage8_cleanliness_audit.json",
    "outputs/stage5_risk_optimal_effect_labels.jsonl",
    "outputs/stage5_risk_optimal_effect_labels_report.json",
    "outputs/temporal_window_readiness.json",
    "outputs/semantic_model_cache_readiness.json",
    "outputs/semantic_segmentation_quality_audit.json",
    "outputs/semantic_segmentation_quality_audit_ordinary_256.json",
    "outputs/stage9_paired_semantic_temporal_fusion_smoke.jsonl",
    "outputs/stage9_paired_semantic_temporal_fusion_smoke_report.json",
    "outputs/stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl",
    "outputs/stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json",
    "outputs/stage9_paired_semantic_temporal_fusion_ordinary_2048_w5.jsonl",
    "outputs/stage9_paired_semantic_temporal_fusion_ordinary_2048_w5_report.json",
    "outputs/stage9_paired_semantic_temporal_fusion_ordinary_2048_w7.jsonl",
    "outputs/stage9_paired_semantic_temporal_fusion_ordinary_2048_w7_report.json",
    "outputs/stage9_paired_semantic_temporal_fusion_audit.json",
    "outputs/stage9_beneficial_rescue_signal_audit.json",
    "outputs/stage9_score_compression_observable_beneficial_audit.json",
    "outputs/stage9_repaired_positive_interface_freeze_audit.json",
    "outputs/stage9_longer_window_temporal_accumulation_audit.json",
    "outputs/stage9_rwise_evidence_alignment_audit.json",
    "outputs/stage9_v3_r_aware_geometric_evidence_feasibility_audit.json",
    "outputs/stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl",
    "outputs/stage9_v3_raw_geometric_evidence_ordinary_2048_report.json",
    "outputs/stage9_v3_raw_geometric_evidence_audit.json",
    "outputs/stage9_v3_raw_geometric_positive_cluster_inspection.json",
    "outputs/stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl",
    "outputs/stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048_report.json",
    "outputs/stage9_v4_multisweep_3d_occupancy_evidence_audit.json",
    "outputs/stage9_v4_3d_positive_cluster_inspection.json",
    "outputs/stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl",
    "outputs/stage9_v5_full_sensor_feature_cache_ordinary_2048_report.json",
    "outputs/stage9_v5_full_sensor_pairwise_evidence_audit.json",
    "outputs/stage9_v5_full_sensor_positive_cluster_inspection.json",
    "outputs/stage9_v5_full_sensor_harmful_leakage_inspection.json",
    "outputs/stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl",
    "outputs/stage9_v5_1_local_alignment_feature_cache_ordinary_2048_report.json",
    "outputs/stage9_v5_1_local_alignment_and_harm_suppression_audit.json",
    "outputs/stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl",
    "outputs/stage9_v5_2_dense_correspondence_tokens_ordinary_2048_report.json",
    "outputs/stage9_v5_2_dense_correspondence_alignment_audit.json",
    "outputs/stage9_v5_2_harmful_leakage_replay.json",
    "outputs/stage9_v5_2_safe_dense_gate_audit.json",
    "outputs/stage9_v5_2_dense_compression_loss_inspection.json",
    "outputs/stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl",
    "outputs/stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json",
    "outputs/stage9_v5_3_topk_risk_veto_aggregator_audit.json",
    "outputs/stage9_v5_3_positive_cluster_aggregator_audit.json",
    "outputs/stage9_v5_3_gate_failure_modes_inspection.json",
    "outputs/stage9_v5_4_safe_positive_token_scoring_audit.json",
    "outputs/stage9_v5_4_rwise_token_alignment_inspection.json",
    "outputs/stage9_v5_4_veto_preserving_gate_audit.json",
    "outputs/stage9_v5_5_beneficial_visibility_attribution.json",
    "outputs/stage9_v5_5_front_vs_bev_visibility_gap.json",
    "outputs/stage9_v5_5_multicam_candidate_visibility_probe.json",
    "outputs/stage9_v6_multicam_semantic_cache_probe.jsonl",
    "outputs/stage9_v6_multicam_semantic_cache_probe_report.json",
    "outputs/stage9_v6_multicam_semantic_cache_quality_audit.json",
    "outputs/stage9_v6_visibility_guided_dense_correspondence_probe.jsonl",
    "outputs/stage9_v6_visibility_guided_dense_correspondence_probe_audit.json",
    "outputs/stage9_v6_multicam_gate_contamination_inspection.json",
    "outputs/stage9_v6_camera_agreement_and_density_normalization_audit.json",
    "outputs/stage9_v6_camerawise_risk_veto_audit.json",
    "outputs/stage9_v6_1_base_candidate_table.json",
    "outputs/stage9_v6_1_camera_wise_risk_tail_table.json",
    "outputs/stage9_v6_1_camera_wise_risk_tail_audit.json",
    "outputs/stage9_v6_1_density_agreement_positive_table.json",
    "outputs/stage9_v6_1_density_agreement_positive_audit.json",
    "outputs/stage9_v6_1_gate_threshold_scan.json",
    "outputs/stage9_v6_1_gate_threshold_scan_summary.json",
    "outputs/stage9_v6_1_top_contamination_replay.json",
    "outputs/stage9_v6_1_beneficial_preservation_replay.json",
    "outputs/stage9_v6_1_three_bucket_decision_probe.json",
    "outputs/stage9_v6_1_rwise_evidence_semantics_audit.json",
    "outputs/stage9_v6_1_veto_preserving_multicam_gate_report.json",
    "outputs/stage9_v6_1_remaining_harmful_autopsy.json",
    "outputs/stage9_v6_1_norisk_accept_decomposition.json",
    "outputs/stage9_v6_1_strict_safe_gate_f_audit.json",
    "outputs/stage9_v6_1_threshold_stability_audit.json",
    "outputs/stage9_v6_1_risktail_shuffle_control.json",
    "outputs/stage9_v6_1_camera_identity_control.json",
    "outputs/stage9_v6_1_bootstrap_uncertainty.json",
    "outputs/stage9_v6_1_plus_cvpr_robustness_report.json",
    "outputs/stage10_small_scope_v6_decision_table.json",
    "outputs/stage10_small_scope_v6_decision_audit.json",
    "outputs/stage10_small_scope_v6_threshold_retention_audit.json",
    "outputs/stage10_small_scope_v6_failure_boundary_audit.json",
    "outputs/stage10_small_scope_v6_report.json",
    "outputs/stage10_small_scope_accept_bucket_profile.json",
    "outputs/stage10_small_scope_defer_bucket_decomposition.json",
    "outputs/stage10_small_scope_reject_diagnostic_autopsy.json",
    "outputs/stage10_small_scope_threshold_retention_detail.json",
    "outputs/stage10_small_scope_rwise_norisk_interpretation.json",
    "outputs/stage10_small_scope_summary_table.json",
    "outputs/stage10_small_scope_v6_prototype_analysis_report.json",
    "outputs/stage10_1_ordinary_1950_multicam_semantic_cache.jsonl",
    "outputs/stage10_1_ordinary_1950_multicam_semantic_cache_report.json",
    "outputs/stage10_1_ordinary_1950_multicam_semantic_cache_quality_audit.json",
    "outputs/stage10_1_ordinary_1950_visibility_guided_probe.jsonl",
    "outputs/stage10_1_ordinary_1950_visibility_guided_probe_audit.json",
    "outputs/stage10_1_ordinary_1950_decision_table.json",
    "outputs/stage10_1_ordinary_1950_decision_audit.json",
    "outputs/stage10_1_ordinary_1950_coverage_decomposition.json",
    "outputs/stage10_1_ordinary_1950_threshold_sensitivity.json",
    "outputs/stage10_1_ordinary_1950_ablation_controls.json",
    "outputs/stage10_1_ordinary_1950_bootstrap_uncertainty.json",
    "outputs/stage10_1_ordinary_1950_multicam_expansion_report.json",
    "outputs/stage10_2_harmful_accept_autopsy.json",
    "outputs/stage10_2_no_risk_accept_decomposition.json",
    "outputs/stage10_2_small_vs_ordinary_shift_audit.json",
    "outputs/stage10_2_gate_f_component_failure_audit.json",
    "outputs/stage10_2_design_status.json",
    "outputs/stage10_3_risk_tail_veto_rewrite_audit.json",
    "outputs/stage10_3_secondary_risk_defer_audit.json",
    "outputs/stage10_3_r_aware_accept_split_audit.json",
    "outputs/stage10_3_ordinary_decision_rewrite_report.json",
    "outputs/stage10_4_secondary_risk_signal_audit.json",
    "outputs/stage10_4_narrow_captured_risk_veto_audit.json",
    "outputs/stage10_4_prewriteback_rule_scan.json",
    "outputs/stage10_4_ordinary_1950_prewriteback_decision_table.json",
    "outputs/stage10_4_prewriteback_rule_report.json",
    "outputs/stage10_5_residual_harmful_autopsy.json",
    "outputs/stage10_5_residual_no_risk_decomposition.json",
    "outputs/stage10_5_v6_preservation_loss_audit.json",
    "outputs/stage10_5_rule_refinement_status.json",
    "outputs/stage10_6_quality_split_and_targeted_veto_report.json",
    "outputs/stage10_7_quality_bucket_prewriteback_trigger_audit.json",
    "outputs/stage10_8_final_policy_table_freeze_report.json",
    "outputs/stage10_9_controlled_wider_validation_report.json",
    "outputs/stage10_9_low_disk_validation_run_report.json",
    "outputs/stage10_10_paper_table_and_defer_cost_report.json",
    "outputs/stage10_11_full_run_readiness.json",
    "outputs/stage10_12_full_68298_stage9_v2_report.json",
    "outputs/stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json",
    "outputs/stage10_12_full_68298_multicam_semantic_cache_report.json",
    "outputs/stage10_12_full_68298_multicam_semantic_cache_quality_audit.json",
    "outputs/stage10_12_full_68298_visibility_guided_probe_audit.json",
    "outputs/stage10_12_full_68298_frozen_transfer_report.json",
    "outputs/stage10_12_full_68298_final_audit_summary.json",
    "outputs/stage10_12_full_68298_low_disk_run_report.json",
    "outputs/stage10_13_full_defer_taxonomy_report.json",
    "outputs/stage10_13_full_defer_taxonomy_table.csv",
    "outputs/stage10_13_low_risk_recovery_candidates.csv",
    "outputs/stage10_13_full_defer_taxonomy_audit.md",
    "outputs/stage10_14_recovery_pool_autopsy_report.json",
    "outputs/stage10_14_recovery_pool_feature_contrast.csv",
    "outputs/stage10_14_harmful_recovery_pool_autopsy.csv",
    "outputs/stage10_14_no_risk_rwise_decomposition.csv",
    "outputs/stage10_14_candidate_recovery_evidence_rules.csv",
    "outputs/stage10_14_recovery_evidence_audit.md",
    "outputs/stage10_15a_evidence_design_report.json",
    "outputs/stage10_15a_secondary_risk_proxy_audit.csv",
    "outputs/stage10_15a_front_tail_override_audit.csv",
    "outputs/stage10_15a_beneficial_preservation_audit.csv",
    "outputs/stage10_15a_candidate_subspace_scan.csv",
    "outputs/stage10_15a_evidence_design_audit.md",
    "outputs/stage12_1_risk_coverage_curves.json",
    "outputs/stage12_1_risk_coverage_curves.csv",
    "outputs/stage12_1_risk_coverage_curves.md",
    "outputs/stage12_2_method_formalization_report.json",
    "outputs/stage12_2_method_formalization_table.csv",
    "outputs/stage12_2_method_contract.md",
    "outputs/stage12_3_i2pnet_transfer_report.json",
    "outputs/stage12_3_i2pnet_transfer_table.csv",
    "outputs/stage12_3_i2pnet_transfer_audit.md",
    "outputs/stage12_4_second_downstream_preflight.json",
    "outputs/stage12_4_second_downstream_preflight_table.csv",
    "outputs/stage12_4_second_downstream_preflight_audit.md",
    "outputs/stage12_5_statistical_reliability_report.json",
    "outputs/stage12_5_statistical_reliability_table.csv",
    "outputs/stage12_5_statistical_reliability_audit.md",
    "outputs/stage12_6_cvpr_enhancement_package_report.json",
    "outputs/stage12_6_claim_evidence_map.csv",
    "outputs/stage12_6_cvpr_results_addendum.md",
    "outputs/stage12_6_method_overview.svg",
    "outputs/stage18a_cvpr_closure_report.json",
    "outputs/stage18a_safety_basin_stability_report.json",
    "outputs/stage18a_safety_recall_pareto.csv",
    "outputs/stage18a_boundary_stress_curve.csv",
    "outputs/stage18a_recovery_decomposition_curve.csv",
    "outputs/stage18a_cvpr_closure_audit.md",
    "outputs/stage18b_cvpr_reviewer_risk_reduction_report.json",
    "outputs/stage18b_cross_distribution_stability.csv",
    "outputs/stage18b_minimal_sufficiency_ablation.csv",
    "outputs/stage18b_strong_learning_baselines.csv",
    "outputs/stage18b_confidence_calibration_curve.csv",
    "outputs/stage18b_confidence_calibration_summary.csv",
    "outputs/stage18b_accept_confidence_histogram.csv",
    "outputs/stage18b_boundary_hardness_curve.csv",
    "outputs/stage18b_basin_geometry_projection.csv",
    "outputs/stage18b_basin_geometry_summary.csv",
    "outputs/stage18b_cvpr_reviewer_risk_reduction_audit.md",
    "outputs/stage10_19_final_locked_full_audit_report.json",
    "outputs/stage10_19_final_locked_method_table.csv",
    "outputs/stage10_19_final_locked_candidate_audit.jsonl",
    "outputs/stage10_20_accepted_update_nontriviality_report.json",
    "outputs/stage10_20_accepted_update_metrics.csv",
    "outputs/stage10_21_finite_sample_reliability_report.json",
    "outputs/stage10_21_scene_bootstrap.csv",
    "outputs/stage10_21_leave_one_scene_out.csv",
    "outputs/stage10_21_stratified_upper_bounds.csv",
    "outputs/stage10_22_certificate_ablation_report.json",
    "outputs/stage10_22_certificate_ablation_final_table.csv",
    "outputs/stage10_23_defer_boundary_report.json",
    "outputs/stage10_23_bucket_label_composition.csv",
    "outputs/stage10_23_nearest_neighbor_ambiguity.csv",
    "outputs/stage10_23_promotion_contamination_curve.csv",
    "outputs/stage10_24_qualitative_case_manifest.json",
    "outputs/stage10_24_case_metadata.csv",
    "outputs/stage10_24_case_panels.jsonl",
    "outputs/stage10_25_paper_facing_closure_report.json",
    "outputs/stage10_25_claim_consistency_scan.csv",
    "outputs/stage10_25_main_table_figure_inventory.csv",
    "outputs/stage18c_generalization_closure_report.json",
    "outputs/stage18d_simulated_update_selection_report.json",
    "outputs/stage18d_unified_io_contract_report.json",
    "outputs/stage18e_multi_upstream_generalization_report.json",
    "outputs/stage18f_i2pnet_natural_transfer_report.json",
    "outputs/stage18g_universal_common_input_protocol_report.json",
    "outputs/stage18h_i2pnet_natural_effect_label_report.json",
    "outputs/stage18h_i2pnet_natural_effect_labels.csv",
    "outputs/stage18i_i2pnet_natural_transfer_report.json",
    "outputs/stage18i_i2pnet_natural_frozen_policy_audit.csv",
    "outputs/stage20b_second_downstream_screening_report.json",
    "outputs/stage20b_downstream_ladder.csv",
    "outputs/stage20c0_pointpainting_detector_consumer_report.json",
    "outputs/stage21a_certificate_compiler_report.json",
    "outputs/stage21b_token_evidence_head_report.json",
    "outputs/stage21c_clause_veto_induction_report.json",
    "outputs/stage21d_evidence_utilization_report.json",
    "outputs/stage21e_bounded_fullres_fullpoint_report.json",
    "outputs/stage22a_full_data_to_downstream_contract_report.json",
    "outputs/stage22a_candidate_bank_contract.csv",
    "outputs/stage22a_downstream_packet_contract.json",
    "outputs/stage22b_candidate_bank_oracle_report.json",
    "outputs/stage22b_oracle_method_table.csv",
    "outputs/stage22b_label_availability_audit.csv",
    "outputs/stage22c_i2pnet_topm_label_materialization_report.json",
    "outputs/stage22c_i2pnet_topm_direct_metric_harm_manifest.jsonl",
    "outputs/stage22c_i2pnet_topm_bevfusion_metric_harm_10sweep.jsonl",
    "outputs/stage22c_i2pnet_rank1_effect_labels.csv",
    "outputs/stage22c_i2pnet_topm_effect_labels.csv",
    "outputs/stage22c_label_availability_audit.csv",
    "outputs/stage22c_topm_oracle_method_table.csv",
    "outputs/stage22c_best_source_rank_oracle.csv",
    "outputs/stage22c_source_rank_disagreement.csv",
    "outputs/stage23c_rank0_moat_ranker_report.json",
    "outputs/stage23c_rank0_moat_scores.csv",
    "outputs/stage23c_rank0_source_arbitration.csv",
    "outputs/stage23c_rank0_topk_audit.csv",
    "outputs/stage23c_rank0_calibration_threshold_audit.csv",
    "outputs/stage23c_hard_pair_score_audit.csv",
    "outputs/stage23c_hard_triplet_score_audit.csv",
    "outputs/stage23c_uncertainty_suppression_audit.csv",
    "outputs/stage23c2_no_risk_contamination_report.json",
    "outputs/stage23c2_heldout_no_risk_autopsy.csv",
    "outputs/stage23c2_beneficial_vs_norisk_feature_contrast.csv",
    "outputs/stage23c2_false_moat_reason_table.csv",
    "outputs/stage23c2_split_score_distribution.csv",
    "outputs/stage23c2_no_risk_contamination_audit.md",
    "outputs/stage23c3_split_stability_report.json",
    "outputs/stage23c3_no_gain_head_scores.csv",
    "outputs/stage23c3_split_stable_arbitration.csv",
    "outputs/stage23c3_clean_prefix_audit.csv",
    "outputs/stage23c3_norisk_suppression_audit.csv",
    "outputs/stage23c3_hard_pair_triplet_audit.csv",
    "outputs/stage23c3_split_stability_audit.md",
    "outputs/readme_visualization_integrity_audit.json",
]

RETIRED_OUTPUT_PATTERNS = [
    "*point_reliability*",
    "*positive_gain*",
    "*semantic_weight*",
    "*ratiofix*",
    "*semantic_only*",
    "*ordinary_4096*",
    "*debug4*",
    "*target_semantic_temporal_evidence*",
    "*target_semantic_temporal_safety*",
    "*target_semantic_temporal_pairwise*",
    "*pre_stage10*",
    "*stage10_trihead*",
]

RETIRED_SCRIPT_NAMES = {
    "compare_stage9_gain_variants.py",
    "diagnose_stage9_positive_gain_transfer.py",
    "run_depth_anything_v2_smoke.py",
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def iter_files(path: Path) -> Iterable[Path]:
    if not path.exists():
        return []
    if path.is_file():
        return [path]
    return (item for item in path.rglob("*") if item.is_file())


def tree_stats(path: Path) -> dict[str, int | str | bool]:
    files = list(iter_files(path))
    return {
        "path": rel(path) if path.exists() else str(path),
        "exists": path.exists(),
        "file_count": len(files),
        "size_bytes": sum(item.stat().st_size for item in files),
    }


def valid_json_or_jsonl(path: Path) -> bool:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    json.loads(line)
        return True
    if path.suffix in {".csv", ".md", ".svg", ".txt"}:
        return path.stat().st_size > 0
    json.loads(path.read_text(encoding="utf-8"))
    return True


def main() -> None:
    gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    missing_gitignore_entries = [
        entry for entry in REQUIRED_GITIGNORE_ENTRIES
        if entry not in gitignore_text
    ]

    missing_core_files = [
        path for path in CORE_FILES
        if not (ROOT / path).exists() or (ROOT / path).stat().st_size == 0
    ]
    missing_reports = [
        path for path in REQUIRED_REPORTS
        if not (ROOT / path).exists() or (ROOT / path).stat().st_size == 0
    ]
    unexpected_root_entries = [
        item.name for item in ROOT.iterdir()
        if item.name not in ALLOWED_ROOT_ENTRIES
    ]

    canonical_output_status: dict[str, dict[str, object]] = {}
    invalid_outputs: list[str] = []
    missing_canonical_outputs: list[str] = []
    for item in CANONICAL_OUTPUTS:
        path = ROOT / item
        status = {"exists": path.exists(), "valid_json": False}
        if not path.exists():
            missing_canonical_outputs.append(item)
        if path.exists():
            try:
                status["valid_json"] = valid_json_or_jsonl(path)
            except (json.JSONDecodeError, OSError) as exc:
                status["error"] = str(exc)
                invalid_outputs.append(item)
        canonical_output_status[item] = status

    generated_dirs = [
        ROOT / "outputs",
        ROOT / "external",
        ROOT / "scripts" / "__pycache__",
        ROOT / "calibguard" / "__pycache__",
        ROOT / "calibguard" / "prewriteback" / "__pycache__",
    ]
    cleanup_candidates = [
        rel(path) for path in generated_dirs
        if path.exists() and (path.name == "__pycache__" or path.name in {".vscode"})
    ]
    output_chunk_dirs = [
        rel(path) for path in (ROOT / "outputs").glob("*chunks")
        if path.is_dir()
    ]
    output_backup_or_log_files = [
        rel(path)
        for path in (ROOT / "outputs").glob("*")
        if path.is_file() and path.suffix in {".bak", ".log", ".tmp"}
    ]
    retired_output_files = sorted(
        {
            rel(path)
            for pattern in RETIRED_OUTPUT_PATTERNS
            for path in (ROOT / "outputs").glob(pattern)
            if path.is_file()
        }
    )
    retired_output_dirs = sorted(
        {
            rel(path)
            for pattern in RETIRED_OUTPUT_PATTERNS
            for path in (ROOT / "outputs").glob(pattern)
            if path.is_dir()
        }
    )
    retired_scripts = sorted(
        rel(ROOT / "scripts" / name)
        for name in RETIRED_SCRIPT_NAMES
        if (ROOT / "scripts" / name).exists()
    )

    failures: list[str] = []
    failures.extend(f"missing gitignore entry: {entry}" for entry in missing_gitignore_entries)
    failures.extend(f"missing core file: {path}" for path in missing_core_files)
    failures.extend(f"missing required report: {path}" for path in missing_reports)
    failures.extend(f"unexpected root entry: {path}" for path in unexpected_root_entries)
    failures.extend(f"missing canonical current-route output: {path}" for path in missing_canonical_outputs)
    failures.extend(f"invalid canonical output: {path}" for path in invalid_outputs)
    failures.extend(f"retired weak-method output still present: {path}" for path in retired_output_files)
    failures.extend(f"retired weak-method output dir still present: {path}" for path in retired_output_dirs)
    failures.extend(f"retired weak-method script still present: {path}" for path in retired_scripts)

    result = {
        "schema_version": "calibguard.workspace_hygiene.v1",
        "ready": not failures,
        "core_files": CORE_FILES,
        "missing_core_files": missing_core_files,
        "required_reports": REQUIRED_REPORTS,
        "missing_reports": missing_reports,
        "gitignore_required_entries": REQUIRED_GITIGNORE_ENTRIES,
        "missing_gitignore_entries": missing_gitignore_entries,
        "unexpected_root_entries": unexpected_root_entries,
        "canonical_outputs": canonical_output_status,
        "missing_canonical_outputs": missing_canonical_outputs,
        "generated_tree_stats": [tree_stats(path) for path in generated_dirs],
        "output_root_file_count": len([path for path in (ROOT / "outputs").glob("*") if path.is_file()]),
        "output_chunk_dirs": output_chunk_dirs,
        "output_backup_or_log_files": output_backup_or_log_files,
        "retired_output_files": retired_output_files,
        "retired_output_dirs": retired_output_dirs,
        "retired_scripts": retired_scripts,
        "nonblocking_cleanup_candidates": cleanup_candidates,
        "cleanup_policy": "generated caches are ignored by git and can be removed later, but they are not evidence blockers",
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
