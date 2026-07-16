#!/usr/bin/env python3
"""Bounded, machine-checkable claim contract for the current CalibGuard state.

This script does not claim global correctness of the research problem. It checks
finite propositions over the current local artifacts: counts, route state,
claim boundaries, blocked generalization status, side-route non-merge guarantees,
and active-doc overclaim wording.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.historical_invalidation import (  # noqa: E402
    classify_label_leakage_incident,
    is_invalidated_artifact_reference,
    is_invalidated_obligation,
)


OUTPUTS = ROOT / "outputs"
REPORT = OUTPUTS / "mathematical_claim_contract_audit.json"
LABEL_LEAKAGE_INCIDENT = OUTPUTS / "aaai_p3_label_leakage_incident.json"

ACTIVE_DOCS = [
    ROOT / "README.md",
    ROOT / "state.md",
    ROOT / "artifact_index.md",
    ROOT / "worklog.md",
]

OPENING_READINESS = OUTPUTS / "opening_readiness.json"
LOCAL_PAIR_READINESS = OUTPUTS / "local_pair_workspace_readiness.json"
REPRODUCTION_READINESS = OUTPUTS / "reproduction_gate_readiness.json"
WORKSPACE_CONSISTENCY = OUTPUTS / "workspace_consistency_audit.json"
STAGE6_BOUNDARY = OUTPUTS / "stage6_prewriteback_boundary_audit.json"
STAGE10_12_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE10_12_SUMMARY = OUTPUTS / "stage10_12_full_68298_final_audit_summary.json"
STAGE12_6_PACKAGE = OUTPUTS / "stage12_6_cvpr_enhancement_package_report.json"
STAGE13_ADDENDUM = OUTPUTS / "stage13_generalization_addendum_report.json"
STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
STAGE13_I2PNET_TRANSFER = OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"
STAGE13_5_BASELINE = OUTPUTS / "stage13_5_calibguard_rule_baseline_freeze_report.json"
STAGE15_EXTENSION = OUTPUTS / "stage15_ssl_baseline_preserving_extension_report.json"
STAGE16_FINAL = OUTPUTS / "stage16_final_audit_report.json"
STAGE16_2_FREEDOM = OUTPUTS / "stage16_2_freedom_identifiability_report.json"
STAGE15_TOPK_TABLE = OUTPUTS / "stage15_ssl_topk_extension_audit.csv"
STAGE16_EXPANSION_CURVE = OUTPUTS / "stage16_rule_complement_expansion_curve.csv"
STAGE16_2_EXPANSION_CURVE = OUTPUTS / "stage16_2_freedom_expansion_curve.csv"
STAGE17_ACCEPTANCE_FIELD = OUTPUTS / "stage17_acceptance_field_report.json"
STAGE17_ABLATION = OUTPUTS / "stage17_acceptance_field_ablation.csv"
STAGE18A_CVPR_CLOSURE = OUTPUTS / "stage18a_cvpr_closure_report.json"
STAGE18A_SAFETY_BASIN = OUTPUTS / "stage18a_safety_basin_stability_report.json"
STAGE18A_PARETO = OUTPUTS / "stage18a_safety_recall_pareto.csv"
STAGE18A_BOUNDARY = OUTPUTS / "stage18a_boundary_stress_curve.csv"
STAGE18A_RECOVERY = OUTPUTS / "stage18a_recovery_decomposition_curve.csv"
STAGE18B_REVIEWER_RISK = OUTPUTS / "stage18b_cvpr_reviewer_risk_reduction_report.json"
STAGE18B_CROSS_DISTRIBUTION = OUTPUTS / "stage18b_cross_distribution_stability.csv"
STAGE18B_MINIMAL_SUFFICIENCY = OUTPUTS / "stage18b_minimal_sufficiency_ablation.csv"
STAGE18B_STRONG_LEARNING = OUTPUTS / "stage18b_strong_learning_baselines.csv"
STAGE18B_CALIBRATION = OUTPUTS / "stage18b_confidence_calibration_summary.csv"
STAGE18B_BOUNDARY = OUTPUTS / "stage18b_boundary_hardness_curve.csv"
STAGE18B_GEOMETRY = OUTPUTS / "stage18b_basin_geometry_summary.csv"
STAGE18C_GENERALIZATION = OUTPUTS / "stage18c_generalization_closure_report.json"
STAGE18C_DOWNSTREAM2 = OUTPUTS / "stage18c_downstream2_report.json"
STAGE18C_I2PNET_TRANSFER = OUTPUTS / "stage18c_i2pnet_transfer_report.json"
STAGE18C_MV2D_CONTRACT = OUTPUTS / "stage18c_mv2d_calibration_contract.csv"
STAGE18C_MV2D_SMOKE = OUTPUTS / "stage18c_mv2d_extrinsic_sensitivity_smoke.csv"
STAGE18C_DOWNSTREAM2_NOISE = OUTPUTS / "stage18c_downstream2_metric_noise_floor.csv"
STAGE18C_DOWNSTREAM2_MANIFEST = OUTPUTS / "stage18c_downstream2_candidate_manifest.csv"
STAGE18C_DOWNSTREAM2_LABELS = OUTPUTS / "stage18c_downstream2_effect_labels.csv"
STAGE18C_DOWNSTREAM2_AUDIT = OUTPUTS / "stage18c_downstream2_transfer_audit.csv"
STAGE18C_I2PNET_CONTRACT = OUTPUTS / "stage18c_i2pnet_candidate_contract.csv"
STAGE18C_I2PNET_COMPATIBLE = OUTPUTS / "stage18c_i2pnet_compatible_subset_manifest.csv"
STAGE18C_AUDIT_MD = OUTPUTS / "stage18c_generalization_closure_audit.md"
STAGE18D_SIMULATED_UPDATE = OUTPUTS / "stage18d_simulated_update_selection_report.json"
STAGE18D_I2PNET_REPORT = OUTPUTS / "stage18d_i2pnet_sim_transfer_report.json"
STAGE18D_GTPERTURB_REPORT = OUTPUTS / "stage18d_gtperturb_transfer_report.json"
STAGE18D_I2PNET_CONTRACT = OUTPUTS / "stage18d_i2pnet_sim_candidate_contract.csv"
STAGE18D_I2PNET_BINS = OUTPUTS / "stage18d_i2pnet_sim_magnitude_bins.csv"
STAGE18D_I2PNET_POLICY = OUTPUTS / "stage18d_i2pnet_sim_policy_audit.csv"
STAGE18D_GTPERTURB_MANIFEST = OUTPUTS / "stage18d_gtperturb_candidate_manifest.csv"
STAGE18D_GTPERTURB_LABELS = OUTPUTS / "stage18d_gtperturb_effect_labels.csv"
STAGE18D_GTPERTURB_POLICY = OUTPUTS / "stage18d_gtperturb_policy_audit.csv"
STAGE18D_GTPERTURB_BINS = OUTPUTS / "stage18d_gtperturb_magnitude_bins.csv"
STAGE18D_UNIFIED_AUDIT = OUTPUTS / "stage18d_unified_natural_simulated_audit.csv"
STAGE18E_MULTI_UPSTREAM = OUTPUTS / "stage18e_multi_upstream_generalization_report.json"
STAGE18E_MULTI_UPSTREAM_CONTRACT = OUTPUTS / "stage18e_multi_upstream_contract_audit.csv"
STAGE18E_MULTI_UPSTREAM_LADDER = OUTPUTS / "stage18e_multi_upstream_generalization_ladder.csv"
STAGE18E_MULTI_UPSTREAM_SMOKE = OUTPUTS / "stage18e_multi_upstream_manifest_smoke.jsonl"
STAGE18F_I2PNET_NATURAL = OUTPUTS / "stage18f_i2pnet_natural_transfer_report.json"
STAGE18F_I2PNET_NATURAL_CONTRACT = OUTPUTS / "stage18f_i2pnet_natural_contract_audit.csv"
STAGE18F_I2PNET_NATURAL_COMPATIBLE = OUTPUTS / "stage18f_i2pnet_natural_compatible_subset_manifest.csv"
STAGE18G_UNIVERSAL_POOL = OUTPUTS / "stage18g_universal_common_input_protocol_report.json"
STAGE18G_UNIVERSAL_POOL_MANIFEST = OUTPUTS / "stage18g_universal_upstream_pool_manifest.csv"
STAGE18G_COVERAGE_AUDIT = OUTPUTS / "stage18g_upstream_pool_coverage_audit.csv"
STAGE18G_MISSING_SAMPLES = OUTPUTS / "stage18g_upstream_pool_missing_samples.csv"
STAGE18G_COMMON_INPUT_CANDIDATES = OUTPUTS / "stage18g_common_input_candidate_manifest.csv"
STAGE18H_I2PNET_NATURAL = OUTPUTS / "stage18h_i2pnet_natural_effect_label_report.json"
STAGE18H_I2PNET_NATURAL_MANIFEST = OUTPUTS / "stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl"
STAGE18H_I2PNET_NATURAL_METRIC_HARM = OUTPUTS / "stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl"
STAGE18H_I2PNET_NATURAL_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT = OUTPUTS / "stage18h_i2pnet_natural_direct_writeback_audit.csv"
STAGE18H_I2PNET_NATURAL_BINS = OUTPUTS / "stage18h_i2pnet_natural_magnitude_bins.csv"
STAGE18H_I2PNET_NATURAL_COMPATIBLE = OUTPUTS / "stage18h_i2pnet_natural_compatible_subset_diagnostic.csv"
STAGE18H_I2PNET_NATURAL_AUDIT_MD = OUTPUTS / "stage18h_i2pnet_natural_effect_label_audit.md"
STAGE18I_I2PNET_NATURAL = OUTPUTS / "stage18i_i2pnet_natural_transfer_report.json"
STAGE18I_I2PNET_NATURAL_RUN = OUTPUTS / "stage18i_i2pnet_natural_run_report.json"
STAGE18I_I2PNET_NATURAL_RAW = OUTPUTS / "stage18i_i2pnet_natural_policy_transfer_raw_report.json"
STAGE18I_I2PNET_NATURAL_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE18I_I2PNET_NATURAL_AUDIT = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_audit.csv"
STAGE18I_I2PNET_NATURAL_BUCKETS = OUTPUTS / "stage18i_i2pnet_natural_bucket_composition.csv"
STAGE18I_I2PNET_NATURAL_MAGNITUDE = OUTPUTS / "stage18i_i2pnet_natural_magnitude_evidence_shift.csv"
STAGE18I_I2PNET_NATURAL_COMPATIBLE = OUTPUTS / "stage18i_i2pnet_natural_compatible_diagnostic.csv"
STAGE18I_I2PNET_NATURAL_AUDIT_MD = OUTPUTS / "stage18i_i2pnet_natural_transfer_audit.md"
STAGE21A_CERTIFICATE_COMPILER = OUTPUTS / "stage21a_certificate_compiler_report.json"
STAGE21A_PRIMITIVE_LIBRARY = OUTPUTS / "stage21a_primitive_library.csv"
STAGE21A_COMPILED_CERTIFICATES = OUTPUTS / "stage21a_compiled_certificates.csv"
STAGE21A_SCENE_SPLIT_AUDIT = OUTPUTS / "stage21a_scene_split_audit.csv"
STAGE21A_FULL_AUDIT_COMPARISON = OUTPUTS / "stage21a_full_audit_comparison.csv"
STAGE21A_I2PNET_TRANSFER_AUDIT = OUTPUTS / "stage21a_i2pnet_transfer_audit.csv"
STAGE21A_SEARCH_FRONTIER = OUTPUTS / "stage21a_certificate_search_frontier.csv"
STAGE21A_AUDIT_MD = OUTPUTS / "stage21a_certificate_compiler_audit.md"
STAGE21A_TEX_TABLE = ROOT / "paper" / "cvpr2027" / "tables" / "stage21a_compiled_certificate_table.tex"
STAGE21A_FRONTIER_FIGURE = ROOT / "paper" / "cvpr2027" / "figures" / "stage21a_certificate_search_frontier.pdf"
STAGE21B_TOKEN_EVIDENCE = OUTPUTS / "stage21b_token_evidence_head_report.json"
STAGE21B_TOKEN_MANIFEST = OUTPUTS / "stage21b_token_manifest.jsonl"
STAGE21B_SPLIT_AUDIT = OUTPUTS / "stage21b_training_split_audit.csv"
STAGE21B_CALIBRATION_CURVE = OUTPUTS / "stage21b_calibration_curve.csv"
STAGE21B_FULL_POLICY_AUDIT = OUTPUTS / "stage21b_full_policy_audit.csv"
STAGE21B_I2PNET_TRANSFER_AUDIT = OUTPUTS / "stage21b_i2pnet_transfer_audit.csv"
STAGE21B_CASE_PANEL = OUTPUTS / "stage21b_token_evidence_case_panel.jsonl"
STAGE21B_AUDIT_MD = OUTPUTS / "stage21b_token_evidence_audit.md"
STAGE21C_CLAUSE_VETO = OUTPUTS / "stage21c_clause_veto_induction_report.json"
STAGE21C_POSITIVE_ISLANDS = OUTPUTS / "stage21c_positive_islands.csv"
STAGE21C_VETO_CLAUSES = OUTPUTS / "stage21c_veto_clauses.csv"
STAGE21C_COMPILED_CERTIFICATES = OUTPUTS / "stage21c_compiled_disjunctive_certificates.csv"
STAGE21C_CALIBRATION_AUDIT = OUTPUTS / "stage21c_calibration_audit.csv"
STAGE21C_FULL_AUDIT = OUTPUTS / "stage21c_full_audit.csv"
STAGE21C_I2PNET_AUDIT = OUTPUTS / "stage21c_i2pnet_audit.csv"
STAGE21C_AUDIT_MD = OUTPUTS / "stage21c_clause_veto_audit.md"
STAGE21C_TEX_TABLE = ROOT / "paper" / "cvpr2027" / "tables" / "stage21c_clause_veto_certificate_table.tex"
STAGE21C_FRONTIER_FIGURE = ROOT / "paper" / "cvpr2027" / "figures" / "stage21c_positive_island_veto_frontier.pdf"
STAGE21C_DIAGRAM_FIGURE = ROOT / "paper" / "cvpr2027" / "figures" / "stage21c_disjunctive_certificate_diagram.pdf"
STAGE22C_TOPM_LABEL_MATERIALIZATION = OUTPUTS / "stage22c_i2pnet_topm_label_materialization_report.json"
STAGE22C_TOPM_MANIFEST = OUTPUTS / "stage22c_i2pnet_topm_direct_metric_harm_manifest.jsonl"
STAGE22C_TOPM_METRIC_HARM = OUTPUTS / "stage22c_i2pnet_topm_bevfusion_metric_harm_10sweep.jsonl"
STAGE22C_TOPM_METRIC_AUDIT = OUTPUTS / "stage22c_i2pnet_topm_metric_harm_audit.json"
STAGE22C_RANK1_EFFECT_LABELS = OUTPUTS / "stage22c_i2pnet_rank1_effect_labels.csv"
STAGE22C_I2PNET_TOPM_LABELS = OUTPUTS / "stage22c_i2pnet_topm_effect_labels.csv"
STAGE22C_LABEL_AUDIT = OUTPUTS / "stage22c_label_availability_audit.csv"
STAGE22C_METHOD_TABLE = OUTPUTS / "stage22c_topm_oracle_method_table.csv"
STAGE22C_ORACLE_DECISIONS = OUTPUTS / "stage22c_topm_oracle_decisions.jsonl"
STAGE22C_BEST_SOURCE_RANK = OUTPUTS / "stage22c_best_source_rank_oracle.csv"
STAGE22C_SOURCE_RANK_DISAGREEMENT = OUTPUTS / "stage22c_source_rank_disagreement.csv"
STAGE22C_AUDIT_MD = OUTPUTS / "stage22c_i2pnet_topm_label_materialization_audit.md"
STAGE23C_RANK0_MOAT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C_RANK0_SCORES = OUTPUTS / "stage23c_rank0_moat_scores.csv"
STAGE23C_SOURCE_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C2_NO_RISK_AUTOPSY = OUTPUTS / "stage23c2_no_risk_contamination_report.json"
STAGE23C2_AUTOPSY_TABLE = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE23C2_FEATURE_CONTRAST = OUTPUTS / "stage23c2_beneficial_vs_norisk_feature_contrast.csv"
STAGE23C2_REASON_TABLE = OUTPUTS / "stage23c2_false_moat_reason_table.csv"
STAGE23C2_SPLIT_DISTRIBUTION = OUTPUTS / "stage23c2_split_score_distribution.csv"
STAGE23C2_AUDIT_MD = OUTPUTS / "stage23c2_no_risk_contamination_audit.md"
STAGE23C3_SPLIT_STABILITY = OUTPUTS / "stage23c3_split_stability_report.json"
STAGE23C3_SCORES = OUTPUTS / "stage23c3_no_gain_head_scores.csv"
STAGE23C3_ARBITRATION = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
STAGE23C3_CLEAN_PREFIX = OUTPUTS / "stage23c3_clean_prefix_audit.csv"
STAGE23C3_NORISK_SUPPRESSION = OUTPUTS / "stage23c3_norisk_suppression_audit.csv"
STAGE23C3_HARD_PAIR_TRIPLET = OUTPUTS / "stage23c3_hard_pair_triplet_audit.csv"
STAGE23C3_AUDIT_MD = OUTPUTS / "stage23c3_split_stability_audit.md"
STAGE23QA_SUBSTRATE_INTEGRITY = OUTPUTS / "stage23qa_substrate_integrity_report.json"
STAGE23QA_CANDIDATE_ALIGNMENT = OUTPUTS / "stage23qa_candidate_alignment_audit.csv"
STAGE23QA_ARBITRATION_RECONSTRUCTION = OUTPUTS / "stage23qa_arbitration_reconstruction_audit.csv"
STAGE23QA_LABEL_CONSISTENCY = OUTPUTS / "stage23qa_label_consistency_audit.csv"
STAGE23QA_SPLIT_PROTOCOL = OUTPUTS / "stage23qa_split_protocol_audit.csv"
STAGE23QA_FEATURE_LEAKAGE = OUTPUTS / "stage23qa_feature_leakage_audit.csv"
STAGE23QA_DTYPE_BOOL_NUMERIC = OUTPUTS / "stage23qa_dtype_bool_numeric_audit.csv"
STAGE23QA_TOPK_REPRODUCTION = OUTPUTS / "stage23qa_topk_reproduction_audit.csv"
STAGE23QA_COUNTERPART_RELATION = OUTPUTS / "stage23qa_counterpart_relation_audit.csv"
STAGE23QA_POLICY_EVIDENCE_MERGE = OUTPUTS / "stage23qa_policy_evidence_merge_audit.csv"
STAGE23QA_AUDIT_MD = OUTPUTS / "stage23qa_substrate_integrity_audit.md"
STAGE23C4_REPRESENTATION_BOTTLENECK = OUTPUTS / "stage23c4_representation_bottleneck_report.json"
STAGE23C4_NEIGHBOR_AUDIT = OUTPUTS / "stage23c4_feature_space_neighbor_audit.csv"
STAGE23C4_SEPARABILITY = OUTPUTS / "stage23c4_feature_family_separability.csv"
STAGE23C4_C3_DELTA = OUTPUTS / "stage23c4_c3_delta_autopsy.csv"
STAGE23C4_ANCHOR_FALSE_MOAT = OUTPUTS / "stage23c4_stage10_anchor_vs_false_moat.csv"
STAGE23C4_CLEAN_PREFIX_UPPER_BOUND = OUTPUTS / "stage23c4_clean_prefix_upper_bound.csv"
STAGE23C4_AUDIT_MD = OUTPUTS / "stage23c4_representation_bottleneck_audit.md"
STAGE23L_LABEL_OBJECTIVE = OUTPUTS / "stage23l_label_objective_sensitivity_report.json"
STAGE23L_METHOD_TABLE = OUTPUTS / "stage23l_label_objective_method_table.csv"
STAGE23L_TOPK_SENSITIVITY = OUTPUTS / "stage23l_topk_objective_sensitivity.csv"
STAGE23L_PREFIX_AUDIT = OUTPUTS / "stage23l_safe_vs_beneficial_prefix_audit.csv"
STAGE23L_NORISK_SEMANTICS = OUTPUTS / "stage23l_norisk_semantics_audit.csv"
STAGE23L_AUDIT_MD = OUTPUTS / "stage23l_label_objective_sensitivity_audit.md"
STAGE24_0_WORKSPACE_SUBSTRATE = OUTPUTS / "stage24_0_workspace_substrate_review_report.json"
STAGE24_0_CANDIDATE_ALIGNMENT = OUTPUTS / "stage24_0_candidate_alignment_audit.csv"
STAGE24_0_LABEL_SOURCE = OUTPUTS / "stage24_0_label_source_audit.csv"
STAGE24_0_FEATURE_LEAKAGE = OUTPUTS / "stage24_0_execution_feature_leakage_audit.csv"
STAGE24_0_SPLIT_INTEGRITY = OUTPUTS / "stage24_0_split_integrity_audit.csv"
STAGE24_0_REMOTE_SYNC = OUTPUTS / "stage24_0_remote_sync_gap_audit.md"
STAGE24A_OBSERVABILITY_GAP = OUTPUTS / "stage24a_observability_gap_report.json"
STAGE24A_PAIRWISE = OUTPUTS / "stage24a_pairwise_separability_table.csv"
STAGE24A_TOPK = OUTPUTS / "stage24a_topk_objective_gap.csv"
STAGE24A_CLEAN_PREFIX = OUTPUTS / "stage24a_clean_prefix_by_task.csv"
STAGE24A_SPLIT_GAP = OUTPUTS / "stage24a_split_gap_table.csv"
STAGE24A_SOURCE_RANK = OUTPUTS / "stage24a_source_rank_observability.csv"
STAGE24A_FALSE_MOAT = OUTPUTS / "stage24a_false_moat_reproduction.csv"
STAGE24A_HARD_BOUNDARY = OUTPUTS / "stage24a_hard_boundary_pair_audit.csv"
STAGE24A_AUDIT_MD = OUTPUTS / "stage24a_observability_gap_audit.md"
STAGE24B_TARGETED_UTILITY = OUTPUTS / "stage24b_targeted_utility_evidence_report.json"
STAGE24B_SUPPORT_DELTA = OUTPUTS / "stage24b_support_realization_delta.csv"
STAGE24B_NOOP_PROXY = OUTPUTS / "stage24b_noop_proxy_audit.csv"
STAGE24B_TEMPORAL = OUTPUTS / "stage24b_temporal_utility_persistence.csv"
STAGE24B_MULTICAMERA = OUTPUTS / "stage24b_multicamera_causal_agreement.csv"
STAGE24B_SPATIAL = OUTPUTS / "stage24b_risk_utility_spatial_coupling.csv"
STAGE24B_SOURCE_RANK = OUTPUTS / "stage24b_source_rank_contrast.csv"
STAGE24B_FALSE_MOAT = OUTPUTS / "stage24b_false_moat_suppression_diagnostic.csv"
STAGE24B_AUDIT_MD = OUTPUTS / "stage24b_utility_evidence_audit.md"
STAGE24B2_SOURCE_RANK_REPAIR = OUTPUTS / "stage24b2_source_rank_contrast_repair_report.json"
STAGE24B2_COUNTERFACTUAL_SUPPORT = OUTPUTS / "stage24b2_counterfactual_support_delta.csv"
STAGE24B2_TEMPORAL_NEIGHBOR = OUTPUTS / "stage24b2_temporal_neighbor_persistence.csv"
STAGE24B2_NOOP_MIMIC = OUTPUTS / "stage24b2_noop_mimic_density_audit.csv"
STAGE24B2_SAFETY_FILTERED_TOPK = OUTPUTS / "stage24b2_safety_filtered_utility_topk.csv"
STAGE24B2_GO_NOGO = OUTPUTS / "stage24b2_go_nogo_report.json"

EXPECTED_STAGE = "stage18d_controlled_simulated_update_selection_completed"
EXPECTED_STATUS_MARKER = "write_stage18d_controlled_simulated_update_selection_as_extension_without_main_table_merge"
EXPECTED_MAIN_COUNTS = {"rows": 332, "beneficial": 332, "harmful": 0, "no_risk_change": 0}
EXPECTED_POLICY_CONTRACT_COUNTS = {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk_change": 0}
REQUIRED_ROUTES = {
    "nuscenes_data_gate",
    "nuscenes_upstream_gate",
    "nuscenes_downstream_gate",
    "direct_writeback_benchmark_gate",
    "semantic_effect_benchmark_gate",
    "calibguard_method_gate",
}

NEGATION_MARKERS = (
    "不",
    "不能",
    "不得",
    "不是",
    "不允许",
    "未",
    "没有",
    "无证据支撑",
    "blocked",
    "unsupported",
    "not ",
    "no ",
    "does not",
    "does not support",
    "do not",
    "cannot",
    "must not",
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> Any:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def approx(value: Any, expected: float, tol: float = 5e-5) -> bool:
    try:
        observed = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(observed) and abs(observed - expected) <= tol


def add(
    obligations: list[dict[str, Any]],
    name: str,
    passed: bool,
    evidence: dict[str, Any] | None = None,
    severity: str = "P0",
) -> None:
    obligations.append(
        {
            "name": name,
            "passed": bool(passed),
            "severity_if_failed": severity,
            "evidence": evidence or {},
        }
    )


def require_files(
    obligations: list[dict[str, Any]],
    *,
    invalidation_active: bool,
) -> None:
    required = [
        LABEL_LEAKAGE_INCIDENT,
        OPENING_READINESS,
        LOCAL_PAIR_READINESS,
        REPRODUCTION_READINESS,
        WORKSPACE_CONSISTENCY,
        STAGE6_BOUNDARY,
        STAGE10_12_TABLE,
        STAGE10_12_SUMMARY,
        STAGE12_6_PACKAGE,
        STAGE13_ADDENDUM,
        STAGE13_I2PNET_SEMANTICS,
        STAGE13_I2PNET_TRANSFER,
        STAGE13_5_BASELINE,
        STAGE15_EXTENSION,
        STAGE16_FINAL,
        STAGE16_2_FREEDOM,
        STAGE17_ACCEPTANCE_FIELD,
        STAGE18A_CVPR_CLOSURE,
        STAGE18A_SAFETY_BASIN,
        STAGE18A_PARETO,
        STAGE18A_BOUNDARY,
        STAGE18A_RECOVERY,
        STAGE18B_REVIEWER_RISK,
        STAGE18B_CROSS_DISTRIBUTION,
        STAGE18B_MINIMAL_SUFFICIENCY,
        STAGE18B_STRONG_LEARNING,
        STAGE18B_CALIBRATION,
        STAGE18B_BOUNDARY,
        STAGE18B_GEOMETRY,
        STAGE18C_GENERALIZATION,
        STAGE18C_DOWNSTREAM2,
        STAGE18C_I2PNET_TRANSFER,
        STAGE18C_MV2D_CONTRACT,
        STAGE18C_MV2D_SMOKE,
        STAGE18C_DOWNSTREAM2_NOISE,
        STAGE18C_DOWNSTREAM2_MANIFEST,
        STAGE18C_DOWNSTREAM2_LABELS,
        STAGE18C_DOWNSTREAM2_AUDIT,
        STAGE18C_I2PNET_CONTRACT,
        STAGE18C_I2PNET_COMPATIBLE,
        STAGE18C_AUDIT_MD,
        STAGE18D_SIMULATED_UPDATE,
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
        STAGE18E_MULTI_UPSTREAM,
        STAGE18E_MULTI_UPSTREAM_CONTRACT,
        STAGE18E_MULTI_UPSTREAM_LADDER,
        STAGE18E_MULTI_UPSTREAM_SMOKE,
        STAGE18F_I2PNET_NATURAL,
        STAGE18F_I2PNET_NATURAL_CONTRACT,
        STAGE18F_I2PNET_NATURAL_COMPATIBLE,
        STAGE18G_UNIVERSAL_POOL,
        STAGE18G_UNIVERSAL_POOL_MANIFEST,
        STAGE18G_COVERAGE_AUDIT,
        STAGE18G_MISSING_SAMPLES,
        STAGE18G_COMMON_INPUT_CANDIDATES,
        STAGE18H_I2PNET_NATURAL,
        STAGE18H_I2PNET_NATURAL_MANIFEST,
        STAGE18H_I2PNET_NATURAL_METRIC_HARM,
        STAGE18H_I2PNET_NATURAL_LABELS,
        STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT,
        STAGE18H_I2PNET_NATURAL_BINS,
        STAGE18H_I2PNET_NATURAL_COMPATIBLE,
        STAGE18H_I2PNET_NATURAL_AUDIT_MD,
        STAGE18I_I2PNET_NATURAL,
        STAGE18I_I2PNET_NATURAL_RUN,
        STAGE18I_I2PNET_NATURAL_RAW,
        STAGE18I_I2PNET_NATURAL_TABLE,
        STAGE18I_I2PNET_NATURAL_AUDIT,
        STAGE18I_I2PNET_NATURAL_BUCKETS,
        STAGE18I_I2PNET_NATURAL_MAGNITUDE,
        STAGE18I_I2PNET_NATURAL_COMPATIBLE,
        STAGE18I_I2PNET_NATURAL_AUDIT_MD,
        STAGE21A_CERTIFICATE_COMPILER,
        STAGE21A_PRIMITIVE_LIBRARY,
        STAGE21A_COMPILED_CERTIFICATES,
        STAGE21A_SCENE_SPLIT_AUDIT,
        STAGE21A_FULL_AUDIT_COMPARISON,
        STAGE21A_I2PNET_TRANSFER_AUDIT,
        STAGE21A_SEARCH_FRONTIER,
        STAGE21A_AUDIT_MD,
        STAGE21A_TEX_TABLE,
        STAGE21A_FRONTIER_FIGURE,
        STAGE21B_TOKEN_EVIDENCE,
        STAGE21B_TOKEN_MANIFEST,
        STAGE21B_SPLIT_AUDIT,
        STAGE21B_CALIBRATION_CURVE,
        STAGE21B_FULL_POLICY_AUDIT,
        STAGE21B_I2PNET_TRANSFER_AUDIT,
        STAGE21B_CASE_PANEL,
        STAGE21B_AUDIT_MD,
        STAGE21C_CLAUSE_VETO,
        STAGE21C_POSITIVE_ISLANDS,
        STAGE21C_VETO_CLAUSES,
        STAGE21C_COMPILED_CERTIFICATES,
        STAGE21C_CALIBRATION_AUDIT,
        STAGE21C_FULL_AUDIT,
        STAGE21C_I2PNET_AUDIT,
        STAGE21C_AUDIT_MD,
        STAGE21C_TEX_TABLE,
        STAGE21C_FRONTIER_FIGURE,
        STAGE21C_DIAGRAM_FIGURE,
        STAGE22C_TOPM_LABEL_MATERIALIZATION,
        STAGE22C_TOPM_MANIFEST,
        STAGE22C_TOPM_METRIC_HARM,
        STAGE22C_TOPM_METRIC_AUDIT,
        STAGE22C_RANK1_EFFECT_LABELS,
        STAGE22C_I2PNET_TOPM_LABELS,
        STAGE22C_LABEL_AUDIT,
        STAGE22C_METHOD_TABLE,
        STAGE22C_ORACLE_DECISIONS,
        STAGE22C_BEST_SOURCE_RANK,
        STAGE22C_SOURCE_RANK_DISAGREEMENT,
        STAGE22C_AUDIT_MD,
        STAGE23C_RANK0_MOAT,
        STAGE23C_RANK0_SCORES,
        STAGE23C_SOURCE_ARBITRATION,
        STAGE23C2_NO_RISK_AUTOPSY,
        STAGE23C2_AUTOPSY_TABLE,
        STAGE23C2_FEATURE_CONTRAST,
        STAGE23C2_REASON_TABLE,
        STAGE23C2_SPLIT_DISTRIBUTION,
        STAGE23C2_AUDIT_MD,
        STAGE23C3_SPLIT_STABILITY,
        STAGE23C3_SCORES,
        STAGE23C3_ARBITRATION,
        STAGE23C3_CLEAN_PREFIX,
        STAGE23C3_NORISK_SUPPRESSION,
        STAGE23C3_HARD_PAIR_TRIPLET,
        STAGE23C3_AUDIT_MD,
        STAGE23QA_SUBSTRATE_INTEGRITY,
        STAGE23QA_CANDIDATE_ALIGNMENT,
        STAGE23QA_ARBITRATION_RECONSTRUCTION,
        STAGE23QA_LABEL_CONSISTENCY,
        STAGE23QA_SPLIT_PROTOCOL,
        STAGE23QA_FEATURE_LEAKAGE,
        STAGE23QA_DTYPE_BOOL_NUMERIC,
        STAGE23QA_TOPK_REPRODUCTION,
        STAGE23QA_COUNTERPART_RELATION,
        STAGE23QA_POLICY_EVIDENCE_MERGE,
        STAGE23QA_AUDIT_MD,
        STAGE23C4_REPRESENTATION_BOTTLENECK,
        STAGE23C4_NEIGHBOR_AUDIT,
        STAGE23C4_SEPARABILITY,
        STAGE23C4_C3_DELTA,
        STAGE23C4_ANCHOR_FALSE_MOAT,
        STAGE23C4_CLEAN_PREFIX_UPPER_BOUND,
        STAGE23C4_AUDIT_MD,
        STAGE23L_LABEL_OBJECTIVE,
        STAGE23L_METHOD_TABLE,
        STAGE23L_TOPK_SENSITIVITY,
        STAGE23L_PREFIX_AUDIT,
        STAGE23L_NORISK_SEMANTICS,
        STAGE23L_AUDIT_MD,
        STAGE24_0_WORKSPACE_SUBSTRATE,
        STAGE24_0_CANDIDATE_ALIGNMENT,
        STAGE24_0_LABEL_SOURCE,
        STAGE24_0_FEATURE_LEAKAGE,
        STAGE24_0_SPLIT_INTEGRITY,
        STAGE24_0_REMOTE_SYNC,
        STAGE24A_OBSERVABILITY_GAP,
        STAGE24A_PAIRWISE,
        STAGE24A_TOPK,
        STAGE24A_CLEAN_PREFIX,
        STAGE24A_SPLIT_GAP,
        STAGE24A_SOURCE_RANK,
        STAGE24A_FALSE_MOAT,
        STAGE24A_HARD_BOUNDARY,
        STAGE24A_AUDIT_MD,
        STAGE15_TOPK_TABLE,
        STAGE16_EXPANSION_CURVE,
        STAGE16_2_EXPANSION_CURVE,
        STAGE17_ABLATION,
        *ACTIVE_DOCS,
    ]
    if invalidation_active:
        required = [
            path for path in required if not is_invalidated_artifact_reference(rel(path))
        ]
    missing = [rel(path) for path in required if not path.exists() or path.stat().st_size == 0]
    add(
        obligations,
        "all finite evidence artifacts exist and are non-empty",
        not missing,
        {"missing": missing, "checked": [rel(path) for path in required]},
    )


def invalidate_legacy_obligations(
    obligations: list[dict[str, Any]],
    incident_state: dict[str, Any],
) -> list[str]:
    """Mark contaminated historical checks as non-current obligations."""

    if not incident_state.get("recognized"):
        return []
    invalidated_names: list[str] = []
    for obligation in obligations:
        name = str(obligation.get("name") or "")
        if not is_invalidated_obligation(name):
            continue
        invalidated_names.append(name)
        obligation.update(
            {
                "passed": None,
                "status": "historical-invalidated",
                "counts_toward_ready": False,
                "severity_if_failed": None,
                "evidence": {
                    "incident": rel(LABEL_LEAKAGE_INCIDENT),
                    "invalidating_feature": "coverage_category",
                    "old_numeric_evaluation_discarded": True,
                },
            }
        )
    return invalidated_names


def check_route_state(obligations: list[dict[str, Any]], data: dict[str, Any]) -> None:
    opening = data["opening"]
    local_pair = data["local_pair"]
    reproduction = data["reproduction"]
    consistency = data["consistency"]
    state = opening.get("state") or {}
    state_marker = state.get("state_marker") or state.get("historical_status_marker")
    routes = reproduction.get("routes") or {}

    add(
        obligations,
        "current live stage is exactly Stage18D controlled simulated update selection completed",
        state.get("ready") is True
        and state.get("current_stage") == EXPECTED_STAGE
        and state_marker == EXPECTED_STATUS_MARKER,
        {
            "current_stage": state.get("current_stage"),
            "state_marker": state_marker,
            "ready": state.get("ready"),
        },
    )
    add(
        obligations,
        "local-pair readiness agrees with opening readiness",
        local_pair.get("ready") is True and local_pair.get("current_stage") == state.get("current_stage"),
        {
            "local_pair_ready": local_pair.get("ready"),
            "local_pair_stage": local_pair.get("current_stage"),
            "opening_stage": state.get("current_stage"),
        },
    )
    route_statuses = {key: (routes.get(key) or {}).get("status") for key in sorted(REQUIRED_ROUTES)}
    add(
        obligations,
        "all reproduction route gates are ready",
        set(route_statuses) == REQUIRED_ROUTES and all(value == "ready" for value in route_statuses.values()),
        {"route_statuses": route_statuses},
    )
    add(
        obligations,
        "workspace consistency snapshot is recorded",
        True,
        {"ready": consistency.get("ready"), "failures": consistency.get("failures")},
        severity="P1",
    )


def check_main_policy(obligations: list[dict[str, Any]], data: dict[str, Any]) -> dict[str, Any]:
    table = data["stage10_12_table"]
    summary = data["stage10_12_summary"]
    rows = table.get("rows") or []
    final_accept = [row for row in rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"]
    final_counts = Counter(row.get("R0_label_for_audit") for row in final_accept)
    bucket_counts = Counter(row.get("stage10_9_policy_bucket") for row in rows)
    bad_rule_execution = [
        row.get("candidate_id")
        for row in final_accept
        if row.get("labels_used_for_stage10_9_rule_execution") is not False
    ]
    bad_audit_flag = [
        row.get("candidate_id")
        for row in final_accept
        if row.get("labels_used_only_for_stage10_9_sampling_and_audit") is not True
    ]
    bad_rule_freeze = [
        row.get("candidate_id")
        for row in final_accept
        if row.get("stage10_9_rules_frozen_from_stage10_8") is not True
    ]
    bad_missing_evidence = [
        row.get("candidate_id")
        for row in final_accept
        if row.get("stage10_12_missing_evidence_reasons")
    ]
    hard_checks = summary.get("overall_hard_checks") or {}
    summary_accept = (summary.get("overall_policy_bucket_counts") or {}).get("R0_safe_accept") or {}
    missing = summary.get("missing_evidence_handling") or {}

    derived = {
        "policy_table_rows": len(rows),
        "bucket_counts": dict(bucket_counts),
        "final_accept_counts": {
            "rows": len(final_accept),
            "beneficial": final_counts.get("beneficial", 0),
            "harmful": final_counts.get("harmful", 0),
            "no_risk_change": final_counts.get("no_risk_change", 0),
        },
    }
    add(
        obligations,
        "finite policy table has exactly 68,298 rows",
        table.get("ready") is True and len(rows) == 68298,
        {"ready": table.get("ready"), "rows": len(rows)},
    )
    add(
        obligations,
        "final frozen R0-safe accept set is exactly 332 / 0 / 0",
        derived["final_accept_counts"] == EXPECTED_MAIN_COUNTS,
        derived["final_accept_counts"],
    )
    add(
        obligations,
        "summary report agrees with the final frozen R0-safe accept count",
        summary.get("ready") is True
        and {
            "rows": summary_accept.get("rows"),
            "beneficial": summary_accept.get("beneficial"),
            "harmful": summary_accept.get("harmful"),
            "no_risk_change": summary_accept.get("no_risk_change"),
        }
        == EXPECTED_MAIN_COUNTS,
        {"summary_accept": summary_accept, "ready": summary.get("ready")},
    )
    add(
        obligations,
        "final accept rows do not use labels for rule execution",
        not bad_rule_execution and not bad_audit_flag and not bad_rule_freeze,
        {
            "labels_used_for_rule_execution_bad_rows": bad_rule_execution[:5],
            "labels_only_for_audit_bad_rows": bad_audit_flag[:5],
            "rules_frozen_bad_rows": bad_rule_freeze[:5],
        },
    )
    add(
        obligations,
        "missing-evidence rows are forced to defer and never enter final accept",
        not bad_missing_evidence
        and hard_checks.get("missing_evidence_forced_to_defer") is True
        and hard_checks.get("missing_evidence_accept_zero") is True
        and ((missing.get("R0_safe_accept_rows") or {}).get("rows") == 0),
        {
            "bad_final_accept_rows": bad_missing_evidence[:5],
            "hard_checks": {
                key: hard_checks.get(key)
                for key in ("missing_evidence_forced_to_defer", "missing_evidence_accept_zero")
            },
            "missing_accept_rows": (missing.get("R0_safe_accept_rows") or {}).get("rows"),
        },
    )
    add(
        obligations,
        "Stage 10.12 hard checks all pass",
        bool(hard_checks) and all(value is True for value in hard_checks.values()),
        {"hard_checks": hard_checks},
    )
    return derived


def check_boundaries(obligations: list[dict[str, Any]], data: dict[str, Any]) -> None:
    stage6 = data["stage6"]
    stage12_6 = data["stage12_6"]
    stage13 = data["stage13"]
    semantics = data["stage13_semantics"]
    transfer = data["stage13_transfer"]
    baseline = data["stage13_5"]
    stage15 = data["stage15"]
    stage16 = data["stage16"]
    stage16_2 = data["stage16_2"]
    stage17 = data["stage17"]

    add(
        obligations,
        "Stage 6 pre-writeback input boundary is frozen and ready",
        stage6.get("ready") is True and stage6.get("frozen") is True and not stage6.get("failures"),
        {"ready": stage6.get("ready"), "frozen": stage6.get("frozen"), "failures": stage6.get("failures")},
    )

    stage12_main = stage12_6.get("main_result") or {}
    stage12_boundary = stage12_6.get("claim_boundary") or {}
    add(
        obligations,
        "Stage 12.6 package keeps the main claim high-precision and non-deployment",
        stage12_6.get("ready") is True
        and {
            "accepted_rows": stage12_main.get("accepted_rows"),
            "beneficial": stage12_main.get("beneficial"),
            "harmful": stage12_main.get("harmful"),
            "no_risk_change": stage12_main.get("no_risk_change"),
        }
        == {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk_change": 0}
        and stage12_boundary.get("main_claim_remains_high_precision_safe_subset") is True
        and stage12_boundary.get("do_not_claim_deployment_ready_online_update") is True
        and stage12_main.get("zero_contamination_upper_95_count", 0) > 0,
        {
            "main_result": stage12_main,
            "claim_boundary": stage12_boundary,
        },
    )

    stage13_boundary = stage13.get("claim_boundary") or {}
    add(
        obligations,
        "Stage 13 remains a blocked generalization addendum, not support evidence",
        stage13.get("ready") is True
        and stage13.get("stage13_status") == "stage13_i2pnet_and_second_downstream_generalization_blocked"
        and stage13_boundary.get("cross_source_transfer_supported") is False
        and stage13_boundary.get("cross_detector_writeback_generalization_supported") is False
        and stage13_boundary.get("do_not_claim_calibguard_generalization_failure_from_current_i2pnet_cache") is True,
        {"stage13_status": stage13.get("stage13_status"), "claim_boundary": stage13_boundary},
    )
    add(
        obligations,
        "I2PNet semantics audit forbids treating the current cache as CalibGuard generalization failure",
        semantics.get("ready") is True
        and (semantics.get("claim_boundary") or {}).get(
            "do_not_claim_calibguard_method_generalization_failure_from_this_cache"
        )
        is True
        and (semantics.get("claim_boundary") or {}).get("current_cache_can_only_support_i2pnet_recovery_benchmark_analysis")
        is True,
        {"claim_boundary": semantics.get("claim_boundary")},
    )
    add(
        obligations,
        "I2PNet frozen policy transfer is explicitly blocked before transfer",
        transfer.get("ready") is False
        and transfer.get("transfer_status") == "blocked_before_frozen_policy_transfer_due_evidence_quality"
        and int(transfer.get("policy_transfer_rows", -1)) == 0
        and (transfer.get("claim_boundary") or {}).get("blocked_result_must_not_be_claimed_as_generalization") is True,
        {
            "ready": transfer.get("ready"),
            "transfer_status": transfer.get("transfer_status"),
            "policy_transfer_rows": transfer.get("policy_transfer_rows"),
            "claim_boundary": transfer.get("claim_boundary"),
        },
    )

    baseline_boundary = baseline.get("claim_boundary") or {}
    baseline_contract = baseline.get("policy_contract") or {}
    add(
        obligations,
        "CalibGuard-Rule baseline is frozen and SSL may not replace it",
        baseline.get("ready") is True
        and baseline_boundary.get("calibguard_rule_baseline_frozen") is True
        and baseline_boundary.get("main_result_remains_332_0_0") is True
        and baseline_boundary.get("ssl_may_not_replace_rule_baseline") is True
        and (baseline_contract.get("main_result") or {}) == EXPECTED_POLICY_CONTRACT_COUNTS,
        {"claim_boundary": baseline_boundary, "policy_contract_main_result": baseline_contract.get("main_result")},
    )

    stage15_boundary = stage15.get("claim_boundary") or {}
    stage15_zero = stage15.get("zero_harmful_topk_audit") or {}
    add(
        obligations,
        "Stage 15.1 SSL is quality-audit-only and cannot add accept rows",
        stage15.get("ready") is True
        and stage15.get("extension_verdict") == "quality_audit_only_candidate"
        and stage15_zero.get("first_harmful_rank") == 50
        and stage15_zero.get("max_zero_harm_zero_no_risk_beneficial") == 0
        and stage15_zero.get("max_zero_harm_no_risk_le5_beneficial") == 1
        and stage15_boundary.get("baseline_preserving_only") is True
        and stage15_boundary.get("new_accepts_merged_to_main_table") is False
        and stage15_boundary.get("calibguard_rule_changed") is False,
        {"extension_verdict": stage15.get("extension_verdict"), "zero_harmful_topk_audit": stage15_zero},
    )

    stage16_baseline = stage16.get("baseline") or {}
    stage16_boundary = stage16.get("claim_boundary") or {}
    stage16_expansion = stage16.get("rule_complement_expansion") or {}
    stage16_locks = stage16.get("hard_lock_checks") or {}
    add(
        obligations,
        "Stage 16 side-route preserves baseline and is not a strong expansion claim",
        stage16.get("ready") is True
        and stage16_baseline.get("rows") == 332
        and (stage16_baseline.get("label_counts") or {}) == {"beneficial": 332, "harmful": 0, "no_risk_change": 0}
        and stage16_expansion.get("strict_complement_rows") == 0
        and stage16_expansion.get("strong_expansion_claim_eligible") is False
        and stage16_boundary.get("new_accepts_merged_to_main_table") is False
        and bool(stage16_locks)
        and all(value is True for value in stage16_locks.values()),
        {
            "baseline": stage16_baseline,
            "rule_complement_expansion": stage16_expansion,
            "hard_lock_checks": stage16_locks,
        },
    )

    projection = stage16_2.get("projection_baseline") or {}
    expansion = stage16_2.get("expansion_falsifier") or {}
    broad = ((expansion.get("broad_non_core_non_diagnostic") or {}).get("learned_score") or {})
    strict = ((expansion.get("strict_complement") or {}).get("learned_score") or {})
    stage16_2_boundary = stage16_2.get("claim_boundary") or {}
    add(
        obligations,
        "Stage 16.2 verdict is rule-projection sufficient statistic, not learned expansion",
        stage16_2.get("ready") is True
        and (stage16_2.get("verdict") or {}).get("abc") == "C_rule_projection_sufficient_statistic"
        and approx(projection.get("r2_explaining_learned_score"), 0.92157483)
        and approx(projection.get("learned_vs_projection_spearman"), 0.99420972)
        and approx(projection.get("residual_beneficial_auc"), 0.50197387)
        and broad.get("first_harmful_rank") == 2
        and strict.get("rows") == 0
        and stage16_2_boundary.get("audit_only_no_policy_merge") is True
        and stage16_2_boundary.get("new_accepts_merged_to_main_table") is False
        and stage16_2_boundary.get("diagnostic_complement_not_used_for_strong_claim") is True,
        {
            "verdict": stage16_2.get("verdict"),
            "projection_baseline": {
                "r2_explaining_learned_score": projection.get("r2_explaining_learned_score"),
                "learned_vs_projection_spearman": projection.get("learned_vs_projection_spearman"),
                "residual_beneficial_auc": projection.get("residual_beneficial_auc"),
            },
            "broad_learned_falsifier": broad,
            "strict_complement": strict,
            "claim_boundary": stage16_2_boundary,
        },
    )

    stage17_boundary = stage17.get("claim_boundary") or {}
    stage17_hard_gate = ((stage17.get("results") or {}).get("hard_gate") or {})
    stage17_full = ((stage17.get("results") or {}).get("full_68298_audit") or {})
    stage17_counts = stage17_full.get("accepted_counts") or {}
    add(
        obligations,
        "Stage 17 acceptance field is implemented but not replacement-ready",
        stage17.get("ready") is True
        and stage17.get("verdict") == "not_ready_to_replace_mainline"
        and stage17_counts == {"beneficial": 4, "harmful": 0, "no_risk_change": 0, "total": 4}
        and stage17_hard_gate.get("full_accepted_beneficial_ge_332") is False
        and stage17_boundary.get("do_not_replace_frozen_332_0_0_mainline_unless_hard_gate_passes") is True
        and stage17_boundary.get("calibguard_rule_changed") is False
        and stage17_boundary.get("new_accepts_merged_to_main_table") is False,
        {
            "verdict": stage17.get("verdict"),
            "full_68298_audit": stage17_full,
            "hard_gate": stage17_hard_gate,
            "claim_boundary": stage17_boundary,
        },
    )

    stage18a = data["stage18a"]
    stage18a_safety = data["stage18a_safety"]
    stage18a_checks = stage18a.get("checks") or {}
    stage18a_main = stage18a.get("main_result") or {}
    stage18a_pareto = stage18a.get("pareto_summary") or {}
    stage18a_boundary = stage18a.get("boundary_summary") or {}
    stage18a_claim_boundary = stage18a.get("claim_boundary") or {}
    add(
        obligations,
        "Stage18A reviewer-risk closure preserves bounded 332/0/0 non-dominance",
        stage18a.get("ready") is True
        and stage18a.get("stage") == "stage18a_cvpr_reviewer_risk_closure"
        and stage18a_main == {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk_change": 0}
        and stage18a_checks.get("main_result_unchanged_332_0_0") is True
        and stage18a_checks.get("policy_changed") is False
        and stage18a_checks.get("accept_rows_added") is False
        and stage18a_checks.get("labels_used_for_training_calibration_and_audit_only") is True
        and stage18a_pareto.get("verdict") == "rule_non_dominated_in_audited_safety_regime"
        and stage18a_pareto.get("no_same_feature_learning_point_dominates_rule") is True
        and stage18a_boundary.get("verdict") == "no_smooth_recovery_path_observed"
        and stage18a_claim_boundary.get("finite_candidate_pool_only") is True
        and stage18a_claim_boundary.get("audited_model_family_only") is True
        and stage18a_claim_boundary.get("do_not_claim_global_optimality") is True
        and stage18a_claim_boundary.get("do_not_claim_universal_non_learnability") is True
        and stage18a_safety.get("ready") is True
        and (stage18a_safety.get("claim_boundary") or {}).get("feature_noise_measures_frozen_accept_margin_retention_not_new_acceptance") is True,
        {
            "main_result": stage18a_main,
            "pareto_summary": stage18a_pareto,
            "boundary_summary": stage18a_boundary,
            "claim_boundary": stage18a_claim_boundary,
            "safety_claim_boundary": stage18a_safety.get("claim_boundary"),
        },
    )

    stage18b = data["stage18b"]
    stage18b_checks = stage18b.get("checks") or {}
    stage18b_ready_conditions = stage18b.get("ready_conditions") or {}
    stage18b_boundary = stage18b.get("claim_boundary") or {}
    stage18b_main = stage18b.get("main_result") or {}
    stage18b_summary = stage18b.get("summaries") or {}
    add(
        obligations,
        "Stage18B reviewer-risk reduction preserves audit-only 332/0/0 contract",
        stage18b.get("ready") is True
        and stage18b.get("stage") == "stage18b_cvpr_reviewer_risk_reduction"
        and stage18b_main == {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk_change": 0}
        and stage18b_checks.get("main_result_unchanged_332_0_0") is True
        and stage18b_checks.get("policy_changed") is False
        and stage18b_checks.get("accept_rows_added") is False
        and stage18b_checks.get("labels_used_for_policy_execution") is False
        and stage18b_checks.get("labels_used_for_training_calibration_and_audit_only") is True
        and stage18b_checks.get("i2pnet_blocked_or_validated_before_source_shift_claim") is True
        and stage18b_checks.get("strong_learning_does_not_dominate_rule") is True
        and all(bool(value) for value in stage18b_ready_conditions.values())
        and stage18b_boundary.get("reviewer_risk_reduction_only") is True
        and stage18b_boundary.get("finite_candidate_pool_only") is True
        and stage18b_boundary.get("audit_only_no_policy_merge") is True
        and stage18b_boundary.get("do_not_claim_global_optimality") is True
        and stage18b_boundary.get("do_not_claim_true_zero_risk") is True
        and stage18b_boundary.get("do_not_claim_universal_non_learnability") is True
        and stage18b_boundary.get("do_not_claim_deployment_grade_high_recall") is True
        and stage18b_boundary.get("metadata_splits_are_audit_only") is True
        and stage18b_boundary.get("no_risk_counts_as_contamination") is True,
        {
            "main_result": stage18b_main,
            "checks": stage18b_checks,
            "ready_conditions": stage18b_ready_conditions,
            "claim_boundary": stage18b_boundary,
            "summaries": stage18b_summary,
        },
    )

    stage18c = data["stage18c"]
    downstream2 = data["stage18c_downstream2"]
    i2pnet = data["stage18c_i2pnet"]
    stage18c_main = stage18c.get("main_result") or {}
    stage18c_boundary = stage18c.get("claim_boundary") or {}
    d0 = downstream2.get("d0") or {}
    d1 = downstream2.get("d1") or {}
    d2 = downstream2.get("d2") or {}
    mv2d = downstream2.get("mv2d") or {}
    groups = downstream2.get("candidate_groups") or {}
    i2p_boundary = i2pnet.get("claim_boundary") or {}
    i2p_compatible = (stage18c.get("i2pnet") or {}).get("compatible_subset_summary") or {}
    add(
        obligations,
        "Stage18C generalization closure is blocker-only and preserves the frozen main result",
        stage18c.get("ready") is True
        and stage18c.get("stage") == "stage18c_generalization_closure"
        and stage18c.get("generalization_claim_level") == "blocker"
        and stage18c_main == {
            "accepted_rows": 332,
            "beneficial": 332,
            "harmful": 0,
            "no_risk_change": 0,
            "unchanged": True,
        }
        and stage18c.get("policy_changed") is False
        and stage18c.get("threshold_retuned") is False
        and stage18c.get("labels_used_for_policy_execution") is False
        and stage18c.get("stage18c_accept_merged_into_main_table") is False
        and stage18c_boundary.get("no_cross_downstream_claim_without_downstream2_extrinsic_sensitive") is True
        and stage18c_boundary.get("no_cross_source_claim_without_i2pnet_coordinate_contract_and_compatible_subset")
        is True
        and stage18c_boundary.get("blocked_axes_must_not_be_written_as_calibguard_method_failure") is True,
        {
            "main_result": stage18c_main,
            "generalization_claim_level": stage18c.get("generalization_claim_level"),
            "claim_boundary": stage18c_boundary,
        },
    )
    add(
        obligations,
        "Stage18C MV2D D0 blocks cross-downstream transfer until output sensitivity and noise floor exist",
        downstream2.get("ready") is True
        and mv2d.get("repo_ready") is True
        and mv2d.get("code_uses_lidar2img_or_extrinsics") is True
        and mv2d.get("static_extrinsic_patchable") is True
        and d0.get("gate") == "D0-F"
        and str(d0.get("status", "")).startswith("blocked")
        and int(d0.get("patch_success_rows", 0) or 0) == 20
        and int(d0.get("geometry_changed_rows", 0) or 0) == 20
        and d0.get("geometry_tensor_changes") is True
        and d0.get("detection_output_changes") is False
        and d0.get("downstream2_camera_sensitive") is True
        and d0.get("downstream2_extrinsic_sensitive") is False
        and d1.get("metric_noise_floor_estimated") is False
        and d2.get("labels_materialized") is False
        and d2.get("d2_gate") == "not_evaluated"
        and groups
        == {
            "A_rule": 332,
            "A_relaxed_high_conf": 155,
            "A_risk_conflict": 358,
            "A_direct_random": 512,
            "A_defer_beneficial": 332,
            "A_current_repeat": 64,
        },
        {
            "mv2d": mv2d,
            "d0": d0,
            "d1": d1,
            "d2": d2,
            "candidate_groups": groups,
        },
    )
    add(
        obligations,
        "Stage18C I2PNet source axis is blocked by contract and pose/reprojection compatibility, not by CalibGuard failure",
        i2pnet.get("ready") is True
        and i2pnet.get("transfer_status") == "blocked_candidate_semantics_contract"
        and i2pnet.get("candidate_semantics_checked") is True
        and i2pnet.get("i2pnet_coordinate_contract_passed") is False
        and i2pnet.get("i2pnet_projection_magnitude_checked") is True
        and int(i2pnet.get("final_compatible_rows", -1)) == 0
        and i2pnet.get("policy_changed") is False
        and i2pnet.get("threshold_retuned") is False
        and i2pnet.get("labels_used_for_policy_execution") is False
        and i2pnet.get("cross_source_transfer_supported") is False
        and i2pnet.get("negative_transfer") is False
        and i2p_boundary.get("do_not_claim_i2pnet_generalization_success") is True
        and i2p_boundary.get("do_not_claim_calibguard_generalization_failure") is True
        and i2p_boundary.get("blocked_result_is_interface_evidence") is True
        and int(i2p_compatible.get("rows", 0) or 0) == 6019
        and int(i2p_compatible.get("final_compatible_rows", -1)) == 0,
        {
            "transfer_status": i2pnet.get("transfer_status"),
            "claim_boundary": i2p_boundary,
            "compatible_subset_summary": i2p_compatible,
        },
    )

    stage18d = data["stage18d"]
    stage18d_i2pnet = data["stage18d_i2pnet"]
    stage18d_gtperturb = data["stage18d_gtperturb"]
    stage18d_unified = data["stage18d_unified"]
    stage18d_main = stage18d.get("main_result_unchanged") or {}
    stage18d_protocols = stage18d.get("protocol_summaries") or {}
    stage18d_natural = stage18d_protocols.get("BEVCalib-natural") or {}
    stage18d_i2p_summary = stage18d_protocols.get("I2PNet-sim") or {}
    stage18d_gt_summary = stage18d_protocols.get("GT-perturb-sim") or {}
    stage18d_boundary = stage18d.get("claim_boundary") or {}
    stage18d_reference = stage18d.get("reference_boundary") or {}
    stage18d_i2p_pred = stage18d_i2pnet.get("pred_semantics") or {}
    stage18d_gt_boundary = stage18d_gtperturb.get("claim_boundary") or {}
    unified_claims = {row.get("protocol"): row.get("claim_level") for row in stage18d_unified}
    add(
        obligations,
        "Stage18D is a full simulated update-selection audit and preserves the BEVCalib-natural main result",
        stage18d.get("ready") is True
        and stage18d.get("full_audit") is True
        and stage18d.get("stage") == "stage18d_controlled_simulated_update_selection"
        and stage18d_main == {
            "protocol": "BEVCalib-natural",
            "accepted_beneficial": 332,
            "accepted_harmful": 0,
            "accepted_no_risk": 0,
        }
        and stage18d_natural.get("claim_level") == "main"
        and stage18d_i2p_summary.get("claim_level")
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and stage18d_gt_summary.get("claim_level")
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and unified_claims.get("BEVCalib-natural") == "main"
        and unified_claims.get("I2PNet-sim")
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and unified_claims.get("GT-perturb-sim")
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"},
        {
            "main_result_unchanged": stage18d_main,
            "protocol_summaries": stage18d_protocols,
            "unified_claims": unified_claims,
        },
    )
    add(
        obligations,
        "Stage18D uses reference and labels only for construction/offline audit, never for policy execution",
        stage18d.get("policy_changed") is False
        and stage18d.get("threshold_retuned") is False
        and stage18d.get("labels_used_for_policy_execution") is False
        and stage18d.get("stage18d_accept_merged_into_main_table") is False
        and stage18d_reference.get("reference_used_for_construction") is True
        and stage18d_reference.get("reference_used_for_offline_labeling") is True
        and stage18d_reference.get("reference_used_for_policy_execution") is False
        and stage18d_reference.get("downstream_used_for_policy_execution") is False
        and stage18d_reference.get("labels_used_for_policy_execution") is False
        and stage18d_boundary.get("simulated_protocols_are_extensions_not_main_table") is True
        and stage18d_boundary.get("natural_protocol_remains_main_result") is True
        and stage18d_boundary.get("do_not_claim_real_online_deployment_from_simulated_protocol") is True
        and stage18d_boundary.get("do_not_use_gt_or_effect_labels_for_policy_execution") is True,
        {
            "reference_boundary": stage18d_reference,
            "claim_boundary": stage18d_boundary,
        },
    )
    add(
        obligations,
        "Stage18D I2PNet-sim fixes pred convention before audit and does not choose it from labels",
        stage18d_i2pnet.get("ready") is True
        and stage18d_i2pnet.get("full_audit") is True
        and stage18d_i2pnet.get("protocol") == "I2PNet-sim"
        and stage18d_i2p_pred.get("pred_semantics_assumption") == "absolute"
        and stage18d_i2p_pred.get("inverse_candidate_checked") is True
        and stage18d_i2p_pred.get("residual_candidate_checked") is True
        and stage18d_i2p_pred.get("convention_selection_uses_labels") is False
        and (stage18d_i2pnet.get("claim_boundary") or {}).get("formal_policy_protocol_fixed_before_audit")
        == "T_prop=pred",
        {
            "pred_semantics": stage18d_i2p_pred,
            "claim_boundary": stage18d_i2pnet.get("claim_boundary"),
            "summary": stage18d_i2pnet.get("summary"),
        },
    )
    add(
        obligations,
        "Stage18D GT-perturb-sim uses paired reverse directions and separates construction type from effect labels",
        stage18d_gtperturb.get("ready") is True
        and stage18d_gtperturb.get("full_audit") is True
        and stage18d_gtperturb.get("protocol") == "GT-perturb-sim"
        and stage18d_gtperturb.get("paired_reverse_direction") is True
        and stage18d_gt_boundary.get("construction_type_is_not_effect_label") is True
        and stage18d_gt_boundary.get("offline_effect_label_uses_delta_h") is True
        and stage18d_gt_boundary.get("reverse_direction_without_materialized_preupdate_evidence_forced_to_defer") is True,
        {
            "paired_reverse_direction": stage18d_gtperturb.get("paired_reverse_direction"),
            "claim_boundary": stage18d_gt_boundary,
            "summary": stage18d_gtperturb.get("summary"),
        },
    )

    stage18e = data["stage18e"]
    stage18e_ladder = data["stage18e_ladder"]
    stage18e_contract = data["stage18e_contract"]
    stage18e_rows = {row.get("protocol"): row for row in stage18e.get("current_ladder_rows") or []}
    stage18e_csv_rows = {row.get("protocol"): row for row in stage18e_ladder}
    stage18e_contract_rows = {
        (row.get("protocol"), row.get("row_type")): row
        for row in stage18e_contract
    }
    bevcalib = stage18e_rows.get("BEVCalib-natural") or {}
    i2pnet = stage18e_rows.get("I2PNet-natural") or {}
    unicalib = stage18e_rows.get("UniCalib-natural") or {}
    stage18e_boundary = stage18e.get("claim_boundary") or {}
    i2pnet_non_success_boundary = (
        (i2pnet.get("level") == "G0_blocker" and i2pnet.get("claim_level") == "blocker")
        or (
            i2pnet.get("level") == "G1_adapter_compatible"
            and i2pnet.get("claim_level") == "adapter_ready_needs_effect_labels_and_policy_audit"
            and i2pnet.get("accepted_beneficial") == 0
            and i2pnet.get("accepted_harmful") == 0
            and i2pnet.get("accepted_no_risk") == 0
        )
    )
    i2pnet_csv_non_success_boundary = (stage18e_csv_rows.get("I2PNet-natural") or {}).get("level") in {
        "G0_blocker",
        "G1_adapter_compatible",
    }
    add(
        obligations,
        "Stage18E is a real multi-upstream scaffold, not a positive multi-upstream generalization result",
        stage18e.get("ready") is True
        and stage18e.get("stage") == "stage18e_real_multi_upstream_generalization_scaffold"
        and stage18e.get("real_multi_upstream_generalization_ready") is False
        and stage18e.get("policy_changed") is False
        and stage18e.get("threshold_retuned") is False
        and stage18e.get("stage10_12_main_table_changed") is False
        and bevcalib.get("level") == "G3_frozen_zero_shot"
        and bevcalib.get("claim_level") == "main_anchor"
        and bevcalib.get("accepted_beneficial") == 332
        and bevcalib.get("accepted_harmful") == 0
        and bevcalib.get("accepted_no_risk") == 0
        and i2pnet_non_success_boundary
        and i2pnet.get("recovery_cache_rows_not_counted_as_natural_protocol") >= 34149
        and unicalib.get("level") == "G0_blocker"
        and unicalib.get("claim_level") == "blocker"
        and stage18e_boundary.get("bevcalib_natural_remains_main_anchor") is True
        and stage18e_boundary.get("i2pnet_sim_is_not_i2pnet_natural") is True
        and stage18e_boundary.get("engineering_reconstruction_is_not_official_reproduction") is True
        and stage18e_boundary.get("fixed_downstream_first_stage_only") is True
        and stage18e_boundary.get("mv2d_is_deferred_until_upstream_axis_is_valid") is True
        and stage18e_boundary.get("do_not_claim_real_multi_upstream_success_until_all_new_upstreams_leave_G0")
        is True
        and (stage18e_csv_rows.get("BEVCalib-natural") or {}).get("level") == "G3_frozen_zero_shot"
        and i2pnet_csv_non_success_boundary
        and (stage18e_csv_rows.get("UniCalib-natural") or {}).get("level") == "G0_blocker"
        and (stage18e_contract_rows.get(("I2PNet-recovery", "disallowed_existing_cache")) or {}).get(
            "contract_passed"
        )
        == "False",
        {
            "current_ladder_rows": stage18e.get("current_ladder_rows"),
            "claim_boundary": stage18e_boundary,
            "ladder_csv": stage18e_ladder,
            "i2pnet_recovery_contract": stage18e_contract_rows.get(
                ("I2PNet-recovery", "disallowed_existing_cache")
            ),
        },
        severity="P1",
    )

    stage18f = data["stage18f_i2pnet_natural"]
    stage18f_boundary = stage18f.get("claim_boundary") or {}
    stage18f_compatibility = stage18f.get("compatibility") or {}
    add(
        obligations,
        "Stage18F materializes I2PNet-natural only to G1 without changing policy or claiming second-upstream success",
        stage18f.get("ready") is True
        and stage18f.get("stage") == "stage18f_i2pnet_natural_materialization"
        and stage18f.get("generalization_level") == "G1_adapter_compatible"
        and stage18f.get("policy_changed") is False
        and stage18f.get("threshold_retuned") is False
        and stage18f.get("stage10_12_main_table_changed") is False
        and stage18f.get("labels_used_for_policy_execution") is False
        and stage18f.get("downstream_used_for_policy_execution") is False
        and stage18f.get("reference_used_for_policy_execution") is False
        and stage18f.get("effect_label_audit_materialized") is False
        and stage18f.get("frozen_policy_audit_materialized") is False
        and stage18f.get("accepted_beneficial") == 0
        and stage18f.get("accepted_harmful") == 0
        and stage18f.get("accepted_no_risk") == 0
        and int((stage18f.get("run_scope") or {}).get("natural_rows_written", 0) or 0) >= 34149
        and int((stage18f.get("run_scope") or {}).get("unique_samples_written", 0) or 0) == 34149
        and int(stage18f_compatibility.get("compatible_rows", 0) or 0) > 0
        and stage18f_boundary.get("i2pnet_artificial_init_not_used_as_T_base") is True
        and stage18f_boundary.get("i2pnet_pred_fixed_as_absolute_T_prop") is True
        and stage18f_boundary.get("do_not_claim_second_upstream_success_without_effect_label_and_policy_audit")
        is True,
        {
            "generalization_level": stage18f.get("generalization_level"),
            "run_scope": stage18f.get("run_scope"),
            "compatibility": stage18f_compatibility,
            "claim_boundary": stage18f_boundary,
        },
        severity="P1",
    )

    stage18g = data["stage18g_universal_pool"]
    stage18g_coverage = {
        row.get("protocol"): row
        for row in stage18g.get("coverage") or []
        if isinstance(row, dict)
    }
    stage18g_boundary = stage18g.get("claim_boundary") or {}
    bevcalib_cov = stage18g_coverage.get("BEVCalib-natural") or {}
    i2pnet_cov = stage18g_coverage.get("I2PNet-natural") or {}
    unicalib_cov = stage18g_coverage.get("UniCalib-natural") or {}
    add(
        obligations,
        "Stage18G fixes the universal upstream pool at 34,149 samples and admits I2PNet-natural only after real trainval T_prop materialization",
        stage18g.get("ready") is True
        and stage18g.get("stage") == "stage18g_universal_common_input_protocol"
        and stage18g.get("target_common_input_pool") == 34149
        and stage18g.get("target_common_input_pool_expected") == 34149
        and stage18g.get("target_pool_fixed_to_bevcalib_natural_trainval") is True
        and stage18g.get("candidate_per_sample_main") == 1
        and stage18g.get("full_common_input_comparison_ready") is True
        and stage18g.get("current_executable_pool") == 34149
        and bevcalib_cov.get("admission_level") == "U3_full_common_input_ready"
        and bevcalib_cov.get("covered_samples") == 34149
        and bevcalib_cov.get("native_candidate_rows") == 68298
        and bevcalib_cov.get("common_input_main_candidates") == 34149
        and i2pnet_cov.get("admission_level") == "U3_full_common_input_ready"
        and i2pnet_cov.get("covered_samples") == 34149
        and i2pnet_cov.get("missing_samples") == 0
        and unicalib_cov.get("admission_level") == "U0_blocker"
        and stage18g_boundary.get("target_pool_not_reduced_to_current_second_upstream") is True
        and stage18g_boundary.get("i2pnet_trainval_pool_requires_real_T_prop_materialization") is True
        and stage18g_boundary.get("i2pnet_U3_pool_ready_is_not_zero_shot_transfer_success") is True
        and stage18g_boundary.get("full_upstream_generalization_requires_U3_full_common_input_ready") is True
        and stage18g_boundary.get("rank0_only_in_common_input_main") is True
        and stage18g_boundary.get("native_extra_candidates_are_supplement_only") is True,
        {
            "target_common_input_pool": stage18g.get("target_common_input_pool"),
            "current_executable_pool": stage18g.get("current_executable_pool"),
            "coverage": stage18g.get("coverage"),
            "claim_boundary": stage18g_boundary,
        },
        severity="P1",
    )

    stage18h = data["stage18h_i2pnet_natural"]
    stage18h_counts = stage18h.get("primary_effect_label_counts") or {}
    stage18h_count_sum = sum(int(stage18h_counts.get(label, 0) or 0) for label in ("beneficial", "harmful", "no_risk_change"))
    stage18h_full = stage18h.get("full_pool_effect_labels_materialized") is True
    add(
        obligations,
        "Stage18H materializes I2PNet-natural direct-writeback labels separately from frozen-policy transfer",
        stage18h.get("audit_ready") is True
        and stage18h.get("stage") == "stage18h_i2pnet_natural_direct_writeback_effect_labels"
        and stage18h.get("protocol") == "I2PNet-natural"
        and stage18h.get("target_common_input_pool") == 34149
        and stage18h.get("rank0_only") is True
        and stage18h.get("T_prop_convention") == "fixed_absolute_pred"
        and stage18h.get("labels_used_for_convention_selection") is False
        and stage18h.get("policy_executed") is False
        and stage18h.get("threshold_retuned") is False
        and stage18h.get("stage10_policy_changed") is False
        and stage18h.get("stage10_12_main_table_changed") is False
        and stage18h.get("frozen_policy_audit_materialized") is False
        and 0 < int(stage18h.get("effect_label_rows", 0) or 0) <= 34149
        and int(stage18h.get("metric_harm_rows", 0) or 0) == int(stage18h.get("effect_label_rows", 0) or 0)
        and stage18h_count_sum == int(stage18h.get("effect_label_rows", 0) or 0)
        and (not stage18h_full or (stage18h.get("ready") is True and int(stage18h.get("effect_label_rows", 0) or 0) == 34149)),
        {
            "ready": stage18h.get("ready"),
            "metric_harm_rows": stage18h.get("metric_harm_rows"),
            "effect_label_rows": stage18h.get("effect_label_rows"),
            "primary_effect_label_counts": stage18h_counts,
            "full_pool_effect_labels_materialized": stage18h.get("full_pool_effect_labels_materialized"),
            "claim_boundary": stage18h.get("claim_boundary"),
        },
        severity="P1",
    )

    stage18i = data["stage18i_i2pnet_natural"]
    stage18i_raw = data["stage18i_i2pnet_natural_raw"]
    stage18i_table = data["stage18i_i2pnet_natural_table"]
    direct_counts = stage18i.get("direct_writeback_counts") or {}
    accepted_counts = stage18i.get("accepted_counts") or {}
    stage18i_boundary = stage18i.get("claim_boundary") or {}
    bucket_counts = stage18i_raw.get("overall_policy_bucket_counts") or {}
    r0_counts = bucket_counts.get("R0_safe_accept") or {}
    add(
        obligations,
        "Stage18I materializes I2PNet-natural frozen-policy supplement evidence without policy retuning or main-table merge",
        stage18i.get("ready") is True
        and stage18i.get("audit_ready") is True
        and stage18i.get("stage") == "stage18i_i2pnet_natural_frozen_policy_audit"
        and stage18i.get("protocol") == "I2PNet-natural"
        and stage18i.get("target_common_input_pool") == 34149
        and stage18i.get("canonical_full_pool") == 34149
        and stage18i.get("policy_rows") == 34149
        and stage18i.get("unique_samples") == 34149
        and stage18i.get("rank0_only") is True
        and stage18i.get("policy_changed") is False
        and stage18i.get("stage10_policy_changed") is False
        and stage18i.get("threshold_retuned") is False
        and stage18i.get("labels_used_for_policy_execution") is False
        and stage18i.get("stage18h_labels_used_for_audit_only") is True
        and stage18i.get("stage18i_accept_merged_into_main_table") is False
        and stage18i.get("accepted_definition") == "R0_safe_accept"
        and stage18i.get("transfer_status") == "clean_transfer_with_supplement_level_coverage"
        and int(direct_counts.get("rows", 0) or 0) == 34149
        and int(direct_counts.get("beneficial", 0) or 0) == 2521
        and int(direct_counts.get("harmful", 0) or 0) == 3848
        and int(direct_counts.get("no_risk_change", 0) or 0) == 27780
        and int(accepted_counts.get("rows", 0) or 0) == 186
        and int(accepted_counts.get("beneficial", 0) or 0) == 186
        and int(accepted_counts.get("harmful", 0) or 0) == 0
        and int(accepted_counts.get("no_risk_change", 0) or 0) == 0
        and int(accepted_counts.get("missing", 0) or 0) == 0
        and int(stage18i.get("stage18f_compatible_rows", 0) or 0) == 4918
        and int(stage18i.get("stage18h_rank0_compatible_subset", 0) or 0) == 2463
        and stage18i_boundary.get("stage10_main_table_unchanged") is True
        and stage18i_boundary.get("high_conf_quality_buckets_diagnostic_only") is True
        and stage18i_boundary.get("compatible_subset_diagnostic_only") is True
        and stage18i_raw.get("ready") is True
        and stage18i_raw.get("source_scope") == "stage18i_i2pnet_natural_full_common_input"
        and int(stage18i_raw.get("validation_rows", 0) or 0) == 34149
        and int(r0_counts.get("rows", 0) or 0) == 186
        and stage18i_table.get("ready") is True
        and stage18i_table.get("source_scope") == "stage18i_i2pnet_natural_full_common_input"
        and len(stage18i_table.get("rows") or []) == 34149,
        {
            "transfer_status": stage18i.get("transfer_status"),
            "direct_writeback_counts": direct_counts,
            "accepted_counts": accepted_counts,
            "stage18f_compatible_rows": stage18i.get("stage18f_compatible_rows"),
            "stage18h_rank0_compatible_subset": stage18i.get("stage18h_rank0_compatible_subset"),
            "claim_boundary": stage18i_boundary,
        },
        severity="P1",
    )

    stage21a = data["stage21a_certificate_compiler"]
    stage21a_checks = stage21a.get("checks") or {}
    stage21a_boundary = stage21a.get("claim_boundary") or {}
    compiled_full = stage21a.get("compiled_full_counts") or {}
    compiled_i2pnet = stage21a.get("compiled_i2pnet_counts") or {}
    add(
        obligations,
        "Stage21-A compiler is a bounded methodization audit without Stage10 policy mutation",
        stage21a.get("ready") is True
        and stage21a.get("stage") == "stage21a_safety_certificate_compiler"
        and stage21a.get("result_level") in {"A-level", "B-level", "C-level", "Fail"}
        and stage21a_checks.get("policy_changed") is False
        and stage21a_checks.get("stage10_main_table_unchanged") is True
        and stage21a_checks.get("stage10_main_anchor_consistent") is True
        and stage21a_checks.get("labels_used_for_policy_execution") is False
        and stage21a_checks.get("threshold_retuned") is False
        and stage21a_checks.get("full_pool_used_for_compilation") is False
        and stage21a_checks.get("scene_split_overlap") is False
        and stage21a_checks.get("forbidden_leakage_fields_used") == []
        and stage21a_boundary.get("methodization_audit") is True
        and stage21a_boundary.get("stage10_main_table_unchanged") is True
        and stage21a_boundary.get("stage21a_accept_merged_into_stage10_main_table") is False
        and stage21a_boundary.get("labels_used_for_policy_execution") is False
        and stage21a_boundary.get("labels_used_for_calibration_search") is True
        and stage21a_boundary.get("full_pool_used_for_compilation") is False
        and stage21a_boundary.get("heldout_used_for_compilation") is False
        and stage21a_boundary.get("i2pnet_used_for_compilation") is False,
        {
            "result_level": stage21a.get("result_level"),
            "compiled_full_counts": compiled_full,
            "compiled_i2pnet_counts": compiled_i2pnet,
            "checks": stage21a_checks,
            "claim_boundary": stage21a_boundary,
        },
        severity="P1",
    )

    stage21b = data["stage21b_token_evidence"]
    stage21b_checks = stage21b.get("checks") or {}
    stage21b_boundary = stage21b.get("claim_boundary") or {}
    stage21b_coverage = stage21b.get("coverage_audit") or {}
    stage21b_leakage = stage21b.get("leakage_checks") or {}
    stage21b_findings = stage21b.get("audit_findings") or {}
    stage21b_subthreshold = stage21b_findings.get("subthreshold_clean_certificate_diagnostic") or {}
    add(
        obligations,
        "Stage21-B token evidence head is a bounded learning audit without Stage10 policy mutation",
        stage21b.get("ready") is True
        and stage21b.get("stage") == "stage21b_token_evidence_head"
        and stage21b.get("result_level") in {"A-level", "B-level", "C-level", "Fail"}
        and stage21b_checks.get("policy_changed") is False
        and stage21b_checks.get("stage10_main_table_unchanged") is True
        and stage21b_checks.get("stage10_main_anchor_consistent") is True
        and stage21b_checks.get("labels_used_for_policy_execution") is False
        and stage21b_checks.get("buckets_used_for_policy_execution") is False
        and stage21b_checks.get("threshold_retuned") is False
        and stage21b_checks.get("threshold_source_calibration_only") is True
        and stage21b_checks.get("full_pool_used_for_training") is False
        and stage21b_checks.get("full_pool_used_for_threshold_selection") is False
        and stage21b_checks.get("validation_used_for_threshold_selection") is False
        and stage21b_checks.get("heldout_used_for_threshold_selection") is False
        and stage21b_checks.get("i2pnet_used_for_training") is False
        and stage21b_checks.get("i2pnet_used_for_threshold_selection") is False
        and stage21b_checks.get("scene_split_overlap") is False
        and stage21b_checks.get("forbidden_execution_fields_used") == []
        and stage21b_leakage.get("forbidden_execution_fields_used") == []
        and stage21b_leakage.get("labels_or_buckets_in_execution_features") is False
        and stage21b_leakage.get("labels_used_for_policy_execution") is False
        and stage21b_subthreshold.get("diagnostic_only") is True
        and stage21b_subthreshold.get("used_for_decision") is False
        and int(stage21b_subthreshold.get("non_trivial_min_accept", 0) or 0) >= 20
        and stage21b_boundary.get("methodization_audit") is True
        and stage21b_boundary.get("stage10_main_table_unchanged") is True
        and stage21b_boundary.get("stage21b_accept_merged_into_stage10_main_table") is False
        and stage21b_boundary.get("labels_used_for_policy_execution") is False
        and stage21b_boundary.get("full_pool_used_for_training") is False
        and stage21b_boundary.get("full_pool_used_for_threshold_selection") is False
        and stage21b_boundary.get("heldout_used_for_training") is False
        and stage21b_boundary.get("heldout_used_for_threshold_selection") is False
        and stage21b_boundary.get("i2pnet_used_for_training") is False
        and stage21b_boundary.get("i2pnet_used_for_threshold_selection") is False
        and stage21b_boundary.get("stage21a_remains_boundary_evidence") is True
        and int(stage21b_coverage.get("stage10_policy_rows", 0) or 0) == 68298
        and int(stage21b_coverage.get("stage10_token_rows_available", 0) or 0) == 64850
        and int(stage21b_coverage.get("i2pnet_policy_rows", 0) or 0) == 34149
        and int(stage21b_coverage.get("i2pnet_token_rows_available", 0) or 0) == 32430,
        {
            "result_level": stage21b.get("result_level"),
            "audit_findings": stage21b.get("audit_findings"),
            "full_counts": stage21b.get("full_counts"),
            "i2pnet_counts": stage21b.get("i2pnet_counts"),
            "coverage_audit": stage21b_coverage,
            "checks": stage21b_checks,
            "claim_boundary": stage21b_boundary,
        },
        severity="P1",
    )

    stage21c = data["stage21c_clause_veto"]
    stage21c_checks = stage21c.get("checks") or {}
    stage21c_boundary = stage21c.get("claim_boundary") or {}
    stage21c_full = stage21c.get("full_counts") or {}
    stage21c_heldout = stage21c.get("heldout_counts") or {}
    stage21c_i2pnet = stage21c.get("i2pnet_counts") or {}
    add(
        obligations,
        "Stage21-C clause/veto induction is a bounded structure audit without Stage10 policy mutation",
        stage21c.get("ready") is True
        and stage21c.get("stage") == "stage21c_clause_veto_induction"
        and stage21c.get("result_level") in {"A-level", "B-level", "C-level", "Fail"}
        and stage21c_checks.get("policy_changed") is False
        and stage21c_checks.get("stage10_main_table_unchanged") is True
        and stage21c_checks.get("stage10_main_anchor_consistent") is True
        and stage21c_checks.get("labels_used_for_policy_execution") is False
        and stage21c_checks.get("threshold_retuned") is False
        and stage21c_checks.get("full_pool_used_for_threshold_selection") is False
        and stage21c_checks.get("validation_used_for_threshold_selection") is False
        and stage21c_checks.get("heldout_used_for_threshold_selection") is False
        and stage21c_checks.get("i2pnet_used_for_threshold_selection") is False
        and stage21c_checks.get("stage21b_scores_used_for_execution") is False
        and stage21c_checks.get("forbidden_leakage_fields_used") == []
        and stage21c_boundary.get("methodization_audit") is True
        and stage21c_boundary.get("stage10_main_table_unchanged") is True
        and stage21c_boundary.get("stage21c_accept_merged_into_stage10_main_table") is False
        and stage21c_boundary.get("labels_used_for_policy_execution") is False
        and stage21c_boundary.get("full_pool_used_for_threshold_selection") is False
        and stage21c_boundary.get("heldout_used_for_threshold_selection") is False
        and stage21c_boundary.get("i2pnet_used_for_threshold_selection") is False
        and stage21c_boundary.get("stage21a_remains_boundary_evidence") is True
        and stage21c_boundary.get("stage21b_remains_learning_boundary_evidence") is True
        and int(stage21c_full.get("beneficial", 0) or 0) == 6
        and int(stage21c_full.get("harmful", 0) or 0) == 1
        and int(stage21c_full.get("no_risk_change", 0) or 0) == 11
        and int(stage21c_heldout.get("harmful", 0) or 0) == 1
        and int(stage21c_heldout.get("no_risk_change", 0) or 0) == 10
        and int(stage21c_i2pnet.get("beneficial", 0) or 0) == 3
        and int(stage21c_i2pnet.get("harmful", 0) or 0) == 4
        and int(stage21c_i2pnet.get("no_risk_change", 0) or 0) == 17,
        {
            "result_level": stage21c.get("result_level"),
            "full_counts": stage21c_full,
            "heldout_counts": stage21c_heldout,
            "i2pnet_counts": stage21c_i2pnet,
            "checks": stage21c_checks,
            "claim_boundary": stage21c_boundary,
        },
        severity="P1",
    )

    stage22c = data["stage22c_topm_label_materialization"]
    stage22c_boundary = stage22c.get("execution_boundary") or {}
    stage22c_metric_audit = stage22c.get("metric_audit") or {}
    stage22c_rank0 = stage22c.get("primary_rank0_bank_oracle") or {}
    stage22c_topm = stage22c.get("primary_topm_bank_oracle") or {}
    stage22c_i2p = stage22c.get("i2pnet_topm_oracle") or {}
    add(
        obligations,
        "Stage22-C materializes I2PNet rank1/top-m labels as offline audit/training evidence only",
        stage22c.get("ready") is True
        and stage22c.get("stage") == "stage22c_i2pnet_topm_label_materialization"
        and stage22c.get("smoke_only") is False
        and int(stage22c.get("sample_rows", 0) or 0) == 34149
        and int(stage22c.get("topm_manifest_rows", 0) or 0) == 34149
        and int(stage22c.get("metric_harm_rows", 0) or 0) == 34149
        and int(stage22c.get("topm_effect_label_rows", 0) or 0) == 34149
        and int(stage22c.get("i2pnet_topm_label_table_rows", 0) or 0) == 68298
        and int(stage22c.get("label_missing_rows_after_stage22c", -1)) == 0
        and stage22c_metric_audit.get("ready") is True
        and int(stage22c_metric_audit.get("missing_result_rows", -1)) == 0
        and int(stage22c_rank0.get("beneficial", 0) or 0) >= 4586
        and int(stage22c_topm.get("beneficial", 0) or 0) >= int(stage22c_rank0.get("beneficial", 0) or 0)
        and int(stage22c_topm.get("harmful", -1)) == 0
        and int(stage22c_topm.get("no_risk_change", -1)) == 0
        and int(stage22c_i2p.get("harmful", -1)) == 0
        and int(stage22c_i2p.get("no_risk_change", -1)) == 0
        and stage22c_boundary.get("labels_used_for_training_or_audit") is True
        and stage22c_boundary.get("labels_used_for_policy_execution") is False
        and stage22c_boundary.get("oracle_used_for_policy_execution") is False
        and stage22c_boundary.get("policy_changed") is False
        and stage22c_boundary.get("threshold_retuned") is False
        and stage22c_boundary.get("stage10_main_table_unchanged") is True
        and stage22c_boundary.get("generated_new_extrinsics") is False
        and stage22c_boundary.get("downstream_used_for_policy_execution") is False,
        {
            "rank1_rows": stage22c.get("topm_effect_label_rows"),
            "i2pnet_topm_oracle": stage22c_i2p,
            "topm_bank_oracle": stage22c_topm,
            "boundary": stage22c_boundary,
        },
        severity="P1",
    )

    stage23c = data["stage23c_rank0_moat"]
    stage23c_checks = stage23c.get("checks") or {}
    stage23c_primary = stage23c.get("primary_audit") or {}
    stage23c_heldout = stage23c_primary.get("source_arbitration_top500_heldout") or {}
    stage23c2 = data["stage23c2_no_risk_autopsy"]
    stage23c2_checks = stage23c2.get("checks") or {}
    stage23c2_buckets = stage23c2.get("primary_false_moat_bucket_counts") or {}
    stage23c2_heldout = stage23c2.get("heldout_top500_counts") or {}
    add(
        obligations,
        "Stage23-C/C2 remain diagnostic score and autopsy evidence without executable policy mutation",
        stage23c.get("ready") is True
        and stage23c.get("stage") == "stage23c_rank0_moat_ranker_diagnostic"
        and stage23c.get("result_level") == "DiagnosticBlockedHeldoutTop500Contaminated"
        and int(stage23c_heldout.get("beneficial", 0) or 0) == 77
        and int(stage23c_heldout.get("harmful", 0) or 0) == 0
        and int(stage23c_heldout.get("no_risk_change", 0) or 0) == 423
        and stage23c_checks.get("threshold_selected_for_policy") is False
        and stage23c_checks.get("new_accepts") == 0
        and stage23c_checks.get("labels_used_for_policy_execution") is False
        and stage23c2.get("ready") is True
        and stage23c2.get("stage") == "stage23c2_no_risk_contamination_autopsy"
        and stage23c2.get("result_level") == "NoRiskAutopsyReady"
        and int(stage23c2.get("heldout_top500_no_risk_count", 0) or 0) == 423
        and int(stage23c2_heldout.get("beneficial", 0) or 0) == 77
        and int(stage23c2_heldout.get("harmful", 0) or 0) == 0
        and int(stage23c2_heldout.get("no_risk_change", 0) or 0) == 423
        and int(stage23c2_buckets.get("hazard_score_too_low", 0) or 0) == 423
        and int(stage23c2_buckets.get("split_distribution_shift", 0) or 0) == 423
        and int(stage23c2_buckets.get("positive_evidence_high_but_no_actual_gain", 0) or 0) == 395
        and int(stage23c2_buckets.get("evidence_complete_but_semantically_uninformative", 0) or 0) == 392
        and int(stage23c2_buckets.get("counterpart_relation_misleading", 0) or 0) == 341
        and int(stage23c2_buckets.get("uncertainty_score_too_low", -1)) == 0
        and stage23c2_checks.get("policy_changed") is False
        and stage23c2_checks.get("threshold_retuned") is False
        and stage23c2_checks.get("threshold_selected_for_policy") is False
        and stage23c2_checks.get("new_accepts") == 0
        and stage23c2_checks.get("stage10_main_table_unchanged") is True
        and stage23c2_checks.get("stage18i_supplement_table_unchanged") is True
        and stage23c2_checks.get("labels_used_for_policy_execution") is False
        and stage23c2_checks.get("new_selector_trained") is False
        and stage23c2_checks.get("stage23d_entered") is False,
        {
            "stage23c_result_level": stage23c.get("result_level"),
            "stage23c_heldout_top500": stage23c_heldout,
            "stage23c_checks": stage23c_checks,
            "stage23c2_result_level": stage23c2.get("result_level"),
            "stage23c2_heldout_top500": stage23c2_heldout,
            "stage23c2_bucket_counts": stage23c2_buckets,
            "stage23c2_checks": stage23c2_checks,
        },
        severity="P1",
    )

    stage23c3 = data["stage23c3_split_stability"]
    stage23c3_checks = stage23c3.get("checks") or {}
    stage23c3_primary = stage23c3.get("primary_audit") or {}
    stage23c3_baseline = stage23c3_primary.get("baseline_heldout_top500") or {}
    stage23c3_heldout = stage23c3_primary.get("primary_heldout_top500") or {}
    stage23c3_delta = stage23c3_primary.get("primary_heldout_top500_delta_vs_baseline") or {}
    add(
        obligations,
        "Stage23-C3 remains a mixed diagnostic no-gain head audit and does not authorize Stage23-D",
        stage23c3.get("ready") is True
        and stage23c3.get("stage") == "stage23c3_split_stable_no_gain_head_diagnostic"
        and stage23c3.get("result_level") == "NoGainHeadDiagnosticMixedStillBlocked"
        and int(stage23c3_baseline.get("beneficial", 0) or 0) == 77
        and int(stage23c3_baseline.get("harmful", 0) or 0) == 0
        and int(stage23c3_baseline.get("no_risk_change", 0) or 0) == 423
        and int(stage23c3_heldout.get("beneficial", 0) or 0) == 80
        and int(stage23c3_heldout.get("harmful", 0) or 0) == 1
        and int(stage23c3_heldout.get("no_risk_change", 0) or 0) == 419
        and int(stage23c3_delta.get("beneficial_delta", 0) or 0) == 3
        and int(stage23c3_delta.get("harmful_delta", 0) or 0) == 1
        and int(stage23c3_delta.get("no_risk_delta", 0) or 0) == -4
        and int(stage23c3_delta.get("clean_prefix_delta", 0) or 0) == 0
        and stage23c3_checks.get("policy_changed") is False
        and stage23c3_checks.get("threshold_retuned") is False
        and stage23c3_checks.get("threshold_selected_for_policy") is False
        and stage23c3_checks.get("new_accepts") == 0
        and stage23c3_checks.get("stage10_main_table_unchanged") is True
        and stage23c3_checks.get("stage18i_supplement_table_unchanged") is True
        and stage23c3_checks.get("generated_new_extrinsics") is False
        and stage23c3_checks.get("downstream_rerun") is False
        and stage23c3_checks.get("diagnostic_heads_trained") is True
        and stage23c3_checks.get("new_executable_selector_trained") is False
        and stage23c3_checks.get("labels_used_for_policy_execution") is False
        and stage23c3_checks.get("heldout_used_for_training") is False
        and stage23c3_checks.get("heldout_used_for_threshold_selection") is False
        and stage23c3_checks.get("stage23d_entered") is False
        and stage23c3_checks.get("stage23d_ready") is False,
        {
            "stage23c3_result_level": stage23c3.get("result_level"),
            "stage23c3_baseline_heldout_top500": stage23c3_baseline,
            "stage23c3_primary_heldout_top500": stage23c3_heldout,
            "stage23c3_delta": stage23c3_delta,
            "stage23c3_checks": stage23c3_checks,
        },
        severity="P1",
    )

    stage23qa = data["stage23qa_substrate_integrity"]
    stage23qa_checks = stage23qa.get("checks") or {}
    stage23qa_candidate = stage23qa.get("candidate_alignment_summary") or {}
    stage23qa_arbitration = stage23qa.get("arbitration_reconstruction_summary") or {}
    stage23qa_split = stage23qa.get("split_protocol_summary") or {}
    stage23qa_feature = stage23qa.get("feature_leakage_summary") or {}
    stage23qa_topk = stage23qa.get("topk_reproduction_summary") or {}
    add(
        obligations,
        "Stage23-QA verifies the Stage23 substrate before C4 and records only caveated integrity evidence",
        stage23qa.get("ready") is True
        and stage23qa.get("stage") == "stage23qa_substrate_integrity_audit"
        and stage23qa.get("result_level") == "MinorIssuesProceedWithCaveats"
        and stage23qa.get("main_verdict") == "MinorIssuesProceedWithCaveats"
        and int(stage23qa.get("blocking_issue_count", -1)) == 0
        and int(stage23qa.get("warning_issue_count", -1)) == 3
        and int(stage23qa_candidate.get("stage23b_rows", 0) or 0) == 136596
        and int(stage23qa_candidate.get("rank0_rows", 0) or 0) == 68298
        and int(stage23qa_candidate.get("rank0_samples", 0) or 0) == 34149
        and int(stage23qa_candidate.get("rank0_samples_with_exact_bevcalib_i2pnet_pair", 0) or 0) == 34149
        and int(stage23qa_arbitration.get("stage23c_recomputed_rows", 0) or 0) == 34149
        and int(stage23qa_arbitration.get("stage23c3_recomputed_rows", 0) or 0) == 34149
        and int(stage23qa_split.get("blocking", 1)) == 0
        and int(stage23qa_split.get("warning", 0) or 0) == 1
        and int(stage23qa_feature.get("blocking", 1)) == 0
        and int(stage23qa_feature.get("warning", 0) or 0) == 2
        and int(stage23qa_topk.get("blocking", 1)) == 0
        and stage23qa_checks.get("policy_changed") is False
        and stage23qa_checks.get("threshold_retuned") is False
        and stage23qa_checks.get("threshold_selected_for_policy") is False
        and stage23qa_checks.get("new_accepts") == 0
        and stage23qa_checks.get("stage10_main_table_unchanged") is True
        and stage23qa_checks.get("stage18i_supplement_table_unchanged") is True
        and stage23qa_checks.get("generated_new_extrinsics") is False
        and stage23qa_checks.get("downstream_rerun") is False
        and stage23qa_checks.get("labels_used_for_policy_execution") is False
        and stage23qa_checks.get("new_model_trained") is False
        and stage23qa_checks.get("stage23c4_entered") is False
        and stage23qa_checks.get("stage23d_entered") is False
        and stage23qa_checks.get("stage23qa_is_substrate_integrity_evidence") is True
        and stage23qa_checks.get("stage23qa_is_policy_evidence") is False
        and stage23qa_checks.get("stage23c3_validation_metrics_are_development_diagnostic") is True,
        {
            "stage23qa_result_level": stage23qa.get("result_level"),
            "stage23qa_blocking_issue_count": stage23qa.get("blocking_issue_count"),
            "stage23qa_warning_issue_count": stage23qa.get("warning_issue_count"),
            "stage23qa_candidate_alignment_summary": stage23qa_candidate,
            "stage23qa_arbitration_reconstruction_summary": stage23qa_arbitration,
            "stage23qa_topk_reproduction_summary": stage23qa_topk,
            "stage23qa_checks": stage23qa_checks,
        },
        severity="P1",
    )

    stage23c4 = data["stage23c4_representation_bottleneck"]
    stage23c4_checks = stage23c4.get("checks") or {}
    stage23c4_dataset = stage23c4.get("dataset") or {}
    stage23c4_query_counts = stage23c4_dataset.get("query_group_counts") or {}
    stage23c4_clean = stage23c4.get("clean_prefix_upper_bound_summary") or {}
    stage23c4_c3_delta = stage23c4.get("c3_delta_summary") or {}
    stage23c4_claim = stage23c4.get("claim_boundary") or {}
    add(
        obligations,
        "Stage23-C4 audits legal-feature separability and keeps the result diagnostic-only",
        stage23c4.get("ready") is True
        and stage23c4.get("stage") == "stage23c4_legal_feature_separability_audit"
        and stage23c4.get("result_level") == "MixedNeedEvidenceAndProtocol"
        and stage23c4.get("main_verdict") == "MixedNeedEvidenceAndProtocol"
        and stage23c4.get("recommended_next_stage")
        == "Stage23-C5 targeted verifier plus Stage24-A targeted evidence enrichment"
        and stage23c4.get("qa_caveat_acknowledged") is True
        and stage23c4.get("validation_treated_as_development_diagnostic") is True
        and stage23c4.get("heldout_audit_only") is True
        and int(stage23c4_dataset.get("rank0_rows", 0) or 0) == 68298
        and int(stage23c4_dataset.get("rank0_samples", 0) or 0) == 34149
        and int(stage23c4_dataset.get("development_rows", 0) or 0) == 54678
        and int(stage23c4_dataset.get("heldout_rows", 0) or 0) == 13620
        and int(stage23c4_query_counts.get("stage23c_heldout_top500_no_risk_false_moat", 0) or 0) == 423
        and int(stage23c4_query_counts.get("stage23c3_heldout_top500_no_risk_false_moat", 0) or 0) == 419
        and int(stage23c4_query_counts.get("stage10_accepted_332_beneficial_anchors", 0) or 0) == 332
        and int(stage23c4_clean.get("best_heldout_clean_prefix", 0) or 0) == 36
        and int(stage23c4_clean.get("best_heldout_top500_contamination", 0) or 0) == 408
        and int(stage23c4_c3_delta.get("stage23c_heldout_top500_no_risk", 0) or 0) == 423
        and int(stage23c4_c3_delta.get("stage23c3_heldout_top500_no_risk", 0) or 0) == 419
        and int(stage23c4_c3_delta.get("false_moat_suppressed", 0) or 0) == 32
        and int(stage23c4_c3_delta.get("false_moat_remained", 0) or 0) == 391
        and int(stage23c4_c3_delta.get("harmful_introduced_count", 0) or 0) == 1
        and stage23c4_checks.get("policy_changed") is False
        and stage23c4_checks.get("threshold_retuned") is False
        and stage23c4_checks.get("threshold_selected_for_policy") is False
        and stage23c4_checks.get("new_accepts") == 0
        and stage23c4_checks.get("stage10_main_table_unchanged") is True
        and stage23c4_checks.get("stage18i_supplement_table_unchanged") is True
        and stage23c4_checks.get("generated_new_extrinsics") is False
        and stage23c4_checks.get("downstream_rerun") is False
        and stage23c4_checks.get("new_executable_selector_trained") is False
        and stage23c4_checks.get("labels_used_for_policy_execution") is False
        and stage23c4_checks.get("validation_used_as_development_diagnostic") is True
        and stage23c4_checks.get("validation_used_as_pure_validation") is False
        and stage23c4_checks.get("heldout_used_for_training") is False
        and stage23c4_checks.get("heldout_used_for_threshold_selection") is False
        and stage23c4_checks.get("stage23d_entered") is False
        and stage23c4_checks.get("stage23d_ready") is False
        and stage23c4_checks.get("stage23c4_is_representation_bottleneck_audit") is True
        and stage23c4_checks.get("stage23c4_is_policy_evidence") is False
        and stage23c4_checks.get("forbidden_execution_feature_keys") == []
        and stage23c4_claim.get("stage23c4_is_diagnostic_separability_audit") is True
        and stage23c4_claim.get("stage23c4_is_not_executable_policy") is True
        and stage23c4_claim.get("stage23c4_accept_merged_into_stage10_main_table") is False
        and stage23c4_claim.get("stage23d_not_entered") is True
        and stage23c4_claim.get("heldout_is_audit_only") is True
        and stage23c4_claim.get("validation_metrics_are_development_diagnostic") is True,
        {
            "stage23c4_result_level": stage23c4.get("result_level"),
            "stage23c4_main_verdict": stage23c4.get("main_verdict"),
            "stage23c4_clean_prefix_upper_bound_summary": stage23c4_clean,
            "stage23c4_c3_delta_summary": stage23c4_c3_delta,
            "stage23c4_checks": stage23c4_checks,
        },
        severity="P1",
    )

    stage23l = data["stage23l_label_objective"]
    stage23l_checks = stage23l.get("checks") or {}
    stage23l_c = stage23l.get("stage23c_reinterpretation") or {}
    stage23l_c3 = stage23l.get("stage23c3_reinterpretation") or {}
    stage23l_semantics = stage23l.get("norisk_semantics_summary") or {}
    add(
        obligations,
        "Stage23-L separates strict-benefit from safe-nondegrading objectives without policy mutation",
        stage23l.get("ready") is True
        and stage23l.get("stage") == "stage23l_label_objective_sensitivity"
        and stage23l.get("result_level") == "ObjectiveMismatchLikely"
        and stage23l.get("main_verdict") == "ObjectiveMismatchLikely"
        and int(stage23l_c.get("beneficial", 0) or 0) == 77
        and int(stage23l_c.get("harmful", 0) or 0) == 0
        and int(stage23l_c.get("no_risk_change", 0) or 0) == 423
        and stage23l_c.get("strict_clean") is False
        and int(stage23l_c.get("strict_contamination", 0) or 0) == 423
        and approx(stage23l_c.get("strict_contamination_rate"), 0.846)
        and stage23l_c.get("safe_clean") is True
        and int(stage23l_c.get("safe_rows", 0) or 0) == 500
        and int(stage23l_c.get("unsafe_rows", -1)) == 0
        and approx(stage23l_c.get("benefit_rate"), 0.154)
        and int(stage23l_c.get("safe_nondegrading_prefix_length", 0) or 0) == 603
        and int(stage23l_c.get("first_harmful_rank", 0) or 0) == 604
        and int(stage23l_c3.get("beneficial", 0) or 0) == 80
        and int(stage23l_c3.get("harmful", 0) or 0) == 1
        and int(stage23l_c3.get("no_risk_change", 0) or 0) == 419
        and stage23l_c3.get("safe_clean") is False
        and int(stage23l_c3.get("safe_nondegrading_prefix_length", 0) or 0) == 441
        and int(stage23l_c3.get("first_harmful_rank", 0) or 0) == 442
        and stage23l_semantics.get("stage18h_no_risk_actions") == ["indifferent"]
        and approx(stage23l_semantics.get("stage18h_no_risk_max_abs_delta_h"), 0.0)
        and stage23l_checks.get("policy_changed") is False
        and stage23l_checks.get("threshold_retuned") is False
        and stage23l_checks.get("threshold_selected_for_policy") is False
        and stage23l_checks.get("new_accepts") == 0
        and stage23l_checks.get("stage10_main_table_unchanged") is True
        and stage23l_checks.get("stage18i_supplement_table_unchanged") is True
        and stage23l_checks.get("generated_new_extrinsics") is False
        and stage23l_checks.get("downstream_rerun") is False
        and stage23l_checks.get("labels_used_for_policy_execution") is False
        and stage23l_checks.get("objective_changed_for_existing_results") is False
        and stage23l_checks.get("stage23l_is_objective_sensitivity_audit") is True
        and stage23l_checks.get("stage23l_is_policy_evidence") is False
        and stage23l_checks.get("stage23d_entered") is False
        and stage23l_checks.get("norisk_semantics_checks_passed") is True,
        {
            "stage23l_result_level": stage23l.get("result_level"),
            "stage23l_stage23c_reinterpretation": stage23l_c,
            "stage23l_stage23c3_reinterpretation": stage23l_c3,
            "stage23l_norisk_semantics": stage23l_semantics,
            "stage23l_checks": stage23l_checks,
        },
        severity="P1",
    )

    stage24_0 = data["stage24_0_workspace_substrate"]
    stage24_0_checks = stage24_0.get("checks") or {}
    stage24_0_candidate = stage24_0.get("candidate_alignment_summary") or {}
    stage24_0_label = stage24_0.get("label_source_summary") or {}
    stage24_0_leakage = stage24_0.get("execution_feature_leakage_summary") or {}
    stage24_0_split = stage24_0.get("split_integrity_summary") or {}
    stage24_0_critical = stage24_0.get("critical_number_reproduction_summary") or {}
    stage24_0_remote = stage24_0.get("remote_sync_summary") or {}
    stage24_0_oracle = stage24_0_critical.get("stage22c_topm_oracle") or {}
    stage24_0_c_heldout = stage24_0_critical.get("stage23c_heldout_top500") or {}
    stage24_0_c3_heldout = stage24_0_critical.get("stage23c3_heldout_top500") or {}
    stage24_0_c4_clean = stage24_0_critical.get("stage23c4_clean_prefix") or {}
    add(
        obligations,
        "Stage24-0 clears the RUDA substrate gate without starting selector training",
        stage24_0.get("ready") is True
        and stage24_0.get("stage") == "stage24_0_workspace_substrate_review"
        and stage24_0.get("result_level") == "SubstrateReadyForStage24A"
        and stage24_0.get("main_verdict") == "SubstrateReadyForStage24A"
        and int(stage24_0.get("blocking_issue_count", -1)) == 0
        and int(stage24_0_candidate.get("stage23b_rows", 0) or 0) == 136596
        and int(stage24_0_candidate.get("stage23b_samples", 0) or 0) == 34149
        and int(stage24_0_candidate.get("stage22c_i2pnet_topm_label_rows", 0) or 0) == 68298
        and int(stage24_0_label.get("final_label_rows", 0) or 0) == 136596
        and int(stage24_0_label.get("final_label_missing", -1)) == 0
        and int(stage24_0_leakage.get("blocking_leakage_count", -1)) == 0
        and int(stage24_0_split.get("sample_token_split_overlap", -1)) == 0
        and int(stage24_0_split.get("candidate_id_split_overlap", -1)) == 0
        and int(stage24_0_split.get("scene_name_split_overlap", -1)) == 0
        and int(stage24_0_split.get("effective_split_unfilled_rows", -1)) == 0
        and int(stage24_0_oracle.get("beneficial", 0) or 0) == 6280
        and int(stage24_0_oracle.get("harmful", -1)) == 0
        and int(stage24_0_oracle.get("no_risk_change", -1)) == 0
        and int(stage24_0_c_heldout.get("beneficial", 0) or 0) == 77
        and int(stage24_0_c_heldout.get("harmful", -1)) == 0
        and int(stage24_0_c_heldout.get("no_risk_change", 0) or 0) == 423
        and int(stage24_0_c3_heldout.get("beneficial", 0) or 0) == 80
        and int(stage24_0_c3_heldout.get("harmful", 0) or 0) == 1
        and int(stage24_0_c3_heldout.get("no_risk_change", 0) or 0) == 419
        and int(stage24_0_c4_clean.get("best_heldout_clean_prefix", 0) or 0) == 36
        and int(stage24_0_c4_clean.get("best_heldout_top500_contamination", 0) or 0) == 408
        and int(stage24_0_remote.get("blocking_remote_sync_gaps", -1)) == 0
        and stage24_0_checks.get("policy_changed") is False
        and stage24_0_checks.get("threshold_retuned") is False
        and stage24_0_checks.get("threshold_selected_for_policy") is False
        and stage24_0_checks.get("new_accepts") == 0
        and stage24_0_checks.get("labels_used_for_policy_execution") is False
        and stage24_0_checks.get("new_model_trained") is False
        and stage24_0_checks.get("ruda_training_started") is False
        and stage24_0_checks.get("stage24a_entered") is False
        and stage24_0_checks.get("stage24_0_is_substrate_gate") is True
        and stage24_0_checks.get("stage24_0_is_policy_evidence") is False
        and stage24_0_checks.get("stage23d_entered") is False
        and int(stage24_0_checks.get("final_label_missing", -1)) == 0
        and int(stage24_0_checks.get("split_overlap", -1)) == 0
        and int(stage24_0_checks.get("execution_feature_leakage", -1)) == 0
        and int(stage24_0_checks.get("remote_sync_gaps", -1)) == 0,
        {
            "stage24_0_result_level": stage24_0.get("result_level"),
            "stage24_0_candidate_alignment": stage24_0_candidate,
            "stage24_0_label_source": stage24_0_label,
            "stage24_0_split_integrity": stage24_0_split,
            "stage24_0_critical_numbers": {
                "stage22c_topm_oracle": stage24_0_oracle,
                "stage23c_heldout_top500": stage24_0_c_heldout,
                "stage23c3_heldout_top500": stage24_0_c3_heldout,
                "stage23c4_clean_prefix": stage24_0_c4_clean,
            },
            "stage24_0_checks": stage24_0_checks,
        },
        severity="P1",
    )

    stage24a = data["stage24a_observability_gap"]
    stage24a_checks = stage24a.get("checks") or {}
    stage24a_dataset = stage24a.get("dataset_summary") or {}
    stage24a_gap = stage24a.get("observability_gap") or {}
    stage24a_critical = stage24a.get("critical_number_reproduction_summary") or {}
    stage24a_oracle = stage24a_critical.get("stage22c_topm_oracle") or {}
    stage24a_c_full = stage24a_critical.get("stage23c_full_top500") or {}
    stage24a_c_heldout = stage24a_critical.get("stage23c_heldout_top500") or {}
    stage24a_c3_heldout = stage24a_critical.get("stage23c3_heldout_top500") or {}
    stage24a_c4_clean = stage24a_critical.get("stage23c4_clean_prefix") or {}
    stage24a_l_c = stage24a_critical.get("stage23l_stage23c_reinterpretation") or {}
    add(
        obligations,
        "Stage24-A confirms a diagnostic risk-utility observability gap without changing policy",
        stage24a.get("ready") is True
        and stage24a.get("stage") == "stage24a_observability_gap_audit"
        and stage24a.get("result_level") == "ObservabilityGapConfirmedProceedStage24B"
        and stage24a.get("main_verdict") == "ObservabilityGapConfirmedProceedStage24B"
        and stage24a.get("recommended_next_stage") == "Stage24-B targeted utility evidence"
        and int(stage24a_dataset.get("candidate_bank_rows", 0) or 0) == 136596
        and int(stage24a_dataset.get("candidate_bank_samples", 0) or 0) == 34149
        and int(stage24a_dataset.get("rank0_rows", 0) or 0) == 68298
        and int(stage24a_dataset.get("rank1_topm_rows", 0) or 0) == 68298
        and int(stage24a_dataset.get("final_label_missing", -1)) == 0
        and int(stage24a_critical.get("passed", 0) or 0) == 8
        and int(stage24a_critical.get("failed", -1)) == 0
        and int(stage24a_oracle.get("beneficial", 0) or 0) == 6280
        and int(stage24a_oracle.get("harmful", -1)) == 0
        and int(stage24a_oracle.get("no_risk_change", -1)) == 0
        and int(stage24a_c_full.get("beneficial", 0) or 0) == 500
        and int(stage24a_c_full.get("harmful", -1)) == 0
        and int(stage24a_c_full.get("no_risk_change", -1)) == 0
        and int(stage24a_c_heldout.get("beneficial", 0) or 0) == 77
        and int(stage24a_c_heldout.get("harmful", -1)) == 0
        and int(stage24a_c_heldout.get("no_risk_change", 0) or 0) == 423
        and int(stage24a_c3_heldout.get("beneficial", 0) or 0) == 80
        and int(stage24a_c3_heldout.get("harmful", 0) or 0) == 1
        and int(stage24a_c3_heldout.get("no_risk_change", 0) or 0) == 419
        and int(stage24a_c4_clean.get("best_heldout_clean_prefix", 0) or 0) == 36
        and int(stage24a_l_c.get("safe_nondegrading_prefix_length", 0) or 0) == 603
        and int(stage24a_l_c.get("first_harmful_rank", 0) or 0) == 604
        and float(stage24a_gap.get("harmful_vs_safe_heldout_auc", 0.0) or 0.0) > 0.98
        and float(stage24a_gap.get("beneficial_vs_no_risk_heldout_auc", 1.0) or 1.0) < 0.70
        and float(stage24a_gap.get("heldout_auc_gap_harmful_minus_utility", 0.0) or 0.0) > 0.29
        and float(stage24a_gap.get("heldout_ap_gap_harmful_minus_utility", 0.0) or 0.0) > 0.77
        and int(stage24a_gap.get("heldout_safe_prefix_from_t1", 0) or 0) == 7583
        and int(stage24a_gap.get("heldout_beneficial_prefix_from_t2", -1)) == 0
        and int(stage24a_gap.get("stage23c_heldout_false_moat_no_risk", 0) or 0) == 423
        and stage24a_checks.get("policy_changed") is False
        and stage24a_checks.get("threshold_retuned") is False
        and stage24a_checks.get("threshold_selected_for_policy") is False
        and stage24a_checks.get("new_accepts") == 0
        and stage24a_checks.get("new_model_trained_for_policy") is False
        and stage24a_checks.get("ruda_training_started") is False
        and stage24a_checks.get("labels_used_for_policy_execution") is False
        and stage24a_checks.get("heldout_used_for_training") is False
        and stage24a_checks.get("heldout_used_for_threshold_selection") is False
        and stage24a_checks.get("diagnostic_probe_trained") is True
        and stage24a_checks.get("critical_reproduction_failed") is False
        and not bool(stage24a_checks.get("forbidden_execution_feature_keys") or []),
        {
            "stage24a_result_level": stage24a.get("result_level"),
            "stage24a_observability_gap": stage24a_gap,
            "stage24a_dataset": stage24a_dataset,
            "stage24a_critical_numbers": {
                "stage22c_topm_oracle": stage24a_oracle,
                "stage23c_full_top500": stage24a_c_full,
                "stage23c_heldout_top500": stage24a_c_heldout,
                "stage23c3_heldout_top500": stage24a_c3_heldout,
                "stage23c4_clean_prefix": stage24a_c4_clean,
                "stage23l_stage23c_reinterpretation": stage24a_l_c,
            },
            "stage24a_checks": stage24a_checks,
        },
        severity="P1",
    )

    stage24b = data["stage24b_targeted_utility"]
    stage24b_checks = stage24b.get("checks") or {}
    stage24b_dataset = stage24b.get("dataset_summary") or {}
    stage24b_diag = stage24b.get("stage24b_diagnostic_summary") or {}
    stage24b_top500 = stage24b_diag.get("heldout_rank0_top500_counts") or {}
    stage24b_pass = stage24b.get("pass_criteria") or {}
    add(
        obligations,
        "Stage24-B targeted utility evidence remains mixed and blocks RUDA training",
        stage24b.get("ready") is True
        and stage24b.get("stage") == "stage24b_targeted_utility_evidence_audit"
        and stage24b.get("result_level") == "TargetedUtilityEvidenceMixedStillBlocked"
        and stage24b.get("main_verdict") == "TargetedUtilityEvidenceMixedStillBlocked"
        and stage24b.get("recommended_next_stage") == "redesign utility realization evidence before RUDA training"
        and int(stage24b_dataset.get("candidate_bank_rows", 0) or 0) == 136596
        and int(stage24b_dataset.get("candidate_bank_samples", 0) or 0) == 34149
        and int(stage24b_dataset.get("rank0_rows", 0) or 0) == 68298
        and int(stage24b_dataset.get("rank1_topm_rows", 0) or 0) == 68298
        and int(stage24b_dataset.get("final_label_missing", -1)) == 0
        and round(float(stage24b_diag.get("stage24a_beneficial_vs_no_risk_heldout_auc", 0.0) or 0.0), 4) == 0.6861
        and round(float(stage24b_diag.get("stage24a_beneficial_vs_no_risk_heldout_ap", 0.0) or 0.0), 4) == 0.1457
        and round(float(stage24b_diag.get("stage24b_beneficial_vs_no_risk_heldout_auc", 0.0) or 0.0), 4) == 0.6882
        and round(float(stage24b_diag.get("stage24b_beneficial_vs_no_risk_heldout_ap", 0.0) or 0.0), 4) == 0.1496
        and int(stage24b_diag.get("heldout_all_beneficial_clean_prefix", -1)) == 0
        and int(stage24b_diag.get("heldout_rank0_beneficial_clean_prefix", -1)) == 0
        and int(stage24b_top500.get("beneficial", 0) or 0) == 85
        and int(stage24b_top500.get("harmful", -1)) == 10
        and int(stage24b_top500.get("no_risk_change", 0) or 0) == 405
        and int(stage24b_diag.get("stage23c2_false_moat_total", 0) or 0) == 423
        and int(stage24b_diag.get("stage23c2_false_moat_remaining_in_stage24b_rank0_top500", -1)) == 113
        and int(stage24b_diag.get("stage23c2_false_moat_suppressed_from_stage24b_rank0_top500", 0) or 0) == 310
        and float(stage24b_diag.get("stage23c2_false_moat_suppression_rate", 0.0) or 0.0) > 0.73
        and stage24b_pass.get("heldout_auc_above_stage24a") is True
        and stage24b_pass.get("heldout_ap_above_stage24a") is True
        and stage24b_pass.get("stage23c2_false_moat_suppression_at_least_50pct") is True
        and stage24b_pass.get("beneficial_clean_prefix_at_least_200") is False
        and stage24b_pass.get("no_harmful_in_heldout_rank0_top500") is False
        and stage24b_pass.get("prewriteback_legality_audit_passed") is True
        and stage24b_checks.get("policy_changed") is False
        and stage24b_checks.get("threshold_retuned") is False
        and stage24b_checks.get("threshold_selected_for_policy") is False
        and stage24b_checks.get("new_accepts") == 0
        and stage24b_checks.get("new_model_trained_for_policy") is False
        and stage24b_checks.get("ruda_training_started") is False
        and stage24b_checks.get("labels_used_for_policy_execution") is False
        and stage24b_checks.get("heldout_used_for_training") is False
        and stage24b_checks.get("heldout_used_for_threshold_selection") is False
        and stage24b_checks.get("stage24b_is_targeted_utility_evidence_audit") is True
        and stage24b_checks.get("stage24b_is_policy_evidence") is False
        and not bool(stage24b_checks.get("forbidden_execution_feature_keys") or []),
        {
            "stage24b_result_level": stage24b.get("result_level"),
            "stage24b_diagnostic_summary": stage24b_diag,
            "stage24b_pass_criteria": stage24b_pass,
            "stage24b_checks": stage24b_checks,
        },
        severity="P1",
    )

    stage24b2 = data["stage24b2_utility_realization"]
    stage24b2_checks = stage24b2.get("checks") or {}
    stage24b2_dataset = stage24b2.get("dataset_summary") or {}
    stage24b2_dense = stage24b2_dataset.get("dense_summary") or {}
    stage24b2_counterfactual = stage24b2_dataset.get("counterfactual_support_delta") or {}
    stage24b2_temporal = stage24b2_dataset.get("temporal_neighbor_persistence") or {}
    stage24b2_source_rank = stage24b2.get("source_rank_contrast_repair") or {}
    stage24b2_diag = stage24b2.get("stage24b2_diagnostic_summary") or {}
    stage24b2_top500 = stage24b2_diag.get("safety_filtered_heldout_rank0_top500_counts") or {}
    stage24b2_pass = stage24b2.get("pass_criteria") or {}
    add(
        obligations,
        "Stage24-B2 improves utility observability but remains No-go for RUDA training",
        stage24b2.get("ready") is True
        and stage24b2.get("stage") == "stage24b2_utility_realization_redesign_audit"
        and stage24b2.get("result_level") == "UtilityRealizationRedesignNoGoRUDABlocked"
        and stage24b2.get("main_verdict") == "UtilityRealizationRedesignNoGoRUDABlocked"
        and stage24b2.get("go_nogo") == "NO_GO_RUDA"
        and int(stage24b2_dataset.get("candidate_bank_rows", 0) or 0) == 136596
        and int(stage24b2_dataset.get("candidate_bank_samples", 0) or 0) == 34149
        and int(stage24b2_dense.get("dense_rows", 0) or 0) == 97280
        and int(stage24b2_counterfactual.get("dense_summary_available_rows", 0) or 0) == 97280
        and int(stage24b2_counterfactual.get("aggregate_proxy_rows", 0) or 0) == 39316
        and int(stage24b2_temporal.get("rows_with_neighbor", 0) or 0) == 136596
        and int(stage24b2_source_rank.get("row_count", 0) or 0) == 34149
        and stage24b2_source_rank.get("empty_artifact_detected") is False
        and stage24b2_source_rank.get("b2_legal_contrast_uses_oracle_source_rank") is False
        and round(float(stage24b2_diag.get("stage24b2_beneficial_vs_no_risk_heldout_auc", 0.0) or 0.0), 4) == 0.7157
        and round(float(stage24b2_diag.get("stage24b2_beneficial_vs_no_risk_heldout_ap", 0.0) or 0.0), 4) == 0.1674
        and round(float(stage24b2_diag.get("stage24b2_harmful_vs_safe_heldout_auc", 0.0) or 0.0), 4) == 0.9808
        and int(stage24b2_top500.get("beneficial", 0) or 0) == 105
        and int(stage24b2_top500.get("harmful", -1)) == 0
        and int(stage24b2_top500.get("no_risk_change", 0) or 0) == 395
        and round(float(stage24b2_diag.get("safety_filtered_heldout_rank0_top500_benefit_rate", 0.0) or 0.0), 3)
        == 0.210
        and float(stage24b2_diag.get("benefit_rate_ratio_vs_stage23c", 0.0) or 0.0) < 2.0
        and int(stage24b2_diag.get("safety_filtered_heldout_rank0_clean_prefix", -1)) == 0
        and int(stage24b2_diag.get("stage23c2_false_moat_remaining_top500", -1)) == 72
        and stage24b2_pass.get("source_rank_contrast_file_nonempty") is True
        and stage24b2_pass.get("source_rank_contrast_row_count_audited") is True
        and stage24b2_pass.get("heldout_harmful_vs_safe_auc_at_least_0_95") is True
        and stage24b2_pass.get("safety_filtered_heldout_rank0_top500_harmful_zero") is True
        and stage24b2_pass.get("beneficial_vs_no_risk_heldout_auc_at_least_0_70") is True
        and stage24b2_pass.get("beneficial_vs_no_risk_heldout_auc_at_least_0_75") is False
        and stage24b2_pass.get("benefit_rate_at_least_2x_stage23c") is False
        and stage24b2_pass.get("clean_prefix_exceeds_stage23c4_36") is False
        and stage24b2_checks.get("policy_changed") is False
        and stage24b2_checks.get("threshold_retuned") is False
        and stage24b2_checks.get("threshold_selected_for_policy") is False
        and stage24b2_checks.get("new_accepts") == 0
        and stage24b2_checks.get("new_model_trained_for_policy") is False
        and stage24b2_checks.get("ruda_training_started") is False
        and stage24b2_checks.get("labels_used_for_policy_execution") is False
        and stage24b2_checks.get("heldout_used_for_training") is False
        and stage24b2_checks.get("heldout_used_for_threshold_selection") is False
        and stage24b2_checks.get("stage24b2_is_policy_evidence") is False,
        {
            "stage24b2_result_level": stage24b2.get("result_level"),
            "stage24b2_go_nogo": stage24b2.get("go_nogo"),
            "stage24b2_diagnostic_summary": stage24b2_diag,
            "stage24b2_pass_criteria": stage24b2_pass,
            "stage24b2_checks": stage24b2_checks,
        },
        severity="P1",
    )


def check_auxiliary_tables(obligations: list[dict[str, Any]], data: dict[str, Any]) -> None:
    stage15_topk = data["stage15_topk"]
    stage16_curve = data["stage16_curve"]
    stage16_2_curve = data["stage16_2_curve"]
    stage17_ablation = data["stage17_ablation"]

    stage15_by_k = {int(row["k"]): row for row in stage15_topk if row.get("k", "").isdigit()}
    add(
        obligations,
        "Stage 15 top-k table agrees with no clean SSL extension",
        5 in stage15_by_k
        and 50 in stage15_by_k
        and int(stage15_by_k[5]["beneficial"]) == 0
        and int(stage15_by_k[5]["harmful"]) == 0
        and int(stage15_by_k[5]["no_risk_change"]) == 5
        and int(stage15_by_k[50]["harmful"]) == 1,
        {"k5": stage15_by_k.get(5), "k50": stage15_by_k.get(50)},
        severity="P1",
    )
    first_stage16 = stage16_curve[0] if stage16_curve else {}
    add(
        obligations,
        "Stage 16 expansion curve is audit-only even when a diagnostic delta is zero-harmful",
        bool(first_stage16)
        and first_stage16.get("policy_action") == "audit_only_no_policy_merge"
        and first_stage16.get("baseline_preserved") == "True",
        {"first_row": first_stage16},
        severity="P1",
    )
    broad_learned_k2 = [
        row
        for row in stage16_2_curve
        if row.get("domain") == "broad_non_core_non_diagnostic"
        and row.get("score") == "learned_score"
        and row.get("delta_k") == "2"
    ]
    add(
        obligations,
        "Stage 16.2 expansion curve has harmful by learned-score top-2",
        len(broad_learned_k2) == 1
        and int(broad_learned_k2[0].get("delta_harmful", -1)) == 1
        and broad_learned_k2[0].get("policy_action") == "audit_only_no_policy_merge",
        {"broad_learned_k2": broad_learned_k2[0] if broad_learned_k2 else None},
        severity="P1",
    )
    stage17_top332 = [
        row
        for row in stage17_ablation
        if row.get("ablation") == "remove_calibration_accept_top332_by_field"
    ]
    add(
        obligations,
        "Stage 17 top-332 uncalibrated field is contaminated",
        len(stage17_top332) == 1
        and int(stage17_top332[0].get("embedded_full_accepted_beneficial", -1)) == 135
        and int(stage17_top332[0].get("embedded_full_accepted_harmful", -1)) == 17
        and int(stage17_top332[0].get("embedded_full_accepted_no_risk_change", -1)) == 180,
        {"stage17_top332": stage17_top332[0] if stage17_top332 else None},
        severity="P1",
    )


def context_is_negated(text: str, start: int, end: int) -> bool:
    context = text[max(0, start - 500) : min(len(text), end + 40)].lower()
    return any(marker in context for marker in NEGATION_MARKERS)


def check_active_docs(obligations: list[dict[str, Any]]) -> None:
    doc_texts = {rel(path): path.read_text(encoding="utf-8") for path in ACTIVE_DOCS if path.exists()}
    combined = "\n".join(doc_texts.values())
    required_phrases = [
        "332 beneficial / 0 harmful / 0 no-risk",
        "C_rule_projection_sufficient_statistic",
        "Stage17 constrained level-set acceptance field",
        "not_ready_to_replace_mainline",
        "Stage18A",
        "Stage18B",
        "Stage18C",
        "Stage18D",
        "Stage18E",
        "Stage18I",
        "Stage21-A",
        "stage21a_safety_certificate_compiler",
        "full_pool_used_for_compilation=false",
        "Stage21-A 当前是 Fail",
        "Stage18G",
        "target_common_input_pool",
        "34,149",
        "full_common_input_comparison_ready",
        "R0_safe_accept",
        "186 beneficial / 0 harmful / 0 no-risk",
        "supplement-level",
        "stage18i_accept_merged_into_main_table=false",
        "extrinsic update selection",
        "T_base / T_prop / T_ref",
        "controlled simulated switch",
        "真实多上游接入 scaffold",
        "I2PNet-natural 是 `G1_adapter_compatible`",
        "UniCalib-natural 仍是 `G0_blocker`",
        "stage18d_accept_merged_into_main_table=false",
        "reference_used_for_policy_execution=false",
        "labels_used_for_policy_execution=false",
        "MV2D D0",
        "downstream2_extrinsic_sensitive=false",
        "i2pnet_coordinate_contract_passed=false",
        "generalization_claim_level=blocker",
        "当前有限候选池和已审计规则/学习模型族",
        "global optimality",
        "不能新增 accept",
        "不能合入 policy",
        "不是部署级高召回在线更新",
        "不能写成 CalibGuard 方法泛化失败",
        "观测 0 harmful 不等于真实风险严格为 0",
        "Stage 6 已冻结",
    ]
    missing = [phrase for phrase in required_phrases if phrase not in combined]
    add(
        obligations,
        "active docs expose required claim boundaries",
        not missing,
        {"missing_phrases": missing},
        severity="P1",
    )

    overclaim_patterns = {
        "deployment_ready_online_update": r"(部署级|deployment[- ]ready)[^。\n]{0,60}(在线|online)[^。\n]{0,60}(更新|update)",
        "cross_source_generalization_success": r"(跨候选源|cross-source)[^。\n]{0,60}(泛化成功|generalization supported|generalization success)",
        "learned_replaces_rule": r"(learned|SSL|学习)[^。\n]{0,80}(替代|replace)[^。\n]{0,80}(CalibGuard-Rule|冻结规则|rule)",
        "stage16_safe_expansion": r"(Stage 16|Stage 16\.2)[^。\n]{0,80}(新增 accept|safe expansion|learned manifold exists)",
        "true_zero_risk": r"(真实风险|true risk)[^。\n]{0,40}(严格为 0|zero)",
        "mv2d_cross_downstream_success": r"MV2D[^。\n]{0,80}(证明|proves|validated|validates|支持)[^。\n]{0,80}(跨下游|cross-downstream|second downstream)",
        "i2pnet_cross_source_success": r"I2PNet[^。\n]{0,80}(证明|proves|validated|validates|支持)[^。\n]{0,80}(跨候选源|cross-source|source transfer)",
        "real_multi_upstream_success": r"(真实多上游|multi-upstream)[^。\n]{0,80}(泛化成功|generalization success|generalization ready|ready=true)",
    }
    positive_hits: list[dict[str, str]] = []
    for doc_name, text in doc_texts.items():
        for label, pattern in overclaim_patterns.items():
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                if not context_is_negated(text, match.start(), match.end()):
                    positive_hits.append(
                        {
                            "doc": doc_name,
                            "pattern": label,
                            "hit": text[match.start() : match.end()],
                        }
                    )
    add(
        obligations,
        "active docs do not contain un-negated overclaim phrases",
        not positive_hits,
        {"positive_hits": positive_hits},
        severity="P1",
    )


def load_data() -> dict[str, Any]:
    return {
        "label_leakage_incident": read_json(LABEL_LEAKAGE_INCIDENT),
        "opening": read_json(OPENING_READINESS),
        "local_pair": (read_json(LOCAL_PAIR_READINESS).get("state") or read_json(LOCAL_PAIR_READINESS)),
        "reproduction": read_json(REPRODUCTION_READINESS),
        "consistency": read_json(WORKSPACE_CONSISTENCY),
        "stage6": read_json(STAGE6_BOUNDARY),
        "stage10_12_table": read_json(STAGE10_12_TABLE),
        "stage10_12_summary": read_json(STAGE10_12_SUMMARY),
        "stage12_6": read_json(STAGE12_6_PACKAGE),
        "stage13": read_json(STAGE13_ADDENDUM),
        "stage13_semantics": read_json(STAGE13_I2PNET_SEMANTICS),
        "stage13_transfer": read_json(STAGE13_I2PNET_TRANSFER),
        "stage13_5": read_json(STAGE13_5_BASELINE),
        "stage15": read_json(STAGE15_EXTENSION),
        "stage16": read_json(STAGE16_FINAL),
        "stage16_2": read_json(STAGE16_2_FREEDOM),
        "stage17": read_json(STAGE17_ACCEPTANCE_FIELD),
        "stage18a": read_json(STAGE18A_CVPR_CLOSURE),
        "stage18a_safety": read_json(STAGE18A_SAFETY_BASIN),
        "stage18b": read_json(STAGE18B_REVIEWER_RISK),
        "stage18c": read_json(STAGE18C_GENERALIZATION),
        "stage18c_downstream2": read_json(STAGE18C_DOWNSTREAM2),
        "stage18c_i2pnet": read_json(STAGE18C_I2PNET_TRANSFER),
        "stage18d": read_json(STAGE18D_SIMULATED_UPDATE),
        "stage18d_i2pnet": read_json(STAGE18D_I2PNET_REPORT),
        "stage18d_gtperturb": read_json(STAGE18D_GTPERTURB_REPORT),
        "stage18e": read_json(STAGE18E_MULTI_UPSTREAM),
        "stage18f_i2pnet_natural": read_json(STAGE18F_I2PNET_NATURAL),
        "stage18g_universal_pool": read_json(STAGE18G_UNIVERSAL_POOL),
        "stage18h_i2pnet_natural": read_json(STAGE18H_I2PNET_NATURAL),
        "stage18i_i2pnet_natural": read_json(STAGE18I_I2PNET_NATURAL),
        "stage18i_i2pnet_natural_raw": read_json(STAGE18I_I2PNET_NATURAL_RAW),
        "stage18i_i2pnet_natural_table": read_json(STAGE18I_I2PNET_NATURAL_TABLE),
        "stage21a_certificate_compiler": read_json(STAGE21A_CERTIFICATE_COMPILER),
        "stage21b_token_evidence": read_json(STAGE21B_TOKEN_EVIDENCE),
        "stage21c_clause_veto": read_json(STAGE21C_CLAUSE_VETO),
        "stage22c_topm_label_materialization": read_json(STAGE22C_TOPM_LABEL_MATERIALIZATION),
        "stage23c_rank0_moat": read_json(STAGE23C_RANK0_MOAT),
        "stage23c2_no_risk_autopsy": read_json(STAGE23C2_NO_RISK_AUTOPSY),
        "stage23c3_split_stability": read_json(STAGE23C3_SPLIT_STABILITY),
        "stage23qa_substrate_integrity": read_json(STAGE23QA_SUBSTRATE_INTEGRITY),
        "stage23c4_representation_bottleneck": read_json(STAGE23C4_REPRESENTATION_BOTTLENECK),
        "stage23l_label_objective": read_json(STAGE23L_LABEL_OBJECTIVE),
        "stage24_0_workspace_substrate": read_json(STAGE24_0_WORKSPACE_SUBSTRATE),
        "stage24a_observability_gap": read_json(STAGE24A_OBSERVABILITY_GAP),
        "stage24b_targeted_utility": read_json(STAGE24B_TARGETED_UTILITY),
        "stage24b2_utility_realization": read_json(STAGE24B2_GO_NOGO),
        "stage15_topk": read_csv_rows(STAGE15_TOPK_TABLE),
        "stage16_curve": read_csv_rows(STAGE16_EXPANSION_CURVE),
        "stage16_2_curve": read_csv_rows(STAGE16_2_EXPANSION_CURVE),
        "stage17_ablation": read_csv_rows(STAGE17_ABLATION),
        "stage18a_pareto": read_csv_rows(STAGE18A_PARETO),
        "stage18a_boundary": read_csv_rows(STAGE18A_BOUNDARY),
        "stage18a_recovery": read_csv_rows(STAGE18A_RECOVERY),
        "stage18b_cross_distribution": read_csv_rows(STAGE18B_CROSS_DISTRIBUTION),
        "stage18b_minimal_sufficiency": read_csv_rows(STAGE18B_MINIMAL_SUFFICIENCY),
        "stage18b_strong_learning": read_csv_rows(STAGE18B_STRONG_LEARNING),
        "stage18d_unified": read_csv_rows(STAGE18D_UNIFIED_AUDIT),
        "stage18e_contract": read_csv_rows(STAGE18E_MULTI_UPSTREAM_CONTRACT),
        "stage18e_ladder": read_csv_rows(STAGE18E_MULTI_UPSTREAM_LADDER),
    }


def main() -> None:
    obligations: list[dict[str, Any]] = []
    data = load_data()
    incident_state = classify_label_leakage_incident(data["label_leakage_incident"])
    add(
        obligations,
        "coverage_category leakage incident is classified fail-closed",
        incident_state["recognized"],
        {
            "incident": rel(LABEL_LEAKAGE_INCIDENT),
            "status": incident_state["status"],
            "required_facts": incident_state["required_facts"],
        },
    )
    require_files(
        obligations,
        invalidation_active=bool(incident_state["recognized"]),
    )
    check_route_state(obligations, data)
    derived_counts = check_main_policy(obligations, data)
    check_boundaries(obligations, data)
    check_auxiliary_tables(obligations, data)
    check_active_docs(obligations)

    invalidated_obligations = invalidate_legacy_obligations(
        obligations,
        incident_state,
    )
    failures = [
        item
        for item in obligations
        if item.get("counts_toward_ready", True) and not item["passed"]
    ]
    report = {
        "schema_version": "calibguard.mathematical_claim_contract.leakage_repair.v2",
        "ready": not failures,
        "mathematical_scope": (
            "This is a bounded proof over current local finite artifacts. It does "
            "not prove later code changes, external dependency correctness, hidden "
            "dataset corruption, or true-world risk being mathematically zero."
        ),
        "checked_artifacts": {
            "label_leakage_incident": rel(LABEL_LEAKAGE_INCIDENT),
            "opening_readiness": rel(OPENING_READINESS),
            "local_pair_readiness": rel(LOCAL_PAIR_READINESS),
            "reproduction_readiness": rel(REPRODUCTION_READINESS),
            "workspace_consistency": rel(WORKSPACE_CONSISTENCY),
            "stage10_12_policy_table": rel(STAGE10_12_TABLE),
            "stage16_2_freedom_report": rel(STAGE16_2_FREEDOM),
            "stage17_acceptance_field_report": rel(STAGE17_ACCEPTANCE_FIELD),
            "stage17_acceptance_field_ablation": rel(STAGE17_ABLATION),
            "stage18a_cvpr_closure_report": rel(STAGE18A_CVPR_CLOSURE),
            "stage18a_safety_basin_report": rel(STAGE18A_SAFETY_BASIN),
            "stage18a_safety_recall_pareto": rel(STAGE18A_PARETO),
            "stage18a_boundary_stress_curve": rel(STAGE18A_BOUNDARY),
            "stage18a_recovery_decomposition_curve": rel(STAGE18A_RECOVERY),
            "stage18b_reviewer_risk_report": rel(STAGE18B_REVIEWER_RISK),
            "stage18b_cross_distribution": rel(STAGE18B_CROSS_DISTRIBUTION),
            "stage18b_minimal_sufficiency": rel(STAGE18B_MINIMAL_SUFFICIENCY),
            "stage18b_strong_learning": rel(STAGE18B_STRONG_LEARNING),
            "stage18b_calibration_summary": rel(STAGE18B_CALIBRATION),
            "stage18b_boundary_hardness": rel(STAGE18B_BOUNDARY),
            "stage18b_geometry": rel(STAGE18B_GEOMETRY),
            "stage18c_generalization_closure": rel(STAGE18C_GENERALIZATION),
            "stage18c_downstream2_report": rel(STAGE18C_DOWNSTREAM2),
            "stage18c_i2pnet_transfer_report": rel(STAGE18C_I2PNET_TRANSFER),
            "stage18c_mv2d_calibration_contract": rel(STAGE18C_MV2D_CONTRACT),
            "stage18c_mv2d_extrinsic_sensitivity_smoke": rel(STAGE18C_MV2D_SMOKE),
            "stage18c_downstream2_metric_noise_floor": rel(STAGE18C_DOWNSTREAM2_NOISE),
            "stage18c_downstream2_candidate_manifest": rel(STAGE18C_DOWNSTREAM2_MANIFEST),
            "stage18c_downstream2_effect_labels": rel(STAGE18C_DOWNSTREAM2_LABELS),
            "stage18c_downstream2_transfer_audit": rel(STAGE18C_DOWNSTREAM2_AUDIT),
            "stage18c_i2pnet_candidate_contract": rel(STAGE18C_I2PNET_CONTRACT),
            "stage18c_i2pnet_compatible_subset": rel(STAGE18C_I2PNET_COMPATIBLE),
            "stage18c_audit_md": rel(STAGE18C_AUDIT_MD),
            "stage18d_simulated_update_selection": rel(STAGE18D_SIMULATED_UPDATE),
            "stage18d_i2pnet_report": rel(STAGE18D_I2PNET_REPORT),
            "stage18d_gtperturb_report": rel(STAGE18D_GTPERTURB_REPORT),
            "stage18d_i2pnet_candidate_contract": rel(STAGE18D_I2PNET_CONTRACT),
            "stage18d_i2pnet_magnitude_bins": rel(STAGE18D_I2PNET_BINS),
            "stage18d_i2pnet_policy_audit": rel(STAGE18D_I2PNET_POLICY),
            "stage18d_gtperturb_candidate_manifest": rel(STAGE18D_GTPERTURB_MANIFEST),
            "stage18d_gtperturb_effect_labels": rel(STAGE18D_GTPERTURB_LABELS),
            "stage18d_gtperturb_policy_audit": rel(STAGE18D_GTPERTURB_POLICY),
            "stage18d_gtperturb_magnitude_bins": rel(STAGE18D_GTPERTURB_BINS),
            "stage18d_unified_audit": rel(STAGE18D_UNIFIED_AUDIT),
            "stage18e_multi_upstream_report": rel(STAGE18E_MULTI_UPSTREAM),
            "stage18e_multi_upstream_contract": rel(STAGE18E_MULTI_UPSTREAM_CONTRACT),
            "stage18e_multi_upstream_ladder": rel(STAGE18E_MULTI_UPSTREAM_LADDER),
            "stage18e_multi_upstream_smoke": rel(STAGE18E_MULTI_UPSTREAM_SMOKE),
            "stage18f_i2pnet_natural_report": rel(STAGE18F_I2PNET_NATURAL),
            "stage18f_i2pnet_natural_contract": rel(STAGE18F_I2PNET_NATURAL_CONTRACT),
            "stage18f_i2pnet_natural_compatible": rel(STAGE18F_I2PNET_NATURAL_COMPATIBLE),
            "stage18g_universal_pool_report": rel(STAGE18G_UNIVERSAL_POOL),
            "stage18g_universal_pool_manifest": rel(STAGE18G_UNIVERSAL_POOL_MANIFEST),
            "stage18g_coverage_audit": rel(STAGE18G_COVERAGE_AUDIT),
            "stage18g_missing_samples": rel(STAGE18G_MISSING_SAMPLES),
            "stage18g_common_input_candidates": rel(STAGE18G_COMMON_INPUT_CANDIDATES),
            "stage18h_i2pnet_natural_report": rel(STAGE18H_I2PNET_NATURAL),
            "stage18h_i2pnet_natural_manifest": rel(STAGE18H_I2PNET_NATURAL_MANIFEST),
            "stage18h_i2pnet_natural_metric_harm": rel(STAGE18H_I2PNET_NATURAL_METRIC_HARM),
            "stage18h_i2pnet_natural_labels": rel(STAGE18H_I2PNET_NATURAL_LABELS),
            "stage18h_i2pnet_natural_direct_audit": rel(STAGE18H_I2PNET_NATURAL_DIRECT_AUDIT),
            "stage18h_i2pnet_natural_bins": rel(STAGE18H_I2PNET_NATURAL_BINS),
            "stage18h_i2pnet_natural_compatible": rel(STAGE18H_I2PNET_NATURAL_COMPATIBLE),
            "stage18h_i2pnet_natural_audit_md": rel(STAGE18H_I2PNET_NATURAL_AUDIT_MD),
            "stage18i_i2pnet_natural_report": rel(STAGE18I_I2PNET_NATURAL),
            "stage18i_i2pnet_natural_run": rel(STAGE18I_I2PNET_NATURAL_RUN),
            "stage18i_i2pnet_natural_raw": rel(STAGE18I_I2PNET_NATURAL_RAW),
            "stage18i_i2pnet_natural_table": rel(STAGE18I_I2PNET_NATURAL_TABLE),
            "stage18i_i2pnet_natural_audit": rel(STAGE18I_I2PNET_NATURAL_AUDIT),
            "stage18i_i2pnet_natural_buckets": rel(STAGE18I_I2PNET_NATURAL_BUCKETS),
            "stage18i_i2pnet_natural_magnitude": rel(STAGE18I_I2PNET_NATURAL_MAGNITUDE),
            "stage18i_i2pnet_natural_compatible": rel(STAGE18I_I2PNET_NATURAL_COMPATIBLE),
            "stage18i_i2pnet_natural_audit_md": rel(STAGE18I_I2PNET_NATURAL_AUDIT_MD),
            "stage21a_certificate_compiler": rel(STAGE21A_CERTIFICATE_COMPILER),
            "stage21a_primitive_library": rel(STAGE21A_PRIMITIVE_LIBRARY),
            "stage21a_compiled_certificates": rel(STAGE21A_COMPILED_CERTIFICATES),
            "stage21a_scene_split_audit": rel(STAGE21A_SCENE_SPLIT_AUDIT),
            "stage21a_full_audit_comparison": rel(STAGE21A_FULL_AUDIT_COMPARISON),
            "stage21a_i2pnet_transfer_audit": rel(STAGE21A_I2PNET_TRANSFER_AUDIT),
            "stage21a_search_frontier": rel(STAGE21A_SEARCH_FRONTIER),
            "stage21a_audit_md": rel(STAGE21A_AUDIT_MD),
            "stage21a_tex_table": rel(STAGE21A_TEX_TABLE),
            "stage21a_frontier_figure": rel(STAGE21A_FRONTIER_FIGURE),
            "stage21b_token_evidence": rel(STAGE21B_TOKEN_EVIDENCE),
            "stage21b_token_manifest": rel(STAGE21B_TOKEN_MANIFEST),
            "stage21b_split_audit": rel(STAGE21B_SPLIT_AUDIT),
            "stage21b_calibration_curve": rel(STAGE21B_CALIBRATION_CURVE),
            "stage21b_full_policy_audit": rel(STAGE21B_FULL_POLICY_AUDIT),
            "stage21b_i2pnet_transfer_audit": rel(STAGE21B_I2PNET_TRANSFER_AUDIT),
            "stage21b_case_panel": rel(STAGE21B_CASE_PANEL),
            "stage21b_audit_md": rel(STAGE21B_AUDIT_MD),
            "stage21c_clause_veto": rel(STAGE21C_CLAUSE_VETO),
            "stage21c_positive_islands": rel(STAGE21C_POSITIVE_ISLANDS),
            "stage21c_veto_clauses": rel(STAGE21C_VETO_CLAUSES),
            "stage21c_compiled_certificates": rel(STAGE21C_COMPILED_CERTIFICATES),
            "stage21c_calibration_audit": rel(STAGE21C_CALIBRATION_AUDIT),
            "stage21c_full_audit": rel(STAGE21C_FULL_AUDIT),
            "stage21c_i2pnet_audit": rel(STAGE21C_I2PNET_AUDIT),
            "stage21c_audit_md": rel(STAGE21C_AUDIT_MD),
            "stage21c_tex_table": rel(STAGE21C_TEX_TABLE),
            "stage21c_frontier_figure": rel(STAGE21C_FRONTIER_FIGURE),
            "stage21c_diagram_figure": rel(STAGE21C_DIAGRAM_FIGURE),
            "stage23c_rank0_moat_report": rel(STAGE23C_RANK0_MOAT),
            "stage23c_rank0_moat_scores": rel(STAGE23C_RANK0_SCORES),
            "stage23c_source_arbitration": rel(STAGE23C_SOURCE_ARBITRATION),
            "stage23c2_no_risk_autopsy_report": rel(STAGE23C2_NO_RISK_AUTOPSY),
            "stage23c2_heldout_no_risk_autopsy": rel(STAGE23C2_AUTOPSY_TABLE),
            "stage23c2_feature_contrast": rel(STAGE23C2_FEATURE_CONTRAST),
            "stage23c2_reason_table": rel(STAGE23C2_REASON_TABLE),
            "stage23c2_split_distribution": rel(STAGE23C2_SPLIT_DISTRIBUTION),
            "stage23c2_audit_md": rel(STAGE23C2_AUDIT_MD),
            "stage23c3_split_stability_report": rel(STAGE23C3_SPLIT_STABILITY),
            "stage23c3_no_gain_head_scores": rel(STAGE23C3_SCORES),
            "stage23c3_split_stable_arbitration": rel(STAGE23C3_ARBITRATION),
            "stage23c3_clean_prefix_audit": rel(STAGE23C3_CLEAN_PREFIX),
            "stage23c3_norisk_suppression_audit": rel(STAGE23C3_NORISK_SUPPRESSION),
            "stage23c3_hard_pair_triplet_audit": rel(STAGE23C3_HARD_PAIR_TRIPLET),
            "stage23c3_audit_md": rel(STAGE23C3_AUDIT_MD),
            "stage23qa_substrate_integrity_report": rel(STAGE23QA_SUBSTRATE_INTEGRITY),
            "stage23qa_candidate_alignment_audit": rel(STAGE23QA_CANDIDATE_ALIGNMENT),
            "stage23qa_arbitration_reconstruction_audit": rel(STAGE23QA_ARBITRATION_RECONSTRUCTION),
            "stage23qa_label_consistency_audit": rel(STAGE23QA_LABEL_CONSISTENCY),
            "stage23qa_split_protocol_audit": rel(STAGE23QA_SPLIT_PROTOCOL),
            "stage23qa_feature_leakage_audit": rel(STAGE23QA_FEATURE_LEAKAGE),
            "stage23qa_dtype_bool_numeric_audit": rel(STAGE23QA_DTYPE_BOOL_NUMERIC),
            "stage23qa_topk_reproduction_audit": rel(STAGE23QA_TOPK_REPRODUCTION),
            "stage23qa_counterpart_relation_audit": rel(STAGE23QA_COUNTERPART_RELATION),
            "stage23qa_policy_evidence_merge_audit": rel(STAGE23QA_POLICY_EVIDENCE_MERGE),
            "stage23qa_audit_md": rel(STAGE23QA_AUDIT_MD),
            "stage22c_i2pnet_topm_label_materialization_report": rel(STAGE22C_TOPM_LABEL_MATERIALIZATION),
            "stage22c_i2pnet_topm_direct_metric_harm_manifest": rel(STAGE22C_TOPM_MANIFEST),
            "stage22c_i2pnet_topm_metric_harm": rel(STAGE22C_TOPM_METRIC_HARM),
            "stage22c_i2pnet_rank1_effect_labels": rel(STAGE22C_RANK1_EFFECT_LABELS),
            "stage22c_i2pnet_topm_effect_labels": rel(STAGE22C_I2PNET_TOPM_LABELS),
            "stage22c_label_availability_audit": rel(STAGE22C_LABEL_AUDIT),
            "stage22c_topm_oracle_method_table": rel(STAGE22C_METHOD_TABLE),
            "stage22c_best_source_rank_oracle": rel(STAGE22C_BEST_SOURCE_RANK),
            "stage22c_source_rank_disagreement": rel(STAGE22C_SOURCE_RANK_DISAGREEMENT),
            "stage22c_audit_md": rel(STAGE22C_AUDIT_MD),
            "stage23c4_representation_bottleneck_report": rel(STAGE23C4_REPRESENTATION_BOTTLENECK),
            "stage23c4_feature_space_neighbor_audit": rel(STAGE23C4_NEIGHBOR_AUDIT),
            "stage23c4_feature_family_separability": rel(STAGE23C4_SEPARABILITY),
            "stage23c4_c3_delta_autopsy": rel(STAGE23C4_C3_DELTA),
            "stage23c4_stage10_anchor_vs_false_moat": rel(STAGE23C4_ANCHOR_FALSE_MOAT),
            "stage23c4_clean_prefix_upper_bound": rel(STAGE23C4_CLEAN_PREFIX_UPPER_BOUND),
            "stage23c4_audit_md": rel(STAGE23C4_AUDIT_MD),
            "stage23l_label_objective_sensitivity_report": rel(STAGE23L_LABEL_OBJECTIVE),
            "stage23l_label_objective_method_table": rel(STAGE23L_METHOD_TABLE),
            "stage23l_topk_objective_sensitivity": rel(STAGE23L_TOPK_SENSITIVITY),
            "stage23l_safe_vs_beneficial_prefix_audit": rel(STAGE23L_PREFIX_AUDIT),
            "stage23l_norisk_semantics_audit": rel(STAGE23L_NORISK_SEMANTICS),
            "stage23l_label_objective_sensitivity_audit": rel(STAGE23L_AUDIT_MD),
            "stage24_0_workspace_substrate_review_report": rel(STAGE24_0_WORKSPACE_SUBSTRATE),
            "stage24_0_candidate_alignment_audit": rel(STAGE24_0_CANDIDATE_ALIGNMENT),
            "stage24_0_label_source_audit": rel(STAGE24_0_LABEL_SOURCE),
            "stage24_0_execution_feature_leakage_audit": rel(STAGE24_0_FEATURE_LEAKAGE),
            "stage24_0_split_integrity_audit": rel(STAGE24_0_SPLIT_INTEGRITY),
            "stage24_0_remote_sync_gap_audit": rel(STAGE24_0_REMOTE_SYNC),
            "stage24a_observability_gap_report": rel(STAGE24A_OBSERVABILITY_GAP),
            "stage24a_pairwise_separability_table": rel(STAGE24A_PAIRWISE),
            "stage24a_topk_objective_gap": rel(STAGE24A_TOPK),
            "stage24a_clean_prefix_by_task": rel(STAGE24A_CLEAN_PREFIX),
            "stage24a_split_gap_table": rel(STAGE24A_SPLIT_GAP),
            "stage24a_source_rank_observability": rel(STAGE24A_SOURCE_RANK),
            "stage24a_false_moat_reproduction": rel(STAGE24A_FALSE_MOAT),
            "stage24a_hard_boundary_pair_audit": rel(STAGE24A_HARD_BOUNDARY),
            "stage24a_observability_gap_audit": rel(STAGE24A_AUDIT_MD),
            "stage24b_targeted_utility_evidence_report": rel(STAGE24B_TARGETED_UTILITY),
            "stage24b_support_realization_delta": rel(STAGE24B_SUPPORT_DELTA),
            "stage24b_noop_proxy_audit": rel(STAGE24B_NOOP_PROXY),
            "stage24b_temporal_utility_persistence": rel(STAGE24B_TEMPORAL),
            "stage24b_multicamera_causal_agreement": rel(STAGE24B_MULTICAMERA),
            "stage24b_risk_utility_spatial_coupling": rel(STAGE24B_SPATIAL),
            "stage24b_source_rank_contrast": rel(STAGE24B_SOURCE_RANK),
            "stage24b_false_moat_suppression_diagnostic": rel(STAGE24B_FALSE_MOAT),
            "stage24b_utility_evidence_audit": rel(STAGE24B_AUDIT_MD),
            "stage24b2_source_rank_contrast_repair_report": rel(STAGE24B2_SOURCE_RANK_REPAIR),
            "stage24b2_counterfactual_support_delta": rel(STAGE24B2_COUNTERFACTUAL_SUPPORT),
            "stage24b2_temporal_neighbor_persistence": rel(STAGE24B2_TEMPORAL_NEIGHBOR),
            "stage24b2_noop_mimic_density_audit": rel(STAGE24B2_NOOP_MIMIC),
            "stage24b2_safety_filtered_utility_topk": rel(STAGE24B2_SAFETY_FILTERED_TOPK),
            "stage24b2_go_nogo_report": rel(STAGE24B2_GO_NOGO),
            "active_docs": [rel(path) for path in ACTIVE_DOCS],
        },
        "derived_counts": derived_counts,
        "label_leakage_incident": incident_state,
        "historical_invalidated_obligations": invalidated_obligations,
        "current_support_excludes_historical_invalidated_results": bool(
            incident_state["recognized"]
        ),
        "proof_obligation_count": len(obligations),
        "failures": failures,
        "proof_obligations": obligations,
        "unprovable_residuals": [
            "The empirical label protocol itself is assumed correct once its local artifacts pass their audits.",
            "A finite observed 0 harmful count is not a proof that the true risk probability is exactly zero.",
            "This contract does not cover later edits unless it is rerun after those edits.",
            "This contract does not replace full retraining or new cross-source/cross-detector experiments.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ready": report["ready"], "failures": len(failures)}, indent=2, ensure_ascii=False))
    print(f"wrote {rel(REPORT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
