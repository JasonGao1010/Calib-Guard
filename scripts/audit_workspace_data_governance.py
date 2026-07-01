#!/usr/bin/env python3
"""Summarize CalibGuard workspace and shared Data state."""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUT = ROOT / "outputs" / "workspace_data_governance_audit.json"

CACHE_PATHS = {
    "trainval_candidates": DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl",
    "i2pnet_val_candidates": DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl",
}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def jsonl_summary(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "rows": line_count(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def pickle_info_rows(path: Path) -> int:
    if not path.exists():
        return 0
    obj = pickle.load(path.open("rb"))
    infos = obj.get("infos", []) if isinstance(obj, dict) else obj if isinstance(obj, list) else []
    return len(infos)


def du_gib(path: Path) -> float | None:
    if not path.exists():
        return None
    out = subprocess.check_output(["du", "-sB1", str(path)], text=True)
    return round(int(out.split()[0]) / 1024**3, 3)


def df_available_gib(path: Path) -> float | None:
    if not path.exists():
        return None
    out = subprocess.check_output(["df", "-B1", str(path)], text=True)
    lines = out.splitlines()
    return round(int(lines[1].split()[3]) / 1024**3, 3) if len(lines) >= 2 else None


def count_files(path: Path, pattern: str = "*") -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.glob(pattern) if item.is_file())


def git_state() -> dict[str, Any]:
    git_binary = shutil.which("git")
    valid = False
    status = ""
    if git_binary:
        proc = subprocess.run(
            [git_binary, "status", "--short"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        valid = proc.returncode == 0
        status = proc.stdout if valid else proc.stderr.strip()
    return {
        "git_dir_exists": (ROOT / ".git").exists(),
        "valid_git_repository": valid,
        "status_or_error": status,
    }


def main() -> None:
    direct_results = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
    direct_manifest = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
    ten_sweep = read_json(ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json")
    downstream_sota = read_json(ROOT / "outputs" / "nuscenes_downstream_sota_reproduction.json")
    trainval = read_json(ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json")
    reproduction = read_json(ROOT / "outputs" / "reproduction_gate_readiness.json")
    direct_audit = read_json(ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_audit.json")
    stage5_freeze = read_json(ROOT / "outputs" / "stage5_freeze_audit.json")
    stage5_report = read_json(ROOT / "outputs" / "stage5_risk_optimal_effect_labels_report.json")
    stage12_1 = read_json(ROOT / "outputs" / "stage12_1_risk_coverage_curves.json")
    stage12_3 = read_json(ROOT / "outputs" / "stage12_3_i2pnet_transfer_report.json")
    stage12_4 = read_json(ROOT / "outputs" / "stage12_4_second_downstream_preflight.json")
    stage12_5 = read_json(ROOT / "outputs" / "stage12_5_statistical_reliability_report.json")
    stage12_6 = read_json(ROOT / "outputs" / "stage12_6_cvpr_enhancement_package_report.json")
    stage13_i2pnet = read_json(ROOT / "outputs" / "stage13_i2pnet_frozen_policy_transfer_report.json")
    stage13_second = read_json(ROOT / "outputs" / "stage13_second_downstream_bounded_attempt.json")
    stage13_addendum = read_json(ROOT / "outputs" / "stage13_generalization_addendum_report.json")
    stage13_5_rule = read_json(ROOT / "outputs" / "stage13_5_calibguard_rule_baseline_freeze_report.json")
    stage14_manifest = read_json(ROOT / "outputs" / "stage14_ssl_manifest_report.json")
    stage14_leakage = read_json(ROOT / "outputs" / "stage14_ssl_leakage_audit.json")
    stage14_training = read_json(ROOT / "outputs" / "stage14_ssl_training_report.json")
    stage14_audit = read_json(ROOT / "outputs" / "stage14_ssl_representation_audit.json")
    stage15_extension = read_json(ROOT / "outputs" / "stage15_ssl_baseline_preserving_extension_report.json")
    stage18b = read_json(ROOT / "outputs" / "stage18b_cvpr_reviewer_risk_reduction_report.json")
    stage18c = read_json(ROOT / "outputs" / "stage18c_generalization_closure_report.json")
    stage18c_downstream2 = read_json(ROOT / "outputs" / "stage18c_downstream2_report.json")
    stage18c_i2pnet = read_json(ROOT / "outputs" / "stage18c_i2pnet_transfer_report.json")
    stage18d = read_json(ROOT / "outputs" / "stage18d_simulated_update_selection_report.json")
    stage18d_i2pnet = read_json(ROOT / "outputs" / "stage18d_i2pnet_sim_transfer_report.json")
    stage18d_gtperturb = read_json(ROOT / "outputs" / "stage18d_gtperturb_transfer_report.json")
    stage18e = read_json(ROOT / "outputs" / "stage18e_multi_upstream_generalization_report.json")
    stage18f = read_json(ROOT / "outputs" / "stage18f_i2pnet_natural_transfer_report.json")
    stage18g = read_json(ROOT / "outputs" / "stage18g_universal_common_input_protocol_report.json")
    stage18h = read_json(ROOT / "outputs" / "stage18h_i2pnet_natural_effect_label_report.json")
    stage18i = read_json(ROOT / "outputs" / "stage18i_i2pnet_natural_transfer_report.json")

    direct_rows = line_count(direct_results)
    manifest_rows = line_count(direct_manifest)
    cache_state = {name: jsonl_summary(path) for name, path in CACHE_PATHS.items()}
    candidate_cache_ready = bool(cache_state["trainval_candidates"]["exists"]) and cache_state["trainval_candidates"]["rows"] > 0
    stage12_package_ready = bool(stage12_6.get("ready")) and bool(
        (stage12_6.get("claim_boundary") or {}).get("cvpr_enhancement_package_ready")
    )
    stage13_addendum_ready = bool(stage13_addendum.get("ready"))
    stage13_5_rule_ready = bool(stage13_5_rule.get("ready"))
    stage14_ssl_ready = (
        bool(stage14_manifest.get("ready"))
        and bool(stage14_leakage.get("ready"))
        and bool(stage14_training.get("ready"))
        and bool(stage14_audit.get("ready"))
    )
    stage15_ssl_ready = bool(stage15_extension.get("ready"))
    stage18b_checks = stage18b.get("checks") or {}
    stage18b_boundary = stage18b.get("claim_boundary") or {}
    stage18b_ready = (
        bool(stage18b.get("ready"))
        and bool(stage18b_checks.get("main_result_unchanged_332_0_0"))
        and not bool(stage18b_checks.get("policy_changed"))
        and not bool(stage18b_checks.get("accept_rows_added"))
        and not bool(stage18b_checks.get("labels_used_for_policy_execution"))
        and bool(stage18b_checks.get("i2pnet_blocked_or_validated_before_source_shift_claim"))
        and bool(stage18b_boundary.get("audit_only_no_policy_merge"))
        and bool(stage18b_boundary.get("metadata_splits_are_audit_only"))
    )
    stage18c_boundary = stage18c.get("claim_boundary") or {}
    stage18c_d0 = (stage18c_downstream2.get("d0") or {})
    stage18c_i2p_boundary = stage18c_i2pnet.get("claim_boundary") or {}
    stage18c_ready = (
        bool(stage18c.get("ready"))
        and stage18c.get("stage") == "stage18c_generalization_closure"
        and stage18c.get("policy_changed") is False
        and stage18c.get("threshold_retuned") is False
        and stage18c.get("labels_used_for_policy_execution") is False
        and stage18c.get("stage18c_accept_merged_into_main_table") is False
        and stage18c.get("generalization_claim_level") in {"blocker", "preliminary", "validated"}
        and bool(stage18c_downstream2.get("ready"))
        and stage18c_d0.get("gate") in {"D0-F", "D0-M", "D0-S"}
        and bool(stage18c_i2pnet.get("ready"))
        and stage18c_i2pnet.get("candidate_semantics_checked") is True
        and stage18c_i2pnet.get("i2pnet_projection_magnitude_checked") is True
        and stage18c_boundary.get("no_cross_downstream_claim_without_downstream2_extrinsic_sensitive") is True
        and stage18c_boundary.get("no_cross_source_claim_without_i2pnet_coordinate_contract_and_compatible_subset")
        is True
        and stage18c_boundary.get("blocked_axes_must_not_be_written_as_calibguard_method_failure") is True
        and stage18c_i2p_boundary.get("do_not_claim_calibguard_generalization_failure") is True
    )
    stage18d_boundary = stage18d.get("claim_boundary") or {}
    stage18d_reference_boundary = stage18d.get("reference_boundary") or {}
    stage18d_main = stage18d.get("main_result_unchanged") or {}
    stage18d_protocols = stage18d.get("protocol_summaries") or {}
    stage18d_natural = stage18d_protocols.get("BEVCalib-natural") or {}
    stage18d_i2p_summary = stage18d_protocols.get("I2PNet-sim") or {}
    stage18d_gt_summary = stage18d_protocols.get("GT-perturb-sim") or {}
    stage18d_ready = (
        bool(stage18d.get("ready"))
        and bool(stage18d.get("full_audit"))
        and stage18d.get("stage") == "stage18d_controlled_simulated_update_selection"
        and bool(stage18d_i2pnet.get("ready"))
        and bool(stage18d_i2pnet.get("full_audit"))
        and bool(stage18d_gtperturb.get("ready"))
        and bool(stage18d_gtperturb.get("full_audit"))
        and stage18d.get("policy_changed") is False
        and stage18d.get("threshold_retuned") is False
        and stage18d.get("labels_used_for_policy_execution") is False
        and stage18d.get("stage18d_accept_merged_into_main_table") is False
        and stage18d_reference_boundary.get("reference_used_for_policy_execution") is False
        and stage18d_reference_boundary.get("downstream_used_for_policy_execution") is False
        and stage18d_reference_boundary.get("labels_used_for_policy_execution") is False
        and stage18d_reference_boundary.get("policy_changed") is False
        and stage18d_reference_boundary.get("threshold_retuned") is False
        and stage18d_reference_boundary.get("stage18d_accept_merged_into_main_table") is False
        and stage18d_main.get("accepted_beneficial") == 332
        and stage18d_main.get("accepted_harmful") == 0
        and stage18d_main.get("accepted_no_risk") == 0
        and stage18d_natural.get("claim_level") == "main"
        and stage18d_i2p_summary.get("claim_level")
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and stage18d_gt_summary.get("claim_level")
        in {"validated_extension", "preliminary_extension", "blocker", "limitation"}
        and stage18d_boundary.get("simulated_protocols_are_extensions_not_main_table") is True
        and stage18d_boundary.get("natural_protocol_remains_main_result") is True
        and stage18d_boundary.get("do_not_claim_real_online_deployment_from_simulated_protocol") is True
        and stage18d_boundary.get("do_not_use_gt_or_effect_labels_for_policy_execution") is True
    )
    stage18e_ladder_rows = {
        row.get("protocol"): row
        for row in stage18e.get("current_ladder_rows") or []
        if isinstance(row, dict)
    }
    stage18e_bevcalib = stage18e_ladder_rows.get("BEVCalib-natural") or {}
    stage18e_i2pnet = stage18e_ladder_rows.get("I2PNet-natural") or {}
    stage18e_unicalib = stage18e_ladder_rows.get("UniCalib-natural") or {}
    stage18e_boundary = stage18e.get("claim_boundary") or {}
    stage18f_boundary = stage18f.get("claim_boundary") or {}
    stage18f_run_scope = stage18f.get("run_scope") or {}
    stage18f_compatibility = stage18f.get("compatibility") or {}
    stage18f_ready = (
        bool(stage18f.get("ready"))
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
        and int(stage18f_run_scope.get("natural_rows_written", 0) or 0) == 68298
        and int(stage18f_run_scope.get("unique_samples_written", 0) or 0) == 34149
        and int(stage18f_compatibility.get("compatible_rows", 0) or 0) > 0
        and stage18f_boundary.get("i2pnet_artificial_init_not_used_as_T_base") is True
        and stage18f_boundary.get("do_not_claim_second_upstream_success_without_effect_label_and_policy_audit")
        is True
    )
    stage18g_coverage = {
        f"{row.get('upstream_source')}-natural": row
        for row in stage18g.get("coverage") or []
        if isinstance(row, dict)
    }
    stage18g_boundary = stage18g.get("claim_boundary") or {}
    stage18g_bevcalib = stage18g_coverage.get("BEVCalib-natural") or {}
    stage18g_i2pnet = stage18g_coverage.get("I2PNet-natural") or {}
    stage18g_unicalib = stage18g_coverage.get("UniCalib-natural") or {}
    stage18g_ready = (
        bool(stage18g.get("ready"))
        and stage18g.get("stage") == "stage18g_universal_common_input_protocol"
        and stage18g.get("target_common_input_pool") == 34149
        and stage18g.get("target_common_input_pool_expected") == 34149
        and stage18g.get("target_pool_fixed_to_bevcalib_natural_trainval") is True
        and stage18g.get("full_common_input_comparison_ready") is True
        and stage18g.get("current_executable_pool") == 34149
        and stage18g.get("policy_changed") is False
        and stage18g.get("threshold_retuned") is False
        and stage18g.get("stage10_12_main_table_changed") is False
        and stage18g_bevcalib.get("admission_level") == "U3_full_common_input_ready"
        and stage18g_bevcalib.get("covered_samples") == 34149
        and stage18g_i2pnet.get("admission_level") == "U3_full_common_input_ready"
        and stage18g_i2pnet.get("covered_samples") == 34149
        and stage18g_unicalib.get("admission_level") == "U0_blocker"
        and stage18g_boundary.get("i2pnet_U3_pool_ready_is_not_zero_shot_transfer_success")
        is True
    )
    stage18h_counts = stage18h.get("primary_effect_label_counts") or {}
    stage18h_outputs = stage18h.get("outputs") or {}
    stage18h_full = stage18h.get("full_pool_effect_labels_materialized") is True
    stage18h_count_sum = sum(int(stage18h_counts.get(label, 0) or 0) for label in ("beneficial", "harmful", "no_risk_change"))
    stage18h_audit_ready = (
        bool(stage18h.get("audit_ready"))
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
        and (not stage18h_full or (stage18h.get("ready") is True and int(stage18h.get("effect_label_rows", 0) or 0) == 34149))
        and all((ROOT / str(path)).exists() for path in stage18h_outputs.values() if isinstance(path, str) and path.startswith("outputs/"))
    )
    stage18i_direct_counts = stage18i.get("direct_writeback_counts") or {}
    stage18i_accepted_counts = stage18i.get("accepted_counts") or {}
    stage18i_boundary = stage18i.get("claim_boundary") or {}
    stage18i_outputs = stage18i.get("outputs") or {}
    stage18i_aux_paths = [
        ROOT / "outputs" / "stage18i_i2pnet_natural_run_report.json",
        ROOT / "outputs" / "stage18i_i2pnet_natural_policy_transfer_raw_report.json",
        ROOT / "outputs" / "stage18i_i2pnet_natural_frozen_policy_table.json",
    ]
    stage18i_ready = (
        bool(stage18i.get("ready"))
        and bool(stage18i.get("audit_ready"))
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
        and int(stage18i_direct_counts.get("rows", 0) or 0) == 34149
        and int(stage18i_direct_counts.get("beneficial", 0) or 0) == 2521
        and int(stage18i_direct_counts.get("harmful", 0) or 0) == 3848
        and int(stage18i_direct_counts.get("no_risk_change", 0) or 0) == 27780
        and int(stage18i_accepted_counts.get("rows", 0) or 0) == 186
        and int(stage18i_accepted_counts.get("beneficial", 0) or 0) == 186
        and int(stage18i_accepted_counts.get("harmful", 0) or 0) == 0
        and int(stage18i_accepted_counts.get("no_risk_change", 0) or 0) == 0
        and int(stage18i.get("stage18f_compatible_rows", 0) or 0) == 4918
        and int(stage18i.get("stage18h_rank0_compatible_subset", 0) or 0) == 2463
        and stage18i_boundary.get("stage10_main_table_unchanged") is True
        and stage18i_boundary.get("high_conf_quality_buckets_diagnostic_only") is True
        and stage18i_boundary.get("compatible_subset_diagnostic_only") is True
        and all((ROOT / str(path)).exists() for path in stage18i_outputs.values() if isinstance(path, str) and path.startswith("outputs/"))
        and all(path.exists() and path.stat().st_size > 0 for path in stage18i_aux_paths)
    )
    stage18e_i2pnet_non_success = (
        (
            stage18e_i2pnet.get("level") == "G0_blocker"
            and stage18e_i2pnet.get("claim_level") == "blocker"
        )
        or (
            stage18e_i2pnet.get("level") == "G1_adapter_compatible"
            and stage18e_i2pnet.get("claim_level")
            == "adapter_ready_needs_effect_labels_and_policy_audit"
            and stage18e_i2pnet.get("accepted_beneficial") == 0
            and stage18e_i2pnet.get("accepted_harmful") == 0
            and stage18e_i2pnet.get("accepted_no_risk") == 0
            and stage18e_i2pnet.get("minimum_clean_accept_bar_passed") is False
            and stage18e_i2pnet.get("strong_success_bar_passed") is False
        )
    )
    stage18e_ready = (
        bool(stage18e.get("ready"))
        and stage18e.get("stage") == "stage18e_real_multi_upstream_generalization_scaffold"
        and stage18e.get("real_multi_upstream_generalization_ready") is False
        and stage18e.get("policy_changed") is False
        and stage18e.get("threshold_retuned") is False
        and stage18e.get("stage10_12_main_table_changed") is False
        and stage18e_bevcalib.get("level") == "G3_frozen_zero_shot"
        and stage18e_bevcalib.get("accepted_beneficial") == 332
        and stage18e_bevcalib.get("accepted_harmful") == 0
        and stage18e_bevcalib.get("accepted_no_risk") == 0
        and stage18e_i2pnet_non_success
        and int(stage18e_i2pnet.get("recovery_cache_rows_not_counted_as_natural_protocol", 0) or 0) >= 6019
        and stage18e_unicalib.get("level") == "G0_blocker"
        and stage18e_boundary.get("bevcalib_natural_remains_main_anchor") is True
        and stage18e_boundary.get("i2pnet_sim_is_not_i2pnet_natural") is True
        and stage18e_boundary.get("engineering_reconstruction_is_not_official_reproduction") is True
        and stage18e_boundary.get("fixed_downstream_first_stage_only") is True
        and stage18e_boundary.get("mv2d_is_deferred_until_upstream_axis_is_valid") is True
        and stage18e_boundary.get("do_not_claim_real_multi_upstream_success_until_all_new_upstreams_leave_G0")
        is True
    )
    stage5_ready = bool(stage5_freeze.get("ready")) and bool(stage5_freeze.get("frozen")) and bool(stage5_report.get("ready"))

    result = {
        "schema_version": "calibguard.workspace_data_governance.stage18i_i2pnet_natural_frozen_policy.v1",
        "ready": (
            bool(trainval.get("ready_for_full_trainval"))
            and bool(ten_sweep.get("official_10sweep_ready"))
            and stage12_package_ready
            and stage13_addendum_ready
            and stage13_5_rule_ready
            and stage14_ssl_ready
            and stage15_ssl_ready
            and stage18b_ready
            and stage18c_ready
            and stage18d_ready
            and stage18e_ready
            and stage18f_ready
            and stage18g_ready
            and stage18h_audit_ready
            and stage18i_ready
        ),
        "workspace": {
            "path": str(ROOT),
            "git": git_state(),
            "core_docs": {
                name: {
                    "exists": (ROOT / name).exists(),
                    "size_bytes": (ROOT / name).stat().st_size if (ROOT / name).exists() else 0,
                }
                for name in ["README.md", "state.md", "worklog.md", "artifact_index.md"]
            },
        },
        "storage": {
            "data_root": str(DATA_ROOT),
            "data_root_gib": du_gib(DATA_ROOT),
            "nuscenes_root_gib": du_gib(NUSCENES_ROOT),
            "e_wsl_available_gib": df_available_gib(Path("/mnt/e")),
            "root_available_gib": df_available_gib(Path("/")),
        },
        "nuscenes_data": {
            "train_info_rows": pickle_info_rows(NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"),
            "val_info_rows": pickle_info_rows(NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"),
            "trainval_ready": bool(trainval.get("ready_for_full_trainval")),
            "samples_lidar_top": count_files(NUSCENES_ROOT / "samples" / "LIDAR_TOP", "*.pcd.bin"),
            "sweeps_lidar_top": count_files(NUSCENES_ROOT / "sweeps" / "LIDAR_TOP", "*.pcd.bin"),
            "official_10sweep_ready": bool(ten_sweep.get("official_10sweep_ready")),
            "missing_lidar_sweep_refs": ten_sweep.get("data", {}).get("missing_lidar_sweep_refs"),
        },
        "upstream_cache": {
            "ready_for_reuse": candidate_cache_ready,
            "paths": cache_state,
        },
        "downstream_reproduction": {
            "ready": bool(downstream_sota.get("ready")),
            "official_10sweep_eval_ready": bool(downstream_sota.get("official_10sweep_eval_ready")),
        },
        "direct_writeback_benchmark": {
            "manifest_rows": manifest_rows,
            "result_rows": direct_rows,
            "missing_rows": max(0, manifest_rows - direct_rows),
            "completion_fraction": round(direct_rows / manifest_rows, 6) if manifest_rows else 0.0,
            "raw_comparison_ready": bool(direct_audit.get("ready")) and bool(direct_audit.get("full_manifest_result_ready")),
        },
        "stage5_effect_benchmark": {
            "ready": stage5_ready,
            "classified_rows": int(stage5_report.get("row_count", 0) or 0),
            "selected_primary_risk": stage5_report.get("selected_primary_risk"),
            "primary_effect_label_counts": stage5_report.get("primary_effect_label_counts", {}),
            "state_marker": "lock_stage5_risk_optimal_effect_labels" if stage5_ready else "finish_stage5_risk_optimal_effect_labels",
        },
        "local_pair_method_contract": {
            "schema_package_present": (ROOT / "calibguard" / "schemas.py").exists(),
            "leakage_check_present": (ROOT / "calibguard" / "leakage.py").exists(),
            "stage9_v2_evidence_builder_present": (
                ROOT / "scripts" / "run_target_semantic_temporal_evidence.py"
            ).exists(),
            "stage9_v2_audit_present": (ROOT / "scripts" / "audit_stage9_paired_semantic_temporal_fusion.py").exists(),
            "stage9_beneficial_rescue_audit_present": (
                ROOT / "scripts" / "audit_stage9_beneficial_rescue_signal.py"
            ).exists(),
            "stage9_score_compression_observable_audit_present": (
                ROOT / "scripts" / "audit_stage9_score_compression_and_observable_beneficial.py"
            ).exists(),
            "stage9_v5_2_dense_compression_loss_inspection_present": (
                ROOT / "scripts" / "inspect_stage9_v5_2_dense_compression_loss.py"
            ).exists(),
            "stage9_v5_5_beneficial_visibility_attribution_present": (
                ROOT / "scripts" / "inspect_stage9_v5_5_beneficial_visibility_attribution.py"
            ).exists(),
            "stage9_v5_5_front_vs_bev_visibility_gap_present": (
                ROOT / "scripts" / "audit_stage9_v5_5_front_vs_bev_visibility_gap.py"
            ).exists(),
            "stage9_v5_5_multicam_visibility_probe_present": (
                ROOT / "scripts" / "audit_stage9_v5_5_multicam_candidate_visibility_probe.py"
            ).exists(),
            "stage9_v6_multicam_semantic_cache_present": (
                ROOT / "scripts" / "generate_stage9_v6_multicam_semantic_cache_probe.py"
            ).exists(),
            "stage9_v6_multicam_semantic_cache_quality_present": (
                ROOT / "scripts" / "audit_stage9_v6_multicam_semantic_cache_quality.py"
            ).exists(),
            "stage9_v6_visibility_guided_dense_probe_present": (
                ROOT / "scripts" / "audit_stage9_v6_visibility_guided_dense_correspondence_probe.py"
            ).exists(),
            "stage9_v6_1_plus_cvpr_robustness_present": (
                ROOT / "scripts" / "audit_stage9_v6_1_plus_cvpr_robustness.py"
            ).exists(),
            "stage10_small_scope_v6_prototype_present": (
                ROOT / "scripts" / "audit_stage10_small_scope_prototype_v6_coverage.py"
            ).exists(),
            "stage10_1_ordinary_1950_multicam_expansion_present": (
                ROOT / "scripts" / "audit_stage10_1_ordinary_1950_multicam_expansion.py"
            ).exists(),
            "stage10_2_failure_type_diagnosis_present": (
                ROOT / "scripts" / "audit_stage10_2_failure_type_diagnosis.py"
            ).exists(),
            "stage12_1_risk_coverage_present": (
                ROOT / "scripts" / "audit_stage12_1_risk_coverage_curves.py"
            ).exists(),
            "stage12_2_method_formalization_present": (
                ROOT / "scripts" / "audit_stage12_2_method_formalization.py"
            ).exists(),
            "stage12_3_i2pnet_transfer_present": (
                ROOT / "scripts" / "audit_stage12_3_i2pnet_transfer.py"
            ).exists(),
            "stage12_4_second_downstream_preflight_present": (
                ROOT / "scripts" / "audit_stage12_4_second_downstream_preflight.py"
            ).exists(),
            "stage12_5_statistical_reliability_present": (
                ROOT / "scripts" / "audit_stage12_5_statistical_reliability.py"
            ).exists(),
            "stage12_6_cvpr_package_present": (
                ROOT / "scripts" / "audit_stage12_6_cvpr_paper_package.py"
            ).exists(),
            "stage13_i2pnet_frozen_policy_transfer_present": (
                ROOT / "scripts" / "audit_stage13_i2pnet_frozen_policy_transfer.py"
            ).exists(),
            "stage13_second_downstream_bounded_attempt_present": (
                ROOT / "scripts" / "audit_stage13_second_downstream_bounded_attempt.py"
            ).exists(),
            "stage13_generalization_addendum_present": (
                ROOT / "scripts" / "audit_stage13_generalization_addendum.py"
            ).exists(),
            "stage13_5_rule_baseline_freeze_present": (
                ROOT / "scripts" / "audit_stage13_5_calibguard_rule_baseline_freeze.py"
            ).exists(),
            "stage14_ssl_manifest_builder_present": (
                ROOT / "scripts" / "build_stage14_ssl_risk_representation_manifest.py"
            ).exists(),
            "stage14_ssl_training_present": (
                ROOT / "scripts" / "train_stage14_ssl_risk_representation.py"
            ).exists(),
            "stage14_ssl_representation_audit_present": (
                ROOT / "scripts" / "audit_stage14_ssl_representation.py"
            ).exists(),
            "stage15_ssl_offline_extension_present": (
                ROOT / "scripts" / "audit_stage15_ssl_offline_extension.py"
            ).exists(),
            "stage9_v2_computation_started": (
                ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
            ).exists(),
            "stage9_beneficial_rescue_audit_ready": (
                ROOT / "outputs" / "stage9_beneficial_rescue_signal_audit.json"
            ).exists(),
            "stage9_score_compression_observable_audit_ready": (
                ROOT / "outputs" / "stage9_score_compression_observable_beneficial_audit.json"
            ).exists(),
            "stage9_v5_2_dense_compression_loss_inspection_ready": (
                ROOT / "outputs" / "stage9_v5_2_dense_compression_loss_inspection.json"
            ).exists(),
            "stage9_v5_5_beneficial_visibility_attribution_ready": (
                ROOT / "outputs" / "stage9_v5_5_beneficial_visibility_attribution.json"
            ).exists(),
            "stage9_v5_5_front_vs_bev_visibility_gap_ready": (
                ROOT / "outputs" / "stage9_v5_5_front_vs_bev_visibility_gap.json"
            ).exists(),
            "stage9_v5_5_multicam_visibility_probe_ready": (
                ROOT / "outputs" / "stage9_v5_5_multicam_candidate_visibility_probe.json"
            ).exists(),
            "stage9_v6_multicam_semantic_cache_ready": (
                ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe_report.json"
            ).exists(),
            "stage9_v6_multicam_semantic_cache_quality_ready": (
                ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_quality_audit.json"
            ).exists(),
            "stage9_v6_visibility_guided_dense_probe_ready": (
                ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe_audit.json"
            ).exists(),
            "stage9_v6_1_plus_cvpr_robustness_ready": (
                ROOT / "outputs" / "stage9_v6_1_plus_cvpr_robustness_report.json"
            ).exists(),
            "stage10_small_scope_v6_prototype_ready": (
                ROOT / "outputs" / "stage10_small_scope_v6_report.json"
            ).exists(),
            "stage10_1_ordinary_1950_multicam_expansion_ready": (
                ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_expansion_report.json"
            ).exists(),
            "stage10_2_failure_type_diagnosis_ready": (
                ROOT / "outputs" / "stage10_2_design_status.json"
            ).exists(),
            "stage12_1_risk_coverage_ready": bool(stage12_1.get("ready")),
            "stage12_3_i2pnet_preflight_ready": bool(stage12_3.get("ready")),
            "stage12_4_second_downstream_preflight_ready": bool(stage12_4.get("ready")),
            "stage12_5_statistical_reliability_ready": bool(stage12_5.get("ready")),
            "stage12_6_cvpr_package_ready": stage12_package_ready,
            "stage13_generalization_addendum_ready": stage13_addendum_ready,
            "stage13_5_rule_baseline_ready": stage13_5_rule_ready,
            "stage14_ssl_manifest_ready": bool(stage14_manifest.get("ready")),
            "stage14_ssl_leakage_ready": bool(stage14_leakage.get("ready")),
            "stage14_ssl_training_ready": bool(stage14_training.get("ready")),
            "stage14_ssl_representation_ready": bool(stage14_audit.get("ready")),
            "stage15_ssl_extension_ready": stage15_ssl_ready,
            "stage18b_reviewer_risk_ready": stage18b_ready,
            "stage18b_policy_changed": bool(stage18b_checks.get("policy_changed")),
            "stage18b_labels_used_for_policy_execution": bool(
                stage18b_checks.get("labels_used_for_policy_execution")
            ),
            "stage18c_generalization_closure_present": (
                ROOT / "scripts" / "audit_stage18c_generalization_closure.py"
            ).exists(),
            "stage18c_generalization_closure_ready": stage18c_ready,
            "stage18c_downstream2_extrinsic_sensitive": bool(
                stage18c.get("downstream2_extrinsic_sensitive")
            ),
            "stage18c_i2pnet_projection_checked": bool(
                stage18c.get("i2pnet_projection_magnitude_checked")
            ),
            "stage18d_simulated_update_selection_ready": stage18d_ready,
            "stage18d_full_audit": bool(stage18d.get("full_audit")),
            "stage18d_policy_changed": bool(stage18d.get("policy_changed")),
            "stage18d_labels_used_for_policy_execution": bool(
                stage18d.get("labels_used_for_policy_execution")
            ),
        },
        "stage12_cvpr_enhancement": {
            "main_result": stage12_6.get("main_result") or stage12_1.get("main_result"),
            "risk_coverage_ready": bool(stage12_1.get("ready")),
            "statistical_reliability_ready": bool(stage12_5.get("ready")),
            "i2pnet_candidate_source": {
                "candidate_cache_rows": cache_state["i2pnet_val_candidates"]["rows"],
                "candidate_compatibility": stage12_3.get("candidate_compatibility"),
                "transfer_status": stage12_3.get("transfer_status"),
                "claim_boundary": stage12_3.get("claim_boundary"),
            },
            "second_downstream": {
                "stage12_4_checks": stage12_4.get("stage12_4_checks"),
                "claim_boundary": stage12_4.get("claim_boundary"),
            },
            "claim_boundary": stage12_6.get("claim_boundary"),
            "status_note": stage12_6.get("status_note"),
        },
        "stage13_generalization": {
            "ready": stage13_addendum_ready,
            "stage13_status": stage13_addendum.get("stage13_status"),
            "i2pnet_axis": {
                "candidate_cache_rows": cache_state["i2pnet_val_candidates"]["rows"],
                "metric_harm_rows": int(stage13_i2pnet.get("metric_harm_rows", 0) or 0),
                "effect_label_rows": int(stage13_i2pnet.get("effect_label_rows", 0) or 0),
                "policy_transfer_rows": int(stage13_i2pnet.get("policy_transfer_rows", 0) or 0),
                "transfer_status": stage13_i2pnet.get("transfer_status"),
                "raw_transfer_ready": bool(stage13_i2pnet.get("raw_transfer_ready")),
                "v6_quality_ready": bool(stage13_i2pnet.get("v6_quality_ready")),
                "dense_token_rows": int(stage13_i2pnet.get("dense_token_rows", 0) or 0),
                "blockers": stage13_i2pnet.get("blockers"),
                "claim_boundary": stage13_i2pnet.get("claim_boundary"),
            },
            "second_downstream_axis": {
                "second_camera_sensitive_downstream_ready": bool(
                    stage13_second.get("second_camera_sensitive_downstream_ready")
                ),
                "bounded_blocker": bool(stage13_second.get("bounded_blocker")),
                "claim_boundary": stage13_second.get("claim_boundary"),
            },
            "claim_boundary": stage13_addendum.get("claim_boundary"),
            "status_note": stage13_addendum.get("status_note"),
        },
        "stage13_5_14_15_ssl": {
            "rule_baseline_ready": stage13_5_rule_ready,
            "rule_baseline_main_result": (stage13_5_rule.get("policy_contract") or {}).get(
                "main_result"
            ),
            "manifest_ready": bool(stage14_manifest.get("ready")),
            "manifest_rows": (stage14_manifest.get("stats") or {}).get("manifest_rows"),
            "eligible_intersection_candidates": (stage14_manifest.get("stats") or {}).get(
                "eligible_intersection_candidates"
            ),
            "leakage_ready": bool(stage14_leakage.get("ready")),
            "training_ready": bool(stage14_training.get("ready")),
            "training_rows": (stage14_training.get("training") or {}).get("training_rows"),
            "representation_ready": bool(stage14_audit.get("ready")),
            "embedding_rows": (stage14_audit.get("embedding_stats") or {}).get("rows"),
            "stage15_extension_ready": stage15_ssl_ready,
            "stage15_extension_verdict": stage15_extension.get("extension_verdict"),
            "stage15_zero_harmful_topk_audit": stage15_extension.get(
                "zero_harmful_topk_audit"
            ),
            "claim_boundary": {
                "calibguard_rule_changed": bool(
                    (stage15_extension.get("claim_boundary") or {}).get(
                        "calibguard_rule_changed"
                    )
                ),
                "new_accepts_merged_to_main_table": bool(
                    (stage15_extension.get("claim_boundary") or {}).get(
                        "new_accepts_merged_to_main_table"
                    )
                ),
                "labels_used_only_for_offline_audit": bool(
                    (stage15_extension.get("claim_boundary") or {}).get(
                        "labels_used_only_for_offline_audit"
                    )
                ),
            },
        },
        "stage18b_reviewer_risk_reduction": {
            "ready": stage18b_ready,
            "stage": stage18b.get("stage"),
            "main_result": stage18b.get("main_result"),
            "outputs": stage18b.get("outputs"),
            "checks": stage18b_checks,
            "claim_boundary": stage18b_boundary,
            "i2pnet_source_axis_status": (stage18b.get("summaries") or {}).get(
                "i2pnet_source_axis_status"
            ),
            "governance_note": (
                "Stage18B uses labels and metadata for training, calibration, stratification, "
                "and audit only; it does not change CalibGuard-Rule execution inputs."
            ),
        },
        "stage18c_generalization_closure": {
            "ready": stage18c_ready,
            "generalization_claim_level": stage18c.get("generalization_claim_level"),
            "main_result": stage18c.get("main_result"),
            "policy_changed": stage18c.get("policy_changed"),
            "threshold_retuned": stage18c.get("threshold_retuned"),
            "labels_used_for_policy_execution": stage18c.get("labels_used_for_policy_execution"),
            "stage18c_accept_merged_into_main_table": stage18c.get(
                "stage18c_accept_merged_into_main_table"
            ),
            "downstream2": {
                "camera_sensitive": stage18c.get("downstream2_camera_sensitive"),
                "extrinsic_sensitive": stage18c.get("downstream2_extrinsic_sensitive"),
                "metric_noise_floor_estimated": stage18c.get(
                    "downstream2_metric_noise_floor_estimated"
                ),
                "d0": stage18c_d0,
            },
            "i2pnet": {
                "transfer_status": stage18c_i2pnet.get("transfer_status"),
                "candidate_semantics_checked": stage18c_i2pnet.get("candidate_semantics_checked"),
                "coordinate_contract_passed": stage18c_i2pnet.get(
                    "i2pnet_coordinate_contract_passed"
                ),
                "projection_magnitude_checked": stage18c_i2pnet.get(
                    "i2pnet_projection_magnitude_checked"
                ),
                "final_compatible_rows": stage18c_i2pnet.get("final_compatible_rows"),
                "claim_boundary": stage18c_i2p_boundary,
            },
            "claim_boundary": stage18c_boundary,
            "status_note": stage18c.get("status_note"),
        },
        "stage18d_simulated_update_selection": {
            "ready": stage18d_ready,
            "full_audit": bool(stage18d.get("full_audit")),
            "stage": stage18d.get("stage"),
            "main_result_unchanged": stage18d_main,
            "protocol_summaries": stage18d_protocols,
            "reference_boundary": stage18d_reference_boundary,
            "claim_boundary": stage18d_boundary,
            "i2pnet": {
                "ready": bool(stage18d_i2pnet.get("ready")),
                "full_audit": bool(stage18d_i2pnet.get("full_audit")),
                "summary": stage18d_i2pnet.get("summary"),
                "pred_semantics": stage18d_i2pnet.get("pred_semantics"),
                "claim_boundary": stage18d_i2pnet.get("claim_boundary"),
            },
            "gtperturb": {
                "ready": bool(stage18d_gtperturb.get("ready")),
                "full_audit": bool(stage18d_gtperturb.get("full_audit")),
                "summary": stage18d_gtperturb.get("summary"),
                "paired_reverse_direction": stage18d_gtperturb.get("paired_reverse_direction"),
                "claim_boundary": stage18d_gtperturb.get("claim_boundary"),
            },
        },
        "stage18e_multi_upstream_scaffold": {
            "ready": stage18e_ready,
            "stage": stage18e.get("stage"),
            "real_multi_upstream_generalization_ready": stage18e.get(
                "real_multi_upstream_generalization_ready"
            ),
            "fixed_downstream": stage18e.get("fixed_downstream"),
            "policy_changed": stage18e.get("policy_changed"),
            "threshold_retuned": stage18e.get("threshold_retuned"),
            "stage10_12_main_table_changed": stage18e.get("stage10_12_main_table_changed"),
            "current_ladder_rows": stage18e.get("current_ladder_rows"),
            "claim_boundary": stage18e_boundary,
        },
        "stage18f_i2pnet_natural_materialization": {
            "ready": stage18f_ready,
            "stage": stage18f.get("stage"),
            "generalization_level": stage18f.get("generalization_level"),
            "run_scope": stage18f_run_scope,
            "compatibility": stage18f_compatibility,
            "effect_label_audit_materialized": stage18f.get("effect_label_audit_materialized"),
            "frozen_policy_audit_materialized": stage18f.get("frozen_policy_audit_materialized"),
            "claim_boundary": stage18f_boundary,
        },
        "stage18g_universal_common_input_protocol": {
            "ready": stage18g_ready,
            "stage": stage18g.get("stage"),
            "target_common_input_pool": stage18g.get("target_common_input_pool"),
            "full_common_input_comparison_ready": stage18g.get("full_common_input_comparison_ready"),
            "current_executable_pool": stage18g.get("current_executable_pool"),
            "coverage": stage18g.get("coverage"),
            "claim_boundary": stage18g_boundary,
        },
        "stage18h_i2pnet_natural_effect_label_audit": {
            "audit_ready": stage18h_audit_ready,
            "ready": stage18h.get("ready"),
            "stage": stage18h.get("stage"),
            "target_common_input_pool": stage18h.get("target_common_input_pool"),
            "rank0_only": stage18h.get("rank0_only"),
            "metric_harm_rows": stage18h.get("metric_harm_rows"),
            "effect_label_rows": stage18h.get("effect_label_rows"),
            "full_pool_effect_labels_materialized": stage18h.get("full_pool_effect_labels_materialized"),
            "frozen_policy_audit_materialized": stage18h.get("frozen_policy_audit_materialized"),
            "primary_effect_label_counts": stage18h_counts,
            "claim_boundary": stage18h.get("claim_boundary"),
            "outputs": stage18h_outputs,
        },
        "stage18i_i2pnet_natural_frozen_policy_audit": {
            "ready": stage18i_ready,
            "stage": stage18i.get("stage"),
            "transfer_status": stage18i.get("transfer_status"),
            "target_common_input_pool": stage18i.get("target_common_input_pool"),
            "rank0_only": stage18i.get("rank0_only"),
            "direct_writeback_counts": stage18i_direct_counts,
            "accepted_definition": stage18i.get("accepted_definition"),
            "accepted_counts": stage18i_accepted_counts,
            "stage18f_compatible_rows": stage18i.get("stage18f_compatible_rows"),
            "stage18h_rank0_compatible_subset": stage18i.get("stage18h_rank0_compatible_subset"),
            "claim_boundary": stage18i_boundary,
            "outputs": stage18i_outputs,
        },
        "route_gates": reproduction.get("routes", {}),
        "state_marker": reproduction.get("state_marker")
        or (
            "write_stage18d_controlled_simulated_update_selection_as_extension_without_main_table_merge"
            if stage18d_ready
            else None
        )
        or stage18c.get("status_note")
        or stage15_extension.get("status_note")
        or stage13_addendum.get("status_note")
        or stage12_6.get("status_note"),
        "governance_findings": [
            "nuScenes official 10-sweep data is locally complete",
            "downstream reproduction evidence is retained; selected upstream reproduction is ready at reported table precision and must not be expanded to all upstream methods",
            "direct writeback current-vs-candidate evidence is retained for benchmark construction",
            "Stage 9 v2 paired evidence code paths are separated from effect-label evaluation paths",
            "Stage 9 beneficial rescue audit is evaluation-only and does not tune Stage 10",
            "Stage 9 score compression and observable beneficial audit is evaluation-only and keeps Stage 10 pending",
            "Stage 9 v5.2 dense compression loss inspection is evaluation-only and keeps Stage 10 pending",
            "Stage 10 small-scope prototype is ready only inside the v6 179-candidate coverage; full 68,298, OOF learning and DeepSets remain outside the current claim",
            "Stage 10.1 ordinary 1,950 expansion is complete as a diagnosis, but Gate F does not meet the zero-harmful-accept paper standard on ordinary distribution",
            "Stage 10.2 failure-type diagnosis splits harmful/no-risk accepts; next design is R-aware and secondary-risk-aware rather than threshold retuning",
            "Stage 12 keeps the frozen 332/0/0 main result and adds risk-coverage curves plus statistical reliability, but does not promote learned surrogate accepts",
            "Stage 13 has rebuilt the I2PNet val candidate cache and materialized BEVFusion metric-harm plus Stage5-style effect labels to 6,019 rows; the I2PNet frozen-policy transfer attempt is blocked by pre-writeback evidence quality and dense-overlap limits",
            "Stage 12 second-downstream evidence records TransFusion-Lidar as LiDAR-only; it is not camera-sensitive writeback generalization evidence",
            "Stage 13 second-downstream evidence keeps MV2D as a bounded blocker unless a runnable camera-sensitive detector is materialized",
            "Stage 13.5 freezes CalibGuard-Rule as the 332/0/0 main baseline; Stage 14/15 SSL artifacts are a parallel representation audit and do not change the main table",
            "Stage 14 SSL training manifest and training report are label-free; Stage 15 may use labels only for offline evaluation",
            "Stage18C records MV2D as a blocked second-downstream route until extrinsic writeback output sensitivity and metric noise floor are established",
            "Stage18C records I2PNet as a candidate-semantics and pose/reprojection compatibility blocker; it must not be used as CalibGuard success or failure evidence yet",
            "Stage18D reframes online writeback as extrinsic update selection; BEVCalib-natural remains the main 332/0/0 result",
            "Stage18D simulated protocols may use reference for construction/offline labeling but keep reference, downstream metrics and effect labels out of policy execution",
            "Stage18D I2PNet-sim and GT-perturb-sim are extension/limitation evidence only and are not merged into the Stage10.12 main table",
            "Stage18E materializes a real multi-upstream scaffold only: BEVCalib-natural remains G3; Stage18F/G move I2PNet-natural to G1/U3 pool-ready; UniCalib-natural remains a G0/U0 blocker",
            "Stage18H materializes I2PNet-natural direct-writeback effect labels on the rank0 common-input pool",
            "Stage18I materializes I2PNet-natural frozen-policy supplement evidence on the same 34,149 rank0 common-input rows without policy retuning or Stage10 main-table merge",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "official_10sweep_ready": result["nuscenes_data"]["official_10sweep_ready"],
                "direct_writeback_rows": direct_rows,
                "missing_direct_writeback_rows": result["direct_writeback_benchmark"]["missing_rows"],
                "candidate_cache_ready": candidate_cache_ready,
                "stage5_effect_ready": result["stage5_effect_benchmark"]["ready"],
                "state_marker": result["state_marker"],
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
