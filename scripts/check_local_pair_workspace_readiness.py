#!/usr/bin/env python3
"""Check the active CalibGuard workspace contract."""

from __future__ import annotations

import json
from pathlib import Path

from semantic_temporal_readiness_common import build_state, write_result


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "local_pair_workspace_readiness.json"


def main() -> None:
    state = build_state()
    result = {
        "schema_version": "calibguard.workspace_readiness.semantic_temporal.v1",
        "ready": state["ready"],
        "active_mainline": state["active_mainline"],
        "current_stage": state["current_stage"],
        "state_marker": state.get("state_marker") or state.get("historical_status_marker"),
        "active_docs": state["docs"]["active_docs"],
        "required_code_entries": state["code"]["required_code_entries"],
        "temporal_window": state["temporal_window"],
        "smoke_evidence": state["smoke_evidence"],
        "ordinary_evidence": state["ordinary_evidence"],
        "stage9_v2_audit": state["stage9_v2_audit"],
        "positive_interface_freeze_audit": state["positive_interface_freeze_audit"],
        "longer_window_temporal_accumulation_audit": state["longer_window_temporal_accumulation_audit"],
        "rwise_evidence_alignment_audit": state["rwise_evidence_alignment_audit"],
        "stage9_v3_geometric_feasibility_audit": state["stage9_v3_geometric_feasibility_audit"],
        "stage9_v3_raw_geometric_evidence": state["stage9_v3_raw_geometric_evidence"],
        "stage9_v3_raw_positive_cluster_inspection": state["stage9_v3_raw_positive_cluster_inspection"],
        "stage9_v4_3d_occupancy_evidence": state["stage9_v4_3d_occupancy_evidence"],
        "stage9_v4_3d_positive_cluster_inspection": state["stage9_v4_3d_positive_cluster_inspection"],
        "stage9_v5_full_sensor_feature_cache": state["stage9_v5_full_sensor_feature_cache"],
        "stage9_v5_full_sensor_pairwise_evidence": state["stage9_v5_full_sensor_pairwise_evidence"],
        "stage9_v5_full_sensor_positive_cluster_inspection": state["stage9_v5_full_sensor_positive_cluster_inspection"],
        "stage9_v5_full_sensor_harmful_leakage_inspection": state["stage9_v5_full_sensor_harmful_leakage_inspection"],
        "stage9_v5_1_local_alignment_feature_cache": state["stage9_v5_1_local_alignment_feature_cache"],
        "stage9_v5_1_local_alignment_and_harm_suppression": state[
            "stage9_v5_1_local_alignment_and_harm_suppression"
        ],
        "stage9_v5_2_dense_correspondence_feature_cache": state["stage9_v5_2_dense_correspondence_feature_cache"],
        "stage9_v5_2_dense_correspondence_alignment": state["stage9_v5_2_dense_correspondence_alignment"],
        "stage9_v5_2_harmful_leakage_replay": state["stage9_v5_2_harmful_leakage_replay"],
        "stage9_v5_2_safe_dense_gate": state["stage9_v5_2_safe_dense_gate"],
        "stage9_v5_2_dense_compression_loss_inspection": state[
            "stage9_v5_2_dense_compression_loss_inspection"
        ],
        "stage9_v5_3_dense_token_set_dataset": state["stage9_v5_3_dense_token_set_dataset"],
        "stage9_v5_3_topk_risk_veto": state["stage9_v5_3_topk_risk_veto"],
        "stage9_v5_3_positive_cluster": state["stage9_v5_3_positive_cluster"],
        "stage9_v5_3_failure_modes": state["stage9_v5_3_failure_modes"],
        "stage9_v5_4_safe_positive": state["stage9_v5_4_safe_positive"],
        "stage9_v5_4_rwise_token_alignment": state["stage9_v5_4_rwise_token_alignment"],
        "stage9_v5_4_veto_preserving_gate": state["stage9_v5_4_veto_preserving_gate"],
        "stage9_v5_5_beneficial_visibility_attribution": state[
            "stage9_v5_5_beneficial_visibility_attribution"
        ],
        "stage9_v5_5_front_vs_bev_visibility_gap": state["stage9_v5_5_front_vs_bev_visibility_gap"],
        "stage9_v5_5_multicam_visibility_probe": state["stage9_v5_5_multicam_visibility_probe"],
        "stage9_v6_multicam_semantic_cache": state["stage9_v6_multicam_semantic_cache"],
        "stage9_v6_multicam_semantic_cache_quality": state["stage9_v6_multicam_semantic_cache_quality"],
        "stage9_v6_visibility_guided_dense_probe": state["stage9_v6_visibility_guided_dense_probe"],
        "stage9_v6_multicam_gate_contamination": state["stage9_v6_multicam_gate_contamination"],
        "stage9_v6_camera_agreement_density": state["stage9_v6_camera_agreement_density"],
        "stage9_v6_camerawise_risk_veto": state["stage9_v6_camerawise_risk_veto"],
        "stage9_v6_1_veto_preserving_multicam_gate": state["stage9_v6_1_veto_preserving_multicam_gate"],
        "stage9_v6_1_plus_cvpr_robustness": state["stage9_v6_1_plus_cvpr_robustness"],
        "stage10_small_scope_v6_prototype": state["stage10_small_scope_v6_prototype"],
        "stage10_1_ordinary_1950_multicam_expansion": state[
            "stage10_1_ordinary_1950_multicam_expansion"
        ],
        "stage10_2_failure_type_diagnosis": state["stage10_2_failure_type_diagnosis"],
        "stage10_3_r_aware_secondary_risk_defer_gate": state[
            "stage10_3_r_aware_secondary_risk_defer_gate"
        ],
        "stage10_4_prewriteback_secondary_risk_and_narrow_veto": state[
            "stage10_4_prewriteback_secondary_risk_and_narrow_veto"
        ],
        "stage10_5_residual_contamination_diagnosis": state[
            "stage10_5_residual_contamination_diagnosis"
        ],
        "stage10_6_quality_split_and_targeted_veto_probe": state[
            "stage10_6_quality_split_and_targeted_veto_probe"
        ],
        "stage10_7_quality_bucket_prewriteback_trigger_audit": state[
            "stage10_7_quality_bucket_prewriteback_trigger_audit"
        ],
        "stage10_8_final_policy_table_freeze": state[
            "stage10_8_final_policy_table_freeze"
        ],
        "stage10_9_controlled_wider_validation": state[
            "stage10_9_controlled_wider_validation"
        ],
        "stage10_10_paper_table_and_defer_cost": state[
            "stage10_10_paper_table_and_defer_cost"
        ],
        "stage10_11_full_run_readiness": state["stage10_11_full_run_readiness"],
        "stage10_12_full_68298_frozen_transfer": state[
            "stage10_12_full_68298_frozen_transfer"
        ],
        "stage10_13_full_defer_taxonomy": state["stage10_13_full_defer_taxonomy"],
        "semantic_quality": state["semantic_quality"],
        "stage6_boundary": state["stage6_boundary"],
        "stage7_semantic_regions": state["stage7_semantic_regions"],
        "stage8_temporal_window": state["stage8_temporal_window"],
        "stage10_policy": state["stage10_policy"],
        "failures": state["failures"],
    }
    write_result(OUTPUT, result)
    print(json.dumps({"ready": result["ready"], "failures": result["failures"]}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
