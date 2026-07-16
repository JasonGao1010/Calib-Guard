from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import audit_aaai_p3_v2_statistics as stats
from scripts import run_aaai_p3_v2_retraining as retrain


def test_sample_winner_pool_keeps_one_candidate_per_sample() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["a0", "a1", "b0", "b1"],
            "sample_token": ["a", "a", "b", "b"],
            "scene_name": ["s1", "s1", "s2", "s2"],
            "source": ["x", "y", "x", "y"],
            "final_label": ["beneficial", "harmful", "no_risk_change", "beneficial"],
        }
    )
    winners, scores = stats.sample_winner_pool(
        frame,
        np.asarray([0.9, 0.8, 0.1, 0.2]),
        "beneficial_vs_no_risk",
    )

    assert winners["candidate_id"].tolist() == ["a0", "b1"]
    assert scores.tolist() == [0.9, 0.2]


def test_tie_aware_topk_reports_non_realizable_cutoff() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["a", "b", "c", "d"],
            "final_label": ["beneficial", "harmful", "no_risk_change", "beneficial"],
        }
    )
    row = stats.tie_aware_topk(
        frame,
        np.asarray([1.0, 1.0, 1.0, 0.5]),
        "beneficial_vs_no_risk",
        "toy",
        2,
        "candidate_rows",
    )

    assert row["threshold_realizable_exact_k"] is False
    assert row["strictly_better_rows"] == 0
    assert row["cutoff_tie_rows"] == 3
    assert row["exact_k_harmful_min_over_tie_breaks"] == 0
    assert row["exact_k_harmful_max_over_tie_breaks"] == 1


def test_sample_constrained_ties_propagate_both_choice_levels() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["a0", "a1", "b0", "b1", "c0", "c1"],
            "sample_token": ["a", "a", "b", "b", "c", "c"],
            "scene_name": ["s1", "s1", "s2", "s2", "s3", "s3"],
            "source": ["x", "y", "x", "y", "x", "y"],
            "final_label": [
                "beneficial",
                "no_risk_change",
                "harmful",
                "no_risk_change",
                "beneficial",
                "beneficial",
            ],
        }
    )
    row = stats.sample_constrained_tie_aware_topk(
        frame,
        np.asarray([1.0, 1.0, 1.0, 1.0, 0.5, 0.4]),
        "beneficial_vs_no_risk",
        "toy",
        1,
    )

    assert row["within_sample_tie_samples"] == 2
    assert row["within_sample_ties_with_label_disagreement"] == 2
    assert row["cutoff_tie_rows"] == 2
    assert row["two_level_exact_k_beneficial_min"] == 0
    assert row["two_level_exact_k_beneficial_max"] == 1
    assert row["two_level_exact_k_harmful_min"] == 0
    assert row["two_level_exact_k_harmful_max"] == 1
    assert row["two_level_exact_k_no_risk_change_min"] == 0
    assert row["two_level_exact_k_no_risk_change_max"] == 1


def test_common_no_risk_sensitivity_uses_shared_negative_class() -> None:
    frame = pd.DataFrame(
        {
            "scene_name": ["s1"] * 3 + ["s2"] * 3,
            "final_label": [
                "harmful",
                "beneficial",
                "no_risk_change",
                "harmful",
                "beneficial",
                "no_risk_change",
            ],
            "harmful_vs_safe__toy__mean": [0.9, 0.4, 0.1, 0.8, 0.3, 0.2],
            "beneficial_vs_no_risk__toy__mean": [0.3, 0.9, 0.1, 0.4, 0.8, 0.2],
        }
    )
    row, _ = stats.common_no_risk_gap_bootstrap(frame, "toy", 100, 7)

    assert row["harmful_positive_rows"] == 2
    assert row["beneficial_positive_rows"] == 2
    assert row["shared_no_risk_negative_rows"] == 2
    assert row["harmful_vs_no_risk_roc_auc"] == 1.0
    assert row["beneficial_vs_no_risk_roc_auc"] == 1.0
    assert row["paired_common_no_risk_roc_auc_gap"] == 0.0


def test_margin_relabel_uses_frozen_inclusive_boundaries() -> None:
    frame = pd.DataFrame(
        {
            "DeltaH_for_audit_only": [
                "-0.010",
                "-0.005",
                "0",
                "0.005",
                "0.010",
            ]
        }
    )
    counts = retrain.relabel_with_margin(frame, 0.005)

    assert frame["final_label"].tolist() == [
        "beneficial",
        "beneficial",
        "no_risk_change",
        "harmful",
        "harmful",
    ]
    assert counts == {"beneficial": 2, "harmful": 2, "no_risk_change": 1}


def test_zero_margin_keeps_exact_zero_neutral() -> None:
    frame = pd.DataFrame({"DeltaH_for_audit_only": ["-0.1", "0", "0.1"]})

    counts = retrain.relabel_with_margin(frame, 0.0)

    assert frame["final_label"].tolist() == ["beneficial", "no_risk_change", "harmful"]
    assert counts == {"beneficial": 1, "harmful": 1, "no_risk_change": 1}


def test_source_blind_variant_removes_both_identity_columns() -> None:
    frame = pd.DataFrame(
        {
            "source": ["a", "b"],
            "protocol": ["a", "b"],
            "value": ["1", "2"],
        }
    )
    features, numeric, categorical, _ = retrain.variant_features(
        frame,
        ["source", "protocol", "value"],
        source_blind=True,
    )

    assert features == ["value"]
    assert numeric == ["value"]
    assert categorical == []


def test_raw_lineage_variant_removes_historically_label_tuned_fields() -> None:
    frame = pd.DataFrame(
        {
            **{feature: ["false", "true"] for feature in retrain.LINEAGE_TUNED_FEATURES},
            "pose_delta_rot_deg": ["0.1", "0.2"],
        }
    )
    features, numeric, categorical, _ = retrain.variant_features(
        frame,
        [*retrain.LINEAGE_TUNED_FEATURES, "pose_delta_rot_deg"],
        source_blind=False,
        excluded_features=retrain.LINEAGE_TUNED_FEATURES,
    )

    assert features == ["pose_delta_rot_deg"]
    assert numeric == ["pose_delta_rot_deg"]
    assert categorical == []


def test_single_candidate_raw_variant_removes_paired_context_and_tuned_fields() -> None:
    removed = (
        *retrain.LINEAGE_TUNED_FEATURES,
        *retrain.PAIRED_CANDIDATE_CONTEXT_FEATURES,
    )
    frame = pd.DataFrame(
        {
            "source": ["a", "b"],
            "protocol": ["a", "b"],
            **{feature: ["false", "true"] for feature in removed},
            "pose_delta_rot_deg": ["0.1", "0.2"],
        }
    )
    features, numeric, categorical, _ = retrain.variant_features(
        frame,
        ["source", "protocol", *removed, "pose_delta_rot_deg"],
        source_blind=True,
        excluded_features=retrain.SINGLE_CANDIDATE_RAW_EXCLUSIONS,
    )

    assert features == ["pose_delta_rot_deg"]
    assert numeric == ["pose_delta_rot_deg"]
    assert categorical == []


def test_clustered_bootstrap_accepts_a_subset_mask() -> None:
    frame = pd.DataFrame(
        {
            "scene_name": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "final_label": [
                "beneficial",
                "no_risk_change",
                "beneficial",
                "no_risk_change",
                "beneficial",
                "no_risk_change",
                "beneficial",
                "no_risk_change",
            ],
            "beneficial_vs_no_risk__toy__mean": [
                0.9,
                0.1,
                0.8,
                0.2,
                0.7,
                0.3,
                0.6,
                0.4,
            ],
        }
    )
    subset = np.asarray([True, True, True, True, False, False, False, False])

    summary, _ = stats.clustered_bootstrap(
        frame,
        "beneficial_vs_no_risk",
        "toy",
        100,
        7,
        subset=subset,
    )

    assert summary["rows"] == 4
    assert summary["scenes"] == 2
