from __future__ import annotations

import pytest

from scripts import audit_stage11_1_policy_distillation_surrogate as stage11_1
from scripts import audit_stage18a_cvpr_closure_package as stage18a
from scripts import audit_stage18b_cvpr_reviewer_risk_reduction as stage18b
from scripts import audit_stage24b_targeted_utility_evidence as stage24b
from scripts import audit_stage24b2_utility_realization_redesign as stage24b2


def test_historical_learning_feature_lists_exclude_coverage_category() -> None:
    assert "coverage_category" not in stage11_1.CATEGORICAL_FEATURES
    assert "coverage_category" not in stage18a.CATEGORICAL_FEATURES
    assert "coverage_category" not in stage18b.CATEGORICAL_FEATURES
    assert "coverage_category" not in stage24b.MODEL_CATEGORICAL_FEATURES
    assert "coverage_category" not in stage24b2.UTILITY_CATEGORICAL_FEATURES


def test_stage18b_excludes_policy_bucket_with_tainted_materialization_lineage() -> None:
    assert "stage10_9_policy_bucket" not in stage18b.CATEGORICAL_FEATURES
    assert "stage10_9_policy_bucket" in stage18b.HISTORICALLY_DERIVED_MODEL_FIELDS


@pytest.mark.parametrize(
    "guard",
    [
        stage11_1.assert_model_feature_schema_clean,
        stage18a.assert_model_feature_schema_clean,
        stage18b.assert_model_feature_schema_clean,
        stage24b.assert_model_feature_schema_clean,
    ],
)
def test_current_historical_model_schemas_pass_runtime_leakage_guards(guard) -> None:
    guard()


def test_stage24b_guard_rejects_label_derived_neutral_metadata() -> None:
    with pytest.raises(ValueError, match="coverage_category"):
        stage24b.assert_model_feature_schema_clean(
            [],
            ["coverage_category"],
            context="unit-test",
        )


def test_stage18b_guard_rejects_tainted_policy_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage18b, "CATEGORICAL_FEATURES", ("stage10_9_policy_bucket",))
    with pytest.raises(ValueError, match="stage10_9_policy_bucket"):
        stage18b.assert_model_feature_schema_clean()


def test_stage24b2_probe_reuses_stage24b_runtime_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_schema(*args, **kwargs) -> None:
        raise ValueError("stage24b2-schema-guard")

    monkeypatch.setattr(stage24b2.stage24b, "assert_model_feature_schema_clean", reject_schema)
    with pytest.raises(ValueError, match="stage24b2-schema-guard"):
        stage24b2.train_binary_probe(
            stage24b2.pd.DataFrame(),
            positive_label="beneficial",
            negative_labels={"no_risk_change"},
            numeric_features=[],
            categorical_features=[],
            output_column="score",
        )
