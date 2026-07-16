from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from scripts import audit_aaai_p3_scene_observability as p3


def test_score_block_prefix_never_splits_equal_scores() -> None:
    labels = np.asarray(["beneficial", "no_risk_change", "beneficial"])
    scores = np.asarray([1.0, 1.0, 0.9])
    order = np.asarray([0, 1, 2])

    harmful_free, beneficial_only = p3.score_block_prefix_lengths(labels, scores, order)

    assert harmful_free == 3
    assert beneficial_only == 0


def test_stable_score_order_uses_candidate_id_for_ties() -> None:
    scores = np.asarray([1.0, 1.0, 0.5])
    candidate_ids = np.asarray(["candidate-b", "candidate-a", "candidate-c"])

    order = p3.stable_score_order(scores, candidate_ids, ascending=False)

    assert order.tolist() == [1, 0, 2]


def test_required_scene_metadata_missing_is_blocking(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(p3, "SCENE_META", tmp_path / "missing-scene.json")
    frame = pd.DataFrame({"scene_name": ["scene-0001"]})

    with pytest.raises(RuntimeError, match="frozen scene metadata"):
        p3.add_scene_metadata(frame, required=True)


def test_smoke_requires_explicit_staging_directory(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["p3", "--smoke"])

    with pytest.raises(SystemExit):
        p3.parse_args()


def test_canonical_publish_requires_explicit_flag(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["p3"])

    with pytest.raises(SystemExit):
        p3.parse_args()


def test_staged_output_directory_cannot_be_canonical_outputs(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["p3", "--smoke", "--output-dir", str(p3.OUTPUTS)],
    )

    with pytest.raises(SystemExit):
        p3.parse_args()


def test_atomic_replace_preserves_existing_file_on_writer_failure(tmp_path) -> None:
    target = tmp_path / "artifact.csv"
    target.write_text("canonical\n", encoding="utf-8")

    def fail_after_partial_write(temporary) -> None:
        temporary.write_text("partial\n", encoding="utf-8")
        raise RuntimeError("simulated write failure")

    with pytest.raises(RuntimeError, match="simulated"):
        p3.atomic_replace(target, fail_after_partial_write)

    assert target.read_text(encoding="utf-8") == "canonical\n"


def test_publish_staged_family_replaces_report_last(tmp_path, monkeypatch) -> None:
    staged = {
        "data": tmp_path / "staged-data.csv",
        "report": tmp_path / "staged-report.json",
    }
    canonical = {
        "data": tmp_path / "canonical-data.csv",
        "report": tmp_path / "canonical-report.json",
    }
    staged["data"].write_text("new-data\n", encoding="utf-8")
    staged["report"].write_text('{"new": true}\n', encoding="utf-8")
    canonical["data"].write_text("old-data\n", encoding="utf-8")
    canonical["report"].write_text('{"old": true}\n', encoding="utf-8")
    order: list[str] = []
    original_replace = p3.Path.replace

    def tracked_replace(path, target):
        order.append(path.name)
        return original_replace(path, target)

    monkeypatch.setattr(p3.Path, "replace", tracked_replace)
    p3.publish_staged_family(staged, canonical)

    assert order == ["staged-data.csv", "staged-report.json"]
    assert canonical["data"].read_text(encoding="utf-8") == "new-data\n"
    assert canonical["report"].read_text(encoding="utf-8") == '{"new": true}\n'


def test_frozen_feature_schema_hash_is_exact() -> None:
    categorical = list(p3.FROZEN_CATEGORICAL_FEATURES)
    numeric = [feature for feature in p3.FROZEN_FEATURES if feature not in categorical]

    observed = p3.feature_schema_sha256(list(p3.FROZEN_FEATURES), numeric, categorical)

    assert observed == p3.FROZEN_FEATURE_SCHEMA_SHA256


def test_label_derived_coverage_category_is_not_a_frozen_feature() -> None:
    assert "coverage_category" not in p3.FROZEN_FEATURES
    assert "coverage_category" not in p3.FROZEN_CATEGORICAL_FEATURES


def test_linear_margin_uses_raw_decision_score() -> None:
    class ToyPipeline:
        def decision_function(self, _):
            return np.asarray([-3.0, 0.0, 4.0])

        def predict_proba(self, _):
            raise AssertionError("linear-margin ranking must not call predict_proba")

    scores = p3.predict_score(ToyPipeline(), "linear_margin", pd.DataFrame())

    assert scores.tolist() == [-3.0, 0.0, 4.0]
