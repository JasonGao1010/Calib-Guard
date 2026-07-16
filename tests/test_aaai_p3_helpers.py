from __future__ import annotations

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
