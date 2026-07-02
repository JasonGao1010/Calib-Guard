import pytest

from calibguard.io import iter_jsonl, write_jsonl
from calibguard.leakage import assert_no_prewriteback_leakage, find_forbidden_prewriteback_keys


def test_iter_jsonl_nonpositive_limit_reads_no_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"candidate_id": "a"}, {"candidate_id": "b"}])

    assert list(iter_jsonl(path, limit=0)) == []
    assert list(iter_jsonl(path, limit=-1)) == []


def test_leakage_detection_recurses_nested_payload():
    payload = {
        "candidate_id": "ok",
        "nested": [{"safe_feature": 1.0}, {"effect_label": "beneficial"}],
    }

    assert "nested[1].effect_label" in find_forbidden_prewriteback_keys(payload)
    with pytest.raises(ValueError, match="forbidden pre-writeback fields"):
        assert_no_prewriteback_leakage(payload, context="unit-test")
