from __future__ import annotations

import math

import pytest

from calibguard.schemas import UpstreamCandidateManifestRecord


IDENTITY = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def valid_record(**overrides):
    payload = {
        "candidate_id": "candidate-1",
        "sample_token": "sample-1",
        "upstream_source": "BEVCalib",
        "protocol": "BEVCalib-natural",
        "reproduction_label": "official_or_near_official_reproduction",
        "T_base": IDENTITY,
        "T_prop": IDENTITY,
        "T_ref": IDENTITY,
    }
    payload.update(overrides)
    return UpstreamCandidateManifestRecord(**payload)


def test_valid_candidate_manifest_record() -> None:
    record = valid_record()

    assert record.candidate_id == "candidate-1"
    assert record.policy_input_view()["T_prop"] == IDENTITY


@pytest.mark.parametrize("field_name", ["candidate_id", "sample_token", "upstream_source", "protocol"])
def test_candidate_manifest_rejects_empty_identity_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=field_name):
        valid_record(**{field_name: ""})


@pytest.mark.parametrize("field_name", ["T_base", "T_prop", "T_ref"])
def test_candidate_manifest_rejects_missing_or_malformed_matrices(field_name: str) -> None:
    with pytest.raises(ValueError, match=field_name):
        valid_record(**{field_name: None})
    with pytest.raises(ValueError, match=field_name):
        valid_record(**{field_name: [[1.0, 0.0], [0.0, 1.0]]})


def test_candidate_manifest_rejects_nonfinite_or_non_se3_matrix() -> None:
    nonfinite = [row[:] for row in IDENTITY]
    nonfinite[0][3] = math.inf
    with pytest.raises(ValueError, match="non-finite"):
        valid_record(T_prop=nonfinite)

    reflected = [row[:] for row in IDENTITY]
    reflected[0][0] = -1.0
    with pytest.raises(ValueError, match="determinant"):
        valid_record(T_prop=reflected)


def test_from_candidate_row_rejects_empty_payload() -> None:
    with pytest.raises(ValueError):
        UpstreamCandidateManifestRecord.from_candidate_row(
            {},
            upstream_source="BEVCalib",
            protocol="BEVCalib-natural",
            reproduction_label="official_or_near_official_reproduction",
        )
