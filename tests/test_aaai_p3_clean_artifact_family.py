from __future__ import annotations

import hashlib
from pathlib import Path

from scripts import audit_aaai_p3_clean_artifact_family as audit


def test_scientific_gate_failure_does_not_fail_artifact_integrity(
    tmp_path: Path,
) -> None:
    report = audit.finalize_report(
        artifact_dir=tmp_path,
        checks={"integrity": {"passed": True, "detail": {}}},
        failures=[],
        scientific_result={"observability_gap_pass": False},
    )

    assert report["ready"] is True
    assert report["scientific_result"]["observability_gap_pass"] is False


def test_sha256_file_matches_known_digest(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.csv"
    artifact.write_bytes(b"clean-p3\n")

    assert audit.sha256_file(artifact) == hashlib.sha256(b"clean-p3\n").hexdigest()


def test_exact_group_keys_rejects_missing_combination() -> None:
    frame = audit.pd.DataFrame(
        [
            {"task": "harmful_vs_safe", "model": "logistic"},
            {"task": "beneficial_vs_no_risk", "model": "logistic"},
        ]
    )

    passed, detail = audit.exact_group_keys(
        frame,
        ["task", "model"],
        {
            ("harmful_vs_safe", "logistic"),
            ("beneficial_vs_no_risk", "logistic"),
            ("harmful_vs_safe", "small_mlp"),
        },
    )

    assert passed is False
    assert detail["missing_groups"] == [["harmful_vs_safe", "small_mlp"]]
