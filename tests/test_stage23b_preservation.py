from pathlib import Path

import pytest

from scripts import audit_stage23b_unified_prewriteback_evidence_table as stage23b


def test_missing_inputs_do_not_clobber_existing_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    required_names = (
        "STAGE22A_REPORT",
        "STAGE22A_CANDIDATES",
        "STAGE10_POLICY_TABLE",
        "STAGE18I_POLICY_TABLE",
        "STAGE21B_TOKEN_MANIFEST",
        "STAGE23A_REPORT",
        "STAGE23A_SOURCE_DISAGREEMENT",
    )
    for name in required_names:
        monkeypatch.setattr(stage23b, name, tmp_path / f"missing_{name.lower()}")

    sentinel_paths = {}
    for name in ("EVIDENCE_TABLE", "RELATION_TABLE", "FEATURE_AVAILABILITY", "REPORT", "AUDIT_MD"):
        path = tmp_path / name.lower()
        path.write_text(f"sentinel:{name}\n", encoding="utf-8")
        monkeypatch.setattr(stage23b, name, path)
        sentinel_paths[name] = path

    with pytest.raises(RuntimeError, match="preflight failed before any canonical output was opened"):
        stage23b.materialize()

    for name, path in sentinel_paths.items():
        assert path.read_text(encoding="utf-8") == f"sentinel:{name}\n"


def test_atomic_text_write_replaces_complete_file(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    target.write_text("old\n", encoding="utf-8")
    stage23b.atomic_write_text(target, "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert not list(tmp_path.glob(".report.json.*.tmp"))
