from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_aaai_reproducibility.py"
SPEC = importlib.util.spec_from_file_location("check_aaai_reproducibility", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_candidate_status_requires_all_primary_files(tmp_path: Path) -> None:
    first = tmp_path / MODULE.PRIMARY_CANDIDATE_FILES[0]
    first.write_text("{}\n", encoding="utf-8")

    report = MODULE.candidate_status(tmp_path)

    assert report["ready"] is False
    assert sum(item["exists"] for item in report["files"]) == 1


def test_nuscenes_status_checks_required_layout(tmp_path: Path) -> None:
    for name in ("v1.0-trainval", "samples", "sweeps", "maps"):
        (tmp_path / name).mkdir()

    assert MODULE.nuscenes_status(tmp_path)["ready"] is True


def test_checkpoint_status_hashes_existing_file(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")

    report = MODULE.checkpoint_status(checkpoint)

    assert report["ready"] is True
    assert len(report["sha256"]) == 64
