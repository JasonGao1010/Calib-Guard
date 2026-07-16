from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from calibguard.historical_invalidation import (
    HISTORICAL_INVALIDATED_FAMILIES,
    PRESERVED_EVIDENCE_BOUNDARIES,
    is_invalidated_artifact_reference,
    is_invalidated_obligation,
)


ROOT = Path(__file__).resolve().parents[1]


def test_controller_circularity_audit_is_dynamic_and_fail_closed() -> None:
    subprocess.run(
        [sys.executable, "scripts/audit_historical_controller_label_circularity.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(
        (
            ROOT
            / "outputs/aaai_historical_controller_label_circularity_incident.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["controller_label_circularity_confirmed"] is True
    assert payload["historical_controller_results_valid"] is False
    probe = payload["label_invariance_probe"]
    assert probe["bucket_invariance_passed"] is False
    assert probe["outputs_by_R0_label"]["beneficial"]["bucket"] == "R0_safe_accept"
    assert (
        probe["outputs_by_R0_label"]["harmful"]["bucket"]
        == "risk_conflict_defer"
    )
    assert payload["materialized_R0_safe_accept"]["label_counts"] == {
        "beneficial": 332
    }


def test_stage10_controller_family_is_historical_only() -> None:
    families = "\n".join(HISTORICAL_INVALIDATED_FAMILIES)
    assert "Stage10.6--10.19" in families
    assert "332-row" in families
    assert is_invalidated_artifact_reference(
        "outputs/stage10_19_final_locked_full_audit_report.json"
    )
    assert is_invalidated_obligation("Stage10.9 R0 safe accept is clean")
    boundaries = "\n".join(PRESERVED_EVIDENCE_BOUNDARIES)
    assert "outcome-selected historical artifact" in boundaries
