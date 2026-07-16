from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_source_context_audit_records_shortcut_and_direction_reversal() -> None:
    subprocess.run(
        [sys.executable, "scripts/audit_aaai_p3_source_and_context_confounding.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(
        (
            ROOT / "outputs/aaai_p3_source_and_context_confounding_audit.json"
        ).read_text(encoding="utf-8")
    )
    shortcut = payload["direct_source_shortcut"]
    assert shortcut["source_equals_protocol_rows"] == 68_298
    assert shortcut["harmful_vs_safe_source_only_auc_i2pnet_high"] > 0.57
    assert payload["paired_candidate_context"]["feature_count"] == 7
    direction = payload["within_source_direction"]
    assert direction["bevcalib_all_four_risk_minus_utility_negative"] is True
    assert direction["i2pnet_all_four_risk_minus_utility_positive"] is True
    assert direction["direction_source_invariant"] is False
    assert (
        payload["decision"]["pooled_gap_has_unresolved_source_mixture_confounding"]
        is True
    )
