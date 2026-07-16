from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_restart_state_is_fail_closed_and_topic_only() -> None:
    output = ROOT / "outputs/restart_v1/opening_reset_state.json"
    subprocess.run(
        [sys.executable, "scripts/restart_v1/check_restart_state.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["ready_for_topic_selection"] is True
    assert payload["ready_for_new_experiment"] is False
    assert payload["ready_for_submission"] is False
    assert payload["active_scientific_claim"] is None
    assert all(check["passed"] for check in payload["checks"])
