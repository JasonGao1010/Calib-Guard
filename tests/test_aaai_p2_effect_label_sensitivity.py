from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_aaai_p2_effect_label_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("aaai_p2_effect_label_sensitivity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize(
    ("delta", "margin", "expected"),
    [
        (-0.005, 0.005, "beneficial"),
        (0.005, 0.005, "harmful"),
        (-0.004999, 0.005, "no_risk_change"),
        (0.004999, 0.005, "no_risk_change"),
        (-1e-15, 0.0, "beneficial"),
        (1e-15, 0.0, "harmful"),
        (0.0, 0.0, "no_risk_change"),
    ],
)
def test_label_from_margin(delta: float, margin: float, expected: str) -> None:
    assert MODULE.label_from_margin(delta, margin) == expected


def test_label_from_margin_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        MODULE.label_from_margin(float("nan"), 0.0)
    with pytest.raises(ValueError):
        MODULE.label_from_margin(0.0, -0.1)
