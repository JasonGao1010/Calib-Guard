from __future__ import annotations

from scripts import audit_aaai_p3_label_leakage as audit


def test_leakage_incident_is_reproduced_and_repair_schema_is_clean() -> None:
    report = audit.evaluate()

    assert report["leakage_confirmed"] is True
    assert report["old_p3_results_valid"] is False
    assert report["repair_code_ready_for_clean_rerun"] is True
    assert (
        report["crosstab_beneficial_harmful_no_risk"]["true_harmful_like"]
        == {"beneficial": 0, "harmful": 5043, "no_risk_change": 0}
    )
    assert (
        report["diagnostic_strength"]["true_harmful_like_binary_roc_auc"]
        > 0.91
    )
    assert report["repair_checks"]["label_permutation_changes_coverage_category"]
    assert report["label_invariance_probe"] == {
        "all_non_label_inputs_held_fixed": True,
        "harmful_label_output": "true_harmful_like",
        "no_risk_label_output": "v6_like_covered",
        "invariance_passed": False,
    }
