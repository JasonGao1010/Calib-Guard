from __future__ import annotations

import json

from scripts import check_aaai_feature_lineage as lineage


def test_live_feature_lineage_gate_passes() -> None:
    report = lineage.evaluate()

    assert report["ready"] is True
    assert report["failures"] == []
    assert report["checks"]["coverage_category_forbidden"]["passed"] is True
    assert (
        report["checks"]["incident_label_invariance_failure_recorded"]["passed"]
        is True
    )


def test_manifest_covers_exact_legacy_44_and_clean_43() -> None:
    manifest = json.loads(lineage.MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["features"]
    names = tuple(entry["name"] for entry in entries)
    allowed = tuple(
        entry["name"] for entry in entries if entry["allowed_in_execution_model"]
    )

    assert names == lineage.LEGACY_44_FEATURES
    assert allowed == lineage.EXPECTED_CLEAN_FEATURES
    assert len(names) == len(set(names)) == 44


def test_gate_rejects_coverage_category_if_marked_allowed(tmp_path) -> None:
    manifest = json.loads(lineage.MANIFEST.read_text(encoding="utf-8"))
    coverage = next(
        entry for entry in manifest["features"] if entry["name"] == "coverage_category"
    )
    coverage["allowed_in_execution_model"] = True
    tampered = tmp_path / "feature_lineage_manifest.json"
    tampered.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report = lineage.evaluate(manifest_path=tampered)

    assert report["ready"] is False
    assert "coverage_category_forbidden" in report["failures"]
    assert "manifest_clean_execution_set" in report["failures"]
