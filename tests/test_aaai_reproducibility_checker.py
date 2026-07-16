from __future__ import annotations

import hashlib
import importlib.util
import json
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


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_missing_clean_canonical_returns_false_without_crashing(tmp_path: Path) -> None:
    report = MODULE.paper_evidence_status(
        tmp_path,
        feature_lineage={"ready": True},
    )

    assert report["ready"] is False
    assert report["canonical_p3"]["ready"] is False
    assert report["p3_v2"]["ready"] is False
    assert report["figures"]["ready"] is False


def test_canonical_p3_requires_clean_schema_and_corrected_model_semantics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    write_json(
        tmp_path / "outputs/aaai_p3_observability_report.json",
        {
            "schema_version": "calibguard.aaai27.p3_scene_observability.v3",
            "ready": True,
            "smoke": False,
            "scope": {
                "scenes": 850,
                "feature_count": 43,
                "numeric_feature_count": 30,
                "categorical_feature_count": 13,
                "feature_schema_sha256": MODULE.CLEAN_P3_FEATURE_SCHEMA_SHA256,
            },
            "integrity": {
                "feature_leakage_keys": [],
                "known_label_derived_columns_excluded": ["coverage_category"],
                "linear_margin_score": "raw_decision_function",
                "mlp_internal_row_validation": False,
            },
            "provenance": {"publish_mode": "canonical_explicit"},
        },
    )
    monkeypatch.setattr(
        MODULE,
        "p3_feature_manifest_status",
        lambda _root: {"ready": True},
    )

    assert MODULE.canonical_p3_status(tmp_path)["ready"] is True

    report_path = tmp_path / "outputs/aaai_p3_observability_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["integrity"]["linear_margin_score"] = "clipped_probability"
    write_json(report_path, report)
    assert MODULE.canonical_p3_status(tmp_path)["ready"] is False


def test_contaminated_v2_reports_are_rejected(tmp_path: Path) -> None:
    write_json(
        tmp_path / "outputs/aaai_p3_label_leakage_incident.json",
        {
            "schema_version": "calibguard.aaai27.p3_label_leakage_incident.v1",
            "leakage_confirmed": True,
            "old_p3_results_valid": False,
            "repair_code_ready_for_clean_rerun": True,
            "repair_checks": {
                "coverage_category_removed_from_p3_features": True,
                "coverage_category_registered_as_forbidden": True,
                "clean_feature_schema_matches": True,
            },
        },
    )
    write_json(
        tmp_path / "outputs/aaai_p3_observability_report.json",
        {
            "schema_version": "calibguard.aaai27.p3_scene_observability.v2",
            "ready": True,
            "scope": {"feature_count": 44},
            "integrity": {"feature_leakage_keys": []},
        },
    )
    write_json(
        tmp_path / "outputs/aaai_p3_v2_stats/aaai_p3_v2_statistics_report.json",
        {
            "schema_version": "calibguard.aaai27.p3_statistics.v2",
            "ready": True,
            "provenance": {},
        },
    )

    report = MODULE.paper_evidence_status(
        tmp_path,
        feature_lineage={"ready": True},
    )

    assert report["ready"] is False
    assert report["canonical_p3"]["ready"] is False
    assert report["p3_v2"]["ready"] is False


def test_p3_v2_and_figures_must_link_to_clean_canonical_hashes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    canonical_paths = [tmp_path / raw for raw in MODULE.CANONICAL_P3_INPUTS]
    for path in canonical_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"clean:{path.name}\n", encoding="utf-8")
    input_hashes = {str(path): sha256(path) for path in canonical_paths}
    derived = outputs / "aaai_p3_v2_stats/aaai_p3_v2_clustered_metrics.csv"
    derived.parent.mkdir(parents=True)
    derived.write_text("metric,value\nauc,0.5\n", encoding="utf-8")
    write_json(
        outputs / "aaai_p3_v2_stats/aaai_p3_v2_statistics_report.json",
        {
            "schema_version": "calibguard.aaai27.p3_statistics.v3",
            "ready": True,
            "scope": {"scenes": 850},
            "provenance": {
                "feature_schema_sha256": MODULE.CLEAN_P3_FEATURE_SCHEMA_SHA256,
                "known_label_derived_columns_excluded": ["coverage_category"],
                "source_p3_schema_version": (
                    "calibguard.aaai27.p3_scene_observability.v3"
                ),
                "input_sha256": input_hashes,
                "output_sha256": {"metrics": sha256(derived)},
            },
            "outputs": {"metrics": str(derived)},
        },
    )
    p3_v2 = MODULE.p3_v2_status(tmp_path)
    assert p3_v2["ready"] is True

    figure = tmp_path / "paper/aaai2027/figures/figure.pdf"
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"%PDF-clean")
    write_json(
        tmp_path / "paper/aaai2027/figure_manifest.json",
        {
            "schema_version": "calibguard.aaai27.figures.v2",
            "inputs": {str(derived): sha256(derived)},
            "outputs": {str(figure): sha256(figure)},
        },
    )
    incident = {"ready": False}
    assert MODULE.figure_manifest_status(
        tmp_path, incident=incident, p3_v2=p3_v2
    )["ready"] is True

    stale_hash = "0" * 64
    monkeypatch.setitem(input_hashes, str(canonical_paths[0]), stale_hash)
    write_json(
        outputs / "aaai_p3_v2_stats/aaai_p3_v2_statistics_report.json",
        {
            "schema_version": "calibguard.aaai27.p3_statistics.v3",
            "ready": True,
            "scope": {"scenes": 850},
            "provenance": {
                "feature_schema_sha256": MODULE.CLEAN_P3_FEATURE_SCHEMA_SHA256,
                "known_label_derived_columns_excluded": ["coverage_category"],
                "source_p3_schema_version": (
                    "calibguard.aaai27.p3_scene_observability.v3"
                ),
                "input_sha256": input_hashes,
                "output_sha256": {"metrics": sha256(derived)},
            },
            "outputs": {"metrics": str(derived)},
        },
    )
    stale_p3_v2 = MODULE.p3_v2_status(tmp_path)
    assert stale_p3_v2["ready"] is False
    stale_figure = MODULE.figure_manifest_status(
        tmp_path,
        incident=incident,
        p3_v2=stale_p3_v2,
    )
    assert stale_figure["ready"] is False
    assert stale_figure["invalid_or_unlinked_p3_inputs"]
