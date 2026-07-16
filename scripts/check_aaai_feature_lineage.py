#!/usr/bin/env python3
"""Check the frozen AAAI-P3 feature-lineage boundary.

The default mode is read-only and prints a machine-readable report. Pass
``--output`` only when a persisted JSON audit is explicitly wanted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402
from scripts import audit_aaai_p3_scene_observability as p3  # noqa: E402
from scripts import (  # noqa: E402
    audit_stage23b_unified_prewriteback_evidence_table as stage23b,
)


MANIFEST = ROOT / "paper/aaai2027/feature_lineage_manifest.json"
INCIDENT = ROOT / "outputs/aaai_p3_label_leakage_incident.json"
EXPECTED_CLEAN_SCHEMA_SHA256 = (
    "626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034"
)
ALLOWED_CLASSIFICATIONS = {
    "direct_label_derived_audit_only",
    "label_tuned_execution_computable",
    "row_computation_label_free",
}
LABEL_TUNED_FEATURES = {
    "gate_e_pass",
    "gate_f_pass",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
}
STAGE23B_NON_MODEL_METADATA = ("rank", "scene_split")
LEGACY_44_FEATURES = (
    "source",
    "protocol",
    "native_candidate_count_for_sample",
    "pose_delta_rot_deg",
    "pose_delta_trans_m",
    "dense_token_available",
    "semantic_cache_available",
    "token_available",
    "gate_e_pass",
    "gate_f_pass",
    "coverage_category",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
    "max_nonfront_risk",
    "front_top1_risk",
    "front_top10_risk_mass",
    "front_risk_token_fraction",
    "front_risk_sweep_repeat_fraction",
    "front_free_space_crossing_tail",
    "front_boundary_damage_tail",
    "front_semantic_damage_tail",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "max_support_gain",
    "max_target_gain",
    "max_free_space_gain",
    "support_camera_count_ge_0_20",
    "primary_v6_safe_score",
    "primary_multicam_positive_v6_1",
    "primary_safe_transition_support",
    "primary_num_positive_cameras",
    "primary_front_risk_tail",
    "primary_max_camera_risk_tail",
    "primary_low_confidence_semantic_ratio",
    "primary_best_projected_points",
    "primary_target_structure_support",
    "counterpart_source_available",
    "counterpart_rank0_pose_delta_rot_deg",
    "counterpart_rank0_pose_delta_trans_m",
    "rank0_pose_delta_rot_absdiff",
    "rank0_pose_delta_trans_absdiff",
    "rank0_both_dense_token_available",
    "rank0_both_semantic_cache_available",
)
EXPECTED_CLEAN_FEATURES = tuple(
    feature for feature in LEGACY_44_FEATURES if feature != "coverage_category"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output. Without this flag the checker is read-only.",
    )
    return parser.parse_args()


def read_json(path: Path) -> tuple[dict[str, Any], str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, f"missing file: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}"
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"cannot read JSON {path}: {exc}"
    if not isinstance(payload, dict):
        return {}, f"top-level JSON value must be an object: {path}"
    return payload, None


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def evaluate(
    *,
    manifest_path: Path = MANIFEST,
    incident_path: Path = INCIDENT,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def record(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            failures.append(name)

    manifest, manifest_error = read_json(manifest_path)
    incident, incident_error = read_json(incident_path)
    raw_entries = manifest.get("features")
    entries = raw_entries if isinstance(raw_entries, list) else []
    entry_objects = [entry for entry in entries if isinstance(entry, dict)]
    names = [entry.get("name") for entry in entry_objects]
    string_names = [name for name in names if isinstance(name, str)]

    record(
        "manifest_readable",
        manifest_error is None,
        manifest_error or str(manifest_path),
    )
    record(
        "manifest_schema_version",
        manifest.get("schema_version")
        == "calibguard.aaai27.feature_lineage_manifest.v1",
        manifest.get("schema_version"),
    )
    record(
        "manifest_entries_are_objects",
        len(entries) == len(entry_objects),
        {"entries": len(entries), "objects": len(entry_objects)},
    )
    record(
        "legacy_44_complete_and_ordered",
        tuple(string_names) == LEGACY_44_FEATURES,
        {
            "observed_count": len(string_names),
            "expected_count": len(LEGACY_44_FEATURES),
            "missing": sorted(set(LEGACY_44_FEATURES) - set(string_names)),
            "unexpected": sorted(set(string_names) - set(LEGACY_44_FEATURES)),
        },
    )
    record(
        "feature_names_unique",
        len(string_names) == len(set(string_names)) == 44,
        {"names": len(string_names), "unique": len(set(string_names))},
    )

    required_keys = {
        "name",
        "data_kind",
        "classification",
        "uses_effect_label",
        "allowed_in_execution_model",
        "source",
    }
    field_contract_failures = [
        {
            "index": index,
            "missing_keys": sorted(required_keys - set(entry)),
        }
        for index, entry in enumerate(entry_objects)
        if (
            required_keys - set(entry)
            or entry.get("data_kind") not in {"numeric", "categorical"}
            or entry.get("classification") not in ALLOWED_CLASSIFICATIONS
            or not isinstance(entry.get("uses_effect_label"), bool)
            or not isinstance(entry.get("allowed_in_execution_model"), bool)
            or not isinstance(entry.get("source"), str)
            or not entry.get("source", "").strip()
        )
    ]
    record(
        "entry_contract_complete",
        not field_contract_failures,
        field_contract_failures,
    )

    by_name = {
        str(entry.get("name")): entry
        for entry in entry_objects
        if isinstance(entry.get("name"), str)
    }
    direct_label_derived = {
        name
        for name, entry in by_name.items()
        if entry.get("classification") == "direct_label_derived_audit_only"
    }
    label_tuned = {
        name
        for name, entry in by_name.items()
        if entry.get("classification") == "label_tuned_execution_computable"
    }
    row_label_free = {
        name
        for name, entry in by_name.items()
        if entry.get("classification") == "row_computation_label_free"
    }
    record(
        "classification_partition_exact",
        (
            direct_label_derived == {"coverage_category"}
            and label_tuned == LABEL_TUNED_FEATURES
            and row_label_free
            == set(LEGACY_44_FEATURES) - {"coverage_category"} - LABEL_TUNED_FEATURES
        ),
        {
            "direct_label_derived_audit_only": sorted(direct_label_derived),
            "label_tuned_execution_computable": sorted(label_tuned),
            "row_computation_label_free_count": len(row_label_free),
        },
    )

    effect_label_users = {
        name for name, entry in by_name.items() if entry.get("uses_effect_label") is True
    }
    allowed_features = tuple(
        name
        for name in string_names
        if by_name.get(name, {}).get("allowed_in_execution_model") is True
    )
    coverage = by_name.get("coverage_category", {})
    record(
        "coverage_category_forbidden",
        (
            coverage.get("classification") == "direct_label_derived_audit_only"
            and coverage.get("uses_effect_label") is True
            and coverage.get("allowed_in_execution_model") is False
            and effect_label_users == {"coverage_category"}
            and find_forbidden_prewriteback_keys({"coverage_category": ""})
            == ["coverage_category"]
        ),
        {
            "manifest_entry": coverage,
            "effect_label_users": sorted(effect_label_users),
        },
    )
    record(
        "manifest_clean_execution_set",
        allowed_features == EXPECTED_CLEAN_FEATURES,
        {
            "allowed_count": len(allowed_features),
            "expected_count": len(EXPECTED_CLEAN_FEATURES),
        },
    )

    manifest_metadata = tuple(manifest.get("stage23b_non_model_metadata") or ())
    stage23b_columns = tuple(stage23b.EXECUTION_FEATURE_COLUMNS)
    stage23b_model_features = tuple(
        feature
        for feature in stage23b_columns
        if feature not in STAGE23B_NON_MODEL_METADATA
    )
    stage23b_extra = tuple(
        feature for feature in stage23b_columns if feature not in LEGACY_44_FEATURES
    )
    record(
        "stage23b_metadata_boundary",
        (
            manifest_metadata == STAGE23B_NON_MODEL_METADATA
            and stage23b_extra == STAGE23B_NON_MODEL_METADATA
        ),
        {
            "manifest": list(manifest_metadata),
            "stage23b_non_model": list(stage23b_extra),
        },
    )
    record(
        "stage23b_execution_features_allowed",
        (
            len(stage23b_columns) == len(set(stage23b_columns))
            and stage23b_model_features == allowed_features
            and all(
                by_name.get(feature, {}).get("allowed_in_execution_model") is True
                for feature in stage23b_model_features
            )
            and tuple(stage23b.AUDIT_ONLY_LABEL_DERIVED_COLUMNS)
            == ("coverage_category",)
        ),
        {
            "model_feature_count": len(stage23b_model_features),
            "audit_only_label_derived": list(
                stage23b.AUDIT_ONLY_LABEL_DERIVED_COLUMNS
            ),
        },
    )

    p3_features = tuple(p3.FROZEN_FEATURES)
    p3_categorical = tuple(p3.FROZEN_CATEGORICAL_FEATURES)
    p3_numeric = tuple(
        feature for feature in p3_features if feature not in p3_categorical
    )
    manifest_categorical = tuple(
        feature
        for feature in allowed_features
        if by_name.get(feature, {}).get("data_kind") == "categorical"
    )
    manifest_numeric = tuple(
        feature
        for feature in allowed_features
        if by_name.get(feature, {}).get("data_kind") == "numeric"
    )
    record(
        "p3_features_match_allowed_manifest",
        (
            len(p3_features) == len(set(p3_features))
            and p3_features == allowed_features
            and p3_categorical == manifest_categorical
            and p3_numeric == manifest_numeric
        ),
        {
            "features": len(p3_features),
            "numeric": len(p3_numeric),
            "categorical": len(p3_categorical),
        },
    )
    observed_schema_hash = p3.feature_schema_sha256(
        list(p3_features),
        list(p3_numeric),
        list(p3_categorical),
    )
    clean_schema = manifest.get("clean_execution_schema") or {}
    record(
        "clean_schema_43_30_13",
        (
            len(p3_features) == 43
            and len(p3_numeric) == 30
            and len(p3_categorical) == 13
            and observed_schema_hash
            == p3.FROZEN_FEATURE_SCHEMA_SHA256
            == EXPECTED_CLEAN_SCHEMA_SHA256
            and clean_schema
            == {
                "feature_count": 43,
                "numeric_count": 30,
                "categorical_count": 13,
                "feature_schema_sha256": EXPECTED_CLEAN_SCHEMA_SHA256,
            }
        ),
        {
            "features": len(p3_features),
            "numeric": len(p3_numeric),
            "categorical": len(p3_categorical),
            "schema_sha256": observed_schema_hash,
        },
    )

    probe = incident.get("label_invariance_probe") or {}
    record(
        "incident_label_invariance_failure_recorded",
        (
            incident_error is None
            and incident.get("leakage_confirmed") is True
            and probe.get("all_non_label_inputs_held_fixed") is True
            and probe.get("invariance_passed") is False
            and probe.get("harmful_label_output")
            != probe.get("no_risk_label_output")
        ),
        incident_error or probe,
    )

    return {
        "schema_version": "calibguard.aaai27.feature_lineage_gate.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ready": not failures,
        "scope": {
            "manifest": str(manifest_path),
            "incident": str(incident_path),
            "legacy_features": len(LEGACY_44_FEATURES),
            "clean_execution_features": len(EXPECTED_CLEAN_FEATURES),
        },
        "checks": checks,
        "failures": failures,
    }


def main() -> int:
    args = parse_args()
    report = evaluate()
    if args.output is None:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        atomic_write_json(args.output, report)
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
