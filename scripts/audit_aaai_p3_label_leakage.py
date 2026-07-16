#!/usr/bin/env python3
"""Audit and freeze the AAAI-P3 coverage-category label-leakage incident."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402
from scripts import audit_aaai_p3_scene_observability as p3  # noqa: E402
from scripts import audit_stage10_1_ordinary_1950_multicam_expansion as stage10_1  # noqa: E402
from scripts import audit_stage23b_unified_prewriteback_evidence_table as stage23b  # noqa: E402


INPUT = ROOT / "outputs/stage23b_prewriteback_evidence_table.csv"
SOURCE = ROOT / "scripts/audit_stage10_1_ordinary_1950_multicam_expansion.py"
EXPECTED_INPUT_SHA256 = (
    "1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c"
)
EXPECTED_CROSSTAB = {
    "positive_but_R0_no_risk": {
        "beneficial": 0,
        "harmful": 0,
        "no_risk_change": 5922,
    },
    "risk_conflict": {
        "beneficial": 1634,
        "harmful": 0,
        "no_risk_change": 13349,
    },
    "semantic_unavailable_or_weak": {
        "beneficial": 304,
        "harmful": 367,
        "no_risk_change": 5678,
    },
    "true_harmful_like": {
        "beneficial": 0,
        "harmful": 5043,
        "no_risk_change": 0,
    },
    "v6_like_covered": {
        "beneficial": 3192,
        "harmful": 605,
        "no_risk_change": 32204,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output. Without this flag the audit is read-only.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def evaluate() -> dict[str, Any]:
    if not INPUT.is_file() or sha256_file(INPUT) != EXPECTED_INPUT_SHA256:
        raise RuntimeError("frozen Stage23-B evidence table is missing or changed")
    source_text = SOURCE.read_text(encoding="utf-8")
    direct_source_evidence = all(
        token in source_text
        for token in (
            "def coverage_category",
            "def is_true_harmful_like",
            'row.get("R0_label_for_audit") == "harmful"',
            "def is_positive_r0_no_risk",
            'row.get("R0_label_for_audit") == "no_risk_change"',
            'labels.get("R1") == "beneficial"',
            'labels.get("R5") == "beneficial"',
        )
    )

    frame = pd.read_csv(
        INPUT,
        usecols=["rank", "coverage_category", "audit_label_for_training_only"],
        low_memory=False,
    )
    frame = frame.loc[frame["rank"].astype(str).eq("0")].copy()
    table = pd.crosstab(
        frame["coverage_category"],
        frame["audit_label_for_training_only"],
    ).reindex(
        index=list(EXPECTED_CROSSTAB),
        columns=["beneficial", "harmful", "no_risk_change"],
        fill_value=0,
    )
    observed_crosstab = {
        category: {
            label: int(table.loc[category, label])
            for label in ("beneficial", "harmful", "no_risk_change")
        }
        for category in table.index
    }
    harmful = frame["audit_label_for_training_only"].eq("harmful").astype(int)
    true_harmful_like = frame["coverage_category"].eq("true_harmful_like").astype(int)
    target_rates = frame.assign(_harmful=harmful).groupby("coverage_category")[
        "_harmful"
    ].mean()
    target_ordered = frame["coverage_category"].map(target_rates)
    invariant_probe = {
        "camera_count": 5,
        "best_projected_points": 1000.0,
        "low_confidence_semantic_ratio": 0.0,
        "support_camera_count_ge_0_10": 2,
        "v6_fixed_gate_pass": False,
        "multicam_positive_v6_1": 0.0,
        "num_positive_cameras": 0,
        "front_gate_risk": 0.1,
        "max_gate_risk": 0.1,
        "max_nonfront_risk": 0.4,
        "front_free_space_crossing_tail": 0.0,
        "front_boundary_damage_tail": 0.0,
        "R1_R5_labels_for_audit": {},
    }
    harmful_category = stage10_1.coverage_category(
        {**invariant_probe, "R0_label_for_audit": "harmful"}
    )
    safe_category = stage10_1.coverage_category(
        {**invariant_probe, "R0_label_for_audit": "no_risk_change"}
    )

    current_feature_schema = p3.feature_schema_sha256(
        list(p3.FROZEN_FEATURES),
        [
            feature
            for feature in p3.FROZEN_FEATURES
            if feature not in p3.FROZEN_CATEGORICAL_FEATURES
        ],
        list(p3.FROZEN_CATEGORICAL_FEATURES),
    )
    repair_checks = {
        "source_definition_directly_reads_offline_labels": direct_source_evidence,
        "label_permutation_changes_coverage_category": (
            harmful_category == "true_harmful_like"
            and safe_category == "v6_like_covered"
        ),
        "crosstab_matches_frozen_incident": observed_crosstab == EXPECTED_CROSSTAB,
        "coverage_category_removed_from_p3_features": (
            "coverage_category" not in p3.FROZEN_FEATURES
        ),
        "coverage_category_removed_from_stage23b_execution_features": (
            "coverage_category" not in stage23b.EXECUTION_FEATURE_COLUMNS
        ),
        "coverage_category_registered_as_forbidden": (
            find_forbidden_prewriteback_keys({"coverage_category": ""})
            == ["coverage_category"]
        ),
        "clean_feature_schema_matches": (
            current_feature_schema == p3.FROZEN_FEATURE_SCHEMA_SHA256
            == "626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034"
        ),
    }
    return {
        "schema_version": "calibguard.aaai27.p3_label_leakage_incident.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "leakage_confirmed": True,
        "old_p3_results_valid": False,
        "repair_code_ready_for_clean_rerun": all(repair_checks.values()),
        "root_cause": (
            "coverage_category was presented as legal pre-writeback evidence "
            "although its historical definition reads R0 and R1/R5 audit labels"
        ),
        "scope": {
            "rank0_rows": len(frame),
            "input": str(INPUT.relative_to(ROOT)),
            "input_sha256": sha256_file(INPUT),
        },
        "crosstab_beneficial_harmful_no_risk": observed_crosstab,
        "diagnostic_strength": {
            "true_harmful_like_binary_roc_auc": float(
                roc_auc_score(harmful, true_harmful_like)
            ),
            "true_harmful_like_binary_average_precision": float(
                average_precision_score(harmful, true_harmful_like)
            ),
            "target_ordered_category_roc_auc": float(
                roc_auc_score(harmful, target_ordered)
            ),
            "note": "These values diagnose leakage and are not model results.",
        },
        "label_invariance_probe": {
            "all_non_label_inputs_held_fixed": True,
            "harmful_label_output": harmful_category,
            "no_risk_label_output": safe_category,
            "invariance_passed": harmful_category == safe_category,
        },
        "repair_checks": repair_checks,
        "invalidated_families": [
            "outputs/aaai_p3_* generated with the 44-feature schema",
            "outputs/aaai_p3_v2_stats/* derived from contaminated OOF scores",
            "outputs/aaai_p3_v2_retraining/* using the contaminated schema",
            "paper/aaai2027 main statistics and result figures based on those outputs",
        ],
        "required_next_step": (
            "complete a 43-feature full scene-grouped rerun before any "
            "observability claim is restored"
        ),
    }


def main() -> int:
    args = parse_args()
    report = evaluate()
    text = json.dumps(json_safe(report), ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0 if report["repair_code_ready_for_clean_rerun"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
