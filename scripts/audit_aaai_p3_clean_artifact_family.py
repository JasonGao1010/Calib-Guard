#!/usr/bin/env python3
"""Audit the complete leakage-repaired AAAI-P3 artifact family.

The default mode is read-only and prints a machine-readable JSON report.
Passing ``--output`` atomically persists that report. ``ready`` describes
artifact integrity only; the scientific observability decision is reported
separately and is never promoted into an integrity requirement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = ROOT / "outputs/aaai_p3_clean_staging"
INCIDENT = ROOT / "outputs/aaai_p3_label_leakage_incident.json"
LINEAGE_CHECKER = ROOT / "scripts/check_aaai_feature_lineage.py"

P3_SCHEMA_VERSION = "calibguard.aaai27.p3_scene_observability.v3"
CLEAN_FEATURE_SCHEMA_SHA256 = (
    "626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034"
)
EXPECTED_ROWS = 68_298
EXPECTED_SAMPLES = 34_149
EXPECTED_SCENES = 850
EXPECTED_FEATURES = 43
EXPECTED_NUMERIC = 30
EXPECTED_CATEGORICAL = 13
EXPECTED_FOLDS = tuple(range(5))
EXPECTED_SEEDS = (20260716, 20260717, 20260718, 20260719, 20260720)
BOOTSTRAP_REPLICATES = 10_000

TASKS = ("harmful_vs_safe", "beneficial_vs_no_risk")
LEARNED_MODELS = (
    "logistic",
    "linear_margin",
    "gradient_boosted",
    "small_mlp",
)
FIXED_MODELS = ("rule_projection_fixed", "geometry_fixed")
ALL_MODELS = LEARNED_MODELS + FIXED_MODELS
EXPECTED_SOURCES = frozenset(("BEVCalib-natural", "I2PNet-natural"))
TOP_K_VALUES = frozenset((50, 100, 200, 500))

REQUIRED_OUTPUTS = {
    "report": "aaai_p3_observability_report.json",
    "features": "aaai_p3_feature_manifest.csv",
    "folds": "aaai_p3_fold_manifest.csv",
    "hyper": "aaai_p3_hyperparameter_selection.csv",
    "fold_metrics": "aaai_p3_fold_metrics.csv",
    "model_metrics": "aaai_p3_model_metrics.csv",
    "scene_metrics": "aaai_p3_scene_metrics.csv",
    "bootstrap_raw": "aaai_p3_scene_bootstrap.csv",
    "bootstrap_summary": "aaai_p3_bootstrap_summary.csv",
    "loso": "aaai_p3_loso_influence.csv",
    "topk": "aaai_p3_topk_composition.csv",
    "coverage": "aaai_p3_coverage_curve.csv",
    "strata": "aaai_p3_stratified_metrics.csv",
    "oof": "aaai_p3_oof_scores.csv",
    "markdown": "aaai_p3_observability_report.md",
}
ALLOWED_OUTPUT_BASENAMES = {
    name: {filename}
    for name, filename in REQUIRED_OUTPUTS.items()
}
ALLOWED_OUTPUT_BASENAMES["markdown"].add("p3_observability_report.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="P3 artifact-family directory (default: clean staging directory).",
    )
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


def read_json_object(path: Path) -> tuple[dict[str, Any], str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, f"missing file: {path}"
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"cannot read JSON {path}: {exc}"
    if not isinstance(value, dict):
        return {}, f"top-level JSON value must be an object: {path}"
    return value, None


def read_csv(path: Path) -> tuple[pd.DataFrame, str | None]:
    try:
        return pd.read_csv(path, low_memory=False), None
    except (FileNotFoundError, OSError, pd.errors.ParserError) as exc:
        return pd.DataFrame(), f"cannot read CSV {path}: {exc}"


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
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
        .astype(bool)
    )


def exact_group_keys(
    frame: pd.DataFrame,
    columns: list[str],
    expected: set[tuple[Any, ...]],
) -> tuple[bool, dict[str, Any]]:
    if any(column not in frame.columns for column in columns):
        missing = [column for column in columns if column not in frame.columns]
        return False, {"missing_columns": missing}
    observed = {
        tuple(row)
        for row in frame.loc[:, columns].drop_duplicates().itertuples(
            index=False, name=None
        )
    }
    return observed == expected, {
        "observed_groups": len(observed),
        "expected_groups": len(expected),
        "missing_groups": [list(row) for row in sorted(expected - observed)],
        "unexpected_groups": [list(row) for row in sorted(observed - expected)],
    }


def run_lineage_checker() -> dict[str, Any]:
    if not LINEAGE_CHECKER.is_file():
        return {
            "ready": False,
            "error": f"missing checker: {LINEAGE_CHECKER}",
        }
    try:
        result = subprocess.run(
            [sys.executable, str(LINEAGE_CHECKER)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ready": False, "error": str(exc)}
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return {
            "ready": False,
            "returncode": result.returncode,
            "error": f"lineage checker did not emit JSON: {exc}",
            "stderr": result.stderr.strip(),
        }
    if not isinstance(payload, dict):
        return {
            "ready": False,
            "returncode": result.returncode,
            "error": "lineage checker JSON is not an object",
        }
    return {
        "ready": (
            result.returncode == 0
            and payload.get("schema_version")
            == "calibguard.aaai27.feature_lineage_gate.v1"
            and payload.get("ready") is True
            and payload.get("failures") == []
        ),
        "returncode": result.returncode,
        "schema_version": payload.get("schema_version"),
        "failures": payload.get("failures"),
        "checks": payload.get("checks"),
        "stderr": result.stderr.strip(),
    }


def finalize_report(
    *,
    artifact_dir: Path,
    checks: dict[str, dict[str, Any]],
    failures: list[str],
    scientific_result: dict[str, Any],
) -> dict[str, Any]:
    """Build the final report without treating scientific failure as corruption."""
    return {
        "schema_version": "calibguard.aaai27.p3_clean_artifact_family.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ready": not failures,
        "ready_semantics": (
            "complete and internally consistent leakage-repaired P3 artifact family; "
            "does not mean the scientific observability claim passed"
        ),
        "artifact_dir": str(artifact_dir),
        "scientific_result": scientific_result,
        "checks": checks,
        "failures": failures,
    }


def evaluate(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> dict[str, Any]:
    artifact_dir = artifact_dir.expanduser().resolve()
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def record(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            failures.append(name)

    paths = {
        name: artifact_dir / filename for name, filename in REQUIRED_OUTPUTS.items()
    }
    report, report_error = read_json_object(paths["report"])
    scope = report.get("scope") if isinstance(report.get("scope"), dict) else {}
    integrity = (
        report.get("integrity") if isinstance(report.get("integrity"), dict) else {}
    )
    provenance = (
        report.get("provenance")
        if isinstance(report.get("provenance"), dict)
        else {}
    )
    record("report_readable", report_error is None, report_error or str(paths["report"]))
    record(
        "report_is_full_clean_p3_v3",
        (
            report_error is None
            and report.get("schema_version") == P3_SCHEMA_VERSION
            and report.get("ready") is True
            and report.get("smoke") is False
            and scope.get("rows") == EXPECTED_ROWS
            and scope.get("samples") == EXPECTED_SAMPLES
            and scope.get("scenes") == EXPECTED_SCENES
            and scope.get("feature_count") == EXPECTED_FEATURES
            and scope.get("numeric_feature_count") == EXPECTED_NUMERIC
            and scope.get("categorical_feature_count") == EXPECTED_CATEGORICAL
            and scope.get("feature_schema_sha256")
            == CLEAN_FEATURE_SCHEMA_SHA256
            and scope.get("outer_folds") == len(EXPECTED_FOLDS)
            and tuple(scope.get("seeds", ())) == EXPECTED_SEEDS
            and scope.get("bootstrap_replicates") == BOOTSTRAP_REPLICATES
            and integrity.get("feature_leakage_keys") == []
            and integrity.get("known_label_derived_columns_excluded")
            == ["coverage_category"]
        ),
        {
            "schema_version": report.get("schema_version"),
            "ready": report.get("ready"),
            "smoke": report.get("smoke"),
            "scope": scope,
            "integrity": integrity,
        },
    )

    output_paths = report.get("outputs")
    output_hashes = provenance.get("output_sha256")
    output_paths = output_paths if isinstance(output_paths, dict) else {}
    output_hashes = output_hashes if isinstance(output_hashes, dict) else {}
    for name, raw_path in output_paths.items():
        if name == "report" or name not in paths or not isinstance(raw_path, str):
            continue
        reported = Path(raw_path)
        paths[name] = reported if reported.is_absolute() else ROOT / reported

    file_rows = []
    for name, path in paths.items():
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        file_rows.append(
            {
                "name": name,
                "path": str(path),
                "exists": exists,
                "bytes": size,
            }
        )
    record(
        "required_artifacts_present_and_nonempty",
        all(row["exists"] and row["bytes"] > 0 for row in file_rows),
        file_rows,
    )

    expected_hash_keys = set(REQUIRED_OUTPUTS) - {"report"}
    hash_rows = []
    for name in sorted(expected_hash_keys | set(output_hashes)):
        actual_path = paths.get(name)
        raw_report_path = output_paths.get(name)
        expected_hash = output_hashes.get(name)
        observed_hash = (
            sha256_file(actual_path)
            if actual_path is not None and actual_path.is_file()
            else None
        )
        expected_basename = REQUIRED_OUTPUTS.get(name)
        reported_basename = (
            Path(raw_report_path).name if isinstance(raw_report_path, str) else None
        )
        hash_rows.append(
            {
                "name": name,
                "expected_basename": expected_basename,
                "reported_basename": reported_basename,
                "expected_sha256": expected_hash,
                "observed_sha256": observed_hash,
                "match": (
                    isinstance(expected_hash, str)
                    and len(expected_hash) == 64
                    and observed_hash == expected_hash
                    and reported_basename
                    in ALLOWED_OUTPUT_BASENAMES.get(name, {expected_basename})
                ),
            }
        )
    record(
        "recorded_output_sha256_match_actual_family",
        (
            set(output_paths) == set(REQUIRED_OUTPUTS)
            and set(output_hashes) == expected_hash_keys
            and all(row["match"] for row in hash_rows)
        ),
        {
            "output_keys": sorted(output_paths),
            "hash_keys": sorted(output_hashes),
            "artifacts": hash_rows,
        },
    )

    features, features_error = read_csv(paths["features"])
    required_feature_columns = {
        "feature_index",
        "feature",
        "feature_type",
        "feature_schema_sha256",
        "legal_prewriteback",
        "used_by_all_learned_models",
    }
    feature_columns_ready = required_feature_columns.issubset(features.columns)
    feature_names = (
        features["feature"].astype(str).tolist()
        if feature_columns_ready
        else []
    )
    feature_types = (
        features["feature_type"].astype(str).tolist()
        if feature_columns_ready
        else []
    )
    schema_payload = [
        {"feature": feature, "feature_type": feature_type}
        for feature, feature_type in zip(feature_names, feature_types, strict=True)
    ]
    observed_schema_hash = hashlib.sha256(
        json.dumps(
            schema_payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    feature_indices = (
        pd.to_numeric(features["feature_index"], errors="coerce").tolist()
        if feature_columns_ready
        else []
    )
    record(
        "feature_manifest_is_clean_43_30_13",
        (
            features_error is None
            and feature_columns_ready
            and len(features) == EXPECTED_FEATURES
            and feature_indices == list(range(EXPECTED_FEATURES))
            and len(set(feature_names)) == EXPECTED_FEATURES
            and "coverage_category" not in feature_names
            and feature_types.count("numeric") == EXPECTED_NUMERIC
            and feature_types.count("categorical") == EXPECTED_CATEGORICAL
            and observed_schema_hash == CLEAN_FEATURE_SCHEMA_SHA256
            and set(features["feature_schema_sha256"].astype(str))
            == {CLEAN_FEATURE_SCHEMA_SHA256}
            and bool_series(features["legal_prewriteback"]).all()
            and bool_series(features["used_by_all_learned_models"]).all()
        ),
        {
            "error": features_error,
            "rows": len(features),
            "numeric": feature_types.count("numeric"),
            "categorical": feature_types.count("categorical"),
            "coverage_category_present": "coverage_category" in feature_names,
            "observed_schema_sha256": observed_schema_hash,
        },
    )

    oof, oof_error = read_csv(paths["oof"])
    learned_score_columns = [
        f"{task}__{model}__{suffix}"
        for task in TASKS
        for model in LEARNED_MODELS
        for suffix in ("mean", "std")
    ]
    fixed_score_columns = [
        f"{task}__{model}" for task in TASKS for model in FIXED_MODELS
    ]
    score_columns = learned_score_columns + fixed_score_columns
    required_oof_columns = {
        "candidate_id",
        "sample_token",
        "scene_name",
        "outer_fold",
        "source",
        "final_label",
        *score_columns,
    }
    oof_columns_ready = required_oof_columns.issubset(oof.columns)
    if oof_columns_ready:
        sample_groups = oof.groupby("sample_token", dropna=False).agg(
            rows=("candidate_id", "size"),
            sources=("source", lambda values: frozenset(values.astype(str))),
            folds=("outer_fold", "nunique"),
            scenes=("scene_name", "nunique"),
        )
        numeric_scores = oof.loc[:, score_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        scores_complete = bool(
            numeric_scores.notna().all().all()
            and np.isfinite(numeric_scores.to_numpy(dtype=float)).all()
        )
        oof_fold_values = set(
            pd.to_numeric(oof["outer_fold"], errors="coerce").dropna().astype(int)
        )
    else:
        sample_groups = pd.DataFrame()
        scores_complete = False
        oof_fold_values = set()
    record(
        "oof_scope_pairing_and_scores_complete",
        (
            oof_error is None
            and oof_columns_ready
            and len(oof) == EXPECTED_ROWS
            and oof[
                [
                    "candidate_id",
                    "sample_token",
                    "scene_name",
                    "outer_fold",
                    "source",
                    "final_label",
                ]
            ]
            .notna()
            .all()
            .all()
            and oof["candidate_id"].nunique(dropna=False) == EXPECTED_ROWS
            and oof["sample_token"].nunique(dropna=False) == EXPECTED_SAMPLES
            and oof["scene_name"].nunique(dropna=False) == EXPECTED_SCENES
            and oof_fold_values == set(EXPECTED_FOLDS)
            and len(sample_groups) == EXPECTED_SAMPLES
            and sample_groups["rows"].eq(2).all()
            and sample_groups["sources"].eq(EXPECTED_SOURCES).all()
            and sample_groups["folds"].eq(1).all()
            and sample_groups["scenes"].eq(1).all()
            and scores_complete
        ),
        {
            "error": oof_error,
            "rows": len(oof),
            "candidates": (
                int(oof["candidate_id"].nunique(dropna=False))
                if "candidate_id" in oof
                else 0
            ),
            "samples": (
                int(oof["sample_token"].nunique(dropna=False))
                if "sample_token" in oof
                else 0
            ),
            "scenes": (
                int(oof["scene_name"].nunique(dropna=False))
                if "scene_name" in oof
                else 0
            ),
            "paired_samples": (
                int(
                    (
                        sample_groups["rows"].eq(2)
                        & sample_groups["sources"].eq(EXPECTED_SOURCES)
                        & sample_groups["folds"].eq(1)
                        & sample_groups["scenes"].eq(1)
                    ).sum()
                )
                if not sample_groups.empty
                else 0
            ),
            "score_columns": len(score_columns),
            "scores_complete_and_finite": scores_complete,
        },
    )

    folds, folds_error = read_csv(paths["folds"])
    required_fold_columns = {"scene_name", "outer_fold", "rows", "samples"}
    folds_ready = required_fold_columns.issubset(folds.columns)
    scene_fold_consistent = False
    if folds_ready and oof_columns_ready:
        expected_scene_fold = folds.set_index("scene_name")["outer_fold"]
        observed_scene_fold = oof.groupby("scene_name")["outer_fold"].first()
        scene_fold_consistent = (
            expected_scene_fold.sort_index().astype(int).equals(
                observed_scene_fold.sort_index().astype(int)
            )
        )
    record(
        "fold_manifest_matches_oof",
        (
            folds_error is None
            and folds_ready
            and len(folds) == EXPECTED_SCENES
            and folds["scene_name"].nunique(dropna=False) == EXPECTED_SCENES
            and set(
                pd.to_numeric(folds["outer_fold"], errors="coerce")
                .dropna()
                .astype(int)
            )
            == set(EXPECTED_FOLDS)
            and int(pd.to_numeric(folds["rows"], errors="coerce").sum())
            == EXPECTED_ROWS
            and int(pd.to_numeric(folds["samples"], errors="coerce").sum())
            == EXPECTED_SAMPLES
            and scene_fold_consistent
        ),
        {
            "error": folds_error,
            "rows": len(folds),
            "scene_fold_consistent": scene_fold_consistent,
        },
    )

    model_metrics, model_error = read_csv(paths["model_metrics"])
    expected_learned_groups = {
        (task, model) for task in TASKS for model in LEARNED_MODELS
    }
    primary = (
        model_metrics.loc[model_metrics["level"].eq("primary_seed_mean_oof")]
        if "level" in model_metrics
        else pd.DataFrame()
    )
    seeded = (
        model_metrics.loc[model_metrics["level"].eq("seed_pooled_oof")]
        if "level" in model_metrics
        else pd.DataFrame()
    )
    primary_keys_ok, primary_detail = exact_group_keys(
        primary, ["task", "model"], expected_learned_groups
    )
    seeded_keys_ok, seeded_detail = exact_group_keys(
        seeded, ["task", "model"], expected_learned_groups
    )
    seed_group_ok = False
    if {"task", "model", "seed"}.issubset(seeded.columns):
        seeded_numeric = seeded.assign(
            _seed=pd.to_numeric(seeded["seed"], errors="coerce")
        )
        seed_group_ok = all(
            len(group) == len(EXPECTED_SEEDS)
            and set(group["_seed"].dropna().astype(int)) == set(EXPECTED_SEEDS)
            for _, group in seeded_numeric.groupby(["task", "model"])
        )
    record(
        "learned_primary_and_five_seed_metrics_complete",
        (
            model_error is None
            and len(primary) == len(expected_learned_groups)
            and primary_keys_ok
            and "seed" in primary
            and primary["seed"].astype(str).eq("mean_of_5").all()
            and len(seeded) == len(expected_learned_groups) * len(EXPECTED_SEEDS)
            and seeded_keys_ok
            and seed_group_ok
        ),
        {
            "error": model_error,
            "primary_rows": len(primary),
            "seed_rows": len(seeded),
            "primary_groups": primary_detail,
            "seed_groups": seeded_detail,
            "five_seed_sets_complete": seed_group_ok,
        },
    )

    fold_metrics, fold_metrics_error = read_csv(paths["fold_metrics"])
    expected_fold_metric_keys = {
        (task, model, fold, seed)
        for task in TASKS
        for model in LEARNED_MODELS
        for fold in EXPECTED_FOLDS
        for seed in EXPECTED_SEEDS
    }
    fold_keys_ok, fold_keys_detail = exact_group_keys(
        fold_metrics,
        ["task", "model", "outer_fold", "seed"],
        expected_fold_metric_keys,
    )
    record(
        "learned_five_fold_five_seed_metrics_complete",
        (
            fold_metrics_error is None
            and len(fold_metrics) == 200
            and fold_keys_ok
        ),
        {
            "error": fold_metrics_error,
            "rows": len(fold_metrics),
            "groups": fold_keys_detail,
        },
    )

    hyper, hyper_error = read_csv(paths["hyper"])
    expected_hyper_groups = {
        (task, model, fold)
        for task in TASKS
        for model in LEARNED_MODELS
        for fold in EXPECTED_FOLDS
    }
    hyper_keys_ok, hyper_keys_detail = exact_group_keys(
        hyper, ["task", "model", "outer_fold"], expected_hyper_groups
    )
    selected_counts: pd.Series = pd.Series(dtype=int)
    if {
        "task",
        "model",
        "outer_fold",
        "selected",
    }.issubset(hyper.columns):
        selected_counts = (
            hyper.assign(_selected=bool_series(hyper["selected"]))
            .groupby(["task", "model", "outer_fold"])["_selected"]
            .sum()
        )
    record(
        "hyperparameter_selection_exactly_one_per_task_model_fold",
        (
            hyper_error is None
            and hyper_keys_ok
            and len(selected_counts) == len(expected_hyper_groups)
            and selected_counts.eq(1).all()
        ),
        {
            "error": hyper_error,
            "rows": len(hyper),
            "groups": hyper_keys_detail,
            "selected_count_distribution": {
                str(key): int(value)
                for key, value in selected_counts.value_counts().to_dict().items()
            },
        },
    )

    bootstrap, bootstrap_error = read_csv(paths["bootstrap_raw"])
    expected_bootstrap_groups = (
        {
            ("scene_macro_auc", task, model)
            for task in TASKS
            for model in ALL_MODELS
        }
        | {
            ("familywise_max_scene_macro_auc", task, "learned_family_max")
            for task in TASKS
        }
        | {
            ("paired_scene_macro_auc_gap", "harmful_minus_utility", model)
            for model in ALL_MODELS
        }
    )
    bootstrap_keys_ok, bootstrap_keys_detail = exact_group_keys(
        bootstrap, ["statistic", "task", "model"], expected_bootstrap_groups
    )
    bootstrap_group_ok = False
    if {
        "statistic",
        "task",
        "model",
        "replicate",
        "value",
    }.issubset(bootstrap.columns):
        bootstrap_group_ok = all(
            len(group) == BOOTSTRAP_REPLICATES
            and group["replicate"].nunique(dropna=False) == BOOTSTRAP_REPLICATES
            and set(
                pd.to_numeric(group["replicate"], errors="coerce")
                .dropna()
                .astype(int)
            )
            == set(range(BOOTSTRAP_REPLICATES))
            and np.isfinite(
                pd.to_numeric(group["value"], errors="coerce").to_numpy(dtype=float)
            ).all()
            for _, group in bootstrap.groupby(["statistic", "task", "model"])
        )
    record(
        "bootstrap_has_10000_replicates_per_required_statistic",
        (
            bootstrap_error is None
            and len(bootstrap)
            == len(expected_bootstrap_groups) * BOOTSTRAP_REPLICATES
            and bootstrap_keys_ok
            and bootstrap_group_ok
        ),
        {
            "error": bootstrap_error,
            "rows": len(bootstrap),
            "groups": bootstrap_keys_detail,
            "replicates_per_group_complete": bootstrap_group_ok,
        },
    )

    bootstrap_summary, bootstrap_summary_error = read_csv(
        paths["bootstrap_summary"]
    )
    summary_keys_ok, summary_keys_detail = exact_group_keys(
        bootstrap_summary,
        ["statistic", "task", "model"],
        expected_bootstrap_groups,
    )
    summary_replicates = (
        pd.to_numeric(bootstrap_summary["replicates"], errors="coerce")
        if "replicates" in bootstrap_summary
        else pd.Series(dtype=float)
    )
    record(
        "bootstrap_summary_matches_raw_groups",
        (
            bootstrap_summary_error is None
            and len(bootstrap_summary) == len(expected_bootstrap_groups)
            and summary_keys_ok
            and len(summary_replicates) == len(expected_bootstrap_groups)
            and summary_replicates.eq(BOOTSTRAP_REPLICATES).all()
        ),
        {
            "error": bootstrap_summary_error,
            "rows": len(bootstrap_summary),
            "groups": summary_keys_detail,
        },
    )

    topk, topk_error = read_csv(paths["topk"])
    expected_model_groups = {(task, model) for task in TASKS for model in ALL_MODELS}
    topk_keys_ok, topk_keys_detail = exact_group_keys(
        topk, ["task", "model"], expected_model_groups
    )
    topk_sets_complete = False
    if {"task", "model", "top_k"}.issubset(topk.columns):
        topk_sets_complete = all(
            frozenset(
                pd.to_numeric(group["top_k"], errors="coerce").dropna().astype(int)
            )
            == TOP_K_VALUES
            and len(group) == len(TOP_K_VALUES)
            for _, group in topk.groupby(["task", "model"])
        )
    record(
        "topk_table_complete_and_nonempty",
        (
            topk_error is None
            and not topk.empty
            and topk_keys_ok
            and topk_sets_complete
        ),
        {
            "error": topk_error,
            "rows": len(topk),
            "groups": topk_keys_detail,
            "top_k_sets_complete": topk_sets_complete,
        },
    )

    strata, strata_error = read_csv(paths["strata"])
    strata_keys_ok, strata_keys_detail = exact_group_keys(
        strata, ["task", "model"], expected_model_groups
    )
    record(
        "stratified_metrics_complete_and_nonempty",
        (
            strata_error is None
            and not strata.empty
            and strata_keys_ok
            and not strata.duplicated(["task", "model", "stratum", "level"]).any()
        ),
        {
            "error": strata_error,
            "rows": len(strata),
            "groups": strata_keys_detail,
        },
    )

    coverage, coverage_error = read_csv(paths["coverage"])
    coverage_keys_ok, coverage_keys_detail = exact_group_keys(
        coverage, ["task", "model"], expected_model_groups
    )
    record(
        "coverage_curve_complete_and_nonempty",
        coverage_error is None and not coverage.empty and coverage_keys_ok,
        {
            "error": coverage_error,
            "rows": len(coverage),
            "groups": coverage_keys_detail,
        },
    )

    for name in ("scene_metrics", "loso"):
        frame, error = read_csv(paths[name])
        record(
            f"{name}_table_nonempty",
            error is None and not frame.empty,
            {"error": error, "rows": len(frame)},
        )

    incident, incident_error = read_json_object(INCIDENT)
    lineage = run_lineage_checker()
    incident_checks = (
        incident.get("repair_checks")
        if isinstance(incident.get("repair_checks"), dict)
        else {}
    )
    lineage_checks = (
        lineage.get("checks") if isinstance(lineage.get("checks"), dict) else {}
    )
    clean_lineage_check = lineage_checks.get("clean_schema_43_30_13")
    clean_lineage_pass = (
        isinstance(clean_lineage_check, dict)
        and clean_lineage_check.get("passed") is True
    )
    record(
        "incident_and_feature_lineage_gates_agree_with_clean_family",
        (
            incident_error is None
            and incident.get("schema_version")
            == "calibguard.aaai27.p3_label_leakage_incident.v1"
            and incident.get("leakage_confirmed") is True
            and incident.get("old_p3_results_valid") is False
            and incident.get("repair_code_ready_for_clean_rerun") is True
            and incident_checks.get("clean_feature_schema_matches") is True
            and incident_checks.get(
                "coverage_category_removed_from_p3_features"
            )
            is True
            and lineage.get("ready") is True
            and clean_lineage_pass
            and scope.get("feature_schema_sha256")
            == CLEAN_FEATURE_SCHEMA_SHA256
            and "coverage_category" not in feature_names
        ),
        {
            "incident_error": incident_error,
            "incident_schema_version": incident.get("schema_version"),
            "incident_repair_ready": incident.get(
                "repair_code_ready_for_clean_rerun"
            ),
            "lineage": lineage,
            "artifact_schema_sha256": scope.get("feature_schema_sha256"),
        },
    )

    decision = (
        report.get("decision") if isinstance(report.get("decision"), dict) else {}
    )
    scientific_result = {
        "observability_gap_pass": decision.get("observability_gap_pass"),
        "result_level": report.get("result_level"),
        "main_conclusion": report.get("main_conclusion"),
        "integrity_note": (
            "observability_gap_pass is reported as a scientific outcome and is "
            "not an artifact-integrity requirement"
        ),
    }
    return finalize_report(
        artifact_dir=artifact_dir,
        checks=checks,
        failures=failures,
        scientific_result=scientific_result,
    )


def main() -> int:
    args = parse_args()
    report = evaluate(args.artifact_dir)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        atomic_write_json(args.output.expanduser().resolve(), report)
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
