#!/usr/bin/env python3
"""Run the frozen AAAI-P3 retrospective scene-grouped observability audit.

The audit uses only rank0 common-input candidates with complete legal evidence.
It performs outer scene-disjoint evaluation and inner scene-held-out
hyperparameter selection.  Outputs are diagnostic: no controller threshold is
selected and no accepted update is added.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402
from scripts.audit_stage23b_unified_prewriteback_evidence_table import (  # noqa: E402
    EXECUTION_FEATURE_COLUMNS,
)


OUTPUTS = ROOT / "outputs"
PAPER = ROOT / "paper" / "aaai2027"
INPUT = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
LEGACY_RANKER = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
SCENE_META = Path("/home/jasongao/Data/Nuscenes/v1.0-trainval/scene.json")
PROTOCOL = PAPER / "p3_leakage_repair_protocol.md"

REPORT = OUTPUTS / "aaai_p3_observability_report.json"
FEATURE_MANIFEST = OUTPUTS / "aaai_p3_feature_manifest.csv"
FOLD_MANIFEST = OUTPUTS / "aaai_p3_fold_manifest.csv"
HYPERPARAMETERS = OUTPUTS / "aaai_p3_hyperparameter_selection.csv"
FOLD_METRICS = OUTPUTS / "aaai_p3_fold_metrics.csv"
MODEL_METRICS = OUTPUTS / "aaai_p3_model_metrics.csv"
SCENE_METRICS = OUTPUTS / "aaai_p3_scene_metrics.csv"
BOOTSTRAP_RAW = OUTPUTS / "aaai_p3_scene_bootstrap.csv"
BOOTSTRAP_SUMMARY = OUTPUTS / "aaai_p3_bootstrap_summary.csv"
LOSO = OUTPUTS / "aaai_p3_loso_influence.csv"
TOPK = OUTPUTS / "aaai_p3_topk_composition.csv"
COVERAGE = OUTPUTS / "aaai_p3_coverage_curve.csv"
STRATA = OUTPUTS / "aaai_p3_stratified_metrics.csv"
OOF_SCORES = OUTPUTS / "aaai_p3_oof_scores.csv"
REPORT_MD = PAPER / "p3_observability_report.md"

INPUT_SHA256 = "1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c"
SCENE_META_SHA256 = "bdc3211bfbfda652d5e9dab73c45c7132925ca84f869bf45e8e14edeafb1d20b"
FROZEN_FEATURES = (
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
FROZEN_CATEGORICAL_FEATURES = (
    "source",
    "protocol",
    "dense_token_available",
    "semantic_cache_available",
    "token_available",
    "gate_e_pass",
    "gate_f_pass",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
    "counterpart_source_available",
    "rank0_both_dense_token_available",
    "rank0_both_semantic_cache_available",
)
FROZEN_FEATURE_SCHEMA_SHA256 = "626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034"
OUTER_SALT = "aaai_p3_outer_v1"
SEEDS = (20260716, 20260717, 20260718, 20260719, 20260720)
OUTER_FOLDS = 5
INNER_GROUPS = 4
BOOTSTRAP_REPLICATES = 10000
TOP_KS = (50, 100, 200, 500)
COVERAGE_FRACTIONS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
LABELS = ("beneficial", "harmful", "no_risk_change")

TASKS = {
    "harmful_vs_safe": {
        "positive": {"harmful"},
        "negative": {"beneficial", "no_risk_change"},
        "ranking_direction": "ascending_for_safe",
    },
    "beneficial_vs_no_risk": {
        "positive": {"beneficial"},
        "negative": {"no_risk_change"},
        "ranking_direction": "descending_for_utility",
    },
}

LEARNED_MODELS = {
    "logistic": ({"C": 0.1}, {"C": 1.0}),
    "linear_margin": ({"alpha": 1e-4}, {"alpha": 1e-3}),
    "gradient_boosted": ({"max_leaf_nodes": 15}, {"max_leaf_nodes": 31}),
    "small_mlp": ({"hidden_units": 32}, {"hidden_units": 64}),
}

FIXED_MODELS = ("rule_projection_fixed", "geometry_fixed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("AAAI-P3 scene-grouped observability audit")
    parser.add_argument("--smoke", action="store_true", help="Run a reduced non-canonical smoke check")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write a staged run outside the canonical output locations",
    )
    parser.add_argument(
        "--publish-canonical",
        action="store_true",
        help="Explicitly authorize a full run to replace the canonical P3 artifacts",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help=(
            "Optional task/model checkpoint directory. Exact-fingerprint "
            "checkpoints are reused after an interrupted full run."
        ),
    )
    parser.add_argument(
        "--fit-jobs",
        type=int,
        default=1,
        help=(
            "Parallel model fits within an outer fold. Values above one are "
            "used for the gradient-boosted and small-MLP families and limit "
            "each worker to one native thread."
        ),
    )
    args = parser.parse_args()
    if args.fit_jobs < 1:
        parser.error("--fit-jobs must be at least one")
    if args.smoke and args.output_dir is None:
        parser.error("--smoke requires an explicit non-canonical --output-dir")
    if args.smoke and args.publish_canonical:
        parser.error("--smoke can never be published to canonical P3 artifacts")
    if args.publish_canonical and args.output_dir is not None:
        parser.error("--publish-canonical and --output-dir are mutually exclusive")
    if not args.publish_canonical and args.output_dir is None:
        parser.error("choose a staged --output-dir or explicitly pass --publish-canonical")
    if args.output_dir is not None and args.output_dir.resolve() == OUTPUTS.resolve():
        parser.error("--output-dir may not resolve to the canonical outputs/ directory")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_replace(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n"
    atomic_replace(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    def _write(temporary: Path) -> None:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                serialized = {}
                for key in fields:
                    value = json_safe(row.get(key, ""))
                    if isinstance(value, (dict, list)):
                        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    serialized[key] = value
                writer.writerow(serialized)

    atomic_replace(path, _write)


def write_text(path: Path, text: str) -> None:
    atomic_replace(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def publish_staged_family(
    staged_paths: dict[str, Path],
    canonical_paths: dict[str, Path],
    *,
    report_key: str = "report",
) -> None:
    """Publish a complete staged artifact family, with the report replaced last."""

    if set(staged_paths) != set(canonical_paths):
        raise RuntimeError("staged/canonical artifact families have different keys")
    missing = [name for name, path in staged_paths.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"staged artifact family is incomplete: {missing}")
    publish_order = [name for name in staged_paths if name != report_key]
    if report_key in staged_paths:
        publish_order.append(report_key)
    for name in publish_order:
        canonical_paths[name].parent.mkdir(parents=True, exist_ok=True)
        staged_paths[name].replace(canonical_paths[name])


def git_value(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def runtime_provenance() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "command": [sys.executable, *sys.argv],
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_worktree_clean": not bool(git_value("status", "--porcelain")),
    }


def feature_schema_sha256(features: list[str], numeric: list[str], categorical: list[str]) -> str:
    numeric_set = set(numeric)
    categorical_set = set(categorical)
    payload = [
        {
            "feature": feature,
            "feature_type": (
                "numeric"
                if feature in numeric_set
                else "categorical"
                if feature in categorical_set
                else "unclassified"
            ),
        }
        for feature in features
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def normalize_label(value: Any) -> str:
    text = str(value or "").strip()
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return text if text in LABELS else "label_missing"


def stable_scene_folds(scenes: list[str], count: int, salt: str) -> dict[str, int]:
    ordered = sorted(
        scenes,
        key=lambda scene: hashlib.sha256(f"{salt}|{scene}".encode("utf-8")).hexdigest(),
    )
    return {scene: index % count for index, scene in enumerate(ordered)}


def task_mask(labels: pd.Series, task_name: str) -> np.ndarray:
    task = TASKS[task_name]
    allowed = task["positive"] | task["negative"]
    return labels.isin(allowed).to_numpy()


def task_target(labels: pd.Series, task_name: str) -> np.ndarray:
    return labels.isin(TASKS[task_name]["positive"]).astype(np.int8).to_numpy()


def expected_calibration_error(y: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    clipped = np.clip(scores.astype(float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    value = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (clipped >= edges[index]) & (clipped <= edges[index + 1])
        else:
            mask = (clipped >= edges[index]) & (clipped < edges[index + 1])
        if not mask.any():
            continue
        value += (mask.sum() / total) * abs(float(y[mask].mean()) - float(clipped[mask].mean()))
    return float(value)


def binary_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(scores)
    yv = y[valid].astype(int)
    sv = scores[valid].astype(float)
    positives = int(yv.sum())
    negatives = int(len(yv) - positives)
    if positives == 0 or negatives == 0:
        return {
            "rows": int(len(yv)),
            "positive": positives,
            "negative": negatives,
            "roc_auc": None,
            "pr_auc": None,
            "brier": None,
            "ece10": None,
        }
    probability_like = bool(np.all((sv >= 0.0) & (sv <= 1.0)))
    return {
        "rows": int(len(yv)),
        "positive": positives,
        "negative": negatives,
        "roc_auc": float(roc_auc_score(yv, sv)),
        "pr_auc": float(average_precision_score(yv, sv)),
        "brier": float(brier_score_loss(yv, sv)) if probability_like else None,
        "ece10": expected_calibration_error(yv, sv, 10) if probability_like else None,
    }


def split_features(frame: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for column in features:
        converted = pd.to_numeric(frame[column], errors="coerce")
        nonempty = frame[column].astype(str).str.len().gt(0).sum()
        if nonempty and converted.notna().sum() / nonempty > 0.90:
            numeric.append(column)
        else:
            categorical.append(column)
    return numeric, categorical


def prepare_feature_frame(frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    result = frame[numeric + categorical].copy()
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in categorical:
        result[column] = result[column].replace("", "missing").astype(str)
    return result


def make_pipeline(
    model_name: str,
    params: dict[str, Any],
    seed: int,
    numeric: list[str],
    categorical: list[str],
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    if model_name == "logistic":
        model = LogisticRegression(
            C=float(params["C"]),
            class_weight="balanced",
            solver="liblinear",
            max_iter=800,
            random_state=seed,
        )
    elif model_name == "linear_margin":
        model = SGDClassifier(
            loss="modified_huber",
            alpha=float(params["alpha"]),
            class_weight="balanced",
            max_iter=1500,
            tol=1e-4,
            average=True,
            random_state=seed,
        )
    elif model_name == "gradient_boosted":
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=80,
            max_leaf_nodes=int(params["max_leaf_nodes"]),
            min_samples_leaf=30,
            l2_regularization=0.1,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed,
        )
    elif model_name == "small_mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(int(params["hidden_units"]),),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=80,
            early_stopping=False,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown model {model_name}")
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def fit_pipeline(pipeline: Pipeline, model_name: str, x: pd.DataFrame, y: np.ndarray) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        if model_name == "small_mlp":
            weights = compute_sample_weight(class_weight="balanced", y=y)
            pipeline.fit(x, y, model__sample_weight=weights)
        else:
            pipeline.fit(x, y)


def predict_score(
    pipeline: Pipeline,
    model_name: str,
    x: pd.DataFrame,
) -> np.ndarray:
    if model_name == "linear_margin":
        scores = pipeline.decision_function(x)
    else:
        scores = pipeline.predict_proba(x)[:, 1]
    return np.asarray(scores, dtype=float)


def fit_predict_once(
    model_name: str,
    params: dict[str, Any],
    seed: int,
    numeric: list[str],
    categorical: list[str],
    x_fit: pd.DataFrame,
    y_fit: np.ndarray,
    x_score: pd.DataFrame,
    *,
    limit_native_threads: bool,
) -> np.ndarray:
    if limit_native_threads:
        with threadpool_limits(limits=1):
            pipeline = make_pipeline(
                model_name,
                params,
                seed,
                numeric,
                categorical,
            )
            fit_pipeline(pipeline, model_name, x_fit, y_fit)
            return predict_score(pipeline, model_name, x_score)
    pipeline = make_pipeline(model_name, params, seed, numeric, categorical)
    fit_pipeline(pipeline, model_name, x_fit, y_fit)
    return predict_score(pipeline, model_name, x_score)


def load_frame(smoke: bool) -> tuple[pd.DataFrame, list[str], list[str], list[str], list[dict[str, Any]]]:
    if not INPUT.exists() or sha256_file(INPUT) != INPUT_SHA256:
        raise RuntimeError("Stage23B input is missing or its frozen SHA-256 changed")
    if not PROTOCOL.exists():
        raise RuntimeError("P3 protocol is missing")
    frame = pd.read_csv(INPUT, dtype=str, keep_default_na=False, low_memory=False)
    frame = frame[frame["rank"].eq("0")].copy().reset_index(drop=True)
    frame["final_label"] = frame["audit_label_for_training_only"].map(normalize_label)
    if smoke:
        scenes = sorted(frame["scene_name"].unique())[:80]
        frame = frame[frame["scene_name"].isin(scenes)].copy().reset_index(drop=True)

    expected = None if smoke else {
        "rows": 68298,
        "samples": 34149,
        "scenes": 850,
        "labels": {"beneficial": 5130, "harmful": 6015, "no_risk_change": 57153},
    }
    counts = frame["final_label"].value_counts().to_dict()
    if expected and (
        len(frame) != expected["rows"]
        or frame["sample_token"].nunique() != expected["samples"]
        or frame["scene_name"].nunique() != expected["scenes"]
        or any(counts.get(label, 0) != value for label, value in expected["labels"].items())
    ):
        raise RuntimeError("rank0 common-input scope does not match the frozen protocol")
    if (frame["final_label"] == "label_missing").any():
        raise RuntimeError("rank0 pool contains missing labels")

    features = [
        column
        for column in EXECUTION_FEATURE_COLUMNS
        if column in frame.columns and column not in {"scene_split", "rank"}
    ]
    leakage = find_forbidden_prewriteback_keys({column: "" for column in features})
    if leakage:
        raise RuntimeError(f"forbidden pre-writeback feature keys: {leakage}")
    numeric, categorical = split_features(frame, features)
    schema_hash = feature_schema_sha256(features, numeric, categorical)
    if (
        tuple(features) != FROZEN_FEATURES
        or tuple(categorical) != FROZEN_CATEGORICAL_FEATURES
        or schema_hash != FROZEN_FEATURE_SCHEMA_SHA256
    ):
        raise RuntimeError(
            "frozen feature schema changed: "
            f"schema_sha256={schema_hash}, expected={FROZEN_FEATURE_SCHEMA_SHA256}"
        )
    manifest_rows = []
    for index, column in enumerate(features):
        missing = int(frame[column].astype(str).str.len().eq(0).sum())
        manifest_rows.append(
            {
                "feature_index": index,
                "feature": column,
                "feature_type": "numeric" if column in numeric else "categorical",
                "feature_schema_sha256": schema_hash,
                "rows": len(frame),
                "missing_rows": missing,
                "unique_values": int(frame[column].nunique(dropna=False)),
                "legal_prewriteback": True,
                "used_by_all_learned_models": True,
            }
        )
    if not smoke and (len(features) != 43 or len(numeric) != 30 or len(categorical) != 13):
        raise RuntimeError(
            f"frozen feature schema changed: features={len(features)}, numeric={len(numeric)}, categorical={len(categorical)}"
        )
    return frame, features, numeric, categorical, manifest_rows


def add_scene_metadata(frame: pd.DataFrame, *, required: bool) -> dict[str, Any]:
    if not SCENE_META.exists() or sha256_file(SCENE_META) != SCENE_META_SHA256:
        if required:
            raise RuntimeError(
                "frozen scene metadata is missing or has the wrong sha256; "
                "the canonical weather/lighting-stratified audit cannot proceed"
            )
        frame["lighting_stratum"] = "metadata_unavailable"
        frame["weather_stratum"] = "metadata_unavailable"
        return {"available": False, "covered_scenes": 0}
    rows = json.loads(SCENE_META.read_text(encoding="utf-8"))
    descriptions = {str(row.get("name")): str(row.get("description") or "") for row in rows}
    frame["scene_description"] = frame["scene_name"].map(descriptions).fillna("")
    lowered = frame["scene_description"].str.lower()
    frame["lighting_stratum"] = np.where(
        lowered.str.contains(r"\bnight\b|\bdark\b", regex=True),
        "night_or_dark_mentioned",
        "day_or_not_mentioned",
    )
    frame["weather_stratum"] = np.where(
        lowered.str.contains(r"\brain\w*\b|\bwet\b", regex=True),
        "rain_or_wet_mentioned",
        "rain_not_mentioned",
    )
    metadata = {
        "available": True,
        "scene_json_sha256": SCENE_META_SHA256,
        "covered_scenes": int(frame.loc[frame["scene_description"].ne(""), "scene_name"].nunique()),
        "boundary": "description-derived strata, not measured weather or illumination ground truth",
    }
    if required and metadata["covered_scenes"] != int(frame["scene_name"].nunique()):
        raise RuntimeError(
            "frozen scene metadata does not cover every audited scene: "
            f"{metadata['covered_scenes']} / {int(frame['scene_name'].nunique())}"
        )
    return metadata


def add_magnitude_strata(frame: pd.DataFrame) -> dict[str, Any]:
    rotation = pd.to_numeric(frame["pose_delta_rot_deg"], errors="coerce").to_numpy(float)
    translation = pd.to_numeric(frame["pose_delta_trans_m"], errors="coerce").to_numpy(float)
    rot_median = float(np.nanmedian(rotation[rotation > 0]))
    trans_median = float(np.nanmedian(translation[translation > 0]))
    magnitude = np.sqrt((rotation / rot_median) ** 2 + (translation / trans_median) ** 2)
    q1, q2 = np.quantile(magnitude, [1 / 3, 2 / 3])
    frame["normalized_update_magnitude"] = magnitude
    frame["magnitude_stratum"] = np.where(
        magnitude <= q1,
        "low",
        np.where(magnitude <= q2, "medium", "high"),
    )
    return {
        "rotation_positive_median_deg": rot_median,
        "translation_positive_median_m": trans_median,
        "tertile_q1": float(q1),
        "tertile_q2": float(q2),
    }


def assign_folds(frame: pd.DataFrame, outer_folds: int) -> list[dict[str, Any]]:
    scenes = sorted(frame["scene_name"].unique())
    mapping = stable_scene_folds(scenes, outer_folds, OUTER_SALT)
    frame["outer_fold"] = frame["scene_name"].map(mapping).astype(int)
    rows: list[dict[str, Any]] = []
    for scene in scenes:
        group = frame[frame["scene_name"].eq(scene)]
        counts = Counter(group["final_label"])
        rows.append(
            {
                "scene_name": scene,
                "outer_fold": mapping[scene],
                "rows": len(group),
                "samples": int(group["sample_token"].nunique()),
                "beneficial": counts.get("beneficial", 0),
                "harmful": counts.get("harmful", 0),
                "no_risk_change": counts.get("no_risk_change", 0),
                "bevcalib_rows": int(group["source"].eq("BEVCalib-natural").sum()),
                "i2pnet_rows": int(group["source"].eq("I2PNet-natural").sum()),
            }
        )
    return rows


def select_hyperparameter(
    frame: pd.DataFrame,
    x: pd.DataFrame,
    task_name: str,
    model_name: str,
    outer_fold: int,
    numeric: list[str],
    categorical: list[str],
    output_rows: list[dict[str, Any]],
    fit_jobs: int = 1,
) -> dict[str, Any]:
    outer_train_scenes = sorted(frame.loc[frame["outer_fold"].ne(outer_fold), "scene_name"].unique())
    inner_map = stable_scene_folds(
        outer_train_scenes,
        INNER_GROUPS,
        f"aaai_p3_inner_v1_outer{outer_fold}",
    )
    inner_group = frame["scene_name"].map(inner_map)
    eligible = task_mask(frame["final_label"], task_name)
    inner_fit = frame["outer_fold"].ne(outer_fold).to_numpy() & eligible & inner_group.ne(0).fillna(False).to_numpy()
    inner_valid = frame["outer_fold"].ne(outer_fold).to_numpy() & eligible & inner_group.eq(0).fillna(False).to_numpy()
    y_all = task_target(frame["final_label"], task_name)
    if len(np.unique(y_all[inner_fit])) != 2 or len(np.unique(y_all[inner_valid])) != 2:
        raise RuntimeError(f"one-class inner split for {task_name}/{model_name}/outer{outer_fold}")

    parameter_menu = list(enumerate(LEARNED_MODELS[model_name]))
    if model_name in {"gradient_boosted", "small_mlp"} and fit_jobs > 1:
        score_results = Parallel(
            n_jobs=min(fit_jobs, len(parameter_menu)),
            backend="loky",
        )(
            delayed(fit_predict_once)(
                model_name,
                params,
                SEEDS[0],
                numeric,
                categorical,
                x.loc[inner_fit],
                y_all[inner_fit],
                x.loc[inner_valid],
                limit_native_threads=True,
            )
            for _, params in parameter_menu
        )
    else:
        score_results = [
            fit_predict_once(
                model_name,
                params,
                SEEDS[0],
                numeric,
                categorical,
                x.loc[inner_fit],
                y_all[inner_fit],
                x.loc[inner_valid],
                limit_native_threads=False,
            )
            for _, params in parameter_menu
        ]

    candidates: list[tuple[float, int, dict[str, Any]]] = []
    for (index, params), scores in zip(
        parameter_menu,
        score_results,
        strict=True,
    ):
        metrics = binary_metrics(y_all[inner_valid], scores)
        auc = float(metrics["roc_auc"])
        candidates.append((auc, -index, params))
        output_rows.append(
            {
                "task": task_name,
                "model": model_name,
                "outer_fold": outer_fold,
                "candidate_index": index,
                "parameters": params,
                "inner_fit_rows": int(inner_fit.sum()),
                "inner_validation_rows": int(inner_valid.sum()),
                **metrics,
                "selected": False,
            }
        )
    selected = max(candidates, key=lambda item: (item[0], item[1]))[2]
    for row in output_rows:
        if (
            row["task"] == task_name
            and row["model"] == model_name
            and row["outer_fold"] == outer_fold
            and row["parameters"] == selected
        ):
            row["selected"] = True
    return selected


def run_learned_models(
    frame: pd.DataFrame,
    x: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    models: list[str],
    seeds: tuple[int, ...],
    outer_folds: int,
    checkpoint_dir: Path | None = None,
    checkpoint_context: dict[str, Any] | None = None,
    fit_jobs: int = 1,
) -> tuple[dict[tuple[str, str, int], np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    oof: dict[tuple[str, str, int], np.ndarray] = {}
    hyper_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    y_by_task = {task: task_target(frame["final_label"], task) for task in TASKS}
    eligible_by_task = {task: task_mask(frame["final_label"], task) for task in TASKS}
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for task_name in TASKS:
        for model_name in models:
            fingerprint_payload: dict[str, Any] = {
                "input_sha256": sha256_file(INPUT),
                "protocol_sha256": sha256_file(PROTOCOL),
                "feature_schema_sha256": feature_schema_sha256(
                    list(FROZEN_FEATURES),
                    numeric,
                    categorical,
                ),
                "task": task_name,
                "model": model_name,
                "seeds": list(seeds),
                "outer_folds": outer_folds,
                "rows": len(frame),
                "outer_salt": OUTER_SALT,
                "linear_margin_score": "raw_decision_function",
                "mlp_internal_early_stopping": False,
            }
            if checkpoint_context is not None:
                fingerprint_payload["checkpoint_context"] = json_safe(
                    checkpoint_context
                )
            if model_name == "small_mlp":
                fingerprint_payload["parallel_fit_jobs"] = fit_jobs
                fingerprint_payload["native_threads_per_parallel_fit"] = (
                    1 if fit_jobs > 1 else None
                )
            fingerprint = hashlib.sha256(
                json.dumps(
                    fingerprint_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            checkpoint = (
                checkpoint_dir / f"{task_name}__{model_name}.npz"
                if checkpoint_dir is not None
                else None
            )
            if checkpoint is not None and checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    observed_fingerprint = str(saved["fingerprint"].item())
                    if observed_fingerprint != fingerprint:
                        raise RuntimeError(
                            f"checkpoint fingerprint changed for {task_name}/{model_name}"
                        )
                    for seed in seeds:
                        oof[(task_name, model_name, seed)] = saved[
                            f"seed_{seed}"
                        ].astype(np.float32)
                    hyper_rows.extend(
                        json.loads(str(saved["hyper_rows_json"].item()))
                    )
                    fold_rows.extend(
                        json.loads(str(saved["fold_rows_json"].item()))
                    )
                print(
                    f"[P3] reused checkpoint {task_name} / {model_name}",
                    flush=True,
                )
                continue

            local_hyper_rows: list[dict[str, Any]] = []
            local_fold_rows: list[dict[str, Any]] = []
            for seed in seeds:
                oof[(task_name, model_name, seed)] = np.full(len(frame), np.nan, dtype=np.float32)
            for outer_fold in range(outer_folds):
                print(f"[P3] select {task_name} / {model_name} / outer {outer_fold}", flush=True)
                selected = select_hyperparameter(
                    frame,
                    x,
                    task_name,
                    model_name,
                    outer_fold,
                    numeric,
                    categorical,
                    local_hyper_rows,
                    fit_jobs,
                )
                train = frame["outer_fold"].ne(outer_fold).to_numpy() & eligible_by_task[task_name]
                test_all = frame["outer_fold"].eq(outer_fold).to_numpy()
                test_eval = test_all & eligible_by_task[task_name]
                if len(np.unique(y_by_task[task_name][train])) != 2 or len(np.unique(y_by_task[task_name][test_eval])) != 2:
                    raise RuntimeError(f"one-class outer split for {task_name}/{model_name}/outer{outer_fold}")
                for seed in seeds:
                    print(
                        f"[P3] fit {task_name} / {model_name} / "
                        f"outer {outer_fold} / seed {seed}",
                        flush=True,
                    )
                if (
                    model_name in {"gradient_boosted", "small_mlp"}
                    and fit_jobs > 1
                ):
                    score_results = Parallel(
                        n_jobs=min(fit_jobs, len(seeds)),
                        backend="loky",
                    )(
                        delayed(fit_predict_once)(
                            model_name,
                            selected,
                            seed,
                            numeric,
                            categorical,
                            x.loc[train],
                            y_by_task[task_name][train],
                            x.loc[test_all],
                            limit_native_threads=True,
                        )
                        for seed in seeds
                    )
                else:
                    score_results = [
                        fit_predict_once(
                            model_name,
                            selected,
                            seed,
                            numeric,
                            categorical,
                            x.loc[train],
                            y_by_task[task_name][train],
                            x.loc[test_all],
                            limit_native_threads=False,
                        )
                        for seed in seeds
                    ]
                for seed, scores_all in zip(seeds, score_results, strict=True):
                    oof[(task_name, model_name, seed)][test_all] = scores_all.astype(np.float32)
                    metrics = binary_metrics(
                        y_by_task[task_name][test_eval],
                        oof[(task_name, model_name, seed)][test_eval],
                    )
                    local_fold_rows.append(
                        {
                            "task": task_name,
                            "model": model_name,
                            "outer_fold": outer_fold,
                            "seed": seed,
                            "parameters": selected,
                            "train_rows": int(train.sum()),
                            "test_rows": int(test_eval.sum()),
                            "train_scenes": int(frame.loc[train, "scene_name"].nunique()),
                            "test_scenes": int(frame.loc[test_all, "scene_name"].nunique()),
                            **metrics,
                        }
                    )
            hyper_rows.extend(local_hyper_rows)
            fold_rows.extend(local_fold_rows)
            if checkpoint is not None:
                payload: dict[str, Any] = {
                    "fingerprint": np.asarray(fingerprint),
                    "hyper_rows_json": np.asarray(
                        json.dumps(
                            json_safe(local_hyper_rows),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    ),
                    "fold_rows_json": np.asarray(
                        json.dumps(
                            json_safe(local_fold_rows),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    ),
                }
                for seed in seeds:
                    payload[f"seed_{seed}"] = oof[(task_name, model_name, seed)]

                def _write_checkpoint(temporary: Path) -> None:
                    with temporary.open("wb") as handle:
                        np.savez_compressed(handle, **payload)

                atomic_replace(checkpoint, _write_checkpoint)
                print(
                    f"[P3] wrote checkpoint {task_name} / {model_name}",
                    flush=True,
                )
    for key, scores in oof.items():
        if np.isnan(scores).any():
            raise RuntimeError(f"incomplete OOF predictions for {key}: {int(np.isnan(scores).sum())}")
    return oof, hyper_rows, fold_rows


def percentile_score(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(float)


def fixed_scores(frame: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    safe = pd.to_numeric(frame["primary_v6_safe_score"], errors="coerce").to_numpy(float)
    safe_rank = percentile_score(safe)
    magnitude = frame["normalized_update_magnitude"].to_numpy(float)
    geometry = magnitude / (1.0 + magnitude)
    return {
        ("harmful_vs_safe", "rule_projection_fixed"): 1.0 - safe_rank,
        ("beneficial_vs_no_risk", "rule_projection_fixed"): safe_rank,
        ("harmful_vs_safe", "geometry_fixed"): geometry,
        ("beneficial_vs_no_risk", "geometry_fixed"): geometry,
    }


def aggregate_scores(
    oof: dict[tuple[str, str, int], np.ndarray],
    learned_models: list[str],
    seeds: tuple[int, ...],
) -> dict[tuple[str, str], np.ndarray]:
    result: dict[tuple[str, str], np.ndarray] = {}
    for task in TASKS:
        for model in learned_models:
            stack = np.stack([oof[(task, model, seed)] for seed in seeds], axis=0)
            result[(task, model)] = stack.mean(axis=0)
    return result


def per_scene_metrics(
    frame: pd.DataFrame,
    scores: dict[tuple[str, str], np.ndarray],
    models: list[str],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, float]]]:
    rows: list[dict[str, Any]] = []
    maps: dict[tuple[str, str], dict[str, float]] = {}
    for task in TASKS:
        eligible = task_mask(frame["final_label"], task)
        y_all = task_target(frame["final_label"], task)
        for model in models:
            scene_map: dict[str, float] = {}
            values = scores[(task, model)]
            for scene, indexes in frame.groupby("scene_name").groups.items():
                index = np.asarray(list(indexes), dtype=int)
                index = index[eligible[index]]
                y = y_all[index]
                if len(index) == 0 or len(np.unique(y)) != 2:
                    continue
                metrics = binary_metrics(y, values[index])
                scene_map[str(scene)] = float(metrics["roc_auc"])
                rows.append(
                    {
                        "task": task,
                        "model": model,
                        "scene_name": scene,
                        **metrics,
                    }
                )
            maps[(task, model)] = scene_map
    return rows, maps


def quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q))


def bootstrap_scene_metrics(
    scene_maps: dict[tuple[str, str], dict[str, float]],
    models: list[str],
    learned_models: list[str],
    replicates: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    distributions: dict[tuple[str, str], np.ndarray] = {}

    for task_index, task in enumerate(TASKS):
        common_scenes = sorted(set.intersection(*(set(scene_maps[(task, model)]) for model in models)))
        if not common_scenes:
            raise RuntimeError(f"no common valid scenes for {task}")
        rng = np.random.default_rng(20260716 + task_index)
        sample_index = rng.integers(0, len(common_scenes), size=(replicates, len(common_scenes)), dtype=np.int32)
        for model in models:
            values = np.asarray([scene_maps[(task, model)][scene] for scene in common_scenes], dtype=float)
            distribution = values[sample_index].mean(axis=1)
            distributions[(task, model)] = distribution
            for replicate, value in enumerate(distribution):
                raw_rows.append(
                    {
                        "replicate": replicate,
                        "statistic": "scene_macro_auc",
                        "task": task,
                        "model": model,
                        "value": float(value),
                        "sampled_scene_count": len(common_scenes),
                    }
                )
            summary_rows.append(
                {
                    "statistic": "scene_macro_auc",
                    "task": task,
                    "model": model,
                    "valid_scenes": len(common_scenes),
                    "point_estimate": float(values.mean()),
                    "bootstrap_mean": float(distribution.mean()),
                    "ci95_low": quantile(distribution, 0.025),
                    "ci95_high": quantile(distribution, 0.975),
                    "replicates": replicates,
                }
            )

        learned_stack = np.stack([distributions[(task, model)] for model in learned_models], axis=0)
        family_max = learned_stack.max(axis=0)
        for replicate, value in enumerate(family_max):
            raw_rows.append(
                {
                    "replicate": replicate,
                    "statistic": "familywise_max_scene_macro_auc",
                    "task": task,
                    "model": "learned_family_max",
                    "value": float(value),
                    "sampled_scene_count": len(common_scenes),
                }
            )
        summary_rows.append(
            {
                "statistic": "familywise_max_scene_macro_auc",
                "task": task,
                "model": "learned_family_max",
                "valid_scenes": len(common_scenes),
                "point_estimate": None,
                "bootstrap_mean": float(family_max.mean()),
                "ci95_low": quantile(family_max, 0.025),
                "ci95_high": quantile(family_max, 0.975),
                "replicates": replicates,
            }
        )

    gap_summary: dict[str, Any] = {}
    for model_index, model in enumerate(models):
        risk_map = scene_maps[("harmful_vs_safe", model)]
        utility_map = scene_maps[("beneficial_vs_no_risk", model)]
        scenes = sorted(set(risk_map) & set(utility_map))
        risk_values = np.asarray([risk_map[scene] for scene in scenes], dtype=float)
        utility_values = np.asarray([utility_map[scene] for scene in scenes], dtype=float)
        rng = np.random.default_rng(20260816 + model_index)
        sample_index = rng.integers(0, len(scenes), size=(replicates, len(scenes)), dtype=np.int32)
        distribution = (risk_values - utility_values)[sample_index].mean(axis=1)
        for replicate, value in enumerate(distribution):
            raw_rows.append(
                {
                    "replicate": replicate,
                    "statistic": "paired_scene_macro_auc_gap",
                    "task": "harmful_minus_utility",
                    "model": model,
                    "value": float(value),
                    "sampled_scene_count": len(scenes),
                }
            )
        gap = {
            "valid_scenes": len(scenes),
            "point_estimate": float((risk_values - utility_values).mean()),
            "ci95_low": quantile(distribution, 0.025),
            "ci95_high": quantile(distribution, 0.975),
        }
        gap_summary[model] = gap
        summary_rows.append(
            {
                "statistic": "paired_scene_macro_auc_gap",
                "task": "harmful_minus_utility",
                "model": model,
                **gap,
                "bootstrap_mean": float(distribution.mean()),
                "replicates": replicates,
            }
        )

    familywise = {
        row["task"]: row
        for row in summary_rows
        if row["statistic"] == "familywise_max_scene_macro_auc"
    }
    return raw_rows, summary_rows, {"paired_gap": gap_summary, "familywise": familywise}


def loso_influence(
    scene_maps: dict[tuple[str, str], dict[str, float]],
    models: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for model in models:
            values = scene_maps[(task, model)]
            total = sum(values.values())
            count = len(values)
            point = total / count
            for scene, value in sorted(values.items()):
                rows.append(
                    {
                        "statistic": "scene_macro_auc",
                        "task": task,
                        "model": model,
                        "left_out_scene": scene,
                        "scene_auc": value,
                        "full_scene_macro_auc": point,
                        "leave_one_scene_out_auc": (total - value) / (count - 1),
                        "delta_from_full": (total - value) / (count - 1) - point,
                        "remaining_scenes": count - 1,
                        "boundary": "frozen-OOF influence; model is not retrained",
                    }
                )
    return rows


def label_counts(labels: pd.Series) -> dict[str, int]:
    counts = Counter(labels)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def score_block_prefix_lengths(
    labels: np.ndarray,
    score_values: np.ndarray,
    order: np.ndarray,
) -> tuple[int, int]:
    """Return threshold-realizable prefixes without splitting equal-score blocks."""

    ordered_labels = labels[order]
    ordered_scores = score_values[order]
    harmful_free = 0
    beneficial_only = 0
    harmful_open = True
    beneficial_open = True
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and ordered_scores[end] == ordered_scores[start]:
            end += 1
        block = ordered_labels[start:end]
        if harmful_open:
            if np.any(block == "harmful"):
                harmful_open = False
            else:
                harmful_free += end - start
        if beneficial_open:
            if np.any(block != "beneficial"):
                beneficial_open = False
            else:
                beneficial_only += end - start
        if not harmful_open and not beneficial_open:
            break
        start = end
    return harmful_free, beneficial_only


def stable_score_order(
    score_values: np.ndarray,
    candidate_ids: np.ndarray,
    *,
    ascending: bool,
) -> np.ndarray:
    primary_key = score_values if ascending else -score_values
    return np.lexsort((candidate_ids, primary_key))


def ranking_tables(
    frame: pd.DataFrame,
    scores: dict[tuple[str, str], np.ndarray],
    models: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    topk_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    profile: dict[tuple[str, str], dict[str, Any]] = {}
    candidate_ids = frame["candidate_id"].astype(str).to_numpy()
    labels = frame["final_label"].astype(str).to_numpy()
    for task in TASKS:
        for model in models:
            ascending = task == "harmful_vs_safe"
            score_values = np.asarray(scores[(task, model)], dtype=float)
            order = stable_score_order(
                score_values,
                candidate_ids,
                ascending=ascending,
            )
            harmful_free, beneficial_only = score_block_prefix_lengths(
                labels,
                score_values,
                order,
            )
            profile[(task, model)] = {
                "harmful_free_prefix": harmful_free,
                "beneficial_only_prefix": beneficial_only,
                "prefix_definition": "complete_score_blocks_only",
                "ranking_tie_break": "score_then_candidate_id_ascending",
            }
            for k in TOP_KS:
                selected = frame.iloc[order[:k]]
                counts = label_counts(selected["final_label"])
                cutoff_score = float(score_values[order[k - 1]])
                strictly_better = score_values < cutoff_score if ascending else score_values > cutoff_score
                cutoff_tie = score_values == cutoff_score
                cutoff_tie_counts = label_counts(frame.loc[cutoff_tie, "final_label"])
                topk_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "top_k": k,
                        **counts,
                        "benefit_rate": counts["beneficial"] / k,
                        "harm_rate": counts["harmful"] / k,
                        "no_risk_rate": counts["no_risk_change"] / k,
                        "strict_contamination_rate": (counts["harmful"] + counts["no_risk_change"]) / k,
                        "harmful_free_prefix": harmful_free,
                        "beneficial_only_prefix": beneficial_only,
                        "cutoff_score": cutoff_score,
                        "strictly_better_rows": int(strictly_better.sum()),
                        "cutoff_tie_rows": int(cutoff_tie.sum()),
                        "cutoff_tie_beneficial": cutoff_tie_counts["beneficial"],
                        "cutoff_tie_harmful": cutoff_tie_counts["harmful"],
                        "cutoff_tie_no_risk_change": cutoff_tie_counts["no_risk_change"],
                        "ranking_tie_break": "score_then_candidate_id_ascending",
                    }
                )
            counts_to_use = set(TOP_KS)
            counts_to_use.update(max(1, min(len(frame), math.ceil(len(frame) * fraction))) for fraction in COVERAGE_FRACTIONS)
            for count in sorted(counts_to_use):
                selected = frame.iloc[order[:count]]
                label_count = label_counts(selected["final_label"])
                coverage_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "selected_rows": count,
                        "coverage": count / len(frame),
                        **label_count,
                        "benefit_rate": label_count["beneficial"] / count,
                        "harm_rate": label_count["harmful"] / count,
                        "no_risk_rate": label_count["no_risk_change"] / count,
                        "strict_contamination_rate": (
                            label_count["harmful"] + label_count["no_risk_change"]
                        )
                        / count,
                        "ranking_tie_break": "score_then_candidate_id_ascending",
                    }
                )
    return topk_rows, coverage_rows, profile


def stratified_metrics(
    frame: pd.DataFrame,
    scores: dict[tuple[str, str], np.ndarray],
    models: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    strata = {
        "source": "source",
        "weather_description": "weather_stratum",
        "lighting_description": "lighting_stratum",
        "update_magnitude": "magnitude_stratum",
    }
    for task in TASKS:
        eligible = task_mask(frame["final_label"], task)
        y_all = task_target(frame["final_label"], task)
        for model in models:
            for stratum, column in strata.items():
                for level in sorted(frame[column].unique()):
                    mask = eligible & frame[column].eq(level).to_numpy()
                    metrics = binary_metrics(y_all[mask], scores[(task, model)][mask])
                    rows.append(
                        {
                            "task": task,
                            "model": model,
                            "stratum": stratum,
                            "level": level,
                            **metrics,
                        }
                    )
    return rows


def model_metric_rows(
    frame: pd.DataFrame,
    oof: dict[tuple[str, str, int], np.ndarray],
    mean_scores: dict[tuple[str, str], np.ndarray],
    learned_models: list[str],
    fixed_models: list[str],
    seeds: tuple[int, ...],
    bootstrap_summary: list[dict[str, Any]],
    gap_summary: dict[str, Any],
    profiles: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    bootstrap_lookup = {
        (row["task"], row["model"]): row
        for row in bootstrap_summary
        if row["statistic"] == "scene_macro_auc"
    }
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        mask = task_mask(frame["final_label"], task)
        y = task_target(frame["final_label"], task)[mask]
        for model in learned_models:
            for seed in seeds:
                metrics = binary_metrics(y, oof[(task, model, seed)][mask])
                rows.append(
                    {
                        "level": "seed_pooled_oof",
                        "task": task,
                        "model": model,
                        "seed": seed,
                        **metrics,
                    }
                )
        for model in learned_models + fixed_models:
            metrics = binary_metrics(y, mean_scores[(task, model)][mask])
            boot = bootstrap_lookup[(task, model)]
            rows.append(
                {
                    "level": "primary_seed_mean_oof" if model in learned_models else "deterministic_reference",
                    "task": task,
                    "model": model,
                    "seed": "mean_of_5" if model in learned_models else "not_applicable",
                    **metrics,
                    "scene_macro_auc": boot["point_estimate"],
                    "scene_bootstrap_ci95_low": boot["ci95_low"],
                    "scene_bootstrap_ci95_high": boot["ci95_high"],
                    "paired_gap_point_estimate": gap_summary["paired_gap"][model]["point_estimate"],
                    "paired_gap_ci95_low": gap_summary["paired_gap"][model]["ci95_low"],
                    "paired_gap_ci95_high": gap_summary["paired_gap"][model]["ci95_high"],
                    **profiles[(task, model)],
                    "evidence_role": (
                        "retrospective_nested_scene_diagnostic"
                        if model in learned_models
                        else (
                            "adaptively_viewed_legacy_reference"
                            if model == "stage23c_ranker_legacy"
                            else "deterministic_prewriteback_reference"
                        )
                    ),
                }
            )
    return rows


def write_oof_scores(
    path: Path,
    frame: pd.DataFrame,
    oof: dict[tuple[str, str, int], np.ndarray],
    mean_scores: dict[tuple[str, str], np.ndarray],
    learned_models: list[str],
    fixed_models: list[str],
    seeds: tuple[int, ...],
) -> None:
    output = frame[
        [
            "candidate_id",
            "sample_token",
            "scene_name",
            "outer_fold",
            "source",
            "final_label",
            "weather_stratum",
            "lighting_stratum",
            "magnitude_stratum",
        ]
    ].copy()
    for task in TASKS:
        for model in learned_models:
            stack = np.stack([oof[(task, model, seed)] for seed in seeds], axis=0)
            output[f"{task}__{model}__mean"] = stack.mean(axis=0)
            output[f"{task}__{model}__std"] = stack.std(axis=0)
        for model in fixed_models:
            output[f"{task}__{model}"] = mean_scores[(task, model)]
    atomic_replace(
        path,
        lambda temporary: output.to_csv(
            temporary,
            index=False,
            lineterminator="\n",
            float_format="%.8g",
        ),
    )


def build_markdown(report: dict[str, Any], model_rows: list[dict[str, Any]], topk_rows: list[dict[str, Any]]) -> str:
    primary = [row for row in model_rows if row["level"] == "primary_seed_mean_oof"]
    active_models = [model for model in LEARNED_MODELS if any(row["model"] == model for row in primary)]
    by_model = {model: {} for model in active_models}
    for row in primary:
        by_model[row["model"]][row["task"]] = row
    top500 = {
        (row["task"], row["model"]): row
        for row in topk_rows
        if row["top_k"] == 500
    }
    night_min = report["strata_summary"]["night_risk_auc_min"]
    night_max = report["strata_summary"]["night_risk_auc_max"]
    night_range = f"{night_min:.4f}–{night_max:.4f}" if night_min is not None and night_max is not None else "not available in this run"
    tie_lines = []
    for model in active_models:
        row = top500[("beneficial_vs_no_risk", model)]
        if int(row["cutoff_tie_rows"]) > 1:
            tie_lines.append(
                f"- {model} utility top-500 cuts through a {int(row['cutoff_tie_rows']):,}-row "
                f"equal-score block ({int(row['cutoff_tie_beneficial'])}/"
                f"{int(row['cutoff_tie_harmful'])}/{int(row['cutoff_tie_no_risk_change'])} B/H/N); "
                "the reported top-500 uses candidate-ID ascending as the frozen secondary key."
            )
    boundary_result = (
        "The leakage-repaired result supports a bounded empirical "
        "observability asymmetry"
        if report["decision"]["observability_gap_pass"]
        else "The leakage-repaired result does not support the previously "
        "reported observability-gap claim"
    )
    lines = [
        "# AAAI-P3 Leakage-Repaired Scene-Grouped Observability Report",
        "",
        f"Generated: {report['generated_at_utc']}.",
        "",
        "## Decision",
        "",
        report["main_conclusion"],
        "",
        "This is a retrospective scene-grouped out-of-fold audit. It is not an untouched confirmation experiment and it does not define an executable selector.",
        "",
        "## Multi-model result",
        "",
        "| Model | Harm-vs-safe pooled AUC | Scene AUC [95% CI] | Benefit-vs-no-risk pooled AUC | Scene AUC [95% CI] | Utility top-500 B/H/N | Utility clean prefix |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in active_models:
        risk = by_model[model]["harmful_vs_safe"]
        utility = by_model[model]["beneficial_vs_no_risk"]
        top = top500[("beneficial_vs_no_risk", model)]
        lines.append(
            f"| {model} | {risk['roc_auc']:.4f} | {risk['scene_macro_auc']:.4f} "
            f"[{risk['scene_bootstrap_ci95_low']:.4f}, {risk['scene_bootstrap_ci95_high']:.4f}] | "
            f"{utility['roc_auc']:.4f} | {utility['scene_macro_auc']:.4f} "
            f"[{utility['scene_bootstrap_ci95_low']:.4f}, {utility['scene_bootstrap_ci95_high']:.4f}] | "
            f"{top['beneficial']}/{top['harmful']}/{top['no_risk_change']} | "
            f"{int(utility['beneficial_only_prefix'])} |"
        )
    lines.extend(
        [
            "",
            "## Gate interpretation",
            "",
            f"- Learned families with risk AUC above utility AUC: {report['decision']['learned_families_with_positive_direction']} / {report['decision']['learned_families_completed']}.",
            f"- Best risk familywise scene-bootstrap lower bound: {report['decision']['best_risk_familywise_ci95_low']:.4f}.",
            f"- Strongest utility familywise scene-bootstrap upper bound: {report['decision']['strongest_utility_familywise_ci95_high']:.4f}.",
            f"- Best utility beneficial-only prefix: {report['decision']['best_utility_beneficial_only_prefix']}.",
            "- No-risk is the main utility top-500 contaminant: "
            f"{str(report['decision']['no_risk_is_main_utility_contaminant']).lower()}.",
            f"- Learned model/stratum comparisons preserving the risk-over-utility direction: {report['strata_summary']['learned_model_level_positive_direction_checks']} / {report['strata_summary']['learned_model_level_direction_checks']}.",
            f"- Description-derived night/dark harmful-vs-safe AUC range: {night_range}. This is not measured illumination ground truth.",
            *tie_lines,
            "",
            "## Boundary",
            "",
            f"{boundary_result} on the observed nuScenes scenes, the frozen "
            "rank0 common-input pool, and the corrected 43-feature model menu. "
            "It does not support information-theoretic impossibility, failure "
            "of all learning methods, deployment safety, or external "
            "generalization.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    smoke = bool(args.smoke)
    frame, features, numeric, categorical, feature_rows = load_frame(smoke)
    scene_metadata = add_scene_metadata(frame, required=not smoke)
    magnitude = add_magnitude_strata(frame)
    outer_folds = 2 if smoke else OUTER_FOLDS
    fold_rows = assign_folds(frame, outer_folds)
    x = prepare_feature_frame(frame, numeric, categorical)
    learned_models = ["logistic", "linear_margin"] if smoke else list(LEARNED_MODELS)
    seeds = (SEEDS[0],) if smoke else SEEDS
    bootstrap_replicates = 100 if smoke else BOOTSTRAP_REPLICATES

    oof, hyper_rows, fold_metric_rows = run_learned_models(
        frame,
        x,
        numeric,
        categorical,
        learned_models,
        seeds,
        outer_folds,
        args.checkpoint_dir.resolve() if args.checkpoint_dir is not None else None,
        None,
        args.fit_jobs,
    )
    mean_scores = aggregate_scores(oof, learned_models, seeds)
    fixed = fixed_scores(frame)
    mean_scores.update(fixed)
    fixed_models = list(FIXED_MODELS)
    all_models = learned_models + fixed_models

    scene_rows, scene_maps = per_scene_metrics(frame, mean_scores, all_models)
    bootstrap_rows, bootstrap_summary_rows, gap_summary = bootstrap_scene_metrics(
        scene_maps,
        all_models,
        learned_models,
        bootstrap_replicates,
    )
    loso_rows = loso_influence(scene_maps, all_models)
    topk_rows, coverage_rows, profiles = ranking_tables(frame, mean_scores, all_models)
    strata_rows = stratified_metrics(frame, mean_scores, all_models)
    model_rows = model_metric_rows(
        frame,
        oof,
        mean_scores,
        learned_models,
        fixed_models,
        seeds,
        bootstrap_summary_rows,
        gap_summary,
        profiles,
    )

    primary_rows = [row for row in model_rows if row["level"] == "primary_seed_mean_oof"]
    primary_by_key = {(row["task"], row["model"]): row for row in primary_rows}
    positive_direction = sum(
        primary_by_key[("harmful_vs_safe", model)]["scene_macro_auc"]
        > primary_by_key[("beneficial_vs_no_risk", model)]["scene_macro_auc"]
        for model in learned_models
    )
    familywise_risk = gap_summary["familywise"]["harmful_vs_safe"]
    familywise_utility = gap_summary["familywise"]["beneficial_vs_no_risk"]
    utility_rows = [primary_by_key[("beneficial_vs_no_risk", model)] for model in learned_models]
    best_prefix = max(int(row["beneficial_only_prefix"]) for row in utility_rows)
    utility_top500 = {
        row["model"]: row
        for row in topk_rows
        if row["task"] == "beneficial_vs_no_risk" and row["top_k"] == 500 and row["model"] in learned_models
    }
    no_risk_main = all(
        row["no_risk_change"] > max(row["beneficial"], row["harmful"])
        and (
            row["cutoff_tie_rows"] == 1
            or row["cutoff_tie_no_risk_change"]
            > max(row["cutoff_tie_beneficial"], row["cutoff_tie_harmful"])
        )
        for row in utility_top500.values()
    )
    completed = len(learned_models) >= (2 if smoke else 3)
    claim_pass = (
        positive_direction >= (2 if smoke else 3)
        and float(familywise_risk["ci95_low"]) > 0.90
        and float(familywise_utility["ci95_high"]) < 0.80
        and best_prefix == 0
        and no_risk_main
        and completed
    )

    method_route = {
        "evaluated": False,
        "all_conditions_pass": False,
        "reason": (
            "The historical Stage23-C comparison consumed coverage_category, "
            "which is label-derived. Its benefit-rate and clean-prefix anchors "
            "are invalid and cannot define a corrective method-route gate."
        ),
    }

    learned_strata = [row for row in strata_rows if row["model"] in learned_models]
    direction_checks: list[bool] = []
    for stratum in ("source", "weather_description", "lighting_description", "update_magnitude"):
        levels = sorted({row["level"] for row in learned_strata if row["stratum"] == stratum})
        for model in learned_models:
            for level in levels:
                risk = next(
                    row
                    for row in learned_strata
                    if row["stratum"] == stratum
                    and row["level"] == level
                    and row["model"] == model
                    and row["task"] == "harmful_vs_safe"
                )
                utility = next(
                    row
                    for row in learned_strata
                    if row["stratum"] == stratum
                    and row["level"] == level
                    and row["model"] == model
                    and row["task"] == "beneficial_vs_no_risk"
                )
                direction_checks.append(float(risk["roc_auc"]) > float(utility["roc_auc"]))
    night_risk_rows = [
        row
        for row in learned_strata
        if row["stratum"] == "lighting_description"
        and row["level"] == "night_or_dark_mentioned"
        and row["task"] == "harmful_vs_safe"
    ]
    night_utility_rows = [
        row
        for row in learned_strata
        if row["stratum"] == "lighting_description"
        and row["level"] == "night_or_dark_mentioned"
        and row["task"] == "beneficial_vs_no_risk"
    ]
    strata_summary = {
        "learned_model_level_direction_checks": len(direction_checks),
        "learned_model_level_positive_direction_checks": sum(direction_checks),
        "all_reported_strata_preserve_direction": all(direction_checks),
        "night_risk_auc_min": min((float(row["roc_auc"]) for row in night_risk_rows), default=None),
        "night_risk_auc_max": max((float(row["roc_auc"]) for row in night_risk_rows), default=None),
        "night_utility_auc_min": min((float(row["roc_auc"]) for row in night_utility_rows), default=None),
        "night_utility_auc_max": max((float(row["roc_auc"]) for row in night_utility_rows), default=None),
        "caveat": (
            (
                "All reported learned model/stratum comparisons preserve the "
                "risk-over-utility direction. "
            )
            if all(direction_checks)
            else (
                f"{sum(direction_checks)} of {len(direction_checks)} reported "
                "learned model/stratum comparisons preserve the "
                "risk-over-utility direction, so the direction is not "
                "condition-invariant. "
            )
        )
        + (
            "The night/dark stratum is description-derived rather than measured "
            "illumination ground truth."
        ),
    }

    learned_risk_scene = [
        float(primary_by_key[("harmful_vs_safe", model)]["scene_macro_auc"])
        for model in learned_models
    ]
    learned_utility_scene = [
        float(primary_by_key[("beneficial_vs_no_risk", model)]["scene_macro_auc"])
        for model in learned_models
    ]
    learned_gap = [
        float(gap_summary["paired_gap"][model]["point_estimate"])
        for model in learned_models
    ]

    report = {
        "schema_version": "calibguard.aaai27.p3_scene_observability.v3",
        "phase": "P3_scene_grouped_observability_leakage_repaired",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ready": True,
        "smoke": smoke,
        "result_level": (
            "SmokeOnly"
            if smoke
            else (
                "RetrospectiveObservabilityGapSupportedWithNightStratumCaveat"
                if claim_pass
                else "RetrospectiveWeakTaskDifferencePredeclaredGateFailed"
            )
        ),
        "main_conclusion": (
            "Across the predeclared learned families, scene-grouped out-of-fold evidence supports a retrospective risk-utility observability asymmetry; harmful-risk identification is weaker in descriptions mentioning night or dark conditions."
            if claim_pass
            else (
                "After excluding the target-derived feature, all four learned "
                "families retain only a modest task-specific scene-macro AUC "
                f"difference ({min(learned_gap):.3f}--{max(learned_gap):.3f}); "
                f"risk AUC is {min(learned_risk_scene):.3f}--"
                f"{max(learned_risk_scene):.3f} and utility AUC is "
                f"{min(learned_utility_scene):.3f}--"
                f"{max(learned_utility_scene):.3f}. The predeclared "
                "observability gate fails, so the previous large-gap claim is "
                "not supported."
            )
        ),
        "scope": {
            "rows": len(frame),
            "samples": int(frame["sample_token"].nunique()),
            "scenes": int(frame["scene_name"].nunique()),
            "sources": sorted(frame["source"].unique()),
            "labels": frame["final_label"].value_counts().to_dict(),
            "input": rel(INPUT),
            "input_sha256": sha256_file(INPUT),
            "feature_count": len(features),
            "numeric_feature_count": len(numeric),
            "categorical_feature_count": len(categorical),
            "feature_schema_sha256": feature_schema_sha256(features, numeric, categorical),
            "outer_folds": outer_folds,
            "inner_groups": INNER_GROUPS,
            "seeds": list(seeds),
            "bootstrap_replicates": bootstrap_replicates,
            "fit_jobs": args.fit_jobs,
        },
        "scene_metadata": scene_metadata,
        "magnitude_strata": magnitude,
        "strata_summary": strata_summary,
        "decision": {
            "observability_gap_pass": claim_pass,
            "learned_families_completed": len(learned_models),
            "learned_families_with_positive_direction": positive_direction,
            "best_risk_familywise_ci95_low": familywise_risk["ci95_low"],
            "strongest_utility_familywise_ci95_high": familywise_utility["ci95_high"],
            "best_utility_beneficial_only_prefix": best_prefix,
            "no_risk_is_main_utility_contaminant": no_risk_main,
            "utility_top500_ties": {
                model: {
                    "cutoff_score": row["cutoff_score"],
                    "strictly_better_rows": row["strictly_better_rows"],
                    "cutoff_tie_rows": row["cutoff_tie_rows"],
                    "cutoff_tie_beneficial": row["cutoff_tie_beneficial"],
                    "cutoff_tie_harmful": row["cutoff_tie_harmful"],
                    "cutoff_tie_no_risk_change": row["cutoff_tie_no_risk_change"],
                }
                for model, row in utility_top500.items()
            },
            "paired_gap": gap_summary["paired_gap"],
        },
        "method_route_exception": method_route,
        "integrity": {
            "policy_changed": False,
            "threshold_selected_for_policy": False,
            "new_accepts": 0,
            "ruda_authorized": False,
            "labels_used_for_policy_execution": False,
            "old_policy_actions_used_as_features": False,
            "scene_identity_used_as_feature": False,
            "legacy_ranker_used_for_primary_gate": False,
            "untouched_confirmation_claimed": False,
            "feature_leakage_keys": find_forbidden_prewriteback_keys(
                {column: "" for column in features}
            ),
            "known_label_derived_columns_excluded": ["coverage_category"],
            "linear_margin_score": "raw_decision_function",
            "mlp_internal_row_validation": False,
            "mlp_parallel_fit_jobs": args.fit_jobs,
            "mlp_native_threads_per_parallel_fit": (
                1 if args.fit_jobs > 1 else None
            ),
            "parallelized_model_families": (
                ["gradient_boosted", "small_mlp"]
                if args.fit_jobs > 1
                else []
            ),
            "ranking_tie_break": "score_then_candidate_id_ascending",
            "prefix_definition": "complete_score_blocks_only",
        },
        "provenance": {
            **runtime_provenance(),
            "publish_mode": "canonical_explicit" if args.publish_canonical else "staged",
            "checkpoint_dir": (
                rel(args.checkpoint_dir)
                if args.checkpoint_dir is not None
                else None
            ),
            "inputs": {
                rel(INPUT): sha256_file(INPUT),
                rel(PROTOCOL): sha256_file(PROTOCOL),
                rel(SCENE_META): sha256_file(SCENE_META) if SCENE_META.exists() else None,
            },
        },
        "boundary": (
            "systematic retrospective scene-grouped OOF audit on observed nuScenes scenes; "
            "not untouched confirmation, deployment safety, impossibility, or external generalization"
        ),
    }

    canonical_paths = {
        "report": REPORT,
        "features": FEATURE_MANIFEST,
        "folds": FOLD_MANIFEST,
        "hyper": HYPERPARAMETERS,
        "fold_metrics": FOLD_METRICS,
        "model_metrics": MODEL_METRICS,
        "scene_metrics": SCENE_METRICS,
        "bootstrap_raw": BOOTSTRAP_RAW,
        "bootstrap_summary": BOOTSTRAP_SUMMARY,
        "loso": LOSO,
        "topk": TOPK,
        "coverage": COVERAGE,
        "strata": STRATA,
        "oof": OOF_SCORES,
        "markdown": REPORT_MD,
    }
    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
        public_paths = {
            "report": output_dir / "aaai_p3_observability_report.json",
            "features": output_dir / "aaai_p3_feature_manifest.csv",
            "folds": output_dir / "aaai_p3_fold_manifest.csv",
            "hyper": output_dir / "aaai_p3_hyperparameter_selection.csv",
            "fold_metrics": output_dir / "aaai_p3_fold_metrics.csv",
            "model_metrics": output_dir / "aaai_p3_model_metrics.csv",
            "scene_metrics": output_dir / "aaai_p3_scene_metrics.csv",
            "bootstrap_raw": output_dir / "aaai_p3_scene_bootstrap.csv",
            "bootstrap_summary": output_dir / "aaai_p3_bootstrap_summary.csv",
            "loso": output_dir / "aaai_p3_loso_influence.csv",
            "topk": output_dir / "aaai_p3_topk_composition.csv",
            "coverage": output_dir / "aaai_p3_coverage_curve.csv",
            "strata": output_dir / "aaai_p3_stratified_metrics.csv",
            "oof": output_dir / "aaai_p3_oof_scores.csv",
            "markdown": output_dir / "aaai_p3_observability_report.md",
        }
        paths = public_paths
    else:
        public_paths = canonical_paths
        staging_dir = Path(tempfile.mkdtemp(prefix=".aaai_p3_publish.", dir=OUTPUTS))
        paths = {
            name: staging_dir / f"{name}__{path.name}"
            for name, path in canonical_paths.items()
        }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    report["outputs"] = {name: rel(path) for name, path in public_paths.items()}
    write_csv(paths["features"], feature_rows)
    write_csv(paths["folds"], fold_rows)
    write_csv(paths["hyper"], hyper_rows)
    write_csv(paths["fold_metrics"], fold_metric_rows)
    write_csv(paths["model_metrics"], model_rows)
    write_csv(paths["scene_metrics"], scene_rows)
    write_csv(paths["bootstrap_raw"], bootstrap_rows)
    write_csv(paths["bootstrap_summary"], bootstrap_summary_rows)
    write_csv(paths["loso"], loso_rows)
    write_csv(paths["topk"], topk_rows)
    write_csv(paths["coverage"], coverage_rows)
    write_csv(paths["strata"], strata_rows)
    write_oof_scores(paths["oof"], frame, oof, mean_scores, learned_models, fixed_models, seeds)
    write_text(paths["markdown"], build_markdown(report, model_rows, topk_rows))
    report["provenance"]["output_sha256"] = {
        name: sha256_file(path)
        for name, path in paths.items()
        if name != "report"
    }
    write_json(paths["report"], report)
    if args.publish_canonical:
        publish_staged_family(paths, canonical_paths)
        staging_dir.rmdir()
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "smoke": smoke,
                "result_level": report["result_level"],
                "decision": report["decision"],
                "method_route_exception": report["method_route_exception"],
                "report": rel(public_paths["report"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
