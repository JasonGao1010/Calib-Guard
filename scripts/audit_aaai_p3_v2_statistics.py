#!/usr/bin/env python3
"""Strengthen the AAAI-P3 statistics without changing the frozen P3 artifacts.

This post-hoc audit consumes the frozen scene-grouped OOF score table.  It
recomputes pooled ROC-AUC and average precision under a scene-cluster bootstrap,
reports prevalence-normalized AP, evaluates source and lighting strata, and
replaces candidate-row top-k summaries with sample-constrained and tie-aware
summaries.

The script is deliberately incapable of writing the legacy ``outputs/aaai_p3_*``
locations.  An explicit, distinct ``--output-dir`` is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_aaai_p3_scene_observability as p3  # noqa: E402


DEFAULT_OOF = ROOT / "outputs" / "aaai_p3_oof_scores.csv"
DEFAULT_FEATURE_MANIFEST = ROOT / "outputs" / "aaai_p3_feature_manifest.csv"
DEFAULT_FOLD_MANIFEST = ROOT / "outputs" / "aaai_p3_fold_manifest.csv"
DEFAULT_REPORT = ROOT / "outputs" / "aaai_p3_observability_report.json"
DEFAULT_MODEL_METRICS = ROOT / "outputs" / "aaai_p3_model_metrics.csv"
CANONICAL_OOF_SHA256 = "a57d9c3d31cf6baad80cc332dc57321f3cc2fb069a74b6d479bd2f7f443a8b64"
CANONICAL_FEATURE_MANIFEST_SHA256 = "ecb52cbf9329ea542558581bcf315ca960c517bbcaccf1edf1133ca23b34091d"
CANONICAL_FOLD_MANIFEST_SHA256 = "5f4675b01ee8d9bb4552faead22b58fe7b18960faf9ba55a80ffe9607473fed4"
CANONICAL_REPORT_SHA256 = "fc4d74cafcaf81ca735f1e55fc0707f3820de9a5233c097db7ba71ffa685942f"
CANONICAL_MODEL_METRICS_SHA256 = "a6a7ef31e0fd4a7403dfc931882715e8cd59de81c18cbb4383aaffe2aca627b1"
LEARNED_MODELS = ("logistic", "linear_margin", "gradient_boosted", "small_mlp")
REFERENCE_MODELS = ("rule_projection_fixed", "geometry_fixed")
TASKS = ("harmful_vs_safe", "beneficial_vs_no_risk")
TOP_KS = (50, 100, 200, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("AAAI-P3-v2 clustered statistical audit")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_FEATURE_MANIFEST)
    parser.add_argument("--fold-manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    parser.add_argument("--legacy-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--legacy-model-metrics", type=Path, default=DEFAULT_MODEL_METRICS)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--stratum-bootstrap-replicates", type=int, default=1000)
    parser.add_argument(
        "--validation-run",
        action="store_true",
        help="Mark reduced-bootstrap output as validation-only rather than paper-final",
    )
    parser.add_argument(
        "--reuse-existing-bootstrap",
        action="store_true",
        help="Reuse already written main/stratum metric and raw-bootstrap tables, then refresh derived audits",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    legacy_parent = (ROOT / "outputs").resolve()
    if output_dir == legacy_parent:
        parser.error("--output-dir must be a dedicated subdirectory, not outputs/")
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")
    if args.stratum_bootstrap_replicates < 100:
        parser.error("--stratum-bootstrap-replicates must be at least 100")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_replace(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        writer(temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    atomic_replace(
        path,
        lambda temporary: frame.to_csv(
            temporary,
            index=False,
            lineterminator="\n",
            float_format="%.10g",
        ),
    )


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n"
    atomic_replace(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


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


def validate_inputs(args: argparse.Namespace) -> dict[str, str]:
    expected = {
        args.oof.resolve(): CANONICAL_OOF_SHA256,
        args.feature_manifest.resolve(): CANONICAL_FEATURE_MANIFEST_SHA256,
        args.fold_manifest.resolve(): CANONICAL_FOLD_MANIFEST_SHA256,
        args.legacy_report.resolve(): CANONICAL_REPORT_SHA256,
        args.legacy_model_metrics.resolve(): CANONICAL_MODEL_METRICS_SHA256,
    }
    observed: dict[str, str] = {}
    for path, expected_hash in expected.items():
        if not path.exists():
            raise RuntimeError(f"required frozen P3 input is missing: {path}")
        digest = sha256_file(path)
        observed[p3.rel(path)] = digest
        if digest != expected_hash:
            raise RuntimeError(
                f"frozen P3 input changed: {path}; observed={digest}, expected={expected_hash}"
            )
    manifest = pd.read_csv(args.feature_manifest)
    features = manifest["feature"].astype(str).tolist()
    feature_types = manifest["feature_type"].astype(str).tolist()
    numeric = [feature for feature, kind in zip(features, feature_types, strict=True) if kind == "numeric"]
    categorical = [
        feature for feature, kind in zip(features, feature_types, strict=True) if kind == "categorical"
    ]
    schema_hash = p3.feature_schema_sha256(features, numeric, categorical)
    if tuple(features) != p3.FROZEN_FEATURES or schema_hash != p3.FROZEN_FEATURE_SCHEMA_SHA256:
        raise RuntimeError("legacy P3 feature manifest does not match the exact frozen feature schema")
    source_report = json.loads(args.legacy_report.read_text(encoding="utf-8"))
    if (
        source_report.get("schema_version")
        != "calibguard.aaai27.p3_scene_observability.v3"
        or source_report.get("scope", {}).get("feature_schema_sha256")
        != p3.FROZEN_FEATURE_SCHEMA_SHA256
        or source_report.get("integrity", {}).get(
            "known_label_derived_columns_excluded"
        )
        != ["coverage_category"]
    ):
        raise RuntimeError("source P3 report is not the leakage-repaired v3 audit")
    return observed


def load_and_validate_oof(path: Path, fold_manifest: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    required = {
        "candidate_id",
        "sample_token",
        "scene_name",
        "outer_fold",
        "source",
        "final_label",
        "lighting_stratum",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"OOF table is missing required columns: {missing}")
    if len(frame) != 68298:
        raise RuntimeError(f"OOF row count changed: {len(frame)}")
    if frame["candidate_id"].nunique() != len(frame):
        raise RuntimeError("candidate_id is not unique")
    if frame["sample_token"].nunique() != 34149 or frame["scene_name"].nunique() != 850:
        raise RuntimeError("OOF sample/scene scope changed")
    if set(frame["final_label"]) != set(p3.LABELS):
        raise RuntimeError("OOF labels changed")
    per_sample = frame.groupby("sample_token").agg(
        rows=("candidate_id", "size"),
        scenes=("scene_name", "nunique"),
        sources=("source", "nunique"),
        folds=("outer_fold", "nunique"),
    )
    if not (
        per_sample["rows"].eq(2).all()
        and per_sample["scenes"].eq(1).all()
        and per_sample["sources"].eq(2).all()
        and per_sample["folds"].eq(1).all()
    ):
        raise RuntimeError("OOF sample pairing/fold integrity failed")
    per_scene_folds = frame.groupby("scene_name")["outer_fold"].nunique()
    if not per_scene_folds.eq(1).all():
        raise RuntimeError("a scene appears in multiple outer folds")
    folds = pd.read_csv(fold_manifest)
    expected_fold = folds.set_index("scene_name")["outer_fold"].astype(int)
    observed_fold = frame.groupby("scene_name")["outer_fold"].first().astype(int)
    if not observed_fold.sort_index().equals(expected_fold.sort_index()):
        raise RuntimeError("OOF row folds do not match the frozen fold manifest")
    return frame


def task_arrays(frame: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray]:
    labels = frame["final_label"].astype(str)
    if task == "harmful_vs_safe":
        mask = np.ones(len(frame), dtype=bool)
        target = labels.eq("harmful").to_numpy(np.int8, copy=True)
    elif task == "beneficial_vs_no_risk":
        mask = labels.isin({"beneficial", "no_risk_change"}).to_numpy(copy=True)
        target = labels.eq("beneficial").to_numpy(np.int8, copy=True)
    else:
        raise ValueError(task)
    return mask, target


def score_column(task: str, model: str) -> str:
    suffix = "" if model in REFERENCE_MODELS else "__mean"
    return f"{task}__{model}{suffix}"


def point_metrics(y: np.ndarray, scores: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    prevalence = float(np.average(y, weights=weights))
    roc_auc = float(roc_auc_score(y, scores, sample_weight=weights))
    average_precision = float(average_precision_score(y, scores, sample_weight=weights))
    return {
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "positive_prevalence": prevalence,
        "ap_lift_over_prevalence": average_precision / prevalence,
    }


def percentile_interval(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))


def clustered_bootstrap(
    frame: pd.DataFrame,
    task: str,
    model: str,
    replicates: int,
    seed: int,
    *,
    subset: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_mask, target_all = task_arrays(frame, task)
    if subset is not None:
        task_mask &= subset
    selected = frame.loc[task_mask]
    y = target_all[task_mask]
    scores = frame.loc[task_mask, score_column(task, model)].to_numpy(float)
    scenes = sorted(selected["scene_name"].astype(str).unique())
    scene_lookup = {scene: index for index, scene in enumerate(scenes)}
    scene_codes = selected["scene_name"].map(scene_lookup).to_numpy(int)
    point = point_metrics(y, scores)
    rng = np.random.default_rng(seed)
    raw: list[dict[str, Any]] = []
    distributions = {
        "roc_auc": [],
        "average_precision": [],
        "positive_prevalence": [],
        "ap_lift_over_prevalence": [],
    }
    valid_replicates = 0
    for replicate in range(replicates):
        sampled = rng.integers(0, len(scenes), size=len(scenes))
        scene_weights = np.bincount(sampled, minlength=len(scenes))
        weights = scene_weights[scene_codes]
        if float(np.dot(weights, y)) == 0 or float(np.dot(weights, 1 - y)) == 0:
            continue
        metrics = point_metrics(y, scores, weights)
        valid_replicates += 1
        for statistic, value in metrics.items():
            distributions[statistic].append(value)
            raw.append(
                {
                    "replicate": replicate,
                    "task": task,
                    "model": model,
                    "statistic": statistic,
                    "value": value,
                    "sampled_scene_clusters": len(scenes),
                }
            )
    if valid_replicates < math.ceil(replicates * 0.99):
        raise RuntimeError(
            f"too many invalid clustered bootstrap replicates for {task}/{model}: "
            f"{valid_replicates}/{replicates}"
        )
    summary: dict[str, Any] = {
        "task": task,
        "model": model,
        "rows": int(task_mask.sum()),
        "scenes": len(scenes),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
        "bootstrap_replicates_requested": replicates,
        "bootstrap_replicates_valid": valid_replicates,
        "cluster_unit": "scene_name",
        **point,
    }
    for statistic, values in distributions.items():
        low, high = percentile_interval(values)
        summary[f"{statistic}_ci95_low"] = low
        summary[f"{statistic}_ci95_high"] = high
    return summary, raw


def paired_gap_bootstrap(
    frame: pd.DataFrame,
    model: str,
    replicates: int,
    seed: int,
    *,
    subset: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if subset is None:
        subset = np.ones(len(frame), dtype=bool)
    else:
        subset = np.asarray(subset, dtype=bool)
    scenes = sorted(frame.loc[subset, "scene_name"].astype(str).unique())
    scene_lookup = {scene: index for index, scene in enumerate(scenes)}
    scene_codes_all = frame["scene_name"].map(scene_lookup).fillna(-1).to_numpy(int)
    risk_mask, risk_y_all = task_arrays(frame, "harmful_vs_safe")
    utility_mask, utility_y_all = task_arrays(frame, "beneficial_vs_no_risk")
    risk_mask &= subset
    utility_mask &= subset
    risk_y = risk_y_all[risk_mask]
    utility_y = utility_y_all[utility_mask]
    risk_scores = frame.loc[risk_mask, score_column("harmful_vs_safe", model)].to_numpy(float)
    utility_scores = frame.loc[
        utility_mask, score_column("beneficial_vs_no_risk", model)
    ].to_numpy(float)
    risk_scene_codes = scene_codes_all[risk_mask]
    utility_scene_codes = scene_codes_all[utility_mask]
    risk_point = float(roc_auc_score(risk_y, risk_scores))
    utility_point = float(roc_auc_score(utility_y, utility_scores))
    rng = np.random.default_rng(seed)
    auc_gaps: list[float] = []
    ap_lift_gaps: list[float] = []
    raw: list[dict[str, Any]] = []
    for replicate in range(replicates):
        sampled = rng.integers(0, len(scenes), size=len(scenes))
        scene_weights = np.bincount(sampled, minlength=len(scenes))
        risk = point_metrics(risk_y, risk_scores, scene_weights[risk_scene_codes])
        utility = point_metrics(utility_y, utility_scores, scene_weights[utility_scene_codes])
        auc_gap = risk["roc_auc"] - utility["roc_auc"]
        ap_lift_gap = risk["ap_lift_over_prevalence"] - utility["ap_lift_over_prevalence"]
        auc_gaps.append(auc_gap)
        ap_lift_gaps.append(ap_lift_gap)
        raw.extend(
            [
                {
                    "replicate": replicate,
                    "task": "harmful_minus_utility",
                    "model": model,
                    "statistic": "paired_pooled_roc_auc_gap",
                    "value": auc_gap,
                    "sampled_scene_clusters": len(scenes),
                },
                {
                    "replicate": replicate,
                    "task": "harmful_minus_utility",
                    "model": model,
                    "statistic": "paired_ap_lift_gap",
                    "value": ap_lift_gap,
                    "sampled_scene_clusters": len(scenes),
                },
            ]
        )
    auc_low, auc_high = percentile_interval(auc_gaps)
    lift_low, lift_high = percentile_interval(ap_lift_gaps)
    return (
        {
            "model": model,
            "stratum": "all",
            "level": "all",
            "scenes": len(scenes),
            "paired_pooled_roc_auc_gap": risk_point - utility_point,
            "paired_pooled_roc_auc_gap_ci95_low": auc_low,
            "paired_pooled_roc_auc_gap_ci95_high": auc_high,
            "paired_ap_lift_gap_ci95_low": lift_low,
            "paired_ap_lift_gap_ci95_high": lift_high,
            "bootstrap_replicates": replicates,
            "cluster_unit": "scene_name",
        },
        raw,
    )


def common_no_risk_gap_bootstrap(
    frame: pd.DataFrame,
    model: str,
    replicates: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare harm and benefit rankings against the same no-risk negative class.

    The two positive classes remain scientifically different, so this is a
    sensitivity comparison rather than a common binary estimand.  It removes
    the asymmetry where beneficial rows are included in the primary harm task's
    negative class but harmful rows are excluded from the utility task.
    """

    labels = frame["final_label"].astype(str)
    risk_mask = labels.isin({"harmful", "no_risk_change"}).to_numpy(copy=True)
    utility_mask = labels.isin({"beneficial", "no_risk_change"}).to_numpy(copy=True)
    risk_y = labels.eq("harmful").to_numpy(np.int8, copy=True)[risk_mask]
    utility_y = labels.eq("beneficial").to_numpy(np.int8, copy=True)[utility_mask]
    risk_scores = frame.loc[
        risk_mask, score_column("harmful_vs_safe", model)
    ].to_numpy(float)
    utility_scores = frame.loc[
        utility_mask, score_column("beneficial_vs_no_risk", model)
    ].to_numpy(float)
    scenes = sorted(frame["scene_name"].astype(str).unique())
    scene_lookup = {scene: index for index, scene in enumerate(scenes)}
    scene_codes = frame["scene_name"].map(scene_lookup).to_numpy(int)
    risk_scene_codes = scene_codes[risk_mask]
    utility_scene_codes = scene_codes[utility_mask]
    risk_point = float(roc_auc_score(risk_y, risk_scores))
    utility_point = float(roc_auc_score(utility_y, utility_scores))

    rng = np.random.default_rng(seed)
    gaps: list[float] = []
    raw: list[dict[str, Any]] = []
    for replicate in range(replicates):
        sampled = rng.integers(0, len(scenes), size=len(scenes))
        scene_weights = np.bincount(sampled, minlength=len(scenes))
        risk_auc = float(
            roc_auc_score(
                risk_y,
                risk_scores,
                sample_weight=scene_weights[risk_scene_codes],
            )
        )
        utility_auc = float(
            roc_auc_score(
                utility_y,
                utility_scores,
                sample_weight=scene_weights[utility_scene_codes],
            )
        )
        gap = risk_auc - utility_auc
        gaps.append(gap)
        raw.append(
            {
                "replicate": replicate,
                "task": "harmful_vs_no_risk_minus_beneficial_vs_no_risk",
                "model": model,
                "statistic": "paired_common_no_risk_roc_auc_gap",
                "value": gap,
                "sampled_scene_clusters": len(scenes),
            }
        )
    low, high = percentile_interval(gaps)
    return (
        {
            "model": model,
            "harmful_positive_rows": int(risk_y.sum()),
            "beneficial_positive_rows": int(utility_y.sum()),
            "shared_no_risk_negative_rows": int(labels.eq("no_risk_change").sum()),
            "scenes": len(scenes),
            "harmful_vs_no_risk_roc_auc": risk_point,
            "beneficial_vs_no_risk_roc_auc": utility_point,
            "paired_common_no_risk_roc_auc_gap": risk_point - utility_point,
            "paired_common_no_risk_roc_auc_gap_ci95_low": low,
            "paired_common_no_risk_roc_auc_gap_ci95_high": high,
            "bootstrap_replicates": replicates,
            "cluster_unit": "scene_name",
            "interpretation": (
                "sensitivity comparison with a shared no-risk negative class; "
                "the harmful and beneficial positive classes remain different"
            ),
        },
        raw,
    )


def label_counts(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts()
    return {label: int(counts.get(label, 0)) for label in p3.LABELS}


def tie_aware_topk(
    pool: pd.DataFrame,
    scores: np.ndarray,
    task: str,
    model: str,
    top_k: int,
    pool_name: str,
) -> dict[str, Any]:
    ascending = task == "harmful_vs_safe"
    candidate_ids = pool["candidate_id"].astype(str).to_numpy()
    order = p3.stable_score_order(scores, candidate_ids, ascending=ascending)
    selected = pool.iloc[order[:top_k]]
    selected_counts = label_counts(selected["final_label"])
    cutoff = float(scores[order[top_k - 1]])
    strict_mask = scores < cutoff if ascending else scores > cutoff
    tie_mask = scores == cutoff
    strict_counts = label_counts(pool.loc[strict_mask, "final_label"])
    tie_counts = label_counts(pool.loc[tie_mask, "final_label"])
    strict_rows = int(strict_mask.sum())
    tie_rows = int(tie_mask.sum())
    remaining = top_k - strict_rows
    row: dict[str, Any] = {
        "pool": pool_name,
        "task": task,
        "model": model,
        "top_k": top_k,
        "pool_rows": len(pool),
        **selected_counts,
        "benefit_rate": selected_counts["beneficial"] / top_k,
        "harm_rate": selected_counts["harmful"] / top_k,
        "no_risk_rate": selected_counts["no_risk_change"] / top_k,
        "cutoff_score": cutoff,
        "strictly_better_rows": strict_rows,
        "cutoff_tie_rows": tie_rows,
        "tie_rows_needed_for_exact_k": remaining,
        "threshold_realizable_exact_k": remaining == tie_rows,
        "deterministic_tie_break": "candidate_id_ascending",
    }
    for label in p3.LABELS:
        label_in_tie = tie_counts[label]
        possible_min = max(0, remaining - (tie_rows - label_in_tie))
        possible_max = min(label_in_tie, remaining)
        row[f"strict_{label}"] = strict_counts[label]
        row[f"tie_{label}"] = label_in_tie
        row[f"exact_k_{label}_min_over_tie_breaks"] = strict_counts[label] + possible_min
        row[f"exact_k_{label}_max_over_tie_breaks"] = strict_counts[label] + possible_max
        row[f"exact_k_{label}_random_tie_expectation"] = (
            strict_counts[label] + remaining * label_in_tie / tie_rows
        )
        row[f"include_full_tie_{label}"] = strict_counts[label] + label_in_tie
    row["include_full_tie_rows"] = strict_rows + tie_rows
    return row


def sample_winner_pool(frame: pd.DataFrame, scores: np.ndarray, task: str) -> tuple[pd.DataFrame, np.ndarray]:
    working = frame[
        ["candidate_id", "sample_token", "scene_name", "source", "final_label"]
    ].copy()
    working["_score"] = scores
    ascending = task == "harmful_vs_safe"
    working = working.sort_values(
        ["sample_token", "_score", "candidate_id"],
        ascending=[True, ascending, True],
        kind="mergesort",
    )
    winners = working.drop_duplicates("sample_token", keep="first").reset_index(drop=True)
    winner_scores = winners.pop("_score").to_numpy(float)
    return winners, winner_scores


def sample_constrained_tie_aware_topk(
    frame: pd.DataFrame,
    scores: np.ndarray,
    task: str,
    model: str,
    top_k: int,
) -> dict[str, Any]:
    """Audit both within-sample winner ties and the global top-k cutoff tie."""

    winners, winner_scores = sample_winner_pool(frame, scores, task)
    if len(winners) != frame["sample_token"].nunique():
        raise RuntimeError("sample-constrained pool does not contain one row per sample")
    row = tie_aware_topk(
        winners,
        winner_scores,
        task,
        model,
        top_k,
        "one_candidate_per_sample",
    )

    working = frame[
        ["candidate_id", "sample_token", "scene_name", "source", "final_label"]
    ].copy()
    working["_score"] = scores
    ascending = task == "harmful_vs_safe"
    sample_best = working.groupby("sample_token")["_score"].transform(
        "min" if ascending else "max"
    )
    options = working.loc[working["_score"].eq(sample_best)].copy()
    option_counts = options.groupby("sample_token").size()
    disagreement = options.groupby("sample_token")["final_label"].nunique().gt(1)

    sample_rows = (
        options.groupby("sample_token", sort=False)
        .agg(_score=("_score", "first"))
        .reset_index()
    )
    for label in p3.LABELS:
        label_options = (
            options.assign(_is_label=options["final_label"].eq(label))
            .groupby("sample_token")["_is_label"]
            .agg(["all", "any"])
        )
        sample_rows = sample_rows.merge(
            label_options.rename(
                columns={
                    "all": f"{label}_forced",
                    "any": f"{label}_possible",
                }
            ).reset_index(),
            on="sample_token",
            how="left",
            validate="one_to_one",
        )

    cutoff = float(row["cutoff_score"])
    strict = sample_rows.loc[
        sample_rows["_score"].lt(cutoff)
        if ascending
        else sample_rows["_score"].gt(cutoff)
    ]
    cutoff_block = sample_rows.loc[sample_rows["_score"].eq(cutoff)]
    remaining = top_k - len(strict)
    if remaining < 0 or remaining > len(cutoff_block):
        raise RuntimeError("invalid two-level sample/cutoff tie accounting")

    row.update(
        {
            "within_sample_tie_samples": int(option_counts.gt(1).sum()),
            "within_sample_ties_with_label_disagreement": int(disagreement.sum()),
            "cutoff_tie_samples_with_multiple_winner_options": int(
                option_counts.reindex(cutoff_block["sample_token"]).fillna(0).gt(1).sum()
            ),
            "two_level_tie_interpretation": (
                "ranges propagate candidate choice among equal best scores within "
                "each sample before selecting samples from the global cutoff block"
            ),
        }
    )
    for label in p3.LABELS:
        forced = f"{label}_forced"
        possible = f"{label}_possible"
        strict_min = int(strict[forced].sum())
        strict_max = int(strict[possible].sum())
        cutoff_forced = sorted(cutoff_block[forced].astype(int).tolist())
        cutoff_possible = sorted(
            cutoff_block[possible].astype(int).tolist(),
            reverse=True,
        )
        row[f"two_level_exact_k_{label}_min"] = strict_min + sum(
            cutoff_forced[:remaining]
        )
        row[f"two_level_exact_k_{label}_max"] = strict_max + sum(
            cutoff_possible[:remaining]
        )
    return row


def build_topk_tables(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for model in LEARNED_MODELS:
            scores = frame[score_column(task, model)].to_numpy(float)
            for top_k in TOP_KS:
                rows.append(tie_aware_topk(frame, scores, task, model, top_k, "candidate_rows"))
            for top_k in TOP_KS:
                rows.append(
                    sample_constrained_tie_aware_topk(
                        frame,
                        scores,
                        task,
                        model,
                        top_k,
                    )
                )
    return pd.DataFrame(rows)


def seed_behavior(frame: pd.DataFrame, legacy_metrics: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for model in LEARNED_MODELS:
            std = frame[f"{task}__{model}__std"].to_numpy(float)
            metric_seeds = legacy_metrics[
                legacy_metrics["level"].eq("seed_pooled_oof")
                & legacy_metrics["task"].eq(task)
                & legacy_metrics["model"].eq(model)
            ]
            if len(metric_seeds) != 5:
                raise RuntimeError(f"expected five legacy seed metric rows for {task}/{model}")
            auc_range = float(metric_seeds["roc_auc"].max() - metric_seeds["roc_auc"].min())
            ap_range = float(metric_seeds["pr_auc"].max() - metric_seeds["pr_auc"].min())
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "rows": len(std),
                    "max_score_std_across_declared_seeds": float(np.max(std)),
                    "mean_score_std_across_declared_seeds": float(np.mean(std)),
                    "all_scores_seed_invariant_with_float32_tolerance_1e_6": bool(
                        np.max(std) <= 1e-6
                    ),
                    "pooled_roc_auc_range_across_seed_fits": auc_range,
                    "pooled_average_precision_range_across_seed_fits": ap_range,
                    "pooled_metrics_seed_invariant_at_1e_12": bool(
                        max(auc_range, ap_range) <= 1e-12
                    ),
                    "primary_estimator": "mean_score_ensemble_over_five_fits",
                    "independent_replications": False,
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    input_hashes = validate_inputs(args)
    frame = load_and_validate_oof(args.oof, args.fold_manifest)
    output_paths = {
        "metrics": args.output_dir / "aaai_p3_v2_clustered_metrics.csv",
        "paired_gaps": args.output_dir / "aaai_p3_v2_paired_gaps.csv",
        "bootstrap_raw": args.output_dir / "aaai_p3_v2_clustered_bootstrap.csv",
        "topk": args.output_dir / "aaai_p3_v2_tie_aware_topk.csv",
        "symmetric_sensitivity": (
            args.output_dir / "aaai_p3_v2_common_no_risk_sensitivity.csv"
        ),
        "reference_metrics": args.output_dir / "aaai_p3_v2_reference_metrics.csv",
        "seed_behavior": args.output_dir / "aaai_p3_v2_seed_behavior.csv",
        "report": args.output_dir / "aaai_p3_v2_statistics_report.json",
    }
    if args.reuse_existing_bootstrap:
        required = (
            output_paths["metrics"],
            output_paths["paired_gaps"],
            output_paths["bootstrap_raw"],
        )
        if any(not path.exists() for path in required):
            raise RuntimeError("--reuse-existing-bootstrap requested but prior artifacts are missing")
        metrics = pd.read_csv(output_paths["metrics"])
        raw = pd.read_csv(output_paths["bootstrap_raw"])
        gaps = pd.read_csv(output_paths["paired_gaps"])
        if "stratum" not in gaps:
            gaps["stratum"] = "all"
            gaps["level"] = "all"
        else:
            main_gap = gaps["stratum"].isna() | gaps["stratum"].eq("all")
            gaps = gaps.loc[main_gap].copy()
            gaps["stratum"] = "all"
            gaps["level"] = "all"
    else:
        metric_rows: list[dict[str, Any]] = []
        raw_rows: list[dict[str, Any]] = []
        gap_rows: list[dict[str, Any]] = []
        for model_index, model in enumerate(LEARNED_MODELS):
            for task_index, task in enumerate(TASKS):
                print(f"[P3-v2] clustered pooled metrics: {task}/{model}", flush=True)
                summary, raw_part = clustered_bootstrap(
                    frame,
                    task,
                    model,
                    args.bootstrap_replicates,
                    20260900 + model_index * 10 + task_index,
                )
                summary.update({"stratum": "all", "level": "all"})
                metric_rows.append(summary)
                raw_rows.extend(raw_part)
            print(f"[P3-v2] paired gap: {model}", flush=True)
            gap, raw_part = paired_gap_bootstrap(
                frame,
                model,
                args.bootstrap_replicates,
                20261000 + model_index,
            )
            gap_rows.append(gap)
            raw_rows.extend(raw_part)

    strata = {
        "source": "source",
        "lighting_description": "lighting_stratum",
    }
    stratum_gap_rows: list[dict[str, Any]] = []
    for stratum_index, (stratum, column) in enumerate(strata.items()):
        for level_index, level in enumerate(sorted(frame[column].astype(str).unique())):
            subset = frame[column].astype(str).eq(level).to_numpy()
            for model_index, model in enumerate(LEARNED_MODELS):
                if not args.reuse_existing_bootstrap:
                    for task_index, task in enumerate(TASKS):
                        print(f"[P3-v2] stratum: {stratum}/{level}/{task}/{model}", flush=True)
                        summary, _ = clustered_bootstrap(
                            frame,
                            task,
                            model,
                            args.stratum_bootstrap_replicates,
                            20261100
                            + stratum_index * 100
                            + level_index * 20
                            + model_index * 2
                            + task_index,
                            subset=subset,
                        )
                        summary.update({"stratum": stratum, "level": level})
                        metric_rows.append(summary)
                print(f"[P3-v2] stratum paired gap: {stratum}/{level}/{model}", flush=True)
                gap, _ = paired_gap_bootstrap(
                    frame,
                    model,
                    args.stratum_bootstrap_replicates,
                    20261500
                    + stratum_index * 100
                    + level_index * 20
                    + model_index,
                    subset=subset,
                )
                gap.update({"stratum": stratum, "level": level})
                stratum_gap_rows.append(gap)

    symmetric_rows: list[dict[str, Any]] = []
    symmetric_raw: list[dict[str, Any]] = []
    for model_index, model in enumerate(LEARNED_MODELS):
        print(f"[P3-v2] common-no-risk sensitivity: {model}", flush=True)
        summary, raw_part = common_no_risk_gap_bootstrap(
            frame,
            model,
            args.bootstrap_replicates,
            20261600 + model_index,
        )
        symmetric_rows.append(summary)
        symmetric_raw.extend(raw_part)

    reference_rows: list[dict[str, Any]] = []
    reference_raw: list[dict[str, Any]] = []
    for model_index, model in enumerate(REFERENCE_MODELS):
        for task_index, task in enumerate(TASKS):
            print(f"[P3-v2] fixed reference: {task}/{model}", flush=True)
            summary, raw_part = clustered_bootstrap(
                frame,
                task,
                model,
                args.bootstrap_replicates,
                20261700 + model_index * 10 + task_index,
            )
            summary.update(
                {
                    "stratum": "all",
                    "level": "fixed_nontrained_reference",
                }
            )
            reference_rows.append(summary)
            reference_raw.extend(raw_part)

    topk = build_topk_tables(frame)
    legacy_metrics = pd.read_csv(args.legacy_model_metrics)
    seed_rows = seed_behavior(frame, legacy_metrics)
    if not args.reuse_existing_bootstrap:
        metrics = pd.DataFrame(metric_rows)
        gaps = pd.DataFrame(gap_rows)
        raw = pd.DataFrame(raw_rows)
    raw = pd.concat(
        [raw, pd.DataFrame(symmetric_raw), pd.DataFrame(reference_raw)],
        ignore_index=True,
    )
    gaps = pd.concat([gaps, pd.DataFrame(stratum_gap_rows)], ignore_index=True)
    symmetric = pd.DataFrame(symmetric_rows)
    references = pd.DataFrame(reference_rows)
    seeds = pd.DataFrame(seed_rows)
    write_csv(output_paths["metrics"], metrics)
    write_csv(output_paths["paired_gaps"], gaps)
    write_csv(output_paths["bootstrap_raw"], raw)
    write_csv(output_paths["topk"], topk)
    write_csv(output_paths["symmetric_sensitivity"], symmetric)
    write_csv(output_paths["reference_metrics"], references)
    write_csv(output_paths["seed_behavior"], seeds)

    all_metrics = metrics[metrics["stratum"].eq("all")]
    main_gaps = gaps[gaps["stratum"].eq("all")]
    if len(main_gaps) != len(LEARNED_MODELS):
        raise RuntimeError(
            f"expected {len(LEARNED_MODELS)} all-scene paired gaps, found {len(main_gaps)}"
        )
    report = {
        "schema_version": "calibguard.aaai27.p3_statistics.v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ready": True,
        "evidence_level": (
            "validation_reduced_bootstrap" if args.validation_run else "paper_statistical_audit"
        ),
        "scope": {
            "rows": len(frame),
            "samples": int(frame["sample_token"].nunique()),
            "scenes": int(frame["scene_name"].nunique()),
            "sources": sorted(frame["source"].unique()),
            "bootstrap_replicates": args.bootstrap_replicates,
            "stratum_bootstrap_replicates": args.stratum_bootstrap_replicates,
            "cluster_unit": "scene_name",
        },
        "main_result": {
            "all_learned_models_paired_auc_gap_ci_low_positive": bool(
                main_gaps["paired_pooled_roc_auc_gap_ci95_low"].gt(0).all()
            ),
            "risk_auc_range": [
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("harmful_vs_safe"), "roc_auc"
                    ].min()
                ),
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("harmful_vs_safe"), "roc_auc"
                    ].max()
                ),
            ],
            "utility_auc_range": [
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("beneficial_vs_no_risk"), "roc_auc"
                    ].min()
                ),
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("beneficial_vs_no_risk"), "roc_auc"
                    ].max()
                ),
            ],
            "risk_ap_lift_range": [
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("harmful_vs_safe"),
                        "ap_lift_over_prevalence",
                    ].min()
                ),
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("harmful_vs_safe"),
                        "ap_lift_over_prevalence",
                    ].max()
                ),
            ],
            "utility_ap_lift_range": [
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("beneficial_vs_no_risk"),
                        "ap_lift_over_prevalence",
                    ].min()
                ),
                float(
                    all_metrics.loc[
                        all_metrics["task"].eq("beneficial_vs_no_risk"),
                        "ap_lift_over_prevalence",
                    ].max()
                ),
            ],
            "common_no_risk_auc_gap_range": [
                float(symmetric["paired_common_no_risk_roc_auc_gap"].min()),
                float(symmetric["paired_common_no_risk_roc_auc_gap"].max()),
            ],
            "all_common_no_risk_gap_ci_low_positive": bool(
                symmetric["paired_common_no_risk_roc_auc_gap_ci95_low"].gt(0).all()
            ),
            "fixed_reference_risk_auc_range": [
                float(
                    references.loc[
                        references["task"].eq("harmful_vs_safe"), "roc_auc"
                    ].min()
                ),
                float(
                    references.loc[
                        references["task"].eq("harmful_vs_safe"), "roc_auc"
                    ].max()
                ),
            ],
            "fixed_reference_utility_auc_range": [
                float(
                    references.loc[
                        references["task"].eq("beneficial_vs_no_risk"), "roc_auc"
                    ].min()
                ),
                float(
                    references.loc[
                        references["task"].eq("beneficial_vs_no_risk"), "roc_auc"
                    ].max()
                ),
            ],
        },
        "interpretation": (
            "This is the post-hoc pooled scene-clustered reanalysis of the "
            "leakage-repaired 43-feature OOF scores. The paired gap records the "
            "observed task-specific difference whether or not its interval is "
            "positive. Average precision is normalized by task prevalence."
        ),
        "boundaries": [
            "corrective post-hoc reanalysis of leakage-repaired OOF predictions, not a new untouched experiment",
            "model seeds are fit seeds contributing to a score ensemble, not independent dataset replications",
            "source and lighting results are subgroup audits; lighting is description-derived",
            "sample-constrained top-k ranges propagate both within-sample winner ties and the global cutoff tie",
            "the linear modified-Huber model is ranked by its raw decision function; those scores are margins, not calibrated probabilities",
            "fixed rule-projection and pose-magnitude scores are non-trained references, not published-method reproductions",
        ],
        "provenance": {
            "python": sys.version.split()[0],
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "command": [sys.executable, *sys.argv],
            "git_commit": git_value("rev-parse", "HEAD"),
            "git_worktree_clean": not bool(git_value("status", "--porcelain")),
            "feature_schema_sha256": p3.FROZEN_FEATURE_SCHEMA_SHA256,
            "known_label_derived_columns_excluded": ["coverage_category"],
            "source_p3_schema_version": "calibguard.aaai27.p3_scene_observability.v3",
            "input_sha256": input_hashes,
            "output_sha256": {
                name: sha256_file(path)
                for name, path in output_paths.items()
                if name != "report"
            },
        },
        "outputs": {name: p3.rel(path) for name, path in output_paths.items()},
    }
    write_json(output_paths["report"], report)
    print(json.dumps(json_safe(report["main_result"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
