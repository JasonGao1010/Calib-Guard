#!/usr/bin/env python3
"""Run P3-v2 label-margin and source-identity retraining audits.

All variants preserve the frozen scene folds, model families, hyperparameter
menu, and fit-seed ensemble used by P3.  They write only to an explicit staging
directory and cannot replace the legacy P3 artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_aaai_p3_scene_observability as p3  # noqa: E402
from scripts import audit_aaai_p3_v2_statistics as stats_v2  # noqa: E402


MODEL_CHOICES = tuple(p3.LEARNED_MODELS)
LINEAGE_TUNED_FEATURES = (
    "gate_e_pass",
    "gate_f_pass",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
)
PAIRED_CANDIDATE_CONTEXT_FEATURES = (
    "counterpart_source_available",
    "counterpart_rank0_pose_delta_rot_deg",
    "counterpart_rank0_pose_delta_trans_m",
    "rank0_pose_delta_rot_absdiff",
    "rank0_pose_delta_trans_absdiff",
    "rank0_both_dense_token_available",
    "rank0_both_semantic_cache_available",
)
SINGLE_CANDIDATE_RAW_EXCLUSIONS = (
    *LINEAGE_TUNED_FEATURES,
    *PAIRED_CANDIDATE_CONTEXT_FEATURES,
)
VARIANT_CHOICES = (
    "margin_0p005",
    "margin_0p010",
    "raw_lineage_38",
    "source_blind",
    "cross_source",
    "single_candidate_raw",
    "cross_source_single_candidate_raw",
)
VARIANT_CONFIG = {
    "margin_0p005": {
        "effect_margin": 0.005,
        "source_blind": False,
        "cross_source": False,
        "exclude_features": (),
    },
    "margin_0p010": {
        "effect_margin": 0.010,
        "source_blind": False,
        "cross_source": False,
        "exclude_features": (),
    },
    "raw_lineage_38": {
        "effect_margin": 0.0,
        "source_blind": False,
        "cross_source": False,
        "exclude_features": LINEAGE_TUNED_FEATURES,
    },
    "source_blind": {
        "effect_margin": 0.0,
        "source_blind": True,
        "cross_source": False,
        "exclude_features": (),
    },
    "cross_source": {
        "effect_margin": 0.0,
        "source_blind": True,
        "cross_source": True,
        "exclude_features": (),
    },
    "single_candidate_raw": {
        "effect_margin": 0.0,
        "source_blind": True,
        "cross_source": False,
        "exclude_features": SINGLE_CANDIDATE_RAW_EXCLUSIONS,
    },
    "cross_source_single_candidate_raw": {
        "effect_margin": 0.0,
        "source_blind": True,
        "cross_source": True,
        "exclude_features": SINGLE_CANDIDATE_RAW_EXCLUSIONS,
    },
}
EXPECTED_VARIANT_LABELS = {
    "margin_0p005": {"beneficial": 4434, "harmful": 5303, "no_risk_change": 58561},
    "margin_0p010": {"beneficial": 2394, "harmful": 2999, "no_risk_change": 62905},
    "raw_lineage_38": {"beneficial": 5130, "harmful": 6015, "no_risk_change": 57153},
    "source_blind": {"beneficial": 5130, "harmful": 6015, "no_risk_change": 57153},
    "cross_source": {"beneficial": 5130, "harmful": 6015, "no_risk_change": 57153},
    "single_candidate_raw": {
        "beneficial": 5130,
        "harmful": 6015,
        "no_risk_change": 57153,
    },
    "cross_source_single_candidate_raw": {
        "beneficial": 5130,
        "harmful": 6015,
        "no_risk_change": 57153,
    },
}
DIRECT_SOURCE_IDENTITY_FEATURES = ("source", "protocol")
SOURCE_DIRECTIONS = (
    ("BEVCalib-natural", "I2PNet-natural"),
    ("I2PNet-natural", "BEVCalib-natural"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("AAAI-P3-v2 retraining variants")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANT_CHOICES,
        default=list(VARIANT_CHOICES),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=list(MODEL_CHOICES),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(p3.SEEDS),
        help="Fit seeds; paper-final parity requires all five frozen seeds",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help=(
            "Optional root for exact-fingerprint task/model checkpoints. "
            "Each variant uses an isolated subdirectory."
        ),
    )
    parser.add_argument(
        "--fit-jobs",
        type=int,
        default=1,
        help="Parallel small-MLP fits; each worker is limited to one native thread.",
    )
    parser.add_argument(
        "--validation-run",
        action="store_true",
        help="Mark reduced model/seed/bootstrap output as validation-only",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir == (ROOT / "outputs").resolve():
        parser.error("--output-dir must be a dedicated subdirectory")
    if args.fit_jobs < 1:
        parser.error("--fit-jobs must be at least one")
    if not args.validation_run and (
        tuple(args.models) != MODEL_CHOICES
        or tuple(args.seeds) != p3.SEEDS
        or args.bootstrap_replicates < 1000
    ):
        parser.error(
            "paper-final runs require all four models, all five frozen seeds, "
            "and at least 1000 scene-bootstrap replicates; otherwise pass --validation-run"
        )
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


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    atomic_replace(
        path,
        lambda temporary: frame.to_csv(
            temporary,
            index=False,
            lineterminator="\n",
            float_format="%.10g",
        ),
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(p3.json_safe(payload), ensure_ascii=False, indent=2) + "\n"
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


def relabel_with_margin(frame: pd.DataFrame, margin: float) -> dict[str, int]:
    delta = pd.to_numeric(frame["DeltaH_for_audit_only"], errors="coerce")
    if delta.isna().any():
        raise RuntimeError(f"DeltaH_for_audit_only has {int(delta.isna().sum())} missing rows")
    if margin < 0 or not np.isfinite(margin):
        raise ValueError(f"invalid effect margin: {margin}")
    beneficial = delta.lt(0) if margin == 0 else delta.le(-margin)
    harmful = delta.gt(0) if margin == 0 else delta.ge(margin)
    frame["final_label"] = np.select(
        [beneficial, harmful],
        ["beneficial", "harmful"],
        default="no_risk_change",
    )
    counts = frame["final_label"].value_counts()
    return {label: int(counts.get(label, 0)) for label in p3.LABELS}


def variant_features(
    frame: pd.DataFrame,
    features: list[str],
    *,
    source_blind: bool,
    excluded_features: tuple[str, ...] = (),
) -> tuple[list[str], list[str], list[str], str]:
    excluded = set(excluded_features)
    selected = [
        feature
        for feature in features
        if feature not in excluded
        and (not source_blind or feature not in DIRECT_SOURCE_IDENTITY_FEATURES)
    ]
    numeric, categorical = p3.split_features(frame, selected)
    schema_hash = p3.feature_schema_sha256(selected, numeric, categorical)
    if source_blind and any(feature in selected for feature in DIRECT_SOURCE_IDENTITY_FEATURES):
        raise RuntimeError("direct source identity survived the source-blind feature filter")
    if any(feature in selected for feature in excluded):
        raise RuntimeError("explicitly excluded feature survived the variant filter")
    return selected, numeric, categorical, schema_hash


def build_oof_frame(
    frame: pd.DataFrame,
    oof: dict[tuple[str, str, int], np.ndarray],
    mean_scores: dict[tuple[str, str], np.ndarray],
    models: list[str],
    seeds: tuple[int, ...],
) -> pd.DataFrame:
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
    for task in p3.TASKS:
        for model in models:
            stack = np.stack([oof[(task, model, seed)] for seed in seeds], axis=0)
            output[f"{task}__{model}__mean"] = mean_scores[(task, model)]
            output[f"{task}__{model}__std"] = stack.std(axis=0)
    return output


def metric_rows(
    frame: pd.DataFrame,
    oof_frame: pd.DataFrame,
    models: list[str],
    replicates: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    for model_index, model in enumerate(models):
        for task_index, task in enumerate(p3.TASKS):
            summary, _ = stats_v2.clustered_bootstrap(
                oof_frame,
                task,
                model,
                replicates,
                20261200 + model_index * 10 + task_index,
            )
            rows.append(summary)
        gap, _ = stats_v2.paired_gap_bootstrap(
            oof_frame,
            model,
            replicates,
            20261300 + model_index,
        )
        gap_rows.append(gap)
    return pd.DataFrame(rows), pd.DataFrame(gap_rows)


def run_cross_source_models(
    frame: pd.DataFrame,
    x: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    models: list[str],
    seeds: tuple[int, ...],
) -> tuple[
    dict[tuple[str, str, int], np.ndarray],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Train on one generator and test the other on disjoint outer scenes."""

    oof = {
        (task, model, seed): np.full(len(frame), np.nan, dtype=np.float32)
        for task in p3.TASKS
        for model in models
        for seed in seeds
    }
    hyper_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    eligible = {task: p3.task_mask(frame["final_label"], task) for task in p3.TASKS}
    targets = {task: p3.task_target(frame["final_label"], task) for task in p3.TASKS}
    for train_source, test_source in SOURCE_DIRECTIONS:
        source_positions = np.flatnonzero(frame["source"].eq(train_source).to_numpy())
        train_source_frame = frame.iloc[source_positions].copy().reset_index(drop=True)
        train_source_x = x.iloc[source_positions].copy().reset_index(drop=True)
        for task in p3.TASKS:
            for model in models:
                for outer_fold in range(p3.OUTER_FOLDS):
                    local_hyper_rows: list[dict[str, Any]] = []
                    selected = p3.select_hyperparameter(
                        train_source_frame,
                        train_source_x,
                        task,
                        model,
                        outer_fold,
                        numeric,
                        categorical,
                        local_hyper_rows,
                    )
                    for row in local_hyper_rows:
                        row["train_source"] = train_source
                        row["test_source"] = test_source
                        row["source_transfer_protocol"] = "scene_disjoint_train_one_source_test_other"
                    hyper_rows.extend(local_hyper_rows)
                    train = (
                        frame["source"].eq(train_source).to_numpy()
                        & frame["outer_fold"].ne(outer_fold).to_numpy()
                        & eligible[task]
                    )
                    test_all = (
                        frame["source"].eq(test_source).to_numpy()
                        & frame["outer_fold"].eq(outer_fold).to_numpy()
                    )
                    test_eval = test_all & eligible[task]
                    if len(np.unique(targets[task][train])) != 2:
                        raise RuntimeError(
                            f"one-class cross-source training split: "
                            f"{train_source}/{task}/{model}/outer{outer_fold}"
                        )
                    if len(np.unique(targets[task][test_eval])) != 2:
                        raise RuntimeError(
                            f"one-class cross-source test split: "
                            f"{test_source}/{task}/{model}/outer{outer_fold}"
                        )
                    for seed in seeds:
                        print(
                            f"[P3-v2 cross-source] {train_source} -> {test_source} / "
                            f"{task} / {model} / outer {outer_fold} / seed {seed}",
                            flush=True,
                        )
                        pipeline = p3.make_pipeline(
                            model,
                            selected,
                            seed,
                            numeric,
                            categorical,
                        )
                        p3.fit_pipeline(pipeline, model, x.loc[train], targets[task][train])
                        scores = p3.predict_score(pipeline, model, x.loc[test_all])
                        oof[(task, model, seed)][test_all] = scores.astype(np.float32)
                        fold_rows.append(
                            {
                                "task": task,
                                "model": model,
                                "outer_fold": outer_fold,
                                "seed": seed,
                                "parameters": selected,
                                "train_source": train_source,
                                "test_source": test_source,
                                "train_rows": int(train.sum()),
                                "test_rows": int(test_eval.sum()),
                                "train_scenes": int(frame.loc[train, "scene_name"].nunique()),
                                "test_scenes": int(frame.loc[test_all, "scene_name"].nunique()),
                                **p3.binary_metrics(
                                    targets[task][test_eval],
                                    oof[(task, model, seed)][test_eval],
                                ),
                            }
                        )
    for key, values in oof.items():
        if np.isnan(values).any():
            raise RuntimeError(f"incomplete cross-source OOF predictions for {key}")
    return oof, hyper_rows, fold_rows


def run_variant(
    base_frame: pd.DataFrame,
    base_features: list[str],
    variant: str,
    models: list[str],
    seeds: tuple[int, ...],
    replicates: int,
    output_root: Path,
    checkpoint_root: Path | None,
    fit_jobs: int,
    validation_run: bool,
) -> dict[str, Any]:
    config = VARIANT_CONFIG[variant]
    frame = base_frame.copy()
    labels = relabel_with_margin(frame, float(config["effect_margin"]))
    if labels != EXPECTED_VARIANT_LABELS[variant]:
        raise RuntimeError(
            f"{variant} label composition changed: observed={labels}, "
            f"expected={EXPECTED_VARIANT_LABELS[variant]}"
        )
    features, numeric, categorical, feature_hash = variant_features(
        frame,
        base_features,
        source_blind=bool(config["source_blind"]),
        excluded_features=tuple(config["exclude_features"]),
    )
    x = p3.prepare_feature_frame(frame, numeric, categorical)
    margin = float(config["effect_margin"])
    delta = pd.to_numeric(frame["DeltaH_for_audit_only"], errors="raise")
    boundary_counts = {
        "exactly_negative_margin": int(delta.eq(-margin).sum()) if margin > 0 else 0,
        "exactly_positive_margin": int(delta.eq(margin).sum()) if margin > 0 else 0,
    }
    print(
        f"[P3-v2 retrain] {variant}: models={models}, seeds={list(seeds)}, labels={labels}",
        flush=True,
    )
    if config["cross_source"]:
        oof, hyper_rows, fold_rows = run_cross_source_models(
            frame,
            x,
            numeric,
            categorical,
            models,
            seeds,
        )
    else:
        checkpoint_context = {
            "variant": variant,
            "effect_margin": margin,
            "labels": labels,
            "source_blind": bool(config["source_blind"]),
            "feature_schema_sha256": feature_hash,
            "features": features,
        }
        oof, hyper_rows, fold_rows = p3.run_learned_models(
            frame,
            x,
            numeric,
            categorical,
            models,
            seeds,
            p3.OUTER_FOLDS,
            (
                (checkpoint_root / variant).resolve()
                if checkpoint_root is not None
                else None
            ),
            checkpoint_context,
            fit_jobs,
        )
    mean_scores = p3.aggregate_scores(oof, models, seeds)
    oof_frame = build_oof_frame(frame, oof, mean_scores, models, seeds)
    metrics, gaps = metric_rows(frame, oof_frame, models, replicates)
    variant_dir = output_root / variant
    paths = {
        "oof": variant_dir / "aaai_p3_v2_oof_scores.csv",
        "hyperparameters": variant_dir / "aaai_p3_v2_hyperparameter_selection.csv",
        "fold_metrics": variant_dir / "aaai_p3_v2_fold_metrics.csv",
        "clustered_metrics": variant_dir / "aaai_p3_v2_clustered_metrics.csv",
        "paired_gaps": variant_dir / "aaai_p3_v2_paired_gaps.csv",
        "feature_manifest": variant_dir / "aaai_p3_v2_feature_manifest.csv",
        "report": variant_dir / "aaai_p3_v2_retraining_report.json",
    }
    feature_manifest = pd.DataFrame(
        [
            {
                "feature_index": index,
                "feature": feature,
                "feature_type": "numeric" if feature in numeric else "categorical",
                "feature_schema_sha256": feature_hash,
                "direct_source_identity_removed": bool(config["source_blind"]),
                "paired_candidate_context_removed": bool(
                    set(PAIRED_CANDIDATE_CONTEXT_FEATURES).intersection(
                        config["exclude_features"]
                    )
                ),
            }
            for index, feature in enumerate(features)
        ]
    )
    write_frame(paths["oof"], oof_frame)
    write_frame(paths["hyperparameters"], pd.DataFrame(hyper_rows))
    write_frame(paths["fold_metrics"], pd.DataFrame(fold_rows))
    write_frame(paths["clustered_metrics"], metrics)
    write_frame(paths["paired_gaps"], gaps)
    write_frame(paths["feature_manifest"], feature_manifest)
    risk = metrics[metrics["task"].eq("harmful_vs_safe")]
    utility = metrics[metrics["task"].eq("beneficial_vs_no_risk")]
    report = {
        "schema_version": "calibguard.aaai27.p3_retraining.v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ready": True,
        "evidence_level": (
            "validation_reduced_protocol" if validation_run else "paper_retraining_audit"
        ),
        "variant": variant,
        "effect_margin_abs_delta_h": config["effect_margin"],
        "label_protocol_authority": "outputs/aaai_p2_effect_label_sensitivity_report.json",
        "label_rule": (
            "beneficial iff DeltaH <= -margin; harmful iff DeltaH >= margin; "
            "otherwise no_risk_change; at margin zero exact zero remains no_risk_change"
        ),
        "inclusive_boundary_rows": boundary_counts,
        "frozen_expected_label_composition": EXPECTED_VARIANT_LABELS[variant],
        "direct_source_identity_blind": config["source_blind"],
        "cross_source_scene_disjoint_transfer": config["cross_source"],
        "source_directions": (
            [
                {"train_source": train_source, "test_source": test_source}
                for train_source, test_source in SOURCE_DIRECTIONS
            ]
            if config["cross_source"]
            else []
        ),
        "direct_source_identity_features_removed": (
            list(DIRECT_SOURCE_IDENTITY_FEATURES) if config["source_blind"] else []
        ),
        "lineage_tuned_features_removed": [
            feature
            for feature in config["exclude_features"]
            if feature in LINEAGE_TUNED_FEATURES
        ],
        "paired_candidate_context_features_removed": [
            feature
            for feature in config["exclude_features"]
            if feature in PAIRED_CANDIDATE_CONTEXT_FEATURES
        ],
        "explicitly_excluded_features": list(config["exclude_features"]),
        "scope": {
            "rows": len(frame),
            "samples": int(frame["sample_token"].nunique()),
            "scenes": int(frame["scene_name"].nunique()),
            "labels": labels,
            "models": models,
            "seeds": list(seeds),
            "outer_folds": p3.OUTER_FOLDS,
            "fit_jobs": fit_jobs,
            "inner_split": (
                "one deterministic scene-held-out validation group within each outer training fold"
            ),
            "bootstrap_replicates": replicates,
            "feature_count": len(features),
            "feature_schema_sha256": feature_hash,
        },
        "result": {
            "risk_auc_range": [float(risk["roc_auc"].min()), float(risk["roc_auc"].max())],
            "utility_auc_range": [
                float(utility["roc_auc"].min()),
                float(utility["roc_auc"].max()),
            ],
            "all_models_paired_auc_gap_ci_low_positive": bool(
                gaps["paired_pooled_roc_auc_gap_ci95_low"].gt(0).all()
            ),
        },
        "model_seed_interpretation": (
            "Each primary score is the mean of the requested fit-seed predictions. "
            "Seeds are not independent dataset replications."
        ),
        "provenance": {
            "python": sys.version.split()[0],
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "command": [sys.executable, *sys.argv],
            "checkpoint_dir": (
                p3.rel((checkpoint_root / variant).resolve())
                if checkpoint_root is not None and not config["cross_source"]
                else None
            ),
            "git_commit": git_value("rev-parse", "HEAD"),
            "git_worktree_clean": not bool(git_value("status", "--porcelain")),
            "input_sha256": {
                p3.rel(p3.INPUT): sha256_file(p3.INPUT),
                p3.rel(p3.PROTOCOL): sha256_file(p3.PROTOCOL),
                p3.rel(p3.SCENE_META): sha256_file(p3.SCENE_META),
            },
            "output_sha256": {
                name: sha256_file(path)
                for name, path in paths.items()
                if name != "report"
            },
        },
        "outputs": {name: p3.rel(path) for name, path in paths.items()},
        "boundary": (
            "scene-grouped retrospective retraining audit on the frozen rank0 pool; "
            "not untouched confirmation or external generalization; source-blind "
            "variants can still encode proposal-source distribution through "
            "pose/evidence magnitudes"
        ),
    }
    write_json(paths["report"], report)
    return report


def main() -> None:
    args = parse_args()
    frame, features, _, _, _ = p3.load_frame(smoke=False)
    p3.add_scene_metadata(frame, required=True)
    p3.add_magnitude_strata(frame)
    p3.assign_folds(frame, p3.OUTER_FOLDS)
    reports = []
    for variant in args.variants:
        reports.append(
            run_variant(
                frame,
                features,
                variant,
                list(args.models),
                tuple(args.seeds),
                args.bootstrap_replicates,
                args.output_dir.resolve(),
                (
                    args.checkpoint_dir.resolve()
                    if args.checkpoint_dir is not None
                    else None
                ),
                args.fit_jobs,
                bool(args.validation_run),
            )
        )
    print(
        json.dumps(
            [
                {
                    "variant": report["variant"],
                    "evidence_level": report["evidence_level"],
                    "labels": report["scope"]["labels"],
                    "result": report["result"],
                    "report": report["outputs"]["report"],
                }
                for report in reports
            ],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
