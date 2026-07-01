#!/usr/bin/env python3
"""Stage23-C3 split-stable no-gain / evidence-informativeness diagnostic.

This stage trains diagnostic heads over pre-writeback evidence and Stage23-C
score traces to test whether the held-out no-risk false-moat rows can be
suppressed without turning the result into a policy.  It does not choose a
deployment threshold, add accepts, mutate Stage10/Stage18I, generate new
extrinsics, or rerun downstream.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22B_REPORT = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"
STAGE23A_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
STAGE23A_TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
STAGE23B_REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C_SCORES = OUTPUTS / "stage23c_rank0_moat_scores.csv"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C_TOPK = OUTPUTS / "stage23c_rank0_topk_audit.csv"
STAGE23C2_REPORT = OUTPUTS / "stage23c2_no_risk_contamination_report.json"
STAGE23C2_AUTOPSY = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE23C2_REASONS = OUTPUTS / "stage23c2_false_moat_reason_table.csv"

NO_GAIN_SCORES = OUTPUTS / "stage23c3_no_gain_head_scores.csv"
ARBITRATION_TABLE = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
CLEAN_PREFIX_AUDIT = OUTPUTS / "stage23c3_clean_prefix_audit.csv"
NORISK_SUPPRESSION_AUDIT = OUTPUTS / "stage23c3_norisk_suppression_audit.csv"
HARD_PAIR_TRIPLET_AUDIT = OUTPUTS / "stage23c3_hard_pair_triplet_audit.csv"
REPORT = OUTPUTS / "stage23c3_split_stability_report.json"
AUDIT_MD = OUTPUTS / "stage23c3_split_stability_audit.md"

STAGE = "stage23c3_split_stable_no_gain_head_diagnostic"
SCHEMA_VERSION = "calibguard.stage23c3_split_stable_no_gain_head.v1"
RNG_SEED = 20260702
LABELS = ("beneficial", "harmful", "no_risk_change")
RANK0_SOURCES = ("BEVCalib-natural", "I2PNet-natural")
TOPK_VALUES = (100, 332, 500, 800, 1000)
PRIMARY_VARIANT = "c3_split_stable_no_gain_conservative"

STAGE23C_SCORE_COLUMNS = (
    "gain_score",
    "hazard_score",
    "harmful_score",
    "no_risk_score",
    "uncertainty_score",
    "gain_lower_bound",
    "hazard_upper_bound",
    "moat_score",
)

POSITIVE_SIGNAL_COLUMNS = (
    "gain_score",
    "max_support_gain",
    "max_target_gain",
    "max_free_space_gain",
    "primary_safe_transition_support",
    "primary_multicam_positive_v6_1",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "support_camera_count_ge_0_20",
    "primary_num_positive_cameras",
)

EXCLUDED_MODEL_FEATURES = {
    "scene_split",
    "source_relation_category_for_audit_only",
    "audit_label_for_training_only",
    "DeltaH_for_audit_only",
    "policy_action_for_audit_only",
    "policy_bucket_for_audit_only",
    "labels_used_for_policy_execution",
    "policy_action",
    "candidate_id",
    "sample_token",
    "scene_name",
    "counterpart_rank0_candidate_id",
}

REQUIRED_INPUTS = (
    STAGE22B_REPORT,
    STAGE23A_PAIRS,
    STAGE23A_TRIPLETS,
    STAGE23B_REPORT,
    STAGE23B_EVIDENCE,
    STAGE23C_REPORT,
    STAGE23C_SCORES,
    STAGE23C_ARBITRATION,
    STAGE23C_TOPK,
    STAGE23C2_REPORT,
    STAGE23C2_AUTOPSY,
    STAGE23C2_REASONS,
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def serialize(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.10g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if pd.isna(value):
        return ""
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: serialize(row.get(key, "")) for key in fieldnames} for row in rows])


def read_csv_str(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits)


def label_counts(labels: pd.Series | list[str]) -> dict[str, int]:
    counts = Counter(str(label) for label in labels)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def metric(labels: pd.Series | list[str]) -> dict[str, Any]:
    labels_list = list(labels)
    counts = label_counts(labels_list)
    accepted = len(labels_list)
    contamination = counts["harmful"] + counts["no_risk_change"]
    return {
        "accepted": accepted,
        **counts,
        "contamination": contamination,
        "contamination_rate": round_float(contamination / accepted if accepted else 0.0),
    }


def forbidden_execution_keys(feature_columns: list[str]) -> list[str]:
    try:
        from calibguard.leakage import find_forbidden_prewriteback_keys
    except Exception:  # noqa: BLE001
        return []
    return find_forbidden_prewriteback_keys({key: "" for key in feature_columns})


def model_feature_columns(stage23b_report: dict[str, Any], rows: pd.DataFrame) -> list[str]:
    execution = list((stage23b_report.get("checks") or {}).get("execution_feature_columns") or [])
    columns = [col for col in execution if col in rows.columns and col not in EXCLUDED_MODEL_FEATURES]
    for col in STAGE23C_SCORE_COLUMNS:
        if col in rows.columns and col not in columns:
            columns.append(col)
    return columns


def split_feature_columns(rows: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for col in features:
        converted = pd.to_numeric(rows[col], errors="coerce")
        non_null = int(converted.notna().sum())
        original_non_empty = int(rows[col].astype(str).str.len().gt(0).sum())
        if original_non_empty and non_null / max(original_non_empty, 1) > 0.90:
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_pipeline(numeric: list[str], categorical: list[str], seed: int, min_samples_leaf: int = 3) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    model = ExtraTreesClassifier(
        n_estimators=160,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline(steps=[("features", preprocessor), ("model", model)])


def class_probability(model: Pipeline, rows: pd.DataFrame, features: list[str], class_name: str) -> np.ndarray:
    probabilities = model.predict_proba(rows[features])
    classes = list(model.named_steps["model"].classes_)
    if class_name not in classes:
        return np.zeros(len(rows), dtype=float)
    return probabilities[:, classes.index(class_name)]


def merge_stage23c_scores(evidence: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    keep = ["candidate_id", *STAGE23C_SCORE_COLUMNS]
    available = [col for col in keep if col in scores.columns]
    merged = evidence.merge(scores[available], on="candidate_id", how="left", suffixes=("", "_stage23c"))
    for col in STAGE23C_SCORE_COLUMNS:
        if col not in merged.columns:
            merged[col] = ""
    return merged


def positive_signal_count(rows: pd.DataFrame, thresholds: dict[str, float]) -> pd.Series:
    out = pd.Series(np.zeros(len(rows), dtype=int), index=rows.index)
    for col, threshold in thresholds.items():
        if col not in rows.columns:
            continue
        out += (to_numeric(rows[col]).fillna(-math.inf) >= threshold).astype(int)
    return out


def hard_no_gain_subset(rows: pd.DataFrame) -> pd.DataFrame:
    usable = rows[rows["audit_label_for_training_only"].isin(["beneficial", "no_risk_change"])].copy()
    if usable.empty:
        return usable
    thresholds: dict[str, float] = {}
    for col in POSITIVE_SIGNAL_COLUMNS:
        if col in usable.columns:
            values = to_numeric(usable[col]).dropna()
            if len(values):
                thresholds[col] = float(values.quantile(0.60))
    pos_hits = positive_signal_count(usable, thresholds)
    evidence_complete = usable[
        ["dense_token_available", "semantic_cache_available", "token_available", "policy_table_available"]
    ].apply(lambda row: all(to_bool(value) for value in row), axis=1)
    hard = (
        usable["audit_label_for_training_only"].eq("beneficial")
        | ((usable["audit_label_for_training_only"].eq("no_risk_change")) & (pos_hits >= 3))
        | ((usable["audit_label_for_training_only"].eq("no_risk_change")) & evidence_complete)
    )
    subset = usable[hard].copy()
    if subset["audit_label_for_training_only"].nunique() < 2:
        subset = usable.copy()
    return subset


def fit_head(
    name: str,
    rows: pd.DataFrame,
    target: pd.Series,
    features: list[str],
    numeric: list[str],
    categorical: list[str],
    seed_offset: int,
) -> tuple[str, Pipeline, dict[str, Any]]:
    target = target.astype(str)
    if len(rows) == 0 or target.nunique() < 2:
        raise ValueError(f"{name} has insufficient class diversity")
    model = build_pipeline(numeric, categorical, RNG_SEED + seed_offset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(rows[features], target)
    counts = dict(sorted(Counter(target).items()))
    return name, model, {"rows": int(len(rows)), "class_counts": counts}


def train_heads(rank0: pd.DataFrame, features: list[str], numeric: list[str], categorical: list[str]) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    development = rank0[rank0["scene_split"].isin(["calibration", "validation"])].copy()
    calibration = rank0[rank0["scene_split"] == "calibration"].copy()
    validation = rank0[rank0["scene_split"] == "validation"].copy()
    hard_dev = hard_no_gain_subset(development)
    hard_cal = hard_no_gain_subset(calibration)
    hard_val = hard_no_gain_subset(validation)

    heads: dict[str, Pipeline] = {}
    summaries: dict[str, Any] = {}

    name, model, summary = fit_head(
        "benefit_head",
        development,
        development["audit_label_for_training_only"].map(
            lambda label: "beneficial" if label == "beneficial" else "not_beneficial"
        ),
        features,
        numeric,
        categorical,
        1,
    )
    heads[name] = model
    summaries[name] = summary

    name, model, summary = fit_head(
        "harmful_risk_head",
        development,
        development["audit_label_for_training_only"].map(lambda label: "harmful" if label == "harmful" else "not_harmful"),
        features,
        numeric,
        categorical,
        2,
    )
    heads[name] = model
    summaries[name] = summary

    for head_name, table, seed_offset in (
        ("no_gain_head_development", hard_dev, 3),
        ("no_gain_head_calibration_split", hard_cal, 4),
        ("no_gain_head_validation_split", hard_val, 5),
    ):
        target = table["audit_label_for_training_only"].map(
            lambda label: "true_gain" if label == "beneficial" else "no_gain"
        )
        name, model, summary = fit_head(head_name, table, target, features, numeric, categorical, seed_offset)
        heads[name] = model
        summaries[name] = summary

    summaries["training_boundary"] = {
        "development_splits": ["calibration", "validation"],
        "heldout_used_for_training": False,
        "heldout_used_for_threshold_selection": False,
        "labels_used_for_policy_execution": False,
        "hard_no_gain_target": "beneficial rows versus positive-looking/evidence-complete no-risk rows",
    }
    return heads, summaries


def score_with_heads(rows: pd.DataFrame, heads: dict[str, Pipeline], features: list[str]) -> pd.DataFrame:
    out = rows.copy()
    benefit = class_probability(heads["benefit_head"], rows, features, "beneficial")
    harmful = class_probability(heads["harmful_risk_head"], rows, features, "harmful")
    no_gain = class_probability(heads["no_gain_head_development"], rows, features, "no_gain")
    informativeness = class_probability(heads["no_gain_head_development"], rows, features, "true_gain")
    no_gain_cal = class_probability(heads["no_gain_head_calibration_split"], rows, features, "no_gain")
    no_gain_val = class_probability(heads["no_gain_head_validation_split"], rows, features, "no_gain")
    split_instability = np.abs(no_gain_cal - no_gain_val)
    original_moat = to_numeric(rows["moat_score"]).fillna(-2.0).to_numpy()

    out["benefit_score"] = benefit
    out["harmful_risk_score"] = harmful
    out["no_gain_score"] = no_gain
    out["evidence_informativeness_score"] = informativeness
    out["calibration_no_gain_score"] = no_gain_cal
    out["validation_no_gain_score"] = no_gain_val
    out["split_instability_penalty"] = split_instability
    out["stage23c_moat_score"] = original_moat
    out["c3_split_stable_no_gain_conservative"] = (
        original_moat
        + 0.10 * informativeness
        - 0.25 * no_gain
        - 0.10 * harmful
        - 0.15 * split_instability
    )
    out["c3_no_gain_penalty_strong"] = (
        original_moat
        + 0.20 * informativeness
        - 0.50 * no_gain
        - 0.10 * harmful
        - 0.20 * split_instability
    )
    out["c3_harm_guard"] = (
        original_moat
        + 0.10 * informativeness
        - 0.35 * no_gain
        - 0.25 * harmful
        - 0.15 * split_instability
    )
    out["c3_informativeness_blend"] = (
        original_moat
        + 0.25 * informativeness
        - 0.25 * no_gain
        - 0.05 * harmful
        - 0.10 * split_instability
    )
    return out


def score_variants() -> dict[str, str]:
    return {
        "stage23c_baseline_moat": "stage23c_moat_score",
        "c3_split_stable_no_gain_conservative": "c3_split_stable_no_gain_conservative",
        "c3_no_gain_penalty_strong": "c3_no_gain_penalty_strong",
        "c3_harm_guard": "c3_harm_guard",
        "c3_informativeness_blend": "c3_informativeness_blend",
    }


def build_arbitration(scored: pd.DataFrame, variant_name: str, score_col: str) -> pd.DataFrame:
    ordered = scored.copy()
    ordered["_variant_score"] = to_numeric(ordered[score_col])
    ordered = ordered.sort_values(["sample_token", "_variant_score", "benefit_score"], ascending=[True, False, False])
    ordered["_sample_rank"] = ordered.groupby("sample_token", sort=False).cumcount()
    chosen = ordered[ordered["_sample_rank"] == 0].copy()
    other = ordered[ordered["_sample_rank"] == 1].copy()
    out = chosen[
        [
            "sample_token",
            "candidate_id",
            "source",
            "audit_label_for_training_only",
            "_variant_score",
            "stage23c_moat_score",
            "benefit_score",
            "harmful_risk_score",
            "no_gain_score",
            "evidence_informativeness_score",
            "split_instability_penalty",
            "scene_split",
        ]
    ].rename(
        columns={
            "candidate_id": "chosen_candidate_id",
            "source": "chosen_source",
            "audit_label_for_training_only": "chosen_label_for_audit_only",
            "_variant_score": "chosen_score",
            "stage23c_moat_score": "chosen_stage23c_moat_score",
            "benefit_score": "chosen_benefit_score",
            "harmful_risk_score": "chosen_harmful_risk_score",
            "no_gain_score": "chosen_no_gain_score",
            "evidence_informativeness_score": "chosen_evidence_informativeness_score",
            "split_instability_penalty": "chosen_split_instability_penalty",
        }
    )
    other_cols = other[["sample_token", "candidate_id", "source", "audit_label_for_training_only", "_variant_score"]].rename(
        columns={
            "candidate_id": "other_candidate_id",
            "source": "other_source",
            "audit_label_for_training_only": "other_label_for_audit_only",
            "_variant_score": "other_score",
        }
    )
    out = out.merge(other_cols, on="sample_token", how="inner")
    out.insert(0, "score_variant", variant_name)
    out["labels_used_for_policy_execution"] = "false"
    out["policy_action"] = "audit_only_no_accept_change"
    return out


def ordered_variant(arbitration: pd.DataFrame, split: str) -> pd.DataFrame:
    table = arbitration if split == "full" else arbitration[arbitration["scene_split"] == split]
    out = table.copy()
    out["_score"] = to_numeric(out["chosen_score"])
    return out.sort_values("_score", ascending=False)


def clean_prefix_info(ordered: pd.DataFrame) -> dict[str, Any]:
    labels = ordered["chosen_label_for_audit_only"].astype(str).tolist()
    prefix = 0
    for label in labels:
        if label == "beneficial":
            prefix += 1
        else:
            break
    first = ordered.iloc[prefix] if prefix < len(ordered) else None
    return {
        "clean_prefix_len": int(prefix),
        "first_contamination_rank": int(prefix + 1) if first is not None else "",
        "first_contamination_label": first["chosen_label_for_audit_only"] if first is not None else "",
        "first_contamination_candidate_id": first["chosen_candidate_id"] if first is not None else "",
        "first_contamination_source": first["chosen_source"] if first is not None else "",
    }


def build_clean_prefix_rows(arbitrations: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant, table in arbitrations.items():
        for split in ("full", "calibration", "validation", "heldout"):
            ordered = ordered_variant(table, split)
            prefix = clean_prefix_info(ordered)
            for top_k in TOPK_VALUES:
                selected = ordered.head(min(top_k, len(ordered)))
                rows.append(
                    {
                        "score_variant": variant,
                        "split": split,
                        "top_k": top_k,
                        **metric(selected["chosen_label_for_audit_only"]),
                        **prefix,
                        "labels_used_for_policy_execution": "false",
                        "policy_action": "diagnostic_score_audit_only",
                    }
                )
    write_csv(CLEAN_PREFIX_AUDIT, rows)
    return rows


def build_norisk_suppression_rows(clean_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline = {
        (row["split"], row["top_k"]): row
        for row in clean_rows
        if row["score_variant"] == "stage23c_baseline_moat"
    }
    rows: list[dict[str, Any]] = []
    for row in clean_rows:
        if row["score_variant"] == "stage23c_baseline_moat":
            continue
        base = baseline.get((row["split"], row["top_k"]), {})
        rows.append(
            {
                "score_variant": row["score_variant"],
                "split": row["split"],
                "top_k": row["top_k"],
                "baseline_beneficial": base.get("beneficial", ""),
                "c3_beneficial": row["beneficial"],
                "beneficial_delta": int(row["beneficial"]) - int(base.get("beneficial", 0) or 0),
                "baseline_harmful": base.get("harmful", ""),
                "c3_harmful": row["harmful"],
                "harmful_delta": int(row["harmful"]) - int(base.get("harmful", 0) or 0),
                "baseline_no_risk_change": base.get("no_risk_change", ""),
                "c3_no_risk_change": row["no_risk_change"],
                "no_risk_delta": int(row["no_risk_change"]) - int(base.get("no_risk_change", 0) or 0),
                "baseline_clean_prefix_len": base.get("clean_prefix_len", ""),
                "c3_clean_prefix_len": row["clean_prefix_len"],
                "clean_prefix_delta": int(row["clean_prefix_len"]) - int(base.get("clean_prefix_len", 0) or 0),
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_score_audit_only",
            }
        )
    write_csv(NORISK_SUPPRESSION_AUDIT, rows)
    return rows


def pair_audit_rows(score_by_id: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not STAGE23A_PAIRS.exists():
        return rows
    counters: dict[tuple[str, str], Counter] = defaultdict(Counter)
    with STAGE23A_PAIRS.open(encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            pair_type = str(item.get("pair_type") or "")
            pos = str(item.get("positive_candidate_id") or "")
            neg = str(item.get("negative_candidate_id") or "")
            for variant, scores in score_by_id.items():
                key = (variant, pair_type)
                counters[key]["rows"] += 1
                if pos not in scores or neg not in scores:
                    counters[key]["missing_score"] += 1
                    continue
                counters[key]["scored_rows"] += 1
                diff = scores[pos] - scores[neg]
                if diff > 0:
                    counters[key]["positive_above_negative"] += 1
                elif diff < 0:
                    counters[key]["negative_above_positive"] += 1
                else:
                    counters[key]["tie"] += 1
    for (variant, pair_type), counts in sorted(counters.items()):
        scored = int(counts["scored_rows"])
        rows.append(
            {
                "audit_type": "hard_pair",
                "score_variant": variant,
                "case_type": pair_type,
                "rows": int(counts["rows"]),
                "scored_rows": scored,
                "missing_score": int(counts["missing_score"]),
                "positive_above_negative": int(counts["positive_above_negative"]),
                "negative_above_positive": int(counts["negative_above_positive"]),
                "tie": int(counts["tie"]),
                "accuracy": round_float(counts["positive_above_negative"] / scored if scored else 0.0),
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_score_audit_only",
            }
        )
    return rows


def triplet_audit_rows(score_by_id: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not STAGE23A_TRIPLETS.exists():
        return rows
    counters: dict[str, Counter] = defaultdict(Counter)
    with STAGE23A_TRIPLETS.open(encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            anchor = str(item.get("anchor_beneficial_id") or "")
            positive = str(item.get("positive_beneficial_id") or "")
            unsafe = str(item.get("unsafe_neighbor_id") or "")
            for variant, scores in score_by_id.items():
                counts = counters[variant]
                counts["rows"] += 1
                if anchor not in scores or positive not in scores or unsafe not in scores:
                    counts["missing_score"] += 1
                    continue
                counts["scored_rows"] += 1
                anchor_score = scores[anchor]
                positive_score = scores[positive]
                unsafe_score = scores[unsafe]
                if positive_score > unsafe_score:
                    counts["positive_above_unsafe"] += 1
                if anchor_score > unsafe_score:
                    counts["anchor_above_unsafe"] += 1
                if anchor_score >= positive_score > unsafe_score:
                    counts["anchor_positive_unsafe_order"] += 1
    for variant, counts in sorted(counters.items()):
        scored = int(counts["scored_rows"])
        rows.append(
            {
                "audit_type": "hard_triplet",
                "score_variant": variant,
                "case_type": "accepted_anchor_missed_positive_unsafe_neighbor",
                "rows": int(counts["rows"]),
                "scored_rows": scored,
                "missing_score": int(counts["missing_score"]),
                "positive_above_negative": int(counts["positive_above_unsafe"]),
                "negative_above_positive": int(scored - counts["positive_above_unsafe"]),
                "tie": 0,
                "accuracy": round_float(counts["positive_above_unsafe"] / scored if scored else 0.0),
                "anchor_vs_unsafe_accuracy": round_float(counts["anchor_above_unsafe"] / scored if scored else 0.0),
                "anchor_positive_unsafe_order": int(counts["anchor_positive_unsafe_order"]),
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_score_audit_only",
            }
        )
    return rows


def build_score_by_id(scored: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for variant, col in score_variants().items():
        out[variant] = {
            str(row.candidate_id): float(getattr(row, col))
            for row in scored[["candidate_id", col]].itertuples(index=False)
            if math.isfinite(float(getattr(row, col)))
        }
    return out


def hard_audit_candidate_ids() -> set[str]:
    ids: set[str] = set()
    if STAGE23A_PAIRS.exists():
        with STAGE23A_PAIRS.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                for key in ("positive_candidate_id", "negative_candidate_id", "context_candidate_id"):
                    value = str(row.get(key) or "")
                    if value:
                        ids.add(value)
    if STAGE23A_TRIPLETS.exists():
        with STAGE23A_TRIPLETS.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                for key in ("anchor_beneficial_id", "positive_beneficial_id", "unsafe_neighbor_id"):
                    value = str(row.get(key) or "")
                    if value:
                        ids.add(value)
    return ids


def write_score_outputs(scored_rank0: pd.DataFrame) -> None:
    columns = [
        "candidate_id",
        "sample_token",
        "source",
        "rank",
        "scene_split",
        "audit_label_for_training_only",
        "stage23c_moat_score",
        "benefit_score",
        "harmful_risk_score",
        "no_gain_score",
        "evidence_informativeness_score",
        "calibration_no_gain_score",
        "validation_no_gain_score",
        "split_instability_penalty",
        "c3_split_stable_no_gain_conservative",
        "c3_no_gain_penalty_strong",
        "c3_harm_guard",
        "c3_informativeness_blend",
        "dense_token_available",
        "semantic_cache_available",
        "token_available",
        "policy_table_available",
        "labels_used_for_policy_execution",
        "policy_action",
    ]
    available = [col for col in columns if col in scored_rank0.columns]
    write_csv(NO_GAIN_SCORES, scored_rank0[available].to_dict(orient="records"), available)


def summarize_clean_rows(clean_rows: list[dict[str, Any]], variant: str, split: str, top_k: int) -> dict[str, Any]:
    for row in clean_rows:
        if row["score_variant"] == variant and row["split"] == split and int(row["top_k"]) == top_k:
            return row
    return {}


def summarize_pair_rows(pair_rows: list[dict[str, Any]], variant: str, case_type: str) -> dict[str, Any]:
    for row in pair_rows:
        if row["score_variant"] == variant and row["case_type"] == case_type:
            return row
    return {}


def result_level(primary_heldout_top500: dict[str, Any], primary_heldout_prefix: dict[str, Any]) -> str:
    if int(primary_heldout_prefix.get("clean_prefix_len", 0) or 0) >= 332 and int(
        primary_heldout_top500.get("contamination", 0) or 0
    ) == 0:
        return "SplitStableNoGainDiagnosticCandidate"
    return "NoGainHeadDiagnosticMixedStillBlocked"


def write_audit_md(report: dict[str, Any]) -> None:
    baseline = report["primary_audit"]["baseline_heldout_top500"]
    primary = report["primary_audit"]["primary_heldout_top500"]
    suppression = report["primary_audit"]["primary_heldout_top500_delta_vs_baseline"]
    lines = [
        "# Stage23-C3 Split-stable No-gain Head Diagnostic",
        "",
        "Stage23-C3 trains diagnostic heads, not an executable selector.",
        "",
        f"- Result level: {report['result_level']}",
        f"- Stage23-D ready: {report['primary_audit']['stage23d_ready']}",
        (
            "- Baseline held-out top-500: "
            f"{baseline['beneficial']} beneficial / {baseline['harmful']} harmful / "
            f"{baseline['no_risk_change']} no-risk"
        ),
        (
            "- Primary C3 held-out top-500: "
            f"{primary['beneficial']} beneficial / {primary['harmful']} harmful / "
            f"{primary['no_risk_change']} no-risk"
        ),
        (
            "- Held-out top-500 delta: "
            f"{suppression['beneficial_delta']} beneficial, "
            f"{suppression['harmful_delta']} harmful, "
            f"{suppression['no_risk_delta']} no-risk"
        ),
        (
            "- Held-out clean prefix delta: "
            f"{suppression['clean_prefix_delta']}"
        ),
        "",
        "## Interpretation",
        "",
        report["main_conclusion"],
        "",
        "## Boundary",
        "",
        "- Diagnostic heads are trained on calibration/validation labels only.",
        "- Held-out labels are used only for audit.",
        "- No threshold is selected for policy.",
        "- No accept rows are added.",
        "- Stage10 main table and Stage18I supplement table are unchanged.",
        "- No new extrinsics are generated and downstream is not rerun.",
        "",
        "## Outputs",
        "",
        f"- {rel(NO_GAIN_SCORES)}",
        f"- {rel(ARBITRATION_TABLE)}",
        f"- {rel(CLEAN_PREFIX_AUDIT)}",
        f"- {rel(NORISK_SUPPRESSION_AUDIT)}",
        f"- {rel(HARD_PAIR_TRIPLET_AUDIT)}",
        f"- {rel(REPORT)}",
    ]
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def blocked_report(failures: list[str]) -> dict[str, Any]:
    for path in (NO_GAIN_SCORES, ARBITRATION_TABLE, CLEAN_PREFIX_AUDIT, NORISK_SUPPRESSION_AUDIT, HARD_PAIR_TRIPLET_AUDIT):
        write_csv(path, [])
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": "Blocked",
        "main_conclusion": "Stage23-C3 could not run because required inputs were missing or prior Stage23 reports were not ready.",
        "checks": {},
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "outputs": {},
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text("# Stage23-C3 Split-stable No-gain Head Diagnostic\n\nBlocked.\n", encoding="utf-8")
    return report


def main() -> None:
    failures: list[str] = []
    missing = [rel(path) for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    failures.extend(f"missing input: {path}" for path in missing)

    stage22b = read_json(STAGE22B_REPORT)
    stage23b = read_json(STAGE23B_REPORT)
    stage23c = read_json(STAGE23C_REPORT)
    stage23c2 = read_json(STAGE23C2_REPORT)
    if stage22b.get("ready") is not True:
        failures.append("Stage22-B report is not ready")
    if stage23b.get("ready") is not True:
        failures.append("Stage23-B report is not ready")
    if stage23c.get("ready") is not True:
        failures.append("Stage23-C report is not ready")
    if stage23c2.get("ready") is not True:
        failures.append("Stage23-C2 report is not ready")
    if stage23c2.get("recommended_next_stage") != "Stage23-C3 split-stable calibration plus no-gain/evidence-informativeness head":
        failures.append("Stage23-C2 does not route to the expected C3 diagnostic")

    if failures:
        report = blocked_report(failures)
        print(json.dumps({"ready": False, "result_level": report["result_level"], "failures": failures}, ensure_ascii=False))
        raise SystemExit(1)

    evidence = read_csv_str(STAGE23B_EVIDENCE)
    stage23c_scores = read_csv_str(STAGE23C_SCORES)
    merged = merge_stage23c_scores(evidence, stage23c_scores)
    rank0 = merged[
        (merged["rank"] == "0")
        & merged["source"].isin(RANK0_SOURCES)
        & merged["audit_label_for_training_only"].isin(LABELS)
    ].copy()
    rank0["scene_split"] = rank0["scene_split"].replace("", "unassigned")
    if len(rank0) != 68298:
        failures.append(f"rank0 row count mismatch: {len(rank0)}")
    if rank0["sample_token"].nunique() != 34149:
        failures.append(f"rank0 sample count mismatch: {rank0['sample_token'].nunique()}")
    if set(rank0["scene_split"].unique()) & {"heldout"} == set():
        failures.append("heldout split is missing from rank0 rows")

    feature_columns = model_feature_columns(stage23b, rank0)
    leakage = forbidden_execution_keys([col for col in feature_columns if col not in STAGE23C_SCORE_COLUMNS])
    if leakage:
        failures.append(f"execution feature list contains forbidden keys: {leakage}")
    if not feature_columns:
        failures.append("no model feature columns available")

    numeric, categorical = split_feature_columns(rank0, feature_columns)
    if failures:
        report = blocked_report(failures)
        print(json.dumps({"ready": False, "result_level": report["result_level"], "failures": failures}, ensure_ascii=False))
        raise SystemExit(1)

    heads, head_summary = train_heads(rank0, feature_columns, numeric, categorical)
    scored_rank0 = score_with_heads(rank0, heads, feature_columns)
    scored_rank0["labels_used_for_policy_execution"] = "false"
    scored_rank0["policy_action"] = "audit_only_no_accept_change"
    write_score_outputs(scored_rank0)

    arbitrations = {
        variant: build_arbitration(scored_rank0, variant, col) for variant, col in score_variants().items()
    }
    write_csv(ARBITRATION_TABLE, arbitrations[PRIMARY_VARIANT].to_dict(orient="records"))
    clean_rows = build_clean_prefix_rows(arbitrations)
    suppression_rows = build_norisk_suppression_rows(clean_rows)

    hard_ids = hard_audit_candidate_ids()
    label_ready = merged[
        merged["audit_label_for_training_only"].isin(LABELS)
        & ~((merged["source"] == "I2PNet-natural") & (merged["rank"] != "0"))
        & merged["candidate_id"].isin(hard_ids)
    ].copy()
    label_ready["scene_split"] = label_ready["scene_split"].replace("", "unassigned")
    scored_label_ready = score_with_heads(label_ready, heads, feature_columns)
    score_by_id = build_score_by_id(scored_label_ready)
    hard_rows = pair_audit_rows(score_by_id) + triplet_audit_rows(score_by_id)
    write_csv(HARD_PAIR_TRIPLET_AUDIT, hard_rows)

    required_outputs = (NO_GAIN_SCORES, ARBITRATION_TABLE, CLEAN_PREFIX_AUDIT, NORISK_SUPPRESSION_AUDIT, HARD_PAIR_TRIPLET_AUDIT)
    for path in required_outputs:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing output: {rel(path)}")

    baseline_heldout_top500 = summarize_clean_rows(clean_rows, "stage23c_baseline_moat", "heldout", 500)
    primary_heldout_top500 = summarize_clean_rows(clean_rows, PRIMARY_VARIANT, "heldout", 500)
    baseline_heldout_prefix = summarize_clean_rows(clean_rows, "stage23c_baseline_moat", "heldout", 100)
    primary_heldout_prefix = summarize_clean_rows(clean_rows, PRIMARY_VARIANT, "heldout", 100)
    primary_validation_top500 = summarize_clean_rows(clean_rows, PRIMARY_VARIANT, "validation", 500)
    primary_full_top500 = summarize_clean_rows(clean_rows, PRIMARY_VARIANT, "full", 500)
    delta = {
        "beneficial_delta": int(primary_heldout_top500.get("beneficial", 0) or 0)
        - int(baseline_heldout_top500.get("beneficial", 0) or 0),
        "harmful_delta": int(primary_heldout_top500.get("harmful", 0) or 0)
        - int(baseline_heldout_top500.get("harmful", 0) or 0),
        "no_risk_delta": int(primary_heldout_top500.get("no_risk_change", 0) or 0)
        - int(baseline_heldout_top500.get("no_risk_change", 0) or 0),
        "clean_prefix_delta": int(primary_heldout_prefix.get("clean_prefix_len", 0) or 0)
        - int(baseline_heldout_prefix.get("clean_prefix_len", 0) or 0),
    }
    stage23d_ready = (
        int(primary_heldout_top500.get("contamination", 0) or 0) == 0
        and int(primary_heldout_prefix.get("clean_prefix_len", 0) or 0) >= 332
    )
    result = result_level(primary_heldout_top500, primary_heldout_prefix) if not failures else "Blocked"
    pair_summary = summarize_pair_rows(
        hard_rows,
        PRIMARY_VARIANT,
        "rank0_source_disagreement_beneficial_vs_unsafe",
    )
    triplet_summary = summarize_pair_rows(
        hard_rows,
        PRIMARY_VARIANT,
        "accepted_anchor_missed_positive_unsafe_neighbor",
    )

    if stage23d_ready:
        main_conclusion = (
            "Stage23-C3 produced a split-stable diagnostic candidate with a held-out clean prefix large enough "
            "for a separate threshold audit. It is still not an executable policy in this stage."
        )
    else:
        main_conclusion = (
            "Stage23-C3 confirms that a no-gain / evidence-informativeness head is the right diagnostic axis, "
            "but the current head is not split-stable enough for Stage23-D. The primary score changes held-out "
            "top-500 composition only modestly relative to Stage23-C and does not create a clean held-out prefix."
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result,
        "dataset": {
            "rank0_rows": int(len(rank0)),
            "rank0_samples": int(rank0["sample_token"].nunique()),
            "label_ready_rows_for_pair_triplet": int(len(scored_label_ready)),
            "label_counts": dict(sorted(Counter(rank0["audit_label_for_training_only"]).items())),
            "development_splits": ["calibration", "validation"],
            "heldout_rows": int((rank0["scene_split"] == "heldout").sum()),
        },
        "model": {
            "family": "split_stable_no_gain_evidence_informativeness_heads",
            "primary_score_variant": PRIMARY_VARIANT,
            "primary_score_definition": (
                "stage23c_moat_score + 0.10*informativeness - 0.25*no_gain "
                "- 0.10*harmful_risk - 0.15*split_instability"
            ),
            "score_variants": score_variants(),
            "feature_columns": feature_columns,
            "numeric_feature_columns": numeric,
            "categorical_feature_columns": categorical,
            "head_summary": head_summary,
            "stage23c_score_columns_used_as_diagnostic_features": list(STAGE23C_SCORE_COLUMNS),
            "random_seed": RNG_SEED,
        },
        "primary_audit": {
            "baseline_heldout_top500": baseline_heldout_top500,
            "primary_heldout_top500": primary_heldout_top500,
            "primary_validation_top500": primary_validation_top500,
            "primary_full_top500": primary_full_top500,
            "baseline_heldout_clean_prefix": baseline_heldout_prefix,
            "primary_heldout_clean_prefix": primary_heldout_prefix,
            "primary_heldout_top500_delta_vs_baseline": delta,
            "rank0_source_disagreement_pair_summary": pair_summary,
            "hard_triplet_summary": triplet_summary,
            "stage23d_ready": stage23d_ready,
            "stage23d_stop_reason": ""
            if stage23d_ready
            else "heldout clean prefix and top-k contamination remain insufficient for threshold selection",
        },
        "main_conclusion": main_conclusion,
        "checks": {
            "policy_changed": False,
            "threshold_retuned": False,
            "threshold_selected_for_policy": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "stage18i_supplement_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_rerun": False,
            "diagnostic_heads_trained": True,
            "new_executable_selector_trained": False,
            "labels_used_for_training_calibration_and_audit_only": True,
            "labels_used_for_policy_execution": False,
            "heldout_used_for_training": False,
            "heldout_used_for_threshold_selection": False,
            "stage23d_entered": False,
            "stage23d_ready": stage23d_ready,
            "i2pnet_topm_label_gap_preserved": int(stage22b.get("topm_label_missing_rows", -1)) == 34149,
            "forbidden_execution_feature_keys": leakage,
            "required_tables_created": all(path.exists() and path.stat().st_size > 0 for path in required_outputs),
        },
        "claim_boundary": {
            "stage23c3_is_diagnostic_head_audit": True,
            "stage23c3_is_not_executable_policy": True,
            "stage23c3_accept_merged_into_stage10_main_table": False,
            "threshold_not_selected_for_policy": True,
            "stage23d_not_entered": True,
            "labels_are_training_calibration_and_audit_targets_only": True,
            "stage10_frozen_rule_remains_main_anchor": True,
            "stage18i_supplement_remains_separate": True,
            "i2pnet_topm_labels_still_missing": int(stage22b.get("topm_label_missing_rows", -1)) == 34149,
        },
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "input_hashes": {path.stem: sha256_file(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "no_gain_head_scores": rel(NO_GAIN_SCORES),
            "split_stable_arbitration": rel(ARBITRATION_TABLE),
            "clean_prefix_audit": rel(CLEAN_PREFIX_AUDIT),
            "norisk_suppression_audit": rel(NORISK_SUPPRESSION_AUDIT),
            "hard_pair_triplet_audit": rel(HARD_PAIR_TRIPLET_AUDIT),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    write_audit_md(report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "result_level": report["result_level"],
                "stage23d_ready": stage23d_ready,
                "baseline_heldout_top500": {
                    key: baseline_heldout_top500.get(key)
                    for key in ("beneficial", "harmful", "no_risk_change")
                },
                "primary_heldout_top500": {
                    key: primary_heldout_top500.get(key)
                    for key in ("beneficial", "harmful", "no_risk_change")
                },
                "heldout_top500_delta": delta,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
