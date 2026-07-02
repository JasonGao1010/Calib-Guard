#!/usr/bin/env python3
"""Stage24-A observability gap audit.

This audit is deliberately non-executing. It trains calibration-only diagnostic
probes to measure whether harmful risk is more observable than strict utility.
It does not train RUDA, select a policy threshold, add accepts, or mutate the
Stage10 / Stage18I policy tables.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22C_REPORT = OUTPUTS / "stage22c_i2pnet_topm_label_materialization_report.json"
STAGE22C_METHOD_TABLE = OUTPUTS / "stage22c_topm_oracle_method_table.csv"
STAGE22C_TOPM_LABELS = OUTPUTS / "stage22c_i2pnet_topm_effect_labels.csv"
STAGE22C_BEST_SOURCE_RANK = OUTPUTS / "stage22c_best_source_rank_oracle.csv"
STAGE23B_REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C3_REPORT = OUTPUTS / "stage23c3_split_stability_report.json"
STAGE23C3_ARBITRATION = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
STAGE23C4_REPORT = OUTPUTS / "stage23c4_representation_bottleneck_report.json"
STAGE23C4_CLEAN_PREFIX = OUTPUTS / "stage23c4_clean_prefix_upper_bound.csv"
STAGE23L_REPORT = OUTPUTS / "stage23l_label_objective_sensitivity_report.json"
STAGE23L_TOPK = OUTPUTS / "stage23l_topk_objective_sensitivity.csv"
STAGE23C2_AUTOPSY = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE23A_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
STAGE23A_TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
STAGE24_0_REPORT = OUTPUTS / "stage24_0_workspace_substrate_review_report.json"

REPORT = OUTPUTS / "stage24a_observability_gap_report.json"
PAIRWISE_TABLE = OUTPUTS / "stage24a_pairwise_separability_table.csv"
TOPK_TABLE = OUTPUTS / "stage24a_topk_objective_gap.csv"
CLEAN_PREFIX_TABLE = OUTPUTS / "stage24a_clean_prefix_by_task.csv"
SPLIT_GAP_TABLE = OUTPUTS / "stage24a_split_gap_table.csv"
SOURCE_RANK_TABLE = OUTPUTS / "stage24a_source_rank_observability.csv"
FALSE_MOAT_TABLE = OUTPUTS / "stage24a_false_moat_reproduction.csv"
HARD_BOUNDARY_TABLE = OUTPUTS / "stage24a_hard_boundary_pair_audit.csv"
AUDIT_MD = OUTPUTS / "stage24a_observability_gap_audit.md"

STAGE = "stage24a_observability_gap_audit"
SCHEMA_VERSION = "calibguard.stage24a_observability_gap.v1"
PRIMARY_C3_VARIANT = "c3_split_stable_no_gain_conservative"
LABELS = ("beneficial", "harmful", "no_risk_change")
TOP_KS = (100, 332, 500, 800)

TASKS = {
    "T1_harmful_vs_safe": {
        "positive": {"harmful"},
        "negative": {"beneficial", "no_risk_change"},
        "positive_name": "harmful",
        "purpose": "safety risk observability",
    },
    "T2_beneficial_vs_no_risk": {
        "positive": {"beneficial"},
        "negative": {"no_risk_change"},
        "positive_name": "beneficial",
        "purpose": "strict utility observability",
    },
    "T3_beneficial_vs_harmful": {
        "positive": {"beneficial"},
        "negative": {"harmful"},
        "positive_name": "beneficial",
        "purpose": "benefit versus degradation separation",
    },
    "T4_no_risk_vs_harmful": {
        "positive": {"no_risk_change"},
        "negative": {"harmful"},
        "positive_name": "no_risk_change",
        "purpose": "safe no-effect versus degradation separation",
    },
}

REQUIRED_INPUTS = [
    STAGE22A_CANDIDATES,
    STAGE22C_REPORT,
    STAGE22C_METHOD_TABLE,
    STAGE22C_TOPM_LABELS,
    STAGE22C_BEST_SOURCE_RANK,
    STAGE23B_REPORT,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23C_REPORT,
    STAGE23C_ARBITRATION,
    STAGE23C3_REPORT,
    STAGE23C3_ARBITRATION,
    STAGE23C4_REPORT,
    STAGE23C4_CLEAN_PREFIX,
    STAGE23L_REPORT,
    STAGE23L_TOPK,
    STAGE23C2_AUTOPSY,
    STAGE23A_PAIRS,
    STAGE23A_TRIPLETS,
    STAGE24_0_REPORT,
]

FORBIDDEN_FEATURE_KEYS = {
    "audit_label",
    "audit_label_for_training_only",
    "chosen_label_for_audit_only",
    "other_label_for_audit_only",
    "DeltaH",
    "DeltaH_for_audit_only",
    "stage22c_primary_effect_label",
    "stage22c_primary_optimal_action",
    "oracle_action",
    "oracle_uses_offline_labels",
    "oracle_used_for_policy_execution",
    "selected_DeltaH",
    "policy_action",
    "policy_action_for_audit_only",
    "policy_bucket_for_audit_only",
    "source_relation_category_for_audit_only",
    "labels_used_for_policy_execution",
    "downstream_metric",
    "metric_harm",
    "scene_split",
    "candidate_id",
    "sample_token",
    "scene_name",
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_str(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if not math.isfinite(float(value)):
            return None
        return float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, set)) else False:
        return None
    return value


def serialize(value: Any) -> Any:
    value = json_safe(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if value is None:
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
        for row in rows:
            writer.writerow({key: serialize(row.get(key, "")) for key in fieldnames})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_label(value: Any) -> str:
    text = str(value or "").strip()
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    if text in {"beneficial", "harmful", "no_risk_change"}:
        return text
    return "label_missing"


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def label_counts(labels: pd.Series) -> dict[str, int]:
    counts = Counter(labels.map(normalize_label))
    return {label: int(counts.get(label, 0)) for label in (*LABELS, "label_missing")}


def format_counts(counts: dict[str, Any]) -> str:
    return f"{int(counts.get('beneficial', 0) or 0)}/{int(counts.get('harmful', 0) or 0)}/{int(counts.get('no_risk_change', 0) or 0)}"


def int_value(value: Any, default: int = -1) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def build_candidate_bank(stage22a: pd.DataFrame, stage22c_topm: pd.DataFrame, stage23b: pd.DataFrame) -> pd.DataFrame:
    bev_labels = stage22a[["candidate_id", "audit_label", "DeltaH_for_audit_only"]].copy()
    bev_labels["final_label_source"] = "stage22a_bevcalib_existing_topm_labels"
    i2p_labels = stage22c_topm[["candidate_id", "audit_label", "DeltaH_for_audit_only", "label_source"]].copy()
    i2p_labels = i2p_labels.rename(columns={"label_source": "final_label_source"})
    labels = pd.concat([bev_labels, i2p_labels], ignore_index=True)
    labels = labels.drop_duplicates("candidate_id", keep="last")
    labels = labels.rename(columns={"audit_label": "final_label", "DeltaH_for_audit_only": "final_delta_h_for_audit_only"})

    bank = stage23b.merge(labels, on="candidate_id", how="left")
    bank["final_label"] = bank["final_label"].map(normalize_label)
    bank["final_delta_h_for_audit_only"] = to_number(bank["final_delta_h_for_audit_only"])
    bank["rank"] = bank["rank"].astype(str)
    bank["source"] = bank["source"].astype(str)
    bank["scene_split"] = bank["scene_split"].astype(str)
    bank["is_rank0"] = bank["rank"] == "0"
    bank["is_rank1"] = bank["rank"] == "1"
    return bank


def old_topk(table: pd.DataFrame, score_col: str, label_col: str, split: str, k: int) -> dict[str, int]:
    subset = table if split == "full" else table[table["scene_split"] == split]
    work = subset.copy()
    work["_score"] = to_number(work[score_col])
    selected = work.sort_values("_score", ascending=False).head(k)
    counts = label_counts(selected[label_col])
    return {"accepted": int(len(selected)), **counts}


def clean_prefix_len(table: pd.DataFrame, score_col: str, label_col: str, split: str, positive_labels: set[str]) -> int:
    subset = table if split == "full" else table[table["scene_split"] == split]
    work = subset.copy()
    work["_score"] = to_number(work[score_col])
    prefix = 0
    for label in work.sort_values("_score", ascending=False)[label_col].map(normalize_label):
        if label in positive_labels:
            prefix += 1
        else:
            break
    return prefix


def reproduce_old_numbers(
    stage22c_report: dict[str, Any],
    stage22c_method: pd.DataFrame,
    stage23c: pd.DataFrame,
    stage23c3: pd.DataFrame,
    stage23c4_report: dict[str, Any],
    stage23l_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    topm_oracle = stage22c_report.get("primary_topm_bank_oracle") or {}
    if not stage22c_method.empty:
        method = stage22c_method[stage22c_method["method"] == "BEVCalib + I2PNet top-m bank oracle"]
        method_counts = method.iloc[0].to_dict() if not method.empty else {}
    else:
        method_counts = {}
    stage23c_full = old_topk(stage23c, "chosen_moat_score", "chosen_label_for_audit_only", "full", 500)
    stage23c_held = old_topk(stage23c, "chosen_moat_score", "chosen_label_for_audit_only", "heldout", 500)
    c3_primary = stage23c3[stage23c3["score_variant"] == PRIMARY_C3_VARIANT].copy()
    stage23c3_held = old_topk(c3_primary, "chosen_score", "chosen_label_for_audit_only", "heldout", 500)
    c4_clean = stage23c4_report.get("clean_prefix_upper_bound_summary") or {}
    c_re = stage23l_report.get("stage23c_reinterpretation") or {}

    checks = [
        (
            "stage22c_report_topm_bank_oracle",
            format_counts(topm_oracle),
            "6280/0/0",
            rel(STAGE22C_REPORT),
        ),
        (
            "stage22c_method_table_topm_bank_oracle",
            format_counts(method_counts),
            "6280/0/0",
            rel(STAGE22C_METHOD_TABLE),
        ),
        ("stage23c_full_top500", format_counts(stage23c_full), "500/0/0", rel(STAGE23C_ARBITRATION)),
        ("stage23c_heldout_top500", format_counts(stage23c_held), "77/0/423", rel(STAGE23C_ARBITRATION)),
        ("stage23c3_heldout_top500", format_counts(stage23c3_held), "80/1/419", rel(STAGE23C3_ARBITRATION)),
        (
            "stage23c4_best_heldout_clean_prefix",
            str(int_value(c4_clean.get("best_heldout_clean_prefix"))),
            "36",
            rel(STAGE23C4_REPORT),
        ),
        (
            "stage23l_stage23c_safe_prefix",
            str(int_value(c_re.get("safe_nondegrading_prefix_length"))),
            "603",
            rel(STAGE23L_REPORT),
        ),
        (
            "stage23l_stage23c_first_harmful_rank",
            str(int_value(c_re.get("first_harmful_rank"))),
            "604",
            rel(STAGE23L_REPORT),
        ),
    ]
    for name, observed, expected, source_file in checks:
        rows.append(
            {
                "check": name,
                "observed": observed,
                "expected": expected,
                "passed": observed == expected,
                "source_file": source_file,
                "labels_used_for_policy_execution": False,
                "policy_action": "audit_reproduction_only",
            }
        )

    summary = {
        "rows": len(rows),
        "passed": int(sum(row["passed"] for row in rows)),
        "failed": int(sum(not row["passed"] for row in rows)),
        "stage22c_topm_oracle": topm_oracle,
        "stage23c_full_top500": stage23c_full,
        "stage23c_heldout_top500": stage23c_held,
        "stage23c3_heldout_top500": stage23c3_held,
        "stage23c4_clean_prefix": c4_clean,
        "stage23l_stage23c_reinterpretation": c_re,
    }
    return rows, summary


def get_feature_columns(stage23b_report: dict[str, Any], stage23c_report: dict[str, Any], bank: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    feature_columns = list((stage23b_report.get("checks") or {}).get("execution_feature_columns") or [])
    model_columns = [col for col in feature_columns if col in bank.columns and col not in FORBIDDEN_FEATURE_KEYS]
    numeric_reference = set((stage23c_report.get("model") or {}).get("numeric_feature_columns") or [])
    numeric_columns = [col for col in model_columns if col in numeric_reference]
    categorical_columns = [col for col in model_columns if col not in numeric_columns]
    forbidden = sorted(set(model_columns) & FORBIDDEN_FEATURE_KEYS)
    if forbidden:
        raise RuntimeError(f"forbidden execution features present in diagnostic model: {forbidden}")
    return model_columns, numeric_columns, categorical_columns


def make_pipeline(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_columns),
            ("cat", categorical, categorical_columns),
        ],
        remainder="drop",
    )
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="saga",
        penalty="l2",
        C=1.0,
        random_state=20260702,
        n_jobs=1,
    )
    return Pipeline(steps=[("pre", preprocessor), ("model", model)])


def task_mask(labels: pd.Series, task: dict[str, Any]) -> pd.Series:
    allowed = set(task["positive"]) | set(task["negative"])
    return labels.map(normalize_label).isin(allowed)


def task_target(labels: pd.Series, task: dict[str, Any]) -> pd.Series:
    positives = set(task["positive"])
    return labels.map(normalize_label).isin(positives).astype(int)


def compute_binary_metrics(labels: pd.Series, scores: pd.Series, task: dict[str, Any]) -> dict[str, Any]:
    mask = task_mask(labels, task) & scores.notna()
    if int(mask.sum()) == 0:
        return {
            "eval_rows": 0,
            "positive_rows": 0,
            "negative_rows": 0,
            "auc": None,
            "ap": None,
            "pairwise_accuracy": None,
        }
    y_true = task_target(labels[mask], task)
    y_score = scores[mask].astype(float)
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    if positives == 0 or negatives == 0:
        auc = None
        ap = None
    else:
        auc = float(roc_auc_score(y_true, y_score))
        ap = float(average_precision_score(y_true, y_score))
    return {
        "eval_rows": int(len(y_true)),
        "positive_rows": positives,
        "negative_rows": negatives,
        "auc": auc,
        "ap": ap,
        "pairwise_accuracy": auc,
    }


def first_rank(labels: list[str], predicate: Any) -> int | None:
    for idx, label in enumerate(labels, start=1):
        if predicate(label):
            return idx
    return None


def prefix_count(labels: list[str], predicate: Any) -> int:
    count = 0
    for label in labels:
        if predicate(label):
            count += 1
        else:
            break
    return count


def ranking_profile(table: pd.DataFrame, score_col: str, descending: bool = True) -> dict[str, Any]:
    work = table[table[score_col].notna()].copy()
    work["_score"] = work[score_col].astype(float)
    labels = work.sort_values("_score", ascending=not descending)["final_label"].map(normalize_label).tolist()
    return {
        "ranked_rows": int(len(labels)),
        "beneficial_clean_prefix": prefix_count(labels, lambda item: item == "beneficial"),
        "safe_nondegrading_prefix": prefix_count(labels, lambda item: item != "harmful"),
        "first_harmful_rank": first_rank(labels, lambda item: item == "harmful"),
        "first_no_risk_rank": first_rank(labels, lambda item: item == "no_risk_change"),
        "first_nonbeneficial_rank": first_rank(labels, lambda item: item != "beneficial"),
    }


def topk_rows(
    table: pd.DataFrame,
    task_name: str,
    subset_name: str,
    score_col: str,
    descending: bool = True,
) -> list[dict[str, Any]]:
    work = table[table[score_col].notna()].copy()
    work["_score"] = work[score_col].astype(float)
    work = work.sort_values("_score", ascending=not descending)
    profile = ranking_profile(work, "_score", True)
    rows = []
    for k in TOP_KS:
        selected = work.head(k)
        counts = label_counts(selected["final_label"])
        accepted = int(len(selected))
        rows.append(
            {
                "task": task_name,
                "subset": subset_name,
                "top_k": k,
                "accepted": accepted,
                **counts,
                "safe_rows": int(counts["beneficial"] + counts["no_risk_change"]),
                "strict_contamination": int(counts["harmful"] + counts["no_risk_change"]),
                "harmful_rate": (counts["harmful"] / accepted) if accepted else None,
                "benefit_rate": (counts["beneficial"] / accepted) if accepted else None,
                "false_moat_rate": (counts["no_risk_change"] / accepted) if accepted else None,
                "beneficial_clean_prefix": profile["beneficial_clean_prefix"],
                "safe_nondegrading_prefix": profile["safe_nondegrading_prefix"],
                "first_harmful_rank": profile["first_harmful_rank"],
                "first_no_risk_rank": profile["first_no_risk_rank"],
                "first_nonbeneficial_rank": profile["first_nonbeneficial_rank"],
                "labels_used_for_policy_execution": False,
                "policy_action": "diagnostic_score_audit_only",
            }
        )
    return rows


def subset_definitions(bank: pd.DataFrame, stage23b_relation: pd.DataFrame, best_oracle: pd.DataFrame) -> dict[str, pd.Series]:
    source_relation_samples = set(
        stage23b_relation[
            stage23b_relation["source_relation_category_for_audit_only"].isin(
                ["bev_beneficial_i2p_unsafe", "i2p_beneficial_bev_unsafe"]
            )
        ]["sample_token"]
    )
    oracle_samples = set(best_oracle[best_oracle["oracle_action"] == "accept_existing_candidate"]["sample_token"])
    subsets: dict[str, pd.Series] = {
        "full": pd.Series(True, index=bank.index),
        "calibration": bank["scene_split"] == "calibration",
        "validation": bank["scene_split"] == "validation",
        "heldout": bank["scene_split"] == "heldout",
        "BEVCalib_source": bank["source"] == "BEVCalib-natural",
        "I2PNet_source": bank["source"] == "I2PNet-natural",
        "rank0": bank["rank"] == "0",
        "rank1_topm": bank["rank"] == "1",
        "source_disagreement_samples": bank["sample_token"].isin(source_relation_samples),
        "topm_oracle_samples": bank["sample_token"].isin(oracle_samples),
    }
    return subsets


def train_task_probes(
    bank: pd.DataFrame,
    model_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[dict[str, Pipeline], dict[str, dict[str, Any]], pd.DataFrame]:
    scored = bank.copy()
    probes: dict[str, Pipeline] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for task_name, task in TASKS.items():
        train_mask = (bank["scene_split"] == "calibration") & task_mask(bank["final_label"], task)
        train = bank[train_mask].copy()
        y = task_target(train["final_label"], task)
        class_counts = {"positive": int(y.sum()), "negative": int(len(y) - y.sum())}
        if class_counts["positive"] == 0 or class_counts["negative"] == 0:
            summaries[task_name] = {
                "trained": False,
                "train_rows": int(len(train)),
                "class_counts": class_counts,
                "reason": "one_class_training_data",
            }
            scored[f"{task_name}_score"] = np.nan
            continue

        pipeline = make_pipeline(numeric_columns, categorical_columns)
        fit_frame = train[model_columns].copy()
        for col in numeric_columns:
            fit_frame[col] = to_number(fit_frame[col])
        pipeline.fit(fit_frame, y)

        predict_frame = bank[model_columns].copy()
        for col in numeric_columns:
            predict_frame[col] = to_number(predict_frame[col])
        scored[f"{task_name}_score"] = pipeline.predict_proba(predict_frame)[:, 1]
        probes[task_name] = pipeline
        summaries[task_name] = {
            "trained": True,
            "probe_role": "diagnostic_calibration_only",
            "train_split": "calibration",
            "train_rows": int(len(train)),
            "class_counts": class_counts,
            "positive_labels": sorted(task["positive"]),
            "negative_labels": sorted(task["negative"]),
            "purpose": task["purpose"],
        }

    scored["T1_safe_acceptability_score"] = -scored["T1_harmful_vs_safe_score"]
    scored["T2_utility_score"] = scored["T2_beneficial_vs_no_risk_score"]
    return probes, summaries, scored


def build_metric_tables(
    scored: pd.DataFrame,
    subsets: dict[str, pd.Series],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    pairwise_rows: list[dict[str, Any]] = []
    topk_all: list[dict[str, Any]] = []
    prefix_rows: list[dict[str, Any]] = []
    split_gap_rows: list[dict[str, Any]] = []
    task_summary: dict[str, Any] = {}

    for task_name, task in TASKS.items():
        score_col = f"{task_name}_score"
        if score_col not in scored:
            continue
        for subset_name, mask in subsets.items():
            subset = scored[mask].copy()
            metrics = compute_binary_metrics(subset["final_label"], subset[score_col], task)
            pairwise_rows.append(
                {
                    "task": task_name,
                    "task_purpose": task["purpose"],
                    "subset": subset_name,
                    **metrics,
                    "labels_used_for_policy_execution": False,
                    "policy_action": "diagnostic_probe_audit_only",
                }
            )
            topk_all.extend(topk_rows(subset, task_name, subset_name, score_col, True))
            profile = ranking_profile(subset, score_col, True)
            prefix_rows.append(
                {
                    "task": task_name,
                    "subset": subset_name,
                    **profile,
                    "positive_clean_prefix": clean_positive_prefix_from_score(subset, score_col, task),
                    "labels_used_for_policy_execution": False,
                    "policy_action": "diagnostic_probe_audit_only",
                }
            )

        calibration = compute_binary_metrics(scored.loc[subsets["calibration"], "final_label"], scored.loc[subsets["calibration"], score_col], task)
        heldout = compute_binary_metrics(scored.loc[subsets["heldout"], "final_label"], scored.loc[subsets["heldout"], score_col], task)
        split_gap_rows.append(
            {
                "task": task_name,
                "calibration_auc": calibration["auc"],
                "heldout_auc": heldout["auc"],
                "auc_gap_calibration_minus_heldout": diff(calibration["auc"], heldout["auc"]),
                "calibration_ap": calibration["ap"],
                "heldout_ap": heldout["ap"],
                "ap_gap_calibration_minus_heldout": diff(calibration["ap"], heldout["ap"]),
                "calibration_pairwise_accuracy": calibration["pairwise_accuracy"],
                "heldout_pairwise_accuracy": heldout["pairwise_accuracy"],
                "labels_used_for_policy_execution": False,
                "policy_action": "diagnostic_probe_audit_only",
            }
        )
        task_summary[task_name] = {
            "calibration": calibration,
            "heldout": heldout,
            "purpose": task["purpose"],
        }

    for score_col, task_name in (
        ("T1_safe_acceptability_score", "T1_safe_acceptability_low_harmful_order"),
        ("T2_utility_score", "T2_strict_utility_order"),
    ):
        for subset_name in ("full", "calibration", "validation", "heldout", "rank0", "rank1_topm", "topm_oracle_samples"):
            subset = scored[subsets[subset_name]].copy()
            topk_all.extend(topk_rows(subset, task_name, subset_name, score_col, True))
            profile = ranking_profile(subset, score_col, True)
            prefix_rows.append(
                {
                    "task": task_name,
                    "subset": subset_name,
                    **profile,
                    "positive_clean_prefix": "",
                    "labels_used_for_policy_execution": False,
                    "policy_action": "diagnostic_order_audit_only",
                }
            )

    return pairwise_rows, topk_all, prefix_rows, split_gap_rows, task_summary


def clean_positive_prefix_from_score(table: pd.DataFrame, score_col: str, task: dict[str, Any]) -> int:
    work = table[table[score_col].notna()].copy()
    work["_score"] = work[score_col].astype(float)
    positives = set(task["positive"])
    labels = work.sort_values("_score", ascending=False)["final_label"].map(normalize_label).tolist()
    return prefix_count(labels, lambda item: item in positives)


def diff(a: Any, b: Any) -> float | None:
    af = safe_float(a)
    bf = safe_float(b)
    if af is None or bf is None:
        return None
    return af - bf


def source_rank_rows(scored: pd.DataFrame, best_oracle: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (source, rank), group in scored.groupby(["source", "rank"], dropna=False):
        counts = label_counts(group["final_label"])
        t1 = compute_binary_metrics(group["final_label"], group["T1_harmful_vs_safe_score"], TASKS["T1_harmful_vs_safe"])
        t2 = compute_binary_metrics(group["final_label"], group["T2_beneficial_vs_no_risk_score"], TASKS["T2_beneficial_vs_no_risk"])
        rows.append(
            {
                "row_type": "source_rank_pool",
                "source": source,
                "rank": rank,
                "rows": int(len(group)),
                **counts,
                "harmful_vs_safe_auc": t1["auc"],
                "beneficial_vs_no_risk_auc": t2["auc"],
                "observability_auc_gap": diff(t1["auc"], t2["auc"]),
                "labels_used_for_policy_execution": False,
                "policy_action": "diagnostic_probe_audit_only",
            }
        )
    accepted = best_oracle[best_oracle["oracle_action"] == "accept_existing_candidate"].copy()
    for (source, rank), group in accepted.groupby(["selected_source", "selected_rank"], dropna=False):
        rows.append(
            {
                "row_type": "topm_oracle_selected_beneficial",
                "source": source,
                "rank": rank,
                "rows": int(len(group)),
                "beneficial": int(len(group)),
                "harmful": 0,
                "no_risk_change": 0,
                "label_missing": 0,
                "harmful_vs_safe_auc": "",
                "beneficial_vs_no_risk_auc": "",
                "observability_auc_gap": "",
                "labels_used_for_policy_execution": False,
                "policy_action": "offline_oracle_accounting_only",
            }
        )
    return rows


def hard_boundary_rows(
    scored: pd.DataFrame,
    stage23c: pd.DataFrame,
    stage23c3: pd.DataFrame,
    best_oracle: pd.DataFrame,
    c2_autopsy: pd.DataFrame,
    pairs: pd.DataFrame,
    triplets: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    candidate_scores = scored.set_index("candidate_id")[
        [f"{task}_score" for task in TASKS] + ["T1_safe_acceptability_score", "T2_utility_score", "final_label"]
    ].to_dict(orient="index")

    c_held = stage23c[stage23c["scene_split"] == "heldout"].copy()
    c_held["_score"] = to_number(c_held["chosen_moat_score"])
    c_false = c_held.sort_values("_score", ascending=False).head(500)
    c_false = c_false[c_false["chosen_label_for_audit_only"].map(normalize_label) == "no_risk_change"]
    c3_primary = stage23c3[stage23c3["score_variant"] == PRIMARY_C3_VARIANT].copy()
    c3_held = c3_primary[c3_primary["scene_split"] == "heldout"].copy()
    c3_held["_score"] = to_number(c3_held["chosen_score"])
    c3_top = c3_held.sort_values("_score", ascending=False).head(500)
    c3_harmful = c3_top[c3_top["chosen_label_for_audit_only"].map(normalize_label) == "harmful"]
    oracle_selected = best_oracle[best_oracle["oracle_action"] == "accept_existing_candidate"].copy()
    stage10_accept = scored[scored["policy_bucket_for_audit_only"] == "R0_safe_accept"].copy()

    pool_defs = {
        "stage23c_heldout_top500_no_risk_false_moat": set(c_false["chosen_candidate_id"]),
        "stage23c3_heldout_top500_harmful_introduced": set(c3_harmful["chosen_candidate_id"]),
        "stage10_accepted_332_anchor": set(stage10_accept["candidate_id"]),
        "stage22c_topm_oracle_selected_beneficial": set(oracle_selected["selected_candidate_id"]),
        "stage23c2_autopsy_rows": set(c2_autopsy["candidate_id"]) if "candidate_id" in c2_autopsy else set(),
    }
    for pool_name, ids in pool_defs.items():
        subset = scored[scored["candidate_id"].isin(ids)]
        counts = label_counts(subset["final_label"]) if not subset.empty else {label: 0 for label in (*LABELS, "label_missing")}
        rows.append(
            {
                "row_type": "hard_pool_summary",
                "pool": pool_name,
                "rows": int(len(subset)),
                **counts,
                "labels_used_for_policy_execution": False,
                "policy_action": "hard_boundary_audit_only",
            }
        )

    pair_rows = pairwise_from_pairs(pairs, candidate_scores)
    triplet_rows = pairwise_from_triplets(triplets, candidate_scores)
    rows.extend(pair_rows)
    rows.extend(triplet_rows)
    summary = {
        "stage23c_heldout_top500_no_risk_false_moat": int(len(pool_defs["stage23c_heldout_top500_no_risk_false_moat"])),
        "stage23c3_heldout_top500_harmful_introduced": int(len(pool_defs["stage23c3_heldout_top500_harmful_introduced"])),
        "stage10_accepted_332_anchor": int(len(pool_defs["stage10_accepted_332_anchor"])),
        "stage22c_topm_oracle_selected_beneficial": int(len(pool_defs["stage22c_topm_oracle_selected_beneficial"])),
        "stage23c2_autopsy_rows": int(len(pool_defs["stage23c2_autopsy_rows"])),
        "hard_pair_rows": int(len(pair_rows)),
        "hard_triplet_rows": int(len(triplet_rows)),
    }
    return rows, summary


def pairwise_from_pairs(pairs: pd.DataFrame, candidate_scores: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    accum: dict[tuple[str, str], list[int]] = defaultdict(list)
    for _, pair in pairs.iterrows():
        cid_a = str(pair.get("positive_candidate_id", ""))
        cid_b = str(pair.get("negative_candidate_id", ""))
        label_a = normalize_label(pair.get("positive_label"))
        label_b = normalize_label(pair.get("negative_label"))
        for task_name, task in TASKS.items():
            cmp_value = compare_pair(cid_a, label_a, cid_b, label_b, f"{task_name}_score", task, candidate_scores)
            if cmp_value is not None:
                accum[(str(pair.get("pair_type", "")), task_name)].append(cmp_value)
    for (pair_type, task_name), values in accum.items():
        rows.append(
            {
                "row_type": "hard_pair_score_accuracy",
                "pool": pair_type,
                "task": task_name,
                "rows": len(values),
                "pairwise_accuracy": sum(values) / len(values) if values else None,
                "labels_used_for_policy_execution": False,
                "policy_action": "hard_pair_diagnostic_audit_only",
            }
        )
    return rows


def pairwise_from_triplets(triplets: pd.DataFrame, candidate_scores: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    accum: dict[tuple[str, str], list[int]] = defaultdict(list)
    for _, triplet in triplets.iterrows():
        cid_a = str(triplet.get("positive_beneficial_id", ""))
        cid_b = str(triplet.get("unsafe_neighbor_id", ""))
        label_a = "beneficial"
        label_b = normalize_label(triplet.get("unsafe_neighbor_label"))
        for task_name, task in TASKS.items():
            cmp_value = compare_pair(cid_a, label_a, cid_b, label_b, f"{task_name}_score", task, candidate_scores)
            if cmp_value is not None:
                accum[(str(triplet.get("triplet_type", "")), task_name)].append(cmp_value)
    for (triplet_type, task_name), values in accum.items():
        rows.append(
            {
                "row_type": "hard_triplet_score_accuracy",
                "pool": triplet_type,
                "task": task_name,
                "rows": len(values),
                "pairwise_accuracy": sum(values) / len(values) if values else None,
                "labels_used_for_policy_execution": False,
                "policy_action": "hard_triplet_diagnostic_audit_only",
            }
        )
    return rows


def compare_pair(
    cid_a: str,
    label_a: str,
    cid_b: str,
    label_b: str,
    score_col: str,
    task: dict[str, Any],
    candidate_scores: dict[str, dict[str, Any]],
) -> int | None:
    positives = set(task["positive"])
    negatives = set(task["negative"])
    if label_a in positives and label_b in negatives:
        pos_id, neg_id = cid_a, cid_b
    elif label_b in positives and label_a in negatives:
        pos_id, neg_id = cid_b, cid_a
    else:
        return None
    if pos_id not in candidate_scores or neg_id not in candidate_scores:
        return None
    pos_score = safe_float(candidate_scores[pos_id].get(score_col))
    neg_score = safe_float(candidate_scores[neg_id].get(score_col))
    if pos_score is None or neg_score is None:
        return None
    if pos_score == neg_score:
        return 0.5
    return 1 if pos_score > neg_score else 0


def build_audit_md(report: dict[str, Any]) -> str:
    gap = report["observability_gap"]
    lines = [
        "# Stage24-A Observability Gap Audit",
        "",
        "Stage24-A is a diagnostic audit. It does not train RUDA, select a policy threshold, add accepts, or change Stage10 / Stage18I.",
        "",
        "## Main Observation",
        "",
        report["main_observation"],
        "",
        "## Key Held-Out Readings",
        "",
        f"- Harmful-vs-safe held-out AUC: `{gap.get('harmful_vs_safe_heldout_auc')}`",
        f"- Beneficial-vs-no-risk held-out AUC: `{gap.get('beneficial_vs_no_risk_heldout_auc')}`",
        f"- Safe prefix from low-harmful ordering: `{gap.get('heldout_safe_prefix_from_t1')}`",
        f"- Beneficial clean prefix from utility ordering: `{gap.get('heldout_beneficial_prefix_from_t2')}`",
        f"- Stage23-C held-out false moat rows: `{gap.get('stage23c_heldout_false_moat_no_risk')}`",
        "",
        "## Boundary",
        "",
        "- `policy_changed=false`",
        "- `threshold_retuned=false`",
        "- `new_accepts=0`",
        "- `new_model_trained_for_policy=false`",
        "- `labels_used_for_policy_execution=false`",
        "- `heldout_used_for_training=false`",
        "- `heldout_used_for_threshold_selection=false`",
        "",
        "## Outputs",
        "",
    ]
    for label, path in report["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    missing_inputs = [rel(path) for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    failures = [f"missing input: {path}" for path in missing_inputs]

    false_moat_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    topk_rows_out: list[dict[str, Any]] = []
    prefix_rows: list[dict[str, Any]] = []
    split_gap_rows: list[dict[str, Any]] = []
    source_rank_out: list[dict[str, Any]] = []
    hard_rows: list[dict[str, Any]] = []
    probe_summaries: dict[str, Any] = {}
    task_summary: dict[str, Any] = {}
    hard_summary: dict[str, Any] = {}
    reproduction_summary: dict[str, Any] = {}
    dataset_summary: dict[str, Any] = {}
    observability_gap: dict[str, Any] = {}

    if not missing_inputs:
        stage22a = read_csv_str(STAGE22A_CANDIDATES)
        stage22c_method = read_csv_str(STAGE22C_METHOD_TABLE)
        stage22c_topm = read_csv_str(STAGE22C_TOPM_LABELS)
        best_oracle = read_csv_str(STAGE22C_BEST_SOURCE_RANK)
        stage23b = read_csv_str(STAGE23B_EVIDENCE)
        stage23b_relation = read_csv_str(STAGE23B_RELATION)
        stage23c = read_csv_str(STAGE23C_ARBITRATION)
        stage23c3 = read_csv_str(STAGE23C3_ARBITRATION)
        c2_autopsy = read_csv_str(STAGE23C2_AUTOPSY)
        pairs = read_csv_str(STAGE23A_PAIRS)
        triplets = read_csv_str(STAGE23A_TRIPLETS)

        stage22c_report = read_json(STAGE22C_REPORT)
        stage23b_report = read_json(STAGE23B_REPORT)
        stage23c_report = read_json(STAGE23C_REPORT)
        stage23c3_report = read_json(STAGE23C3_REPORT)
        stage23c4_report = read_json(STAGE23C4_REPORT)
        stage23l_report = read_json(STAGE23L_REPORT)
        stage24_0_report = read_json(STAGE24_0_REPORT)

        false_moat_rows, reproduction_summary = reproduce_old_numbers(
            stage22c_report,
            stage22c_method,
            stage23c,
            stage23c3,
            stage23c4_report,
            stage23l_report,
        )
        if reproduction_summary.get("failed"):
            failures.append("Stage24-A cannot proceed because critical Stage22/23 reproductions failed")

        bank = build_candidate_bank(stage22a, stage22c_topm, stage23b)
        final_missing = int((bank["final_label"] == "label_missing").sum())
        if final_missing:
            failures.append(f"final label bank has missing labels: {final_missing}")
        model_columns, numeric_columns, categorical_columns = get_feature_columns(stage23b_report, stage23c_report, bank)
        _, probe_summaries, scored = train_task_probes(bank, model_columns, numeric_columns, categorical_columns)
        subsets = subset_definitions(scored, stage23b_relation, best_oracle)
        pairwise_rows, topk_rows_out, prefix_rows, split_gap_rows, task_summary = build_metric_tables(scored, subsets)
        source_rank_out = source_rank_rows(scored, best_oracle)
        hard_rows, hard_summary = hard_boundary_rows(scored, stage23c, stage23c3, best_oracle, c2_autopsy, pairs, triplets)

        t1_held = task_summary.get("T1_harmful_vs_safe", {}).get("heldout", {})
        t2_held = task_summary.get("T2_beneficial_vs_no_risk", {}).get("heldout", {})
        heldout = scored[subsets["heldout"]].copy()
        t1_safe_profile = ranking_profile(heldout, "T1_safe_acceptability_score", True)
        t2_utility_profile = ranking_profile(heldout, "T2_utility_score", True)
        auc_gap = diff(t1_held.get("auc"), t2_held.get("auc"))
        ap_gap = diff(t1_held.get("ap"), t2_held.get("ap"))
        observability_gap = {
            "harmful_vs_safe_heldout_auc": t1_held.get("auc"),
            "beneficial_vs_no_risk_heldout_auc": t2_held.get("auc"),
            "heldout_auc_gap_harmful_minus_utility": auc_gap,
            "harmful_vs_safe_heldout_ap": t1_held.get("ap"),
            "beneficial_vs_no_risk_heldout_ap": t2_held.get("ap"),
            "heldout_ap_gap_harmful_minus_utility": ap_gap,
            "heldout_safe_prefix_from_t1": t1_safe_profile["safe_nondegrading_prefix"],
            "heldout_beneficial_prefix_from_t2": t2_utility_profile["beneficial_clean_prefix"],
            "heldout_prefix_gap_safe_minus_beneficial": (
                t1_safe_profile["safe_nondegrading_prefix"] - t2_utility_profile["beneficial_clean_prefix"]
            ),
            "stage23c_heldout_false_moat_no_risk": hard_summary.get("stage23c_heldout_top500_no_risk_false_moat"),
            "stage23l_safe_nondegrading_prefix": int_value(
                (reproduction_summary.get("stage23l_stage23c_reinterpretation") or {}).get(
                    "safe_nondegrading_prefix_length"
                )
            ),
            "interpretation": "risk_more_observable_than_strict_utility"
            if auc_gap is not None and auc_gap > 0 and t1_safe_profile["safe_nondegrading_prefix"] > t2_utility_profile["beneficial_clean_prefix"]
            else "mixed_observability_gap",
        }
        dataset_summary = {
            "candidate_bank_rows": int(len(scored)),
            "candidate_bank_samples": int(scored["sample_token"].nunique()),
            "rank0_rows": int((scored["rank"] == "0").sum()),
            "rank1_topm_rows": int((scored["rank"] == "1").sum()),
            "final_label_missing": final_missing,
            "model_feature_columns": len(model_columns),
            "numeric_feature_columns": len(numeric_columns),
            "categorical_feature_columns": len(categorical_columns),
            "stage24_0_result_level": stage24_0_report.get("result_level"),
        }
    else:
        stage24_0_report = {}

    write_csv(FALSE_MOAT_TABLE, false_moat_rows)
    write_csv(PAIRWISE_TABLE, pairwise_rows)
    write_csv(TOPK_TABLE, topk_rows_out)
    write_csv(CLEAN_PREFIX_TABLE, prefix_rows)
    write_csv(SPLIT_GAP_TABLE, split_gap_rows)
    write_csv(SOURCE_RANK_TABLE, source_rank_out)
    write_csv(HARD_BOUNDARY_TABLE, hard_rows)

    ready = not failures
    gap_confirmed = observability_gap.get("interpretation") == "risk_more_observable_than_strict_utility"
    if not ready:
        result_level = "BlockedBeforeStage24A"
        recommended_next_stage = "repair Stage24-A input or reproduction failures, then rerun Stage24-A"
        main_observation = "Stage24-A did not complete because required inputs or critical reproductions failed."
    elif gap_confirmed:
        result_level = "ObservabilityGapConfirmedProceedStage24B"
        recommended_next_stage = "Stage24-B targeted utility evidence"
        main_observation = (
            "Pre-writeback evidence shows a risk-utility observability gap: harmful degradation is more observable "
            "than strict beneficial utility, while no-risk candidates remain the main false-moat mode."
        )
    else:
        result_level = "ObservabilityGapMixedReviewBeforeStage24B"
        recommended_next_stage = "review Stage24-A mixed observability evidence before Stage24-B"
        main_observation = (
            "Stage24-A completed as a diagnostic audit, but the measured risk-utility observability gap is mixed under "
            "the current calibration-only probes."
        )

    checks = {
        "policy_changed": False,
        "threshold_retuned": False,
        "threshold_selected_for_policy": False,
        "new_accepts": 0,
        "stage10_main_table_unchanged": True,
        "stage18i_supplement_table_unchanged": True,
        "generated_new_extrinsics": False,
        "downstream_rerun": False,
        "new_model_trained_for_policy": False,
        "diagnostic_probe_trained": bool(probe_summaries),
        "ruda_training_started": False,
        "labels_used_for_policy_execution": False,
        "heldout_used_for_training": False,
        "heldout_used_for_threshold_selection": False,
        "stage23d_entered": False,
        "stage24a_is_observability_gap_audit": True,
        "stage24a_is_policy_evidence": False,
        "critical_reproduction_failed": bool(reproduction_summary.get("failed")),
        "forbidden_execution_feature_keys": [],
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result_level,
        "main_verdict": result_level,
        "main_observation": main_observation,
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "new_model_trained_for_policy": False,
        "labels_used_for_policy_execution": False,
        "heldout_used_for_training": False,
        "heldout_used_for_threshold_selection": False,
        "dataset_summary": dataset_summary,
        "critical_number_reproduction_summary": reproduction_summary,
        "diagnostic_probe_summary": probe_summaries,
        "harmful_vs_safe": task_summary.get("T1_harmful_vs_safe", {}),
        "beneficial_vs_norisk": task_summary.get("T2_beneficial_vs_no_risk", {}),
        "beneficial_vs_harmful": task_summary.get("T3_beneficial_vs_harmful", {}),
        "norisk_vs_harmful": task_summary.get("T4_no_risk_vs_harmful", {}),
        "observability_gap": observability_gap,
        "hard_boundary_summary": hard_summary,
        "checks": checks,
        "claim_boundary": {
            "stage24a_is_diagnostic_observability_audit": True,
            "stage24a_is_not_ruda_training": True,
            "stage24a_is_not_executable_selector": True,
            "stage24a_selects_no_policy_threshold": True,
            "stage24a_adds_no_accepts": True,
            "offline_labels_are_training_and_audit_targets_only": True,
            "heldout_is_audit_only": True,
            "stage22c_oracle_remains_offline_upper_bound": True,
            "stage10_main_table_unchanged": True,
        },
        "recommended_next_stage": recommended_next_stage,
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "report": rel(REPORT),
            "pairwise_separability_table": rel(PAIRWISE_TABLE),
            "topk_objective_gap": rel(TOPK_TABLE),
            "clean_prefix_by_task": rel(CLEAN_PREFIX_TABLE),
            "split_gap_table": rel(SPLIT_GAP_TABLE),
            "source_rank_observability": rel(SOURCE_RANK_TABLE),
            "false_moat_reproduction": rel(FALSE_MOAT_TABLE),
            "hard_boundary_pair_audit": rel(HARD_BOUNDARY_TABLE),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }

    AUDIT_MD.write_text(build_audit_md(report), encoding="utf-8")
    write_json(REPORT, report)
    print(
        json.dumps(
            {
                "ready": ready,
                "result_level": result_level,
                "observability_gap": observability_gap,
                "recommended_next_stage": recommended_next_stage,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
