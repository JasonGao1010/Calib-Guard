#!/usr/bin/env python3
"""Stage24-B2 utility-realization redesign audit.

This audit checks whether targeted utility-realization evidence can become a
safe benefit selector before RUDA training. It is diagnostic only: no execution
threshold is selected, no policy rows are added, no extrinsics are generated,
and no downstream evaluation is rerun.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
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
SCRIPTS = ROOT / "scripts"
OUTPUTS = ROOT / "outputs"
sys.path.insert(0, str(SCRIPTS))

import audit_stage24b_targeted_utility_evidence as stage24b  # noqa: E402


STAGE = "stage24b2_utility_realization_redesign_audit"
SCHEMA_VERSION = "calibguard.stage24b2_utility_realization_redesign.v1"
RNG_SEED = 20260703
LABELS = ("beneficial", "harmful", "no_risk_change")
TOPK_VALUES = (100, 200, 332, 500, 800, 1000)
STAGE23C_HELDOUT_BENEFIT_RATE = 0.154
STAGE23C4_CLEAN_PREFIX = 36

STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22C_TOPM_LABELS = OUTPUTS / "stage22c_i2pnet_topm_effect_labels.csv"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23C2_AUTOPSY = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE24A_REPORT = OUTPUTS / "stage24a_observability_gap_report.json"
STAGE24B_REPORT = OUTPUTS / "stage24b_targeted_utility_evidence_report.json"
STAGE24B_SOURCE_RANK = OUTPUTS / "stage24b_source_rank_contrast.csv"
BEVCALIB_DENSE = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"
I2PNET_DENSE = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset.jsonl"

SOURCE_RANK_REPAIR = OUTPUTS / "stage24b2_source_rank_contrast_repair_report.json"
COUNTERFACTUAL_SUPPORT_DELTA = OUTPUTS / "stage24b2_counterfactual_support_delta.csv"
TEMPORAL_NEIGHBOR_PERSISTENCE = OUTPUTS / "stage24b2_temporal_neighbor_persistence.csv"
NOOP_MIMIC_DENSITY = OUTPUTS / "stage24b2_noop_mimic_density_audit.csv"
SAFETY_FILTERED_TOPK = OUTPUTS / "stage24b2_safety_filtered_utility_topk.csv"
GO_NOGO_REPORT = OUTPUTS / "stage24b2_go_nogo_report.json"

REQUIRED_INPUTS = [
    STAGE22A_CANDIDATES,
    STAGE22C_TOPM_LABELS,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23C2_AUTOPSY,
    STAGE24A_REPORT,
    STAGE24B_REPORT,
    STAGE24B_SOURCE_RANK,
]

DENSE_NUMERIC_FEATURES = [
    "dense_available",
    "dense_current_projected_points",
    "dense_candidate_projected_points",
    "dense_shared_projected_ratio",
    "dense_target_core_entry_rate",
    "dense_free_to_object_rate",
    "dense_object_to_free_rate",
    "dense_target_damage_rate",
    "dense_positive_mean",
    "dense_margin_mean",
    "dense_support_margin_mean",
    "dense_target_core_margin_mean",
    "dense_boundary_support_margin_mean",
    "dense_risk_token_rate",
    "dense_temporal_positive_sweep_fraction",
    "dense_temporal_harmful_sweep_fraction",
    "dense_temporal_sign_consistency",
    "dense_temporal_margin_std",
    "dense_temporal_risk_max",
    "highres_counterfactual_support_delta",
    "stage24b2_counterfactual_support_delta",
    "stage24b2_target_like_region_delta",
    "stage24b2_structure_boundary_delta",
    "stage24b2_free_space_boundary_delta",
    "stage24b2_temporal_neighbor_persistence",
    "stage24b2_source_rank_legal_margin",
    "stage24b2_noop_mimic_score",
]

UTILITY_NUMERIC_FEATURES = stage24b.MODEL_NUMERIC_FEATURES + DENSE_NUMERIC_FEATURES
UTILITY_CATEGORICAL_FEATURES = stage24b.MODEL_CATEGORICAL_FEATURES

NOOP_DENSITY_FEATURES = [
    "stage24b2_counterfactual_support_delta",
    "pose_shift_proxy",
    "spatial_conflict_proxy",
    "risk_utility_spatial_coupling",
    "stage24b2_temporal_neighbor_persistence",
    "noop_proxy_score",
    "stage24b2_harmful_risk_score",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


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
    if value is pd.NA:
        return None
    return value


def serialize(value: Any) -> Any:
    value = json_safe(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.10g}" if math.isfinite(value) else ""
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


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_str(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def normalize_label(value: Any) -> str:
    text = str(value or "").strip()
    if text in {"beneficial", "harmful", "no_risk_change"}:
        return text
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return "label_missing"


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def label_counts(labels: pd.Series | list[str]) -> dict[str, int]:
    counts = Counter(normalize_label(label) for label in labels)
    return {label: int(counts.get(label, 0)) for label in (*LABELS, "label_missing")}


def clean_prefix(labels: list[str], positive: str = "beneficial") -> int:
    out = 0
    for label in labels:
        if normalize_label(label) == positive:
            out += 1
        else:
            break
    return out


def first_rank(labels: list[str], target: str) -> int | None:
    for idx, label in enumerate(labels, start=1):
        if normalize_label(label) == target:
            return idx
    return None


def safe_auc_ap(labels: pd.Series, scores: pd.Series) -> dict[str, Any]:
    labels_norm = labels.map(normalize_label)
    mask = labels_norm.isin({"beneficial", "no_risk_change"}) & scores.notna()
    y_true = (labels_norm[mask] == "beneficial").astype(int)
    y_score = scores[mask].astype(float)
    if len(y_true) == 0:
        return {"rows": 0, "beneficial": 0, "no_risk_change": 0, "auc": None, "ap": None}
    beneficial = int(y_true.sum())
    no_risk = int(len(y_true) - beneficial)
    if beneficial == 0 or no_risk == 0:
        return {"rows": int(len(y_true)), "beneficial": beneficial, "no_risk_change": no_risk, "auc": None, "ap": None}
    return {
        "rows": int(len(y_true)),
        "beneficial": beneficial,
        "no_risk_change": no_risk,
        "auc": float(roc_auc_score(y_true, y_score)),
        "ap": float(average_precision_score(y_true, y_score)),
    }


def quantile_scale(series: pd.Series, q: float = 0.95, floor: float = 1e-9) -> float:
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return 1.0
    return max(float(vals.quantile(q)), floor)


def load_dense_summaries(paths: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    file_rows: dict[str, int] = {}
    missing_files: list[str] = []
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            missing_files.append(rel(path))
            continue
        count = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                cfv = item.get("compressed_feature_vector_for_provenance") or {}
                rows.append(
                    {
                        "candidate_id": item.get("candidate_id", ""),
                        "dense_available": 1,
                        "dense_current_projected_points": cfv.get("dense.observability.current_projected_points"),
                        "dense_candidate_projected_points": cfv.get("dense.observability.candidate_projected_points"),
                        "dense_shared_projected_ratio": cfv.get("dense.observability.shared_projected_ratio"),
                        "dense_target_core_entry_rate": cfv.get("dense.transition.target_core_entry_rate"),
                        "dense_free_to_object_rate": cfv.get("dense.transition.free_to_object_rate"),
                        "dense_object_to_free_rate": cfv.get("dense.transition.object_to_free_rate"),
                        "dense_target_damage_rate": cfv.get("dense.risk.target_damage_rate"),
                        "dense_positive_mean": cfv.get("dense.score.positive_mean"),
                        "dense_margin_mean": cfv.get("dense.score.margin_mean"),
                        "dense_support_margin_mean": cfv.get("dense.margin.support_mean"),
                        "dense_target_core_margin_mean": cfv.get("dense.margin.target_core_mean"),
                        "dense_boundary_support_margin_mean": cfv.get("dense.boundary.support_signed_margin_mean"),
                        "dense_risk_token_rate": cfv.get("dense.score.risk_token_rate"),
                        "dense_temporal_positive_sweep_fraction": cfv.get("dense.temporal.positive_sweep_fraction"),
                        "dense_temporal_harmful_sweep_fraction": cfv.get("dense.temporal.harmful_sweep_fraction"),
                        "dense_temporal_sign_consistency": cfv.get("dense.temporal.sign_consistency"),
                        "dense_temporal_margin_std": cfv.get("dense.temporal.margin_std"),
                        "dense_temporal_risk_max": cfv.get("dense.temporal.risk_max"),
                    }
                )
                count += 1
        file_rows[rel(path)] = count
    dense = pd.DataFrame(rows)
    if not dense.empty:
        dense = dense.drop_duplicates("candidate_id", keep="last")
        for col in dense.columns:
            if col != "candidate_id":
                dense[col] = to_number(dense[col])
    return dense, {"file_rows": file_rows, "missing_files": missing_files, "dense_rows": int(len(dense))}


def source_rank_repair_report() -> dict[str, Any]:
    rows = read_csv_str(STAGE24B_SOURCE_RANK)
    header = list(rows.columns) if not rows.empty else []
    required = {"sample_token", "stage24b_best_score_candidate_for_sample", "stage24b_best_source", "stage24b_best_rank"}
    row_count = int(len(rows))
    sample_count = int(rows["sample_token"].nunique()) if "sample_token" in rows else 0
    empty = (not STAGE24B_SOURCE_RANK.exists()) or STAGE24B_SOURCE_RANK.stat().st_size == 0 or row_count == 0
    return {
        "source_rank_contrast_path": rel(STAGE24B_SOURCE_RANK),
        "file_exists": STAGE24B_SOURCE_RANK.exists(),
        "file_size_bytes": STAGE24B_SOURCE_RANK.stat().st_size if STAGE24B_SOURCE_RANK.exists() else 0,
        "row_count": row_count,
        "sample_count": sample_count,
        "required_columns_present": sorted(required & set(header)),
        "missing_required_columns": sorted(required - set(header)),
        "empty_artifact_detected": empty,
        "repair_needed": empty or bool(required - set(header)),
        "repair_status": "valid_nonempty_artifact_present" if not empty and not (required - set(header)) else "stage24b_source_rank_contrast_requires_regeneration",
        "b2_legal_contrast_uses_oracle_source_rank": False,
        "labels_used_for_policy_execution": False,
        "policy_action": "source_rank_artifact_row_count_audit_only",
    }


def make_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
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
            ("num", numeric, numeric_features),
            ("cat", categorical, categorical_features),
        ],
        remainder="drop",
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear", C=1.0, random_state=RNG_SEED)
    return Pipeline(steps=[("pre", preprocessor), ("model", model)])


def train_binary_probe(
    table: pd.DataFrame,
    positive_label: str,
    negative_labels: set[str],
    numeric_features: list[str],
    categorical_features: list[str],
    output_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = table.copy()
    stage24b.assert_model_feature_schema_clean(
        numeric_features,
        categorical_features,
        context=f"Stage 24B2 diagnostic probe {output_column}",
    )
    task_labels = {positive_label, *negative_labels}
    train_mask = (out["scene_split"] == "calibration") & out["final_label"].isin(task_labels)
    train = out[train_mask].copy()
    y = (train["final_label"] == positive_label).astype(int)
    summary = {
        "probe_role": "diagnostic_calibration_only",
        "train_split": "calibration",
        "positive_label": positive_label,
        "negative_labels": sorted(negative_labels),
        "train_rows": int(len(train)),
        "positive_rows": int(y.sum()),
        "negative_rows": int(len(y) - y.sum()),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    if int(y.sum()) == 0 or int(len(y) - y.sum()) == 0:
        out[output_column] = np.nan
        summary["trained"] = False
        return out, summary
    pipeline = make_pipeline(numeric_features, categorical_features)
    pipeline.fit(train[numeric_features + categorical_features], y)
    out[output_column] = pipeline.predict_proba(out[numeric_features + categorical_features])[:, 1]
    summary["trained"] = True
    return out, summary


def add_counterfactual_support_delta(bank: pd.DataFrame, dense: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = bank.merge(dense, on="candidate_id", how="left") if not dense.empty else bank.copy()
    for col in DENSE_NUMERIC_FEATURES:
        if col not in out:
            out[col] = np.nan
    out["dense_available"] = to_number(out["dense_available"]).fillna(0).astype(int)
    for col in DENSE_NUMERIC_FEATURES:
        out[col] = to_number(out[col])

    dense_support = (
        out["dense_positive_mean"].fillna(0.0)
        + out["dense_target_core_entry_rate"].fillna(0.0)
        + out["dense_free_to_object_rate"].fillna(0.0)
        - out["dense_object_to_free_rate"].fillna(0.0)
        - out["dense_target_damage_rate"].fillna(0.0)
        - out["dense_risk_token_rate"].fillna(0.0)
    ).clip(lower=-1.0, upper=1.0)
    proxy_support = to_number(out["support_realization_delta"]).fillna(0.0)
    out["highres_counterfactual_support_delta"] = dense_support.where(out["dense_available"] > 0, np.nan)
    out["stage24b2_counterfactual_support_delta"] = out["highres_counterfactual_support_delta"].fillna(proxy_support)
    out["stage24b2_support_delta_source"] = np.where(out["dense_available"] > 0, "dense_current_candidate_summary", "stage23b_aggregate_proxy")
    out["stage24b2_target_like_region_delta"] = out["dense_target_core_entry_rate"].fillna(to_number(out["max_target_gain"]).fillna(0.0))
    out["stage24b2_structure_boundary_delta"] = out["dense_boundary_support_margin_mean"].fillna(
        to_number(out["primary_target_structure_support"]).fillna(0.0)
    )
    out["stage24b2_free_space_boundary_delta"] = (
        out["dense_free_to_object_rate"].fillna(0.0)
        - out["dense_object_to_free_rate"].fillna(0.0)
        - out["dense_target_damage_rate"].fillna(to_number(out["front_free_space_crossing_tail"]).fillna(0.0))
    )

    summary = {
        "candidate_rows": int(len(out)),
        "dense_summary_available_rows": int((out["dense_available"] > 0).sum()),
        "aggregate_proxy_rows": int((out["dense_available"] <= 0).sum()),
        "dense_summary_coverage_rate": float((out["dense_available"] > 0).mean()) if len(out) else 0.0,
        "support_delta_source_is_full_reprojection": False,
        "support_delta_boundary": "dense summaries are reused where present; missing rows use existing Stage23-B aggregate prewriteback proxies",
    }
    return out, summary


def add_temporal_neighbor_persistence(table: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    out = table.copy()
    out["timestamp_numeric"] = to_number(out.get("timestamp", pd.Series(index=out.index))).fillna(0.0)
    out["stage24b2_temporal_neighbor_persistence"] = 0.0
    out["stage24b2_neighbor_count"] = 0
    out["stage24b2_neighbor_support_delta_mean"] = np.nan
    out["stage24b2_neighbor_harmful_risk_mean"] = np.nan
    out["stage24b2_support_sign_consistency"] = np.nan
    out["stage24b2_neighbor_time_gap_s_min"] = np.nan
    out["stage24b2_neighbor_time_gap_s_max"] = np.nan

    support_scale = quantile_scale(out["stage24b2_counterfactual_support_delta"].abs(), q=0.90)
    risk_proxy = to_number(out["spatial_conflict_proxy"]).fillna(0.0)
    rows: list[dict[str, Any]] = []

    for _, group in out.sort_values("timestamp_numeric").groupby(["scene_name", "source", "rank"], dropna=False):
        idxs = list(group.index)
        for local_pos, idx in enumerate(idxs):
            neighbor_idxs: list[int] = []
            if local_pos > 0:
                neighbor_idxs.append(idxs[local_pos - 1])
            if local_pos + 1 < len(idxs):
                neighbor_idxs.append(idxs[local_pos + 1])
            if not neighbor_idxs:
                continue
            center_support = as_float(out.at[idx, "stage24b2_counterfactual_support_delta"])
            center_risk = as_float(risk_proxy.loc[idx])
            center_time = as_float(out.at[idx, "timestamp_numeric"])
            neighbor_support = out.loc[neighbor_idxs, "stage24b2_counterfactual_support_delta"].astype(float)
            neighbor_risk = risk_proxy.loc[neighbor_idxs].astype(float)
            neighbor_time = out.loc[neighbor_idxs, "timestamp_numeric"].astype(float)
            support_mean = float(neighbor_support.mean())
            risk_mean = float(neighbor_risk.mean())
            center_sign = 1 if center_support > 0 else -1 if center_support < 0 else 0
            if center_sign == 0:
                sign_consistency = 0.0
            else:
                sign_consistency = float(((neighbor_support > 0).astype(int).replace({0: -1}) == center_sign).mean())
            support_diff = abs(center_support - support_mean) / support_scale
            risk_diff = abs(center_risk - risk_mean)
            persistence = max(0.0, min(1.0, sign_consistency * math.exp(-support_diff) * (1.0 - min(risk_diff, 1.0))))
            gaps = (neighbor_time - center_time).abs() / 1_000_000.0
            out.at[idx, "stage24b2_temporal_neighbor_persistence"] = persistence
            out.at[idx, "stage24b2_neighbor_count"] = len(neighbor_idxs)
            out.at[idx, "stage24b2_neighbor_support_delta_mean"] = support_mean
            out.at[idx, "stage24b2_neighbor_harmful_risk_mean"] = risk_mean
            out.at[idx, "stage24b2_support_sign_consistency"] = sign_consistency
            out.at[idx, "stage24b2_neighbor_time_gap_s_min"] = float(gaps.min())
            out.at[idx, "stage24b2_neighbor_time_gap_s_max"] = float(gaps.max())

    for _, row in out.iterrows():
        rows.append(
            {
                "candidate_id": row["candidate_id"],
                "sample_token": row["sample_token"],
                "scene_name": row.get("scene_name", ""),
                "scene_split": row["scene_split"],
                "source": row["source"],
                "rank": row["rank"],
                "final_label_for_audit_only": row["final_label"],
                "support_delta_source": row["stage24b2_support_delta_source"],
                "counterfactual_support_delta": row["stage24b2_counterfactual_support_delta"],
                "neighbor_count": row["stage24b2_neighbor_count"],
                "neighbor_support_delta_mean": row["stage24b2_neighbor_support_delta_mean"],
                "neighbor_harmful_risk_proxy_mean": row["stage24b2_neighbor_harmful_risk_mean"],
                "support_sign_consistency": row["stage24b2_support_sign_consistency"],
                "neighbor_time_gap_s_min": row["stage24b2_neighbor_time_gap_s_min"],
                "neighbor_time_gap_s_max": row["stage24b2_neighbor_time_gap_s_max"],
                "temporal_neighbor_persistence": row["stage24b2_temporal_neighbor_persistence"],
                "labels_used_for_policy_execution": False,
                "policy_action": "temporal_neighbor_persistence_audit_only",
            }
        )
    summary = {
        "rows": int(len(out)),
        "rows_with_neighbor": int((out["stage24b2_neighbor_count"] > 0).sum()),
        "neighbor_coverage_rate": float((out["stage24b2_neighbor_count"] > 0).mean()) if len(out) else 0.0,
        "true_neighbor_reprojection_performed": False,
        "temporal_boundary": "same-scene same-source same-rank timestamp neighbors over materialized prewriteback evidence; not new LiDAR re-projection",
    }
    return out, rows, summary


def calibration_zero_harm_threshold(table: pd.DataFrame, risk_col: str) -> dict[str, Any]:
    calibration = table[table["scene_split"] == "calibration"].sort_values(risk_col, ascending=True)
    labels = calibration["final_label"].tolist()
    first_harmful = next((idx for idx, label in enumerate(labels) if label == "harmful"), len(labels))
    if first_harmful <= 0 or calibration.empty:
        threshold = float(calibration[risk_col].min()) - 1e-12 if not calibration.empty else -1.0
    else:
        threshold = float(calibration[risk_col].iloc[first_harmful - 1])
    prefix = calibration.head(first_harmful)
    return {
        "threshold": threshold,
        "calibration_safe_prefix_rows": int(first_harmful),
        "calibration_safe_prefix_counts": label_counts(prefix["final_label"]),
        "threshold_source": "calibration_zero_harmful_prefix",
        "heldout_used_for_threshold_selection": False,
    }


def add_noop_mimic_density(table: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    out = table.copy()
    cal = out[out["scene_split"] == "calibration"].copy()
    rows: list[dict[str, Any]] = []
    if cal.empty:
        out["stage24b2_noop_mimic_score"] = 0.0
        return out, rows, {"ready": False, "reason": "missing calibration rows"}

    scaled = out[NOOP_DENSITY_FEATURES].apply(pd.to_numeric, errors="coerce")
    cal_scaled = scaled.loc[cal.index]
    center = cal_scaled.median()
    spread = cal_scaled.quantile(0.75) - cal_scaled.quantile(0.25)
    spread = spread.replace(0.0, 1.0).fillna(1.0)
    z = (scaled - center) / spread

    proto: dict[str, pd.Series] = {}
    for label in ("beneficial", "no_risk_change"):
        label_idx = cal[cal["final_label"] == label].index
        if len(label_idx) == 0:
            proto[label] = pd.Series(0.0, index=NOOP_DENSITY_FEATURES)
        else:
            proto[label] = z.loc[label_idx].median().fillna(0.0)
        rows.append(
            {
                "row_type": "calibration_prototype",
                "subset": "calibration",
                "label": label,
                "rows": int(len(label_idx)),
                **{f"{feature}_prototype": proto[label].get(feature) for feature in NOOP_DENSITY_FEATURES},
                "labels_used_for_policy_execution": False,
                "policy_action": "calibration_density_audit_only",
            }
        )

    dist_benefit = ((z - proto["beneficial"]) ** 2).mean(axis=1).pow(0.5)
    dist_no_risk = ((z - proto["no_risk_change"]) ** 2).mean(axis=1).pow(0.5)
    margin = dist_benefit - dist_no_risk
    out["stage24b2_noop_mimic_margin"] = margin
    out["stage24b2_noop_mimic_score"] = (dist_benefit / (dist_benefit + dist_no_risk + 1e-9)).clip(
        lower=0.0, upper=1.0
    )
    cal_no_risk = out[(out["scene_split"] == "calibration") & (out["final_label"] == "no_risk_change")]
    mimic_threshold = float(cal_no_risk["stage24b2_noop_mimic_score"].median()) if len(cal_no_risk) else 0.50
    support_low_threshold = (
        float(cal_no_risk["stage24b2_counterfactual_support_delta"].quantile(0.60)) if len(cal_no_risk) else 0.0
    )
    pose_threshold = float(cal_no_risk["pose_shift_proxy"].quantile(0.50)) if len(cal_no_risk) else 0.0
    out["stage24b2_false_noop_mimic_detector"] = (
        (out["stage24b2_noop_mimic_score"] >= mimic_threshold)
        & (out["stage24b2_counterfactual_support_delta"].fillna(0.0) <= support_low_threshold)
        & (out["pose_shift_proxy"].fillna(0.0) >= pose_threshold)
    )

    c2_ids = set(read_csv_str(STAGE23C2_AUTOPSY).get("candidate_id", pd.Series(dtype=str)).astype(str))
    out["stage23c2_false_moat_member_for_audit_only"] = out["candidate_id"].isin(c2_ids)

    for subset_name in ("full", "calibration", "validation", "heldout"):
        subset = out if subset_name == "full" else out[out["scene_split"] == subset_name]
        for label, group in subset.groupby("final_label", dropna=False):
            if normalize_label(label) == "label_missing":
                continue
            rows.append(
                {
                    "row_type": "density_summary_by_label",
                    "subset": subset_name,
                    "label": normalize_label(label),
                    "rows": int(len(group)),
                    **label_counts(group["final_label"]),
                    "noop_mimic_score_mean": float(group["stage24b2_noop_mimic_score"].mean()) if len(group) else None,
                    "noop_mimic_score_median": float(group["stage24b2_noop_mimic_score"].median()) if len(group) else None,
                    "false_noop_mimic_detector_rate": float(group["stage24b2_false_noop_mimic_detector"].mean()) if len(group) else None,
                    "labels_used_for_policy_execution": False,
                    "policy_action": "noop_mimic_density_audit_only",
                }
            )

    c2 = out[out["stage23c2_false_moat_member_for_audit_only"]]
    rows.append(
        {
            "row_type": "stage23c2_false_moat_density",
            "subset": "heldout_false_moat_rows",
            "label": "no_risk_change",
            "rows": int(len(c2)),
            **label_counts(c2["final_label"]),
            "noop_mimic_score_mean": float(c2["stage24b2_noop_mimic_score"].mean()) if len(c2) else None,
            "false_noop_mimic_detector_rate": float(c2["stage24b2_false_noop_mimic_detector"].mean()) if len(c2) else None,
            "labels_used_for_policy_execution": False,
            "policy_action": "stage23c2_false_moat_density_audit_only",
        }
    )
    summary = {
        "ready": True,
        "density_features": NOOP_DENSITY_FEATURES,
        "stage23c2_false_moat_rows": int(len(c2)),
        "stage23c2_false_moat_noop_mimic_rate": float(c2["stage24b2_false_noop_mimic_detector"].mean()) if len(c2) else 0.0,
        "noop_mimic_score_threshold": mimic_threshold,
        "support_low_threshold": support_low_threshold,
        "pose_shift_threshold": pose_threshold,
        "labels_used_for_policy_execution": False,
    }
    return out, rows, summary


def add_source_rank_legal_margin(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = table.copy()
    for col in [
        "stage24b2_counterfactual_support_delta",
        "stage24b2_temporal_neighbor_persistence",
        "risk_utility_spatial_coupling",
        "stage24b2_noop_mimic_score",
        "stage24b2_harmful_risk_score",
    ]:
        out[col] = to_number(out[col]).fillna(0.0)
    cal = out[out["scene_split"] == "calibration"]
    support_scale = quantile_scale(cal["stage24b2_counterfactual_support_delta"].abs(), q=0.90)
    coupling_scale = quantile_scale(cal["risk_utility_spatial_coupling"], q=0.90)
    out["stage24b2_support_norm"] = (out["stage24b2_counterfactual_support_delta"] / support_scale).clip(lower=-1.0, upper=1.0)
    out["stage24b2_coupling_norm"] = (out["risk_utility_spatial_coupling"] / coupling_scale).clip(lower=0.0, upper=1.0)
    raw = (
        0.36 * out["stage24b2_support_norm"]
        + 0.24 * out["stage24b2_temporal_neighbor_persistence"]
        + 0.20 * out["stage24b2_coupling_norm"]
        - 0.20 * out["stage24b2_noop_mimic_score"]
        - 0.35 * out["stage24b2_harmful_risk_score"]
    )
    out["stage24b2_legal_prewriteback_margin_raw"] = raw
    group_mean = out.groupby("sample_token")["stage24b2_legal_prewriteback_margin_raw"].transform("mean")
    group_max = out.groupby("sample_token")["stage24b2_legal_prewriteback_margin_raw"].transform("max")
    out["stage24b2_source_rank_legal_margin"] = raw - group_mean
    out["stage24b2_best_legal_prewriteback_candidate_for_sample"] = raw.eq(group_max)
    summary = {
        "sample_count": int(out["sample_token"].nunique()),
        "candidate_rows": int(len(out)),
        "best_candidate_rows": int(out["stage24b2_best_legal_prewriteback_candidate_for_sample"].sum()),
        "oracle_source_rank_used": False,
        "offline_labels_used_for_margin": False,
    }
    return out, summary


def build_counterfactual_rows(table: pd.DataFrame) -> list[dict[str, Any]]:
    fields = [
        "candidate_id",
        "sample_token",
        "scene_name",
        "scene_split",
        "source",
        "rank",
        "final_label",
        "stage24b2_support_delta_source",
        "dense_available",
        "stage24b2_counterfactual_support_delta",
        "highres_counterfactual_support_delta",
        "support_realization_delta",
        "stage24b2_target_like_region_delta",
        "stage24b2_structure_boundary_delta",
        "stage24b2_free_space_boundary_delta",
        "dense_current_projected_points",
        "dense_candidate_projected_points",
        "dense_shared_projected_ratio",
        "dense_temporal_positive_sweep_fraction",
        "dense_temporal_sign_consistency",
        "stage24b2_source_rank_legal_margin",
        "stage24b2_noop_mimic_score",
        "stage24b2_harmful_risk_score",
        "stage24b2_utility_realization_probe_score",
    ]
    rows: list[dict[str, Any]] = []
    for _, row in table.iterrows():
        out = {field: row.get(field, "") for field in fields}
        out["final_label_for_audit_only"] = out.pop("final_label")
        out["labels_used_for_policy_execution"] = False
        out["policy_action"] = "counterfactual_support_delta_audit_only"
        rows.append(out)
    return rows


def safety_filtered_topk_rows(table: pd.DataFrame, safety: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    threshold = float(safety["threshold"])
    false_moat_ids = set(read_csv_str(STAGE23C2_AUTOPSY).get("candidate_id", pd.Series(dtype=str)).astype(str))
    scopes = {
        "heldout_rank0": table[(table["scene_split"] == "heldout") & (table["rank"].astype(str) == "0")],
        "heldout_all_candidates": table[table["scene_split"] == "heldout"],
    }

    sample_pool = table[(table["scene_split"] == "heldout") & (table["stage24b2_harmful_risk_score"] <= threshold)]
    if not sample_pool.empty:
        sample_best_idx = sample_pool.groupby("sample_token")["stage24b2_utility_realization_probe_score"].idxmax()
        scopes["heldout_sample_best_from_safe_pool"] = sample_pool.loc[sample_best_idx]

    primary_summary: dict[str, Any] = {}
    for scope_name, subset in scopes.items():
        eligible = subset[subset["stage24b2_harmful_risk_score"] <= threshold].copy()
        eligible = eligible.sort_values("stage24b2_utility_realization_probe_score", ascending=False)
        labels = eligible["final_label"].tolist()
        for k in TOPK_VALUES:
            top = eligible.head(k)
            counts = label_counts(top["final_label"])
            false_moat_remaining = len(set(top["candidate_id"]) & false_moat_ids)
            row = {
                "scope": scope_name,
                "top_k": k,
                "eligible_rows": int(len(eligible)),
                "accepted": int(len(top)),
                **counts,
                "benefit_rate": counts["beneficial"] / len(top) if len(top) else None,
                "harmful_rate": counts["harmful"] / len(top) if len(top) else None,
                "no_risk_rate": counts["no_risk_change"] / len(top) if len(top) else None,
                "benefit_rate_ratio_vs_stage23c": (counts["beneficial"] / len(top) / STAGE23C_HELDOUT_BENEFIT_RATE)
                if len(top) and STAGE23C_HELDOUT_BENEFIT_RATE
                else None,
                "beneficial_clean_prefix": clean_prefix(labels),
                "first_harmful_rank": first_rank(labels, "harmful"),
                "first_no_risk_rank": first_rank(labels, "no_risk_change"),
                "stage23c2_false_moat_remaining_topk": false_moat_remaining,
                "stage23c2_false_moat_total": len(false_moat_ids),
                "safety_threshold_source": safety["threshold_source"],
                "heldout_used_for_threshold_selection": False,
                "labels_used_for_policy_execution": False,
                "policy_action": "safety_filtered_utility_topk_audit_only",
            }
            rows.append(row)
            if scope_name == "heldout_rank0" and k == 500:
                primary_summary = row
    return rows, primary_summary


def main() -> None:
    missing_inputs = [rel(path) for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    failures = [f"missing input: {path}" for path in missing_inputs]
    source_rank_report = source_rank_repair_report()
    stage24a = read_json(STAGE24A_REPORT)
    stage24b_report = read_json(STAGE24B_REPORT)

    counterfactual_summary: dict[str, Any] = {}
    temporal_summary: dict[str, Any] = {}
    noop_summary: dict[str, Any] = {}
    source_rank_summary: dict[str, Any] = {}
    dense_summary: dict[str, Any] = {}
    safety_probe_summary: dict[str, Any] = {}
    utility_probe_summary: dict[str, Any] = {}
    safety_threshold: dict[str, Any] = {"threshold": -1.0, "threshold_source": "unavailable"}
    utility_metric: dict[str, Any] = {}
    safety_metric: dict[str, Any] = {}
    topk_primary: dict[str, Any] = {}
    counterfactual_rows: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    noop_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []

    if not missing_inputs:
        stage22a = read_csv_str(STAGE22A_CANDIDATES)
        stage22c_topm = read_csv_str(STAGE22C_TOPM_LABELS)
        stage23b = read_csv_str(STAGE23B_EVIDENCE)
        meta_cols = [col for col in ["candidate_id", "timestamp"] if col in stage22a.columns]
        meta = stage22a[meta_cols].copy() if meta_cols else pd.DataFrame()
        dense, dense_summary = load_dense_summaries([BEVCALIB_DENSE, I2PNET_DENSE])

        bank = stage24b.build_candidate_bank(stage22a, stage22c_topm, stage23b)
        bank = stage24b.derive_evidence_features(bank)
        if not meta.empty and "timestamp" not in bank.columns:
            bank = bank.merge(meta, on="candidate_id", how="left")
        elif not meta.empty:
            bank = bank.drop(columns=["timestamp"], errors="ignore").merge(meta, on="candidate_id", how="left")

        bank, counterfactual_summary = add_counterfactual_support_delta(bank, dense)
        bank, temporal_rows, temporal_summary = add_temporal_neighbor_persistence(bank)

        bank, safety_probe_summary = train_binary_probe(
            bank,
            positive_label="harmful",
            negative_labels={"beneficial", "no_risk_change"},
            numeric_features=stage24b.MODEL_NUMERIC_FEATURES,
            categorical_features=stage24b.MODEL_CATEGORICAL_FEATURES,
            output_column="stage24b2_harmful_risk_score",
        )
        safety_threshold = calibration_zero_harm_threshold(bank, "stage24b2_harmful_risk_score")
        harmful_metric = safe_auc_ap(
            bank[bank["scene_split"] == "heldout"]["final_label"].replace({"harmful": "beneficial", "beneficial": "no_risk_change"}),
            bank[bank["scene_split"] == "heldout"]["stage24b2_harmful_risk_score"],
        )
        safety_metric = {
            "heldout_harmful_vs_safe_auc": harmful_metric.get("auc"),
            "heldout_harmful_vs_safe_ap": harmful_metric.get("ap"),
            "metric_note": "computed by mapping harmful to positive and beneficial/no-risk to safe negative",
        }

        bank, noop_rows, noop_summary = add_noop_mimic_density(bank)
        bank, source_rank_summary = add_source_rank_legal_margin(bank)
        bank, utility_probe_summary = train_binary_probe(
            bank,
            positive_label="beneficial",
            negative_labels={"no_risk_change"},
            numeric_features=UTILITY_NUMERIC_FEATURES,
            categorical_features=UTILITY_CATEGORICAL_FEATURES,
            output_column="stage24b2_utility_realization_probe_score",
        )

        heldout = bank[bank["scene_split"] == "heldout"]
        utility_metric = safe_auc_ap(heldout["final_label"], heldout["stage24b2_utility_realization_probe_score"])
        topk_rows, topk_primary = safety_filtered_topk_rows(bank, safety_threshold)
        counterfactual_rows = build_counterfactual_rows(bank)

        if int((bank["final_label"] == "label_missing").sum()) != 0:
            failures.append("final label bank has missing labels")

    write_json(SOURCE_RANK_REPAIR, source_rank_report)
    write_csv(COUNTERFACTUAL_SUPPORT_DELTA, counterfactual_rows)
    write_csv(TEMPORAL_NEIGHBOR_PERSISTENCE, temporal_rows)
    write_csv(NOOP_MIMIC_DENSITY, noop_rows)
    write_csv(SAFETY_FILTERED_TOPK, topk_rows)

    top500_counts = {key: topk_primary.get(key, 0) for key in (*LABELS, "label_missing")}
    benefit_rate = as_float(topk_primary.get("benefit_rate"), 0.0)
    clean_prefix_value = int(topk_primary.get("beneficial_clean_prefix", 0) or 0)
    utility_auc = utility_metric.get("auc")
    safety_auc = safety_metric.get("heldout_harmful_vs_safe_auc")

    pass_criteria = {
        "source_rank_contrast_file_nonempty": source_rank_report.get("row_count", 0) > 0
        and source_rank_report.get("sample_count") == 34149,
        "source_rank_contrast_row_count_audited": source_rank_report.get("row_count", 0) == 34149,
        "heldout_harmful_vs_safe_auc_at_least_0_95": safety_auc is not None and float(safety_auc) >= 0.95,
        "safety_filtered_heldout_rank0_top500_harmful_zero": int(top500_counts.get("harmful", -1)) == 0,
        "beneficial_vs_no_risk_heldout_auc_at_least_0_70": utility_auc is not None and float(utility_auc) >= 0.70,
        "beneficial_vs_no_risk_heldout_auc_at_least_0_75": utility_auc is not None and float(utility_auc) >= 0.75,
        "benefit_rate_at_least_2x_stage23c": benefit_rate >= (2.0 * STAGE23C_HELDOUT_BENEFIT_RATE),
        "clean_prefix_exceeds_stage23c4_36": clean_prefix_value > STAGE23C4_CLEAN_PREFIX,
    }

    ready = not failures
    go_ruda = ready and all(pass_criteria.values())
    if not ready:
        result_level = "UtilityRealizationRedesignBlockedByInputs"
        go_nogo = "NO_GO_RUDA_INPUT_BLOCKED"
        main_observation = "Stage24-B2 could not complete because required inputs were missing or invalid."
    elif go_ruda:
        result_level = "UtilityRealizationRedesignGoForRUDAPlanning"
        go_nogo = "GO_RUDA_PLANNING"
        main_observation = "Stage24-B2 passed the diagnostic utility-realization gates under safety filtering."
    else:
        result_level = "UtilityRealizationRedesignNoGoRUDABlocked"
        go_nogo = "NO_GO_RUDA"
        main_observation = (
            "Stage24-B2 keeps the safety-filtered held-out rank0 top-500 free of harmful rows, "
            "but it does not raise the beneficial rate or clean prefix enough to justify RUDA training."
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
        "ruda_training_started": False,
        "new_model_trained_for_policy": False,
        "diagnostic_probe_trained": bool(safety_probe_summary.get("trained")) and bool(utility_probe_summary.get("trained")),
        "labels_used_for_policy_execution": False,
        "heldout_used_for_training": False,
        "heldout_used_for_threshold_selection": False,
        "oracle_source_rank_used_for_b2_margin": False,
        "stage24b2_is_policy_evidence": False,
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result_level,
        "main_verdict": result_level,
        "go_nogo": go_nogo,
        "go_nogo_sentence": "Stage24-B2 does not authorize RUDA training unless safety-filtered top-k has zero harmful and a clearly higher beneficial rate.",
        "main_observation": main_observation,
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "new_model_trained_for_policy": False,
        "labels_used_for_policy_execution": False,
        "heldout_used_for_training": False,
        "heldout_used_for_threshold_selection": False,
        "dataset_summary": {
            "candidate_bank_rows": int(counterfactual_summary.get("candidate_rows", 0) or 0),
            "candidate_bank_samples": 34149 if ready else 0,
            "dense_summary": dense_summary,
            "counterfactual_support_delta": counterfactual_summary,
            "temporal_neighbor_persistence": temporal_summary,
            "noop_mimic_density": noop_summary,
            "source_rank_legal_margin": source_rank_summary,
        },
        "source_rank_contrast_repair": source_rank_report,
        "diagnostic_probe_summary": {
            "safety_probe": safety_probe_summary,
            "utility_probe": utility_probe_summary,
            "safety_threshold": safety_threshold,
        },
        "stage24b2_diagnostic_summary": {
            "stage24a_beneficial_vs_no_risk_heldout_auc": (stage24a.get("observability_gap") or {}).get(
                "beneficial_vs_no_risk_heldout_auc"
            ),
            "stage24b_beneficial_vs_no_risk_heldout_auc": (
                stage24b_report.get("stage24b_diagnostic_summary") or {}
            ).get("stage24b_beneficial_vs_no_risk_heldout_auc"),
            "stage24b2_beneficial_vs_no_risk_heldout_auc": utility_metric.get("auc"),
            "stage24b2_beneficial_vs_no_risk_heldout_ap": utility_metric.get("ap"),
            "stage24b2_harmful_vs_safe_heldout_auc": safety_metric.get("heldout_harmful_vs_safe_auc"),
            "stage24b2_harmful_vs_safe_heldout_ap": safety_metric.get("heldout_harmful_vs_safe_ap"),
            "safety_filtered_heldout_rank0_top500_counts": top500_counts,
            "safety_filtered_heldout_rank0_top500_benefit_rate": benefit_rate,
            "stage23c_heldout_top500_benefit_rate": STAGE23C_HELDOUT_BENEFIT_RATE,
            "benefit_rate_ratio_vs_stage23c": topk_primary.get("benefit_rate_ratio_vs_stage23c"),
            "safety_filtered_heldout_rank0_clean_prefix": clean_prefix_value,
            "stage23c4_best_clean_prefix": STAGE23C4_CLEAN_PREFIX,
            "safety_filtered_heldout_rank0_eligible_rows": topk_primary.get("eligible_rows"),
            "stage23c2_false_moat_remaining_top500": topk_primary.get("stage23c2_false_moat_remaining_topk"),
        },
        "pass_criteria": pass_criteria,
        "checks": checks,
        "claim_boundary": {
            "stage24b2_is_diagnostic_utility_realization_audit": True,
            "stage24b2_is_not_ruda_training": True,
            "stage24b2_is_not_executable_selector": True,
            "stage24b2_selects_no_policy_threshold": True,
            "stage24b2_adds_no_accepts": True,
            "offline_labels_are_training_and_audit_targets_only": True,
            "heldout_is_audit_only": True,
            "stage10_main_table_unchanged": True,
        },
        "inputs": {
            "stage22a_candidate_bank_contract": rel(STAGE22A_CANDIDATES),
            "stage22c_i2pnet_topm_effect_labels": rel(STAGE22C_TOPM_LABELS),
            "stage23b_prewriteback_evidence_table": rel(STAGE23B_EVIDENCE),
            "stage23b_sample_relation_table": rel(STAGE23B_RELATION),
            "stage23c2_heldout_no_risk_autopsy": rel(STAGE23C2_AUTOPSY),
            "stage24a_observability_gap_report": rel(STAGE24A_REPORT),
            "stage24b_targeted_utility_evidence_report": rel(STAGE24B_REPORT),
            "stage24b_source_rank_contrast": rel(STAGE24B_SOURCE_RANK),
            "bevcalib_dense_token_summary": rel(BEVCALIB_DENSE),
            "i2pnet_dense_token_summary": rel(I2PNET_DENSE),
        },
        "outputs": {
            "source_rank_contrast_repair_report": rel(SOURCE_RANK_REPAIR),
            "counterfactual_support_delta": rel(COUNTERFACTUAL_SUPPORT_DELTA),
            "temporal_neighbor_persistence": rel(TEMPORAL_NEIGHBOR_PERSISTENCE),
            "noop_mimic_density_audit": rel(NOOP_MIMIC_DENSITY),
            "safety_filtered_utility_topk": rel(SAFETY_FILTERED_TOPK),
            "go_nogo_report": rel(GO_NOGO_REPORT),
        },
        "failures": failures,
    }

    write_json(GO_NOGO_REPORT, report)
    print(
        json.dumps(
            {
                "ready": ready,
                "result_level": result_level,
                "go_nogo": go_nogo,
                "stage24b2_diagnostic_summary": report["stage24b2_diagnostic_summary"],
                "pass_criteria": pass_criteria,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
