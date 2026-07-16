#!/usr/bin/env python3
"""Stage24-B targeted utility evidence audit.

This audit derives utility-realization evidence from existing pre-writeback
features. It is diagnostic only: it does not train RUDA, select an execution
threshold, add accepts, mutate Stage10 / Stage18I, generate extrinsics, or rerun
downstream evaluation.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


OUTPUTS = ROOT / "outputs"

STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22C_TOPM_LABELS = OUTPUTS / "stage22c_i2pnet_topm_effect_labels.csv"
STAGE22C_BEST_SOURCE_RANK = OUTPUTS / "stage22c_best_source_rank_oracle.csv"
STAGE22C_SOURCE_RANK_DISAGREEMENT = OUTPUTS / "stage22c_source_rank_disagreement.csv"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23C2_AUTOPSY = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE24A_REPORT = OUTPUTS / "stage24a_observability_gap_report.json"
STAGE24A_FALSE_MOAT = OUTPUTS / "stage24a_false_moat_reproduction.csv"
STAGE24A_HARD_BOUNDARY = OUTPUTS / "stage24a_hard_boundary_pair_audit.csv"

REPORT = OUTPUTS / "stage24b_targeted_utility_evidence_report.json"
SUPPORT_DELTA = OUTPUTS / "stage24b_support_realization_delta.csv"
NOOP_PROXY = OUTPUTS / "stage24b_noop_proxy_audit.csv"
TEMPORAL_PERSISTENCE = OUTPUTS / "stage24b_temporal_utility_persistence.csv"
MULTICAMERA_AGREEMENT = OUTPUTS / "stage24b_multicamera_causal_agreement.csv"
SPATIAL_COUPLING = OUTPUTS / "stage24b_risk_utility_spatial_coupling.csv"
SOURCE_RANK_CONTRAST = OUTPUTS / "stage24b_source_rank_contrast.csv"
FALSE_MOAT_SUPPRESSION = OUTPUTS / "stage24b_false_moat_suppression_diagnostic.csv"
AUDIT_MD = OUTPUTS / "stage24b_utility_evidence_audit.md"

STAGE = "stage24b_targeted_utility_evidence_audit"
SCHEMA_VERSION = "calibguard.stage24b_targeted_utility_evidence.v1"
LABELS = ("beneficial", "harmful", "no_risk_change")
TOPK_VALUES = (100, 200, 332, 500, 800, 1000)
RNG_SEED = 20260703

REQUIRED_INPUTS = [
    STAGE22A_CANDIDATES,
    STAGE22C_TOPM_LABELS,
    STAGE22C_BEST_SOURCE_RANK,
    STAGE22C_SOURCE_RANK_DISAGREEMENT,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23C2_AUTOPSY,
    STAGE24A_REPORT,
    STAGE24A_FALSE_MOAT,
    STAGE24A_HARD_BOUNDARY,
]

NUMERIC_INPUTS = [
    "pose_delta_rot_deg",
    "pose_delta_trans_m",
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
    "max_nonfront_risk",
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
]

ENGINEERED_FEATURES = [
    "support_realization_delta",
    "support_target_delta",
    "support_structure_delta",
    "noop_proxy_score",
    "pose_shift_proxy",
    "temporal_utility_persistence",
    "multicamera_causal_agreement",
    "spatial_conflict_proxy",
    "risk_utility_spatial_coupling",
]

MODEL_NUMERIC_FEATURES = ENGINEERED_FEATURES + [
    "max_support_gain",
    "max_target_gain",
    "primary_target_structure_support",
    "primary_safe_transition_support",
    "support_camera_count_ge_0_20",
    "primary_num_positive_cameras",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "front_free_space_crossing_tail",
    "front_boundary_damage_tail",
    "front_semantic_damage_tail",
    "front_risk_token_fraction",
    "max_nonfront_risk",
    "primary_max_camera_risk_tail",
]
MODEL_CATEGORICAL_FEATURES = [
    "source",
    "rank",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
]


def assert_model_feature_schema_clean(
    numeric_features: list[str] | tuple[str, ...] | None = None,
    categorical_features: list[str] | tuple[str, ...] | None = None,
    *,
    context: str = "Stage 24B targeted utility probe",
) -> None:
    numeric = MODEL_NUMERIC_FEATURES if numeric_features is None else numeric_features
    categorical = MODEL_CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    assert_no_prewriteback_leakage(
        {field: None for field in (*numeric, *categorical)},
        context=context,
    )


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


def clip01(value: Any) -> float:
    return max(0.0, min(1.0, as_float(value)))


def label_counts(labels: pd.Series | list[str]) -> dict[str, int]:
    counts = Counter(normalize_label(label) for label in labels)
    return {label: int(counts.get(label, 0)) for label in (*LABELS, "label_missing")}


def format_counts(counts: dict[str, Any]) -> str:
    return f"{int(counts.get('beneficial', 0) or 0)}/{int(counts.get('harmful', 0) or 0)}/{int(counts.get('no_risk_change', 0) or 0)}"


def safe_metric(labels: pd.Series, scores: pd.Series) -> dict[str, Any]:
    labels_norm = labels.map(normalize_label)
    mask = labels_norm.isin({"beneficial", "no_risk_change"}) & scores.notna()
    if int(mask.sum()) == 0:
        return {"rows": 0, "beneficial": 0, "no_risk_change": 0, "auc": None, "ap": None}
    y_true = (labels_norm[mask] == "beneficial").astype(int)
    y_score = scores[mask].astype(float)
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


def quantile_scale(series: pd.Series, q: float = 0.95, floor: float = 1e-9) -> float:
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return 1.0
    return max(float(vals.quantile(q)), floor)


def build_candidate_bank(stage22a: pd.DataFrame, stage22c_topm: pd.DataFrame, stage23b: pd.DataFrame) -> pd.DataFrame:
    bev_labels = stage22a[["candidate_id", "audit_label", "DeltaH_for_audit_only"]].copy()
    bev_labels["final_label_source"] = "stage22a_bevcalib_existing_topm_labels"
    i2p_labels = stage22c_topm[["candidate_id", "audit_label", "DeltaH_for_audit_only", "label_source"]].copy()
    i2p_labels = i2p_labels.rename(columns={"label_source": "final_label_source"})
    labels = pd.concat([bev_labels, i2p_labels], ignore_index=True).drop_duplicates("candidate_id", keep="last")
    labels = labels.rename(columns={"audit_label": "final_label", "DeltaH_for_audit_only": "final_delta_h_for_audit_only"})

    bank = stage23b.merge(labels, on="candidate_id", how="left")
    bank["final_label"] = bank["final_label"].map(normalize_label)
    bank["final_delta_h_for_audit_only"] = to_number(bank["final_delta_h_for_audit_only"])
    bank["rank"] = bank["rank"].astype(str)
    bank["source"] = bank["source"].astype(str)
    bank["scene_split"] = bank["scene_split"].astype(str)
    for col in NUMERIC_INPUTS:
        if col not in bank:
            bank[col] = np.nan
        bank[col] = to_number(bank[col])
    return bank


def derive_evidence_features(bank: pd.DataFrame) -> pd.DataFrame:
    out = bank.copy()
    rot_scale = quantile_scale(out["pose_delta_rot_deg"])
    trans_scale = quantile_scale(out["pose_delta_trans_m"])

    support_target = 0.55 * out["max_support_gain"].fillna(0.0) + 0.45 * out["max_target_gain"].fillna(0.0)
    support_structure = (
        0.45 * out["primary_target_structure_support"].fillna(0.0)
        + 0.35 * out["primary_safe_transition_support"].fillna(0.0)
        + 0.20 * out["primary_v6_safe_score"].fillna(0.0)
    )
    support_delta = 0.55 * support_target + 0.45 * support_structure

    pose_shift = 0.5 * (out["pose_delta_rot_deg"].fillna(0.0) / rot_scale) + 0.5 * (
        out["pose_delta_trans_m"].fillna(0.0) / trans_scale
    )
    pose_shift = pose_shift.clip(lower=0.0, upper=1.0)

    support_norm_scale = quantile_scale(support_delta, q=0.90)
    support_norm = (support_delta / support_norm_scale).clip(lower=0.0, upper=1.0)
    no_op = (pose_shift * (1.0 - support_norm)).clip(lower=0.0, upper=1.0)

    temporal = (
        0.40 * out["primary_safe_transition_support"].fillna(0.0)
        + 0.30 * out["primary_v6_safe_score"].fillna(0.0)
        + 0.20 * support_norm
        + 0.10 * (1.0 - out["front_risk_sweep_repeat_fraction"].fillna(0.0).clip(lower=0.0, upper=1.0))
    ).clip(lower=0.0, upper=1.0)

    camera_count = (out["support_camera_count_ge_0_20"].fillna(0.0) / 5.0).clip(lower=0.0, upper=1.0)
    primary_camera_count = (out["primary_num_positive_cameras"].fillna(0.0) / 5.0).clip(lower=0.0, upper=1.0)
    entropy = out["positive_camera_entropy"].fillna(0.0).clip(lower=0.0, upper=1.0)
    share_balance = (1.0 - out["best_camera_positive_share"].fillna(1.0).clip(lower=0.0, upper=1.0)).clip(lower=0.0, upper=1.0)
    multicam = (
        0.25 * camera_count
        + 0.25 * primary_camera_count
        + 0.20 * out["primary_multicam_positive_v6_1"].fillna(0.0).clip(lower=0.0, upper=1.0)
        + 0.15 * entropy
        + 0.15 * share_balance
    ).clip(lower=0.0, upper=1.0)

    spatial_conflict = (
        0.22 * out["front_free_space_crossing_tail"].fillna(0.0)
        + 0.22 * out["front_boundary_damage_tail"].fillna(0.0)
        + 0.16 * out["front_semantic_damage_tail"].fillna(0.0)
        + 0.14 * out["front_risk_token_fraction"].fillna(0.0)
        + 0.14 * out["max_nonfront_risk"].fillna(0.0)
        + 0.12 * out["primary_max_camera_risk_tail"].fillna(0.0)
    ).clip(lower=0.0, upper=1.0)
    spatial_coupling = (support_norm * (1.0 - spatial_conflict)).clip(lower=0.0, upper=1.0)

    out["support_target_delta"] = support_target
    out["support_structure_delta"] = support_structure
    out["support_realization_delta"] = support_delta
    out["pose_shift_proxy"] = pose_shift
    out["noop_proxy_score"] = no_op
    out["temporal_utility_persistence"] = temporal
    out["multicamera_causal_agreement"] = multicam
    out["spatial_conflict_proxy"] = spatial_conflict
    out["risk_utility_spatial_coupling"] = spatial_coupling
    out["source_rank_oracle_alignment_for_audit_only"] = 0.0
    return out


def add_source_rank_contrast(bank: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    out = bank.copy()
    oracle_map = oracle.set_index("sample_token").to_dict(orient="index") if not oracle.empty else {}
    contrast_values: dict[str, float] = {}
    for sample_token, group in out.groupby("sample_token", dropna=False):
        sample_oracle = oracle_map.get(sample_token, {})
        selected_source = str(sample_oracle.get("selected_source", ""))
        selected_rank = str(sample_oracle.get("selected_rank", ""))
        max_support = float(group["support_realization_delta"].max()) if not group.empty else 0.0
        max_coupling = float(group["risk_utility_spatial_coupling"].max()) if not group.empty else 0.0
        for _, row in group.iterrows():
            source_match = 1.0 if selected_source and row["source"] == selected_source else 0.0
            rank_match = 1.0 if selected_rank and str(row["rank"]) == selected_rank else 0.0
            support_margin = float(row["support_realization_delta"]) - max_support
            coupling_margin = float(row["risk_utility_spatial_coupling"]) - max_coupling
            contrast_values[row["candidate_id"]] = (
                0.35 * source_match
                + 0.25 * rank_match
                + 0.20 * support_margin
                + 0.20 * coupling_margin
            )
    out["source_rank_oracle_alignment_for_audit_only"] = out["candidate_id"].map(contrast_values).fillna(0.0)
    return out


def make_pipeline() -> Pipeline:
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
            ("num", numeric, MODEL_NUMERIC_FEATURES),
            ("cat", categorical, MODEL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear", C=1.0, random_state=RNG_SEED)
    return Pipeline(steps=[("pre", preprocessor), ("model", model)])


def train_targeted_probe(bank: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    scored = bank.copy()
    assert_model_feature_schema_clean()
    forbidden_model_features = [
        feature
        for feature in MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES
        if "oracle" in feature or "for_audit" in feature or "label" in feature or "DeltaH" in feature
    ]
    if forbidden_model_features:
        raise RuntimeError(f"forbidden diagnostic model features: {forbidden_model_features}")
    task_mask = scored["final_label"].isin({"beneficial", "no_risk_change"})
    train_mask = task_mask & (scored["scene_split"] == "calibration")
    train = scored[train_mask].copy()
    y = (train["final_label"] == "beneficial").astype(int)
    summary: dict[str, Any] = {
        "probe_role": "diagnostic_calibration_only",
        "train_split": "calibration",
        "train_rows": int(len(train)),
        "positive_beneficial": int(y.sum()),
        "negative_no_risk_change": int(len(y) - y.sum()),
        "model_numeric_features": MODEL_NUMERIC_FEATURES,
        "model_categorical_features": MODEL_CATEGORICAL_FEATURES,
    }
    if int(y.sum()) == 0 or int(len(y) - y.sum()) == 0:
        scored["stage24b_utility_realization_score"] = np.nan
        summary["trained"] = False
        return scored, summary
    pipeline = make_pipeline()
    pipeline.fit(train[MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES], y)
    scored["stage24b_utility_realization_score"] = pipeline.predict_proba(
        scored[MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES]
    )[:, 1]
    summary["trained"] = True
    return scored, summary


def summary_by_group(table: pd.DataFrame, feature_names: list[str], evidence_family: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups = ["full", "calibration", "validation", "heldout"]
    for group_name in groups:
        subset = table if group_name == "full" else table[table["scene_split"] == group_name]
        for label, label_group in subset.groupby("final_label", dropna=False):
            if normalize_label(label) == "label_missing":
                continue
            row: dict[str, Any] = {
                "evidence_family": evidence_family,
                "subset": group_name,
                "label": normalize_label(label),
                "rows": int(len(label_group)),
                **label_counts(label_group["final_label"]),
                "labels_used_for_policy_execution": False,
                "policy_action": "targeted_utility_evidence_audit_only",
            }
            for feature in feature_names:
                vals = pd.to_numeric(label_group[feature], errors="coerce").dropna()
                row[f"{feature}_mean"] = float(vals.mean()) if not vals.empty else None
                row[f"{feature}_median"] = float(vals.median()) if not vals.empty else None
                row[f"{feature}_p90"] = float(vals.quantile(0.90)) if not vals.empty else None
            rows.append(row)
    return rows


def noop_rows(table: pd.DataFrame) -> list[dict[str, Any]]:
    rows = summary_by_group(table, ["noop_proxy_score", "pose_shift_proxy", "support_realization_delta"], "no_op_proxy")
    top = table.sort_values("noop_proxy_score", ascending=False).head(1000)
    for _, item in top.iterrows():
        rows.append(
            {
                "evidence_family": "no_op_proxy_top_rows",
                "subset": item["scene_split"],
                "label": item["final_label"],
                "rows": 1,
                "candidate_id": item["candidate_id"],
                "sample_token": item["sample_token"],
                "source": item["source"],
                "rank": item["rank"],
                "noop_proxy_score": item["noop_proxy_score"],
                "pose_shift_proxy": item["pose_shift_proxy"],
                "support_realization_delta": item["support_realization_delta"],
                "risk_utility_spatial_coupling": item["risk_utility_spatial_coupling"],
                "labels_used_for_policy_execution": False,
                "policy_action": "top_noop_proxy_examples_only",
            }
        )
    return rows


def source_rank_rows(table: pd.DataFrame, relation: pd.DataFrame, oracle: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    relation_map = relation.set_index("sample_token").to_dict(orient="index") if not relation.empty else {}
    oracle_map = oracle.set_index("sample_token").to_dict(orient="index") if not oracle.empty else {}
    for sample_token, group in table.groupby("sample_token", dropna=False):
        rel_row = relation_map.get(sample_token, {})
        oracle_row = oracle_map.get(sample_token, {})
        best = group.sort_values("stage24b_utility_realization_score", ascending=False).iloc[0]
        rank0 = group[group["rank"] == "0"].copy()
        bev_rank0 = rank0[rank0["source"] == "BEVCalib-natural"]
        i2p_rank0 = rank0[rank0["source"] == "I2PNet-natural"]
        counts = label_counts(group["final_label"])
        rows.append(
            {
                "sample_token": sample_token,
                "scene_split": best["scene_split"],
                "source_relation_category_for_audit_only": rel_row.get("source_relation_category_for_audit_only", ""),
                "oracle_action": oracle_row.get("oracle_action", ""),
                "oracle_selected_candidate_id": oracle_row.get("selected_candidate_id", ""),
                "oracle_selected_source": oracle_row.get("selected_source", ""),
                "oracle_selected_rank": oracle_row.get("selected_rank", ""),
                "stage24b_best_score_candidate_for_sample": best["candidate_id"],
                "stage24b_best_source": best["source"],
                "stage24b_best_rank": best["rank"],
                "stage24b_best_label_for_audit_only": best["final_label"],
                "stage24b_best_score": best["stage24b_utility_realization_score"],
                "stage24b_best_support_realization_delta": best["support_realization_delta"],
                "stage24b_best_risk_utility_spatial_coupling": best["risk_utility_spatial_coupling"],
                "stage24b_best_noop_proxy_score": best["noop_proxy_score"],
                "bevcalib_rank0_score": bev_rank0["stage24b_utility_realization_score"].iloc[0] if not bev_rank0.empty else "",
                "bevcalib_rank0_label_for_audit_only": bev_rank0["final_label"].iloc[0] if not bev_rank0.empty else "",
                "i2pnet_rank0_score": i2p_rank0["stage24b_utility_realization_score"].iloc[0] if not i2p_rank0.empty else "",
                "i2pnet_rank0_label_for_audit_only": i2p_rank0["final_label"].iloc[0] if not i2p_rank0.empty else "",
                "candidate_rows_for_sample": int(len(group)),
                **counts,
                "stage24b_matches_oracle_candidate_for_audit_only": bool(
                    str(best["candidate_id"]) == str(oracle_row.get("selected_candidate_id", ""))
                ),
                "labels_used_for_policy_execution": False,
                "policy_action": "sample_level_source_rank_contrast_audit_only",
            }
        )
    return rows


def ranking_diagnostics(table: pd.DataFrame, c2_autopsy: pd.DataFrame, stage24a: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    baseline = (stage24a.get("observability_gap") or {})
    baseline_auc = as_float(baseline.get("beneficial_vs_no_risk_heldout_auc"), 0.6861)
    baseline_ap = as_float(baseline.get("beneficial_vs_no_risk_heldout_ap"), 0.1457)
    false_moat_ids = set(c2_autopsy["candidate_id"]) if "candidate_id" in c2_autopsy else set()

    metrics_by_subset: dict[str, Any] = {}
    for subset_name in ("full", "calibration", "validation", "heldout"):
        subset = table if subset_name == "full" else table[table["scene_split"] == subset_name]
        metric = safe_metric(subset["final_label"], subset["stage24b_utility_realization_score"])
        metrics_by_subset[subset_name] = metric
        rows.append(
            {
                "row_type": "beneficial_vs_no_risk_metric",
                "subset": subset_name,
                **metric,
                "stage24a_baseline_heldout_auc": baseline_auc if subset_name == "heldout" else "",
                "stage24a_baseline_heldout_ap": baseline_ap if subset_name == "heldout" else "",
                "labels_used_for_policy_execution": False,
                "policy_action": "diagnostic_probe_audit_only",
            }
        )

    heldout_rank0 = table[(table["scene_split"] == "heldout") & (table["rank"] == "0")].copy()
    heldout_rank0 = heldout_rank0.sort_values("stage24b_utility_realization_score", ascending=False)
    heldout_all = table[table["scene_split"] == "heldout"].copy().sort_values("stage24b_utility_realization_score", ascending=False)

    all_labels = heldout_all["final_label"].tolist()
    rank0_labels = heldout_rank0["final_label"].tolist()
    false_moat_total = len(false_moat_ids)
    for k in TOPK_VALUES:
        top_all = heldout_all.head(k)
        top_rank0 = heldout_rank0.head(k)
        counts_all = label_counts(top_all["final_label"])
        counts_rank0 = label_counts(top_rank0["final_label"])
        false_moat_remaining = len(set(top_rank0["candidate_id"]) & false_moat_ids)
        false_moat_suppressed = false_moat_total - false_moat_remaining
        rows.append(
            {
                "row_type": "heldout_all_topk",
                "subset": "heldout_all_candidates",
                "top_k": k,
                **counts_all,
                "accepted": int(len(top_all)),
                "benefit_rate": counts_all["beneficial"] / len(top_all) if len(top_all) else None,
                "harmful_rate": counts_all["harmful"] / len(top_all) if len(top_all) else None,
                "false_moat_rate": counts_all["no_risk_change"] / len(top_all) if len(top_all) else None,
                "beneficial_clean_prefix": clean_prefix(all_labels),
                "first_harmful_rank": first_rank(all_labels, "harmful"),
                "first_no_risk_rank": first_rank(all_labels, "no_risk_change"),
                "stage23c2_false_moat_total": false_moat_total,
                "stage23c2_false_moat_remaining_topk": "",
                "stage23c2_false_moat_suppressed": "",
                "stage23c2_false_moat_suppression_rate": "",
                "labels_used_for_policy_execution": False,
                "policy_action": "diagnostic_order_audit_only",
            }
        )
        rows.append(
            {
                "row_type": "heldout_rank0_topk_false_moat_suppression",
                "subset": "heldout_rank0_candidates",
                "top_k": k,
                **counts_rank0,
                "accepted": int(len(top_rank0)),
                "benefit_rate": counts_rank0["beneficial"] / len(top_rank0) if len(top_rank0) else None,
                "harmful_rate": counts_rank0["harmful"] / len(top_rank0) if len(top_rank0) else None,
                "false_moat_rate": counts_rank0["no_risk_change"] / len(top_rank0) if len(top_rank0) else None,
                "beneficial_clean_prefix": clean_prefix(rank0_labels),
                "first_harmful_rank": first_rank(rank0_labels, "harmful"),
                "first_no_risk_rank": first_rank(rank0_labels, "no_risk_change"),
                "stage23c2_false_moat_total": false_moat_total,
                "stage23c2_false_moat_remaining_topk": false_moat_remaining,
                "stage23c2_false_moat_suppressed": false_moat_suppressed,
                "stage23c2_false_moat_suppression_rate": (
                    false_moat_suppressed / false_moat_total if false_moat_total else None
                ),
                "labels_used_for_policy_execution": False,
                "policy_action": "diagnostic_order_audit_only",
            }
        )

    heldout_metric = metrics_by_subset.get("heldout", {})
    heldout_rank0_top500 = heldout_rank0.head(500)
    rank0_top500_counts = label_counts(heldout_rank0_top500["final_label"])
    remaining_top500 = len(set(heldout_rank0_top500["candidate_id"]) & false_moat_ids)
    suppressed_top500 = false_moat_total - remaining_top500
    summary = {
        "stage24a_beneficial_vs_no_risk_heldout_auc": baseline_auc,
        "stage24a_beneficial_vs_no_risk_heldout_ap": baseline_ap,
        "stage24b_beneficial_vs_no_risk_heldout_auc": heldout_metric.get("auc"),
        "stage24b_beneficial_vs_no_risk_heldout_ap": heldout_metric.get("ap"),
        "auc_delta_vs_stage24a": None
        if heldout_metric.get("auc") is None
        else float(heldout_metric["auc"] - baseline_auc),
        "ap_delta_vs_stage24a": None
        if heldout_metric.get("ap") is None
        else float(heldout_metric["ap"] - baseline_ap),
        "heldout_all_beneficial_clean_prefix": clean_prefix(all_labels),
        "heldout_rank0_beneficial_clean_prefix": clean_prefix(rank0_labels),
        "heldout_rank0_top500_counts": rank0_top500_counts,
        "stage23c2_false_moat_total": false_moat_total,
        "stage23c2_false_moat_remaining_in_stage24b_rank0_top500": remaining_top500,
        "stage23c2_false_moat_suppressed_from_stage24b_rank0_top500": suppressed_top500,
        "stage23c2_false_moat_suppression_rate": suppressed_top500 / false_moat_total if false_moat_total else None,
    }
    return rows, summary


def build_audit_md(report: dict[str, Any]) -> str:
    d = report["stage24b_diagnostic_summary"]
    lines = [
        "# Stage24-B Targeted Utility Evidence Audit",
        "",
        "Stage24-B is a diagnostic utility-evidence audit. It does not train RUDA, select an execution threshold, add accepts, change Stage10 / Stage18I, generate extrinsics, or rerun downstream.",
        "",
        "## Main Reading",
        "",
        report["main_observation"],
        "",
        "## Key Held-Out Readings",
        "",
        f"- Stage24-A beneficial-vs-no-risk AUC/AP: `{d.get('stage24a_beneficial_vs_no_risk_heldout_auc')}` / `{d.get('stage24a_beneficial_vs_no_risk_heldout_ap')}`",
        f"- Stage24-B beneficial-vs-no-risk AUC/AP: `{d.get('stage24b_beneficial_vs_no_risk_heldout_auc')}` / `{d.get('stage24b_beneficial_vs_no_risk_heldout_ap')}`",
        f"- Held-out rank0 top-500 counts: `{format_counts(d.get('heldout_rank0_top500_counts') or {})}`",
        f"- Stage23-C2 false moat suppression rate in held-out rank0 top-500: `{d.get('stage23c2_false_moat_suppression_rate')}`",
        f"- Held-out all-candidate beneficial clean prefix: `{d.get('heldout_all_beneficial_clean_prefix')}`",
        "",
        "## Boundary",
        "",
        "- `policy_changed=false`",
        "- `threshold_retuned=false`",
        "- `threshold_selected_for_policy=false`",
        "- `new_accepts=0`",
        "- `ruda_training_started=false`",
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

    support_rows: list[dict[str, Any]] = []
    noop_out: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    multicam_rows: list[dict[str, Any]] = []
    spatial_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    false_moat_rows: list[dict[str, Any]] = []
    probe_summary: dict[str, Any] = {}
    diagnostic_summary: dict[str, Any] = {}
    dataset_summary: dict[str, Any] = {}
    stage24a = read_json(STAGE24A_REPORT)

    if not missing_inputs:
        stage22a = read_csv_str(STAGE22A_CANDIDATES)
        stage22c_topm = read_csv_str(STAGE22C_TOPM_LABELS)
        oracle = read_csv_str(STAGE22C_BEST_SOURCE_RANK)
        relation = read_csv_str(STAGE23B_RELATION)
        stage23b = read_csv_str(STAGE23B_EVIDENCE)
        c2_autopsy = read_csv_str(STAGE23C2_AUTOPSY)

        bank = build_candidate_bank(stage22a, stage22c_topm, stage23b)
        bank = derive_evidence_features(bank)
        bank = add_source_rank_contrast(bank, oracle)
        scored, probe_summary = train_targeted_probe(bank)

        support_rows = summary_by_group(
            scored,
            ["support_realization_delta", "support_target_delta", "support_structure_delta", "stage24b_utility_realization_score"],
            "support_realization_delta",
        )
        noop_out = noop_rows(scored)
        temporal_rows = summary_by_group(
            scored,
            ["temporal_utility_persistence", "primary_safe_transition_support", "primary_v6_safe_score", "stage24b_utility_realization_score"],
            "temporal_utility_persistence",
        )
        multicam_rows = summary_by_group(
            scored,
            ["multicamera_causal_agreement", "support_camera_count_ge_0_20", "primary_num_positive_cameras", "positive_camera_entropy"],
            "multicamera_causal_agreement",
        )
        spatial_rows = summary_by_group(
            scored,
            ["risk_utility_spatial_coupling", "spatial_conflict_proxy", "support_realization_delta", "stage24b_utility_realization_score"],
            "risk_utility_spatial_coupling",
        )
        source_rows = source_rank_rows(scored, relation, oracle)
        false_moat_rows, diagnostic_summary = ranking_diagnostics(scored, c2_autopsy, stage24a)

        dataset_summary = {
            "candidate_bank_rows": int(len(scored)),
            "candidate_bank_samples": int(scored["sample_token"].nunique()),
            "final_label_missing": int((scored["final_label"] == "label_missing").sum()),
            "rank0_rows": int((scored["rank"] == "0").sum()),
            "rank1_topm_rows": int((scored["rank"] == "1").sum()),
            "heldout_rows": int((scored["scene_split"] == "heldout").sum()),
            "heldout_rank0_rows": int(((scored["scene_split"] == "heldout") & (scored["rank"] == "0")).sum()),
            "targeted_evidence_features": ENGINEERED_FEATURES,
            "model_numeric_features": MODEL_NUMERIC_FEATURES,
            "model_categorical_features": MODEL_CATEGORICAL_FEATURES,
        }
        if dataset_summary["final_label_missing"]:
            failures.append(f"final label bank has missing labels: {dataset_summary['final_label_missing']}")

    write_csv(SUPPORT_DELTA, support_rows)
    write_csv(NOOP_PROXY, noop_out)
    write_csv(TEMPORAL_PERSISTENCE, temporal_rows)
    write_csv(MULTICAMERA_AGREEMENT, multicam_rows)
    write_csv(SPATIAL_COUPLING, spatial_rows)
    write_csv(SOURCE_RANK_CONTRAST, source_rows)
    write_csv(FALSE_MOAT_SUPPRESSION, false_moat_rows)

    ready = not failures
    auc_delta = diagnostic_summary.get("auc_delta_vs_stage24a")
    ap_delta = diagnostic_summary.get("ap_delta_vs_stage24a")
    suppression_rate = diagnostic_summary.get("stage23c2_false_moat_suppression_rate")
    clean_prefix = int(diagnostic_summary.get("heldout_all_beneficial_clean_prefix") or 0)
    top500_counts = diagnostic_summary.get("heldout_rank0_top500_counts") or {}
    no_harmful_top500 = int(top500_counts.get("harmful", 0) or 0) == 0

    pass_criteria = {
        "heldout_auc_above_stage24a": auc_delta is not None and auc_delta > 0.0,
        "heldout_ap_above_stage24a": ap_delta is not None and ap_delta > 0.0,
        "stage23c2_false_moat_suppression_at_least_50pct": suppression_rate is not None and suppression_rate >= 0.50,
        "beneficial_clean_prefix_at_least_200": clean_prefix >= 200,
        "no_harmful_in_heldout_rank0_top500": no_harmful_top500,
        "prewriteback_legality_audit_passed": ready,
    }
    pass_ready = ready and all(pass_criteria.values())

    if not ready:
        result_level = "BlockedBeforeStage24B"
        recommended_next_stage = "repair Stage24-B inputs, then rerun targeted utility evidence audit"
        main_observation = "Stage24-B did not complete because required inputs were missing or label materialization was incomplete."
    elif pass_ready:
        result_level = "TargetedUtilityEvidencePassProceedToRUDAPlanning"
        recommended_next_stage = "Stage24-C RUDA planning with Stage24-B evidence frozen as diagnostic support"
        main_observation = (
            "Stage24-B targeted utility evidence improves held-out beneficial-vs-no-risk separability and suppresses "
            "the Stage23-C no-risk false moat under the diagnostic gate."
        )
    else:
        result_level = "TargetedUtilityEvidenceMixedStillBlocked"
        recommended_next_stage = "redesign utility realization evidence before RUDA training"
        main_observation = (
            "Stage24-B derives targeted utility realization evidence, but the diagnostic gate is still not strong enough "
            "to justify RUDA selector training."
        )

    checks = {
        "policy_changed": False,
        "threshold_retuned": False,
        "threshold_selected_for_policy": False,
        "diagnostic_threshold_or_topk_used_for_audit_only": True,
        "new_accepts": 0,
        "stage10_main_table_unchanged": True,
        "stage18i_supplement_table_unchanged": True,
        "generated_new_extrinsics": False,
        "downstream_rerun": False,
        "ruda_training_started": False,
        "new_model_trained_for_policy": False,
        "diagnostic_probe_trained": bool(probe_summary.get("trained")),
        "labels_used_for_policy_execution": False,
        "heldout_used_for_training": False,
        "heldout_used_for_threshold_selection": False,
        "stage23d_entered": False,
        "stage24b_is_targeted_utility_evidence_audit": True,
        "stage24b_is_policy_evidence": False,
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
        "diagnostic_probe_summary": probe_summary,
        "stage24b_diagnostic_summary": diagnostic_summary,
        "pass_criteria": pass_criteria,
        "checks": checks,
        "claim_boundary": {
            "stage24b_is_diagnostic_targeted_utility_evidence_audit": True,
            "stage24b_is_not_ruda_training": True,
            "stage24b_is_not_executable_selector": True,
            "stage24b_selects_no_policy_threshold": True,
            "stage24b_adds_no_accepts": True,
            "offline_labels_are_training_and_audit_targets_only": True,
            "heldout_is_audit_only": True,
            "stage10_main_table_unchanged": True,
        },
        "recommended_next_stage": recommended_next_stage,
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "report": rel(REPORT),
            "support_realization_delta": rel(SUPPORT_DELTA),
            "noop_proxy_audit": rel(NOOP_PROXY),
            "temporal_utility_persistence": rel(TEMPORAL_PERSISTENCE),
            "multicamera_causal_agreement": rel(MULTICAMERA_AGREEMENT),
            "risk_utility_spatial_coupling": rel(SPATIAL_COUPLING),
            "source_rank_contrast": rel(SOURCE_RANK_CONTRAST),
            "false_moat_suppression_diagnostic": rel(FALSE_MOAT_SUPPRESSION),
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
                "stage24b_diagnostic_summary": diagnostic_summary,
                "pass_criteria": pass_criteria,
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
