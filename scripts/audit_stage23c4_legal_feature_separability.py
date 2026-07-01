#!/usr/bin/env python3
"""Stage23-C4 legal-feature separability / representation bottleneck audit.

This stage asks whether the current legal pre-writeback feature space can
separate beneficial rows from no-risk false-moat rows.  It is a diagnostic
audit only: no executable selector is trained, no policy threshold is selected,
and no accept rows are added.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE23QA_REPORT = OUTPUTS / "stage23qa_substrate_integrity_report.json"
STAGE23B_REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23A_CANDIDATES = OUTPUTS / "stage23a_hard_boundary_candidates.csv"
STAGE23A_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
STAGE23A_TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
STAGE23A_SOURCE_DISAGREEMENT = OUTPUTS / "stage23a_source_disagreement_table.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C_SCORES = OUTPUTS / "stage23c_rank0_moat_scores.csv"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C_TOPK = OUTPUTS / "stage23c_rank0_topk_audit.csv"
STAGE23C2_REPORT = OUTPUTS / "stage23c2_no_risk_contamination_report.json"
STAGE23C2_AUTOPSY = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE23C2_REASONS = OUTPUTS / "stage23c2_false_moat_reason_table.csv"
STAGE23C2_SPLIT_DISTRIBUTION = OUTPUTS / "stage23c2_split_score_distribution.csv"
STAGE23C3_REPORT = OUTPUTS / "stage23c3_split_stability_report.json"
STAGE23C3_SCORES = OUTPUTS / "stage23c3_no_gain_head_scores.csv"
STAGE23C3_ARBITRATION = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
STAGE23C3_CLEAN_PREFIX = OUTPUTS / "stage23c3_clean_prefix_audit.csv"
STAGE23C3_SUPPRESSION = OUTPUTS / "stage23c3_norisk_suppression_audit.csv"
STAGE23C3_HARD_PAIR_TRIPLET = OUTPUTS / "stage23c3_hard_pair_triplet_audit.csv"
STAGE10_19_LOCKED_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_23_NEAREST = OUTPUTS / "stage10_23_nearest_neighbor_ambiguity.csv"
STAGE21C_FULL = OUTPUTS / "stage21c_full_audit.csv"
STAGE21C_I2PNET = OUTPUTS / "stage21c_i2pnet_audit.csv"
STAGE21E_SUBSET = OUTPUTS / "stage21e_subset_manifest.csv"

NEIGHBOR_AUDIT = OUTPUTS / "stage23c4_feature_space_neighbor_audit.csv"
SEPARABILITY_AUDIT = OUTPUTS / "stage23c4_feature_family_separability.csv"
C3_DELTA_AUTOPSY = OUTPUTS / "stage23c4_c3_delta_autopsy.csv"
ANCHOR_VS_FALSE_MOAT = OUTPUTS / "stage23c4_stage10_anchor_vs_false_moat.csv"
CLEAN_PREFIX_UPPER_BOUND = OUTPUTS / "stage23c4_clean_prefix_upper_bound.csv"
REPORT = OUTPUTS / "stage23c4_representation_bottleneck_report.json"
AUDIT_MD = OUTPUTS / "stage23c4_representation_bottleneck_audit.md"

STAGE = "stage23c4_legal_feature_separability_audit"
SCHEMA_VERSION = "calibguard.stage23c4_legal_feature_separability.v1"
RNG_SEED = 20260702
LABELS = ("beneficial", "harmful", "no_risk_change")
RANK0_SOURCES = ("BEVCalib-natural", "I2PNet-natural")
PRIMARY_C3_VARIANT = "c3_split_stable_no_gain_conservative"
TOPK_VALUES = (100, 332, 500)
KNN_K = 10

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

STAGE23C3_SCORE_COLUMNS = (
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
)

FORBIDDEN_MODEL_FEATURES = {
    "candidate_id",
    "sample_token",
    "scene_name",
    "scene_split",
    "audit_label_for_training_only",
    "DeltaH_for_audit_only",
    "policy_action_for_audit_only",
    "policy_bucket_for_audit_only",
    "source_relation_category_for_audit_only",
    "labels_used_for_policy_execution",
    "policy_action",
    "policy_bucket",
    "action",
    "bucket",
    "counterpart_rank0_candidate_id",
}

FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "geometry_only": (
        "pose_delta_rot_deg",
        "pose_delta_trans_m",
        "rank0_pose_delta_rot_absdiff",
        "rank0_pose_delta_trans_absdiff",
    ),
    "positive_evidence_only": (
        "max_support_gain",
        "max_target_gain",
        "max_free_space_gain",
        "positive_camera_entropy",
        "best_camera_positive_share",
        "support_camera_count_ge_0_20",
        "primary_v6_safe_score",
        "primary_multicam_positive_v6_1",
        "primary_safe_transition_support",
        "primary_num_positive_cameras",
        "primary_best_projected_points",
        "primary_target_structure_support",
    ),
    "risk_evidence_only": (
        "front_top1_risk",
        "front_top10_risk_mass",
        "front_risk_token_fraction",
        "front_risk_sweep_repeat_fraction",
        "front_free_space_crossing_tail",
        "front_boundary_damage_tail",
        "front_semantic_damage_tail",
        "max_nonfront_risk",
        "primary_front_risk_tail",
        "primary_max_camera_risk_tail",
        "primary_low_confidence_semantic_ratio",
    ),
    "availability_only": (
        "dense_token_available",
        "semantic_cache_available",
        "token_available",
        "policy_table_available",
        "counterpart_source_available",
        "rank0_both_dense_token_available",
        "rank0_both_semantic_cache_available",
    ),
    "temporal_multicamera_only": (
        "front_risk_sweep_repeat_fraction",
        "positive_camera_entropy",
        "best_camera_positive_share",
        "support_camera_count_ge_0_20",
        "primary_multicam_positive_v6_1",
        "primary_safe_transition_support",
        "primary_num_positive_cameras",
        "primary_max_camera_risk_tail",
        "primary_best_projected_points",
        "rank0_both_semantic_cache_available",
    ),
    "source_relation_only": (
        "counterpart_source_available",
        "counterpart_rank0_pose_delta_rot_deg",
        "counterpart_rank0_pose_delta_trans_m",
        "rank0_pose_delta_rot_absdiff",
        "rank0_pose_delta_trans_absdiff",
        "rank0_both_dense_token_available",
        "rank0_both_semantic_cache_available",
    ),
    "stage23c_score_only": STAGE23C_SCORE_COLUMNS,
    "stage23c3_score_only": STAGE23C3_SCORE_COLUMNS,
}

REQUIRED_INPUTS = (
    STAGE23QA_REPORT,
    STAGE23B_REPORT,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23A_CANDIDATES,
    STAGE23A_PAIRS,
    STAGE23A_TRIPLETS,
    STAGE23A_SOURCE_DISAGREEMENT,
    STAGE23C_REPORT,
    STAGE23C_SCORES,
    STAGE23C_ARBITRATION,
    STAGE23C_TOPK,
    STAGE23C2_REPORT,
    STAGE23C2_AUTOPSY,
    STAGE23C2_REASONS,
    STAGE23C2_SPLIT_DISTRIBUTION,
    STAGE23C3_REPORT,
    STAGE23C3_SCORES,
    STAGE23C3_ARBITRATION,
    STAGE23C3_CLEAN_PREFIX,
    STAGE23C3_SUPPRESSION,
    STAGE23C3_HARD_PAIR_TRIPLET,
    STAGE10_19_LOCKED_AUDIT,
    STAGE10_23_NEAREST,
    STAGE21C_FULL,
    STAGE21C_I2PNET,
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


def read_csv_str(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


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
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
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


def normalize_label(value: Any) -> str:
    text = str(value or "").strip()
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    if text in {"", "None", "nan", "label_missing"}:
        return "label_missing"
    return text if text in {*LABELS, "label_missing"} else "label_missing"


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


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits)


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def label_counts(labels: pd.Series | list[str]) -> dict[str, int]:
    counts = Counter(normalize_label(label) for label in labels)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def metric(labels: pd.Series | list[str]) -> dict[str, Any]:
    labels_list = [normalize_label(label) for label in labels]
    counts = label_counts(labels_list)
    accepted = len(labels_list)
    contamination = counts["harmful"] + counts["no_risk_change"]
    return {
        "accepted": accepted,
        **counts,
        "contamination": contamination,
        "contamination_rate": round_float(contamination / accepted if accepted else 0.0),
    }


def clean_prefix_info(ordered: pd.DataFrame, label_col: str = "audit_label_for_training_only") -> dict[str, Any]:
    labels = ordered[label_col].astype(str).map(normalize_label).tolist()
    prefix = 0
    for label in labels:
        if label == "beneficial":
            prefix += 1
        else:
            break
    if prefix < len(ordered):
        first = ordered.iloc[prefix]
        first_rank = prefix + 1
        first_label = normalize_label(first[label_col])
        first_id = str(first.get("candidate_id", first.get("chosen_candidate_id", "")))
    else:
        first_rank = ""
        first_label = ""
        first_id = ""
    return {
        "clean_prefix_length": int(prefix),
        "first_contamination_rank": first_rank,
        "first_contamination_type": first_label,
        "first_contamination_candidate_id": first_id,
    }


def forbidden_execution_keys(feature_columns: list[str]) -> list[str]:
    try:
        from calibguard.leakage import find_forbidden_prewriteback_keys
    except Exception:  # noqa: BLE001
        return []
    return find_forbidden_prewriteback_keys({key: "" for key in feature_columns})


def available_features(rows: pd.DataFrame, columns: tuple[str, ...] | list[str]) -> list[str]:
    return [col for col in columns if col in rows.columns and col not in FORBIDDEN_MODEL_FEATURES]


def all_legal_features(stage23b_report: dict[str, Any], rows: pd.DataFrame) -> list[str]:
    execution = list((stage23b_report.get("checks") or {}).get("execution_feature_columns") or [])
    features = [col for col in execution if col in rows.columns and col not in FORBIDDEN_MODEL_FEATURES]
    for col in (*STAGE23C_SCORE_COLUMNS, *STAGE23C3_SCORE_COLUMNS):
        if col in rows.columns and col not in features and col not in FORBIDDEN_MODEL_FEATURES:
            features.append(col)
    return features


def feature_family_map(stage23b_report: dict[str, Any], rows: pd.DataFrame) -> dict[str, list[str]]:
    families = {name: available_features(rows, cols) for name, cols in FEATURE_FAMILIES.items()}
    families["all_legal_features"] = all_legal_features(stage23b_report, rows)
    return {name: cols for name, cols in families.items() if cols}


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


def make_preprocessor(rows: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    numeric, categorical = split_feature_columns(rows, features)
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def build_probe(rows: pd.DataFrame, features: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", make_preprocessor(rows, features)),
            (
                "model",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RNG_SEED,
                    solver="liblinear",
                ),
            ),
        ]
    )


def merge_tables() -> pd.DataFrame:
    evidence = read_csv_str(STAGE23B_EVIDENCE)
    c_scores = read_csv_str(STAGE23C_SCORES)
    c3_scores = read_csv_str(STAGE23C3_SCORES)
    keep_c = ["candidate_id", *STAGE23C_SCORE_COLUMNS]
    keep_c = [col for col in keep_c if col in c_scores.columns]
    merged = evidence.merge(c_scores[keep_c], on="candidate_id", how="left")
    keep_c3 = ["candidate_id", *STAGE23C3_SCORE_COLUMNS]
    keep_c3 = [col for col in keep_c3 if col in c3_scores.columns]
    merged = merged.merge(c3_scores[keep_c3], on="candidate_id", how="left")
    for col in (*STAGE23C_SCORE_COLUMNS, *STAGE23C3_SCORE_COLUMNS):
        if col not in merged.columns:
            merged[col] = ""
    merged["audit_label_for_training_only"] = merged["audit_label_for_training_only"].map(normalize_label)
    merged["scene_split"] = merged["scene_split"].replace("", "unassigned")
    return merged


def rank0_rows(merged: pd.DataFrame) -> pd.DataFrame:
    return merged[
        (merged["rank"] == "0")
        & merged["source"].isin(RANK0_SOURCES)
        & merged["audit_label_for_training_only"].isin(LABELS)
    ].copy()


def top_arbitration_ids(path: Path, score_col: str, label_col: str, split: str, label: str | None = None, top_k: int = 500) -> list[str]:
    table = read_csv_str(path)
    if table.empty:
        return []
    work = table[table["scene_split"] == split].copy()
    work["_score"] = num(work[score_col])
    work = work.sort_values("_score", ascending=False).head(top_k)
    if label is not None:
        work = work[work[label_col].map(normalize_label) == label]
    return work["chosen_candidate_id"].astype(str).tolist()


def development_false_moat_ids() -> set[str]:
    ids: set[str] = set()
    for split in ("calibration", "validation"):
        ids.update(top_arbitration_ids(STAGE23C_ARBITRATION, "chosen_moat_score", "chosen_label_for_audit_only", split, "no_risk_change", 500))
    return ids


def stage10_accepted_ids() -> list[str]:
    ids: list[str] = []
    if not STAGE10_19_LOCKED_AUDIT.exists():
        return ids
    with STAGE10_19_LOCKED_AUDIT.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("action") or "") == "accept" and normalize_label(row.get("offline_label")) == "beneficial":
                ids.append(str(row.get("candidate_id") or ""))
    return [candidate_id for candidate_id in ids if candidate_id]


def ordered_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value or "")
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def query_groups() -> dict[str, list[str]]:
    nearest = read_csv_str(STAGE10_23_NEAREST)
    stage21c = read_csv_str(STAGE21C_FULL)
    groups = {
        "stage23c_heldout_top500_no_risk_false_moat": top_arbitration_ids(
            STAGE23C_ARBITRATION,
            "chosen_moat_score",
            "chosen_label_for_audit_only",
            "heldout",
            "no_risk_change",
            500,
        ),
        "stage23c3_heldout_top500_no_risk_false_moat": top_arbitration_ids(
            STAGE23C3_ARBITRATION,
            "chosen_score",
            "chosen_label_for_audit_only",
            "heldout",
            "no_risk_change",
            500,
        ),
        "stage23c3_heldout_top500_beneficial": top_arbitration_ids(
            STAGE23C3_ARBITRATION,
            "chosen_score",
            "chosen_label_for_audit_only",
            "heldout",
            "beneficial",
            500,
        ),
        "stage10_accepted_332_beneficial_anchors": stage10_accepted_ids(),
        "stage10_23_missed_beneficial": nearest["candidate_id"].astype(str).tolist() if not nearest.empty else [],
        "stage10_23_nearest_no_risk": nearest["nearest_deferred_no_risk_id"].astype(str).tolist()
        if not nearest.empty and "nearest_deferred_no_risk_id" in nearest.columns
        else [],
        "stage21c_no_risk_pollution": stage21c[
            (stage21c.get("stage21c_decision", "") == "accept") & (stage21c.get("audit_label", "").map(normalize_label) == "no_risk_change")
        ]["candidate_id"].astype(str).tolist()
        if not stage21c.empty
        else [],
    }
    return {name: ordered_unique(values) for name, values in groups.items()}


def transform_for_family(reference: pd.DataFrame, query: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    preprocessor = make_preprocessor(pd.concat([reference[features], query[features]], axis=0), features)
    ref_x = preprocessor.fit_transform(reference[features])
    if len(query) == 0:
        ref_array = np.asarray(ref_x, dtype=float)
        return ref_array, np.zeros((0, ref_array.shape[1]), dtype=float)
    query_x = preprocessor.transform(query[features])
    return np.asarray(ref_x, dtype=float), np.asarray(query_x, dtype=float)


def fit_family_transformer(reference: pd.DataFrame, features: list[str]) -> tuple[ColumnTransformer, np.ndarray]:
    preprocessor = make_preprocessor(reference, features)
    ref_x = np.asarray(preprocessor.fit_transform(reference[features]), dtype=float)
    return preprocessor, ref_x


def transform_family(preprocessor: ColumnTransformer, table: pd.DataFrame, features: list[str], width: int) -> np.ndarray:
    if len(table) == 0:
        return np.zeros((0, width), dtype=float)
    return np.asarray(preprocessor.transform(table[features]), dtype=float)


def build_neighbor_audit(rank0: pd.DataFrame, families: dict[str, list[str]], groups: dict[str, list[str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reference = rank0[rank0["scene_split"].isin(["calibration", "validation"])].copy()
    by_id = rank0.drop_duplicates("candidate_id", keep="first").set_index("candidate_id", drop=False)
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for family, features in families.items():
        preprocessor, ref_x = fit_family_transformer(reference, features)
        if len(reference) == 0 or ref_x.shape[1] == 0:
            continue
        n_neighbors = min(KNN_K + 1, len(reference))
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        nn.fit(ref_x)
        ref_ids = reference["candidate_id"].astype(str).to_numpy()
        ref_labels = reference["audit_label_for_training_only"].astype(str).to_numpy()
        ref_sources = reference["source"].astype(str).to_numpy()

        for group_name, ids in groups.items():
            available_ids = [candidate_id for candidate_id in ids if candidate_id in by_id.index]
            if not available_ids:
                summary[f"{family}:{group_name}"] = {"query_rows": 0}
                continue
            query = by_id.loc[available_ids].copy()
            if isinstance(query, pd.Series):
                query = query.to_frame().T
            query_x = transform_family(preprocessor, query, features, ref_x.shape[1])
            distances, indices = nn.kneighbors(query_x, return_distance=True)
            for row_idx, candidate_id in enumerate(query["candidate_id"].astype(str).tolist()):
                neighbor_ids: list[str] = []
                neighbor_labels: list[str] = []
                neighbor_sources: list[str] = []
                neighbor_distances: list[float] = []
                for dist, idx in zip(distances[row_idx], indices[row_idx], strict=False):
                    neighbor_id = str(ref_ids[idx])
                    if neighbor_id == candidate_id:
                        continue
                    neighbor_ids.append(neighbor_id)
                    neighbor_labels.append(normalize_label(ref_labels[idx]))
                    neighbor_sources.append(str(ref_sources[idx]))
                    neighbor_distances.append(float(dist))
                    if len(neighbor_ids) >= KNN_K:
                        break
                counts = Counter(neighbor_labels)
                denom = max(len(neighbor_labels), 1)
                q = query.iloc[row_idx]
                beneficial_fraction = counts.get("beneficial", 0) / denom
                harmful_fraction = counts.get("harmful", 0) / denom
                no_risk_fraction = counts.get("no_risk_change", 0) / denom
                rows.append(
                    {
                        "query_group": group_name,
                        "query_candidate_id": candidate_id,
                        "query_source": q.get("source", ""),
                        "query_label": q.get("audit_label_for_training_only", ""),
                        "query_split": q.get("scene_split", ""),
                        "feature_family": family,
                        "k": len(neighbor_ids),
                        "nearest_neighbor_ids": neighbor_ids,
                        "nearest_neighbor_sources": neighbor_sources,
                        "nearest_neighbor_labels": neighbor_labels,
                        "beneficial_neighbor_fraction": beneficial_fraction,
                        "harmful_neighbor_fraction": harmful_fraction,
                        "no_risk_neighbor_fraction": no_risk_fraction,
                        "nearest_distance_mean": float(np.mean(neighbor_distances)) if neighbor_distances else "",
                        "nearest_distance_min": float(np.min(neighbor_distances)) if neighbor_distances else "",
                        "nearest_distance_p90": float(np.percentile(neighbor_distances, 90)) if neighbor_distances else "",
                        "calibration_or_development_beneficial_dominates_neighbors": beneficial_fraction
                        > max(harmful_fraction, no_risk_fraction),
                        "labels_used_for_policy_execution": "false",
                        "policy_action": "audit_only_no_accept_change",
                    }
                )
            group_rows = [row for row in rows if row["feature_family"] == family and row["query_group"] == group_name]
            summary[f"{family}:{group_name}"] = {
                "query_rows": len(group_rows),
                "mean_beneficial_neighbor_fraction": round_float(
                    np.mean([float(row["beneficial_neighbor_fraction"]) for row in group_rows]) if group_rows else 0.0
                ),
                "beneficial_dominates_rows": int(
                    sum(to_bool(row["calibration_or_development_beneficial_dominates_neighbors"]) for row in group_rows)
                ),
            }
    write_csv(NEIGHBOR_AUDIT, rows)
    return rows, summary


def task_subset(rows: pd.DataFrame, task: str, train: bool, dev_false_moat: set[str]) -> tuple[pd.DataFrame, pd.Series]:
    labels = rows["audit_label_for_training_only"].map(normalize_label)
    if task == "beneficial_vs_no_risk":
        subset = rows[labels.isin(["beneficial", "no_risk_change"])].copy()
        target = subset["audit_label_for_training_only"].map(lambda label: 1 if normalize_label(label) == "beneficial" else 0)
    elif task == "beneficial_vs_harmful":
        subset = rows[labels.isin(["beneficial", "harmful"])].copy()
        target = subset["audit_label_for_training_only"].map(lambda label: 1 if normalize_label(label) == "beneficial" else 0)
    elif task == "beneficial_vs_all_unsafe":
        subset = rows[labels.isin(LABELS)].copy()
        target = subset["audit_label_for_training_only"].map(lambda label: 1 if normalize_label(label) == "beneficial" else 0)
    elif task == "stage23c2_false_moat_no_risk_vs_beneficial":
        if train:
            mask = labels.eq("beneficial") | rows["candidate_id"].isin(dev_false_moat)
        else:
            heldout_false = set(top_arbitration_ids(STAGE23C_ARBITRATION, "chosen_moat_score", "chosen_label_for_audit_only", "heldout", "no_risk_change", 500))
            mask = labels.eq("beneficial") | rows["candidate_id"].isin(heldout_false)
        subset = rows[mask].copy()
        target = subset["audit_label_for_training_only"].map(lambda label: 1 if normalize_label(label) == "beneficial" else 0)
    else:
        raise ValueError(f"unknown task: {task}")
    return subset, target.astype(int)


def score_probe(model: Pipeline, rows: pd.DataFrame, features: list[str]) -> np.ndarray:
    if len(rows) == 0:
        return np.array([], dtype=float)
    probabilities = model.predict_proba(rows[features])
    classes = list(model.named_steps["model"].classes_)
    if 1 in classes:
        return probabilities[:, classes.index(1)]
    return np.zeros(len(rows), dtype=float)


def safe_auc_ap(y_true: pd.Series, scores: np.ndarray) -> tuple[float | None, float | None]:
    if len(y_true) == 0 or y_true.nunique() < 2:
        return None, None
    return float(roc_auc_score(y_true, scores)), float(average_precision_score(y_true, scores))


def topk_composition_rows(
    scored: pd.DataFrame,
    family: str,
    task: str,
    split_name: str,
    auc: float | None,
    ap: float | None,
) -> list[dict[str, Any]]:
    compact = pd.DataFrame(
        {
            "candidate_id": scored["candidate_id"].astype(str).to_numpy(),
            "audit_label_for_training_only": scored["audit_label_for_training_only"].astype(str).to_numpy(),
            "_probe_score": scored["_probe_score"].to_numpy(dtype=float),
        }
    )
    ordered = compact.sort_values("_probe_score", ascending=False)
    prefix = clean_prefix_info(ordered)
    rows: list[dict[str, Any]] = []
    top500 = ordered.head(min(500, len(ordered)))
    for top_k in TOPK_VALUES:
        selected = ordered.head(min(top_k, len(ordered)))
        counts = metric(selected["audit_label_for_training_only"])
        rows.append(
            {
                "feature_family": family,
                "task": task,
                "split": split_name,
                "auc": auc,
                "average_precision": ap,
                "top_k": top_k,
                **counts,
                **prefix,
                "no_risk_contamination_in_top500": int((top500["audit_label_for_training_only"].map(normalize_label) == "no_risk_change").sum()),
                "harmful_contamination_in_top500": int((top500["audit_label_for_training_only"].map(normalize_label) == "harmful").sum()),
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_probe_audit_only",
            }
        )
    return rows


def build_separability_audit(rank0: pd.DataFrame, families: dict[str, list[str]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[tuple[str, str], np.ndarray]]:
    development = rank0[rank0["scene_split"].isin(["calibration", "validation"])].copy()
    heldout = rank0[rank0["scene_split"] == "heldout"].copy()
    full = rank0.copy()
    dev_false_moat = development_false_moat_ids()
    tasks = (
        "beneficial_vs_no_risk",
        "beneficial_vs_harmful",
        "beneficial_vs_all_unsafe",
        "stage23c2_false_moat_no_risk_vs_beneficial",
    )
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    probe_scores: dict[tuple[str, str], np.ndarray] = {}

    for family, features in families.items():
        for task in tasks:
            train_subset, y_train = task_subset(development, task, True, dev_false_moat)
            if len(train_subset) == 0 or y_train.nunique() < 2:
                summary[f"{family}:{task}"] = {"train_rows": int(len(train_subset)), "status": "insufficient_class_diversity"}
                continue
            model = build_probe(train_subset, features)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(train_subset[features], y_train)
            split_tables = {
                "development": development,
                "heldout": heldout,
                "full": full,
            }
            task_summary: dict[str, Any] = {"train_rows": int(len(train_subset)), "features": features}
            for split_name, table in split_tables.items():
                eligible, y_eval = task_subset(table, task, False, dev_false_moat)
                eligible_scores = score_probe(model, eligible, features) if len(eligible) else np.array([], dtype=float)
                auc, ap = safe_auc_ap(y_eval, eligible_scores)
                scored = table.copy()
                scored["_probe_score"] = score_probe(model, scored, features)
                if task == "beneficial_vs_all_unsafe":
                    probe_scores[(family, split_name)] = scored["_probe_score"].to_numpy()
                split_rows = topk_composition_rows(scored, family, task, split_name, auc, ap)
                rows.extend(split_rows)
                top500 = next(row for row in split_rows if int(row["top_k"]) == 500)
                task_summary[split_name] = {
                    "eligible_rows": int(len(eligible)),
                    "auc": round_float(auc) if auc is not None else None,
                    "average_precision": round_float(ap) if ap is not None else None,
                    "top500": {
                        "beneficial": int(top500["beneficial"]),
                        "harmful": int(top500["harmful"]),
                        "no_risk_change": int(top500["no_risk_change"]),
                        "clean_prefix_length": int(top500["clean_prefix_length"]),
                    },
                }
            summary[f"{family}:{task}"] = task_summary
    write_csv(SEPARABILITY_AUDIT, rows)
    return rows, summary, probe_scores


def c3_delta_autopsy_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    c = read_csv_str(STAGE23C_ARBITRATION)
    c3 = read_csv_str(STAGE23C3_ARBITRATION)
    c = c[c["scene_split"] == "heldout"].copy()
    c["_rank"] = num(c["chosen_moat_score"]).rank(method="first", ascending=False).astype(int)
    c_top = c.sort_values("chosen_moat_score", key=lambda s: pd.to_numeric(s, errors="coerce"), ascending=False).head(500)
    c3 = c3[c3["scene_split"] == "heldout"].copy()
    c3["_rank"] = num(c3["chosen_score"]).rank(method="first", ascending=False).astype(int)
    c3_top = c3.sort_values("chosen_score", key=lambda s: pd.to_numeric(s, errors="coerce"), ascending=False).head(500)

    c_map = c.set_index("chosen_candidate_id", drop=False)
    c3_map = c3.set_index("chosen_candidate_id", drop=False)
    c_top_ids = set(c_top["chosen_candidate_id"].astype(str))
    c3_top_ids = set(c3_top["chosen_candidate_id"].astype(str))
    c_top_no_risk = set(c_top[c_top["chosen_label_for_audit_only"].map(normalize_label) == "no_risk_change"]["chosen_candidate_id"].astype(str))
    c3_top_no_risk = set(c3_top[c3_top["chosen_label_for_audit_only"].map(normalize_label) == "no_risk_change"]["chosen_candidate_id"].astype(str))
    c_top_beneficial = set(c_top[c_top["chosen_label_for_audit_only"].map(normalize_label) == "beneficial"]["chosen_candidate_id"].astype(str))
    c3_top_beneficial = set(c3_top[c3_top["chosen_label_for_audit_only"].map(normalize_label) == "beneficial"]["chosen_candidate_id"].astype(str))
    c3_top_harmful = set(c3_top[c3_top["chosen_label_for_audit_only"].map(normalize_label) == "harmful"]["chosen_candidate_id"].astype(str))
    interesting = c_top_no_risk | c3_top_no_risk | c_top_beneficial | c3_top_beneficial | c3_top_harmful

    score_table = read_csv_str(STAGE23C3_SCORES).set_index("candidate_id", drop=False)
    rows: list[dict[str, Any]] = []
    for candidate_id in sorted(interesting):
        c_row = c_map.loc[candidate_id].to_dict() if candidate_id in c_map.index else {}
        c3_row = c3_map.loc[candidate_id].to_dict() if candidate_id in c3_map.index else {}
        score_row = score_table.loc[candidate_id].to_dict() if candidate_id in score_table.index else {}
        label = normalize_label(c3_row.get("chosen_label_for_audit_only") or c_row.get("chosen_label_for_audit_only") or score_row.get("audit_label_for_training_only"))
        if candidate_id in c_top_no_risk and candidate_id not in c3_top_ids:
            status = "suppressed_false_moat"
        elif candidate_id in c_top_no_risk and candidate_id in c3_top_no_risk:
            status = "remained_false_moat"
        elif candidate_id in c3_top_no_risk and candidate_id not in c_top_ids:
            status = "new_false_moat"
        elif candidate_id in c3_top_harmful and candidate_id not in c_top_ids:
            status = "harmful_introduced"
        elif candidate_id in c3_top_beneficial and candidate_id not in c_top_ids:
            status = "beneficial_gained"
        elif candidate_id in c_top_beneficial and candidate_id not in c3_top_ids:
            status = "beneficial_lost"
        else:
            status = "top500_reordered"
        c_score = as_float(c_row.get("chosen_moat_score"), float("nan"))
        c3_score = as_float(c3_row.get("chosen_score"), float("nan"))
        rows.append(
            {
                "candidate_id": candidate_id,
                "split": "heldout",
                "source": c3_row.get("chosen_source") or c_row.get("chosen_source") or score_row.get("source", ""),
                "label": label,
                "stage23c_rank": c_row.get("_rank", ""),
                "stage23c_score": c_row.get("chosen_moat_score", ""),
                "stage23c3_rank": c3_row.get("_rank", ""),
                "stage23c3_score": c3_row.get("chosen_score", ""),
                "rank_delta": (int(c3_row.get("_rank")) - int(c_row.get("_rank"))) if c_row and c3_row else "",
                "score_delta": c3_score - c_score if math.isfinite(c_score) and math.isfinite(c3_score) else "",
                "suppression_status": status,
                "benefit_score": score_row.get("benefit_score", ""),
                "harmful_risk_score": score_row.get("harmful_risk_score", ""),
                "no_gain_score": score_row.get("no_gain_score", ""),
                "evidence_informativeness_score": score_row.get("evidence_informativeness_score", ""),
                "split_instability_penalty": score_row.get("split_instability_penalty", ""),
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )
    write_csv(C3_DELTA_AUTOPSY, rows)

    status_counts = Counter(row["suppression_status"] for row in rows)
    suppressed = [row for row in rows if row["suppression_status"] == "suppressed_false_moat"]
    remained = [row for row in rows if row["suppression_status"] == "remained_false_moat"]
    summary = {
        "rows": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "stage23c_heldout_top500_no_risk": len(c_top_no_risk),
        "stage23c3_heldout_top500_no_risk": len(c3_top_no_risk),
        "false_moat_suppressed": len(suppressed),
        "false_moat_remained": len(remained),
        "false_moat_overlap_fraction": round_float(len(remained) / len(c_top_no_risk) if c_top_no_risk else 0.0),
        "harmful_introduced_count": int(status_counts.get("harmful_introduced", 0)),
        "beneficial_gained_count": int(status_counts.get("beneficial_gained", 0)),
        "beneficial_lost_count": int(status_counts.get("beneficial_lost", 0)),
        "median_no_gain_suppressed": round_float(np.median([as_float(row.get("no_gain_score")) for row in suppressed])) if suppressed else None,
        "median_no_gain_remained": round_float(np.median([as_float(row.get("no_gain_score")) for row in remained])) if remained else None,
    }
    return rows, summary


def feature_summary(table: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in features:
        values = num(table[col]).dropna() if col in table.columns else pd.Series(dtype=float)
        if len(values) == 0:
            continue
        out[col] = {
            "mean": round_float(values.mean()),
            "median": round_float(values.median()),
            "p10": round_float(values.quantile(0.10)),
            "p90": round_float(values.quantile(0.90)),
        }
    return out


def build_anchor_audit(rank0: pd.DataFrame, families: dict[str, list[str]], groups: dict[str, list[str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_id = rank0.drop_duplicates("candidate_id", keep="first").set_index("candidate_id", drop=False)
    anchor_ids = [candidate_id for candidate_id in groups.get("stage10_accepted_332_beneficial_anchors", []) if candidate_id in by_id.index]
    anchor = by_id.loc[anchor_ids].copy() if anchor_ids else rank0.head(0).copy()
    if isinstance(anchor, pd.Series):
        anchor = anchor.to_frame().T
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for family, features in families.items():
        if len(anchor) == 0:
            continue
        preprocessor, anchor_x = fit_family_transformer(anchor, features)
        nn = NearestNeighbors(n_neighbors=min(2, len(anchor)), metric="euclidean")
        nn.fit(anchor_x)
        anchor_numeric = anchor[features].apply(pd.to_numeric, errors="coerce")
        anchor_mean = anchor_numeric.mean(axis=0)
        anchor_std = anchor_numeric.std(axis=0).replace(0, np.nan)
        anchor_p10 = anchor_numeric.quantile(0.10)
        anchor_p90 = anchor_numeric.quantile(0.90)
        if len(anchor) > 1:
            anchor_distances, _ = nn.kneighbors(anchor_x, return_distance=True)
            anchor_like_threshold = float(np.percentile(anchor_distances[:, -1], 90))
        else:
            anchor_like_threshold = 0.0

        for group_name in (
            "stage10_accepted_332_beneficial_anchors",
            "stage23c_heldout_top500_no_risk_false_moat",
            "stage23c3_heldout_top500_no_risk_false_moat",
            "stage10_23_missed_beneficial",
            "stage10_23_nearest_no_risk",
            "stage21c_no_risk_pollution",
        ):
            ids = [candidate_id for candidate_id in groups.get(group_name, []) if candidate_id in by_id.index]
            table = by_id.loc[ids].copy() if ids else rank0.head(0).copy()
            if isinstance(table, pd.Series):
                table = table.to_frame().T
            if len(table) == 0:
                continue
            q_x = transform_family(preprocessor, table, features, anchor_x.shape[1])
            distances, _ = nn.kneighbors(q_x, return_distance=True)
            nearest = distances[:, 0]
            numeric = table[features].apply(pd.to_numeric, errors="coerce")
            standardized_gap = ((numeric.mean(axis=0) - anchor_mean).abs() / anchor_std).replace([np.inf, -np.inf], np.nan)
            envelope = ((numeric >= anchor_p10) & (numeric <= anchor_p90)).fillna(False)
            overlap = envelope.all(axis=1) if len(envelope.columns) else pd.Series([False] * len(table))
            row = {
                "group": group_name,
                "feature_family": family,
                "rows": int(len(table)),
                "key_feature_summary": feature_summary(table, features),
                "standardized_gap_from_stage10_anchor_mean": round_float(float(standardized_gap.mean(skipna=True))) if len(standardized_gap.dropna()) else None,
                "nearest_anchor_distance_mean": round_float(float(np.mean(nearest))) if len(nearest) else None,
                "nearest_anchor_distance_median": round_float(float(np.median(nearest))) if len(nearest) else None,
                "nearest_anchor_distance_p90": round_float(float(np.percentile(nearest, 90))) if len(nearest) else None,
                "anchor_feature_envelope_overlap_fraction": round_float(float(overlap.mean())) if len(overlap) else 0.0,
                "anchor_like_false_moat_count": int((nearest <= anchor_like_threshold).sum()),
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
            rows.append(row)
            summary[f"{family}:{group_name}"] = {
                "rows": row["rows"],
                "standardized_gap": row["standardized_gap_from_stage10_anchor_mean"],
                "anchor_like_count": row["anchor_like_false_moat_count"],
                "envelope_overlap_fraction": row["anchor_feature_envelope_overlap_fraction"],
            }
    write_csv(ANCHOR_VS_FALSE_MOAT, rows)
    return rows, summary


def dev_clean_threshold(scores: np.ndarray, labels: pd.Series) -> float:
    unsafe_scores = scores[labels.map(normalize_label) != "beneficial"]
    if len(unsafe_scores):
        return float(np.max(unsafe_scores) + 1e-12)
    return float(np.min(scores) - 1e-12) if len(scores) else float("inf")


def evaluate_upper_bound_method(name: str, family: str, score_by_split: dict[str, np.ndarray], tables: dict[str, pd.DataFrame], detail: str) -> dict[str, Any]:
    development = tables["development"]
    dev_scores = score_by_split["development"]
    threshold = dev_clean_threshold(dev_scores, development["audit_label_for_training_only"])
    out: dict[str, Any] = {
        "method_family": name,
        "feature_family": family,
        "selection_detail": detail,
        "development_clean_threshold": threshold,
        "labels_used_for_policy_execution": "false",
        "policy_action": "diagnostic_upper_bound_only",
    }
    for split_name, table in tables.items():
        work = pd.DataFrame(
            {
                "candidate_id": table["candidate_id"].astype(str).to_numpy(),
                "audit_label_for_training_only": table["audit_label_for_training_only"].astype(str).to_numpy(),
                "_upper_score": score_by_split[split_name],
            }
        )
        ordered = work.sort_values("_upper_score", ascending=False)
        selected = ordered[ordered["_upper_score"] > threshold]
        prefix = clean_prefix_info(ordered)
        counts = metric(selected["audit_label_for_training_only"])
        out[f"{split_name}_selected"] = counts["accepted"]
        out[f"{split_name}_beneficial"] = counts["beneficial"]
        out[f"{split_name}_harmful"] = counts["harmful"]
        out[f"{split_name}_no_risk_change"] = counts["no_risk_change"]
        out[f"{split_name}_clean_prefix"] = prefix["clean_prefix_length"]
        if split_name == "heldout":
            out["first_contamination_type"] = prefix["first_contamination_type"]
            for top_k in TOPK_VALUES:
                top = metric(ordered.head(min(top_k, len(ordered)))["audit_label_for_training_only"])
                out[f"heldout_top{top_k}_beneficial"] = top["beneficial"]
                out[f"heldout_top{top_k}_harmful"] = top["harmful"]
                out[f"heldout_top{top_k}_no_risk_change"] = top["no_risk_change"]
                out[f"heldout_top{top_k}_contamination"] = top["contamination"]
    out["method_suggests_representation_signal_exists"] = (
        int(out.get("heldout_clean_prefix", 0) or 0) >= 20
        or int(out.get("heldout_top100_contamination", 100) or 100) <= 20
    )
    return out


def numeric_score_from_feature(table: pd.DataFrame, feature: str, direction: int) -> np.ndarray:
    values = num(table[feature]).fillna(num(table[feature]).median()).fillna(0.0).to_numpy(dtype=float)
    return direction * values


def best_single_feature_scores(development: pd.DataFrame, tables: dict[str, pd.DataFrame], features: list[str]) -> tuple[dict[str, np.ndarray], str]:
    best: tuple[int, str, float, dict[str, np.ndarray]] | None = None
    for feature in features:
        if num(development[feature]).notna().sum() == 0:
            continue
        for direction in (1, -1):
            dev_scores = numeric_score_from_feature(development, feature, direction)
            threshold = dev_clean_threshold(dev_scores, development["audit_label_for_training_only"])
            selected = development[dev_scores > threshold]
            beneficial = int((selected["audit_label_for_training_only"].map(normalize_label) == "beneficial").sum())
            spread = float(np.nanstd(dev_scores))
            scores = {split: numeric_score_from_feature(table, feature, direction) for split, table in tables.items()}
            candidate = (beneficial, f"{feature}:{'high' if direction == 1 else 'low'}", spread, scores)
            if best is None or (candidate[0], candidate[2]) > (best[0], best[2]):
                best = candidate
    if best is None:
        zeros = {split: np.zeros(len(table), dtype=float) for split, table in tables.items()}
        return zeros, "no_numeric_feature"
    return best[3], best[1]


def two_feature_conjunction_scores(development: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[dict[str, np.ndarray], str]:
    pos_cols = available_features(development, FEATURE_FAMILIES["positive_evidence_only"])
    risk_cols = available_features(development, FEATURE_FAMILIES["risk_evidence_only"])
    best: tuple[int, str, dict[str, np.ndarray]] | None = None
    for pos_col in pos_cols:
        if num(development[pos_col]).notna().sum() == 0:
            continue
        pos_threshold = num(development[pos_col]).quantile(0.75)
        for risk_col in risk_cols:
            if num(development[risk_col]).notna().sum() == 0:
                continue
            risk_threshold = num(development[risk_col]).quantile(0.25)
            dev_score = (
                (num(development[pos_col]).fillna(-math.inf) >= pos_threshold).astype(float)
                + (num(development[risk_col]).fillna(math.inf) <= risk_threshold).astype(float)
            ).to_numpy()
            threshold = dev_clean_threshold(dev_score, development["audit_label_for_training_only"])
            selected = development[dev_score > threshold]
            beneficial = int((selected["audit_label_for_training_only"].map(normalize_label) == "beneficial").sum())
            scores = {}
            for split, table in tables.items():
                scores[split] = (
                    (num(table[pos_col]).fillna(-math.inf) >= pos_threshold).astype(float)
                    + (num(table[risk_col]).fillna(math.inf) <= risk_threshold).astype(float)
                ).to_numpy()
            candidate = (beneficial, f"{pos_col}>=q75 AND {risk_col}<=q25", scores)
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        zeros = {split: np.zeros(len(table), dtype=float) for split, table in tables.items()}
        return zeros, "no_positive_risk_pair"
    return best[2], best[1]


def knn_density_scores(reference: pd.DataFrame, tables: dict[str, pd.DataFrame], features: list[str]) -> dict[str, np.ndarray]:
    preprocessor, ref_x = fit_family_transformer(reference, features)
    nn = NearestNeighbors(n_neighbors=min(KNN_K + 1, len(reference)), metric="euclidean")
    nn.fit(ref_x)
    ref_labels = reference["audit_label_for_training_only"].map(normalize_label).to_numpy()
    scores: dict[str, np.ndarray] = {}
    for split, table in tables.items():
        q_x = transform_family(preprocessor, table, features, ref_x.shape[1])
        _, idx = nn.kneighbors(q_x, return_distance=True)
        split_scores: list[float] = []
        ids = table["candidate_id"].astype(str).to_numpy()
        ref_ids = reference["candidate_id"].astype(str).to_numpy()
        for row_idx, neighbors in enumerate(idx):
            labels: list[str] = []
            for neighbor_idx in neighbors:
                if ref_ids[neighbor_idx] == ids[row_idx]:
                    continue
                labels.append(ref_labels[neighbor_idx])
                if len(labels) >= KNN_K:
                    break
            counts = Counter(labels)
            split_scores.append((counts.get("beneficial", 0) - counts.get("harmful", 0) - counts.get("no_risk_change", 0)) / max(len(labels), 1))
        scores[split] = np.asarray(split_scores, dtype=float)
    return scores


def anchor_distance_scores(anchor: pd.DataFrame, tables: dict[str, pd.DataFrame], features: list[str]) -> dict[str, np.ndarray]:
    preprocessor, anchor_x = fit_family_transformer(anchor, features)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(anchor_x)
    scores: dict[str, np.ndarray] = {}
    for split, table in tables.items():
        q_x = transform_family(preprocessor, table, features, anchor_x.shape[1])
        distances, _ = nn.kneighbors(q_x, return_distance=True)
        scores[split] = -distances[:, 0]
    return scores


def build_clean_prefix_upper_bound(
    rank0: pd.DataFrame,
    families: dict[str, list[str]],
    groups: dict[str, list[str]],
    probe_scores: dict[tuple[str, str], np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tables = {
        "development": rank0[rank0["scene_split"].isin(["calibration", "validation"])].copy(),
        "heldout": rank0[rank0["scene_split"] == "heldout"].copy(),
        "full": rank0.copy(),
    }
    rows: list[dict[str, Any]] = []
    rank0_id_set = set(rank0["candidate_id"].astype(str).tolist())
    anchor_ids = [
        candidate_id
        for candidate_id in groups.get("stage10_accepted_332_beneficial_anchors", [])
        if candidate_id in rank0_id_set
    ]
    for family, features in families.items():
        if family != "all_legal_features":
            single_scores, detail = best_single_feature_scores(tables["development"], tables, features)
            rows.append(evaluate_upper_bound_method("one_feature_threshold", family, single_scores, tables, detail))
            if family in {"positive_evidence_only", "risk_evidence_only"}:
                pair_scores, pair_detail = two_feature_conjunction_scores(tables["development"], tables)
                rows.append(evaluate_upper_bound_method("two_feature_positive_risk_conjunction", family, pair_scores, tables, pair_detail))
            rows.append(
                evaluate_upper_bound_method(
                    "knn_label_density_veto",
                    family,
                    knn_density_scores(tables["development"], tables, features),
                    tables,
                    f"k={KNN_K}, reference=development",
                )
            )
        if (family, "development") in probe_scores:
            scores = {split: probe_scores[(family, split)] for split in tables}
            rows.append(evaluate_upper_bound_method("feature_family_score_veto", family, scores, tables, "beneficial_vs_all_unsafe logistic probe score"))
        if anchor_ids and family != "all_legal_features":
            anchor = rank0[rank0["candidate_id"].isin(anchor_ids)].copy()
            rows.append(
                evaluate_upper_bound_method(
                    "stage10_anchor_distance_veto",
                    family,
                    anchor_distance_scores(anchor, tables, features),
                    tables,
                    "higher score means closer to Stage10 accepted anchor",
                )
            )

    c_col = "moat_score"
    c3_col = PRIMARY_C3_VARIANT
    if c_col in rank0.columns and c3_col in rank0.columns:
        scores: dict[str, np.ndarray] = {}
        for split, table in tables.items():
            c = num(table[c_col]).fillna(num(rank0[c_col]).median()).fillna(0.0)
            c3 = num(table[c3_col]).fillna(num(rank0[c3_col]).median()).fillna(0.0)
            scores[split] = ((c - c.mean()) / (c.std() or 1.0) + (c3 - c3.mean()) / (c3.std() or 1.0)).to_numpy()
        rows.append(evaluate_upper_bound_method("stage23c_stage23c3_score_consensus", "stage23c_plus_stage23c3", scores, tables, "z(moat_score)+z(c3_primary_score)"))

    write_csv(CLEAN_PREFIX_UPPER_BOUND, rows)
    best_heldout_prefix = max((int(row.get("heldout_clean_prefix", 0) or 0) for row in rows), default=0)
    best_heldout_top500_contamination = min((int(row.get("heldout_top500_contamination", 10**9) or 10**9) for row in rows), default=10**9)
    signal_methods = [row for row in rows if to_bool(row.get("method_suggests_representation_signal_exists"))]
    summary = {
        "methods": len(rows),
        "best_heldout_clean_prefix": best_heldout_prefix,
        "best_heldout_top500_contamination": best_heldout_top500_contamination,
        "signal_method_count": len(signal_methods),
        "best_rows": sorted(
            [
                {
                    "method_family": row["method_family"],
                    "feature_family": row["feature_family"],
                    "heldout_clean_prefix": row.get("heldout_clean_prefix"),
                    "heldout_top500_beneficial": row.get("heldout_top500_beneficial"),
                    "heldout_top500_harmful": row.get("heldout_top500_harmful"),
                    "heldout_top500_no_risk_change": row.get("heldout_top500_no_risk_change"),
                }
                for row in rows
            ],
            key=lambda item: (int(item.get("heldout_clean_prefix", 0) or 0), int(item.get("heldout_top500_beneficial", 0) or 0)),
            reverse=True,
        )[:8],
    }
    return rows, summary


def decide_verdict(
    separability_rows: list[dict[str, Any]],
    clean_summary: dict[str, Any],
    neighbor_rows: list[dict[str, Any]],
    anchor_summary: dict[str, Any],
) -> tuple[str, str]:
    heldout_top500_clean = [
        row
        for row in separability_rows
        if row.get("split") == "heldout"
        and int(row.get("top_k", 0) or 0) == 500
        and int(row.get("contamination", 0) or 0) == 0
        and int(row.get("beneficial", 0) or 0) >= 332
    ]
    if heldout_top500_clean or int(clean_summary.get("best_heldout_clean_prefix", 0) or 0) >= 332:
        return "ModelProtocolBottleneckLikely", "Stage23-C5 targeted verifier"

    false_moat_neighbor_rows = [
        row
        for row in neighbor_rows
        if row.get("query_group")
        in {"stage23c_heldout_top500_no_risk_false_moat", "stage23c3_heldout_top500_no_risk_false_moat"}
    ]
    mean_beneficial_neighbors = (
        float(np.mean([float(row["beneficial_neighbor_fraction"]) for row in false_moat_neighbor_rows]))
        if false_moat_neighbor_rows
        else 0.0
    )
    best_prefix = int(clean_summary.get("best_heldout_clean_prefix", 0) or 0)
    best_top500_contam = int(clean_summary.get("best_heldout_top500_contamination", 10**9) or 10**9)
    anchor_like_values = [
        int(value.get("anchor_like_count", 0) or 0)
        for key, value in anchor_summary.items()
        if "false_moat" in key
    ]
    anchor_like_total = sum(anchor_like_values)
    if best_prefix < 20 and best_top500_contam >= 300 and (mean_beneficial_neighbors >= 0.35 or anchor_like_total > 0):
        return "RepresentationBottleneckLikely", "Stage24-A targeted evidence enrichment"
    return "MixedNeedEvidenceAndProtocol", "Stage23-C5 targeted verifier plus Stage24-A targeted evidence enrichment"


def write_audit_md(report: dict[str, Any]) -> None:
    clean = report["clean_prefix_upper_bound_summary"]
    c3 = report["c3_delta_summary"]
    sep = report["feature_family_separability_summary"]
    best_sep = []
    for key, value in sep.items():
        heldout = value.get("heldout") if isinstance(value, dict) else None
        if heldout:
            best_sep.append((key, heldout.get("auc"), (heldout.get("top500") or {}).get("beneficial"), (heldout.get("top500") or {}).get("no_risk_change")))
    best_sep = sorted(best_sep, key=lambda item: (item[1] or 0, item[2] or 0), reverse=True)[:5]
    lines = [
        "# Stage23-C4 Legal-feature Separability Audit",
        "",
        "Stage23-C4 is a representation bottleneck audit, not a new selector.",
        "",
        f"- Result level: {report['result_level']}",
        f"- Main verdict: {report['main_verdict']}",
        f"- Route after audit: {report['recommended_next_stage']}",
        f"- QA caveat acknowledged: {report['qa_caveat_acknowledged']}",
        f"- Validation treated as development diagnostic: {report['validation_treated_as_development_diagnostic']}",
        f"- Held-out remains audit-only: {report['heldout_audit_only']}",
        "",
        "## Main held-out signal",
        "",
        f"- Best held-out clean prefix in upper-bound probes: {clean.get('best_heldout_clean_prefix')}",
        f"- Best held-out top-500 contamination in upper-bound probes: {clean.get('best_heldout_top500_contamination')}",
        f"- C3 false-moat overlap fraction: {c3.get('false_moat_overlap_fraction')}",
        f"- C3 false-moat suppressed/remained: {c3.get('false_moat_suppressed')} / {c3.get('false_moat_remained')}",
        "",
        "## Strongest separability probes",
        "",
    ]
    for key, auc, beneficial, no_risk in best_sep:
        lines.append(f"- {key}: held-out AUC={auc}, top500 beneficial={beneficial}, no-risk={no_risk}")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- C4 fits diagnostic probes only on calibration + validation, named development.",
            "- Held-out labels are used only for audit.",
            "- No policy threshold is selected.",
            "- Stage10 and Stage18I outputs are unchanged.",
            "- No new extrinsics are generated and downstream is not rerun.",
            "",
            "## Outputs",
            "",
            f"- {rel(NEIGHBOR_AUDIT)}",
            f"- {rel(SEPARABILITY_AUDIT)}",
            f"- {rel(C3_DELTA_AUTOPSY)}",
            f"- {rel(ANCHOR_VS_FALSE_MOAT)}",
            f"- {rel(CLEAN_PREFIX_UPPER_BOUND)}",
            f"- {rel(REPORT)}",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def blocked_report(failures: list[str]) -> dict[str, Any]:
    for path in (NEIGHBOR_AUDIT, SEPARABILITY_AUDIT, C3_DELTA_AUTOPSY, ANCHOR_VS_FALSE_MOAT, CLEAN_PREFIX_UPPER_BOUND):
        write_csv(path, [])
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": "Blocked",
        "main_verdict": "Blocked",
        "qa_caveat_acknowledged": False,
        "validation_treated_as_development_diagnostic": False,
        "heldout_audit_only": True,
        "recommended_next_stage": "repair C4 inputs",
        "checks": {},
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "outputs": {},
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text("# Stage23-C4 Legal-feature Separability Audit\n\nBlocked.\n", encoding="utf-8")
    return report


def main() -> None:
    failures: list[str] = []
    missing = [rel(path) for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    missing_optional = []
    if not STAGE21E_SUBSET.exists() or STAGE21E_SUBSET.stat().st_size == 0:
        missing_optional.append(rel(STAGE21E_SUBSET))
    failures.extend(f"missing input: {path}" for path in missing)

    stage23qa = read_json(STAGE23QA_REPORT)
    stage23b = read_json(STAGE23B_REPORT)
    stage23c = read_json(STAGE23C_REPORT)
    stage23c2 = read_json(STAGE23C2_REPORT)
    stage23c3 = read_json(STAGE23C3_REPORT)
    if stage23qa.get("ready") is not True or stage23qa.get("result_level") != "MinorIssuesProceedWithCaveats":
        failures.append("Stage23-QA is not ready with caveated proceed status")
    if not ((stage23qa.get("checks") or {}).get("stage23c3_validation_metrics_are_development_diagnostic") is True):
        failures.append("Stage23-QA caveat about C3 validation/development is missing")
    for name, report in (("Stage23-B", stage23b), ("Stage23-C", stage23c), ("Stage23-C2", stage23c2), ("Stage23-C3", stage23c3)):
        if report.get("ready") is not True:
            failures.append(f"{name} report is not ready")

    if failures:
        report = blocked_report(failures)
        print(json.dumps({"ready": False, "result_level": report["result_level"], "failures": failures}, ensure_ascii=False))
        raise SystemExit(1)

    merged = merge_tables()
    rank0 = rank0_rows(merged)
    if len(rank0) != 68298:
        failures.append(f"rank0 row count mismatch: {len(rank0)}")
    if rank0["sample_token"].nunique() != 34149:
        failures.append(f"rank0 sample count mismatch: {rank0['sample_token'].nunique()}")
    if set(["calibration", "validation", "heldout"]) - set(rank0["scene_split"].unique()):
        failures.append("rank0 split coverage missing calibration/validation/heldout")

    families = feature_family_map(stage23b, rank0)
    leakage = forbidden_execution_keys([col for cols in families.values() for col in cols if col not in (*STAGE23C_SCORE_COLUMNS, *STAGE23C3_SCORE_COLUMNS)])
    if leakage:
        failures.append(f"feature family list contains forbidden execution keys: {leakage}")
    if not families:
        failures.append("no legal feature families available")

    if failures:
        report = blocked_report(failures)
        print(json.dumps({"ready": False, "result_level": report["result_level"], "failures": failures}, ensure_ascii=False))
        raise SystemExit(1)

    groups = query_groups()
    neighbor_rows, neighbor_summary = build_neighbor_audit(rank0, families, groups)
    separability_rows, separability_summary, probe_scores = build_separability_audit(rank0, families)
    _, c3_summary = c3_delta_autopsy_rows()
    _, anchor_summary = build_anchor_audit(rank0, families, groups)
    _, clean_summary = build_clean_prefix_upper_bound(rank0, families, groups, probe_scores)
    verdict, route_after_audit = decide_verdict(separability_rows, clean_summary, neighbor_rows, anchor_summary)

    required_outputs = (
        NEIGHBOR_AUDIT,
        SEPARABILITY_AUDIT,
        C3_DELTA_AUTOPSY,
        ANCHOR_VS_FALSE_MOAT,
        CLEAN_PREFIX_UPPER_BOUND,
    )
    for path in required_outputs:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing output: {rel(path)}")

    result_level = verdict if not failures else "Blocked"
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result_level,
        "main_verdict": verdict if not failures else "Blocked",
        "qa_caveat_acknowledged": True,
        "validation_treated_as_development_diagnostic": True,
        "heldout_audit_only": True,
        "dataset": {
            "rank0_rows": int(len(rank0)),
            "rank0_samples": int(rank0["sample_token"].nunique()),
            "development_splits": ["calibration", "validation"],
            "development_rows": int(rank0["scene_split"].isin(["calibration", "validation"]).sum()),
            "heldout_rows": int((rank0["scene_split"] == "heldout").sum()),
            "label_counts": dict(sorted(Counter(rank0["audit_label_for_training_only"]).items())),
            "query_group_counts": {name: len(values) for name, values in groups.items()},
            "missing_optional_inputs": missing_optional,
        },
        "feature_families": families,
        "neighbor_audit_summary": neighbor_summary,
        "feature_family_separability_summary": separability_summary,
        "c3_delta_summary": c3_summary,
        "stage10_anchor_false_moat_summary": anchor_summary,
        "clean_prefix_upper_bound_summary": clean_summary,
        "recommended_next_stage": route_after_audit if not failures else "repair C4 outputs",
        "checks": {
            "policy_changed": False,
            "threshold_retuned": False,
            "threshold_selected_for_policy": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "stage18i_supplement_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_rerun": False,
            "diagnostic_probes_trained": True,
            "new_executable_selector_trained": False,
            "labels_used_for_training_calibration_and_audit_only": True,
            "labels_used_for_policy_execution": False,
            "validation_used_as_development_diagnostic": True,
            "validation_used_as_pure_validation": False,
            "heldout_used_for_training": False,
            "heldout_used_for_threshold_selection": False,
            "stage23d_entered": False,
            "stage23d_ready": False,
            "stage23c4_is_representation_bottleneck_audit": True,
            "stage23c4_is_policy_evidence": False,
            "required_tables_created": all(path.exists() and path.stat().st_size > 0 for path in required_outputs),
            "forbidden_execution_feature_keys": leakage,
        },
        "claim_boundary": {
            "stage23c4_is_diagnostic_separability_audit": True,
            "stage23c4_is_not_executable_policy": True,
            "stage23c4_accept_merged_into_stage10_main_table": False,
            "threshold_not_selected_for_policy": True,
            "stage23d_not_entered": True,
            "labels_are_training_calibration_and_audit_targets_only": True,
            "heldout_is_audit_only": True,
            "validation_metrics_are_development_diagnostic": True,
            "stage10_frozen_rule_remains_main_anchor": True,
            "stage18i_supplement_remains_separate": True,
        },
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS} | {"stage21e_subset_manifest_optional": rel(STAGE21E_SUBSET)},
        "input_hashes": {path.stem: sha256_file(path) for path in REQUIRED_INPUTS} | {"stage21e_subset_manifest_optional": sha256_file(STAGE21E_SUBSET)},
        "outputs": {
            "feature_space_neighbor_audit": rel(NEIGHBOR_AUDIT),
            "feature_family_separability": rel(SEPARABILITY_AUDIT),
            "c3_delta_autopsy": rel(C3_DELTA_AUTOPSY),
            "stage10_anchor_vs_false_moat": rel(ANCHOR_VS_FALSE_MOAT),
            "clean_prefix_upper_bound": rel(CLEAN_PREFIX_UPPER_BOUND),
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
                "main_verdict": report["main_verdict"],
                "recommended_next_stage": report["recommended_next_stage"],
                "best_heldout_clean_prefix": clean_summary.get("best_heldout_clean_prefix"),
                "best_heldout_top500_contamination": clean_summary.get("best_heldout_top500_contamination"),
                "c3_false_moat_suppressed": c3_summary.get("false_moat_suppressed"),
                "c3_false_moat_remained": c3_summary.get("false_moat_remained"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
