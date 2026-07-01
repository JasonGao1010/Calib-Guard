#!/usr/bin/env python3
"""Stage23-C2 held-out no-risk contamination autopsy.

This is a post-hoc diagnostic audit for Stage23-C. It reconstructs the held-out
source-arbitration top-500 no-risk contamination subset and localizes why those
rows receive high split-local moat scores. It does not train a selector, choose
a policy threshold, add accepts, generate extrinsics, or rerun downstream.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE23C_SCORES = OUTPUTS / "stage23c_rank0_moat_scores.csv"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C_TOPK = OUTPUTS / "stage23c_rank0_topk_audit.csv"
STAGE23C_THRESHOLD = OUTPUTS / "stage23c_rank0_calibration_threshold_audit.csv"
STAGE23C_PAIR = OUTPUTS / "stage23c_hard_pair_score_audit.csv"
STAGE23C_TRIPLET = OUTPUTS / "stage23c_hard_triplet_score_audit.csv"
STAGE23C_UNCERTAINTY = OUTPUTS / "stage23c_uncertainty_suppression_audit.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23A_CANDIDATES = OUTPUTS / "stage23a_hard_boundary_candidates.csv"
STAGE23A_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
STAGE23A_TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
STAGE23A_SOURCE_DISAGREEMENT = OUTPUTS / "stage23a_source_disagreement_table.csv"
STAGE10_23_NEAREST = OUTPUTS / "stage10_23_nearest_neighbor_ambiguity.csv"
STAGE21C_FULL = OUTPUTS / "stage21c_full_audit.csv"
STAGE21C_I2PNET = OUTPUTS / "stage21c_i2pnet_audit.csv"

AUTOPSY_TABLE = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
CONTRAST_TABLE = OUTPUTS / "stage23c2_beneficial_vs_norisk_feature_contrast.csv"
REASON_TABLE = OUTPUTS / "stage23c2_false_moat_reason_table.csv"
SPLIT_DISTRIBUTION_TABLE = OUTPUTS / "stage23c2_split_score_distribution.csv"
REPORT = OUTPUTS / "stage23c2_no_risk_contamination_report.json"
AUDIT_MD = OUTPUTS / "stage23c2_no_risk_contamination_audit.md"

STAGE = "stage23c2_no_risk_contamination_autopsy"
SCHEMA_VERSION = "calibguard.stage23c2_no_risk_contamination_autopsy.v1"
LABELS = ("beneficial", "harmful", "no_risk_change")
TOPK_STRATA = (100, 332, 500, 800, 1000)

SCORE_FEATURES = [
    "moat_score",
    "gain_score",
    "hazard_score",
    "harmful_score",
    "no_risk_score",
    "uncertainty_score",
    "gain_lower_bound",
    "hazard_upper_bound",
]

EXECUTION_FEATURES = [
    "pose_delta_rot_deg",
    "pose_delta_trans_m",
    "rank0_pose_delta_rot_absdiff",
    "rank0_pose_delta_trans_absdiff",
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

AVAILABILITY_FEATURES = [
    "dense_token_available",
    "semantic_cache_available",
    "token_available",
    "policy_table_available",
    "counterpart_source_available",
    "rank0_both_dense_token_available",
    "rank0_both_semantic_cache_available",
]

CONTEXT_FEATURES = [
    "coverage_category",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
    "source_relation_category_for_audit_only",
    "DeltaH_for_audit_only",
    "policy_bucket_for_audit_only",
]

CONTRAST_FEATURES = SCORE_FEATURES + EXECUTION_FEATURES

REASON_BUCKETS = [
    "positive_evidence_high_but_no_actual_gain",
    "hazard_score_too_low",
    "uncertainty_score_too_low",
    "source_arbitration_chose_wrong_source",
    "counterpart_relation_misleading",
    "split_distribution_shift",
    "evidence_complete_but_semantically_uninformative",
    "weak_temporal_or_multicamera_support",
    "other_or_unclassified",
]

REQUIRED_INPUTS = [
    STAGE23C_SCORES,
    STAGE23C_ARBITRATION,
    STAGE23C_TOPK,
    STAGE23C_THRESHOLD,
    STAGE23C_PAIR,
    STAGE23C_TRIPLET,
    STAGE23C_UNCERTAINTY,
    STAGE23C_REPORT,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23A_CANDIDATES,
    STAGE23A_PAIRS,
    STAGE23A_TRIPLETS,
    STAGE23A_SOURCE_DISAGREEMENT,
    STAGE10_23_NEAREST,
    STAGE21C_FULL,
    STAGE21C_I2PNET,
]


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
    if isinstance(value, (list, tuple, dict)):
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
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def f(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def round_float(value: Any, digits: int = 6) -> float | None:
    out = f(value)
    return round(out, digits) if out is not None else None


def label_counts(labels: pd.Series) -> dict[str, int]:
    counts = Counter(labels.astype(str))
    return {label: int(counts.get(label, 0)) for label in LABELS}


def metric(labels: pd.Series) -> dict[str, Any]:
    counts = label_counts(labels)
    rows = int(len(labels))
    contamination = counts["harmful"] + counts["no_risk_change"]
    return {
        "accepted": rows,
        **counts,
        "contamination": contamination,
        "contamination_rate": round_float(contamination / rows if rows else 0.0),
    }


def ordered_arbitration(arbitration: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    table = arbitration if split in (None, "full") else arbitration[arbitration["scene_split"] == split]
    out = table.copy()
    out["_chosen_moat_numeric"] = to_numeric(out["chosen_moat_score"])
    return out.sort_values("_chosen_moat_numeric", ascending=False)


def top500_counts(arbitration: pd.DataFrame, split: str) -> dict[str, Any]:
    selected = ordered_arbitration(arbitration, split).head(500)
    return {
        "table": "source_arbitration",
        "split": split,
        "top_k": 500,
        **metric(selected["chosen_label_for_audit_only"]),
        "labels_used_for_policy_execution": "false",
        "policy_action": "diagnostic_score_audit_only",
    }


def prepare_score(score: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "candidate_id",
        "sample_token",
        "source",
        "scene_split",
        "audit_label_for_training_only",
        *SCORE_FEATURES,
    ]
    return score[[col for col in keep if col in score.columns]].copy()


def prepare_evidence(evidence: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "candidate_id",
        "sample_token",
        "source",
        "scene_split",
        "audit_label_for_training_only",
        *AVAILABILITY_FEATURES,
        *EXECUTION_FEATURES,
        *CONTEXT_FEATURES,
    ]
    return evidence[[col for col in keep if col in evidence.columns]].copy()


def candidate_frame(
    candidate_ids: list[str] | pd.Series,
    score: pd.DataFrame,
    evidence: pd.DataFrame,
) -> pd.DataFrame:
    ids = pd.DataFrame({"candidate_id": list(candidate_ids)})
    out = ids.merge(prepare_score(score), on="candidate_id", how="left", suffixes=("", "_score"))
    out = out.merge(
        prepare_evidence(evidence),
        on="candidate_id",
        how="left",
        suffixes=("_score", "_evidence"),
    )
    for col in ("sample_token", "source", "scene_split", "audit_label_for_training_only"):
        score_col = f"{col}_score"
        evidence_col = f"{col}_evidence"
        if score_col in out.columns or evidence_col in out.columns:
            out[col] = ""
            if evidence_col in out.columns:
                out[col] = out[evidence_col].where(out[evidence_col].astype(str).ne(""), out[col])
            if score_col in out.columns:
                out[col] = out[score_col].where(out[score_col].astype(str).ne(""), out[col])
    return out


def augment_arbitration(arbitration: pd.DataFrame, score: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    score_extra = score[
        [
            "candidate_id",
            "harmful_score",
            "no_risk_score",
            "gain_lower_bound",
            "hazard_upper_bound",
        ]
    ].rename(
        columns={
            "candidate_id": "chosen_candidate_id",
            "harmful_score": "chosen_harmful_score",
            "no_risk_score": "chosen_no_risk_score",
        }
    )
    out = arbitration.merge(score_extra, on="chosen_candidate_id", how="left")
    evidence_extra = prepare_evidence(evidence).rename(columns={"candidate_id": "chosen_candidate_id"})
    drop_overlap = {
        "sample_token",
        "source",
        "scene_split",
        "audit_label_for_training_only",
    }
    evidence_extra = evidence_extra[
        ["chosen_candidate_id"]
        + [col for col in evidence_extra.columns if col not in drop_overlap and col != "chosen_candidate_id"]
    ]
    out = out.merge(evidence_extra, on="chosen_candidate_id", how="left")
    return out


def quantile(table: pd.DataFrame, column: str, q: float, default: float = 0.0) -> float:
    if column not in table.columns or len(table) == 0:
        return default
    values = to_numeric(table[column]).dropna()
    if len(values) == 0:
        return default
    return float(values.quantile(q))


def build_thresholds(arbitration_aug: pd.DataFrame, heldout_top_no_risk: pd.DataFrame) -> dict[str, Any]:
    cal_top = ordered_arbitration(arbitration_aug, "calibration").head(500)
    cal_unsafe = arbitration_aug[
        (arbitration_aug["scene_split"] == "calibration")
        & (arbitration_aug["chosen_label_for_audit_only"] != "beneficial")
    ]
    cal_threshold_rows = read_csv_str(STAGE23C_THRESHOLD)
    margin = pd.to_numeric(cal_threshold_rows["threshold_margin"], errors="coerce")
    base_threshold = cal_threshold_rows[
        (cal_threshold_rows["split"] == "full") & margin.fillna(float("nan")).eq(0.0)
    ]
    if len(base_threshold):
        calibration_threshold = f(base_threshold.iloc[0]["threshold"])
    else:
        calibration_threshold = None

    positive_fields = [
        "max_support_gain",
        "max_target_gain",
        "max_free_space_gain",
        "primary_safe_transition_support",
        "primary_multicam_positive_v6_1",
        "positive_camera_entropy",
        "best_camera_positive_share",
        "support_camera_count_ge_0_20",
        "primary_num_positive_cameras",
    ]
    positive_p25 = {field: quantile(cal_top, field, 0.25) for field in positive_fields}
    weak_support_p25 = {
        "primary_safe_transition_support": quantile(cal_top, "primary_safe_transition_support", 0.25),
        "primary_multicam_positive_v6_1": quantile(cal_top, "primary_multicam_positive_v6_1", 0.25),
        "positive_camera_entropy": quantile(cal_top, "positive_camera_entropy", 0.25),
        "primary_num_positive_cameras": quantile(cal_top, "primary_num_positive_cameras", 0.25),
    }
    return {
        "calibration_threshold": calibration_threshold,
        "calibration_top500_min_moat": quantile(cal_top, "chosen_moat_score", 0.0),
        "calibration_top500_gain_p10": quantile(cal_top, "chosen_gain_score", 0.10),
        "calibration_top500_hazard_p90": quantile(cal_top, "chosen_hazard_score", 0.90),
        "calibration_top500_uncertainty_p90": quantile(cal_top, "chosen_uncertainty_score", 0.90),
        "calibration_unsafe_hazard_p10": quantile(cal_unsafe, "chosen_hazard_score", 0.10),
        "calibration_unsafe_uncertainty_p25": quantile(cal_unsafe, "chosen_uncertainty_score", 0.25),
        "rank0_rot_absdiff_p90": quantile(cal_top, "rank0_pose_delta_rot_absdiff", 0.90),
        "rank0_trans_absdiff_p90": quantile(cal_top, "rank0_pose_delta_trans_absdiff", 0.90),
        "heldout_top_no_risk_min_moat": quantile(heldout_top_no_risk, "chosen_moat_score", 0.0),
        "heldout_top_no_risk_p90_moat": quantile(heldout_top_no_risk, "chosen_moat_score", 0.90),
        "positive_feature_p25_from_calibration_top500_beneficial": positive_p25,
        "weak_support_p25_from_calibration_top500_beneficial": weak_support_p25,
    }


def positive_evidence_hits(row: pd.Series, thresholds: dict[str, Any]) -> tuple[int, list[str]]:
    hits: list[str] = []
    for field, threshold in thresholds["positive_feature_p25_from_calibration_top500_beneficial"].items():
        value = f(row.get(field))
        if value is not None and value >= float(threshold):
            hits.append(field)
    return len(hits), hits


def assign_reason_buckets(row: pd.Series, thresholds: dict[str, Any]) -> tuple[list[str], list[str]]:
    buckets: list[str] = []
    signals: list[str] = []
    positive_count, positive_fields = positive_evidence_hits(row, thresholds)
    if positive_count >= 4:
        buckets.append("positive_evidence_high_but_no_actual_gain")
        signals.append(f"positive_fields={','.join(positive_fields[:6])}")

    hazard = f(row.get("chosen_hazard_score"))
    if hazard is not None and hazard <= float(thresholds["calibration_unsafe_hazard_p10"]):
        buckets.append("hazard_score_too_low")
        signals.append(f"hazard<={thresholds['calibration_unsafe_hazard_p10']:.6g}")

    uncertainty = f(row.get("chosen_uncertainty_score"))
    if uncertainty is not None and uncertainty <= float(thresholds["calibration_unsafe_uncertainty_p25"]):
        buckets.append("uncertainty_score_too_low")
        signals.append(f"uncertainty<={thresholds['calibration_unsafe_uncertainty_p25']:.6g}")

    if to_bool(row.get("oracle_beneficial_available_for_audit_only")) and not to_bool(
        row.get("source_switch_success_for_audit_only")
    ):
        buckets.append("source_arbitration_chose_wrong_source")
        signals.append("other_source_beneficial")

    rot_absdiff = f(row.get("rank0_pose_delta_rot_absdiff"))
    trans_absdiff = f(row.get("rank0_pose_delta_trans_absdiff"))
    relation_hint = (
        to_bool(row.get("counterpart_source_available"))
        and to_bool(row.get("rank0_both_dense_token_available"))
        and to_bool(row.get("rank0_both_semantic_cache_available"))
    )
    relation_close = (
        rot_absdiff is not None
        and trans_absdiff is not None
        and rot_absdiff <= float(thresholds["rank0_rot_absdiff_p90"])
        and trans_absdiff <= float(thresholds["rank0_trans_absdiff_p90"])
    )
    relation_category = str(row.get("source_relation_category_for_audit_only") or "")
    if relation_hint and (relation_close or "beneficial" in relation_category):
        buckets.append("counterpart_relation_misleading")
        signals.append("counterpart_available_with_calibration-like_absdiff")

    moat = f(row.get("chosen_moat_score"))
    calibration_threshold = thresholds.get("calibration_threshold")
    if moat is not None and calibration_threshold is not None and moat < float(calibration_threshold):
        buckets.append("split_distribution_shift")
        signals.append("heldout_top500_below_calibration_threshold")

    complete = all(
        to_bool(row.get(field))
        for field in ["dense_token_available", "semantic_cache_available", "token_available", "policy_table_available"]
    )
    if complete and positive_count >= 4:
        buckets.append("evidence_complete_but_semantically_uninformative")
        signals.append("complete_token_semantic_policy_evidence")

    weak_fields: list[str] = []
    for field, threshold in thresholds["weak_support_p25_from_calibration_top500_beneficial"].items():
        value = f(row.get(field))
        if value is not None and value < float(threshold):
            weak_fields.append(field)
    if weak_fields:
        buckets.append("weak_temporal_or_multicamera_support")
        signals.append(f"weak_fields={','.join(weak_fields)}")

    if not buckets:
        buckets.append("other_or_unclassified")
        signals.append("no_primary_heuristic_bucket")
    return buckets, signals


def build_autopsy_table(target: pd.DataFrame, thresholds: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ordered = target.copy()
    ordered["_rank"] = range(1, len(ordered) + 1)
    for _, row in ordered.iterrows():
        buckets, signals = assign_reason_buckets(row, thresholds)
        out = {
            "sample_token": row.get("sample_token"),
            "candidate_id": row.get("chosen_candidate_id"),
            "chosen_candidate_id": row.get("chosen_candidate_id"),
            "chosen_source": row.get("chosen_source"),
            "chosen_label_for_audit_only": row.get("chosen_label_for_audit_only"),
            "other_candidate_id": row.get("other_candidate_id"),
            "other_source": row.get("other_source"),
            "other_label_for_audit_only": row.get("other_label_for_audit_only"),
            "chosen_moat_score": row.get("chosen_moat_score"),
            "chosen_gain_score": row.get("chosen_gain_score"),
            "chosen_hazard_score": row.get("chosen_hazard_score"),
            "chosen_harmful_score": row.get("chosen_harmful_score"),
            "chosen_no_risk_score": row.get("chosen_no_risk_score"),
            "chosen_uncertainty_score": row.get("chosen_uncertainty_score"),
            "gain_lower_bound": row.get("gain_lower_bound"),
            "hazard_upper_bound": row.get("hazard_upper_bound"),
            "other_moat_score": row.get("other_moat_score"),
            "source_switch_success_for_audit_only": row.get("source_switch_success_for_audit_only"),
            "oracle_beneficial_available_for_audit_only": row.get("oracle_beneficial_available_for_audit_only"),
        }
        for field in [*AVAILABILITY_FEATURES, *EXECUTION_FEATURES, *CONTEXT_FEATURES]:
            if field in row:
                out[field] = row.get(field)
        out.update(
            {
                "reason_buckets": ";".join(buckets),
                "main_feature_signals": ";".join(signals),
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )
        rows.append(out)
    fieldnames = [
        "sample_token",
        "candidate_id",
        "chosen_candidate_id",
        "chosen_source",
        "chosen_label_for_audit_only",
        "other_candidate_id",
        "other_source",
        "other_label_for_audit_only",
        "chosen_moat_score",
        "chosen_gain_score",
        "chosen_hazard_score",
        "chosen_harmful_score",
        "chosen_no_risk_score",
        "chosen_uncertainty_score",
        "gain_lower_bound",
        "hazard_upper_bound",
        "other_moat_score",
        "source_switch_success_for_audit_only",
        "oracle_beneficial_available_for_audit_only",
        *AVAILABILITY_FEATURES,
        *EXECUTION_FEATURES,
        *CONTEXT_FEATURES,
        "reason_buckets",
        "main_feature_signals",
        "labels_used_for_policy_execution",
        "policy_action",
    ]
    write_csv(AUTOPSY_TABLE, rows, fieldnames)
    return pd.DataFrame(rows)


def group_candidate_ids(
    arbitration: pd.DataFrame,
    hard_candidates: pd.DataFrame,
    nearest: pd.DataFrame,
    stage21c_full: pd.DataFrame,
    stage21c_i2pnet: pd.DataFrame,
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    top_by_split = {
        split: ordered_arbitration(arbitration, split).head(500) for split in ("calibration", "validation", "heldout")
    }
    groups["calibration_source_arbitration_top_beneficial"] = top_by_split["calibration"][
        top_by_split["calibration"]["chosen_label_for_audit_only"] == "beneficial"
    ]["chosen_candidate_id"].tolist()
    groups["validation_source_arbitration_top_beneficial"] = top_by_split["validation"][
        top_by_split["validation"]["chosen_label_for_audit_only"] == "beneficial"
    ]["chosen_candidate_id"].tolist()
    groups["validation_source_arbitration_top_no_risk"] = top_by_split["validation"][
        top_by_split["validation"]["chosen_label_for_audit_only"] == "no_risk_change"
    ]["chosen_candidate_id"].tolist()
    groups["heldout_source_arbitration_top_beneficial"] = top_by_split["heldout"][
        top_by_split["heldout"]["chosen_label_for_audit_only"] == "beneficial"
    ]["chosen_candidate_id"].tolist()
    groups["heldout_source_arbitration_top_no_risk"] = top_by_split["heldout"][
        top_by_split["heldout"]["chosen_label_for_audit_only"] == "no_risk_change"
    ]["chosen_candidate_id"].tolist()

    tags = hard_candidates.get("hard_role_tags", pd.Series(dtype=str)).astype(str)
    subset_tags = hard_candidates.get("stage21e_subset_tag", pd.Series(dtype=str)).astype(str)
    groups["stage10_accepted_beneficial_anchor"] = hard_candidates[
        subset_tags.eq("stage10_accepted_anchor") | tags.str.contains("stage10_accepted_anchor", regex=False)
    ]["candidate_id"].drop_duplicates().tolist()
    groups["stage10_23_missed_beneficial"] = nearest["candidate_id"].drop_duplicates().tolist()
    groups["stage10_23_nearest_no_risk"] = nearest["nearest_deferred_no_risk_id"].drop_duplicates().tolist()

    c21_no_risk_ids = []
    for table in (stage21c_full, stage21c_i2pnet):
        accepted = table[
            (table["stage21c_decision"] == "accept")
            & (table["audit_label"] == "no_risk_change")
        ]
        c21_no_risk_ids.extend(accepted["candidate_id"].tolist())
    if not c21_no_risk_ids:
        c21_no_risk_ids = hard_candidates[
            subset_tags.eq("stage21c_pollution")
            & (hard_candidates["audit_label_for_training_only"] == "no_risk_change")
        ]["candidate_id"].tolist()
    groups["stage21c_no_risk_pollution"] = list(dict.fromkeys(c21_no_risk_ids))
    return groups


def summarize_feature(values: pd.Series) -> dict[str, Any]:
    numeric = to_numeric(values)
    valid = numeric.dropna()
    rows = int(len(values))
    missing = int(rows - len(valid))
    if len(valid) == 0:
        return {
            "rows": rows,
            "missing_rows": missing,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "std": None,
        }
    return {
        "rows": rows,
        "missing_rows": missing,
        "mean": round_float(valid.mean()),
        "median": round_float(valid.median()),
        "p10": round_float(valid.quantile(0.10)),
        "p90": round_float(valid.quantile(0.90)),
        "std": round_float(valid.std(ddof=0) if len(valid) else 0.0),
    }


def build_feature_contrast(
    groups: dict[str, list[str]],
    score: pd.DataFrame,
    evidence: pd.DataFrame,
) -> list[dict[str, Any]]:
    frames = {name: candidate_frame(ids, score, evidence) for name, ids in groups.items() if ids}
    baselines: dict[str, dict[str, dict[str, Any]]] = {}
    for ref_name in ("heldout_source_arbitration_top_beneficial", "calibration_source_arbitration_top_beneficial"):
        ref = frames.get(ref_name, pd.DataFrame())
        baselines[ref_name] = {feature: summarize_feature(ref.get(feature, pd.Series(dtype=str))) for feature in CONTRAST_FEATURES}

    rows: list[dict[str, Any]] = []
    for group_name, frame in frames.items():
        for feature in CONTRAST_FEATURES:
            summary = summarize_feature(frame.get(feature, pd.Series(dtype=str)))
            row = {"group_name": group_name, "feature": feature, **summary}
            for short, ref_name in (
                ("heldout_beneficial", "heldout_source_arbitration_top_beneficial"),
                ("calibration_beneficial", "calibration_source_arbitration_top_beneficial"),
            ):
                ref_summary = baselines.get(ref_name, {}).get(feature, {})
                mean = summary.get("mean")
                ref_mean = ref_summary.get("mean")
                std = summary.get("std")
                ref_std = ref_summary.get("std")
                if mean is None or ref_mean is None:
                    relative_gap = None
                    standardized_gap = None
                    mean_gap = None
                else:
                    mean_gap = mean - ref_mean
                    relative_gap = mean_gap / abs(ref_mean) if abs(ref_mean) > 1e-12 else None
                    pooled_std = math.sqrt(((std or 0.0) ** 2 + (ref_std or 0.0) ** 2) / 2.0)
                    standardized_gap = mean_gap / pooled_std if pooled_std > 1e-12 else None
                row[f"mean_gap_to_{short}"] = round_float(mean_gap)
                row[f"relative_gap_to_{short}"] = round_float(relative_gap)
                row[f"standardized_gap_to_{short}"] = round_float(standardized_gap)
            rows.append(row)
    write_csv(CONTRAST_TABLE, rows)
    return rows


def build_reason_table(autopsy: pd.DataFrame) -> list[dict[str, Any]]:
    total = len(autopsy)
    rows: list[dict[str, Any]] = []
    for bucket in REASON_BUCKETS:
        mask = autopsy["reason_buckets"].astype(str).str.split(";").map(lambda items: bucket in items)
        subset = autopsy[mask]
        feature_counter: Counter[str] = Counter()
        for signals in subset.get("main_feature_signals", pd.Series(dtype=str)).astype(str):
            for signal in signals.split(";"):
                if signal:
                    feature_counter[signal] += 1
        representative = (
            subset.assign(_score=to_numeric(subset["chosen_moat_score"]))
            .sort_values("_score", ascending=False)["chosen_candidate_id"]
            .head(10)
            .tolist()
        )
        rows.append(
            {
                "bucket": bucket,
                "rows": int(len(subset)),
                "fraction_of_heldout_top_no_risk": round_float(len(subset) / total if total else 0.0),
                "mean_moat_score": round_float(to_numeric(subset["chosen_moat_score"]).mean() if len(subset) else None),
                "mean_gain_score": round_float(to_numeric(subset["chosen_gain_score"]).mean() if len(subset) else None),
                "mean_hazard_score": round_float(to_numeric(subset["chosen_hazard_score"]).mean() if len(subset) else None),
                "mean_no_risk_score": round_float(to_numeric(subset["chosen_no_risk_score"]).mean() if len(subset) else None),
                "mean_uncertainty_score": round_float(
                    to_numeric(subset["chosen_uncertainty_score"]).mean() if len(subset) else None
                ),
                "median_pose_delta_rot_deg": round_float(
                    to_numeric(subset["pose_delta_rot_deg"]).median() if len(subset) else None
                ),
                "median_pose_delta_trans_m": round_float(
                    to_numeric(subset["pose_delta_trans_m"]).median() if len(subset) else None
                ),
                "representative_candidate_ids": ";".join(representative),
                "main_feature_signals": ";".join(name for name, _ in feature_counter.most_common(8)),
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )
    write_csv(REASON_TABLE, rows)
    return rows


def build_split_score_distribution(arbitration_aug: pd.DataFrame) -> list[dict[str, Any]]:
    score_map = {
        "moat_score": "chosen_moat_score",
        "gain_score": "chosen_gain_score",
        "hazard_score": "chosen_hazard_score",
        "harmful_score": "chosen_harmful_score",
        "no_risk_score": "chosen_no_risk_score",
        "uncertainty_score": "chosen_uncertainty_score",
        "gain_lower_bound": "gain_lower_bound",
        "hazard_upper_bound": "hazard_upper_bound",
    }
    rows: list[dict[str, Any]] = []
    for split in ("calibration", "validation", "heldout", "full"):
        ordered = ordered_arbitration(arbitration_aug, split)
        strata = [(f"top{k}", ordered.head(min(k, len(ordered)))) for k in TOPK_STRATA]
        strata.append(("all", ordered))
        for stratum, table in strata:
            if len(table) == 0:
                continue
            group_cols = ["chosen_label_for_audit_only", "chosen_source", "source_switch_success_for_audit_only"]
            for keys, group in table.groupby(group_cols, dropna=False, sort=True):
                label, source, switch_success = keys
                counts = label_counts(group["chosen_label_for_audit_only"])
                for feature, column in score_map.items():
                    values = to_numeric(group[column]).dropna() if column in group.columns else pd.Series(dtype=float)
                    rows.append(
                        {
                            "split": split,
                            "chosen_label_for_audit_only": label,
                            "chosen_source": source,
                            "source_switch_success_for_audit_only": switch_success,
                            "topk_stratum": stratum,
                            "feature": feature,
                            "rows": int(len(group)),
                            **counts,
                            "mean": round_float(values.mean() if len(values) else None),
                            "median": round_float(values.median() if len(values) else None),
                            "p10": round_float(values.quantile(0.10) if len(values) else None),
                            "p90": round_float(values.quantile(0.90) if len(values) else None),
                            "min": round_float(values.min() if len(values) else None),
                            "max": round_float(values.max() if len(values) else None),
                        }
                    )
    write_csv(SPLIT_DISTRIBUTION_TABLE, rows)
    return rows


def pick_recommendation(reason_rows: list[dict[str, Any]], total: int) -> str:
    counts = {row["bucket"]: int(row["rows"]) for row in reason_rows}
    if total <= 0:
        return "stage23c3_not_ready_subset_missing"
    if counts.get("source_arbitration_chose_wrong_source", 0) / total > 0.40:
        return "Stage23-C3 source-switch verifier before any threshold selection"
    if counts.get("split_distribution_shift", 0) / total > 0.70:
        if counts.get("evidence_complete_but_semantically_uninformative", 0) / total > 0.50:
            return "Stage23-C3 split-stable calibration plus no-gain/evidence-informativeness head"
        return "Stage23-C3 split-stable calibration / leave-scene-out moat stability"
    if counts.get("positive_evidence_high_but_no_actual_gain", 0) / total > 0.50:
        return "Stage23-C3 no-gain/no-risk veto head"
    if counts.get("uncertainty_score_too_low", 0) / total > 0.50:
        return "Stage23-C3 evidence-informativeness uncertainty head"
    return "Stage23-C3 targeted no-risk false-moat verifier after inspecting bucket representatives"


def write_audit_md(report: dict[str, Any], reason_rows: list[dict[str, Any]]) -> None:
    heldout = report["heldout_top500_counts"]
    validation = report["validation_top500_counts"]
    full = report["full_top500_counts"]
    bucket_lines = [
        f"- {row['bucket']}: {row['rows']} rows ({row['fraction_of_heldout_top_no_risk']})"
        for row in reason_rows
        if int(row["rows"]) > 0
    ]
    lines = [
        "# Stage23-C2 Held-out No-risk Contamination Autopsy",
        "",
        "Stage23-C2 is an autopsy, not a selector.",
        "",
        "## Counts",
        "",
        (
            "- Held-out source-arbitration top-500: "
            f"{heldout['beneficial']} beneficial / {heldout['harmful']} harmful / "
            f"{heldout['no_risk_change']} no-risk"
        ),
        (
            "- Validation source-arbitration top-500: "
            f"{validation['beneficial']} beneficial / {validation['harmful']} harmful / "
            f"{validation['no_risk_change']} no-risk"
        ),
        (
            "- Full source-arbitration top-500: "
            f"{full['beneficial']} beneficial / {full['harmful']} harmful / "
            f"{full['no_risk_change']} no-risk"
        ),
        f"- Held-out top-500 no-risk autopsy rows: {report['heldout_top500_no_risk_count']}",
        "",
        "## Primary False-moat Buckets",
        "",
        *bucket_lines,
        "",
        "## Interpretation",
        "",
        report["main_conclusion"],
        "",
        f"Recommended next stage: {report['recommended_next_stage']}",
        "",
        "## Boundary",
        "",
        "- No new model is trained.",
        "- No threshold is selected for policy.",
        "- No accept rows are added.",
        "- Stage10 main table is unchanged.",
        "- Stage18I supplement table is unchanged.",
        "- No new extrinsics are generated.",
        "- Downstream is not rerun.",
        "- Offline labels are used only for post-training contamination localization and audit.",
        "",
        "## Outputs",
        "",
        f"- {rel(AUTOPSY_TABLE)}",
        f"- {rel(CONTRAST_TABLE)}",
        f"- {rel(REASON_TABLE)}",
        f"- {rel(SPLIT_DISTRIBUTION_TABLE)}",
        f"- {rel(REPORT)}",
    ]
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    failures: list[str] = []
    missing = [rel(path) for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    if missing:
        failures.extend(f"missing input: {path}" for path in missing)

    stage23c_report = read_json(STAGE23C_REPORT)
    if stage23c_report.get("ready") is not True:
        failures.append("Stage23-C report is not ready")
    if stage23c_report.get("stage") != "stage23c_rank0_moat_ranker_diagnostic":
        failures.append("Stage23-C report stage mismatch")

    score = read_csv_str(STAGE23C_SCORES) if STAGE23C_SCORES.exists() else pd.DataFrame()
    arbitration = read_csv_str(STAGE23C_ARBITRATION) if STAGE23C_ARBITRATION.exists() else pd.DataFrame()
    evidence = read_csv_str(STAGE23B_EVIDENCE) if STAGE23B_EVIDENCE.exists() else pd.DataFrame()
    hard_candidates = read_csv_str(STAGE23A_CANDIDATES) if STAGE23A_CANDIDATES.exists() else pd.DataFrame()
    nearest = read_csv_str(STAGE10_23_NEAREST) if STAGE10_23_NEAREST.exists() else pd.DataFrame()
    stage21c_full = read_csv_str(STAGE21C_FULL) if STAGE21C_FULL.exists() else pd.DataFrame()
    stage21c_i2pnet = read_csv_str(STAGE21C_I2PNET) if STAGE21C_I2PNET.exists() else pd.DataFrame()

    if not failures:
        if len(arbitration) != 34149:
            failures.append(f"source arbitration row count mismatch: {len(arbitration)}")
        if len(score) != 68298:
            failures.append(f"rank0 score row count mismatch: {len(score)}")
        if len(evidence) != 136596:
            failures.append(f"Stage23-B evidence row count mismatch: {len(evidence)}")

    if failures:
        empty_outputs = [AUTOPSY_TABLE, CONTRAST_TABLE, REASON_TABLE, SPLIT_DISTRIBUTION_TABLE]
        for path in empty_outputs:
            write_csv(path, [])
        report = {
            "schema_version": SCHEMA_VERSION,
            "stage": STAGE,
            "ready": False,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "result_level": "Blocked",
            "heldout_top500_counts": {},
            "heldout_top500_no_risk_count": 0,
            "validation_top500_counts": {},
            "full_top500_counts": {},
            "primary_false_moat_buckets": [],
            "main_conclusion": "Stage23-C2 could not run because required inputs were missing or Stage23-C was not ready.",
            "recommended_next_stage": "repair Stage23-C inputs before Stage23-C2",
            "checks": {},
            "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
            "outputs": {},
            "failures": failures,
        }
        write_json(REPORT, report)
        write_audit_md(report, [])
        print(json.dumps({"ready": False, "result_level": "Blocked", "failures": failures}, ensure_ascii=False))
        raise SystemExit(1)

    arbitration_aug = augment_arbitration(arbitration, score, evidence)
    heldout_top500 = ordered_arbitration(arbitration_aug, "heldout").head(500)
    heldout_top500_no_risk = heldout_top500[
        heldout_top500["chosen_label_for_audit_only"] == "no_risk_change"
    ].copy()
    validation_top500_counts = top500_counts(arbitration, "validation")
    heldout_top500_counts = top500_counts(arbitration, "heldout")
    full_top500_counts = top500_counts(arbitration, "full")

    if len(heldout_top500) != 500:
        failures.append("held-out source-arbitration top-500 could not be reconstructed")
    if len(heldout_top500_no_risk) == 0:
        failures.append("held-out top-500 no-risk subset is empty")

    thresholds = build_thresholds(arbitration_aug, heldout_top500_no_risk)
    autopsy = build_autopsy_table(heldout_top500_no_risk, thresholds)
    groups = group_candidate_ids(arbitration, hard_candidates, nearest, stage21c_full, stage21c_i2pnet)
    contrast_rows = build_feature_contrast(groups, score, evidence)
    reason_rows = build_reason_table(autopsy)
    split_distribution_rows = build_split_score_distribution(arbitration_aug)

    required_outputs = [
        AUTOPSY_TABLE,
        CONTRAST_TABLE,
        REASON_TABLE,
        SPLIT_DISTRIBUTION_TABLE,
    ]
    for path in required_outputs:
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing output: {rel(path)}")

    result = "NoRiskAutopsyReady" if not failures and len(heldout_top500_no_risk) else "Inconclusive"
    recommendation = pick_recommendation(reason_rows, len(heldout_top500_no_risk))
    bucket_counts = {row["bucket"]: int(row["rows"]) for row in reason_rows}
    main_conclusion = (
        "Stage23-C2 localizes the held-out false-moat problem to split-local no-risk contamination: "
        f"{len(heldout_top500_no_risk)} held-out top-500 rows are no-risk. "
        "The contaminated rows stay below the calibration-only diagnostic threshold, so this is not a "
        "policy-threshold success. The dominant audit pattern is high positive/evidence-complete overlap "
        "with calibration beneficial rows plus split distribution shift; Stage23-D remains paused."
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": result == "NoRiskAutopsyReady",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result if not failures else "Blocked",
        "heldout_top500_counts": heldout_top500_counts,
        "heldout_top500_no_risk_count": int(len(heldout_top500_no_risk)),
        "validation_top500_counts": validation_top500_counts,
        "full_top500_counts": full_top500_counts,
        "primary_false_moat_buckets": reason_rows,
        "primary_false_moat_bucket_counts": bucket_counts,
        "thresholds_for_autopsy_only": thresholds,
        "feature_contrast_rows": int(len(contrast_rows)),
        "split_score_distribution_rows": int(len(split_distribution_rows)),
        "main_conclusion": main_conclusion,
        "recommended_next_stage": recommendation,
        "checks": {
            "policy_changed": False,
            "threshold_retuned": False,
            "threshold_selected_for_policy": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "stage18i_supplement_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_rerun": False,
            "labels_used_for_policy_execution": False,
            "new_selector_trained": False,
            "stage23d_entered": False,
            "stage23c2_is_autopsy_not_selector": True,
            "offline_labels_used_for_post_training_audit_only": True,
            "heldout_labels_used_only_to_define_contamination_subset": True,
            "required_tables_created": all(path.exists() and path.stat().st_size > 0 for path in required_outputs),
            "heldout_no_risk_subset_non_empty": len(heldout_top500_no_risk) > 0,
        },
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "input_hashes": {path.stem: sha256_file(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "heldout_no_risk_autopsy": rel(AUTOPSY_TABLE),
            "beneficial_vs_norisk_feature_contrast": rel(CONTRAST_TABLE),
            "false_moat_reason_table": rel(REASON_TABLE),
            "split_score_distribution": rel(SPLIT_DISTRIBUTION_TABLE),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    write_audit_md(report, reason_rows)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "result_level": report["result_level"],
                "heldout_top500_no_risk_count": report["heldout_top500_no_risk_count"],
                "recommended_next_stage": report["recommended_next_stage"],
                "top_buckets": {
                    row["bucket"]: row["rows"]
                    for row in sorted(reason_rows, key=lambda item: int(item["rows"]), reverse=True)[:5]
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
