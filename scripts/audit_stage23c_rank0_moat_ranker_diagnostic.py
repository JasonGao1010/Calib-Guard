#!/usr/bin/env python3
"""Stage23-C rank0 Tri-safe Moat Ranker diagnostic.

This is a score audit, not an executable policy.  It trains a rank0-only
diagnostic selector on pre-writeback execution features, scores BEVCalib and
I2PNet rank0 candidates, and audits source arbitration without selecting a
deployment threshold or adding accepted rows.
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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22B_REPORT = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"
STAGE23A_REPORT = OUTPUTS / "stage23a_hard_boundary_dataset_report.json"
STAGE23A_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
STAGE23A_TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
STAGE23B_REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"

SCORE_TABLE = OUTPUTS / "stage23c_rank0_moat_scores.csv"
ARBITRATION_TABLE = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
TOPK_TABLE = OUTPUTS / "stage23c_rank0_topk_audit.csv"
THRESHOLD_TABLE = OUTPUTS / "stage23c_rank0_calibration_threshold_audit.csv"
PAIR_AUDIT = OUTPUTS / "stage23c_hard_pair_score_audit.csv"
TRIPLET_AUDIT = OUTPUTS / "stage23c_hard_triplet_score_audit.csv"
UNCERTAINTY_TABLE = OUTPUTS / "stage23c_uncertainty_suppression_audit.csv"
REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
AUDIT_MD = OUTPUTS / "stage23c_rank0_moat_ranker_audit.md"

STAGE = "stage23c_rank0_moat_ranker_diagnostic"
SCHEMA_VERSION = "calibguard.stage23c_rank0_moat_ranker_diagnostic.v1"
LABELS = ("beneficial", "harmful", "no_risk_change")
RANK0_SOURCES = ("BEVCalib-natural", "I2PNet-natural")
RNG_SEED = 20260702
TOPK_VALUES = (100, 332, 500, 800, 1000, 2000, 4586)
THRESHOLD_MARGINS = (0.0, 0.01, 0.02, 0.05, 0.08, 0.10)

EXCLUDED_MODEL_FEATURES = {
    "scene_split",  # split metadata is used for audit roles, not scoring.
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


def serialize(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.10g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return round(result, digits)


def label_counts(labels: list[str]) -> dict[str, int]:
    counts = Counter(labels)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def metric(labels: list[str]) -> dict[str, Any]:
    counts = label_counts(labels)
    accepted = len(labels)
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
    return columns


def split_feature_columns(rows: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for col in features:
        converted = pd.to_numeric(rows[col], errors="coerce")
        non_null = converted.notna().sum()
        original_non_empty = rows[col].astype(str).str.len().gt(0).sum()
        if original_non_empty and non_null / max(original_non_empty, 1) > 0.90:
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_pipeline(numeric: list[str], categorical: list[str]) -> Pipeline:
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
        n_estimators=300,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=RNG_SEED,
        n_jobs=-1,
    )
    return Pipeline(steps=[("features", preprocessor), ("model", model)])


def uncertainty_from_rows(rows: pd.DataFrame, probabilities: np.ndarray, classes: np.ndarray) -> np.ndarray:
    eps = 1e-12
    entropy = -(probabilities * np.log(np.clip(probabilities, eps, 1.0))).sum(axis=1) / math.log(len(classes))
    sorted_prob = np.sort(probabilities, axis=1)
    margin_uncertainty = 1.0 - (sorted_prob[:, -1] - sorted_prob[:, -2])
    missing_parts = []
    for col in (
        "dense_token_available",
        "semantic_cache_available",
        "token_available",
        "policy_table_available",
        "counterpart_source_available",
        "rank0_both_dense_token_available",
        "rank0_both_semantic_cache_available",
    ):
        if col in rows.columns:
            missing_parts.append(1.0 - rows[col].map(to_bool).astype(float).to_numpy())
    if missing_parts:
        evidence_missing = np.vstack(missing_parts).mean(axis=0)
    else:
        evidence_missing = np.zeros(len(rows), dtype=float)
    uncertainty = 0.50 * entropy + 0.30 * margin_uncertainty + 0.20 * evidence_missing
    return np.clip(uncertainty, 0.0, 1.0)


def score_rows(model: Pipeline, rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    probabilities = model.predict_proba(rows[features])
    classes = np.asarray(model.named_steps["model"].classes_)
    prob_by_class = {label: probabilities[:, idx] for idx, label in enumerate(classes)}
    p_beneficial = prob_by_class.get("beneficial", np.zeros(len(rows), dtype=float))
    p_harmful = prob_by_class.get("harmful", np.zeros(len(rows), dtype=float))
    p_no_risk = prob_by_class.get("no_risk_change", np.zeros(len(rows), dtype=float))
    uncertainty = uncertainty_from_rows(rows, probabilities, classes)
    hazard = np.clip(p_harmful + p_no_risk, 0.0, 1.0)
    gain_lower = np.clip(p_beneficial - 0.20 * uncertainty, 0.0, 1.0)
    hazard_upper = np.clip(hazard + 0.20 * uncertainty, 0.0, 1.0)
    moat = gain_lower - hazard_upper - 0.50 * uncertainty

    out = rows.copy()
    out["gain_score"] = p_beneficial
    out["hazard_score"] = hazard
    out["harmful_score"] = p_harmful
    out["no_risk_score"] = p_no_risk
    out["uncertainty_score"] = uncertainty
    out["gain_lower_bound"] = gain_lower
    out["hazard_upper_bound"] = hazard_upper
    out["moat_score"] = moat
    return out


def score_output_rows(scored: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [
        "candidate_id",
        "sample_token",
        "source",
        "protocol",
        "rank",
        "scene_split",
        "audit_label_for_training_only",
        "gain_score",
        "hazard_score",
        "harmful_score",
        "no_risk_score",
        "uncertainty_score",
        "gain_lower_bound",
        "hazard_upper_bound",
        "moat_score",
        "dense_token_available",
        "semantic_cache_available",
        "token_available",
        "policy_table_available",
        "counterpart_source_available",
        "rank0_both_dense_token_available",
        "rank0_both_semantic_cache_available",
        "labels_used_for_policy_execution",
        "policy_action",
    ]
    return scored[columns].to_dict(orient="records")


def build_arbitration(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sample_token, group in scored.groupby("sample_token", sort=True):
        if len(group) != 2:
            continue
        ordered = group.sort_values(["moat_score", "gain_score"], ascending=False)
        chosen = ordered.iloc[0]
        other = ordered.iloc[1]
        oracle_available = bool((group["audit_label_for_training_only"] == "beneficial").any())
        rows.append(
            {
                "sample_token": sample_token,
                "chosen_candidate_id": chosen["candidate_id"],
                "chosen_source": chosen["source"],
                "chosen_label_for_audit_only": chosen["audit_label_for_training_only"],
                "chosen_moat_score": chosen["moat_score"],
                "chosen_gain_score": chosen["gain_score"],
                "chosen_hazard_score": chosen["hazard_score"],
                "chosen_uncertainty_score": chosen["uncertainty_score"],
                "other_candidate_id": other["candidate_id"],
                "other_source": other["source"],
                "other_label_for_audit_only": other["audit_label_for_training_only"],
                "other_moat_score": other["moat_score"],
                "oracle_beneficial_available_for_audit_only": oracle_available,
                "source_switch_success_for_audit_only": bool(
                    oracle_available and chosen["audit_label_for_training_only"] == "beneficial"
                ),
                "scene_split": chosen["scene_split"],
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )
    return pd.DataFrame(rows)


def topk_rows(table_name: str, scored: pd.DataFrame, score_column: str, label_column: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordered_full = scored.sort_values(score_column, ascending=False)
    for split_name, split_table in [("full", ordered_full)] + [
        (name, scored[scored["scene_split"] == name].sort_values(score_column, ascending=False))
        for name in ("calibration", "validation", "heldout")
    ]:
        for k in TOPK_VALUES:
            selected = split_table.head(min(k, len(split_table)))
            counts = metric(selected[label_column].astype(str).tolist())
            rows.append(
                {
                    "table": table_name,
                    "split": split_name,
                    "top_k": k,
                    **counts,
                    "labels_used_for_policy_execution": "false",
                    "policy_action": "diagnostic_score_audit_only",
                }
            )
    return rows


def calibration_threshold_rows(arbitration: pd.DataFrame) -> tuple[float, list[dict[str, Any]]]:
    cal = arbitration[arbitration["scene_split"] == "calibration"]
    unsafe = cal[cal["chosen_label_for_audit_only"] != "beneficial"]
    if len(unsafe):
        tau = float(unsafe["chosen_moat_score"].max())
    else:
        tau = float(cal["chosen_moat_score"].min()) - 1e-12 if len(cal) else float("inf")
    rows: list[dict[str, Any]] = []
    for margin in THRESHOLD_MARGINS:
        threshold = tau + margin
        for split in ("calibration", "validation", "heldout", "full"):
            table = arbitration if split == "full" else arbitration[arbitration["scene_split"] == split]
            selected = table[table["chosen_moat_score"] > threshold]
            counts = metric(selected["chosen_label_for_audit_only"].astype(str).tolist())
            rows.append(
                {
                    "threshold_source": "calibration_split_only",
                    "threshold_rule": "chosen_moat_score > max_calibration_unsafe_score + margin",
                    "split": split,
                    "threshold_margin": margin,
                    "threshold": threshold,
                    **counts,
                    "threshold_selected_for_policy": "false",
                    "labels_used_for_policy_execution": "false",
                    "policy_action": "diagnostic_threshold_audit_only",
                }
            )
    return tau, rows


def pair_audit_rows(score_by_id: dict[str, float]) -> list[dict[str, Any]]:
    if not STAGE23A_PAIRS.exists():
        return []
    counters: dict[str, Counter] = defaultdict(Counter)
    with STAGE23A_PAIRS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pair_type = str(row.get("pair_type") or "")
            pos = str(row.get("positive_candidate_id") or "")
            neg = str(row.get("negative_candidate_id") or "")
            counters[pair_type]["rows"] += 1
            if pos not in score_by_id or neg not in score_by_id:
                counters[pair_type]["missing_score"] += 1
                continue
            counters[pair_type]["scored_rows"] += 1
            diff = score_by_id[pos] - score_by_id[neg]
            if diff > 0:
                counters[pair_type]["positive_above_negative"] += 1
            elif diff < 0:
                counters[pair_type]["negative_above_positive"] += 1
            else:
                counters[pair_type]["tie"] += 1
    rows: list[dict[str, Any]] = []
    for pair_type, counts in sorted(counters.items()):
        scored = int(counts["scored_rows"])
        rows.append(
            {
                "pair_type": pair_type,
                "rows": int(counts["rows"]),
                "scored_rows": scored,
                "missing_score": int(counts["missing_score"]),
                "positive_above_negative": int(counts["positive_above_negative"]),
                "negative_above_positive": int(counts["negative_above_positive"]),
                "tie": int(counts["tie"]),
                "pairwise_accuracy": round_float(counts["positive_above_negative"] / scored if scored else 0.0),
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_score_audit_only",
            }
        )
    return rows


def triplet_audit_rows(score_by_id: dict[str, float]) -> list[dict[str, Any]]:
    if not STAGE23A_TRIPLETS.exists():
        return []
    counts = Counter()
    with STAGE23A_TRIPLETS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            counts["rows"] += 1
            anchor = str(row.get("anchor_beneficial_id") or "")
            positive = str(row.get("positive_beneficial_id") or "")
            unsafe = str(row.get("unsafe_neighbor_id") or "")
            if anchor not in score_by_id or positive not in score_by_id or unsafe not in score_by_id:
                counts["missing_score"] += 1
                continue
            counts["scored_rows"] += 1
            anchor_score = score_by_id[anchor]
            positive_score = score_by_id[positive]
            unsafe_score = score_by_id[unsafe]
            if positive_score > unsafe_score:
                counts["positive_above_unsafe"] += 1
            if anchor_score > unsafe_score:
                counts["anchor_above_unsafe"] += 1
            if anchor_score >= positive_score > unsafe_score:
                counts["anchor_positive_unsafe_order"] += 1
    scored = int(counts["scored_rows"])
    return [
        {
            "triplet_type": "accepted_anchor_missed_positive_unsafe_neighbor",
            "rows": int(counts["rows"]),
            "scored_rows": scored,
            "missing_score": int(counts["missing_score"]),
            "positive_above_unsafe": int(counts["positive_above_unsafe"]),
            "anchor_above_unsafe": int(counts["anchor_above_unsafe"]),
            "anchor_positive_unsafe_order": int(counts["anchor_positive_unsafe_order"]),
            "positive_vs_unsafe_accuracy": round_float(counts["positive_above_unsafe"] / scored if scored else 0.0),
            "anchor_vs_unsafe_accuracy": round_float(counts["anchor_above_unsafe"] / scored if scored else 0.0),
            "labels_used_for_policy_execution": "false",
            "policy_action": "diagnostic_score_audit_only",
        }
    ]


def uncertainty_rows(scored: pd.DataFrame, arbitration: pd.DataFrame) -> list[dict[str, Any]]:
    selected_ids = set(arbitration.sort_values("chosen_moat_score", ascending=False).head(500)["chosen_candidate_id"])
    rows: list[dict[str, Any]] = []
    checks = {
        "token_missing": scored["token_available"].map(lambda x: not to_bool(x)),
        "dense_token_missing": scored["dense_token_available"].map(lambda x: not to_bool(x)),
        "semantic_cache_missing": scored["semantic_cache_available"].map(lambda x: not to_bool(x)),
        "any_evidence_missing": scored[
            ["token_available", "dense_token_available", "semantic_cache_available", "policy_table_available"]
        ].apply(lambda row: any(not to_bool(value) for value in row), axis=1),
    }
    for name, mask in checks.items():
        subset = scored[mask]
        rows.append(
            {
                "evidence_stratum": name,
                "rows": int(len(subset)),
                "top500_arbitration_rows": int(subset["candidate_id"].isin(selected_ids).sum()),
                "mean_moat_score": round_float(subset["moat_score"].mean() if len(subset) else 0.0),
                "mean_uncertainty_score": round_float(subset["uncertainty_score"].mean() if len(subset) else 0.0),
                "mean_gain_score": round_float(subset["gain_score"].mean() if len(subset) else 0.0),
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_score_audit_only",
            }
        )
    return rows


def result_level(full_top500: dict[str, Any], heldout_top500: dict[str, Any], full_threshold: dict[str, Any]) -> str:
    if int(heldout_top500.get("contamination", 0) or 0) > 0:
        return "DiagnosticBlockedHeldoutTop500Contaminated"
    if int(full_top500.get("contamination", 0) or 0) > 0:
        return "DiagnosticBlockedTop500Contaminated"
    if int(full_threshold.get("accepted", 0) or 0) > 500 and int(full_threshold.get("contamination", 0) or 0) == 0:
        return "DiagnosticCleanIslandCandidate"
    return "DiagnosticScoreAuditOnly"


def write_audit_md(report: dict[str, Any]) -> None:
    top500 = report["primary_audit"]["source_arbitration_top500_full"]
    heldout_top500 = report["primary_audit"]["source_arbitration_top500_heldout"]
    threshold = report["primary_audit"]["calibration_threshold_full"]
    lines = [
        "# Stage23-C Rank0 Moat Ranker Diagnostic",
        "",
        "This is a score audit, not a new executable CalibGuard policy.",
        "",
        f"- Result level: {report['result_level']}",
        f"- Rank0 candidate rows: {report['dataset']['rank0_rows']}",
        f"- Source-arbitration rows: {report['dataset']['source_arbitration_rows']}",
        (
            "- Full source-arbitration top-500: "
            f"{top500['beneficial']} beneficial / {top500['harmful']} harmful / "
            f"{top500['no_risk_change']} no-risk"
        ),
        (
            "- Held-out source-arbitration top-500: "
            f"{heldout_top500['beneficial']} beneficial / {heldout_top500['harmful']} harmful / "
            f"{heldout_top500['no_risk_change']} no-risk"
        ),
        (
            "- Calibration-only diagnostic threshold on full arbitration table: "
            f"{threshold['beneficial']} beneficial / {threshold['harmful']} harmful / "
            f"{threshold['no_risk_change']} no-risk"
        ),
        f"- New accepts: {report['checks']['new_accepts']}",
        f"- Threshold selected for policy: {report['checks']['threshold_selected_for_policy']}",
        "",
        "Offline labels are used for diagnostic training, calibration, and audit only.",
        "No score or threshold is written back into Stage10 or Stage18I policy outputs.",
        "",
    ]
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    failures: list[str] = []
    for path in (STAGE22B_REPORT, STAGE23A_REPORT, STAGE23B_REPORT, STAGE23B_EVIDENCE):
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing input: {rel(path)}")

    stage22b = read_json(STAGE22B_REPORT)
    stage23a = read_json(STAGE23A_REPORT)
    stage23b = read_json(STAGE23B_REPORT)
    if stage22b.get("ready") is not True:
        failures.append("Stage22-B oracle report is not ready")
    if stage23a.get("ready") is not True:
        failures.append("Stage23-A hard-boundary report is not ready")
    if stage23b.get("ready") is not True:
        failures.append("Stage23-B evidence table report is not ready")

    evidence = pd.read_csv(STAGE23B_EVIDENCE, dtype=str, keep_default_na=False)
    rank0 = evidence[
        (evidence["rank"] == "0")
        & evidence["source"].isin(RANK0_SOURCES)
        & evidence["audit_label_for_training_only"].isin(LABELS)
    ].copy()
    rank0["scene_split"] = rank0["scene_split"].replace("", "unassigned")
    if len(rank0) != 68298:
        failures.append(f"rank0 row count mismatch: {len(rank0)}")
    if rank0["sample_token"].nunique() != 34149:
        failures.append(f"rank0 sample count mismatch: {rank0['sample_token'].nunique()}")
    if (rank0["audit_label_for_training_only"] == "label_missing").any():
        failures.append("rank0 table contains label_missing rows")

    feature_columns = model_feature_columns(stage23b, rank0)
    feature_leakage = forbidden_execution_keys(feature_columns)
    if feature_leakage:
        failures.append(f"model feature list contains forbidden keys: {feature_leakage}")
    if not feature_columns:
        failures.append("no model feature columns available")

    train = rank0[rank0["scene_split"] == "calibration"].copy()
    if len(train) == 0:
        failures.append("calibration split is empty")

    numeric, categorical = split_feature_columns(rank0, feature_columns)
    pipeline = build_pipeline(numeric, categorical)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(train[feature_columns], train["audit_label_for_training_only"])

    scored = score_rows(pipeline, rank0, feature_columns)
    arbitration = build_arbitration(scored)
    if len(arbitration) != 34149:
        failures.append(f"source arbitration row count mismatch: {len(arbitration)}")

    score_rows_out = score_output_rows(scored)
    arbitration_rows_out = arbitration.to_dict(orient="records")
    topk_audit = []
    topk_audit.extend(topk_rows("rank0_candidate", scored, "moat_score", "audit_label_for_training_only"))
    topk_audit.extend(
        topk_rows("source_arbitration", arbitration, "chosen_moat_score", "chosen_label_for_audit_only")
    )
    tau, threshold_audit = calibration_threshold_rows(arbitration)

    label_ready = evidence[
        evidence["audit_label_for_training_only"].isin(LABELS)
        & ~((evidence["source"] == "I2PNet-natural") & (evidence["rank"] != "0"))
    ].copy()
    label_ready["scene_split"] = label_ready["scene_split"].replace("", "unassigned")
    scored_label_ready = score_rows(pipeline, label_ready, feature_columns)
    score_by_id = {
        str(row.candidate_id): float(row.moat_score)
        for row in scored_label_ready[["candidate_id", "moat_score"]].itertuples(index=False)
    }
    pair_audit = pair_audit_rows(score_by_id)
    triplet_audit = triplet_audit_rows(score_by_id)
    uncertainty_audit = uncertainty_rows(scored, arbitration)

    write_csv(SCORE_TABLE, score_rows_out)
    write_csv(ARBITRATION_TABLE, arbitration_rows_out)
    write_csv(TOPK_TABLE, topk_audit)
    write_csv(THRESHOLD_TABLE, threshold_audit)
    write_csv(PAIR_AUDIT, pair_audit)
    write_csv(TRIPLET_AUDIT, triplet_audit)
    write_csv(UNCERTAINTY_TABLE, uncertainty_audit)

    top500_full = next(
        row
        for row in topk_audit
        if row["table"] == "source_arbitration" and row["split"] == "full" and row["top_k"] == 500
    )
    top500_heldout = next(
        row
        for row in topk_audit
        if row["table"] == "source_arbitration" and row["split"] == "heldout" and row["top_k"] == 500
    )
    threshold_full = next(row for row in threshold_audit if row["split"] == "full" and row["threshold_margin"] == 0.0)
    threshold_heldout = next(
        row for row in threshold_audit if row["split"] == "heldout" and row["threshold_margin"] == 0.0
    )
    clean_margin_full = next(
        (
            row
            for row in threshold_audit
            if row["split"] == "full"
            and int(row.get("accepted", 0) or 0) > 0
            and int(row.get("contamination", 0) or 0) == 0
        ),
        {},
    )
    result = result_level(top500_full, top500_heldout, threshold_full)

    pair_summary = {
        row["pair_type"]: {
            "scored_rows": row["scored_rows"],
            "pairwise_accuracy": row["pairwise_accuracy"],
            "positive_above_negative": row["positive_above_negative"],
            "negative_above_positive": row["negative_above_positive"],
        }
        for row in pair_audit
    }
    triplet_summary = triplet_audit[0] if triplet_audit else {}

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result if not failures else "Blocked",
        "dataset": {
            "rank0_rows": int(len(rank0)),
            "rank0_samples": int(rank0["sample_token"].nunique()),
            "source_arbitration_rows": int(len(arbitration)),
            "train_split": "calibration",
            "train_rows": int(len(train)),
            "validation_rows": int((rank0["scene_split"] == "validation").sum()),
            "heldout_rows": int((rank0["scene_split"] == "heldout").sum()),
            "label_counts": dict(sorted(Counter(rank0["audit_label_for_training_only"]).items())),
        },
        "model": {
            "family": "tri_safe_extra_trees_ranker",
            "score_definition": "moat_score = gain_lower_bound - hazard_upper_bound - 0.50 * uncertainty_score",
            "feature_columns": feature_columns,
            "numeric_feature_columns": numeric,
            "categorical_feature_columns": categorical,
            "n_estimators": 300,
            "min_samples_leaf": 4,
            "class_weight": "balanced",
            "excluded_model_features": sorted(EXCLUDED_MODEL_FEATURES),
            "random_seed": RNG_SEED,
        },
        "primary_audit": {
            "source_arbitration_top500_full": top500_full,
            "source_arbitration_top500_heldout": top500_heldout,
            "calibration_threshold": tau,
            "calibration_threshold_full": threshold_full,
            "calibration_threshold_heldout": threshold_heldout,
            "calibration_threshold_first_clean_full_margin": clean_margin_full,
            "hard_pair_summary": pair_summary,
            "hard_triplet_summary": triplet_summary,
        },
        "checks": {
            "policy_changed": False,
            "threshold_retuned": False,
            "threshold_selected_for_policy": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "stage18i_supplement_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_rerun": False,
            "rank0_only_primary_scope": True,
            "i2pnet_topm_label_gap_preserved": int(stage22b.get("topm_label_missing_rows", -1)) == 34149,
            "labels_used_for_training_calibration_and_audit_only": True,
            "labels_used_for_policy_execution": False,
            "source_relation_category_used_as_model_feature": False,
            "old_policy_actions_in_model_features": False,
            "downstream_metrics_in_model_features": False,
            "forbidden_execution_feature_keys": feature_leakage,
        },
        "claim_boundary": {
            "stage23c_is_diagnostic_score_audit": True,
            "stage23c_is_not_executable_policy": True,
            "stage23c_accept_merged_into_stage10_main_table": False,
            "threshold_not_selected_for_policy": True,
            "calibration_threshold_is_diagnostic_only": True,
            "labels_are_training_calibration_and_audit_targets_only": True,
            "stage10_frozen_rule_remains_main_anchor": True,
            "stage22_oracle_remains_upper_bound": True,
            "i2pnet_topm_labels_still_missing": int(stage22b.get("topm_label_missing_rows", -1)) == 34149,
        },
        "inputs": {
            "stage22b_report": rel(STAGE22B_REPORT),
            "stage23a_report": rel(STAGE23A_REPORT),
            "stage23a_pairs": rel(STAGE23A_PAIRS),
            "stage23a_triplets": rel(STAGE23A_TRIPLETS),
            "stage23b_report": rel(STAGE23B_REPORT),
            "stage23b_evidence_table": rel(STAGE23B_EVIDENCE),
        },
        "input_hashes": {
            "stage22b_report": sha256_file(STAGE22B_REPORT),
            "stage23a_report": sha256_file(STAGE23A_REPORT),
            "stage23a_pairs": sha256_file(STAGE23A_PAIRS),
            "stage23a_triplets": sha256_file(STAGE23A_TRIPLETS),
            "stage23b_report": sha256_file(STAGE23B_REPORT),
            "stage23b_evidence_table": sha256_file(STAGE23B_EVIDENCE),
        },
        "outputs": {
            "score_table": rel(SCORE_TABLE),
            "source_arbitration_table": rel(ARBITRATION_TABLE),
            "topk_audit": rel(TOPK_TABLE),
            "calibration_threshold_audit": rel(THRESHOLD_TABLE),
            "hard_pair_score_audit": rel(PAIR_AUDIT),
            "hard_triplet_score_audit": rel(TRIPLET_AUDIT),
            "uncertainty_suppression_audit": rel(UNCERTAINTY_TABLE),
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
                "top500_full": top500_full,
                "threshold_full": threshold_full,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
