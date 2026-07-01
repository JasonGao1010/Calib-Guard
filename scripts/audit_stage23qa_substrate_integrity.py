#!/usr/bin/env python3
"""Stage23-QA deep substrate integrity audit.

This is a read-only contract audit inserted before any Stage23-C4 work. It
checks that Stage23-A/B/C/C2/C3 candidate alignment, labels, splits, source
arbitration, score sorting, counterpart relations, and policy-evidence merges
are internally consistent. It does not train a model, select a threshold, add
accepts, mutate Stage10/Stage18I, generate extrinsics, or rerun downstream.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22A_REPORT = OUTPUTS / "stage22a_full_data_to_downstream_contract_report.json"
STAGE22B_REPORT = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"
STAGE10_19_LOCKED_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE23A_CANDIDATES = OUTPUTS / "stage23a_hard_boundary_candidates.csv"
STAGE23A_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
STAGE23A_TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
STAGE23A_SOURCE_DISAGREEMENT = OUTPUTS / "stage23a_source_disagreement_table.csv"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23B_REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
STAGE23C_SCORES = OUTPUTS / "stage23c_rank0_moat_scores.csv"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C_TOPK = OUTPUTS / "stage23c_rank0_topk_audit.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C2_AUTOPSY = OUTPUTS / "stage23c2_heldout_no_risk_autopsy.csv"
STAGE23C2_REPORT = OUTPUTS / "stage23c2_no_risk_contamination_report.json"
STAGE23C3_SCORES = OUTPUTS / "stage23c3_no_gain_head_scores.csv"
STAGE23C3_ARBITRATION = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
STAGE23C3_CLEAN_PREFIX = OUTPUTS / "stage23c3_clean_prefix_audit.csv"
STAGE23C3_SUPPRESSION = OUTPUTS / "stage23c3_norisk_suppression_audit.csv"
STAGE23C3_REPORT = OUTPUTS / "stage23c3_split_stability_report.json"

CANDIDATE_ALIGNMENT_AUDIT = OUTPUTS / "stage23qa_candidate_alignment_audit.csv"
ARBITRATION_RECONSTRUCTION_AUDIT = OUTPUTS / "stage23qa_arbitration_reconstruction_audit.csv"
LABEL_CONSISTENCY_AUDIT = OUTPUTS / "stage23qa_label_consistency_audit.csv"
SPLIT_PROTOCOL_AUDIT = OUTPUTS / "stage23qa_split_protocol_audit.csv"
FEATURE_LEAKAGE_AUDIT = OUTPUTS / "stage23qa_feature_leakage_audit.csv"
DTYPE_BOOL_NUMERIC_AUDIT = OUTPUTS / "stage23qa_dtype_bool_numeric_audit.csv"
TOPK_REPRODUCTION_AUDIT = OUTPUTS / "stage23qa_topk_reproduction_audit.csv"
COUNTERPART_RELATION_AUDIT = OUTPUTS / "stage23qa_counterpart_relation_audit.csv"
POLICY_EVIDENCE_MERGE_AUDIT = OUTPUTS / "stage23qa_policy_evidence_merge_audit.csv"
REPORT = OUTPUTS / "stage23qa_substrate_integrity_report.json"
AUDIT_MD = OUTPUTS / "stage23qa_substrate_integrity_audit.md"

STAGE = "stage23qa_substrate_integrity_audit"
SCHEMA_VERSION = "calibguard.stage23qa_substrate_integrity_audit.v1"
RANK0_SOURCES = ("BEVCalib-natural", "I2PNet-natural")
LABELS = ("beneficial", "harmful", "no_risk_change")
PRIMARY_C3_VARIANT = "c3_split_stable_no_gain_conservative"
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
)
FORBIDDEN_MODEL_FEATURES = {
    "audit_label_for_training_only",
    "DeltaH_for_audit_only",
    "policy_action_for_audit_only",
    "policy_bucket_for_audit_only",
    "labels_used_for_policy_execution",
    "policy_action",
    "candidate_id",
    "sample_token",
    "scene_name",
    "scene_split",
    "source_relation_category_for_audit_only",
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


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
    except TypeError:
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


def bool_text(value: Any) -> str:
    return "true" if to_bool(value) else "false"


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def close_float(left: Any, right: Any, tol: float = 1e-6) -> bool:
    a = as_float(left)
    b = as_float(right)
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def metric(labels: list[str]) -> dict[str, int | float]:
    counts = Counter(normalize_label(label) for label in labels)
    accepted = len(labels)
    harmful = int(counts.get("harmful", 0))
    no_risk = int(counts.get("no_risk_change", 0))
    contamination = harmful + no_risk
    return {
        "accepted": accepted,
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": harmful,
        "no_risk_change": no_risk,
        "contamination": contamination,
        "contamination_rate": round(contamination / accepted, 10) if accepted else 0.0,
    }


def table_first_map(df: pd.DataFrame, fields: list[str], label_column: str | None = None) -> dict[str, dict[str, str]]:
    if df.empty or "candidate_id" not in df.columns:
        return {}
    available = ["candidate_id", *[field for field in fields if field in df.columns]]
    first = df[available].drop_duplicates("candidate_id", keep="first")
    out = first.set_index("candidate_id").to_dict(orient="index")
    if label_column and label_column in df.columns:
        label_map = df[["candidate_id", label_column]].drop_duplicates("candidate_id", keep="first").set_index(
            "candidate_id"
        )[label_column]
        for candidate_id, label in label_map.items():
            out.setdefault(candidate_id, {})["label"] = normalize_label(label)
    return {str(key): {str(k): str(v) for k, v in value.items()} for key, value in out.items()}


def multi_value_issue_count(df: pd.DataFrame, fields: list[str]) -> int:
    if df.empty or "candidate_id" not in df.columns:
        return 0
    issues = 0
    for field in fields:
        if field in df.columns:
            nunique = df.groupby("candidate_id")[field].nunique(dropna=False)
            issues += int((nunique > 1).sum())
    return issues


def load_stage10_19_labels() -> dict[str, str]:
    labels: dict[str, str] = {}
    if not STAGE10_19_LOCKED_AUDIT.exists():
        return labels
    with STAGE10_19_LOCKED_AUDIT.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                labels[candidate_id] = normalize_label(row.get("offline_label"))
    return labels


def summarize_audit_rows(rows: list[dict[str, Any]], severity_field: str = "severity") -> dict[str, Any]:
    counter = Counter(str(row.get(severity_field) or "ok") for row in rows)
    return {
        "rows": len(rows),
        "ok": int(counter.get("ok", 0)),
        "warning": int(counter.get("warning", 0)),
        "blocking": int(counter.get("blocking", 0)),
    }


def audit_candidate_alignment(
    stage22a: pd.DataFrame,
    stage23b: pd.DataFrame,
    stage23c: pd.DataFrame,
    stage23c2: pd.DataFrame,
    stage23c3: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    fields = ["sample_token", "source", "rank", "scene_split"]
    maps = {
        "stage22a": table_first_map(stage22a, ["sample_token", "source", "rank"], "audit_label"),
        "stage23b": table_first_map(stage23b, fields, "audit_label_for_training_only"),
        "stage23c_scores": table_first_map(stage23c, fields, "audit_label_for_training_only"),
        "stage23c3_scores": table_first_map(stage23c3, fields, "audit_label_for_training_only"),
    }
    if not stage23c2.empty:
        c2 = pd.DataFrame(
            {
                "candidate_id": stage23c2.get("candidate_id", stage23c2.get("chosen_candidate_id", pd.Series(dtype=str))),
                "sample_token": stage23c2.get("sample_token", pd.Series(dtype=str)),
                "source": stage23c2.get("chosen_source", pd.Series(dtype=str)),
                "audit_label_for_training_only": stage23c2.get(
                    "chosen_label_for_audit_only", pd.Series(dtype=str)
                ),
            }
        )
        c2["rank"] = "0"
        c2["scene_split"] = "heldout"
        maps["stage23c2_autopsy"] = table_first_map(c2, fields, "audit_label_for_training_only")
    else:
        maps["stage23c2_autopsy"] = {}

    union_ids: set[str] = set()
    for name in ("stage23b", "stage23c_scores", "stage23c3_scores", "stage23c2_autopsy"):
        union_ids.update(maps[name])

    rows: list[dict[str, Any]] = []
    for candidate_id in sorted(union_ids):
        records = {name: mapping.get(candidate_id, {}) for name, mapping in maps.items()}
        mismatch_fields: list[str] = []
        for field in ("sample_token", "source", "rank", "scene_split", "label"):
            values = {
                str(record.get(field) or "")
                for record in records.values()
                if str(record.get(field) or "") and not (field == "scene_split" and record is records["stage22a"])
            }
            if len(values) > 1:
                mismatch_fields.append(field)
        for required in ("stage22a", "stage23b"):
            if candidate_id not in maps[required]:
                mismatch_fields.append(f"missing_{required}")
        if candidate_id in maps["stage23c_scores"] and candidate_id not in maps["stage23b"]:
            mismatch_fields.append("stage23c_score_without_stage23b")
        if candidate_id in maps["stage23c3_scores"] and candidate_id not in maps["stage23b"]:
            mismatch_fields.append("stage23c3_score_without_stage23b")
        if candidate_id in maps["stage23c2_autopsy"] and candidate_id not in maps["stage23c_scores"]:
            mismatch_fields.append("stage23c2_without_stage23c_score")
        rows.append(
            {
                "candidate_id": candidate_id,
                "present_in_stage22a": candidate_id in maps["stage22a"],
                "present_in_stage23b": candidate_id in maps["stage23b"],
                "present_in_stage23c_scores": candidate_id in maps["stage23c_scores"],
                "present_in_stage23c2_autopsy": candidate_id in maps["stage23c2_autopsy"],
                "present_in_stage23c3_scores": candidate_id in maps["stage23c3_scores"],
                "sample_token_consistent": "sample_token" not in mismatch_fields,
                "source_consistent": "source" not in mismatch_fields,
                "rank_consistent": "rank" not in mismatch_fields,
                "label_consistent": "label" not in mismatch_fields,
                "scene_split_consistent": "scene_split" not in mismatch_fields,
                "mismatch_fields": ";".join(sorted(set(mismatch_fields))),
                "severity": "blocking" if mismatch_fields else "ok",
            }
        )

    rank0 = stage23b[(stage23b.get("rank", "") == "0") & stage23b.get("source", pd.Series(dtype=str)).isin(RANK0_SOURCES)]
    sample_groups = rank0.groupby("sample_token")["source"].agg(list) if not rank0.empty else pd.Series(dtype=object)
    exact_two_source_samples = int(
        sum(len(values) == 2 and set(values) == set(RANK0_SOURCES) for values in sample_groups.tolist())
    )
    duplicate_candidate_count = int(stage23b["candidate_id"].duplicated().sum()) if "candidate_id" in stage23b else 0
    within_table_issue_count = (
        multi_value_issue_count(stage22a, ["sample_token", "source", "rank", "audit_label"])
        + multi_value_issue_count(stage23b, ["sample_token", "source", "rank", "scene_split", "audit_label_for_training_only"])
        + multi_value_issue_count(stage23c, ["sample_token", "source", "rank", "scene_split", "audit_label_for_training_only"])
        + multi_value_issue_count(stage23c3, ["sample_token", "source", "rank", "scene_split", "audit_label_for_training_only"])
    )
    blocking = (
        int(sum(row["severity"] == "blocking" for row in rows))
        + duplicate_candidate_count
        + within_table_issue_count
        + (0 if len(rank0) == 68298 else 1)
        + (0 if rank0["sample_token"].nunique() == 34149 else 1)
        + (0 if exact_two_source_samples == 34149 else 1)
    )
    summary = {
        **summarize_audit_rows(rows),
        "stage23b_rows": int(len(stage23b)),
        "stage23b_unique_candidate_ids": int(stage23b["candidate_id"].nunique()) if "candidate_id" in stage23b else 0,
        "duplicate_candidate_ids_in_stage23b": duplicate_candidate_count,
        "within_table_multi_value_issue_count": within_table_issue_count,
        "rank0_rows": int(len(rank0)),
        "rank0_samples": int(rank0["sample_token"].nunique()) if "sample_token" in rank0 else 0,
        "rank0_samples_with_exact_bevcalib_i2pnet_pair": exact_two_source_samples,
    }
    return rows, summary, blocking


def build_stage23c_arbitration(scores: pd.DataFrame) -> pd.DataFrame:
    work = scores.copy()
    work["_moat_score_num"] = num(work["moat_score"])
    work["_gain_score_num"] = num(work["gain_score"])
    work = work.sort_values(["sample_token", "_moat_score_num", "_gain_score_num"], ascending=[True, False, False])
    work["_sample_rank"] = work.groupby("sample_token", sort=False).cumcount()
    chosen = work[work["_sample_rank"] == 0].copy()
    other = work[work["_sample_rank"] == 1].copy()
    out = chosen[
        [
            "sample_token",
            "candidate_id",
            "source",
            "audit_label_for_training_only",
            "moat_score",
            "gain_score",
            "hazard_score",
            "uncertainty_score",
            "scene_split",
        ]
    ].rename(
        columns={
            "candidate_id": "chosen_candidate_id",
            "source": "chosen_source",
            "audit_label_for_training_only": "chosen_label_for_audit_only",
            "moat_score": "chosen_moat_score",
            "gain_score": "chosen_gain_score",
            "hazard_score": "chosen_hazard_score",
            "uncertainty_score": "chosen_uncertainty_score",
        }
    )
    other_cols = other[["sample_token", "candidate_id", "source", "audit_label_for_training_only", "moat_score"]].rename(
        columns={
            "candidate_id": "other_candidate_id",
            "source": "other_source",
            "audit_label_for_training_only": "other_label_for_audit_only",
            "moat_score": "other_moat_score",
        }
    )
    out = out.merge(other_cols, on="sample_token", how="inner")
    oracle = scores.groupby("sample_token")["audit_label_for_training_only"].apply(
        lambda labels: any(normalize_label(label) == "beneficial" for label in labels)
    )
    out["oracle_beneficial_available_for_audit_only"] = out["sample_token"].map(oracle).map(bool_text)
    out["source_switch_success_for_audit_only"] = (
        out["oracle_beneficial_available_for_audit_only"].map(to_bool)
        & out["chosen_label_for_audit_only"].map(normalize_label).eq("beneficial")
    ).map(bool_text)
    return out


def build_stage23c3_arbitration(scores: pd.DataFrame) -> pd.DataFrame:
    work = scores.copy()
    work["_score"] = num(work[PRIMARY_C3_VARIANT])
    work["_benefit_score_num"] = num(work["benefit_score"])
    work = work.sort_values(["sample_token", "_score", "_benefit_score_num"], ascending=[True, False, False])
    work["_sample_rank"] = work.groupby("sample_token", sort=False).cumcount()
    chosen = work[work["_sample_rank"] == 0].copy()
    other = work[work["_sample_rank"] == 1].copy()
    out = chosen[
        [
            "sample_token",
            "candidate_id",
            "source",
            "audit_label_for_training_only",
            PRIMARY_C3_VARIANT,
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
            PRIMARY_C3_VARIANT: "chosen_score",
            "stage23c_moat_score": "chosen_stage23c_moat_score",
            "benefit_score": "chosen_benefit_score",
            "harmful_risk_score": "chosen_harmful_risk_score",
            "no_gain_score": "chosen_no_gain_score",
            "evidence_informativeness_score": "chosen_evidence_informativeness_score",
            "split_instability_penalty": "chosen_split_instability_penalty",
        }
    )
    other_cols = other[["sample_token", "candidate_id", "source", "audit_label_for_training_only", PRIMARY_C3_VARIANT]].rename(
        columns={
            "candidate_id": "other_candidate_id",
            "source": "other_source",
            "audit_label_for_training_only": "other_label_for_audit_only",
            PRIMARY_C3_VARIANT: "other_score",
        }
    )
    out = out.merge(other_cols, on="sample_token", how="inner")
    out.insert(0, "score_variant", PRIMARY_C3_VARIANT)
    return out


def audit_arbitration_reconstruction(
    stage23c_scores: pd.DataFrame,
    stage23c_arbitration: pd.DataFrame,
    stage23c3_scores: pd.DataFrame,
    stage23c3_arbitration: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    rows: list[dict[str, Any]] = []

    c_rebuilt = build_stage23c_arbitration(stage23c_scores)
    c_stored = stage23c_arbitration.set_index("sample_token", drop=False)
    for record in c_rebuilt.to_dict(orient="records"):
        stored = c_stored.loc[record["sample_token"]].to_dict() if record["sample_token"] in c_stored.index else {}
        checks = {
            "chosen_id_match": record.get("chosen_candidate_id") == stored.get("chosen_candidate_id"),
            "chosen_source_match": record.get("chosen_source") == stored.get("chosen_source"),
            "chosen_label_match": normalize_label(record.get("chosen_label_for_audit_only"))
            == normalize_label(stored.get("chosen_label_for_audit_only")),
            "other_candidate_match": record.get("other_candidate_id") == stored.get("other_candidate_id"),
            "other_label_match": normalize_label(record.get("other_label_for_audit_only"))
            == normalize_label(stored.get("other_label_for_audit_only")),
            "source_switch_success_match": to_bool(record.get("source_switch_success_for_audit_only"))
            == to_bool(stored.get("source_switch_success_for_audit_only")),
        }
        rows.append(
            {
                "audit_table": "stage23c_source_arbitration",
                "sample_token": record.get("sample_token"),
                "recomputed_chosen_candidate_id": record.get("chosen_candidate_id"),
                "stored_chosen_candidate_id": stored.get("chosen_candidate_id", ""),
                "recomputed_other_candidate_id": record.get("other_candidate_id"),
                "stored_other_candidate_id": stored.get("other_candidate_id", ""),
                **checks,
                "severity": "ok" if all(checks.values()) else "blocking",
            }
        )

    primary = stage23c3_arbitration[stage23c3_arbitration["score_variant"] == PRIMARY_C3_VARIANT].copy()
    c3_rebuilt = build_stage23c3_arbitration(stage23c3_scores)
    c3_stored = primary.set_index("sample_token", drop=False)
    for record in c3_rebuilt.to_dict(orient="records"):
        stored = c3_stored.loc[record["sample_token"]].to_dict() if record["sample_token"] in c3_stored.index else {}
        checks = {
            "chosen_id_match": record.get("chosen_candidate_id") == stored.get("chosen_candidate_id"),
            "chosen_source_match": record.get("chosen_source") == stored.get("chosen_source"),
            "chosen_label_match": normalize_label(record.get("chosen_label_for_audit_only"))
            == normalize_label(stored.get("chosen_label_for_audit_only")),
            "other_candidate_match": record.get("other_candidate_id") == stored.get("other_candidate_id"),
            "other_label_match": normalize_label(record.get("other_label_for_audit_only"))
            == normalize_label(stored.get("other_label_for_audit_only")),
            "source_switch_success_match": True,
        }
        rows.append(
            {
                "audit_table": "stage23c3_primary_arbitration",
                "sample_token": record.get("sample_token"),
                "recomputed_chosen_candidate_id": record.get("chosen_candidate_id"),
                "stored_chosen_candidate_id": stored.get("chosen_candidate_id", ""),
                "recomputed_other_candidate_id": record.get("other_candidate_id"),
                "stored_other_candidate_id": stored.get("other_candidate_id", ""),
                **checks,
                "severity": "ok" if all(checks.values()) else "blocking",
            }
        )

    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    summary = {
        **summarize_audit_rows(rows),
        "stage23c_recomputed_rows": int(len(c_rebuilt)),
        "stage23c3_recomputed_rows": int(len(c3_rebuilt)),
        "stage23c_stored_rows": int(len(stage23c_arbitration)),
        "stage23c3_primary_stored_rows": int(len(primary)),
    }
    if len(c_rebuilt) != 34149:
        blocking += 1
    if len(c3_rebuilt) != 34149:
        blocking += 1
    return rows, summary, blocking


def add_check_row(rows: list[dict[str, Any]], check: str, observed: Any, expected: Any, passed: bool, severity: str) -> None:
    rows.append(
        {
            "check": check,
            "observed": observed,
            "expected": expected,
            "passed": passed,
            "severity": "ok" if passed else severity,
        }
    )


def audit_label_consistency(
    stage22a: pd.DataFrame,
    stage23b: pd.DataFrame,
    stage23c_topk: pd.DataFrame,
    stage23c3_clean: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    rows: list[dict[str, Any]] = []
    b_labels = stage23b[["candidate_id", "source", "rank", "audit_label_for_training_only"]].copy()
    b_labels["norm_label"] = b_labels["audit_label_for_training_only"].map(normalize_label)
    a_labels = stage22a[["candidate_id", "audit_label"]].copy()
    a_labels["stage22_label"] = a_labels["audit_label"].map(normalize_label)
    merged = b_labels.merge(a_labels[["candidate_id", "stage22_label"]], on="candidate_id", how="left")
    stage22_mismatch = int((merged["norm_label"] != merged["stage22_label"]).sum())
    add_check_row(rows, "stage22a_label_matches_stage23b", stage22_mismatch, 0, stage22_mismatch == 0, "blocking")

    stage10_labels = load_stage10_19_labels()
    bev = b_labels[b_labels["source"] == "BEVCalib-natural"].copy()
    bev["stage10_19_label"] = bev["candidate_id"].map(stage10_labels).fillna("label_missing")
    bev_mismatch = int((bev["norm_label"] != bev["stage10_19_label"]).sum())
    add_check_row(rows, "stage10_19_bevcalib_labels_match_stage23b", bev_mismatch, 0, bev_mismatch == 0, "blocking")

    stage18h = read_csv_str(STAGE18H_LABELS)
    if not stage18h.empty:
        h = stage18h[["candidate_id", "stage18h_primary_effect_label"]].copy()
        h["stage18h_label"] = h["stage18h_primary_effect_label"].map(normalize_label)
        i2p_rank0 = b_labels[(b_labels["source"] == "I2PNet-natural") & (b_labels["rank"] == "0")].copy()
        i2p_rank0 = i2p_rank0.merge(h[["candidate_id", "stage18h_label"]], on="candidate_id", how="left")
        i2p_rank0_mismatch = int((i2p_rank0["norm_label"] != i2p_rank0["stage18h_label"]).sum())
    else:
        i2p_rank0_mismatch = len(b_labels[(b_labels["source"] == "I2PNet-natural") & (b_labels["rank"] == "0")])
    add_check_row(
        rows,
        "stage18h_i2pnet_rank0_labels_match_stage23b",
        i2p_rank0_mismatch,
        0,
        i2p_rank0_mismatch == 0,
        "blocking",
    )

    i2p_nonrank0 = b_labels[(b_labels["source"] == "I2PNet-natural") & (b_labels["rank"] != "0")]
    nonrank0_bad = int((i2p_nonrank0["norm_label"] != "label_missing").sum())
    add_check_row(rows, "i2pnet_nonrank0_labels_remain_missing", nonrank0_bad, 0, nonrank0_bad == 0, "blocking")

    rank0 = b_labels[b_labels["rank"] == "0"]
    rank0_missing = int((rank0["norm_label"] == "label_missing").sum())
    add_check_row(rows, "rank0_contains_no_label_missing", rank0_missing, 0, rank0_missing == 0, "blocking")

    contamination_bad = 0
    for table_name, table in (("stage23c_topk", stage23c_topk), ("stage23c3_clean_prefix", stage23c3_clean)):
        for row in table.to_dict(orient="records"):
            try:
                expected = int(row.get("harmful", 0) or 0) + int(row.get("no_risk_change", 0) or 0)
                observed = int(row.get("contamination", 0) or 0)
            except ValueError:
                contamination_bad += 1
                continue
            if observed != expected:
                contamination_bad += 1
    add_check_row(
        rows,
        "harmful_and_no_risk_both_count_as_contamination",
        contamination_bad,
        0,
        contamination_bad == 0,
        "blocking",
    )

    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking


def audit_split_protocol(
    stage23b: pd.DataFrame,
    stage23c_report: dict[str, Any],
    stage23c3_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], int, int]:
    rows: list[dict[str, Any]] = []
    warnings = 0
    blocking = 0
    split_assigned = stage23b[stage23b["scene_split"].astype(str).str.len().gt(0)].copy()
    sample_split_counts = split_assigned.groupby("sample_token")["scene_split"].nunique(dropna=False)
    candidate_split_counts = split_assigned.groupby("candidate_id")["scene_split"].nunique(dropna=False)
    sample_overlap = int((sample_split_counts > 1).sum())
    candidate_overlap = int((candidate_split_counts > 1).sum())
    add_check_row(rows, "sample_token_not_reused_across_splits", sample_overlap, 0, sample_overlap == 0, "blocking")
    add_check_row(rows, "candidate_id_not_reused_across_splits", candidate_overlap, 0, candidate_overlap == 0, "blocking")

    rank0 = stage23b[stage23b["rank"] == "0"].copy()
    per_sample_scene = rank0.groupby("sample_token")["scene_split"].nunique(dropna=False)
    scene_inconsistent = int((per_sample_scene > 1).sum())
    add_check_row(rows, "rank0_same_sample_scene_split_consistent", scene_inconsistent, 0, scene_inconsistent == 0, "blocking")

    split_counts = rank0.groupby("scene_split").agg(candidate_rows=("candidate_id", "count"), samples=("sample_token", "nunique"))
    for split_name, record in split_counts.to_dict(orient="index").items():
        rows.append(
            {
                "check": f"rank0_split_count_{split_name}",
                "observed": f"{record['samples']} samples / {record['candidate_rows']} candidates",
                "expected": "reported for protocol accounting",
                "passed": True,
                "severity": "ok",
            }
        )

    c_dataset = stage23c_report.get("dataset") or {}
    add_check_row(
        rows,
        "stage23c_training_split",
        c_dataset.get("train_split"),
        "calibration",
        c_dataset.get("train_split") == "calibration",
        "blocking",
    )

    c3_model = stage23c3_report.get("model") or {}
    head_summary = c3_model.get("head_summary") or {}
    training_boundary = head_summary.get("training_boundary") or {}
    development_splits = training_boundary.get("development_splits") or []
    validation_used = "validation" in development_splits
    rows.append(
        {
            "check": "stage23c3_validation_used_for_training",
            "observed": validation_used,
            "expected": "true means validation metrics must be development diagnostic",
            "passed": True,
            "severity": "warning" if validation_used else "ok",
        }
    )
    if validation_used:
        warnings += 1
    for check_name in ("heldout_used_for_training", "heldout_used_for_threshold_selection"):
        observed = bool(training_boundary.get(check_name, stage23c3_report.get("checks", {}).get(check_name, False)))
        add_check_row(rows, f"stage23c3_{check_name}", observed, False, observed is False, "blocking")

    blocking += int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking, warnings


def audit_feature_leakage(
    stage23b_report: dict[str, Any],
    stage23c_report: dict[str, Any],
    stage23c3_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], int, int]:
    rows: list[dict[str, Any]] = []
    warnings = 0
    blocking = 0
    b_execution = list((stage23b_report.get("checks") or {}).get("execution_feature_columns") or [])
    c_features = list((stage23c_report.get("model") or {}).get("feature_columns") or [])
    c3_features = list((stage23c3_report.get("model") or {}).get("feature_columns") or [])
    for name, features in (("stage23c_model_features", c_features), ("stage23c3_model_features", c3_features)):
        forbidden = sorted(set(features) & FORBIDDEN_MODEL_FEATURES)
        add_check_row(rows, f"{name}_forbidden_keys", ";".join(forbidden), "", not forbidden, "blocking")
    c3_score_features = sorted(set(c3_features) & set(STAGE23C_SCORE_COLUMNS))
    rows.append(
        {
            "check": "stage23c3_uses_stage23c_score_columns",
            "observed": ";".join(c3_score_features),
            "expected": "stacked diagnostic only, not raw execution feature model",
            "passed": True,
            "severity": "warning" if c3_score_features else "ok",
        }
    )
    if c3_score_features:
        warnings += 1
    leakage_sensitive_in_b = sorted(set(b_execution) & {"scene_split"})
    rows.append(
        {
            "check": "stage23b_execution_column_list_contains_split_metadata",
            "observed": ";".join(leakage_sensitive_in_b),
            "expected": "allowed only as metadata, excluded from Stage23-C/C3 model features",
            "passed": "scene_split" not in c_features and "scene_split" not in c3_features,
            "severity": "warning" if leakage_sensitive_in_b else "ok",
        }
    )
    if leakage_sensitive_in_b:
        warnings += 1
    for check, value in (
        ("stage23c_labels_used_for_policy_execution", (stage23c_report.get("checks") or {}).get("labels_used_for_policy_execution")),
        ("stage23c3_labels_used_for_policy_execution", (stage23c3_report.get("checks") or {}).get("labels_used_for_policy_execution")),
    ):
        add_check_row(rows, check, value, False, value is False, "blocking")
    blocking += int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking, warnings


def dtype_rows_for_table(table_name: str, table: pd.DataFrame, numeric_cols: list[str], bool_cols: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        if col not in table.columns:
            continue
        raw = table[col].astype(str)
        non_empty = raw.str.len().gt(0)
        parsed = pd.to_numeric(raw, errors="coerce")
        non_empty_count = int(non_empty.sum())
        parsed_count = int(parsed[non_empty].notna().sum())
        success = parsed_count == non_empty_count
        rows.append(
            {
                "table": table_name,
                "column": col,
                "column_type": "numeric",
                "rows": int(len(table)),
                "non_empty": non_empty_count,
                "parse_success": parsed_count,
                "parse_success_rate": round(parsed_count / non_empty_count, 10) if non_empty_count else 1.0,
                "empty_rate": round(1 - non_empty_count / len(table), 10) if len(table) else 0.0,
                "observed_values": "",
                "severity": "ok" if success else "blocking",
            }
        )
    allowed_bool_values = {"", "true", "false", "1", "0", "yes", "no", "y", "n"}
    for col in bool_cols:
        if col not in table.columns:
            continue
        values = sorted(set(table[col].astype(str).str.strip().str.lower()))
        bad = sorted(set(values) - allowed_bool_values)
        rows.append(
            {
                "table": table_name,
                "column": col,
                "column_type": "bool",
                "rows": int(len(table)),
                "non_empty": int(table[col].astype(str).str.len().gt(0).sum()),
                "parse_success": int(len(table) - table[col].astype(str).str.strip().str.lower().isin(bad).sum()),
                "parse_success_rate": 1.0 if not bad else 0.0,
                "empty_rate": round((table[col].astype(str).str.len().eq(0).sum()) / len(table), 10) if len(table) else 0.0,
                "observed_values": ";".join(values[:20]),
                "severity": "ok" if not bad else "blocking",
            }
        )
    return rows


def audit_dtype_bool_numeric(
    stage23b: pd.DataFrame,
    stage23c_scores: pd.DataFrame,
    stage23c_arbitration: pd.DataFrame,
    stage23c3_scores: pd.DataFrame,
    stage23c3_arbitration: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    rows: list[dict[str, Any]] = []
    bool_cols = [
        "dense_token_available",
        "semantic_cache_available",
        "token_available",
        "policy_table_available",
        "counterpart_source_available",
        "rank0_both_dense_token_available",
        "rank0_both_semantic_cache_available",
        "labels_used_for_policy_execution",
    ]
    rows.extend(
        dtype_rows_for_table(
            "stage23b_prewriteback_evidence_table",
            stage23b,
            [
                "rank",
                "pose_delta_rot_deg",
                "pose_delta_trans_m",
                "rank0_pose_delta_rot_absdiff",
                "rank0_pose_delta_trans_absdiff",
                "front_top1_risk",
                "max_support_gain",
            ],
            bool_cols,
        )
    )
    rows.extend(dtype_rows_for_table("stage23c_rank0_moat_scores", stage23c_scores, ["rank", *STAGE23C_SCORE_COLUMNS], bool_cols))
    rows.extend(
        dtype_rows_for_table(
            "stage23c_rank0_source_arbitration",
            stage23c_arbitration,
            ["chosen_moat_score", "chosen_gain_score", "chosen_hazard_score", "chosen_uncertainty_score", "other_moat_score"],
            ["labels_used_for_policy_execution", "oracle_beneficial_available_for_audit_only", "source_switch_success_for_audit_only"],
        )
    )
    rows.extend(dtype_rows_for_table("stage23c3_no_gain_head_scores", stage23c3_scores, ["rank", *STAGE23C3_SCORE_COLUMNS], bool_cols))
    rows.extend(
        dtype_rows_for_table(
            "stage23c3_split_stable_arbitration",
            stage23c3_arbitration,
            [
                "chosen_score",
                "chosen_stage23c_moat_score",
                "chosen_benefit_score",
                "chosen_harmful_risk_score",
                "chosen_no_gain_score",
                "chosen_evidence_informativeness_score",
                "chosen_split_instability_penalty",
                "other_score",
            ],
            ["labels_used_for_policy_execution"],
        )
    )
    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking


def topk_metric_from_arbitration(table: pd.DataFrame, score_col: str, label_col: str, split: str, top_k: int) -> dict[str, Any]:
    subset = table if split == "full" else table[table["scene_split"] == split]
    work = subset.copy()
    work["_score"] = num(work[score_col])
    ordered = work.sort_values("_score", ascending=False)
    selected = ordered.head(min(top_k, len(ordered)))
    return metric(selected[label_col].astype(str).tolist())


def find_topk_row(table: pd.DataFrame, table_name: str | None, split: str, top_k: int) -> dict[str, Any]:
    work = table.copy()
    mask = (work["split"] == split) & (work["top_k"].astype(str) == str(top_k))
    if table_name is not None and "table" in work.columns:
        mask &= work["table"] == table_name
    if "score_variant" in work.columns and table_name is not None:
        mask &= work["score_variant"] == table_name
    if not mask.any():
        return {}
    return work[mask].iloc[0].to_dict()


def clean_prefix_len(table: pd.DataFrame, score_col: str, label_col: str, split: str) -> int:
    subset = table if split == "full" else table[table["scene_split"] == split]
    work = subset.copy()
    work["_score"] = num(work[score_col])
    labels = work.sort_values("_score", ascending=False)[label_col].astype(str).tolist()
    prefix = 0
    for label in labels:
        if normalize_label(label) == "beneficial":
            prefix += 1
        else:
            break
    return prefix


def int_field(row: dict[str, Any], key: str, default: int) -> int:
    value = row.get(key, "")
    if value == "" or value is None:
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def topk_row_match(row: dict[str, Any], expected: dict[str, Any]) -> bool:
    return all(
        int_field(row, key, -1) == int_field(expected, key, -2)
        for key in ("beneficial", "harmful", "no_risk_change")
    )


def audit_topk_reproduction(
    stage23c_arbitration: pd.DataFrame,
    stage23c_topk: pd.DataFrame,
    stage23c2_autopsy: pd.DataFrame,
    stage23c3_arbitration: pd.DataFrame,
    stage23c3_clean: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    rows: list[dict[str, Any]] = []
    expected_c = {
        ("full", 500): {"beneficial": 500, "harmful": 0, "no_risk_change": 0},
        ("heldout", 500): {"beneficial": 77, "harmful": 0, "no_risk_change": 423},
        ("validation", 500): {"beneficial": 92, "harmful": 2, "no_risk_change": 406},
    }
    for (split, top_k), expected in expected_c.items():
        recomputed = topk_metric_from_arbitration(
            stage23c_arbitration, "chosen_moat_score", "chosen_label_for_audit_only", split, top_k
        )
        stored = find_topk_row(stage23c_topk, "source_arbitration", split, top_k)
        passed = topk_row_match(recomputed, expected) and topk_row_match(stored, expected)
        rows.append(
            {
                "check": f"stage23c_source_arbitration_{split}_top{top_k}",
                "observed": f"{recomputed['beneficial']}/{recomputed['harmful']}/{recomputed['no_risk_change']}",
                "expected": f"{expected['beneficial']}/{expected['harmful']}/{expected['no_risk_change']}",
                "stored": f"{stored.get('beneficial', '')}/{stored.get('harmful', '')}/{stored.get('no_risk_change', '')}",
                "passed": passed,
                "severity": "ok" if passed else "blocking",
            }
        )

    heldout_work = stage23c_arbitration[stage23c_arbitration["scene_split"] == "heldout"].copy()
    heldout_work["_score"] = num(heldout_work["chosen_moat_score"])
    heldout_top500 = heldout_work.sort_values("_score", ascending=False).head(500)
    heldout_no_risk_ids = set(
        heldout_top500[heldout_top500["chosen_label_for_audit_only"].map(normalize_label) == "no_risk_change"][
            "chosen_candidate_id"
        ]
    )
    autopsy_ids = set(stage23c2_autopsy.get("candidate_id", pd.Series(dtype=str)).astype(str))
    c2_passed = len(stage23c2_autopsy) == 423 and autopsy_ids == heldout_no_risk_ids
    rows.append(
        {
            "check": "stage23c2_heldout_no_risk_autopsy_reconstructs_stage23c_top500",
            "observed": f"{len(stage23c2_autopsy)} rows / {len(autopsy_ids & heldout_no_risk_ids)} matching ids",
            "expected": "423 rows / 423 matching ids",
            "stored": "",
            "passed": c2_passed,
            "severity": "ok" if c2_passed else "blocking",
        }
    )

    primary = stage23c3_arbitration[stage23c3_arbitration["score_variant"] == PRIMARY_C3_VARIANT].copy()
    expected_c3 = {"beneficial": 80, "harmful": 1, "no_risk_change": 419}
    recomputed_c3 = topk_metric_from_arbitration(primary, "chosen_score", "chosen_label_for_audit_only", "heldout", 500)
    stored_c3 = find_topk_row(stage23c3_clean, PRIMARY_C3_VARIANT, "heldout", 500)
    c3_passed = topk_row_match(recomputed_c3, expected_c3) and topk_row_match(stored_c3, expected_c3)
    rows.append(
        {
            "check": "stage23c3_primary_heldout_top500",
            "observed": f"{recomputed_c3['beneficial']}/{recomputed_c3['harmful']}/{recomputed_c3['no_risk_change']}",
            "expected": "80/1/419",
            "stored": f"{stored_c3.get('beneficial', '')}/{stored_c3.get('harmful', '')}/{stored_c3.get('no_risk_change', '')}",
            "passed": c3_passed,
            "severity": "ok" if c3_passed else "blocking",
        }
    )

    baseline_metric = topk_metric_from_arbitration(primary, "chosen_stage23c_moat_score", "chosen_label_for_audit_only", "heldout", 500)
    c3_delta = {
        "beneficial_delta": recomputed_c3["beneficial"] - baseline_metric["beneficial"],
        "harmful_delta": recomputed_c3["harmful"] - baseline_metric["harmful"],
        "no_risk_delta": recomputed_c3["no_risk_change"] - baseline_metric["no_risk_change"],
    }
    delta_passed = c3_delta == {"beneficial_delta": 3, "harmful_delta": 1, "no_risk_delta": -4}
    rows.append(
        {
            "check": "stage23c3_primary_delta_vs_stage23c_baseline",
            "observed": c3_delta,
            "expected": {"beneficial_delta": 3, "harmful_delta": 1, "no_risk_delta": -4},
            "stored": "",
            "passed": delta_passed,
            "severity": "ok" if delta_passed else "blocking",
        }
    )
    baseline_prefix = clean_prefix_len(primary, "chosen_stage23c_moat_score", "chosen_label_for_audit_only", "heldout")
    primary_prefix = clean_prefix_len(primary, "chosen_score", "chosen_label_for_audit_only", "heldout")
    prefix_passed = primary_prefix - baseline_prefix == 0
    rows.append(
        {
            "check": "stage23c3_heldout_clean_prefix_delta",
            "observed": primary_prefix - baseline_prefix,
            "expected": 0,
            "stored": f"baseline_prefix={baseline_prefix};primary_prefix={primary_prefix}",
            "passed": prefix_passed,
            "severity": "ok" if prefix_passed else "blocking",
        }
    )
    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking


def audit_counterpart_relation(stage23b: pd.DataFrame, relation: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    rows: list[dict[str, Any]] = []
    rank0 = stage23b[(stage23b["rank"] == "0") & stage23b["source"].isin(RANK0_SOURCES)].copy()
    by_sample_source: dict[tuple[str, str], dict[str, Any]] = {}
    for record in rank0.to_dict(orient="records"):
        by_sample_source[(record["sample_token"], record["source"])] = record
    relation_by_sample = relation.set_index("sample_token", drop=False).to_dict(orient="index") if not relation.empty else {}
    for record in rank0.to_dict(orient="records"):
        other_source = "I2PNet-natural" if record["source"] == "BEVCalib-natural" else "BEVCalib-natural"
        other = by_sample_source.get((record["sample_token"], other_source), {})
        rel_row = relation_by_sample.get(record["sample_token"], {})
        rot_diff = ""
        trans_diff = ""
        if other:
            rot_a = as_float(record.get("pose_delta_rot_deg"))
            rot_b = as_float(other.get("pose_delta_rot_deg"))
            trans_a = as_float(record.get("pose_delta_trans_m"))
            trans_b = as_float(other.get("pose_delta_trans_m"))
            rot_diff = abs(rot_a - rot_b) if rot_a is not None and rot_b is not None else ""
            trans_diff = abs(trans_a - trans_b) if trans_a is not None and trans_b is not None else ""
        checks = {
            "counterpart_candidate_id_exists": bool(other),
            "counterpart_candidate_id_match": record.get("counterpart_rank0_candidate_id") == other.get("candidate_id", ""),
            "counterpart_source_is_opposite": record.get("counterpart_rank0_source") == other_source,
            "counterpart_same_sample": bool(other) and other.get("sample_token") == record.get("sample_token"),
            "counterpart_rank0": bool(other) and other.get("rank") == "0",
            "rank0_pose_delta_rot_absdiff_match": close_float(record.get("rank0_pose_delta_rot_absdiff"), rot_diff),
            "rank0_pose_delta_trans_absdiff_match": close_float(record.get("rank0_pose_delta_trans_absdiff"), trans_diff),
            "both_dense_token_available_match": bool_text(
                to_bool(record.get("dense_token_available")) and to_bool(other.get("dense_token_available"))
            )
            == bool_text(record.get("rank0_both_dense_token_available")),
            "both_semantic_cache_available_match": bool_text(
                to_bool(record.get("semantic_cache_available")) and to_bool(other.get("semantic_cache_available"))
            )
            == bool_text(record.get("rank0_both_semantic_cache_available")),
            "relation_table_candidate_match": (
                rel_row.get("bevcalib_candidate_id") == by_sample_source.get((record["sample_token"], "BEVCalib-natural"), {}).get("candidate_id", "")
                and rel_row.get("i2pnet_candidate_id") == by_sample_source.get((record["sample_token"], "I2PNet-natural"), {}).get("candidate_id", "")
            ),
        }
        rows.append(
            {
                "sample_token": record.get("sample_token"),
                "candidate_id": record.get("candidate_id"),
                "source": record.get("source"),
                "counterpart_candidate_id": record.get("counterpart_rank0_candidate_id"),
                **checks,
                "severity": "ok" if all(checks.values()) else "blocking",
            }
        )
    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking


def audit_policy_evidence_merge(
    stage23b: pd.DataFrame,
    stage23b_report: dict[str, Any],
    stage23c_report: dict[str, Any],
    stage23c3_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    rows: list[dict[str, Any]] = []
    available = stage23b["policy_table_available"].map(to_bool)
    report_summary = stage23b_report.get("table_summary") or {}
    add_check_row(
        rows,
        "policy_table_available_total",
        int(available.sum()),
        int(report_summary.get("policy_table_available_rows", 102447) or 102447),
        int(available.sum()) == int(report_summary.get("policy_table_available_rows", 102447) or 102447),
        "blocking",
    )
    bev = stage23b[stage23b["source"] == "BEVCalib-natural"]
    add_check_row(rows, "bevcalib_candidates_policy_available", int(bev["policy_table_available"].map(to_bool).sum()), len(bev), int(bev["policy_table_available"].map(to_bool).sum()) == len(bev), "blocking")
    i2p_rank0 = stage23b[(stage23b["source"] == "I2PNet-natural") & (stage23b["rank"] == "0")]
    add_check_row(rows, "i2pnet_rank0_policy_available", int(i2p_rank0["policy_table_available"].map(to_bool).sum()), len(i2p_rank0), int(i2p_rank0["policy_table_available"].map(to_bool).sum()) == len(i2p_rank0), "blocking")
    i2p_nonrank0 = stage23b[(stage23b["source"] == "I2PNet-natural") & (stage23b["rank"] != "0")]
    nonrank0_available = int(i2p_nonrank0["policy_table_available"].map(to_bool).sum())
    add_check_row(rows, "i2pnet_nonrank0_policy_not_reused", nonrank0_available, 0, nonrank0_available == 0, "blocking")
    c_features = set((stage23c_report.get("model") or {}).get("feature_columns") or [])
    c3_features = set((stage23c3_report.get("model") or {}).get("feature_columns") or [])
    old_policy_in_features = sorted((c_features | c3_features) & {"policy_action_for_audit_only", "policy_bucket_for_audit_only", "policy_action"})
    add_check_row(rows, "old_policy_fields_not_model_features", ";".join(old_policy_in_features), "", not old_policy_in_features, "blocking")
    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    return rows, summarize_audit_rows(rows), blocking


def write_audit_md(report: dict[str, Any]) -> None:
    lines = [
        "# Stage23-QA Substrate Integrity Audit",
        "",
        "Stage23-QA is a substrate audit, not a method stage or policy stage.",
        "",
        f"- Verdict: {report['main_verdict']}",
        f"- Ready: {report['ready']}",
        f"- Blocking issues: {report['blocking_issue_count']}",
        f"- Warnings: {report['warning_issue_count']}",
        f"- Recommended next stage: {report['recommended_next_stage']}",
        "",
        "## Main Finding",
        "",
        report["main_conclusion"],
        "",
        "## Key Checks",
        "",
    ]
    for key in (
        "candidate_alignment_summary",
        "arbitration_reconstruction_summary",
        "label_consistency_summary",
        "split_protocol_summary",
        "feature_leakage_summary",
        "dtype_bool_numeric_summary",
        "topk_reproduction_summary",
        "counterpart_relation_summary",
        "policy_evidence_merge_summary",
    ):
        summary = report.get(key) or {}
        lines.append(f"- {key}: blocking={summary.get('blocking', 0)}, warning={summary.get('warning', 0)}, rows={summary.get('rows', 0)}")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- No new model is trained.",
            "- No policy threshold is selected or retuned.",
            "- No accept rows are added.",
            "- Stage10 main table and Stage18I supplement table are unchanged.",
            "- Stage23-C4 and Stage23-D remain unentered.",
            "",
            "## Outputs",
            "",
        ]
    )
    for value in (report.get("outputs") or {}).values():
        lines.append(f"- {value}")
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    required_inputs = [
        STAGE22A_CANDIDATES,
        STAGE22A_REPORT,
        STAGE22B_REPORT,
        STAGE10_19_LOCKED_AUDIT,
        STAGE10_POLICY_TABLE,
        STAGE18H_LABELS,
        STAGE18I_POLICY_TABLE,
        STAGE23A_CANDIDATES,
        STAGE23A_PAIRS,
        STAGE23A_TRIPLETS,
        STAGE23A_SOURCE_DISAGREEMENT,
        STAGE23B_EVIDENCE,
        STAGE23B_RELATION,
        STAGE23B_REPORT,
        STAGE23C_SCORES,
        STAGE23C_ARBITRATION,
        STAGE23C_TOPK,
        STAGE23C_REPORT,
        STAGE23C2_AUTOPSY,
        STAGE23C2_REPORT,
        STAGE23C3_SCORES,
        STAGE23C3_ARBITRATION,
        STAGE23C3_CLEAN_PREFIX,
        STAGE23C3_SUPPRESSION,
        STAGE23C3_REPORT,
    ]
    missing_inputs = [rel(path) for path in required_inputs if not path.exists() or path.stat().st_size == 0]

    stage22a = read_csv_str(STAGE22A_CANDIDATES)
    stage23b = read_csv_str(STAGE23B_EVIDENCE)
    stage23b_relation = read_csv_str(STAGE23B_RELATION)
    stage23c_scores = read_csv_str(STAGE23C_SCORES)
    stage23c_arbitration = read_csv_str(STAGE23C_ARBITRATION)
    stage23c_topk = read_csv_str(STAGE23C_TOPK)
    stage23c2_autopsy = read_csv_str(STAGE23C2_AUTOPSY)
    stage23c3_scores = read_csv_str(STAGE23C3_SCORES)
    stage23c3_arbitration = read_csv_str(STAGE23C3_ARBITRATION)
    stage23c3_clean = read_csv_str(STAGE23C3_CLEAN_PREFIX)

    stage22a_report = read_json(STAGE22A_REPORT)
    stage22b_report = read_json(STAGE22B_REPORT)
    stage23b_report = read_json(STAGE23B_REPORT)
    stage23c_report = read_json(STAGE23C_REPORT)
    stage23c2_report = read_json(STAGE23C2_REPORT)
    stage23c3_report = read_json(STAGE23C3_REPORT)

    blocking_issue_count = len(missing_inputs)
    warning_issue_count = 0
    failures = [f"missing input: {path}" for path in missing_inputs]

    if not missing_inputs:
        candidate_rows, candidate_summary, candidate_blocking = audit_candidate_alignment(
            stage22a, stage23b, stage23c_scores, stage23c2_autopsy, stage23c3_scores
        )
        arbitration_rows, arbitration_summary, arbitration_blocking = audit_arbitration_reconstruction(
            stage23c_scores, stage23c_arbitration, stage23c3_scores, stage23c3_arbitration
        )
        label_rows, label_summary, label_blocking = audit_label_consistency(
            stage22a, stage23b, stage23c_topk, stage23c3_clean
        )
        split_rows, split_summary, split_blocking, split_warnings = audit_split_protocol(
            stage23b, stage23c_report, stage23c3_report
        )
        feature_rows, feature_summary, feature_blocking, feature_warnings = audit_feature_leakage(
            stage23b_report, stage23c_report, stage23c3_report
        )
        dtype_rows, dtype_summary, dtype_blocking = audit_dtype_bool_numeric(
            stage23b, stage23c_scores, stage23c_arbitration, stage23c3_scores, stage23c3_arbitration
        )
        topk_rows, topk_summary, topk_blocking = audit_topk_reproduction(
            stage23c_arbitration, stage23c_topk, stage23c2_autopsy, stage23c3_arbitration, stage23c3_clean
        )
        counterpart_rows, counterpart_summary, counterpart_blocking = audit_counterpart_relation(stage23b, stage23b_relation)
        policy_rows, policy_summary, policy_blocking = audit_policy_evidence_merge(
            stage23b, stage23b_report, stage23c_report, stage23c3_report
        )
    else:
        candidate_rows, candidate_summary, candidate_blocking = [], {}, 0
        arbitration_rows, arbitration_summary, arbitration_blocking = [], {}, 0
        label_rows, label_summary, label_blocking = [], {}, 0
        split_rows, split_summary, split_blocking, split_warnings = [], {}, 0, 0
        feature_rows, feature_summary, feature_blocking, feature_warnings = [], {}, 0, 0
        dtype_rows, dtype_summary, dtype_blocking = [], {}, 0
        topk_rows, topk_summary, topk_blocking = [], {}, 0
        counterpart_rows, counterpart_summary, counterpart_blocking = [], {}, 0
        policy_rows, policy_summary, policy_blocking = [], {}, 0

    write_csv(CANDIDATE_ALIGNMENT_AUDIT, candidate_rows)
    write_csv(ARBITRATION_RECONSTRUCTION_AUDIT, arbitration_rows)
    write_csv(LABEL_CONSISTENCY_AUDIT, label_rows)
    write_csv(SPLIT_PROTOCOL_AUDIT, split_rows)
    write_csv(FEATURE_LEAKAGE_AUDIT, feature_rows)
    write_csv(DTYPE_BOOL_NUMERIC_AUDIT, dtype_rows)
    write_csv(TOPK_REPRODUCTION_AUDIT, topk_rows)
    write_csv(COUNTERPART_RELATION_AUDIT, counterpart_rows)
    write_csv(POLICY_EVIDENCE_MERGE_AUDIT, policy_rows)

    blocking_issue_count += (
        candidate_blocking
        + arbitration_blocking
        + label_blocking
        + split_blocking
        + feature_blocking
        + dtype_blocking
        + topk_blocking
        + counterpart_blocking
        + policy_blocking
    )
    warning_issue_count += split_warnings + feature_warnings

    if blocking_issue_count:
        main_verdict = "BlockedFixBeforeC4"
        ready = False
        recommended_next_stage = "fix substrate bugs and rerun Stage23-B/C/C2/C3 before Stage23-C4"
        main_conclusion = (
            "Stage23-QA found blocking substrate inconsistencies. Stage23-C4 must not start until the "
            "blocking alignment, label, arbitration, dtype, top-k, counterpart, or policy-merge issues are repaired."
        )
    elif warning_issue_count:
        main_verdict = "MinorIssuesProceedWithCaveats"
        ready = True
        recommended_next_stage = (
            "Stage23-C4 may proceed with caveats; Stage23-C3 validation metrics must be described as development diagnostics"
        )
        main_conclusion = (
            "Stage23-QA reproduces the critical Stage23-C/C2/C3 facts and does not find a blocking substrate bug. "
            "The main caveat is protocol-level: Stage23-C3 uses calibration plus validation labels for diagnostic "
            "head training, so validation readouts are development diagnostics rather than pure audit evidence."
        )
    else:
        main_verdict = "PassProceedToC4"
        ready = True
        recommended_next_stage = "Stage23-C4 representation bottleneck audit"
        main_conclusion = (
            "Stage23-QA reproduces the critical Stage23-C/C2/C3 facts and finds no blocking substrate or protocol issues."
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
        "labels_used_for_policy_execution": False,
        "new_model_trained": False,
        "stage23c4_entered": False,
        "stage23d_entered": False,
        "stage23qa_is_policy_evidence": False,
        "stage23qa_is_substrate_integrity_evidence": True,
        "stage23c3_validation_metrics_are_development_diagnostic": bool(
            any(row.get("check") == "stage23c3_validation_used_for_training" and row.get("severity") == "warning" for row in split_rows)
        ),
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": main_verdict,
        "main_verdict": main_verdict,
        "main_conclusion": main_conclusion,
        "blocking_issue_count": int(blocking_issue_count),
        "warning_issue_count": int(warning_issue_count),
        "candidate_alignment_summary": candidate_summary,
        "arbitration_reconstruction_summary": arbitration_summary,
        "label_consistency_summary": label_summary,
        "split_protocol_summary": split_summary,
        "feature_leakage_summary": feature_summary,
        "dtype_bool_numeric_summary": dtype_summary,
        "topk_reproduction_summary": topk_summary,
        "counterpart_relation_summary": counterpart_summary,
        "policy_evidence_merge_summary": policy_summary,
        "recommended_next_stage": recommended_next_stage,
        "checks": checks,
        "inputs": {
            "stage22a_candidate_bank_contract": rel(STAGE22A_CANDIDATES),
            "stage22a_report": rel(STAGE22A_REPORT),
            "stage22b_report": rel(STAGE22B_REPORT),
            "stage10_19_final_locked_candidate_audit": rel(STAGE10_19_LOCKED_AUDIT),
            "stage10_policy_table": rel(STAGE10_POLICY_TABLE),
            "stage18h_effect_labels": rel(STAGE18H_LABELS),
            "stage18i_policy_table": rel(STAGE18I_POLICY_TABLE),
            "stage23a_candidates": rel(STAGE23A_CANDIDATES),
            "stage23a_pairs": rel(STAGE23A_PAIRS),
            "stage23a_triplets": rel(STAGE23A_TRIPLETS),
            "stage23a_source_disagreement": rel(STAGE23A_SOURCE_DISAGREEMENT),
            "stage23b_evidence": rel(STAGE23B_EVIDENCE),
            "stage23b_relation": rel(STAGE23B_RELATION),
            "stage23b_report": rel(STAGE23B_REPORT),
            "stage23c_scores": rel(STAGE23C_SCORES),
            "stage23c_arbitration": rel(STAGE23C_ARBITRATION),
            "stage23c_topk": rel(STAGE23C_TOPK),
            "stage23c_report": rel(STAGE23C_REPORT),
            "stage23c2_autopsy": rel(STAGE23C2_AUTOPSY),
            "stage23c2_report": rel(STAGE23C2_REPORT),
            "stage23c3_scores": rel(STAGE23C3_SCORES),
            "stage23c3_arbitration": rel(STAGE23C3_ARBITRATION),
            "stage23c3_clean_prefix": rel(STAGE23C3_CLEAN_PREFIX),
            "stage23c3_suppression": rel(STAGE23C3_SUPPRESSION),
            "stage23c3_report": rel(STAGE23C3_REPORT),
        },
        "outputs": {
            "candidate_alignment_audit": rel(CANDIDATE_ALIGNMENT_AUDIT),
            "arbitration_reconstruction_audit": rel(ARBITRATION_RECONSTRUCTION_AUDIT),
            "label_consistency_audit": rel(LABEL_CONSISTENCY_AUDIT),
            "split_protocol_audit": rel(SPLIT_PROTOCOL_AUDIT),
            "feature_leakage_audit": rel(FEATURE_LEAKAGE_AUDIT),
            "dtype_bool_numeric_audit": rel(DTYPE_BOOL_NUMERIC_AUDIT),
            "topk_reproduction_audit": rel(TOPK_REPRODUCTION_AUDIT),
            "counterpart_relation_audit": rel(COUNTERPART_RELATION_AUDIT),
            "policy_evidence_merge_audit": rel(POLICY_EVIDENCE_MERGE_AUDIT),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
        "upstream_reports": {
            "stage22a_ready": stage22a_report.get("ready"),
            "stage22b_ready": stage22b_report.get("ready"),
            "stage23b_ready": stage23b_report.get("ready"),
            "stage23c_ready": stage23c_report.get("ready"),
            "stage23c2_ready": stage23c2_report.get("ready"),
            "stage23c3_ready": stage23c3_report.get("ready"),
        },
    }
    write_json(REPORT, report)
    write_audit_md(report)
    print(
        json.dumps(
            {
                "ready": ready,
                "result_level": main_verdict,
                "blocking_issue_count": blocking_issue_count,
                "warning_issue_count": warning_issue_count,
                "recommended_next_stage": recommended_next_stage,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if blocking_issue_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
