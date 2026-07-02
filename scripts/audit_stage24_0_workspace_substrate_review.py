#!/usr/bin/env python3
"""Stage24-0 workspace substrate review for the RUDA route.

This is the entry gate before any Stage24-A/B/C/D RUDA work. It is deliberately
read-only: no selector is trained, no threshold is selected, no accept rows are
added, and no downstream job is rerun.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22C_REPORT = OUTPUTS / "stage22c_i2pnet_topm_label_materialization_report.json"
STAGE22C_METHOD_TABLE = OUTPUTS / "stage22c_topm_oracle_method_table.csv"
STAGE22C_BEST_SOURCE_RANK = OUTPUTS / "stage22c_best_source_rank_oracle.csv"
STAGE22C_SOURCE_RANK_DISAGREEMENT = OUTPUTS / "stage22c_source_rank_disagreement.csv"
STAGE22C_RANK1_LABELS = OUTPUTS / "stage22c_i2pnet_rank1_effect_labels.csv"
STAGE22C_TOPM_LABELS = OUTPUTS / "stage22c_i2pnet_topm_effect_labels.csv"
STAGE23B_REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
STAGE23B_EVIDENCE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
STAGE23B_RELATION = OUTPUTS / "stage23b_sample_relation_table.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C_TOPK = OUTPUTS / "stage23c_rank0_topk_audit.csv"
STAGE23C3_REPORT = OUTPUTS / "stage23c3_split_stability_report.json"
STAGE23C3_ARBITRATION = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
STAGE23C3_CLEAN_PREFIX = OUTPUTS / "stage23c3_clean_prefix_audit.csv"
STAGE23C4_REPORT = OUTPUTS / "stage23c4_representation_bottleneck_report.json"
STAGE23C4_CLEAN_PREFIX = OUTPUTS / "stage23c4_clean_prefix_upper_bound.csv"
STAGE23L_REPORT = OUTPUTS / "stage23l_label_objective_sensitivity_report.json"
STAGE23L_TOPK = OUTPUTS / "stage23l_topk_objective_sensitivity.csv"
STAGE23QA_REPORT = OUTPUTS / "stage23qa_substrate_integrity_report.json"

REPORT = OUTPUTS / "stage24_0_workspace_substrate_review_report.json"
CANDIDATE_ALIGNMENT_AUDIT = OUTPUTS / "stage24_0_candidate_alignment_audit.csv"
LABEL_SOURCE_AUDIT = OUTPUTS / "stage24_0_label_source_audit.csv"
EXECUTION_FEATURE_LEAKAGE_AUDIT = OUTPUTS / "stage24_0_execution_feature_leakage_audit.csv"
SPLIT_INTEGRITY_AUDIT = OUTPUTS / "stage24_0_split_integrity_audit.csv"
REMOTE_SYNC_GAP_AUDIT = OUTPUTS / "stage24_0_remote_sync_gap_audit.md"

STAGE = "stage24_0_workspace_substrate_review"
SCHEMA_VERSION = "calibguard.stage24_0_workspace_substrate_review.v1"
RANK0_SOURCES = ("BEVCalib-natural", "I2PNet-natural")
PRIMARY_C3_VARIANT = "c3_split_stable_no_gain_conservative"
LABELS = ("beneficial", "harmful", "no_risk_change")

REQUIRED_REMOTE_SYNC_FILES = [
    STAGE22C_REPORT,
    STAGE22C_METHOD_TABLE,
    STAGE22C_BEST_SOURCE_RANK,
    STAGE22C_SOURCE_RANK_DISAGREEMENT,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23C_ARBITRATION,
    STAGE23C3_ARBITRATION,
    STAGE23C4_CLEAN_PREFIX,
    STAGE23L_TOPK,
]

REQUIRED_INPUTS = [
    STAGE22A_CANDIDATES,
    STAGE22C_REPORT,
    STAGE22C_METHOD_TABLE,
    STAGE22C_BEST_SOURCE_RANK,
    STAGE22C_SOURCE_RANK_DISAGREEMENT,
    STAGE22C_RANK1_LABELS,
    STAGE22C_TOPM_LABELS,
    STAGE23B_REPORT,
    STAGE23B_EVIDENCE,
    STAGE23B_RELATION,
    STAGE23C_REPORT,
    STAGE23C_ARBITRATION,
    STAGE23C_TOPK,
    STAGE23C3_REPORT,
    STAGE23C3_ARBITRATION,
    STAGE23C3_CLEAN_PREFIX,
    STAGE23C4_REPORT,
    STAGE23C4_CLEAN_PREFIX,
    STAGE23L_REPORT,
    STAGE23L_TOPK,
    STAGE23QA_REPORT,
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def add_check(
    rows: list[dict[str, Any]],
    category: str,
    check: str,
    observed: Any,
    expected: Any,
    passed: bool,
    severity: str = "blocking",
    note: str = "",
) -> None:
    rows.append(
        {
            "category": category,
            "check": check,
            "observed": observed,
            "expected": expected,
            "passed": passed,
            "severity": "ok" if passed else severity,
            "note": note,
        }
    )


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("severity") or "ok") for row in rows)
    return {
        "rows": len(rows),
        "ok": int(counts.get("ok", 0)),
        "warning": int(counts.get("warning", 0)),
        "blocking": int(counts.get("blocking", 0)),
    }


def label_counts(series: pd.Series) -> dict[str, int]:
    counts = Counter(series.map(normalize_label))
    return {label: int(counts.get(label, 0)) for label in (*LABELS, "label_missing")}


def topk_metric(table: pd.DataFrame, score_col: str, label_col: str, split: str, top_k: int) -> dict[str, int]:
    subset = table if split == "full" else table[table["scene_split"] == split]
    work = subset.copy()
    work["_score"] = num(work[score_col])
    selected = work.sort_values("_score", ascending=False).head(top_k)
    counts = label_counts(selected[label_col].astype(str))
    return {
        "accepted": int(len(selected)),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "label_missing": counts["label_missing"],
    }


def clean_prefix_len(table: pd.DataFrame, score_col: str, label_col: str, split: str) -> int:
    subset = table if split == "full" else table[table["scene_split"] == split]
    work = subset.copy()
    work["_score"] = num(work[score_col])
    prefix = 0
    for label in work.sort_values("_score", ascending=False)[label_col].astype(str).tolist():
        if normalize_label(label) == "beneficial":
            prefix += 1
        else:
            break
    return prefix


def format_counts(counts: dict[str, Any]) -> str:
    return f"{counts.get('beneficial', 0)}/{counts.get('harmful', 0)}/{counts.get('no_risk_change', 0)}"


def int_value(value: Any, default: int = -1) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def git_output(args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def audit_candidate_alignment(
    stage22a: pd.DataFrame,
    stage23b: pd.DataFrame,
    stage23b_relation: pd.DataFrame,
    stage22c_topm: pd.DataFrame,
    stage22c_rank1: pd.DataFrame,
    stage22c_best: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    add_check(rows, "row_counts", "stage22a_candidate_rows", len(stage22a), 136596, len(stage22a) == 136596)
    add_check(rows, "row_counts", "stage23b_evidence_rows", len(stage23b), 136596, len(stage23b) == 136596)
    add_check(rows, "row_counts", "stage23b_relation_rows", len(stage23b_relation), 34149, len(stage23b_relation) == 34149)
    add_check(rows, "row_counts", "stage22c_i2pnet_topm_label_rows", len(stage22c_topm), 68298, len(stage22c_topm) == 68298)
    add_check(rows, "row_counts", "stage22c_i2pnet_rank1_label_rows", len(stage22c_rank1), 34149, len(stage22c_rank1) == 34149)
    add_check(rows, "row_counts", "stage22c_best_source_rank_rows", len(stage22c_best), 34149, len(stage22c_best) == 34149)

    for table_name, table, expected_rows in (
        ("stage22a_candidate_bank", stage22a, 136596),
        ("stage23b_evidence", stage23b, 136596),
        ("stage22c_i2pnet_topm_labels", stage22c_topm, 68298),
    ):
        unique = int(table["candidate_id"].nunique()) if "candidate_id" in table else 0
        add_check(rows, "candidate_id", f"{table_name}_candidate_id_unique", unique, expected_rows, unique == expected_rows)

    stage22a_ids = set(stage22a.get("candidate_id", pd.Series(dtype=str)).astype(str))
    stage23b_ids = set(stage23b.get("candidate_id", pd.Series(dtype=str)).astype(str))
    stage22c_ids = set(stage22c_topm.get("candidate_id", pd.Series(dtype=str)).astype(str))
    add_check(rows, "candidate_id", "stage23b_candidate_set_matches_stage22a", len(stage22a_ids ^ stage23b_ids), 0, not (stage22a_ids ^ stage23b_ids))
    add_check(rows, "candidate_id", "stage22c_i2pnet_labels_subset_of_stage22a", len(stage22c_ids - stage22a_ids), 0, not (stage22c_ids - stage22a_ids))

    for table_name, table in (("stage22a_candidate_bank", stage22a), ("stage23b_evidence", stage23b)):
        samples = int(table["sample_token"].nunique()) if "sample_token" in table else 0
        add_check(rows, "samples", f"{table_name}_sample_count", samples, 34149, samples == 34149)
        if {"sample_token", "source", "rank"}.issubset(table.columns):
            per_group = table.groupby(["source", "rank"]).size().to_dict()
            expected_groups = {
                ("BEVCalib-natural", "0"): 34149,
                ("BEVCalib-natural", "1"): 34149,
                ("I2PNet-natural", "0"): 34149,
                ("I2PNet-natural", "1"): 34149,
            }
            for key, expected in expected_groups.items():
                observed = int(per_group.get(key, 0))
                add_check(rows, "source_rank", f"{table_name}_{key[0]}_rank{key[1]}", observed, expected, observed == expected)
            sample_group_counts = table.groupby("sample_token")[["source", "rank"]].agg(lambda values: ";".join(sorted(set(values))))
            exact_four = int(
                sum(
                    row["source"] == "BEVCalib-natural;I2PNet-natural" and row["rank"] == "0;1"
                    for _, row in sample_group_counts.iterrows()
                )
            )
            add_check(rows, "samples", f"{table_name}_samples_have_two_sources_two_ranks", exact_four, 34149, exact_four == 34149)

    rank0 = stage23b[(stage23b["rank"] == "0") & stage23b["source"].isin(RANK0_SOURCES)].copy()
    rank0_pairs = rank0.groupby("sample_token")["source"].agg(lambda values: set(values))
    exact_rank0_pairs = int(sum(value == set(RANK0_SOURCES) for value in rank0_pairs))
    add_check(rows, "rank0_relation", "rank0_rows", len(rank0), 68298, len(rank0) == 68298)
    add_check(rows, "rank0_relation", "rank0_samples_with_bevcalib_i2pnet_pair", exact_rank0_pairs, 34149, exact_rank0_pairs == 34149)

    summary = {
        **summarize_rows(rows),
        "stage22a_rows": int(len(stage22a)),
        "stage23b_rows": int(len(stage23b)),
        "stage23b_samples": int(stage23b["sample_token"].nunique()) if "sample_token" in stage23b else 0,
        "stage22c_i2pnet_topm_label_rows": int(len(stage22c_topm)),
        "stage22c_best_source_rank_rows": int(len(stage22c_best)),
    }
    return rows, summary


def audit_label_sources(
    stage22a: pd.DataFrame,
    stage23b: pd.DataFrame,
    stage22c_report: dict[str, Any],
    stage22c_topm: pd.DataFrame,
    stage22c_rank1: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped_rows: list[dict[str, Any]] = []

    bev = stage22a[stage22a["source"] == "BEVCalib-natural"].copy()
    i2p = stage22c_topm.copy()
    if not bev.empty:
        bev["final_label"] = bev["audit_label"].map(normalize_label)
        bev["final_label_source"] = "stage22a_bevcalib_existing_topm_labels"
        grouped_rows.append(bev[["source", "rank", "final_label", "final_label_source", "labels_used_for_policy_execution"]])
    if not i2p.empty:
        i2p["final_label"] = i2p["audit_label"].map(normalize_label)
        i2p["final_label_source"] = i2p["label_source"]
        grouped_rows.append(i2p[["source", "rank", "final_label", "final_label_source", "labels_used_for_policy_execution"]])

    combined = pd.concat(grouped_rows, ignore_index=True) if grouped_rows else pd.DataFrame()
    final_missing = int((combined["final_label"] == "label_missing").sum()) if not combined.empty else 136596
    final_rows = int(len(combined))
    final_candidates_ready = final_rows == 136596 and final_missing == 0
    add_check(rows, "final_label_bank", "combined_topm_bank_label_rows", final_rows, 136596, final_rows == 136596)
    add_check(rows, "final_label_bank", "combined_topm_bank_label_missing", final_missing, 0, final_missing == 0)

    if not combined.empty:
        for (source, rank, label_source), group in combined.groupby(["source", "rank", "final_label_source"], dropna=False):
            counts = label_counts(group["final_label"])
            rows.append(
                {
                    "category": "label_source_group",
                    "check": f"{source}_rank{rank}_{label_source}",
                    "observed": len(group),
                    "expected": "label source accounting",
                    "passed": True,
                    "severity": "ok",
                    "note": "",
                    "source": source,
                    "rank": rank,
                    "label_source": label_source,
                    **counts,
                    "labels_used_for_policy_execution_true": int(group["labels_used_for_policy_execution"].map(to_bool).sum()),
                }
            )

    stage23b_missing = (
        int((stage23b["audit_label_for_training_only"].map(normalize_label) == "label_missing").sum())
        if "audit_label_for_training_only" in stage23b
        else 0
    )
    add_check(
        rows,
        "stage23b_legacy_label_state",
        "stage23b_legacy_missing_labels_are_i2pnet_rank1_gap",
        stage23b_missing,
        34149,
        stage23b_missing == 34149,
        severity="warning",
        note="Stage23-B was generated before Stage22-C; Stage24-0 final label bank uses Stage22-C to close this gap.",
    )

    rank1_counts = label_counts(stage22c_rank1["stage22c_primary_effect_label"]) if "stage22c_primary_effect_label" in stage22c_rank1 else {}
    expected_rank1 = {"beneficial": 2502, "harmful": 3842, "no_risk_change": 27805, "label_missing": 0}
    add_check(rows, "stage22c_rank1", "stage22c_rank1_effect_label_counts", rank1_counts, expected_rank1, rank1_counts == expected_rank1)

    report_missing = int(stage22c_report.get("label_missing_rows_after_stage22c", -1))
    add_check(rows, "stage22c_report", "stage22c_report_label_missing_after_materialization", report_missing, 0, report_missing == 0)

    labels_used = int(combined["labels_used_for_policy_execution"].map(to_bool).sum()) if not combined.empty else -1
    add_check(rows, "execution_boundary", "combined_topm_labels_not_used_for_policy_execution", labels_used, 0, labels_used == 0)

    summary = {
        **summarize_rows(rows),
        "final_label_rows": final_rows,
        "final_label_missing": final_missing,
        "final_candidates_ready": final_candidates_ready,
        "stage23b_legacy_missing_labels": stage23b_missing,
        "stage22c_report_label_missing_after_stage22c": report_missing,
    }
    return rows, summary


def audit_execution_feature_leakage(
    stage22c_report: dict[str, Any],
    stage23b_report: dict[str, Any],
    stage23c_report: dict[str, Any],
    stage23c3_report: dict[str, Any],
    stage23c4_report: dict[str, Any],
    stage23l_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stage23b_features = list((stage23b_report.get("checks") or {}).get("execution_feature_columns") or [])
    strict_forbidden = sorted(set(stage23b_features) & FORBIDDEN_FEATURE_KEYS)
    add_check(rows, "feature_columns", "stage23b_execution_features_forbidden_keys", ";".join(strict_forbidden), "", not strict_forbidden)

    metadata_keys = sorted(set(stage23b_features) & {"scene_split"})
    add_check(
        rows,
        "feature_columns",
        "stage23b_execution_features_include_split_metadata_only",
        ";".join(metadata_keys),
        "allowed as metadata if excluded from model feature lists",
        True,
        severity="warning" if metadata_keys else "ok",
        note="scene_split is treated as protocol metadata in Stage23-C/C3/C4, not as a model feature.",
    )

    report_checks = {
        "stage22c": stage22c_report.get("execution_boundary") or {},
        "stage23b": stage23b_report.get("checks") or {},
        "stage23c": stage23c_report.get("checks") or {},
        "stage23c3": stage23c3_report.get("checks") or {},
        "stage23c4": stage23c4_report.get("checks") or {},
        "stage23l": stage23l_report.get("checks") or {},
    }
    for stage_name, checks in report_checks.items():
        for key, expected in (
            ("labels_used_for_policy_execution", False),
            ("policy_changed", False),
            ("threshold_retuned", False),
        ):
            if key in checks:
                add_check(rows, "boundary_flags", f"{stage_name}_{key}", checks.get(key), expected, checks.get(key) is expected)
        for key in ("oracle_used_for_policy_execution", "threshold_selected_for_policy", "new_executable_selector_trained"):
            if key in checks:
                add_check(rows, "boundary_flags", f"{stage_name}_{key}", checks.get(key), False, checks.get(key) is False)
        if "new_accepts" in checks:
            add_check(rows, "boundary_flags", f"{stage_name}_new_accepts", checks.get("new_accepts"), 0, checks.get("new_accepts") == 0)
        if "forbidden_execution_feature_keys" in checks:
            add_check(rows, "feature_columns", f"{stage_name}_forbidden_execution_feature_keys", checks.get("forbidden_execution_feature_keys"), [], checks.get("forbidden_execution_feature_keys") == [])

    for report_name, report in (("stage23c", stage23c_report), ("stage23c3", stage23c3_report)):
        model_features = list((report.get("model") or {}).get("feature_columns") or [])
        forbidden = sorted(set(model_features) & (FORBIDDEN_FEATURE_KEYS | {"scene_split", "candidate_id", "sample_token", "scene_name"}))
        add_check(rows, "model_features", f"{report_name}_model_feature_forbidden_keys", ";".join(forbidden), "", not forbidden)

    summary = {
        **summarize_rows(rows),
        "blocking_leakage_count": int(sum(row.get("severity") == "blocking" for row in rows)),
        "stage23b_execution_feature_columns": len(stage23b_features),
    }
    return rows, summary


def audit_split_integrity(stage23b: pd.DataFrame, stage23c3_report: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    work = stage23b.copy()
    non_empty_split = work[work["scene_split"].astype(str).str.len().gt(0)]
    sample_to_split = non_empty_split.groupby("sample_token")["scene_split"].agg(lambda values: sorted(set(values))[0])
    scene_to_split = non_empty_split.groupby("scene_name")["scene_split"].agg(lambda values: sorted(set(values))[0])
    work["effective_scene_split"] = work["scene_split"]
    blank_mask = work["effective_scene_split"].astype(str).str.len().eq(0)
    work.loc[blank_mask, "effective_scene_split"] = work.loc[blank_mask, "sample_token"].map(sample_to_split).fillna("")
    unfilled_split_rows = int(work["effective_scene_split"].astype(str).str.len().eq(0).sum())

    sample_splits = non_empty_split.groupby("sample_token")["scene_split"].nunique(dropna=False)
    candidate_splits = work.groupby("candidate_id")["effective_scene_split"].nunique(dropna=False)
    scene_splits = non_empty_split.groupby("scene_name")["scene_split"].nunique(dropna=False)
    add_check(rows, "split_overlap", "sample_token_split_overlap", int((sample_splits > 1).sum()), 0, int((sample_splits > 1).sum()) == 0)
    add_check(rows, "split_overlap", "candidate_id_split_overlap", int((candidate_splits > 1).sum()), 0, int((candidate_splits > 1).sum()) == 0)
    add_check(rows, "split_overlap", "scene_name_split_overlap", int((scene_splits > 1).sum()), 0, int((scene_splits > 1).sum()) == 0)
    add_check(rows, "split_overlap", "effective_split_unfilled_rows", unfilled_split_rows, 0, unfilled_split_rows == 0)

    rank0 = work[work["rank"] == "0"].copy()
    split_counts = rank0.groupby("effective_scene_split").agg(samples=("sample_token", "nunique"), rows=("candidate_id", "count"))
    for split, record in split_counts.to_dict(orient="index").items():
        rows.append(
            {
                "category": "split_counts",
                "check": f"rank0_{split}",
                "observed": f"{record['samples']} samples / {record['rows']} rows",
                "expected": "scene-level protocol accounting",
                "passed": True,
                "severity": "ok",
                "note": "",
            }
        )

    c3_boundary = ((stage23c3_report.get("model") or {}).get("head_summary") or {}).get("training_boundary") or {}
    development_splits = c3_boundary.get("development_splits") or []
    validation_used = "validation" in development_splits
    add_check(
        rows,
        "protocol_caveat",
        "stage23c3_validation_treated_as_development",
        validation_used,
        "true caveat recorded, heldout remains audit-only",
        True,
        severity="warning" if validation_used else "ok",
    )
    for key in ("heldout_used_for_training", "heldout_used_for_threshold_selection"):
        observed = bool(c3_boundary.get(key, (stage23c3_report.get("checks") or {}).get(key, False)))
        add_check(rows, "heldout_boundary", f"stage23c3_{key}", observed, False, observed is False)

    summary = {
        **summarize_rows(rows),
        "sample_token_split_overlap": int((sample_splits > 1).sum()),
        "candidate_id_split_overlap": int((candidate_splits > 1).sum()),
        "scene_name_split_overlap": int((scene_splits > 1).sum()),
        "effective_split_unfilled_rows": unfilled_split_rows,
        "samples_with_nonempty_split": int(sample_to_split.shape[0]),
        "scenes_with_nonempty_split": int(scene_to_split.shape[0]),
        "rank0_split_counts": split_counts.to_dict(orient="index"),
    }
    return rows, summary


def audit_critical_numbers(
    stage22c_report: dict[str, Any],
    stage22c_method: pd.DataFrame,
    stage23c_arbitration: pd.DataFrame,
    stage23c3_arbitration: pd.DataFrame,
    stage23c4_report: dict[str, Any],
    stage23l_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    topm_oracle = stage22c_report.get("primary_topm_bank_oracle") or {}
    add_check(rows, "stage22c", "stage22c_topm_oracle_6280_0_0", format_counts(topm_oracle), "6280/0/0", format_counts(topm_oracle) == "6280/0/0")
    add_check(rows, "stage22c", "stage22c_topm_oracle_label_missing", int_value(topm_oracle.get("label_missing")), 0, int_value(topm_oracle.get("label_missing")) == 0)
    if not stage22c_method.empty:
        row = stage22c_method[stage22c_method["method"] == "BEVCalib + I2PNet top-m bank oracle"]
        method_counts = row.iloc[0].to_dict() if not row.empty else {}
    else:
        method_counts = {}
    add_check(rows, "stage22c", "stage22c_method_table_topm_oracle_matches_report", format_counts(method_counts), "6280/0/0", format_counts(method_counts) == "6280/0/0")

    c_full = topk_metric(stage23c_arbitration, "chosen_moat_score", "chosen_label_for_audit_only", "full", 500)
    c_held = topk_metric(stage23c_arbitration, "chosen_moat_score", "chosen_label_for_audit_only", "heldout", 500)
    add_check(rows, "stage23c", "stage23c_full_top500", format_counts(c_full), "500/0/0", format_counts(c_full) == "500/0/0")
    add_check(rows, "stage23c", "stage23c_heldout_top500", format_counts(c_held), "77/0/423", format_counts(c_held) == "77/0/423")

    c3_primary = stage23c3_arbitration[stage23c3_arbitration["score_variant"] == PRIMARY_C3_VARIANT].copy()
    c3_held = topk_metric(c3_primary, "chosen_score", "chosen_label_for_audit_only", "heldout", 500)
    c3_baseline_prefix = clean_prefix_len(c3_primary, "chosen_stage23c_moat_score", "chosen_label_for_audit_only", "heldout")
    c3_primary_prefix = clean_prefix_len(c3_primary, "chosen_score", "chosen_label_for_audit_only", "heldout")
    add_check(rows, "stage23c3", "stage23c3_primary_heldout_top500", format_counts(c3_held), "80/1/419", format_counts(c3_held) == "80/1/419")
    add_check(rows, "stage23c3", "stage23c3_clean_prefix_delta", c3_primary_prefix - c3_baseline_prefix, 0, c3_primary_prefix - c3_baseline_prefix == 0)

    c4_clean = stage23c4_report.get("clean_prefix_upper_bound_summary") or {}
    add_check(rows, "stage23c4", "stage23c4_best_heldout_clean_prefix", int_value(c4_clean.get("best_heldout_clean_prefix")), 36, int_value(c4_clean.get("best_heldout_clean_prefix")) == 36)
    add_check(rows, "stage23c4", "stage23c4_best_heldout_top500_contamination", int_value(c4_clean.get("best_heldout_top500_contamination")), 408, int_value(c4_clean.get("best_heldout_top500_contamination")) == 408)

    c_re = stage23l_report.get("stage23c_reinterpretation") or {}
    c3_re = stage23l_report.get("stage23c3_reinterpretation") or {}
    add_check(rows, "stage23l", "stage23c_safe_nondegrading_heldout_top500", f"{c_re.get('safe_rows')}/{c_re.get('unsafe_rows')}", "500/0", int_value(c_re.get("safe_rows")) == 500 and int_value(c_re.get("unsafe_rows")) == 0)
    add_check(rows, "stage23l", "stage23c_safe_benefit_rate", c_re.get("benefit_rate"), 0.154, abs(float(c_re.get("benefit_rate", -1)) - 0.154) < 1e-9)
    add_check(rows, "stage23l", "stage23c3_heldout_safe_not_clean_due_harmful", int_value(c3_re.get("harmful")), 1, int_value(c3_re.get("harmful")) == 1)

    summary = {
        **summarize_rows(rows),
        "stage22c_topm_oracle": topm_oracle,
        "stage23c_full_top500": c_full,
        "stage23c_heldout_top500": c_held,
        "stage23c3_heldout_top500": c3_held,
        "stage23c4_clean_prefix": c4_clean,
        "stage23l_stage23c_reinterpretation": c_re,
        "stage23l_stage23c3_reinterpretation": c3_re,
    }
    return rows, summary


def audit_remote_sync() -> tuple[dict[str, Any], int]:
    _, head, _ = git_output(["rev-parse", "HEAD"])
    _, upstream, _ = git_output(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    _, upstream_head, _ = git_output(["rev-parse", upstream or "origin/main"])
    remote_ref = upstream or "origin/main"
    tracked_code, tracked_stdout, _ = git_output(["ls-files", "--", *[rel(path) for path in REQUIRED_REMOTE_SYNC_FILES]])
    tracked_files = set(tracked_stdout.splitlines()) if tracked_code == 0 and tracked_stdout else set()
    remote_code, remote_stdout, remote_stderr = git_output(
        ["ls-tree", "-r", "--name-only", remote_ref, "--", *[rel(path) for path in REQUIRED_REMOTE_SYNC_FILES]]
    )
    remote_files = set(remote_stdout.splitlines()) if remote_code == 0 and remote_stdout else set()
    rows = []
    for path in REQUIRED_REMOTE_SYNC_FILES:
        local_exists = path.exists() and path.stat().st_size > 0
        tracked = rel(path) in tracked_files
        remote = rel(path) in remote_files
        rows.append(
            {
                "path": rel(path),
                "local_exists": local_exists,
                "tracked_by_git": tracked,
                "present_in_remote_ref": remote,
                "severity": "ok" if local_exists and tracked and remote else "blocking",
            }
        )
    blocking = int(sum(row["severity"] == "blocking" for row in rows))
    lines = [
        "# Stage24-0 Remote Sync Gap Audit",
        "",
        "This audit checks the review-critical Stage22-C/Stage23 substrate files requested before RUDA work.",
        "",
        f"- HEAD: `{head}`",
        f"- remote ref: `{remote_ref}`",
        f"- remote ref HEAD: `{upstream_head}`",
        f"- remote command status: `{remote_code}`",
        f"- blocking gaps: `{blocking}`",
        "",
        "| path | local | tracked | remote | severity |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['path']}` | {row['local_exists']} | {row['tracked_by_git']} | {row['present_in_remote_ref']} | {row['severity']} |"
        )
    if remote_stderr:
        lines.extend(["", "Remote command stderr:", "", "```text", remote_stderr, "```"])
    REMOTE_SYNC_GAP_AUDIT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "remote_ref": remote_ref,
        "head": head,
        "remote_ref_head": upstream_head,
        "remote_command_status": remote_code,
        "blocking_remote_sync_gaps": blocking,
        "rows": rows,
        "audit_md": rel(REMOTE_SYNC_GAP_AUDIT),
    }, blocking


def main() -> None:
    missing_inputs = [rel(path) for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    failures = [f"missing input: {path}" for path in missing_inputs]

    candidate_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    critical_rows: list[dict[str, Any]] = []
    candidate_summary: dict[str, Any] = {}
    label_summary: dict[str, Any] = {}
    leakage_summary: dict[str, Any] = {}
    split_summary: dict[str, Any] = {}
    critical_summary: dict[str, Any] = {}

    if not missing_inputs:
        stage22a = read_csv_str(STAGE22A_CANDIDATES)
        stage22c_method = read_csv_str(STAGE22C_METHOD_TABLE)
        stage22c_best = read_csv_str(STAGE22C_BEST_SOURCE_RANK)
        stage22c_rank1 = read_csv_str(STAGE22C_RANK1_LABELS)
        stage22c_topm = read_csv_str(STAGE22C_TOPM_LABELS)
        stage23b = read_csv_str(STAGE23B_EVIDENCE)
        stage23b_relation = read_csv_str(STAGE23B_RELATION)
        stage23c_arbitration = read_csv_str(STAGE23C_ARBITRATION)
        stage23c3_arbitration = read_csv_str(STAGE23C3_ARBITRATION)

        stage22c_report = read_json(STAGE22C_REPORT)
        stage23b_report = read_json(STAGE23B_REPORT)
        stage23c_report = read_json(STAGE23C_REPORT)
        stage23c3_report = read_json(STAGE23C3_REPORT)
        stage23c4_report = read_json(STAGE23C4_REPORT)
        stage23l_report = read_json(STAGE23L_REPORT)
        stage23qa_report = read_json(STAGE23QA_REPORT)

        candidate_rows, candidate_summary = audit_candidate_alignment(
            stage22a, stage23b, stage23b_relation, stage22c_topm, stage22c_rank1, stage22c_best
        )
        label_rows, label_summary = audit_label_sources(stage22a, stage23b, stage22c_report, stage22c_topm, stage22c_rank1)
        leakage_rows, leakage_summary = audit_execution_feature_leakage(
            stage22c_report, stage23b_report, stage23c_report, stage23c3_report, stage23c4_report, stage23l_report
        )
        split_rows, split_summary = audit_split_integrity(stage23b, stage23c3_report)
        critical_rows, critical_summary = audit_critical_numbers(
            stage22c_report,
            stage22c_method,
            stage23c_arbitration,
            stage23c3_arbitration,
            stage23c4_report,
            stage23l_report,
        )

        if stage23qa_report.get("ready") is not True:
            failures.append("Stage23-QA substrate report is not ready")
    else:
        stage22c_report = {}
        stage23b_report = {}
        stage23c_report = {}
        stage23c3_report = {}
        stage23c4_report = {}
        stage23l_report = {}
        stage23qa_report = {}

    write_csv(CANDIDATE_ALIGNMENT_AUDIT, candidate_rows)
    write_csv(LABEL_SOURCE_AUDIT, label_rows)
    write_csv(EXECUTION_FEATURE_LEAKAGE_AUDIT, leakage_rows)
    write_csv(SPLIT_INTEGRITY_AUDIT, split_rows)
    remote_summary, remote_blocking = audit_remote_sync()

    blocking_issue_count = (
        len(missing_inputs)
        + candidate_summary.get("blocking", 0)
        + label_summary.get("blocking", 0)
        + leakage_summary.get("blocking", 0)
        + split_summary.get("blocking", 0)
        + critical_summary.get("blocking", 0)
        + remote_blocking
    )
    warning_issue_count = (
        candidate_summary.get("warning", 0)
        + label_summary.get("warning", 0)
        + leakage_summary.get("warning", 0)
        + split_summary.get("warning", 0)
        + critical_summary.get("warning", 0)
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
        "ruda_training_started": False,
        "stage24a_entered": False,
        "stage24_0_is_substrate_gate": True,
        "stage24_0_is_policy_evidence": False,
        "stage23d_entered": False,
        "final_label_missing": int(label_summary.get("final_label_missing", -1)),
        "split_overlap": int(split_summary.get("sample_token_split_overlap", -1))
        + int(split_summary.get("candidate_id_split_overlap", -1))
        + int(split_summary.get("scene_name_split_overlap", -1)),
        "execution_feature_leakage": int(leakage_summary.get("blocking_leakage_count", -1)),
        "remote_sync_gaps": int(remote_summary.get("blocking_remote_sync_gaps", -1)),
    }

    if blocking_issue_count:
        ready = False
        result_level = "BlockedFixBeforeStage24A"
        recommended_next_stage = "repair substrate or remote sync gaps, then rerun Stage24-0 before Stage24-A"
        main_conclusion = (
            "Stage24-0 found blocking substrate or remote-sync issues. RUDA / CalibGuard-v2 training must not start "
            "until local contracts and review-critical remote artifacts are clean."
        )
    elif warning_issue_count:
        ready = True
        result_level = "SubstrateReadyWithProtocolCaveats"
        recommended_next_stage = "Stage24-A observability gap audit; keep C3 validation as development diagnostic"
        main_conclusion = (
            "Stage24-0 confirms the local candidate bank, final label sources, split integrity, feature boundary, "
            "remote review files, and Stage23 critical numbers. The remaining caveats are protocol wording issues, "
            "not blockers for Stage24-A."
        )
    else:
        ready = True
        result_level = "SubstrateReadyForStage24A"
        recommended_next_stage = "Stage24-A observability gap audit"
        main_conclusion = (
            "Stage24-0 confirms the workspace substrate required before RUDA route exploration. This authorizes "
            "observability-gap auditing only; it does not authorize selector training."
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": result_level,
        "main_verdict": result_level,
        "main_conclusion": main_conclusion,
        "blocking_issue_count": int(blocking_issue_count),
        "warning_issue_count": int(warning_issue_count),
        "candidate_alignment_summary": candidate_summary,
        "label_source_summary": label_summary,
        "execution_feature_leakage_summary": leakage_summary,
        "split_integrity_summary": split_summary,
        "critical_number_reproduction_summary": critical_summary,
        "remote_sync_summary": remote_summary,
        "upstream_reports": {
            "stage22c_ready": stage22c_report.get("ready"),
            "stage23b_ready": stage23b_report.get("ready"),
            "stage23c_ready": stage23c_report.get("ready"),
            "stage23c3_ready": stage23c3_report.get("ready"),
            "stage23c4_ready": stage23c4_report.get("ready"),
            "stage23l_ready": stage23l_report.get("ready"),
            "stage23qa_ready": stage23qa_report.get("ready"),
        },
        "checks": checks,
        "claim_boundary": {
            "stage24_0_is_read_only_substrate_review": True,
            "stage24_0_is_not_ruda_training": True,
            "stage24_0_is_not_selector_threshold_selection": True,
            "stage24_0_adds_no_accepts": True,
            "stage24a_not_entered": True,
            "ruda_training_not_started": True,
            "stage10_main_table_unchanged": True,
            "oracle_outputs_remain_offline_upper_bounds": True,
        },
        "recommended_next_stage": recommended_next_stage,
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "report": rel(REPORT),
            "candidate_alignment_audit": rel(CANDIDATE_ALIGNMENT_AUDIT),
            "label_source_audit": rel(LABEL_SOURCE_AUDIT),
            "execution_feature_leakage_audit": rel(EXECUTION_FEATURE_LEAKAGE_AUDIT),
            "split_integrity_audit": rel(SPLIT_INTEGRITY_AUDIT),
            "remote_sync_gap_audit": rel(REMOTE_SYNC_GAP_AUDIT),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    print(
        json.dumps(
            {
                "ready": ready,
                "result_level": result_level,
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
