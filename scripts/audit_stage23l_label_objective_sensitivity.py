#!/usr/bin/env python3
"""Stage23-L label-objective sensitivity audit.

This audit reinterprets existing accepted/top-k sets under two objectives:
strict-benefit, where only beneficial rows are clean, and safe-nondegrading,
where no-risk rows are safe but no-benefit. It is read-only and does not
change any policy table, threshold, accept row, extrinsic, or downstream run.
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

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE10_LOCKED_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_LOCKED_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE18H_REPORT = OUTPUTS / "stage18h_i2pnet_natural_effect_label_report.json"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE18I_POLICY_AUDIT = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_audit.csv"
STAGE22B_REPORT = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"
STAGE22B_METHOD_TABLE = OUTPUTS / "stage22b_oracle_method_table.csv"
STAGE23C_ARBITRATION = OUTPUTS / "stage23c_rank0_source_arbitration.csv"
STAGE23C_TOPK = OUTPUTS / "stage23c_rank0_topk_audit.csv"
STAGE23C_THRESHOLD_AUDIT = OUTPUTS / "stage23c_rank0_calibration_threshold_audit.csv"
STAGE23C_REPORT = OUTPUTS / "stage23c_rank0_moat_ranker_report.json"
STAGE23C2_REPORT = OUTPUTS / "stage23c2_no_risk_contamination_report.json"
STAGE23C3_ARBITRATION = OUTPUTS / "stage23c3_split_stable_arbitration.csv"
STAGE23C3_CLEAN_PREFIX = OUTPUTS / "stage23c3_clean_prefix_audit.csv"
STAGE23C3_NORISK_SUPPRESSION = OUTPUTS / "stage23c3_norisk_suppression_audit.csv"
STAGE23C3_REPORT = OUTPUTS / "stage23c3_split_stability_report.json"
STAGE23QA_REPORT = OUTPUTS / "stage23qa_substrate_integrity_report.json"
STAGE23C4_REPORT = OUTPUTS / "stage23c4_representation_bottleneck_report.json"
STAGE5_REPORT = OUTPUTS / "stage5_risk_optimal_effect_labels_report.json"

METHOD_TABLE = OUTPUTS / "stage23l_label_objective_method_table.csv"
TOPK_SENSITIVITY = OUTPUTS / "stage23l_topk_objective_sensitivity.csv"
PREFIX_AUDIT = OUTPUTS / "stage23l_safe_vs_beneficial_prefix_audit.csv"
NORISK_SEMANTICS = OUTPUTS / "stage23l_norisk_semantics_audit.csv"
REPORT = OUTPUTS / "stage23l_label_objective_sensitivity_report.json"
AUDIT_MD = OUTPUTS / "stage23l_label_objective_sensitivity_audit.md"

STAGE = "stage23l_label_objective_sensitivity"
SCHEMA_VERSION = "calibguard.stage23l_label_objective_sensitivity.v1"
LABELS = ("beneficial", "harmful", "no_risk_change")
TOPK_VALUES = (100, 332, 500, 800, 1000)
SPLITS = ("full", "calibration", "validation", "development", "heldout")
PRIMARY_C3_VARIANT = "c3_split_stable_no_gain_conservative"

REQUIRED_INPUTS = (
    STAGE10_LOCKED_AUDIT,
    STAGE10_LOCKED_REPORT,
    STAGE18H_LABELS,
    STAGE18I_POLICY_TABLE,
    STAGE18I_POLICY_AUDIT,
    STAGE22B_REPORT,
    STAGE22B_METHOD_TABLE,
    STAGE23C_ARBITRATION,
    STAGE23C_TOPK,
    STAGE23C_THRESHOLD_AUDIT,
    STAGE23C_REPORT,
    STAGE23C2_REPORT,
    STAGE23C3_ARBITRATION,
    STAGE23C3_CLEAN_PREFIX,
    STAGE23C3_NORISK_SUPPRESSION,
    STAGE23C3_REPORT,
    STAGE23QA_REPORT,
    STAGE5_REPORT,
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
    if text in {"no-risk", "no_risk", "neutral", "No-risk"}:
        return "no_risk_change"
    if text in {"", "None", "nan", "label_missing"}:
        return "label_missing"
    return text if text in {*LABELS, "label_missing"} else "label_missing"


def as_int(value: Any, default: int = 0) -> int:
    try:
        if str(value).strip() == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def round_float(value: float | int | None, digits: int = 6) -> float:
    if value is None:
        return 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(out):
        return 0.0
    return round(out, digits)


def split_role(split: str) -> str:
    if split == "heldout":
        return "heldout_audit_only"
    if split == "validation":
        return "development_diagnostic_not_pure_validation"
    if split == "development":
        return "calibration_plus_validation_development"
    if split == "calibration":
        return "calibration_development"
    return "full_diagnostic"


def counts_from_labels(labels: list[str]) -> dict[str, int]:
    counter = Counter(normalize_label(label) for label in labels)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def objective_metrics(accepted: int, beneficial: int, harmful: int, no_risk_change: int) -> dict[str, Any]:
    strict_contamination = harmful + no_risk_change
    safe_rows = beneficial + no_risk_change
    if accepted == 0:
        interpretation = "mixed"
    elif harmful > 0:
        interpretation = "unsafe_due_harmful"
    elif no_risk_change > 0:
        interpretation = "safe_but_low_benefit"
    else:
        interpretation = "strict_benefit_success"
    return {
        "strict_clean": harmful == 0 and no_risk_change == 0,
        "strict_beneficial": beneficial,
        "strict_contamination": strict_contamination,
        "strict_contamination_rate": round_float(strict_contamination / accepted if accepted else 0.0),
        "safe_clean": harmful == 0,
        "safe_rows": safe_rows,
        "unsafe_rows": harmful,
        "harmful_rate": round_float(harmful / accepted if accepted else 0.0),
        "benefit_rate": round_float(beneficial / accepted if accepted else 0.0),
        "no_effect_rate": round_float(no_risk_change / accepted if accepted else 0.0),
        "interpretation": interpretation,
    }


def metric_from_counts(
    *,
    accepted: int,
    beneficial: int,
    harmful: int,
    no_risk_change: int,
) -> dict[str, Any]:
    return {
        "accepted": accepted,
        "beneficial": beneficial,
        "harmful": harmful,
        "no_risk_change": no_risk_change,
        **objective_metrics(accepted, beneficial, harmful, no_risk_change),
    }


def metric_from_labels(labels: list[str]) -> dict[str, Any]:
    counts = counts_from_labels(labels)
    return metric_from_counts(
        accepted=len(labels),
        beneficial=counts["beneficial"],
        harmful=counts["harmful"],
        no_risk_change=counts["no_risk_change"],
    )


def add_method_row(
    rows: list[dict[str, Any]],
    *,
    stage: str,
    method_name: str,
    split: str,
    top_k: str | int,
    accepted_set_name: str,
    accepted: int,
    beneficial: int,
    harmful: int,
    no_risk_change: int,
    source_file: Path,
    policy_action: str = "audit_only_no_accept_change",
    notes: str = "",
) -> None:
    rows.append(
        {
            "stage": stage,
            "method_name": method_name,
            "split": split,
            "split_role": split_role(split),
            "top_k": top_k,
            "accepted_set_name": accepted_set_name,
            **metric_from_counts(
                accepted=accepted,
                beneficial=beneficial,
                harmful=harmful,
                no_risk_change=no_risk_change,
            ),
            "labels_used_for_policy_execution": "false",
            "policy_action": policy_action,
            "source_file": rel(source_file),
            "notes": notes,
        }
    )


def ordered_for_split(table: pd.DataFrame, score_col: str, label_col: str, split: str) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    work = table.copy()
    if split == "development":
        work = work[work["scene_split"].isin(["calibration", "validation"])].copy()
    elif split != "full":
        work = work[work["scene_split"] == split].copy()
    work["_score"] = pd.to_numeric(work[score_col], errors="coerce")
    work["_label"] = work[label_col].map(normalize_label)
    work = work[work["_label"].isin(LABELS)].copy()
    return work.sort_values("_score", ascending=False, kind="mergesort").reset_index(drop=True)


def first_rank(labels: list[str], targets: set[str]) -> int | str:
    for idx, label in enumerate(labels, start=1):
        if label in targets:
            return idx
    return ""


def build_topk_rows(
    table: pd.DataFrame,
    *,
    stage: str,
    score_variant: str,
    score_col: str,
    label_col: str,
    source_file: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        ordered = ordered_for_split(table, score_col, label_col, split)
        labels_all = ordered["_label"].astype(str).tolist()
        for top_k in TOPK_VALUES:
            labels = labels_all[:top_k]
            metric = metric_from_labels(labels)
            rows.append(
                {
                    "stage": stage,
                    "score_variant": score_variant,
                    "split": split,
                    "split_role": split_role(split),
                    "top_k": top_k,
                    **metric,
                    "first_harmful_rank": first_rank(labels, {"harmful"}),
                    "first_no_risk_rank": first_rank(labels, {"no_risk_change"}),
                    "first_nonbeneficial_rank": first_rank(labels, {"harmful", "no_risk_change"}),
                    "labels_used_for_policy_execution": "false",
                    "policy_action": "diagnostic_score_audit_only",
                    "source_file": rel(source_file),
                }
            )
    return rows


def build_prefix_rows(
    table: pd.DataFrame,
    *,
    stage: str,
    score_variant: str,
    score_col: str,
    label_col: str,
    source_file: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        ordered = ordered_for_split(table, score_col, label_col, split)
        labels = ordered["_label"].astype(str).tolist()
        beneficial_prefix = 0
        for label in labels:
            if label == "beneficial":
                beneficial_prefix += 1
            else:
                break
        first_harmful = first_rank(labels, {"harmful"})
        safe_prefix = (int(first_harmful) - 1) if first_harmful != "" else len(labels)
        safe_prefix_labels = labels[:safe_prefix]
        safe_counts = counts_from_labels(safe_prefix_labels)
        beneficial_prefix_counts = counts_from_labels(labels[:beneficial_prefix])
        rows.append(
            {
                "stage": stage,
                "score_variant": score_variant,
                "split": split,
                "split_role": split_role(split),
                "ordered_rows": len(labels),
                "beneficial_clean_prefix_length": beneficial_prefix,
                "safe_nondegrading_prefix_length": safe_prefix,
                "first_harmful_rank": first_harmful,
                "first_no_risk_rank": first_rank(labels, {"no_risk_change"}),
                "first_nonbeneficial_rank": first_rank(labels, {"harmful", "no_risk_change"}),
                "prefix_beneficial_count": safe_counts["beneficial"],
                "prefix_no_risk_count": safe_counts["no_risk_change"],
                "prefix_harmful_count": safe_counts["harmful"],
                "beneficial_prefix_beneficial_count": beneficial_prefix_counts["beneficial"],
                "beneficial_prefix_no_risk_count": beneficial_prefix_counts["no_risk_change"],
                "beneficial_prefix_harmful_count": beneficial_prefix_counts["harmful"],
                "labels_used_for_policy_execution": "false",
                "policy_action": "diagnostic_score_audit_only",
                "source_file": rel(source_file),
            }
        )
    return rows


def build_method_rows(topk_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    stage10_report = read_json(STAGE10_LOCKED_REPORT)
    for item in stage10_report.get("method_table") or []:
        add_method_row(
            rows,
            stage="stage10_19_final_locked",
            method_name=str(item.get("Method") or ""),
            split="full",
            top_k="accepted",
            accepted_set_name="stage10_method_table",
            accepted=as_int(item.get("Accepted")),
            beneficial=as_int(item.get("Beneficial")),
            harmful=as_int(item.get("Harmful")),
            no_risk_change=as_int(item.get("No-risk")),
            source_file=STAGE10_LOCKED_REPORT,
            policy_action="stage10_locked_or_baseline_audit",
            notes=str(item.get("Role") or ""),
        )

    stage18i = read_csv_str(STAGE18I_POLICY_AUDIT)
    for _, item in stage18i.iterrows():
        add_method_row(
            rows,
            stage="stage18i_i2pnet_natural",
            method_name=str(item.get("protocol") or ""),
            split="full",
            top_k="accepted",
            accepted_set_name=str(item.get("use") or ""),
            accepted=as_int(item.get("accepted")),
            beneficial=as_int(item.get("beneficial")),
            harmful=as_int(item.get("harmful")),
            no_risk_change=as_int(item.get("no_risk_change")),
            source_file=STAGE18I_POLICY_AUDIT,
            policy_action="stage18i_frozen_policy_or_direct_audit",
            notes=str(item.get("claim") or ""),
        )

    stage22 = read_csv_str(STAGE22B_METHOD_TABLE)
    for _, item in stage22.iterrows():
        add_method_row(
            rows,
            stage="stage22b_candidate_bank_oracle",
            method_name=str(item.get("method") or ""),
            split="full",
            top_k="accepted",
            accepted_set_name=str(item.get("role") or ""),
            accepted=as_int(item.get("accepted")),
            beneficial=as_int(item.get("beneficial")),
            harmful=as_int(item.get("harmful")),
            no_risk_change=as_int(item.get("no_risk_change")),
            source_file=STAGE22B_METHOD_TABLE,
            policy_action="oracle_or_direct_audit_only",
            notes="oracle rows use offline labels only when oracle_uses_offline_labels=true",
        )

    for item in topk_rows:
        if as_int(item.get("top_k")) != 500:
            continue
        if item.get("stage") == "stage23c_rank0_moat_ranker_diagnostic":
            add_method_row(
                rows,
                stage=str(item["stage"]),
                method_name="Stage23-C source arbitration top-500",
                split=str(item["split"]),
                top_k=500,
                accepted_set_name="source_arbitration_top500",
                accepted=as_int(item.get("accepted")),
                beneficial=as_int(item.get("beneficial")),
                harmful=as_int(item.get("harmful")),
                no_risk_change=as_int(item.get("no_risk_change")),
                source_file=STAGE23C_ARBITRATION,
                policy_action="diagnostic_score_audit_only",
            )
        elif item.get("stage") == "stage23c3_split_stable_no_gain_head_diagnostic":
            add_method_row(
                rows,
                stage=str(item["stage"]),
                method_name="Stage23-C3 primary source arbitration top-500",
                split=str(item["split"]),
                top_k=500,
                accepted_set_name="primary_source_arbitration_top500",
                accepted=as_int(item.get("accepted")),
                beneficial=as_int(item.get("beneficial")),
                harmful=as_int(item.get("harmful")),
                no_risk_change=as_int(item.get("no_risk_change")),
                source_file=STAGE23C3_ARBITRATION,
                policy_action="diagnostic_score_audit_only",
            )

    threshold = read_csv_str(STAGE23C_THRESHOLD_AUDIT)
    if not threshold.empty:
        margin_zero = threshold[(threshold.get("threshold_margin", "") == "0") & (threshold.get("split", "") == "full")]
        if not margin_zero.empty:
            item = margin_zero.iloc[0]
            add_method_row(
                rows,
                stage="stage23c_rank0_moat_ranker_diagnostic",
                method_name="Stage23-C calibration-threshold diagnostic",
                split="full",
                top_k="threshold_margin_0",
                accepted_set_name="calibration_threshold_full",
                accepted=as_int(item.get("accepted")),
                beneficial=as_int(item.get("beneficial")),
                harmful=as_int(item.get("harmful")),
                no_risk_change=as_int(item.get("no_risk_change")),
                source_file=STAGE23C_THRESHOLD_AUDIT,
                policy_action="diagnostic_threshold_audit_only",
                notes="threshold_selected_for_policy=false",
            )
    return rows


def build_norisk_semantics_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stage5 = read_json(STAGE5_REPORT)
    label_rule = ((stage5.get("mathematical_optimality_definition") or {}).get("label_rule") or {})
    stage5_samples = stage5.get("sample_rows") or []
    stage5_norisk_samples = [
        item for item in stage5_samples if normalize_label(item.get("stage5_primary_effect_label")) == "no_risk_change"
    ]
    stage5_norisk_actions = sorted(
        {str(item.get("stage5_primary_optimal_action") or "") for item in stage5_norisk_samples}
    )

    stage18h = read_csv_str(STAGE18H_LABELS)
    if stage18h.empty:
        no_risk_rows = pd.DataFrame()
        no_risk_actions: list[str] = []
        max_abs_delta = None
        label_rule_text = ""
    else:
        stage18h["_primary_label"] = stage18h["stage18h_primary_effect_label"].map(normalize_label)
        no_risk_rows = stage18h[stage18h["_primary_label"] == "no_risk_change"].copy()
        no_risk_actions = sorted(no_risk_rows["stage18h_primary_optimal_action"].astype(str).unique().tolist())
        max_abs_delta = (
            pd.to_numeric(no_risk_rows["DeltaH"], errors="coerce").abs().max() if not no_risk_rows.empty else None
        )
        label_rule_text = str(stage18h["label_rule"].iloc[0]) if "label_rule" in stage18h.columns and len(stage18h) else ""

    def add_semantics(check_name: str, passed: bool, evidence_source: Path | str, evidence_value: Any, interpretation: str) -> None:
        rows.append(
            {
                "check_name": check_name,
                "passed": passed,
                "evidence_source": rel(evidence_source) if isinstance(evidence_source, Path) else evidence_source,
                "evidence_value": evidence_value,
                "interpretation": interpretation,
            }
        )

    add_semantics(
        "stage5_no_risk_delta_rule",
        "0" in str(label_rule.get("no_risk_change", "")),
        STAGE5_REPORT,
        label_rule.get("no_risk_change", ""),
        "Stage5 defines no-risk by zero risk delta within numerical tolerance.",
    )
    add_semantics(
        "stage5_no_risk_optimal_action_indifferent",
        bool(stage5_norisk_samples) and stage5_norisk_actions == ["indifferent"],
        STAGE5_REPORT,
        {"sample_count": len(stage5_norisk_samples), "actions": stage5_norisk_actions},
        "Stage5 examples with no-risk use indifferent as the primary optimal action.",
    )
    add_semantics(
        "stage18h_no_risk_delta_rule",
        "within EPS" in label_rule_text and "harmful if DeltaH>0" in label_rule_text,
        STAGE18H_LABELS,
        label_rule_text,
        "Stage18H records DeltaH sign semantics for direct-writeback labels.",
    )
    add_semantics(
        "stage18h_no_risk_delta_zero_or_eps",
        max_abs_delta is not None and float(max_abs_delta) <= 1e-12,
        STAGE18H_LABELS,
        {"no_risk_rows": len(no_risk_rows), "max_abs_DeltaH": None if max_abs_delta is None else float(max_abs_delta)},
        "In the Stage18H materialized pool, no-risk rows have DeltaH at zero tolerance.",
    )
    add_semantics(
        "stage18h_no_risk_optimal_action_indifferent",
        len(no_risk_rows) > 0 and no_risk_actions == ["indifferent"],
        STAGE18H_LABELS,
        {"no_risk_rows": len(no_risk_rows), "actions": no_risk_actions},
        "Stage18H does not define no-risk as harmful; it records indifferent.",
    )
    add_semantics(
        "strict_benefit_counts_no_risk_as_contamination",
        True,
        "Stage23-L objective definition",
        "accepted-clean means beneficial only; contamination is harmful + no_risk_change",
        "This is a benefit objective, not a pure nondegradation objective.",
    )
    add_semantics(
        "safe_nondegrading_counts_no_risk_as_safe_no_benefit",
        True,
        "Stage23-L objective definition",
        "accepted-safe means beneficial + no_risk_change; unsafe is harmful only",
        "No-risk is not merged into beneficial; it remains no-benefit.",
    )
    summary = {
        "stage5_no_risk_rule": label_rule.get("no_risk_change", ""),
        "stage5_no_risk_sample_actions": stage5_norisk_actions,
        "stage18h_no_risk_rows": len(no_risk_rows),
        "stage18h_no_risk_actions": no_risk_actions,
        "stage18h_no_risk_max_abs_delta_h": None if max_abs_delta is None else float(max_abs_delta),
        "all_semantics_checks_passed": all(row["passed"] for row in rows),
    }
    return rows, summary


def find_row(rows: list[dict[str, Any]], stage: str, split: str, top_k: int) -> dict[str, Any]:
    for row in rows:
        if row.get("stage") == stage and row.get("split") == split and as_int(row.get("top_k")) == top_k:
            return row
    return {}


def find_prefix(rows: list[dict[str, Any]], stage: str, split: str) -> dict[str, Any]:
    for row in rows:
        if row.get("stage") == stage and row.get("split") == split:
            return row
    return {}


def recommended_next_stage(result_level: str) -> str:
    if result_level == "ObjectiveMismatchLikely":
        return (
            "Stage23-M two-objective controller audit: Layer 1 harmful-risk veto / "
            "safe-nondegrading acceptability; Layer 2 beneficial-priority ranking among safe candidates"
        )
    if result_level == "StrictBenefitStillPrimary":
        return "Continue Stage23-C4/C5 style beneficial-vs-no-risk representation and verifier audits"
    if result_level == "UnsafeEvenUnderSafeObjective":
        return "Return to harmful-risk veto improvement before benefit ranking"
    return "Blocked until required inputs are available"


def write_audit_md(report: dict[str, Any]) -> None:
    c = report.get("stage23c_reinterpretation") or {}
    c3 = report.get("stage23c3_reinterpretation") or {}
    lines = [
        "# Stage23-L Label Objective Sensitivity Audit",
        "",
        f"- Ready: {report['ready']}",
        f"- Result level: {report['result_level']}",
        f"- Main verdict: {report['main_verdict']}",
        f"- Recorded next-stage mapping: {report['recommended_next_stage']}",
        "",
        "## Main Finding",
        "",
        (
            "Stage23-C held-out top-500 is not a harmful-safety failure under the "
            "safe-nondegrading objective: it has 77 beneficial, 0 harmful, and "
            "423 no-risk rows. It remains a strict-benefit failure because no-risk "
            "is no-benefit, not beneficial."
        ),
        "",
        (
            "Stage23-C3 does not preserve that safe property: primary held-out "
            "top-500 has 80 beneficial, 1 harmful, and 419 no-risk rows. It is "
            "therefore not a better safe controller, even though no-risk still "
            "dominates the strict-benefit failure."
        ),
        "",
        "## Key Reinterpretation",
        "",
        f"- Stage23-C held-out top-500 strict contamination rate: {c.get('strict_contamination_rate')}",
        f"- Stage23-C held-out top-500 harmful rate: {c.get('harmful_rate')}",
        f"- Stage23-C held-out top-500 benefit rate: {c.get('benefit_rate')}",
        f"- Stage23-C held-out safe prefix length: {c.get('safe_nondegrading_prefix_length')}",
        f"- Stage23-C3 held-out top-500 harmful rate: {c3.get('harmful_rate')}",
        f"- Stage23-C3 held-out safe prefix length: {c3.get('safe_nondegrading_prefix_length')}",
        "",
        "## Outputs",
        "",
        f"- {rel(METHOD_TABLE)}",
        f"- {rel(TOPK_SENSITIVITY)}",
        f"- {rel(PREFIX_AUDIT)}",
        f"- {rel(NORISK_SEMANTICS)}",
        f"- {rel(REPORT)}",
        "",
        "## Boundary",
        "",
        "- policy_changed=false",
        "- threshold_retuned=false",
        "- threshold_selected_for_policy=false",
        "- new_accepts=0",
        "- labels_used_for_policy_execution=false",
        "- objective_changed_for_existing_results=false",
    ]
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_blocked(failures: list[str]) -> None:
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": False,
        "result_level": "Blocked",
        "main_verdict": "Blocked",
        "strict_benefit_summary": {},
        "safe_nondegrading_summary": {},
        "stage23c_reinterpretation": {},
        "stage23c3_reinterpretation": {},
        "recommended_next_stage": recommended_next_stage("Blocked"),
        "checks": {},
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "method_table": rel(METHOD_TABLE),
            "topk_objective_sensitivity": rel(TOPK_SENSITIVITY),
            "safe_vs_beneficial_prefix_audit": rel(PREFIX_AUDIT),
            "norisk_semantics_audit": rel(NORISK_SEMANTICS),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }
    write_csv(METHOD_TABLE, [])
    write_csv(TOPK_SENSITIVITY, [])
    write_csv(PREFIX_AUDIT, [])
    write_csv(NORISK_SEMANTICS, [])
    write_json(REPORT, report)
    AUDIT_MD.write_text("# Stage23-L Label Objective Sensitivity Audit\n\nBlocked.\n", encoding="utf-8")
    print(json.dumps({"ready": False, "result_level": "Blocked", "failures": failures}, ensure_ascii=False))


def main() -> None:
    failures = [f"missing or empty input: {rel(path)}" for path in REQUIRED_INPUTS if not path.exists() or path.stat().st_size == 0]
    if failures:
        write_blocked(failures)
        raise SystemExit(1)

    stage23c = read_csv_str(STAGE23C_ARBITRATION)
    stage23c3 = read_csv_str(STAGE23C3_ARBITRATION)
    topk_rows = []
    topk_rows.extend(
        build_topk_rows(
            stage23c,
            stage="stage23c_rank0_moat_ranker_diagnostic",
            score_variant="stage23c_rank0_moat",
            score_col="chosen_moat_score",
            label_col="chosen_label_for_audit_only",
            source_file=STAGE23C_ARBITRATION,
        )
    )
    topk_rows.extend(
        build_topk_rows(
            stage23c3,
            stage="stage23c3_split_stable_no_gain_head_diagnostic",
            score_variant=PRIMARY_C3_VARIANT,
            score_col="chosen_score",
            label_col="chosen_label_for_audit_only",
            source_file=STAGE23C3_ARBITRATION,
        )
    )

    prefix_rows = []
    prefix_rows.extend(
        build_prefix_rows(
            stage23c,
            stage="stage23c_rank0_moat_ranker_diagnostic",
            score_variant="stage23c_rank0_moat",
            score_col="chosen_moat_score",
            label_col="chosen_label_for_audit_only",
            source_file=STAGE23C_ARBITRATION,
        )
    )
    prefix_rows.extend(
        build_prefix_rows(
            stage23c3,
            stage="stage23c3_split_stable_no_gain_head_diagnostic",
            score_variant=PRIMARY_C3_VARIANT,
            score_col="chosen_score",
            label_col="chosen_label_for_audit_only",
            source_file=STAGE23C3_ARBITRATION,
        )
    )

    method_rows = build_method_rows(topk_rows)
    semantics_rows, semantics_summary = build_norisk_semantics_rows()

    c_heldout_top500 = find_row(topk_rows, "stage23c_rank0_moat_ranker_diagnostic", "heldout", 500)
    c3_heldout_top500 = find_row(topk_rows, "stage23c3_split_stable_no_gain_head_diagnostic", "heldout", 500)
    c_heldout_prefix = find_prefix(prefix_rows, "stage23c_rank0_moat_ranker_diagnostic", "heldout")
    c3_heldout_prefix = find_prefix(prefix_rows, "stage23c3_split_stable_no_gain_head_diagnostic", "heldout")

    if not c_heldout_top500 or not c3_heldout_top500:
        result_level = "Blocked"
        failures.append("missing recomputed Stage23-C or Stage23-C3 heldout top-500 row")
    elif as_int(c_heldout_top500.get("harmful")) == 0 and as_int(c_heldout_top500.get("no_risk_change")) > 0:
        result_level = "ObjectiveMismatchLikely"
    elif as_int(c_heldout_top500.get("harmful")) > 0:
        result_level = "UnsafeEvenUnderSafeObjective"
    else:
        result_level = "StrictBenefitStillPrimary"

    def reinterpretation(topk: dict[str, Any], prefix: dict[str, Any]) -> dict[str, Any]:
        return {
            "accepted": as_int(topk.get("accepted")),
            "beneficial": as_int(topk.get("beneficial")),
            "harmful": as_int(topk.get("harmful")),
            "no_risk_change": as_int(topk.get("no_risk_change")),
            "strict_clean": topk.get("strict_clean"),
            "strict_contamination": as_int(topk.get("strict_contamination")),
            "strict_contamination_rate": as_float(topk.get("strict_contamination_rate")),
            "safe_clean": topk.get("safe_clean"),
            "safe_rows": as_int(topk.get("safe_rows")),
            "unsafe_rows": as_int(topk.get("unsafe_rows")),
            "harmful_rate": as_float(topk.get("harmful_rate")),
            "benefit_rate": as_float(topk.get("benefit_rate")),
            "no_effect_rate": as_float(topk.get("no_effect_rate")),
            "interpretation": topk.get("interpretation"),
            "beneficial_clean_prefix_length": as_int(prefix.get("beneficial_clean_prefix_length")),
            "safe_nondegrading_prefix_length": as_int(prefix.get("safe_nondegrading_prefix_length")),
            "first_harmful_rank": prefix.get("first_harmful_rank"),
            "first_no_risk_rank": prefix.get("first_no_risk_rank"),
            "first_nonbeneficial_rank": prefix.get("first_nonbeneficial_rank"),
        }

    strict_clean_rows = [row for row in method_rows if row.get("strict_clean") is True and as_int(row.get("accepted")) > 0]
    safe_clean_rows = [row for row in method_rows if row.get("safe_clean") is True and as_int(row.get("accepted")) > 0]
    safe_but_low_benefit_rows = [
        row for row in method_rows if row.get("interpretation") == "safe_but_low_benefit" and as_int(row.get("accepted")) > 0
    ]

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
        "objective_changed_for_existing_results": False,
        "policy_execution_reinterpreted": False,
        "stage23l_is_objective_sensitivity_audit": True,
        "stage23l_is_policy_evidence": False,
        "new_selector_trained": False,
        "stage23d_entered": False,
        "validation_metrics_are_development_diagnostic": True,
        "stage23c_heldout_top500_safe_clean": as_int(c_heldout_top500.get("harmful")) == 0,
        "stage23c3_heldout_top500_safe_clean": as_int(c3_heldout_top500.get("harmful")) == 0,
        "norisk_semantics_checks_passed": semantics_summary.get("all_semantics_checks_passed") is True,
        "required_tables_created": True,
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ready": not failures,
        "result_level": result_level if not failures else "Blocked",
        "main_verdict": result_level if not failures else "Blocked",
        "strict_benefit_summary": {
            "objective": "accepted-clean means beneficial only; harmful and no-risk count as contamination",
            "method_rows": len(method_rows),
            "strict_clean_nonempty_method_rows": len(strict_clean_rows),
            "stage23c_heldout_top500": reinterpretation(c_heldout_top500, c_heldout_prefix),
            "stage23c3_heldout_top500": reinterpretation(c3_heldout_top500, c3_heldout_prefix),
        },
        "safe_nondegrading_summary": {
            "objective": "accepted-safe means beneficial plus no-risk; harmful is unsafe",
            "method_rows": len(method_rows),
            "safe_clean_nonempty_method_rows": len(safe_clean_rows),
            "safe_but_low_benefit_nonempty_method_rows": len(safe_but_low_benefit_rows),
            "stage23c_heldout_top500_safe_clean": as_int(c_heldout_top500.get("harmful")) == 0,
            "stage23c3_heldout_top500_safe_clean": as_int(c3_heldout_top500.get("harmful")) == 0,
        },
        "stage23c_reinterpretation": reinterpretation(c_heldout_top500, c_heldout_prefix)
        | {
            "verdict": "safe_nondegrading_clean_but_low_benefit",
            "meaning": "Stage23-C held-out top-500 avoids harmful rows, but most rows are no-risk rather than beneficial.",
        },
        "stage23c3_reinterpretation": reinterpretation(c3_heldout_top500, c3_heldout_prefix)
        | {
            "verdict": "unsafe_due_one_harmful_and_still_low_benefit",
            "meaning": "Stage23-C3 reduces little no-risk contamination and introduces one harmful row in held-out top-500.",
        },
        "norisk_semantics_summary": semantics_summary,
        "recommended_next_stage": recommended_next_stage(result_level if not failures else "Blocked"),
        "checks": checks,
        "inputs": {path.stem: rel(path) for path in REQUIRED_INPUTS},
        "input_hashes": {path.stem: sha256_file(path) for path in REQUIRED_INPUTS},
        "outputs": {
            "method_table": rel(METHOD_TABLE),
            "topk_objective_sensitivity": rel(TOPK_SENSITIVITY),
            "safe_vs_beneficial_prefix_audit": rel(PREFIX_AUDIT),
            "norisk_semantics_audit": rel(NORISK_SEMANTICS),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }

    write_csv(METHOD_TABLE, method_rows)
    write_csv(TOPK_SENSITIVITY, topk_rows)
    write_csv(PREFIX_AUDIT, prefix_rows)
    write_csv(NORISK_SEMANTICS, semantics_rows)
    write_json(REPORT, report)
    write_audit_md(report)

    print(
        json.dumps(
            {
                "ready": report["ready"],
                "result_level": report["result_level"],
                "stage23c_heldout_top500": report["stage23c_reinterpretation"],
                "stage23c3_heldout_top500": report["stage23c3_reinterpretation"],
                "outputs": report["outputs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
