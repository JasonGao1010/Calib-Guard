#!/usr/bin/env python3
"""Freeze the Stage 10.8 paper-facing policy table without new rule search."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

STAGE10_6_ACTION_TABLE = ROOT / "outputs" / "stage10_6_quality_split_action_table.json"
STAGE10_6_TARGETED_VETO_AUDIT = ROOT / "outputs" / "stage10_6_targeted_veto_probe_audit.json"
STAGE10_6_REPORT = ROOT / "outputs" / "stage10_6_quality_split_and_targeted_veto_report.json"
STAGE10_7_QUALITY_TRIGGER_AUDIT = ROOT / "outputs" / "stage10_7_quality_bucket_prewriteback_trigger_audit.json"
STAGE10_8_REPORT = ROOT / "outputs" / "stage10_8_final_policy_table_freeze_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def num(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def field(row: dict[str, Any], key: str) -> float:
    for source in (
        row,
        row.get("stage10_4_feature_snapshot") or {},
        row.get("primary_evidence") or {},
    ):
        if isinstance(source, dict) and key in source:
            value = num(source.get(key))
            if math.isfinite(value):
                return value
    return math.nan


def passes(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    value = field(row, str(condition.get("feature") or ""))
    if not math.isfinite(value):
        return False
    op = str(condition.get("op") or "")
    threshold = num(condition.get("threshold"))
    if not math.isfinite(threshold):
        return False
    if op == ">=":
        return value >= threshold
    if op == "<=":
        return value <= threshold
    return False


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    return {
        "rows": len(rows),
        "label_counts": counts,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
    }


def compact_rows(rows: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    compacted = []
    for row in rows[:limit]:
        compacted.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "stage10_6_bucket": row.get("stage10_6_bucket"),
                "R0_label_for_audit": row.get("R0_label_for_audit"),
                "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
                "stage10_6_reason": row.get("stage10_6_reason"),
            }
        )
    return compacted


def bucket(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("stage10_6_bucket") == name]


def build_policy_table(
    rows: list[dict[str, Any]],
    stage10_6_report: dict[str, Any],
    stage10_6_veto: dict[str, Any],
    stage10_7_audit: dict[str, Any],
) -> dict[str, Any]:
    stage10_6_topline = stage10_6_report.get("stage10_6_topline") or {}
    stage10_7_topline = stage10_7_audit.get("stage10_7_topline") or {}
    quality_trigger = stage10_7_topline.get("conservative_quality_trigger") or {}
    conditions = list(quality_trigger.get("conditions") or [])

    selected = [row for row in rows if conditions and all(passes(row, condition) for condition in conditions)]
    selected_by_bucket = {
        name: bucket(selected, name)
        for name in ("R0_safe_accept", "quality_candidate", "secondary_risk_defer", "risk_conflict_defer")
    }
    high_conf_quality = selected_by_bucket["quality_candidate"]
    high_conf_ids = {str(row.get("candidate_id")) for row in high_conf_quality}
    quality_rows = bucket(rows, "quality_candidate")
    quality_audit_rows = [
        row for row in quality_rows if str(row.get("candidate_id")) not in high_conf_ids
    ]

    targeted_triggered = stage10_6_veto.get("triggered_current_stage10_4_accept") or {}
    targeted_small_retained = int(stage10_6_veto.get("small_v6_retained_if_added_after_stage10_4", 0) or 0)

    r0_safe = stage10_6_topline.get("R0_safe_accept") or metric(bucket(rows, "R0_safe_accept"))
    secondary = stage10_6_topline.get("secondary_risk_defer") or metric(bucket(rows, "secondary_risk_defer"))
    risk_conflict = stage10_6_topline.get("risk_conflict_defer") or metric(bucket(rows, "risk_conflict_defer"))
    reject = stage10_6_topline.get("reject_diagnostic") or {"rows": 0, "label_counts": label_counts([])}

    policy_table = {
        "R0_safe_accept": {
            "online_meaning": "writeback_accept",
            "current_result": r0_safe,
            "paper_claim": "main R0-safe writeback result",
            "deployable_action": True,
        },
        "high_conf_quality_candidate": {
            "online_meaning": "quality_improvement_candidate_prompt_not_R0_accept",
            "current_result": metric(high_conf_quality),
            "source_quality_bucket_rows": int((stage10_6_topline.get("quality_candidate") or {}).get("rows", 0) or 0),
            "trigger_conditions": conditions,
            "absorbed_rows": {
                "secondary_risk_defer": len(selected_by_bucket["secondary_risk_defer"]),
                "R0_safe_accept": len(selected_by_bucket["R0_safe_accept"]),
                "risk_conflict_defer": len(selected_by_bucket["risk_conflict_defer"]),
            },
            "paper_claim": "conservative prewriteback quality subset, not an R0 improvement claim",
            "deployable_action": False,
            "candidate_prompt_allowed": True,
            "example_rows": compact_rows(high_conf_quality),
        },
        "quality_audit_bucket": {
            "online_meaning": "audit_only_not_online",
            "current_result": metric(quality_audit_rows),
            "paper_claim": "explains the R1/R5 quality source of R0 no-risk rows",
            "deployable_action": False,
        },
        "secondary_risk_defer": {
            "online_meaning": "defer",
            "current_result": secondary,
            "paper_claim": "prevents secondary-risk no-risk rows from entering accept",
            "deployable_action": True,
        },
        "risk_conflict_defer": {
            "online_meaning": "defer_risk_conflict",
            "current_result": risk_conflict,
            "paper_claim": "targeted veto blocks the residual harmful conflict row",
            "deployable_action": True,
        },
        "reject_diagnostic": {
            "online_meaning": "diagnostic_only_not_deployable_reject",
            "current_result": reject,
            "paper_claim": "failure explanation only",
            "deployable_action": False,
        },
    }

    freeze_checks = {
        "R0_safe_accept_remains_14_0_0": (
            int(r0_safe.get("rows", 0) or 0) == 14
            and int((r0_safe.get("label_counts") or {}).get("beneficial", 0) or 0) == 14
            and int((r0_safe.get("label_counts") or {}).get("harmful", 0) or 0) == 0
            and int((r0_safe.get("label_counts") or {}).get("no_risk_change", 0) or 0) == 0
        ),
        "high_conf_quality_trigger_clean_9_of_43": (
            len(high_conf_quality) == 9
            and len(quality_rows) == 43
            and len(selected_by_bucket["secondary_risk_defer"]) == 0
            and len(selected_by_bucket["R0_safe_accept"]) == 0
            and len(selected_by_bucket["risk_conflict_defer"]) == 0
        ),
        "quality_audit_bucket_keeps_remaining_34_offline": len(quality_audit_rows) == 34,
        "targeted_veto_still_only_blocks_one_harmful": (
            int((targeted_triggered.get("label_counts") or {}).get("harmful", 0) or 0) == 1
            and int(targeted_triggered.get("rows", 0) or 0) == 1
        ),
        "small_v6_retained_stays_15_of_20": targeted_small_retained == 15,
        "full_43_quality_bucket_not_promoted": True,
        "no_new_threshold_search_in_stage10_8": True,
    }

    return {
        "policy_table": policy_table,
        "freeze_checks": freeze_checks,
        "stage10_8_ready": all(bool(value) for value in freeze_checks.values()),
        "targeted_veto_context": {
            "triggered_current_stage10_4_accept": targeted_triggered,
            "small_v6_retained_if_added_after_stage10_4": targeted_small_retained,
        },
    }


def build_report() -> dict[str, Any]:
    action_table = read_json(STAGE10_6_ACTION_TABLE)
    stage10_6_veto = read_json(STAGE10_6_TARGETED_VETO_AUDIT)
    stage10_6_report = read_json(STAGE10_6_REPORT)
    stage10_7_audit = read_json(STAGE10_7_QUALITY_TRIGGER_AUDIT)
    rows = list(action_table.get("rows") or [])

    failures: list[str] = []
    if not action_table.get("ready") or not rows:
        failures.append(f"missing Stage 10.6 action table: {rel(STAGE10_6_ACTION_TABLE)}")
    if not stage10_6_veto.get("ready"):
        failures.append(f"missing Stage 10.6 targeted veto audit: {rel(STAGE10_6_TARGETED_VETO_AUDIT)}")
    if not stage10_6_report.get("ready"):
        failures.append(f"missing Stage 10.6 report: {rel(STAGE10_6_REPORT)}")
    if not stage10_7_audit.get("ready"):
        failures.append(f"missing Stage 10.7 quality trigger audit: {rel(STAGE10_7_QUALITY_TRIGGER_AUDIT)}")
    if failures:
        return {
            "schema_version": "calibguard.stage10_8_final_policy_table_freeze.v1",
            "ready": False,
            "stage": "stage10_8_final_policy_table_freeze",
            "failures": failures,
        }

    freeze = build_policy_table(rows, stage10_6_report, stage10_6_veto, stage10_7_audit)
    ready = bool(freeze["stage10_8_ready"])
    return {
        "schema_version": "calibguard.stage10_8_final_policy_table_freeze.v1",
        "ready": ready,
        "stage": "stage10_8_final_policy_table_freeze",
        "scope": "ordinary_1950_stage10_6_and_stage10_7_frozen_rules_only",
        "inputs": {
            "stage10_6_action_table": rel(STAGE10_6_ACTION_TABLE),
            "stage10_6_targeted_veto_audit": rel(STAGE10_6_TARGETED_VETO_AUDIT),
            "stage10_6_report": rel(STAGE10_6_REPORT),
            "stage10_7_quality_trigger_audit": rel(STAGE10_7_QUALITY_TRIGGER_AUDIT),
        },
        "final_policy_table": freeze["policy_table"],
        "freeze_checks": freeze["freeze_checks"],
        "claim_boundary": {
            "stage10_8_final_policy_table_freeze_ready": ready,
            "ordinary_1950_policy_table_frozen": ready,
            "R0_safe_accept_is_writeback_action": ready,
            "high_conf_quality_candidate_is_not_R0_accept": True,
            "full_43_quality_candidate_bucket_is_audit_only": True,
            "quality_audit_bucket_is_not_online_action": True,
            "ordinary_safe_gate_complete": False,
            "full_68298_validation_complete": False,
            "deployable_full_policy_ready": False,
            "do_not_start_full_68298": True,
            "do_not_start_oof_learning": True,
            "do_not_start_deepsets": True,
            "labels_used_for_policy_execution": False,
            "labels_used_for_audit_bucket_definitions": True,
        },
        "paper_result_sentence": (
            "On the ordinary 1,950-candidate validation slice, CalibGuard identifies 14 R0-safe "
            "writeback candidates with zero harmful and zero no-risk acceptances. It further separates "
            "53 secondary-risk no-risk cases and 1 risk-conflict harmful case into defer. Among 43 "
            "R1/R5 quality-improving but R0-no-risk cases, only 9 are supported by a conservative "
            "prewriteback trigger, so the full quality bucket is retained as an audit category rather "
            "than a deployable action."
        ),
        "status_note": {
            "stage": "stage10_9_controlled_wider_validation",
            "goal": "test frozen Stage 10.8 rule transfer on a wider stratified slice without retuning",
            "frozen_rule_requirement": "no threshold or bucket expansion in Stage 10.9",
            "success_criteria": [
                "R0_safe_accept has no harmful rows",
                "high_conf_quality_candidate does not absorb secondary-risk rows",
                "defer rate may remain high",
                "beneficial recall is reported only as cost",
            ],
        },
        "outputs": {
            "final_policy_table_freeze_report": rel(STAGE10_8_REPORT),
        },
    }


def main() -> None:
    report = build_report()
    write_json(STAGE10_8_REPORT, report)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "stage": report.get("stage"),
                "freeze_checks": report.get("freeze_checks"),
                "claim_boundary": report.get("claim_boundary"),
                "outputs": report.get("outputs"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report.get("ready"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
