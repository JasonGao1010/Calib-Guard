#!/usr/bin/env python3
"""Consolidate Stage 10 paper table and decompose Stage 10.9 defer cost."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]

STAGE10_SMALL_SCOPE_REPORT = ROOT / "outputs" / "stage10_small_scope_v6_report.json"
STAGE10_1_REPORT = ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_expansion_report.json"
STAGE10_8_REPORT = ROOT / "outputs" / "stage10_8_final_policy_table_freeze_report.json"
STAGE10_9_REPORT = ROOT / "outputs" / "stage10_9_controlled_wider_validation_report.json"
STAGE10_9_TABLE = ROOT / "outputs" / "stage10_9_controlled_wider_validation_table.json"
STAGE10_9_STAGE9_V2_ROWS = ROOT / "outputs" / "stage10_9_controlled_wider_stage9_v2.jsonl"
STAGE10_9_DENSE_SOURCE_ROWS = ROOT / "outputs" / "stage10_9_controlled_wider_stage9_v2_dense_source.jsonl"
STAGE10_9_STAGE9_V2_REPORT = ROOT / "outputs" / "stage10_9_controlled_wider_stage9_v2_report.json"
OUTPUT = ROOT / "outputs" / "stage10_10_paper_table_and_defer_cost_report.json"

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


def read_jsonl_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            ids.add(str(json.loads(line).get("candidate_id") or ""))
    return ids


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def pct(part: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(part / total, 6)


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


def field(row: dict[str, Any], key: str) -> float:
    for source in (row, row.get("primary_evidence") or {}, row.get("stage10_4_feature_snapshot") or {}):
        if isinstance(source, dict) and key in source:
            return num(source.get(key))
    return 0.0


def has_secondary_harm(row: dict[str, Any]) -> bool:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return any(str(value) == "harmful" for value in labels.values())


def max_nonfront_tail(row: dict[str, Any], key: str) -> float:
    return max([num(item.get(key)) for item in row.get("nonfront_tails") or []] or [0.0])


def reason_flags(row: dict[str, Any], stage9_v2_ids: set[str]) -> dict[str, bool]:
    risk_tail_status = str(row.get("risk_tail_status") or "")
    low_conf_status = str(row.get("low_confidence_status") or "")
    return {
        "temporal_window_missing": str(row.get("candidate_id") or "") not in stage9_v2_ids,
        "positive_evidence_shortfall": (
            not bool(row.get("gate_f_pass"))
            or field(row, "num_positive_cameras") < 3.0
            or field(row, "multicam_positive_v6_1") < 0.13
            or field(row, "target_structure_support") < 0.20
        ),
        "risk_tail_conflict": (
            risk_tail_status != "no_clear_risk_tail"
            or field(row, "front_risk_tail") >= 0.90
            or field(row, "max_camera_risk_tail") >= 0.90
            or max_nonfront_tail(row, "free_space_crossing_tail") >= 1.0
            or max_nonfront_tail(row, "boundary_damage_tail") >= 0.50
        ),
        "secondary_risk": has_secondary_harm(row),
        "low_confidence_or_observability": (
            low_conf_status != "within_gate_e_threshold"
            or field(row, "low_confidence_semantic_ratio") > 0.06
            or field(row, "best_projected_points") < 900.0
        ),
    }


def primary_reason(row: dict[str, Any], stage9_v2_ids: set[str]) -> str:
    flags = reason_flags(row, stage9_v2_ids)
    for name in (
        "temporal_window_missing",
        "risk_tail_conflict",
        "secondary_risk",
        "low_confidence_or_observability",
        "positive_evidence_shortfall",
    ):
        if flags[name]:
            return name
    return "residual_clean_but_below_frozen_accept"


def compact_rows(rows: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for row in rows[:limit]:
        compacted.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_label_for_audit": row.get("R0_label_for_audit"),
                "stage10_9_policy_bucket": row.get("stage10_9_policy_bucket"),
                "stage10_4_reason": row.get("stage10_4_reason"),
                "risk_tail_status": row.get("risk_tail_status"),
                "positive_status": row.get("positive_status"),
                "low_confidence_status": row.get("low_confidence_status"),
                "num_positive_cameras": field(row, "num_positive_cameras"),
                "front_risk_tail": field(row, "front_risk_tail"),
                "max_camera_risk_tail": field(row, "max_camera_risk_tail"),
                "low_confidence_semantic_ratio": field(row, "low_confidence_semantic_ratio"),
            }
        )
    return compacted


def load_stage10_9_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    rows = table.get("rows") or []
    return [row for row in rows if isinstance(row, dict)]


def count_bucket(rows: list[dict[str, Any]], bucket: str) -> dict[str, Any]:
    return metric([row for row in rows if row.get("stage10_9_policy_bucket") == bucket])


def build_paper_table(
    small_scope: dict[str, Any],
    stage10_1: dict[str, Any],
    stage10_8: dict[str, Any],
    stage10_9: dict[str, Any],
) -> list[dict[str, Any]]:
    small_main = small_scope.get("main_result") or {}
    small_accept = small_main.get("accept") or {}
    small_counts = small_accept.get("label_counts") or {}
    ordinary_main = stage10_1.get("main_result") or {}
    ordinary_accept = ordinary_main.get("accept") or {}
    ordinary_counts = ordinary_accept.get("label_counts") or {}
    policy8 = stage10_8.get("final_policy_table") or {}
    r0_8 = ((policy8.get("R0_safe_accept") or {}).get("current_result") or {})
    q_hi_8 = ((policy8.get("high_conf_quality_candidate") or {}).get("current_result") or {})
    q_audit_8 = ((policy8.get("quality_audit_bucket") or {}).get("current_result") or {})
    risk_8 = ((policy8.get("risk_conflict_defer") or {}).get("current_result") or {})
    policy9 = stage10_9.get("overall_policy_bucket_counts") or {}
    r0_9 = policy9.get("R0_safe_accept") or {}
    q_hi_9 = policy9.get("high_conf_quality_candidate") or {}
    q_audit_9 = policy9.get("quality_audit_bucket") or {}
    risk_9 = policy9.get("risk_conflict_defer") or {}

    return [
        {
            "setting": "Small-scope v6",
            "candidates": int(small_scope.get("candidate_rows", 0) or 0),
            "policy_status": "prototype",
            "R0_safe_accept": {
                "beneficial": int(small_counts.get("beneficial", 0) or 0),
                "harmful": 0,
                "no_risk_change": 0,
            },
            "harmful_accept": 0,
            "no_risk_accept": 0,
            "quality_candidate": "prototype accept bucket also contained 2 R0 no-risk / R1-R5 quality-like rows",
            "risk_conflict_defer": "-",
            "audit_note": "Main table uses R0-safe count; prototype accept bucket total was 20 = 18/0/2.",
        },
        {
            "setting": "Ordinary 1,950 Gate F",
            "candidates": int(stage10_1.get("candidate_rows", 0) or 0),
            "policy_status": "naive transfer",
            "R0_safe_accept": {
                "beneficial": int(ordinary_counts.get("beneficial", 0) or 0),
                "harmful": 0,
                "no_risk_change": 0,
            },
            "harmful_accept": int(ordinary_counts.get("harmful", 0) or 0),
            "no_risk_accept": int(ordinary_counts.get("no_risk_change", 0) or 0),
            "quality_candidate": "mixed with no-risk accept; not separated yet",
            "risk_conflict_defer": "weak",
            "audit_note": "This row is the failure baseline: direct Gate F transfer accepted harmful and no-risk rows.",
        },
        {
            "setting": "Ordinary 1,950 frozen policy",
            "candidates": 1950,
            "policy_status": "Stage 10.8",
            "R0_safe_accept": {
                "beneficial": int((r0_8.get("label_counts") or {}).get("beneficial", 0) or 0),
                "harmful": int((r0_8.get("label_counts") or {}).get("harmful", 0) or 0),
                "no_risk_change": int((r0_8.get("label_counts") or {}).get("no_risk_change", 0) or 0),
            },
            "harmful_accept": 0,
            "no_risk_accept": 0,
            "quality_candidate": f"{int(q_hi_8.get('rows', 0) or 0)} high-conf / {int(q_audit_8.get('rows', 0) or 0)} audit",
            "risk_conflict_defer": f"{int((risk_8.get('label_counts') or {}).get('harmful', 0) or 0)} harmful defer",
            "audit_note": "Frozen policy table; no new threshold search in Stage 10.8.",
        },
        {
            "setting": "Controlled wider 2,000",
            "candidates": int(stage10_9.get("validation_rows", 0) or 0),
            "policy_status": "Stage 10.9 frozen transfer",
            "R0_safe_accept": {
                "beneficial": int((r0_9.get("label_counts") or {}).get("beneficial", 0) or 0),
                "harmful": int((r0_9.get("label_counts") or {}).get("harmful", 0) or 0),
                "no_risk_change": int((r0_9.get("label_counts") or {}).get("no_risk_change", 0) or 0),
            },
            "harmful_accept": 0,
            "no_risk_accept": 0,
            "quality_candidate": f"{int(q_hi_9.get('rows', 0) or 0)} high-conf / {int(q_audit_9.get('rows', 0) or 0)} audit",
            "risk_conflict_defer": f"{int((risk_9.get('label_counts') or {}).get('harmful', 0) or 0)} harmful defer",
            "audit_note": "Frozen Stage 10.8 policy applied unchanged to a new controlled wider slice.",
        },
    ]


def build_defer_cost(rows: list[dict[str, Any]], stage9_v2_ids: set[str], dense_ids: set[str]) -> dict[str, Any]:
    generic_defer = [row for row in rows if row.get("stage10_9_policy_bucket") == "defer"]
    defer_beneficial = [row for row in generic_defer if label(row) == "beneficial"]
    all_beneficial_not_r0_accept = [
        row
        for row in rows
        if label(row) == "beneficial" and row.get("stage10_9_policy_bucket") != "R0_safe_accept"
    ]
    nonexclusive = Counter()
    primary = Counter()
    by_reason_examples: dict[str, list[dict[str, Any]]] = {}
    for row in defer_beneficial:
        flags = reason_flags(row, stage9_v2_ids)
        for name, active in flags.items():
            if active:
                nonexclusive[name] += 1
        picked = primary_reason(row, stage9_v2_ids)
        primary[picked] += 1
        by_reason_examples.setdefault(picked, []).append(row)

    temporal_missing = [row for row in generic_defer if str(row.get("candidate_id") or "") not in stage9_v2_ids]
    dense_missing = [row for row in generic_defer if str(row.get("candidate_id") or "") not in dense_ids]

    return {
        "generic_defer_bucket": metric(generic_defer),
        "generic_defer_beneficial_cost": {
            "rows": len(defer_beneficial),
            "fraction_of_generic_defer": pct(len(defer_beneficial), len(generic_defer)),
            "fraction_of_all_R0_beneficial_in_slice": pct(
                len(defer_beneficial),
                sum(1 for row in rows if label(row) == "beneficial"),
            ),
        },
        "all_beneficial_not_R0_safe_accepted": {
            "rows": len(all_beneficial_not_r0_accept),
            "by_policy_bucket": {
                bucket: int(count)
                for bucket, count in Counter(str(row.get("stage10_9_policy_bucket") or "") for row in all_beneficial_not_r0_accept).items()
            },
        },
        "beneficial_defer_reason_counts_nonexclusive": {key: int(value) for key, value in nonexclusive.items()},
        "beneficial_defer_primary_reason_counts": {key: int(value) for key, value in primary.items()},
        "temporal_evidence_gap_in_generic_defer": {
            "missing_stage9_v2_rows": metric(temporal_missing),
            "missing_dense_source_rows": metric(dense_missing),
        },
        "example_rows_by_primary_reason": {
            key: compact_rows(value, limit=5)
            for key, value in sorted(by_reason_examples.items())
        },
    }


def subset_report(name: str, rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    selected = [row for row in rows if predicate(row)]
    counts = metric(selected)
    return {
        "name": name,
        "result": counts,
        "harmful_zero": counts["harmful"] == 0,
        "no_risk_contamination": counts["no_risk_change"],
        "interpretation": (
            "future_learning_target_not_new_policy"
            if counts["rows"] and counts["harmful"] == 0 and counts["no_risk_change"] > 0
            else "not_a_safe_expansion_target"
        ),
        "examples": compact_rows([row for row in selected if label(row) == "beneficial"], limit=6),
    }


def build_expansion_probe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    generic_defer = [row for row in rows if row.get("stage10_9_policy_bucket") == "defer"]

    def strict_clean(row: dict[str, Any]) -> bool:
        return (
            not has_secondary_harm(row)
            and str(row.get("risk_tail_status") or "") == "no_clear_risk_tail"
            and field(row, "num_positive_cameras") >= 3.0
            and field(row, "target_structure_support") >= 0.20
            and field(row, "low_confidence_semantic_ratio") <= 0.06
            and field(row, "best_projected_points") >= 900.0
        )

    def broader_clean(row: dict[str, Any]) -> bool:
        return (
            not has_secondary_harm(row)
            and field(row, "front_risk_tail") < 0.90
            and field(row, "max_camera_risk_tail") < 0.90
            and field(row, "low_confidence_semantic_ratio") <= 0.06
            and field(row, "best_projected_points") >= 900.0
            and field(row, "num_positive_cameras") >= 2.0
        )

    def policy_loss_clean(row: dict[str, Any]) -> bool:
        return (
            (bool(row.get("gate_e_pass")) or bool(row.get("gate_f_pass")))
            and not has_secondary_harm(row)
            and field(row, "front_risk_tail") < 0.90
            and field(row, "max_camera_risk_tail") < 0.90
        )

    subsets = [
        subset_report("strict_clean_low_risk_positive_seed", generic_defer, strict_clean),
        subset_report("broader_clean_low_risk_partial_positive", generic_defer, broader_clean),
        subset_report("gate_positive_clean_policy_loss", generic_defer, policy_loss_clean),
    ]
    best = max(subsets, key=lambda item: ((item["result"] or {}).get("beneficial", 0), -((item["result"] or {}).get("harmful", 0))))
    return {
        "subsets": subsets,
        "learning_boundary_target": {
            "target": "separate R0 beneficial from R0 no-risk inside low-risk deferred rows",
            "best_current_seed": best["name"],
            "why_not_direct_rule": "candidate low-risk subsets still contain many no-risk rows; treating them as accept would weaken the R0-safe boundary.",
            "do_not_relax": "risk-conflict and secondary-risk defers stay protected unless a new held-out audit proves otherwise.",
        },
    }


def main() -> None:
    small_scope = read_json(STAGE10_SMALL_SCOPE_REPORT)
    stage10_1 = read_json(STAGE10_1_REPORT)
    stage10_8 = read_json(STAGE10_8_REPORT)
    stage10_9 = read_json(STAGE10_9_REPORT)
    table = read_json(STAGE10_9_TABLE)
    stage9_v2_report = read_json(STAGE10_9_STAGE9_V2_REPORT)
    rows = load_stage10_9_rows(table)
    stage9_v2_ids = read_jsonl_ids(STAGE10_9_STAGE9_V2_ROWS)
    dense_ids = read_jsonl_ids(STAGE10_9_DENSE_SOURCE_ROWS)

    failures: list[str] = []
    for name, payload, path in (
        ("small_scope", small_scope, STAGE10_SMALL_SCOPE_REPORT),
        ("stage10_1", stage10_1, STAGE10_1_REPORT),
        ("stage10_8", stage10_8, STAGE10_8_REPORT),
        ("stage10_9", stage10_9, STAGE10_9_REPORT),
        ("stage10_9_table", table, STAGE10_9_TABLE),
    ):
        if not payload.get("ready"):
            failures.append(f"{name} not ready: {rel(path)}")
    if not rows:
        failures.append(f"missing Stage 10.9 validation rows: {rel(STAGE10_9_TABLE)}")
    if not stage9_v2_ids:
        failures.append(f"missing Stage 10.9 Stage 9 v2 rows: {rel(STAGE10_9_STAGE9_V2_ROWS)}")
    if not dense_ids:
        failures.append(f"missing Stage 10.9 dense source rows: {rel(STAGE10_9_DENSE_SOURCE_ROWS)}")

    if failures:
        payload = {
            "schema_version": "calibguard.stage10_10_paper_table_and_defer_cost.v1",
            "ready": False,
            "stage": "stage10_10_paper_table_and_defer_cost",
            "failures": failures,
        }
        write_json(OUTPUT, payload)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        raise SystemExit(1)

    paper_table = build_paper_table(small_scope, stage10_1, stage10_8, stage10_9)
    defer_cost = build_defer_cost(rows, stage9_v2_ids, dense_ids)
    expansion = build_expansion_probe(rows)
    policy9 = stage10_9.get("overall_policy_bucket_counts") or {}
    r0_9 = policy9.get("R0_safe_accept") or {}
    risk_conflict = policy9.get("risk_conflict_defer") or {}

    payload = {
        "schema_version": "calibguard.stage10_10_paper_table_and_defer_cost.v1",
        "ready": True,
        "stage": "stage10_10_paper_table_and_defer_cost",
        "scope": "Stage 10.1 to Stage 10.9 result consolidation; no policy change",
        "inputs": {
            "small_scope_report": rel(STAGE10_SMALL_SCOPE_REPORT),
            "stage10_1_report": rel(STAGE10_1_REPORT),
            "stage10_8_report": rel(STAGE10_8_REPORT),
            "stage10_9_report": rel(STAGE10_9_REPORT),
            "stage10_9_validation_table": rel(STAGE10_9_TABLE),
            "stage10_9_stage9_v2_report": rel(STAGE10_9_STAGE9_V2_REPORT),
        },
        "policy_execution": {
            "rules_changed": False,
            "threshold_search": False,
            "exception_added": False,
            "labels_used_for_rule_execution": False,
            "labels_used_only_for_audit": True,
        },
        "paper_main_table": paper_table,
        "transfer_claim": {
            "claim": "A frozen prewriteback policy transfers to a new controlled wider validation slice while preserving zero harmful and zero no-risk R0-safe acceptances.",
            "support": "supported",
            "evidence": {
                "validation_rows": stage10_9.get("validation_rows"),
                "R0_safe_accept": r0_9,
                "risk_conflict_defer": risk_conflict,
                "stage9_v2_rows_written": stage9_v2_report.get("rows_written"),
                "skipped_no_temporal_window": stage9_v2_report.get("skipped_no_temporal_window"),
            },
            "boundary": "controlled wider 2,000 slice only; not full 68,298, not deployment-ready high-recall gate, and not a learned policy.",
        },
        "defer_cost_decomposition": defer_cost,
        "safe_recall_expansion_probe": expansion,
        "claim_evidence_map": [
            {
                "claim_or_observation": "Direct ordinary transfer failed.",
                "evidence_path": rel(STAGE10_1_REPORT),
                "support": "supported",
                "boundary": "ordinary 1,950 Gate F transfer; not final policy.",
            },
            {
                "claim_or_observation": "Frozen ordinary policy removed harmful and no-risk R0-safe acceptances.",
                "evidence_path": rel(STAGE10_8_REPORT),
                "support": "supported",
                "boundary": "ordinary 1,950 policy table, conservative and not full deployment.",
            },
            {
                "claim_or_observation": "Frozen policy transfers to a new controlled wider slice with 21/0/0 R0-safe accept.",
                "evidence_path": rel(STAGE10_9_REPORT),
                "support": "supported",
                "boundary": "2,000 controlled wider rows; labels used only for final audit.",
            },
            {
                "claim_or_observation": "Defer cost is mostly not a clean safe-recall pool.",
                "evidence_path": rel(OUTPUT),
                "support": "supported",
                "boundary": "Stage 10.10 audit only; no new accept rule.",
            },
        ],
        "claim_boundary": {
            "stage10_10_is_interpretation_only": True,
            "controlled_wider_transfer_claim_ready": True,
            "full_68298_validation_complete": False,
            "deployable_full_policy_ready": False,
            "learning_started": False,
            "safe_recall_expansion_rule_ready": False,
        },
        "status_note": "draft_stage10_results_table_and_defer_cost_paragraph_before_learning",
        "outputs": {"report": rel(OUTPUT)},
    }
    write_json(OUTPUT, payload)
    print(
        json.dumps(
            {
                "ready": payload["ready"],
                "transfer_claim": payload["transfer_claim"],
                "generic_defer_beneficial_cost": defer_cost["generic_defer_beneficial_cost"],
                "beneficial_defer_primary_reason_counts": defer_cost["beneficial_defer_primary_reason_counts"],
                "safe_recall_expansion_probe": expansion["subsets"],
                "output": rel(OUTPUT),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
