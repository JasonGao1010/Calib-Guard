#!/usr/bin/env python3
"""Freeze audit for the repaired Stage 9 v2 positive interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_beneficial_rescue_signal as rescue  # noqa: E402
from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_STAGE9_AUDIT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_audit.json"
DEFAULT_RESCUE_AUDIT = ROOT / "outputs" / "stage9_beneficial_rescue_signal_audit.json"
DEFAULT_SCORE_AUDIT = ROOT / "outputs" / "stage9_score_compression_observable_beneficial_audit.json"
DEFAULT_STAGE6_AUDIT = ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"
DEFAULT_STAGE7_AUDIT = ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json"
DEFAULT_STAGE8_AUDIT = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_repaired_positive_interface_freeze_audit.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--stage9-audit", type=Path, default=DEFAULT_STAGE9_AUDIT)
    parser.add_argument("--rescue-audit", type=Path, default=DEFAULT_RESCUE_AUDIT)
    parser.add_argument("--score-audit", type=Path, default=DEFAULT_SCORE_AUDIT)
    parser.add_argument("--stage6-audit", type=Path, default=DEFAULT_STAGE6_AUDIT)
    parser.add_argument("--stage7-audit", type=Path, default=DEFAULT_STAGE7_AUDIT)
    parser.add_argument("--stage8-audit", type=Path, default=DEFAULT_STAGE8_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def scan_forbidden_rows(path: Path, limit: int = 8) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    if not path.exists():
        return matches
    for line_no, row in rescue.iter_jsonl(path):
        forbidden = find_forbidden_prewriteback_keys(row)
        if forbidden:
            matches.append(
                {
                    "line": line_no,
                    "candidate_id": row.get("candidate_id"),
                    "matches": forbidden[:20],
                }
            )
            if len(matches) >= limit:
                break
    return matches


def summarize_top_region(rows: list[dict[str, Any]]) -> dict[str, Any]:
    first_harmful = next((row for row in rows if row["evaluation_effect"] == "harmful"), None)
    first_harmful_rank = int(first_harmful.get("interface_rank")) if first_harmful else None
    before_first = [
        row for row in rows
        if first_harmful_rank is not None and int(row.get("interface_rank") or 0) < first_harmful_rank
    ]
    top50 = rows[: min(50, len(rows))]
    return {
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": sum(1 for row in before_first if row["evaluation_effect"] == "beneficial"),
        "no_risk_before_first_harmful": sum(1 for row in before_first if row["evaluation_effect"] == "no_risk_change"),
        "harmful_before_first_harmful": sum(1 for row in before_first if row["evaluation_effect"] == "harmful"),
        "top50_label_counts": dict(Counter(row["evaluation_effect"] for row in top50)),
    }


def main() -> None:
    args = parse_args()
    labels = rescue.load_labels(args.labels)
    rows, load_failures, missing_labels = rescue.load_rows(args.evidence, labels)

    report = read_json(args.report)
    stage9_audit = read_json(args.stage9_audit)
    rescue_audit = read_json(args.rescue_audit)
    score_audit = read_json(args.score_audit)
    stage6_audit = read_json(args.stage6_audit)
    stage7_audit = read_json(args.stage7_audit)
    stage8_audit = read_json(args.stage8_audit)

    forbidden_rows = scan_forbidden_rows(args.evidence)
    purity_summary = (score_audit.get("diagnosis") or {}).get("positive_interface_purity_summary") or {}
    gain_saturation = (score_audit.get("diagnosis") or {}).get("gain_saturation_by_label") or {}
    observable_rows = (
        (((score_audit.get("tables") or {}).get("observable_beneficial_subset") or {}).get("rows") or {})
        .get("observable_beneficial")
        or {}
    )
    temporal_rows = (
        (((score_audit.get("tables") or {}).get("observable_beneficial_subset") or {}).get("rows") or {})
        .get("temporally_consistent_beneficial")
        or {}
    )

    freeze_checks = {
        "ordinary_evidence_report_ready": bool(report.get("ready")) and int(report.get("rows_written", 0) or 0) > 0,
        "stage9_v2_audit_ready": bool(stage9_audit.get("ready")),
        "beneficial_rescue_audit_ready": bool(rescue_audit.get("ready")),
        "positive_interface_audit_ready": bool(score_audit.get("ready")),
        "positive_interface_repair_targets_met": bool((score_audit.get("target_readiness") or {}).get("repair_targets_met")),
        "prewriteback_boundary_frozen": bool(stage6_audit.get("ready")) and bool(stage6_audit.get("frozen")),
        "semantic_region_layer_frozen": bool(stage7_audit.get("ready")) and bool(stage7_audit.get("frozen")),
        "temporal_window_layer_frozen": bool(stage8_audit.get("ready")) and bool(stage8_audit.get("frozen")),
        "no_forbidden_prewriteback_fields": not forbidden_rows,
        "joined_labels_available_for_evaluation": bool(rows) and missing_labels == 0,
        "stage10_remains_blocked": bool((score_audit.get("target_readiness") or {}).get("stage10_blocked")),
    }
    failures = list(load_failures)
    failures.extend(f"{name} failed" for name, ok in freeze_checks.items() if not ok)
    if forbidden_rows:
        failures.append("Stage 9 evidence contains forbidden pre-writeback fields")

    ready = not failures
    result = {
        "schema_version": "calibguard.stage9_repaired_positive_interface_freeze.v1",
        "ready": ready,
        "frozen": ready,
        "stage": "Stage 9 repaired positive interface freeze",
        "claim_boundary": (
            "Stage 9 v2 evidence is auditable and the repaired positive interface is frozen. "
            "This is not a Stage 10 safety-gate success claim; ordinary zero-harm beneficial retention remains low."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "report": rel(args.report),
            "labels": rel(args.labels),
            "stage9_v2_audit": rel(args.stage9_audit),
            "beneficial_rescue_audit": rel(args.rescue_audit),
            "positive_interface_audit": rel(args.score_audit),
            "stage6_boundary_audit": rel(args.stage6_audit),
            "stage7_semantic_regions_audit": rel(args.stage7_audit),
            "stage8_temporal_window_audit": rel(args.stage8_audit),
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "freeze_checks": freeze_checks,
        "forbidden_prewriteback_examples": forbidden_rows,
        "ranking_summary": summarize_top_region(rows) if rows else {},
        "positive_interface_summary": {
            "gain_saturation_by_label": gain_saturation,
            "qualified_gate_no_risk_share": purity_summary.get("qualified_gate_no_risk_share"),
            "qualified_high_beneficial_purity": purity_summary.get("qualified_high_beneficial_purity"),
            "raw_high_beneficial_purity": purity_summary.get("raw_high_beneficial_purity"),
            "strong_rescue_rows": purity_summary.get("strong_rescue_rows"),
            "observable_beneficial_count": observable_rows.get("count"),
            "temporally_consistent_beneficial_count": temporal_rows.get("count"),
            "temporally_consistent_beneficial_gain_auc": temporal_rows.get("beneficial_auc_by_Gain_v2"),
            "temporally_consistent_beneficial_interface_auc": temporal_rows.get("beneficial_auc_by_interface_score"),
        },
        "frozen_interface_contract": {
            "raw_positive_evidence": "diagnostic only",
            "qualified_positive_evidence": "post-repair positive interface, capped below strong-rescue confidence",
            "strong_rescue_evidence": "requires current-weak to candidate-strong target support transition",
            "effect_labels": "evaluation only after frozen Stage 9 evidence extraction",
        },
        "not_claimed": [
            "Stage 10 v2 policy is ready",
            "the safety gate already improves ordinary beneficial retention",
            "all R0 beneficial rows are observable from pre-writeback front-view semantic temporal evidence",
        ],
        "state_marker": "audit_longer_window_temporal_rescue_potential",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "frozen": result["frozen"],
                "first_harmful_rank": result["ranking_summary"].get("first_harmful_rank"),
                "beneficial_before_first_harmful": result["ranking_summary"].get("beneficial_before_first_harmful"),
                "state_marker": result["state_marker"],
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
