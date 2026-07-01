#!/usr/bin/env python3
"""Audit 3/5/7-frame Stage 9 temporal accumulation potential."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_beneficial_rescue_signal as rescue  # noqa: E402


DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_longer_window_temporal_accumulation_audit.json"


@dataclass(frozen=True)
class WindowInput:
    name: str
    radius: int
    evidence: Path
    report: Path


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--window3-evidence", type=Path, default=ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl")
    parser.add_argument("--window3-report", type=Path, default=ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json")
    parser.add_argument("--window5-evidence", type=Path, default=ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w5.jsonl")
    parser.add_argument("--window5-report", type=Path, default=ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w5_report.json")
    parser.add_argument("--window7-evidence", type=Path, default=ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w7.jsonl")
    parser.add_argument("--window7-report", type=Path, default=ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_w7_report.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_window_rows(item: WindowInput, labels: dict[str, str]) -> tuple[list[dict[str, Any]], list[str], int]:
    if not item.evidence.exists():
        return [], [f"missing evidence: {rel(item.evidence)}"], 0
    rows, failures, missing = rescue.load_rows(item.evidence, labels)
    for row in rows:
        row["window_name"] = item.name
        row["window_radius"] = item.radius
        row["window_size"] = 2 * item.radius + 1
    return rows, failures, missing


def nested(row: dict[str, Any], dotted: str, default: Any = 0.0) -> Any:
    return rescue.nested(row, dotted, default)


def num(row: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    return rescue.num(row, dotted, default)


def label_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("evaluation_effect") or "unknown") for row in rows))


def support_transition_units(row: dict[str, Any]) -> list[dict[str, Any]]:
    support = nested(row, "positive_evidence_interface.support_transition_evidence", {})
    units = support.get("support_transition_units") if isinstance(support, dict) else None
    return [unit for unit in units or [] if isinstance(unit, dict)]


def recovery_frame_count(row: dict[str, Any]) -> int:
    offsets = {int(unit.get("frame_offset") or 0) for unit in support_transition_units(row)}
    return len(offsets)


def frame_direction_counts(row: dict[str, Any]) -> dict[str, Any]:
    gains = nested(row, "temporal_evidence.gain_values", [])
    hazards = nested(row, "temporal_evidence.hazard_values", [])
    gain_values = [float(value or 0.0) for value in gains or []]
    hazard_values = [float(value or 0.0) for value in hazards or []]
    positive = 0
    negative = 0
    conflict = 0
    for gain, hazard in zip(gain_values, hazard_values, strict=False):
        is_positive = gain > hazard + 0.018
        is_negative = hazard > gain + 0.018 or hazard > 0.08
        positive += int(is_positive)
        negative += int(is_negative)
        conflict += int(is_positive and is_negative)
    window_size = int(row.get("window_size") or len(gain_values) or 1)
    return {
        "positive_frame_count": positive,
        "negative_frame_count": negative,
        "same_direction_gain_count": positive,
        "recovery_frame_count": recovery_frame_count(row),
        "conflict_frame_count": conflict,
        "temporal_support_ratio": round(positive / max(1, window_size), 6),
    }


def directional_temporal_positive(row: dict[str, Any]) -> bool:
    counts = frame_direction_counts(row)
    window_size = int(row.get("window_size") or 1)
    min_positive = max(2, math.ceil(window_size * 0.50))
    return bool(
        counts["same_direction_gain_count"] >= min_positive
        and counts["negative_frame_count"] == 0
        and counts["conflict_frame_count"] == 0
        and num(row, "temporal_evidence.gain_sign_consistency", 1.0) >= 0.67
        and num(row, "temporal_evidence.temporal_conflict_score") <= 0.16
        and not bool(nested(row, "temporal_evidence.center_only_gain_flag", False))
    )


def recovery_only_positive_gate(row: dict[str, Any]) -> bool:
    counts = frame_direction_counts(row)
    support = nested(row, "positive_evidence_interface.support_transition_evidence", {})
    support_gain = float((support or {}).get("support_transition_gain") or 0.0) if isinstance(support, dict) else 0.0
    return bool(
        directional_temporal_positive(row)
        and counts["recovery_frame_count"] >= 1
        and support_gain >= 0.09
        and num(row, "paired_projection_evidence.paired_delta_margin") >= 0.30
        and num(row, "paired_projection_evidence.recovery_delta_margin") >= 0.38
        and num(row, "paired_projection_evidence.paired_hazard_target") <= 0.25
        and num(row, "paired_projection_evidence.max_local_hazard") <= 0.16
        and not bool(nested(row, "explanation_flags.target_damage_flag", False))
    )


def existing_qualified_gate(row: dict[str, Any]) -> bool:
    return bool(nested(row, "positive_evidence_interface.positive_qualification_gate_pass", False))


def existing_strong_rescue_gate(row: dict[str, Any]) -> bool:
    return bool(nested(row, "positive_evidence_interface.strong_rescue_gate_pass", False))


def first_harmful_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=rescue.interface_score, reverse=True)
    first_harmful_rank = None
    before: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked, start=1):
        if row["evaluation_effect"] == "harmful":
            first_harmful_rank = rank
            break
        before.append(row)
    return {
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": sum(1 for row in before if row["evaluation_effect"] == "beneficial"),
        "no_risk_before_first_harmful": sum(1 for row in before if row["evaluation_effect"] == "no_risk_change"),
        "accepted_before_first_harmful": len(before),
        "top50_label_counts": label_counts(ranked[: min(50, len(ranked))]),
    }


def summarize_gate(name: str, rows: list[dict[str, Any]], predicate) -> dict[str, Any]:
    selected = [row for row in rows if predicate(row)]
    counts = Counter(row["evaluation_effect"] for row in selected)
    total = len(selected)
    beneficial = int(counts.get("beneficial", 0))
    harmful = int(counts.get("harmful", 0))
    no_risk = int(counts.get("no_risk_change", 0))
    return {
        "name": name,
        "qualified_positive_total": total,
        "beneficial": beneficial,
        "harmful": harmful,
        "no_risk": no_risk,
        "beneficial_purity": round(beneficial / max(1, total), 6),
        "harmful_share": round(harmful / max(1, total), 6),
        "no_risk_share": round(no_risk / max(1, total), 6),
    }


def summarize_window(item: WindowInput, rows: list[dict[str, Any]], report: dict[str, Any]) -> dict[str, Any]:
    temporal_positive = [row for row in rows if directional_temporal_positive(row)]
    temporal_counts = Counter(row["evaluation_effect"] for row in temporal_positive)
    first_harmful = first_harmful_summary(rows)
    return {
        "window": item.name,
        "window_radius": item.radius,
        "window_size": 2 * item.radius + 1,
        "report_ready": bool(report.get("ready")),
        "rows_written": int(report.get("rows_written", 0) or 0),
        "rows_joined": len(rows),
        "missing_label_rows": int(report.get("rows_written", 0) or 0) - len(rows),
        "skipped_no_temporal_window": int(report.get("skipped_no_temporal_window", 0) or 0),
        "effect_counts": label_counts(rows),
        "temporally_consistent_beneficial": int(temporal_counts.get("beneficial", 0)),
        "temporally_consistent_harmful": int(temporal_counts.get("harmful", 0)),
        "temporally_consistent_no_risk": int(temporal_counts.get("no_risk_change", 0)),
        **first_harmful,
        "existing_qualified_positive": summarize_gate("existing qualified positive interface", rows, existing_qualified_gate),
        "recovery_only_positive": summarize_gate("recovery-only temporal positive gate", rows, recovery_only_positive_gate),
        "existing_strong_rescue": summarize_gate("existing strong rescue gate", rows, existing_strong_rescue_gate),
    }


def summarize_common_subset(windows: list[WindowInput], by_window: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    id_sets = [
        {str(row.get("candidate_id") or "") for row in by_window[item.name]}
        for item in windows
        if by_window.get(item.name)
    ]
    common_ids = set.intersection(*id_sets) if id_sets else set()
    rows_by_window: dict[str, list[dict[str, Any]]] = {}
    table = []
    for item in windows:
        rows = [row for row in by_window.get(item.name, []) if str(row.get("candidate_id") or "") in common_ids]
        rows_by_window[item.name] = rows
        temporal_positive = [row for row in rows if directional_temporal_positive(row)]
        temporal_counts = Counter(row["evaluation_effect"] for row in temporal_positive)
        gate = summarize_gate("recovery-only temporal positive gate", rows, recovery_only_positive_gate)
        first = first_harmful_summary(rows) if rows else {}
        table.append(
            {
                "window": item.name,
                "rows_joined": len(rows),
                "temporally_consistent_beneficial": int(temporal_counts.get("beneficial", 0)),
                "temporally_consistent_harmful": int(temporal_counts.get("harmful", 0)),
                "first_harmful_rank": first.get("first_harmful_rank"),
                "beneficial_before_first_harmful": first.get("beneficial_before_first_harmful", 0),
                "no_risk_before_first_harmful": first.get("no_risk_before_first_harmful", 0),
                "recovery_only_positive_total": gate["qualified_positive_total"],
                "recovery_only_positive_beneficial": gate["beneficial"],
                "recovery_only_positive_harmful": gate["harmful"],
                "recovery_only_positive_no_risk": gate["no_risk"],
                "recovery_only_positive_beneficial_purity": gate["beneficial_purity"],
            }
        )
    return {
        "common_candidate_count": len(common_ids),
        "table": table,
    }


def compact_upper_bound_row(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "window": summary["window"],
        "temporally_consistent_beneficial": summary["temporally_consistent_beneficial"],
        "temporally_consistent_harmful": summary["temporally_consistent_harmful"],
        "first_harmful_rank": summary["first_harmful_rank"],
        "beneficial_before_first_harmful": summary["beneficial_before_first_harmful"],
        "no_risk_before_first_harmful": summary["no_risk_before_first_harmful"],
    }


def compact_gate_row(summary: dict[str, Any]) -> dict[str, Any]:
    gate = summary["recovery_only_positive"]
    return {
        "window": summary["window"],
        "qualified_positive_total": gate["qualified_positive_total"],
        "beneficial": gate["beneficial"],
        "harmful": gate["harmful"],
        "no_risk": gate["no_risk"],
        "beneficial_purity": gate["beneficial_purity"],
    }


def main() -> None:
    args = parse_args()
    labels = rescue.load_labels(args.labels)
    windows = [
        WindowInput("3-frame", 1, args.window3_evidence, args.window3_report),
        WindowInput("5-frame", 2, args.window5_evidence, args.window5_report),
        WindowInput("7-frame", 3, args.window7_evidence, args.window7_report),
    ]

    failures: list[str] = []
    reports: dict[str, dict[str, Any]] = {}
    rows_by_window: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    missing_label_rows: dict[str, int] = {}
    for item in windows:
        report = read_json(item.report)
        reports[item.name] = report
        rows, window_failures, missing = load_window_rows(item, labels)
        rows_by_window[item.name] = rows
        missing_label_rows[item.name] = missing
        failures.extend(f"{item.name}: {failure}" for failure in window_failures)
        if not report.get("ready"):
            failures.append(f"{item.name}: report is not ready: {rel(item.report)}")
        if int(report.get("window_radius", item.radius) or 0) != item.radius:
            failures.append(f"{item.name}: report window radius does not match expected radius {item.radius}")
        if not rows:
            failures.append(f"{item.name}: no joined rows")
        summaries.append(summarize_window(item, rows, report))

    table = [compact_upper_bound_row(summary) for summary in summaries]
    gate_table = [compact_gate_row(summary) for summary in summaries]
    common_subset = summarize_common_subset(windows, rows_by_window)
    baseline = summaries[0] if summaries else {}
    final = summaries[-1] if summaries else {}
    effective = bool(
        final
        and baseline
        and final.get("beneficial_before_first_harmful", 0) >= max(5, baseline.get("beneficial_before_first_harmful", 0) + 4)
        and final.get("temporally_consistent_beneficial", 0) > baseline.get("temporally_consistent_beneficial", 0)
        and final.get("temporally_consistent_harmful", 0) <= baseline.get("temporally_consistent_harmful", 0) + 2
        and final.get("recovery_only_positive", {}).get("harmful", 0) == 0
    )
    ready = not failures
    result = {
        "schema_version": "calibguard.stage9_longer_window_temporal_accumulation.v1",
        "ready": ready,
        "stage": "Stage 9 longer-window temporal accumulation audit",
        "claim_boundary": (
            "Evaluation-only diagnosis over frozen Stage 9 v2 evidence generated with legal pre-writeback inputs. "
            "Stage 5 labels are joined only after evidence extraction. This audit does not create a Stage 10 policy."
        ),
        "inputs": {
            "labels": rel(args.labels),
            "windows": {
                item.name: {
                    "evidence": rel(item.evidence),
                    "report": rel(item.report),
                    "radius": item.radius,
                    "frames": 2 * item.radius + 1,
                }
                for item in windows
            },
        },
        "definitions": {
            "temporally_consistent": "same-direction candidate-over-current improvement across enough frames, no negative frame, low temporal conflict",
            "recovery_only_positive_gate": "temporally consistent positive evidence plus current-weak to candidate-strong target support transition and low local hazard",
            "common_subset": "candidate ids present in all three windows, used to separate longer-window signal from population shift",
        },
        "window_summaries": summaries,
        "temporal_accumulation_upper_bound_table": table,
        "recovery_only_qualified_positive_table": gate_table,
        "common_candidate_subset": common_subset,
        "effectiveness_judgment": {
            "longer_window_rescue_effective": effective,
            "criteria": {
                "beneficial_before_first_harmful_target": "7-frame >= max(5, 3-frame + 4)",
                "temporally_consistent_beneficial_must_increase": True,
                "temporally_consistent_harmful_allowed_increase": "<= 2",
                "recovery_only_gate_harmful": 0,
            },
            "interpretation": (
                "Longer-window defer accumulation is promising only if it increases beneficial support before the first harmful "
                "without letting harmful or stable no-risk rows dominate the recovery-only positive gate."
            ),
        },
        "state_marker": (
            "promote_to_defer_aware_temporal_evidence_accumulation"
            if effective
            else "constrain_to_conservative_risk_screening_after_longer_window_negative"
        ),
        "missing_label_rows": missing_label_rows,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "upper_bound_table": table,
                "recovery_only_positive_table": gate_table,
                "longer_window_rescue_effective": effective,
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
