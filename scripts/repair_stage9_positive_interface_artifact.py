#!/usr/bin/env python3
"""Repair Stage 9 v2 evidence artifacts with the qualified positive interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_target_semantic_temporal_evidence import (  # noqa: E402
    clipped01,
    decide,
    support_transition_evidence,
)


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report-output", type=Path, default=None)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def num(row: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    value: Any = row
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return float(value) if isinstance(value, (int, float)) else default


def bool_field(row: dict[str, Any], dotted: str) -> bool:
    value: Any = row
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return False
        value = value.get(key)
    return bool(value)


def temporal_counts(row: dict[str, Any]) -> tuple[int, int]:
    temporal = row.get("temporal_evidence") or {}
    gain_values = temporal.get("gain_values") or []
    hazard_values = temporal.get("hazard_values") or []
    positive = 0
    negative = 0
    for gain, hazard in zip(gain_values, hazard_values, strict=False):
        gain_value = float(gain or 0.0)
        hazard_value = float(hazard or 0.0)
        if gain_value > hazard_value + 0.018:
            positive += 1
        if hazard_value > gain_value + 0.018 or hazard_value > 0.08:
            negative += 1
    return positive, negative


def repair_row(row: dict[str, Any]) -> dict[str, Any]:
    repaired = dict(row)
    paired = dict(repaired.get("paired_projection_evidence") or {})
    temporal = dict(repaired.get("temporal_evidence") or {})
    flags = dict(repaired.get("explanation_flags") or {})
    interface = dict(repaired.get("stage10_interface") or {})

    raw_positive = num(repaired, "positive_evidence_interface.raw_positive_evidence", num(repaired, "Gain_v2"))
    paired_gain_target = float(paired.get("paired_gain_target") or 0.0)
    paired_gain_structure = float(paired.get("paired_gain_structure") or 0.0)
    paired_gain_background = float(paired.get("paired_gain_background") or 0.0)
    recovery_gain = float(paired.get("recovery_gain") or 0.0)
    damage_hazard = float(paired.get("damage_hazard") or 0.0)
    paired_hazard_target = float(paired.get("paired_hazard_target") or 0.0)
    max_local_hazard = float(paired.get("max_local_hazard") or 0.0)
    total_gain = paired_gain_target + paired_gain_structure + paired_gain_background
    target_gain_share = paired_gain_target / max(1e-9, total_gain)
    paired_delta_margin = paired_gain_target - paired_hazard_target
    recovery_delta_margin = recovery_gain - damage_hazard
    positive_frame_count, negative_frame_count = temporal_counts(repaired)
    target_region_count = num(repaired, "observability.obs_target_region_count")
    gain_sign_consistency = num(repaired, "temporal_evidence.gain_sign_consistency", 1.0)
    temporal_conflict_score = num(repaired, "temporal_evidence.temporal_conflict_score")
    center_only_gain_flag = bool_field(repaired, "temporal_evidence.center_only_gain_flag") or bool(
        flags.get("center_only_gain_flag")
    )
    weak_semantic_flag = bool(flags.get("weak_semantic_flag"))
    target_damage_flag = bool(flags.get("target_damage_flag"))

    target_region_gate = bool(target_region_count >= 3 and paired_gain_target >= 0.35)
    paired_delta_margin_gate = bool(paired_delta_margin >= 0.30 and recovery_delta_margin >= 0.38)
    temporal_consistency_gate = bool(
        positive_frame_count >= 2
        and negative_frame_count == 0
        and gain_sign_consistency >= 0.67
        and temporal_conflict_score <= 0.16
        and not center_only_gain_flag
    )
    low_local_risk_gate = bool(paired_hazard_target <= 0.25 and max_local_hazard <= 0.16 and not target_damage_flag)
    target_dominates_structure_gate = bool(target_gain_share >= 0.56 and not weak_semantic_flag)
    positive_qualification_gate_pass = bool(
        target_region_gate
        and paired_delta_margin_gate
        and temporal_consistency_gate
        and low_local_risk_gate
        and target_dominates_structure_gate
    )

    support_transition = support_transition_evidence(repaired.get("region_frame_units") or [])
    strong_rescue_gate_pass = bool(
        positive_qualification_gate_pass
        and int(support_transition["support_transition_count"]) >= 1
        and float(support_transition["support_transition_gain"]) >= 0.09
        and paired_gain_target >= 0.70
        and recovery_gain >= 0.75
    )
    strong_rescue_evidence = (
        clipped01(
            0.95
            + 0.05
            * clipped01(
                0.62 * (float(support_transition["support_transition_gain"]) / 0.30)
                + 0.20 * (paired_gain_target / 1.00)
                + 0.18 * num(repaired, "temporal_evidence.temporal_gain_consistency")
            )
        )
        if strong_rescue_gate_pass
        else 0.0
    )

    unqualified_residual = raw_positive
    if center_only_gain_flag:
        unqualified_residual *= 0.65
    if temporal_conflict_score > 0.16 or gain_sign_consistency < 0.67 or negative_frame_count > 0:
        unqualified_residual *= 0.70
    if not target_dominates_structure_gate:
        unqualified_residual *= 0.75
    if not low_local_risk_gate:
        unqualified_residual *= 0.75
    unqualified_residual = min(0.88, clipped01(unqualified_residual))
    qualified_positive = min(0.94, raw_positive) if positive_qualification_gate_pass else 0.0
    gain_v2 = max(qualified_positive, strong_rescue_evidence, unqualified_residual)
    hazard_v2 = num(repaired, "Hazard_v2")
    uncertainty_v2 = num(repaired, "Uncertainty_v2")
    stage10_interface_score = round(float(gain_v2 - hazard_v2 - 0.35 * uncertainty_v2), 6)
    reject_score = round(float(hazard_v2 + 0.35 * uncertainty_v2), 6)
    decision, reason = decide(gain_v2, hazard_v2, uncertainty_v2, int(repaired.get("token_count") or 0))

    paired.update(
        {
            "paired_delta_margin": round(float(paired_delta_margin), 6),
            "recovery_delta_margin": round(float(recovery_delta_margin), 6),
            "target_gain_share": round(float(target_gain_share), 6),
        }
    )
    temporal.update(
        {
            "positive_frame_count": int(positive_frame_count),
            "negative_frame_count": int(negative_frame_count),
        }
    )
    interface.update(
        {
            "hazard_veto_fields": ["max_local_hazard", "paired_hazard_target", "target_damage_flag"],
            "defer_fields": ["obs_score", "temporal_conflict_score", "weak_semantic_flag"],
            "accept_fields": [
                "qualified_positive_evidence",
                "paired_gain_target",
                "recovery_gain",
                "temporal_gain_consistency",
            ],
            "stage10_interface_score": stage10_interface_score,
        }
    )
    repaired.update(
        {
            "paired_projection_evidence": paired,
            "temporal_evidence": temporal,
            "positive_evidence_interface": {
                "raw_positive_evidence": round(float(raw_positive), 6),
                "qualified_positive_evidence": round(float(qualified_positive), 6),
                "strong_rescue_evidence": round(float(strong_rescue_evidence), 6),
                "unqualified_positive_residual": round(float(unqualified_residual), 6),
                "positive_qualification_gate_pass": positive_qualification_gate_pass,
                "strong_rescue_gate_pass": strong_rescue_gate_pass,
                "target_region_gate": target_region_gate,
                "paired_delta_margin_gate": paired_delta_margin_gate,
                "temporal_consistency_gate": temporal_consistency_gate,
                "low_local_risk_gate": low_local_risk_gate,
                "target_dominates_structure_gate": target_dominates_structure_gate,
                "support_transition_required_for_strong_rescue": True,
                "support_transition_evidence": support_transition,
            },
            "stage10_interface": interface,
            "Gain_v2": round(float(gain_v2), 6),
            "gain_score": round(float(gain_v2), 6),
            "accept_score": stage10_interface_score,
            "reject_score": reject_score,
            "decision": decision,
            "decision_reason": reason,
        }
    )
    return repaired


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    output = args.output or args.evidence
    report_output = args.report_output or args.report
    rows = [repair_row(row) for _, row in iter_jsonl(args.evidence)]
    write_jsonl_atomic(output, rows)

    report = {}
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    modules = list(report.get("stage9_v2_modules") or [])
    if "qualified_positive_evidence_interface" not in modules:
        modules.append("qualified_positive_evidence_interface")
    interface_fields = list(report.get("stage10_interface_fields") or [])
    for field in ["qualified_positive_evidence", "strong_rescue_evidence"]:
        if field not in interface_fields:
            interface_fields.append(field)
    report.update(
        {
            "ready": bool(rows) and not report.get("failures"),
            "rows_written": len(rows),
            "output": rel(output),
            "stage9_v2_modules": modules,
            "stage10_interface_fields": interface_fields,
            "positive_interface_repair": {
                "applied": True,
                "source_evidence": rel(args.evidence),
                "raw_positive_preserved": True,
                "qualified_gain_cap": 0.94,
                "strong_rescue_requires_current_weak_to_candidate_strong": True,
            },
            "state_marker": "audit_stage9_paired_semantic_temporal_fusion",
        }
    )
    report_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "rows_written": len(rows),
                "output": rel(output),
                "report": rel(report_output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
