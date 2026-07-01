#!/usr/bin/env python3
"""Audit Stage 9 v2 paired semantic-temporal evidence after extraction."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_SMOKE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
DEFAULT_SMOKE_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke_report.json"
DEFAULT_ORDINARY_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_ORDINARY_REPORT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_audit.json"

REQUIRED_TOP_LEVEL = {
    "candidate_id",
    "sample_token",
    "evidence_version",
    "Gain_v2",
    "Hazard_v2",
    "Uncertainty_v2",
    "observability",
    "paired_projection_evidence",
    "positive_evidence_interface",
    "semantic_risk_weighting",
    "temporal_evidence",
    "uncertainty_decomposition",
    "explanation_flags",
    "stage10_interface",
    "region_frame_units",
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-evidence", type=Path, default=DEFAULT_SMOKE_EVIDENCE)
    parser.add_argument("--smoke-report", type=Path, default=DEFAULT_SMOKE_REPORT)
    parser.add_argument("--ordinary-evidence", type=Path, default=DEFAULT_ORDINARY_EVIDENCE)
    parser.add_argument("--ordinary-report", type=Path, default=DEFAULT_ORDINARY_REPORT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        effect = str(row.get("semantic_effect_label") or row.get("stage5_primary_effect_label") or "")
        if candidate_id and effect:
            labels[candidate_id] = effect
    return labels


def score(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    return float(value) if isinstance(value, (int, float)) else 0.0


def interface_score(row: dict[str, Any]) -> float:
    interface = row.get("stage10_interface") or {}
    value = interface.get("stage10_interface_score")
    if isinstance(value, (int, float)):
        return float(value)
    return score(row, "Gain_v2") - score(row, "Hazard_v2") - 0.35 * score(row, "Uncertainty_v2")


def auc(values: list[tuple[float, bool]], *, higher_is_positive: bool = True) -> float | None:
    if not higher_is_positive:
        values = [(-value, positive) for value, positive in values]
    positives = sum(1 for _, positive in values if positive)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        return None
    values = sorted(values, key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(values):
        next_index = index + 1
        while next_index < len(values) and values[next_index][0] == values[index][0]:
            next_index += 1
        avg_rank = (rank + rank + (next_index - index) - 1) / 2.0
        rank_sum += avg_rank * sum(1 for _, positive in values[index:next_index] if positive)
        rank += next_index - index
        index = next_index
    return round((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives), 6)


def validate_evidence(path: Path, report_path: Path, labels: dict[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    from calibguard.leakage import find_forbidden_prewriteback_keys

    failures: list[str] = []
    report = read_json(report_path)
    if not path.exists():
        return {"path": rel(path), "ready": False, "rows": 0, "failures": [f"missing evidence: {rel(path)}"]}, [], [f"missing evidence: {rel(path)}"]
    if not report:
        failures.append(f"missing report: {rel(report_path)}")
    elif not report.get("ready"):
        failures.append(f"{rel(report_path)} is not ready")
    if report and report.get("evidence_version") != "stage9_paired_semantic_temporal.v2":
        failures.append(f"{rel(report_path)} has wrong evidence_version")

    rows: list[dict[str, Any]] = []
    missing_required: list[dict[str, Any]] = []
    bad_versions: list[dict[str, Any]] = []
    forbidden_rows: list[dict[str, Any]] = []
    weak_units = 0
    total_units = 0
    complete_window_rows = 0
    for line_no, row in iter_jsonl(path):
        rows.append(row)
        missing = sorted(REQUIRED_TOP_LEVEL - set(row))
        if missing and len(missing_required) < 8:
            missing_required.append({"line": line_no, "missing": missing})
        if row.get("evidence_version") != "stage9_paired_semantic_temporal.v2" and len(bad_versions) < 8:
            bad_versions.append({"line": line_no, "evidence_version": row.get("evidence_version")})
        matches = find_forbidden_prewriteback_keys(row)
        if matches and len(forbidden_rows) < 8:
            forbidden_rows.append({"line": line_no, "candidate_id": row.get("candidate_id"), "matches": matches[:20]})
        if (row.get("token_summary") or {}).get("complete_window") is True:
            complete_window_rows += 1
        for unit in row.get("region_frame_units") or []:
            if not isinstance(unit, dict):
                continue
            total_units += 1
            if unit.get("risk_group") == "weak":
                weak_units += 1

    expected = int(report.get("rows_written", 0) or 0)
    if expected and expected != len(rows):
        failures.append(f"{rel(path)} row count differs from report: {len(rows)} != {expected}")
    if missing_required:
        failures.append(f"{rel(path)} rows miss required v2 fields")
    if bad_versions:
        failures.append(f"{rel(path)} has non-v2 rows")
    if forbidden_rows:
        failures.append(f"{rel(path)} contains forbidden pre-writeback fields")
    if total_units <= 0:
        failures.append(f"{rel(path)} has no region-frame units")

    joined = []
    missing_labels = 0
    for row in rows:
        effect = labels.get(str(row.get("candidate_id") or ""))
        if not effect:
            missing_labels += 1
            continue
        item = dict(row)
        item["evaluation_effect"] = effect
        joined.append(item)

    summary = {
        "path": rel(path),
        "report": rel(report_path),
        "ready": not failures,
        "rows": len(rows),
        "report_rows": expected,
        "joined_evaluation_rows": len(joined),
        "missing_evaluation_labels": missing_labels,
        "complete_window_rows": complete_window_rows,
        "region_frame_units": total_units,
        "weak_region_frame_unit_fraction": round(weak_units / max(1, total_units), 6),
        "missing_required_examples": missing_required,
        "bad_version_examples": bad_versions,
        "forbidden_row_examples": forbidden_rows,
        "failures": failures,
    }
    return summary, joined, failures


def zero_harm_upper_bound(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=interface_score, reverse=True)
    beneficial = 0
    accepted = 0
    first_harmful_rank = None
    for rank, row in enumerate(ranked, start=1):
        if row["evaluation_effect"] == "harmful":
            first_harmful_rank = rank
            break
        accepted += 1
        if row["evaluation_effect"] == "beneficial":
            beneficial += 1
    total_beneficial = sum(1 for row in rows if row["evaluation_effect"] == "beneficial")
    return {
        "accepted_before_first_harmful": accepted,
        "beneficial_before_first_harmful": beneficial,
        "beneficial_retention_before_first_harmful": round(beneficial / max(1, total_beneficial), 6),
        "first_harmful_rank": first_harmful_rank,
    }


def separability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter(row["evaluation_effect"] for row in rows)
    harmful_values = [(score(row, "Hazard_v2"), row["evaluation_effect"] == "harmful") for row in rows]
    beneficial_values = [(score(row, "Gain_v2"), row["evaluation_effect"] == "beneficial") for row in rows]
    accept_values = [(interface_score(row), row["evaluation_effect"] == "beneficial") for row in rows]
    ranked_accept = sorted(rows, key=interface_score, reverse=True)
    top50 = ranked_accept[: min(50, len(ranked_accept))]
    harmful_rows = [row for row in rows if row["evaluation_effect"] == "harmful"]
    hazard_capture = sum(
        1
        for row in harmful_rows
        if score(row, "Hazard_v2") >= 0.20
        or score(row, "Uncertainty_v2") >= 0.45
        or (row.get("explanation_flags") or {}).get("target_damage_flag") is True
    )
    no_risk_rows = [row for row in rows if row["evaluation_effect"] == "no_risk_change"]
    no_risk_high_accept = sum(1 for row in no_risk_rows if interface_score(row) > 0.0)
    return {
        "rows": len(rows),
        "effect_counts": dict(labels),
        "harmful_vs_others_auc_by_Hazard_v2": auc(harmful_values),
        "beneficial_vs_others_auc_by_Gain_v2": auc(beneficial_values),
        "beneficial_vs_others_auc_by_stage10_interface_score": auc(accept_values),
        "zero_harm_beneficial_upper_bound": zero_harm_upper_bound(rows),
        "top50_harmful": sum(1 for row in top50 if row["evaluation_effect"] == "harmful"),
        "top50_beneficial": sum(1 for row in top50 if row["evaluation_effect"] == "beneficial"),
        "harmful_captured_by_hazard_or_uncertainty": hazard_capture,
        "harmful_capture_fraction": round(hazard_capture / max(1, len(harmful_rows)), 6),
        "no_risk_high_accept_score_count": no_risk_high_accept,
        "no_risk_high_accept_score_fraction": round(no_risk_high_accept / max(1, len(no_risk_rows)), 6),
    }


def ablation_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def ablated_score(row: dict[str, Any], mode: str) -> float:
        paired = row.get("paired_projection_evidence") or {}
        semantic = row.get("semantic_risk_weighting") or {}
        temporal = row.get("temporal_evidence") or {}
        obs = row.get("observability") or {}
        uncertainty = row.get("uncertainty_decomposition") or {}
        target_gain = float(paired.get("paired_gain_target") or 0.0)
        structure_gain = float(paired.get("paired_gain_structure") or 0.0)
        target_hazard = float(paired.get("paired_hazard_target") or 0.0)
        max_hazard = float(paired.get("max_local_hazard") or 0.0)
        temporal_gain = float(temporal.get("temporal_gain_consistency") or 0.0)
        temporal_conflict = float(temporal.get("temporal_conflict_score") or 0.0)
        obs_score = float(obs.get("obs_score") or 0.0)
        uncert = sum(float(uncertainty.get(key) or 0.0) for key in uncertainty) / max(1, len(uncertainty))
        if mode == "no_observability":
            obs_score = 1.0
        elif mode == "no_paired_comparison":
            target_gain = max(target_gain, structure_gain)
            target_hazard = 0.0
        elif mode == "no_target_weighting":
            target_gain = structure_gain = (target_gain + structure_gain) / 2.0
            target_hazard = max_hazard * 0.5
        elif mode == "no_max_local_hazard":
            max_hazard = target_hazard * 0.5
        elif mode == "no_temporal_consistency":
            temporal_gain = 0.5
            temporal_conflict = 0.0
        elif mode == "no_uncertainty_decomposition":
            uncert = score(row, "Uncertainty_v2") * 0.5
        return (target_gain + 0.45 * structure_gain) * (0.55 + 0.45 * temporal_gain) * (0.55 + 0.45 * obs_score) - max(max_hazard, target_hazard) - 0.35 * uncert - 0.25 * temporal_conflict

    modes = [
        "full_v2",
        "no_observability",
        "no_paired_comparison",
        "no_target_weighting",
        "no_max_local_hazard",
        "no_temporal_consistency",
        "no_uncertainty_decomposition",
    ]
    table = []
    for mode in modes:
        values = [
            (interface_score(row) if mode == "full_v2" else ablated_score(row, mode), row["evaluation_effect"] == "beneficial")
            for row in rows
        ]
        harmful_values = [
            (-(interface_score(row) if mode == "full_v2" else ablated_score(row, mode)), row["evaluation_effect"] == "harmful")
            for row in rows
        ]
        table.append(
            {
                "version": mode,
                "beneficial_auc_by_accept_score": auc(values),
                "harmful_auc_by_negative_accept_score": auc(harmful_values),
            }
        )
    return table


def main() -> None:
    args = parse_args()
    labels = load_labels(args.labels)
    smoke_summary, smoke_rows, smoke_failures = validate_evidence(args.smoke_evidence, args.smoke_report, labels)
    ordinary_summary, ordinary_rows, ordinary_failures = validate_evidence(args.ordinary_evidence, args.ordinary_report, labels)
    failures = [*smoke_failures, *ordinary_failures]
    if not smoke_rows:
        failures.append("smoke evidence has no joined evaluation rows")
    if not ordinary_rows:
        failures.append("ordinary evidence has no joined evaluation rows")

    smoke_sep = separability(smoke_rows) if smoke_rows else {}
    ordinary_sep = separability(ordinary_rows) if ordinary_rows else {}
    ordinary_zero_harm_beneficial = int(
        ((ordinary_sep.get("zero_harm_beneficial_upper_bound") or {}).get("beneficial_before_first_harmful") or 0)
    )
    high_target_met = ordinary_zero_harm_beneficial > 4
    result = {
        "schema_version": "calibguard.stage9_paired_semantic_temporal_fusion_audit.v1",
        "ready": not failures,
        "stage": "Stage 9 v2 paired semantic-temporal evidence fusion",
        "claim_boundary": (
            "Stage 9 evidence files are pre-writeback only. Stage 5 labels are joined only inside this audit "
            "to measure separability and are not written back into evidence rows."
        ),
        "evidence_version": "stage9_paired_semantic_temporal.v2",
        "smoke_evidence": smoke_summary,
        "ordinary_evidence": ordinary_summary,
        "feature_separability_table": {
            "smoke": smoke_sep,
            "ordinary_2048": ordinary_sep,
        },
        "target_assessment": {
            "stage9_v2_evidence_package_built": not failures,
            "ordinary_zero_harm_beneficial_target": "greater_than_legacy_4",
            "ordinary_zero_harm_beneficial_observed": ordinary_zero_harm_beneficial,
            "high_target_met": bool(high_target_met),
            "interpretation": (
                "Stage 9 v2 evidence packaging is complete, but ordinary beneficial rescue is not yet improved "
                "under zero-harm sorting. Treat this as a rebuilt evidence package, not a claim-ready Stage 10 result."
            ),
        },
        "ablation_table": {
            "smoke": ablation_table(smoke_rows) if smoke_rows else [],
            "ordinary_2048": ablation_table(ordinary_rows) if ordinary_rows else [],
        },
        "stage10_interface": [
            "reject_or_defer on max_local_hazard, paired_hazard_target, target_damage_flag",
            "defer on low obs_score, high temporal_conflict_score, weak_semantic_flag",
            "accept only with paired_gain_target, recovery_gain, temporal_gain_consistency, and low Hazard_v2",
        ],
        "not_claimed": [
            "Stage 9 v2 is a final Stage 10 policy",
            "evaluation labels are pre-writeback inputs",
            "structure-only gain is enough for accept",
        ],
        "state_marker": (
            "repair_stage9_v2_beneficial_rescue_before_stage10"
            if not failures and not high_target_met
            else "tune_stage10_on_stage9_v2_evidence"
            if not failures
            else "repair_stage9_v2_evidence"
        ),
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
