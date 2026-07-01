#!/usr/bin/env python3
"""Audit Stage 9 v2 evidence alignment against Stage 5 R0-R5 labels."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_beneficial_rescue_signal as rescue  # noqa: E402
import audit_stage9_score_compression_and_observable_beneficial as score_audit  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_RESCUE_AUDIT = ROOT / "outputs" / "stage9_beneficial_rescue_signal_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_rwise_evidence_alignment_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_NAMES = {
    "R0": "nuScenes official class and distance uniform missed-GT risk",
    "R1": "NDS-style recall plus confidence-quality proxy",
    "R2": "strict-localization weighted risk",
    "R3": "VRU-safety weighted risk",
    "R4": "false-positive pressure risk proxy",
    "R5": "matched-score confidence-quality risk",
}

EVIDENCE_HEADS = [
    {
        "name": "Gain_v2",
        "path": "Gain_v2",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "overall positive writeback evidence; is checked against the main missed-GT risk.",
    },
    {
        "name": "raw_positive_evidence",
        "path": "positive_evidence_interface.raw_positive_evidence",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "pre-qualification positive evidence; useful for diagnosing saturation, not for final acceptance.",
    },
    {
        "name": "qualified_positive_evidence",
        "path": "positive_evidence_interface.qualified_positive_evidence",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "target-region, temporal and local-risk qualified positive evidence.",
    },
    {
        "name": "strong_rescue_evidence",
        "path": "positive_evidence_interface.strong_rescue_evidence",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "current-weak to candidate-strong target support transition; expected to align with missed-GT rescue.",
    },
    {
        "name": "target_core_coverage_gain",
        "path": "paired_projection_evidence.paired_gain_target",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "target-area support gain; most naturally explains missed target support.",
    },
    {
        "name": "target_recovery_gain",
        "path": "paired_projection_evidence.recovery_gain",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "candidate recovery over current support; expected to help target rescue.",
    },
    {
        "name": "strict_alignment_gain",
        "path": "paired_projection_evidence.alignment_gain",
        "target_label": "beneficial",
        "expected_risks": ["R2"],
        "theory": "projection alignment evidence; is checked against localization-sensitive risk.",
    },
    {
        "name": "paired_delta_margin",
        "path": "paired_projection_evidence.paired_delta_margin",
        "target_label": "beneficial",
        "expected_risks": ["R2"],
        "theory": "candidate-current projection margin; more localization-like than pure missed-GT rescue.",
    },
    {
        "name": "temporal_gain_consistency",
        "path": "temporal_evidence.temporal_gain_consistency",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R1", "R2", "R3", "R5"],
        "theory": "reliability evidence; it stabilizes useful signals rather than define a new primary label.",
    },
    {
        "name": "stage10_interface_score",
        "path": "stage10_interface.stage10_interface_score",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R3"],
        "theory": "post-evidence interface score used only for audit ranking here.",
    },
    {
        "name": "Hazard_v2",
        "path": "Hazard_v2",
        "target_label": "harmful",
        "expected_risks": ["R0", "R3", "R4"],
        "theory": "overall writeback hazard; exposes harmful rows across main and safety-biased risks.",
    },
    {
        "name": "target_hazard",
        "path": "paired_projection_evidence.paired_hazard_target",
        "target_label": "harmful",
        "expected_risks": ["R0", "R3"],
        "theory": "damage to target regions; expected to align with missed-GT or VRU risk.",
    },
    {
        "name": "damage_hazard",
        "path": "paired_projection_evidence.damage_hazard",
        "target_label": "harmful",
        "expected_risks": ["R0", "R3"],
        "theory": "candidate damage over current support; expected to align with target-support harm.",
    },
    {
        "name": "false_positive_pressure_proxy",
        "path": "paired_projection_evidence.max_local_hazard",
        "target_label": "harmful",
        "expected_risks": ["R4"],
        "theory": "local hazard pressure; most directly checked against the false-positive pressure proxy.",
    },
    {
        "name": "structure_only_gain",
        "path": "paired_projection_evidence.paired_gain_structure",
        "target_label": "beneficial",
        "expected_risks": ["R2"],
        "theory": "structure support may help geometry, but is not treated as direct R0 missed-GT rescue.",
    },
    {
        "name": "observability_score",
        "path": "observability.obs_score",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R1", "R2", "R3", "R5"],
        "theory": "observability is a reliability condition; high AUC would mean labels are partly visibility-driven.",
    },
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--rescue-audit", type=Path, default=DEFAULT_RESCUE_AUDIT)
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


def risk_sort_key(risk_id: str) -> tuple[int, str]:
    if len(risk_id) > 1 and risk_id[0] == "R" and risk_id[1:].isdigit():
        return int(risk_id[1:]), risk_id
    return 999, risk_id


def risk_id_from_key(key: str) -> str:
    return key.split("_", 1)[0]


def label_counter(rows: list[dict[str, Any]], risk_id: str) -> Counter[str]:
    return Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)


def load_risk_labels(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str], int]:
    labels: dict[str, dict[str, Any]] = {}
    risk_keys: dict[str, str] = {}
    row_count = 0
    for _, row in iter_jsonl(path):
        row_count += 1
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        risk_map = row.get("risk_optimal_labels") or {}
        labels_by_id: dict[str, str] = {}
        deltas_by_id: dict[str, float] = {}
        for risk_key, payload in risk_map.items():
            if not isinstance(payload, dict):
                continue
            risk_id = risk_id_from_key(str(risk_key))
            risk_keys.setdefault(risk_id, str(risk_key))
            label = str(payload.get("label") or "")
            if label:
                labels_by_id[risk_id] = label
            delta = payload.get("risk_delta")
            if isinstance(delta, (int, float)):
                deltas_by_id[risk_id] = float(delta)
        primary = str(row.get("semantic_effect_label") or row.get("stage5_primary_effect_label") or "")
        if primary:
            labels_by_id.setdefault("R0", primary)
        labels[candidate_id] = {
            "sample_token": row.get("sample_token"),
            "labels_by_id": labels_by_id,
            "deltas_by_id": deltas_by_id,
        }
    return labels, risk_keys, row_count


def load_rows(evidence: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing_labels = 0
    if not evidence.exists():
        return [], [f"missing evidence: {rel(evidence)}"], 0
    for line_no, row in iter_jsonl(evidence):
        if row.get("evidence_version") != "stage9_paired_semantic_temporal.v2" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v2 evidence_version")
        candidate_id = str(row.get("candidate_id") or "")
        label_info = risk_labels.get(candidate_id)
        if not label_info:
            missing_labels += 1
            continue
        item = dict(row)
        item["risk_labels_by_id"] = dict(label_info["labels_by_id"])
        item["risk_deltas_by_id"] = dict(label_info["deltas_by_id"])
        item["evaluation_effect"] = item["risk_labels_by_id"].get("R0")
        rows.append(item)
    ranked = sorted(rows, key=rescue.interface_score, reverse=True)
    for rank, row in enumerate(ranked, start=1):
        row["interface_rank"] = rank
        row["interface_score"] = round(rescue.interface_score(row), 6)
    return ranked, failures, missing_labels


def auc(values: list[tuple[float, bool]], *, higher_is_positive: bool = True) -> float | None:
    if not higher_is_positive:
        values = [(-value, positive) for value, positive in values]
    positives = sum(1 for _, positive in values if positive)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(values, key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(ordered):
        next_index = index + 1
        while next_index < len(ordered) and ordered[next_index][0] == ordered[index][0]:
            next_index += 1
        avg_rank = (rank + rank + (next_index - index) - 1) / 2.0
        rank_sum += avg_rank * sum(1 for _, positive in ordered[index:next_index] if positive)
        rank += next_index - index
        index = next_index
    return round((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives), 6)


def head_value(row: dict[str, Any], path: str) -> float:
    if path == "stage10_interface.stage10_interface_score":
        return rescue.interface_score(row)
    value = rescue.nested(row, path, 0.0)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def evidence_head_alignment(rows: list[dict[str, Any]], risk_ids: list[str]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for spec in EVIDENCE_HEADS:
        path = str(spec["path"])
        target_label = str(spec["target_label"])
        expected = list(spec["expected_risks"])
        auc_by_risk: dict[str, float | None] = {}
        support_by_risk: dict[str, dict[str, int]] = {}
        for risk_id in risk_ids:
            values: list[tuple[float, bool]] = []
            label_counts: Counter[str] = Counter()
            for row in rows:
                label = str((row.get("risk_labels_by_id") or {}).get(risk_id) or "")
                if label not in LABELS:
                    continue
                label_counts[label] += 1
                values.append((head_value(row, path), label == target_label))
            auc_by_risk[risk_id] = auc(values)
            support_by_risk[risk_id] = {
                "rows": sum(label_counts.values()),
                "target_label_rows": int(label_counts.get(target_label, 0)),
                "other_rows": sum(label_counts.values()) - int(label_counts.get(target_label, 0)),
            }
        available = [(risk_id, value) for risk_id, value in auc_by_risk.items() if value is not None]
        best_risk, best_auc = max(available, key=lambda item: item[1]) if available else (None, None)
        r0_auc = auc_by_risk.get("R0")
        expected_best_auc = max(
            (auc_by_risk.get(risk_id) for risk_id in expected if auc_by_risk.get(risk_id) is not None),
            default=None,
        )
        table.append(
            {
                "head": spec["name"],
                "path": path,
                "target_label": target_label,
                "expected_risks": expected,
                "theory": spec["theory"],
                "auc_by_risk": auc_by_risk,
                "support_by_risk": support_by_risk,
                "best_risk": best_risk,
                "best_auc": best_auc,
                "R0_auc": r0_auc,
                "best_expected_risk_auc": expected_best_auc,
                "best_matches_theory": None if best_risk is None else best_risk in expected,
                "best_minus_R0_auc": (
                    None if best_auc is None or r0_auc is None else round(float(best_auc) - float(r0_auc), 6)
                ),
            }
        )
    return table


def summarize_examples(rows: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in sorted(rows, key=rescue.interface_score, reverse=True)[:limit]:
        other_beneficial = [
            risk_id
            for risk_id, label in sorted((row.get("risk_labels_by_id") or {}).items(), key=lambda item: risk_sort_key(item[0]))
            if risk_id != "R0" and label == "beneficial"
        ]
        examples.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "interface_rank": row.get("interface_rank"),
                "interface_score": round(rescue.interface_score(row), 6),
                "R0_label": (row.get("risk_labels_by_id") or {}).get("R0"),
                "other_beneficial_risks": other_beneficial,
                "Gain_v2": round(rescue.num(row, "Gain_v2"), 6),
                "Hazard_v2": round(rescue.num(row, "Hazard_v2"), 6),
                "qualified_positive_evidence": round(
                    rescue.num(row, "positive_evidence_interface.qualified_positive_evidence"), 6
                ),
                "target_gain": round(rescue.num(row, "paired_projection_evidence.paired_gain_target"), 6),
                "recovery_gain": round(rescue.num(row, "paired_projection_evidence.recovery_gain"), 6),
            }
        )
    return examples


def transition_table(
    rows: list[dict[str, Any]],
    risk_ids: list[str],
    buckets: dict[str, Callable[[dict[str, Any]], bool]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    secondary_risks = [risk_id for risk_id in risk_ids if risk_id != "R0"]
    for bucket_name, predicate in buckets.items():
        bucket_rows = [row for row in rows if predicate(row)]
        r0_counts = label_counter(bucket_rows, "R0")
        r0_groups: dict[str, Any] = {}
        for r0_label in LABELS:
            group = [row for row in bucket_rows if (row.get("risk_labels_by_id") or {}).get("R0") == r0_label]
            per_risk: dict[str, Any] = {}
            for risk_id in risk_ids:
                counts = label_counter(group, risk_id)
                total = sum(counts.values())
                per_risk[risk_id] = {
                    "label_counts": {label: int(counts.get(label, 0)) for label in LABELS},
                    "beneficial_fraction": round(int(counts.get("beneficial", 0)) / max(1, total), 6),
                    "harmful_fraction": round(int(counts.get("harmful", 0)) / max(1, total), 6),
                }
            any_other_beneficial = [
                row
                for row in group
                if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in secondary_risks)
            ]
            any_other_harmful = [
                row
                for row in group
                if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in secondary_risks)
            ]
            r0_groups[r0_label] = {
                "rows": len(group),
                "per_risk": per_risk,
                "any_R1_R5_beneficial_rows": len(any_other_beneficial),
                "any_R1_R5_beneficial_fraction": round(len(any_other_beneficial) / max(1, len(group)), 6),
                "any_R1_R5_harmful_rows": len(any_other_harmful),
                "any_R1_R5_harmful_fraction": round(len(any_other_harmful) / max(1, len(group)), 6),
                "examples_R0_to_other_beneficial": summarize_examples(any_other_beneficial, limit=6),
            }
        result[bucket_name] = {
            "rows": len(bucket_rows),
            "R0_label_counts": {label: int(r0_counts.get(label, 0)) for label in LABELS},
            "R0_groups": r0_groups,
        }
    return result


def build_buckets(rows: list[dict[str, Any]], rescue_audit: dict[str, Any]) -> tuple[dict[str, Callable[[dict[str, Any]], bool]], dict[str, Any]]:
    thresholds = score_audit.build_thresholds(rows, rescue_audit)

    def raw_positive_high(row: dict[str, Any]) -> bool:
        value = rescue.nested(row, "positive_evidence_interface.raw_positive_evidence", None)
        raw_positive = float(value) if isinstance(value, (int, float)) else rescue.num(row, "Gain_v2")
        return raw_positive >= 0.95

    def qualified_gate(row: dict[str, Any]) -> bool:
        return bool(rescue.nested(row, "positive_evidence_interface.positive_qualification_gate_pass", False))

    def qualified_high(row: dict[str, Any]) -> bool:
        return (
            rescue.num(row, "positive_evidence_interface.qualified_positive_evidence") >= 0.90
            and rescue.interface_score(row) >= 0.80
        )

    def strong_rescue(row: dict[str, Any]) -> bool:
        return (
            rescue.num(row, "positive_evidence_interface.strong_rescue_evidence") >= 0.95
            or bool(rescue.nested(row, "positive_evidence_interface.strong_rescue_gate_pass", False))
        )

    def temporal_consistent_positive(row: dict[str, Any]) -> bool:
        return (
            rescue.num(row, "temporal_evidence.temporal_gain_consistency") >= 0.67
            and rescue.num(row, "temporal_evidence.gain_sign_consistency", 1.0) >= 0.67
            and rescue.num(row, "temporal_evidence.temporal_conflict_score")
            < float(thresholds["observable_temporal_conflict_max"])
        )

    buckets: dict[str, Callable[[dict[str, Any]], bool]] = {
        "observable_positive_candidate": lambda row: score_audit.observable_positive_candidate_flag(row, thresholds),
        "raw_positive_evidence_ge_0_95": raw_positive_high,
        "qualified_positive_gate_pass": qualified_gate,
        "qualified_high_confidence_positive_interface": qualified_high,
        "strong_rescue_evidence_ge_0_95": strong_rescue,
        "temporally_consistent_positive_evidence": temporal_consistent_positive,
    }
    return buckets, thresholds


def label_disagreement(rows: list[dict[str, Any]], risk_ids: list[str]) -> dict[str, Any]:
    r0_no_risk = [row for row in rows if (row.get("risk_labels_by_id") or {}).get("R0") == "no_risk_change"]
    secondary = [risk_id for risk_id in risk_ids if risk_id != "R0"]
    no_risk_to_beneficial = [
        row
        for row in r0_no_risk
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial" for risk_id in secondary)
    ]
    no_risk_to_harmful = [
        row
        for row in r0_no_risk
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in secondary)
    ]
    pairwise: dict[str, Any] = {}
    for risk_id in secondary:
        table: dict[str, dict[str, int]] = {}
        for r0_label in LABELS:
            group = [row for row in rows if (row.get("risk_labels_by_id") or {}).get("R0") == r0_label]
            counts = label_counter(group, risk_id)
            table[r0_label] = {label: int(counts.get(label, 0)) for label in LABELS}
        pairwise[f"R0_to_{risk_id}"] = table
    return {
        "rows": len(rows),
        "R0_label_counts": {label: int(label_counter(rows, "R0").get(label, 0)) for label in LABELS},
        "pairwise_transition_counts": pairwise,
        "R0_no_risk_rows": len(r0_no_risk),
        "R0_no_risk_any_R1_R5_beneficial_rows": len(no_risk_to_beneficial),
        "R0_no_risk_any_R1_R5_beneficial_fraction": round(len(no_risk_to_beneficial) / max(1, len(r0_no_risk)), 6),
        "R0_no_risk_any_R1_R5_harmful_rows": len(no_risk_to_harmful),
        "R0_no_risk_any_R1_R5_harmful_fraction": round(len(no_risk_to_harmful) / max(1, len(r0_no_risk)), 6),
    }


def alignment_diagnosis(
    head_table: list[dict[str, Any]],
    transitions: dict[str, Any],
    overall_disagreement: dict[str, Any],
) -> dict[str, Any]:
    expected_matches = [row for row in head_table if row.get("best_matches_theory") is True]
    r0_underestimated = [
        row
        for row in head_table
        if row.get("target_label") == "beneficial"
        and row.get("best_risk") not in {None, "R0"}
        and isinstance(row.get("best_minus_R0_auc"), (int, float))
        and float(row["best_minus_R0_auc"]) >= 0.05
    ]
    observable = transitions.get("observable_positive_candidate") or {}
    r0_no_risk = ((observable.get("R0_groups") or {}).get("no_risk_change") or {})
    observable_no_risk_other_beneficial_fraction = float(
        r0_no_risk.get("any_R1_R5_beneficial_fraction") or 0.0
    )
    overall_no_risk_other_beneficial_fraction = float(
        overall_disagreement.get("R0_no_risk_any_R1_R5_beneficial_fraction") or 0.0
    )
    label_objective_mismatch = observable_no_risk_other_beneficial_fraction >= 0.10
    return {
        "expected_best_risk_matches": len(expected_matches),
        "audited_evidence_heads": len(head_table),
        "beneficial_heads_with_best_R_not_R0_and_auc_gap_ge_0_05": [row["head"] for row in r0_underestimated],
        "observable_positive_R0_no_risk_any_R1_R5_beneficial_fraction": round(
            observable_no_risk_other_beneficial_fraction, 6
        ),
        "overall_R0_no_risk_any_R1_R5_beneficial_fraction": round(overall_no_risk_other_beneficial_fraction, 6),
        "label_objective_mismatch_present_in_positive_interface": label_objective_mismatch,
        "judgment": (
            "R0 remains the primary safety label, but some Stage 9 positive-interface no-risk rows become beneficial "
            "under other R views; treat this as evidence-label alignment diagnosis, not as a replacement main metric."
            if label_objective_mismatch
            else "R-wise transition does not by itself rescue the Stage 9 positive interface; keep the conservative R0 boundary."
        ),
        "state_marker": "interpret_rwise_alignment_before_stage10_or_paper_boundary",
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    risk_labels, risk_keys, label_row_count = load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_rows(args.evidence, risk_labels)
    failures.extend(row_failures)
    risk_ids = sorted(risk_keys, key=risk_sort_key)
    missing_risks = [risk_id for risk_id in ["R0", "R1", "R2", "R3", "R4", "R5"] if risk_id not in risk_ids]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if not rows:
        failures.append("no Stage 9 rows joined with Stage 5 labels")
    rescue_audit = read_json(args.rescue_audit)
    buckets, thresholds = build_buckets(rows, rescue_audit) if rows else ({}, {})
    head_table = evidence_head_alignment(rows, risk_ids) if rows else []
    transitions = transition_table(rows, risk_ids, buckets) if rows else {}
    overall_disagreement = label_disagreement(rows, risk_ids) if rows else {}
    diagnosis = alignment_diagnosis(head_table, transitions, overall_disagreement) if rows else {}
    ready = bool(rows) and not failures

    result = {
        "schema_version": "calibguard.stage9_rwise_evidence_alignment_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v2 R-wise evidence-label alignment audit",
        "claim_boundary": (
            "Evaluation-only diagnosis. R0 remains the primary safety/reporting risk. R1-R5 are used only to test "
            "whether different Stage 9 evidence heads align with different risk semantics after evidence extraction."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "labels": rel(args.labels),
            "rescue_audit": rel(args.rescue_audit),
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "stage5_label_rows": label_row_count,
        "risk_definitions": {
            risk_id: {
                "key": risk_keys.get(risk_id),
                "meaning": RISK_NAMES.get(risk_id, "unknown"),
            }
            for risk_id in risk_ids
        },
        "R0_effect_counts": {label: int(label_counter(rows, "R0").get(label, 0)) for label in LABELS},
        "tables": {
            "evidence_head_alignment": head_table,
            "positive_interface_label_transition": transitions,
            "overall_R0_to_R1_R5_label_disagreement": overall_disagreement,
        },
        "thresholds_reused_from_score_compression_audit": {
            key: value
            for key, value in thresholds.items()
            if key
            in {
                "observable_target_gain_min",
                "observable_recovery_gain_min",
                "observable_obs_score_min",
                "observable_temporal_conflict_max",
                "observable_max_local_hazard_max",
                "observable_target_hazard_max",
            }
        },
        "diagnosis": diagnosis,
        "state_marker": diagnosis.get("state_marker") or "interpret_rwise_alignment_before_stage10_or_paper_boundary",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": result["rows_joined"],
                "label_objective_mismatch_present": diagnosis.get(
                    "label_objective_mismatch_present_in_positive_interface"
                ),
                "observable_positive_R0_no_risk_any_R1_R5_beneficial_fraction": diagnosis.get(
                    "observable_positive_R0_no_risk_any_R1_R5_beneficial_fraction"
                ),
                "state_marker": result["state_marker"],
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
