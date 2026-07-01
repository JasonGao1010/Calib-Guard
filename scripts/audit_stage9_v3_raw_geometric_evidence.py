#!/usr/bin/env python3
"""Audit Stage 9 v3.1 raw geometric evidence against R0-R5 labels.

Labels are joined only for evaluation after the raw pre-writeback evidence dump
has been generated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_FEASIBILITY_AUDIT = ROOT / "outputs" / "stage9_v3_r_aware_geometric_evidence_feasibility_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
TARGETS = {
    "R0_beneficial_auc": 0.65,
    "beneficial_before_first_harmful": 5,
    "strong_raw_gate_min_beneficial": 5,
    "strong_raw_gate_max_harmful": 1,
    "strong_raw_gate_max_no_risk_fraction": 0.80,
    "stable_positive_min_rows": 1,
}

HEAD_SPECS = [
    {
        "name": "raw_positive_score",
        "path": "raw_scores.raw_positive_score",
        "family": "raw_positive",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2", "R3"],
        "meaning": "combined raw depth, cluster, target support, pixel-shift and temporal positive evidence.",
    },
    {
        "name": "raw_r0_safe_margin",
        "path": "raw_scores.raw_r0_safe_margin",
        "family": "raw_positive",
        "target_label": "beneficial",
        "expected_risks": ["R0"],
        "meaning": "raw positive score after hazard and uncertainty penalties.",
    },
    {
        "name": "perturbation_stable_positive_score",
        "path": "raw_scores.perturbation_stable_positive_score",
        "family": "perturbation_stability",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R1", "R2", "R5"],
        "meaning": "raw positive evidence that survives the candidate-neighborhood stress audit.",
    },
    {
        "name": "positive_stability_radius",
        "path": "perturbation_stability.positive_stability_radius",
        "family": "perturbation_stability",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R1", "R2", "R5"],
        "meaning": "fraction of fixed local stress scenarios that keep a positive raw margin.",
    },
    {
        "name": "target_support_delta_score",
        "path": "cluster_evidence.target_support_delta_score",
        "family": "cluster_support",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2", "R3"],
        "meaning": "candidate increases target LiDAR support over current.",
    },
    {
        "name": "connected_support_ratio",
        "path": "cluster_evidence.connected_support_ratio",
        "family": "cluster_support",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2"],
        "meaning": "LiDAR support is locally clustered rather than orphaned.",
    },
    {
        "name": "depth_boundary_alignment_score",
        "path": "depth_evidence.depth_boundary_alignment_score",
        "family": "depth",
        "target_label": "beneficial",
        "expected_risks": ["R0", "R2"],
        "meaning": "depth quality and boundary support align with target or structure evidence.",
    },
    {
        "name": "pixel_shift_pressure",
        "path": "pixel_shift_evidence.pixel_shift_pressure",
        "family": "pixel_shift",
        "target_label": "harmful",
        "expected_risks": ["R0", "R2", "R4"],
        "meaning": "large or boundary-crossing current-to-candidate pixel displacement.",
    },
    {
        "name": "free_space_pressure",
        "path": "free_space_evidence.free_space_pressure",
        "family": "free_space",
        "target_label": "harmful",
        "expected_risks": ["R4", "R0"],
        "meaning": "candidate-only pressure into low-value or free-space regions.",
    },
    {
        "name": "raw_hazard_score",
        "path": "raw_scores.raw_hazard_score",
        "family": "raw_hazard",
        "target_label": "harmful",
        "expected_risks": ["R0", "R3", "R4"],
        "meaning": "combined raw free-space, shift, target-loss, and temporal hazard evidence.",
    },
    {
        "name": "hazard_sensitivity",
        "path": "perturbation_stability.hazard_sensitivity",
        "family": "perturbation_stability",
        "target_label": "harmful",
        "expected_risks": ["R0", "R4"],
        "meaning": "maximum hazard increase under local stress scenarios.",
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
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--feasibility-audit", type=Path, default=DEFAULT_FEASIBILITY_AUDIT)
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


def nested(payload: dict[str, Any], dotted: str, default: Any = None) -> Any:
    value: Any = payload
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return default if value is None else value


def value_at(row: dict[str, Any], path: str) -> float:
    value = nested(row, path, 0.0)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value) if isinstance(value, (int, float)) else 0.0


def load_rows(
    evidence: Path,
    risk_labels: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing_labels = 0
    if not evidence.exists():
        return [], [f"missing evidence: {rel(evidence)}"], 0
    for line_no, row in iter_jsonl(evidence):
        if row.get("evidence_version") != "stage9_v3_raw_geometric.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v3 raw evidence_version")
        candidate_id = str(row.get("candidate_id") or "")
        label_info = risk_labels.get(candidate_id)
        if not label_info:
            missing_labels += 1
            continue
        item = dict(row)
        item["risk_labels_by_id"] = dict(label_info["labels_by_id"])
        item["risk_deltas_by_id"] = dict(label_info["deltas_by_id"])
        rows.append(item)
    return rows, failures, missing_labels


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def alignment_table(rows: list[dict[str, Any]], risk_ids: list[str]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for spec in HEAD_SPECS:
        path = str(spec["path"])
        target_label = str(spec["target_label"])
        auc_by_risk: dict[str, float | None] = {}
        support_by_risk: dict[str, dict[str, int]] = {}
        for risk_id in risk_ids:
            values: list[tuple[float, bool]] = []
            counts: Counter[str] = Counter()
            for row in rows:
                label = str((row.get("risk_labels_by_id") or {}).get(risk_id) or "")
                if label not in LABELS:
                    continue
                counts[label] += 1
                values.append((value_at(row, path), label == target_label))
            auc_by_risk[risk_id] = rwise.auc(values)
            support_by_risk[risk_id] = {
                "rows": sum(counts.values()),
                "target_label_rows": int(counts.get(target_label, 0)),
                "other_rows": sum(counts.values()) - int(counts.get(target_label, 0)),
            }
        available = [(risk_id, value) for risk_id, value in auc_by_risk.items() if value is not None]
        best_risk, best_auc = max(available, key=lambda item: item[1]) if available else (None, None)
        table.append(
            {
                "head": spec["name"],
                "path": path,
                "family": spec["family"],
                "target_label": target_label,
                "expected_risks": list(spec["expected_risks"]),
                "meaning": spec["meaning"],
                "auc_by_risk": auc_by_risk,
                "support_by_risk": support_by_risk,
                "best_risk": best_risk,
                "best_auc": best_auc,
                "R0_auc": auc_by_risk.get("R0"),
                "best_matches_theory": None if best_risk is None else best_risk in set(spec["expected_risks"]),
            }
        )
    return table


def raware_matrix(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    families = sorted({str(row["family"]) for row in table})
    matrix: list[dict[str, Any]] = []
    for family in families:
        members = [row for row in table if row["family"] == family]
        beneficial = [row for row in members if row["target_label"] == "beneficial"]
        harmful = [row for row in members if row["target_label"] == "harmful"]
        item: dict[str, Any] = {"evidence_family": family}
        for risk_id in ["R0", "R1", "R2", "R3", "R4", "R5"]:
            item[f"{risk_id}_beneficial_auc"] = max(
                (row["auc_by_risk"].get(risk_id) for row in beneficial if row["auc_by_risk"].get(risk_id) is not None),
                default=None,
            )
            item[f"{risk_id}_harmful_auc"] = max(
                (row["auc_by_risk"].get(risk_id) for row in harmful if row["auc_by_risk"].get(risk_id) is not None),
                default=None,
            )
        matrix.append(item)
    return matrix


def ranking_summary(rows: list[dict[str, Any]], score_path: str) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: value_at(row, score_path), reverse=True)
    first_harmful_rank: int | None = None
    beneficial_before = 0
    no_risk_before = 0
    for rank, row in enumerate(ranked, start=1):
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label == "harmful":
            first_harmful_rank = rank
            break
        if label == "beneficial":
            beneficial_before += 1
        if label == "no_risk_change":
            no_risk_before += 1
    top50 = Counter(str((row.get("risk_labels_by_id") or {}).get("R0") or "") for row in ranked[:50])
    examples = [
        {
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_label": (row.get("risk_labels_by_id") or {}).get("R0"),
            "score": round(value_at(row, score_path), 6),
            "raw_positive_score": value_at(row, "raw_scores.raw_positive_score"),
            "raw_hazard_score": value_at(row, "raw_scores.raw_hazard_score"),
            "positive_stability_radius": value_at(row, "perturbation_stability.positive_stability_radius"),
            "hazard_sensitivity": value_at(row, "perturbation_stability.hazard_sensitivity"),
        }
        for row in ranked[:8]
    ]
    return {
        "score_path": score_path,
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top50_label_counts": {label: int(top50.get(label, 0)) for label in LABELS},
        "top_examples": examples,
    }


def strong_raw_gate(row: dict[str, Any]) -> bool:
    return (
        value_at(row, "raw_scores.raw_r0_safe_margin") >= 0.12
        and value_at(row, "raw_scores.raw_positive_score") >= 0.34
        and value_at(row, "perturbation_stability.positive_stability_radius") >= 0.50
        and value_at(row, "raw_scores.raw_hazard_score") <= 0.20
        and value_at(row, "free_space_evidence.free_space_pressure") <= 0.18
        and value_at(row, "raw_scores.raw_uncertainty_score") <= 0.46
    )


def gate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gate_rows = [row for row in rows if strong_raw_gate(row)]
    counts = label_counts(gate_rows)
    total = sum(counts.values())
    no_risk_fraction = counts.get("no_risk_change", 0) / max(1, total)
    no_risk_rows = [
        row for row in gate_rows if (row.get("risk_labels_by_id") or {}).get("R0") == "no_risk_change"
    ]
    secondary_harmful = [
        row
        for row in no_risk_rows
        if any((row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful" for risk_id in ["R1", "R2", "R3", "R4", "R5"])
    ]
    return {
        "gate_rows": len(gate_rows),
        "R0_label_counts": counts,
        "R0_no_risk_fraction": round(no_risk_fraction, 6),
        "R0_no_risk_any_R1_R5_harmful_rows": len(secondary_harmful),
        "R0_no_risk_any_R1_R5_harmful_fraction": round(len(secondary_harmful) / max(1, len(no_risk_rows)), 6),
    }


def target_readiness(
    table: list[dict[str, Any]],
    rankings: dict[str, dict[str, Any]],
    gate: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    positive_heads = [row for row in table if row["target_label"] == "beneficial"]
    best_auc = max((float(row.get("R0_auc") or 0.0) for row in positive_heads), default=0.0)
    best_head = next(
        (
            row["head"]
            for row in sorted(positive_heads, key=lambda item: float(item.get("R0_auc") or 0.0), reverse=True)
        ),
        None,
    )
    best_zero_harm = max(
        (int(payload.get("beneficial_before_first_harmful") or 0) for payload in rankings.values()),
        default=0,
    )
    stable_positive_rows = [
        row
        for row in rows
        if value_at(row, "perturbation_stability.positive_stability_radius") >= 0.50
        and value_at(row, "raw_scores.raw_r0_safe_margin") > 0.0
    ]
    stable_counts = label_counts(stable_positive_rows)
    gate_counts = gate.get("R0_label_counts") or {}
    gate_total = sum(int(value) for value in gate_counts.values())
    auc_target_met = best_auc >= TARGETS["R0_beneficial_auc"]
    zero_harm_target_met = best_zero_harm >= TARGETS["beneficial_before_first_harmful"]
    gate_target_met = (
        int(gate_counts.get("beneficial", 0)) >= TARGETS["strong_raw_gate_min_beneficial"]
        and int(gate_counts.get("harmful", 0)) <= TARGETS["strong_raw_gate_max_harmful"]
        and float(gate.get("R0_no_risk_fraction") or 0.0) <= TARGETS["strong_raw_gate_max_no_risk_fraction"]
        and gate_total > 0
    )
    stable_target_met = sum(stable_counts.values()) >= TARGETS["stable_positive_min_rows"] and int(
        stable_counts.get("harmful", 0)
    ) <= TARGETS["strong_raw_gate_max_harmful"]
    stage10_unblocked = auc_target_met and zero_harm_target_met and gate_target_met and stable_target_met
    if stage10_unblocked:
        judgment = "Stage 9 v3.1 raw geometric evidence meets the minimum gates; a bounded Stage 10 policy can be attempted."
        state_marker = "build_stage10_v3_raw_geometric_candidate_policy"
    else:
        judgment = (
            "Stage 9 v3.1 raw evidence is generated and auditable, but it has not yet opened a clean ordinary "
            "zero-harm beneficial accept region. Stage 10 remains blocked."
        )
        state_marker = "inspect_raw_geometric_positive_clusters_before_true_extrinsic_resampling"
    return {
        "targets": TARGETS,
        "best_raw_or_stability_R0_beneficial_auc": round(best_auc, 6),
        "best_raw_or_stability_head": best_head,
        "best_zero_harm_beneficial_before_first_harmful": best_zero_harm,
        "strong_raw_gate_label_counts": gate_counts,
        "stable_positive_label_counts": stable_counts,
        "auc_target_met": auc_target_met,
        "zero_harm_target_met": zero_harm_target_met,
        "strong_raw_gate_target_met": gate_target_met,
        "stable_positive_target_met": stable_target_met,
        "stage10_unblocked": stage10_unblocked,
        "judgment": judgment,
        "state_marker": state_marker,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    report = read_json(args.report)
    if not report.get("ready"):
        failures.append(f"raw evidence report is not ready: {rel(args.report)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_rows(args.evidence, risk_labels)
    failures.extend(row_failures)
    risk_ids = sorted(risk_keys, key=rwise.risk_sort_key)
    if not rows:
        failures.append("no raw geometric rows joined with Stage 5 labels")
    if any(risk_id not in risk_ids for risk_id in ["R0", "R1", "R2", "R3", "R4", "R5"]):
        failures.append("missing one or more R0-R5 Stage 5 risk labels")

    table = alignment_table(rows, risk_ids) if rows else []
    rankings = {
        "raw_positive_score": ranking_summary(rows, "raw_scores.raw_positive_score"),
        "raw_r0_safe_margin": ranking_summary(rows, "raw_scores.raw_r0_safe_margin"),
        "perturbation_stable_positive_score": ranking_summary(
            rows, "raw_scores.perturbation_stable_positive_score"
        ),
    } if rows else {}
    gate = gate_summary(rows) if rows else {}
    readiness = target_readiness(table, rankings, gate, rows) if rows else {}
    feasibility = read_json(args.feasibility_audit)
    ready = bool(rows) and not failures
    result = {
        "schema_version": "calibguard.stage9_v3_raw_geometric_evidence_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v3.1 Raw Geometric Evidence Extraction and Perturbation Stability Audit",
        "claim_boundary": (
            "Raw evidence is generated before labels. Stage 5 R0-R5 labels are joined here only for evaluation. "
            "The perturbation stability values are fixed raw-field candidate-neighborhood stress tests, not "
            "extrinsic optimization and not downstream detector rescoring."
        ),
        "inputs": {
            "raw_evidence": rel(args.evidence),
            "raw_report": rel(args.report),
            "labels": rel(args.labels),
            "previous_v3_feasibility_audit": rel(args.feasibility_audit),
        },
        "previous_v3_feasibility_context": {
            "stage10_unblocked": (feasibility.get("target_readiness") or {}).get("stage10_unblocked"),
            "best_fixed_proxy_R0_beneficial_auc": (feasibility.get("target_readiness") or {}).get(
                "best_fixed_proxy_R0_beneficial_auc"
            ),
            "state_marker": feasibility.get("state_marker"),
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "stage5_label_rows": label_rows,
        "risk_ids": risk_ids,
        "R0_effect_counts": label_counts(rows),
        "tables": {
            "raw_head_alignment": table,
            "R_aware_alignment_matrix": raware_matrix(table),
            "zero_harm_rankings": rankings,
            "strong_raw_geometric_gate": gate,
        },
        "target_readiness": readiness,
        "state_marker": readiness.get("state_marker") or "audit_stage9_v3_raw_geometric_evidence",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "rows_joined": len(rows),
                "best_raw_or_stability_R0_beneficial_auc": readiness.get(
                    "best_raw_or_stability_R0_beneficial_auc"
                ),
                "best_zero_harm_beneficial_before_first_harmful": readiness.get(
                    "best_zero_harm_beneficial_before_first_harmful"
                ),
                "strong_raw_gate_label_counts": readiness.get("strong_raw_gate_label_counts"),
                "stage10_unblocked": readiness.get("stage10_unblocked"),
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
