#!/usr/bin/env python3
"""Audit Stage 9 v4 multi-sweep 3D occupancy evidence against R0-R5 labels."""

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


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_V31_AUDIT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TOPK_STRONG_GATE = 128
TARGETS = {
    "best_R0_beneficial_auc": 0.65,
    "beneficial_before_first_harmful_min": 5,
    "strong_3d_gate_harmful_max": 1,
    "strong_3d_gate_beneficial_min": 9,
    "strong_3d_gate_no_risk_fraction_max": 0.75,
    "positive_cluster_required": True,
}
V31_REFERENCE = {
    "best_R0_beneficial_auc": 0.579755,
    "strong_raw_gate_beneficial": 8,
    "strong_raw_gate_harmful": 6,
    "strong_raw_gate_no_risk": 114,
    "strong_raw_gate_rows": 128,
}

HEAD_SPECS = [
    {
        "name": "occupancy_consistency_score",
        "path": "multi_sweep_occupancy_consistency.occupancy_consistency_score",
        "family": "multi_sweep_occupancy_consistency",
        "target_label": "beneficial",
        "meaning": "candidate support occupies stable multi-sweep 3D cells.",
    },
    {
        "name": "temporal_stability_delta_score",
        "path": "multi_sweep_occupancy_consistency.temporal_stability_delta_score",
        "family": "multi_sweep_occupancy_consistency",
        "target_label": "beneficial",
        "meaning": "candidate improves multi-sweep cell stability over current.",
    },
    {
        "name": "occupied_delta_score",
        "path": "multi_sweep_occupancy_consistency.occupied_delta_score",
        "family": "multi_sweep_occupancy_consistency",
        "target_label": "beneficial",
        "meaning": "candidate increases occupied target or structure cells.",
    },
    {
        "name": "candidate_pairwise_sweep_overlap",
        "path": "multi_sweep_occupancy_consistency.candidate_pairwise_sweep_overlap",
        "family": "multi_sweep_occupancy_consistency",
        "target_label": "beneficial",
        "meaning": "candidate target/structure cells agree across sweeps.",
    },
    {
        "name": "cluster_compactness_score",
        "path": "cluster_compactness_3d.cluster_compactness_score",
        "family": "cluster_compactness_3d",
        "target_label": "beneficial",
        "meaning": "candidate-associated 3D points are dense, compact, and not fragmented.",
    },
    {
        "name": "cluster_density_gain_score",
        "path": "cluster_compactness_3d.cluster_density_gain_score",
        "family": "cluster_compactness_3d",
        "target_label": "beneficial",
        "meaning": "candidate improves target point density per occupied cell.",
    },
    {
        "name": "candidate_largest_component_fraction",
        "path": "cluster_compactness_3d.candidate.largest_component_fraction",
        "family": "cluster_compactness_3d",
        "target_label": "beneficial",
        "meaning": "candidate points form one main 3D component.",
    },
    {
        "name": "ghost_smear_score",
        "path": "ghost_smear_proxy_3d.ghost_smear_score",
        "family": "ghost_smear_proxy_3d",
        "target_label": "harmful",
        "meaning": "candidate creates sparse tail, sweep disagreement, or motion smear.",
    },
    {
        "name": "candidate_only_sparse_tail_fraction",
        "path": "ghost_smear_proxy_3d.candidate_only_sparse_tail_fraction",
        "family": "ghost_smear_proxy_3d",
        "target_label": "harmful",
        "meaning": "candidate-only cells are sparse rather than object-like.",
    },
    {
        "name": "cross_sweep_disagreement",
        "path": "ghost_smear_proxy_3d.cross_sweep_disagreement",
        "family": "ghost_smear_proxy_3d",
        "target_label": "harmful",
        "meaning": "candidate-associated cells are inconsistent across sweeps.",
    },
    {
        "name": "free_space_violation_score",
        "path": "free_space_violation_3d.free_space_violation_score",
        "family": "free_space_violation_3d",
        "target_label": "harmful",
        "meaning": "candidate places points into free-space or ground-like image regions.",
    },
    {
        "name": "persistent_free_space_violation_fraction",
        "path": "free_space_violation_3d.persistent_free_space_violation_fraction",
        "family": "free_space_violation_3d",
        "target_label": "harmful",
        "meaning": "free-space violation persists across multiple sweeps.",
    },
    {
        "name": "raw_3d_positive_score",
        "path": "raw_3d_scores.raw_3d_positive_score",
        "family": "raw_3d_scores",
        "target_label": "beneficial",
        "meaning": "combined 3D occupancy and cluster positive evidence.",
    },
    {
        "name": "raw_3d_safe_margin",
        "path": "raw_3d_scores.raw_3d_safe_margin",
        "family": "raw_3d_scores",
        "target_label": "beneficial",
        "meaning": "3D positive score after ghost/free-space/uncertainty pressure.",
    },
    {
        "name": "occupancy_stable_positive_score",
        "path": "raw_3d_scores.occupancy_stable_positive_score",
        "family": "raw_3d_scores",
        "target_label": "beneficial",
        "meaning": "positive 3D evidence that is stable across sweeps.",
    },
    {
        "name": "raw_3d_hazard_score",
        "path": "raw_3d_scores.raw_3d_hazard_score",
        "family": "raw_3d_scores",
        "target_label": "harmful",
        "meaning": "combined ghost/smear, free-space, target-loss, and uncertainty pressure.",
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
    parser.add_argument("--v31-audit", type=Path, default=DEFAULT_V31_AUDIT)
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


def load_rows(evidence: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing_labels = 0
    if not evidence.exists():
        return [], [f"missing evidence: {rel(evidence)}"], 0
    for line_no, row in iter_jsonl(evidence):
        if row.get("evidence_version") != "stage9_v4_multisweep_3d_occupancy.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v4 evidence_version")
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
        target = str(spec["target_label"])
        auc_by_risk: dict[str, float | None] = {}
        support_by_risk: dict[str, dict[str, int]] = {}
        for risk_id in risk_ids:
            pairs: list[tuple[float, bool]] = []
            counts: Counter[str] = Counter()
            for row in rows:
                label = str((row.get("risk_labels_by_id") or {}).get(risk_id) or "")
                if label not in LABELS:
                    continue
                counts[label] += 1
                pairs.append((value_at(row, path), label == target))
            auc_by_risk[risk_id] = rwise.auc(pairs)
            support_by_risk[risk_id] = {
                "rows": sum(counts.values()),
                "target_label_rows": int(counts.get(target, 0)),
                "other_rows": sum(counts.values()) - int(counts.get(target, 0)),
            }
        available = [(risk_id, value) for risk_id, value in auc_by_risk.items() if value is not None]
        best_risk, best_auc = max(available, key=lambda item: item[1]) if available else (None, None)
        table.append(
            {
                "head": spec["name"],
                "path": path,
                "family": spec["family"],
                "target_label": target,
                "meaning": spec["meaning"],
                "auc_by_risk": auc_by_risk,
                "support_by_risk": support_by_risk,
                "best_risk": best_risk,
                "best_auc": best_auc,
                "R0_auc": auc_by_risk.get("R0"),
            }
        )
    return table


def family_matrix(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    families = sorted({str(row["family"]) for row in table})
    result: list[dict[str, Any]] = []
    for family in families:
        members = [row for row in table if row["family"] == family]
        beneficial = [row for row in members if row["target_label"] == "beneficial"]
        harmful = [row for row in members if row["target_label"] == "harmful"]
        item: dict[str, Any] = {"evidence_family": family}
        for risk_id in RISK_IDS:
            item[f"{risk_id}_beneficial_auc"] = max(
                (row["auc_by_risk"].get(risk_id) for row in beneficial if row["auc_by_risk"].get(risk_id) is not None),
                default=None,
            )
            item[f"{risk_id}_harmful_auc"] = max(
                (row["auc_by_risk"].get(risk_id) for row in harmful if row["auc_by_risk"].get(risk_id) is not None),
                default=None,
            )
        result.append(item)
    return result


def ranking_summary(rows: list[dict[str, Any]], score_path: str) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: value_at(row, score_path), reverse=True)
    beneficial_before = 0
    no_risk_before = 0
    first_harmful_rank: int | None = None
    for rank, row in enumerate(ranked, start=1):
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label == "harmful":
            first_harmful_rank = rank
            break
        if label == "beneficial":
            beneficial_before += 1
        elif label == "no_risk_change":
            no_risk_before += 1
    top50 = label_counts(ranked[:50])
    return {
        "score_path": score_path,
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top50_label_counts": top50,
        "top_examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_label": (row.get("risk_labels_by_id") or {}).get("R0"),
                "score": round(value_at(row, score_path), 6),
                "raw_3d_positive_score": value_at(row, "raw_3d_scores.raw_3d_positive_score"),
                "raw_3d_hazard_score": value_at(row, "raw_3d_scores.raw_3d_hazard_score"),
                "occupancy_consistency_score": value_at(row, "multi_sweep_occupancy_consistency.occupancy_consistency_score"),
                "cluster_compactness_score": value_at(row, "cluster_compactness_3d.cluster_compactness_score"),
                "ghost_smear_score": value_at(row, "ghost_smear_proxy_3d.ghost_smear_score"),
                "free_space_violation_score": value_at(row, "free_space_violation_3d.free_space_violation_score"),
            }
            for row in ranked[:8]
        ],
    }


def strong_3d_gate_rows(rows: list[dict[str, Any]], k: int = TOPK_STRONG_GATE) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if value_at(row, "observability_3d.candidate_target_points") >= 5
        and value_at(row, "raw_3d_scores.raw_3d_uncertainty_score") <= 0.88
    ]
    return sorted(eligible, key=lambda row: value_at(row, "raw_3d_scores.raw_3d_safe_margin"), reverse=True)[:k]


def gate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gate = strong_3d_gate_rows(rows)
    counts = label_counts(gate)
    total = sum(counts.values())
    no_risk_fraction = counts.get("no_risk_change", 0) / max(1, total)
    return {
        "definition": (
            "diagnostic top-128 by raw_3d_safe_margin among observable rows; for v3.1 strong-gate count comparison, "
            "not a Stage 10 policy"
        ),
        "gate_rows": len(gate),
        "R0_label_counts": counts,
        "R0_no_risk_fraction": round(no_risk_fraction, 6),
        "mean_scores_by_R0_label": {
            label: {
                "raw_3d_safe_margin": round(
                    sum(value_at(row, "raw_3d_scores.raw_3d_safe_margin") for row in gate if (row.get("risk_labels_by_id") or {}).get("R0") == label)
                    / max(1, counts.get(label, 0)),
                    6,
                ),
                "ghost_smear_score": round(
                    sum(value_at(row, "ghost_smear_proxy_3d.ghost_smear_score") for row in gate if (row.get("risk_labels_by_id") or {}).get("R0") == label)
                    / max(1, counts.get(label, 0)),
                    6,
                ),
                "free_space_violation_score": round(
                    sum(value_at(row, "free_space_violation_3d.free_space_violation_score") for row in gate if (row.get("risk_labels_by_id") or {}).get("R0") == label)
                    / max(1, counts.get(label, 0)),
                    6,
                ),
            }
            for label in LABELS
        },
    }


def target_readiness(table: list[dict[str, Any]], rankings: dict[str, dict[str, Any]], gate: dict[str, Any]) -> dict[str, Any]:
    positive_heads = [row for row in table if row["target_label"] == "beneficial"]
    best_auc = max((float(row.get("R0_auc") or 0.0) for row in positive_heads), default=0.0)
    best_head = next(
        (row["head"] for row in sorted(positive_heads, key=lambda item: float(item.get("R0_auc") or 0.0), reverse=True)),
        None,
    )
    best_zero_harm = max(
        (int(payload.get("beneficial_before_first_harmful") or 0) for payload in rankings.values()),
        default=0,
    )
    gate_counts = gate.get("R0_label_counts") or {}
    no_risk_fraction = float(gate.get("R0_no_risk_fraction") or 0.0)
    auc_target_met = best_auc >= TARGETS["best_R0_beneficial_auc"]
    first_harmful_target_met = best_zero_harm >= TARGETS["beneficial_before_first_harmful_min"]
    strong_harmful_target_met = int(gate_counts.get("harmful", 0)) <= TARGETS["strong_3d_gate_harmful_max"]
    strong_beneficial_target_met = int(gate_counts.get("beneficial", 0)) >= TARGETS["strong_3d_gate_beneficial_min"]
    no_risk_target_met = no_risk_fraction <= TARGETS["strong_3d_gate_no_risk_fraction_max"]
    stage10_unblocked = (
        auc_target_met
        and first_harmful_target_met
        and strong_harmful_target_met
        and strong_beneficial_target_met
        and no_risk_target_met
    )
    if stage10_unblocked:
        judgment = "Stage 9 v4 first-pass 3D evidence meets the numerical feasibility gates; positive-cluster inspection must still confirm shared structure before Stage 10."
        state_marker = "inspect_stage9_v4_3d_positive_clusters"
    else:
        judgment = "Stage 9 v4 3D evidence is auditable, but the first pass has not yet reopened ordinary zero-harm beneficial retention."
        state_marker = "inspect_stage9_v4_3d_positive_clusters_before_any_stage10"
    return {
        "targets": TARGETS,
        "v3_1_reference": V31_REFERENCE,
        "best_R0_beneficial_auc": round(best_auc, 6),
        "best_R0_beneficial_head": best_head,
        "auc_exceeds_v3_1_0_579755": best_auc > V31_REFERENCE["best_R0_beneficial_auc"],
        "best_zero_harm_beneficial_before_first_harmful": best_zero_harm,
        "strong_3d_gate_label_counts": gate_counts,
        "strong_3d_gate_no_risk_fraction": no_risk_fraction,
        "strong_3d_gate_beneficial_above_v3_1_8": int(gate_counts.get("beneficial", 0)) > V31_REFERENCE["strong_raw_gate_beneficial"],
        "strong_3d_gate_harmful_le_1": strong_harmful_target_met,
        "strong_3d_gate_no_risk_below_v3_1_114_of_128": no_risk_fraction < (
            V31_REFERENCE["strong_raw_gate_no_risk"] / V31_REFERENCE["strong_raw_gate_rows"]
        ),
        "auc_target_met": auc_target_met,
        "first_harmful_target_met": first_harmful_target_met,
        "strong_harmful_target_met": strong_harmful_target_met,
        "strong_beneficial_target_met": strong_beneficial_target_met,
        "no_risk_target_met": no_risk_target_met,
        "positive_cluster_pending": True,
        "stage10_unblocked": False,
        "stage10_numeric_unblocked_before_cluster_inspection": stage10_unblocked,
        "judgment": judgment,
        "state_marker": state_marker,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    report = read_json(args.report)
    if not report.get("ready"):
        failures.append(f"v4 evidence report is not ready: {rel(args.report)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_rows(args.evidence, risk_labels)
    failures.extend(row_failures)
    risk_ids = sorted(risk_keys, key=rwise.risk_sort_key)
    if not rows:
        failures.append("no v4 evidence rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_ids]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")

    table = alignment_table(rows, risk_ids) if rows else []
    rankings = {
        "raw_3d_positive_score": ranking_summary(rows, "raw_3d_scores.raw_3d_positive_score"),
        "raw_3d_safe_margin": ranking_summary(rows, "raw_3d_scores.raw_3d_safe_margin"),
        "occupancy_stable_positive_score": ranking_summary(rows, "raw_3d_scores.occupancy_stable_positive_score"),
        "occupancy_consistency_score": ranking_summary(rows, "multi_sweep_occupancy_consistency.occupancy_consistency_score"),
        "cluster_compactness_score": ranking_summary(rows, "cluster_compactness_3d.cluster_compactness_score"),
    } if rows else {}
    gate = gate_summary(rows) if rows else {}
    readiness = target_readiness(table, rankings, gate) if rows else {}
    v31 = read_json(args.v31_audit)
    ready = bool(rows) and not failures
    result = {
        "schema_version": "calibguard.stage9_v4_multisweep_3d_occupancy_evidence_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v4 Multi-Sweep 3D Occupancy Evidence Feasibility",
        "claim_boundary": (
            "Stage 5 R0-R5 labels are joined only here after v4 evidence generation. This audit is a feasibility "
            "test, not a Stage 10 policy and not threshold tuning for deployment."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "evidence_report": rel(args.report),
            "labels": rel(args.labels),
            "stage9_v3_1_audit": rel(args.v31_audit),
        },
        "v3_1_context": {
            "stage10_unblocked": (v31.get("target_readiness") or {}).get("stage10_unblocked"),
            "best_raw_or_stability_R0_beneficial_auc": (v31.get("target_readiness") or {}).get(
                "best_raw_or_stability_R0_beneficial_auc"
            ),
            "strong_raw_gate_label_counts": (v31.get("target_readiness") or {}).get("strong_raw_gate_label_counts"),
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "stage5_label_rows": label_rows,
        "risk_ids": risk_ids,
        "R0_effect_counts": label_counts(rows),
        "tables": {
            "head_alignment": table,
            "family_alignment_matrix": family_matrix(table),
            "zero_harm_rankings": rankings,
            "strong_3d_gate": gate,
        },
        "target_readiness": readiness,
        "stage10_unblocked": False,
        "state_marker": readiness.get("state_marker") or "inspect_stage9_v4_3d_positive_clusters",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "rows_joined": len(rows),
                "best_R0_beneficial_auc": readiness.get("best_R0_beneficial_auc"),
                "best_zero_harm_beneficial_before_first_harmful": readiness.get(
                    "best_zero_harm_beneficial_before_first_harmful"
                ),
                "strong_3d_gate_label_counts": readiness.get("strong_3d_gate_label_counts"),
                "stage10_unblocked": False,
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
