#!/usr/bin/env python3
"""Audit Stage 9 v5.4 safe-positive gate under the preserved risk veto."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_v5_4_safe_positive_token_scoring as v54  # noqa: E402


DEFAULT_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
DEFAULT_TOPK_AUDIT = ROOT / "outputs" / "stage9_v5_3_topk_risk_veto_aggregator_audit.json"
DEFAULT_CLUSTER_AUDIT = ROOT / "outputs" / "stage9_v5_3_positive_cluster_aggregator_audit.json"
DEFAULT_SAFE_AUDIT = ROOT / "outputs" / "stage9_v5_4_safe_positive_token_scoring_audit.json"
DEFAULT_RWISE_INSPECTION = ROOT / "outputs" / "stage9_v5_4_rwise_token_alignment_inspection.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_4_veto_preserving_gate_audit.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--topk-audit", type=Path, default=DEFAULT_TOPK_AUDIT)
    parser.add_argument("--cluster-audit", type=Path, default=DEFAULT_CLUSTER_AUDIT)
    parser.add_argument("--safe-audit", type=Path, default=DEFAULT_SAFE_AUDIT)
    parser.add_argument("--rwise-inspection", type=Path, default=DEFAULT_RWISE_INSPECTION)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--topk-risk", type=int, default=16)
    parser.add_argument("--topk-positive", type=int, default=24)
    parser.add_argument("--gate-topk", type=int, default=128)
    parser.add_argument("--cluster-radius-px", type=float, default=48.0)
    parser.add_argument("--min-positive-score", type=float, default=0.018)
    parser.add_argument("--min-dense-margin", type=float, default=0.025)
    parser.add_argument("--max-token-risk", type=float, default=0.16)
    parser.add_argument("--max-free-pressure", type=float, default=0.18)
    parser.add_argument("--max-depth-conflict", type=float, default=0.08)
    parser.add_argument("--fixed-cluster-threshold", type=float, default=0.18)
    parser.add_argument("--fixed-veto-threshold", type=float, default=0.58)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def counts(payload: dict[str, Any], path: list[str]) -> dict[str, int]:
    value: Any = payload
    for key in path:
        if not isinstance(value, dict):
            return {"beneficial": 0, "harmful": 0, "no_risk_change": 0}
        value = value.get(key)
    if not isinstance(value, dict):
        return {"beneficial": 0, "harmful": 0, "no_risk_change": 0}
    return {
        "beneficial": int(value.get("beneficial") or 0),
        "harmful": int(value.get("harmful") or 0),
        "no_risk_change": int(value.get("no_risk_change") or 0),
    }


def delta_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    return {
        "beneficial": int(left.get("beneficial", 0) - right.get("beneficial", 0)),
        "harmful": int(left.get("harmful", 0) - right.get("harmful", 0)),
        "no_risk_change": int(left.get("no_risk_change", 0) - right.get("no_risk_change", 0)),
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    dataset_report = read_json(args.dataset_report)
    topk_report = read_json(args.topk_audit)
    cluster_report = read_json(args.cluster_audit)
    safe_report = read_json(args.safe_audit)
    rwise_report = read_json(args.rwise_inspection)
    for name, path, payload in [
        ("v5.3 dataset report", args.dataset_report, dataset_report),
        ("v5.3 top-k risk veto audit", args.topk_audit, topk_report),
        ("v5.3 positive cluster audit", args.cluster_audit, cluster_report),
        ("v5.4 safe-positive audit", args.safe_audit, safe_report),
        ("v5.4 R-wise token alignment inspection", args.rwise_inspection, rwise_report),
    ]:
        if not payload.get("ready"):
            failures.append(f"{name} is not ready: {rel(path)}")

    rows, row_failures, missing_labels, missing_risks, label_rows = v54.load_scored_rows(args)
    failures.extend(row_failures)
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if not rows:
        failures.append("no v5.3 token-set rows joined with Stage 5 labels")

    fixed_gate = v54.gate(rows, args.fixed_cluster_threshold, args.fixed_veto_threshold, args.gate_topk) if rows else []
    sweep = v54.threshold_sweep(rows, args.gate_topk) if rows else []
    best_gate = v54.choose_best_gate(sweep, min_rows=min(int(args.gate_topk), 64))
    fixed_counts = v54.label_counts(fixed_gate)
    best_counts = best_gate.get("R0_effect_counts") or {}
    topk_fixed_counts = counts(topk_report, ["target_readiness", "fixed_gate_R0_effect_counts"])
    cluster_fixed_counts = counts(cluster_report, ["target_readiness", "fixed_gate_R0_effect_counts"])
    safe_readiness = safe_report.get("target_readiness") or {}
    risk_veto_preserved = fixed_counts.get("harmful", 0) <= 3
    beneficial_retention_opened = (
        fixed_counts.get("beneficial", 0) >= 8
        and fixed_counts.get("harmful", 0) <= 3
        and fixed_counts.get("no_risk_change", 0) < 90
        and int(safe_readiness.get("beneficial_before_first_harmful") or 0) > 4
        and bool(safe_readiness.get("safe_positive_cluster_structured"))
    )
    deepsets_preconditions_met = (
        risk_veto_preserved
        and fixed_counts.get("beneficial", 0) >= 8
        and bool(safe_readiness.get("safe_positive_cluster_structured"))
    )
    if beneficial_retention_opened:
        judgment = (
            "v5.4 forms a small safe-positive subcluster under the preserved risk veto. This is enough to consider "
            "strict out-of-fold token-set learning, but not enough to start Stage 10 directly."
        )
    else:
        judgment = (
            "v5.4 keeps the risk-veto boundary but still does not open ordinary beneficial retention. DeepSets is "
            "inactive in this audit because the safe-positive definition and R0 beneficial semantics remain unresolved."
        )

    result = {
        "schema_version": "calibguard.stage9_v5_4_veto_preserving_gate_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.4 Veto-Preserving Gate Audit",
        "claim_boundary": (
            "This audit checks v5.4 safe-positive scoring under the v5.3 risk-tail veto boundary. It is an offline "
            "ordinary-split feasibility audit and does not unblock Stage 10."
        ),
        "inputs": {
            "dataset": rel(args.dataset),
            "dataset_report": rel(args.dataset_report),
            "topk_audit": rel(args.topk_audit),
            "cluster_audit": rel(args.cluster_audit),
            "safe_audit": rel(args.safe_audit),
            "rwise_inspection": rel(args.rwise_inspection),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "baseline_comparison": {
            "v5_3_topk_fixed_gate_R0_effect_counts": topk_fixed_counts,
            "v5_3_positive_cluster_fixed_gate_R0_effect_counts": cluster_fixed_counts,
            "v5_4_fixed_safe_positive_gate_R0_effect_counts": fixed_counts,
            "v5_4_minus_v5_3_topk_fixed": delta_counts(fixed_counts, topk_fixed_counts),
            "v5_4_minus_v5_3_positive_cluster_fixed": delta_counts(fixed_counts, cluster_fixed_counts),
        },
        "fixed_veto_preserving_gate": {
            "cluster_threshold": float(args.fixed_cluster_threshold),
            "veto_threshold": float(args.fixed_veto_threshold),
            "rows": len(fixed_gate),
            "R0_effect_counts": fixed_counts,
            "risk_profile": v54.risk_profile(fixed_gate),
        },
        "best_threshold_gate": best_gate,
        "target_readiness": {
            "v5_4_safe_positive_targets": v54.TARGETS,
            "R0_beneficial_accept_auc": safe_readiness.get("R0_beneficial_accept_auc"),
            "R0_beneficial_safe_cluster_auc": safe_readiness.get("R0_beneficial_safe_cluster_auc"),
            "beneficial_before_first_harmful": safe_readiness.get("beneficial_before_first_harmful"),
            "safe_positive_cluster_structured": bool(safe_readiness.get("safe_positive_cluster_structured")),
            "risk_veto_preserved": risk_veto_preserved,
            "beneficial_retention_opened": beneficial_retention_opened,
            "deepsets_preconditions_met": deepsets_preconditions_met,
            "best_gate_beneficial_target_met": int(best_counts.get("beneficial", 0))
            >= v54.TARGETS["best_gate_beneficial_min"],
            "best_gate_harmful_target_met": int(best_counts.get("harmful", 0))
            <= v54.TARGETS["best_gate_harmful_max"],
            "stage10_unblocked": False,
        },
        "rwise_alignment_summary": (rwise_report.get("alignment_summary") or {}),
        "current_judgment": judgment,
        "stage10_unblocked": False,
        "state_marker": (
            "consider_strict_oof_deepsets_token_set_learning"
            if deepsets_preconditions_met
            else "revise_safe_positive_token_definition_before_deepsets"
        ),
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "fixed_gate_counts": fixed_counts,
                "risk_veto_preserved": risk_veto_preserved,
                "beneficial_retention_opened": beneficial_retention_opened,
                "deepsets_preconditions_met": deepsets_preconditions_met,
                "stage10_unblocked": False,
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
