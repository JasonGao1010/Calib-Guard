#!/usr/bin/env python3
"""Inspect Stage 9 v5.3 gate failure modes from token-set aggregators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
DEFAULT_TOPK_AUDIT = ROOT / "outputs" / "stage9_v5_3_topk_risk_veto_aggregator_audit.json"
DEFAULT_CLUSTER_AUDIT = ROOT / "outputs" / "stage9_v5_3_positive_cluster_aggregator_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_3_gate_failure_modes_inspection.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-report", type=Path, default=DEFAULT_DATASET_REPORT)
    parser.add_argument("--topk-audit", type=Path, default=DEFAULT_TOPK_AUDIT)
    parser.add_argument("--cluster-audit", type=Path, default=DEFAULT_CLUSTER_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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


def main() -> None:
    args = parse_args()
    dataset = read_json(args.dataset_report)
    topk = read_json(args.topk_audit)
    cluster = read_json(args.cluster_audit)
    failures: list[str] = []
    if not dataset.get("ready"):
        failures.append(f"dataset report is not ready: {rel(args.dataset_report)}")
    if not topk.get("ready"):
        failures.append(f"top-k risk veto audit is not ready: {rel(args.topk_audit)}")
    if not cluster.get("ready"):
        failures.append(f"positive cluster audit is not ready: {rel(args.cluster_audit)}")

    topk_readiness = topk.get("target_readiness") or {}
    cluster_readiness = cluster.get("target_readiness") or {}
    topk_fixed = counts(topk, ["tables", "fixed_safe_gate", "R0_effect_counts"])
    cluster_fixed = counts(cluster, ["tables", "fixed_positive_cluster_gate", "R0_effect_counts"])
    cluster_best = counts(cluster_readiness, ["best_threshold_gate", "R0_effect_counts"])
    failure_modes = [
        {
            "name": "risk_tail_veto_partly_works_but_starves_beneficial",
            "supported": topk_fixed["harmful"] <= 3 and topk_fixed["beneficial"] < 8,
            "evidence": {
                "topk_fixed_gate_R0_effect_counts": topk_fixed,
                "topk_R0_harmful_veto_auc": topk_readiness.get("R0_harmful_veto_auc"),
                "topk_R0_beneficial_accept_auc": topk_readiness.get("R0_beneficial_accept_auc"),
            },
            "interpretation": (
                "Top-k token risk can suppress harmful to the first target level, but the same veto also removes "
                "too many beneficial candidates and does not improve beneficial ranking."
            ),
        },
        {
            "name": "positive_cluster_not_clean",
            "supported": not bool(cluster_readiness.get("beneficial_cluster_structured")),
            "evidence": {
                "cluster_fixed_gate_R0_effect_counts": cluster_fixed,
                "cluster_best_gate_R0_effect_counts": cluster_best,
                "R0_beneficial_cluster_auc": cluster_readiness.get("R0_beneficial_cluster_auc"),
                "beneficial_cluster_structured": cluster_readiness.get("beneficial_cluster_structured"),
            },
            "interpretation": (
                "Positive tokens do form local groups, but the current cluster score still overlaps harmful and "
                "no-risk candidates, so it is not a clean beneficial subpopulation."
            ),
        },
        {
            "name": "ranking_still_breaks_before_first_harmful",
            "supported": int(cluster_readiness.get("beneficial_before_first_harmful") or 0) == 0,
            "evidence": {
                "topk_beneficial_before_first_harmful": topk_readiness.get("beneficial_before_first_harmful"),
                "cluster_beneficial_before_first_harmful": cluster_readiness.get("beneficial_before_first_harmful"),
                "cluster_first_harmful_rank": cluster_readiness.get("first_harmful_rank"),
            },
            "interpretation": (
                "The first harmful candidate still appears before any beneficial candidate under the v5.3 first-round "
                "accept scores, so this cannot move into Stage 10."
            ),
        },
        {
            "name": "no_risk_occupancy_remains_large",
            "supported": cluster_fixed["no_risk_change"] >= 100,
            "evidence": {
                "cluster_fixed_gate_R0_effect_counts": cluster_fixed,
                "cluster_best_gate_R0_effect_counts": cluster_best,
            },
            "interpretation": (
                "The fixed positive-cluster gate is still dominated by no-risk candidates. The threshold sweep can "
                "reduce no-risk only by keeping the beneficial count below target."
            ),
        },
    ]
    result = {
        "schema_version": "calibguard.stage9_v5_3_gate_failure_modes_inspection.v1",
        "ready": not failures,
        "stage": "Stage 9 v5.3 Gate Failure Modes Inspection",
        "claim_boundary": (
            "This inspection summarizes offline audits over v5.3 pre-writeback token-set aggregators. It does not "
            "unblock Stage 10 and does not claim a deployed policy."
        ),
        "inputs": {
            "dataset_report": rel(args.dataset_report),
            "topk_audit": rel(args.topk_audit),
            "cluster_audit": rel(args.cluster_audit),
        },
        "dataset_summary": {
            "rows_written": dataset.get("rows_written"),
            "unique_samples": dataset.get("unique_samples"),
            "token_count_stats": dataset.get("token_count_stats"),
        },
        "topk_summary": {
            "R0_beneficial_accept_auc": topk_readiness.get("R0_beneficial_accept_auc"),
            "R0_harmful_veto_auc": topk_readiness.get("R0_harmful_veto_auc"),
            "beneficial_before_first_harmful": topk_readiness.get("beneficial_before_first_harmful"),
            "fixed_gate_R0_effect_counts": topk_fixed,
        },
        "positive_cluster_summary": {
            "R0_beneficial_accept_auc": cluster_readiness.get("R0_beneficial_accept_auc"),
            "R0_beneficial_cluster_auc": cluster_readiness.get("R0_beneficial_cluster_auc"),
            "beneficial_before_first_harmful": cluster_readiness.get("beneficial_before_first_harmful"),
            "fixed_gate_R0_effect_counts": cluster_fixed,
            "best_threshold_gate_R0_effect_counts": cluster_best,
            "beneficial_cluster_structured": cluster_readiness.get("beneficial_cluster_structured"),
        },
        "failure_modes": failure_modes,
        "current_judgment": (
            "Stage 9 v5.3 first-round token-set aggregators validate the compression-loss diagnosis, because "
            "risk-tail veto becomes sharper than v5.2 safe dense gate. However, beneficial retention is still not "
            "opened: first harmful remains before any beneficial candidate, the positive cluster is not structured, "
            "and Stage 10 stays blocked."
        ),
        "stage10_unblocked": False,
        "state_marker": "revise_token_scoring_or_try_oof_deepsets_only_after_preserving_veto_boundary",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "current_judgment": result["current_judgment"],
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
