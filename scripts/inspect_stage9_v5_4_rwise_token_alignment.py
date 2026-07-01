#!/usr/bin/env python3
"""Inspect R-wise alignment of Stage 9 v5.4 safe-positive token scoring."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402
import audit_stage9_v5_4_safe_positive_token_scoring as v54  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
DEFAULT_SAFE_AUDIT = ROOT / "outputs" / "stage9_v5_4_safe_positive_token_scoring_audit.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_4_rwise_token_alignment_inspection.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--safe-audit", type=Path, default=DEFAULT_SAFE_AUDIT)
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


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def label_counts(rows: list[dict[str, Any]], risk_id: str) -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def auc_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    heads = [
        ("safe_positive_accept_score", "beneficial"),
        ("best_safe_positive_cluster_score", "beneficial"),
        ("topk_risk_veto_score", "harmful"),
    ]
    for head, target_label in heads:
        for risk_id in RISK_IDS:
            pairs = []
            for row in rows:
                label = str((row.get("risk_labels_by_id") or {}).get(risk_id) or "")
                if label in LABELS:
                    pairs.append((v5_audit.num(row, f"v5_4_safe_positive_scores.{head}"), label == target_label))
            table.append(
                {
                    "head": head,
                    "target_label": target_label,
                    "risk_id": risk_id,
                    "auc": round_float(rwise.auc(pairs)),
                }
            )
    return table


def best_alignment(table: list[dict[str, Any]], head: str, target_label: str) -> dict[str, Any]:
    candidates = [item for item in table if item["head"] == head and item["target_label"] == target_label]
    candidates = [item for item in candidates if item.get("auc") is not None]
    if not candidates:
        return {"head": head, "target_label": target_label, "best_risk_id": None, "best_auc": None, "R0_auc": None}
    best = max(candidates, key=lambda item: float(item["auc"]))
    r0 = next((item for item in candidates if item["risk_id"] == "R0"), {})
    return {
        "head": head,
        "target_label": target_label,
        "best_risk_id": best.get("risk_id"),
        "best_auc": best.get("auc"),
        "R0_auc": r0.get("auc"),
        "best_minus_R0": round_float(float(best.get("auc") or 0.0) - float(r0.get("auc") or 0.0)),
    }


def r0_no_risk_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    subset = [row for row in rows if (row.get("risk_labels_by_id") or {}).get("R0") == "no_risk_change"]
    counts = {
        "rows": len(subset),
        "any_R1_R5_beneficial": 0,
        "any_R1_R5_harmful": 0,
        "R2_harmful": 0,
        "R4_harmful": 0,
        "R1_beneficial_R5_beneficial": 0,
        "R1_harmful_R5_harmful": 0,
    }
    for row in subset:
        labels = row.get("risk_labels_by_id") or {}
        r1 = labels.get("R1")
        r5 = labels.get("R5")
        counts["any_R1_R5_beneficial"] += int(r1 == "beneficial" or r5 == "beneficial")
        counts["any_R1_R5_harmful"] += int(r1 == "harmful" or r5 == "harmful")
        counts["R2_harmful"] += int(labels.get("R2") == "harmful")
        counts["R4_harmful"] += int(labels.get("R4") == "harmful")
        counts["R1_beneficial_R5_beneficial"] += int(r1 == "beneficial" and r5 == "beneficial")
        counts["R1_harmful_R5_harmful"] += int(r1 == "harmful" and r5 == "harmful")
    fractions = {
        key + "_fraction": round_float(value / max(1, counts["rows"]))
        for key, value in counts.items()
        if key != "rows"
    }
    return {**counts, **fractions}


def top_bucket(rows: list[dict[str, Any]], topk: int) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: v5_audit.num(row, "v5_4_safe_positive_scores.safe_positive_accept_score"),
        reverse=True,
    )[:topk]


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    dataset_report = read_json(args.dataset_report)
    if not dataset_report.get("ready"):
        failures.append(f"v5.3 token-set dataset report is not ready: {rel(args.dataset_report)}")
    safe_report = read_json(args.safe_audit)
    if not safe_report.get("ready"):
        failures.append(f"v5.4 safe-positive audit is not ready: {rel(args.safe_audit)}")
    rows, row_failures, missing_labels, missing_risks, label_rows = v54.load_scored_rows(args)
    failures.extend(row_failures)
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if not rows:
        failures.append("no v5.3 token-set rows joined with Stage 5 labels")

    fixed_gate = v54.gate(rows, args.fixed_cluster_threshold, args.fixed_veto_threshold, args.gate_topk) if rows else []
    top_rows = top_bucket(rows, args.gate_topk) if rows else []
    table = auc_table(rows) if rows else []
    safe_accept_alignment = best_alignment(table, "safe_positive_accept_score", "beneficial")
    cluster_alignment = best_alignment(table, "best_safe_positive_cluster_score", "beneficial")
    risk_alignment = best_alignment(table, "topk_risk_veto_score", "harmful")
    r1r5_more_than_r0 = bool(
        safe_accept_alignment.get("best_risk_id") in {"R1", "R5"}
        and float(safe_accept_alignment.get("best_minus_R0") or 0.0) >= 0.03
    )
    r0_cluster_weak = float(cluster_alignment.get("R0_auc") or 0.0) < 0.62
    judgment = (
        "safe positive tokens are not a stable R0 beneficial signal"
        if r0_cluster_weak
        else "safe positive tokens show a small R0 beneficial subcluster but still need veto-preserving audit"
    )
    if r1r5_more_than_r0:
        judgment += "; the strongest beneficial alignment is closer to R1/R5 quality change than to R0 missed-GT recovery"

    result = {
        "schema_version": "calibguard.stage9_v5_4_rwise_token_alignment_inspection.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.4 R-wise Token Alignment Inspection",
        "claim_boundary": (
            "This inspection joins R0-R5 labels only after v5.4 safe-positive scoring. It checks semantic alignment "
            "of token scores and does not change the pre-writeback evidence boundary."
        ),
        "inputs": {
            "dataset": rel(args.dataset),
            "dataset_report": rel(args.dataset_report),
            "safe_audit": rel(args.safe_audit),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "overall_risk_profile": risk_profile(rows),
        "fixed_safe_positive_gate": {
            "rows": len(fixed_gate),
            "risk_profile": risk_profile(fixed_gate),
            "R0_no_risk_split": r0_no_risk_split(fixed_gate),
        },
        "top_accept_bucket": {
            "rows": len(top_rows),
            "risk_profile": risk_profile(top_rows),
            "R0_no_risk_split": r0_no_risk_split(top_rows),
        },
        "auc_by_risk_objective": table,
        "alignment_summary": {
            "safe_accept_alignment": safe_accept_alignment,
            "safe_cluster_alignment": cluster_alignment,
            "risk_veto_alignment": risk_alignment,
            "best_beneficial_alignment_is_R1_or_R5_over_R0": r1r5_more_than_r0,
            "R0_safe_cluster_weak": r0_cluster_weak,
            "judgment": judgment,
        },
        "stage10_unblocked": False,
        "state_marker": "audit_stage9_v5_4_veto_preserving_gate",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "safe_accept_alignment": safe_accept_alignment,
                "safe_cluster_alignment": cluster_alignment,
                "fixed_gate_R0_counts": (result["fixed_safe_positive_gate"]["risk_profile"] or {}).get("R0"),
                "judgment": judgment,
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
