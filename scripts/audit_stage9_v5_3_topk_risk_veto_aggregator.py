#!/usr/bin/env python3
"""Audit Stage 9 v5.3 top-k risk veto aggregator feasibility."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402
import audit_stage9_v5_full_sensor_pairwise_evidence as v5_audit  # noqa: E402


DEFAULT_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_3_topk_risk_veto_aggregator_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TARGETS = {
    "R0_beneficial_auc_min": 0.65,
    "beneficial_before_first_harmful_min": 5,
    "safe_gate_beneficial_min": 8,
    "safe_gate_harmful_max": 3,
    "safe_gate_no_risk_max": 100,
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--topk-risk", type=int, default=16)
    parser.add_argument("--topk-positive", type=int, default=24)
    parser.add_argument("--gate-topk", type=int, default=128)
    parser.add_argument("--fixed-veto-threshold", type=float, default=0.58)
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


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def token_num(token: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = token.get(key, default)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def token_group(token: dict[str, Any], key: str) -> str:
    return str(token.get(key) or "other")


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def load_rows(path: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing = 0
    if not path.exists():
        return [], [f"missing v5.3 token-set dataset: {rel(path)}"], 0
    for line_no, row in iter_jsonl(path):
        if row.get("evidence_version") != "stage9_v5_3_dense_token_set_dataset.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v5.3 evidence_version")
        candidate_id = str(row.get("candidate_id") or "")
        label_info = risk_labels.get(candidate_id)
        if not label_info:
            missing += 1
            continue
        item = dict(row)
        item["risk_labels_by_id"] = dict(label_info["labels_by_id"])
        item["risk_deltas_by_id"] = dict(label_info["deltas_by_id"])
        rows.append(item)
    return rows, failures, missing


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {risk_id: label_counts(rows, risk_id) for risk_id in RISK_IDS}


def score_row(row: dict[str, Any], args: argparse.Namespace) -> dict[str, float]:
    tokens = list(((row.get("dense_token_set") or {}).get("tokens") or []))
    used_sweeps = v5_audit.num(row, "dense_correspondence_summary.point_context.used_sweeps", default=10.0)
    risk_tokens = sorted(tokens, key=lambda token: token_num(token, "dense_risk"), reverse=True)[: max(1, args.topk_risk)]
    positive_tokens = sorted(tokens, key=lambda token: token_num(token, "dense_margin"), reverse=True)[: max(1, args.topk_positive)]

    risk_values = [max(0.0, token_num(token, "dense_risk")) for token in risk_tokens]
    risk_mass = float(sum(risk_values))
    risk_max = max(risk_values) if risk_values else 0.0
    risk_mean = mean(risk_values)
    risk_sweep_fraction = len({int(token_num(token, "sweep_id")) for token in risk_tokens}) / max(1.0, used_sweeps)
    object_to_free = mean([
        1.0
        if token_group(token, "current_group") in {"target", "structure"}
        and token_group(token, "candidate_group") == "free_space"
        else 0.0
        for token in risk_tokens
    ])
    free_pressure = mean([max(0.0, token_num(token, "free_space_margin")) for token in risk_tokens])
    depth_pressure = mean([max(0.0, token_num(token, "depth_conflict_delta")) for token in risk_tokens])
    displacement_pressure = mean([min(1.0, token_num(token, "displacement_px") / 60.0) for token in risk_tokens])

    positive_values = [max(0.0, token_num(token, "dense_margin")) for token in positive_tokens]
    positive_mass = float(sum(positive_values))
    positive_max = max(positive_values) if positive_values else 0.0
    positive_sweep_fraction = len({int(token_num(token, "sweep_id")) for token in positive_tokens if token_num(token, "dense_margin") > 0.0}) / max(1.0, used_sweeps)
    positive_support = clip01(
        0.50 * min(1.0, positive_mass / max(1e-9, args.topk_positive * 0.08))
        + 0.28 * min(1.0, positive_max / 0.20)
        + 0.22 * positive_sweep_fraction
    )
    veto_score = clip01(
        0.26 * min(1.0, risk_mass / max(1e-9, args.topk_risk * 0.30))
        + 0.22 * min(1.0, risk_max / 0.65)
        + 0.18 * risk_sweep_fraction
        + 0.16 * object_to_free
        + 0.10 * min(1.0, free_pressure / 0.45)
        + 0.05 * min(1.0, depth_pressure / 0.15)
        + 0.03 * displacement_pressure
    )
    uncertainty = v5_audit.num(row, "v5_2_heuristic_scores.dense_uncertainty_score")
    temporal = v5_audit.num(row, "v5_2_heuristic_scores.temporal_dense_consistency_score")
    accept_score = positive_support + 0.10 * temporal - 1.10 * veto_score - 0.18 * uncertainty
    return {
        "topk_risk_veto_score": veto_score,
        "topk_positive_support_score": positive_support,
        "topk_veto_accept_score": accept_score,
        "topk_risk_mass": risk_mass,
        "topk_risk_mean": risk_mean,
        "topk_risk_max": risk_max,
        "topk_risk_sweep_fraction": risk_sweep_fraction,
        "topk_risk_object_to_free_fraction": object_to_free,
        "topk_risk_free_pressure": free_pressure,
        "topk_risk_depth_pressure": depth_pressure,
        "topk_positive_mass": positive_mass,
        "topk_positive_max": positive_max,
        "topk_positive_sweep_fraction": positive_sweep_fraction,
    }


def attach_scores(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    for row in rows:
        row["v5_3_topk_risk_veto_scores"] = {
            key: round_float(value)
            for key, value in score_row(row, args).items()
        }


def auc_for(rows: list[dict[str, Any]], score_key: str, target_risk: str, target_label: str) -> float | None:
    pairs = []
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get(target_risk) or "")
        if label in LABELS:
            pairs.append((v5_audit.num(row, f"v5_3_topk_risk_veto_scores.{score_key}"), label == target_label))
    return rwise.auc(pairs)


def ranking_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: v5_audit.num(row, "v5_3_topk_risk_veto_scores.topk_veto_accept_score"), reverse=True)
    beneficial_before = 0
    no_risk_before = 0
    first_harmful_rank: int | None = None
    for rank, row in enumerate(ranked, start=1):
        effect = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if effect == "harmful":
            first_harmful_rank = rank
            break
        if effect == "beneficial":
            beneficial_before += 1
        elif effect == "no_risk_change":
            no_risk_before += 1
    return {
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top50_label_counts": label_counts(ranked[:50]),
        "top_examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_effect": (row.get("risk_labels_by_id") or {}).get("R0"),
                "accept_score": row.get("v5_3_topk_risk_veto_scores", {}).get("topk_veto_accept_score"),
                "veto_score": row.get("v5_3_topk_risk_veto_scores", {}).get("topk_risk_veto_score"),
                "positive_support": row.get("v5_3_topk_risk_veto_scores", {}).get("topk_positive_support_score"),
            }
            for row in ranked[:8]
        ],
    }


def gate_for_threshold(rows: list[dict[str, Any]], threshold: float, topk: int) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if v5_audit.num(row, "v5_3_topk_risk_veto_scores.topk_risk_veto_score") <= threshold
    ]
    return sorted(
        eligible,
        key=lambda row: v5_audit.num(row, "v5_3_topk_risk_veto_scores.topk_veto_accept_score"),
        reverse=True,
    )[:topk]


def threshold_sweep(rows: list[dict[str, Any]], topk: int) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65, 0.70, 0.75]:
        gate = gate_for_threshold(rows, threshold, topk)
        counts = label_counts(gate)
        table.append(
            {
                "veto_threshold": threshold,
                "rows": len(gate),
                "R0_effect_counts": counts,
                "risk_profile": risk_profile(gate),
                "target_flags": {
                    "beneficial_min_met": counts.get("beneficial", 0) >= TARGETS["safe_gate_beneficial_min"],
                    "harmful_met": counts.get("harmful", 0) <= TARGETS["safe_gate_harmful_max"],
                    "no_risk_met": counts.get("no_risk_change", 0) < TARGETS["safe_gate_no_risk_max"],
                },
            }
        )
    return table


def choose_best_gate(sweep: list[dict[str, Any]], min_rows: int) -> dict[str, Any]:
    if not sweep:
        return {}
    candidates = [item for item in sweep if int(item.get("rows") or 0) >= min_rows]
    if not candidates:
        candidates = sweep
    return sorted(
        candidates,
        key=lambda item: (
            int((item.get("R0_effect_counts") or {}).get("harmful", 0)),
            -int((item.get("R0_effect_counts") or {}).get("beneficial", 0)),
            int((item.get("R0_effect_counts") or {}).get("no_risk_change", 0)),
            -int(item.get("rows") or 0),
        ),
    )[0]


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    dataset_report = read_json(args.dataset_report)
    if not dataset_report.get("ready"):
        failures.append(f"v5.3 token-set dataset report is not ready: {rel(args.dataset_report)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_rows(args.dataset, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v5.3 token-set rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    if rows:
        attach_scores(rows, args)
    ranking = ranking_summary(rows) if rows else {}
    fixed_gate = gate_for_threshold(rows, args.fixed_veto_threshold, args.gate_topk) if rows else []
    sweep = threshold_sweep(rows, args.gate_topk) if rows else []
    best_gate = choose_best_gate(sweep, min_rows=min(int(args.gate_topk), 64))
    accept_auc = auc_for(rows, "topk_veto_accept_score", "R0", "beneficial") if rows else None
    positive_auc = auc_for(rows, "topk_positive_support_score", "R0", "beneficial") if rows else None
    veto_harm_auc = auc_for(rows, "topk_risk_veto_score", "R0", "harmful") if rows else None
    fixed_counts = label_counts(fixed_gate)
    best_counts = best_gate.get("R0_effect_counts") or {}
    readiness = {
        "targets": TARGETS,
        "R0_beneficial_accept_auc": round_float(accept_auc),
        "R0_beneficial_positive_support_auc": round_float(positive_auc),
        "R0_harmful_veto_auc": round_float(veto_harm_auc),
        "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
        "first_harmful_rank": ranking.get("first_harmful_rank"),
        "fixed_gate_R0_effect_counts": fixed_counts,
        "best_threshold_gate": best_gate,
        "auc_target_met": bool(accept_auc is not None and accept_auc >= TARGETS["R0_beneficial_auc_min"]),
        "first_harmful_target_met": int(ranking.get("beneficial_before_first_harmful") or 0) >= TARGETS["beneficial_before_first_harmful_min"],
        "fixed_gate_harmful_target_met": fixed_counts.get("harmful", 0) <= TARGETS["safe_gate_harmful_max"],
        "best_gate_harmful_target_met": int(best_counts.get("harmful", 0)) <= TARGETS["safe_gate_harmful_max"],
        "best_gate_beneficial_target_met": int(best_counts.get("beneficial", 0)) >= TARGETS["safe_gate_beneficial_min"],
        "stage10_unblocked": False,
    }
    result = {
        "schema_version": "calibguard.stage9_v5_3_topk_risk_veto_aggregator_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v5.3 Top-k Risk Veto Aggregator",
        "claim_boundary": (
            "Stage 5 labels are joined only after scoring for offline audit. The aggregator uses v5.3 pre-writeback "
            "dense token sets and is not a Stage 10 deployed policy."
        ),
        "inputs": {
            "dataset": rel(args.dataset),
            "dataset_report": rel(args.dataset_report),
            "labels": rel(args.labels),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "R0_effect_counts": label_counts(rows),
        "risk_profile": risk_profile(rows),
        "aggregator": {
            "type": "transparent top-k risk veto over dense token set",
            "topk_risk": int(args.topk_risk),
            "topk_positive": int(args.topk_positive),
            "fixed_veto_threshold": float(args.fixed_veto_threshold),
            "gate_topk": int(args.gate_topk),
        },
        "tables": {
            "head_alignment": [
                {"head": "topk_veto_accept_score", "target_label": "beneficial", "R0_auc": round_float(accept_auc)},
                {"head": "topk_positive_support_score", "target_label": "beneficial", "R0_auc": round_float(positive_auc)},
                {"head": "topk_risk_veto_score", "target_label": "harmful", "R0_auc": round_float(veto_harm_auc)},
            ],
            "zero_harm_ranking": ranking,
            "fixed_safe_gate": {
                "rows": len(fixed_gate),
                "R0_effect_counts": fixed_counts,
                "risk_profile": risk_profile(fixed_gate),
            },
            "veto_threshold_sweep": sweep,
        },
        "target_readiness": readiness,
        "stage10_unblocked": False,
        "state_marker": "audit_stage9_v5_3_positive_cluster_aggregator",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "R0_beneficial_accept_auc": readiness["R0_beneficial_accept_auc"],
                "R0_harmful_veto_auc": readiness["R0_harmful_veto_auc"],
                "beneficial_before_first_harmful": readiness["beneficial_before_first_harmful"],
                "fixed_gate_counts": fixed_counts,
                "best_threshold_gate_counts": best_counts,
                "stage10_unblocked": False,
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
