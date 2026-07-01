#!/usr/bin/env python3
"""Audit Stage 9 v5.1 local alignment and harmful suppression."""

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


DEFAULT_FEATURES = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_V5_AUDIT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_1_local_alignment_and_harm_suppression_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TOPK_STRONG_GATE = 128
TARGETS = {
    "ordinary_oof_R0_beneficial_auc": 0.63,
    "beneficial_before_first_harmful_min": 5,
    "strong_gate_harmful_max": 2,
    "strong_gate_beneficial_min": 11,
    "strong_gate_no_risk_max": 100,
    "stage10_unblocked": False,
}

LOCAL_CONTRAST_FEATURES = [
    ("local_alignment_score", "v5_1_heuristic_scores.local_alignment_score", "higher"),
    ("local_harm_pressure_score", "v5_1_heuristic_scores.local_harm_pressure_score", "lower"),
    ("r1_r5_quality_change_score", "v5_1_heuristic_scores.r1_r5_quality_change_score", "higher"),
    ("r4_pressure_score", "v5_1_heuristic_scores.r4_pressure_score", "lower"),
    ("local_no_change_pressure_score", "v5_1_heuristic_scores.local_no_change_pressure_score", "lower"),
    ("target_stable_alignment_support", "frozen_feature_vector.local.target.stable_alignment_support", "higher"),
    ("target_positive_delta_support", "frozen_feature_vector.local.target.positive_delta_support", "higher"),
    ("target_loss_pressure", "frozen_feature_vector.local.target.loss_pressure", "lower"),
    ("structure_loss_pressure", "frozen_feature_vector.local.structure.loss_pressure", "lower"),
    ("target_image_edge_x_depth_quality", "frozen_feature_vector.local.cross.target_image_edge_x_depth_quality", "higher"),
    ("target_delta_x_image_edge", "frozen_feature_vector.local.cross.target_delta_x_image_edge", "higher"),
    ("free_space_pressure_max", "frozen_feature_vector.local.cross.free_space_pressure_max", "lower"),
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--feature-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--v5-audit", type=Path, default=DEFAULT_V5_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.015)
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
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def load_feature_rows(path: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing = 0
    if not path.exists():
        return [], [f"missing v5.1 feature cache: {rel(path)}"], 0
    for line_no, row in iter_jsonl(path):
        if row.get("evidence_version") != "stage9_v5_1_local_alignment_prewrite_features.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v5.1 evidence_version")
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


def labels_for(rows: list[dict[str, Any]], mode: str) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        labels = row.get("risk_labels_by_id") or {}
        if mode == "R0_beneficial":
            values.append(1.0 if labels.get("R0") == "beneficial" else 0.0)
        elif mode == "R0_harmful":
            values.append(1.0 if labels.get("R0") == "harmful" else 0.0)
        elif mode == "R1_R5_quality_beneficial":
            values.append(1.0 if labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial" else 0.0)
        elif mode == "R4_pressure_harmful":
            values.append(1.0 if labels.get("R4") == "harmful" else 0.0)
        elif mode == "R0_no_change":
            values.append(1.0 if labels.get("R0") == "no_risk_change" else 0.0)
        else:
            raise ValueError(f"unknown label mode: {mode}")
    return np.asarray(values, dtype=np.float64)


def auc_for(rows: list[dict[str, Any]], path: str, target_risk: str, target_label: str) -> float | None:
    pairs: list[tuple[float, bool]] = []
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get(target_risk) or "")
        if label not in LABELS:
            continue
        pairs.append((v5_audit.num(row, path), label == target_label))
    return rwise.auc(pairs)


def train_heads(rows: list[dict[str, Any]], x: np.ndarray, names: list[str], args: argparse.Namespace) -> dict[str, Any]:
    specs = {
        "r0_beneficial": ("R0_beneficial", "R0", "beneficial"),
        "r0_harmful": ("R0_harmful", "R0", "harmful"),
        "r1_r5_quality": ("R1_R5_quality_beneficial", "R1/R5", "beneficial"),
        "r4_pressure": ("R4_pressure_harmful", "R4", "harmful"),
        "no_change": ("R0_no_change", "R0", "no_risk_change"),
    }
    result: dict[str, Any] = {}
    for head, (label_mode, target_risk, target_label) in specs.items():
        y = labels_for(rows, label_mode)
        preds, folds = v5_audit.oof_predictions(
            rows,
            x,
            y,
            folds=max(2, args.folds),
            steps=args.steps,
            learning_rate=args.learning_rate,
            l2=args.l2,
        )
        result[head] = {
            "label_mode": label_mode,
            "target_risk": target_risk,
            "target_label": target_label,
            "predictions": preds,
            "fold_reports": folds,
            "full_fit_summary": v5_audit.train_full_model_summary(x, y, names, args),
            "positive_rows": int(np.sum(y)),
        }
    return result


def add_audit_scores(rows: list[dict[str, Any]], heads: dict[str, Any]) -> dict[str, float]:
    score_map: dict[str, float] = {}
    for index, row in enumerate(rows):
        b = float(heads["r0_beneficial"]["predictions"][index])
        h = float(heads["r0_harmful"]["predictions"][index])
        q = float(heads["r1_r5_quality"]["predictions"][index])
        r4 = float(heads["r4_pressure"]["predictions"][index])
        no = float(heads["no_change"]["predictions"][index])
        heuristic = v5_audit.num(row, "v5_1_heuristic_scores.local_accept_margin")
        uncertainty = v5_audit.num(row, "v5_1_heuristic_scores.local_uncertainty_score")
        accept = b + 0.20 * q - 0.85 * h - 0.45 * r4 - 0.35 * no + 0.15 * heuristic - 0.10 * uncertainty
        row["audit_scores"] = {
            "r0_beneficial_oof": round_float(b),
            "r0_harmful_oof": round_float(h),
            "r1_r5_quality_oof": round_float(q),
            "r4_pressure_oof": round_float(r4),
            "no_change_oof": round_float(no),
            "v5_1_accept_score": round_float(accept),
        }
        score_map[str(row.get("candidate_id") or "")] = accept
    return score_map


def strong_gate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eligible = [
        row for row in rows
        if v5_audit.num(row, "audit_scores.r0_harmful_oof") <= 0.55
        and v5_audit.num(row, "audit_scores.r4_pressure_oof") <= 0.62
        and v5_audit.num(row, "audit_scores.no_change_oof") <= 0.94
        and v5_audit.num(row, "v5_1_heuristic_scores.local_uncertainty_score") <= 0.88
    ]
    ranked = sorted(eligible, key=lambda row: v5_audit.num(row, "audit_scores.v5_1_accept_score"), reverse=True)
    return ranked[:TOPK_STRONG_GATE]


def ranking_summary(rows: list[dict[str, Any]], score_map: dict[str, float]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: score_map.get(str(row.get("candidate_id") or ""), 0.0), reverse=True)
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
                "score": round_float(score_map.get(str(row.get("candidate_id") or ""), 0.0)),
                "r0_beneficial_oof": row.get("audit_scores", {}).get("r0_beneficial_oof"),
                "r0_harmful_oof": row.get("audit_scores", {}).get("r0_harmful_oof"),
                "no_change_oof": row.get("audit_scores", {}).get("no_change_oof"),
            }
            for row in ranked[:8]
        ],
    }


def head_alignment(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    heads = [
        ("v5_1_heuristic_local_alignment", "v5_1_heuristic_scores.local_alignment_score", "R0", "beneficial"),
        ("v5_1_heuristic_harm_pressure", "v5_1_heuristic_scores.local_harm_pressure_score", "R0", "harmful"),
        ("v5_1_heuristic_quality_change", "v5_1_heuristic_scores.r1_r5_quality_change_score", "R1", "beneficial"),
        ("v5_1_heuristic_r4_pressure", "v5_1_heuristic_scores.r4_pressure_score", "R4", "harmful"),
        ("v5_1_oof_beneficial", "audit_scores.r0_beneficial_oof", "R0", "beneficial"),
        ("v5_1_oof_harmful", "audit_scores.r0_harmful_oof", "R0", "harmful"),
        ("v5_1_oof_quality", "audit_scores.r1_r5_quality_oof", "R1", "beneficial"),
        ("v5_1_oof_r4_pressure", "audit_scores.r4_pressure_oof", "R4", "harmful"),
        ("v5_1_oof_no_change", "audit_scores.no_change_oof", "R0", "no_risk_change"),
        ("v5_1_accept_score", "audit_scores.v5_1_accept_score", "R0", "beneficial"),
    ]
    table: list[dict[str, Any]] = []
    for name, path, target_risk, target_label in heads:
        auc_by_risk = {
            risk_id: auc_for(rows, path, risk_id, target_label if target_label in LABELS else "beneficial")
            for risk_id in RISK_IDS
        }
        table.append({
            "head": name,
            "path": path,
            "target_risk": target_risk,
            "target_label": target_label,
            "auc_by_risk": auc_by_risk,
            "target_auc": auc_for(rows, path, target_risk if target_risk in RISK_IDS else "R0", target_label),
            "R0_auc": auc_by_risk.get("R0"),
        })
    return table


def grouped_by_r0(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {label: [] for label in LABELS}
    for row in rows:
        label = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if label in grouped:
            grouped[label].append(row)
    return grouped


def value_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None}
    return {
        "count": len(values),
        "mean": round_float(float(np.mean(values))),
        "median": round_float(float(np.median(values))),
        "min": round_float(min(values)),
        "max": round_float(max(values)),
    }


def cluster_interpretability(gate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = grouped_by_r0(gate_rows)
    contrast: list[dict[str, Any]] = []
    advantage: list[str] = []
    harmful_overlap: list[str] = []
    for name, path, direction in LOCAL_CONTRAST_FEATURES:
        stats_by_label = {
            label: value_stats([v5_audit.num(row, path) for row in grouped[label]])
            for label in LABELS
        }
        b = stats_by_label["beneficial"]["mean"]
        h = stats_by_label["harmful"]["mean"]
        n = stats_by_label["no_risk_change"]["mean"]
        has_advantage = False
        overlaps = False
        if b is not None and h is not None and n is not None:
            if direction == "higher":
                has_advantage = b >= h + 0.025 and b >= n + 0.025
                overlaps = h >= b - 0.025
            else:
                has_advantage = b <= h - 0.025 and b <= n - 0.025
                overlaps = h <= b + 0.025
        if has_advantage:
            advantage.append(name)
        if overlaps:
            harmful_overlap.append(name)
        contrast.append({
            "feature": name,
            "path": path,
            "beneficial_direction": direction,
            "stats_by_R0_effect": stats_by_label,
            "beneficial_has_clear_advantage": has_advantage,
            "harmful_overlaps_beneficial": overlaps,
        })
    beneficial_rows = len(grouped["beneficial"])
    harmful_rows = len(grouped["harmful"])
    structured = beneficial_rows >= 11 and len(advantage) >= 3 and harmful_rows <= 2
    return {
        "beneficial_rows": beneficial_rows,
        "harmful_rows": harmful_rows,
        "no_risk_rows": len(grouped["no_risk_change"]),
        "beneficial_advantage_features": advantage,
        "harmful_overlap_features": harmful_overlap,
        "beneficial_cluster_structured": structured,
        "feature_contrast_table": contrast,
    }


def target_readiness(rows: list[dict[str, Any]], table: list[dict[str, Any]], ranking: dict[str, Any], gate: list[dict[str, Any]], cluster: dict[str, Any]) -> dict[str, Any]:
    gate_counts = label_counts(gate)
    best_beneficial_auc = max(
        (float(item.get("R0_auc") or 0.0) for item in table if item.get("target_label") == "beneficial"),
        default=0.0,
    )
    accept_auc = next((item.get("R0_auc") for item in table if item.get("head") == "v5_1_accept_score"), None)
    auc_ok = best_beneficial_auc >= TARGETS["ordinary_oof_R0_beneficial_auc"]
    first_harmful_ok = int(ranking.get("beneficial_before_first_harmful") or 0) >= TARGETS[
        "beneficial_before_first_harmful_min"
    ]
    harmful_ok = gate_counts.get("harmful", 0) <= TARGETS["strong_gate_harmful_max"]
    beneficial_ok = gate_counts.get("beneficial", 0) >= TARGETS["strong_gate_beneficial_min"]
    no_risk_ok = gate_counts.get("no_risk_change", 0) < TARGETS["strong_gate_no_risk_max"]
    cluster_ok = bool(cluster.get("beneficial_cluster_structured"))
    first_round_target_met = auc_ok and first_harmful_ok and harmful_ok and beneficial_ok and no_risk_ok and cluster_ok
    if first_round_target_met:
        state_marker = "inspect_stage9_v5_1_local_alignment_positive_clusters_before_full_scale"
        judgment = "v5.1 meets the first ordinary harmful-suppression target, but Stage 10 still waits for full-data validation."
    else:
        state_marker = "iterate_stage9_v5_1_local_alignment_representation_before_stage10"
        judgment = "v5.1 is auditable but still does not provide a clean enough accept region for Stage 10."
    return {
        "targets": TARGETS,
        "best_R0_beneficial_auc": round_float(best_beneficial_auc),
        "accept_score_R0_beneficial_auc": accept_auc,
        "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
        "first_harmful_rank": ranking.get("first_harmful_rank"),
        "strong_v5_1_gate_label_counts": gate_counts,
        "auc_target_met": auc_ok,
        "first_harmful_target_met": first_harmful_ok,
        "strong_harmful_target_met": harmful_ok,
        "strong_beneficial_target_met": beneficial_ok,
        "no_risk_target_met": no_risk_ok,
        "beneficial_cluster_structured": cluster_ok,
        "first_round_target_met": first_round_target_met,
        "stage10_unblocked": False,
        "judgment": judgment,
        "state_marker": state_marker,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    feature_report = read_json(args.feature_report)
    if not feature_report.get("ready"):
        failures.append(f"v5.1 feature report is not ready: {rel(args.feature_report)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_feature_rows(args.features, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v5.1 feature rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    names = v5_audit.feature_names(rows)
    if not names:
        failures.append("v5.1 feature vector is empty")
    x = v5_audit.feature_matrix(rows, names) if rows and names else np.zeros((0, 0), dtype=np.float64)
    heads = train_heads(rows, x, names, args) if rows and names else {}
    score_map = add_audit_scores(rows, heads) if heads else {}
    table = head_alignment(rows) if rows else []
    ranking = ranking_summary(rows, score_map) if rows else {}
    gate = strong_gate(rows) if rows else []
    cluster = cluster_interpretability(gate) if gate else {}
    readiness = target_readiness(rows, table, ranking, gate, cluster) if rows else {}
    v5_audit_json = read_json(args.v5_audit)
    predictions = [
        {
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_effect": (row.get("risk_labels_by_id") or {}).get("R0"),
            "r0_beneficial_oof": row.get("audit_scores", {}).get("r0_beneficial_oof"),
            "r0_harmful_oof": row.get("audit_scores", {}).get("r0_harmful_oof"),
            "r1_r5_quality_oof": row.get("audit_scores", {}).get("r1_r5_quality_oof"),
            "r4_pressure_oof": row.get("audit_scores", {}).get("r4_pressure_oof"),
            "no_change_oof": row.get("audit_scores", {}).get("no_change_oof"),
            "v5_1_accept_score": row.get("audit_scores", {}).get("v5_1_accept_score"),
        }
        for row in sorted(rows, key=lambda item: v5_audit.num(item, "audit_scores.v5_1_accept_score"), reverse=True)
    ]
    ready = bool(rows) and bool(names) and bool(heads) and not failures
    result = {
        "schema_version": "calibguard.stage9_v5_1_local_alignment_and_harm_suppression_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v5.1 Local Alignment And Harm Suppression Audit",
        "claim_boundary": (
            "Stage 5 R0-R5 labels are joined only in this offline audit. The deployed feature cache remains "
            "pre-writeback local image-pointcloud alignment evidence; this is not a Stage 10 policy."
        ),
        "inputs": {
            "feature_cache": rel(args.features),
            "feature_report": rel(args.feature_report),
            "labels": rel(args.labels),
            "v5_audit": rel(args.v5_audit),
        },
        "v5_context": {
            "best_R0_beneficial_auc": (v5_audit_json.get("target_readiness") or {}).get("best_R0_beneficial_auc"),
            "beneficial_before_first_harmful": (v5_audit_json.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "strong_sensor_gate_label_counts": (v5_audit_json.get("target_readiness") or {}).get(
                "strong_sensor_gate_label_counts"
            ),
            "stage10_unblocked": bool(v5_audit_json.get("stage10_unblocked")),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "feature_count": len(names),
        "R0_effect_counts": label_counts(rows),
        "risk_profile": risk_profile(rows),
        "model": {
            "type": "deterministic shallow logistic multi-heads over v5.1 local patch features",
            "folding": "sample_token stable hash out-of-fold",
            "folds": max(2, args.folds),
            "heads": {
                name: {
                    key: value for key, value in head.items()
                    if key != "predictions"
                }
                for name, head in heads.items()
            },
        },
        "tables": {
            "head_alignment": table,
            "zero_harm_ranking": ranking,
            "strong_v5_1_gate": {
                "rows": len(gate),
                "definition": "top-128 by v5.1 accept score after R0 harmful, R4 pressure, no-change, and uncertainty caps; diagnostic only",
                "R0_effect_counts": label_counts(gate),
                "risk_profile": risk_profile(gate),
            },
        },
        "cluster_interpretability": cluster,
        "oof_predictions": predictions,
        "target_readiness": readiness,
        "first_round_target_met": bool(readiness.get("first_round_target_met")),
        "stage10_unblocked": False,
        "state_marker": readiness.get("state_marker") or "iterate_stage9_v5_1_local_alignment_representation_before_stage10",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "ready": ready,
        "rows_joined": len(rows),
        "feature_count": len(names),
        "best_R0_beneficial_auc": readiness.get("best_R0_beneficial_auc"),
        "beneficial_before_first_harmful": readiness.get("beneficial_before_first_harmful"),
        "strong_v5_1_gate_label_counts": readiness.get("strong_v5_1_gate_label_counts"),
        "first_round_target_met": readiness.get("first_round_target_met"),
        "stage10_unblocked": False,
        "state_marker": result["state_marker"],
        "failures": failures,
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
