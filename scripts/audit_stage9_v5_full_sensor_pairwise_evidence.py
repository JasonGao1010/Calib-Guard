#!/usr/bin/env python3
"""Audit Stage 9 v5 full-sensor features with offline pairwise heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_rwise_evidence_alignment as rwise  # noqa: E402


DEFAULT_FEATURES = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_V4_AUDIT = ROOT / "outputs" / "stage9_v4_multisweep_3d_occupancy_evidence_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_full_sensor_pairwise_evidence_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TOPK_STRONG_GATE = 128
TARGETS = {
    "ordinary_oof_R0_beneficial_auc": 0.70,
    "beneficial_before_first_harmful_min": 5,
    "strong_sensor_gate_harmful_max": 1,
    "strong_sensor_gate_beneficial_min": 9,
    "strong_sensor_gate_no_risk_fraction_max": 0.75,
    "full_data_required_after_ordinary": True,
}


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
    parser.add_argument("--v4-audit", type=Path, default=DEFAULT_V4_AUDIT)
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


def nested(payload: dict[str, Any], dotted: str, default: Any = None) -> Any:
    value: Any = payload
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return default if value is None else value


def num(payload: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    value = nested(payload, dotted, default)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def stable_fold(sample_token: str, folds: int) -> int:
    digest = hashlib.sha1(sample_token.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def load_feature_rows(path: Path, risk_labels: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing = 0
    if not path.exists():
        return [], [f"missing v5 feature cache: {rel(path)}"], 0
    for line_no, row in iter_jsonl(path):
        if row.get("evidence_version") != "stage9_v5_full_sensor_prewrite_features.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v5 evidence_version")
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


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for row in rows:
        vector = row.get("frozen_feature_vector") or {}
        for key, value in vector.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                names.add(str(key))
    return sorted(names)


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    matrix = np.zeros((len(rows), len(names)), dtype=np.float64)
    for i, row in enumerate(rows):
        vector = row.get("frozen_feature_vector") or {}
        for j, name in enumerate(names):
            value = vector.get(name, 0.0)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                matrix[i, j] = float(value)
    return matrix


def labels_for(rows: list[dict[str, Any]], risk_id: str, positive: str) -> np.ndarray:
    return np.asarray([
        1.0 if str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") == positive else 0.0
        for row in rows
    ], dtype=np.float64)


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(train_x, axis=0)
    std = np.std(train_x, axis=0)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std, mean, std


def train_logistic(
    train_x: np.ndarray,
    train_y: np.ndarray,
    *,
    steps: int,
    learning_rate: float,
    l2: float,
) -> tuple[np.ndarray, float]:
    weights = np.zeros((train_x.shape[1],), dtype=np.float64)
    bias = 0.0
    positives = float(np.sum(train_y))
    negatives = float(len(train_y) - positives)
    if positives <= 0.0 or negatives <= 0.0:
        return weights, bias
    pos_weight = len(train_y) / (2.0 * positives)
    neg_weight = len(train_y) / (2.0 * negatives)
    sample_weight = np.where(train_y > 0.5, pos_weight, neg_weight)
    for _ in range(steps):
        pred = sigmoid(train_x @ weights + bias)
        error = (pred - train_y) * sample_weight
        grad_w = (train_x.T @ error) / len(train_y) + l2 * weights
        grad_b = float(np.mean(error))
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
    return weights, bias


def oof_predictions(
    rows: list[dict[str, Any]],
    x: np.ndarray,
    y: np.ndarray,
    *,
    folds: int,
    steps: int,
    learning_rate: float,
    l2: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    preds = np.zeros((len(rows),), dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []
    fold_ids = np.asarray([stable_fold(str(row.get("sample_token") or ""), folds) for row in rows], dtype=np.int64)
    for fold in range(folds):
        train_idx = np.flatnonzero(fold_ids != fold)
        test_idx = np.flatnonzero(fold_ids == fold)
        if len(test_idx) == 0:
            continue
        train_y = y[train_idx]
        test_y = y[test_idx]
        if float(np.sum(train_y)) <= 0.0 or float(np.sum(1.0 - train_y)) <= 0.0:
            preds[test_idx] = float(np.mean(train_y)) if len(train_y) else 0.0
            fold_reports.append({
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_positive_rows": int(np.sum(train_y)),
                "test_positive_rows": int(np.sum(test_y)),
                "auc": None,
                "fallback_constant": True,
            })
            continue
        train_x, test_x, _, _ = standardize(x[train_idx], x[test_idx])
        weights, bias = train_logistic(train_x, train_y, steps=steps, learning_rate=learning_rate, l2=l2)
        fold_pred = sigmoid(test_x @ weights + bias)
        preds[test_idx] = fold_pred
        fold_reports.append({
            "fold": fold,
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "train_positive_rows": int(np.sum(train_y)),
            "test_positive_rows": int(np.sum(test_y)),
            "auc": rwise.auc([(float(score), bool(label > 0.5)) for score, label in zip(fold_pred, test_y)]),
            "fallback_constant": False,
        })
    return preds, fold_reports


def train_full_model_summary(x: np.ndarray, y: np.ndarray, names: list[str], args: argparse.Namespace) -> dict[str, Any]:
    if float(np.sum(y)) <= 0.0 or float(np.sum(1.0 - y)) <= 0.0:
        return {"available": False, "top_positive_weights": [], "top_negative_weights": []}
    train_x, _, mean, std = standardize(x, x)
    weights, bias = train_logistic(
        train_x,
        y,
        steps=args.steps,
        learning_rate=args.learning_rate,
        l2=args.l2,
    )
    weighted = sorted(zip(names, weights.tolist()), key=lambda item: item[1], reverse=True)
    return {
        "available": True,
        "bias": round_float(bias),
        "feature_mean_std_available": True,
        "top_positive_weights": [{"feature": name, "weight": round_float(weight)} for name, weight in weighted[:16]],
        "top_negative_weights": [{"feature": name, "weight": round_float(weight)} for name, weight in weighted[-16:][::-1]],
        "mean_abs_weight": round_float(float(np.mean(np.abs(weights)))),
        "feature_count": len(names),
        "normalization_mean_minmax": [round_float(float(np.min(mean))), round_float(float(np.max(mean)))],
        "normalization_std_minmax": [round_float(float(np.min(std))), round_float(float(np.max(std)))],
    }


def label_counts(rows: list[dict[str, Any]], risk_id: str = "R0") -> dict[str, int]:
    counts = Counter(str((row.get("risk_labels_by_id") or {}).get(risk_id) or "") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def ranking_summary(rows: list[dict[str, Any]], scores: dict[str, float]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda row: scores.get(str(row.get("candidate_id") or ""), 0.0), reverse=True)
    beneficial_before = 0
    no_risk_before = 0
    first_harmful_rank: int | None = None
    for rank, row in enumerate(ranked, start=1):
        r0 = str((row.get("risk_labels_by_id") or {}).get("R0") or "")
        if r0 == "harmful":
            first_harmful_rank = rank
            break
        if r0 == "beneficial":
            beneficial_before += 1
        elif r0 == "no_risk_change":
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
                "score": round_float(scores.get(str(row.get("candidate_id") or ""), 0.0)),
                "beneficial_oof": round_float(num(row, "audit_scores.beneficial_oof")),
                "harmful_oof": round_float(num(row, "audit_scores.harmful_oof")),
                "uncertainty_sensor_score": round_float(num(row, "v5_heuristic_scores.uncertainty_sensor_score")),
            }
            for row in ranked[:8]
        ],
    }


def add_audit_scores(rows: list[dict[str, Any]], beneficial: np.ndarray, harmful: np.ndarray) -> dict[str, float]:
    combined: dict[str, float] = {}
    for row, b_score, h_score in zip(rows, beneficial, harmful):
        uncertainty = num(row, "v5_heuristic_scores.uncertainty_sensor_score")
        heuristic_margin = num(row, "v5_heuristic_scores.full_sensor_margin")
        margin = float(b_score) - 0.75 * float(h_score) - 0.15 * uncertainty + 0.10 * heuristic_margin
        row["audit_scores"] = {
            "beneficial_oof": round_float(float(b_score)),
            "harmful_oof": round_float(float(h_score)),
            "full_sensor_oof_margin": round_float(margin),
        }
        combined[str(row.get("candidate_id") or "")] = margin
    return combined


def strong_sensor_gate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eligible = [
        row for row in rows
        if num(row, "audit_scores.harmful_oof") <= 0.55
        and num(row, "v5_heuristic_scores.uncertainty_sensor_score") <= 0.88
    ]
    ranked = sorted(eligible, key=lambda row: num(row, "audit_scores.full_sensor_oof_margin"), reverse=True)
    return ranked[:TOPK_STRONG_GATE]


def head_alignment(rows: list[dict[str, Any]], risk_ids: list[str]) -> list[dict[str, Any]]:
    heads = [
        ("v5_heuristic_beneficial_sensor_score", "v5_heuristic_scores.beneficial_sensor_score", "beneficial"),
        ("v5_heuristic_harmful_sensor_score", "v5_heuristic_scores.harmful_sensor_score", "harmful"),
        ("v5_heuristic_full_sensor_margin", "v5_heuristic_scores.full_sensor_margin", "beneficial"),
        ("v5_oof_beneficial_score", "audit_scores.beneficial_oof", "beneficial"),
        ("v5_oof_harmful_score", "audit_scores.harmful_oof", "harmful"),
        ("v5_oof_full_sensor_margin", "audit_scores.full_sensor_oof_margin", "beneficial"),
    ]
    table: list[dict[str, Any]] = []
    for name, path, target in heads:
        auc_by_risk: dict[str, float | None] = {}
        support_by_risk: dict[str, dict[str, int]] = {}
        for risk_id in risk_ids:
            pairs: list[tuple[float, bool]] = []
            counts: Counter[str] = Counter()
            for row in rows:
                effect = str((row.get("risk_labels_by_id") or {}).get(risk_id) or "")
                if effect not in LABELS:
                    continue
                counts[effect] += 1
                pairs.append((num(row, path), effect == target))
            auc_by_risk[risk_id] = rwise.auc(pairs)
            support_by_risk[risk_id] = {
                "rows": sum(counts.values()),
                "target_rows": int(counts.get(target, 0)),
                "other_rows": sum(counts.values()) - int(counts.get(target, 0)),
            }
        table.append({
            "head": name,
            "path": path,
            "target": target,
            "auc_by_risk": auc_by_risk,
            "support_by_risk": support_by_risk,
            "R0_auc": auc_by_risk.get("R0"),
        })
    return table


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        risk_id: label_counts(rows, risk_id)
        for risk_id in RISK_IDS
    }


def target_readiness(rows: list[dict[str, Any]], table: list[dict[str, Any]], ranking: dict[str, Any], gate: list[dict[str, Any]]) -> dict[str, Any]:
    gate_counts = label_counts(gate)
    gate_total = max(1, sum(gate_counts.values()))
    no_risk_fraction = gate_counts.get("no_risk_change", 0) / gate_total
    best_beneficial_auc = max(
        (float(row.get("R0_auc") or 0.0) for row in table if row.get("target") == "beneficial"),
        default=0.0,
    )
    oof_margin_auc = next(
        (row.get("R0_auc") for row in table if row.get("head") == "v5_oof_full_sensor_margin"),
        None,
    )
    first_harmful_ok = int(ranking.get("beneficial_before_first_harmful") or 0) >= TARGETS["beneficial_before_first_harmful_min"]
    auc_ok = best_beneficial_auc >= TARGETS["ordinary_oof_R0_beneficial_auc"]
    harmful_ok = gate_counts.get("harmful", 0) <= TARGETS["strong_sensor_gate_harmful_max"]
    beneficial_ok = gate_counts.get("beneficial", 0) >= TARGETS["strong_sensor_gate_beneficial_min"]
    no_risk_ok = no_risk_fraction <= TARGETS["strong_sensor_gate_no_risk_fraction_max"]
    ordinary_unblocked = auc_ok and first_harmful_ok and harmful_ok and beneficial_ok and no_risk_ok
    if ordinary_unblocked:
        judgment = "v5 full-sensor ordinary split passes the local feasibility targets; it must scale to full 68,298 rows before Stage 10."
        state_marker = "scale_stage9_v5_full_sensor_evidence_to_full_68298_before_stage10"
    else:
        judgment = "v5 full-sensor ordinary split is auditable but has not yet passed the stronger beneficial-retention target."
        state_marker = "inspect_stage9_v5_full_sensor_positive_clusters_before_redesign"
    return {
        "targets": TARGETS,
        "best_R0_beneficial_auc": round_float(best_beneficial_auc),
        "oof_full_sensor_margin_R0_beneficial_auc": oof_margin_auc,
        "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
        "first_harmful_rank": ranking.get("first_harmful_rank"),
        "strong_sensor_gate_label_counts": gate_counts,
        "strong_sensor_gate_no_risk_fraction": round_float(no_risk_fraction),
        "auc_target_met": auc_ok,
        "first_harmful_target_met": first_harmful_ok,
        "strong_harmful_target_met": harmful_ok,
        "strong_beneficial_target_met": beneficial_ok,
        "no_risk_target_met": no_risk_ok,
        "ordinary_feasibility_unblocked": ordinary_unblocked,
        "full_data_required_before_stage10": True,
        "stage10_unblocked": False,
        "judgment": judgment,
        "state_marker": state_marker,
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    report = read_json(args.feature_report)
    if not report.get("ready"):
        failures.append(f"v5 feature report is not ready: {rel(args.feature_report)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_feature_rows(args.features, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v5 feature rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")

    names = feature_names(rows)
    if not names:
        failures.append("v5 feature vector is empty")
    x = feature_matrix(rows, names) if rows and names else np.zeros((0, 0), dtype=np.float64)
    y_beneficial = labels_for(rows, "R0", "beneficial") if rows else np.zeros((0,), dtype=np.float64)
    y_harmful = labels_for(rows, "R0", "harmful") if rows else np.zeros((0,), dtype=np.float64)
    beneficial_oof, beneficial_folds = oof_predictions(
        rows,
        x,
        y_beneficial,
        folds=max(2, args.folds),
        steps=args.steps,
        learning_rate=args.learning_rate,
        l2=args.l2,
    ) if rows and names else (np.zeros((0,), dtype=np.float64), [])
    harmful_oof, harmful_folds = oof_predictions(
        rows,
        x,
        y_harmful,
        folds=max(2, args.folds),
        steps=args.steps,
        learning_rate=args.learning_rate,
        l2=args.l2,
    ) if rows and names else (np.zeros((0,), dtype=np.float64), [])
    score_map = add_audit_scores(rows, beneficial_oof, harmful_oof) if rows else {}
    table = head_alignment(rows, sorted(risk_keys, key=rwise.risk_sort_key)) if rows else []
    ranking = ranking_summary(rows, score_map) if rows else {}
    gate = strong_sensor_gate(rows) if rows else []
    readiness = target_readiness(rows, table, ranking, gate) if rows else {}
    v4_audit = read_json(args.v4_audit)
    predictions = [
        {
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_effect": (row.get("risk_labels_by_id") or {}).get("R0"),
            "beneficial_oof": row.get("audit_scores", {}).get("beneficial_oof"),
            "harmful_oof": row.get("audit_scores", {}).get("harmful_oof"),
            "full_sensor_oof_margin": row.get("audit_scores", {}).get("full_sensor_oof_margin"),
            "heuristic_margin": (row.get("v5_heuristic_scores") or {}).get("full_sensor_margin"),
        }
        for row in sorted(rows, key=lambda item: num(item, "audit_scores.full_sensor_oof_margin"), reverse=True)
    ]
    ready = bool(rows) and bool(names) and not failures
    result = {
        "schema_version": "calibguard.stage9_v5_full_sensor_pairwise_evidence_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v5 Full-Sensor Pre-Writeback Evidence Feasibility",
        "claim_boundary": (
            "Stage 5 R0-R5 labels are joined only in this offline audit. The deployed evidence input remains "
            "pre-writeback sensor data and frozen features only; this is not a Stage 10 policy."
        ),
        "inputs": {
            "feature_cache": rel(args.features),
            "feature_report": rel(args.feature_report),
            "labels": rel(args.labels),
            "v4_audit": rel(args.v4_audit),
        },
        "v4_context": {
            "best_R0_beneficial_auc": (v4_audit.get("target_readiness") or {}).get("best_R0_beneficial_auc"),
            "strong_3d_gate_label_counts": (v4_audit.get("target_readiness") or {}).get("strong_3d_gate_label_counts"),
            "stage10_unblocked": bool(v4_audit.get("stage10_unblocked")),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "feature_count": len(names),
        "R0_effect_counts": label_counts(rows),
        "risk_profile": risk_profile(rows),
        "model": {
            "type": "deterministic shallow logistic heads",
            "folding": "sample_token stable hash out-of-fold",
            "folds": max(2, args.folds),
            "beneficial_head_fold_reports": beneficial_folds,
            "harmful_head_fold_reports": harmful_folds,
            "beneficial_full_fit_summary": train_full_model_summary(x, y_beneficial, names, args) if rows and names else {},
            "harmful_full_fit_summary": train_full_model_summary(x, y_harmful, names, args) if rows and names else {},
        },
        "tables": {
            "head_alignment": table,
            "zero_harm_ranking": ranking,
            "strong_sensor_gate": {
                "rows": len(gate),
                "definition": "top-128 by out-of-fold full-sensor margin after harmful and uncertainty caps; diagnostic only",
                "R0_effect_counts": label_counts(gate),
                "risk_profile": risk_profile(gate),
            },
        },
        "oof_predictions": predictions,
        "target_readiness": readiness,
        "ordinary_feasibility_unblocked": bool(readiness.get("ordinary_feasibility_unblocked")),
        "stage10_unblocked": False,
        "state_marker": readiness.get("state_marker") or "inspect_stage9_v5_full_sensor_positive_clusters",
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
        "strong_sensor_gate_label_counts": readiness.get("strong_sensor_gate_label_counts"),
        "ordinary_feasibility_unblocked": readiness.get("ordinary_feasibility_unblocked"),
        "stage10_unblocked": False,
        "state_marker": result["state_marker"],
        "failures": failures,
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(args.output)}")
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
