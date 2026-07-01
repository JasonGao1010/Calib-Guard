#!/usr/bin/env python3
"""Audit Stage 9 v5.2 dense correspondence evidence alignment."""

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


DEFAULT_FEATURES = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_tokens_ordinary_2048_report.json"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_V51_AUDIT = ROOT / "outputs" / "stage9_v5_1_local_alignment_and_harm_suppression_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_2_dense_correspondence_alignment_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]
TOPK_STRONG_GATE = 128
TARGETS = {
    "ordinary_oof_R0_beneficial_auc": 0.62,
    "beneficial_before_first_harmful_min": 5,
    "strong_gate_harmful_max": 3,
    "strong_gate_beneficial_min": 11,
    "strong_gate_beneficial_preferred": 16,
    "strong_gate_no_risk_max": 100,
    "stage10_unblocked": False,
}

DENSE_CONTRAST_FEATURES = [
    ("positive_dense_margin", "v5_2_heuristic_scores.positive_dense_margin_score", "higher"),
    ("free_space_crossing", "v5_2_heuristic_scores.free_space_crossing_score", "lower"),
    ("target_damage", "v5_2_heuristic_scores.target_damage_score", "lower"),
    ("depth_conflict", "v5_2_heuristic_scores.depth_conflict_score", "lower"),
    ("temporal_dense_consistency", "v5_2_heuristic_scores.temporal_dense_consistency_score", "higher"),
    ("safe_dense_accept", "v5_2_heuristic_scores.safe_dense_accept_score", "higher"),
    ("background_to_target_rate", "frozen_feature_vector.dense.transition.background_to_target_rate", "higher"),
    ("target_to_background_rate", "frozen_feature_vector.dense.transition.target_to_background_rate", "lower"),
    ("free_space_margin_p95", "frozen_feature_vector.dense.risk.free_space_margin_p95", "lower"),
    ("target_signed_margin_p75", "frozen_feature_vector.dense.boundary.target_signed_margin_p75", "higher"),
    ("target_boundary_approach_rate", "frozen_feature_vector.dense.boundary.target_boundary_approach_rate", "higher"),
    ("free_space_signed_margin_p95", "frozen_feature_vector.dense.risk.free_space_signed_margin_p95", "lower"),
    ("free_space_distance_crossing_rate", "frozen_feature_vector.dense.risk.free_space_distance_crossing_rate", "lower"),
    ("target_core_margin_p75", "frozen_feature_vector.dense.margin.target_core_p75", "higher"),
    ("depth_conflict_delta_mean", "frozen_feature_vector.dense.depth.conflict_delta_mean", "lower"),
    ("positive_token_rate", "frozen_feature_vector.dense.score.positive_token_rate", "higher"),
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
    parser.add_argument("--v5-1-audit", type=Path, default=DEFAULT_V51_AUDIT)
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
        return [], [f"missing v5.2 dense cache: {rel(path)}"], 0
    for line_no, row in iter_jsonl(path):
        if row.get("evidence_version") != "stage9_v5_2_dense_current_candidate_correspondence.v1" and len(failures) < 8:
            failures.append(f"line {line_no} has non-v5.2 evidence_version")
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
        elif mode == "R0_no_change":
            values.append(1.0 if labels.get("R0") == "no_risk_change" else 0.0)
        elif mode == "R1_R5_quality_beneficial":
            values.append(1.0 if labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial" else 0.0)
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
        "no_change": ("R0_no_change", "R0", "no_risk_change"),
        "r1_r5_quality": ("R1_R5_quality_beneficial", "R1/R5", "beneficial"),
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
        no = float(heads["no_change"]["predictions"][index])
        q = float(heads["r1_r5_quality"]["predictions"][index])
        heuristic = v5_audit.num(row, "v5_2_heuristic_scores.safe_dense_accept_score")
        temporal = v5_audit.num(row, "v5_2_heuristic_scores.temporal_dense_consistency_score")
        free = v5_audit.num(row, "v5_2_heuristic_scores.free_space_crossing_score")
        damage = v5_audit.num(row, "v5_2_heuristic_scores.target_damage_score")
        depth = v5_audit.num(row, "v5_2_heuristic_scores.depth_conflict_score")
        uncertainty = v5_audit.num(row, "v5_2_heuristic_scores.dense_uncertainty_score")
        accept = b + 0.15 * q + 0.18 * heuristic + 0.08 * temporal - 0.88 * h - 0.32 * no - 0.22 * free - 0.18 * damage - 0.10 * depth - 0.08 * uncertainty
        row["audit_scores"] = {
            "r0_beneficial_oof": round_float(b),
            "r0_harmful_oof": round_float(h),
            "no_change_oof": round_float(no),
            "r1_r5_quality_oof": round_float(q),
            "dense_accept_score": round_float(accept),
        }
        score_map[str(row.get("candidate_id") or "")] = accept
    return score_map


def strong_dense_gate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eligible = [
        row for row in rows
        if v5_audit.num(row, "audit_scores.r0_harmful_oof") <= 0.60
        and v5_audit.num(row, "audit_scores.no_change_oof") <= 0.96
        and v5_audit.num(row, "v5_2_heuristic_scores.free_space_crossing_score") <= 0.68
        and v5_audit.num(row, "v5_2_heuristic_scores.target_damage_score") <= 0.62
        and v5_audit.num(row, "v5_2_heuristic_scores.depth_conflict_score") <= 0.88
        and v5_audit.num(row, "v5_2_heuristic_scores.temporal_dense_consistency_score") >= 0.30
        and v5_audit.num(row, "v5_2_heuristic_scores.dense_uncertainty_score") <= 0.92
    ]
    ranked = sorted(eligible, key=lambda row: v5_audit.num(row, "audit_scores.dense_accept_score"), reverse=True)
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
        ("dense_heuristic_positive_margin", "v5_2_heuristic_scores.positive_dense_margin_score", "R0", "beneficial"),
        ("dense_heuristic_free_space_crossing", "v5_2_heuristic_scores.free_space_crossing_score", "R0", "harmful"),
        ("dense_heuristic_target_damage", "v5_2_heuristic_scores.target_damage_score", "R0", "harmful"),
        ("dense_heuristic_temporal_consistency", "v5_2_heuristic_scores.temporal_dense_consistency_score", "R0", "beneficial"),
        ("dense_heuristic_safe_accept", "v5_2_heuristic_scores.safe_dense_accept_score", "R0", "beneficial"),
        ("dense_oof_beneficial", "audit_scores.r0_beneficial_oof", "R0", "beneficial"),
        ("dense_oof_harmful", "audit_scores.r0_harmful_oof", "R0", "harmful"),
        ("dense_oof_no_change", "audit_scores.no_change_oof", "R0", "no_risk_change"),
        ("dense_accept_score", "audit_scores.dense_accept_score", "R0", "beneficial"),
    ]
    table: list[dict[str, Any]] = []
    for name, path, target_risk, target_label in heads:
        auc_by_risk = {
            risk_id: auc_for(rows, path, risk_id, target_label)
            for risk_id in RISK_IDS
        }
        table.append({
            "head": name,
            "path": path,
            "target_risk": target_risk,
            "target_label": target_label,
            "auc_by_risk": auc_by_risk,
            "target_auc": auc_for(rows, path, target_risk, target_label),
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
    for name, path, direction in DENSE_CONTRAST_FEATURES:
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
                has_advantage = b >= h + 0.015 and b >= n + 0.015
                overlaps = h >= b - 0.015
            else:
                has_advantage = b <= h - 0.015 and b <= n - 0.015
                overlaps = h <= b + 0.015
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
    no_risk_rows = len(grouped["no_risk_change"])
    structured = beneficial_rows >= TARGETS["strong_gate_beneficial_min"] and harmful_rows <= TARGETS["strong_gate_harmful_max"] and no_risk_rows < TARGETS["strong_gate_no_risk_max"] and len(advantage) >= 3
    return {
        "beneficial_rows": beneficial_rows,
        "harmful_rows": harmful_rows,
        "no_risk_rows": no_risk_rows,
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
    accept_auc = next((item.get("R0_auc") for item in table if item.get("head") == "dense_accept_score"), None)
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
        state_marker = "inspect_stage9_v5_2_dense_positive_cluster_before_full_68298"
        judgment = "v5.2 dense evidence meets the first ordinary diagnostic target, but full-data validation is still required before Stage 10."
    else:
        state_marker = "inspect_stage9_v5_2_harmful_leakage_replay_and_adjust_dense_gate"
        judgment = "v5.2 dense evidence is auditable; ordinary results must still prove that dense risks explain harmful leakage before Stage 10."
    return {
        "targets": TARGETS,
        "best_R0_beneficial_auc": round_float(best_beneficial_auc),
        "accept_score_R0_beneficial_auc": accept_auc,
        "beneficial_before_first_harmful": ranking.get("beneficial_before_first_harmful"),
        "first_harmful_rank": ranking.get("first_harmful_rank"),
        "strong_v5_2_gate_label_counts": gate_counts,
        "auc_target_met": auc_ok,
        "first_harmful_target_met": first_harmful_ok,
        "strong_harmful_target_met": harmful_ok,
        "strong_beneficial_target_met": beneficial_ok,
        "strong_beneficial_preferred_met": gate_counts.get("beneficial", 0) >= TARGETS["strong_gate_beneficial_preferred"],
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
        failures.append(f"v5.2 feature report is not ready: {rel(args.feature_report)}")
    risk_labels, risk_keys, label_rows = rwise.load_risk_labels(args.labels)
    rows, row_failures, missing_labels = load_feature_rows(args.features, risk_labels)
    failures.extend(row_failures)
    if not rows:
        failures.append("no v5.2 dense rows joined with Stage 5 labels")
    missing_risks = [risk_id for risk_id in RISK_IDS if risk_id not in risk_keys]
    if missing_risks:
        failures.append(f"missing Stage 5 risk labels: {missing_risks}")
    names = v5_audit.feature_names(rows)
    if not names:
        failures.append("v5.2 feature vector is empty")
    x = v5_audit.feature_matrix(rows, names) if rows and names else np.zeros((0, 0), dtype=np.float64)
    heads = train_heads(rows, x, names, args) if rows and names else {}
    score_map = add_audit_scores(rows, heads) if heads else {}
    table = head_alignment(rows) if rows else []
    ranking = ranking_summary(rows, score_map) if rows else {}
    gate = strong_dense_gate(rows) if rows else []
    cluster = cluster_interpretability(gate) if gate else {}
    readiness = target_readiness(rows, table, ranking, gate, cluster) if rows else {}
    v51_audit = read_json(args.v5_1_audit)
    predictions = [
        {
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_effect": (row.get("risk_labels_by_id") or {}).get("R0"),
            "r0_beneficial_oof": row.get("audit_scores", {}).get("r0_beneficial_oof"),
            "r0_harmful_oof": row.get("audit_scores", {}).get("r0_harmful_oof"),
            "no_change_oof": row.get("audit_scores", {}).get("no_change_oof"),
            "r1_r5_quality_oof": row.get("audit_scores", {}).get("r1_r5_quality_oof"),
            "dense_accept_score": row.get("audit_scores", {}).get("dense_accept_score"),
        }
        for row in sorted(rows, key=lambda item: v5_audit.num(item, "audit_scores.dense_accept_score"), reverse=True)
    ]
    ready = bool(rows) and bool(names) and bool(heads) and not failures
    result = {
        "schema_version": "calibguard.stage9_v5_2_dense_correspondence_alignment_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v5.2 Dense Correspondence Alignment Audit",
        "claim_boundary": (
            "Stage 5 R0-R5 labels are joined only in this offline audit. The v5.2 cache remains pre-writeback dense "
            "current-candidate point correspondence evidence; this is not a Stage 10 policy."
        ),
        "inputs": {
            "feature_cache": rel(args.features),
            "feature_report": rel(args.feature_report),
            "labels": rel(args.labels),
            "v5_1_audit": rel(args.v5_1_audit),
        },
        "v5_1_context": {
            "best_R0_beneficial_auc": (v51_audit.get("target_readiness") or {}).get("best_R0_beneficial_auc"),
            "beneficial_before_first_harmful": (v51_audit.get("target_readiness") or {}).get(
                "beneficial_before_first_harmful"
            ),
            "strong_v5_1_gate_label_counts": (v51_audit.get("target_readiness") or {}).get(
                "strong_v5_1_gate_label_counts"
            ),
            "stage10_unblocked": bool(v51_audit.get("stage10_unblocked")),
        },
        "rows_joined": len(rows),
        "stage5_label_rows": label_rows,
        "missing_label_rows": missing_labels,
        "feature_count": len(names),
        "R0_effect_counts": label_counts(rows),
        "risk_profile": risk_profile(rows),
        "model": {
            "type": "deterministic shallow logistic multi-heads over v5.2 dense correspondence features",
            "folding": "sample_token stable hash out-of-fold",
            "folds": max(2, args.folds),
            "heads": {
                name: {key: value for key, value in head.items() if key != "predictions"}
                for name, head in heads.items()
            },
        },
        "tables": {
            "head_alignment": table,
            "zero_harm_ranking": ranking,
            "strong_v5_2_gate": {
                "rows": len(gate),
                "definition": "top-128 by dense accept score after learned harmful/no-change caps and explicit dense risk caps; diagnostic only",
                "R0_effect_counts": label_counts(gate),
                "risk_profile": risk_profile(gate),
            },
        },
        "cluster_interpretability": cluster,
        "oof_predictions": predictions,
        "target_readiness": readiness,
        "first_round_target_met": bool(readiness.get("first_round_target_met")),
        "stage10_unblocked": False,
        "state_marker": readiness.get("state_marker") or "inspect_stage9_v5_2_harmful_leakage_replay_and_adjust_dense_gate",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": ready,
                "rows_joined": len(rows),
                "feature_count": len(names),
                "best_R0_beneficial_auc": readiness.get("best_R0_beneficial_auc"),
                "beneficial_before_first_harmful": readiness.get("beneficial_before_first_harmful"),
                "strong_v5_2_gate_label_counts": readiness.get("strong_v5_2_gate_label_counts"),
                "first_round_target_met": readiness.get("first_round_target_met"),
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
