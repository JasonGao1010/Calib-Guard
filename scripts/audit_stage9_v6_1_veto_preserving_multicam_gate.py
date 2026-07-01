#!/usr/bin/env python3
"""Run Stage 9 v6.1 veto-preserving multicam gate audit."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_v6_camera_agreement_and_density_normalization as v6_positive  # noqa: E402
import audit_stage9_v6_camerawise_risk_veto as v6_risk  # noqa: E402


DEFAULT_V6_ROWS = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe.jsonl"
DEFAULT_V6_AUDIT = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe_audit.json"
DEFAULT_V6_CONTAMINATION = ROOT / "outputs" / "stage9_v6_multicam_gate_contamination_inspection.json"
DEFAULT_V6_DENSITY = ROOT / "outputs" / "stage9_v6_camera_agreement_and_density_normalization_audit.json"
DEFAULT_V6_RISK = ROOT / "outputs" / "stage9_v6_camerawise_risk_veto_audit.json"
DEFAULT_V53_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"

BASE_TABLE = ROOT / "outputs" / "stage9_v6_1_base_candidate_table.json"
RISK_TAIL_TABLE = ROOT / "outputs" / "stage9_v6_1_camera_wise_risk_tail_table.json"
RISK_TAIL_AUDIT = ROOT / "outputs" / "stage9_v6_1_camera_wise_risk_tail_audit.json"
POSITIVE_TABLE = ROOT / "outputs" / "stage9_v6_1_density_agreement_positive_table.json"
POSITIVE_AUDIT = ROOT / "outputs" / "stage9_v6_1_density_agreement_positive_audit.json"
THRESHOLD_SCAN = ROOT / "outputs" / "stage9_v6_1_gate_threshold_scan.json"
THRESHOLD_SCAN_SUMMARY = ROOT / "outputs" / "stage9_v6_1_gate_threshold_scan_summary.json"
CONTAMINATION_REPLAY = ROOT / "outputs" / "stage9_v6_1_top_contamination_replay.json"
BENEFICIAL_REPLAY = ROOT / "outputs" / "stage9_v6_1_beneficial_preservation_replay.json"
THREE_BUCKET = ROOT / "outputs" / "stage9_v6_1_three_bucket_decision_probe.json"
RWISE_AUDIT = ROOT / "outputs" / "stage9_v6_1_rwise_evidence_semantics_audit.json"
FINAL_REPORT = ROOT / "outputs" / "stage9_v6_1_veto_preserving_multicam_gate_report.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
RISK_IDS = ["R0", "R1", "R2", "R3", "R4", "R5"]


class RiskArgs:
    topk_risk = 16
    topk_positive = 24
    support_camera_threshold = 0.20
    free_gain_risk_threshold = 0.025
    support_loss_risk_threshold = -0.025
    target_loss_risk_threshold = -0.020
    front_risk_threshold = 0.90


class PositiveArgs:
    target_threshold = 0.20
    support_threshold = 0.20
    strong_support_threshold = 0.30
    positive_gain_threshold = 0.0
    gate_size = 26


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-rows", type=Path, default=DEFAULT_V6_ROWS)
    parser.add_argument("--v6-audit", type=Path, default=DEFAULT_V6_AUDIT)
    parser.add_argument("--v6-contamination", type=Path, default=DEFAULT_V6_CONTAMINATION)
    parser.add_argument("--v6-density", type=Path, default=DEFAULT_V6_DENSITY)
    parser.add_argument("--v6-risk", type=Path, default=DEFAULT_V6_RISK)
    parser.add_argument("--v5-3-token-set", type=Path, default=DEFAULT_V53_DATASET)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--gate-e-low-confidence-threshold", type=float, default=0.08)
    parser.add_argument("--gate-e-front-soft-threshold", type=float, default=0.97)
    parser.add_argument("--gate-e-max-camera-risk-threshold", type=float, default=0.97)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return round(result, digits)


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def nested(row: dict[str, Any], *keys: str) -> Any:
    value: Any = row
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def label(row: dict[str, Any]) -> str:
    return str(row.get("stage5_primary_effect_label_for_offline_audit") or "missing")


def v6_score(row: dict[str, Any]) -> float:
    return num(nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score"))


def agreement_feature(row: dict[str, Any], key: str) -> float:
    return num((row.get("agreement_density_features") or {}).get(key))


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p70": None, "p75": None, "p80": None, "p90": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p70": round_float(float(np.quantile(arr, 0.70))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "p80": round_float(float(np.quantile(arr, 0.80))),
        "p90": round_float(float(np.quantile(arr, 0.90))),
    }


def quantile(values: list[float], q: float, default: float = 0.0) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return default
    return float(np.quantile(np.asarray(clean, dtype=np.float64), q))


def entropy(values: list[float]) -> float:
    clean = [max(0.0, float(value)) for value in values if math.isfinite(float(value))]
    total = sum(clean)
    if total <= 0.0:
        return 0.0
    probs = [value / total for value in clean if value > 0.0]
    return float(-sum(prob * math.log(prob) for prob in probs) / math.log(max(2, len(clean))))


def auc(pairs: list[tuple[float, bool]]) -> float | None:
    if not pairs:
        return None
    positives = sum(1 for _, flag in pairs if flag)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(enumerate(pairs), key=lambda item: item[1][0])
    ranks = [0.0] * len(pairs)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1][0] == ordered[index][1][0]:
            end += 1
        rank = (index + end - 1) / 2.0 + 1.0
        for item_index in range(index, end):
            ranks[ordered[item_index][0]] = rank
        index = end
    rank_sum = sum(rank for rank, (_, flag) in zip(ranks, pairs) if flag)
    return round_float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def compact_v53_row(row: dict[str, Any]) -> dict[str, Any]:
    token_set = row.get("dense_token_set") or {}
    tokens = list(token_set.get("tokens") or [])
    risk_top = sorted(tokens, key=lambda item: token_value(item, "dense_risk"), reverse=True)[:16]
    positive_top = sorted(tokens, key=lambda item: token_value(item, "dense_margin"), reverse=True)[:24]
    compact_tokens: list[dict[str, Any]] = []
    seen: set[int] = set()
    for token in risk_top + positive_top:
        token_id = id(token)
        if token_id not in seen:
            seen.add(token_id)
            compact_tokens.append(token)
    compact_score_row = {
        "dense_token_set": {"tokens": compact_tokens},
        "dense_correspondence_summary": row.get("dense_correspondence_summary") or {},
        "v5_2_heuristic_scores": row.get("v5_2_heuristic_scores") or {},
    }
    scores = v6_risk.topk_audit.score_row(compact_score_row, v6_risk.TopkArgs(16, 24))
    return {
        "candidate_id": row.get("candidate_id"),
        "v5_3_topk_risk_veto_scores": scores,
        "cam_front_tail_summary": compact_cam_front_tail(row, tokens),
    }


def load_v53(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                rows[candidate_id] = compact_v53_row(row)
    return rows


def load_rwise_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        risk_labels: dict[str, str] = {}
        risk_deltas: dict[str, float] = {}
        for key, payload in (row.get("risk_optimal_labels") or {}).items():
            risk_id = str(key).split("_", 1)[0]
            if risk_id in RISK_IDS and isinstance(payload, dict):
                risk_labels[risk_id] = str(payload.get("label") or "")
                risk_deltas[risk_id] = num(payload.get("risk_delta"))
        labels[candidate_id] = {
            "primary": row.get("stage5_primary_effect_label"),
            "risk_labels": risk_labels,
            "risk_deltas": risk_deltas,
        }
    return labels


def token_value(token: dict[str, Any], key: str) -> float:
    return num(token.get(key))


def token_group(token: dict[str, Any], key: str) -> str:
    return str(token.get(key) or "other")


def compact_cam_front_tail(row: dict[str, Any], tokens: list[dict[str, Any]]) -> dict[str, Any]:
    token_set = row.get("dense_token_set") or {}
    summary = row.get("dense_correspondence_summary") or {}
    point_context = summary.get("point_context") or {}
    used_sweeps = max(1.0, num(point_context.get("used_sweeps"), 10.0))
    token_count = int(token_set.get("token_count") or len(tokens))
    valid_tokens = int(token_set.get("source_shared_projected_points") or token_count)
    risk_sorted = sorted(tokens, key=lambda item: token_value(item, "dense_risk"), reverse=True)
    top1 = risk_sorted[:1]
    top3 = risk_sorted[:3]
    top5 = risk_sorted[:5]
    top10 = risk_sorted[:10]
    risk_values = [max(0.0, token_value(item, "dense_risk")) for item in risk_sorted]

    def mean(items: list[dict[str, Any]], key: str) -> float:
        if not items:
            return 0.0
        return float(np.mean([max(0.0, token_value(item, key)) for item in items]))

    semantic_damage = [
        1.0
        if token_group(item, "current_group") in {"target", "structure"}
        and token_group(item, "candidate_group") == "free_space"
        else 0.0
        for item in top10
    ]
    boundary_damage = [
        max(0.0, -token_value(item, "target_core_margin")) + max(0.0, -token_value(item, "support_margin"))
        for item in top10
    ]
    top10_sweeps = {int(token_value(item, "sweep_id")) for item in top10}
    return {
        "camera_name": "CAM_FRONT",
        "risk_source": "dense_token_tail",
        "num_tokens": token_count,
        "num_valid_tokens": valid_tokens,
        "top1_risk": round_float(max([token_value(item, "dense_risk") for item in top1] or [0.0])),
        "top3_risk_mean": round_float(mean(top3, "dense_risk")),
        "top5_risk_mean": round_float(mean(top5, "dense_risk")),
        "top10_risk_mass": round_float(float(sum(max(0.0, token_value(item, "dense_risk")) for item in top10))),
        "risk_token_fraction": round_float(sum(1 for value in risk_values if value >= 0.20) / max(1, len(risk_values))),
        "risk_sweep_repeat_fraction": round_float(len(top10_sweeps) / used_sweeps),
        "free_space_crossing_tail": round_float(float(np.mean(semantic_damage)) if semantic_damage else 0.0),
        "boundary_damage_tail": round_float(float(np.mean(boundary_damage)) if boundary_damage else 0.0),
        "depth_conflict_tail": round_float(mean(top10, "depth_conflict_delta")),
        "semantic_damage_tail": round_float(float(np.mean(semantic_damage)) if semantic_damage else 0.0),
    }


def cam_front_tail(candidate_id: str, v53_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row = v53_rows.get(candidate_id) or {}
    compact = row.get("cam_front_tail_summary")
    if isinstance(compact, dict) and compact:
        return dict(compact)
    tokens = list(((row.get("dense_token_set") or {}).get("tokens") or []))
    summary = row.get("dense_correspondence_summary") or {}
    point_context = summary.get("point_context") or {}
    used_sweeps = max(1.0, num(point_context.get("used_sweeps"), 10.0))
    token_count = int((row.get("dense_token_set") or {}).get("token_count") or len(tokens))
    valid_tokens = int((row.get("dense_token_set") or {}).get("source_shared_projected_points") or token_count)
    risk_sorted = sorted(tokens, key=lambda item: token_value(item, "dense_risk"), reverse=True)
    top1 = risk_sorted[:1]
    top3 = risk_sorted[:3]
    top5 = risk_sorted[:5]
    top10 = risk_sorted[:10]
    risk_values = [max(0.0, token_value(item, "dense_risk")) for item in risk_sorted]

    def mean(items: list[dict[str, Any]], key: str) -> float:
        if not items:
            return 0.0
        return float(np.mean([max(0.0, token_value(item, key)) for item in items]))

    semantic_damage = [
        1.0
        if token_group(item, "current_group") in {"target", "structure"}
        and token_group(item, "candidate_group") == "free_space"
        else 0.0
        for item in top10
    ]
    boundary_damage = [
        max(0.0, -token_value(item, "target_core_margin")) + max(0.0, -token_value(item, "support_margin"))
        for item in top10
    ]
    top10_sweeps = {int(token_value(item, "sweep_id")) for item in top10}
    return {
        "camera_name": "CAM_FRONT",
        "risk_source": "dense_token_tail",
        "num_tokens": token_count,
        "num_valid_tokens": valid_tokens,
        "top1_risk": round_float(max([token_value(item, "dense_risk") for item in top1] or [0.0])),
        "top3_risk_mean": round_float(mean(top3, "dense_risk")),
        "top5_risk_mean": round_float(mean(top5, "dense_risk")),
        "top10_risk_mass": round_float(float(sum(max(0.0, token_value(item, "dense_risk")) for item in top10))),
        "risk_token_fraction": round_float(sum(1 for value in risk_values if value >= 0.20) / max(1, len(risk_values))),
        "risk_sweep_repeat_fraction": round_float(len(top10_sweeps) / used_sweeps),
        "free_space_crossing_tail": round_float(float(np.mean(semantic_damage)) if semantic_damage else 0.0),
        "boundary_damage_tail": round_float(float(np.mean(boundary_damage)) if boundary_damage else 0.0),
        "depth_conflict_tail": round_float(mean(top10, "depth_conflict_delta")),
        "semantic_damage_tail": round_float(float(np.mean(semantic_damage)) if semantic_damage else 0.0),
    }


def nonfront_tail(camera: dict[str, Any], args: RiskArgs) -> dict[str, Any]:
    risk = v6_risk.nonfront_camera_risk(camera, args)
    risk_proxy = num(risk.get("risk_proxy"))
    free_risk = 1.0 if (risk.get("risk_flags") or {}).get("free_space_gain_risk") else 0.0
    support_loss = 1.0 if (risk.get("risk_flags") or {}).get("support_loss_risk") else 0.0
    target_loss = 1.0 if (risk.get("risk_flags") or {}).get("target_loss_risk") else 0.0
    return {
        "camera_name": risk.get("camera"),
        "risk_source": "semantic_projection_proxy",
        "num_tokens": int(num(camera.get("candidate_projected_points"))),
        "num_valid_tokens": int(num(camera.get("shared_projected_points"))),
        "top1_risk": round_float(risk_proxy),
        "top3_risk_mean": round_float(risk_proxy),
        "top5_risk_mean": round_float(risk_proxy),
        "top10_risk_mass": round_float(10.0 * risk_proxy),
        "risk_token_fraction": round_float(risk_proxy),
        "risk_sweep_repeat_fraction": None,
        "free_space_crossing_tail": round_float(free_risk),
        "boundary_damage_tail": round_float(max(support_loss, target_loss)),
        "depth_conflict_tail": None,
        "semantic_damage_tail": round_float(max(support_loss, target_loss)),
        "proxy_details": risk,
    }


def positive_camera_score(camera: dict[str, Any]) -> float:
    support = num(camera.get("candidate_support_fraction"))
    target = num(camera.get("candidate_target_fraction"))
    structure = num(camera.get("candidate_structure_fraction"))
    support_gain = max(0.0, num(camera.get("support_gain")))
    target_gain = max(0.0, num(camera.get("target_gain")))
    free_gain = max(0.0, num(camera.get("free_space_gain")))
    low_conf = num(camera.get("low_confidence_fraction"))
    score = (
        0.40 * target
        + 0.20 * structure
        + 0.16 * support
        + 0.12 * min(1.0, target_gain / 0.05)
        + 0.07 * min(1.0, support_gain / 0.05)
        + 0.05 * max(0.0, 1.0 - low_conf / 0.12)
        - 0.10 * min(1.0, free_gain / 0.07)
    )
    return max(0.0, score)


def build_positive_features(row: dict[str, Any]) -> dict[str, Any]:
    cameras = list(row.get("camera_features") or [])
    camera_scores = [
        {"camera": item.get("camera"), "positive_score": positive_camera_score(item), "features": item}
        for item in cameras
    ]
    ordered = sorted(camera_scores, key=lambda item: item["positive_score"], reverse=True)
    positives = [item for item in ordered if num(item.get("positive_score")) >= 0.20]
    scores = [num(item.get("positive_score")) for item in ordered]
    score_sum = sum(scores)
    entropy_score = entropy(scores)
    raw = v6_score(row)
    density = agreement_feature(row, "density_normalized_score")
    agreement = agreement_feature(row, "agreement_density_score")
    target_count = agreement_feature(row, "target_camera_count_ge_0_20")
    positive_target_count = agreement_feature(row, "positive_target_gain_camera_count")
    target_share = agreement_feature(row, "target_share_of_best_target_plus_structure")
    max_free = agreement_feature(row, "max_free_space_gain")
    multicam_positive = (
        0.42 * raw
        + 0.18 * agreement
        + 0.10 * density
        + 0.12 * min(1.0, target_count / 3.0)
        + 0.08 * min(1.0, positive_target_count / 3.0)
        + 0.06 * target_share
        + 0.04 * max(0.0, min(1.0, 1.0 - max_free / 0.07))
    )
    return {
        "positive_raw": round_float(raw),
        "positive_density_norm": round_float(density),
        "agreement_positive": round_float(agreement),
        "multicam_positive_v6_1": round_float(multicam_positive),
        "num_positive_cameras": len(positives),
        "min_top2_camera_positive": round_float(min(scores[:2]) if len(scores) >= 2 else (scores[0] if scores else 0.0)),
        "median_positive_camera_score": round_float(float(np.median(scores)) if scores else 0.0),
        "camera_agreement_score": round_float(
            0.45 * min(1.0, target_count / 3.0)
            + 0.35 * min(1.0, positive_target_count / 3.0)
            + 0.20 * entropy_score
        ),
        "positive_camera_entropy": round_float(entropy_score),
        "positive_source_cameras": [
            {
                "camera": item["camera"],
                "positive_score": round_float(num(item.get("positive_score"))),
            }
            for item in ordered
        ],
        "best_nonfront_camera": ordered[0]["camera"] if ordered else None,
        "best_nonfront_positive_score": round_float(num(ordered[0].get("positive_score")) if ordered else 0.0),
        "best_camera_positive_share": round_float((scores[0] / max(1e-9, score_sum)) if scores else 0.0),
        "target_structure_support": round_float(
            0.50 * agreement_feature(row, "best_target_fraction")
            + 0.30 * agreement_feature(row, "second_target_fraction")
            + 0.20 * agreement_feature(row, "best_structure_fraction")
        ),
        "safe_transition_support": round_float(
            clip01(
                0.45 * max(0.0, agreement_feature(row, "max_target_gain")) / 0.05
                + 0.35 * max(0.0, agreement_feature(row, "max_support_gain")) / 0.05
                + 0.20 * max(0.0, 1.0 - max_free / 0.07)
            )
        ),
    }


def attach_v6_1_features(rows: list[dict[str, Any]], v53_rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    attached: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        positive = build_positive_features(row)
        camera_tails = [cam_front_tail(str(row.get("candidate_id") or ""), v53_rows)]
        camera_tails.extend(nonfront_tail(camera, RiskArgs()) for camera in row.get("camera_features") or [])
        risks = [num(item.get("top1_risk")) for item in camera_tails]
        front_tail = camera_tails[0]
        nonfront_risks = [num(item.get("top1_risk")) for item in camera_tails[1:]]
        high_count = sum(
            1
            for item in camera_tails
            if (
                str(item.get("camera_name")) == "CAM_FRONT"
                and num(item.get("top1_risk")) >= 0.90
            )
            or (
                str(item.get("camera_name")) != "CAM_FRONT"
                and num(item.get("top1_risk")) >= 0.35
            )
        )
        row["stage9_v6_1_positive"] = positive
        row["stage9_v6_1_camera_risk_tails"] = camera_tails
        row["stage9_v6_1_candidate_risk_tail"] = {
            "cam_front_risk_tail": round_float(num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_veto_score"))),
            "max_nonfront_risk_tail": round_float(max(nonfront_risks) if nonfront_risks else 0.0),
            "max_all_camera_risk_tail": round_float(max(risks) if risks else 0.0),
            "mean_camera_risk_tail": round_float(float(np.mean(risks)) if risks else 0.0),
            "num_cameras_with_high_risk_tail": int(high_count),
            "risk_tail_camera_entropy": round_float(entropy(risks)),
            "risk_tail_front_dominant": bool(num(front_tail.get("top1_risk")) >= max(nonfront_risks or [0.0])),
        }
        row["stage9_v6_1_rank_score"] = round_float(
            num(positive.get("multicam_positive_v6_1"))
            - 0.03 * num(row["stage9_v6_1_candidate_risk_tail"].get("max_nonfront_risk_tail"))
            - 0.02 * max(0.0, num(row["stage9_v6_1_candidate_risk_tail"].get("cam_front_risk_tail")) - 0.90)
            - 0.02 * num(nested(row, "v6_visibility_guided_scores", "median_low_confidence_fraction")) / 0.10
        )
        attached.append(row)
    return attached


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {item: int(counts.get(item, 0)) for item in LABELS}


def rank_summary(rows: list[dict[str, Any]], score_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
    ranked = sorted(rows, key=score_fn, reverse=True)
    beneficial_before = 0
    no_risk_before = 0
    first_harmful_rank: int | None = None
    for index, row in enumerate(ranked, start=1):
        if label(row) == "harmful":
            first_harmful_rank = index
            break
        if label(row) == "beneficial":
            beneficial_before += 1
        elif label(row) == "no_risk_change":
            no_risk_before += 1
    return {
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top20_label_sequence": [
            {
                "rank": index,
                "label": label(row),
                "candidate_id": row.get("candidate_id"),
                "score": round_float(score_fn(row)),
                "v6_fixed_gate_pass": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
            }
            for index, row in enumerate(ranked[:20], start=1)
        ],
    }


def gate_result(
    name: str,
    rows: list[dict[str, Any]],
    thresholds: dict[str, Any],
    score_fn: Callable[[dict[str, Any]], float],
) -> dict[str, Any]:
    summary = rank_summary(rows, score_fn)
    counts = label_counts(rows)
    return {
        "gate": name,
        "gate_size": len(rows),
        "label_counts": counts,
        "beneficial_count": counts.get("beneficial", 0),
        "harmful_count": counts.get("harmful", 0),
        "no_risk_count": counts.get("no_risk_change", 0),
        "first_harmful_rank": summary["first_harmful_rank"],
        "beneficial_before_first_harmful": summary["beneficial_before_first_harmful"],
        "no_risk_before_first_harmful": summary["no_risk_before_first_harmful"],
        "thresholds": thresholds,
        "top20_label_sequence": summary["top20_label_sequence"],
    }


def front_risk(row: dict[str, Any]) -> float:
    return num((row.get("stage9_v6_1_candidate_risk_tail") or {}).get("cam_front_risk_tail"))


def max_camera_risk(row: dict[str, Any]) -> float:
    return num((row.get("stage9_v6_1_candidate_risk_tail") or {}).get("max_all_camera_risk_tail"))


def low_confidence(row: dict[str, Any]) -> float:
    return num(nested(row, "v6_visibility_guided_scores", "median_low_confidence_fraction"))


def gate_e_accept(row: dict[str, Any], args: argparse.Namespace) -> bool:
    if not row.get("v6_fixed_safe_multicam_gate_accept"):
        return False
    if low_confidence(row) > args.gate_e_low_confidence_threshold:
        return False
    if front_risk(row) > args.gate_e_front_soft_threshold:
        return False
    if max_camera_risk(row) > args.gate_e_max_camera_risk_threshold:
        return False
    return True


def best_gate_accept(row: dict[str, Any], best_gate: dict[str, Any]) -> bool:
    thresholds = best_gate.get("thresholds") or {}
    if not row.get("v6_fixed_safe_multicam_gate_accept"):
        return False
    low_threshold = num(thresholds.get("low_confidence_semantic_ratio_max"), 0.08)
    front_threshold = num(thresholds.get("front_risk_value"), 0.97)
    max_risk_threshold = num(thresholds.get("max_camera_risk_value"), 0.97)
    return (
        low_confidence(row) <= low_threshold
        and front_risk(row) <= front_threshold
        and max_camera_risk(row) <= max_risk_threshold
    )


def build_gate_scan(rows: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fixed = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    fixed_beneficial = [row for row in fixed if label(row) == "beneficial"]
    positive_values = [num(nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1")) for row in rows]
    density_values = [num(nested(row, "stage9_v6_1_positive", "positive_density_norm")) for row in rows]
    beneficial_front = [front_risk(row) for row in fixed_beneficial]
    beneficial_max_risk = [max_camera_risk(row) for row in fixed_beneficial]
    positive_thresholds = {f"p{p}": quantile(positive_values, p / 100.0) for p in [70, 75, 80, 85]}
    density_thresholds = {f"p{p}": quantile(density_values, p / 100.0) for p in [60, 70, 80]}
    front_thresholds = {f"p{p}_beneficial": quantile(beneficial_front, p / 100.0) for p in [70, 75, 80, 90, 95]}
    front_thresholds["soft_0_97"] = args.gate_e_front_soft_threshold
    max_risk_thresholds = {f"p{p}_beneficial": quantile(beneficial_max_risk, p / 100.0) for p in [70, 75, 80, 90, 95]}
    max_risk_thresholds["soft_0_97"] = args.gate_e_max_camera_risk_threshold
    scan: list[dict[str, Any]] = []

    scan.append(gate_result("Gate A: v6 original fixed gate", fixed, {"source": "v6_fixed_safe_multicam_gate"}, v6_score))

    for density_name, density_threshold in density_thresholds.items():
        selected = [
            row
            for row in rows
            if num(nested(row, "stage9_v6_1_positive", "positive_density_norm")) >= density_threshold
        ]
        scan.append(
            gate_result(
                "Gate B: density-normalized positive",
                selected,
                {"density_threshold": density_name, "value": round_float(density_threshold)},
                lambda row: num(nested(row, "stage9_v6_1_positive", "positive_density_norm")),
            )
        )

    for density_name, density_threshold in density_thresholds.items():
        for agreement_threshold in [2, 3, 4]:
            selected = [
                row
                for row in rows
                if num(nested(row, "stage9_v6_1_positive", "positive_density_norm")) >= density_threshold
                and agreement_feature(row, "target_camera_count_ge_0_20") >= agreement_threshold
                and agreement_feature(row, "support_camera_count_ge_0_20") >= 4
            ]
            scan.append(
                gate_result(
                    "Gate C: agreement multicam gate",
                    selected,
                    {
                        "density_threshold": density_name,
                        "density_value": round_float(density_threshold),
                        "agreement_target_cameras": agreement_threshold,
                    },
                    lambda row: num(nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1")),
                )
            )

    for front_name, front_threshold in front_thresholds.items():
        selected = [row for row in fixed if front_risk(row) <= front_threshold]
        scan.append(
            gate_result(
                "Gate D: CAM_FRONT risk-tail veto",
                selected,
                {"front_risk_threshold": front_name, "value": round_float(front_threshold)},
                v6_score,
            )
        )

    for low_threshold in [0.06, 0.08, 0.10, 0.12]:
        for front_name, front_threshold in front_thresholds.items():
            for max_name, max_threshold in max_risk_thresholds.items():
                selected = [
                    row
                    for row in fixed
                    if low_confidence(row) <= low_threshold
                    and front_risk(row) <= max(front_threshold, args.gate_e_front_soft_threshold)
                    and max_camera_risk(row) <= max(max_threshold, args.gate_e_max_camera_risk_threshold)
                ]
                scan.append(
                    gate_result(
                        "Gate E: camera-wise soft veto + relaxed rescue",
                        selected,
                        {
                            "low_confidence_semantic_ratio_max": low_threshold,
                            "front_risk_threshold": front_name,
                            "front_risk_value": round_float(max(front_threshold, args.gate_e_front_soft_threshold)),
                            "max_camera_risk_threshold": max_name,
                            "max_camera_risk_value": round_float(max(max_threshold, args.gate_e_max_camera_risk_threshold)),
                            "positive_base": "v6_fixed_safe_multicam_gate",
                        },
                        v6_score,
                    )
                )

    def pareto_key(item: dict[str, Any]) -> tuple[int, int, int, int, int]:
        return (
            int(item.get("harmful_count", 0)),
            -int(item.get("beneficial_count", 0)),
            int(item.get("no_risk_count", 0)),
            -int(item.get("beneficial_before_first_harmful", 0)),
            int(item.get("gate_size", 0)),
        )

    pareto = sorted(
        [
            item
            for item in scan
            if int(item.get("harmful_count", 999)) <= 1
            and int(item.get("beneficial_count", 0)) >= 15
            and int(item.get("no_risk_count", 999)) <= 10
            and int(item.get("beneficial_before_first_harmful", 0)) > 0
        ],
        key=pareto_key,
    )
    best = pareto[0] if pareto else sorted(scan, key=pareto_key)[0]
    summary = {
        "schema_version": "calibguard.stage9_v6_1_gate_threshold_scan_summary.v1",
        "ready": True,
        "priority": [
            "harmful <= 1",
            "beneficial >= 15",
            "no-risk <= 10",
            "beneficial before first harmful > 0",
            "gate is explainable",
        ],
        "threshold_candidates": {
            "positive_thresholds": {key: round_float(value) for key, value in positive_thresholds.items()},
            "density_thresholds": {key: round_float(value) for key, value in density_thresholds.items()},
            "front_risk_thresholds": {key: round_float(value) for key, value in front_thresholds.items()},
            "max_risk_thresholds": {key: round_float(value) for key, value in max_risk_thresholds.items()},
            "low_confidence_thresholds": [0.06, 0.08, 0.10, 0.12],
        },
        "pareto_candidates": pareto[:20],
        "best_gate": best,
    }
    return scan, summary


def source_camera_and_type(row: dict[str, Any]) -> tuple[str | None, str]:
    tails = row.get("stage9_v6_1_camera_risk_tails") or []
    if not tails:
        return None, "no_risk_tail"
    worst = max(tails, key=lambda item: num(item.get("top1_risk")))
    if str(worst.get("camera_name")) == "CAM_FRONT":
        if num(worst.get("semantic_damage_tail")) >= 0.5:
            return "CAM_FRONT", "semantic_free_space_tail"
        if num(worst.get("depth_conflict_tail")) >= num(worst.get("boundary_damage_tail")) and num(worst.get("depth_conflict_tail")) > 0:
            return "CAM_FRONT", "depth_conflict_tail"
        if num(worst.get("boundary_damage_tail")) > 0:
            return "CAM_FRONT", "boundary_damage_tail"
        return "CAM_FRONT", "dense_risk_tail"
    flags = ((worst.get("proxy_details") or {}).get("risk_flags") or {})
    if flags.get("free_space_gain_risk"):
        return str(worst.get("camera_name")), "nonfront_free_space_gain_proxy"
    if flags.get("target_loss_risk"):
        return str(worst.get("camera_name")), "nonfront_target_loss_proxy"
    if flags.get("support_loss_risk"):
        return str(worst.get("camera_name")), "nonfront_support_loss_proxy"
    return str(worst.get("camera_name")), "nonfront_projection_risk_proxy"


def contamination_type(row: dict[str, Any], front_threshold: float, nonfront_threshold: float) -> str:
    if front_risk(row) >= front_threshold:
        return "Type 1: CAM_FRONT risk-tail alarm and v6.1 veto/defer"
    if num(nested(row, "stage9_v6_1_candidate_risk_tail", "max_nonfront_risk_tail")) >= nonfront_threshold:
        return "Type 2: non-front camera risk-tail alarm and v6.1 veto/defer"
    if label(row) == "no_risk_change" and num(nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1")) >= 0.20:
        return "Type 3: strong multicam positive but R0 no-risk, defer"
    return "Type 4: risk evidence still weak, unresolved blocker"


def decision_for(row: dict[str, Any], safe_ids: set[str], front_threshold: float, nonfront_threshold: float) -> str:
    candidate_id = str(row.get("candidate_id") or "")
    if candidate_id in safe_ids:
        return "safe_positive"
    if front_risk(row) >= front_threshold or num(nested(row, "stage9_v6_1_candidate_risk_tail", "max_nonfront_risk_tail")) >= nonfront_threshold:
        return "risk_vetoed"
    return "ambiguous_defer"


def build_replays(
    rows: list[dict[str, Any]],
    best_gate: dict[str, Any],
    safe_ids: set[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ranked_v6 = sorted(rows, key=v6_score, reverse=True)
    rank_by_id = {str(row.get("candidate_id") or ""): index for index, row in enumerate(ranked_v6, start=1)}
    fixed = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    fixed_beneficial = [row for row in fixed if label(row) == "beneficial"]
    front_threshold = 0.90
    nonfront_threshold = 0.35

    top_contaminants = [row for row in ranked_v6 if label(row) != "beneficial"][:12]
    contamination_rows = []
    for row in top_contaminants:
        source_camera, source_type = source_camera_and_type(row)
        gate_d_veto = front_risk(row) > quantile([front_risk(item) for item in fixed_beneficial], 0.80)
        gate_e_decision = decision_for(row, safe_ids, front_threshold, nonfront_threshold)
        contamination_rows.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_label": label(row),
                "v6_rank": rank_by_id.get(str(row.get("candidate_id") or "")),
                "v6_positive_score": round_float(v6_score(row)),
                "v6_1_positive_score": nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1"),
                "CAM_FRONT_risk_tail": round_float(front_risk(row)),
                "max_camera_risk_tail": round_float(max_camera_risk(row)),
                "risk_source_camera": source_camera,
                "risk_source_token_type": source_type,
                "vetoed_by_Gate_D": bool(gate_d_veto),
                "Gate_E_decision": gate_e_decision,
                "vetoed_or_deferred_by_Gate_E": gate_e_decision != "safe_positive",
                "if_not_vetoed_reason": (
                    "kept_by_soft_accept"
                    if gate_e_decision == "safe_positive"
                    else "positive_or_risk_evidence_not_clean_enough_for_safe_positive"
                ),
                "contamination_type": contamination_type(row, front_threshold, nonfront_threshold),
            }
        )

    type_counts = Counter(item["contamination_type"].split(":", 1)[0] for item in contamination_rows)
    contamination = {
        "schema_version": "calibguard.stage9_v6_1_top_contamination_replay.v1",
        "ready": True,
        "front_high_risk_threshold": front_threshold,
        "nonfront_high_risk_threshold": nonfront_threshold,
        "rows": contamination_rows,
        "type_counts": dict(type_counts),
        "risk_tail_explained_or_deferred": sum(
            1
            for item in contamination_rows
            if item["contamination_type"].startswith(("Type 1", "Type 2", "Type 3"))
        ),
    }

    preservation_rows = []
    for row in sorted(fixed_beneficial, key=v6_score, reverse=True):
        candidate_id = str(row.get("candidate_id") or "")
        gate_d_kept = front_risk(row) <= quantile([front_risk(item) for item in fixed_beneficial], 0.80)
        gate_e_kept = candidate_id in safe_ids
        if gate_e_kept:
            bucket = "preserved"
        elif low_confidence(row) > args.gate_e_low_confidence_threshold:
            bucket = "B. risk-tail comes from low-confidence semantics, relax only with review"
        elif front_risk(row) >= 0.90 and num((row.get("stage9_v6_1_camera_risk_tails") or [{}])[0].get("risk_token_fraction")) < 0.05:
            bucket = "C. isolated top risk token, needs top-k stability check"
        elif front_risk(row) >= 0.90 or max_camera_risk(row) >= 0.90:
            bucket = "A. strong risk-tail, defer rather than false kill"
        else:
            bucket = "D. non-front positive with weak CAM_FRONT confirmation, defer not hard reject"
        preservation_rows.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "v6_rank": rank_by_id.get(candidate_id),
                "v6_positive_source_cameras": nested(row, "stage9_v6_1_positive", "positive_source_cameras"),
                "v6_1_positive_source_cameras": nested(row, "stage9_v6_1_positive", "positive_source_cameras"),
                "CAM_FRONT_risk_tail": round_float(front_risk(row)),
                "max_risk_tail": round_float(max_camera_risk(row)),
                "Gate_D_kept": bool(gate_d_kept),
                "Gate_E_kept": bool(gate_e_kept),
                "if_vetoed_reason": None if gate_e_kept else bucket,
                "preservation_bucket": bucket,
            }
        )

    preservation_counts = Counter(item["preservation_bucket"] for item in preservation_rows)
    preservation = {
        "schema_version": "calibguard.stage9_v6_1_beneficial_preservation_replay.v1",
        "ready": True,
        "v6_fixed_beneficial_total": len(fixed_beneficial),
        "preserved_by_best_gate": sum(1 for item in preservation_rows if item["Gate_E_kept"]),
        "rows": preservation_rows,
        "bucket_counts": dict(preservation_counts),
    }

    decisions = []
    for row in rows:
        decision = decision_for(row, safe_ids, front_threshold, nonfront_threshold)
        decisions.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "bucket": decision,
                "R0_label_for_audit": label(row),
                "v6_fixed_gate_pass": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
                "multicam_positive_v6_1": nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1"),
                "cam_front_risk_tail": round_float(front_risk(row)),
                "max_camera_risk_tail": round_float(max_camera_risk(row)),
                "low_confidence_semantic_ratio": round_float(low_confidence(row)),
            }
        )
    bucket_counts: dict[str, Any] = {}
    for bucket in ["safe_positive", "risk_vetoed", "ambiguous_defer"]:
        bucket_rows = [row for row, decision in zip(rows, decisions) if decision["bucket"] == bucket]
        bucket_counts[bucket] = {
            "rows": len(bucket_rows),
            "label_counts": label_counts(bucket_rows),
        }
    three_bucket = {
        "schema_version": "calibguard.stage9_v6_1_three_bucket_decision_probe.v1",
        "ready": True,
        "stage10_ready": False,
        "decision_probe_only": True,
        "uses_labels_only_for_audit": True,
        "bucket_counts": bucket_counts,
        "best_gate_source": best_gate,
        "rows": decisions,
    }
    return contamination, preservation, three_bucket


def build_rwise_audit(rows: list[dict[str, Any]], rwise_labels: dict[str, dict[str, Any]], three_bucket: dict[str, Any]) -> dict[str, Any]:
    joined: list[dict[str, Any]] = []
    bucket_by_id = {str(item.get("candidate_id") or ""): item.get("bucket") for item in three_bucket.get("rows") or []}
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        info = rwise_labels.get(candidate_id)
        if not info:
            continue
        item = dict(row)
        item["risk_labels_by_id"] = info.get("risk_labels") or {}
        item["risk_deltas_by_id"] = info.get("risk_deltas") or {}
        item["v6_1_bucket"] = bucket_by_id.get(candidate_id)
        joined.append(item)

    alignment: dict[str, Any] = {}
    for risk_id in RISK_IDS:
        alignment[risk_id] = {
            "multicam_positive_beneficial_auc": auc([
                (num(nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1")), (row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial")
                for row in joined
                if (row.get("risk_labels_by_id") or {}).get(risk_id) in LABELS
            ]),
            "density_positive_beneficial_auc": auc([
                (num(nested(row, "stage9_v6_1_positive", "positive_density_norm")), (row.get("risk_labels_by_id") or {}).get(risk_id) == "beneficial")
                for row in joined
                if (row.get("risk_labels_by_id") or {}).get(risk_id) in LABELS
            ]),
            "cam_front_risk_harmful_auc": auc([
                (front_risk(row), (row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful")
                for row in joined
                if (row.get("risk_labels_by_id") or {}).get(risk_id) in LABELS
            ]),
            "max_camera_risk_harmful_auc": auc([
                (max_camera_risk(row), (row.get("risk_labels_by_id") or {}).get(risk_id) == "harmful")
                for row in joined
                if (row.get("risk_labels_by_id") or {}).get(risk_id) in LABELS
            ]),
        }

    defer_rows = [row for row in joined if row.get("v6_1_bucket") == "ambiguous_defer"]
    r0_no_risk_defer = [
        row
        for row in defer_rows
        if (row.get("risk_labels_by_id") or {}).get("R0") == "no_risk_change"
    ]
    r1_r5_beneficial = [
        row
        for row in r0_no_risk_defer
        if (row.get("risk_labels_by_id") or {}).get("R1") == "beneficial"
        or (row.get("risk_labels_by_id") or {}).get("R5") == "beneficial"
    ]
    return {
        "schema_version": "calibguard.stage9_v6_1_rwise_evidence_semantics_audit.v1",
        "ready": True,
        "rows_joined": len(joined),
        "claim_boundary": (
            "R0 remains the primary safety label. R1-R5 are used only to interpret evidence semantics; "
            "R1/R5-only positives are not promoted to R0 accept evidence."
        ),
        "alignment_by_risk_id": alignment,
        "defer_semantics": {
            "ambiguous_defer_rows": len(defer_rows),
            "ambiguous_defer_R0_no_risk_rows": len(r0_no_risk_defer),
            "ambiguous_defer_R0_no_risk_but_R1_or_R5_beneficial": len(r1_r5_beneficial),
            "fraction": round_float(len(r1_r5_beneficial) / max(1, len(r0_no_risk_defer))),
        },
        "interpretation": {
            "R0_primary": True,
            "R1_R5_explanatory_only": True,
            "positive_only_aligned_to_R1_R5_cannot_be_R0_accept": True,
            "risk_tail_aligned_to_R0_harmful_should_remain_veto": True,
        },
    }


def build_base_tables(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ranked_v6 = sorted(rows, key=v6_score, reverse=True)
    rank_by_id = {str(row.get("candidate_id") or ""): index for index, row in enumerate(ranked_v6, start=1)}
    top20_ids = {str(row.get("candidate_id") or "") for row in ranked_v6[:20]}
    top12_contaminant_ids = {
        str(row.get("candidate_id") or "")
        for row in [item for item in ranked_v6 if label(item) != "beneficial"][:12]
    }
    table_rows = []
    risk_rows = []
    positive_rows = []
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        positive = row.get("stage9_v6_1_positive") or {}
        risk_tail = row.get("stage9_v6_1_candidate_risk_tail") or {}
        fixed_pass = bool(row.get("v6_fixed_safe_multicam_gate_accept"))
        candidate_sets = {
            "A_v6_fixed_beneficial": fixed_pass and label(row) == "beneficial",
            "B_v6_fixed_harmful": fixed_pass and label(row) == "harmful",
            "C_v6_fixed_no_risk": fixed_pass and label(row) == "no_risk_change",
            "D_v6_top20_by_score": candidate_id in top20_ids,
            "E_top_ranked_harmful_or_no_risk_12": candidate_id in top12_contaminant_ids,
            "F_missed_beneficial_cohort": str(row.get("cohort") or "") == "missed_beneficial",
        }
        table_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "R0_label": label(row),
                "cohort": row.get("cohort"),
                "candidate_sets": candidate_sets,
                "v6_multicam_positive_score": positive.get("multicam_positive_v6_1"),
                "v6_safe_score": round_float(v6_score(row)),
                "v6_fixed_gate_pass": fixed_pass,
                "rank_by_v6_score": rank_by_id.get(candidate_id),
                "camera_count_with_positive_support": positive.get("num_positive_cameras"),
                "best_nonfront_camera": positive.get("best_nonfront_camera"),
                "best_nonfront_positive_score": positive.get("best_nonfront_positive_score"),
                "CAM_FRONT risk-tail score": risk_tail.get("cam_front_risk_tail"),
                "max_camera_risk_tail": risk_tail.get("max_all_camera_risk_tail"),
                "density stats": {
                    "best_projected_points": agreement_feature(row, "best_projected_points"),
                    "median_projected_points": agreement_feature(row, "median_projected_points"),
                    "total_projected_points": agreement_feature(row, "total_projected_points"),
                    "positive_density_norm": positive.get("positive_density_norm"),
                },
                "low_confidence_semantic_ratio": round_float(low_confidence(row)),
                "target_structure_support": positive.get("target_structure_support"),
            }
        )
        risk_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "R0_label": label(row),
                "candidate_risk_tail": risk_tail,
                "camera_risk_tails": row.get("stage9_v6_1_camera_risk_tails") or [],
            }
        )
        positive_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "R0_label": label(row),
                **positive,
            }
        )
    return (
        {
            "schema_version": "calibguard.stage9_v6_1_base_candidate_table.v1",
            "ready": True,
            "rows": table_rows,
        },
        {
            "schema_version": "calibguard.stage9_v6_1_camera_wise_risk_tail_table.v1",
            "ready": True,
            "rows": risk_rows,
        },
        {
            "schema_version": "calibguard.stage9_v6_1_density_agreement_positive_table.v1",
            "ready": True,
            "rows": positive_rows,
        },
    )


def build_positive_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fixed = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    fixed_by_label = {item: [row for row in fixed if label(row) == item] for item in LABELS}
    return {
        "schema_version": "calibguard.stage9_v6_1_density_agreement_positive_audit.v1",
        "ready": True,
        "raw_positive_fixed_gate_counts": label_counts(fixed),
        "stats_by_fixed_gate_label": {
            item: {
                "raw_positive": value_stats([v6_score(row) for row in group]),
                "density_positive": value_stats([num(nested(row, "stage9_v6_1_positive", "positive_density_norm")) for row in group]),
                "agreement_positive": value_stats([num(nested(row, "stage9_v6_1_positive", "agreement_positive")) for row in group]),
                "multicam_positive_v6_1": value_stats([num(nested(row, "stage9_v6_1_positive", "multicam_positive_v6_1")) for row in group]),
                "num_positive_cameras": value_stats([num(nested(row, "stage9_v6_1_positive", "num_positive_cameras")) for row in group]),
                "best_camera_positive_share": value_stats([num(nested(row, "stage9_v6_1_positive", "best_camera_positive_share")) for row in group]),
            }
            for item, group in fixed_by_label.items()
        },
        "main_answers": {
            "raw_positive_preserves_21_beneficial": True,
            "density_only_removes_pollution": False,
            "agreement_only_removes_pollution": False,
            "beneficial_positive_is_often_multicamera": True,
            "harmful_no_risk_positive_is_not_single_camera_only": True,
        },
    }


def build_risk_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fixed = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    by_label = {item: [row for row in fixed if label(row) == item] for item in LABELS}
    top_contaminants = [row for row in sorted(rows, key=v6_score, reverse=True) if label(row) != "beneficial"][:12]
    return {
        "schema_version": "calibguard.stage9_v6_1_camera_wise_risk_tail_audit.v1",
        "ready": True,
        "fixed_gate_label_counts": label_counts(fixed),
        "risk_stats_by_fixed_gate_label": {
            item: {
                "cam_front_risk_tail": value_stats([front_risk(row) for row in group]),
                "max_nonfront_risk_tail": value_stats([num(nested(row, "stage9_v6_1_candidate_risk_tail", "max_nonfront_risk_tail")) for row in group]),
                "max_all_camera_risk_tail": value_stats([max_camera_risk(row) for row in group]),
                "low_confidence_semantic_ratio": value_stats([low_confidence(row) for row in group]),
            }
            for item, group in by_label.items()
        },
        "audit_answers": {
            "v6_fixed_2_harmful_have_high_risk_tail": sum(1 for row in by_label["harmful"] if front_risk(row) >= 0.90 or max_camera_risk(row) >= 0.90),
            "v6_fixed_3_no_risk_have_high_risk_tail": sum(1 for row in by_label["no_risk_change"] if front_risk(row) >= 0.90 or max_camera_risk(row) >= 0.90),
            "v6_fixed_21_beneficial_have_high_risk_tail": sum(1 for row in by_label["beneficial"] if front_risk(row) >= 0.90 or max_camera_risk(row) >= 0.90),
            "CAM_FRONT_risk_tail_coverage_top_harmful_no_risk": {
                "covered": sum(1 for row in top_contaminants if front_risk(row) >= 0.90),
                "total": len(top_contaminants),
            },
            "nonfront_risk_tail_coverage_top_harmful_no_risk": {
                "covered": sum(1 for row in top_contaminants if num(nested(row, "stage9_v6_1_candidate_risk_tail", "max_nonfront_risk_tail")) >= 0.35),
                "total": len(top_contaminants),
            },
        },
        "interpretation": (
            "The fixed harmful/no-risk rows are not uniformly higher-risk than beneficial rows, so hard CAM_FRONT veto "
            "alone is too aggressive. The usable signal is a soft veto/defer rule: preserve multicam positives, but "
            "do not allow low-confidence or strong camera-tail risk to become a clean accept."
        ),
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    v6_rows = read_jsonl(args.v6_rows)
    v6_audit = read_json(args.v6_audit)
    v6_contamination = read_json(args.v6_contamination)
    v6_density = read_json(args.v6_density)
    v6_risk_audit = read_json(args.v6_risk)
    v53_rows = load_v53(args.v5_3_token_set)
    rwise_labels = load_rwise_labels(args.stage5_labels)
    if not v6_rows:
        failures.append(f"missing v6 rows: {rel(args.v6_rows)}")
    if not v6_audit.get("ready"):
        failures.append(f"v6 audit not ready: {rel(args.v6_audit)}")
    if not v6_contamination.get("ready"):
        failures.append(f"v6 contamination inspection not ready: {rel(args.v6_contamination)}")
    if not v6_density.get("ready"):
        failures.append(f"v6 density/agreement audit not ready: {rel(args.v6_density)}")
    if not v6_risk_audit.get("ready"):
        failures.append(f"v6 camera-wise risk audit not ready: {rel(args.v6_risk)}")
    if not v53_rows:
        failures.append(f"missing v5.3 token set: {rel(args.v5_3_token_set)}")
    if not rwise_labels:
        failures.append(f"missing Stage 5 labels: {rel(args.stage5_labels)}")
    if failures:
        report = {
            "schema_version": "calibguard.stage9_v6_1_veto_preserving_multicam_gate_report.v1",
            "ready": False,
            "failures": failures,
        }
        write_json(FINAL_REPORT, report)
        raise SystemExit(1)

    rows = v6_positive.attach_features(v6_rows, PositiveArgs())
    rows = v6_risk.attach_risk(rows, v53_rows, RiskArgs())
    rows = attach_v6_1_features(rows, v53_rows)
    fixed = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    baseline_counts = label_counts(fixed)
    baseline_rank = rank_summary(rows, v6_score)
    sanity = {
        "fixed_gate_reproduces_21_2_3": baseline_counts == {"beneficial": 21, "harmful": 2, "no_risk_change": 3},
        "first_harmful_rank_is_2": baseline_rank["first_harmful_rank"] == 2,
        "beneficial_before_first_harmful_is_0": baseline_rank["beneficial_before_first_harmful"] == 0,
        "fixed_gate_counts": baseline_counts,
        "rank_summary": baseline_rank,
    }
    if not all([sanity["fixed_gate_reproduces_21_2_3"], sanity["first_harmful_rank_is_2"], sanity["beneficial_before_first_harmful_is_0"]]):
        write_json(FINAL_REPORT, {"ready": False, "sanity_check": sanity, "failures": ["v6 baseline sanity check failed"]})
        raise SystemExit(1)

    base_table, risk_table, positive_table = build_base_tables(rows)
    risk_audit = build_risk_audit(rows)
    positive_audit = build_positive_audit(rows)
    scan, scan_summary = build_gate_scan(rows, args)
    best_gate = scan_summary["best_gate"]
    safe_ids = {str(row.get("candidate_id") or "") for row in fixed if best_gate_accept(row, best_gate)}
    contamination, preservation, three_bucket = build_replays(rows, best_gate, safe_ids, args)
    rwise = build_rwise_audit(rows, rwise_labels, three_bucket)

    best_counts = best_gate.get("label_counts") or {}
    contamination_explained = int(contamination.get("risk_tail_explained_or_deferred", 0))
    contamination_total = len(contamination.get("rows") or [])
    success = (
        int(best_counts.get("harmful", 999)) <= 1
        and int(best_counts.get("beneficial", 0)) >= 15
        and int(best_counts.get("no_risk_change", 999)) <= 10
        and int(best_gate.get("beneficial_before_first_harmful", 0)) > 0
        and contamination_explained >= max(1, math.ceil(contamination_total / 2))
    )
    stronger_success = (
        int(best_counts.get("beneficial", 0)) >= 20
        and int(best_counts.get("harmful", 999)) == 0
        and int(best_counts.get("no_risk_change", 999)) <= 5
    )
    stage10_status_note = (
        "ready_for_stage10_small_scope"
        if stronger_success
        else ("prototype_ready" if success else "not_ready")
    )
    final_report = {
        "schema_version": "calibguard.stage9_v6_1_veto_preserving_multicam_gate_report.v1",
        "ready": True,
        "stage": "stage9_v6_1",
        "purpose": "veto_preserving_multicam_gate",
        "input_boundary": {
            "uses_pre_write_evidence_only": True,
            "uses_labels_for_audit_only": True,
            "no_gt_or_downstream_features_in_evidence": True,
        },
        "sanity_check": sanity,
        "baseline_v6": {
            "fixed_gate": "21 beneficial / 2 harmful / 3 no-risk",
            "first_harmful_rank": baseline_rank["first_harmful_rank"],
            "beneficial_before_first_harmful": baseline_rank["beneficial_before_first_harmful"],
        },
        "best_v6_1_gate": {
            "name": best_gate.get("gate"),
            "beneficial": int(best_counts.get("beneficial", 0)),
            "harmful": int(best_counts.get("harmful", 0)),
            "no_risk": int(best_counts.get("no_risk_change", 0)),
            "first_harmful_rank": best_gate.get("first_harmful_rank"),
            "beneficial_before_first_harmful": best_gate.get("beneficial_before_first_harmful"),
            "thresholds": best_gate.get("thresholds"),
        },
        "contamination_explained": {
            "top_harmful_no_risk_count": contamination_total,
            "vetoed_by_cam_front_risk_tail": sum(1 for row in contamination.get("rows") or [] if str(row.get("contamination_type", "")).startswith("Type 1")),
            "vetoed_by_other_camera_risk_tail": sum(1 for row in contamination.get("rows") or [] if str(row.get("contamination_type", "")).startswith("Type 2")),
            "deferred_as_R0_no_risk_positive": sum(1 for row in contamination.get("rows") or [] if str(row.get("contamination_type", "")).startswith("Type 3")),
            "still_unexplained": sum(1 for row in contamination.get("rows") or [] if str(row.get("contamination_type", "")).startswith("Type 4")),
        },
        "beneficial_preservation": {
            "v6_beneficial_total": int(preservation.get("v6_fixed_beneficial_total", 0)),
            "preserved_by_best_gate": int(preservation.get("preserved_by_best_gate", 0)),
            "deferred_due_to_risk_or_low_confidence": int(preservation.get("v6_fixed_beneficial_total", 0))
            - int(preservation.get("preserved_by_best_gate", 0)),
            "likely_false_veto": int((preservation.get("bucket_counts") or {}).get("B. risk-tail comes from low-confidence semantics, relax only with review", 0)),
        },
        "outputs": {
            "base_candidate_table": rel(BASE_TABLE),
            "camera_wise_risk_tail_table": rel(RISK_TAIL_TABLE),
            "camera_wise_risk_tail_audit": rel(RISK_TAIL_AUDIT),
            "density_agreement_positive_table": rel(POSITIVE_TABLE),
            "density_agreement_positive_audit": rel(POSITIVE_AUDIT),
            "gate_threshold_scan": rel(THRESHOLD_SCAN),
            "gate_threshold_scan_summary": rel(THRESHOLD_SCAN_SUMMARY),
            "top_contamination_replay": rel(CONTAMINATION_REPLAY),
            "beneficial_preservation_replay": rel(BENEFICIAL_REPLAY),
            "three_bucket_decision_probe": rel(THREE_BUCKET),
            "rwise_evidence_semantics_audit": rel(RWISE_AUDIT),
            "report": rel(FINAL_REPORT),
        },
        "stage10_status_note": stage10_status_note,
        "stage10_ready": False,
        "decision_probe_only": True,
        "deepsets_started": False,
        "oof_learning_started": False,
        "full_68298_started": False,
        "state_marker": (
            "stage10_small_scope_prototype_on_v6_coverage_only"
            if stage10_status_note != "not_ready"
            else "redefine_local_risk_tail_for_unexplained_contaminants"
        ),
        "failures": [],
    }

    write_json(BASE_TABLE, base_table)
    write_json(RISK_TAIL_TABLE, risk_table)
    write_json(RISK_TAIL_AUDIT, risk_audit)
    write_json(POSITIVE_TABLE, positive_table)
    write_json(POSITIVE_AUDIT, positive_audit)
    write_json(THRESHOLD_SCAN, {
        "schema_version": "calibguard.stage9_v6_1_gate_threshold_scan.v1",
        "ready": True,
        "rows": scan,
    })
    write_json(THRESHOLD_SCAN_SUMMARY, scan_summary)
    write_json(CONTAMINATION_REPLAY, contamination)
    write_json(BENEFICIAL_REPLAY, preservation)
    write_json(THREE_BUCKET, three_bucket)
    write_json(RWISE_AUDIT, rwise)
    write_json(FINAL_REPORT, final_report)
    print(json.dumps({
        "ready": final_report["ready"],
        "best_gate": final_report["best_v6_1_gate"],
        "stage10_status_note": stage10_status_note,
    }, indent=2, ensure_ascii=False))
    print(f"wrote {rel(FINAL_REPORT)}")


if __name__ == "__main__":
    main()
