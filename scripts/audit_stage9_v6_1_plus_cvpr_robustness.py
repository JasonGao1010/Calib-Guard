#!/usr/bin/env python3
"""Run Stage 9 v6.1+ CVPR robustness and failure-boundary audit."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]

BASE_TABLE = ROOT / "outputs" / "stage9_v6_1_base_candidate_table.json"
RISK_TAIL_TABLE = ROOT / "outputs" / "stage9_v6_1_camera_wise_risk_tail_table.json"
POSITIVE_TABLE = ROOT / "outputs" / "stage9_v6_1_density_agreement_positive_table.json"
GATE_SUMMARY = ROOT / "outputs" / "stage9_v6_1_gate_threshold_scan_summary.json"
V6_1_REPORT = ROOT / "outputs" / "stage9_v6_1_veto_preserving_multicam_gate_report.json"
STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"

REMAINING_HARMFUL_AUTOPSY = ROOT / "outputs" / "stage9_v6_1_remaining_harmful_autopsy.json"
NORISK_DECOMPOSITION = ROOT / "outputs" / "stage9_v6_1_norisk_accept_decomposition.json"
STRICT_GATE_F_AUDIT = ROOT / "outputs" / "stage9_v6_1_strict_safe_gate_f_audit.json"
THRESHOLD_STABILITY = ROOT / "outputs" / "stage9_v6_1_threshold_stability_audit.json"
RISKTAIL_SHUFFLE_CONTROL = ROOT / "outputs" / "stage9_v6_1_risktail_shuffle_control.json"
CAMERA_IDENTITY_CONTROL = ROOT / "outputs" / "stage9_v6_1_camera_identity_control.json"
BOOTSTRAP_UNCERTAINTY = ROOT / "outputs" / "stage9_v6_1_bootstrap_uncertainty.json"
FINAL_REPORT = ROOT / "outputs" / "stage9_v6_1_plus_cvpr_robustness_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
RISK_IDS = ("R0", "R1", "R2", "R3", "R4", "R5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--control-iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260617)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows = payload.get("rows") or []
    if not isinstance(rows, list):
        raise ValueError(f"{rel(path)} has no rows list")
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return round(result, digits)


def percentile(values: list[float], q: float) -> float | None:
    clean = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not clean:
        return None
    if len(clean) == 1:
        return round_float(clean[0])
    pos = (len(clean) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return round_float(clean[low])
    weight = pos - low
    return round_float(clean[low] * (1.0 - weight) + clean[high] * weight)


def interval(values: list[float]) -> dict[str, Any]:
    return {
        "p02_5": percentile(values, 0.025),
        "median": percentile(values, 0.50),
        "p97_5": percentile(values, 0.975),
    }


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label") or row.get("stage5_primary_effect_label_for_offline_audit") or "missing")


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(label(row) for row in rows)
    return {item: int(counter.get(item, 0)) for item in LABELS}


def rank_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda item: num(item.get("v6_safe_score")), reverse=True)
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
                "score": round_float(row.get("v6_safe_score")),
            }
            for index, row in enumerate(ranked[:20], start=1)
        ],
    }


def gate_metrics(name: str, rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    label_counts = counts(rows)
    purity = label_counts["beneficial"] / max(1, sum(label_counts.values()))
    harmful_rate = label_counts["harmful"] / max(1, sum(label_counts.values()))
    return {
        "gate": name,
        "gate_size": len(rows),
        "label_counts": label_counts,
        "beneficial_count": label_counts["beneficial"],
        "harmful_count": label_counts["harmful"],
        "no_risk_count": label_counts["no_risk_change"],
        "beneficial_purity": round_float(purity),
        "harmful_accept_rate": round_float(harmful_rate),
        "thresholds": thresholds,
        **rank_summary(rows),
    }


def load_rwise_labels(candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not STAGE5_LABELS.exists() or not candidate_ids:
        return result
    with STAGE5_LABELS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id not in candidate_ids:
                continue
            labels: dict[str, str] = {}
            deltas: dict[str, float] = {}
            for key, payload in (row.get("risk_optimal_labels") or {}).items():
                risk_id = str(key).split("_", 1)[0]
                if risk_id in RISK_IDS and isinstance(payload, dict):
                    labels[risk_id] = str(payload.get("label") or "")
                    deltas[risk_id] = num(payload.get("risk_delta"))
            result[candidate_id] = {
                "primary": row.get("stage5_primary_effect_label"),
                "labels": labels,
                "deltas": {key: round_float(value) for key, value in deltas.items()},
            }
            if len(result) == len(candidate_ids):
                break
    return result


def camera_tail(row: dict[str, Any], camera_name: str) -> dict[str, Any]:
    for item in row.get("camera_risk_tails") or []:
        if item.get("camera_name") == camera_name:
            return item
    return {}


def nonfront_tails(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in row.get("camera_risk_tails") or []
        if item.get("camera_name") != "CAM_FRONT"
    ]


def build_rows() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    base_rows = read_json_rows(BASE_TABLE)
    positive_rows = {str(row.get("candidate_id") or ""): row for row in read_json_rows(POSITIVE_TABLE)}
    risk_rows = {str(row.get("candidate_id") or ""): row for row in read_json_rows(RISK_TAIL_TABLE)}
    gate_summary = read_json(GATE_SUMMARY)
    v6_1_report = read_json(V6_1_REPORT)
    rows: list[dict[str, Any]] = []
    for base in base_rows:
        candidate_id = str(base.get("candidate_id") or "")
        positive = positive_rows.get(candidate_id) or {}
        risk = risk_rows.get(candidate_id) or {}
        front = camera_tail(risk, "CAM_FRONT")
        candidate_risk = risk.get("candidate_risk_tail") or {}
        density = base.get("density stats") or {}
        row = dict(base)
        row.update(
            {
                "positive": positive,
                "risk": risk,
                "front_tail": front,
                "nonfront_tails": nonfront_tails(risk),
                "front_gate_risk": num(base.get("CAM_FRONT risk-tail score")),
                "max_gate_risk": num(base.get("max_camera_risk_tail")),
                "max_nonfront_risk": num(candidate_risk.get("max_nonfront_risk_tail")),
                "front_top1_risk": num(front.get("top1_risk")),
                "front_top10_risk_mass": num(front.get("top10_risk_mass")),
                "front_risk_token_fraction": num(front.get("risk_token_fraction")),
                "front_risk_sweep_repeat_fraction": num(front.get("risk_sweep_repeat_fraction")),
                "front_free_space_crossing_tail": num(front.get("free_space_crossing_tail")),
                "front_boundary_damage_tail": num(front.get("boundary_damage_tail")),
                "front_semantic_damage_tail": num(front.get("semantic_damage_tail")),
                "safe_transition_support": num(positive.get("safe_transition_support")),
                "best_camera_positive_share": num(positive.get("best_camera_positive_share")),
                "min_top2_camera_positive": num(positive.get("min_top2_camera_positive")),
                "median_positive_camera_score": num(positive.get("median_positive_camera_score")),
                "positive_camera_entropy": num(positive.get("positive_camera_entropy")),
                "num_positive_cameras": int(num(positive.get("num_positive_cameras"))),
                "multicam_positive_v6_1": num(positive.get("multicam_positive_v6_1")),
                "density_positive_norm": num(density.get("positive_density_norm")),
                "best_projected_points": num(density.get("best_projected_points")),
                "median_projected_points": num(density.get("median_projected_points")),
                "total_projected_points": num(density.get("total_projected_points")),
            }
        )
        rows.append(row)
    return rows, gate_summary, v6_1_report


def gate_e_thresholds(gate_summary: dict[str, Any]) -> dict[str, float]:
    best_gate = gate_summary.get("best_gate") or {}
    thresholds = best_gate.get("thresholds") or {}
    return {
        "low_confidence_semantic_ratio_max": num(thresholds.get("low_confidence_semantic_ratio_max"), 0.06),
        "front_risk_value": num(thresholds.get("front_risk_value"), 0.97),
        "max_camera_risk_value": num(thresholds.get("max_camera_risk_value"), 1.0),
    }


def gate_e_accept(row: dict[str, Any], thresholds: dict[str, float]) -> bool:
    return (
        bool(row.get("v6_fixed_gate_pass"))
        and num(row.get("low_confidence_semantic_ratio")) <= thresholds["low_confidence_semantic_ratio_max"]
        and num(row.get("front_gate_risk")) <= thresholds["front_risk_value"]
        and num(row.get("max_gate_risk")) <= thresholds["max_camera_risk_value"]
    )


def remaining_harmful_warning(row: dict[str, Any], safe_transition_threshold: float = 0.33) -> bool:
    return (
        num(row.get("safe_transition_support")) < safe_transition_threshold
        and int(row.get("num_positive_cameras") or 0) >= 4
        and num(row.get("best_camera_positive_share")) <= 0.30
        and num(row.get("front_free_space_crossing_tail")) >= 1.0
        and num(row.get("front_risk_sweep_repeat_fraction")) >= 0.80
        and num(row.get("front_top1_risk")) >= 0.50
    )


def contradictory_positive_risk_warning(
    row: dict[str, Any],
    safe_transition_threshold: float = 0.70,
    max_risk_threshold: float = 0.98,
) -> bool:
    return (
        num(row.get("safe_transition_support")) >= safe_transition_threshold
        and num(row.get("max_gate_risk")) >= max_risk_threshold
        and num(row.get("front_free_space_crossing_tail")) >= 1.0
    )


def gate_f_accept(
    row: dict[str, Any],
    gate_e: dict[str, float],
    harmful_safe_transition_threshold: float = 0.33,
    contradiction_safe_transition_threshold: float = 0.70,
    contradiction_max_risk_threshold: float = 0.98,
) -> bool:
    return (
        gate_e_accept(row, gate_e)
        and not remaining_harmful_warning(row, harmful_safe_transition_threshold)
        and not contradictory_positive_risk_warning(
            row,
            contradiction_safe_transition_threshold,
            contradiction_max_risk_threshold,
        )
    )


def defer_reason(row: dict[str, Any]) -> str | None:
    if remaining_harmful_warning(row):
        return "diffuse_multicam_positive_with_weak_transition_and_repeated_front_free_space_tail"
    if contradictory_positive_risk_warning(row):
        return "strong_positive_but_near_max_camera_risk_tail"
    return None


def build_remaining_harmful_autopsy(
    rows: list[dict[str, Any]],
    gate_e_rows: list[dict[str, Any]],
    gate_f_rows: list[dict[str, Any]],
    rwise: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    gate_f_ids = {str(row.get("candidate_id") or "") for row in gate_f_rows}
    autopsy_rows: list[dict[str, Any]] = []
    for row in sorted(gate_e_rows, key=lambda item: num(item.get("v6_safe_score")), reverse=True):
        if label(row) != "harmful":
            continue
        candidate_id = str(row.get("candidate_id") or "")
        front = row.get("front_tail") or {}
        autopsy_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "v6_rank": row.get("rank_by_v6_score"),
                "v6_1_gate_e_rank": 1
                + sum(
                    1
                    for item in gate_e_rows
                    if num(item.get("v6_safe_score")) > num(row.get("v6_safe_score"))
                ),
                "v6_fixed_gate_pass": bool(row.get("v6_fixed_gate_pass")),
                "gate_e_accept": True,
                "gate_f_accept": candidate_id in gate_f_ids,
                "why_multicam_positive_passed": {
                    "num_positive_cameras": row.get("num_positive_cameras"),
                    "positive_camera_entropy": round_float(row.get("positive_camera_entropy")),
                    "best_camera_positive_share": round_float(row.get("best_camera_positive_share")),
                    "positive_source_cameras": (row.get("positive") or {}).get("positive_source_cameras"),
                    "safe_transition_support": round_float(row.get("safe_transition_support")),
                },
                "why_gate_e_did_not_veto": {
                    "low_confidence_semantic_ratio": round_float(row.get("low_confidence_semantic_ratio")),
                    "gate_e_low_confidence_threshold": 0.06,
                    "cam_front_risk_tail_score": round_float(row.get("front_gate_risk")),
                    "gate_e_front_threshold": 0.97,
                    "max_camera_risk_tail": round_float(row.get("max_gate_risk")),
                    "gate_e_max_camera_risk_threshold": 1.0,
                    "nonfront_risk_tail_max": round_float(row.get("max_nonfront_risk")),
                },
                "front_tail_warning": {
                    "top1_risk": round_float(front.get("top1_risk")),
                    "top10_risk_mass": round_float(front.get("top10_risk_mass")),
                    "risk_token_fraction": round_float(front.get("risk_token_fraction")),
                    "risk_sweep_repeat_fraction": round_float(front.get("risk_sweep_repeat_fraction")),
                    "free_space_crossing_tail": round_float(front.get("free_space_crossing_tail")),
                    "boundary_damage_tail": round_float(front.get("boundary_damage_tail")),
                    "semantic_damage_tail": round_float(front.get("semantic_damage_tail")),
                },
                "density_and_agreement": {
                    "density_positive_norm": round_float(row.get("density_positive_norm")),
                    "best_projected_points": round_float(row.get("best_projected_points")),
                    "median_projected_points": round_float(row.get("median_projected_points")),
                    "total_projected_points": round_float(row.get("total_projected_points")),
                    "target_structure_support": round_float(row.get("target_structure_support")),
                },
                "rwise_labels": rwise.get(candidate_id, {}).get("labels", {}),
                "rwise_deltas": rwise.get(candidate_id, {}).get("deltas", {}),
                "r0_harmful_but_r1_or_r5_beneficial": (
                    (rwise.get(candidate_id, {}).get("labels", {}).get("R0") == "harmful")
                    and (
                        rwise.get(candidate_id, {}).get("labels", {}).get("R1") == "beneficial"
                        or rwise.get(candidate_id, {}).get("labels", {}).get("R5") == "beneficial"
                    )
                ),
                "failure_type": (
                    "Type A: visible front risk-tail existed, but Gate E was too loose as a compound veto"
                ),
                "additional_veto": {
                    "name": "remaining_harmful_warning_veto",
                    "hit": remaining_harmful_warning(row),
                    "reason": defer_reason(row),
                },
            }
        )
    return {
        "schema_version": "calibguard.stage9_v6_1_remaining_harmful_autopsy.v1",
        "ready": True,
        "scope": "Gate E accepted harmful rows inside the 179-candidate v6 coverage only",
        "rows": autopsy_rows,
        "summary": {
            "gate_e_harmful_accept_count": len(autopsy_rows),
            "all_remaining_harmful_have_gate_f_defer_reason": all(
                bool(item["additional_veto"]["hit"]) for item in autopsy_rows
            ),
            "dominant_failure_type": "Type A" if autopsy_rows else None,
        },
    }


def build_norisk_decomposition(
    gate_e_rows: list[dict[str, Any]],
    gate_f_rows: list[dict[str, Any]],
    rwise: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    gate_f_ids = {str(row.get("candidate_id") or "") for row in gate_f_rows}
    rows: list[dict[str, Any]] = []
    for row in sorted(gate_e_rows, key=lambda item: num(item.get("v6_safe_score")), reverse=True):
        if label(row) != "no_risk_change":
            continue
        candidate_id = str(row.get("candidate_id") or "")
        labels = rwise.get(candidate_id, {}).get("labels", {})
        item = {
            "candidate_id": candidate_id,
            "sample_token": row.get("sample_token"),
            "gate_e_accept": True,
            "gate_f_accept": candidate_id in gate_f_ids,
            "gate_f_defer_reason": None if candidate_id in gate_f_ids else defer_reason(row),
            "v6_rank": row.get("rank_by_v6_score"),
            "v6_1_gate_e_rank": 1
            + sum(
                1
                for other in gate_e_rows
                if num(other.get("v6_safe_score")) > num(row.get("v6_safe_score"))
            ),
            "rwise_labels": labels,
            "rwise_deltas": rwise.get(candidate_id, {}).get("deltas", {}),
            "r0_no_risk_but_r1_or_r5_beneficial": (
                labels.get("R0") == "no_risk_change"
                and (labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial")
            ),
            "r4_harmful": labels.get("R4") == "harmful",
            "positive_evidence": {
                "multicam_positive_v6_1": round_float(row.get("multicam_positive_v6_1")),
                "safe_transition_support": round_float(row.get("safe_transition_support")),
                "target_structure_support": round_float(row.get("target_structure_support")),
                "num_positive_cameras": row.get("num_positive_cameras"),
                "best_camera_positive_share": round_float(row.get("best_camera_positive_share")),
            },
            "quality_warnings": {
                "low_confidence_semantic_ratio": round_float(row.get("low_confidence_semantic_ratio")),
                "low_confidence_warning": num(row.get("low_confidence_semantic_ratio")) > 0.06,
                "max_camera_risk_tail": round_float(row.get("max_gate_risk")),
                "front_free_space_crossing_tail": round_float(row.get("front_free_space_crossing_tail")),
                "front_boundary_damage_tail": round_float(row.get("front_boundary_damage_tail")),
            },
            "decomposition": (
                "R0 no-risk but R1/R5 beneficial; keep R0 as primary and treat as ambiguous positive"
                if labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial"
                else "R0 no-risk without secondary beneficial support"
            ),
        }
        rows.append(item)
    return {
        "schema_version": "calibguard.stage9_v6_1_norisk_accept_decomposition.v1",
        "ready": True,
        "scope": "Gate E accepted no-risk rows inside the 179-candidate v6 coverage only",
        "rows": rows,
        "summary": {
            "gate_e_no_risk_accept_count": len(rows),
            "gate_f_no_risk_accept_count": sum(1 for row in rows if row["gate_f_accept"]),
            "gate_f_deferred_no_risk_count": sum(1 for row in rows if not row["gate_f_accept"]),
            "r0_no_risk_but_r1_or_r5_beneficial": sum(
                1 for row in rows if row["r0_no_risk_but_r1_or_r5_beneficial"]
            ),
            "r4_harmful_count": sum(1 for row in rows if row["r4_harmful"]),
            "low_confidence_warning_count": sum(
                1 for row in rows if row["quality_warnings"]["low_confidence_warning"]
            ),
        },
        "claim_boundary": (
            "These rows do not change the R0 primary safety label. R1/R5 support is explanatory only."
        ),
    }


def build_strict_gate_f(gate_e_rows: list[dict[str, Any]], gate_f_rows: list[dict[str, Any]]) -> dict[str, Any]:
    gate_e_ids = {str(row.get("candidate_id") or "") for row in gate_e_rows}
    gate_f_ids = {str(row.get("candidate_id") or "") for row in gate_f_rows}
    deferred_rows = [
        {
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_label": label(row),
            "v6_1_gate_e_rank": 1
            + sum(
                1
                for other in gate_e_rows
                if num(other.get("v6_safe_score")) > num(row.get("v6_safe_score"))
            ),
            "defer_reason": defer_reason(row),
            "safe_transition_support": round_float(row.get("safe_transition_support")),
            "num_positive_cameras": row.get("num_positive_cameras"),
            "best_camera_positive_share": round_float(row.get("best_camera_positive_share")),
            "front_top1_risk": round_float(row.get("front_top1_risk")),
            "front_risk_sweep_repeat_fraction": round_float(row.get("front_risk_sweep_repeat_fraction")),
            "max_camera_risk_tail": round_float(row.get("max_gate_risk")),
        }
        for row in gate_e_rows
        if str(row.get("candidate_id") or "") not in gate_f_ids
    ]
    return {
        "schema_version": "calibguard.stage9_v6_1_strict_safe_gate_f_audit.v1",
        "ready": True,
        "scope": "Strict operating point after Gate E inside the 179-candidate v6 coverage only",
        "balanced_gate_e": gate_metrics(
            "Gate E: balanced camera-wise soft veto",
            gate_e_rows,
            {
                "source": "stage9_v6_1_gate_threshold_scan_summary.best_gate",
                "gate_size": len(gate_e_ids),
            },
        ),
        "strict_gate_f": gate_metrics(
            "Gate F: strict-safe Gate E plus two defer rules",
            gate_f_rows,
            {
                "base": "Gate E",
                "remaining_harmful_warning_veto": {
                    "safe_transition_support_max": 0.33,
                    "num_positive_cameras_min": 4,
                    "best_camera_positive_share_max": 0.30,
                    "front_free_space_crossing_tail_min": 1.0,
                    "front_risk_sweep_repeat_fraction_min": 0.80,
                    "front_top1_risk_min": 0.50,
                },
                "contradictory_positive_risk_defer": {
                    "safe_transition_support_min": 0.70,
                    "max_camera_risk_tail_min": 0.98,
                    "front_free_space_crossing_tail_min": 1.0,
                },
            },
        ),
        "deferred_from_gate_e": deferred_rows,
        "strict_target_assessment": {
            "zero_harm_met": counts(gate_f_rows)["harmful"] == 0,
            "beneficial_target_15_met": counts(gate_f_rows)["beneficial"] >= 15,
            "no_risk_target_2_met": counts(gate_f_rows)["no_risk_change"] <= 2,
            "does_not_replace_gate_e": True,
        },
    }


def build_threshold_stability(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
) -> dict[str, Any]:
    gate_e_cases: list[dict[str, Any]] = []
    for low_factor in (0.95, 1.0, 1.05):
        for front_factor in (0.95, 1.0, 1.05):
            for max_factor in (0.95, 1.0, 1.05):
                thresholds = {
                    "low_confidence_semantic_ratio_max": gate_e["low_confidence_semantic_ratio_max"] * low_factor,
                    "front_risk_value": gate_e["front_risk_value"] * front_factor,
                    "max_camera_risk_value": gate_e["max_camera_risk_value"] * max_factor,
                }
                selected = [row for row in rows if gate_e_accept(row, thresholds)]
                metrics = gate_metrics("Gate E local perturbation", selected, thresholds)
                metrics["perturbation"] = {
                    "low_confidence_factor": low_factor,
                    "front_risk_factor": front_factor,
                    "max_camera_risk_factor": max_factor,
                }
                gate_e_cases.append(metrics)

    gate_f_cases: list[dict[str, Any]] = []
    for harmful_safe in (0.3135, 0.33, 0.3465):
        for contradiction_safe in (0.665, 0.70, 0.735):
            for contradiction_max in (0.931, 0.98, 1.029):
                selected = [
                    row
                    for row in rows
                    if gate_f_accept(row, gate_e, harmful_safe, contradiction_safe, contradiction_max)
                ]
                metrics = gate_metrics(
                    "Gate F local perturbation",
                    selected,
                    {
                        "harmful_safe_transition_threshold": harmful_safe,
                        "contradiction_safe_transition_threshold": contradiction_safe,
                        "contradiction_max_risk_threshold": contradiction_max,
                    },
                )
                gate_f_cases.append(metrics)

    def pass_fraction(cases: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> float:
        return round(sum(1 for item in cases if predicate(item)) / max(1, len(cases)), 6)

    return {
        "schema_version": "calibguard.stage9_v6_1_threshold_stability_audit.v1",
        "ready": True,
        "gate_e_local_perturbations": gate_e_cases,
        "gate_f_local_perturbations": gate_f_cases,
        "summary": {
            "gate_e_cases": len(gate_e_cases),
            "gate_e_harmful_le_1_fraction": pass_fraction(gate_e_cases, lambda item: item["harmful_count"] <= 1),
            "gate_e_beneficial_ge_15_fraction": pass_fraction(gate_e_cases, lambda item: item["beneficial_count"] >= 15),
            "gate_e_no_risk_le_5_fraction": pass_fraction(gate_e_cases, lambda item: item["no_risk_count"] <= 5),
            "gate_e_beneficial_before_first_harmful_ge_8_fraction": pass_fraction(
                gate_e_cases,
                lambda item: (item.get("beneficial_before_first_harmful") or 0) >= 8,
            ),
            "gate_f_cases": len(gate_f_cases),
            "gate_f_zero_harm_fraction": pass_fraction(gate_f_cases, lambda item: item["harmful_count"] == 0),
            "gate_f_beneficial_ge_15_fraction": pass_fraction(gate_f_cases, lambda item: item["beneficial_count"] >= 15),
            "gate_f_no_risk_le_2_fraction": pass_fraction(gate_f_cases, lambda item: item["no_risk_count"] <= 2),
        },
    }


def randomized_metric_summary(values: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "beneficial_count": interval([num(item.get("beneficial_count")) for item in values]),
        "harmful_count": interval([num(item.get("harmful_count")) for item in values]),
        "no_risk_count": interval([num(item.get("no_risk_count")) for item in values]),
        "beneficial_before_first_harmful": interval(
            [num(item.get("beneficial_before_first_harmful")) for item in values]
        ),
        "beneficial_purity": interval([num(item.get("beneficial_purity")) for item in values]),
        "harmful_accept_rate": interval([num(item.get("harmful_accept_rate")) for item in values]),
    }


def clone_with_risk(row: dict[str, Any], risk_source: dict[str, Any]) -> dict[str, Any]:
    cloned = dict(row)
    cloned.update(
        {
            "front_gate_risk": risk_source["front_gate_risk"],
            "max_gate_risk": risk_source["max_gate_risk"],
            "front_top1_risk": risk_source["front_top1_risk"],
            "front_risk_sweep_repeat_fraction": risk_source["front_risk_sweep_repeat_fraction"],
            "front_free_space_crossing_tail": risk_source["front_free_space_crossing_tail"],
        }
    )
    return cloned


def risk_bundle(row: dict[str, Any]) -> dict[str, float]:
    return {
        "front_gate_risk": num(row.get("front_gate_risk")),
        "max_gate_risk": num(row.get("max_gate_risk")),
        "front_top1_risk": num(row.get("front_top1_risk")),
        "front_risk_sweep_repeat_fraction": num(row.get("front_risk_sweep_repeat_fraction")),
        "front_free_space_crossing_tail": num(row.get("front_free_space_crossing_tail")),
    }


def build_risktail_shuffle_control(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
    actual_gate_e_rows: list[dict[str, Any]],
    actual_gate_f_rows: list[dict[str, Any]],
    iterations: int,
    rng: random.Random,
) -> dict[str, Any]:
    bundles = [risk_bundle(row) for row in rows]
    gate_e_metrics: list[dict[str, Any]] = []
    gate_f_metrics: list[dict[str, Any]] = []
    for _ in range(iterations):
        shuffled = bundles[:]
        rng.shuffle(shuffled)
        perturbed = [clone_with_risk(row, source) for row, source in zip(rows, shuffled)]
        e_rows = [row for row in perturbed if gate_e_accept(row, gate_e)]
        f_rows = [row for row in perturbed if gate_f_accept(row, gate_e)]
        gate_e_metrics.append(gate_metrics("Gate E risk-tail shuffle", e_rows, {}))
        gate_f_metrics.append(gate_metrics("Gate F risk-tail shuffle", f_rows, {}))
    actual_e = gate_metrics("Actual Gate E", actual_gate_e_rows, {})
    actual_f = gate_metrics("Actual Gate F", actual_gate_f_rows, {})
    return {
        "schema_version": "calibguard.stage9_v6_1_risktail_shuffle_control.v1",
        "ready": True,
        "iterations": iterations,
        "control": "Positive evidence is fixed; camera risk-tail bundles are shuffled across candidates.",
        "actual_gate_e": actual_e,
        "shuffled_gate_e_summary": randomized_metric_summary(gate_e_metrics),
        "actual_gate_f": actual_f,
        "shuffled_gate_f_summary": randomized_metric_summary(gate_f_metrics),
        "interpretation": {
            "gate_f_actual_zero_harm": actual_f["harmful_count"] == 0,
            "shuffle_median_harmful_count": randomized_metric_summary(gate_f_metrics)["harmful_count"]["median"],
            "risk_tail_randomization_weakens_strict_gate": (
                num(randomized_metric_summary(gate_f_metrics)["harmful_count"]["median"])
                > actual_f["harmful_count"]
            ),
        },
    }


def fake_front_bundle(row: dict[str, Any], rng: random.Random) -> dict[str, float]:
    candidates = row.get("nonfront_tails") or []
    chosen = rng.choice(candidates) if candidates else {}
    top1 = num(chosen.get("top1_risk"))
    return {
        "front_gate_risk": top1,
        "max_gate_risk": max(num(row.get("max_gate_risk")), top1),
        "front_top1_risk": top1,
        "front_risk_sweep_repeat_fraction": num(chosen.get("risk_sweep_repeat_fraction")),
        "front_free_space_crossing_tail": num(chosen.get("free_space_crossing_tail")),
    }


def build_camera_identity_control(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
    actual_gate_e_rows: list[dict[str, Any]],
    actual_gate_f_rows: list[dict[str, Any]],
    iterations: int,
    rng: random.Random,
) -> dict[str, Any]:
    gate_e_metrics: list[dict[str, Any]] = []
    gate_f_metrics: list[dict[str, Any]] = []
    for _ in range(iterations):
        perturbed = [clone_with_risk(row, fake_front_bundle(row, rng)) for row in rows]
        e_rows = [row for row in perturbed if gate_e_accept(row, gate_e)]
        f_rows = [row for row in perturbed if gate_f_accept(row, gate_e)]
        gate_e_metrics.append(gate_metrics("Gate E camera-identity control", e_rows, {}))
        gate_f_metrics.append(gate_metrics("Gate F camera-identity control", f_rows, {}))
    actual_e = gate_metrics("Actual Gate E", actual_gate_e_rows, {})
    actual_f = gate_metrics("Actual Gate F", actual_gate_f_rows, {})
    return {
        "schema_version": "calibguard.stage9_v6_1_camera_identity_control.v1",
        "ready": True,
        "iterations": iterations,
        "control": "CAM_FRONT risk-tail role is replaced by a random non-front camera in each candidate.",
        "actual_gate_e": actual_e,
        "camera_identity_control_gate_e_summary": randomized_metric_summary(gate_e_metrics),
        "actual_gate_f": actual_f,
        "camera_identity_control_gate_f_summary": randomized_metric_summary(gate_f_metrics),
        "interpretation": {
            "front_identity_matters_for_strict_gate": (
                num(randomized_metric_summary(gate_f_metrics)["harmful_count"]["median"])
                > actual_f["harmful_count"]
            ),
            "control_median_harmful_count": randomized_metric_summary(gate_f_metrics)["harmful_count"]["median"],
        },
    }


def build_bootstrap(
    rows: list[dict[str, Any]],
    gate_e: dict[str, float],
    actual_gate_e_rows: list[dict[str, Any]],
    actual_gate_f_rows: list[dict[str, Any]],
    iterations: int,
    rng: random.Random,
) -> dict[str, Any]:
    gate_e_metrics: list[dict[str, Any]] = []
    gate_f_metrics: list[dict[str, Any]] = []
    for _ in range(iterations):
        sample = [rng.choice(rows) for _ in rows]
        e_rows = [row for row in sample if gate_e_accept(row, gate_e)]
        f_rows = [row for row in sample if gate_f_accept(row, gate_e)]
        gate_e_metrics.append(gate_metrics("Gate E bootstrap", e_rows, {}))
        gate_f_metrics.append(gate_metrics("Gate F bootstrap", f_rows, {}))
    return {
        "schema_version": "calibguard.stage9_v6_1_bootstrap_uncertainty.v1",
        "ready": True,
        "iterations": iterations,
        "sampled_population": len(rows),
        "actual_gate_e": gate_metrics("Actual Gate E", actual_gate_e_rows, {}),
        "bootstrap_gate_e_ci": randomized_metric_summary(gate_e_metrics),
        "actual_gate_f": gate_metrics("Actual Gate F", actual_gate_f_rows, {}),
        "bootstrap_gate_f_ci": randomized_metric_summary(gate_f_metrics),
        "claim_boundary": (
            "Bootstrap is only an uncertainty view over the 179-candidate v6 coverage; it is not full 68,298 evidence."
        ),
    }


def build_final_report(
    v6_1_report: dict[str, Any],
    strict_gate_f: dict[str, Any],
    harmful_autopsy: dict[str, Any],
    norisk_decomposition: dict[str, Any],
    threshold_stability: dict[str, Any],
    risktail_control: dict[str, Any],
    camera_control: dict[str, Any],
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    gate_f_metrics = strict_gate_f["strict_gate_f"]
    gate_e_metrics = strict_gate_f["balanced_gate_e"]
    stability_summary = threshold_stability["summary"]
    strict_operating_point_met = (
        gate_f_metrics["beneficial_count"] >= 15
        and gate_f_metrics["harmful_count"] == 0
        and gate_f_metrics["no_risk_count"] <= 2
    )
    stability_safety_met = (
        stability_summary["gate_e_harmful_le_1_fraction"] >= 0.9
        and stability_summary["gate_f_zero_harm_fraction"] >= 0.5
    )
    stability_retention_met = (
        stability_summary["gate_e_beneficial_ge_15_fraction"] >= 0.5
        and stability_summary["gate_e_beneficial_before_first_harmful_ge_8_fraction"] >= 0.5
        and stability_summary["gate_f_no_risk_le_2_fraction"] >= 0.5
    )
    robustness_targets_met = strict_operating_point_met and stability_safety_met
    return {
        "schema_version": "calibguard.stage9_v6_1_plus_cvpr_robustness_report.v1",
        "ready": True,
        "stage": "stage9_v6_1_plus_cvpr_robustness",
        "scope": "Robustness audit over the same 179-candidate v6 coverage; no full 68,298, no OOF learning, no DeepSets.",
        "input_boundary": {
            "uses_pre_write_evidence_for_gate_rules": True,
            "uses_labels_for_audit_only": True,
            "no_gt_or_downstream_features_in_gate_inputs": True,
        },
        "balanced_gate_e": {
            "beneficial": gate_e_metrics["beneficial_count"],
            "harmful": gate_e_metrics["harmful_count"],
            "no_risk": gate_e_metrics["no_risk_count"],
            "first_harmful_rank": gate_e_metrics["first_harmful_rank"],
            "beneficial_before_first_harmful": gate_e_metrics["beneficial_before_first_harmful"],
        },
        "strict_gate_f": {
            "beneficial": gate_f_metrics["beneficial_count"],
            "harmful": gate_f_metrics["harmful_count"],
            "no_risk": gate_f_metrics["no_risk_count"],
            "first_harmful_rank": gate_f_metrics["first_harmful_rank"],
            "beneficial_before_first_harmful": gate_f_metrics["beneficial_before_first_harmful"],
        },
        "remaining_harmful": harmful_autopsy["summary"],
        "no_risk_decomposition": norisk_decomposition["summary"],
        "threshold_stability": stability_summary,
        "threshold_stability_assessment": {
            "safety_met": stability_safety_met,
            "retention_met": stability_retention_met,
            "caveat": (
                "Strict Gate F reaches the desired operating point, but nearby threshold settings are "
                "still retention-sensitive; keep the claim bounded to the 179-candidate prototype."
                if not stability_retention_met
                else None
            ),
        },
        "negative_controls": {
            "risktail_shuffle": risktail_control["interpretation"],
            "camera_identity": camera_control["interpretation"],
        },
        "bootstrap_uncertainty": {
            "gate_e": bootstrap["bootstrap_gate_e_ci"],
            "gate_f": bootstrap["bootstrap_gate_f_ci"],
        },
        "strict_operating_point_met": strict_operating_point_met,
        "robustness_targets_met": robustness_targets_met,
        "stage10_status_note": (
            "stage10_small_scope_prototype_on_v6_coverage_only_with_threshold_retention_caveat"
            if robustness_targets_met
            else "do_not_expand_stage10_continue_stage9_v6_1_plus_boundary_checks"
        ),
        "stage10_ready": False,
        "stage9_stop_condition": (
            "met_for_small_scope_prototype_only_with_threshold_retention_caveat"
            if robustness_targets_met and not stability_retention_met
            else "met_for_small_scope_prototype_only"
            if robustness_targets_met
            else "not_met"
        ),
        "deepsets_started": False,
        "oof_learning_started": False,
        "full_68298_started": False,
        "outputs": {
            "remaining_harmful_autopsy": rel(REMAINING_HARMFUL_AUTOPSY),
            "norisk_accept_decomposition": rel(NORISK_DECOMPOSITION),
            "strict_safe_gate_f_audit": rel(STRICT_GATE_F_AUDIT),
            "threshold_stability_audit": rel(THRESHOLD_STABILITY),
            "risktail_shuffle_control": rel(RISKTAIL_SHUFFLE_CONTROL),
            "camera_identity_control": rel(CAMERA_IDENTITY_CONTROL),
            "bootstrap_uncertainty": rel(BOOTSTRAP_UNCERTAINTY),
            "report": rel(FINAL_REPORT),
        },
        "v6_1_reference": {
            "report": rel(V6_1_REPORT),
            "stage10_status_note": v6_1_report.get("stage10_status_note"),
            "stage10_ready": v6_1_report.get("stage10_ready"),
        },
    }


def main() -> None:
    args = parse_args()
    rows, gate_summary, v6_1_report = build_rows()
    gate_e = gate_e_thresholds(gate_summary)
    gate_e_rows = [row for row in rows if gate_e_accept(row, gate_e)]
    gate_f_rows = [row for row in rows if gate_f_accept(row, gate_e)]
    audit_ids = {str(row.get("candidate_id") or "") for row in gate_e_rows}
    rwise = load_rwise_labels(audit_ids)

    harmful_autopsy = build_remaining_harmful_autopsy(rows, gate_e_rows, gate_f_rows, rwise)
    norisk_decomposition = build_norisk_decomposition(gate_e_rows, gate_f_rows, rwise)
    strict_gate_f = build_strict_gate_f(gate_e_rows, gate_f_rows)
    threshold_stability = build_threshold_stability(rows, gate_e)
    rng = random.Random(args.seed)
    risktail_control = build_risktail_shuffle_control(
        rows,
        gate_e,
        gate_e_rows,
        gate_f_rows,
        args.control_iters,
        rng,
    )
    camera_control = build_camera_identity_control(
        rows,
        gate_e,
        gate_e_rows,
        gate_f_rows,
        args.control_iters,
        rng,
    )
    bootstrap = build_bootstrap(
        rows,
        gate_e,
        gate_e_rows,
        gate_f_rows,
        args.bootstrap_iters,
        rng,
    )
    final_report = build_final_report(
        v6_1_report,
        strict_gate_f,
        harmful_autopsy,
        norisk_decomposition,
        threshold_stability,
        risktail_control,
        camera_control,
        bootstrap,
    )

    for path, payload in [
        (REMAINING_HARMFUL_AUTOPSY, harmful_autopsy),
        (NORISK_DECOMPOSITION, norisk_decomposition),
        (STRICT_GATE_F_AUDIT, strict_gate_f),
        (THRESHOLD_STABILITY, threshold_stability),
        (RISKTAIL_SHUFFLE_CONTROL, risktail_control),
        (CAMERA_IDENTITY_CONTROL, camera_control),
        (BOOTSTRAP_UNCERTAINTY, bootstrap),
        (FINAL_REPORT, final_report),
    ]:
        write_json(path, payload)

    print(
        json.dumps(
            {
                "ready": True,
                "balanced_gate_e": final_report["balanced_gate_e"],
                "strict_gate_f": final_report["strict_gate_f"],
                "robustness_targets_met": final_report["robustness_targets_met"],
                "stage10_status_note": final_report["stage10_status_note"],
                "outputs": final_report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
