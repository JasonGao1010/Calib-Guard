#!/usr/bin/env python3
"""Audit camera agreement and point-density effects in Stage 9 v6."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe.jsonl"
DEFAULT_CONTAMINATION = ROOT / "outputs" / "stage9_v6_multicam_gate_contamination_inspection.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v6_camera_agreement_and_density_normalization_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--contamination-inspection", type=Path, default=DEFAULT_CONTAMINATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-threshold", type=float, default=0.20)
    parser.add_argument("--support-threshold", type=float, default=0.20)
    parser.add_argument("--strong-support-threshold", type=float, default=0.30)
    parser.add_argument("--positive-gain-threshold", type=float, default=0.0)
    parser.add_argument("--gate-size", type=int, default=26)
    return parser.parse_args()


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


def nested(row: dict[str, Any], *keys: str) -> Any:
    value: Any = row
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def label(row: dict[str, Any]) -> str:
    return str(row.get("stage5_primary_effect_label_for_offline_audit") or "missing")


def score(row: dict[str, Any]) -> float:
    return num(nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score"))


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p25": None, "p75": None, "p90": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p25": round_float(float(np.quantile(arr, 0.25))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "p90": round_float(float(np.quantile(arr, 0.90))),
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return round_float(float(np.corrcoef(x, y)[0, 1]))


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2.0 + 1.0
        for item in order[index:end]:
            result[item] = rank
        index = end
    return result


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson(ranks(xs), ranks(ys))


def features(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cameras = list(row.get("camera_features") or [])
    supports = sorted([num(item.get("candidate_support_fraction")) for item in cameras], reverse=True)
    targets = sorted([num(item.get("candidate_target_fraction")) for item in cameras], reverse=True)
    structures = sorted([num(item.get("candidate_structure_fraction")) for item in cameras], reverse=True)
    points = [num(item.get("candidate_projected_points")) for item in cameras]
    support_sum = sum(supports)
    target_sum = sum(targets)
    point_sum = sum(points)
    best_support = supports[0] if supports else 0.0
    best_target = targets[0] if targets else 0.0
    best_structure = structures[0] if structures else 0.0
    best_points = max(points) if points else 0.0
    median_points = float(np.median(points)) if points else 0.0
    target_count = sum(1 for value in targets if value >= args.target_threshold)
    support_count = sum(1 for value in supports if value >= args.support_threshold)
    strong_support_count = sum(1 for value in supports if value >= args.strong_support_threshold)
    positive_support_gain_count = sum(
        1 for item in cameras if num(item.get("support_gain")) > args.positive_gain_threshold
    )
    positive_target_gain_count = sum(
        1 for item in cameras if num(item.get("target_gain")) > args.positive_gain_threshold
    )
    target_share = best_target / max(1e-9, best_target + best_structure)
    raw_score = score(row)
    density_norm_score = raw_score / max(1.0, math.log1p(best_points))
    agreement_factor = (
        0.35 * min(1.0, target_count / 2.0)
        + 0.25 * min(1.0, positive_target_gain_count / 2.0)
        + 0.20 * min(1.0, support_count / 4.0)
        + 0.20 * min(1.0, strong_support_count / 2.0)
    )
    agreement_density_score = raw_score * (0.50 + 0.50 * agreement_factor) / math.sqrt(max(1.0, best_points / 1800.0))
    return {
        "safe_score": raw_score,
        "density_normalized_score": density_norm_score,
        "agreement_density_score": agreement_density_score,
        "best_support_fraction": best_support,
        "second_support_fraction": supports[1] if len(supports) > 1 else 0.0,
        "best_target_fraction": best_target,
        "second_target_fraction": targets[1] if len(targets) > 1 else 0.0,
        "best_structure_fraction": best_structure,
        "target_share_of_best_target_plus_structure": target_share,
        "best_projected_points": best_points,
        "median_projected_points": median_points,
        "total_projected_points": point_sum,
        "support_camera_count_ge_0_20": support_count,
        "support_camera_count_ge_0_30": strong_support_count,
        "target_camera_count_ge_0_20": target_count,
        "positive_support_gain_camera_count": positive_support_gain_count,
        "positive_target_gain_camera_count": positive_target_gain_count,
        "best_support_share": best_support / max(1e-9, support_sum),
        "best_target_share": best_target / max(1e-9, target_sum),
        "max_free_space_gain": max([num(item.get("free_space_gain")) for item in cameras] or [0.0]),
        "max_support_gain": max([num(item.get("support_gain")) for item in cameras] or [0.0]),
        "max_target_gain": max([num(item.get("target_gain")) for item in cameras] or [0.0]),
    }


def attach_features(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    attached: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["agreement_density_features"] = {
            key: round_float(value) if isinstance(value, float) else value
            for key, value in features(row, args).items()
        }
        attached.append(item)
    return attached


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {item: int(counts.get(item, 0)) for item in LABELS}


def group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "safe_score",
        "density_normalized_score",
        "agreement_density_score",
        "best_support_fraction",
        "second_support_fraction",
        "best_target_fraction",
        "second_target_fraction",
        "best_structure_fraction",
        "target_share_of_best_target_plus_structure",
        "best_projected_points",
        "median_projected_points",
        "total_projected_points",
        "support_camera_count_ge_0_20",
        "support_camera_count_ge_0_30",
        "target_camera_count_ge_0_20",
        "positive_support_gain_camera_count",
        "positive_target_gain_camera_count",
        "best_support_share",
        "best_target_share",
        "max_free_space_gain",
        "max_support_gain",
        "max_target_gain",
    ]
    return {
        key: value_stats([num((row.get("agreement_density_features") or {}).get(key)) for row in rows])
        for key in keys
    }


def gate_summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return {
        "name": name,
        "rows": len(rows),
        "label_counts": label_counts(rows),
        "top_examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "label": label(row),
                "fixed_gate_accept": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
                "features": row.get("agreement_density_features"),
            }
            for row in rows[:8]
        ],
    }


def main() -> None:
    args = parse_args()
    raw_rows = read_jsonl(args.rows)
    contamination = read_json(args.contamination_inspection)
    failures: list[str] = []
    if not raw_rows:
        failures.append(f"missing v6 candidate rows: {rel(args.rows)}")
    if not contamination.get("ready"):
        failures.append(f"contamination inspection is not ready: {rel(args.contamination_inspection)}")

    rows = attach_features(raw_rows, args)
    accepted = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    accepted_beneficial = [row for row in accepted if label(row) == "beneficial"]
    accepted_contaminants = [row for row in accepted if label(row) != "beneficial"]

    feature_rows = [row["agreement_density_features"] for row in rows]
    safe_scores = [num(item.get("safe_score")) for item in feature_rows]
    best_points = [num(item.get("best_projected_points")) for item in feature_rows]
    total_points = [num(item.get("total_projected_points")) for item in feature_rows]
    median_points = [num(item.get("median_projected_points")) for item in feature_rows]

    fixed_sorted = sorted(accepted, key=lambda row: num((row.get("agreement_density_features") or {}).get("safe_score")), reverse=True)
    density_sorted = sorted(rows, key=lambda row: num((row.get("agreement_density_features") or {}).get("density_normalized_score")), reverse=True)[: args.gate_size]
    agreement_density_sorted = sorted(rows, key=lambda row: num((row.get("agreement_density_features") or {}).get("agreement_density_score")), reverse=True)[: args.gate_size]
    agreement_gate = [
        row for row in accepted
        if num((row.get("agreement_density_features") or {}).get("target_camera_count_ge_0_20")) >= 2
        and num((row.get("agreement_density_features") or {}).get("support_camera_count_ge_0_30")) >= 2
    ]
    positive_gain_gate = [
        row for row in accepted
        if num((row.get("agreement_density_features") or {}).get("positive_target_gain_camera_count")) >= 2
        and num((row.get("agreement_density_features") or {}).get("positive_support_gain_camera_count")) >= 2
    ]

    contaminant_ids = {str(item.get("candidate_id")) for item in contamination.get("contamination_rows") or []}
    contaminant_cards = [
        {
            "candidate_id": row.get("candidate_id"),
            "label": label(row),
            "rank_by_safe_score": index,
            "features": row.get("agreement_density_features"),
        }
        for index, row in enumerate(sorted(rows, key=lambda item: num((item.get("agreement_density_features") or {}).get("safe_score")), reverse=True), start=1)
        if str(row.get("candidate_id")) in contaminant_ids
    ]

    accepted_contaminant_multicamera = sum(
        1
        for row in accepted_contaminants
        if num((row.get("agreement_density_features") or {}).get("target_camera_count_ge_0_20")) >= 2
        and num((row.get("agreement_density_features") or {}).get("support_camera_count_ge_0_20")) >= 4
    )
    accepted_contaminant_density_high = sum(
        1
        for row in accepted_contaminants
        if num((row.get("agreement_density_features") or {}).get("best_projected_points"))
        >= num(group_stats(accepted_beneficial).get("best_projected_points", {}).get("p75"))
    )

    report = {
        "schema_version": "calibguard.stage9_v6_camera_agreement_and_density_normalization_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v6 Camera Agreement and Density-normalization Audit",
        "claim_boundary": (
            "This is an offline diagnostic over v6 candidate rows. Stage 5 labels are used only to count outcomes; "
            "no Stage 10 policy or full-data learning is started."
        ),
        "inputs": {
            "v6_candidate_rows": rel(args.rows),
            "contamination_inspection": rel(args.contamination_inspection),
        },
        "outputs": {"audit": rel(args.output)},
        "rows_joined": len(rows),
        "label_counts": label_counts(rows),
        "score_density_correlations": {
            "safe_score_vs_best_projected_points_pearson": pearson(safe_scores, best_points),
            "safe_score_vs_best_projected_points_spearman": spearman(safe_scores, best_points),
            "safe_score_vs_total_projected_points_pearson": pearson(safe_scores, total_points),
            "safe_score_vs_total_projected_points_spearman": spearman(safe_scores, total_points),
            "safe_score_vs_median_projected_points_pearson": pearson(safe_scores, median_points),
            "safe_score_vs_median_projected_points_spearman": spearman(safe_scores, median_points),
        },
        "fixed_gate": {
            "summary": gate_summary(fixed_sorted, "original_fixed_safe_multicam_gate"),
            "beneficial_stats": group_stats(accepted_beneficial),
            "contaminant_stats": group_stats(accepted_contaminants),
        },
        "diagnostic_gate_variants": [
            gate_summary(agreement_gate, "fixed_gate_plus_two_target_cameras_and_two_strong_support_cameras"),
            gate_summary(positive_gain_gate, "fixed_gate_plus_two_positive_target_and_support_gain_cameras"),
            gate_summary(density_sorted, f"top_{args.gate_size}_density_normalized_score"),
            gate_summary(agreement_density_sorted, f"top_{args.gate_size}_agreement_density_score"),
        ],
        "contamination_rows": contaminant_cards,
        "main_diagnosis": {
            "accepted_contaminants": len(accepted_contaminants),
            "accepted_contaminants_with_multicamera_positive_evidence": accepted_contaminant_multicamera,
            "accepted_contaminants_high_density_relative_to_beneficial_p75": accepted_contaminant_density_high,
            "single_camera_agreement_gate_is_insufficient": bool(accepted_contaminant_multicamera >= 2),
            "density_only_explanation_supported": bool(
                accepted_contaminant_density_high >= 2
                and abs(num(pearson(safe_scores, best_points))) >= 0.50
            ),
        },
        "stage10_unblocked": False,
        "state_marker": "audit_stage9_v6_camerawise_risk_veto_before_v6_1",
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(args.output, report)
    print(json.dumps({"ready": report["ready"], "fixed_gate": report["fixed_gate"]["summary"]["label_counts"]}, indent=2))
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
