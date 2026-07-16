#!/usr/bin/env python3
"""Build Stage 5 risk-optimal effect labels under explicit risk functions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage5_risk_optimal_effect_labels_report.json"

DISTANCES = ("0.5", "1.0", "2.0", "4.0")
NUScenes_CLASSES = (
    "barrier",
    "bicycle",
    "bus",
    "car",
    "construction_vehicle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "trailer",
    "truck",
)
VRU_CLASSES = {"pedestrian", "bicycle", "motorcycle"}
EPS = 1e-12

UNIFORM_CLASS_WEIGHTS = {name: 1.0 for name in NUScenes_CLASSES}
UNIFORM_CLASS_WEIGHTS["ignore"] = 0.0
VRU_SAFETY_CLASS_WEIGHTS = {
    **UNIFORM_CLASS_WEIGHTS,
    "pedestrian": 3.0,
    "bicycle": 3.0,
    "motorcycle": 3.0,
}

UNIFORM_DISTANCE_WEIGHTS = {distance: 1.0 for distance in DISTANCES}
STRICT_LOCALIZATION_DISTANCE_WEIGHTS = {
    "0.5": 4.0,
    "1.0": 3.0,
    "2.0": 2.0,
    "4.0": 1.0,
}

LITERATURE_BASIS = [
    {
        "source": "nuScenes detection devkit README",
        "url": "https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md",
        "used_for": (
            "official detection classes, center-distance matching, thresholds 0.5/1/2/4m, "
            "mean over classes, and NDS mAP weight 5"
        ),
    },
    {
        "source": "nuScenes CVPR 2020 paper",
        "url": "https://openaccess.thecvf.com/content_CVPR_2020/papers/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.pdf",
        "used_for": (
            "mAP averages AP over classes and distance thresholds; NDS combines 5*mAP with five "
            "true-positive quality scores"
        ),
    },
    {
        "source": "nuScenes detection CVPR 2019 config",
        "url": "https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/eval/detection/configs/detection_cvpr_2019.json",
        "used_for": "class ranges, distance thresholds, 2m TP threshold, and mean_ap_weight=5",
    },
    {
        "source": "NHTSA Traffic Safety Facts Research Note DOT HS 813 178",
        "url": "https://crashstats.nhtsa.dot.gov/Api/Public/Publication/813178",
        "used_for": (
            "VRU safety weighting: pedestrians, pedalcyclists, motorcyclists, and other nonoccupants "
            "are reported as higher-fatality-risk road users"
        ),
    },
    {
        "source": "A systematic review of safety-critical scenarios between automated vehicles and vulnerable road users",
        "url": "https://arxiv.org/pdf/2305.11291",
        "used_for": "VRU-focused sensitivity risk because AV-VRU interactions are explicitly safety-critical",
    },
]


RiskComputer = Callable[[dict[str, Any]], dict[str, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build Stage 5 risk-optimal effect labels")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def display_path(path: Path) -> str:
    """Return a stable repo-relative path when possible.

    CLI overrides may be relative paths.  Calling ``relative_to`` on those
    paths against the absolute repository root used to crash after the output
    files had already been written.
    """

    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def metric_pair(row: dict[str, Any], distance: str) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = row.get("effect_metrics_by_match_distance_m")
    if not isinstance(metrics, dict):
        raise ValueError("missing effect_metrics_by_match_distance_m")
    bundle = metrics.get(distance)
    if not isinstance(bundle, dict):
        raise ValueError(f"missing distance bundle {distance}")
    current_metric = bundle.get("current_metric")
    candidate_metric = bundle.get("candidate_metric")
    if not isinstance(current_metric, dict) or not isinstance(candidate_metric, dict):
        raise ValueError(f"missing metric pair {distance}")
    return current_metric, candidate_metric


def class_names(current_metric: dict[str, Any], candidate_metric: dict[str, Any]) -> list[str]:
    names: set[str] = set()
    for key in ("per_class_gt", "per_class_matched_gt"):
        current = current_metric.get(key)
        candidate = candidate_metric.get(key)
        if isinstance(current, dict):
            names.update(str(name) for name in current)
        if isinstance(candidate, dict):
            names.update(str(name) for name in candidate)
    return sorted(names)


def class_weight(weights: dict[str, float], name: str) -> float:
    return float(weights.get(name, 0.0))


def matched_miss_risk(
    metric: dict[str, Any],
    *,
    class_weights: dict[str, float],
) -> float:
    gt_by_class = metric.get("per_class_gt")
    matched_by_class = metric.get("per_class_matched_gt")
    if not isinstance(gt_by_class, dict) or not isinstance(matched_by_class, dict):
        raise ValueError("missing per-class GT or matched-GT metric")
    risk = 0.0
    for name in class_names(metric, metric):
        weight = class_weight(class_weights, name)
        gt_count = float(gt_by_class.get(name, 0) or 0)
        matched_count = float(matched_by_class.get(name, 0) or 0)
        risk += weight * max(0.0, gt_count - matched_count)
    return risk


def weighted_gt_denominator(metric: dict[str, Any], *, class_weights: dict[str, float]) -> float:
    gt_by_class = metric.get("per_class_gt")
    if not isinstance(gt_by_class, dict):
        raise ValueError("missing per_class_gt")
    denom = 0.0
    for name, count in gt_by_class.items():
        denom += class_weight(class_weights, str(name)) * float(count or 0)
    return denom


def normalized_risk_result(current: float, candidate: float, denominator: float) -> dict[str, float]:
    safe_denominator = denominator if denominator > 0.0 else 1.0
    return {
        "current_risk": current / safe_denominator,
        "candidate_risk": candidate / safe_denominator,
        "risk_delta": (candidate - current) / safe_denominator,
        "raw_current_risk": current,
        "raw_candidate_risk": candidate,
        "raw_risk_delta": candidate - current,
        "normalization_denominator": denominator,
    }


def risk_weighted_missed_gt(
    row: dict[str, Any],
    *,
    class_weights: dict[str, float],
    distance_weights: dict[str, float],
    unmatched_prediction_weight: float = 0.0,
) -> dict[str, float]:
    current_risk = 0.0
    candidate_risk = 0.0
    denominator = 0.0
    for distance in DISTANCES:
        current_metric, candidate_metric = metric_pair(row, distance)
        distance_weight = float(distance_weights[distance])
        current_miss = matched_miss_risk(current_metric, class_weights=class_weights)
        candidate_miss = matched_miss_risk(candidate_metric, class_weights=class_weights)
        current_unmatched = float(current_metric.get("pred_count", 0) or 0) - float(
            current_metric.get("matched_gt", 0) or 0
        )
        candidate_unmatched = float(candidate_metric.get("pred_count", 0) or 0) - float(
            candidate_metric.get("matched_gt", 0) or 0
        )
        current_risk += distance_weight * (current_miss + unmatched_prediction_weight * current_unmatched)
        candidate_risk += distance_weight * (candidate_miss + unmatched_prediction_weight * candidate_unmatched)
        denominator += distance_weight * weighted_gt_denominator(current_metric, class_weights=class_weights)
        if unmatched_prediction_weight:
            denominator += distance_weight * unmatched_prediction_weight * max(
                float(current_metric.get("pred_count", 0) or 0),
                1.0,
            )
    return normalized_risk_result(current_risk, candidate_risk, denominator)


def risk_nds_recall_quality_proxy(row: dict[str, Any]) -> dict[str, float]:
    current_risk = 0.0
    candidate_risk = 0.0
    denominator = 0.0
    for distance in DISTANCES:
        current_metric, candidate_metric = metric_pair(row, distance)
        gt_count = float(current_metric.get("gt_count", 0) or 0)
        current_missed = max(0.0, gt_count - float(current_metric.get("matched_gt", 0) or 0))
        candidate_missed = max(0.0, gt_count - float(candidate_metric.get("matched_gt", 0) or 0))
        current_score_deficit = max(0.0, gt_count - float(current_metric.get("matched_score_sum", 0.0) or 0.0))
        candidate_score_deficit = max(0.0, gt_count - float(candidate_metric.get("matched_score_sum", 0.0) or 0.0))
        current_risk += 5.0 * current_missed + current_score_deficit
        candidate_risk += 5.0 * candidate_missed + candidate_score_deficit
        denominator += 6.0 * gt_count
    return normalized_risk_result(current_risk, candidate_risk, denominator)


def risk_confidence_quality(row: dict[str, Any]) -> dict[str, float]:
    current_risk = 0.0
    candidate_risk = 0.0
    denominator = 0.0
    for distance in DISTANCES:
        current_metric, candidate_metric = metric_pair(row, distance)
        gt_count = float(current_metric.get("gt_count", 0) or 0)
        current_risk += max(0.0, gt_count - float(current_metric.get("matched_score_sum", 0.0) or 0.0))
        candidate_risk += max(0.0, gt_count - float(candidate_metric.get("matched_score_sum", 0.0) or 0.0))
        denominator += gt_count
    return normalized_risk_result(current_risk, candidate_risk, denominator)


def label_from_delta(delta: float) -> str:
    if delta > EPS:
        return "harmful"
    if delta < -EPS:
        return "beneficial"
    return "no_risk_change"


def optimal_action(label: str) -> str:
    if label == "harmful":
        return "keep_current"
    if label == "beneficial":
        return "write_candidate"
    return "indifferent"


def compact_float(value: float) -> float:
    return round(float(value), 12)


def risk_functions() -> dict[str, tuple[RiskComputer, dict[str, Any]]]:
    return {
        "R0_nuscenes_match_uniform": (
            lambda row: risk_weighted_missed_gt(
                row,
                class_weights=UNIFORM_CLASS_WEIGHTS,
                distance_weights=UNIFORM_DISTANCE_WEIGHTS,
            ),
            {
                "definition": (
                    "average missed-GT risk over the 10 official nuScenes detection classes and "
                    "the 0.5/1/2/4m center-distance thresholds"
                ),
                "class_weights": UNIFORM_CLASS_WEIGHTS,
                "distance_weights": UNIFORM_DISTANCE_WEIGHTS,
                "unmatched_prediction_weight": 0.0,
                "basis": "closest available fixed-prediction proxy for official nuScenes class/threshold averaging",
            },
        ),
        "R1_nuscenes_nds_recall_quality_proxy": (
            risk_nds_recall_quality_proxy,
            {
                "definition": (
                    "5 parts missed-GT recall risk plus 1 part matched-score deficit, normalized by GT count"
                ),
                "match_component_weight": 5.0,
                "score_deficit_weight": 1.0,
                "basis": (
                    "uses nuScenes mean_ap_weight=5 and detection_score as the available confidence proxy; "
                    "not an exact NDS reproduction because box error terms are unavailable per candidate"
                ),
            },
        ),
        "R2_strict_localization": (
            lambda row: risk_weighted_missed_gt(
                row,
                class_weights=UNIFORM_CLASS_WEIGHTS,
                distance_weights=STRICT_LOCALIZATION_DISTANCE_WEIGHTS,
            ),
            {
                "definition": "missed-GT risk with stricter center-distance thresholds receiving higher weight",
                "class_weights": UNIFORM_CLASS_WEIGHTS,
                "distance_weights": STRICT_LOCALIZATION_DISTANCE_WEIGHTS,
                "unmatched_prediction_weight": 0.0,
                "basis": (
                    "safety-sensitive sensitivity view over the official nuScenes distance thresholds; "
                    "stricter localization is weighted 4/3/2/1 from 0.5m to 4m"
                ),
            },
        ),
        "R3_vru_safety": (
            lambda row: risk_weighted_missed_gt(
                row,
                class_weights=VRU_SAFETY_CLASS_WEIGHTS,
                distance_weights=UNIFORM_DISTANCE_WEIGHTS,
            ),
            {
                "definition": "missed-GT risk with pedestrian, bicycle, and motorcycle weighted 3x",
                "class_weights": VRU_SAFETY_CLASS_WEIGHTS,
                "distance_weights": UNIFORM_DISTANCE_WEIGHTS,
                "unmatched_prediction_weight": 0.0,
                "basis": (
                    "VRU-focused safety sensitivity: literature supports separate higher concern for VRUs; "
                    "3x is an explicit analysis weight, not a universal road-safety constant"
                ),
            },
        ),
        "R4_precision_pressure": (
            lambda row: risk_weighted_missed_gt(
                row,
                class_weights=UNIFORM_CLASS_WEIGHTS,
                distance_weights=UNIFORM_DISTANCE_WEIGHTS,
                unmatched_prediction_weight=1.0,
            ),
            {
                "definition": "uniform missed-GT risk plus equal-weight unmatched-prediction pressure",
                "class_weights": UNIFORM_CLASS_WEIGHTS,
                "distance_weights": UNIFORM_DISTANCE_WEIGHTS,
                "unmatched_prediction_weight": 1.0,
                "basis": (
                    "AP is precision-recall based; unmatched predictions are retained as a fixed-output proxy "
                    "for false-positive pressure"
                ),
            },
        ),
        "R5_confidence_quality": (
            risk_confidence_quality,
            {
                "definition": "matched-score deficit risk averaged over the official distance thresholds",
                "distance_weights": UNIFORM_DISTANCE_WEIGHTS,
                "basis": (
                    "diagnostic confidence view using nuScenes detection_score; it can change even when matched-GT "
                    "counts are unchanged"
                ),
            },
        ),
    }


def consensus_label(labels: list[str]) -> str:
    counts = Counter(labels)
    harmful = counts.get("harmful", 0)
    beneficial = counts.get("beneficial", 0)
    neutral = counts.get("no_risk_change", 0)
    if harmful and beneficial:
        if harmful > beneficial:
            return "mixed_harm_dominant"
        if beneficial > harmful:
            return "mixed_benefit_dominant"
        return "mixed_balanced"
    if harmful:
        return "all_non_neutral_harmful"
    if beneficial:
        return "all_non_neutral_beneficial"
    if neutral == len(labels):
        return "all_neutral"
    return "mixed_neutral"


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def q(p: float) -> float:
        index = round((len(ordered) - 1) * p)
        return compact_float(ordered[index])

    return {
        "min": compact_float(ordered[0]),
        "p05": q(0.05),
        "p50": q(0.50),
        "p95": q(0.95),
        "max": compact_float(ordered[-1]),
        "mean": compact_float(mean(ordered)),
    }


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.results)
    functions = risk_functions()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    risk_label_counts: dict[str, Counter[str]] = {name: Counter() for name in functions}
    split_risk_counts: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    consensus_counts: Counter[str] = Counter()
    primary_effect_counts: Counter[str] = Counter()
    risk_delta_values: dict[str, list[float]] = {name: [] for name in functions}
    sample_rows: list[dict[str, Any]] = []

    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            candidate_id = str(row.get("candidate_id"))
            risk_outputs: dict[str, dict[str, Any]] = {}
            labels: list[str] = []
            split = str(row.get("split"))
            for name, (computer, _) in functions.items():
                result = computer(row)
                label = label_from_delta(float(result["risk_delta"]))
                labels.append(label)
                risk_label_counts[name][label] += 1
                split_risk_counts[split][name][label] += 1
                risk_delta_values[name].append(float(result["risk_delta"]))
                risk_outputs[name] = {
                    "label": label,
                    "optimal_action": optimal_action(label),
                    "current_risk": compact_float(result["current_risk"]),
                    "candidate_risk": compact_float(result["candidate_risk"]),
                    "risk_delta": compact_float(result["risk_delta"]),
                    "raw_current_risk": compact_float(result["raw_current_risk"]),
                    "raw_candidate_risk": compact_float(result["raw_candidate_risk"]),
                    "raw_risk_delta": compact_float(result["raw_risk_delta"]),
                    "normalization_denominator": compact_float(result["normalization_denominator"]),
                }
            consensus = consensus_label(labels)
            primary_label = str(risk_outputs["R0_nuscenes_match_uniform"]["label"])
            primary_effect_counts[primary_label] += 1
            consensus_counts[consensus] += 1
            output_row = {
                "schema_version": "calibguard.stage5_risk_optimal_effect_label.v1",
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "split": row.get("split"),
                "stage5_primary_risk": "R0_nuscenes_match_uniform",
                "stage5_primary_effect_label": primary_label,
                "stage5_primary_optimal_action": optimal_action(primary_label),
                "semantic_effect_label": primary_label,
                "effect_label_protocol": "stage5_risk_optimal_R0_primary_multi_R_sensitivity",
                "risk_optimal_labels": risk_outputs,
                "risk_consensus_label": consensus,
                "mathematical_rule": (
                    "for each R, choose candidate iff R(candidate) < R(current); "
                    "label is the sign of delta_R = R(candidate) - R(current)"
                ),
                "claim_boundary": (
                    "Stage 5 risk-optimal labels are GT/downstream-derived evaluation labels and must not be used "
                    "as pre-writeback CalibGuard inputs"
                ),
            }
            if len(sample_rows) < 5:
                sample_rows.append(output_row)
            handle.write(json.dumps(output_row, ensure_ascii=False, separators=(",", ":")) + "\n")

    report = {
        "schema_version": "calibguard.stage5_risk_optimal_effect_labels_report.v1",
        "ready": bool(rows) and not failures,
        "row_count": len(rows),
        "selected_primary_risk": "R0_nuscenes_match_uniform",
        "primary_effect_label_counts": dict(primary_effect_counts),
        "mathematical_optimality_definition": {
            "decision_set": ["keep_current", "write_candidate"],
            "delta_risk": "Delta R = R(write_candidate) - R(keep_current)",
            "label_rule": {
                "harmful": "Delta R > 0",
                "beneficial": "Delta R < 0",
                "no_risk_change": "Delta R = 0 within numerical tolerance",
            },
            "important_boundary": (
                "There is no unique optimum without choosing R. The report therefore fixes several explicit R "
                "functions and gives the unique optimum under each one."
            ),
        },
        "risk_function_definitions": {name: metadata for name, (_, metadata) in functions.items()},
        "risk_label_counts": {name: dict(counts) for name, counts in risk_label_counts.items()},
        "split_risk_label_counts": {
            split: {name: dict(counts) for name, counts in sorted(per_risk.items())}
            for split, per_risk in sorted(split_risk_counts.items())
        },
        "risk_delta_summary": {name: quantiles(values) for name, values in risk_delta_values.items()},
        "risk_consensus_counts": dict(consensus_counts),
        "literature_basis": LITERATURE_BASIS,
        "scientific_boundary": [
            "R0 is the paper-facing primary risk because its weights are closest to the official nuScenes detection metric.",
            "R1, R2, R3, R4, and R5 are sensitivity views, not separate ground truths.",
            "R3 uses a literature-motivated VRU safety emphasis; the 3x weight is explicit and auditable, not universal.",
            "Stage 5 replaces older safety-first and auxiliary label files; all current effect labels are evaluation-only.",
            "All risk-optimal labels must remain outside pre-writeback CalibGuard decisions.",
        ],
        "sample_rows": sample_rows,
        "failures": failures,
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "row_count": report["row_count"],
                "selected_primary_risk": report["selected_primary_risk"],
                "risk_label_counts": report["risk_label_counts"],
                "output": display_path(args.output),
                "report": display_path(args.report),
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
