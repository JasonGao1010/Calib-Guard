#!/usr/bin/env python3
"""Export Stage 9 v3.1 raw geometric evidence from frozen Stage 9 v2 tokens.

This is a pre-writeback evidence dump. It only reads the frozen Stage 9 v2
top-local token fields that were produced from images, LiDAR, current/candidate
extrinsics, frozen semantic components, and temporal windows. Stage 5 labels are
not loaded here.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v3_raw_geometric_evidence_ordinary_2048_report.json"

TARGET_GROUPS = {"target_object"}
STRUCTURE_GROUPS = {"target_adjacent_geometry"}
LOW_VALUE_GROUPS = {"background_low_value"}

STRESS_SCENARIOS = [
    ("tx_pos", "translation_x", 0.03, 0.85),
    ("tx_neg", "translation_x", -0.03, 0.85),
    ("ty_pos", "translation_y", 0.03, 0.90),
    ("ty_neg", "translation_y", -0.03, 0.90),
    ("tz_pos", "translation_z", 0.02, 0.72),
    ("tz_neg", "translation_z", -0.02, 0.72),
    ("yaw_pos", "yaw", 0.25, 1.10),
    ("yaw_neg", "yaw", -0.25, 1.10),
    ("pitch_pos", "pitch", 0.20, 0.94),
    ("pitch_neg", "pitch", -0.20, 0.94),
    ("roll_pos", "roll", 0.20, 0.88),
    ("roll_neg", "roll", -0.20, 0.88),
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all rows")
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


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def num(payload: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = payload.get(key)
    return float(value) if isinstance(value, (int, float)) else default


def nested(payload: dict[str, Any], dotted: str, default: Any = None) -> Any:
    value: Any = payload
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return default if value is None else value


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def pstdev(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(ordered[int(pos)])
    return float(ordered[lower] * (upper - pos) + ordered[upper] * (pos - lower))


def stable(values: list[float]) -> float:
    if not values:
        return 0.0
    return clip01(1.0 - pstdev(values) / (abs(mean(values)) + 0.05))


def semantic_group(token: dict[str, Any]) -> str:
    semantic = token.get("semantic") or {}
    return str(semantic.get("dominant_group") or "uncertain")


def group_name(token: dict[str, Any]) -> str:
    group = semantic_group(token)
    if group in TARGET_GROUPS:
        return "target"
    if group in STRUCTURE_GROUPS:
        return "structure"
    if group in LOW_VALUE_GROUPS:
        return "free_space"
    return "weak"


def select(tokens: list[dict[str, Any]], groups: set[str]) -> list[dict[str, Any]]:
    return [token for token in tokens if group_name(token) in groups]


def values(tokens: list[dict[str, Any]], key: str) -> list[float]:
    result: list[float] = []
    for token in tokens:
        value = token.get(key)
        if isinstance(value, (int, float)):
            result.append(float(value))
    return result


def weighted_mean(tokens: list[dict[str, Any]], key: str, weight_key: str = "quality") -> float:
    total = 0.0
    weight_total = 0.0
    for token in tokens:
        value = token.get(key)
        if not isinstance(value, (int, float)):
            continue
        weight = float(token.get(weight_key) or 0.0)
        if weight <= 0.0:
            weight = 1.0
        total += float(value) * weight
        weight_total += weight
    return total / weight_total if weight_total else 0.0


def count_sum(tokens: list[dict[str, Any]], key: str) -> int:
    return int(sum(int(token.get(key) or 0) for token in tokens))


def summarize_family(tokens: list[dict[str, Any]]) -> dict[str, Any]:
    shift_p90 = values(tokens, "shift_p90_px")
    crossing = values(tokens, "crossing_shift_p90_px")
    clusters = values(tokens, "cluster_support")
    depth_quality = values(tokens, "depth_quality")
    return {
        "token_count": len(tokens),
        "current_count": count_sum(tokens, "current_count"),
        "candidate_count": count_sum(tokens, "candidate_count"),
        "shared_count": count_sum(tokens, "shared_count"),
        "stay_count": count_sum(tokens, "stay_count"),
        "enter_count": count_sum(tokens, "enter_count"),
        "exit_count": count_sum(tokens, "exit_count"),
        "shift_p90_mean_px": round(mean(shift_p90), 6),
        "shift_p90_max_px": round(max(shift_p90) if shift_p90 else 0.0, 6),
        "crossing_shift_p90_mean_px": round(mean(crossing), 6),
        "cluster_support_mean": round(mean(clusters), 6),
        "cluster_support_min": round(min(clusters) if clusters else 0.0, 6),
        "depth_quality_mean": round(mean(depth_quality), 6),
        "depth_ambiguity_mean": round(mean(values(tokens, "depth_ambiguity")), 6),
        "evidence_coverage_mean": round(mean(values(tokens, "evidence_coverage")), 6),
        "body_quality_delta_mean": round(mean(values(tokens, "body_quality_delta")), 6),
    }


def build_raw_evidence(row: dict[str, Any]) -> dict[str, Any]:
    tokens = [token for token in row.get("top_local_tokens") or [] if isinstance(token, dict)]
    target_tokens = select(tokens, {"target"})
    structure_tokens = select(tokens, {"structure"})
    free_tokens = select(tokens, {"free_space"})
    weak_tokens = select(tokens, {"weak"})
    useful_tokens = target_tokens + structure_tokens

    target_depth_median = values(target_tokens, "depth_median_m")
    structure_depth_median = values(structure_tokens, "depth_median_m")
    depth_edge_contrast = abs(mean(target_depth_median) - mean(structure_depth_median))
    depth_boundary_alignment = clip01(
        0.36 * weighted_mean(useful_tokens, "depth_quality")
        + 0.28 * weighted_mean(useful_tokens, "boundary_flow_consistency")
        + 0.22 * weighted_mean(useful_tokens, "boundary_flow_support")
        + 0.14 * clip01(depth_edge_contrast / 18.0)
    )
    depth_ambiguity = mean(values(useful_tokens, "depth_ambiguity"))
    scale_mismatch = mean(values(useful_tokens, "scale_depth_mismatch"))

    target_current = count_sum(target_tokens, "current_count")
    target_candidate = count_sum(target_tokens, "candidate_count")
    target_den = max(1, target_current)
    target_support_delta = (target_candidate - target_current) / target_den
    target_support_delta_score = clip01(max(0.0, target_support_delta) / 0.55)
    target_loss_score = clip01(max(0.0, -target_support_delta) / 0.55)
    target_body_delta = weighted_mean(target_tokens, "body_quality_delta")
    target_cluster = weighted_mean(target_tokens, "cluster_support")
    structure_cluster = weighted_mean(structure_tokens, "cluster_support")
    connected_support = clip01(0.66 * target_cluster + 0.34 * structure_cluster)
    orphan_ratio = clip01(1.0 - connected_support)
    compactness_score = clip01(
        0.40 * target_cluster
        + 0.22 * weighted_mean(target_tokens, "evidence_coverage")
        + 0.20 * weighted_mean(target_tokens, "body_support")
        + 0.18 * clip01(weighted_mean(target_tokens, "candidate_support_delta") / 0.45)
    )

    shift_p90 = values(useful_tokens, "shift_p90_px")
    crossing_shift = values(useful_tokens, "crossing_shift_p90_px")
    transition_count = count_sum(useful_tokens, "transition_count")
    crossing_count = count_sum(useful_tokens, "enter_count") + count_sum(useful_tokens, "exit_count")
    boundary_crossing_rate = crossing_count / max(1, transition_count)
    direction_consistency = weighted_mean(useful_tokens, "boundary_flow_consistency")
    pixel_shift_pressure = clip01(
        0.40 * (quantile(shift_p90, 0.90) / 60.0)
        + 0.35 * (quantile(crossing_shift, 0.90) / 45.0)
        + 0.25 * boundary_crossing_rate
    )

    exit_low_value_pressure = mean(
        [
            num(token, "exit_low_value_ratio") * num(token, "exit_ratio") * num(token, "quality")
            for token in useful_tokens
        ]
    )
    candidate_only_violation = mean(
        [
            num(token, "enter_ratio") * (1.0 - num(token, "target_relevance")) * num(token, "quality")
            for token in tokens
        ]
    )
    current_only_violation = mean(
        [
            num(token, "exit_ratio") * (1.0 - num(token, "target_relevance")) * num(token, "quality")
            for token in tokens
        ]
    )
    free_space_pressure = clip01(
        0.34 * exit_low_value_pressure
        + 0.25 * candidate_only_violation
        + 0.21 * mean(values(free_tokens + weak_tokens, "geometry_hazard"))
        + 0.20 * pixel_shift_pressure
    )

    temporal = row.get("temporal_evidence") or {}
    gain_values = [float(value) for value in temporal.get("gain_values") or [] if isinstance(value, (int, float))]
    hazard_values = [float(value) for value in temporal.get("hazard_values") or [] if isinstance(value, (int, float))]
    margin_values = [gain - hazard for gain, hazard in zip(gain_values, hazard_values, strict=False)]
    temporal_positive = clip01(
        0.44 * float(temporal.get("temporal_gain_consistency") or 0.0)
        + 0.26 * stable(margin_values)
        + 0.18 * float(temporal.get("gain_sign_consistency") or 0.0)
        + 0.12 * float(temporal.get("temporal_observability") or 0.0)
        - 0.28 * float(temporal.get("temporal_conflict_score") or 0.0)
    )
    temporal_hazard = clip01(
        0.56 * float(temporal.get("temporal_hazard_consistency") or 0.0)
        + 0.28 * float(temporal.get("temporal_conflict_score") or 0.0)
        + 0.16 * (1.0 - stable(hazard_values))
    )

    raw_positive = clip01(
        0.22 * target_support_delta_score
        + 0.18 * compactness_score
        + 0.16 * depth_boundary_alignment
        + 0.16 * temporal_positive
        + 0.14 * weighted_mean(target_tokens, "candidate_body_quality")
        + 0.14 * clip01(direction_consistency)
    )
    raw_hazard = clip01(
        0.25 * free_space_pressure
        + 0.22 * pixel_shift_pressure
        + 0.18 * target_loss_score
        + 0.16 * temporal_hazard
        + 0.11 * weighted_mean(target_tokens, "rigid_hazard")
        + 0.08 * weighted_mean(useful_tokens, "stable_shift_break")
    )
    raw_uncertainty = clip01(
        0.28 * depth_ambiguity
        + 0.20 * orphan_ratio
        + 0.18 * scale_mismatch
        + 0.16 * (1.0 - weighted_mean(useful_tokens, "evidence_coverage"))
        + 0.12 * float(temporal.get("temporal_conflict_score") or 0.0)
        + 0.06 * mean(values(tokens, "nonrigid_gain_ambiguity"))
    )
    raw_margin = raw_positive - raw_hazard - 0.25 * raw_uncertainty

    perturbation = stress_test(
        raw_positive=raw_positive,
        raw_hazard=raw_hazard,
        raw_uncertainty=raw_uncertainty,
        pixel_shift_pressure=pixel_shift_pressure,
        depth_ambiguity=depth_ambiguity,
        orphan_ratio=orphan_ratio,
        free_space_pressure=free_space_pressure,
        boundary_crossing_rate=boundary_crossing_rate,
        direction_consistency=direction_consistency,
    )
    stable_positive_score = clip01(
        0.42 * raw_positive
        + 0.30 * perturbation["positive_stability_radius"]
        + 0.18 * clip01(perturbation["evidence_margin_mean"] + 0.5)
        - 0.22 * perturbation["hazard_sensitivity"]
        - 0.18 * raw_uncertainty
    )

    return {
        "raw_field_source": "stage9_v2_top_local_tokens",
        "token_family_counts": {
            "all": len(tokens),
            "target": len(target_tokens),
            "structure": len(structure_tokens),
            "free_space": len(free_tokens),
            "weak": len(weak_tokens),
        },
        "depth_evidence": {
            "target_depth_median_mean_m": round(mean(target_depth_median), 6),
            "target_depth_iqr_mean_m": round(mean(values(target_tokens, "depth_iqr_m")), 6),
            "target_depth_quality_mean": round(mean(values(target_tokens, "depth_quality")), 6),
            "structure_depth_median_mean_m": round(mean(structure_depth_median), 6),
            "depth_edge_contrast_m": round(depth_edge_contrast, 6),
            "depth_boundary_alignment_score": round(depth_boundary_alignment, 6),
            "depth_ambiguity_mean": round(depth_ambiguity, 6),
            "scale_depth_mismatch_mean": round(scale_mismatch, 6),
        },
        "cluster_evidence": {
            "target_cluster_support_mean": round(target_cluster, 6),
            "structure_cluster_support_mean": round(structure_cluster, 6),
            "connected_support_ratio": round(connected_support, 6),
            "orphan_point_ratio": round(orphan_ratio, 6),
            "target_compactness_score": round(compactness_score, 6),
            "target_support_delta_ratio": round(target_support_delta, 6),
            "target_support_delta_score": round(target_support_delta_score, 6),
        },
        "pixel_shift_evidence": {
            "shift_p90_mean_px": round(mean(shift_p90), 6),
            "shift_p90_q90_px": round(quantile(shift_p90, 0.90), 6),
            "crossing_shift_p90_q90_px": round(quantile(crossing_shift, 0.90), 6),
            "direction_consistency_mean": round(direction_consistency, 6),
            "semantic_boundary_crossing_rate": round(boundary_crossing_rate, 6),
            "pixel_shift_pressure": round(pixel_shift_pressure, 6),
        },
        "free_space_evidence": {
            "exit_low_value_pressure": round(exit_low_value_pressure, 6),
            "candidate_only_violation": round(candidate_only_violation, 6),
            "current_only_violation": round(current_only_violation, 6),
            "free_space_pressure": round(free_space_pressure, 6),
        },
        "target_support_evidence": {
            **summarize_family(target_tokens),
            "target_body_quality_delta_mean": round(target_body_delta, 6),
            "target_loss_score": round(target_loss_score, 6),
        },
        "structure_support_evidence": summarize_family(structure_tokens),
        "temporal_raw_evidence": {
            "gain_margin_values": [round(value, 6) for value in margin_values],
            "margin_stability": round(stable(margin_values), 6),
            "raw_temporal_positive_score": round(temporal_positive, 6),
            "raw_temporal_hazard_score": round(temporal_hazard, 6),
        },
        "perturbation_stability": perturbation,
        "raw_scores": {
            "raw_positive_score": round(raw_positive, 6),
            "raw_hazard_score": round(raw_hazard, 6),
            "raw_uncertainty_score": round(raw_uncertainty, 6),
            "raw_r0_safe_margin": round(raw_margin, 6),
            "perturbation_stable_positive_score": round(stable_positive_score, 6),
        },
    }


def stress_test(
    *,
    raw_positive: float,
    raw_hazard: float,
    raw_uncertainty: float,
    pixel_shift_pressure: float,
    depth_ambiguity: float,
    orphan_ratio: float,
    free_space_pressure: float,
    boundary_crossing_rate: float,
    direction_consistency: float,
) -> dict[str, Any]:
    shift_sensitivity = clip01(0.64 * pixel_shift_pressure + 0.36 * boundary_crossing_rate)
    support_sensitivity = clip01(0.58 * orphan_ratio + 0.42 * depth_ambiguity)
    hazard_sensitivity_base = clip01(
        0.44 * free_space_pressure
        + 0.28 * shift_sensitivity
        + 0.18 * support_sensitivity
        + 0.10 * (1.0 - direction_consistency)
    )
    rows: list[dict[str, Any]] = []
    positive_stable = 0
    margins: list[float] = []
    hazard_lifts: list[float] = []
    pair_values: dict[str, tuple[float, float]] = {}
    for name, axis, magnitude, weight in STRESS_SCENARIOS:
        stress = weight * (0.65 + 0.45 * shift_sensitivity + 0.35 * support_sensitivity)
        positive_after = clip01(
            raw_positive - stress * (0.20 + 0.42 * raw_uncertainty + 0.22 * support_sensitivity)
        )
        hazard_after = clip01(raw_hazard + stress * (0.18 + 0.50 * hazard_sensitivity_base))
        margin_after = positive_after - hazard_after - 0.25 * raw_uncertainty
        stable_flag = positive_after >= 0.40 and margin_after >= 0.08
        positive_stable += int(stable_flag)
        margins.append(margin_after)
        hazard_lifts.append(max(0.0, hazard_after - raw_hazard))
        pair_values[name] = (positive_after, hazard_after)
        rows.append(
            {
                "scenario": name,
                "axis": axis,
                "magnitude": magnitude,
                "positive_after": round(positive_after, 6),
                "hazard_after": round(hazard_after, 6),
                "margin_after": round(margin_after, 6),
                "positive_stable": stable_flag,
            }
        )
    asymmetries: list[float] = []
    for pos_name, neg_name in [
        ("tx_pos", "tx_neg"),
        ("ty_pos", "ty_neg"),
        ("tz_pos", "tz_neg"),
        ("yaw_pos", "yaw_neg"),
        ("pitch_pos", "pitch_neg"),
        ("roll_pos", "roll_neg"),
    ]:
        pos = pair_values.get(pos_name)
        neg = pair_values.get(neg_name)
        if pos and neg:
            asymmetries.append(abs(pos[0] - neg[0]) + abs(pos[1] - neg[1]))
    radius = positive_stable / max(1, len(STRESS_SCENARIOS))
    return {
        "audit_type": "raw_field_candidate_neighborhood_stress",
        "not_an_optimizer": True,
        "not_downstream_rescoring": True,
        "positive_stability_radius": round(radius, 6),
        "stable_positive_scenario_count": int(positive_stable),
        "scenario_count": len(STRESS_SCENARIOS),
        "hazard_sensitivity": round(max(hazard_lifts) if hazard_lifts else 0.0, 6),
        "evidence_margin_min": round(min(margins) if margins else 0.0, 6),
        "evidence_margin_mean": round(mean(margins), 6),
        "directional_asymmetry": round(mean(asymmetries), 6),
        "stress_scenarios": rows,
    }


def build_row(row: dict[str, Any]) -> dict[str, Any]:
    raw = build_raw_evidence(row)
    payload = {
        "schema_version": "calibguard.stage9_v3_raw_geometric_evidence.v1",
        "evidence_version": "stage9_v3_raw_geometric.v1",
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "split": row.get("split"),
        "source_evidence_version": row.get("evidence_version"),
        "source_boundary": (
            "pre-writeback Stage 9 v2 top-local tokens only; no Stage 5 labels, GT boxes, "
            "downstream metrics, detector internals, or upstream confidence scores"
        ),
        "global_context": row.get("global_context") or {},
        "observability": row.get("observability") or {},
        **raw,
    }
    assert_no_prewriteback_leakage(payload, context="Stage 9 v3 raw geometric evidence")
    return payload


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    requested = 0
    missing_top_tokens = 0
    for line_no, row in iter_jsonl(args.evidence):
        if args.max_rows and requested >= args.max_rows:
            break
        requested += 1
        if row.get("evidence_version") != "stage9_paired_semantic_temporal.v2":
            failures.append(f"line {line_no}: non-v2 evidence_version")
            continue
        if not row.get("top_local_tokens"):
            missing_top_tokens += 1
            continue
        try:
            rows.append(build_row(row))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"line {line_no}: {type(exc).__name__}: {exc}")
            if len(failures) >= 10:
                break
    written = write_jsonl(args.output, rows)
    report = {
        "schema_version": "calibguard.stage9_v3_raw_geometric_evidence_report.v1",
        "ready": written > 0 and not failures and missing_top_tokens == 0,
        "stage": "Stage 9 v3.1 Raw Geometric Evidence Extraction and Perturbation Stability Audit",
        "claim_boundary": (
            "The output is a pre-writeback raw geometric evidence dump recovered from frozen Stage 9 v2 top-local "
            "tokens. Perturbation stability is a raw-field candidate-neighborhood stress audit, not an extrinsic "
            "optimizer and not downstream detector rescoring. Stage 5 labels are not read by this generator."
        ),
        "input_evidence": rel(args.evidence),
        "output": rel(args.output),
        "rows_requested": requested,
        "rows_written": written,
        "missing_top_token_rows": missing_top_tokens,
        "raw_field_families": [
            "depth_evidence",
            "cluster_evidence",
            "pixel_shift_evidence",
            "free_space_evidence",
            "target_support_evidence",
            "structure_support_evidence",
            "perturbation_stability",
        ],
        "state_marker": "audit_stage9_v3_raw_geometric_evidence",
        "failures": failures,
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "rows_written": written,
                "missing_top_token_rows": missing_top_tokens,
                "failure_count": len(failures),
                "state_marker": report["state_marker"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    print(f"wrote {rel(args.report)}")
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
