#!/usr/bin/env python3
"""Audit Stage 9 v2 score compression and observable beneficial subset."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_beneficial_rescue_signal as rescue  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_STAGE9_AUDIT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_audit.json"
DEFAULT_RESCUE_AUDIT = ROOT / "outputs" / "stage9_beneficial_rescue_signal_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_score_compression_observable_beneficial_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]
FAILURE_TYPES = [
    "score_compression",
    "temporal_inconsistent",
    "low_lidar_support",
    "structure_only",
    "false_hazard",
    "label_observation_mismatch",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--stage9-audit", type=Path, default=DEFAULT_STAGE9_AUDIT)
    parser.add_argument("--rescue-audit", type=Path, default=DEFAULT_RESCUE_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def value(row: dict[str, Any], field: str) -> float:
    if field == "interface_score":
        return rescue.interface_score(row)
    return rescue.num(row, field)


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(rescue.qtile(values, q), 6)


def fraction(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> float:
    if not rows:
        return 0.0
    return round(sum(1 for row in rows if predicate(row)) / len(rows), 6)


def auc(values: list[tuple[float, bool]], *, higher_is_positive: bool = True) -> float | None:
    if not higher_is_positive:
        values = [(-score, positive) for score, positive in values]
    positives = sum(1 for _, positive in values if positive)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        return None
    ranked = sorted(values, key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(ranked):
        next_index = index + 1
        while next_index < len(ranked) and ranked[next_index][0] == ranked[index][0]:
            next_index += 1
        avg_rank = (rank + rank + (next_index - index) - 1) / 2.0
        rank_sum += avg_rank * sum(1 for _, positive in ranked[index:next_index] if positive)
        rank += next_index - index
        index = next_index
    return round((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives), 6)


def load_ranked_rows(evidence: Path, labels_path: Path) -> tuple[list[dict[str, Any]], list[str], int]:
    labels = rescue.load_labels(labels_path)
    rows, failures, missing = rescue.load_rows(evidence, labels)
    return rows, failures, missing


def first_harmful_rank(rows: list[dict[str, Any]]) -> int | None:
    for row in rows:
        if row.get("evaluation_effect") == "harmful":
            return int(row.get("interface_rank") or 0)
    return None


def first_harmful_score(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        if row.get("evaluation_effect") == "harmful":
            return rescue.interface_score(row)
    return None


def build_thresholds(rows: list[dict[str, Any]], rescue_audit: dict[str, Any]) -> dict[str, Any]:
    base = rescue_audit.get("thresholds") or rescue.build_thresholds(rows, first_harmful_score(rows))
    thresholds = dict(base)
    thresholds.update(
        {
            "gain_saturation_min": 0.95,
            "observable_target_gain_min": max(0.50, float(base.get("low_paired_gain_target") or 0.25) * 1.5),
            "observable_recovery_gain_min": max(0.65, float(base.get("low_recovery_gain") or 0.45)),
            "observable_obs_score_min": 0.85,
            "observable_temporal_conflict_max": float(base.get("temporal_conflict_high") or 0.15),
            "observable_temporal_consistency_min": 0.67,
            "observable_max_local_hazard_max": 0.20,
            "observable_target_hazard_max": 0.35,
            "high_target_gain_min": 0.95,
            "high_recovery_gain_min": 0.95,
            "strong_positive_score_min": 0.50,
        }
    )
    return thresholds


def has_target_support(row: dict[str, Any]) -> bool:
    return (
        rescue.num(row, "observability.obs_target_region_count") > 0
        and rescue.risk_group_counts(row).get("target", 0) > 0
    )


def structure_only_like(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    flags = row.get("explanation_flags") or {}
    paired_gain_target = rescue.num(row, "paired_projection_evidence.paired_gain_target")
    paired_gain_structure = rescue.num(row, "paired_projection_evidence.paired_gain_structure")
    return bool(flags.get("structure_only_gain_flag")) or (
        paired_gain_structure > max(0.12, 1.5 * paired_gain_target)
        and paired_gain_target < float(thresholds["observable_target_gain_min"])
    )


def temporal_inconsistent(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    gain = rescue.num(row, "Gain_v2")
    temporal_gain = rescue.num(row, "temporal_evidence.temporal_gain_consistency")
    gain_sign = rescue.num(row, "temporal_evidence.gain_sign_consistency", 1.0)
    temporal_conflict = rescue.num(row, "temporal_evidence.temporal_conflict_score")
    return (
        temporal_conflict >= float(thresholds["observable_temporal_conflict_max"])
        or gain_sign < 0.67
        or (gain >= 0.50 and temporal_gain < float(thresholds["temporal_gain_consistency_low"]))
    )


def false_hazard_like(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    flags = row.get("explanation_flags") or {}
    hazard = rescue.num(row, "Hazard_v2")
    target_hazard = rescue.num(row, "paired_projection_evidence.paired_hazard_target")
    structure_hazard = rescue.num(row, "paired_projection_evidence.paired_hazard_structure")
    return (
        hazard >= float(thresholds["hazard_false_positive_min_hazard"])
        and target_hazard <= float(thresholds["hazard_false_positive_max_target_hazard"])
        and structure_hazard >= target_hazard
        and flags.get("target_damage_flag") is not True
    )


def score_compressed(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    score = rescue.interface_score(row)
    first_score = thresholds.get("first_harmful_score")
    early_low, early_high = (thresholds.get("early_harmful_score_band") or [None, None])
    in_early_band = (
        isinstance(early_low, (int, float))
        and isinstance(early_high, (int, float))
        and float(early_low) <= score <= float(early_high)
    )
    near_first_harmful = (
        isinstance(first_score, (int, float))
        and abs(score - float(first_score)) <= float(thresholds["score_compression_window"])
    )
    return in_early_band or near_first_harmful


def label_observation_mismatch(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    label = str(row.get("evaluation_effect") or "")
    gain = rescue.num(row, "Gain_v2")
    hazard = rescue.num(row, "Hazard_v2")
    score = rescue.interface_score(row)
    target_hazard = rescue.num(row, "paired_projection_evidence.paired_hazard_target")
    target_gain = rescue.num(row, "paired_projection_evidence.paired_gain_target")
    recovery = rescue.num(row, "paired_projection_evidence.recovery_gain")
    if label == "beneficial":
        return (
            (gain < float(thresholds["beneficial_gain_median"]) and score < 0.0)
            or (hazard >= float(thresholds["harmful_like_hazard_min"]) and target_hazard >= 0.35)
            or not has_target_support(row)
        )
    if label == "harmful":
        return (
            gain >= float(thresholds["gain_saturation_min"])
            and hazard <= 0.35
            and target_hazard <= 0.20
            and score > 0.0
        )
    if label == "no_risk_change":
        return (
            score >= float(thresholds["strong_positive_score_min"])
            and (gain >= float(thresholds["gain_saturation_min"]) or target_gain >= float(thresholds["high_target_gain_min"]))
            and recovery >= float(thresholds["observable_recovery_gain_min"])
        )
    return False


def failure_modes(row: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    if score_compressed(row, thresholds):
        tags.append("score_compression")
    if temporal_inconsistent(row, thresholds):
        tags.append("temporal_inconsistent")
    if rescue.num(row, "observability.obs_lidar_point_count") <= float(thresholds["low_lidar_support_points"]):
        tags.append("low_lidar_support")
    if structure_only_like(row, thresholds):
        tags.append("structure_only")
    if false_hazard_like(row, thresholds):
        tags.append("false_hazard")
    if label_observation_mismatch(row, thresholds):
        tags.append("label_observation_mismatch")
    return [tag for tag in FAILURE_TYPES if tag in tags]


def observable_positive_candidate_flag(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    return (
        has_target_support(row)
        and rescue.num(row, "paired_projection_evidence.paired_gain_target")
        >= float(thresholds["observable_target_gain_min"])
        and rescue.num(row, "paired_projection_evidence.recovery_gain")
        >= float(thresholds["observable_recovery_gain_min"])
        and rescue.num(row, "observability.obs_score") >= float(thresholds["observable_obs_score_min"])
        and rescue.num(row, "observability.obs_lidar_point_count") > float(thresholds["low_lidar_support_points"])
        and rescue.num(row, "temporal_evidence.temporal_conflict_score")
        < float(thresholds["observable_temporal_conflict_max"])
        and rescue.num(row, "paired_projection_evidence.max_local_hazard")
        <= float(thresholds["observable_max_local_hazard_max"])
        and rescue.num(row, "paired_projection_evidence.paired_hazard_target")
        <= float(thresholds["observable_target_hazard_max"])
        and not structure_only_like(row, thresholds)
    )


def observable_beneficial(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    return (
        row.get("evaluation_effect") == "beneficial"
        and observable_positive_candidate_flag(row, thresholds)
        and not label_observation_mismatch(row, thresholds)
    )


def temporally_consistent_beneficial(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    return (
        row.get("evaluation_effect") == "beneficial"
        and rescue.num(row, "temporal_evidence.temporal_gain_consistency")
        >= float(thresholds["observable_temporal_consistency_min"])
        and rescue.num(row, "temporal_evidence.gain_sign_consistency", 1.0) >= 0.67
        and rescue.num(row, "temporal_evidence.temporal_conflict_score")
        < float(thresholds["observable_temporal_conflict_max"])
    )


def high_target_recovery_beneficial(row: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    return (
        row.get("evaluation_effect") == "beneficial"
        and rescue.num(row, "paired_projection_evidence.paired_gain_target")
        >= float(thresholds["high_target_gain_min"])
        and rescue.num(row, "paired_projection_evidence.recovery_gain")
        >= float(thresholds["high_recovery_gain_min"])
    )


def score_distribution_table(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for label in LABELS:
        group = [row for row in rows if row.get("evaluation_effect") == label]
        gain = [rescue.num(row, "Gain_v2") for row in group]
        interface = [rescue.interface_score(row) for row in group]
        target_gain = [rescue.num(row, "paired_projection_evidence.paired_gain_target") for row in group]
        recovery = [rescue.num(row, "paired_projection_evidence.recovery_gain") for row in group]
        hazard = [rescue.num(row, "Hazard_v2") for row in group]
        table[label] = {
            "rows": len(group),
            "Gain_v2_p25": quantile(gain, 0.25),
            "Gain_v2_p50": quantile(gain, 0.50),
            "Gain_v2_p75": quantile(gain, 0.75),
            "Gain_v2_p95": quantile(gain, 0.95),
            "interface_score_p25": quantile(interface, 0.25),
            "interface_score_p50": quantile(interface, 0.50),
            "interface_score_p75": quantile(interface, 0.75),
            "interface_score_p95": quantile(interface, 0.95),
            "target_gain_p50": quantile(target_gain, 0.50),
            "recovery_gain_p50": quantile(recovery, 0.50),
            "temporal_conflict_rate": fraction(group, lambda row: temporal_inconsistent(row, thresholds)),
            "Hazard_v2_p50": quantile(hazard, 0.50),
        }
    return table


def saturation_summary(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    gain_min = float(thresholds["gain_saturation_min"])

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(group),
            "fraction_Gain_v2_ge_0_95": fraction(group, lambda row: rescue.num(row, "Gain_v2") >= gain_min),
            "fraction_target_gain_ge_0_95": fraction(
                group,
                lambda row: rescue.num(row, "paired_projection_evidence.paired_gain_target") >= gain_min,
            ),
            "fraction_recovery_gain_ge_0_95": fraction(
                group,
                lambda row: rescue.num(row, "paired_projection_evidence.recovery_gain") >= gain_min,
            ),
            "fraction_interface_score_ge_0_50": fraction(
                group,
                lambda row: rescue.interface_score(row) >= float(thresholds["strong_positive_score_min"]),
            ),
        }

    by_label = {label: summarize([row for row in rows if row.get("evaluation_effect") == label]) for label in LABELS}
    saturated_rows = [row for row in rows if rescue.num(row, "Gain_v2") >= gain_min]
    return {
        "threshold": gain_min,
        "overall": summarize(rows),
        "by_label": by_label,
        "Gain_v2_ge_0_95_label_counts": dict(Counter(row["evaluation_effect"] for row in saturated_rows)),
    }


def positive_interface_purity_table(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    gain_min = float(thresholds["gain_saturation_min"])
    qualified_min = 0.90
    qualified_interface_min = 0.80
    strong_min = 0.95

    def raw_positive(row: dict[str, Any]) -> float:
        value = rescue.nested(row, "positive_evidence_interface.raw_positive_evidence", None)
        return float(value) if isinstance(value, (int, float)) else rescue.num(row, "Gain_v2")

    def qualified_positive(row: dict[str, Any]) -> float:
        return rescue.num(row, "positive_evidence_interface.qualified_positive_evidence")

    def strong_rescue(row: dict[str, Any]) -> float:
        return rescue.num(row, "positive_evidence_interface.strong_rescue_evidence")

    def gate_pass(row: dict[str, Any], key: str) -> bool:
        return bool(rescue.nested(row, f"positive_evidence_interface.{key}", False))

    def summarize(name: str, group: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(row["evaluation_effect"] for row in group)
        total = len(group)
        beneficial = counts.get("beneficial", 0)
        harmful = counts.get("harmful", 0)
        no_risk = counts.get("no_risk_change", 0)
        return {
            "name": name,
            "rows": total,
            "label_counts": dict(counts),
            "beneficial_purity": round(beneficial / max(1, total), 6),
            "harmful_share": round(harmful / max(1, total), 6),
            "no_risk_share": round(no_risk / max(1, total), 6),
            "median_interface_score": (
                None if not group else round(float(statistics.median(rescue.interface_score(row) for row in group)), 6)
            ),
        }

    raw_high = [row for row in rows if raw_positive(row) >= gain_min]
    gain_high = [row for row in rows if rescue.num(row, "Gain_v2") >= gain_min]
    qualified_gate = [row for row in rows if gate_pass(row, "positive_qualification_gate_pass")]
    qualified_high = [
        row
        for row in rows
        if qualified_positive(row) >= qualified_min and rescue.interface_score(row) >= qualified_interface_min
    ]
    strong_rescue_rows = [
        row
        for row in rows
        if strong_rescue(row) >= strong_min or gate_pass(row, "strong_rescue_gate_pass")
    ]

    raw_summary = summarize("raw_positive_evidence_ge_0_95", raw_high)
    qualified_gate_summary = summarize("qualified_positive_gate_pass", qualified_gate)
    qualified_high_summary = summarize("qualified_high_confidence_positive_interface", qualified_high)
    strong_summary = summarize("strong_rescue_evidence_ge_0_95", strong_rescue_rows)
    return {
        "definitions": {
            "raw_positive_evidence_ge_0_95": "pre-qualification positive evidence saturation; diagnostic only",
            "Gain_v2_ge_0_95": "post-repair high-confidence Gain; reserved for strong rescue",
            "qualified_positive_gate_pass": "target-region, paired-margin, temporal-consistency, low-risk, and target-dominance gates all pass",
            "qualified_high_confidence_positive_interface": "qualified positive evidence is high and remains high after hazard/uncertainty subtraction",
            "strong_rescue_evidence_ge_0_95": "strong rescue requiring current-weak to candidate-strong target support transition",
        },
        "thresholds": {
            "raw_positive_min": gain_min,
            "Gain_v2_high_min": gain_min,
            "qualified_positive_min": qualified_min,
            "qualified_interface_score_min": qualified_interface_min,
            "strong_rescue_min": strong_min,
        },
        "rows": {
            "raw_positive_evidence_ge_0_95": raw_summary,
            "Gain_v2_ge_0_95": summarize("Gain_v2_ge_0_95", gain_high),
            "qualified_positive_gate_pass": qualified_gate_summary,
            "qualified_high_confidence_positive_interface": qualified_high_summary,
            "strong_rescue_evidence_ge_0_95": strong_summary,
        },
        "summary": {
            "qualified_gate_no_risk_share": qualified_gate_summary["no_risk_share"],
            "qualified_high_no_risk_share": qualified_high_summary["no_risk_share"],
            "raw_high_beneficial_purity": raw_summary["beneficial_purity"],
            "qualified_high_beneficial_purity": qualified_high_summary["beneficial_purity"],
            "strong_rescue_rows": strong_summary["rows"],
        },
    }


def subset_metrics(
    name: str,
    rows: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
    *,
    first_harmful: int | None,
) -> dict[str, Any]:
    positives = [row for row in rows if predicate(row)]
    positive_ids = {id(row) for row in positives}
    if positives:
        median_score = statistics.median(rescue.interface_score(row) for row in positives)
        first_positive_rank = min(int(row.get("interface_rank") or 0) for row in positives)
        positive_before_first_harmful = sum(
            1
            for row in positives
            if first_harmful is not None and int(row.get("interface_rank") or 0) < first_harmful
        )
        harmful_ahead_median = sum(
            1
            for row in rows
            if row.get("evaluation_effect") == "harmful" and rescue.interface_score(row) >= median_score
        )
        no_risk_ahead_median = sum(
            1
            for row in rows
            if row.get("evaluation_effect") == "no_risk_change" and rescue.interface_score(row) >= median_score
        )
    else:
        median_score = None
        first_positive_rank = None
        positive_before_first_harmful = 0
        harmful_ahead_median = None
        no_risk_ahead_median = None
    return {
        "name": name,
        "count": len(positives),
        "first_positive_rank": first_positive_rank,
        "positive_before_first_harmful": positive_before_first_harmful,
        "beneficial_auc_by_Gain_v2": auc([(rescue.num(row, "Gain_v2"), id(row) in positive_ids) for row in rows]),
        "beneficial_auc_by_interface_score": auc([(rescue.interface_score(row), id(row) in positive_ids) for row in rows]),
        "harmful_intrusion_ahead_of_subset_median_score": harmful_ahead_median,
        "no_risk_intrusion_ahead_of_subset_median_score": no_risk_ahead_median,
        "median_interface_score": round(float(median_score), 6) if median_score is not None else None,
        "positive_in_top50": sum(1 for row in rows[:50] if id(row) in positive_ids),
    }


def observable_subset_table(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    first_harmful = first_harmful_rank(rows)
    online_observable = [row for row in rows if observable_positive_candidate_flag(row, thresholds)]
    return {
        "definitions": {
            "all_beneficial": "all R0 beneficial labels joined after Stage 9 evidence extraction",
            "observable_beneficial": "beneficial rows that satisfy pre-writeback observable positive conditions and are not label-observation mismatch",
            "temporally_consistent_beneficial": "beneficial rows with stable positive temporal evidence",
            "high_target_recovery_beneficial": "beneficial rows with high target paired gain and recovery gain",
            "harmful_intrusion": "harmful rows ranked above the subset median interface score",
        },
        "observable_positive_candidate_flag_label_counts": dict(Counter(row["evaluation_effect"] for row in online_observable)),
        "observable_positive_candidate_rows": len(online_observable),
        "rows": {
            "all_beneficial": subset_metrics(
                "all beneficial",
                rows,
                lambda row: row.get("evaluation_effect") == "beneficial",
                first_harmful=first_harmful,
            ),
            "observable_beneficial": subset_metrics(
                "observable beneficial",
                rows,
                lambda row: observable_beneficial(row, thresholds),
                first_harmful=first_harmful,
            ),
            "temporally_consistent_beneficial": subset_metrics(
                "temporally consistent beneficial",
                rows,
                lambda row: temporally_consistent_beneficial(row, thresholds),
                first_harmful=first_harmful,
            ),
            "high_target_recovery_beneficial": subset_metrics(
                "high target recovery beneficial",
                rows,
                lambda row: high_target_recovery_beneficial(row, thresholds),
                first_harmful=first_harmful,
            ),
        },
    }


def failure_crosstab(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    table = {failure: {label: 0 for label in LABELS} for failure in FAILURE_TYPES}
    row_examples: dict[str, list[dict[str, Any]]] = {failure: [] for failure in FAILURE_TYPES}
    for row in rows:
        label = str(row.get("evaluation_effect") or "")
        for tag in failure_modes(row, thresholds):
            if label in table[tag]:
                table[tag][label] += 1
            if len(row_examples[tag]) < 6:
                row_examples[tag].append(
                    {
                        "candidate_id": row.get("candidate_id"),
                        "label": label,
                        "rank": row.get("interface_rank"),
                        "interface_score": round(rescue.interface_score(row), 6),
                        "Gain_v2": round(rescue.num(row, "Gain_v2"), 6),
                        "Hazard_v2": round(rescue.num(row, "Hazard_v2"), 6),
                    }
                )
    return {
        "counts": table,
        "examples": row_examples,
    }


def main() -> None:
    args = parse_args()
    rows, failures, missing_labels = load_ranked_rows(args.evidence, args.labels)
    stage9_audit = rescue.read_json(args.stage9_audit)
    rescue_audit = rescue.read_json(args.rescue_audit)
    if not rows:
        failures.append("no joined Stage 9 v2 rows")
    if not rescue_audit.get("ready"):
        failures.append(f"beneficial rescue audit is not ready: {rel(args.rescue_audit)}")
    first_harmful = first_harmful_rank(rows)
    thresholds = build_thresholds(rows, rescue_audit)
    score_distribution = score_distribution_table(rows, thresholds)
    gain_saturation = saturation_summary(rows, thresholds)
    observable_subsets = observable_subset_table(rows, thresholds)
    positive_interface_purity = positive_interface_purity_table(rows, thresholds)
    cross_tab = failure_crosstab(rows, thresholds)

    harmful_gain_sat = gain_saturation["by_label"]["harmful"]["fraction_Gain_v2_ge_0_95"]
    no_risk_gain_sat = gain_saturation["by_label"]["no_risk_change"]["fraction_Gain_v2_ge_0_95"]
    beneficial_gain_sat = gain_saturation["by_label"]["beneficial"]["fraction_Gain_v2_ge_0_95"]
    temporal_beneficial_rate = score_distribution["beneficial"]["temporal_conflict_rate"]
    observable = observable_subsets["rows"]["observable_beneficial"]
    all_beneficial = observable_subsets["rows"]["all_beneficial"]
    temporal_consistent = observable_subsets["rows"]["temporally_consistent_beneficial"]
    observable_candidate_counts = observable_subsets["observable_positive_candidate_flag_label_counts"]
    observable_candidate_total = sum(int(value) for value in observable_candidate_counts.values())
    previous_observable_no_risk_share = round(
        int(observable_candidate_counts.get("no_risk_change", 0)) / max(1, observable_candidate_total),
        6,
    )
    purity_summary = positive_interface_purity["summary"]
    repair_targets = {
        "harmful_Gain_v2_ge_0_95_below_previous_0_278846": bool(harmful_gain_sat < 0.278846),
        "no_risk_Gain_v2_ge_0_95_below_previous_0_184103": bool(no_risk_gain_sat < 0.184103),
        "qualified_gate_no_risk_share_below_observable_candidate_share": bool(
            purity_summary["qualified_gate_no_risk_share"] < previous_observable_no_risk_share
        ),
        "qualified_high_purity_above_raw_high_purity": bool(
            purity_summary["qualified_high_beneficial_purity"] > purity_summary["raw_high_beneficial_purity"]
        ),
        "temporally_consistent_beneficial_gain_auc_stays_strong": bool(
            (temporal_consistent["beneficial_auc_by_Gain_v2"] or 0.0) >= 0.75
        ),
        "temporally_consistent_beneficial_interface_auc_stays_strong": bool(
            (temporal_consistent["beneficial_auc_by_interface_score"] or 0.0) >= 0.90
        ),
        "zero_harm_beneficial_before_first_harmful_not_worse_than_one": bool(
            int(all_beneficial["positive_before_first_harmful"] or 0) >= 1
        ),
    }
    repair_targets_met = all(repair_targets.values())
    ready = bool(rows) and first_harmful is not None and not failures
    result = {
        "schema_version": "calibguard.stage9_score_compression_observable_beneficial_audit.v2",
        "ready": ready,
        "stage": "Stage 9 v2 repaired positive interface audit",
        "claim_boundary": (
            "Evaluation-only diagnosis. Stage 5 labels are joined only after frozen Stage 9 v2 evidence extraction. "
            "observable_positive_candidate_flag and positive-interface purity are audit-only pre-writeback summaries, not new labels."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "labels": rel(args.labels),
            "stage9_v2_audit": rel(args.stage9_audit),
            "beneficial_rescue_audit": rel(args.rescue_audit),
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "effect_counts": dict(Counter(row["evaluation_effect"] for row in rows)),
        "first_harmful_rank": first_harmful,
        "tables": {
            "score_distribution": score_distribution,
            "gain_saturation": gain_saturation,
            "observable_beneficial_subset": observable_subsets,
            "positive_interface_purity": positive_interface_purity,
            "failure_mode_crosstab": cross_tab,
        },
        "thresholds": thresholds,
        "diagnosis": {
            "score_compression_confirmed": bool(harmful_gain_sat >= 0.20 or no_risk_gain_sat >= 0.20),
            "gain_saturation_by_label": {
                "beneficial": beneficial_gain_sat,
                "harmful": harmful_gain_sat,
                "no_risk_change": no_risk_gain_sat,
            },
            "temporal_inconsistency_is_major_blocker": bool(temporal_beneficial_rate >= 0.40),
            "observable_subset_available": bool(observable["count"] > 0),
            "previous_observable_positive_candidate_no_risk_share": previous_observable_no_risk_share,
            "positive_interface_purity_summary": purity_summary,
            "repair_targets": repair_targets,
            "repair_targets_met": repair_targets_met,
            "observable_beneficial_auc_gain_delta_vs_all": (
                None
                if observable["beneficial_auc_by_Gain_v2"] is None
                or all_beneficial["beneficial_auc_by_Gain_v2"] is None
                else round(
                    observable["beneficial_auc_by_Gain_v2"] - all_beneficial["beneficial_auc_by_Gain_v2"],
                    6,
                )
            ),
            "interpretation": (
                "Stage 9 now separates raw positive evidence from the qualified positive interface. Gain_v2 is "
                "de-saturated, temporal agreement is a qualification gate, and Gain>=0.95 is reserved for strong "
                "rescue evidence requiring a current-weak to candidate-strong target support transition."
            ),
        },
        "target_readiness": {
            "stage9_v2_evidence_reconstruction_complete": bool(stage9_audit.get("ready")),
            "score_compression_audit_complete": ready,
            "repair_targets_met": repair_targets_met,
            "stage10_blocked": True,
            "state_marker": (
                "freeze_stage9_repaired_positive_interface"
                if repair_targets_met
                else "continue_stage9_positive_interface_repair"
            ),
        },
        "not_claimed": [
            "observable beneficial is an online label",
            "Stage 10 policy is ready",
            "all R0 beneficial samples accepted",
        ],
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": result["rows_joined"],
                "first_harmful_rank": result["first_harmful_rank"],
                "gain_saturation_by_label": result["diagnosis"]["gain_saturation_by_label"],
                "positive_interface_purity_summary": result["diagnosis"]["positive_interface_purity_summary"],
                "repair_targets": result["diagnosis"]["repair_targets"],
                "repair_targets_met": result["diagnosis"]["repair_targets_met"],
                "observable_beneficial_count": observable["count"],
                "observable_beneficial_auc_by_Gain_v2": observable["beneficial_auc_by_Gain_v2"],
                "state_marker": result["target_readiness"]["state_marker"],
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
