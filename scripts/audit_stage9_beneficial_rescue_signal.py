#!/usr/bin/env python3
"""Audit why Stage 9 v2 does not rescue enough beneficial candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_STAGE9_AUDIT = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_audit.json"
DEFAULT_LEGACY_TUNING = ROOT / "outputs" / "stage10_trihead_policy_tuning.json"
DEFAULT_LEGACY_DECISIONS = ROOT / "outputs" / "stage10_trihead_policy_decisions_ordinary_2048.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_beneficial_rescue_signal_audit.json"

FAILURE_TYPES = [
    "no_visible_target_region",
    "low_lidar_support",
    "gain_structure_only",
    "gain_not_paired",
    "hazard_false_positive",
    "temporal_inconsistent",
    "label_observation_mismatch",
    "score_compression",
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
    parser.add_argument("--legacy-tuning", type=Path, default=DEFAULT_LEGACY_TUNING)
    parser.add_argument("--legacy-decisions", type=Path, default=DEFAULT_LEGACY_DECISIONS)
    parser.add_argument("--legacy-expected-beneficial-count", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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


def nested(row: dict[str, Any], dotted: str, default: Any = 0.0) -> Any:
    value: Any = row
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    return default if value is None else value


def num(row: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    value = nested(row, dotted, default)
    if isinstance(value, (int, float)):
        return float(value)
    return default


def interface_score(row: dict[str, Any]) -> float:
    value = nested(row, "stage10_interface.stage10_interface_score", None)
    if isinstance(value, (int, float)):
        return float(value)
    return num(row, "Gain_v2") - num(row, "Hazard_v2") - 0.35 * num(row, "Uncertainty_v2")


def qtile(values: list[float], q: float, default: float = 0.0) -> float:
    if not values:
        return default
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def med(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 6) if values else None


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        label = str(row.get("semantic_effect_label") or row.get("stage5_primary_effect_label") or "")
        if candidate_id and label:
            labels[candidate_id] = label
    return labels


def load_rows(evidence: Path, labels: dict[str, str]) -> tuple[list[dict[str, Any]], list[str], int]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    missing_labels = 0
    if not evidence.exists():
        return [], [f"missing evidence: {rel(evidence)}"], 0
    for line_no, row in iter_jsonl(evidence):
        candidate_id = str(row.get("candidate_id") or "")
        label = labels.get(candidate_id)
        if not label:
            missing_labels += 1
            continue
        if row.get("evidence_version") != "stage9_paired_semantic_temporal.v2":
            failures.append(f"line {line_no} has non-v2 evidence_version")
            if len(failures) >= 8:
                break
        item = dict(row)
        item["evaluation_effect"] = label
        rows.append(item)
    ranked = sorted(rows, key=interface_score, reverse=True)
    for rank, row in enumerate(ranked, start=1):
        row["interface_rank"] = rank
        row["interface_score"] = round(interface_score(row), 6)
    return ranked, failures, missing_labels


def risk_group_counts(row: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for unit in row.get("region_frame_units") or []:
        if isinstance(unit, dict):
            counts[str(unit.get("risk_group") or "unknown")] += 1
    return counts


def build_thresholds(rows: list[dict[str, Any]], first_harmful_score: float | None) -> dict[str, Any]:
    beneficial = [row for row in rows if row["evaluation_effect"] == "beneficial"]
    harmful = [row for row in rows if row["evaluation_effect"] == "harmful"]
    points = [num(row, "observability.obs_lidar_point_count") for row in rows]
    beneficial_target_gain = [num(row, "paired_projection_evidence.paired_gain_target") for row in beneficial]
    beneficial_recovery = [num(row, "paired_projection_evidence.recovery_gain") for row in beneficial]
    temporal_conflict = [num(row, "temporal_evidence.temporal_conflict_score") for row in rows]
    harmful_hazard = [num(row, "Hazard_v2") for row in harmful]
    beneficial_gain = [num(row, "Gain_v2") for row in beneficial]
    early_harmful_scores = [interface_score(row) for row in harmful[:20]]
    return {
        "low_lidar_support_points": round(max(500.0, qtile(points, 0.10, 500.0)), 6),
        "low_paired_gain_target": round(max(0.25, qtile(beneficial_target_gain, 0.25, 0.25)), 6),
        "low_recovery_gain": round(max(0.45, qtile(beneficial_recovery, 0.25, 0.45)), 6),
        "hazard_false_positive_min_hazard": 0.40,
        "hazard_false_positive_max_target_hazard": 0.25,
        "temporal_conflict_high": round(max(0.15, qtile(temporal_conflict, 0.75, 0.15)), 6),
        "temporal_gain_consistency_low": 0.34,
        "score_compression_window": 0.08,
        "first_harmful_score": None if first_harmful_score is None else round(first_harmful_score, 6),
        "early_harmful_score_band": [
            round(qtile(early_harmful_scores, 0.10), 6) if early_harmful_scores else None,
            None if first_harmful_score is None else round(first_harmful_score, 6),
        ],
        "harmful_like_hazard_min": round(max(0.55, statistics.median(harmful_hazard) if harmful_hazard else 0.55), 6),
        "beneficial_gain_median": round(statistics.median(beneficial_gain), 6) if beneficial_gain else 0.0,
    }


def beneficial_failure_types(
    row: dict[str, Any],
    thresholds: dict[str, Any],
    *,
    first_harmful_rank: int | None,
) -> list[str]:
    if row["evaluation_effect"] != "beneficial":
        return []
    tags: list[str] = []
    counts = risk_group_counts(row)
    target_regions = num(row, "observability.obs_target_region_count")
    lidar_points = num(row, "observability.obs_lidar_point_count")
    paired_gain_target = num(row, "paired_projection_evidence.paired_gain_target")
    paired_gain_structure = num(row, "paired_projection_evidence.paired_gain_structure")
    recovery_gain = num(row, "paired_projection_evidence.recovery_gain")
    paired_hazard_target = num(row, "paired_projection_evidence.paired_hazard_target")
    paired_hazard_structure = num(row, "paired_projection_evidence.paired_hazard_structure")
    gain = num(row, "Gain_v2")
    hazard = num(row, "Hazard_v2")
    temporal_gain = num(row, "temporal_evidence.temporal_gain_consistency")
    gain_sign = num(row, "temporal_evidence.gain_sign_consistency", 1.0)
    temporal_conflict = num(row, "temporal_evidence.temporal_conflict_score")
    score = interface_score(row)
    flags = row.get("explanation_flags") or {}

    if target_regions <= 0 or counts.get("target", 0) <= 0:
        tags.append("no_visible_target_region")
    if lidar_points <= float(thresholds["low_lidar_support_points"]):
        tags.append("low_lidar_support")
    if flags.get("structure_only_gain_flag") is True or (
        paired_gain_structure > max(0.12, 1.5 * paired_gain_target)
        and paired_gain_target < float(thresholds["low_paired_gain_target"]) * 1.5
    ):
        tags.append("gain_structure_only")
    if paired_gain_target < float(thresholds["low_paired_gain_target"]) and recovery_gain < float(
        thresholds["low_recovery_gain"]
    ):
        tags.append("gain_not_paired")
    if (
        hazard >= float(thresholds["hazard_false_positive_min_hazard"])
        and paired_hazard_target <= float(thresholds["hazard_false_positive_max_target_hazard"])
        and paired_hazard_structure >= paired_hazard_target
        and flags.get("target_damage_flag") is not True
    ):
        tags.append("hazard_false_positive")
    if (
        temporal_conflict >= float(thresholds["temporal_conflict_high"])
        or gain_sign < 0.67
        or (gain >= 0.50 and temporal_gain < float(thresholds["temporal_gain_consistency_low"]))
    ):
        tags.append("temporal_inconsistent")
    if (
        (gain < float(thresholds["beneficial_gain_median"]) and score < 0.0)
        or (hazard >= float(thresholds["harmful_like_hazard_min"]) and paired_hazard_target >= 0.35)
        or ("no_visible_target_region" in tags)
    ):
        tags.append("label_observation_mismatch")
    first_score = thresholds.get("first_harmful_score")
    early_band = thresholds.get("early_harmful_score_band") or [None, None]
    early_low, early_high = early_band
    if (
        isinstance(first_score, (int, float))
        and first_harmful_rank is not None
        and int(row.get("interface_rank") or 0) > first_harmful_rank
        and (
            abs(score - float(first_score)) <= float(thresholds["score_compression_window"])
            or (
                isinstance(early_low, (int, float))
                and isinstance(early_high, (int, float))
                and float(early_low) <= score <= float(early_high)
            )
        )
    ):
        tags.append("score_compression")
    return [tag for tag in FAILURE_TYPES if tag in tags]


def stable_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    def key(row: dict[str, Any]) -> str:
        candidate_id = str(row.get("candidate_id") or "")
        return hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()

    return sorted(rows, key=key)[:limit]


def row_digest(row: dict[str, Any], thresholds: dict[str, Any], first_harmful_rank: int | None) -> dict[str, Any]:
    counts = risk_group_counts(row)
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "label": row.get("evaluation_effect"),
        "rank": row.get("interface_rank"),
        "interface_score": round(interface_score(row), 6),
        "Gain_v2": round(num(row, "Gain_v2"), 6),
        "Hazard_v2": round(num(row, "Hazard_v2"), 6),
        "Uncertainty_v2": round(num(row, "Uncertainty_v2"), 6),
        "obs_score": round(num(row, "observability.obs_score"), 6),
        "obs_lidar_point_count": int(num(row, "observability.obs_lidar_point_count")),
        "obs_target_region_count": int(num(row, "observability.obs_target_region_count")),
        "paired_gain_target": round(num(row, "paired_projection_evidence.paired_gain_target"), 6),
        "paired_gain_structure": round(num(row, "paired_projection_evidence.paired_gain_structure"), 6),
        "recovery_gain": round(num(row, "paired_projection_evidence.recovery_gain"), 6),
        "alignment_gain": round(num(row, "paired_projection_evidence.alignment_gain"), 6),
        "paired_hazard_target": round(num(row, "paired_projection_evidence.paired_hazard_target"), 6),
        "paired_hazard_structure": round(num(row, "paired_projection_evidence.paired_hazard_structure"), 6),
        "max_local_hazard": round(num(row, "paired_projection_evidence.max_local_hazard"), 6),
        "temporal_gain_consistency": round(num(row, "temporal_evidence.temporal_gain_consistency"), 6),
        "gain_sign_consistency": round(num(row, "temporal_evidence.gain_sign_consistency", 1.0), 6),
        "temporal_conflict_score": round(num(row, "temporal_evidence.temporal_conflict_score"), 6),
        "risk_group_unit_counts": dict(sorted(counts.items())),
        "explanation_flags": row.get("explanation_flags") or {},
        "beneficial_failure_types": beneficial_failure_types(row, thresholds, first_harmful_rank=first_harmful_rank),
    }


def summarize_group(
    name: str,
    rows: list[dict[str, Any]],
    thresholds: dict[str, Any],
    *,
    first_harmful_rank: int | None,
    available: bool = True,
    unavailable_reason: str | None = None,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    label_counts = Counter(str(row.get("evaluation_effect") or "unknown") for row in rows)
    failure_counts: Counter[str] = Counter()
    no_failure_beneficial = 0
    for row in rows:
        tags = beneficial_failure_types(row, thresholds, first_harmful_rank=first_harmful_rank)
        if row["evaluation_effect"] == "beneficial" and not tags:
            no_failure_beneficial += 1
        failure_counts.update(tags)

    def values(field: str) -> list[float]:
        if field == "interface_score":
            return [interface_score(row) for row in rows]
        return [num(row, field) for row in rows]

    unit_counts: Counter[str] = Counter()
    for row in rows:
        unit_counts.update(risk_group_counts(row))

    ranks = [int(row.get("interface_rank") or 0) for row in rows if row.get("interface_rank")]
    examples = [row_digest(row, thresholds, first_harmful_rank) for row in rows[: min(12, len(rows))]]
    return {
        "name": name,
        "available": available,
        "unavailable_reason": unavailable_reason,
        "expected_rows": expected_rows,
        "rows": len(rows),
        "label_counts": dict(label_counts),
        "rank_range": [min(ranks), max(ranks)] if ranks else None,
        "median_interface_score": med(values("interface_score")),
        "median_Gain_v2": med(values("Gain_v2")),
        "median_Hazard_v2": med(values("Hazard_v2")),
        "median_Uncertainty_v2": med(values("Uncertainty_v2")),
        "median_obs_score": med(values("observability.obs_score")),
        "median_temporal_gain_consistency": med(values("temporal_evidence.temporal_gain_consistency")),
        "median_temporal_conflict_score": med(values("temporal_evidence.temporal_conflict_score")),
        "median_paired_gain_target": med(values("paired_projection_evidence.paired_gain_target")),
        "median_recovery_gain": med(values("paired_projection_evidence.recovery_gain")),
        "median_paired_hazard_target": med(values("paired_projection_evidence.paired_hazard_target")),
        "median_max_local_hazard": med(values("paired_projection_evidence.max_local_hazard")),
        "failure_type_counts": dict(failure_counts),
        "beneficial_without_failure_tag": no_failure_beneficial,
        "primary_failure_types": [name for name, _ in failure_counts.most_common(5)],
        "aggregate_risk_group_unit_counts": dict(sorted(unit_counts.items())),
        "candidate_ids": [str(row.get("candidate_id") or "") for row in rows],
        "examples": examples,
    }


def legacy_old_accepted_group(
    decisions: Path,
    tuning: Path,
    rows_by_id: dict[str, dict[str, Any]],
    labels: dict[str, str],
    fallback_expected_count: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tuning_data = read_json(tuning)
    expected = nested(tuning_data, "selected_policy.beneficial_accept_count", None) if tuning_data else None
    expected_rows = int(expected) if isinstance(expected, (int, float)) else fallback_expected_count
    if not decisions.exists():
        return [], {
            "source_available": False,
            "decisions_path": rel(decisions),
            "tuning_path": rel(tuning),
            "expected_legacy_beneficial_count": expected_rows,
            "reason": "legacy decision JSONL is not present in the current workspace; row-level old accepted beneficial IDs cannot be audited without fabricating them",
        }
    accepted_ids: list[str] = []
    for _, row in iter_jsonl(decisions):
        candidate_id = str(row.get("candidate_id") or "")
        decision = str(row.get("decision") or row.get("policy_decision") or "").lower()
        if candidate_id and decision == "accept" and labels.get(candidate_id) == "beneficial":
            accepted_ids.append(candidate_id)
    matched = [rows_by_id[candidate_id] for candidate_id in accepted_ids if candidate_id in rows_by_id]
    return matched, {
        "source_available": True,
        "decisions_path": rel(decisions),
        "tuning_path": rel(tuning),
        "expected_legacy_beneficial_count": expected_rows,
        "accepted_beneficial_ids": accepted_ids,
        "matched_in_stage9_v2_evidence": len(matched),
    }


def main() -> None:
    args = parse_args()
    labels = load_labels(args.labels)
    rows, failures, missing_labels = load_rows(args.evidence, labels)
    if not rows:
        failures.append("no joined Stage 9 v2 rows")

    effect_counts = Counter(row["evaluation_effect"] for row in rows)
    first_harmful = next((row for row in rows if row["evaluation_effect"] == "harmful"), None)
    first_harmful_rank = int(first_harmful.get("interface_rank")) if first_harmful else None
    first_harmful_score = interface_score(first_harmful) if first_harmful else None
    thresholds = build_thresholds(rows, first_harmful_score)
    rows_by_id = {str(row.get("candidate_id") or ""): row for row in rows}

    beneficial = [row for row in rows if row["evaluation_effect"] == "beneficial"]
    harmful = [row for row in rows if row["evaluation_effect"] == "harmful"]
    no_risk = [row for row in rows if row["evaluation_effect"] == "no_risk_change"]
    top_before_first_harmful_beneficial = [
        row for row in rows
        if row["evaluation_effect"] == "beneficial"
        and first_harmful_rank is not None
        and int(row.get("interface_rank") or 0) < first_harmful_rank
    ]
    top20_deferred_beneficial = [
        row for row in beneficial
        if first_harmful_rank is None or int(row.get("interface_rank") or 0) > first_harmful_rank
    ][:20]
    random_beneficial_50 = stable_sample(beneficial, 50)
    first_harmful_and_nearby_harmful_20 = harmful[:20]
    top_no_risk_50 = no_risk[:50]
    legacy_rows, legacy_summary = legacy_old_accepted_group(
        args.legacy_decisions,
        args.legacy_tuning,
        rows_by_id,
        labels,
        args.legacy_expected_beneficial_count,
    )
    warnings: list[str] = []
    if not legacy_summary.get("source_available"):
        warnings.append("legacy old-accepted beneficial decision rows are unavailable in the current workspace")

    stage9_audit = read_json(args.stage9_audit)
    stage9_sep = (stage9_audit.get("feature_separability_table") or {}).get("ordinary_2048", {})
    all_beneficial_failure_counts: Counter[str] = Counter()
    for row in beneficial:
        tags = beneficial_failure_types(row, thresholds, first_harmful_rank=first_harmful_rank)
        all_beneficial_failure_counts.update(tags)

    groups = {
        "top_before_first_harmful_beneficial": summarize_group(
            "top-before-first-harmful beneficial",
            top_before_first_harmful_beneficial,
            thresholds,
            first_harmful_rank=first_harmful_rank,
        ),
        "old_accepted_beneficial": summarize_group(
            "old-accepted beneficial",
            legacy_rows,
            thresholds,
            first_harmful_rank=first_harmful_rank,
            available=bool(legacy_summary.get("source_available")),
            unavailable_reason=None if legacy_summary.get("source_available") else str(legacy_summary.get("reason")),
            expected_rows=legacy_summary.get("expected_legacy_beneficial_count"),
        ),
        "top20_deferred_beneficial_after_first_harmful": summarize_group(
            "top-20 deferred beneficial after first harmful",
            top20_deferred_beneficial,
            thresholds,
            first_harmful_rank=first_harmful_rank,
        ),
        "random_beneficial_50": summarize_group(
            "random beneficial 50",
            random_beneficial_50,
            thresholds,
            first_harmful_rank=first_harmful_rank,
        ),
        "first_harmful_and_nearby_harmful_20": summarize_group(
            "first harmful and nearby harmful 20",
            first_harmful_and_nearby_harmful_20,
            thresholds,
            first_harmful_rank=first_harmful_rank,
        ),
        "top_no_risk_50": summarize_group(
            "top no-risk 50",
            top_no_risk_50,
            thresholds,
            first_harmful_rank=first_harmful_rank,
        ),
    }

    ready = bool(rows) and first_harmful is not None and not failures
    result = {
        "schema_version": "calibguard.stage9_beneficial_rescue_signal_audit.v1",
        "ready": ready,
        "stage": "Stage 9 v2 beneficial rescue signal audit",
        "claim_boundary": (
            "Evaluation-only diagnosis. Stage 5 labels are joined after frozen Stage 9 v2 evidence extraction; "
            "this audit does not add features, tune Stage 10, or change the evidence formula."
        ),
        "inputs": {
            "evidence": rel(args.evidence),
            "labels": rel(args.labels),
            "stage9_v2_audit": rel(args.stage9_audit),
            "legacy_tuning": rel(args.legacy_tuning),
            "legacy_decisions": rel(args.legacy_decisions),
        },
        "rows_joined": len(rows),
        "missing_label_rows": missing_labels,
        "effect_counts": dict(effect_counts),
        "current_stage9_v2_separability": stage9_sep,
        "ranking_summary": {
            "first_harmful_rank": first_harmful_rank,
            "first_harmful": row_digest(first_harmful, thresholds, first_harmful_rank) if first_harmful else None,
            "top50_label_counts": dict(Counter(row["evaluation_effect"] for row in rows[:50])),
            "beneficial_before_first_harmful": len(top_before_first_harmful_beneficial),
            "top20_deferred_beneficial_rows": len(top20_deferred_beneficial),
        },
        "thresholds": thresholds,
        "legacy_old_accepted_beneficial": legacy_summary,
        "audit_groups": groups,
        "beneficial_failure_type_counts": dict(all_beneficial_failure_counts),
        "beneficial_without_failure_tag": sum(
            1
            for row in beneficial
            if not beneficial_failure_types(row, thresholds, first_harmful_rank=first_harmful_rank)
        ),
        "target_readiness": {
            "stage9_v2_evidence_reconstruction_complete": bool(stage9_audit.get("ready")),
            "beneficial_rescue_separability_opened": False,
            "stage10_blocked": True,
            "interpretation": (
                "Stage 9 v2 evidence reconstruction is complete, but beneficial rescue is not separable enough for "
                "Stage 10. The next work item is to repair the positive evidence signal before policy tuning."
            ),
            "state_marker": "repair_stage9_beneficial_rescue_signal",
        },
        "not_claimed": [
            "Stage 9 v2 failed as an engineering stage",
            "Stage 10 policy is ready",
            "old accepted beneficial rows were audited without row-level legacy decision IDs",
        ],
        "warnings": warnings,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": result["rows_joined"],
                "first_harmful_rank": result["ranking_summary"]["first_harmful_rank"],
                "beneficial_before_first_harmful": result["ranking_summary"]["beneficial_before_first_harmful"],
                "warnings": warnings,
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
