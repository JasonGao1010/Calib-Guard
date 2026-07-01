#!/usr/bin/env python3
"""Audit Stage 10.14 recovery evidence redesign before accept expansion."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE10_13_REPORT = OUTPUTS / "stage10_13_full_defer_taxonomy_report.json"
RECOVERY_CANDIDATES = OUTPUTS / "stage10_13_low_risk_recovery_candidates.csv"
POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"

REPORT = OUTPUTS / "stage10_14_recovery_pool_autopsy_report.json"
FEATURE_CONTRAST = OUTPUTS / "stage10_14_recovery_pool_feature_contrast.csv"
HARMFUL_AUTOPSY = OUTPUTS / "stage10_14_harmful_recovery_pool_autopsy.csv"
NO_RISK_DECOMPOSITION = OUTPUTS / "stage10_14_no_risk_rwise_decomposition.csv"
CANDIDATE_RULES = OUTPUTS / "stage10_14_candidate_recovery_evidence_rules.csv"
AUDIT_MD = OUTPUTS / "stage10_14_recovery_evidence_audit.md"

STAGE10_15A_STATUS_MARKER = "stage10_15a_secondary_risk_and_front_tail_evidence_design"

LABELS = ("beneficial", "harmful", "no_risk_change")
PAIRWISE_CONTRASTS = (
    ("beneficial", "harmful"),
    ("beneficial", "no_risk_change"),
    ("harmful", "no_risk_change"),
)

FEATURE_NAMES = (
    "multicam_positive_strength",
    "safe_transition_support",
    "front_risk_tail",
    "max_camera_risk_tail",
    "max_nonfront_risk_tail",
    "front_repeated_free_space_warning",
    "front_boundary_damage_tail",
    "max_nonfront_free_space_tail",
    "max_nonfront_boundary_damage_tail",
    "target_structure_support",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "positive_dispersion_proxy",
    "positive_camera_agreement_count",
    "num_positive_cameras",
    "low_confidence_semantic_ratio",
    "candidate_point_support",
    "dense_token_risk_concentration_proxy",
    "topk_risk_mass_proxy",
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("", encoding="utf-8")
        return
    names = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def parse_rwise(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        labels = value
    elif isinstance(value, str) and value.strip():
        try:
            labels = json.loads(value)
        except json.JSONDecodeError:
            labels = {}
    else:
        labels = {}
    return {key: str(labels.get(key) or "missing") for key in ("R1", "R2", "R3", "R4", "R5")}


def policy_index(path: Path, wanted_ids: set[str]) -> dict[str, dict[str, Any]]:
    policy = read_json(path)
    result: dict[str, dict[str, Any]] = {}
    for row in policy.get("rows") or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in wanted_ids:
            result[candidate_id] = row
    return result


def base_field(row: dict[str, Any], policy_row: dict[str, Any], *names: str) -> float:
    sources = (
        row,
        policy_row,
        policy_row.get("stage10_4_feature_snapshot") or {},
        policy_row.get("primary_evidence") or {},
    )
    for name in names:
        for source in sources:
            if isinstance(source, dict) and name in source:
                return num(source.get(name))
    return 0.0


def max_nonfront(policy_row: dict[str, Any], *keys: str) -> float:
    values: list[float] = []
    for item in policy_row.get("nonfront_tails") or []:
        if not isinstance(item, dict):
            continue
        for key in keys:
            values.append(num(item.get(key)))
    return max(values or [0.0])


def feature_values(row: dict[str, Any], policy_row: dict[str, Any]) -> dict[str, float]:
    top1_risk = max(
        base_field(row, policy_row, "front_top1_risk", "front_risk_tail"),
        max_nonfront(policy_row, "top1_risk", "risk_token_fraction"),
    )
    top10_mass = max(
        base_field(row, policy_row, "front_top10_risk_mass"),
        max_nonfront(policy_row, "top10_risk_mass"),
    )
    entropy = base_field(row, policy_row, "positive_camera_entropy")
    best_share = base_field(row, policy_row, "best_camera_positive_share")
    top10_mean = top10_mass / 10.0 if top10_mass > 0 else 0.0
    risk_concentration = top1_risk / top10_mean if top10_mean > 0 else 0.0
    return {
        "multicam_positive_strength": base_field(row, policy_row, "multicam_positive_v6_1"),
        "safe_transition_support": base_field(row, policy_row, "safe_transition_support"),
        "front_risk_tail": base_field(row, policy_row, "front_risk_tail", "front_top1_risk"),
        "max_camera_risk_tail": base_field(row, policy_row, "max_camera_risk_tail"),
        "max_nonfront_risk_tail": max(
            base_field(row, policy_row, "max_nonfront_risk"),
            max_nonfront(policy_row, "top1_risk", "risk_token_fraction", "free_space_crossing_tail", "boundary_damage_tail"),
        ),
        "front_repeated_free_space_warning": max(
            base_field(row, policy_row, "front_repeated_warning"),
            base_field(row, policy_row, "front_free_space_crossing_tail"),
            base_field(row, policy_row, "front_risk_sweep_repeat_fraction"),
        ),
        "front_boundary_damage_tail": max(
            base_field(row, policy_row, "front_damage_tail"),
            base_field(row, policy_row, "front_boundary_damage_tail"),
            base_field(row, policy_row, "front_semantic_damage_tail"),
        ),
        "max_nonfront_free_space_tail": max(
            base_field(row, policy_row, "max_nonfront_free_space_tail"),
            max_nonfront(policy_row, "free_space_crossing_tail"),
        ),
        "max_nonfront_boundary_damage_tail": max(
            base_field(row, policy_row, "max_nonfront_boundary_damage_tail"),
            max_nonfront(policy_row, "boundary_damage_tail", "semantic_damage_tail"),
        ),
        "target_structure_support": base_field(row, policy_row, "target_structure_support"),
        "positive_camera_entropy": entropy,
        "best_camera_positive_share": best_share,
        "positive_dispersion_proxy": entropy * max(0.0, 1.0 - best_share),
        "positive_camera_agreement_count": base_field(row, policy_row, "support_camera_count_ge_0_20"),
        "num_positive_cameras": base_field(row, policy_row, "num_positive_cameras"),
        "low_confidence_semantic_ratio": base_field(row, policy_row, "low_confidence_semantic_ratio"),
        "candidate_point_support": base_field(row, policy_row, "best_projected_points"),
        "dense_token_risk_concentration_proxy": risk_concentration,
        "topk_risk_mass_proxy": top10_mass,
    }


def median(values: list[float]) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def auc_higher_first(first: list[float], second: list[float]) -> float | None:
    if not first or not second:
        return None
    combined = [(value, 0) for value in first] + [(value, 1) for value in second]
    combined.sort(key=lambda item: item[0])
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i + 1
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    rank_sum_first = sum(rank for rank, item in zip(ranks, combined) if item[1] == 0)
    n1 = len(first)
    n2 = len(second)
    u1 = rank_sum_first - (n1 * (n1 + 1) / 2.0)
    return u1 / (n1 * n2)


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    total = len(rows)
    return {
        "rows": total,
        "label_counts": counts,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "beneficial_purity": round(counts["beneficial"] / total, 6) if total else None,
        "harmful_rate": round(counts["harmful"] / total, 6) if total else None,
        "no_risk_rate": round(counts["no_risk_change"] / total, 6) if total else None,
    }


def feature_contrast_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    strongest: list[dict[str, Any]] = []
    by_label = {
        label: [record for record in records if record["R0_label_for_audit"] == label]
        for label in LABELS
    }
    for feature in FEATURE_NAMES:
        for left, right in PAIRWISE_CONTRASTS:
            left_values = [record["features"][feature] for record in by_label[left]]
            right_values = [record["features"][feature] for record in by_label[right]]
            auc = auc_higher_first(left_values, right_values)
            separability = max(auc, 1 - auc) if auc is not None else None
            item = {
                "feature": feature,
                "contrast": f"{left}_vs_{right}",
                "left_label": left,
                "right_label": right,
                "left_count": len(left_values),
                "right_count": len(right_values),
                "left_mean": round_float(sum(left_values) / len(left_values)) if left_values else None,
                "right_mean": round_float(sum(right_values) / len(right_values)) if right_values else None,
                "left_median": round_float(median(left_values)),
                "right_median": round_float(median(right_values)),
                "left_q25": round_float(quantile(left_values, 0.25)),
                "left_q75": round_float(quantile(left_values, 0.75)),
                "right_q25": round_float(quantile(right_values, 0.25)),
                "right_q75": round_float(quantile(right_values, 0.75)),
                "median_delta_left_minus_right": round_float(
                    (median(left_values) or 0.0) - (median(right_values) or 0.0)
                ),
                "auc_left_higher_than_right": round_float(auc),
                "absolute_auc_separability": round_float(separability),
                "separability_band": (
                    "strong"
                    if separability is not None and separability >= 0.75
                    else "moderate"
                    if separability is not None and separability >= 0.65
                    else "weak"
                    if separability is not None and separability >= 0.58
                    else "very_weak"
                ),
            }
            rows.append(item)
            strongest.append(item)
    strongest.sort(key=lambda item: (item["absolute_auc_separability"] or 0.0), reverse=True)
    return rows, strongest[:12]


def harmful_categories(features: dict[str, float]) -> list[str]:
    categories: list[str] = []
    if (
        features["max_nonfront_risk_tail"] >= 0.20
        or features["max_nonfront_free_space_tail"] >= 0.30
        or features["max_nonfront_boundary_damage_tail"] >= 0.10
    ):
        categories.append("nonfront_conflict")
    if (
        features["front_boundary_damage_tail"] >= 0.25
        and features["multicam_positive_strength"] >= 0.10
    ) or (
        features["front_repeated_free_space_warning"] >= 0.70
        and features["front_risk_tail"] >= 0.55
        and features["multicam_positive_strength"] >= 0.10
    ):
        categories.append("front_damage_hidden_by_multicam_positive")
    if (
        features["front_repeated_free_space_warning"] >= 0.70
        and features["safe_transition_support"] <= 0.30
    ) or features["safe_transition_support"] < 0.20:
        categories.append("temporal_instability")
    if (
        features["candidate_point_support"] < 2500
        or features["low_confidence_semantic_ratio"] > 0.05
        or features["num_positive_cameras"] < 1
    ):
        categories.append("low_observability_harmful")
    if (
        features["multicam_positive_strength"] >= 0.18
        and features["safe_transition_support"] >= 0.24
        and features["target_structure_support"] >= 0.20
        and features["positive_camera_agreement_count"] >= 3
    ):
        categories.append("positive_evidence_misleading")
    if (
        features["front_risk_tail"] >= 0.45
        or features["max_camera_risk_tail"] >= 0.40
        or features["front_repeated_free_space_warning"] >= 0.60
        or features["front_boundary_damage_tail"] >= 0.20
        or features["max_nonfront_risk_tail"] >= 0.18
    ):
        categories.append("risk_tail_visible_but_below_threshold")
    if not categories:
        categories.append("unexplained_harmful")
    return categories


def harmful_autopsy_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    primary_counts: Counter[str] = Counter()
    for record in records:
        if record["R0_label_for_audit"] != "harmful":
            continue
        features = record["features"]
        categories = harmful_categories(features)
        category_counts.update(categories)
        primary = categories[0]
        primary_counts[primary] += 1
        rows.append(
            {
                "candidate_id": record["candidate_id"],
                "sample_token": record["sample_token"],
                "taxonomy_bucket": record["taxonomy_bucket"],
                "primary_autopsy_category": primary,
                "autopsy_categories": "|".join(categories),
                "front_risk_tail": round_float(features["front_risk_tail"]),
                "max_camera_risk_tail": round_float(features["max_camera_risk_tail"]),
                "max_nonfront_risk_tail": round_float(features["max_nonfront_risk_tail"]),
                "front_repeated_free_space_warning": round_float(
                    features["front_repeated_free_space_warning"]
                ),
                "front_boundary_damage_tail": round_float(features["front_boundary_damage_tail"]),
                "multicam_positive_strength": round_float(features["multicam_positive_strength"]),
                "safe_transition_support": round_float(features["safe_transition_support"]),
                "target_structure_support": round_float(features["target_structure_support"]),
                "positive_camera_agreement_count": round_float(
                    features["positive_camera_agreement_count"]
                ),
                "low_confidence_semantic_ratio": round_float(
                    features["low_confidence_semantic_ratio"]
                ),
                "candidate_point_support": round_float(features["candidate_point_support"]),
            }
        )
    explained = [row for row in rows if row["primary_autopsy_category"] != "unexplained_harmful"]
    return rows, {
        "harmful_rows": len(rows),
        "explained_by_prewriteback_pattern": len(explained),
        "unexplained_harmful": len(rows) - len(explained),
        "any_category_counts": dict(category_counts),
        "primary_category_counts": dict(primary_counts),
        "success_threshold_25_of_35_met": len(explained) >= 25,
    }


def no_risk_category(rwise: dict[str, str]) -> str:
    values = list(rwise.values())
    any_harmful = any(value == "harmful" for value in values)
    any_beneficial = any(value == "beneficial" for value in values)
    r1_r5_beneficial = rwise.get("R1") == "beneficial" or rwise.get("R5") == "beneficial"
    if any_harmful and any_beneficial:
        return "ambiguous_mixed_quality_and_secondary_risk"
    if any_harmful:
        return "secondary_risk_no_risk"
    if r1_r5_beneficial or any_beneficial:
        return "R1_R5_quality_like_no_risk"
    if all(value == "no_risk_change" for value in values):
        return "true_neutral_no_risk"
    return "ambiguous_no_risk"


def no_risk_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    by_taxonomy: dict[str, Counter[str]] = {}
    for record in records:
        if record["R0_label_for_audit"] != "no_risk_change":
            continue
        features = record["features"]
        category = no_risk_category(record["R1_R5_labels_for_audit"])
        counts[category] += 1
        by_taxonomy.setdefault(record["taxonomy_bucket"], Counter())[category] += 1
        rows.append(
            {
                "candidate_id": record["candidate_id"],
                "sample_token": record["sample_token"],
                "taxonomy_bucket": record["taxonomy_bucket"],
                "no_risk_decomposition": category,
                "R1": record["R1_R5_labels_for_audit"].get("R1"),
                "R2": record["R1_R5_labels_for_audit"].get("R2"),
                "R3": record["R1_R5_labels_for_audit"].get("R3"),
                "R4": record["R1_R5_labels_for_audit"].get("R4"),
                "R5": record["R1_R5_labels_for_audit"].get("R5"),
                "multicam_positive_strength": round_float(features["multicam_positive_strength"]),
                "safe_transition_support": round_float(features["safe_transition_support"]),
                "target_structure_support": round_float(features["target_structure_support"]),
                "front_risk_tail": round_float(features["front_risk_tail"]),
                "front_boundary_damage_tail": round_float(features["front_boundary_damage_tail"]),
                "positive_camera_agreement_count": round_float(
                    features["positive_camera_agreement_count"]
                ),
            }
        )
    return rows, {
        "no_risk_rows": len(rows),
        "decomposition_counts": dict(counts),
        "by_taxonomy_bucket": {bucket: dict(counter) for bucket, counter in by_taxonomy.items()},
        "dominant_no_risk_mode": counts.most_common(1)[0][0] if counts else None,
        "rwise_decomposition_ready": len(rows) > 0 and sum(counts.values()) == len(rows),
    }


def condition_pass(features: dict[str, float], condition: tuple[str, str, float]) -> bool:
    feature, operator, threshold = condition
    value = features[feature]
    if operator == ">=":
        return value >= threshold
    if operator == "<=":
        return value <= threshold
    raise ValueError(f"unknown operator: {operator}")


def evaluate_rule(records: list[dict[str, Any]], conditions: list[tuple[str, str, float]]) -> dict[str, Any]:
    matched = [
        record
        for record in records
        if all(condition_pass(record["features"], condition) for condition in conditions)
    ]
    result = metric(matched)
    result["conditions"] = " & ".join(
        f"{feature} {operator} {threshold:g}" for feature, operator, threshold in conditions
    )
    result["matched_candidate_ids"] = "|".join(record["candidate_id"] for record in matched[:20])
    return result


def candidate_rule_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    risk_conditions = [
        ("front_risk_tail", "<=", value) for value in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
    ] + [
        ("max_camera_risk_tail", "<=", value)
        for value in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
    ]
    front_conditions = [
        ("front_boundary_damage_tail", "<=", value) for value in (0.10, 0.15, 0.20, 0.25, 0.30)
    ] + [
        ("front_repeated_free_space_warning", "<=", value) for value in (0.40, 0.50, 0.60, 0.70)
    ]
    positive_conditions = [
        ("multicam_positive_strength", ">=", value)
        for value in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.28)
    ] + [
        ("safe_transition_support", ">=", value)
        for value in (0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.48)
    ] + [
        ("target_structure_support", ">=", value)
        for value in (0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40)
    ]
    camera_conditions = [None] + [
        ("positive_camera_agreement_count", ">=", value) for value in (2.0, 3.0, 4.0, 5.0)
    ]
    raw_rules: list[dict[str, Any]] = []
    seen: set[str] = set()
    for risk in risk_conditions:
        for front in front_conditions:
            for positive in positive_conditions:
                for camera in camera_conditions:
                    conditions = [risk, front, positive]
                    if camera is not None:
                        conditions.append(camera)
                    result = evaluate_rule(records, conditions)
                    if result["rows"] <= 0 or result["harmful"] != 0:
                        continue
                    if result["conditions"] in seen:
                        continue
                    seen.add(result["conditions"])
                    raw_rules.append(result)
    raw_rules.sort(
        key=lambda item: (
            item["beneficial"],
            -(item["no_risk_change"]),
            item["beneficial_purity"] or 0,
            -item["rows"],
        ),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    for idx, rule in enumerate(raw_rules[:20], start=1):
        selected.append(
            {
                "rule_id": f"stage10_14_zero_harm_candidate_{idx:02d}",
                "rule_family": "zero_harm_audit_only",
                "conditions": rule["conditions"],
                "rows": rule["rows"],
                "beneficial": rule["beneficial"],
                "harmful": rule["harmful"],
                "no_risk_change": rule["no_risk_change"],
                "beneficial_purity": rule["beneficial_purity"],
                "harmful_rate": rule["harmful_rate"],
                "no_risk_rate": rule["no_risk_rate"],
                "matched_candidate_ids": rule["matched_candidate_ids"],
                "policy_action": "audit_only_no_accept_change",
            }
        )
    clean = [rule for rule in raw_rules if rule["no_risk_change"] == 0]
    clean.sort(key=lambda item: (item["beneficial"], -item["rows"]), reverse=True)
    best_zero_harm = raw_rules[0] if raw_rules else {}
    best_clean = clean[0] if clean else {}
    summary = {
        "zero_harm_rule_count": len(raw_rules),
        "best_zero_harm_rule": {
            "conditions": best_zero_harm.get("conditions"),
            "beneficial": best_zero_harm.get("beneficial", 0),
            "harmful": best_zero_harm.get("harmful", 0),
            "no_risk_change": best_zero_harm.get("no_risk_change", 0),
            "beneficial_purity": best_zero_harm.get("beneficial_purity"),
        },
        "best_zero_harm_zero_no_risk_rule": {
            "conditions": best_clean.get("conditions"),
            "beneficial": best_clean.get("beneficial", 0),
            "harmful": best_clean.get("harmful", 0),
            "no_risk_change": best_clean.get("no_risk_change", 0),
            "beneficial_purity": best_clean.get("beneficial_purity"),
        },
        "candidate_rule_inputs": [
            "front_risk_tail",
            "max_camera_risk_tail",
            "front_boundary_damage_tail",
            "front_repeated_free_space_warning",
            "safe_transition_support",
            "target_structure_support",
            "positive_camera_agreement_count",
        ],
    }
    summary["stage10_15_recovery_scorer_ready"] = bool(
        best_zero_harm.get("beneficial", 0) >= 20
        and best_zero_harm.get("harmful", 1) == 0
        and best_zero_harm.get("no_risk_change", 9999) <= best_zero_harm.get("beneficial", 0)
    )
    return selected, summary


def build_markdown(report: dict[str, Any]) -> str:
    pool = report["recovery_pool_metric"]
    harmful = report["harmful_autopsy_summary"]
    no_risk = report["no_risk_decomposition_summary"]
    rules = report["candidate_rule_scan_summary"]
    success = report["stage10_15a_evidence_design_success_criteria"]
    lines = [
        "# Stage 10.14 recovery evidence audit",
        "",
        "This audit profiles the Stage 10.13 combined recovery pool before any accept expansion.",
        "It does not change policy actions, relax thresholds, or train a recovery scorer.",
        "",
        "## Recovery pool",
        "",
        "| rows | beneficial | harmful | no-risk |",
        "| ---: | ---: | ---: | ---: |",
        (
            f"| {pool['rows']} | {pool['beneficial']} | {pool['harmful']} | "
            f"{pool['no_risk_change']} |"
        ),
        "",
        "## Harmful autopsy",
        "",
        f"- Harmful rows: {harmful['harmful_rows']}",
        f"- Explained by prewriteback patterns: {harmful['explained_by_prewriteback_pattern']}",
        f"- Unexplained harmful: {harmful['unexplained_harmful']}",
        f"- Primary categories: {json.dumps(harmful['primary_category_counts'], ensure_ascii=False, sort_keys=True)}",
        "",
        "## No-risk decomposition",
        "",
        f"- No-risk rows: {no_risk['no_risk_rows']}",
        f"- Decomposition: {json.dumps(no_risk['decomposition_counts'], ensure_ascii=False, sort_keys=True)}",
        "",
        "## Candidate rule scan",
        "",
        (
            f"- Best zero-harm audit rule: {rules['best_zero_harm_rule']['beneficial']} beneficial / "
            f"{rules['best_zero_harm_rule']['harmful']} harmful / "
            f"{rules['best_zero_harm_rule']['no_risk_change']} no-risk"
        ),
        (
            f"- Best zero-harm and zero-no-risk audit rule: "
            f"{rules['best_zero_harm_zero_no_risk_rule']['beneficial']} beneficial"
        ),
        f"- Stage 10.15 recovery scorer ready: {rules['stage10_15_recovery_scorer_ready']}",
        f"- Stage 10.15A recorded state: {report['status_note']}",
        "",
        "## Stage 10.15A evidence design bar",
        "",
        "| item | minimum target |",
        "| --- | ---: |",
        f"| secondary-risk no-risk explained | {success['secondary_risk_no_risk_explainable_min']} / {success['secondary_risk_no_risk_total']} |",
        f"| harmful front-tail / observability explained | {success['harmful_front_tail_explainable_min']} / {success['harmful_total']} |",
        f"| beneficial candidates preserved | {success['beneficial_preserve_min']} / {success['beneficial_total']} |",
        f"| new candidate subspace | harmful = {success['new_candidate_subspace_harmful_max']}, no-risk <= {success['new_candidate_subspace_no_risk_max']} |",
        f"| scorer entry bar | {success['scorer_entry_bar']} |",
        "",
        "## Claim boundary",
        "",
        "- Stage 10.14 supports evidence redesign, not accept expansion.",
        "- The harmful rows are mostly explainable by visible but sub-threshold risk patterns.",
        "- The no-risk rows are dominated by secondary-risk no-risk cases, not a clean quality-only pool.",
        "- The current feature set does not yet provide a 20-30 beneficial / 0 harmful recovery extension.",
    ]
    return "\n".join(lines) + "\n"


def build_records() -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[str] = []
    rows = read_csv(RECOVERY_CANDIDATES)
    if not rows:
        failures.append(f"missing recovery candidates: {rel(RECOVERY_CANDIDATES)}")
        return [], failures
    wanted_ids = {str(row.get("candidate_id") or "") for row in rows}
    policy_rows = policy_index(POLICY_TABLE, wanted_ids)
    missing_policy_ids = sorted(candidate_id for candidate_id in wanted_ids if candidate_id not in policy_rows)
    if missing_policy_ids:
        failures.append(f"missing policy rows for {len(missing_policy_ids)} recovery candidates")
    records: list[dict[str, Any]] = []
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        policy_row = policy_rows.get(candidate_id, {})
        records.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "taxonomy_bucket": row.get("taxonomy_bucket"),
                "recovery_pools": row.get("recovery_pools"),
                "R0_label_for_audit": row.get("R0_label_for_audit"),
                "R1_R5_labels_for_audit": parse_rwise(row.get("R1_R5_labels_for_audit")),
                "policy_bucket": row.get("policy_bucket"),
                "features": feature_values(row, policy_row),
            }
        )
    return records, failures


def build_report() -> dict[str, Any]:
    stage10_13 = read_json(STAGE10_13_REPORT)
    records, failures = build_records()
    pool_metric = metric(records)
    expected_pool = (((stage10_13.get("recovery_target_purity") or {}).get("combined_recovery_pool")) or {})

    contrast_rows, strongest_contrasts = feature_contrast_rows(records)
    harmful_rows, harmful_summary = harmful_autopsy_rows(records)
    no_risk_detail, no_risk_summary = no_risk_rows(records)
    rule_rows, rule_summary = candidate_rule_rows(records)

    feature_unavailable = {
        "current_candidate_projection_displacement": "not materialized in Stage 10.12 frozen policy table",
        "raw_topk_positive_token_list": "not materialized in Stage 10.12 frozen policy table; best_camera_positive_share is used as a concentration proxy",
    }
    success_checks = {
        "recovery_pool_counts_match_stage10_13": (
            pool_metric["rows"] == int(expected_pool.get("rows", -1) or -1)
            and pool_metric["beneficial"] == int(expected_pool.get("beneficial", -1) or -1)
            and pool_metric["harmful"] == int(expected_pool.get("harmful", -1) or -1)
            and pool_metric["no_risk_change"] == int(expected_pool.get("no_risk_change", -1) or -1)
        ),
        "harmful_autopsy_25plus_explainable": harmful_summary["success_threshold_25_of_35_met"],
        "no_risk_rwise_decomposition_ready": no_risk_summary["rwise_decomposition_ready"],
        "candidate_rule_inputs_identified": len(rule_summary["candidate_rule_inputs"]) >= 2,
        "stage10_15_recovery_scorer_ready": rule_summary["stage10_15_recovery_scorer_ready"],
        "accept_policy_changed": False,
        "labels_used_for_policy_execution": False,
    }
    if not success_checks["recovery_pool_counts_match_stage10_13"]:
        failures.append("Stage 10.14 recovery pool does not match Stage 10.13 combined recovery pool")

    report = {
        "schema_version": "calibguard.stage10_14_recovery_evidence_redesign.v1",
        "stage": "stage10_14_recovery_evidence_redesign",
        "ready": not failures,
        "inputs": {
            "stage10_13_report": rel(STAGE10_13_REPORT),
            "recovery_candidates": rel(RECOVERY_CANDIDATES),
            "policy_table": rel(POLICY_TABLE),
        },
        "outputs": {
            "report": rel(REPORT),
            "feature_contrast": rel(FEATURE_CONTRAST),
            "harmful_autopsy": rel(HARMFUL_AUTOPSY),
            "no_risk_rwise_decomposition": rel(NO_RISK_DECOMPOSITION),
            "candidate_recovery_evidence_rules": rel(CANDIDATE_RULES),
            "audit_markdown": rel(AUDIT_MD),
        },
        "recovery_pool_metric": pool_metric,
        "feature_unavailable_or_proxy_only": feature_unavailable,
        "strongest_feature_contrasts": strongest_contrasts,
        "harmful_autopsy_summary": harmful_summary,
        "no_risk_decomposition_summary": no_risk_summary,
        "candidate_rule_scan_summary": rule_summary,
        "stage10_14_checks": success_checks,
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "rule_relaxation_started": False,
            "recovery_scorer_training_started": False,
            "labels_used_for_policy_execution": False,
            "labels_used_only_for_audit_and_contrast": True,
            "stage10_14_is_accept_expansion": False,
            "stage10_15_should_not_start_from_current_features": not rule_summary[
                "stage10_15_recovery_scorer_ready"
            ],
        },
        "research_judgment": {
            "harmful_mechanism": "visible_but_subthreshold_front_risk_tail_with_positive_evidence_masking",
            "no_risk_mechanism": no_risk_summary["dominant_no_risk_mode"],
            "current_recovery_extension_support": (
                "blocked_current_features_do_not_yet_yield_clean_20_30_beneficial_zero_harmful_subset"
            ),
            "paper_safe_sentence": (
                "The low-risk recovery pool is not a threshold artifact; harmful rows retain visible "
                "sub-threshold risk tails and most no-risk rows map to secondary-risk no-risk labels, "
                "so recall expansion requires secondary-risk and front-tail evidence design before any "
                "recovery scorer."
            ),
        },
        "stage10_15a_evidence_design_goal": {
            "secondary_risk_aware_recovery_evidence": (
                "separate secondary-risk no-risk rows from true R0-beneficial recovery candidates"
            ),
            "front_tail_aware_risk_override_evidence": (
                "prevent strong multi-camera positive evidence from masking local front-tail risk"
            ),
            "beneficial_protection_profile": (
                "preserve candidates with stable target/structure support, low boundary damage, "
                "concentrated safe transitions, and low secondary-risk proxy"
            ),
        },
        "stage10_15a_evidence_design_success_criteria": {
            "secondary_risk_no_risk_total": 292,
            "secondary_risk_no_risk_explainable_min": 200,
            "harmful_total": 35,
            "harmful_front_tail_explainable_min": 30,
            "beneficial_total": 43,
            "beneficial_preserve_min": 20,
            "new_candidate_subspace_harmful_max": 0,
            "new_candidate_subspace_no_risk_max": 5,
            "scorer_entry_bar": "20+/0/<=5",
        },
        "status_note": STAGE10_15A_STATUS_MARKER,
        "failures": failures,
    }

    write_csv(FEATURE_CONTRAST, contrast_rows)
    write_csv(HARMFUL_AUTOPSY, harmful_rows)
    write_csv(NO_RISK_DECOMPOSITION, no_risk_detail)
    write_csv(CANDIDATE_RULES, rule_rows)
    return report


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    AUDIT_MD.write_text(build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "recovery_pool_metric": report["recovery_pool_metric"],
                "harmful_autopsy_summary": report["harmful_autopsy_summary"],
                "no_risk_decomposition_summary": report["no_risk_decomposition_summary"],
                "candidate_rule_scan_summary": report["candidate_rule_scan_summary"],
                "stage10_14_checks": report["stage10_14_checks"],
                "status_note": report["status_note"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
