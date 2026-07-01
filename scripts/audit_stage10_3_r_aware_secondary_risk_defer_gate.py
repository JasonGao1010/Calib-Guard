#!/usr/bin/env python3
"""Audit Stage 10.3 R-aware secondary-risk defer decision rewrite."""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_1_ordinary_1950_multicam_expansion as stage10_1  # noqa: E402
import audit_stage10_2_failure_type_diagnosis as stage10_2  # noqa: E402


ORDINARY_DECISION_TABLE = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_table.json"
ORDINARY_REPORT = ROOT / "outputs" / "stage10_1_ordinary_1950_multicam_expansion_report.json"
SMALL_DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"
HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_2_harmful_accept_autopsy.json"
NO_RISK_DECOMPOSITION = ROOT / "outputs" / "stage10_2_no_risk_accept_decomposition.json"
STATUS_NOTE_PATH = ROOT / "outputs" / "stage10_2_design_status.json"

RISK_TAIL_VETO_AUDIT = ROOT / "outputs" / "stage10_3_risk_tail_veto_rewrite_audit.json"
SECONDARY_RISK_DEFER_AUDIT = ROOT / "outputs" / "stage10_3_secondary_risk_defer_audit.json"
R_AWARE_ACCEPT_SPLIT_AUDIT = ROOT / "outputs" / "stage10_3_r_aware_accept_split_audit.json"
FINAL_REPORT = ROOT / "outputs" / "stage10_3_ordinary_decision_rewrite_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
RWISE = ("R1", "R2", "R3", "R4", "R5")
BOOTSTRAP_ITERS = 500
BOOTSTRAP_SEED = 20260618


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


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def group_counts(values: list[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(str(item) for item in values).items())}


def primary(row: dict[str, Any], key: str) -> Any:
    return (row.get("primary_evidence") or {}).get(key)


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return {key: str(labels.get(key) or "missing") for key in RWISE}


def has_r1_or_r5_beneficial(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial"


def has_secondary_harm(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return any(labels.get(key) == "harmful" for key in RWISE)


def no_risk_bucket(row: dict[str, Any]) -> str:
    if row.get("R0_label_for_audit") != "no_risk_change":
        return "not_R0_no_risk"
    return stage10_2.no_risk_bucket(row)


def accepted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("decision") == "accept"]


def by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id") or ""): row for row in rows}


def harmful_failure_by_id(harmful_autopsy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id") or ""): row for row in harmful_autopsy.get("rows") or []}


def captured_harmful_ids(harmful_autopsy: dict[str, Any]) -> set[str]:
    return {
        str(row.get("candidate_id") or "")
        for row in harmful_autopsy.get("rows") or []
        if row.get("failure_type") == "B_risk_tail_captured_but_gate_ignored"
    }


def label_free_captured_risk_tail(row: dict[str, Any], enriched: dict[str, Any]) -> bool:
    """Wide label-free risk-tail signal from Stage 10.2, excluding label-derived coverage tags."""
    return (
        str(row.get("risk_tail_status")) != "no_clear_risk_tail"
        or num(primary(row, "front_risk_tail")) >= 0.90
        or num(primary(row, "max_camera_risk_tail")) >= 0.90
        or num(enriched.get("max_nonfront_risk")) >= 0.35
        or num(enriched.get("front_free_space_crossing_tail")) >= 1.0
        or num(enriched.get("front_boundary_damage_tail")) >= 0.50
    )


def risk_tail_status_veto(row: dict[str, Any], enriched: dict[str, Any]) -> bool:
    del enriched
    return str(row.get("risk_tail_status")) != "no_clear_risk_tail"


def structural_risk_tail_veto(row: dict[str, Any], enriched: dict[str, Any]) -> bool:
    status = str(row.get("risk_tail_status"))
    return (
        status in {
            "near_max_camera_risk_tail",
            "repeated_front_free_space_risk_tail",
            "strong_positive_with_near_max_camera_risk_tail",
        }
        or num(primary(row, "max_camera_risk_tail")) >= 0.98
        or (
            num(enriched.get("front_free_space_crossing_tail")) >= 1.0
            and num(enriched.get("front_risk_sweep_repeat_fraction")) >= 0.80
            and num(enriched.get("front_top1_risk")) >= 0.50
        )
        or num(enriched.get("front_boundary_damage_tail")) >= 0.50
    )


def autopsy_upper_bound_veto(
    row: dict[str, Any],
    enriched: dict[str, Any],
    harmful_by_id: dict[str, dict[str, Any]],
) -> bool:
    del enriched
    failure = harmful_by_id.get(str(row.get("candidate_id") or "")) or {}
    return failure.get("failure_type") == "B_risk_tail_captured_but_gate_ignored"


def metric_for_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    return {
        "rows": len(rows),
        "label_counts": counts,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
    }


def small_accept_impact(
    small_accept_rows: list[dict[str, Any]],
    vetoed_ids: set[str],
) -> dict[str, Any]:
    vetoed = [row for row in small_accept_rows if str(row.get("candidate_id") or "") in vetoed_ids]
    retained = [row for row in small_accept_rows if str(row.get("candidate_id") or "") not in vetoed_ids]
    return {
        "small_accept_rows": len(small_accept_rows),
        "retained_rows": len(retained),
        "vetoed_rows": len(vetoed),
        "retained_label_counts": label_counts(retained),
        "vetoed_label_counts": label_counts(vetoed),
    }


def build_risk_tail_veto_audit(
    ordinary_rows: list[dict[str, Any]],
    small_rows: list[dict[str, Any]],
    enriched_by_candidate_id: dict[str, dict[str, Any]],
    harmful_autopsy: dict[str, Any],
) -> dict[str, Any]:
    accept_rows = accepted(ordinary_rows)
    small_accept_rows = accepted(small_rows)
    captured_ids = captured_harmful_ids(harmful_autopsy)
    harmful_by_candidate_id = harmful_failure_by_id(harmful_autopsy)

    predicates: dict[str, Callable[[dict[str, Any], dict[str, Any]], bool]] = {
        "captured_risk_tail_wide_label_free": label_free_captured_risk_tail,
        "risk_tail_status_only_label_free": risk_tail_status_veto,
        "structural_front_tail_label_free": structural_risk_tail_veto,
        "captured_risk_tail_autopsy_upper_bound_audit_only": lambda row, enriched: autopsy_upper_bound_veto(
            row,
            enriched,
            harmful_by_candidate_id,
        ),
    }

    variants: dict[str, Any] = {}
    for name, predicate in predicates.items():
        vetoed = [
            row
            for row in accept_rows
            if predicate(row, enriched_by_candidate_id.get(str(row.get("candidate_id") or ""), {}))
        ]
        kept = [
            row
            for row in accept_rows
            if not predicate(row, enriched_by_candidate_id.get(str(row.get("candidate_id") or ""), {}))
        ]
        vetoed_ids = {str(row.get("candidate_id") or "") for row in vetoed}
        captured_blocked = len(captured_ids & vetoed_ids)
        variants[name] = {
            "vetoed_accept_rows": metric_for_rows(vetoed),
            "kept_accept_rows": metric_for_rows(kept),
            "captured_risk_harmful_total": len(captured_ids),
            "captured_risk_harmful_blocked": captured_blocked,
            "captured_risk_harmful_missed": len(captured_ids) - captured_blocked,
            "all_harmful_blocked": label_counts(vetoed)["harmful"],
            "R0_beneficial_false_veto": label_counts(vetoed)["beneficial"],
            "small_v6_accept_impact": small_accept_impact(small_accept_rows, vetoed_ids),
            "labels_used_for_veto": name.endswith("_audit_only"),
        }

    wide = variants["captured_risk_tail_wide_label_free"]
    return {
        "schema_version": "calibguard.stage10_3_risk_tail_veto_rewrite_audit.v1",
        "ready": True,
        "stage": "stage10_3_r_aware_secondary_risk_defer_gate",
        "scope": "ordinary_1950_original_gate_f_accepts",
        "original_accept": metric_for_rows(accept_rows),
        "captured_risk_tail_harmful_basis": {
            "source": rel(HARMFUL_AUTOPSY),
            "captured_risk_harmful_count": len(captured_ids),
            "definition": "Stage 10.2 harmful accepts classified as risk-tail captured but Gate F ignored",
        },
        "veto_variants": variants,
        "primary_label_free_veto": "captured_risk_tail_wide_label_free",
        "interpretation": (
            "The existing risk-tail evidence can block 7 captured-risk harmful accepts, but the wide label-free "
            "veto is too coarse as a standalone final rule because it also vetoes most R0-beneficial accepts. "
            "The audit-only upper bound shows the desired target, not a deployable rule."
        ),
        "labels_used_only_for_audit": True,
    }


def build_secondary_risk_defer_audit(
    ordinary_rows: list[dict[str, Any]],
    small_rows: list[dict[str, Any]],
    no_risk_decomposition: dict[str, Any],
) -> dict[str, Any]:
    accept_rows = accepted(ordinary_rows)
    small_accept_rows = accepted(small_rows)
    no_risk_accept = [row for row in accept_rows if row.get("R0_label_for_audit") == "no_risk_change"]
    secondary_defer = [row for row in no_risk_accept if no_risk_bucket(row) == "secondary_risk_no_risk"]
    quality_candidate = [row for row in no_risk_accept if no_risk_bucket(row) == "R1_R5_beneficial_no_risk"]
    neutral_or_ambiguous = [
        row
        for row in no_risk_accept
        if str(row.get("candidate_id") or "")
        not in {str(item.get("candidate_id") or "") for item in secondary_defer + quality_candidate}
    ]
    kept_after_secondary = [
        row
        for row in accept_rows
        if str(row.get("candidate_id") or "") not in {str(item.get("candidate_id") or "") for item in secondary_defer}
    ]
    secondary_ids = {str(row.get("candidate_id") or "") for row in secondary_defer}
    small_secondary = [
        row
        for row in small_accept_rows
        if row.get("R0_label_for_audit") == "no_risk_change" and no_risk_bucket(row) == "secondary_risk_no_risk"
    ]

    return {
        "schema_version": "calibguard.stage10_3_secondary_risk_defer_audit.v1",
        "ready": True,
        "stage": "stage10_3_r_aware_secondary_risk_defer_gate",
        "scope": "ordinary_1950_original_gate_f_no_risk_accepts",
        "source_stage10_2_no_risk_decomposition": {
            "source": rel(NO_RISK_DECOMPOSITION),
            "bucket_counts": {
                key: int((payload or {}).get("rows", 0))
                for key, payload in (no_risk_decomposition.get("bucket_counts") or {}).items()
            },
        },
        "original_no_risk_accept": metric_for_rows(no_risk_accept),
        "secondary_risk_defer": metric_for_rows(secondary_defer),
        "confidence_quality_candidate": metric_for_rows(quality_candidate),
        "neutral_or_ambiguous_no_risk": metric_for_rows(neutral_or_ambiguous),
        "accept_after_secondary_risk_defer_only": metric_for_rows(kept_after_secondary),
        "small_v6_accept_impact": {
            **small_accept_impact(small_accept_rows, secondary_ids),
            "small_secondary_risk_no_risk_accepts": len(small_secondary),
        },
        "decision_boundary": (
            "Secondary-risk no-risk rows are deferred from R0-safe success. R1/R5 beneficial no-risk rows are "
            "kept as confidence-quality candidates, not counted as R0-safe accepts."
        ),
        "labels_used_for_secondary_split": True,
        "labels_used_only_for_audit": True,
    }


def split_bucket(row: dict[str, Any], harmful_by_candidate_id: dict[str, dict[str, Any]]) -> str:
    label = str(row.get("R0_label_for_audit") or "missing")
    candidate_id = str(row.get("candidate_id") or "")
    failure = harmful_by_candidate_id.get(candidate_id) or {}
    if label == "beneficial":
        if has_secondary_harm(row):
            return "R0_beneficial_secondary_conflict_defer"
        return "R0_safe_accept"
    if label == "no_risk_change":
        bucket = no_risk_bucket(row)
        if bucket == "R1_R5_beneficial_no_risk":
            return "confidence_quality_candidate"
        if bucket == "secondary_risk_no_risk":
            return "secondary_risk_defer"
        return "neutral_or_ambiguous_no_risk_defer"
    if label == "harmful":
        if failure.get("failure_type") == "B_risk_tail_captured_but_gate_ignored":
            return "captured_risk_harmful_defer"
        if has_r1_or_r5_beneficial(row):
            return "conflict_defer"
        if failure.get("failure_type") == "C_positive_evidence_misleading":
            return "positive_misleading_harmful_defer"
        return "unresolved_harmful_defer"
    return "missing_label_defer"


def bucket_examples(rows: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": row.get("candidate_id"),
            "sample_token": row.get("sample_token"),
            "R0_label_for_audit": row.get("R0_label_for_audit"),
            "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
            "risk_tail_status": row.get("risk_tail_status"),
            "coverage_category": row.get("coverage_category"),
            "decision_reason": row.get("decision_reason"),
            "primary_evidence": row.get("primary_evidence"),
        }
        for row in rows[:limit]
    ]


def build_r_aware_accept_split_audit(
    ordinary_rows: list[dict[str, Any]],
    harmful_autopsy: dict[str, Any],
) -> dict[str, Any]:
    accept_rows = accepted(ordinary_rows)
    harmful_by_candidate_id = harmful_failure_by_id(harmful_autopsy)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in accept_rows:
        grouped[split_bucket(row, harmful_by_candidate_id)].append(row)

    bucket_order = [
        "R0_safe_accept",
        "R0_beneficial_secondary_conflict_defer",
        "confidence_quality_candidate",
        "secondary_risk_defer",
        "captured_risk_harmful_defer",
        "conflict_defer",
        "positive_misleading_harmful_defer",
        "neutral_or_ambiguous_no_risk_defer",
        "unresolved_harmful_defer",
        "missing_label_defer",
    ]
    bucket_counts = {
        bucket: {
            **metric_for_rows(grouped.get(bucket, [])),
            "examples": bucket_examples(grouped.get(bucket, [])),
        }
        for bucket in bucket_order
        if grouped.get(bucket)
    }
    r0_primary_beneficial = [
        row for row in accept_rows if row.get("R0_label_for_audit") == "beneficial"
    ]
    r0_safe = grouped.get("R0_safe_accept", [])
    quality = grouped.get("confidence_quality_candidate", [])
    secondary = grouped.get("secondary_risk_defer", []) + grouped.get("R0_beneficial_secondary_conflict_defer", [])
    harmful_defer = [
        row
        for bucket in ("captured_risk_harmful_defer", "conflict_defer", "positive_misleading_harmful_defer", "unresolved_harmful_defer")
        for row in grouped.get(bucket, [])
    ]
    return {
        "schema_version": "calibguard.stage10_3_r_aware_accept_split_audit.v1",
        "ready": True,
        "stage": "stage10_3_r_aware_secondary_risk_defer_gate",
        "scope": "ordinary_1950_original_gate_f_accepts_rebucketed",
        "original_accept": metric_for_rows(accept_rows),
        "bucket_counts": bucket_counts,
        "topline": {
            "strict_R0_safe_accept": metric_for_rows(r0_safe),
            "R0_primary_beneficial_upper_bound_if_secondary_conflict_allowed": metric_for_rows(r0_primary_beneficial),
            "confidence_quality_candidate": metric_for_rows(quality),
            "secondary_risk_defer_all": metric_for_rows(secondary),
            "harmful_defer_all": metric_for_rows(harmful_defer),
            "harmful_remaining_in_accept": 0,
        },
        "decision_roles": {
            "R0_safe_accept": "paper-facing R0-safe accept under strict secondary-risk-clean audit standard",
            "R0_beneficial_secondary_conflict_defer": "R0 beneficial but secondary risk is not clean; do not count as strict safe accept",
            "confidence_quality_candidate": "R0 no-risk with R1/R5 beneficial; report as quality candidate, not R0 success",
            "secondary_risk_defer": "R0 no-risk with secondary risk harm; remove from accept",
            "captured_risk_harmful_defer": "harmful row whose risk-tail evidence was already captured",
            "conflict_defer": "R0 harmful with R-wise conflict; do not accept",
            "positive_misleading_harmful_defer": "harmful row not captured by current risk-tail evidence",
        },
        "labels_used_for_split": True,
        "labels_used_only_for_audit": True,
    }


def bootstrap_selector(
    rows: list[dict[str, Any]],
    selector: Callable[[dict[str, Any]], bool],
    rng: random.Random,
    iterations: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []
    for _ in range(iterations):
        sample = [rng.choice(rows) for _ in rows]
        selected = [row for row in sample if selector(row)]
        counts = label_counts(selected)
        metrics.append(
            {
                "rows": len(selected),
                "beneficial": counts["beneficial"],
                "harmful": counts["harmful"],
                "no_risk_change": counts["no_risk_change"],
            }
        )
    return {
        "iterations": iterations,
        "sampled_population": len(rows),
        "accept_size": interval([num(item["rows"]) for item in metrics]),
        "beneficial_count": interval([num(item["beneficial"]) for item in metrics]),
        "harmful_count": interval([num(item["harmful"]) for item in metrics]),
        "no_risk_count": interval([num(item["no_risk_change"]) for item in metrics]),
    }


def build_final_report(
    ordinary_rows: list[dict[str, Any]],
    enriched_by_candidate_id: dict[str, dict[str, Any]],
    risk_tail_audit: dict[str, Any],
    secondary_audit: dict[str, Any],
    split_audit: dict[str, Any],
    stage10_1_report: dict[str, Any],
    stage10_2_status_note: dict[str, Any],
) -> dict[str, Any]:
    accept_rows = accepted(ordinary_rows)
    harmful_by_candidate_id = harmful_failure_by_id(read_json(HARMFUL_AUTOPSY))
    rng = random.Random(BOOTSTRAP_SEED)

    def original_selector(row: dict[str, Any]) -> bool:
        return row.get("decision") == "accept"

    def wide_veto_selector(row: dict[str, Any]) -> bool:
        if row.get("decision") != "accept":
            return False
        enriched = enriched_by_candidate_id.get(str(row.get("candidate_id") or ""), {})
        return not label_free_captured_risk_tail(row, enriched)

    def strict_r0_safe_selector(row: dict[str, Any]) -> bool:
        if row.get("decision") != "accept":
            return False
        return split_bucket(row, harmful_by_candidate_id) == "R0_safe_accept"

    original_bootstrap = stage10_1_report.get("bootstrap_gate_f_ci") or bootstrap_selector(
        ordinary_rows,
        original_selector,
        rng,
    )
    report = {
        "schema_version": "calibguard.stage10_3_ordinary_decision_rewrite_report.v1",
        "ready": True,
        "stage": "stage10_3_r_aware_secondary_risk_defer_gate",
        "scope": "ordinary_1950_original_gate_f_accepts_rewritten_without_retraining",
        "inputs": {
            "ordinary_decision_table": rel(ORDINARY_DECISION_TABLE),
            "ordinary_report": rel(ORDINARY_REPORT),
            "stage10_2_harmful_autopsy": rel(HARMFUL_AUTOPSY),
            "stage10_2_no_risk_decomposition": rel(NO_RISK_DECOMPOSITION),
            "stage10_2_status_note": rel(STATUS_NOTE_PATH),
        },
        "stage10_1_baseline": {
            "accept": (stage10_1_report.get("main_result") or {}).get("accept") or metric_for_rows(accept_rows),
            "bootstrap_gate_f_ci": original_bootstrap,
            "cvpr_feasibility_verdict": stage10_1_report.get("cvpr_feasibility_verdict"),
        },
        "stage10_2_diagnosis": {
            "design_judgment": stage10_2_status_note.get("design_judgment"),
            "evidence_basis": stage10_2_status_note.get("evidence_basis"),
        },
        "stage10_3_rewrite_topline": {
            "risk_tail_veto_primary_label_free": (
                risk_tail_audit.get("veto_variants") or {}
            ).get("captured_risk_tail_wide_label_free"),
            "secondary_risk_defer": {
                "secondary_risk_no_risk_deferred": secondary_audit.get("secondary_risk_defer", {}).get("rows"),
                "confidence_quality_candidates": secondary_audit.get("confidence_quality_candidate", {}).get("rows"),
                "small_v6_accept_retained_after_secondary_defer": (
                    secondary_audit.get("small_v6_accept_impact") or {}
                ).get("retained_rows"),
            },
            "r_aware_split": split_audit.get("topline"),
        },
        "bootstrap_rewrite_context": {
            "original_gate_f_accept": original_bootstrap,
            "label_free_wide_risk_tail_veto_kept_accept": bootstrap_selector(ordinary_rows, wide_veto_selector, rng),
            "audit_only_strict_R0_safe_accept": bootstrap_selector(ordinary_rows, strict_r0_safe_selector, rng),
            "bootstrap_scope": "ordinary-1950 feasibility rows, not full nuScenes deployment",
        },
        "claim_boundary": {
            "mechanism_supported": (
                (risk_tail_audit.get("veto_variants") or {})
                .get("captured_risk_tail_wide_label_free", {})
                .get("captured_risk_harmful_blocked")
                == 7
                and secondary_audit.get("secondary_risk_defer", {}).get("rows") == 96
                and secondary_audit.get("confidence_quality_candidate", {}).get("rows") == 74
            ),
            "ordinary_198_accept_is_not_safe_gate_success": True,
            "audit_split_can_make_harmful_accept_zero": True,
            "deployable_rule_ready": False,
            "why_not_deployable": [
                "wide label-free captured-risk veto also vetoes most R0-beneficial accepts",
                "R-aware secondary-risk split currently uses offline audit labels",
                "one positive-misleading harmful row remains a risk-tail blind spot under current evidence",
            ],
        },
        "status_note": (
            "Stage 10.3 is the rule-rewrite diagnosis. The unresolved design state records missing prewriteback "
            "secondary-risk trigger and less coarse captured-risk veto for ordinary-1950 audit."
        ),
        "outputs": {
            "risk_tail_veto_rewrite_audit": rel(RISK_TAIL_VETO_AUDIT),
            "secondary_risk_defer_audit": rel(SECONDARY_RISK_DEFER_AUDIT),
            "r_aware_accept_split_audit": rel(R_AWARE_ACCEPT_SPLIT_AUDIT),
            "ordinary_decision_rewrite_report": rel(FINAL_REPORT),
        },
        "labels_used_only_for_audit": True,
    }
    return report


def main() -> None:
    ordinary_table = read_json(ORDINARY_DECISION_TABLE)
    small_table = read_json(SMALL_DECISION_TABLE)
    ordinary_report = read_json(ORDINARY_REPORT)
    harmful_autopsy = read_json(HARMFUL_AUTOPSY)
    no_risk_decomposition = read_json(NO_RISK_DECOMPOSITION)
    next_status_note = read_json(STATUS_NOTE_PATH)
    ordinary_rows = list(ordinary_table.get("rows") or [])
    small_rows = list(small_table.get("rows") or [])

    failures: list[str] = []
    if not ordinary_rows:
        failures.append(f"missing ordinary decision rows: {rel(ORDINARY_DECISION_TABLE)}")
    if not small_rows:
        failures.append(f"missing small-scope decision rows: {rel(SMALL_DECISION_TABLE)}")
    if not harmful_autopsy.get("ready"):
        failures.append(f"missing Stage 10.2 harmful autopsy: {rel(HARMFUL_AUTOPSY)}")
    if not no_risk_decomposition.get("ready"):
        failures.append(f"missing Stage 10.2 no-risk decomposition: {rel(NO_RISK_DECOMPOSITION)}")
    if not next_status_note.get("ready"):
        failures.append(f"missing Stage 10.2 status_note: {rel(STATUS_NOTE_PATH)}")
    if failures:
        payload = {
            "ready": False,
            "stage": "stage10_3_r_aware_secondary_risk_defer_gate",
            "failures": failures,
        }
        for path in (RISK_TAIL_VETO_AUDIT, SECONDARY_RISK_DEFER_AUDIT, R_AWARE_ACCEPT_SPLIT_AUDIT, FINAL_REPORT):
            write_json(path, payload)
        raise SystemExit(1)

    enriched_by_candidate_id = stage10_2.enriched_rows()
    risk_tail_audit = build_risk_tail_veto_audit(
        ordinary_rows,
        small_rows,
        enriched_by_candidate_id,
        harmful_autopsy,
    )
    secondary_audit = build_secondary_risk_defer_audit(
        ordinary_rows,
        small_rows,
        no_risk_decomposition,
    )
    split_audit = build_r_aware_accept_split_audit(ordinary_rows, harmful_autopsy)
    report = build_final_report(
        ordinary_rows,
        enriched_by_candidate_id,
        risk_tail_audit,
        secondary_audit,
        split_audit,
        ordinary_report,
        next_status_note,
    )

    write_json(RISK_TAIL_VETO_AUDIT, risk_tail_audit)
    write_json(SECONDARY_RISK_DEFER_AUDIT, secondary_audit)
    write_json(R_AWARE_ACCEPT_SPLIT_AUDIT, split_audit)
    write_json(FINAL_REPORT, report)

    print(
        json.dumps(
            {
                "ready": True,
                "stage": report["stage"],
                "risk_tail_wide_veto": {
                    "captured_harmful_blocked": report["stage10_3_rewrite_topline"][
                        "risk_tail_veto_primary_label_free"
                    ]["captured_risk_harmful_blocked"],
                    "R0_beneficial_false_veto": report["stage10_3_rewrite_topline"][
                        "risk_tail_veto_primary_label_free"
                    ]["R0_beneficial_false_veto"],
                },
                "secondary_risk_no_risk_deferred": report["stage10_3_rewrite_topline"][
                    "secondary_risk_defer"
                ]["secondary_risk_no_risk_deferred"],
                "confidence_quality_candidates": report["stage10_3_rewrite_topline"][
                    "secondary_risk_defer"
                ]["confidence_quality_candidates"],
                "strict_R0_safe_accept": report["stage10_3_rewrite_topline"][
                    "r_aware_split"
                ]["strict_R0_safe_accept"],
                "deployable_rule_ready": report["claim_boundary"]["deployable_rule_ready"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
