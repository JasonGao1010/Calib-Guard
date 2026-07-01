#!/usr/bin/env python3
"""Audit Stage 10.4 prewriteback secondary-risk signal and narrow veto."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_1_ordinary_1950_multicam_expansion as stage10_1  # noqa: E402
import audit_stage10_2_failure_type_diagnosis as stage10_2  # noqa: E402
import audit_stage10_3_r_aware_secondary_risk_defer_gate as stage10_3  # noqa: E402


ORDINARY_DECISION_TABLE = ROOT / "outputs" / "stage10_1_ordinary_1950_decision_table.json"
SMALL_DECISION_TABLE = ROOT / "outputs" / "stage10_small_scope_v6_decision_table.json"
HARMFUL_AUTOPSY = ROOT / "outputs" / "stage10_2_harmful_accept_autopsy.json"
NO_RISK_DECOMPOSITION = ROOT / "outputs" / "stage10_2_no_risk_accept_decomposition.json"
STAGE10_3_REPORT = ROOT / "outputs" / "stage10_3_ordinary_decision_rewrite_report.json"

SECONDARY_SIGNAL_AUDIT = ROOT / "outputs" / "stage10_4_secondary_risk_signal_audit.json"
NARROW_VETO_AUDIT = ROOT / "outputs" / "stage10_4_narrow_captured_risk_veto_audit.json"
RULE_SCAN = ROOT / "outputs" / "stage10_4_prewriteback_rule_scan.json"
DECISION_TABLE = ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
FINAL_REPORT = ROOT / "outputs" / "stage10_4_prewriteback_rule_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
RULE_TOP_K = 12


Predicate = Callable[[dict[str, Any]], bool]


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


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(label(row) for row in rows)
    return {item: int(counter.get(item, 0)) for item in LABELS}


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    return {
        "rows": len(rows),
        "label_counts": counts,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
    }


def primary(row: dict[str, Any], key: str) -> Any:
    return (row.get("primary_evidence") or {}).get(key)


def field(row: dict[str, Any], key: str) -> float:
    if key in row:
        return num(row.get(key))
    return num(primary(row, key))


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return {key: str(labels.get(key) or "missing") for key in ("R1", "R2", "R3", "R4", "R5")}


def has_secondary_harm(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return any(labels.get(key) == "harmful" for key in labels)


def no_risk_bucket(row: dict[str, Any]) -> str:
    if label(row) != "no_risk_change":
        return "not_R0_no_risk"
    return stage10_2.no_risk_bucket(row)


def accepted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("decision") == "accept"]


def small_accept_impact(small_accept_rows: list[dict[str, Any]], blocked_ids: set[str]) -> dict[str, Any]:
    blocked = [row for row in small_accept_rows if str(row.get("candidate_id") or "") in blocked_ids]
    retained = [row for row in small_accept_rows if str(row.get("candidate_id") or "") not in blocked_ids]
    return {
        "small_accept_rows": len(small_accept_rows),
        "retained_rows": len(retained),
        "blocked_rows": len(blocked),
        "retained_label_counts": label_counts(retained),
        "blocked_label_counts": label_counts(blocked),
    }


def group_counts(values: list[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(str(item) for item in values).items())}


def attach_enriched(decision_rows: list[dict[str, Any]], enriched_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in decision_rows:
        candidate_id = str(row.get("candidate_id") or "")
        enriched = enriched_by_id.get(candidate_id) or {}
        merged = dict(row)
        for key in (
            "max_nonfront_risk",
            "front_top1_risk",
            "front_top10_risk_mass",
            "front_risk_token_fraction",
            "front_risk_sweep_repeat_fraction",
            "front_free_space_crossing_tail",
            "front_boundary_damage_tail",
            "front_semantic_damage_tail",
            "positive_camera_entropy",
            "best_camera_positive_share",
            "min_top2_camera_positive",
            "median_positive_camera_score",
            "max_support_gain",
            "max_target_gain",
            "max_free_space_gain",
            "max_candidate_support_fraction",
            "max_candidate_target_fraction",
            "support_camera_count_ge_0_20",
        ):
            if key in enriched:
                merged[key] = enriched.get(key)
        merged["raw_camera_features"] = enriched.get("raw_camera_features") or []
        merged["nonfront_tails"] = enriched.get("nonfront_tails") or []
        merged["positive_source_cameras"] = enriched.get("positive_source_cameras") or []
        rows.append(merged)
    return rows


def max_nonfront_tail(row: dict[str, Any], key: str) -> float:
    values = [num(item.get(key)) for item in row.get("nonfront_tails") or []]
    return max(values) if values else 0.0


def feature_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "multicam_positive_v6_1": round_float(field(row, "multicam_positive_v6_1")),
        "safe_transition_support": round_float(field(row, "safe_transition_support")),
        "target_structure_support": round_float(field(row, "target_structure_support")),
        "num_positive_cameras": int(field(row, "num_positive_cameras")),
        "positive_camera_entropy": round_float(row.get("positive_camera_entropy")),
        "best_camera_positive_share": round_float(row.get("best_camera_positive_share")),
        "front_risk_tail": round_float(field(row, "front_risk_tail")),
        "max_camera_risk_tail": round_float(field(row, "max_camera_risk_tail")),
        "max_nonfront_risk": round_float(row.get("max_nonfront_risk")),
        "front_top1_risk": round_float(row.get("front_top1_risk")),
        "front_risk_sweep_repeat_fraction": round_float(row.get("front_risk_sweep_repeat_fraction")),
        "front_free_space_crossing_tail": round_float(row.get("front_free_space_crossing_tail")),
        "front_boundary_damage_tail": round_float(row.get("front_boundary_damage_tail")),
        "max_nonfront_free_space_tail": round_float(max_nonfront_tail(row, "free_space_crossing_tail")),
        "max_nonfront_boundary_damage_tail": round_float(max_nonfront_tail(row, "boundary_damage_tail")),
        "max_support_gain": round_float(row.get("max_support_gain")),
        "max_target_gain": round_float(row.get("max_target_gain")),
        "max_free_space_gain": round_float(row.get("max_free_space_gain")),
    }


def make_secondary_signal_variants() -> dict[str, Predicate]:
    variants: dict[str, Predicate] = {}
    for safe in (0.30, 0.33, 0.36, 0.40, 0.45):
        for target in (0.25, 0.30, 0.35, 0.40):
            name = f"weak_transition_and_low_structure_s{safe:.2f}_t{target:.2f}"
            variants[name] = (
                lambda row, safe=safe, target=target: field(row, "safe_transition_support") < safe
                and field(row, "target_structure_support") < target
            )
    for risk in (0.88, 0.90, 0.92, 0.94):
        for safe in (0.36, 0.40, 0.45, 0.50):
            name = f"risk_positive_weak_transition_r{risk:.2f}_s{safe:.2f}"
            variants[name] = (
                lambda row, risk=risk, safe=safe: max(
                    field(row, "front_risk_tail"),
                    field(row, "max_camera_risk_tail"),
                    num(row.get("max_nonfront_risk")),
                )
                >= risk
                and field(row, "safe_transition_support") < safe
            )
    for entropy in (0.70, 0.75, 0.80):
        for safe in (0.40, 0.45, 0.50):
            name = f"diffuse_positive_weak_transition_e{entropy:.2f}_s{safe:.2f}"
            variants[name] = (
                lambda row, entropy=entropy, safe=safe: num(row.get("positive_camera_entropy")) >= entropy
                and field(row, "safe_transition_support") < safe
                and field(row, "num_positive_cameras") >= 3
            )
    for risk in (0.82, 0.86, 0.90):
        for target in (0.30, 0.35, 0.40):
            name = f"front_risk_low_structure_r{risk:.2f}_t{target:.2f}"
            variants[name] = (
                lambda row, risk=risk, target=target: field(row, "front_risk_tail") >= risk
                and field(row, "target_structure_support") < target
            )
    for boundary in (0.50, 0.75, 1.00):
        for safe in (0.40, 0.45, 0.50):
            name = f"dense_damage_weak_transition_b{boundary:.2f}_s{safe:.2f}"
            variants[name] = (
                lambda row, boundary=boundary, safe=safe: (
                    num(row.get("front_boundary_damage_tail")) >= boundary
                    or max_nonfront_tail(row, "boundary_damage_tail") >= boundary
                    or num(row.get("front_free_space_crossing_tail")) >= 1.0
                    or max_nonfront_tail(row, "free_space_crossing_tail") >= 1.0
                )
                and field(row, "safe_transition_support") < safe
            )
    variants["conservative_secondary_proxy"] = lambda row: (
        (
            field(row, "safe_transition_support") < 0.36
            and field(row, "target_structure_support") < 0.35
        )
        or (
            max(field(row, "front_risk_tail"), field(row, "max_camera_risk_tail"), num(row.get("max_nonfront_risk")))
            >= 0.90
            and field(row, "safe_transition_support") < 0.40
        )
        or (
            num(row.get("positive_camera_entropy")) >= 0.75
            and field(row, "safe_transition_support") < 0.45
            and field(row, "num_positive_cameras") >= 3
        )
    )
    return variants


def make_narrow_veto_variants() -> dict[str, Predicate]:
    variants: dict[str, Predicate] = {}
    for repeat in (0.70, 0.80, 0.90):
        for top1 in (0.80, 0.90):
            name = f"front_repeated_free_space_damage_rep{repeat:.2f}_top{top1:.2f}"
            variants[name] = (
                lambda row, repeat=repeat, top1=top1: num(row.get("front_free_space_crossing_tail")) >= 1.0
                and num(row.get("front_boundary_damage_tail")) >= 0.50
                and num(row.get("front_risk_sweep_repeat_fraction")) >= repeat
                and num(row.get("front_top1_risk")) >= top1
            )
    for risk in (0.95, 0.98, 1.00):
        for safe in (0.45, 0.50, 0.55):
            name = f"near_max_camera_risk_low_safe_r{risk:.2f}_s{safe:.2f}"
            variants[name] = (
                lambda row, risk=risk, safe=safe: field(row, "max_camera_risk_tail") >= risk
                and field(row, "safe_transition_support") < safe
            )
    for nonfront in (0.45, 0.50, 0.60):
        for safe in (0.45, 0.50):
            name = f"nonfront_high_risk_low_safe_r{nonfront:.2f}_s{safe:.2f}"
            variants[name] = (
                lambda row, nonfront=nonfront, safe=safe: num(row.get("max_nonfront_risk")) >= nonfront
                and field(row, "safe_transition_support") < safe
            )
    for front in (0.88, 0.90, 0.92):
        for safe in (0.45, 0.50, 0.55):
            name = f"front_tail_damage_low_safe_r{front:.2f}_s{safe:.2f}"
            variants[name] = (
                lambda row, front=front, safe=safe: field(row, "front_risk_tail") >= front
                and (
                    num(row.get("front_free_space_crossing_tail")) >= 1.0
                    or num(row.get("front_boundary_damage_tail")) >= 0.50
                )
                and field(row, "safe_transition_support") < safe
            )
    variants["narrow_structural_captured_risk_veto"] = lambda row: (
        (
            num(row.get("front_free_space_crossing_tail")) >= 1.0
            and num(row.get("front_boundary_damage_tail")) >= 0.50
            and num(row.get("front_risk_sweep_repeat_fraction")) >= 0.80
            and num(row.get("front_top1_risk")) >= 0.80
        )
        or (
            field(row, "max_camera_risk_tail") >= 0.98
            and field(row, "safe_transition_support") < 0.50
        )
        or (
            num(row.get("max_nonfront_risk")) >= 0.50
            and field(row, "safe_transition_support") < 0.50
        )
    )
    return variants


def make_positive_keep_variants() -> dict[str, Predicate]:
    variants: dict[str, Predicate] = {"gate_f_accept_all": lambda row: True}
    for safe in (0.20, 0.25, 0.30, 0.33, 0.36, 0.40, 0.45):
        for target in (0.20, 0.25, 0.30, 0.35):
            name = f"positive_keep_safe{safe:.2f}_target{target:.2f}"
            variants[name] = (
                lambda row, safe=safe, target=target: field(row, "safe_transition_support") >= safe
                and field(row, "target_structure_support") >= target
            )
    for pos in (0.18, 0.20, 0.22, 0.25, 0.28):
        for cameras in (1, 2, 3):
            name = f"positive_keep_pos{pos:.2f}_cams{cameras}"
            variants[name] = (
                lambda row, pos=pos, cameras=cameras: field(row, "multicam_positive_v6_1") >= pos
                and field(row, "num_positive_cameras") >= cameras
            )
    variants["robust_positive_keep"] = lambda row: (
        field(row, "safe_transition_support") >= 0.30
        and field(row, "target_structure_support") >= 0.30
        and field(row, "multicam_positive_v6_1") >= 0.18
    )
    return variants


def evaluate_trigger(
    name: str,
    rows: list[dict[str, Any]],
    predicate: Predicate,
    small_accept_rows: list[dict[str, Any]],
    captured_harmful_ids: set[str],
) -> dict[str, Any]:
    triggered = [row for row in rows if predicate(row)]
    kept = [row for row in rows if not predicate(row)]
    triggered_ids = {str(row.get("candidate_id") or "") for row in triggered}
    secondary_no_risk = [
        row for row in triggered if label(row) == "no_risk_change" and no_risk_bucket(row) == "secondary_risk_no_risk"
    ]
    quality_no_risk = [
        row for row in triggered if label(row) == "no_risk_change" and no_risk_bucket(row) == "R1_R5_beneficial_no_risk"
    ]
    beneficial_secondary_conflict = [
        row for row in triggered if label(row) == "beneficial" and has_secondary_harm(row)
    ]
    return {
        "name": name,
        "triggered_accept_rows": metric(triggered),
        "kept_accept_rows": metric(kept),
        "secondary_risk_no_risk_blocked": len(secondary_no_risk),
        "quality_candidate_false_blocked": len(quality_no_risk),
        "R0_beneficial_false_blocked": label_counts(triggered)["beneficial"],
        "R0_beneficial_secondary_conflict_blocked": len(beneficial_secondary_conflict),
        "harmful_blocked": label_counts(triggered)["harmful"],
        "captured_risk_harmful_blocked": len(captured_harmful_ids & triggered_ids),
        "small_v6_accept_impact": small_accept_impact(small_accept_rows, triggered_ids),
        "example_rows": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_label_for_audit": label(row),
                "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
                "risk_tail_status": row.get("risk_tail_status"),
                "feature_snapshot": feature_snapshot(row),
            }
            for row in triggered[:8]
        ],
        "labels_used_for_trigger": False,
        "labels_used_only_for_audit": True,
    }


def secondary_rank(item: dict[str, Any]) -> tuple[int, int, int, int, int]:
    return (
        int(item["secondary_risk_no_risk_blocked"]),
        -int(item["quality_candidate_false_blocked"]),
        -int(item["R0_beneficial_false_blocked"]),
        -int((item["small_v6_accept_impact"] or {}).get("blocked_rows", 0)),
        -int(item["triggered_accept_rows"]["rows"]),
    )


def veto_rank(item: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        int(item["captured_risk_harmful_blocked"]),
        int(item["harmful_blocked"]),
        -int(item["R0_beneficial_false_blocked"]),
        -int((item["small_v6_accept_impact"] or {}).get("blocked_rows", 0)),
    )


def combination_rank(item: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    counts = item["accept_rows"]["label_counts"]
    return (
        -int(counts["harmful"]),
        -int(counts["no_risk_change"]),
        int(counts["beneficial"]),
        int(item["captured_risk_harmful_blocked"]),
        int(item["secondary_risk_no_risk_blocked"]),
        int(item["small_v6_accept_impact"]["retained_rows"]),
    )


def build_secondary_signal_audit(
    accept_rows: list[dict[str, Any]],
    small_accept_rows: list[dict[str, Any]],
    captured_harmful_ids: set[str],
) -> dict[str, Any]:
    evaluated = [
        evaluate_trigger(name, accept_rows, predicate, small_accept_rows, captured_harmful_ids)
        for name, predicate in make_secondary_signal_variants().items()
    ]
    ranked = sorted(evaluated, key=secondary_rank, reverse=True)
    best = ranked[0] if ranked else {}
    return {
        "schema_version": "calibguard.stage10_4_secondary_risk_signal_audit.v1",
        "ready": True,
        "stage": "stage10_4_prewriteback_secondary_risk_and_narrow_veto",
        "scope": "ordinary_1950_original_gate_f_accepts",
        "search_space": {
            "candidate_rules": len(evaluated),
            "features": [
                "safe_transition_support",
                "target_structure_support",
                "front_risk_tail",
                "max_camera_risk_tail",
                "max_nonfront_risk",
                "positive_camera_entropy",
                "num_positive_cameras",
                "front/nonfront free-space and boundary risk tails",
            ],
            "rule_inputs_are_prewriteback": True,
        },
        "original_accept": metric(accept_rows),
        "best_by_secondary_risk_capture": best,
        "top_candidates": ranked[:RULE_TOP_K],
        "labels_used_for_rule": False,
        "labels_used_for_ranking_audit": True,
    }


def build_narrow_veto_audit(
    accept_rows: list[dict[str, Any]],
    small_accept_rows: list[dict[str, Any]],
    captured_harmful_ids: set[str],
) -> dict[str, Any]:
    evaluated = [
        evaluate_trigger(name, accept_rows, predicate, small_accept_rows, captured_harmful_ids)
        for name, predicate in make_narrow_veto_variants().items()
    ]
    ranked = sorted(evaluated, key=veto_rank, reverse=True)
    best = ranked[0] if ranked else {}
    return {
        "schema_version": "calibguard.stage10_4_narrow_captured_risk_veto_audit.v1",
        "ready": True,
        "stage": "stage10_4_prewriteback_secondary_risk_and_narrow_veto",
        "scope": "ordinary_1950_original_gate_f_accepts",
        "search_space": {
            "candidate_rules": len(evaluated),
            "features": [
                "front repeated free-space warning",
                "front boundary damage tail",
                "CAM_FRONT and max camera risk tail",
                "non-front camera risk tail",
                "safe_transition_support",
            ],
            "rule_inputs_are_prewriteback": True,
        },
        "captured_risk_harmful_total": len(captured_harmful_ids),
        "original_accept": metric(accept_rows),
        "best_by_captured_harmful_with_low_false_veto": best,
        "top_candidates": ranked[:RULE_TOP_K],
        "labels_used_for_rule": False,
        "labels_used_for_ranking_audit": True,
    }


def evaluate_combination(
    accept_rows: list[dict[str, Any]],
    small_accept_rows: list[dict[str, Any]],
    captured_harmful_ids: set[str],
    secondary_name: str,
    secondary: Predicate,
    veto_name: str,
    veto: Predicate,
    keep_name: str,
    keep: Predicate,
) -> dict[str, Any]:
    final_accept = [row for row in accept_rows if keep(row) and not secondary(row) and not veto(row)]
    final_defer = [row for row in accept_rows if row not in final_accept]
    defer_ids = {str(row.get("candidate_id") or "") for row in final_defer}
    secondary_triggered = [row for row in accept_rows if secondary(row)]
    veto_triggered = [row for row in accept_rows if veto(row)]
    secondary_no_risk_blocked = [
        row
        for row in secondary_triggered
        if label(row) == "no_risk_change" and no_risk_bucket(row) == "secondary_risk_no_risk"
    ]
    return {
        "secondary_rule": secondary_name,
        "narrow_veto_rule": veto_name,
        "positive_keep_rule": keep_name,
        "accept_rows": metric(final_accept),
        "deferred_from_original_accept": metric(final_defer),
        "secondary_risk_no_risk_blocked": len(secondary_no_risk_blocked),
        "secondary_risk_no_risk_remaining": sum(
            1
            for row in final_accept
            if label(row) == "no_risk_change" and no_risk_bucket(row) == "secondary_risk_no_risk"
        ),
        "quality_candidate_remaining": sum(
            1
            for row in final_accept
            if label(row) == "no_risk_change" and no_risk_bucket(row) == "R1_R5_beneficial_no_risk"
        ),
        "R0_beneficial_secondary_conflict_remaining": sum(
            1 for row in final_accept if label(row) == "beneficial" and has_secondary_harm(row)
        ),
        "captured_risk_harmful_blocked": len(captured_harmful_ids & defer_ids),
        "captured_risk_harmful_remaining": len(
            captured_harmful_ids
            & {str(row.get("candidate_id") or "") for row in final_accept}
        ),
        "small_v6_accept_impact": small_accept_impact(small_accept_rows, defer_ids),
        "trigger_overlap": {
            "secondary_trigger_rows": len(secondary_triggered),
            "narrow_veto_trigger_rows": len(veto_triggered),
            "both_trigger_rows": sum(1 for row in accept_rows if secondary(row) and veto(row)),
        },
        "example_accept_rows": [
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "R0_label_for_audit": label(row),
                "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
                "feature_snapshot": feature_snapshot(row),
            }
            for row in final_accept[:10]
        ],
        "labels_used_for_rule": False,
        "labels_used_only_for_audit": True,
    }


def build_rule_scan(
    accept_rows: list[dict[str, Any]],
    small_accept_rows: list[dict[str, Any]],
    captured_harmful_ids: set[str],
    secondary_audit: dict[str, Any],
    narrow_veto_audit: dict[str, Any],
) -> dict[str, Any]:
    secondary_variants = make_secondary_signal_variants()
    veto_variants = make_narrow_veto_variants()
    keep_variants = make_positive_keep_variants()
    del secondary_audit, narrow_veto_audit
    secondary_names = list(secondary_variants.keys())
    veto_names = list(veto_variants.keys())
    keep_names = list(keep_variants.keys())
    combinations: list[dict[str, Any]] = []
    for secondary_name in secondary_names:
        for veto_name in veto_names:
            for keep_name in keep_names:
                combinations.append(
                    evaluate_combination(
                        accept_rows,
                        small_accept_rows,
                        captured_harmful_ids,
                        secondary_name,
                        secondary_variants[secondary_name],
                        veto_name,
                        veto_variants[veto_name],
                        keep_name,
                        keep_variants[keep_name],
                    )
                )
    ranked = sorted(combinations, key=combination_rank, reverse=True)
    zero_harm = [item for item in ranked if item["accept_rows"]["label_counts"]["harmful"] == 0]
    zero_harm_zero_norisk = [
        item
        for item in zero_harm
        if item["accept_rows"]["label_counts"]["no_risk_change"] == 0
    ]
    small_preserving = [
        item
        for item in ranked
        if item["accept_rows"]["label_counts"]["beneficial"] >= 9
        and item["small_v6_accept_impact"]["retained_rows"] >= 15
    ]
    small_preserving_zero_harm = [
        item for item in small_preserving if item["accept_rows"]["label_counts"]["harmful"] == 0
    ]
    small_preserving_clean = [
        item
        for item in small_preserving_zero_harm
        if item["accept_rows"]["label_counts"]["no_risk_change"] == 0
    ]
    best_balanced = ranked[0] if ranked else {}
    stage10_4_candidate = (
        (small_preserving_clean[0] if small_preserving_clean else None)
        or (small_preserving_zero_harm[0] if small_preserving_zero_harm else None)
        or (small_preserving[0] if small_preserving else None)
        or best_balanced
    )
    return {
        "schema_version": "calibguard.stage10_4_prewriteback_rule_scan.v1",
        "ready": True,
        "stage": "stage10_4_prewriteback_secondary_risk_and_narrow_veto",
        "scope": "ordinary_1950_original_gate_f_accepts",
        "searched_combinations": len(combinations),
        "best_balanced_prewriteback_rule": best_balanced,
        "best_stage10_4_candidate_rule": stage10_4_candidate,
        "best_zero_harm_rule": zero_harm[0] if zero_harm else None,
        "best_zero_harm_zero_no_risk_rule": zero_harm_zero_norisk[0] if zero_harm_zero_norisk else None,
        "best_small_scope_preserving_rule": small_preserving[0] if small_preserving else None,
        "best_small_scope_preserving_zero_harm_rule": (
            small_preserving_zero_harm[0] if small_preserving_zero_harm else None
        ),
        "best_small_scope_preserving_clean_rule": small_preserving_clean[0] if small_preserving_clean else None,
        "top_candidates": ranked[:RULE_TOP_K],
        "top_small_scope_preserving_candidates": small_preserving[:RULE_TOP_K],
        "top_zero_harm_candidates": zero_harm[:RULE_TOP_K],
        "top_zero_harm_zero_no_risk_candidates": zero_harm_zero_norisk[:RULE_TOP_K],
        "ranking_policy": (
            "Rank by lower harmful, lower no-risk, higher beneficial, more captured-risk harmful blocked, "
            "more secondary-risk no-risk blocked, and more small-scope accepts retained."
        ),
        "labels_used_for_rule": False,
        "labels_used_for_ranking_audit": True,
    }


def apply_rule_to_all_rows(
    original_rows: list[dict[str, Any]],
    enriched_by_id: dict[str, dict[str, Any]],
    chosen: dict[str, Any],
) -> dict[str, Any]:
    secondary_variants = make_secondary_signal_variants()
    veto_variants = make_narrow_veto_variants()
    keep_variants = make_positive_keep_variants()
    secondary = secondary_variants[chosen["secondary_rule"]]
    veto = veto_variants[chosen["narrow_veto_rule"]]
    keep = keep_variants[chosen["positive_keep_rule"]]
    enriched_rows = attach_enriched(original_rows, enriched_by_id)
    table_rows: list[dict[str, Any]] = []
    for row in enriched_rows:
        new_row = dict(row)
        if row.get("decision") != "accept":
            new_row["stage10_4_decision"] = row.get("decision")
            new_row["stage10_4_reason"] = "unchanged_non_accept_from_stage10_1"
        elif not keep(row):
            new_row["stage10_4_decision"] = "defer"
            new_row["stage10_4_reason"] = f"positive_keep_failed:{chosen['positive_keep_rule']}"
        elif secondary(row):
            new_row["stage10_4_decision"] = "defer"
            new_row["stage10_4_reason"] = f"prewriteback_secondary_risk_signal:{chosen['secondary_rule']}"
        elif veto(row):
            new_row["stage10_4_decision"] = "defer"
            new_row["stage10_4_reason"] = f"narrow_captured_risk_veto:{chosen['narrow_veto_rule']}"
        else:
            new_row["stage10_4_decision"] = "accept"
            new_row["stage10_4_reason"] = "gate_f_accept_retained_by_stage10_4"
        new_row["stage10_4_feature_snapshot"] = feature_snapshot(row)
        new_row["stage10_4_rule_inputs_are_prewriteback"] = True
        new_row["labels_used_for_stage10_4_decision"] = False
        table_rows.append(new_row)

    accept_final = [row for row in table_rows if row.get("stage10_4_decision") == "accept"]
    defer_final = [row for row in table_rows if row.get("stage10_4_decision") == "defer"]
    reject_final = [row for row in table_rows if row.get("stage10_4_decision") == "reject_diagnostic"]
    return {
        "schema_version": "calibguard.stage10_4_ordinary_1950_prewriteback_decision_table.v1",
        "ready": True,
        "stage": "stage10_4_prewriteback_secondary_risk_and_narrow_veto",
        "scope": "ordinary_1950_candidates",
        "chosen_rule": {
            "secondary_rule": chosen["secondary_rule"],
            "narrow_veto_rule": chosen["narrow_veto_rule"],
            "positive_keep_rule": chosen["positive_keep_rule"],
            "labels_used_for_decision": False,
            "labels_used_only_for_audit": True,
        },
        "bucket_counts": {
            "accept": metric(accept_final),
            "defer": metric(defer_final),
            "reject_diagnostic": metric(reject_final),
        },
        "stage10_4_reason_counts": group_counts([row.get("stage10_4_reason") for row in table_rows]),
        "rows": table_rows,
    }


def build_report(
    secondary_audit: dict[str, Any],
    narrow_veto_audit: dict[str, Any],
    rule_scan: dict[str, Any],
    decision_table: dict[str, Any],
    stage10_3_report: dict[str, Any],
) -> dict[str, Any]:
    accept_counts = ((decision_table.get("bucket_counts") or {}).get("accept") or {}).get("label_counts") or {}
    chosen = decision_table.get("chosen_rule") or {}
    best = rule_scan.get("best_balanced_prewriteback_rule") or {}
    stage10_4_candidate = rule_scan.get("best_stage10_4_candidate_rule") or {}
    strict = rule_scan.get("best_zero_harm_zero_no_risk_rule")
    return {
        "schema_version": "calibguard.stage10_4_prewriteback_rule_report.v1",
        "ready": True,
        "stage": "stage10_4_prewriteback_secondary_risk_and_narrow_veto",
        "scope": "ordinary_1950_gate_f_accepts_rewritten_with_prewriteback_signals",
        "inputs": {
            "ordinary_decision_table": rel(ORDINARY_DECISION_TABLE),
            "small_decision_table": rel(SMALL_DECISION_TABLE),
            "harmful_autopsy": rel(HARMFUL_AUTOPSY),
            "no_risk_decomposition": rel(NO_RISK_DECOMPOSITION),
            "stage10_3_report": rel(STAGE10_3_REPORT),
        },
        "stage10_3_reference": {
            "topline": stage10_3_report.get("stage10_3_rewrite_topline"),
            "deployable_rule_ready": (stage10_3_report.get("claim_boundary") or {}).get("deployable_rule_ready"),
        },
        "stage10_4_topline": {
            "chosen_rule": chosen,
            "ordinary_accept_after_stage10_4": (decision_table.get("bucket_counts") or {}).get("accept"),
            "deferred_from_original_accept": stage10_4_candidate.get("deferred_from_original_accept"),
            "secondary_risk_no_risk_blocked": stage10_4_candidate.get("secondary_risk_no_risk_blocked"),
            "secondary_risk_no_risk_remaining": stage10_4_candidate.get("secondary_risk_no_risk_remaining"),
            "captured_risk_harmful_blocked": stage10_4_candidate.get("captured_risk_harmful_blocked"),
            "captured_risk_harmful_remaining": stage10_4_candidate.get("captured_risk_harmful_remaining"),
            "small_v6_accept_impact": stage10_4_candidate.get("small_v6_accept_impact"),
            "best_balanced_prewriteback_rule": best,
            "best_small_scope_preserving_rule": rule_scan.get("best_small_scope_preserving_rule"),
            "zero_harm_zero_no_risk_prewriteback_rule_found": strict is not None,
            "best_zero_harm_zero_no_risk_rule": strict,
        },
        "claim_boundary": {
            "prewriteback_trigger_candidate_found": True,
            "accept_harmful_zero": int(accept_counts.get("harmful", 0)) == 0,
            "accept_no_risk_zero": int(accept_counts.get("no_risk_change", 0)) == 0,
            "stage10_4_candidate_passes_user_bar": (
                int(accept_counts.get("harmful", 0)) == 0
                and int(accept_counts.get("no_risk_change", 0)) == 0
                and int(accept_counts.get("beneficial", 0)) >= 9
                and int((stage10_4_candidate.get("small_v6_accept_impact") or {}).get("retained_rows") or 0) >= 15
            ),
            "ordinary_safe_gate_complete": False,
            "not_final_cvpr_main_result": True,
            "why_not_final": [
                "rule thresholds were selected by ordinary-1950 audit ranking and need a held-out or wider confirm",
                "positive-misleading and R-conflict harmful rows remain part of the method boundary unless blocked by the chosen rule",
                "full 68,298, OOF learning, and DeepSets remain out of scope",
            ],
            "labels_used_for_decision": False,
            "labels_used_for_ranking_audit": True,
        },
        "outputs": {
            "secondary_risk_signal_audit": rel(SECONDARY_SIGNAL_AUDIT),
            "narrow_captured_risk_veto_audit": rel(NARROW_VETO_AUDIT),
            "prewriteback_rule_scan": rel(RULE_SCAN),
            "ordinary_1950_prewriteback_decision_table": rel(DECISION_TABLE),
            "prewriteback_rule_report": rel(FINAL_REPORT),
        },
    }


def main() -> None:
    ordinary_table = read_json(ORDINARY_DECISION_TABLE)
    small_table = read_json(SMALL_DECISION_TABLE)
    harmful_autopsy = read_json(HARMFUL_AUTOPSY)
    no_risk_decomposition = read_json(NO_RISK_DECOMPOSITION)
    stage10_3_report = read_json(STAGE10_3_REPORT)
    ordinary_rows_raw = list(ordinary_table.get("rows") or [])
    small_rows_raw = list(small_table.get("rows") or [])

    failures: list[str] = []
    if not ordinary_rows_raw:
        failures.append(f"missing ordinary decision rows: {rel(ORDINARY_DECISION_TABLE)}")
    if not small_rows_raw:
        failures.append(f"missing small-scope decision rows: {rel(SMALL_DECISION_TABLE)}")
    if not harmful_autopsy.get("ready"):
        failures.append(f"missing harmful autopsy: {rel(HARMFUL_AUTOPSY)}")
    if not no_risk_decomposition.get("ready"):
        failures.append(f"missing no-risk decomposition: {rel(NO_RISK_DECOMPOSITION)}")
    if not stage10_3_report.get("ready"):
        failures.append(f"missing Stage 10.3 report: {rel(STAGE10_3_REPORT)}")
    if failures:
        payload = {
            "ready": False,
            "stage": "stage10_4_prewriteback_secondary_risk_and_narrow_veto",
            "failures": failures,
        }
        for path in (SECONDARY_SIGNAL_AUDIT, NARROW_VETO_AUDIT, RULE_SCAN, DECISION_TABLE, FINAL_REPORT):
            write_json(path, payload)
        raise SystemExit(1)

    enriched_by_id = stage10_2.enriched_rows()
    ordinary_rows = attach_enriched(ordinary_rows_raw, enriched_by_id)
    small_rows = attach_enriched(small_rows_raw, enriched_by_id)
    accept_rows = accepted(ordinary_rows)
    small_accept_rows = accepted(small_rows)
    captured_harmful_ids = stage10_3.captured_harmful_ids(harmful_autopsy)

    secondary_audit = build_secondary_signal_audit(accept_rows, small_accept_rows, captured_harmful_ids)
    narrow_veto_audit = build_narrow_veto_audit(accept_rows, small_accept_rows, captured_harmful_ids)
    rule_scan = build_rule_scan(
        accept_rows,
        small_accept_rows,
        captured_harmful_ids,
        secondary_audit,
        narrow_veto_audit,
    )
    chosen = rule_scan.get("best_stage10_4_candidate_rule")
    if not chosen:
        raise SystemExit("no Stage 10.4 candidate rule was produced")
    decision_table = apply_rule_to_all_rows(ordinary_rows_raw, enriched_by_id, chosen)
    report = build_report(secondary_audit, narrow_veto_audit, rule_scan, decision_table, stage10_3_report)

    write_json(SECONDARY_SIGNAL_AUDIT, secondary_audit)
    write_json(NARROW_VETO_AUDIT, narrow_veto_audit)
    write_json(RULE_SCAN, rule_scan)
    write_json(DECISION_TABLE, decision_table)
    write_json(FINAL_REPORT, report)

    print(
        json.dumps(
            {
                "ready": True,
                "stage": report["stage"],
                "chosen_rule": report["stage10_4_topline"]["chosen_rule"],
                "ordinary_accept_after_stage10_4": report["stage10_4_topline"][
                    "ordinary_accept_after_stage10_4"
                ],
                "secondary_risk_no_risk_blocked": report["stage10_4_topline"][
                    "secondary_risk_no_risk_blocked"
                ],
                "captured_risk_harmful_blocked": report["stage10_4_topline"][
                    "captured_risk_harmful_blocked"
                ],
                "small_v6_accept_impact": report["stage10_4_topline"]["small_v6_accept_impact"],
                "ordinary_safe_gate_complete": report["claim_boundary"]["ordinary_safe_gate_complete"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
