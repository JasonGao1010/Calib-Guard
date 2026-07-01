#!/usr/bin/env python3
"""Audit Stage 10.12 full-transfer defer taxonomy without changing policy."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
TRANSFER_REPORT = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"
FINAL_AUDIT = OUTPUTS / "stage10_12_full_68298_final_audit_summary.json"

REPORT = OUTPUTS / "stage10_13_full_defer_taxonomy_report.json"
TAXONOMY_TABLE = OUTPUTS / "stage10_13_full_defer_taxonomy_table.csv"
RECOVERY_CANDIDATES = OUTPUTS / "stage10_13_low_risk_recovery_candidates.csv"
AUDIT_MD = OUTPUTS / "stage10_13_full_defer_taxonomy_audit.md"

LABELS = ("beneficial", "harmful", "no_risk_change")
POLICY_DEFER_BUCKETS = ("defer", "risk_conflict_defer", "secondary_risk_defer")
NON_ACCEPT_POLICY_BUCKETS = (
    "defer",
    "risk_conflict_defer",
    "secondary_risk_defer",
    "high_conf_quality_candidate",
    "quality_audit_bucket",
    "reject_diagnostic",
)
TAXONOMY_BUCKETS = (
    "missing_evidence_defer",
    "hard_risk_conflict_defer",
    "secondary_risk_defer",
    "low_confidence_or_observability_defer",
    "quality_like_defer",
    "near_accept_low_risk_defer",
    "positive_evidence_shortfall_defer",
    "unexplained_generic_defer",
)
RECOVERY_POOLS = (
    "strict_low_risk_recovery_pool",
    "near_accept_low_risk_pool",
    "positive_shortfall_low_risk_pool",
    "combined_recovery_pool",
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


def field(row: dict[str, Any], *names: str, default: float = 0.0) -> float:
    sources = (
        row,
        row.get("stage10_4_feature_snapshot") or {},
        row.get("primary_evidence") or {},
    )
    for name in names:
        for source in sources:
            if isinstance(source, dict) and name in source:
                return num(source.get(name), default)
    return default


def str_field(row: dict[str, Any], name: str) -> str:
    value = row.get(name)
    if value is None:
        return ""
    return str(value)


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return {key: str(labels.get(key) or "missing") for key in ("R1", "R2", "R3", "R4", "R5")}


def has_secondary_harm_label(row: dict[str, Any]) -> bool:
    return any(value == "harmful" for value in rlabels(row).values())


def is_quality_like_label(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return (
        label(row) == "no_risk_change"
        and not has_secondary_harm_label(row)
        and (labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial")
    )


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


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


def max_nonfront_tail(row: dict[str, Any], key: str) -> float:
    return max([num(item.get(key)) for item in row.get("nonfront_tails") or []] or [0.0])


def max_nonfront_risk(row: dict[str, Any]) -> float:
    tails = [field(row, "max_nonfront_risk")]
    for item in row.get("nonfront_tails") or []:
        tails.extend(
            [
                num(item.get("top1_risk")),
                num(item.get("risk_token_fraction")),
                num(item.get("free_space_crossing_tail")),
                num(item.get("boundary_damage_tail")),
            ]
        )
    return max(tails or [0.0])


def front_risk_tail(row: dict[str, Any]) -> float:
    return max(field(row, "front_risk_tail"), field(row, "front_top1_risk"))


def front_damage_tail(row: dict[str, Any]) -> float:
    return max(field(row, "front_boundary_damage_tail"), field(row, "front_semantic_damage_tail"))


def front_repeated_warning(row: dict[str, Any]) -> float:
    return max(field(row, "front_free_space_crossing_tail"), field(row, "front_risk_sweep_repeat_fraction"))


def missing_reasons(row: dict[str, Any]) -> list[str]:
    reasons = row.get("stage10_12_missing_evidence_reasons")
    if isinstance(reasons, list):
        return [str(reason) for reason in reasons if str(reason)]
    if reasons:
        return [str(reasons)]
    reason = str_field(row, "stage10_9_policy_reason")
    if reason.startswith("missing_evidence_defer:"):
        return [item for item in reason.split(":", 1)[1].split(",") if item]
    return []


def is_missing_evidence(row: dict[str, Any]) -> bool:
    return bool(missing_reasons(row))


def hard_risk_flags(row: dict[str, Any]) -> dict[str, bool]:
    policy_conflict = str_field(row, "stage10_9_policy_bucket") == "risk_conflict_defer"
    risk_status = str_field(row, "risk_tail_status")
    explicit_tail = bool(
        risk_status
        and risk_status != "no_clear_risk_tail"
        and (front_risk_tail(row) >= 0.90 or max_nonfront_risk(row) >= 0.90 or front_damage_tail(row) >= 0.50)
    )
    front_tail = front_risk_tail(row)
    front_warning = front_repeated_warning(row)
    front_damage = front_damage_tail(row)
    nonfront_risk = max_nonfront_risk(row)
    nonfront_warning = max(
        max_nonfront_tail(row, "free_space_crossing_tail"),
        max_nonfront_tail(row, "boundary_damage_tail"),
    )
    strong_front = front_tail >= 0.95 or front_warning >= 1.00 or front_damage >= 0.75
    structured_front = front_tail >= 0.90 and (front_warning >= 0.90 or front_damage >= 0.50)
    strong_nonfront = nonfront_risk >= 0.95
    conflicting_positive = field(row, "multicam_positive_v6_1") >= 0.30 and (
        front_tail >= 0.90 or nonfront_risk >= 0.90
    )
    return {
        "policy_risk_conflict": policy_conflict,
        "explicit_risk_tail_status": explicit_tail,
        "strong_front_risk": strong_front,
        "structured_front_risk": structured_front,
        "strong_nonfront_risk": strong_nonfront,
        "conflicting_positive_and_risk": conflicting_positive,
    }


def is_hard_risk_conflict(row: dict[str, Any]) -> bool:
    return any(hard_risk_flags(row).values())


def secondary_risk_flags(row: dict[str, Any]) -> dict[str, bool]:
    reason = str_field(row, "stage10_4_reason")
    return {
        "policy_secondary_risk_defer": str_field(row, "stage10_9_policy_bucket") == "secondary_risk_defer",
        "prewriteback_secondary_risk_signal": "secondary_risk" in reason,
    }


def is_secondary_risk(row: dict[str, Any]) -> bool:
    return any(secondary_risk_flags(row).values())


def low_confidence_flags(row: dict[str, Any]) -> dict[str, bool]:
    status = str_field(row, "low_confidence_status")
    coverage = str_field(row, "coverage_category")
    return {
        "low_confidence_status": bool(status and status != "within_gate_e_threshold"),
        "semantic_low_confidence_ratio": field(row, "low_confidence_semantic_ratio") > 0.06,
        "weak_projected_points": field(row, "best_projected_points") < 900.0,
        "weak_multicam_agreement": field(row, "support_camera_count_ge_0_20") < 2.0,
        "semantic_unavailable_or_weak": coverage == "semantic_unavailable_or_weak",
    }


def is_low_confidence_or_observability(row: dict[str, Any]) -> bool:
    return any(low_confidence_flags(row).values())


def risk_is_low_for_recovery(row: dict[str, Any]) -> bool:
    return (
        front_risk_tail(row) < 0.85
        and field(row, "max_camera_risk_tail") < 0.85
        and max_nonfront_risk(row) < 0.85
        and front_repeated_warning(row) < 0.80
        and front_damage_tail(row) < 0.40
    )


def risk_is_strictly_low_for_recovery(row: dict[str, Any]) -> bool:
    return (
        front_risk_tail(row) < 0.55
        and field(row, "max_camera_risk_tail") < 0.55
        and max_nonfront_risk(row) < 0.50
        and front_repeated_warning(row) < 0.40
        and front_damage_tail(row) < 0.15
    )


def has_positive_near_accept_evidence(row: dict[str, Any]) -> bool:
    return (
        field(row, "multicam_positive_v6_1") >= 0.14
        and field(row, "safe_transition_support") >= 0.16
        and field(row, "target_structure_support") >= 0.18
        and (
            field(row, "num_positive_cameras") >= 2.0
            or field(row, "support_camera_count_ge_0_20") >= 3.0
        )
    )


def has_strict_recovery_signal(row: dict[str, Any]) -> bool:
    return (
        risk_is_strictly_low_for_recovery(row)
        and field(row, "best_projected_points") >= 900.0
        and field(row, "low_confidence_semantic_ratio") <= 0.06
        and (
            field(row, "multicam_positive_v6_1") >= 0.10
            or field(row, "safe_transition_support") >= 0.18
            or field(row, "target_structure_support") >= 0.18
        )
        and (
            field(row, "num_positive_cameras") >= 1.0
            or field(row, "support_camera_count_ge_0_20") >= 2.0
        )
    )


def has_positive_shortfall_signal(row: dict[str, Any]) -> bool:
    return (
        risk_is_low_for_recovery(row)
        and (
            field(row, "multicam_positive_v6_1") >= 0.05
            or field(row, "safe_transition_support") >= 0.08
            or field(row, "target_structure_support") >= 0.12
            or field(row, "support_camera_count_ge_0_20") >= 1.0
        )
    )


def taxonomy_bucket(row: dict[str, Any]) -> str:
    if is_missing_evidence(row):
        return "missing_evidence_defer"
    if is_hard_risk_conflict(row):
        return "hard_risk_conflict_defer"
    if is_secondary_risk(row):
        return "secondary_risk_defer"
    if is_low_confidence_or_observability(row):
        return "low_confidence_or_observability_defer"
    if is_quality_like_label(row):
        return "quality_like_defer"
    if risk_is_low_for_recovery(row) and has_positive_near_accept_evidence(row):
        return "near_accept_low_risk_defer"
    if has_positive_shortfall_signal(row):
        return "positive_evidence_shortfall_defer"
    return "unexplained_generic_defer"


def recovery_memberships(row: dict[str, Any], bucket: str) -> list[str]:
    if is_missing_evidence(row) or is_hard_risk_conflict(row) or is_secondary_risk(row):
        return []
    if is_low_confidence_or_observability(row) or is_quality_like_label(row):
        return []
    memberships: list[str] = []
    if has_strict_recovery_signal(row):
        memberships.append("strict_low_risk_recovery_pool")
    if bucket == "near_accept_low_risk_defer":
        memberships.append("near_accept_low_risk_pool")
    if bucket == "positive_evidence_shortfall_defer":
        memberships.append("positive_shortfall_low_risk_pool")
    if memberships:
        memberships.append("combined_recovery_pool")
    return memberships


def flag_names(row: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    flags.extend(name for name, value in hard_risk_flags(row).items() if value)
    flags.extend(name for name, value in secondary_risk_flags(row).items() if value)
    flags.extend(name for name, value in low_confidence_flags(row).items() if value)
    if is_quality_like_label(row):
        flags.append("audit_quality_like_R1_R5_beneficial")
    if is_missing_evidence(row):
        flags.extend(f"missing_{reason}" for reason in missing_reasons(row))
    return flags


def compact_row(row: dict[str, Any], bucket: str, memberships: list[str]) -> dict[str, Any]:
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "policy_bucket": row.get("stage10_9_policy_bucket"),
        "taxonomy_bucket": bucket,
        "recovery_pools": "|".join(memberships),
        "R0_label_for_audit": label(row),
        "R1_R5_labels_for_audit": json.dumps(rlabels(row), ensure_ascii=False, sort_keys=True),
        "stage10_9_policy_reason": row.get("stage10_9_policy_reason"),
        "stage10_4_reason": row.get("stage10_4_reason"),
        "risk_tail_status": row.get("risk_tail_status"),
        "positive_status": row.get("positive_status"),
        "low_confidence_status": row.get("low_confidence_status"),
        "coverage_category": row.get("coverage_category"),
        "missing_evidence_reasons": "|".join(missing_reasons(row)),
        "taxonomy_flags": "|".join(flag_names(row)),
        "front_risk_tail": round_float(front_risk_tail(row)),
        "max_camera_risk_tail": round_float(field(row, "max_camera_risk_tail")),
        "max_nonfront_risk": round_float(max_nonfront_risk(row)),
        "front_repeated_warning": round_float(front_repeated_warning(row)),
        "front_damage_tail": round_float(front_damage_tail(row)),
        "multicam_positive_v6_1": round_float(field(row, "multicam_positive_v6_1")),
        "safe_transition_support": round_float(field(row, "safe_transition_support")),
        "target_structure_support": round_float(field(row, "target_structure_support")),
        "num_positive_cameras": round_float(field(row, "num_positive_cameras")),
        "support_camera_count_ge_0_20": round_float(field(row, "support_camera_count_ge_0_20")),
        "low_confidence_semantic_ratio": round_float(field(row, "low_confidence_semantic_ratio")),
        "best_projected_points": round_float(field(row, "best_projected_points")),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table_by_bucket(annotated: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for bucket in TAXONOMY_BUCKETS:
        members = [row for row in annotated if row["taxonomy_bucket"] == bucket]
        item = {"bucket": bucket}
        item.update(metric(members))
        rows.append(item)
    return rows


def beneficial_decomposition(annotated: list[dict[str, Any]]) -> list[dict[str, Any]]:
    beneficial = [row for row in annotated if label(row) == "beneficial"]
    total = len(beneficial)
    rows = []
    for bucket in TAXONOMY_BUCKETS:
        count = sum(1 for row in beneficial if row["taxonomy_bucket"] == bucket)
        rows.append(
            {
                "reason": bucket,
                "count": count,
                "percent": round(count / total, 6) if total else None,
            }
        )
    return rows


def recovery_purity(annotated: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for pool in RECOVERY_POOLS:
        rows = [row for row in annotated if pool in row["recovery_pool_memberships"]]
        result[pool] = metric(rows)
    return result


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 10.13 full defer taxonomy audit",
        "",
        "This audit only explains Stage 10.12 non-accept defer structure. It does not change policy buckets or accept rows.",
        "",
        "## Full defer taxonomy",
        "",
        "| bucket | total | R0 beneficial | R0 harmful | R0 no-risk |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["full_defer_taxonomy"]:
        counts = row["label_counts"]
        lines.append(
            f"| {row['bucket']} | {row['rows']} | {counts['beneficial']} | "
            f"{counts['harmful']} | {counts['no_risk_change']} |"
        )
    lines.extend(
        [
            "",
            "## Beneficial defer decomposition",
            "",
            "| reason | count | percent |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in report["beneficial_defer_decomposition"]:
        lines.append(f"| {row['reason']} | {row['count']} | {row['percent']} |")
    lines.extend(
        [
            "",
            "## Recovery target purity",
            "",
            "| candidate pool | beneficial | harmful | no-risk | beneficial purity |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pool, item in report["recovery_target_purity"].items():
        counts = item["label_counts"]
        lines.append(
            f"| {pool} | {counts['beneficial']} | {counts['harmful']} | "
            f"{counts['no_risk_change']} | {item['beneficial_purity']} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            f"- Taxonomy coverage: {report['stage10_13_checks']['taxonomy_coverage_rate']}",
            f"- Strict low-risk pool passes minimum target: {report['stage10_13_checks']['strict_low_risk_pool_minimum_pass']}",
            f"- Safe recovery rule ready now: {report['claim_boundary']['safe_recovery_rule_ready']}",
            f"- Status note: {report['status_note']}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    policy = read_json(POLICY_TABLE)
    transfer = read_json(TRANSFER_REPORT)
    final_audit = read_json(FINAL_AUDIT)
    all_rows = list(policy.get("rows") or [])
    defer_rows = [row for row in all_rows if row.get("stage10_9_policy_bucket") in POLICY_DEFER_BUCKETS]
    non_accept_rows = [row for row in all_rows if row.get("stage10_9_policy_bucket") in NON_ACCEPT_POLICY_BUCKETS]

    failures: list[str] = []
    if not policy.get("ready") or len(all_rows) != 68298:
        failures.append(f"missing or incomplete Stage 10.12 policy table: {rel(POLICY_TABLE)}")
    if not transfer.get("ready"):
        failures.append(f"missing Stage 10.12 transfer report: {rel(TRANSFER_REPORT)}")
    if not final_audit.get("ready"):
        failures.append(f"missing Stage 10.12 final audit: {rel(FINAL_AUDIT)}")

    csv_rows: list[dict[str, Any]] = []
    annotated: list[dict[str, Any]] = []
    for row in defer_rows:
        bucket = taxonomy_bucket(row)
        memberships = recovery_memberships(row, bucket)
        compact = compact_row(row, bucket, memberships)
        compact["recovery_pool_memberships"] = memberships
        annotated.append(compact)
        csv_item = dict(compact)
        csv_item["recovery_pool_memberships"] = "|".join(memberships)
        csv_rows.append(csv_item)

    recovery_csv_rows = [
        {key: value for key, value in row.items() if key != "recovery_pool_memberships"}
        for row in csv_rows
        if row.get("recovery_pool_memberships")
    ]
    write_csv(TAXONOMY_TABLE, [{key: value for key, value in row.items() if key != "recovery_pool_memberships"} for row in csv_rows])
    write_csv(RECOVERY_CANDIDATES, recovery_csv_rows)

    taxonomy = table_by_bucket(annotated)
    recovery = recovery_purity(annotated)
    total_defer = len(defer_rows)
    covered = sum(item["rows"] for item in taxonomy)
    taxonomy_coverage = covered / total_defer if total_defer else 0.0
    deferred_harmful = [row for row in annotated if row["R0_label_for_audit"] == "harmful"]
    protective_harmful = [
        row
        for row in deferred_harmful
        if row["taxonomy_bucket"]
        in {"missing_evidence_defer", "hard_risk_conflict_defer", "secondary_risk_defer"}
    ]
    strict_pool = recovery["strict_low_risk_recovery_pool"]
    combined_pool = recovery["combined_recovery_pool"]

    hard_checks = {
        "source_is_stage10_12_full_transfer": bool(
            transfer.get("ready")
            and transfer.get("source_scope") == "full_68298_frozen_transfer"
            and int(transfer.get("validation_rows", 0) or 0) == 68298
        ),
        "taxonomy_assigns_every_policy_defer_row": covered == total_defer,
        "taxonomy_coverage_rate": round(taxonomy_coverage, 6),
        "defer_coverage_ge_95_percent": taxonomy_coverage >= 0.95,
        "missing_evidence_rows_preserved_as_defer": (
            sum(item["rows"] for item in taxonomy if item["bucket"] == "missing_evidence_defer")
            == int(((transfer.get("missing_evidence_handling") or {}).get("rows") or {}).get("rows", -1))
        ),
        "labels_used_for_policy_execution": False,
        "accept_rows_changed": False,
        "strict_low_risk_pool_minimum_pass": (
            strict_pool["beneficial"] >= 200 and strict_pool["harmful"] == 0
        ),
        "ideal_strict_low_risk_pool_pass": (
            strict_pool["beneficial"] >= 500 and strict_pool["harmful"] == 0
        ),
        "combined_recovery_pool_has_beneficial_signal": combined_pool["beneficial"] >= 500,
        "deferred_harmful_protective_bucket_rate": (
            round(len(protective_harmful) / len(deferred_harmful), 6) if deferred_harmful else None
        ),
    }

    report = {
        "schema_version": "calibguard.stage10_13_full_defer_taxonomy.v1",
        "ready": not failures and hard_checks["taxonomy_assigns_every_policy_defer_row"],
        "stage": "stage10_13_full_defer_taxonomy",
        "inputs": {
            "policy_table": rel(POLICY_TABLE),
            "transfer_report": rel(TRANSFER_REPORT),
            "final_audit": rel(FINAL_AUDIT),
        },
        "outputs": {
            "report": rel(REPORT),
            "taxonomy_table": rel(TAXONOMY_TABLE),
            "low_risk_recovery_candidates": rel(RECOVERY_CANDIDATES),
            "audit_markdown": rel(AUDIT_MD),
        },
        "full_rows": len(all_rows),
        "policy_defer_rows": metric(defer_rows),
        "non_accept_rows_context": metric(non_accept_rows),
        "policy_defer_bucket_counts": {
            bucket: metric([row for row in defer_rows if row.get("stage10_9_policy_bucket") == bucket])
            for bucket in POLICY_DEFER_BUCKETS
        },
        "full_defer_taxonomy": taxonomy,
        "beneficial_defer_decomposition": beneficial_decomposition(annotated),
        "recovery_target_purity": recovery,
        "stage10_13_checks": hard_checks,
        "taxonomy_priority": list(TAXONOMY_BUCKETS),
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "rule_search_or_threshold_relaxation_started": False,
            "labels_used_for_policy_execution": False,
            "taxonomy_uses_audit_labels_for_quality_like_bucket": True,
            "recovery_pool_is_candidate_only": True,
            "safe_recovery_rule_ready": bool(
                strict_pool["beneficial"] >= 200
                and strict_pool["harmful"] == 0
                and strict_pool["no_risk_change"] == 0
            ),
            "stage10_14_needed_before_any_accept_expansion": True,
        },
        "status_note": "redesign_stage10_14_recovery_evidence_before_accept_expansion",
        "failures": failures,
    }
    return report


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    AUDIT_MD.write_text(build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "policy_defer_rows": report["policy_defer_rows"],
                "full_defer_taxonomy": report["full_defer_taxonomy"],
                "recovery_target_purity": report["recovery_target_purity"],
                "stage10_13_checks": report["stage10_13_checks"],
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
