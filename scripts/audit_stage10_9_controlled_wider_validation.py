#!/usr/bin/env python3
"""Audit Stage 10.9 frozen-policy transfer on a controlled stratified slice.

The default run is a preflight over the existing ordinary-1950 feature table.
It verifies that the Stage 10.8 action taxonomy can be applied without rule
changes before a newly materialized wider slice is generated.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_6_quality_split_and_targeted_veto_probe as stage10_6  # noqa: E402
import audit_stage10_8_final_policy_table_freeze as stage10_8  # noqa: E402


DEFAULT_STAGE10_4_TABLE = ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
DEFAULT_STAGE10_8_REPORT = ROOT / "outputs" / "stage10_8_final_policy_table_freeze_report.json"
DEFAULT_REPORT = ROOT / "outputs" / "stage10_9_controlled_wider_validation_preflight_report.json"
DEFAULT_TABLE = ROOT / "outputs" / "stage10_9_controlled_wider_validation_preflight_table.json"
DEFAULT_MANIFEST = ROOT / "outputs" / "stage10_9_controlled_wider_validation_preflight_manifest.jsonl"

LABELS = ("beneficial", "harmful", "no_risk_change")
POLICY_BUCKETS = (
    "R0_safe_accept",
    "high_conf_quality_candidate",
    "quality_audit_bucket",
    "secondary_risk_defer",
    "risk_conflict_defer",
    "defer",
    "reject_diagnostic",
)
SLICE_NAMES = (
    "R0_harmful_rich_slice",
    "R0_beneficial_rich_slice",
    "R0_no_risk_rich_slice",
    "v6_like_multicam_positive_slice",
    "high_risk_tail_slice",
    "quality_like_slice",
    "secondary_risk_like_slice",
)
Predicate = Callable[[dict[str, Any]], bool]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage10-4-table", type=Path, default=DEFAULT_STAGE10_4_TABLE)
    parser.add_argument("--stage10-8-report", type=Path, default=DEFAULT_STAGE10_8_REPORT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--slice-size", type=int, default=40)
    parser.add_argument("--source-scope", default="ordinary_1950_preflight")
    return parser.parse_args()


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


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


def rlabels(row: dict[str, Any]) -> dict[str, str]:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return {key: str(labels.get(key) or "missing") for key in ("R1", "R2", "R3", "R4", "R5")}


def has_secondary_harm(row: dict[str, Any]) -> bool:
    return any(value == "harmful" for value in rlabels(row).values())


def is_quality_like(row: dict[str, Any]) -> bool:
    labels = rlabels(row)
    return label(row) == "no_risk_change" and not has_secondary_harm(row) and (
        labels.get("R1") == "beneficial" or labels.get("R5") == "beneficial"
    )


def field(row: dict[str, Any], key: str) -> float:
    for source in (
        row,
        row.get("stage10_4_feature_snapshot") or {},
        row.get("primary_evidence") or {},
    ):
        if isinstance(source, dict) and key in source:
            return num(source.get(key))
    return 0.0


def max_risk_tail(row: dict[str, Any]) -> float:
    return max(
        field(row, "front_risk_tail"),
        field(row, "max_camera_risk_tail"),
        num(row.get("max_nonfront_risk")),
        num(row.get("front_top1_risk")),
    )


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(rows)
    return {
        "rows": len(rows),
        "label_counts": counts,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
    }


def bucket_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        bucket: metric([row for row in rows if row.get("stage10_9_policy_bucket") == bucket])
        for bucket in POLICY_BUCKETS
    }


def high_conf_quality_conditions(stage10_8_report: dict[str, Any]) -> list[dict[str, Any]]:
    table = stage10_8_report.get("final_policy_table") or {}
    quality = table.get("high_conf_quality_candidate") or {}
    return list(quality.get("trigger_conditions") or [])


def frozen_policy_bucket(
    row: dict[str, Any],
    conditions: list[dict[str, Any]],
) -> tuple[str, str]:
    stage10_4_decision = str(row.get("stage10_4_decision") or row.get("decision") or "defer")
    if stage10_4_decision != "accept":
        return stage10_4_decision, "unchanged_non_accept_from_frozen_stage10_4"

    bucket, reason = stage10_6.stage10_6_bucket(row)
    if bucket == "quality_candidate":
        if conditions and all(stage10_8.passes(row, condition) for condition in conditions):
            return "high_conf_quality_candidate", "frozen_stage10_8_high_conf_quality_trigger"
        return "quality_audit_bucket", "frozen_stage10_8_quality_kept_audit_only"
    return bucket, reason


def row_score(slice_name: str, row: dict[str, Any]) -> tuple[float, str]:
    if slice_name == "R0_harmful_rich_slice":
        bonus = 10.0 if row.get("stage10_9_policy_bucket") == "risk_conflict_defer" else 0.0
        return (bonus + max_risk_tail(row), str(row.get("candidate_id") or ""))
    if slice_name == "R0_beneficial_rich_slice":
        return (field(row, "multicam_positive_v6_1") + field(row, "target_structure_support"), str(row.get("candidate_id") or ""))
    if slice_name == "R0_no_risk_rich_slice":
        return (field(row, "multicam_positive_v6_1") + max_risk_tail(row), str(row.get("candidate_id") or ""))
    if slice_name == "v6_like_multicam_positive_slice":
        return (field(row, "multicam_positive_v6_1") + 0.05 * field(row, "num_positive_cameras"), str(row.get("candidate_id") or ""))
    if slice_name == "high_risk_tail_slice":
        bonus = 10.0 if row.get("stage10_9_policy_bucket") == "risk_conflict_defer" else 0.0
        return (bonus + max_risk_tail(row), str(row.get("candidate_id") or ""))
    if slice_name == "quality_like_slice":
        return (field(row, "max_target_gain") + field(row, "target_structure_support"), str(row.get("candidate_id") or ""))
    if slice_name == "secondary_risk_like_slice":
        return (num(row.get("positive_camera_entropy")) + max_risk_tail(row), str(row.get("candidate_id") or ""))
    return (0.0, str(row.get("candidate_id") or ""))


def slice_predicates() -> dict[str, Predicate]:
    return {
        "R0_harmful_rich_slice": lambda row: label(row) == "harmful",
        "R0_beneficial_rich_slice": lambda row: label(row) == "beneficial",
        "R0_no_risk_rich_slice": lambda row: label(row) == "no_risk_change",
        "v6_like_multicam_positive_slice": lambda row: (
            str(row.get("coverage_category") or "") in {"v6_like_covered", "positive_but_R0_no_risk"}
            and (
                bool(row.get("gate_f_pass"))
                or field(row, "multicam_positive_v6_1") >= 0.30
                or field(row, "num_positive_cameras") >= 3
            )
        ),
        "high_risk_tail_slice": lambda row: (
            row.get("stage10_9_policy_bucket") == "risk_conflict_defer"
            or max_risk_tail(row) >= 0.90
            or num(row.get("front_free_space_crossing_tail")) >= 1.0
            or num(row.get("front_boundary_damage_tail")) >= 0.50
        ),
        "quality_like_slice": is_quality_like,
        "secondary_risk_like_slice": lambda row: label(row) == "no_risk_change" and has_secondary_harm(row),
    }


def select_strata(rows: list[dict[str, Any]], slice_size: int) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    predicates = slice_predicates()
    selected_by_slice: dict[str, list[dict[str, Any]]] = {}
    membership: dict[str, list[str]] = defaultdict(list)
    by_id: dict[str, dict[str, Any]] = {}

    for slice_name in SLICE_NAMES:
        matched = [row for row in rows if predicates[slice_name](row)]
        matched.sort(key=lambda row, name=slice_name: row_score(name, row), reverse=True)
        chosen = matched[: max(0, slice_size)]
        selected_by_slice[slice_name] = chosen
        for row in chosen:
            candidate_id = str(row.get("candidate_id") or "")
            if not candidate_id:
                continue
            membership[candidate_id].append(slice_name)
            by_id[candidate_id] = row

    unique_rows: list[dict[str, Any]] = []
    for candidate_id in sorted(by_id):
        row = dict(by_id[candidate_id])
        row["stage10_9_slice_memberships"] = membership[candidate_id]
        unique_rows.append(row)
    return selected_by_slice, unique_rows


def compact_manifest_row(row: dict[str, Any], source_scope: str) -> dict[str, Any]:
    return {
        "schema_version": "calibguard.stage10_9_controlled_wider_validation_manifest.v1",
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "source_scope": source_scope,
        "slice_memberships": row.get("stage10_9_slice_memberships") or [],
        "R0_label_for_audit": row.get("R0_label_for_audit"),
        "R1_R5_labels_for_audit": row.get("R1_R5_labels_for_audit"),
        "labels_used_only_for_sampling_and_final_audit": True,
        "rules_frozen_from_stage10_8": True,
    }


def build_slice_report(slice_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r0_accept = [row for row in rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"]
    high_conf = [row for row in rows if row.get("stage10_9_policy_bucket") == "high_conf_quality_candidate"]
    risk_conflict = [row for row in rows if row.get("stage10_9_policy_bucket") == "risk_conflict_defer"]
    beneficial_not_accept = [
        row for row in rows if label(row) == "beneficial" and row.get("stage10_9_policy_bucket") != "R0_safe_accept"
    ]
    return {
        "slice": slice_name,
        "selected_rows": len(rows),
        "input_label_counts": label_counts(rows),
        "policy_bucket_counts": bucket_counts(rows),
        "hard_checks": {
            "R0_safe_accept_harmful": label_counts(r0_accept)["harmful"],
            "R0_safe_accept_no_risk": label_counts(r0_accept)["no_risk_change"],
            "high_conf_quality_secondary_risk_absorbed": sum(1 for row in high_conf if has_secondary_harm(row)),
            "risk_conflict_harmful_deferred": label_counts(risk_conflict)["harmful"],
        },
        "beneficial_recall_cost": {
            "beneficial_not_R0_safe_accept": len(beneficial_not_accept),
            "beneficial_total": label_counts(rows)["beneficial"],
        },
        "labels_used_only_for_sampling_and_final_audit": True,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    stage10_4_table = read_json(args.stage10_4_table)
    stage10_8_report = read_json(args.stage10_8_report)
    rows = list(stage10_4_table.get("rows") or [])
    conditions = high_conf_quality_conditions(stage10_8_report)

    failures: list[str] = []
    if not stage10_4_table.get("ready") or not rows:
        failures.append(f"missing Stage 10.4 decision table: {rel(args.stage10_4_table)}")
    if not stage10_8_report.get("ready"):
        failures.append(f"missing Stage 10.8 policy freeze report: {rel(args.stage10_8_report)}")
    if not conditions:
        failures.append("missing frozen high-confidence quality trigger conditions")
    if args.slice_size <= 0:
        failures.append("slice-size must be positive")
    if failures:
        return {
            "schema_version": "calibguard.stage10_9_controlled_wider_validation.v1",
            "ready": False,
            "stage": "stage10_9_controlled_wider_validation",
            "failures": failures,
        }

    enriched_rows: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)
        bucket, reason = frozen_policy_bucket(new_row, conditions)
        new_row["stage10_9_policy_bucket"] = bucket
        new_row["stage10_9_policy_reason"] = reason
        new_row["stage10_9_rules_frozen_from_stage10_8"] = True
        new_row["labels_used_for_stage10_9_rule_execution"] = False
        new_row["labels_used_only_for_stage10_9_sampling_and_audit"] = True
        enriched_rows.append(new_row)

    selected_by_slice, selected_rows = select_strata(enriched_rows, args.slice_size)
    selected_ids = {str(row.get("candidate_id") or "") for row in selected_rows}
    selected_enriched_by_id = {str(row.get("candidate_id") or ""): row for row in selected_rows}
    selected_by_slice_enriched = {
        name: [selected_enriched_by_id[str(row.get("candidate_id") or "")] for row in slice_rows if str(row.get("candidate_id") or "") in selected_ids]
        for name, slice_rows in selected_by_slice.items()
    }

    manifest_rows = [compact_manifest_row(row, args.source_scope) for row in selected_rows]
    written_manifest = write_jsonl(args.manifest, manifest_rows)
    table_payload = {
        "schema_version": "calibguard.stage10_9_controlled_wider_validation_table.v1",
        "ready": True,
        "stage": "stage10_9_controlled_wider_validation",
        "source_scope": args.source_scope,
        "rules_frozen_from_stage10_8": True,
        "rows": selected_rows,
    }
    write_json(args.table, table_payload)

    slice_reports = {
        name: build_slice_report(name, slice_rows)
        for name, slice_rows in selected_by_slice_enriched.items()
    }
    overall_buckets = bucket_counts(selected_rows)
    r0_accept = [row for row in selected_rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"]
    high_conf = [row for row in selected_rows if row.get("stage10_9_policy_bucket") == "high_conf_quality_candidate"]
    risk_conflict = [row for row in selected_rows if row.get("stage10_9_policy_bucket") == "risk_conflict_defer"]
    source_is_true_wider = args.source_scope != "ordinary_1950_preflight"
    hard_checks = {
        "R0_safe_accept_harmful_zero": label_counts(r0_accept)["harmful"] == 0,
        "R0_safe_accept_no_risk_zero": label_counts(r0_accept)["no_risk_change"] == 0,
        "high_conf_quality_secondary_risk_absorbed_zero": sum(1 for row in high_conf if has_secondary_harm(row)) == 0,
        "risk_conflict_harmful_deferred": label_counts(risk_conflict)["harmful"] >= 1,
        "rules_not_changed": True,
        "source_is_controlled_wider_not_ordinary_preflight": source_is_true_wider,
    }

    ready = bool(selected_rows) and written_manifest == len(selected_rows)
    controlled_wider_complete = ready and source_is_true_wider and all(hard_checks.values())
    return {
        "schema_version": "calibguard.stage10_9_controlled_wider_validation.v1",
        "ready": ready,
        "stage": "stage10_9_controlled_wider_validation",
        "source_scope": args.source_scope,
        "inputs": {
            "stage10_4_table": rel(args.stage10_4_table),
            "stage10_8_report": rel(args.stage10_8_report),
        },
        "outputs": {
            "manifest": rel(args.manifest),
            "table": rel(args.table),
            "report": rel(args.report),
        },
        "slice_size_target": args.slice_size,
        "source_rows_available": len(rows),
        "unique_validation_rows": len(selected_rows),
        "slice_reports": slice_reports,
        "overall_policy_bucket_counts": overall_buckets,
        "overall_hard_checks": hard_checks,
        "claim_boundary": {
            "frozen_rule_transfer_preflight_ready": ready,
            "controlled_wider_validation_complete": controlled_wider_complete,
            "ordinary_1950_preflight_only": not source_is_true_wider,
            "no_rule_search_or_threshold_change": True,
            "labels_used_for_rule_execution": False,
            "labels_used_only_for_sampling_and_final_audit": True,
            "full_68298_validation_complete": False,
            "learning_started": False,
        },
        "status_note": {
            "stage": "materialize_stage10_9_new_controlled_wider_slice",
            "goal": "run the same frozen taxonomy on newly generated stratified rows beyond the ordinary-1950 feature table",
            "required_chain": [
                "sample controlled wider manifest from full Stage 5 labels and Stage 4 candidate pool",
                "generate Stage 9 v2/v3.1/v4/v5/v5.1/v5.3 prewriteback features for the selected rows",
                "generate non-front semantic cache and visibility-guided probe",
                "apply the frozen Stage 10.8 taxonomy with this script using source-scope controlled_wider_validation",
            ],
            "forbidden_in_stage10_9": [
                "threshold search",
                "new exception rules",
                "merging high-confidence quality into R0-safe accept",
                "promoting the full quality bucket online",
            ],
        },
        "failures": [],
    }


def main() -> None:
    args = parse_args()
    report = build_report(args)
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "stage": report.get("stage"),
                "source_scope": report.get("source_scope"),
                "unique_validation_rows": report.get("unique_validation_rows"),
                "overall_hard_checks": report.get("overall_hard_checks"),
                "claim_boundary": report.get("claim_boundary"),
                "outputs": report.get("outputs"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report.get("ready"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
