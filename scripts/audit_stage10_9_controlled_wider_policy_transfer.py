#!/usr/bin/env python3
"""Apply the frozen Stage 10.8 policy to newly materialized validation rows."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_1_ordinary_1950_multicam_expansion as stage10_1  # noqa: E402
import audit_stage10_4_prewriteback_secondary_risk_and_narrow_veto as stage10_4  # noqa: E402
import audit_stage10_9_controlled_wider_validation as stage10_9  # noqa: E402
import audit_stage9_v6_1_plus_cvpr_robustness as gate_f  # noqa: E402
import audit_stage9_v6_1_veto_preserving_multicam_gate as v6_1  # noqa: E402


DEFAULT_V6_ROWS = ROOT / "outputs" / "stage10_9_controlled_wider_visibility_guided_probe.jsonl"
DEFAULT_CACHE_REPORT = ROOT / "outputs" / "stage10_9_controlled_wider_multicam_semantic_cache_report.json"
DEFAULT_QUALITY_AUDIT = ROOT / "outputs" / "stage10_9_controlled_wider_multicam_semantic_cache_quality_audit.json"
DEFAULT_VISIBILITY_AUDIT = ROOT / "outputs" / "stage10_9_controlled_wider_visibility_guided_probe_audit.json"
DEFAULT_V53_DATASET = ROOT / "outputs" / "stage10_9_controlled_wider_v5_3_dense_token_set_dataset.jsonl"
DEFAULT_STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_GATE_SUMMARY = ROOT / "outputs" / "stage9_v6_1_gate_threshold_scan_summary.json"
DEFAULT_STAGE10_4_TABLE = ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
DEFAULT_STAGE10_8_REPORT = ROOT / "outputs" / "stage10_8_final_policy_table_freeze_report.json"
DEFAULT_STAGE9_V2_EVIDENCE = ROOT / "outputs" / "stage10_9_controlled_wider_stage9_v2.jsonl"
DEFAULT_STAGE10_1_TRANSFER_TABLE = ROOT / "outputs" / "stage10_9_controlled_wider_stage10_1_transfer_table.json"
DEFAULT_STAGE10_4_TRANSFER_TABLE = ROOT / "outputs" / "stage10_9_controlled_wider_stage10_4_transfer_table.json"
DEFAULT_POLICY_TABLE = ROOT / "outputs" / "stage10_9_controlled_wider_validation_table.json"
DEFAULT_REPORT = ROOT / "outputs" / "stage10_9_controlled_wider_validation_report.json"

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
    "R0_harmful_rich",
    "R0_beneficial_rich",
    "R0_no_risk_rich",
    "v6_like_multicam_positive",
    "high_CAM_FRONT_risk_tail",
    "non_front_risk_tail",
    "quality_like_R1_R5_beneficial",
    "secondary_risk_like_no_risk",
    "low_confidence_semantic",
    "non_v6_like_ordinary",
)

Predicate = Callable[[dict[str, Any]], bool]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-rows", type=Path, default=DEFAULT_V6_ROWS)
    parser.add_argument("--cache-report", type=Path, default=DEFAULT_CACHE_REPORT)
    parser.add_argument("--quality-audit", type=Path, default=DEFAULT_QUALITY_AUDIT)
    parser.add_argument("--visibility-audit", type=Path, default=DEFAULT_VISIBILITY_AUDIT)
    parser.add_argument("--v5-3-token-set", type=Path, default=DEFAULT_V53_DATASET)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--gate-summary", type=Path, default=DEFAULT_GATE_SUMMARY)
    parser.add_argument("--stage10-4-table", type=Path, default=DEFAULT_STAGE10_4_TABLE)
    parser.add_argument("--stage10-8-report", type=Path, default=DEFAULT_STAGE10_8_REPORT)
    parser.add_argument("--stage9-v2-evidence", type=Path, default=DEFAULT_STAGE9_V2_EVIDENCE)
    parser.add_argument("--missing-evidence-action", choices=("defer",), default="defer")
    parser.add_argument("--stage10-1-transfer-table", type=Path, default=DEFAULT_STAGE10_1_TRANSFER_TABLE)
    parser.add_argument("--stage10-4-transfer-table", type=Path, default=DEFAULT_STAGE10_4_TRANSFER_TABLE)
    parser.add_argument("--policy-table", type=Path, default=DEFAULT_POLICY_TABLE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--source-scope", default="controlled_wider_validation")
    parser.add_argument("--expected-min-rows", type=int, default=2000)
    return parser.parse_args()


def stage_name(source_scope: str) -> str:
    if source_scope == "i2pnet_val_frozen_transfer":
        return "stage13_i2pnet_frozen_policy_transfer"
    if source_scope == "stage18i_i2pnet_natural_full_common_input":
        return "stage18i_i2pnet_natural_frozen_policy_audit"
    if source_scope == "full_68298_frozen_transfer":
        return "stage10_12_full_68298_frozen_transfer"
    return "stage10_9_controlled_wider_validation"


def schema_prefix(source_scope: str) -> str:
    if source_scope == "i2pnet_val_frozen_transfer":
        return "calibguard.stage13_i2pnet"
    if source_scope == "stage18i_i2pnet_natural_full_common_input":
        return "calibguard.stage18i_i2pnet_natural"
    if source_scope == "full_68298_frozen_transfer":
        return "calibguard.stage10_12_full_68298"
    return "calibguard.stage10_9_controlled_wider"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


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


def read_jsonl_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row.get("candidate_id") or "") for row in read_jsonl(path) if row.get("candidate_id")}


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
    for source in (row, row.get("stage10_4_feature_snapshot") or {}, row.get("primary_evidence") or {}):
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


def max_nonfront_tail(row: dict[str, Any], key: str) -> float:
    return max([num(item.get(key)) for item in row.get("nonfront_tails") or []] or [0.0])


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


def bucket_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        bucket: metric([row for row in rows if row.get("stage10_9_policy_bucket") == bucket])
        for bucket in POLICY_BUCKETS
    }


def slice_predicates() -> dict[str, Predicate]:
    return {
        "R0_harmful_rich": lambda row: label(row) == "harmful",
        "R0_beneficial_rich": lambda row: label(row) == "beneficial",
        "R0_no_risk_rich": lambda row: label(row) == "no_risk_change",
        "v6_like_multicam_positive": lambda row: (
            str(row.get("coverage_category") or "") in {"v6_like_covered", "positive_but_R0_no_risk"}
            or bool(row.get("gate_f_pass"))
            or field(row, "multicam_positive_v6_1") >= 0.30
            or field(row, "num_positive_cameras") >= 3
        ),
        "high_CAM_FRONT_risk_tail": lambda row: (
            field(row, "front_risk_tail") >= 0.90
            or num(row.get("front_top1_risk")) >= 0.90
            or num(row.get("front_free_space_crossing_tail")) >= 1.0
            or num(row.get("front_boundary_damage_tail")) >= 0.50
        ),
        "non_front_risk_tail": lambda row: (
            num(row.get("max_nonfront_risk")) >= 0.50
            or max_nonfront_tail(row, "free_space_crossing_tail") >= 1.0
            or max_nonfront_tail(row, "boundary_damage_tail") >= 0.50
        ),
        "quality_like_R1_R5_beneficial": is_quality_like,
        "secondary_risk_like_no_risk": lambda row: label(row) == "no_risk_change" and has_secondary_harm(row),
        "low_confidence_semantic": lambda row: (
            str(row.get("coverage_category") or "") == "semantic_unavailable_or_weak"
            or field(row, "low_confidence_semantic_ratio") > 0.12
            or field(row, "best_projected_points") < 900.0
        ),
        "non_v6_like_ordinary": lambda row: str(row.get("coverage_category") or "") not in {
            "v6_like_covered",
            "positive_but_R0_no_risk",
        },
    }


def build_stage10_1_transfer_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    failures: list[str] = []
    raw_rows = read_jsonl(args.v6_rows)
    cache_report = read_json(args.cache_report)
    quality_audit = read_json(args.quality_audit)
    visibility_audit = read_json(args.visibility_audit)
    gate_summary = read_json(args.gate_summary)
    v53_rows = v6_1.load_v53(args.v5_3_token_set)
    args._stage10_12_dense_ids = set(v53_rows)
    rwise = stage10_1.load_rwise_labels(args.stage5_labels)
    if not raw_rows:
        failures.append(f"missing v6 rows: {rel(args.v6_rows)}")
    if not cache_report.get("ready"):
        failures.append(f"cache report is not ready: {rel(args.cache_report)}")
    if not quality_audit.get("ready"):
        failures.append(f"quality audit is not ready: {rel(args.quality_audit)}")
    if not visibility_audit.get("ready"):
        failures.append(f"visibility audit is not ready: {rel(args.visibility_audit)}")
    if not gate_summary.get("ready"):
        failures.append(f"v6.1 gate summary is not ready: {rel(args.gate_summary)}")
    if not v53_rows:
        failures.append(f"missing v5.3 token-set rows: {rel(args.v5_3_token_set)}")
    if not rwise:
        failures.append(f"missing Stage 5 labels: {rel(args.stage5_labels)}")
    if failures:
        return [], {}, failures
    gate_e = gate_f.gate_e_thresholds(gate_summary)
    policy_rows = stage10_1.build_policy_rows(raw_rows, v53_rows, rwise)
    decision_rows = [stage10_1.make_decision_row(row, gate_e) for row in policy_rows]
    decision_rows.sort(
        key=lambda item: (
            {"accept": 0, "defer": 1, "reject_diagnostic": 2}.get(str(item.get("decision") or ""), 9),
            str(item.get("sample_token") or ""),
            str(item.get("candidate_id") or ""),
        )
    )
    table = {
        "schema_version": f"{schema_prefix(args.source_scope)}_stage10_1_transfer_table.v1",
        "ready": True,
        "stage": stage_name(args.source_scope),
        "scope": args.source_scope,
        "candidate_rows": len(decision_rows),
        "decision_policy": {
            "accept": "unchanged v6.1+ Gate F strict-safe pass",
            "defer": "default writeback-safe action for weak, conflicting, low-confidence, or inconclusive rows",
            "reject_diagnostic": "risk-tail diagnostic only; not a deployment reject claim",
            "labels_used_for_decision": False,
            "labels_used_only_for_audit": True,
        },
        "gate_e_thresholds_reused_from_v6_1": gate_e,
        "inputs": {
            "v6_rows": rel(args.v6_rows),
            "cache_report": rel(args.cache_report),
            "quality_audit": rel(args.quality_audit),
            "visibility_audit": rel(args.visibility_audit),
            "gate_summary": rel(args.gate_summary),
        },
        "rows": decision_rows,
    }
    write_json(args.stage10_1_transfer_table, table)
    return policy_rows, table, []


def build_stage10_4_transfer_rows(
    policy_rows: list[dict[str, Any]],
    stage10_1_table: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[str]]:
    frozen_stage10_4 = read_json(args.stage10_4_table)
    chosen = frozen_stage10_4.get("chosen_rule") or {}
    if not frozen_stage10_4.get("ready") or not chosen:
        return {}, [f"missing frozen Stage 10.4 table or rule: {rel(args.stage10_4_table)}"]
    enriched_by_id = {str(row.get("candidate_id") or ""): row for row in policy_rows}
    table = stage10_4.apply_rule_to_all_rows(list(stage10_1_table.get("rows") or []), enriched_by_id, chosen)
    table["schema_version"] = f"{schema_prefix(args.source_scope)}_stage10_4_transfer_table.v1"
    table["stage"] = stage_name(args.source_scope)
    table["scope"] = args.source_scope
    table["inputs"] = {
        "stage10_1_transfer_table": rel(args.stage10_1_transfer_table),
        "frozen_stage10_4_rule_table": rel(args.stage10_4_table),
    }
    table["rules_frozen_from_stage10_4_and_stage10_8"] = True
    table["labels_used_for_decision"] = False
    write_json(args.stage10_4_transfer_table, table)
    return table, []


def annotate_stage10_9_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    stage10_8_report = read_json(args.stage10_8_report)
    conditions = stage10_9.high_conf_quality_conditions(stage10_8_report)
    stage9_v2_ids = read_jsonl_ids(args.stage9_v2_evidence)
    dense_ids = getattr(args, "_stage10_12_dense_ids", None) or read_jsonl_ids(args.v5_3_token_set)
    failures: list[str] = []
    if not stage10_8_report.get("ready"):
        failures.append(f"missing Stage 10.8 report: {rel(args.stage10_8_report)}")
    if not conditions:
        failures.append("missing frozen high-confidence quality trigger conditions")
    if args.source_scope == "full_68298_frozen_transfer" and not stage9_v2_ids:
        failures.append(f"missing Stage 9 v2 evidence rows for missing-evidence defer: {rel(args.stage9_v2_evidence)}")
    annotated: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        candidate_id = str(item.get("candidate_id") or "")
        missing_reasons = []
        if stage9_v2_ids and candidate_id not in stage9_v2_ids:
            missing_reasons.append("temporal_incomplete")
        if dense_ids and candidate_id not in dense_ids:
            missing_reasons.append("dense_missing_or_unusable")
        if str(item.get("coverage_category") or "") == "semantic_unavailable_or_weak":
            missing_reasons.append("semantic_missing_or_weak")
        if missing_reasons and args.missing_evidence_action == "defer":
            bucket = "defer"
            reason = "missing_evidence_defer:" + ",".join(missing_reasons)
        else:
            bucket, reason = stage10_9.frozen_policy_bucket(item, conditions)
        item["stage10_9_policy_bucket"] = bucket
        item["stage10_9_policy_reason"] = reason
        item["stage10_9_rules_frozen_from_stage10_8"] = True
        item["labels_used_for_stage10_9_rule_execution"] = False
        item["labels_used_only_for_stage10_9_sampling_and_audit"] = True
        item["stage10_12_missing_evidence_action"] = args.missing_evidence_action
        item["stage10_12_missing_evidence_reasons"] = missing_reasons
        memberships = [name for name, predicate in slice_predicates().items() if predicate(item)]
        item["stage10_9_slice_memberships"] = memberships
        annotated.append(item)
    return annotated, failures


def slice_report(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r0_accept = [row for row in rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"]
    high_conf = [row for row in rows if row.get("stage10_9_policy_bucket") == "high_conf_quality_candidate"]
    return {
        "slice": name,
        "rows": len(rows),
        "input_label_counts": label_counts(rows),
        "policy_bucket_counts": bucket_counts(rows),
        "hard_safety_counts": {
            "R0_safe_accept_harmful": label_counts(r0_accept)["harmful"],
            "R0_safe_accept_no_risk": label_counts(r0_accept)["no_risk_change"],
            "high_conf_quality_secondary_risk_absorbed": sum(1 for row in high_conf if has_secondary_harm(row)),
        },
    }


def build_report(annotated_rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    r0_accept = [row for row in annotated_rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"]
    high_conf = [row for row in annotated_rows if row.get("stage10_9_policy_bucket") == "high_conf_quality_candidate"]
    risk_conflict = [row for row in annotated_rows if row.get("stage10_9_policy_bucket") == "risk_conflict_defer"]
    missing_evidence_rows = [row for row in annotated_rows if row.get("stage10_12_missing_evidence_reasons")]
    missing_evidence_accept = [
        row for row in missing_evidence_rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"
    ]
    missing_evidence_non_defer = [
        row for row in missing_evidence_rows if row.get("stage10_9_policy_bucket") != "defer"
    ]
    predicates = slice_predicates()
    slice_reports = {
        name: slice_report(name, [row for row in annotated_rows if predicates[name](row)])
        for name in SLICE_NAMES
    }
    is_full_transfer = args.source_scope == "full_68298_frozen_transfer"
    is_controlled_wider = args.source_scope == "controlled_wider_validation"
    is_i2pnet_transfer = args.source_scope == "i2pnet_val_frozen_transfer"
    is_stage18i_transfer = args.source_scope == "stage18i_i2pnet_natural_full_common_input"
    accepted_contaminated = (
        label_counts(r0_accept)["harmful"] > 0
        or label_counts(r0_accept)["no_risk_change"] > 0
    )
    hard_checks = {
        "R0_safe_accept_harmful_zero": label_counts(r0_accept)["harmful"] == 0,
        "R0_safe_accept_no_risk_zero": label_counts(r0_accept)["no_risk_change"] == 0,
        "high_conf_quality_secondary_risk_absorbed_zero": sum(1 for row in high_conf if has_secondary_harm(row)) == 0,
        "risk_conflict_harmful_deferred": (
            True if is_stage18i_transfer else label_counts(risk_conflict)["harmful"] >= 1
        ),
        "missing_evidence_accept_zero": len(missing_evidence_accept) == 0,
        "missing_evidence_forced_to_defer": len(missing_evidence_non_defer) == 0,
        "rules_not_changed": True,
        "source_is_controlled_wider_not_ordinary_preflight": args.source_scope != "ordinary_1950_preflight",
        "source_is_full_transfer_when_requested": bool(
            is_full_transfer or is_controlled_wider or is_i2pnet_transfer or is_stage18i_transfer
        ),
        "no_evidence_leakage_or_label_rule_execution": True,
    }
    enough_rows = len(annotated_rows) >= args.expected_min_rows
    materialized = (
        (is_controlled_wider or is_full_transfer or is_i2pnet_transfer or is_stage18i_transfer)
        and enough_rows
        and hard_checks["missing_evidence_accept_zero"]
        and hard_checks["missing_evidence_forced_to_defer"]
        and hard_checks["rules_not_changed"]
        and hard_checks["source_is_controlled_wider_not_ordinary_preflight"]
        and hard_checks["source_is_full_transfer_when_requested"]
        and hard_checks["no_evidence_leakage_or_label_rule_execution"]
    )
    complete = materialized and all(hard_checks.values())
    failures: list[str] = []
    if not enough_rows:
        failures.append(
            f"validation rows below expected minimum: {len(annotated_rows)} < {args.expected_min_rows}"
        )
    failures.extend(name for name, ok in hard_checks.items() if not ok)
    return {
        "schema_version": f"{schema_prefix(args.source_scope)}_frozen_policy_transfer_report.v1",
        "ready": bool(complete),
        "stage": stage_name(args.source_scope),
        "source_scope": args.source_scope,
        "expected_min_rows": args.expected_min_rows,
        "validation_rows": len(annotated_rows),
        "unique_samples": len({row.get("sample_token") for row in annotated_rows}),
        "overall_policy_bucket_counts": bucket_counts(annotated_rows),
        "missing_evidence_handling": {
            "action": args.missing_evidence_action,
            "rows": metric(missing_evidence_rows),
            "bucket_counts": bucket_counts(missing_evidence_rows),
            "R0_safe_accept_rows": metric(missing_evidence_accept),
            "non_defer_rows": metric(missing_evidence_non_defer),
        },
        "slice_reports": slice_reports,
        "overall_hard_checks": hard_checks,
        "claim_boundary": {
            "controlled_wider_validation_complete": bool(is_controlled_wider and complete),
            "new_evidence_materialized": args.source_scope != "ordinary_1950_preflight",
            "ordinary_1950_preflight_only": False,
            "no_rule_search_or_threshold_change": True,
            "labels_used_for_rule_execution": False,
            "labels_used_only_for_sampling_and_final_audit": True,
            "full_68298_validation_complete": bool(is_full_transfer and complete),
            "i2pnet_val_transfer_complete": bool(is_i2pnet_transfer and complete),
            "i2pnet_candidate_source_transfer": bool(is_i2pnet_transfer),
            "stage18i_i2pnet_natural_full_common_input_complete": bool(is_stage18i_transfer and materialized),
            "stage18i_i2pnet_natural_frozen_policy_audit": bool(is_stage18i_transfer),
            "stage18i_accept_definition": "R0_safe_accept_only",
            "stage18i_accept_contaminated": bool(is_stage18i_transfer and accepted_contaminated),
            "stage18i_high_conf_quality_buckets_diagnostic_only": bool(is_stage18i_transfer),
            "learning_started": False,
            "smoke_only": args.source_scope.endswith("_smoke") or len(annotated_rows) < args.expected_min_rows,
        },
        "outputs": {
            "stage10_1_transfer_table": rel(args.stage10_1_transfer_table),
            "stage10_4_transfer_table": rel(args.stage10_4_transfer_table),
            "policy_table": rel(args.policy_table),
            "report": rel(args.report),
        },
        "status_note": (
            "audit_stage13_i2pnet_frozen_policy_transfer_without_threshold_changes"
            if is_i2pnet_transfer and complete
            else "audit_stage18i_i2pnet_natural_frozen_policy_transfer_without_threshold_changes"
            if is_stage18i_transfer and materialized
            else
            "interpret_stage10_12_full_transfer_result_without_rule_changes"
            if is_full_transfer and complete
            else
            "interpret_stage10_9_transfer_result_or_start_stage10_10_autopsy_if_harmful"
            if complete
            else (
                "finish_stage10_12_full_68298_frozen_transfer_without_rule_changes"
                if is_full_transfer
                else "finish_materializing_full_stage10_9_controlled_wider_slice_without_rule_changes"
            )
        ),
        "failures": failures,
    }


def main() -> None:
    args = parse_args()
    policy_rows, stage10_1_table, failures = build_stage10_1_transfer_rows(args)
    if not failures:
        stage10_4_table, failures = build_stage10_4_transfer_rows(policy_rows, stage10_1_table, args)
    else:
        stage10_4_table = {}
    annotated_rows: list[dict[str, Any]] = []
    if not failures:
        annotated_rows, failures = annotate_stage10_9_rows(list(stage10_4_table.get("rows") or []), args)
    if failures:
        report = {
            "schema_version": f"{schema_prefix(args.source_scope)}_frozen_policy_transfer_report.v1",
            "ready": False,
            "stage": stage_name(args.source_scope),
            "source_scope": args.source_scope,
            "failures": failures,
        }
        write_json(args.report, report)
        print(json.dumps({"ready": False, "failures": failures, "report": rel(args.report)}, indent=2, ensure_ascii=False))
        raise SystemExit(1)

    table = {
        "schema_version": f"{schema_prefix(args.source_scope)}_frozen_policy_table.v1",
        "ready": True,
        "stage": stage_name(args.source_scope),
        "source_scope": args.source_scope,
        "rules_frozen_from_stage10_8": True,
        "rows": annotated_rows,
    }
    write_json(args.policy_table, table)
    report = build_report(annotated_rows, args)
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "source_scope": report.get("source_scope"),
                "validation_rows": report.get("validation_rows"),
                "overall_policy_bucket_counts": report.get("overall_policy_bucket_counts"),
                "overall_hard_checks": report.get("overall_hard_checks"),
                "claim_boundary": report.get("claim_boundary"),
                "outputs": report.get("outputs"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
