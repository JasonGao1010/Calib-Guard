#!/usr/bin/env python3
"""Audit Stage 13 I2PNet frozen-policy transfer readiness and outcome."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
DEFAULT_MANIFEST = OUTPUTS / "nuscenes_i2pnet_direct_metric_harm_manifest.jsonl"
DEFAULT_RESULTS = OUTPUTS / "i2pnet_bevfusion_metric_harm_10sweep.jsonl"
DEFAULT_STAGE5_LABELS = OUTPUTS / "i2pnet_stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_POLICY_TABLE = OUTPUTS / "stage13_i2pnet_frozen_policy_table.json"
DEFAULT_RAW_TRANSFER_REPORT = OUTPUTS / "stage13_i2pnet_policy_transfer_raw_report.json"
DEFAULT_V6_QUALITY = OUTPUTS / "stage13_i2pnet_multicam_semantic_cache_quality_audit.json"
DEFAULT_V5_3_REPORT = OUTPUTS / "stage13_i2pnet_v5_3_dense_token_set_dataset_report.json"
DEFAULT_REPORT = OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"
DEFAULT_TABLE = OUTPUTS / "stage13_i2pnet_policy_bucket_table.csv"
DEFAULT_AUDIT_MD = OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_audit.md"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path) or [])


def load_policy_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if path.suffix == ".jsonl":
        return load_jsonl(path)
    payload = read_json(path)
    rows = payload.get("rows") if isinstance(payload, dict) else None
    return rows if isinstance(rows, list) else []


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"bucket": "missing", "rows": 0, "beneficial": 0, "harmful": 0, "no_risk_change": 0}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_of(row: dict[str, Any]) -> str:
    for key in ("stage5_primary_effect_label", "semantic_effect_label", "R0_label_for_audit"):
        value = row.get(key)
        if value:
            return str(value)
    labels = row.get("risk_optimal_labels") or {}
    r0 = labels.get("R0_nuscenes_match_uniform") or {}
    if r0.get("label"):
        return str(r0["label"])
    return "missing"


def bucket_of(row: dict[str, Any]) -> str:
    for key in ("stage10_9_policy_bucket", "policy_bucket", "bucket", "decision"):
        value = row.get(key)
        if value:
            return str(value)
    return "missing"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--policy-table", type=Path, default=DEFAULT_POLICY_TABLE)
    parser.add_argument("--raw-transfer-report", type=Path, default=DEFAULT_RAW_TRANSFER_REPORT)
    parser.add_argument("--v6-quality", type=Path, default=DEFAULT_V6_QUALITY)
    parser.add_argument("--v5-3-report", type=Path, default=DEFAULT_V5_3_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--audit-md", type=Path, default=DEFAULT_AUDIT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidates = load_jsonl(args.candidates)
    manifest = load_jsonl(args.manifest)
    metric_results = load_jsonl(args.results)
    labels = load_jsonl(args.stage5_labels)
    policy_rows = load_policy_rows(args.policy_table)
    raw_transfer = read_json(args.raw_transfer_report)
    v6_quality = read_json(args.v6_quality)
    v5_3_report = read_json(args.v5_3_report)

    candidate_ids = [str(row.get("candidate_id") or "") for row in candidates]
    duplicate_candidates = len(candidate_ids) - len(set(candidate_ids))
    manifest_ids = {str(row.get("candidate_id") or "") for row in manifest}
    result_ids = {str(row.get("candidate_id") or "") for row in metric_results}
    label_by_id = {str(row.get("candidate_id") or ""): label_of(row) for row in labels}

    label_counts = Counter(label_by_id.values())
    bucket_counts: dict[str, Counter[str]] = {}
    for row in policy_rows:
        bucket = bucket_of(row)
        candidate_id = str(row.get("candidate_id") or "")
        label = (
            str(row.get("R0_label_for_audit") or "")
            or label_by_id.get(candidate_id)
            or "missing"
        )
        bucket_counts.setdefault(bucket, Counter())
        bucket_counts[bucket][label] += 1

    table_rows: list[dict[str, Any]] = []
    for bucket, counts in sorted(bucket_counts.items()):
        table_rows.append(
            {
                "bucket": bucket,
                "rows": sum(counts.values()),
                "beneficial": counts.get("beneficial", 0),
                "harmful": counts.get("harmful", 0),
                "no_risk_change": counts.get("no_risk_change", 0),
                "missing": counts.get("missing", 0),
            }
        )
    write_csv(args.table, table_rows)

    accept_counts = Counter()
    for row in table_rows:
        bucket = str(row["bucket"])
        if bucket in {"R0_safe_accept", "accept"}:
            accept_counts["beneficial"] += int(row["beneficial"])
            accept_counts["harmful"] += int(row["harmful"])
            accept_counts["no_risk_change"] += int(row["no_risk_change"])
            accept_counts["missing"] += int(row.get("missing", 0) or 0)

    expected_rows = 6019
    candidate_ready = len(candidates) == expected_rows and duplicate_candidates == 0
    manifest_ready = len(manifest) == expected_rows and len(manifest_ids) == expected_rows
    metric_results_ready = len(metric_results) == expected_rows and len(result_ids) == expected_rows
    effect_labels_ready = len(labels) == expected_rows and len(label_by_id) == expected_rows
    policy_table_ready = len(policy_rows) == expected_rows
    materialized = (
        candidate_ready
        and manifest_ready
        and metric_results_ready
        and effect_labels_ready
        and policy_table_ready
    )

    blockers: list[str] = []
    if not candidate_ready:
        blockers.append("i2pnet_candidate_cache_not_ready")
    if not manifest_ready:
        blockers.append("i2pnet_metric_manifest_not_ready")
    if not metric_results_ready:
        blockers.append("i2pnet_bevfusion_metric_harm_rows_not_ready")
    if not effect_labels_ready:
        blockers.append("i2pnet_stage5_style_effect_labels_not_ready")
    if not policy_table_ready:
        blockers.append("i2pnet_frozen_policy_table_not_ready")
    raw_transfer_attempted = bool(raw_transfer)
    raw_transfer_ready = bool(raw_transfer.get("ready"))
    raw_transfer_failures = list(raw_transfer.get("failures") or [])
    v6_quality_ready = bool(v6_quality.get("ready")) if v6_quality else False
    dense_rows = int(v5_3_report.get("rows_written", 0) or 0) if v5_3_report else 0
    dense_failures = list(v5_3_report.get("failures") or [])
    dense_partial = bool(v5_3_report) and dense_rows < expected_rows
    if raw_transfer_attempted and not raw_transfer_ready:
        blockers.append("i2pnet_frozen_policy_execution_preconditions_not_ready")
    if v6_quality and not v6_quality_ready:
        blockers.append("i2pnet_multicam_prewriteback_quality_not_ready")
    if dense_partial:
        blockers.append("i2pnet_dense_token_overlap_partial")

    contamination = {
        "accept_beneficial": int(accept_counts.get("beneficial", 0)),
        "accept_harmful": int(accept_counts.get("harmful", 0)),
        "accept_no_risk_change": int(accept_counts.get("no_risk_change", 0)),
        "accept_missing_label": int(accept_counts.get("missing", 0)),
    }
    negative_transfer = materialized and (
        contamination["accept_harmful"] > 0
        or contamination["accept_no_risk_change"] > 0
        or contamination["accept_missing_label"] > 0
    )
    cross_source_supported = (
        materialized
        and not negative_transfer
        and contamination["accept_beneficial"] > 0
    )
    if not metric_results_ready or not effect_labels_ready:
        transfer_status = "blocked_before_full_effect_labels"
    elif not policy_table_ready and raw_transfer_attempted and not raw_transfer_ready:
        transfer_status = "blocked_before_frozen_policy_transfer_due_evidence_quality"
    elif not policy_table_ready:
        transfer_status = "blocked_before_frozen_policy_transfer"
    elif negative_transfer:
        transfer_status = "ready_negative_transfer"
    elif cross_source_supported:
        transfer_status = "ready_supported"
    else:
        transfer_status = "ready_zero_clean_accepts"

    if not metric_results_ready or not effect_labels_ready:
        research_judgment = (
            "I2PNet candidate-source transfer is not yet a paper claim because the "
            "I2PNet-specific BEVFusion metric-harm results and Stage5-style effect labels "
            "are not fully materialized."
        )
        status_note = "materialize_i2pnet_bevfusion_effect_labels_then_execute_frozen_policy_transfer"
    elif not policy_table_ready and raw_transfer_attempted and not raw_transfer_ready:
        research_judgment = (
            "I2PNet BEVFusion metric-harm results and Stage5-style effect labels are materialized, "
            "and Stage 13 attempted the frozen-policy transfer, but the writeback-pre evidence "
            "quality gates failed before a valid policy table could be materialized."
        )
        status_note = "diagnose_i2pnet_candidate_convention_or_record_cross_source_transfer_blocker"
    elif not policy_table_ready:
        research_judgment = (
            "I2PNet BEVFusion metric-harm results and Stage5-style effect labels are "
            "materialized at 6,019 rows, but the frozen-policy transfer table is still missing."
        )
        status_note = "execute_i2pnet_frozen_policy_transfer_without_threshold_changes"
    elif negative_transfer:
        research_judgment = (
            "I2PNet frozen-policy transfer is materialized, but accept contamination turns "
            "it into negative transfer evidence."
        )
        status_note = "synthesize_stage13_generalization_addendum_as_negative_transfer"
    else:
        research_judgment = (
            "I2PNet frozen-policy transfer is materialized without observed accept contamination."
        )
        status_note = "synthesize_stage13_generalization_addendum"

    report = {
        "schema_version": "calibguard.stage13_i2pnet_frozen_policy_transfer.v1",
        "ready": materialized,
        "audit_ready": True,
        "stage": "stage13_i2pnet_frozen_policy_transfer",
        "inputs": {
            "candidates": str(args.candidates),
            "manifest": rel(args.manifest),
            "results": rel(args.results),
            "stage5_labels": rel(args.stage5_labels),
            "policy_table": rel(args.policy_table),
            "raw_transfer_report": rel(args.raw_transfer_report),
            "v6_quality": rel(args.v6_quality),
            "v5_3_report": rel(args.v5_3_report),
        },
        "outputs": {
            "report": rel(args.output),
            "policy_bucket_table": rel(args.table),
            "audit_md": rel(args.audit_md),
        },
        "candidate_rows": len(candidates),
        "manifest_rows": len(manifest),
        "metric_harm_rows": len(metric_results),
        "effect_label_rows": len(labels),
        "policy_transfer_rows": len(policy_rows),
        "raw_transfer_attempted": raw_transfer_attempted,
        "raw_transfer_ready": raw_transfer_ready,
        "raw_transfer_failures": raw_transfer_failures,
        "v6_quality_ready": v6_quality_ready,
        "v6_quality_failures": list(v6_quality.get("failures") or []) if v6_quality else [],
        "dense_token_rows": dense_rows,
        "dense_token_failures_sample": dense_failures[:12],
        "duplicate_candidate_ids": duplicate_candidates,
        "candidate_ids_missing_from_manifest": max(0, len(set(candidate_ids) - manifest_ids)),
        "candidate_ids_missing_from_results": max(0, len(set(candidate_ids) - result_ids)),
        "effect_label_counts": dict(label_counts),
        "policy_bucket_counts": {
            bucket: {
                "rows": sum(counts.values()),
                "label_counts": dict(counts),
                "beneficial": counts.get("beneficial", 0),
                "harmful": counts.get("harmful", 0),
                "no_risk_change": counts.get("no_risk_change", 0),
            }
            for bucket, counts in sorted(bucket_counts.items())
        },
        "harmful_no_risk_contamination": contamination,
        "transfer_status": transfer_status,
        "stage13_checks": {
            "candidate_rows_6019": candidate_ready,
            "manifest_rows_6019": manifest_ready,
            "metric_harm_rows_6019": metric_results_ready,
            "effect_label_rows_6019": effect_labels_ready,
            "policy_transfer_rows_6019": policy_table_ready,
            "raw_transfer_attempted": raw_transfer_attempted,
            "raw_transfer_preconditions_ready": raw_transfer_ready,
            "multicam_prewriteback_quality_ready": v6_quality_ready,
            "dense_token_rows_6019": dense_rows == expected_rows,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
            "negative_transfer_if_accept_contaminated": negative_transfer,
        },
        "claim_boundary": {
            "cross_source_transfer_supported": cross_source_supported,
            "negative_transfer": negative_transfer,
            "blocked_result_must_not_be_claimed_as_generalization": not cross_source_supported,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
            "stage5_labels_are_evaluation_only": True,
            "main_bevcalib_stage5_labels_not_overwritten": True,
            "prewriteback_evidence_quality_must_hold_before_transfer_claim": True,
        },
        "research_judgment": research_judgment,
        "status_note": status_note,
        "blockers": blockers,
    }
    write_json(args.output, report)

    args.audit_md.parent.mkdir(parents=True, exist_ok=True)
    args.audit_md.write_text(
        "\n".join(
            [
                "# Stage 13 I2PNet frozen-policy transfer audit",
                "",
                "## Result",
                "",
                f"- Candidate rows: {len(candidates)} / {expected_rows}.",
                f"- BEVFusion metric-harm rows: {len(metric_results)} / {expected_rows}.",
                f"- Stage5-style effect-label rows: {len(labels)} / {expected_rows}.",
                f"- Frozen-policy transfer rows: {len(policy_rows)} / {expected_rows}.",
                f"- Transfer status: {transfer_status}.",
                f"- Raw transfer attempted: {raw_transfer_attempted}.",
                f"- Raw transfer ready: {raw_transfer_ready}.",
                f"- Multicam prewriteback quality ready: {v6_quality_ready}.",
                f"- Dense token rows: {dense_rows} / {expected_rows}.",
                "",
                "## Boundary",
                "",
                "- The frozen policy is not changed.",
                "- Labels are evaluation-only and are not writeback-time inputs.",
                "- If the accept bucket contains harmful or no-risk rows, report negative transfer rather than changing thresholds.",
                "- If writeback-pre evidence quality fails before policy execution, report a blocked transfer rather than forcing a table.",
                "",
                "## Blockers",
                "",
                *(f"- {item}" for item in blockers),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ready": materialized,
                "audit_ready": True,
                "transfer_status": transfer_status,
                "blockers": blockers,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
