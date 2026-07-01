#!/usr/bin/env python3
"""Audit Stage18I I2PNet-natural frozen-policy transfer outputs.

Stage18I is a frozen-policy audit: it reads the Stage10 CalibGuard-Rule
transfer table materialized on the Stage18H I2PNet-natural rank0 pool and
joins it with Stage18H offline labels. It does not execute a policy, tune
thresholds, or merge any accept into the Stage10 main table.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

TARGET_ROWS = 34149
ACCEPT_BUCKET = "R0_safe_accept"
LABELS = ("beneficial", "harmful", "no_risk_change")

DEFAULT_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
DEFAULT_RAW_REPORT = OUTPUTS / "stage18i_i2pnet_natural_policy_transfer_raw_report.json"
DEFAULT_STAGE5_LABELS = OUTPUTS / "stage18i_i2pnet_natural_stage5_labels.jsonl"
DEFAULT_STAGE9_V2 = OUTPUTS / "stage18i_i2pnet_natural_stage9_v2.jsonl"
DEFAULT_V5_3 = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset.jsonl"
DEFAULT_V6_ROWS = OUTPUTS / "stage18i_i2pnet_natural_multicam_semantic_cache.jsonl"
DEFAULT_VISIBILITY_ROWS = OUTPUTS / "stage18i_i2pnet_natural_visibility_guided_probe.jsonl"

STAGE18H_REPORT = OUTPUTS / "stage18h_i2pnet_natural_effect_label_report.json"
STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE18H_COMPATIBLE = OUTPUTS / "stage18h_i2pnet_natural_compatible_subset_diagnostic.csv"
STAGE18H_MAGNITUDE_BINS = OUTPUTS / "stage18h_i2pnet_natural_magnitude_bins.csv"
STAGE18F_COMPATIBLE = OUTPUTS / "stage18f_i2pnet_natural_compatible_subset_manifest.csv"
STAGE10_20_REPORT = OUTPUTS / "stage10_20_accepted_update_nontriviality_report.json"

DEFAULT_FROZEN_AUDIT = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_audit.csv"
DEFAULT_BUCKETS = OUTPUTS / "stage18i_i2pnet_natural_bucket_composition.csv"
DEFAULT_SHIFT = OUTPUTS / "stage18i_i2pnet_natural_magnitude_evidence_shift.csv"
DEFAULT_COMPATIBLE = OUTPUTS / "stage18i_i2pnet_natural_compatible_diagnostic.csv"
DEFAULT_REPORT = OUTPUTS / "stage18i_i2pnet_natural_transfer_report.json"
DEFAULT_AUDIT_MD = OUTPUTS / "stage18i_i2pnet_natural_transfer_audit.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-table", type=Path, default=DEFAULT_POLICY_TABLE)
    parser.add_argument("--raw-report", type=Path, default=DEFAULT_RAW_REPORT)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--stage9-v2", type=Path, default=DEFAULT_STAGE9_V2)
    parser.add_argument("--v5-3-token-set", type=Path, default=DEFAULT_V5_3)
    parser.add_argument("--v6-rows", type=Path, default=DEFAULT_V6_ROWS)
    parser.add_argument("--visibility-rows", type=Path, default=DEFAULT_VISIBILITY_ROWS)
    parser.add_argument("--expected-rows", type=int, default=TARGET_ROWS)
    parser.add_argument("--frozen-audit", type=Path, default=DEFAULT_FROZEN_AUDIT)
    parser.add_argument("--bucket-composition", type=Path, default=DEFAULT_BUCKETS)
    parser.add_argument("--magnitude-evidence-shift", type=Path, default=DEFAULT_SHIFT)
    parser.add_argument("--compatible-diagnostic", type=Path, default=DEFAULT_COMPATIBLE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--audit-md", type=Path, default=DEFAULT_AUDIT_MD)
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


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def normalize_label(value: Any) -> str:
    label = str(value or "")
    if label in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return label if label in LABELS else "missing"


def metric(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(normalize_label(row.get("R0_label_for_audit") or row.get("stage18h_primary_effect_label")) for row in rows)
    return {
        "rows": len(rows),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "missing": int(counts.get("missing", 0)),
    }


def metric_for_ids(ids: set[str], label_by_id: dict[str, str]) -> dict[str, int]:
    counts = Counter(label_by_id.get(candidate_id, "missing") for candidate_id in ids)
    return {
        "rows": len(ids),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "missing": int(counts.get("missing", 0)),
    }


def policy_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows = payload.get("rows") if isinstance(payload, dict) else None
    return rows if isinstance(rows, list) else []


def stage18h_label_map() -> dict[str, str]:
    labels: dict[str, str] = {}
    for row in read_csv(STAGE18H_LABELS):
        candidate_id = str(row.get("candidate_id") or "")
        label = normalize_label(row.get("stage18h_primary_effect_label") or row.get("semantic_effect_label"))
        if candidate_id:
            labels[candidate_id] = label
    return labels


def load_compatible_ids() -> tuple[set[str], int]:
    native_ids = {str(row.get("candidate_id") or "") for row in read_csv(STAGE18F_COMPATIBLE) if row.get("candidate_id")}
    return native_ids, len(native_ids)


def bucket_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("stage10_9_policy_bucket") or "missing"), []).append(row)
    out: list[dict[str, Any]] = []
    for bucket in sorted(grouped):
        values = grouped[bucket]
        counts = metric(values)
        out.append(
            {
                "bucket": bucket,
                "count": counts["rows"],
                "beneficial": counts["beneficial"],
                "harmful": counts["harmful"],
                "no_risk_change": counts["no_risk_change"],
                "missing": counts["missing"],
                "accepted_for_stage18i": bucket == ACCEPT_BUCKET,
                "use": "primary_accept_region" if bucket == ACCEPT_BUCKET else "diagnostic_or_defer",
            }
        )
    return out


def direct_writeback_counts() -> dict[str, int]:
    stage18h = read_json(STAGE18H_REPORT)
    counts = stage18h.get("primary_effect_label_counts") or {}
    return {
        "rows": int(stage18h.get("effect_label_rows", 0) or 0),
        "beneficial": int(counts.get("beneficial", 0) or 0),
        "harmful": int(counts.get("harmful", 0) or 0),
        "no_risk_change": int(counts.get("no_risk_change", 0) or 0),
        "missing": 0,
    }


def decision_status(accept: dict[str, int], expected_rows: int) -> str:
    if expected_rows < TARGET_ROWS:
        return "smoke_only_not_a_transfer_claim"
    if accept["rows"] == 0:
        return "no_accept_region"
    if accept["harmful"] > 0 or accept["no_risk_change"] > 0 or accept.get("missing", 0) > 0:
        return "blocked_frozen_zero_shot_transfer"
    if accept["beneficial"] >= 20:
        return "clean_transfer_with_supplement_level_coverage"
    return "clean_but_under_covered_transfer"


def build_frozen_audit(rows: list[dict[str, Any]], compatible_ids: set[str], expected_rows: int) -> list[dict[str, Any]]:
    direct = direct_writeback_counts()
    accepted = [row for row in rows if row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET]
    accepted_counts = metric(accepted)
    compatible_rows = [row for row in rows if str(row.get("candidate_id") or "") in compatible_ids]
    compatible_accept = [row for row in compatible_rows if row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET]
    compatible_accept_counts = metric(compatible_accept)
    return [
        {
            "protocol": "I2PNet direct writeback",
            "pool": direct["rows"],
            "accepted": direct["rows"],
            "beneficial": direct["beneficial"],
            "harmful": direct["harmful"],
            "no_risk_change": direct["no_risk_change"],
            "claim": "risk_baseline",
            "use": "direct_writeback_risk_evidence",
        },
        {
            "protocol": "I2PNet frozen CalibGuard",
            "pool": len(rows),
            "accepted": accepted_counts["rows"],
            "beneficial": accepted_counts["beneficial"],
            "harmful": accepted_counts["harmful"],
            "no_risk_change": accepted_counts["no_risk_change"],
            "claim": decision_status(accepted_counts, expected_rows),
            "use": "stage18i_primary_frozen_policy_audit",
        },
        {
            "protocol": "I2PNet compatible diagnostic",
            "pool": len(compatible_rows),
            "accepted": compatible_accept_counts["rows"],
            "beneficial": compatible_accept_counts["beneficial"],
            "harmful": compatible_accept_counts["harmful"],
            "no_risk_change": compatible_accept_counts["no_risk_change"],
            "claim": "diagnostic_only",
            "use": "not_a_replacement_for_full_pool",
        },
    ]


def build_compatible_rows(rows: list[dict[str, Any]], compatible_ids: set[str], native_count: int) -> list[dict[str, Any]]:
    label_by_id = stage18h_label_map()
    manifest_ids = {str(row.get("candidate_id") or "") for row in rows if row.get("candidate_id")}
    rank0_compatible_ids = manifest_ids & compatible_ids
    accepted_ids = {
        str(row.get("candidate_id") or "")
        for row in rows
        if row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET and row.get("candidate_id")
    }
    accepted_compatible_ids = accepted_ids & rank0_compatible_ids
    return [
        {
            "pool": "full_common_input_rank0",
            "count": len(manifest_ids),
            **metric_for_ids(manifest_ids, label_by_id),
            "accepted_by_frozen_policy": len(accepted_ids),
            "use": "stage18i_primary_full_pool",
            "note": "full Stage18I rank0 common-input pool",
        },
        {
            "pool": "rank0_compatible_subset",
            "count": len(rank0_compatible_ids),
            **metric_for_ids(rank0_compatible_ids, label_by_id),
            "accepted_by_frozen_policy": len(accepted_compatible_ids),
            "use": "diagnostic_only",
            "note": "Stage18F compatible rows filtered to Stage18H rank0 common-input ids",
        },
        {
            "pool": "native_compatible_subset_reference",
            "count": native_count,
            "rows": "",
            "beneficial": "",
            "harmful": "",
            "no_risk_change": "",
            "missing": "",
            "accepted_by_frozen_policy": "",
            "use": "reference_count_only",
            "note": "Stage18F native 68,298-row compatible count; not the Stage18I pool",
        },
    ]


def build_shift_rows(args: argparse.Namespace, raw_report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_csv(STAGE18H_MAGNITUDE_BINS):
        rows.append(
            {
                "source": "I2PNet-natural direct writeback",
                "family": row.get("bin_family"),
                "bin": row.get("bin"),
                "rows": row.get("count"),
                "beneficial": row.get("beneficial"),
                "harmful": row.get("harmful"),
                "no_risk_change": row.get("no_risk_change"),
                "metric": "stage18h_magnitude_bin",
                "value": "",
                "use": "distribution_shift_diagnostic",
            }
        )
    stage10_20 = read_json(STAGE10_20_REPORT)
    for row in stage10_20.get("magnitude_bucket_summary") or []:
        rows.append(
            {
                "source": "BEVCalib-natural Stage10",
                "family": "update_magnitude_bucket",
                "bin": row.get("update_magnitude_bucket"),
                "rows": row.get("direct_writeback_rows"),
                "beneficial": row.get("direct_beneficial"),
                "harmful": row.get("direct_harmful"),
                "no_risk_change": row.get("direct_no_risk"),
                "metric": "stage10_20_reference_magnitude_bin",
                "value": "",
                "use": "main_anchor_reference",
            }
        )
    evidence = [
        ("stage9_v2_rows", count_jsonl(args.stage9_v2)),
        ("v5_3_dense_token_rows", count_jsonl(args.v5_3_token_set)),
        ("v6_camera_rows", count_jsonl(args.v6_rows)),
        ("v6_candidate_rows_estimate", count_jsonl(args.v6_rows) // 5 if count_jsonl(args.v6_rows) else 0),
        ("visibility_rows", count_jsonl(args.visibility_rows)),
    ]
    missing = ((raw_report.get("missing_evidence_handling") or {}).get("rows") or {}).get("rows", 0)
    evidence.append(("missing_evidence_defer_rows", int(missing or 0)))
    for metric_name, value in evidence:
        rows.append(
            {
                "source": "I2PNet-natural Stage18I evidence",
                "family": "prewriteback_evidence",
                "bin": "",
                "rows": "",
                "beneficial": "",
                "harmful": "",
                "no_risk_change": "",
                "metric": metric_name,
                "value": value,
                "use": "evidence_readiness_diagnostic",
            }
        )
    return rows


def write_audit_md(path: Path, report: dict[str, Any]) -> None:
    accept = report.get("accepted_counts") or {}
    direct = report.get("direct_writeback_counts") or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage18I I2PNet-natural frozen-policy audit",
        "",
        "## Result",
        "",
        f"- Ready: `{str(report.get('ready')).lower()}`.",
        f"- Smoke only: `{str(report.get('smoke_only')).lower()}`.",
        f"- Transfer status: `{report.get('transfer_status')}`.",
        f"- Direct writeback beneficial / harmful / no-risk: {direct.get('beneficial', 0)} / {direct.get('harmful', 0)} / {direct.get('no_risk_change', 0)}.",
        f"- Frozen CalibGuard accepted beneficial / harmful / no-risk: {accept.get('beneficial', 0)} / {accept.get('harmful', 0)} / {accept.get('no_risk_change', 0)}.",
        "",
        "## Boundary",
        "",
        "- Only `R0_safe_accept` is counted as an accepted Stage18I update.",
        "- High-confidence, quality, defer, and reject buckets are diagnostic only.",
        "- The Stage10 frozen policy and thresholds are unchanged.",
        "- Stage18H labels are used only for offline audit, not for policy execution.",
        "- Stage18I is not merged into the Stage10 main table.",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines += ["## Failures", "", *(f"- {item}" for item in failures[:20]), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = policy_rows(args.policy_table)
    raw_report = read_json(args.raw_report)
    compatible_ids, native_compatible_count = load_compatible_ids()
    bucket_table = bucket_rows(rows)
    accepted = [row for row in rows if row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET]
    accepted_counts = metric(accepted)
    direct_counts = direct_writeback_counts()
    frozen_rows = build_frozen_audit(rows, compatible_ids, args.expected_rows)
    compatible_table = build_compatible_rows(rows, compatible_ids, native_compatible_count)
    shift_rows = build_shift_rows(args, raw_report)

    write_csv(args.frozen_audit, frozen_rows)
    write_csv(args.bucket_composition, bucket_table)
    write_csv(args.compatible_diagnostic, compatible_table)
    write_csv(args.magnitude_evidence_shift, shift_rows)

    candidate_ids = [str(row.get("candidate_id") or "") for row in rows if row.get("candidate_id")]
    sample_tokens = [str(row.get("sample_token") or "") for row in rows if row.get("sample_token")]
    stage18h = read_json(STAGE18H_REPORT)
    expected_full = args.expected_rows == TARGET_ROWS
    raw_claim = raw_report.get("claim_boundary") or {}
    failures: list[str] = []
    if len(rows) != args.expected_rows:
        failures.append(f"policy rows {len(rows)} != expected {args.expected_rows}")
    if len(set(candidate_ids)) != len(candidate_ids):
        failures.append("duplicate candidate_id in policy table")
    if len(set(sample_tokens)) != len(sample_tokens):
        failures.append("duplicate sample_token in policy table")
    if expected_full and direct_counts["rows"] != TARGET_ROWS:
        failures.append(f"Stage18H labels {direct_counts['rows']} != {TARGET_ROWS}")
    if expected_full and not raw_claim.get("stage18i_i2pnet_natural_full_common_input_complete"):
        failures.append("raw frozen-policy report does not mark Stage18I full common-input complete")
    if any(normalize_label(row.get("R0_label_for_audit")) == "missing" for row in rows):
        failures.append("missing R0 audit labels in policy rows")

    transfer_status = decision_status(accepted_counts, args.expected_rows)
    ready = len(rows) == args.expected_rows and not failures
    report = {
        "schema_version": "calibguard.stage18i_i2pnet_natural_transfer_report.v1",
        "ready": ready,
        "audit_ready": bool(rows) and len(rows) == args.expected_rows,
        "smoke_only": args.expected_rows < TARGET_ROWS,
        "stage": "stage18i_i2pnet_natural_frozen_policy_audit",
        "protocol": "I2PNet-natural",
        "fixed_downstream": "OpenPCDet-BEVFusion",
        "target_common_input_pool": args.expected_rows,
        "canonical_full_pool": TARGET_ROWS,
        "rank0_only": True,
        "T_base": "nuScenes/OpenPCDet current CAM_FRONT extrinsic",
        "T_prop": "I2PNet absolute pred",
        "policy": "Stage10.19 frozen CalibGuard-Rule via Stage10.8/10.12 transfer code",
        "stage10_policy_changed": False,
        "policy_changed": False,
        "threshold_retuned": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "stage18h_labels_used_for_audit_only": True,
        "compatible_subset_is_diagnostic_only": True,
        "stage18i_accept_merged_into_main_table": False,
        "accepted_definition": ACCEPT_BUCKET,
        "policy_rows": len(rows),
        "unique_samples": len(set(sample_tokens)),
        "direct_writeback_counts": direct_counts,
        "accepted_counts": accepted_counts,
        "bucket_composition": bucket_table,
        "compatible_counts": compatible_table,
        "stage18f_compatible_rows": native_compatible_count,
        "stage18h_rank0_compatible_subset": int(
            (stage18h.get("compatible_subset_summary") or {}).get("rank0_compatible_rows", 0) or 0
        ),
        "transfer_status": transfer_status,
        "claim_boundary": {
            "second_upstream_direct_writeback_risk_evidence": True,
            "frozen_policy_transfer_audit_materialized": ready,
            "cross_upstream_transfer_supported": transfer_status == "clean_transfer_with_supplement_level_coverage",
            "blocked_transfer_if_accept_contaminated": transfer_status == "blocked_frozen_zero_shot_transfer",
            "stage10_main_table_unchanged": True,
            "high_conf_quality_buckets_diagnostic_only": True,
            "compatible_subset_diagnostic_only": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "labels_used_for_policy_execution": False,
        },
        "outputs": {
            "frozen_policy_audit": rel(args.frozen_audit),
            "bucket_composition": rel(args.bucket_composition),
            "magnitude_evidence_shift": rel(args.magnitude_evidence_shift),
            "compatible_diagnostic": rel(args.compatible_diagnostic),
            "report": rel(args.report),
            "audit_md": rel(args.audit_md),
        },
        "inputs": {
            "policy_table": rel(args.policy_table),
            "raw_report": rel(args.raw_report),
            "stage5_labels": rel(args.stage5_labels),
            "stage18h_report": rel(STAGE18H_REPORT),
            "stage18h_labels": rel(STAGE18H_LABELS),
        },
        "failures": failures,
    }
    write_json(args.report, report)
    write_audit_md(args.audit_md, report)
    print(
        json.dumps(
            {
                "ready": ready,
                "smoke_only": report["smoke_only"],
                "policy_rows": len(rows),
                "transfer_status": transfer_status,
                "accepted_counts": accepted_counts,
                "failures": failures[:5],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
