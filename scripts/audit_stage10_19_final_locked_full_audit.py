#!/usr/bin/env python3
"""Build the Stage 10.19 final locked full audit package.

This audit is intentionally read-only with respect to the frozen policy.  It
does not search thresholds, change buckets, or promote relaxed policies.  It
joins the frozen action table with candidate poses and offline labels so the
final paper-facing result has a manifest/hash trail.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
TRANSFER_REPORT = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"
STAGE10_8_FREEZE_REPORT = OUTPUTS / "stage10_8_final_policy_table_freeze_report.json"
BASELINE_REPORT = OUTPUTS / "stage10_17_paper_ablation_and_baseline_report.json"
PAPER_TABLE_REPORT = OUTPUTS / "stage10_18_paper_table_consolidation_report.json"
CANDIDATE_MANIFEST = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
EFFECT_LABELS = OUTPUTS / "stage5_risk_optimal_effect_labels.jsonl"

REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
METHOD_TABLE = OUTPUTS / "stage10_19_final_locked_method_table.csv"
CANDIDATE_AUDIT_JSONL = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
AUDIT_MD = OUTPUTS / "stage10_19_final_locked_full_audit.md"

EXPECTED_ROWS = 68298
EXPECTED_UNIQUE_SAMPLES = 34149
ACCEPT_BUCKET = "R0_safe_accept"
REJECT_BUCKET = "reject_diagnostic"
LABELS = ("beneficial", "harmful", "no_risk_change")
STAGE = "stage10_19_final_locked_full_audit"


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
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def label_name(value: Any) -> str:
    label = str(value or "")
    return label if label in LABELS else "missing"


def label_counts(labels: list[str]) -> dict[str, int]:
    counts = Counter(labels)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def normalize_action(bucket: str) -> str:
    if bucket == ACCEPT_BUCKET:
        return "accept"
    if bucket == REJECT_BUCKET:
        return "reject"
    return "defer"


def metric_from_labels(labels: list[str]) -> dict[str, Any]:
    counts = label_counts(labels)
    return {
        "accepted": len(labels),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk": counts["no_risk_change"],
    }


def load_candidate_manifest() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    split_counts: Counter[str] = Counter()
    sample_tokens: set[str] = set()
    duplicate_ids: list[str] = []
    convention_counts: Counter[str] = Counter()

    for row in iter_jsonl(CANDIDATE_MANIFEST):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        if candidate_id in rows and len(duplicate_ids) < 20:
            duplicate_ids.append(candidate_id)
        sample_token = str((row.get("sample") or {}).get("sample_token") or row.get("sample_token") or "")
        sample_tokens.add(sample_token)
        split_counts[str(row.get("split") or "unknown")] += 1
        convention_counts[str(row.get("extrinsic_convention") or "unknown")] += 1
        rows[candidate_id] = {
            "sample_token": sample_token,
            "T_base": row.get("T_base") or row.get("current_extrinsic"),
            "T_prop": row.get("T_prop") or row.get("candidate_extrinsic"),
            "matrix_convention": row.get("extrinsic_convention") or "lidar_to_camera",
        }

    return rows, {
        "rows": len(rows),
        "unique_samples": len(sample_tokens),
        "split_counts": dict(split_counts),
        "matrix_convention_counts": dict(convention_counts),
        "duplicate_candidate_ids_first20": duplicate_ids,
    }


def load_effect_labels() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    labels: list[str] = []
    sample_tokens: set[str] = set()
    duplicate_ids: list[str] = []
    delta_missing = 0

    for row in iter_jsonl(EFFECT_LABELS):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        if candidate_id in rows and len(duplicate_ids) < 20:
            duplicate_ids.append(candidate_id)
        label = label_name(row.get("stage5_primary_effect_label"))
        risk_name = str(row.get("stage5_primary_risk") or "R0_nuscenes_match_uniform")
        risk_payload = (row.get("risk_optimal_labels") or {}).get(risk_name) or {}
        delta_h = risk_payload.get("risk_delta")
        if delta_h is None:
            delta_missing += 1
        sample_token = str(row.get("sample_token") or "")
        sample_tokens.add(sample_token)
        labels.append(label)
        rows[candidate_id] = {
            "sample_token": sample_token,
            "offline_label": label,
            "DeltaH": delta_h,
            "H_base": risk_payload.get("current_risk"),
            "H_prop": risk_payload.get("candidate_risk"),
            "risk_protocol": row.get("effect_label_protocol"),
            "risk_name": risk_name,
        }

    return rows, {
        "rows": len(rows),
        "unique_samples": len(sample_tokens),
        "label_counts": label_counts(labels),
        "delta_h_missing": delta_missing,
        "duplicate_candidate_ids_first20": duplicate_ids,
    }


def build_method_rows(baseline: dict[str, Any], full_label_counts: dict[str, int]) -> list[dict[str, Any]]:
    paper_rows = baseline.get("paper_ready_rows") or {}
    direct = paper_rows.get("direct_writeback_accept_all") or {}
    naive = paper_rows.get("naive_gate_f_transfer") or {}
    intermediate = paper_rows.get("stage10_4_intermediate") or {}
    frozen = paper_rows.get("frozen_policy_full_transfer") or {}

    rows = [
        {
            "Method": "No update",
            "Accepted": 0,
            "Beneficial": 0,
            "Harmful": 0,
            "No-risk": 0,
            "Role": "安全但无收益下界",
        },
        {
            "Method": "Direct writeback",
            "Accepted": EXPECTED_ROWS,
            "Beneficial": full_label_counts.get("beneficial", 0),
            "Harmful": full_label_counts.get("harmful", 0),
            "No-risk": full_label_counts.get("no_risk_change", 0),
            "Role": "证明默认写回危险",
        },
        {
            "Method": "Naive Gate F transfer",
            "Accepted": int(naive.get("accepted_rows", 0) or 0),
            "Beneficial": int(naive.get("beneficial", 0) or 0),
            "Harmful": int(naive.get("harmful", 0) or 0),
            "No-risk": int(naive.get("no_risk_change", 0) or 0),
            "Role": "证明简单正证据会污染",
        },
        {
            "Method": "Intermediate rule",
            "Accepted": int(intermediate.get("accepted_rows", 0) or 0),
            "Beneficial": int(intermediate.get("beneficial", 0) or 0),
            "Harmful": int(intermediate.get("harmful", 0) or 0),
            "No-risk": int(intermediate.get("no_risk_change", 0) or 0),
            "Role": "证明中间放宽策略仍会污染",
        },
        {
            "Method": "CalibGuard-Rule",
            "Accepted": int(frozen.get("accepted_rows", 0) or 0),
            "Beneficial": int(frozen.get("beneficial", 0) or 0),
            "Harmful": int(frozen.get("harmful", 0) or 0),
            "No-risk": int(frozen.get("no_risk_change", 0) or 0),
            "Role": "主结果",
        },
    ]

    direct_from_baseline = {
        "Beneficial": int(direct.get("beneficial", 0) or 0),
        "Harmful": int(direct.get("harmful", 0) or 0),
        "No-risk": int(direct.get("no_risk_change", 0) or 0),
    }
    rows[1]["Direct baseline report agrees"] = (
        rows[1]["Beneficial"] == direct_from_baseline["Beneficial"]
        and rows[1]["Harmful"] == direct_from_baseline["Harmful"]
        and rows[1]["No-risk"] == direct_from_baseline["No-risk"]
    )
    for row in rows:
        row.setdefault("Direct baseline report agrees", "")
    return rows


def build_audit() -> dict[str, Any]:
    policy = read_json(POLICY_TABLE)
    transfer = read_json(TRANSFER_REPORT)
    stage10_8 = read_json(STAGE10_8_FREEZE_REPORT)
    baseline = read_json(BASELINE_REPORT)
    paper_table = read_json(PAPER_TABLE_REPORT)
    candidates, candidate_summary = load_candidate_manifest()
    labels, label_summary = load_effect_labels()
    policy_rows = list(policy.get("rows") or [])

    failures: list[str] = []
    if not policy.get("ready") or len(policy_rows) != EXPECTED_ROWS:
        failures.append(f"frozen policy table must have {EXPECTED_ROWS} ready rows: {rel(POLICY_TABLE)}")
    if not transfer.get("ready"):
        failures.append(f"full transfer report is not ready: {rel(TRANSFER_REPORT)}")
    if not stage10_8.get("ready"):
        failures.append(f"Stage 10.8 freeze report is not ready: {rel(STAGE10_8_FREEZE_REPORT)}")
    if not baseline.get("ready"):
        failures.append(f"baseline report is not ready: {rel(BASELINE_REPORT)}")
    if not paper_table.get("ready"):
        failures.append(f"paper table report is not ready: {rel(PAPER_TABLE_REPORT)}")
    if candidate_summary["rows"] != EXPECTED_ROWS:
        failures.append(f"candidate manifest row count mismatch: {candidate_summary['rows']}")
    if label_summary["rows"] != EXPECTED_ROWS:
        failures.append(f"effect label row count mismatch: {label_summary['rows']}")

    final_rows_hash = hashlib.sha256()
    accepted_labels: list[str] = []
    all_labels: list[str] = []
    action_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    missing_candidate_ids: list[str] = []
    missing_label_ids: list[str] = []
    label_mismatches: list[dict[str, Any]] = []
    sample_mismatches: list[dict[str, Any]] = []
    delta_h_missing_ids: list[str] = []

    prewriteback_input_true = 0
    stage10_4_label_execution_false = 0
    stage10_9_label_execution_false = 0
    rules_frozen_true = 0
    audit_label_flags_true = 0

    CANDIDATE_AUDIT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with CANDIDATE_AUDIT_JSONL.open("w", encoding="utf-8") as handle:
        for row in policy_rows:
            candidate_id = str(row.get("candidate_id") or "")
            candidate = candidates.get(candidate_id)
            label_payload = labels.get(candidate_id)
            if candidate is None:
                if len(missing_candidate_ids) < 20:
                    missing_candidate_ids.append(candidate_id)
                continue
            if label_payload is None:
                if len(missing_label_ids) < 20:
                    missing_label_ids.append(candidate_id)
                continue

            bucket = str(row.get("stage10_9_policy_bucket") or "missing")
            action = normalize_action(bucket)
            offline_label = label_payload["offline_label"]
            policy_label = label_name(row.get("R0_label_for_audit"))
            if policy_label != offline_label and len(label_mismatches) < 20:
                label_mismatches.append(
                    {
                        "candidate_id": candidate_id,
                        "policy_label": policy_label,
                        "stage5_label": offline_label,
                    }
                )
            if candidate.get("sample_token") and row.get("sample_token") != candidate.get("sample_token"):
                if len(sample_mismatches) < 20:
                    sample_mismatches.append(
                        {
                            "candidate_id": candidate_id,
                            "policy_sample_token": row.get("sample_token"),
                            "candidate_sample_token": candidate.get("sample_token"),
                        }
                    )
            if label_payload.get("DeltaH") is None and len(delta_h_missing_ids) < 20:
                delta_h_missing_ids.append(candidate_id)

            bucket_counts[bucket] += 1
            action_counts[action] += 1
            all_labels.append(offline_label)
            if action == "accept":
                accepted_labels.append(offline_label)

            if row.get("stage10_4_rule_inputs_are_prewriteback") is True:
                prewriteback_input_true += 1
            if row.get("labels_used_for_stage10_4_decision") is False:
                stage10_4_label_execution_false += 1
            if row.get("labels_used_for_stage10_9_rule_execution") is False:
                stage10_9_label_execution_false += 1
            if row.get("stage10_9_rules_frozen_from_stage10_8") is True:
                rules_frozen_true += 1
            if row.get("labels_used_only_for_stage10_9_sampling_and_audit") is True:
                audit_label_flags_true += 1

            out_row = {
                "candidate_id": candidate_id,
                "T_base": candidate["T_base"],
                "T_prop": candidate["T_prop"],
                "action": action,
                "bucket": bucket,
                "offline_label": offline_label,
                "DeltaH": label_payload["DeltaH"],
            }
            line = json.dumps(out_row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            final_rows_hash.update(line.encode("utf-8"))

    accepted_counts = metric_from_labels(accepted_labels)
    all_label_counts = label_counts(all_labels)
    method_rows = build_method_rows(baseline, all_label_counts)
    write_csv(METHOD_TABLE, method_rows)
    method_table_hash = sha256_file(METHOD_TABLE)

    hard_checks = transfer.get("overall_hard_checks") or {}
    claim_boundary = transfer.get("claim_boundary") or {}
    baseline_checks = baseline.get("stage10_17_checks") or {}
    paper_checks = paper_table.get("stage10_18_checks") or {}
    final_checks = {
        "candidate_pool_bevcalib_natural_full_68298": (
            candidate_summary["rows"] == EXPECTED_ROWS
            and candidate_summary["unique_samples"] == EXPECTED_UNIQUE_SAMPLES
        ),
        "policy_table_full_68298_ready": policy.get("ready") is True and len(policy_rows) == EXPECTED_ROWS,
        "effect_labels_full_68298_ready": (
            label_summary["rows"] == EXPECTED_ROWS
            and label_summary["label_counts"] == {
                "beneficial": 5229,
                "harmful": 4334,
                "no_risk_change": 58735,
            }
        ),
        "candidate_join_complete": not missing_candidate_ids,
        "effect_label_join_complete": not missing_label_ids,
        "policy_label_matches_stage5_label": not label_mismatches,
        "policy_candidate_sample_tokens_match_manifest": not sample_mismatches,
        "delta_h_available_for_every_candidate": label_summary["delta_h_missing"] == 0 and not delta_h_missing_ids,
        "final_action_count_complete": sum(action_counts.values()) == EXPECTED_ROWS,
        "main_result_remains_332_0_0": accepted_counts == {
            "accepted": 332,
            "beneficial": 332,
            "harmful": 0,
            "no_risk": 0,
        },
        "direct_writeback_matches_5229_4334_58735": method_rows[1]["Direct baseline report agrees"] is True,
        "naive_policy_is_contaminated": method_rows[2]["Harmful"] > 0 and method_rows[2]["No-risk"] > 0,
        "intermediate_policy_is_contaminated": method_rows[3]["Harmful"] > 0 and method_rows[3]["No-risk"] > 0,
        "stage10_4_inputs_prewriteback_for_all_rows": prewriteback_input_true == EXPECTED_ROWS,
        "stage10_4_labels_not_used_for_execution": stage10_4_label_execution_false == EXPECTED_ROWS,
        "stage10_9_labels_not_used_for_execution": stage10_9_label_execution_false == EXPECTED_ROWS,
        "stage10_9_rules_frozen_from_stage10_8": rules_frozen_true == EXPECTED_ROWS,
        "audit_labels_are_audit_only_flags_present": audit_label_flags_true == EXPECTED_ROWS,
        "transfer_report_no_rule_search_or_threshold_change": bool(
            claim_boundary.get("no_rule_search_or_threshold_change")
        ),
        "transfer_report_no_evidence_leakage_or_label_rule_execution": bool(
            hard_checks.get("no_evidence_leakage_or_label_rule_execution")
        ),
        "baseline_report_no_policy_change": bool(baseline_checks.get("no_policy_change")),
        "paper_table_main_result_locked": bool(paper_checks.get("main_result_remains_332_0_0")),
    }
    ready = not failures and all(bool(value) for value in final_checks.values())

    file_hashes = {
        "candidate_manifest_sha256": sha256_file(CANDIDATE_MANIFEST),
        "effect_labels_sha256": sha256_file(EFFECT_LABELS),
        "frozen_policy_table_sha256": sha256_file(POLICY_TABLE),
        "stage10_8_freeze_report_sha256": sha256_file(STAGE10_8_FREEZE_REPORT),
        "transfer_report_sha256": sha256_file(TRANSFER_REPORT),
        "baseline_report_sha256": sha256_file(BASELINE_REPORT),
        "paper_table_report_sha256": sha256_file(PAPER_TABLE_REPORT),
        "final_candidate_audit_jsonl_sha256": final_rows_hash.hexdigest(),
        "final_method_table_sha256": method_table_hash,
        "script_sha256": sha256_file(Path(__file__)),
    }
    lock_payload = {
        "candidate_manifest": file_hashes["candidate_manifest_sha256"],
        "effect_labels": file_hashes["effect_labels_sha256"],
        "policy_table": file_hashes["frozen_policy_table_sha256"],
        "candidate_audit": file_hashes["final_candidate_audit_jsonl_sha256"],
        "method_table": file_hashes["final_method_table_sha256"],
        "checks": final_checks,
    }

    report = {
        "schema_version": "calibguard.stage10_19_final_locked_full_audit.v1",
        "ready": ready,
        "stage": STAGE,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": {
            "candidate_pool": "BEVCalib-natural full 68,298",
            "candidate_rows": EXPECTED_ROWS,
            "unique_samples": EXPECTED_UNIQUE_SAMPLES,
            "policy": "Stage10.8 frozen CalibGuard-Rule via Stage10.12 full transfer table",
            "audit_run_type": "read-only final lock; no threshold search; no bucket promotion",
        },
        "inputs": {
            "candidate_manifest": rel(CANDIDATE_MANIFEST),
            "effect_labels": rel(EFFECT_LABELS),
            "frozen_policy_table": rel(POLICY_TABLE),
            "stage10_8_freeze_report": rel(STAGE10_8_FREEZE_REPORT),
            "transfer_report": rel(TRANSFER_REPORT),
            "baseline_report": rel(BASELINE_REPORT),
            "paper_table_report": rel(PAPER_TABLE_REPORT),
        },
        "outputs": {
            "report": rel(REPORT),
            "method_table": rel(METHOD_TABLE),
            "candidate_audit_jsonl": rel(CANDIDATE_AUDIT_JSONL),
            "audit_md": rel(AUDIT_MD),
        },
        "per_candidate_output_fields": [
            "candidate_id",
            "T_base",
            "T_prop",
            "action",
            "bucket",
            "offline_label",
            "DeltaH",
        ],
        "candidate_manifest_summary": candidate_summary,
        "effect_label_summary": label_summary,
        "action_counts": dict(action_counts),
        "bucket_counts": dict(bucket_counts),
        "accepted_label_counts": accepted_counts,
        "method_table": method_rows,
        "leakage_and_lock_boundary": {
            "labels_used_for_policy_execution": False,
            "gt_used_for_policy_execution": False,
            "downstream_metrics_used_for_policy_execution": False,
            "old_policy_output_used_as_new_policy_input": False,
            "offline_labels_used_for_final_audit_only": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "candidate_pool_changed": False,
        },
        "hashes": file_hashes,
        "lock_hash": stable_hash(lock_payload),
        "final_checks": final_checks,
        "failures": failures + [key for key, value in final_checks.items() if not value],
        "join_diagnostics": {
            "missing_candidate_ids_first20": missing_candidate_ids,
            "missing_label_ids_first20": missing_label_ids,
            "label_mismatches_first20": label_mismatches,
            "sample_mismatches_first20": sample_mismatches,
            "delta_h_missing_ids_first20": delta_h_missing_ids,
        },
        "paper_safe_judgment": (
            "The final locked audit preserves the 332/0/0 main result. Direct writeback, "
            "naive transfer, and the intermediate rule are contaminated on the same full pool, "
            "so the result supports a high-precision, low-recall safety subset rather than a "
            "high-recall deployment claim."
        ),
    }

    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 10.19 final locked full audit",
                "",
                "## Judgment",
                "",
                report["paper_safe_judgment"],
                "",
                "## Locked Method Table",
                "",
                "| Method | Accepted | Beneficial | Harmful | No-risk | Role |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
                *[
                    f"| {row['Method']} | {row['Accepted']} | {row['Beneficial']} | {row['Harmful']} | {row['No-risk']} | {row['Role']} |"
                    for row in method_rows
                ],
                "",
                "## Lock Hash",
                "",
                f"- lock_hash: `{report['lock_hash']}`",
                f"- policy_table_sha256: `{file_hashes['frozen_policy_table_sha256']}`",
                f"- candidate_manifest_sha256: `{file_hashes['candidate_manifest_sha256']}`",
                f"- candidate_audit_jsonl_sha256: `{file_hashes['final_candidate_audit_jsonl_sha256']}`",
                "",
                "## Boundary",
                "",
                "- No threshold search, bucket promotion, recovery accept, or learning policy is introduced.",
                "- Offline labels and DeltaH are joined only after the frozen action/bucket table exists.",
                "- The accepted set remains a finite observed-clean subset, not a claim of real-world zero risk.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return report


def main() -> None:
    report = build_audit()
    write_json(REPORT, report)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "stage": report.get("stage"),
                "main_result": report.get("accepted_label_counts"),
                "lock_hash": report.get("lock_hash"),
                "outputs": report.get("outputs"),
                "failures": report.get("failures"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report.get("ready"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
