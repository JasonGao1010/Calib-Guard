#!/usr/bin/env python3
"""Stage22-B candidate-bank headroom oracle.

This is a label-aware upper-bound audit. It may use offline labels to estimate
how much headroom exists if CalibGuard-v2 can only select from existing
upstream candidates or defer. The oracle output is not an executable policy.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22A_REPORT = OUTPUTS / "stage22a_full_data_to_downstream_contract_report.json"
STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE10_LOCKED = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"

METHOD_TABLE = OUTPUTS / "stage22b_oracle_method_table.csv"
ORACLE_DECISIONS = OUTPUTS / "stage22b_oracle_decisions.jsonl"
SOURCE_AGREEMENT = OUTPUTS / "stage22b_source_agreement_table.csv"
LABEL_AUDIT = OUTPUTS / "stage22b_label_availability_audit.csv"
REPORT_JSON = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"
AUDIT_MD = OUTPUTS / "stage22b_candidate_bank_oracle_audit.md"

STAGE = "stage22b_candidate_bank_headroom_oracle"
SCHEMA_VERSION = "calibguard.stage22b_candidate_bank_headroom_oracle.v1"
TARGET_SAMPLES = 34_149
LABELS = ("beneficial", "harmful", "no_risk_change")
SOURCE_PRIORITY = ("BEVCalib-natural", "I2PNet-natural")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means use all Stage22-A samples")
    parser.add_argument("--stage22a-report", type=Path, default=STAGE22A_REPORT)
    parser.add_argument("--candidate-bank", type=Path, default=STAGE22A_CANDIDATES)
    parser.add_argument("--method-table", type=Path, default=METHOD_TABLE)
    parser.add_argument("--oracle-decisions", type=Path, default=ORACLE_DECISIONS)
    parser.add_argument("--source-agreement-table", type=Path, default=SOURCE_AGREEMENT)
    parser.add_argument("--label-availability-audit", type=Path, default=LABEL_AUDIT)
    parser.add_argument("--report", type=Path, default=REPORT_JSON)
    parser.add_argument("--audit-md", type=Path, default=AUDIT_MD)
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
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return text if text in LABELS else "label_missing"


def metric(rows: list[dict[str, Any]], *, selected_only: bool = False) -> dict[str, int]:
    if selected_only:
        rows = [row for row in rows if row.get("selected_candidate_id")]
    counter = Counter(normalize_label(row.get("selected_label") or row.get("audit_label")) for row in rows)
    return {
        "accepted": len(rows),
        "beneficial": int(counter.get("beneficial", 0)),
        "harmful": int(counter.get("harmful", 0)),
        "no_risk_change": int(counter.get("no_risk_change", 0)),
        "label_missing": int(counter.get("label_missing", 0)),
    }


def load_candidates(path: Path, max_samples: int) -> list[dict[str, Any]]:
    rows = read_csv(path)
    if not max_samples:
        return rows
    seen: list[str] = []
    keep: set[str] = set()
    for row in rows:
        token = row.get("sample_token", "")
        if token and token not in keep:
            seen.append(token)
            keep.add(token)
            if len(seen) >= max_samples:
                break
    return [row for row in rows if row.get("sample_token") in keep]


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def source_priority(row: dict[str, Any]) -> tuple[int, str]:
    source = str(row.get("source") or "")
    try:
        priority = SOURCE_PRIORITY.index(source)
    except ValueError:
        priority = len(SOURCE_PRIORITY)
    return priority, str(row.get("candidate_id") or "")


def select_oracle(rows: list[dict[str, Any]], *, mode: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_sample[str(row.get("sample_token") or "")].append(row)
    decisions: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for token in sorted(by_sample):
        candidates = by_sample[token]
        beneficial = [
            row
            for row in candidates
            if normalize_label(row.get("audit_label")) == "beneficial" and to_bool(row.get("label_available_for_oracle"))
        ]
        beneficial.sort(key=source_priority)
        chosen = beneficial[0] if beneficial else None
        decision = {
            "schema_version": "calibguard.stage22b_oracle_decision.v1",
            "oracle_mode": mode,
            "sample_token": token,
            "candidate_count": len(candidates),
            "label_available_candidates": sum(1 for row in candidates if to_bool(row.get("label_available_for_oracle"))),
            "label_missing_candidates": sum(1 for row in candidates if not to_bool(row.get("label_available_for_oracle"))),
            "beneficial_candidates": len(beneficial),
            "selected_candidate_id": chosen.get("candidate_id") if chosen else "",
            "selected_source": chosen.get("source") if chosen else "",
            "selected_rank": chosen.get("rank") if chosen else "",
            "selected_label": normalize_label(chosen.get("audit_label")) if chosen else "",
            "oracle_action": "accept_existing_candidate" if chosen else "defer",
            "oracle_uses_offline_labels": True,
            "oracle_used_for_policy_execution": False,
            "generated_new_extrinsics": False,
        }
        decisions.append(decision)
        if chosen:
            selected.append(decision)
    return decisions, selected


def direct_metric(rows: list[dict[str, Any]], name: str, role: str) -> dict[str, Any]:
    counts = Counter(normalize_label(row.get("audit_label")) for row in rows)
    return {
        "method": name,
        "pool_samples": len({row.get("sample_token") for row in rows}),
        "candidate_rows": len(rows),
        "accepted": len(rows),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "label_missing": int(counts.get("label_missing", 0)),
        "oracle_uses_offline_labels": False,
        "oracle_used_for_policy_execution": False,
        "generated_new_extrinsics": False,
        "role": role,
    }


def oracle_metric(rows: list[dict[str, Any]], selected: list[dict[str, Any]], name: str, role: str) -> dict[str, Any]:
    counts = metric(selected, selected_only=True)
    return {
        "method": name,
        "pool_samples": len({row.get("sample_token") for row in rows}),
        "candidate_rows": len(rows),
        "accepted": counts["accepted"],
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "label_missing": counts["label_missing"],
        "oracle_uses_offline_labels": True,
        "oracle_used_for_policy_execution": False,
        "generated_new_extrinsics": False,
        "role": role,
    }


def label_audit_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("source")), str(row.get("protocol")), str(row.get("rank")))].append(row)
    out: list[dict[str, Any]] = []
    for (source, protocol, rank), group in sorted(groups.items()):
        counts = Counter(normalize_label(row.get("audit_label")) for row in group)
        out.append(
            {
                "source": source,
                "protocol": protocol,
                "rank": rank,
                "rows": len(group),
                "samples": len({row.get("sample_token") for row in group}),
                "label_available": sum(1 for row in group if to_bool(row.get("label_available_for_oracle"))),
                "label_missing": sum(1 for row in group if not to_bool(row.get("label_available_for_oracle"))),
                "beneficial": int(counts.get("beneficial", 0)),
                "harmful": int(counts.get("harmful", 0)),
                "no_risk_change": int(counts.get("no_risk_change", 0)),
                "use": "oracle_ready" if int(counts.get("label_missing", 0)) == 0 else "stage22c_materialization_needed",
            }
        )
    return out


def source_agreement_rows(rank0_rows: list[dict[str, Any]], combined_decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sample_source: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rank0_rows:
        by_sample_source[str(row.get("sample_token") or "")][str(row.get("source") or "")] = row
    decision_by_sample = {str(row["sample_token"]): row for row in combined_decisions}
    groups: Counter[tuple[str, str, str, str]] = Counter()
    for token, by_source in by_sample_source.items():
        bev = by_source.get("BEVCalib-natural")
        i2p = by_source.get("I2PNet-natural")
        if not bev or not i2p:
            continue
        bev_label = normalize_label(bev.get("audit_label"))
        i2p_label = normalize_label(i2p.get("audit_label"))
        decision = decision_by_sample.get(token, {})
        selected = str(decision.get("selected_source") or "defer")
        if bev_label == "beneficial" and i2p_label == "beneficial":
            subset = "both_beneficial"
        elif bev_label == "beneficial":
            subset = "bevcalib_only_beneficial"
        elif i2p_label == "beneficial":
            subset = "i2pnet_only_beneficial"
        elif bev_label == "harmful" or i2p_label == "harmful":
            subset = "no_benefit_with_harmful_present"
        else:
            subset = "both_non_beneficial_no_harmful"
        groups[(subset, bev_label, i2p_label, selected)] += 1
    return [
        {
            "subset": subset,
            "bevcalib_rank0_label": bev_label,
            "i2pnet_rank0_label": i2p_label,
            "oracle_selected_source": selected,
            "samples": count,
        }
        for (subset, bev_label, i2p_label, selected), count in sorted(groups.items())
    ]


def headroom_verdict(beneficial: int, label_missing: int) -> tuple[str, str]:
    if beneficial <= 360:
        return "low_headroom_stop_large_v2", "Candidate-bank oracle is too close to the frozen 332/0/0 anchor."
    if beneficial < 500:
        return "weak_to_moderate_headroom_needs_caution", "Oracle improves over 332 but is below the planned medium tier."
    if beneficial < 800:
        return "moderate_headroom_limited_v2_prototype", "A limited v2 prototype is justified, but not a full method rebuild."
    if label_missing:
        return "strong_headroom_stage22c_first", "Rank0 headroom is strong, with top-m missing labels marked as a pre-training materialization gap."
    return "strong_headroom_enter_stage22c_d_e", "Candidate-bank rank0 oracle has clear headroom for CalibGuard-v2."


def write_audit_md(path: Path, report: dict[str, Any]) -> None:
    best = report.get("primary_rank0_bank_oracle") or {}
    lines = [
        "# Stage22-B candidate-bank headroom oracle",
        "",
        "## Result",
        "",
        f"- Ready: `{str(report.get('ready')).lower()}`.",
        f"- Smoke only: `{str(report.get('smoke_only')).lower()}`.",
        f"- Primary rank0 bank oracle: {best.get('beneficial', 0)} / {best.get('harmful', 0)} / {best.get('no_risk_change', 0)}.",
        f"- Verdict: `{report.get('headroom_verdict')}`.",
        "",
        "## Boundary",
        "",
        "- This oracle uses offline labels and is not an executable policy.",
        "- It selects at most one existing candidate per sample or defers.",
        "- It does not create, interpolate, fuse, or optimize extrinsics.",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines += ["## Failures", "", *(f"- {item}" for item in failures[:20]), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    stage22a = read_json(args.stage22a_report)
    candidates = load_candidates(args.candidate_bank, args.max_samples)
    rank0 = [row for row in candidates if str(row.get("rank")) == "0"]
    bev_all = [row for row in candidates if row.get("source") == "BEVCalib-natural"]
    bev_rank0 = [row for row in rank0 if row.get("source") == "BEVCalib-natural"]
    i2p_rank0 = [row for row in rank0 if row.get("source") == "I2PNet-natural"]
    labelled_topm_missing = sum(
        1
        for row in candidates
        if str(row.get("rank")) != "0" and not to_bool(row.get("label_available_for_oracle"))
    )

    method_rows: list[dict[str, Any]] = [
        {
            "method": "No update",
            "pool_samples": len({row.get("sample_token") for row in rank0}),
            "candidate_rows": 0,
            "accepted": 0,
            "beneficial": 0,
            "harmful": 0,
            "no_risk_change": 0,
            "label_missing": 0,
            "oracle_uses_offline_labels": False,
            "oracle_used_for_policy_execution": False,
            "generated_new_extrinsics": False,
            "role": "safe_lower_bound",
        },
        direct_metric(bev_all, "BEVCalib native direct writeback", "contaminated_direct_baseline"),
        direct_metric(bev_rank0, "BEVCalib rank0 common direct writeback", "rank0_common_direct_baseline"),
        direct_metric(i2p_rank0, "I2PNet rank0 common direct writeback", "second_upstream_direct_baseline"),
        direct_metric(rank0, "BEVCalib + I2PNet rank0 direct writeback", "not_executable_multiwrite_baseline"),
    ]

    decision_rows: list[dict[str, Any]] = []
    for mode, rows, role in (
        ("BEVCalib native top-m oracle", bev_all, "bevcalib_existing_topm_headroom"),
        ("BEVCalib rank0 common oracle", bev_rank0, "bevcalib_rank0_headroom"),
        ("I2PNet rank0 common oracle", i2p_rank0, "i2pnet_rank0_headroom"),
        ("BEVCalib + I2PNet rank0 bank oracle", rank0, "primary_multi_source_rank0_headroom"),
    ):
        decisions, selected = select_oracle(rows, mode=mode)
        decision_rows.extend(decisions)
        method_rows.append(oracle_metric(rows, selected, mode, role))

    label_rows = label_audit_rows(candidates)
    combined_decisions = [
        row
        for row in decision_rows
        if row.get("oracle_mode") == "BEVCalib + I2PNet rank0 bank oracle"
    ]
    agreement_rows = source_agreement_rows(rank0, combined_decisions)
    primary = next(row for row in method_rows if row["method"] == "BEVCalib + I2PNet rank0 bank oracle")
    verdict, note = headroom_verdict(int(primary["beneficial"]), labelled_topm_missing)

    expected_samples = args.max_samples or TARGET_SAMPLES
    failures: list[str] = []
    if not stage22a.get("ready"):
        failures.append("Stage22-A report is not ready")
    if len({row.get("sample_token") for row in rank0}) != expected_samples:
        failures.append(f"rank0 oracle samples {len({row.get('sample_token') for row in rank0})} != expected {expected_samples}")
    if len(rank0) != expected_samples * 2:
        failures.append(f"rank0 candidate rows {len(rank0)} != expected {expected_samples * 2}")
    if any(not to_bool(row.get("label_available_for_oracle")) for row in rank0):
        failures.append("rank0 oracle has missing labels")
    if int(primary["harmful"]) != 0 or int(primary["no_risk_change"]) != 0:
        failures.append("primary oracle selected contaminated rows")

    smoke_only = args.max_samples > 0
    ready = not failures
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "smoke_only": smoke_only,
        "target_common_input_pool": TARGET_SAMPLES,
        "oracle_uses_offline_labels": True,
        "oracle_used_for_policy_execution": False,
        "generated_new_extrinsics": False,
        "stage10_main_table_unchanged": True,
        "policy_changed": False,
        "threshold_retuned": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "one_candidate_per_sample_max": True,
        "defer_when_no_beneficial_label": True,
        "primary_rank0_bank_oracle": primary,
        "headroom_verdict": verdict,
        "headroom_note": note,
        "stage22c_materialization_needed": labelled_topm_missing > 0,
        "topm_label_missing_rows": labelled_topm_missing,
        "method_table": method_rows,
        "label_availability_summary": label_rows,
        "inputs": {
            "stage22a_report": rel(args.stage22a_report),
            "candidate_bank": rel(args.candidate_bank),
            "stage10_locked_candidate_audit": rel(STAGE10_LOCKED),
            "stage18h_labels": rel(STAGE18H_LABELS),
        },
        "outputs": {
            "oracle_method_table": rel(args.method_table),
            "oracle_decisions": rel(args.oracle_decisions),
            "source_agreement_table": rel(args.source_agreement_table),
            "label_availability_audit": rel(args.label_availability_audit),
            "report": rel(args.report),
            "audit_md": rel(args.audit_md),
        },
        "failures": failures,
    }

    write_csv(args.method_table, method_rows)
    write_jsonl(args.oracle_decisions, decision_rows)
    write_csv(args.source_agreement_table, agreement_rows)
    write_csv(args.label_availability_audit, label_rows)
    write_json(args.report, report)
    write_audit_md(args.audit_md, report)

    print(
        json.dumps(
            {
                "ready": ready,
                "smoke_only": smoke_only,
                "primary_rank0_bank_oracle": primary,
                "headroom_verdict": verdict,
                "topm_label_missing_rows": labelled_topm_missing,
                "failures": failures[:5],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
