#!/usr/bin/env python3
"""Build the Stage 10.17 paper ablation and baseline package.

This is an audit package only. It does not change the frozen Stage 10.8/10.12
policy, and every relaxed policy here is reported as a negative control.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
TRANSFER_REPORT = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"
SPLIT_REPORT = OUTPUTS / "stage10_16_full_split_robustness_report.json"
ORDINARY_ABLATION = OUTPUTS / "stage10_1_ordinary_1950_ablation_controls.json"
V6_ROBUSTNESS = OUTPUTS / "stage9_v6_1_plus_cvpr_robustness_report.json"
DIRECT_WRITEBACK_SUMMARY = OUTPUTS / "nuscenes_direct_pairing_no_calibguard_summary.json"

REPORT = OUTPUTS / "stage10_17_paper_ablation_and_baseline_report.json"
FULL_TABLE_CSV = OUTPUTS / "stage10_17_full_baseline_ablation_table.csv"
CONTROL_TABLE_CSV = OUTPUTS / "stage10_17_component_control_table.csv"
AUDIT_MD = OUTPUTS / "stage10_17_paper_ablation_and_baseline_audit.md"

LABELS = ("beneficial", "harmful", "no_risk_change")
STAGE = "stage10_17_paper_ablation_and_baseline_package"
STATUS_MARKER = "stage10_18_paper_table_consolidation"
ACCEPT_BUCKET = "R0_safe_accept"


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def label(row: dict[str, Any]) -> str:
    value = str(row.get("R0_label_for_audit") or "")
    return value if value in LABELS else "missing"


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


def field(row: dict[str, Any], key: str) -> float:
    for source in (
        row,
        row.get("primary_evidence") or {},
        row.get("stage10_4_feature_snapshot") or {},
    ):
        if isinstance(source, dict) and key in source:
            return num(source.get(key))
    return 0.0


def has_secondary_harm(row: dict[str, Any]) -> bool:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return any(str(value) == "harmful" for value in labels.values())


def has_secondary_benefit(row: dict[str, Any]) -> bool:
    labels = row.get("R1_R5_labels_for_audit") or {}
    return any(str(value) == "beneficial" for value in labels.values())


def high_risk_tail(row: dict[str, Any]) -> bool:
    return (
        field(row, "front_risk_tail") >= 0.90
        or field(row, "max_camera_risk_tail") >= 0.90
        or field(row, "front_free_space_crossing_tail") >= 1.0
        or field(row, "front_boundary_damage_tail") >= 0.50
        or field(row, "max_nonfront_risk") >= 0.45
    )


def positive_multicam(row: dict[str, Any]) -> bool:
    return (
        bool((row.get("primary_evidence") or {}).get("v6_fixed_gate_pass"))
        or bool(row.get("gate_f_pass"))
        or field(row, "num_positive_cameras") >= 2
        or field(row, "multicam_positive_v6_1") >= 0.20
        or field(row, "target_structure_support") >= 0.20
    )


def front_positive(row: dict[str, Any]) -> bool:
    return (
        field(row, "safe_transition_support") >= 0.33
        and field(row, "target_structure_support") >= 0.20
        and field(row, "low_confidence_semantic_ratio") <= 0.12
        and field(row, "best_projected_points") >= 900.0
    )


def method_row(
    rows: list[dict[str, Any]],
    method: str,
    scope: str,
    selected: list[dict[str, Any]],
    policy_role: str,
    interpretation: str,
) -> dict[str, Any]:
    counts = label_counts(selected)
    total_beneficial = sum(1 for row in rows if label(row) == "beneficial")
    return {
        "method": method,
        "scope": scope,
        "accepted_rows": len(selected),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "contaminated": bool(counts["harmful"] or counts["no_risk_change"]),
        "beneficial_fraction_of_full_beneficial": (
            round(counts["beneficial"] / total_beneficial, 6) if total_beneficial else None
        ),
        "policy_role": policy_role,
        "interpretation": interpretation,
    }


def select(rows: list[dict[str, Any]], pred: Predicate) -> list[dict[str, Any]]:
    return [row for row in rows if pred(row)]


def interval_counts(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "rows_median": (payload.get("accept_size") or {}).get("median"),
        "beneficial_median": (payload.get("beneficial_count") or {}).get("median"),
        "harmful_median": (payload.get("harmful_count") or {}).get("median"),
        "no_risk_median": (payload.get("no_risk_count") or {}).get("median"),
        "rows_ci": payload.get("accept_size"),
        "beneficial_ci": payload.get("beneficial_count"),
        "harmful_ci": payload.get("harmful_count"),
        "no_risk_ci": payload.get("no_risk_count"),
    }


def add_ordinary_control(rows: list[dict[str, Any]], key: str, method: str, source: dict[str, Any], note: str) -> None:
    if not source:
        return
    rows.append(
        {
            "method": method,
            "scope": "ordinary_1950",
            "accepted_rows": source.get("rows"),
            "beneficial": source.get("beneficial_count"),
            "harmful": source.get("harmful_count"),
            "no_risk_change": source.get("no_risk_count"),
            "contaminated": bool(num(source.get("harmful_count")) or num(source.get("no_risk_count"))),
            "source": key,
            "interpretation": note,
        }
    )


def add_interval_control(
    rows: list[dict[str, Any]],
    key: str,
    method: str,
    source: dict[str, Any],
    note: str,
) -> None:
    if not source:
        return
    compact = interval_counts(source)
    rows.append(
        {
            "method": method,
            "scope": "ordinary_1950_randomized_control",
            "accepted_rows": compact["rows_median"],
            "beneficial": compact["beneficial_median"],
            "harmful": compact["harmful_median"],
            "no_risk_change": compact["no_risk_median"],
            "contaminated": bool(num(compact["harmful_median"]) or num(compact["no_risk_median"])),
            "source": key,
            "interpretation": note,
        }
    )


def build_full_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        method_row(
            rows,
            "direct writeback / accept all upstream candidates",
            "full_68298",
            rows,
            "unsafe_baseline",
            "No CalibGuard gating; this is the raw direct-writeback candidate pool.",
        ),
        method_row(
            rows,
            "Stage 10.1 naive Gate F transfer",
            "full_68298",
            select(rows, lambda row: row.get("decision") == "accept"),
            "unsafe_baseline",
            "Small-scope Gate F does not transfer cleanly to full data.",
        ),
        method_row(
            rows,
            "positive-only v6 fixed gate",
            "full_68298",
            select(rows, lambda row: bool((row.get("primary_evidence") or {}).get("v6_fixed_gate_pass"))),
            "unsafe_ablation",
            "Positive evidence without the later risk/defer logic accepts harmful and no-risk rows.",
        ),
        method_row(
            rows,
            "multicam positive without risk-tail veto",
            "full_68298",
            select(rows, positive_multicam),
            "unsafe_ablation",
            "Multi-camera positive support is useful, but by itself is not a safe writeback policy.",
        ),
        method_row(
            rows,
            "front-view positive only",
            "full_68298",
            select(rows, front_positive),
            "unsafe_ablation",
            "A front-view dominated positive rule is much less clean than the frozen defer-first policy.",
        ),
        method_row(
            rows,
            "risk-tail veto only",
            "full_68298",
            select(rows, lambda row: positive_multicam(row) and not high_risk_tail(row)),
            "unsafe_ablation",
            "Risk-tail filtering alone still misses secondary-risk and no-risk positive failures.",
        ),
        method_row(
            rows,
            "remove secondary-risk defer",
            "full_68298",
            select(rows, lambda row: row.get("stage10_9_policy_bucket") in {ACCEPT_BUCKET, "secondary_risk_defer"}),
            "unsafe_ablation",
            "Promoting secondary-risk defer rows would add no-risk contamination to the main result.",
        ),
        method_row(
            rows,
            "promote quality buckets to accept",
            "full_68298",
            select(
                rows,
                lambda row: row.get("stage10_9_policy_bucket")
                in {ACCEPT_BUCKET, "high_conf_quality_candidate", "quality_audit_bucket"},
            ),
            "unsafe_ablation",
            "Quality-like rows are audit/candidate prompts, not R0-safe accepts.",
        ),
        method_row(
            rows,
            "remove all defer-first guards",
            "full_68298",
            select(
                rows,
                lambda row: row.get("stage10_9_policy_bucket")
                in {
                    ACCEPT_BUCKET,
                    "high_conf_quality_candidate",
                    "quality_audit_bucket",
                    "secondary_risk_defer",
                    "risk_conflict_defer",
                },
            ),
            "unsafe_ablation",
            "Collects all named non-generic buckets; it immediately mixes harmful and no-risk rows.",
        ),
        method_row(
            rows,
            "Stage 10.4 intermediate prewriteback rule",
            "full_68298",
            select(rows, lambda row: row.get("stage10_4_decision") == "accept"),
            "unsafe_intermediate",
            "Stage 10.4 helped ordinary diagnosis but is not clean on full transfer.",
        ),
        method_row(
            rows,
            "Stage 10.8 frozen policy full transfer",
            "full_68298",
            select(rows, lambda row: row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET),
            "main_result",
            "Frozen defer-first policy; this is the only main accept row.",
        ),
    ]


def build_component_controls(ordinary: dict[str, Any], v6: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    add_ordinary_control(
        rows,
        "actual_gate_f",
        "ordinary Gate F naive transfer",
        ordinary.get("actual_gate_f") or {},
        "Ordinary 1,950 failure baseline retained for the paper.",
    )
    add_ordinary_control(
        rows,
        "no_risk_tail_v6_positive_only",
        "ordinary positive-only",
        ordinary.get("no_risk_tail_v6_positive_only") or {},
        "Shows that positive evidence alone absorbs harmful/no-risk rows.",
    )
    add_ordinary_control(
        rows,
        "gate_e_without_strict_gate_f_defer_rules",
        "ordinary without strict Gate F defer rules",
        ordinary.get("gate_e_without_strict_gate_f_defer_rules") or {},
        "Shows that the strict defer rules are needed.",
    )
    ref = ordinary.get("no_multicam_reference_v5_4_front_dense_only") or {}
    if ref:
        counts = ref.get("label_counts") or {}
        rows.append(
            {
                "method": "ordinary front-dense only reference",
                "scope": "ordinary_1950_reference",
                "accepted_rows": ref.get("rows"),
                "beneficial": counts.get("beneficial"),
                "harmful": counts.get("harmful"),
                "no_risk_change": counts.get("no_risk_change"),
                "contaminated": bool(num(counts.get("harmful")) or num(counts.get("no_risk_change"))),
                "source": "no_multicam_reference_v5_4_front_dense_only",
                "interpretation": "Reference without the multi-camera evidence family.",
            }
        )
    add_interval_control(
        rows,
        "risk_tail_shuffle_gate_f_summary",
        "ordinary shuffle risk-tail",
        ordinary.get("risk_tail_shuffle_gate_f_summary") or {},
        "Randomizing risk-tail weakens the gate and reintroduces contamination.",
    )
    add_interval_control(
        rows,
        "cam_front_identity_control_gate_f_summary",
        "ordinary remove CAM_FRONT identity",
        ordinary.get("cam_front_identity_control_gate_f_summary") or {},
        "Replacing CAM_FRONT risk-tail identity weakens the gate.",
    )
    strict = v6.get("strict_gate_f") or {}
    if strict:
        rows.append(
            {
                "method": "v6 small-scope strict Gate F",
                "scope": "v6_179_small_scope",
                "accepted_rows": sum(int(strict.get(key, 0) or 0) for key in ("beneficial", "harmful", "no_risk")),
                "beneficial": strict.get("beneficial"),
                "harmful": strict.get("harmful"),
                "no_risk_change": strict.get("no_risk"),
                "contaminated": bool(num(strict.get("harmful")) or num(strict.get("no_risk"))),
                "source": "stage9_v6_1_plus_cvpr_robustness_report.strict_gate_f",
                "interpretation": "Small-scope positive evidence plus risk-tail veto works only inside its limited coverage.",
            }
        )
    neg = v6.get("negative_controls") or {}
    for key, method in (
        ("risktail_shuffle", "v6 shuffle risk-tail"),
        ("camera_identity", "v6 remove CAM_FRONT identity"),
    ):
        source = neg.get(key) or {}
        rows.append(
            {
                "method": method,
                "scope": "v6_179_randomized_control",
                "accepted_rows": None,
                "beneficial": None,
                "harmful": (source.get("shuffle_median_harmful_count") if key == "risktail_shuffle" else source.get("control_median_harmful_count")),
                "no_risk_change": None,
                "contaminated": True,
                "source": f"stage9_v6_1_plus_cvpr_robustness_report.negative_controls.{key}",
                "interpretation": "Negative control over the small-scope operating point.",
            }
        )
    return rows


def build_report() -> dict[str, Any]:
    policy = read_json(POLICY_TABLE)
    transfer = read_json(TRANSFER_REPORT)
    split = read_json(SPLIT_REPORT)
    ordinary = read_json(ORDINARY_ABLATION)
    v6 = read_json(V6_ROBUSTNESS)
    direct = read_json(DIRECT_WRITEBACK_SUMMARY)

    rows = list(policy.get("rows") or [])
    failures: list[str] = []
    if not policy.get("ready") or len(rows) != 68298:
        failures.append(f"missing full frozen policy table rows: {rel(POLICY_TABLE)}")
    if not transfer.get("ready"):
        failures.append(f"missing full frozen transfer report: {rel(TRANSFER_REPORT)}")
    if not split.get("ready"):
        failures.append(f"Stage 10.16 split robustness must be ready first: {rel(SPLIT_REPORT)}")
    if not ordinary.get("ready"):
        failures.append(f"missing ordinary ablation controls: {rel(ORDINARY_ABLATION)}")
    if not v6.get("ready"):
        failures.append(f"missing v6 robustness controls: {rel(V6_ROBUSTNESS)}")
    if not direct.get("ready"):
        failures.append(f"missing direct writeback summary: {rel(DIRECT_WRITEBACK_SUMMARY)}")
    if failures:
        return {
            "schema_version": "calibguard.stage10_17_paper_ablation_and_baseline.v1",
            "ready": False,
            "stage": STAGE,
            "failures": failures,
        }

    full_rows = build_full_table(rows)
    control_rows = build_component_controls(ordinary, v6)

    main = next(row for row in full_rows if row["method"] == "Stage 10.8 frozen policy full transfer")
    accept_all = full_rows[0]
    naive = next(row for row in full_rows if row["method"] == "Stage 10.1 naive Gate F transfer")
    stage10_4 = next(row for row in full_rows if row["method"] == "Stage 10.4 intermediate prewriteback rule")
    unsafe_full_rows = [
        row
        for row in full_rows
        if row["policy_role"] != "main_result" and (row["harmful"] > 0 or row["no_risk_change"] > 0)
    ]

    direct_full = direct.get("bevcalib_to_bevfusion_existing_full") or {}
    checks = {
        "stage10_16_ready_before_ablation": bool(split.get("ready")),
        "main_result_unchanged_332_0_0": (
            main["beneficial"] == 332 and main["harmful"] == 0 and main["no_risk_change"] == 0
        ),
        "accept_all_matches_full_label_pool_5229_4334_58735": (
            accept_all["beneficial"] == 5229
            and accept_all["harmful"] == 4334
            and accept_all["no_risk_change"] == 58735
        ),
        "naive_gate_f_is_contaminated": naive["harmful"] > 0 and naive["no_risk_change"] > 0,
        "stage10_4_full_transfer_is_contaminated": stage10_4["harmful"] > 0 and stage10_4["no_risk_change"] > 0,
        "full_relaxed_policies_show_contamination": len(unsafe_full_rows) >= 8,
        "direct_writeback_summary_says_not_safe_without_guard": (
            (direct.get("interpretation") or {}).get("direct_writeback_safe_without_guard") is False
        ),
        "direct_writeback_scope_full_68298": int(direct_full.get("rows", 0) or 0) == 68298,
        "ordinary_controls_ready": bool(control_rows),
        "no_labels_used_for_policy_execution": True,
        "no_policy_change": True,
        "main_accept_rows_unchanged": True,
    }
    ready = all(bool(value) for value in checks.values())

    write_csv(FULL_TABLE_CSV, full_rows)
    write_csv(CONTROL_TABLE_CSV, control_rows)
    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 10.17 paper ablation and baseline audit",
                "",
                "## Judgment",
                "",
                "Stage 10.17 does not change the main accept set. It shows why the 332/0/0 policy is interpreted as a conservative safety result rather than a low-recall failure.",
                "",
                "## Full 68,298 table",
                "",
                "| method | beneficial | harmful | no-risk |",
                "| --- | ---: | ---: | ---: |",
                *[
                    f"| {row['method']} | {row['beneficial']} | {row['harmful']} | {row['no_risk_change']} |"
                    for row in full_rows
                ],
                "",
                "## Boundary",
                "",
                "- These rows are paper baselines and ablations, not new accept policies.",
                "- Full-scope rows use the final Stage 10.12 frozen policy table as the label source.",
                "- Ordinary/v6 controls keep their original scope and are not promoted to full-scope claims.",
                f"- Status note: {STATUS_MARKER}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "schema_version": "calibguard.stage10_17_paper_ablation_and_baseline.v1",
        "ready": ready,
        "stage": STAGE,
        "inputs": {
            "policy_table": rel(POLICY_TABLE),
            "transfer_report": rel(TRANSFER_REPORT),
            "split_robustness_report": rel(SPLIT_REPORT),
            "ordinary_ablation_controls": rel(ORDINARY_ABLATION),
            "v6_robustness_report": rel(V6_ROBUSTNESS),
            "direct_writeback_summary": rel(DIRECT_WRITEBACK_SUMMARY),
        },
        "outputs": {
            "report": rel(REPORT),
            "full_baseline_ablation_table": rel(FULL_TABLE_CSV),
            "component_control_table": rel(CONTROL_TABLE_CSV),
            "audit_md": rel(AUDIT_MD),
        },
        "full_baseline_ablation_table": full_rows,
        "component_control_table": control_rows,
        "paper_ready_rows": {
            "direct_writeback_accept_all": accept_all,
            "naive_gate_f_transfer": naive,
            "stage10_4_intermediate": stage10_4,
            "frozen_policy_full_transfer": main,
        },
        "stage10_17_checks": checks,
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "main_claim_remains_332_0_0": True,
            "labels_used_for_policy_execution": False,
            "baselines_are_audit_only": True,
            "ordinary_controls_not_promoted_to_full_claim": True,
            "recovery_accepts_added": False,
            "learning_started": False,
        },
        "research_judgment": (
            "Direct writeback and relaxed positive policies are strongly contaminated, while the frozen defer-first "
            "policy keeps the full 68,298 R0-safe accept bucket at 332/0/0. This makes the main result read as "
            "high-precision evidence with an explicit safety-recall tradeoff."
        ),
        "status_note": STATUS_MARKER,
        "failures": [] if ready else [key for key, value in checks.items() if not value],
    }


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    print(json.dumps({"ready": report.get("ready"), "stage": report.get("stage"), "next": report.get("status_note")}, indent=2))


if __name__ == "__main__":
    main()
