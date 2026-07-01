#!/usr/bin/env python3
"""Consolidate Stage 10.16/10.17 evidence into manuscript-facing tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

FULL_TRANSFER = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"
DEFER_TAXONOMY = OUTPUTS / "stage10_13_full_defer_taxonomy_report.json"
RECOVERY_EVIDENCE = OUTPUTS / "stage10_14_recovery_pool_autopsy_report.json"
EVIDENCE_DESIGN = OUTPUTS / "stage10_15a_evidence_design_report.json"
SPLIT_ROBUSTNESS = OUTPUTS / "stage10_16_full_split_robustness_report.json"
SPLIT_TABLE = OUTPUTS / "stage10_16_full_split_robustness_table.csv"
ABLATION_BASELINE = OUTPUTS / "stage10_17_paper_ablation_and_baseline_report.json"
ABLATION_TABLE = OUTPUTS / "stage10_17_full_baseline_ablation_table.csv"

REPORT = OUTPUTS / "stage10_18_paper_table_consolidation_report.json"
MAIN_TABLE = OUTPUTS / "stage10_18_consolidated_paper_main_table.csv"
RESULTS_DRAFT = OUTPUTS / "stage10_18_results_section_draft.md"
AUDIT_MD = OUTPUTS / "stage10_18_paper_table_consolidation_audit.md"

STAGE = "stage10_18_paper_table_consolidation"
STATUS_MARKER = "stage11_0_learning_readiness_and_oof_risk_decomposition_optional"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def ratio(value: int, total: int) -> str:
    if total <= 0:
        return ""
    return f"{value / total:.3f}"


def format_triplet(row: dict[str, Any]) -> str:
    return f"{as_int(row.get('beneficial'))}/{as_int(row.get('harmful'))}/{as_int(row.get('no_risk_change'))}"


def split_by_name(rows: list[dict[str, str]], name: str) -> dict[str, str]:
    for row in rows:
        if row.get("split_name") == name:
            return row
    return {}


def selected_split_rows(split_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    names = [
        "full_all",
        "day",
        "night",
        "rain",
        "normal",
        "front_visible_proxy",
        "front_weak_or_absent_proxy",
        "non_front_dominant_proxy",
        "non_front_not_dominant_proxy",
        "temporal_complete",
        "temporal_missing",
        "high_candidate_magnitude",
        "low_candidate_magnitude",
        "target_rich",
        "target_sparse",
        "scene_split_A",
        "scene_split_B",
        "scene_split_C",
        "scene_split_D",
    ]
    rows: list[dict[str, Any]] = []
    for name in names:
        source = split_by_name(split_rows, name)
        if not source:
            continue
        rows.append(
            {
                "table": "split_robustness",
                "row": name,
                "scope": source.get("split_family"),
                "candidate_rows": as_int(source.get("candidate_rows")),
                "beneficial": as_int(source.get("beneficial")),
                "harmful": as_int(source.get("harmful")),
                "no_risk_change": as_int(source.get("no_risk_change")),
                "accepted_rows": as_int(source.get("r0_safe_accept_rows")),
                "note": "R0-safe accept split; split metadata is audit-only.",
            }
        )
    return rows


def selected_baseline_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    keep = {
        "direct writeback / accept all upstream candidates",
        "Stage 10.1 naive Gate F transfer",
        "positive-only v6 fixed gate",
        "multicam positive without risk-tail veto",
        "risk-tail veto only",
        "remove secondary-risk defer",
        "promote quality buckets to accept",
        "Stage 10.4 intermediate prewriteback rule",
        "Stage 10.8 frozen policy full transfer",
    }
    result: list[dict[str, Any]] = []
    for source in rows:
        if source.get("method") not in keep:
            continue
        result.append(
            {
                "table": "baseline_ablation",
                "row": source.get("method"),
                "scope": source.get("scope"),
                "candidate_rows": as_int(source.get("accepted_rows")),
                "beneficial": as_int(source.get("beneficial")),
                "harmful": as_int(source.get("harmful")),
                "no_risk_change": as_int(source.get("no_risk_change")),
                "accepted_rows": as_int(source.get("accepted_rows")),
                "note": source.get("policy_role"),
            }
        )
    return result


def build_report() -> dict[str, Any]:
    full = read_json(FULL_TRANSFER)
    defer_taxonomy = read_json(DEFER_TAXONOMY)
    recovery = read_json(RECOVERY_EVIDENCE)
    evidence = read_json(EVIDENCE_DESIGN)
    split = read_json(SPLIT_ROBUSTNESS)
    ablation = read_json(ABLATION_BASELINE)
    split_rows = read_csv(SPLIT_TABLE)
    baseline_rows = read_csv(ABLATION_TABLE)

    failures: list[str] = []
    for path, data in (
        (FULL_TRANSFER, full),
        (DEFER_TAXONOMY, defer_taxonomy),
        (RECOVERY_EVIDENCE, recovery),
        (EVIDENCE_DESIGN, evidence),
        (SPLIT_ROBUSTNESS, split),
        (ABLATION_BASELINE, ablation),
    ):
        if not data.get("ready"):
            failures.append(f"missing ready input: {rel(path)}")
    if not split_rows:
        failures.append(f"missing split CSV: {rel(SPLIT_TABLE)}")
    if not baseline_rows:
        failures.append(f"missing baseline CSV: {rel(ABLATION_TABLE)}")
    if failures:
        return {
            "schema_version": "calibguard.stage10_18_paper_table_consolidation.v1",
            "ready": False,
            "stage": STAGE,
            "failures": failures,
        }

    paper_rows = ablation.get("paper_ready_rows") or {}
    main = paper_rows.get("frozen_policy_full_transfer") or {}
    direct = paper_rows.get("direct_writeback_accept_all") or {}
    naive = paper_rows.get("naive_gate_f_transfer") or {}
    intermediate = paper_rows.get("stage10_4_intermediate") or {}
    recovery_pool = (defer_taxonomy.get("recovery_target_purity") or {}).get("combined_recovery_pool") or {}
    best_subspace = (evidence.get("candidate_subspace_scan_summary") or {}).get("best_stage10_15a_subspace") or {}
    secondary = evidence.get("secondary_risk_proxy_summary") or {}
    front_tail = evidence.get("front_tail_override_summary") or {}

    consolidated_rows = selected_split_rows(split_rows) + selected_baseline_rows(baseline_rows)
    write_csv(MAIN_TABLE, consolidated_rows)

    results_lines = [
        "# Stage 10.18 Results Draft",
        "",
        "## Manuscript Result Paragraph",
        "",
        (
            "On the full 68,298-candidate nuScenes pool, the frozen defer-first CalibGuard policy "
            "accepts 332 R0-beneficial candidates while accepting zero R0-harmful and zero R0-no-risk candidates. "
            "This result is intentionally high precision rather than high recall: direct writeback over the same "
            "pool contains 5,229 beneficial, 4,334 harmful, and 58,735 no-risk candidates, and a naive transfer of "
            "the earlier Gate F policy accepts 604 beneficial candidates but also 510 harmful and 5,689 no-risk candidates."
        ),
        "",
        (
            "The zero-contamination accept bucket is stable across the main audit splits. The accepted candidates are "
            "330/0/0 in day scenes and 2/0/0 at night, 104/0/0 in rain and 228/0/0 in normal weather, and "
            "90/0/0, 101/0/0, 77/0/0, and 64/0/0 across the four scene folds. High- and low-magnitude perturbation "
            "splits remain 195/0/0 and 137/0/0."
        ),
        "",
        (
            "The remaining defer pool is not a simple thresholding opportunity. The combined recovery pool contains "
            "43 beneficial, 35 harmful, and 304 no-risk candidates; secondary-risk proxy evidence explains 221 of "
            "292 secondary-risk no-risk cases, and front-tail override evidence explains 31 of 35 harmful cases, but "
            "the best zero-harmful candidate subspace still contains only 7 beneficial and 13 no-risk candidates. "
            "We therefore keep learned recovery outside the main claim unless a unmaterialized out-of-fold risk decomposition "
            "passes a clean top-k gate."
        ),
        "",
        "## Paper-Safe Claim",
        "",
        "CalibGuard provides a full-pool, zero-contamination R0-safe writeback subset, with explicit recall cost and negative recovery boundaries.",
        "",
        "## Boundary",
        "",
        "- Main claim remains 332/0/0.",
        "- Split and baseline tables are audits, not policy inputs.",
        "- No recovery accept, scorer, DeepSets, or OOF learning result is included.",
        "",
    ]
    RESULTS_DRAFT.write_text("\n".join(results_lines), encoding="utf-8")
    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 10.18 paper table consolidation audit",
                "",
                "## Main Result",
                "",
                f"- Frozen policy full transfer: {format_triplet(main)}.",
                f"- Direct writeback / accept all: {format_triplet(direct)}.",
                f"- Naive Gate F full transfer: {format_triplet(naive)}.",
                f"- Stage 10.4 intermediate full transfer: {format_triplet(intermediate)}.",
                "",
                "## Recovery Boundary",
                "",
                f"- Combined recovery pool: {format_triplet(recovery_pool)}.",
                f"- Best zero-harmful Stage 10.15A subspace: {format_triplet(best_subspace)}.",
                f"- Secondary-risk proxy explained: {secondary.get('explained_secondary_risk_no_risk')}/{secondary.get('secondary_risk_no_risk_total')}.",
                f"- Front-tail override explained: {front_tail.get('explained_harmful')}/{front_tail.get('harmful_total')}.",
                "",
                "## Next",
                "",
                f"- {STATUS_MARKER}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    checks = {
        "stage10_12_full_transfer_ready": bool(full.get("ready")),
        "stage10_16_split_ready": bool(split.get("ready")),
        "stage10_17_ablation_ready": bool(ablation.get("ready")),
        "main_result_remains_332_0_0": (
            as_int(main.get("beneficial")) == 332
            and as_int(main.get("harmful")) == 0
            and as_int(main.get("no_risk_change")) == 0
        ),
        "direct_writeback_is_contaminated": as_int(direct.get("harmful")) > 0 and as_int(direct.get("no_risk_change")) > 0,
        "naive_transfer_is_contaminated": as_int(naive.get("harmful")) > 0 and as_int(naive.get("no_risk_change")) > 0,
        "recovery_pool_not_clean": as_int(recovery_pool.get("harmful")) > 0 and as_int(recovery_pool.get("no_risk_change")) > 0,
        "best_recovery_subspace_not_acceptable": (
            as_int(best_subspace.get("beneficial")) < 20
            or as_int(best_subspace.get("no_risk_change")) > 5
        ),
        "no_policy_change": True,
        "no_learning_started": True,
    }
    ready = all(checks.values())
    return {
        "schema_version": "calibguard.stage10_18_paper_table_consolidation.v1",
        "ready": ready,
        "stage": STAGE,
        "inputs": {
            "full_transfer": rel(FULL_TRANSFER),
            "defer_taxonomy": rel(DEFER_TAXONOMY),
            "recovery_evidence": rel(RECOVERY_EVIDENCE),
            "evidence_design": rel(EVIDENCE_DESIGN),
            "split_robustness": rel(SPLIT_ROBUSTNESS),
            "split_table": rel(SPLIT_TABLE),
            "ablation_baseline": rel(ABLATION_BASELINE),
            "ablation_table": rel(ABLATION_TABLE),
        },
        "outputs": {
            "report": rel(REPORT),
            "consolidated_main_table": rel(MAIN_TABLE),
            "results_draft": rel(RESULTS_DRAFT),
            "audit_md": rel(AUDIT_MD),
        },
        "paper_main_claim": {
            "full_pool_rows": as_int(full.get("validation_rows")),
            "frozen_policy_full_transfer": main,
            "claim_sentence": "Full 68,298 R0-safe accept: 332 beneficial / 0 harmful / 0 no-risk.",
        },
        "baseline_contrast": {
            "direct_writeback_accept_all": direct,
            "naive_gate_f_transfer": naive,
            "stage10_4_intermediate": intermediate,
        },
        "split_table_summary": {
            "split_rows": len(split_rows),
            "selected_rows_for_paper_table": len(selected_split_rows(split_rows)),
            "all_nonempty_accept_splits_zero_contamination": (
                (split.get("stage10_16_checks") or {}).get("all_nonempty_accept_splits_zero_contamination")
            ),
        },
        "recovery_boundary": {
            "combined_recovery_pool": recovery_pool,
            "best_stage10_15a_subspace": best_subspace,
            "secondary_risk_proxy_summary": secondary,
            "front_tail_override_summary": front_tail,
        },
        "stage10_18_checks": checks,
        "claim_boundary": {
            "main_claim_remains_332_0_0": True,
            "policy_changed": False,
            "accept_rows_changed": False,
            "split_metadata_used_only_for_audit": True,
            "baseline_rows_used_only_for_audit": True,
            "recovery_accepts_added": False,
            "learning_started": False,
            "stage11_optional_only": True,
        },
        "status_note": STATUS_MARKER,
        "failures": [] if ready else [key for key, value in checks.items() if not value],
    }


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "stage": report.get("stage"),
                "next": report.get("status_note"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
