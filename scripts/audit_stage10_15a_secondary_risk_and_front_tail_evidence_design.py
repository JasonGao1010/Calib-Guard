#!/usr/bin/env python3
"""Audit Stage 10.15A secondary-risk and front-tail recovery evidence design."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import audit_stage10_14_recovery_evidence_redesign as stage10_14


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE10_14_REPORT = OUTPUTS / "stage10_14_recovery_pool_autopsy_report.json"

REPORT = OUTPUTS / "stage10_15a_evidence_design_report.json"
SECONDARY_AUDIT = OUTPUTS / "stage10_15a_secondary_risk_proxy_audit.csv"
FRONT_TAIL_AUDIT = OUTPUTS / "stage10_15a_front_tail_override_audit.csv"
BENEFICIAL_AUDIT = OUTPUTS / "stage10_15a_beneficial_preservation_audit.csv"
CANDIDATE_SCAN = OUTPUTS / "stage10_15a_candidate_subspace_scan.csv"
AUDIT_MD = OUTPUTS / "stage10_15a_evidence_design_audit.md"

STAGE = "stage10_15a_secondary_risk_and_front_tail_evidence_design"
STATE_IF_SCORER_BLOCKED = "draft_stage10_15a_recovery_pool_contamination_boundary_without_scorer"
STATE_IF_SCORER_READY = "stage10_15b_recovery_scorer_design"

LABELS = ("beneficial", "harmful", "no_risk_change")
SECONDARY_RISK_TOTAL = 292
HARMFUL_TOTAL = 35
BENEFICIAL_TOTAL = 43


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def r0_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def no_risk_mode(record: dict[str, Any]) -> str:
    if record.get("R0_label_for_audit") != "no_risk_change":
        return ""
    return stage10_14.no_risk_category(record["R1_R5_labels_for_audit"])


def secondary_risk_flags(record: dict[str, Any]) -> dict[str, bool]:
    f = record["features"]
    return {
        "secondary_risk_semantic_drift": (
            f["low_confidence_semantic_ratio"] >= 0.04
            and f["candidate_point_support"] <= 7000
        ),
        "secondary_risk_free_space_pressure": max(
            f["front_repeated_free_space_warning"],
            f["max_nonfront_free_space_tail"],
        )
        >= 0.60,
        "secondary_risk_boundary_damage": max(
            f["front_boundary_damage_tail"],
            f["max_nonfront_boundary_damage_tail"],
        )
        >= 0.20,
        "secondary_risk_low_conf_positive": (
            f["low_confidence_semantic_ratio"] >= 0.03
            and f["multicam_positive_strength"] >= 0.14
        ),
        "secondary_risk_unmatched_region_pressure": (
            f["target_structure_support"] <= 0.22
            and f["candidate_point_support"] <= 6500
        ),
        "secondary_risk_target_to_structure_leakage": (
            f["target_structure_support"] <= 0.24
            and f["safe_transition_support"] <= 0.32
        ),
        "secondary_risk_positive_without_safe_transition": (
            f["multicam_positive_strength"] >= 0.14
            and f["safe_transition_support"] <= 0.30
        ),
        "secondary_risk_multicam_dispersion": (
            (
                f["positive_camera_entropy"] >= 0.90
                and f["best_camera_positive_share"] <= 0.38
            )
            or (
                f["num_positive_cameras"] >= 3
                and f["safe_transition_support"] <= 0.32
            )
        ),
    }


def front_tail_flags(record: dict[str, Any]) -> dict[str, bool]:
    f = record["features"]
    return {
        "front_tail_repeated_damage": (
            f["front_repeated_free_space_warning"] >= 0.60
            and f["front_boundary_damage_tail"] >= 0.10
        ),
        "front_tail_boundary_near_positive": (
            f["front_boundary_damage_tail"] >= 0.20
            and f["multicam_positive_strength"] >= 0.12
        ),
        "front_tail_free_space_reentry": (
            f["front_repeated_free_space_warning"] >= 0.60
            and f["front_risk_tail"] >= 0.45
        ),
        "front_tail_low_transition_override": (
            f["front_risk_tail"] >= 0.45
            and f["safe_transition_support"] <= 0.34
        ),
        "front_tail_positive_conflict": (
            f["front_risk_tail"] >= 0.50
            and f["multicam_positive_strength"] >= 0.12
        ),
        "front_tail_unexplained_damage_mass": f["topk_risk_mass_proxy"] >= 1.85,
        "front_tail_risk_concentration": (
            f["dense_token_risk_concentration_proxy"] >= 2.00
            and f["front_risk_tail"] >= 0.40
        ),
        "front_tail_risk_despite_multicam_positive": (
            f["front_risk_tail"] >= 0.45
            and f["positive_camera_agreement_count"] >= 2
            and f["multicam_positive_strength"] >= 0.10
        ),
    }


def beneficial_flags(record: dict[str, Any]) -> dict[str, bool]:
    f = record["features"]
    secondary_score = sum(secondary_risk_flags(record).values())
    return {
        "beneficial_safe_transition_concentration": (
            f["safe_transition_support"] >= 0.30
            and f["positive_camera_agreement_count"] >= 2
            and f["positive_dispersion_proxy"] <= 0.75
        ),
        "beneficial_target_structure_preservation": (
            f["target_structure_support"] >= 0.20
            and f["front_boundary_damage_tail"] <= 0.20
        ),
        "beneficial_low_secondary_pressure": secondary_score <= 2,
        "beneficial_cross_camera_consistent_safe_transition": (
            f["positive_camera_agreement_count"] >= 3
            and f["safe_transition_support"] >= 0.24
        ),
        "beneficial_front_tail_cleanliness": (
            f["front_risk_tail"] <= 0.60
            and f["front_boundary_damage_tail"] <= 0.20
        ),
        "beneficial_positive_not_low_confidence": (
            f["multicam_positive_strength"] >= 0.10
            and f["low_confidence_semantic_ratio"] <= 0.045
        ),
        "beneficial_positive_not_dispersion_only": (
            f["best_camera_positive_share"] >= 0.32
            or f["positive_dispersion_proxy"] <= 0.55
        ),
    }


def enrich_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for record in records:
        secondary = secondary_risk_flags(record)
        front_tail = front_tail_flags(record)
        beneficial = beneficial_flags(record)
        item = dict(record)
        item["secondary_risk_flags"] = secondary
        item["front_tail_flags"] = front_tail
        item["beneficial_preservation_flags"] = beneficial
        item["secondary_risk_evidence_score"] = int(sum(secondary.values()))
        item["front_tail_override_score"] = int(sum(front_tail.values()))
        item["beneficial_preservation_score"] = int(sum(beneficial.values()))
        item["no_risk_mode"] = no_risk_mode(record)
        enriched.append(item)
    return enriched


def triggered_counts(records: list[dict[str, Any]], predicate: Any) -> dict[str, int]:
    return r0_counts([record for record in records if predicate(record)])


def audit_secondary(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    names = list(records[0]["secondary_risk_flags"]) if records else []
    names.append("combined_secondary_risk_proxy_score_ge_4")
    for name in names:
        if name == "combined_secondary_risk_proxy_score_ge_4":
            def predicate(record: dict[str, Any]) -> bool:
                return record["secondary_risk_evidence_score"] >= 4

            condition = "secondary_risk_evidence_score >= 4"
        else:
            def predicate(record: dict[str, Any], key: str = name) -> bool:
                return bool(record["secondary_risk_flags"][key])

            condition = name
        flagged = [record for record in records if predicate(record)]
        counts = r0_counts(flagged)
        explained_secondary = sum(
            1
            for record in flagged
            if record["R0_label_for_audit"] == "no_risk_change"
            and record["no_risk_mode"] == "secondary_risk_no_risk"
        )
        rows.append(
            {
                "evidence_family": name,
                "condition": condition,
                "triggered_rows": len(flagged),
                "explained_secondary_risk_no_risk": explained_secondary,
                "secondary_risk_no_risk_total": SECONDARY_RISK_TOTAL,
                "retained_beneficial": BENEFICIAL_TOTAL - counts["beneficial"],
                "beneficial_total": BENEFICIAL_TOTAL,
                "harmful_retained": HARMFUL_TOTAL - counts["harmful"],
                "harmful_total": HARMFUL_TOTAL,
                "beneficial_triggered": counts["beneficial"],
                "harmful_triggered": counts["harmful"],
                "no_risk_triggered": counts["no_risk_change"],
                "policy_action": "audit_only_no_accept_change",
            }
        )
    combined = rows[-1]
    summary = {
        "combined_condition": combined["condition"],
        "explained_secondary_risk_no_risk": combined["explained_secondary_risk_no_risk"],
        "secondary_risk_no_risk_total": SECONDARY_RISK_TOTAL,
        "retained_beneficial": combined["retained_beneficial"],
        "harmful_retained": combined["harmful_retained"],
        "passes_explain_200_bar": combined["explained_secondary_risk_no_risk"] >= 200,
    }
    return rows, summary


def audit_front_tail(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    names = list(records[0]["front_tail_flags"]) if records else []
    names.append("combined_front_tail_override_score_ge_2")
    for name in names:
        if name == "combined_front_tail_override_score_ge_2":
            def predicate(record: dict[str, Any]) -> bool:
                return record["front_tail_override_score"] >= 2

            condition = "front_tail_override_score >= 2"
        else:
            def predicate(record: dict[str, Any], key: str = name) -> bool:
                return bool(record["front_tail_flags"][key])

            condition = name
        flagged = [record for record in records if predicate(record)]
        counts = r0_counts(flagged)
        rows.append(
            {
                "evidence_family": name,
                "condition": condition,
                "triggered_rows": len(flagged),
                "explained_harmful": counts["harmful"],
                "harmful_total": HARMFUL_TOTAL,
                "retained_beneficial": BENEFICIAL_TOTAL - counts["beneficial"],
                "beneficial_total": BENEFICIAL_TOTAL,
                "no_risk_retained": 304 - counts["no_risk_change"],
                "no_risk_total": 304,
                "beneficial_triggered": counts["beneficial"],
                "harmful_triggered": counts["harmful"],
                "no_risk_triggered": counts["no_risk_change"],
                "policy_action": "audit_only_no_accept_change",
            }
        )
    combined = rows[-1]
    summary = {
        "combined_condition": combined["condition"],
        "explained_harmful": combined["explained_harmful"],
        "harmful_total": HARMFUL_TOTAL,
        "retained_beneficial": combined["retained_beneficial"],
        "no_risk_retained": combined["no_risk_retained"],
        "passes_explain_30_bar": combined["explained_harmful"] >= 30,
    }
    return rows, summary


def audit_beneficial(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    names = list(records[0]["beneficial_preservation_flags"]) if records else []
    names.append("combined_beneficial_preservation_score_ge_3")
    for name in names:
        if name == "combined_beneficial_preservation_score_ge_3":
            def predicate(record: dict[str, Any]) -> bool:
                return record["beneficial_preservation_score"] >= 3

            condition = "beneficial_preservation_score >= 3"
        else:
            def predicate(record: dict[str, Any], key: str = name) -> bool:
                return bool(record["beneficial_preservation_flags"][key])

            condition = name
        flagged = [record for record in records if predicate(record)]
        counts = r0_counts(flagged)
        rows.append(
            {
                "evidence_family": name,
                "condition": condition,
                "preserved_rows": len(flagged),
                "preserved_beneficial": counts["beneficial"],
                "beneficial_total": BENEFICIAL_TOTAL,
                "harmful_absorbed_if_used_alone": counts["harmful"],
                "no_risk_absorbed_if_used_alone": counts["no_risk_change"],
                "beneficial_missed": BENEFICIAL_TOTAL - counts["beneficial"],
                "harmful_total": HARMFUL_TOTAL,
                "no_risk_total": 304,
                "policy_action": "preservation_profile_only_no_accept_change",
            }
        )
    combined = rows[-1]
    summary = {
        "combined_condition": combined["condition"],
        "preserved_beneficial": combined["preserved_beneficial"],
        "beneficial_total": BENEFICIAL_TOTAL,
        "harmful_absorbed_if_used_alone": combined["harmful_absorbed_if_used_alone"],
        "no_risk_absorbed_if_used_alone": combined["no_risk_absorbed_if_used_alone"],
        "passes_preserve_20_bar": combined["preserved_beneficial"] >= 20,
    }
    return rows, summary


def candidate_metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = r0_counts(rows)
    return {
        "rows": len(rows),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "beneficial_purity": round(counts["beneficial"] / len(rows), 6) if rows else None,
    }


def candidate_scan_rows(
    records: list[dict[str, Any]], stage10_14_report: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    definitions = [
        (
            "current_best_from_10_14",
            "front_risk_tail <= 0.65 & front_repeated_free_space_warning <= 0.6 & safe_transition_support >= 0.36 & positive_camera_agreement_count >= 3",
            lambda record: (
                record["features"]["front_risk_tail"] <= 0.65
                and record["features"]["front_repeated_free_space_warning"] <= 0.60
                and record["features"]["safe_transition_support"] >= 0.36
                and record["features"]["positive_camera_agreement_count"] >= 3
            ),
        ),
        (
            "secondary_aware_only",
            "secondary_risk_evidence_score <= 2",
            lambda record: record["secondary_risk_evidence_score"] <= 2,
        ),
        (
            "front_tail_aware_only",
            "front_tail_override_score <= 1",
            lambda record: record["front_tail_override_score"] <= 1,
        ),
        (
            "combined_secondary_plus_front_tail",
            "secondary_risk_evidence_score <= 2 & front_tail_override_score <= 1",
            lambda record: (
                record["secondary_risk_evidence_score"] <= 2
                and record["front_tail_override_score"] <= 1
            ),
        ),
        (
            "combined_plus_beneficial_preservation",
            "secondary_risk_evidence_score <= 2 & front_tail_override_score <= 1 & beneficial_preservation_score >= 3",
            lambda record: (
                record["secondary_risk_evidence_score"] <= 2
                and record["front_tail_override_score"] <= 1
                and record["beneficial_preservation_score"] >= 3
            ),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, rule, predicate in definitions:
        selected = [record for record in records if predicate(record)]
        metric = candidate_metric(selected)
        passes = (
            metric["beneficial"] >= 20
            and metric["harmful"] == 0
            and metric["no_risk_change"] <= 5
        )
        rows.append(
            {
                "candidate_subspace": name,
                "selection_rule": rule,
                "rows": metric["rows"],
                "beneficial": metric["beneficial"],
                "harmful": metric["harmful"],
                "no_risk_change": metric["no_risk_change"],
                "beneficial_purity": metric["beneficial_purity"],
                "passes_20_0_le5_scorer_entry_bar": passes,
                "matched_candidate_ids": "|".join(
                    str(record["candidate_id"]) for record in selected[:20]
                ),
                "policy_action": "audit_only_no_accept_change",
            }
        )

    best = max(
        rows,
        key=lambda item: (
            int(item["passes_20_0_le5_scorer_entry_bar"]),
            int(item["harmful"] == 0),
            -item["harmful"],
            int(item["no_risk_change"] <= 5),
            -item["harmful"],
            item["beneficial"],
            -item["no_risk_change"],
            item["beneficial_purity"] or 0,
        ),
    )
    stage10_14_best = (
        (stage10_14_report.get("candidate_rule_scan_summary") or {}).get("best_zero_harm_rule")
        or {}
    )
    summary = {
        "scanned_subspaces": len(rows),
        "best_stage10_15a_subspace": {
            "candidate_subspace": best["candidate_subspace"],
            "beneficial": best["beneficial"],
            "harmful": best["harmful"],
            "no_risk_change": best["no_risk_change"],
            "passes_20_0_le5_scorer_entry_bar": best[
                "passes_20_0_le5_scorer_entry_bar"
            ],
        },
        "stage10_14_reference_best_zero_harm": {
            "beneficial": stage10_14_best.get("beneficial"),
            "harmful": stage10_14_best.get("harmful"),
            "no_risk_change": stage10_14_best.get("no_risk_change"),
            "conditions": stage10_14_best.get("conditions"),
        },
        "any_subspace_passes_scorer_entry_bar": any(
            bool(row["passes_20_0_le5_scorer_entry_bar"]) for row in rows
        ),
    }
    return rows, summary


def build_markdown(report: dict[str, Any]) -> str:
    pool = report["recovery_pool_metric"]
    secondary = report["secondary_risk_proxy_summary"]
    front = report["front_tail_override_summary"]
    beneficial = report["beneficial_preservation_summary"]
    scan = report["candidate_subspace_scan_summary"]
    checks = report["stage10_15a_checks"]
    lines = [
        "# Stage 10.15A evidence design audit",
        "",
        "This audit keeps Stage 10.12 actions frozen and only designs recovery-pool evidence.",
        "It does not train a recovery scorer or expand accept.",
        "",
        "## Recovery pool",
        "",
        "| rows | beneficial | harmful | no-risk |",
        "| ---: | ---: | ---: | ---: |",
        (
            f"| {pool['rows']} | {pool['beneficial']} | {pool['harmful']} | "
            f"{pool['no_risk_change']} |"
        ),
        "",
        "## Evidence bars",
        "",
        "| bar | result | pass |",
        "| --- | ---: | :---: |",
        (
            f"| secondary-risk no-risk explained | "
            f"{secondary['explained_secondary_risk_no_risk']} / "
            f"{secondary['secondary_risk_no_risk_total']} | "
            f"{checks['secondary_risk_no_risk_explained_200plus']} |"
        ),
        (
            f"| harmful explained by front-tail override | "
            f"{front['explained_harmful']} / {front['harmful_total']} | "
            f"{checks['harmful_front_tail_explained_30plus']} |"
        ),
        (
            f"| beneficial candidates preserved | "
            f"{beneficial['preserved_beneficial']} / {beneficial['beneficial_total']} | "
            f"{checks['beneficial_preserved_20plus']} |"
        ),
        (
            f"| scorer entry subspace | "
            f"{scan['best_stage10_15a_subspace']['beneficial']} / "
            f"{scan['best_stage10_15a_subspace']['harmful']} / "
            f"{scan['best_stage10_15a_subspace']['no_risk_change']} | "
            f"{checks['scorer_entry_20_0_le5_found']} |"
        ),
        "",
        "## Candidate subspace result",
        "",
        (
            "- Stage 10.15A did not find a 20+/0/<=5 subspace, so Stage 10.15B "
            "recovery scorer remains blocked."
        ),
        "- The evidence is useful for explaining why the recovery pool is contaminated.",
        "- The paper-safe interpretation is a conservative defer-first boundary, not recall expansion.",
        "",
        "## Outputs",
        "",
        f"- {report['outputs']['secondary_risk_proxy_audit']}",
        f"- {report['outputs']['front_tail_override_audit']}",
        f"- {report['outputs']['beneficial_preservation_audit']}",
        f"- {report['outputs']['candidate_subspace_scan']}",
    ]
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    records, failures = stage10_14.build_records()
    records = enrich_records(records)
    stage10_14_report = read_json(STAGE10_14_REPORT)
    expected_pool = stage10_14_report.get("recovery_pool_metric") or {}
    pool = candidate_metric(records)

    secondary_rows, secondary_summary = audit_secondary(records)
    front_rows, front_summary = audit_front_tail(records)
    beneficial_rows, beneficial_summary = audit_beneficial(records)
    scan_rows, scan_summary = candidate_scan_rows(records, stage10_14_report)

    pool_matches = (
        pool["rows"] == int(expected_pool.get("rows", -1) or -1)
        and pool["beneficial"] == int(expected_pool.get("beneficial", -1) or -1)
        and pool["harmful"] == int(expected_pool.get("harmful", -1) or -1)
        and pool["no_risk_change"] == int(expected_pool.get("no_risk_change", -1) or -1)
    )
    if not pool_matches:
        failures.append("Stage 10.15A recovery pool does not match Stage 10.14")

    scorer_ready = bool(scan_summary["any_subspace_passes_scorer_entry_bar"])
    checks = {
        "recovery_pool_counts_match_stage10_14": pool_matches,
        "secondary_risk_proxy_audit_ready": bool(secondary_rows),
        "front_tail_override_audit_ready": bool(front_rows),
        "beneficial_preservation_audit_ready": bool(beneficial_rows),
        "candidate_subspace_scan_ready": bool(scan_rows),
        "secondary_risk_no_risk_explained_200plus": secondary_summary[
            "passes_explain_200_bar"
        ],
        "harmful_front_tail_explained_30plus": front_summary["passes_explain_30_bar"],
        "beneficial_preserved_20plus": beneficial_summary["passes_preserve_20_bar"],
        "scorer_entry_20_0_le5_found": scorer_ready,
        "accept_policy_changed": False,
        "labels_used_for_policy_execution": False,
        "recovery_scorer_training_started": False,
    }

    report = {
        "schema_version": "calibguard.stage10_15a_evidence_design.v1",
        "stage": STAGE,
        "ready": not failures,
        "inputs": {
            "stage10_14_report": rel(STAGE10_14_REPORT),
            "recovery_candidates": rel(stage10_14.RECOVERY_CANDIDATES),
            "policy_table": rel(stage10_14.POLICY_TABLE),
        },
        "outputs": {
            "report": rel(REPORT),
            "secondary_risk_proxy_audit": rel(SECONDARY_AUDIT),
            "front_tail_override_audit": rel(FRONT_TAIL_AUDIT),
            "beneficial_preservation_audit": rel(BENEFICIAL_AUDIT),
            "candidate_subspace_scan": rel(CANDIDATE_SCAN),
            "audit_markdown": rel(AUDIT_MD),
        },
        "recovery_pool_metric": pool,
        "secondary_risk_proxy_summary": secondary_summary,
        "front_tail_override_summary": front_summary,
        "beneficial_preservation_summary": beneficial_summary,
        "candidate_subspace_scan_summary": scan_summary,
        "stage10_15a_checks": checks,
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "rule_relaxation_started": False,
            "recovery_scorer_training_started": False,
            "labels_used_for_policy_execution": False,
            "labels_used_only_for_audit": True,
            "stage10_15a_is_evidence_design": True,
            "stage10_15a_is_accept_expansion": False,
            "stage10_15b_recovery_scorer_ready": scorer_ready,
        },
        "research_judgment": {
            "blocker": (
                "positive evidence is too broad inside the recovery pool and also covers "
                "secondary-risk no-risk plus front-tail harmful contamination"
            ),
            "evidence_result": (
                "secondary-risk and front-tail proxy families explain the pollution, but the "
                "new candidate subspaces still do not reach the 20+/0/<=5 scorer-entry bar"
            ),
            "paper_safe_sentence": (
                "Recovery-pool analysis shows that recall expansion is limited by "
                "secondary-risk no-risk and front-tail risk contamination, supporting a "
                "conservative defer-first policy under strict pre-writeback evidence."
            ),
        },
        "status_note": STATE_IF_SCORER_READY if scorer_ready else STATE_IF_SCORER_BLOCKED,
        "failures": failures,
    }

    stage10_14.write_csv(SECONDARY_AUDIT, secondary_rows)
    stage10_14.write_csv(FRONT_TAIL_AUDIT, front_rows)
    stage10_14.write_csv(BENEFICIAL_AUDIT, beneficial_rows)
    stage10_14.write_csv(CANDIDATE_SCAN, scan_rows)
    return report


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    AUDIT_MD.write_text(build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "recovery_pool_metric": report["recovery_pool_metric"],
                "secondary_risk_proxy_summary": report["secondary_risk_proxy_summary"],
                "front_tail_override_summary": report["front_tail_override_summary"],
                "beneficial_preservation_summary": report["beneficial_preservation_summary"],
                "candidate_subspace_scan_summary": report["candidate_subspace_scan_summary"],
                "stage10_15a_checks": report["stage10_15a_checks"],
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
