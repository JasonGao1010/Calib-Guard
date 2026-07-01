#!/usr/bin/env python3
"""Audit Stage 16 rule-complement expansion with labels as evaluation only."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

MANIFEST_REPORT = OUTPUTS / "stage16_observable_manifest_report.json"
COMPLEMENT_FREEZE = OUTPUTS / "stage16_complement_index_freeze.json"
UTILITY_AUDIT = OUTPUTS / "stage16_utility_normalization_audit.json"
INVARIANCE_REPORT = OUTPUTS / "stage16_invariance_sensitivity_report.json"
MASK_AUDIT = OUTPUTS / "stage16_mask_alignment_audit.json"
TRAINING_REPORT = OUTPUTS / "stage16_training_report.json"
SCORES = OUTPUTS / "stage16_training_scores.csv"
FROZEN_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"

EXPANSION_CURVE = OUTPUTS / "stage16_rule_complement_expansion_curve.csv"
FINAL_AUDIT = OUTPUTS / "stage16_final_audit_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")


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
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_policy_rows() -> dict[str, dict[str, Any]]:
    payload = read_json(FROZEN_POLICY_TABLE)
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
    return {str(row.get("candidate_id") or ""): row for row in rows if row.get("candidate_id")}


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", default="1,2,5,10,20,50,100,200")
    args = parser.parse_args()

    failures: list[str] = []
    for path in (
        MANIFEST_REPORT,
        COMPLEMENT_FREEZE,
        UTILITY_AUDIT,
        INVARIANCE_REPORT,
        MASK_AUDIT,
        TRAINING_REPORT,
        SCORES,
        FROZEN_POLICY_TABLE,
    ):
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")

    manifest = read_json(MANIFEST_REPORT)
    complement = read_json(COMPLEMENT_FREEZE)
    utility = read_json(UTILITY_AUDIT)
    invariance = read_json(INVARIANCE_REPORT)
    mask = read_json(MASK_AUDIT)
    training = read_json(TRAINING_REPORT)
    if not bool(manifest.get("ready")):
        failures.append("Stage 16 observable manifest is not ready")
    if not bool(complement.get("ready")):
        failures.append("Stage 16 complement freeze is not ready")
    if not bool(utility.get("ready")):
        failures.append("Stage 16 utility normalization audit is not ready")
    if not bool(invariance.get("ready")):
        failures.append("Stage 16 invariance sensitivity audit is not ready")
    if not bool(mask.get("ready")):
        failures.append("Stage 16 mask alignment audit is not ready")
    if not bool(training.get("ready")):
        failures.append("Stage 16 training report is not ready")

    policy_by_id = load_policy_rows()
    score_rows = read_csv(SCORES)
    annotated: list[dict[str, Any]] = []
    missing_labels = 0
    for row in score_rows:
        candidate_id = str(row.get("candidate_id") or "")
        policy = policy_by_id.get(candidate_id)
        if not policy:
            missing_labels += 1
            continue
        annotated.append({**row, **policy})

    baseline_rows = [
        row for row in policy_by_id.values()
        if str(row.get("stage10_9_policy_bucket") or "") == "R0_safe_accept"
    ]
    baseline_counts = label_counts(baseline_rows)
    baseline_preserved = (
        len(baseline_rows) == 332
        and baseline_counts.get("beneficial") == 332
        and baseline_counts.get("harmful") == 0
        and baseline_counts.get("no_risk_change") == 0
    )
    if not baseline_preserved:
        failures.append("frozen 332/0/0 baseline is not preserved in policy table")

    complement_rows = [
        row for row in annotated
        if str(row.get("in_frozen_complement") or "").lower() == "true"
    ]
    ranked = sorted(
        complement_rows,
        key=lambda row: float(row.get("p_accept_complement_softmax") or 0.0),
        reverse=True,
    )
    ks = [int(part) for part in args.ks.split(",") if part.strip()]
    curve_rows: list[dict[str, Any]] = []
    best_zero_harmful_delta = 0
    best_zero_harmful_zero_norisk_delta = 0
    first_harmful_rank: int | None = None
    running = Counter()
    for rank, row in enumerate(ranked, start=1):
        label = str(row.get("R0_label_for_audit") or "missing")
        running[label] += 1
        if label == "harmful" and first_harmful_rank is None:
            first_harmful_rank = rank
        if running["harmful"] == 0:
            best_zero_harmful_delta = rank
            if running["no_risk_change"] == 0:
                best_zero_harmful_zero_norisk_delta = rank
    for k in ks:
        selected = ranked[: min(k, len(ranked))]
        counts = label_counts(selected)
        curve_rows.append(
            {
                "baseline_accept": 332,
                "delta_k": k,
                "evaluated_delta_rows": len(selected),
                "learned_accept_total": 332 + len(selected),
                "delta_beneficial": counts["beneficial"],
                "delta_harmful": counts["harmful"],
                "delta_no_risk_change": counts["no_risk_change"],
                "delta_harmful_zero": counts["harmful"] == 0,
                "delta_no_risk_zero": counts["no_risk_change"] == 0,
                "baseline_preserved": baseline_preserved,
                "policy_action": "audit_only_no_policy_merge",
            }
        )
    write_csv(
        EXPANSION_CURVE,
        curve_rows,
        [
            "baseline_accept",
            "delta_k",
            "evaluated_delta_rows",
            "learned_accept_total",
            "delta_beneficial",
            "delta_harmful",
            "delta_no_risk_change",
            "delta_harmful_zero",
            "delta_no_risk_zero",
            "baseline_preserved",
            "policy_action",
        ],
    )

    training_locks = training.get("implementation_locks") or {}
    score_diagnostics = ((training.get("training") or {}).get("score_diagnostics") or {})
    complement_source = str(complement.get("complement_source") or "strict")
    strong_expansion_claim_eligible = bool(complement.get("strong_expansion_claim_eligible"))
    softmax_mass_off = score_diagnostics.get("softmax_mass_off_complement")
    if softmax_mass_off is None:
        softmax_mass_off = 1.0
    hard_lock_checks = {
        "no_cross_scene_statistics_accumulation": bool(
            (utility.get("hard_locks") or {}).get("no_cross_scene_running_mean_or_ema")
        ),
        "softmax_mass_only_on_complement": abs(float(softmax_mass_off)) <= 1e-12,
        "core_safe_332_excluded_from_training": bool(
            training_locks.get("core_safe_332_excluded_from_optimization")
        ),
        "core_safe_332_excluded_from_softmax": bool(
            training_locks.get("core_safe_332_excluded_from_softmax_domain")
        ),
        "no_memory_bank": bool(training_locks.get("no_memory_bank")),
        "no_contrastive_negatives": bool(training_locks.get("no_contrastive_negatives")),
        "complement_indices_precomputed": bool(training_locks.get("complement_indices_precomputed")),
        "mask_alignment_ready": bool(mask.get("ready")),
        "invariance_ready": bool(invariance.get("ready")),
        "diagnostic_fallback_not_reported_as_strong_claim": (
            complement_source == "strict" or not strong_expansion_claim_eligible
        ),
    }
    if not all(hard_lock_checks.values()):
        failures.append("one or more Stage 16 implementation locks failed")

    if not strong_expansion_claim_eligible:
        claim_status = "diagnostic_or_empty_complement_smoke_only_no_strong_expansion_claim"
    elif best_zero_harmful_delta > 0 and best_zero_harmful_zero_norisk_delta > 0:
        claim_status = "strong_rule_complement_candidate"
    elif best_zero_harmful_delta > 0:
        claim_status = "quality_only_or_partial_candidate"
    else:
        claim_status = "no_safe_rule_complement_expansion_from_current_smoke"

    report = {
        "schema_version": "calibguard.stage16_final_audit.v1",
        "stage": "stage16_rule_complement_expansion_audit",
        "ready": not failures,
        "inputs": {
            "manifest_report": rel(MANIFEST_REPORT),
            "complement_index_freeze": rel(COMPLEMENT_FREEZE),
            "utility_normalization_audit": rel(UTILITY_AUDIT),
            "invariance_sensitivity_report": rel(INVARIANCE_REPORT),
            "mask_alignment_audit": rel(MASK_AUDIT),
            "training_report": rel(TRAINING_REPORT),
            "training_scores": rel(SCORES),
            "frozen_policy_table_for_audit_only": rel(FROZEN_POLICY_TABLE),
        },
        "outputs": {
            "expansion_curve": rel(EXPANSION_CURVE),
        },
        "baseline": {
            "rows": len(baseline_rows),
            "label_counts": baseline_counts,
            "baseline_preserved": baseline_preserved,
        },
        "label_coverage": {
            "score_rows": len(score_rows),
            "rows_with_policy_labels": len(annotated),
            "missing_policy_labels": missing_labels,
            "complement_rows_ranked": len(ranked),
        },
        "rule_complement_expansion": {
            "complement_source": complement_source,
            "strict_complement_rows": len(complement.get("strict_complement_indices") or []),
            "diagnostic_complement_rows": len(complement.get("diagnostic_complement_indices") or []),
            "strong_expansion_claim_eligible": strong_expansion_claim_eligible,
            "first_harmful_rank": first_harmful_rank,
            "best_zero_harmful_delta": best_zero_harmful_delta,
            "best_zero_harmful_zero_norisk_delta": best_zero_harmful_zero_norisk_delta,
            "claim_status": claim_status,
        },
        "hard_lock_checks": hard_lock_checks,
        "claim_boundary": {
            "labels_used_only_for_final_audit": True,
            "offline_side_route_only": True,
            "calibguard_rule_changed": False,
            "new_accepts_merged_to_main_table": False,
            "full_audit_threshold_tuned": False,
            "original_332_accept_removed": False,
        },
        "research_judgment": (
            "Stage 16 audits whether an observable-only side-route can rank rule-complement "
            "candidates without changing the frozen CalibGuard-Rule baseline."
        ),
        "status_note": (
            "scale_stage16_training_or_keep_as_smoke_boundary_based_on_expansion_curve"
        ),
        "failures": failures,
    }
    write_json(FINAL_AUDIT, report)


if __name__ == "__main__":
    main()
