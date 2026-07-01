#!/usr/bin/env python3
"""Build Stage 12.1 risk-coverage curves for CVPR-facing comparison.

This audit does not change the frozen policy. It ranks the existing full
candidate pool with several pre-writeback scores and reports how quickly
harmful/no-risk contamination enters as coverage grows.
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
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
ABLATION_REPORT = OUTPUTS / "stage10_17_paper_ablation_and_baseline_report.json"
ABLATION_TABLE = OUTPUTS / "stage10_17_full_baseline_ablation_table.csv"
STAGE11_1_REPORT = OUTPUTS / "stage11_1_policy_distillation_surrogate_report.json"
STAGE11_1_OOF = OUTPUTS / "stage11_1_policy_distillation_oof_predictions.csv"
BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"

REPORT = OUTPUTS / "stage12_1_risk_coverage_curves.json"
CURVE_CSV = OUTPUTS / "stage12_1_risk_coverage_curves.csv"
AUDIT_MD = OUTPUTS / "stage12_1_risk_coverage_curves.md"

LABELS = ("beneficial", "harmful", "no_risk_change")
K_POINTS = (1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 332, 500, 1000, 2000, 5000, 10000, 20000, 68298)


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
        writer.writerows(rows)


def as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def nested_float(row: dict[str, Any], container: str, key: str) -> float | None:
    value = row.get(container)
    if isinstance(value, dict):
        return as_float(value.get(key))
    return None


def row_label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def summarize_rows(rows: list[dict[str, Any]], full_beneficial: int) -> dict[str, Any]:
    counts = Counter(row_label(row) for row in rows)
    accepted = len(rows)
    harmful = int(counts.get("harmful", 0))
    no_risk = int(counts.get("no_risk_change", 0))
    beneficial = int(counts.get("beneficial", 0))
    contamination = harmful + no_risk
    return {
        "accepted_rows": accepted,
        "beneficial": beneficial,
        "harmful": harmful,
        "no_risk_change": no_risk,
        "beneficial_recall": round(beneficial / full_beneficial, 6) if full_beneficial else 0.0,
        "harmful_accept_rate": round(harmful / accepted, 6) if accepted else 0.0,
        "no_risk_accept_rate": round(no_risk / accepted, 6) if accepted else 0.0,
        "contamination_rate": round(contamination / accepted, 6) if accepted else 0.0,
        "zero_contamination": contamination == 0,
    }


def metric_row(
    *,
    family: str,
    method: str,
    point_type: str,
    k: int,
    summary: dict[str, Any],
    coverage_rows: int,
    note: str,
) -> dict[str, Any]:
    return {
        "family": family,
        "method": method,
        "point_type": point_type,
        "k": k,
        "accepted_rows": summary["accepted_rows"],
        "beneficial": summary["beneficial"],
        "harmful": summary["harmful"],
        "no_risk_change": summary["no_risk_change"],
        "beneficial_recall": summary["beneficial_recall"],
        "harmful_accept_rate": summary["harmful_accept_rate"],
        "no_risk_accept_rate": summary["no_risk_accept_rate"],
        "contamination_rate": summary["contamination_rate"],
        "zero_contamination": summary["zero_contamination"],
        "coverage_rows": coverage_rows,
        "note": note,
    }


def score_curve(
    rows: list[dict[str, Any]],
    *,
    method: str,
    score_fn: Callable[[dict[str, Any]], float | None],
    full_beneficial: int,
    note: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scored: list[tuple[float, str, dict[str, Any]]] = []
    missing = 0
    for row in rows:
        score = score_fn(row)
        if score is None:
            missing += 1
            continue
        scored.append((score, str(row.get("candidate_id") or ""), row))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    curve_rows: list[dict[str, Any]] = []
    for k in K_POINTS:
        if k > len(scored):
            continue
        selected = [item[2] for item in scored[:k]]
        summary = summarize_rows(selected, full_beneficial)
        curve_rows.append(
            metric_row(
                family="score_curve",
                method=method,
                point_type="top_k",
                k=k,
                summary=summary,
                coverage_rows=len(scored),
                note=note,
            )
        )
    first_harmful_rank = None
    beneficial_before_first_harmful = 0
    for index, (_, _, row) in enumerate(scored, start=1):
        if row_label(row) == "harmful":
            first_harmful_rank = index
            break
        if row_label(row) == "beneficial":
            beneficial_before_first_harmful += 1
    return curve_rows, {
        "method": method,
        "coverage_rows": len(scored),
        "missing_score_rows": missing,
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before_first_harmful,
    }


def static_baseline_rows(rows: list[dict[str, str]], full_beneficial: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        accepted = as_int(row.get("accepted_rows"))
        if accepted <= 0:
            continue
        beneficial = as_int(row.get("beneficial"))
        harmful = as_int(row.get("harmful"))
        no_risk = as_int(row.get("no_risk_change"))
        summary = {
            "accepted_rows": accepted,
            "beneficial": beneficial,
            "harmful": harmful,
            "no_risk_change": no_risk,
            "beneficial_recall": round(beneficial / full_beneficial, 6) if full_beneficial else 0.0,
            "harmful_accept_rate": round(harmful / accepted, 6),
            "no_risk_accept_rate": round(no_risk / accepted, 6),
            "contamination_rate": round((harmful + no_risk) / accepted, 6),
            "zero_contamination": harmful + no_risk == 0,
        }
        out.append(
            metric_row(
                family="fixed_policy_or_ablation",
                method=str(row.get("method") or ""),
                point_type="fixed_policy",
                k=accepted,
                summary=summary,
                coverage_rows=68298,
                note=str(row.get("policy_role") or ""),
            )
        )
    return out


def load_perturbation_scores() -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in read_jsonl(BEVCALIB_CANDIDATES):
        perturb = row.get("perturbation") or {}
        angle = as_float(perturb.get("sampled_angle_error_deg"))
        trans = as_float(perturb.get("sampled_trans_error_m"))
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id and angle is not None and trans is not None:
            scores[candidate_id] = -(abs(angle) + 10.0 * abs(trans))
    return scores


def load_surrogate_scores() -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in read_csv(STAGE11_1_OOF):
        candidate_id = str(row.get("candidate_id") or "")
        score = as_float(row.get("oof_prob_R0_safe_accept"))
        if candidate_id and score is not None:
            scores[candidate_id] = score
    return scores


def main() -> None:
    policy = read_json(POLICY_TABLE)
    ablation = read_json(ABLATION_REPORT)
    stage11 = read_json(STAGE11_1_REPORT)
    baseline_rows = read_csv(ABLATION_TABLE)
    rows = list(policy.get("rows") or [])
    full_counts = Counter(row_label(row) for row in rows)
    full_beneficial = int(full_counts.get("beneficial", 0))
    perturbation_scores = load_perturbation_scores()
    surrogate_scores = load_surrogate_scores()

    failures: list[str] = []
    if len(rows) != 68298:
        failures.append(f"policy table row count drifted: {len(rows)}")
    if full_beneficial != 5229:
        failures.append(f"full beneficial count drifted: {full_beneficial}")
    if not ablation.get("ready"):
        failures.append("Stage 10.17 ablation report is not ready")
    if not stage11.get("ready"):
        failures.append("Stage 11.1 surrogate report is not ready")

    curves: list[dict[str, Any]] = []
    score_summaries: list[dict[str, Any]] = []
    curves.extend(static_baseline_rows(baseline_rows, full_beneficial))

    score_specs: list[tuple[str, Callable[[dict[str, Any]], float | None], str]] = [
        (
            "candidate_perturbation_smallest",
            lambda row: perturbation_scores.get(str(row.get("candidate_id") or "")),
            "Smaller sampled perturbation magnitude from the upstream candidate cache.",
        ),
        (
            "semantic_support_gain",
            lambda row: (as_float(row.get("max_support_gain")) or 0.0)
            + (as_float(row.get("max_target_gain")) or 0.0),
            "Pre-writeback semantic support and target-region gain.",
        ),
        (
            "temporal_safe_transition",
            lambda row: nested_float(row, "primary_evidence", "safe_transition_support"),
            "Pre-writeback temporal transition support.",
        ),
        (
            "low_risk_tail_inverse",
            lambda row: -max(as_float(row.get("front_top1_risk")) or 0.0, as_float(row.get("max_nonfront_risk")) or 0.0),
            "Pre-writeback inverse risk-tail score.",
        ),
        (
            "multicam_positive_support",
            lambda row: nested_float(row, "primary_evidence", "multicam_positive_v6_1"),
            "Multi-camera positive evidence without the frozen defer-first decision.",
        ),
        (
            "stage11_1_surrogate_accept_probability",
            lambda row: surrogate_scores.get(str(row.get("candidate_id") or "")),
            "Scene-held-out policy-distillation accept probability; audit-only.",
        ),
    ]
    for method, score_fn, note in score_specs:
        method_rows, summary = score_curve(rows, method=method, score_fn=score_fn, full_beneficial=full_beneficial, note=note)
        curves.extend(method_rows)
        score_summaries.append(summary)

    frozen_rows = [
        row
        for row in rows
        if row.get("stage10_9_policy_bucket") == "R0_safe_accept"
    ]
    frozen_summary = summarize_rows(frozen_rows, full_beneficial)
    stage10_17_main_matches = (
        frozen_summary["accepted_rows"] == 332
        and frozen_summary["beneficial"] == 332
        and frozen_summary["harmful"] == 0
        and frozen_summary["no_risk_change"] == 0
    )
    if not stage10_17_main_matches:
        failures.append(f"frozen policy summary drifted: {frozen_summary}")

    write_csv(CURVE_CSV, curves)
    report = {
        "schema_version": "calibguard.stage12_1_risk_coverage_curves.v1",
        "ready": not failures,
        "stage": "stage12_1_risk_coverage_curves",
        "inputs": {
            "policy_table": rel(POLICY_TABLE),
            "ablation_report": rel(ABLATION_REPORT),
            "ablation_table": rel(ABLATION_TABLE),
            "stage11_1_report": rel(STAGE11_1_REPORT),
            "stage11_1_oof_predictions": rel(STAGE11_1_OOF),
            "bevcalib_candidate_cache": str(BEVCALIB_CANDIDATES),
        },
        "outputs": {
            "report": rel(REPORT),
            "curve_csv": rel(CURVE_CSV),
            "audit_md": rel(AUDIT_MD),
        },
        "full_pool_label_counts": {label: int(full_counts.get(label, 0)) for label in LABELS},
        "main_result": frozen_summary,
        "score_curve_summaries": score_summaries,
        "stage12_1_checks": {
            "full_policy_table_ready": bool(policy.get("ready")) and len(rows) == 68298,
            "stage10_17_baselines_ready": bool(ablation.get("ready")) and bool(baseline_rows),
            "stage11_1_surrogate_ready": bool(stage11.get("ready")) and bool(surrogate_scores),
            "perturbation_score_coverage": len(perturbation_scores),
            "main_result_remains_332_0_0": stage10_17_main_matches,
            "labels_used_only_for_audit": True,
            "policy_changed": False,
            "accept_rows_changed": False,
            "learned_accept_added_to_main_table": False,
        },
        "claim_boundary": {
            "curves_are_audit_only": True,
            "policy_changed": False,
            "accept_rows_changed": False,
            "main_claim_remains_332_0_0": stage10_17_main_matches,
            "surrogate_thresholds_not_promoted": True,
            "upstream_scores_not_used_as_method_input": True,
        },
        "research_judgment": (
            "Risk-coverage curves make the safety-recall tradeoff explicit; "
            "they do not add accept rows or replace the frozen 332/0/0 result."
        ),
        "status_note": "stage12_2_method_formalization",
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 12.1 risk-coverage audit",
                "",
                "## Result",
                "",
                f"- Frozen policy main result: {frozen_summary['beneficial']}/{frozen_summary['harmful']}/{frozen_summary['no_risk_change']}.",
                f"- Curve rows written: {len(curves)}.",
                "- All score curves are audit-only; no accept row is added.",
                "",
                "## Boundary",
                "",
                "- Labels are used only after ranking to audit contamination.",
                "- Stage 11.1 probabilities are not promoted to a learned policy.",
                "- The frozen Stage 10.8/10.12 policy remains unchanged.",
                "",
                "## Failures",
                "",
                *(f"- {item}" for item in failures),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"ready": report["ready"], "curves": len(curves), "failures": failures}, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
