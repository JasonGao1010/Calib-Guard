#!/usr/bin/env python3
"""Audit effect-label and minimum-effect sensitivity for the AAAI paper.

This audit is evaluation-only. It never changes a controller, candidate bank,
execution feature, or canonical Stage5/Stage23B output.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER = ROOT / "paper" / "aaai2027"

RECOVERED_LABELS = ROOT / "recovery" / "p1_stage5_raw" / "stage5_risk_optimal_effect_labels.rebuilt.jsonl"
STAGE23B = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"

REPORT = OUTPUTS / "aaai_p2_effect_label_sensitivity_report.json"
THRESHOLD_COUNTS = OUTPUTS / "aaai_p2_effect_margin_counts.csv"
RISK_AGREEMENT = OUTPUTS / "aaai_p2_risk_function_agreement.csv"
RISK_VIEW_COUNTS = OUTPUTS / "aaai_p2_risk_view_counts.csv"
ACCEPTED_SENSITIVITY = OUTPUTS / "aaai_p2_accepted_set_sensitivity.csv"
REPORT_MD = PAPER / "p2_effect_label_sensitivity_report.md"

EXPECTED_LABELS_SHA256 = "26579132bdb4db2fa996a5f40a8b4ebf6fe3df147f88e132f63c7dc0dfb6e310"
EXPECTED_STAGE23B_SHA256 = "1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c"
EXPECTED_ROWS = 68_298
MARGINS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02)
RISK_NAMES = (
    "R0_nuscenes_match_uniform",
    "R1_nuscenes_nds_recall_quality_proxy",
    "R2_strict_localization",
    "R3_vru_safety",
    "R4_precision_pressure",
    "R5_confidence_quality",
)
LABELS = ("beneficial", "harmful", "no_risk_change")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def label_from_margin(delta: float, margin: float) -> str:
    """Label a signed risk change using an inclusive minimum-effect margin.

    At margin zero, exact zero remains neutral. At positive margins, an effect
    equal to the declared magnitude counts as meeting the threshold.
    """

    if not math.isfinite(delta):
        raise ValueError(f"non-finite risk delta: {delta}")
    if margin < 0 or not math.isfinite(margin):
        raise ValueError(f"invalid margin: {margin}")
    if margin == 0:
        if delta < 0:
            return "beneficial"
        if delta > 0:
            return "harmful"
        return "no_risk_change"
    if delta <= -margin:
        return "beneficial"
    if delta >= margin:
        return "harmful"
    return "no_risk_change"


def count_labels(labels: Iterable[str]) -> dict[str, int]:
    counter = Counter(labels)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
        temp_path.chmod(0o644)
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp_path.chmod(0o644)
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * probability)
    return float(ordered[index])


def load_recovered_labels() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    with RECOVERED_LABELS.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            candidate_id = str(row.get("candidate_id") or "")
            risks = row.get("risk_optimal_labels")
            if not candidate_id or not isinstance(risks, dict):
                raise ValueError(f"invalid recovered label row at line {line_number}")
            if candidate_id in by_id:
                raise ValueError(f"duplicate recovered candidate_id: {candidate_id}")
            for risk_name in RISK_NAMES:
                bundle = risks.get(risk_name)
                if not isinstance(bundle, dict):
                    raise ValueError(f"{candidate_id} missing {risk_name}")
                if str(bundle.get("label")) not in LABELS:
                    raise ValueError(f"{candidate_id} has invalid {risk_name} label")
                delta = float(bundle.get("risk_delta"))
                if not math.isfinite(delta):
                    raise ValueError(f"{candidate_id} has non-finite {risk_name} delta")
            rows.append(row)
            by_id[candidate_id] = row
    return rows, by_id


def load_stage23b() -> list[dict[str, str]]:
    with STAGE23B.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Stage23B table is empty")
    return rows


def threshold_rows(
    recovered_rows: list[dict[str, Any]],
    stage23b_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    populations: list[tuple[str, str, list[float]]] = []
    recovered_r0 = [
        float(row["risk_optimal_labels"]["R0_nuscenes_match_uniform"]["risk_delta"])
        for row in recovered_rows
    ]
    populations.append(("bevcalib_full", "BEVCalib-natural", recovered_r0))

    rank0_all = [float(row["DeltaH_for_audit_only"]) for row in stage23b_rows if row["rank"] == "0"]
    populations.append(("p3_rank0_common_pool", "all", rank0_all))
    for source in ("BEVCalib-natural", "I2PNet-natural"):
        values = [
            float(row["DeltaH_for_audit_only"])
            for row in stage23b_rows
            if row["rank"] == "0" and row["source"] == source
        ]
        populations.append(("p3_rank0_common_pool", source, values))

    accepted = [
        float(row["DeltaH_for_audit_only"])
        for row in stage23b_rows
        if row["policy_action_for_audit_only"] == "accept"
    ]
    populations.append(("retrospective_controller_accept", "BEVCalib-natural", accepted))

    output: list[dict[str, Any]] = []
    for population, source, values in populations:
        for margin in MARGINS:
            counts = count_labels(label_from_margin(value, margin) for value in values)
            output.append(
                {
                    "population": population,
                    "source": source,
                    "margin": margin,
                    "rows": len(values),
                    **counts,
                    "non_neutral_rows": counts["beneficial"] + counts["harmful"],
                    "beneficial_rate": counts["beneficial"] / len(values),
                    "harmful_rate": counts["harmful"] / len(values),
                    "composition_clean_for_strict_benefit": (
                        counts["harmful"] == 0 and counts["no_risk_change"] == 0
                    ),
                }
            )
    return output


def risk_agreement_rows(recovered_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for left in RISK_NAMES:
        for right in RISK_NAMES:
            pairs = Counter(
                (
                    str(row["risk_optimal_labels"][left]["label"]),
                    str(row["risk_optimal_labels"][right]["label"]),
                )
                for row in recovered_rows
            )
            exact = sum(count for (a, b), count in pairs.items() if a == b)
            direction_flip = pairs[("beneficial", "harmful")] + pairs[("harmful", "beneficial")]
            output.append(
                {
                    "left_risk": left,
                    "right_risk": right,
                    "rows": len(recovered_rows),
                    "exact_label_agreement": exact / len(recovered_rows),
                    "beneficial_harmful_direction_flip_rate": direction_flip / len(recovered_rows),
                    "left_beneficial_right_harmful": pairs[("beneficial", "harmful")],
                    "left_harmful_right_beneficial": pairs[("harmful", "beneficial")],
                    "left_neutral_right_beneficial": pairs[("no_risk_change", "beneficial")],
                    "left_neutral_right_harmful": pairs[("no_risk_change", "harmful")],
                }
            )
    return output


def risk_view_count_rows(
    recovered_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for risk_name in RISK_NAMES:
        counts = count_labels(
            str(row["risk_optimal_labels"][risk_name]["label"])
            for row in recovered_rows
        )
        output.append(
            {
                "population": "bevcalib_full",
                "risk_name": risk_name,
                "rows": len(recovered_rows),
                **counts,
                "beneficial_rate": counts["beneficial"] / len(recovered_rows),
                "harmful_rate": counts["harmful"] / len(recovered_rows),
                "no_risk_rate": counts["no_risk_change"] / len(recovered_rows),
            }
        )
    return output


def accepted_risk_rows(
    recovered_by_id: dict[str, dict[str, Any]],
    stage23b_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    accepted_ids = {
        row["candidate_id"]
        for row in stage23b_rows
        if row["policy_action_for_audit_only"] == "accept"
    }
    missing = sorted(accepted_ids - recovered_by_id.keys())
    if missing:
        raise ValueError(f"{len(missing)} accepted candidates missing recovered Stage5 labels")
    output: list[dict[str, Any]] = []
    for risk_name in RISK_NAMES:
        labels = [
            str(recovered_by_id[candidate_id]["risk_optimal_labels"][risk_name]["label"])
            for candidate_id in sorted(accepted_ids)
        ]
        counts = count_labels(labels)
        output.append(
            {
                "risk_name": risk_name,
                "accepted_rows": len(accepted_ids),
                **counts,
                "strict_benefit_clean": counts["harmful"] == 0 and counts["no_risk_change"] == 0,
            }
        )
    return output


def render_markdown(report: dict[str, Any]) -> str:
    accepted = {row["risk_name"]: row for row in report["accepted_set_risk_sensitivity"]}
    margin = {
        float(row["margin"]): row
        for row in report["margin_sensitivity"]
        if row["population"] == "retrospective_controller_accept"
    }
    lines = [
        "# AAAI P2 Effect-Label Sensitivity Audit",
        "",
        "## Verdict",
        "",
        (
            "The primary R0 label is not a floating-point sign artifact: every non-zero R0 change "
            "corresponds to an integer change in the matched-GT count proxy. However, the magnitude "
            "and risk-definition audits show that effect semantics depend on the chosen task proxy. "
            "The historical 332 rows are outcome-selected and are retained only as an incident artifact."
        ),
        "",
            "## Minimum-effect sensitivity of the outcome-selected 332-row artifact",
        "",
        "| minimum normalized improvement | beneficial | harmful | neutral |",
        "|---:|---:|---:|---:|",
    ]
    for value in (0.0, 0.0025, 0.005, 0.01, 0.02):
        row = margin[value]
        lines.append(
            f"| {value:.4f} | {row['beneficial']} | {row['harmful']} | {row['no_risk_change']} |"
        )
    lines.extend(
        [
            "",
            "Effects exactly equal to a positive threshold count as meeting that threshold.",
            "",
            "## Accepted-set sensitivity across risk definitions",
            "",
            "| risk view | beneficial | harmful | neutral |",
            "|---|---:|---:|---:|",
        ]
    )
    for risk_name in RISK_NAMES:
        row = accepted[risk_name]
        lines.append(
            f"| {risk_name} | {row['beneficial']} | {row['harmful']} | {row['no_risk_change']} |"
        )
    lines.extend(
        [
            "",
            "## Paper boundary",
            "",
            "- R0 is a detector-specific missed-GT proxy, not official nuScenes mAP or NDS.",
            "- R1--R5 are sensitivity views, not alternative ground truths.",
            "- No repeated-inference noise floor is available, so positive margins are robustness analyses rather than calibrated significance thresholds.",
            "- The 332 rows were selected through a historical label-reading bucket path. They are not controller performance or a calibration-utility guarantee.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    failures: list[str] = []
    if not RECOVERED_LABELS.exists():
        failures.append(f"missing {rel(RECOVERED_LABELS)}")
    if not STAGE23B.exists():
        failures.append(f"missing {rel(STAGE23B)}")
    if failures:
        raise RuntimeError("P2 preflight failed before publication:\n- " + "\n- ".join(failures))

    recovered_hash = sha256_file(RECOVERED_LABELS)
    stage23b_hash = sha256_file(STAGE23B)
    if recovered_hash != EXPECTED_LABELS_SHA256:
        failures.append("recovered Stage5 label hash mismatch")
    if stage23b_hash != EXPECTED_STAGE23B_SHA256:
        failures.append("Stage23B evidence hash mismatch")
    if failures:
        raise RuntimeError("P2 frozen-input check failed before publication:\n- " + "\n- ".join(failures))

    recovered_rows, recovered_by_id = load_recovered_labels()
    stage23b_rows = load_stage23b()
    if len(recovered_rows) != EXPECTED_ROWS:
        failures.append(f"recovered row count is {len(recovered_rows)}, expected {EXPECTED_ROWS}")

    stage23b_bev = {
        row["candidate_id"]: row
        for row in stage23b_rows
        if row["source"] == "BEVCalib-natural"
    }
    if len(stage23b_bev) != EXPECTED_ROWS:
        failures.append(f"Stage23B BEVCalib row count is {len(stage23b_bev)}, expected {EXPECTED_ROWS}")
    overlap = recovered_by_id.keys() & stage23b_bev.keys()
    label_mismatch = sum(
        str(recovered_by_id[candidate_id]["stage5_primary_effect_label"])
        != str(stage23b_bev[candidate_id]["audit_label_for_training_only"])
        for candidate_id in overlap
    )
    if len(overlap) != EXPECTED_ROWS:
        failures.append(f"recovered/Stage23B overlap is {len(overlap)}, expected {EXPECTED_ROWS}")
    if label_mismatch:
        failures.append(f"R0 label mismatch count is {label_mismatch}")

    r0_deltas = [
        float(row["risk_optimal_labels"]["R0_nuscenes_match_uniform"]["risk_delta"])
        for row in recovered_rows
    ]
    r0_raw_deltas = [
        float(row["risk_optimal_labels"]["R0_nuscenes_match_uniform"]["raw_risk_delta"])
        for row in recovered_rows
    ]
    non_integer_raw = sum(abs(value - round(value)) > 1e-9 for value in r0_raw_deltas)
    if non_integer_raw:
        failures.append(f"{non_integer_raw} R0 raw deltas are non-integer")

    margin_rows = threshold_rows(recovered_rows, stage23b_rows)
    agreement_rows = risk_agreement_rows(recovered_rows)
    risk_count_rows = risk_view_count_rows(recovered_rows)
    accepted_rows = accepted_risk_rows(recovered_by_id, stage23b_rows)
    accepted_count = accepted_rows[0]["accepted_rows"]
    if accepted_count != 332:
        failures.append(f"accepted row count is {accepted_count}, expected 332")

    nonzero_abs = [abs(value) for value in r0_deltas if value != 0]
    raw_nonzero_abs = [abs(value) for value in r0_raw_deltas if value != 0]
    report = {
        "schema_version": "calibguard.aaai_p2_effect_label_sensitivity.v1",
        "stage": "aaai_p2_effect_label_sensitivity",
        "ready": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": (
            "PrimaryR0EffectDiscreteRiskAndMarginSensitive"
            if not failures
            else "Blocked"
        ),
        "inputs": {
            "recovered_stage5_labels": rel(RECOVERED_LABELS),
            "stage23b_evidence": rel(STAGE23B),
        },
        "input_hashes": {
            "recovered_stage5_labels": recovered_hash,
            "stage23b_evidence": stage23b_hash,
        },
        "reproduction": {
            "command": f"{sys.executable} {rel(Path(__file__))}",
            "git_commit_before_output": git_commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "integrity": {
            "recovered_rows": len(recovered_rows),
            "stage23b_rows": len(stage23b_rows),
            "bevcalib_candidate_overlap": len(overlap),
            "r0_label_mismatch": label_mismatch,
            "accepted_rows_joined": accepted_count,
        },
        "r0_effect_discreteness": {
            "raw_delta_non_integer_rows": non_integer_raw,
            "minimum_absolute_nonzero_raw_delta": min(raw_nonzero_abs),
            "minimum_absolute_nonzero_normalized_delta": min(nonzero_abs),
            "nonzero_rows": len(nonzero_abs),
            "raw_absolute_delta_one_rows": sum(value == 1 for value in raw_nonzero_abs),
            "interpretation": (
                "A non-zero R0 label always reflects an integer matched-GT-count change in the fixed-output "
                "proxy, so EPS=1e-12 does not create labels from floating-point jitter. Scientific effect "
                "size remains a separate question."
            ),
        },
        "r0_delta_summary": {
            "min": min(r0_deltas),
            "p05": quantile(r0_deltas, 0.05),
            "median": quantile(r0_deltas, 0.5),
            "p95": quantile(r0_deltas, 0.95),
            "max": max(r0_deltas),
            "mean": mean(r0_deltas),
        },
        "margin_rule": (
            "beneficial if DeltaR <= -margin, harmful if DeltaR >= margin, otherwise no-risk; "
            "at margin zero exact zero remains no-risk"
        ),
        "margin_sensitivity": margin_rows,
        "risk_function_agreement": agreement_rows,
        "risk_view_counts": risk_count_rows,
        "accepted_set_risk_sensitivity": accepted_rows,
        "primary_findings": {
            "accepted_r0": next(row for row in accepted_rows if row["risk_name"] == RISK_NAMES[0]),
            "accepted_r2": next(row for row in accepted_rows if row["risk_name"] == RISK_NAMES[2]),
            "accepted_r5": next(row for row in accepted_rows if row["risk_name"] == RISK_NAMES[5]),
            "accepted_margin_0_005": next(
                row
                for row in margin_rows
                if row["population"] == "retrospective_controller_accept" and row["margin"] == 0.005
            ),
            "accepted_margin_0_01": next(
                row
                for row in margin_rows
                if row["population"] == "retrospective_controller_accept" and row["margin"] == 0.01
            ),
        },
        "claim_boundary": {
            "r0_is_detector_specific_proxy": True,
            "r0_is_not_official_map_or_nds": True,
            "margin_grid_is_sensitivity_not_noise_calibration": True,
            "repeated_inference_noise_floor_available": False,
            "accepted_set_is_metric_independent_utility": False,
            "accepted_set_is_retrospective_r0_case_only": False,
            "accepted_set_is_outcome_selected_historical_artifact": True,
            "accepted_set_is_controller_performance": False,
            "labels_are_execution_features": False,
        },
        "outputs": {
            "report": rel(REPORT),
            "margin_counts": rel(THRESHOLD_COUNTS),
            "risk_agreement": rel(RISK_AGREEMENT),
            "risk_view_counts": rel(RISK_VIEW_COUNTS),
            "accepted_sensitivity": rel(ACCEPTED_SENSITIVITY),
            "paper_report": rel(REPORT_MD),
        },
        "failures": failures,
    }
    if failures:
        raise RuntimeError("P2 validation failed before publication:\n- " + "\n- ".join(failures))

    atomic_write_csv(THRESHOLD_COUNTS, margin_rows)
    atomic_write_csv(RISK_AGREEMENT, agreement_rows)
    atomic_write_csv(RISK_VIEW_COUNTS, risk_count_rows)
    atomic_write_csv(ACCEPTED_SENSITIVITY, accepted_rows)
    atomic_write_text(REPORT_MD, render_markdown(report))
    atomic_write_text(REPORT, json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    output_hashes = {
        rel(path): sha256_file(path)
        for path in (
            THRESHOLD_COUNTS,
            RISK_AGREEMENT,
            RISK_VIEW_COUNTS,
            ACCEPTED_SENSITIVITY,
            REPORT_MD,
        )
    }
    report["output_hashes_excluding_self"] = output_hashes
    atomic_write_text(REPORT, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "result_level": report["result_level"],
                "accepted_r2": report["primary_findings"]["accepted_r2"],
                "accepted_r5": report["primary_findings"]["accepted_r5"],
                "accepted_margin_0_005": report["primary_findings"]["accepted_margin_0_005"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
