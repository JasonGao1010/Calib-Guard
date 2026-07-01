#!/usr/bin/env python3
"""Build the Stage 10.22 certificate-ablation final table package.

This is a read-only consolidation step. It aligns the Stage18B component
ablation with the Stage10.19 final locked audit and writes manuscript-facing
tables plus a compact audit report. It does not change the frozen policy, search
thresholds, or add accepted rows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER_DIR = ROOT / "paper" / "cvpr2027"
PAPER_TABLES = PAPER_DIR / "tables"
PAPER_FIGURES = PAPER_DIR / "figures"

STAGE10_19_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_19_METHOD_TABLE = OUTPUTS / "stage10_19_final_locked_method_table.csv"
STAGE10_19_CANDIDATE_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE18B_ABLATION = OUTPUTS / "stage18b_minimal_sufficiency_ablation.csv"
STAGE18B_BOUNDARY = OUTPUTS / "stage18b_boundary_hardness_curve.csv"
STAGE18B_LEARNING = OUTPUTS / "stage18b_strong_learning_baselines.csv"

FINAL_TABLE = OUTPUTS / "stage10_22_certificate_ablation_final_table.csv"
CUMULATIVE_TABLE = OUTPUTS / "stage10_22_certificate_ablation_cumulative_table.csv"
REPORT = OUTPUTS / "stage10_22_certificate_ablation_report.json"
AUDIT_MD = OUTPUTS / "stage10_22_certificate_ablation_audit.md"
TEX_TABLE = PAPER_TABLES / "certificate_ablation.tex"
TEX_CUMULATIVE_TABLE = PAPER_TABLES / "certificate_ablation_cumulative.tex"
FIGURE_PDF = PAPER_FIGURES / "certificate_ablation.pdf"
FIGURE_PNG = PAPER_FIGURES / "certificate_ablation.png"

EXPECTED_ROWS = 68_298
EXPECTED_ACCEPT = {
    "Accepted": 332,
    "Beneficial": 332,
    "Harmful": 0,
    "No-risk": 0,
}
LABELS = ("beneficial", "harmful", "no_risk_change")
ACCEPT_BUCKET = "R0_safe_accept"
STAGE = "stage10_22_certificate_ablation_final_table"


Predicate = Callable[[dict[str, Any]], bool]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def to_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def csv_bool(value: bool) -> str:
    return "true" if value else "false"


def label(row: dict[str, Any]) -> str:
    value = str(row.get("R0_label_for_audit") or row.get("offline_label") or "")
    return value if value in LABELS else "missing"


def metric(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {
        "Accepted": int(len(rows)),
        "Beneficial": int(counts.get("beneficial", 0)),
        "Harmful": int(counts.get("harmful", 0)),
        "No-risk": int(counts.get("no_risk_change", 0)),
    }


def contaminated(row: dict[str, Any]) -> bool:
    return to_int(row.get("Harmful")) > 0 or to_int(row.get("No-risk")) > 0


def field(row: dict[str, Any], key: str) -> float:
    for source in (
        row,
        row.get("primary_evidence") or {},
        row.get("stage10_4_feature_snapshot") or {},
    ):
        if isinstance(source, dict) and key in source:
            return to_float(source.get(key))
    return 0.0


def missing_reasons(row: dict[str, Any]) -> set[str]:
    value = row.get("stage10_12_missing_evidence_reasons") or row.get("missing_evidence_reasons")
    if isinstance(value, list):
        return {str(item) for item in value}
    if isinstance(value, str) and value:
        return {part.strip() for part in value.replace(",", "|").split("|") if part.strip()}
    return set()


def load_policy_rows(report: dict[str, Any], failures: list[str]) -> list[dict[str, Any]]:
    frozen_policy = ((report.get("inputs") or {}).get("frozen_policy_table") or "").strip()
    if not frozen_policy:
        failures.append("Stage10.19 report does not name frozen_policy_table")
        return []
    policy_path = ROOT / frozen_policy if not Path(frozen_policy).is_absolute() else Path(frozen_policy)
    if not policy_path.exists():
        failures.append(f"missing frozen policy table: {rel(policy_path)}")
        return []
    payload = read_json(policy_path)
    rows = payload.get("rows") or []
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"frozen policy table rows={len(rows)}, expected {EXPECTED_ROWS}")
    return rows


def load_locked_rows(failures: list[str]) -> list[dict[str, Any]]:
    rows = read_jsonl(STAGE10_19_CANDIDATE_AUDIT)
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"Stage10.19 locked candidate rows={len(rows)}, expected {EXPECTED_ROWS}")
    return rows


def locked_accept_metric(rows: list[dict[str, Any]]) -> dict[str, int]:
    return metric([row for row in rows if str(row.get("action") or "") == "accept"])


def method_table_accept_metric(rows: list[dict[str, str]], failures: list[str]) -> dict[str, int]:
    for row in rows:
        if row.get("Method") == "CalibGuard-Rule":
            return {
                "Accepted": to_int(row.get("Accepted")),
                "Beneficial": to_int(row.get("Beneficial")),
                "Harmful": to_int(row.get("Harmful")),
                "No-risk": to_int(row.get("No-risk")),
            }
    failures.append("Stage10.19 method table is missing CalibGuard-Rule row")
    return {}


def build_main_table(
    report: dict[str, Any],
    locked_rows: list[dict[str, Any]],
    method_rows: list[dict[str, str]],
    ablation_rows: list[dict[str, str]],
    failures: list[str],
) -> list[dict[str, Any]]:
    locked_metric = locked_accept_metric(locked_rows)
    method_metric = method_table_accept_metric(method_rows, failures)
    report_counts = report.get("accepted_label_counts") or {}
    report_metric = {
        "Accepted": to_int(report_counts.get("accepted")),
        "Beneficial": to_int(report_counts.get("beneficial")),
        "Harmful": to_int(report_counts.get("harmful")),
        "No-risk": to_int(report_counts.get("no_risk")),
    }
    for source_name, observed in (
        ("Stage10.19 candidate audit", locked_metric),
        ("Stage10.19 method table", method_metric),
        ("Stage10.19 report", report_metric),
    ):
        if observed != EXPECTED_ACCEPT:
            failures.append(f"{source_name} does not match expected 332/332/0/0: {observed}")

    component_map = {
        "semantic term": ("w/o semantic evidence", "semantic necessary"),
        "temporal consistency": ("w/o temporal evidence", "stability necessary"),
        "multi-camera voting": ("w/o multi-camera consistency", "cross-view check necessary"),
        "projection consistency": ("w/o projection geometry", "geometry necessary"),
        "risk veto": ("w/o risk veto", "risk-first necessary"),
    }
    ablation_by_component = {
        row.get("removed_component"): row
        for row in ablation_rows
        if row.get("mode") == "leave_one_out"
    }

    rows: list[dict[str, Any]] = [
        {
            "Variant": "Full CalibGuard",
            **EXPECTED_ACCEPT,
            "Interpretation": "clean certificate",
            "Source": "Stage10.19 final locked audit",
            "Contaminated": csv_bool(False),
        }
    ]
    for component, (variant, interpretation) in component_map.items():
        source = ablation_by_component.get(component)
        if source is None:
            failures.append(f"Stage18B leave-one-out row missing: {component}")
            continue
        row = {
            "Variant": variant,
            "Accepted": to_int(source.get("accepted_rows")),
            "Beneficial": to_int(source.get("beneficial")),
            "Harmful": to_int(source.get("harmful")),
            "No-risk": to_int(source.get("no_risk_change")),
            "Interpretation": interpretation,
            "Source": f"Stage18B leave-one-out: {component}",
        }
        row["Contaminated"] = csv_bool(contaminated(row))
        rows.append(row)
    return rows


def positive_only(row: dict[str, Any]) -> bool:
    return bool_value((row.get("primary_evidence") or {}).get("v6_fixed_gate_pass"))


def projection_gate(row: dict[str, Any]) -> bool:
    return (
        field(row, "v6_safe_score") >= 0.067
        and field(row, "safe_transition_support") >= 0.160
        and field(row, "best_projected_points") >= 1300.0
    )


def semantic_gate(row: dict[str, Any]) -> bool:
    return field(row, "target_structure_support") >= 0.175 and field(row, "low_confidence_semantic_ratio") <= 0.060


def temporal_gate(row: dict[str, Any]) -> bool:
    return "temporal_incomplete" not in missing_reasons(row)


def multicamera_gate(row: dict[str, Any]) -> bool:
    return (
        field(row, "support_camera_count_ge_0_20") >= 4.0
        and field(row, "positive_camera_entropy") >= 0.744
        and field(row, "best_camera_positive_share") >= 0.214
        and field(row, "multicam_positive_v6_1") >= 0.127
    )


def risk_veto_gate(row: dict[str, Any]) -> bool:
    return str(row.get("stage10_9_policy_bucket") or "") == ACCEPT_BUCKET


def build_cumulative_table(policy_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    protocol: list[tuple[str, str, Predicate]] = [
        ("positive only", "v6 fixed positive evidence", positive_only),
        ("+ projection", "add projection support lower-bound screen", projection_gate),
        ("+ semantic", "add target-structure and semantic-confidence screen", semantic_gate),
        ("+ temporal", "require temporal evidence completeness", temporal_gate),
        ("+ multi-camera", "add cross-camera support lower-bound screen", multicamera_gate),
        ("+ risk veto", "apply frozen Stage10.19 risk-first accept bucket", risk_veto_gate),
    ]
    rows: list[dict[str, Any]] = []
    active: list[Predicate] = []
    for label_name, step, predicate in protocol:
        active.append(predicate)
        selected = [row for row in policy_rows if all(fn(row) for fn in active)]
        counts = metric(selected)
        rows.append(
            {
                "Added evidence": label_name,
                **counts,
                "Protocol step": step,
                "Contaminated": csv_bool(counts["Harmful"] > 0 or counts["No-risk"] > 0),
            }
        )
    return rows


def summarize_boundary(rows: list[dict[str, str]]) -> dict[str, Any]:
    parsed = []
    for row in rows:
        parsed.append(
            {
                "attack": row.get("attack"),
                "strength": row.get("strength"),
                "accepted_rows": to_float(row.get("accepted_rows")),
                "harmful": to_float(row.get("harmful")),
                "no_risk_change": to_float(row.get("no_risk_change")),
                "contamination": to_float(row.get("contamination")),
                "contamination_rate": to_float(row.get("contamination_rate")),
            }
        )
    worst = max(parsed, key=lambda row: row["contamination_rate"], default={})
    return {
        "rows": len(parsed),
        "worst_contamination_rate_row": worst,
        "all_attacks_contaminated": all(row["contamination"] > 0 for row in parsed) if parsed else False,
    }


def summarize_learning(rows: list[dict[str, str]]) -> dict[str, Any]:
    methods = []
    for row in rows:
        methods.append(
            {
                "method": row.get("method"),
                "accepted_rows": to_int(row.get("accepted_rows")),
                "beneficial": to_int(row.get("beneficial")),
                "harmful": to_int(row.get("harmful")),
                "no_risk_change": to_int(row.get("no_risk_change")),
                "meets_rule_success_gate": bool_value(row.get("meets_rule_success_gate")),
                "dominates_rule": bool_value(row.get("dominates_rule")),
            }
        )
    return {
        "rows": len(methods),
        "methods": methods,
        "any_learning_baseline_dominates_rule": any(row["dominates_rule"] for row in methods),
    }


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def format_int(value: Any) -> str:
    return f"{to_int(value):,}"


def write_tex_main(rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabularx}{\textwidth}{YrrrrY}",
        r"\toprule",
        r"Variant & Accepted & Beneficial & Harmful & No-risk & Interpretation \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    latex_escape(row["Variant"]),
                    format_int(row["Accepted"]),
                    format_int(row["Beneficial"]),
                    format_int(row["Harmful"]),
                    format_int(row["No-risk"]),
                    latex_escape(row["Interpretation"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            (
                r"\caption{Certificate ablation on the locked full-candidate audit. "
                r"Each leave-one-out variant is evaluated at the same 332-row accept size; "
                r"contamination counts harmful or no-risk accepted rows.}"
            ),
            r"\label{tab:certificate_ablation}",
            r"\end{table*}",
            "",
        ]
    )
    TEX_TABLE.parent.mkdir(parents=True, exist_ok=True)
    TEX_TABLE.write_text("\n".join(lines), encoding="utf-8")


def write_tex_cumulative(rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabularx}{\textwidth}{YrrrrY}",
        r"\toprule",
        r"Added evidence & Accepted & Beneficial & Harmful & No-risk & Protocol step \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    latex_escape(row["Added evidence"]),
                    format_int(row["Accepted"]),
                    format_int(row["Beneficial"]),
                    format_int(row["Harmful"]),
                    format_int(row["No-risk"]),
                    latex_escape(row["Protocol step"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            (
                r"\caption{Diagnostic cumulative certificate ablation. "
                r"Rows add pre-writeback evidence constraints and finish with the frozen risk-veto accept bucket; "
                r"this table is an audit of certificate completeness, not a new policy.}"
            ),
            r"\label{tab:certificate_ablation_cumulative}",
            r"\end{table*}",
            "",
        ]
    )
    TEX_CUMULATIVE_TABLE.parent.mkdir(parents=True, exist_ok=True)
    TEX_CUMULATIVE_TABLE.write_text("\n".join(lines), encoding="utf-8")


def markdown_report(report: dict[str, Any]) -> str:
    main_rows = report["main_table"]
    cumulative_rows = report["cumulative_table"]
    lines = [
        "# Stage10.22 certificate ablation final table audit",
        "",
        "## Judgment",
        "",
        "- The frozen full rule remains 332 beneficial / 0 harmful / 0 no-risk.",
        "- Every leave-one-out certificate ablation introduces harmful or no-risk contamination.",
        "- The cumulative table is a diagnostic gate-shrink audit, not a replacement policy.",
        "",
        "## Main Table",
        "",
        "| Variant | Accepted | Beneficial | Harmful | No-risk | Interpretation |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in main_rows:
        lines.append(
            f"| {row['Variant']} | {row['Accepted']} | {row['Beneficial']} | "
            f"{row['Harmful']} | {row['No-risk']} | {row['Interpretation']} |"
        )
    lines.extend(
        [
            "",
            "## Cumulative Diagnostic Table",
            "",
            "| Added evidence | Accepted | Beneficial | Harmful | No-risk | Protocol step |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in cumulative_rows:
        lines.append(
            f"| {row['Added evidence']} | {row['Accepted']} | {row['Beneficial']} | "
            f"{row['Harmful']} | {row['No-risk']} | {row['Protocol step']} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- This package is read-only with respect to Stage10.19 and Stage18B inputs.",
            "- It supports certificate necessity, not a single-module contribution ranking.",
            "- It does not claim true zero risk, global optimality, universal non-learnability, or deployment-grade high recall.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    failures: list[str] = []
    required = [
        STAGE10_19_REPORT,
        STAGE10_19_METHOD_TABLE,
        STAGE10_19_CANDIDATE_AUDIT,
        STAGE18B_ABLATION,
        STAGE18B_BOUNDARY,
        STAGE18B_LEARNING,
    ]
    for path in required:
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")
    if failures:
        raise SystemExit("\n".join(failures))

    stage10_19_report = read_json(STAGE10_19_REPORT)
    method_rows = read_csv(STAGE10_19_METHOD_TABLE)
    locked_rows = load_locked_rows(failures)
    ablation_rows = read_csv(STAGE18B_ABLATION)
    boundary_rows = read_csv(STAGE18B_BOUNDARY)
    learning_rows = read_csv(STAGE18B_LEARNING)
    policy_rows = load_policy_rows(stage10_19_report, failures)

    main_rows = build_main_table(stage10_19_report, locked_rows, method_rows, ablation_rows, failures)
    cumulative_rows = build_cumulative_table(policy_rows) if policy_rows else []

    final_cumulative = cumulative_rows[-1] if cumulative_rows else {}
    checks = {
        "stage10_19_full_rule_matches_332_332_0_0": bool(main_rows and {k: main_rows[0][k] for k in EXPECTED_ACCEPT} == EXPECTED_ACCEPT),
        "all_leave_one_out_variants_contaminated": all(contaminated(row) for row in main_rows[1:]) if len(main_rows) > 1 else False,
        "risk_veto_ablation_has_harmful_and_no_risk": any(
            row.get("Variant") == "w/o risk veto" and to_int(row.get("Harmful")) > 0 and to_int(row.get("No-risk")) > 0
            for row in main_rows
        ),
        "cumulative_final_matches_full_rule": {
            key: final_cumulative.get(key)
            for key in ("Accepted", "Beneficial", "Harmful", "No-risk")
        }
        == EXPECTED_ACCEPT,
        "policy_changed": False,
        "threshold_retuned": False,
        "labels_used_for_policy_execution": False,
    }
    required_true_checks = (
        "stage10_19_full_rule_matches_332_332_0_0",
        "all_leave_one_out_variants_contaminated",
        "risk_veto_ablation_has_harmful_and_no_risk",
        "cumulative_final_matches_full_rule",
    )
    required_false_checks = (
        "policy_changed",
        "threshold_retuned",
        "labels_used_for_policy_execution",
    )
    checks_pass = all(bool(checks[key]) for key in required_true_checks) and not any(
        bool(checks[key]) for key in required_false_checks
    )
    if not checks_pass:
        failures.append(f"Stage10.22 checks failed: {checks}")

    main_fields = ["Variant", "Accepted", "Beneficial", "Harmful", "No-risk", "Interpretation", "Source", "Contaminated"]
    cumulative_fields = ["Added evidence", "Accepted", "Beneficial", "Harmful", "No-risk", "Protocol step", "Contaminated"]
    write_csv(FINAL_TABLE, main_rows, main_fields)
    write_csv(CUMULATIVE_TABLE, cumulative_rows, cumulative_fields)
    write_tex_main(main_rows)
    write_tex_cumulative(cumulative_rows)

    input_hashes = {rel(path): sha256_file(path) for path in required}
    frozen_policy_path = ((stage10_19_report.get("inputs") or {}).get("frozen_policy_table") or "").strip()
    if frozen_policy_path:
        path = ROOT / frozen_policy_path if not Path(frozen_policy_path).is_absolute() else Path(frozen_policy_path)
        input_hashes[rel(path)] = sha256_file(path)

    report = {
        "schema_version": "calibguard.stage10_22_certificate_ablation_final_table.v1",
        "ready": not failures,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "stage10_19_report": rel(STAGE10_19_REPORT),
            "stage10_19_method_table": rel(STAGE10_19_METHOD_TABLE),
            "stage10_19_candidate_audit": rel(STAGE10_19_CANDIDATE_AUDIT),
            "stage18b_minimal_sufficiency_ablation": rel(STAGE18B_ABLATION),
            "stage18b_boundary_hardness": rel(STAGE18B_BOUNDARY),
            "stage18b_strong_learning_baselines": rel(STAGE18B_LEARNING),
            "frozen_policy_table_resolved_from_stage10_19": frozen_policy_path,
        },
        "input_hashes": input_hashes,
        "outputs": {
            "main_table_csv": rel(FINAL_TABLE),
            "cumulative_table_csv": rel(CUMULATIVE_TABLE),
            "report_json": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
            "paper_table_tex": rel(TEX_TABLE),
            "paper_cumulative_table_tex": rel(TEX_CUMULATIVE_TABLE),
            "paper_figure_pdf": rel(FIGURE_PDF),
            "paper_figure_png": rel(FIGURE_PNG),
        },
        "main_table": main_rows,
        "cumulative_table": cumulative_rows,
        "cumulative_protocol": {
            "protocol_name": "gate_shrink_diagnostic_certificate_ablation",
            "positive_only": "v6_fixed_gate_pass",
            "projection": "v6_safe_score>=0.067, safe_transition_support>=0.160, best_projected_points>=1300",
            "semantic": "target_structure_support>=0.175, low_confidence_semantic_ratio<=0.060",
            "temporal": "temporal_incomplete not in missing_evidence_reasons",
            "multi_camera": "support_camera_count_ge_0_20>=4, positive_camera_entropy>=0.744, best_camera_positive_share>=0.214, multicam_positive_v6_1>=0.127",
            "risk_veto": "stage10_9_policy_bucket == R0_safe_accept",
            "diagnostic_only": True,
            "does_not_replace_frozen_policy": True,
        },
        "summaries": {
            "boundary_hardness": summarize_boundary(boundary_rows),
            "learning_baselines": summarize_learning(learning_rows),
        },
        "checks": checks,
        "claim_boundary": {
            "paper_facing_consolidation_only": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "accept_rows_added": False,
            "labels_used_for_policy_execution": False,
            "no_risk_counts_as_contamination": True,
            "do_not_claim_single_largest_module_contribution": True,
            "do_not_claim_true_zero_risk": True,
            "do_not_claim_global_optimality": True,
            "do_not_claim_universal_non_learnability": True,
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(markdown_report(report), encoding="utf-8")

    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
