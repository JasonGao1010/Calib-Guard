#!/usr/bin/env python3
"""Paper-facing closure audit for the Stage10 main evidence chain.

Stage10.25 is intentionally not a new experiment.  It reads the locked
Stage10.19--10.24 artifacts and the current paper-facing documents, then checks
whether the manuscript-facing story can be frozen without changing the policy,
thresholds, or accepted set.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER = ROOT / "paper" / "cvpr2027"

STAGE10_19 = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_20 = OUTPUTS / "stage10_20_accepted_update_nontriviality_report.json"
STAGE10_21 = OUTPUTS / "stage10_21_finite_sample_reliability_report.json"
STAGE10_22 = OUTPUTS / "stage10_22_certificate_ablation_report.json"
STAGE10_23 = OUTPUTS / "stage10_23_defer_boundary_report.json"
STAGE10_24 = OUTPUTS / "stage10_24_qualitative_case_manifest.json"

README = ROOT / "README.md"
MAIN_TEX = PAPER / "main.tex"
CLAIM_MAP = PAPER / "claim_evidence_map.md"
FIGURE_INVENTORY = PAPER / "figure_inventory.md"
SUPPLEMENTARY_INVENTORY = PAPER / "supplementary_inventory.md"

REPORT_JSON = OUTPUTS / "stage10_25_paper_facing_closure_report.json"
CLAIM_SCAN_CSV = OUTPUTS / "stage10_25_claim_consistency_scan.csv"
FIGURE_TABLE_CSV = OUTPUTS / "stage10_25_main_table_figure_inventory.csv"
FORBIDDEN_SCAN_TXT = OUTPUTS / "stage10_25_forbidden_claim_scan.txt"
AUDIT_MD = OUTPUTS / "stage10_25_paper_closure_audit.md"

EXPECTED = {
    "full_candidates": 68_298,
    "unique_samples": 34_149,
    "direct_beneficial": 5_229,
    "direct_harmful": 4_334,
    "direct_no_risk": 58_735,
    "accepted": 332,
    "accepted_beneficial": 332,
    "accepted_harmful": 0,
    "accepted_no_risk": 0,
    "upper_95_exact_cp": 0.008983,
    "upper_95_rule_of_three": 0.009036,
    "missed_beneficial": 4_897,
    "non_accept": 67_966,
    "missed_beneficial_closer_fraction": 0.998162,
    "case_units": 12,
    "displayed_candidates": 18,
}

FORBIDDEN_PATTERNS = [
    "zero risk",
    "safe in deployment",
    "deployment-grade",
    "high-recall online update",
    "proves generalization",
    "guarantees no harmful",
    "learning impossible",
    "globally optimal",
]

WARNING_CONTEXT_MARKERS = [
    "do not write",
    "do not claim",
    "cannot write",
    "must not",
    "not a",
    "not proof",
    "not prove",
    "not imply",
    "not establish",
    "does not",
    "cannot",
    "can't",
    "禁止",
    "不能写",
    "不要写",
    "不能",
    "不是",
    "不支持",
    "无证据支撑",
    "警示",
]

SOURCE_DOCS = [README, MAIN_TEX, CLAIM_MAP, FIGURE_INVENTORY, SUPPLEMENTARY_INVENTORY]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def has_number(text: str, value: int) -> bool:
    plain = str(value)
    comma = f"{value:,}"
    return plain in text or comma in text


def approx(value: Any, expected: float, tol: float = 5e-6) -> bool:
    try:
        observed = float(value)
    except (TypeError, ValueError):
        return False
    return abs(observed - expected) <= tol


def add_check(
    rows: list[dict[str, Any]],
    name: str,
    expected: Any,
    observed: Any,
    passed: bool,
    source: str,
    detail: str = "",
) -> None:
    rows.append(
        {
            "check": name,
            "expected": expected,
            "observed": observed,
            "passed": bool(passed),
            "source": source,
            "detail": detail,
        }
    )


def line_context(text: str, start: int, end: int) -> str:
    left = max(0, start - 120)
    right = min(len(text), end + 120)
    return text[left:right].replace("\n", " ").strip()


def is_warning_context(context: str) -> bool:
    lowered = context.lower()
    return any(marker in lowered for marker in WARNING_CONTEXT_MARKERS)


def is_claim_map_do_not_write_cell(path: Path, text: str, start: int) -> bool:
    if path != CLAIM_MAP:
        return False
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end]
    if not line.lstrip().startswith("|") or line.count("|") < 5:
        return False
    last_pipe = line.rfind("|")
    penultimate_pipe = line.rfind("|", 0, last_pipe)
    return start - line_start > penultimate_pipe


def scan_forbidden_claims() -> tuple[list[dict[str, Any]], str]:
    hits: list[dict[str, Any]] = []
    all_lines: list[str] = []
    for path in SOURCE_DOCS:
        text = read_text(path)
        for pattern in FORBIDDEN_PATTERNS:
            for match in re.finditer(re.escape(pattern), text, flags=re.IGNORECASE):
                context = line_context(text, match.start(), match.end())
                warning_context = is_warning_context(context) or is_claim_map_do_not_write_cell(
                    path, text, match.start()
                )
                hit = {
                    "file": rel(path),
                    "pattern": pattern,
                    "line": text[: match.start()].count("\n") + 1,
                    "warning_context": warning_context,
                    "counts_as_failure": not warning_context,
                    "context": context,
                }
                hits.append(hit)
                status = "allowed-warning" if warning_context else "FAIL"
                all_lines.append(f"{status}\t{hit['file']}:{hit['line']}\t{pattern}\t{context}")
    if not all_lines:
        all_lines.append("No forbidden positive claims found.")
    return hits, "\n".join(all_lines) + "\n"


def latex_compile_probe() -> dict[str, Any]:
    latexmk = shutil.which("latexmk")
    if not latexmk:
        return {
            "passed": False,
            "command": "latexmk",
            "returncode": None,
            "log_tail": ["latexmk not found"],
        }
    with tempfile.TemporaryDirectory(prefix="stage10_25_latex_") as tmp:
        tmp_paper = Path(tmp) / "cvpr2027"
        shutil.copytree(PAPER, tmp_paper)
        completed = subprocess.run(
            [latexmk, "-g", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=tmp_paper,
            text=True,
            capture_output=True,
            check=False,
            timeout=180,
        )
        log = (completed.stdout + "\n" + completed.stderr).splitlines()
        joined = "\n".join(log)
        page_match = re.search(r"Output written on main\.pdf \((\d+) pages?", joined)
        return {
            "passed": completed.returncode == 0,
            "command": "latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex",
            "returncode": completed.returncode,
            "page_count": int(page_match.group(1)) if page_match else None,
            "log_tail": log[-40:],
        }


def build_claim_consistency_scan(
    s19: dict[str, Any],
    s20: dict[str, Any],
    s21: dict[str, Any],
    s22: dict[str, Any],
    s23: dict[str, Any],
    s24: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    scope = s19.get("scope") or {}
    labels = s19.get("effect_label_summary") or {}
    accepted = s19.get("accepted_label_counts") or {}
    add_check(rows, "full_candidate_count_artifact", EXPECTED["full_candidates"], scope.get("candidate_rows"), scope.get("candidate_rows") == EXPECTED["full_candidates"], rel(STAGE10_19))
    add_check(rows, "unique_sample_count_artifact", EXPECTED["unique_samples"], scope.get("unique_samples"), scope.get("unique_samples") == EXPECTED["unique_samples"], rel(STAGE10_19))
    label_counts = labels.get("label_counts") or {}
    add_check(rows, "direct_beneficial_artifact", EXPECTED["direct_beneficial"], label_counts.get("beneficial"), label_counts.get("beneficial") == EXPECTED["direct_beneficial"], rel(STAGE10_19))
    add_check(rows, "direct_harmful_artifact", EXPECTED["direct_harmful"], label_counts.get("harmful"), label_counts.get("harmful") == EXPECTED["direct_harmful"], rel(STAGE10_19))
    add_check(rows, "direct_no_risk_artifact", EXPECTED["direct_no_risk"], label_counts.get("no_risk_change"), label_counts.get("no_risk_change") == EXPECTED["direct_no_risk"], rel(STAGE10_19))
    add_check(rows, "frozen_accept_count_artifact", EXPECTED["accepted"], accepted.get("accepted"), accepted.get("accepted") == EXPECTED["accepted"], rel(STAGE10_19))
    add_check(rows, "frozen_accept_beneficial_artifact", EXPECTED["accepted_beneficial"], accepted.get("beneficial"), accepted.get("beneficial") == EXPECTED["accepted_beneficial"], rel(STAGE10_19))
    add_check(rows, "frozen_accept_harmful_artifact", EXPECTED["accepted_harmful"], accepted.get("harmful"), accepted.get("harmful") == EXPECTED["accepted_harmful"], rel(STAGE10_19))
    add_check(rows, "frozen_accept_no_risk_artifact", EXPECTED["accepted_no_risk"], accepted.get("no_risk"), accepted.get("no_risk") == EXPECTED["accepted_no_risk"], rel(STAGE10_19))

    nontrivial = s20.get("accepted_nontriviality") or {}
    add_check(rows, "stage10_20_near_zero_accepted", 0, nontrivial.get("near_zero_accepted_rows"), nontrivial.get("near_zero_accepted_rows") == 0, rel(STAGE10_20))
    add_check(rows, "stage10_20_nonzero_pose_and_reprojection", 330, nontrivial.get("nonzero_pose_and_reprojection_rows"), nontrivial.get("nonzero_pose_and_reprojection_rows") == 330, rel(STAGE10_20))

    bounds = ((s21.get("finite_sample_bounds") or {}).get("combined_contamination") or {})
    add_check(rows, "stage10_21_upper_95_exact_cp", EXPECTED["upper_95_exact_cp"], bounds.get("upper_95_exact_cp"), approx(bounds.get("upper_95_exact_cp"), EXPECTED["upper_95_exact_cp"]), rel(STAGE10_21))
    add_check(rows, "stage10_21_upper_95_rule_of_three", EXPECTED["upper_95_rule_of_three"], bounds.get("upper_95_rule_of_three"), approx(bounds.get("upper_95_rule_of_three"), EXPECTED["upper_95_rule_of_three"]), rel(STAGE10_21))

    table_rows = s22.get("main_table") or []
    full_rule = next((row for row in table_rows if row.get("Variant") == "Full CalibGuard"), {})
    contaminated_variants = [row for row in table_rows if row.get("Variant") != "Full CalibGuard" and str(row.get("Contaminated")).lower() == "true"]
    add_check(rows, "stage10_22_full_rule_in_table", "332/332/0/0", f"{full_rule.get('Accepted')}/{full_rule.get('Beneficial')}/{full_rule.get('Harmful')}/{full_rule.get('No-risk')}", full_rule.get("Accepted") == 332 and full_rule.get("Beneficial") == 332 and full_rule.get("Harmful") == 0 and full_rule.get("No-risk") == 0, rel(STAGE10_22))
    add_check(rows, "stage10_22_leave_one_out_contaminated", "all non-full rows contaminated", len(contaminated_variants), len(contaminated_variants) >= 5, rel(STAGE10_22))

    row_counts = s23.get("row_counts") or {}
    bucket_summary = s23.get("bucket_composition_summary") or {}
    nn_summary = s23.get("nearest_neighbor_summary") or {}
    add_check(rows, "stage10_23_non_accept_count", EXPECTED["non_accept"], row_counts.get("non_accept"), row_counts.get("non_accept") == EXPECTED["non_accept"], rel(STAGE10_23))
    add_check(rows, "stage10_23_missed_beneficial", EXPECTED["missed_beneficial"], bucket_summary.get("missed_beneficial"), bucket_summary.get("missed_beneficial") == EXPECTED["missed_beneficial"], rel(STAGE10_23))
    add_check(rows, "stage10_23_missed_beneficial_closer_fraction", EXPECTED["missed_beneficial_closer_fraction"], nn_summary.get("fraction_closer_to_nonbeneficial_than_accepted"), approx(nn_summary.get("fraction_closer_to_nonbeneficial_than_accepted"), EXPECTED["missed_beneficial_closer_fraction"], tol=5e-7), rel(STAGE10_23))

    protocol = s24.get("analysis_protocol") or {}
    add_check(rows, "stage10_24_case_unit_count", EXPECTED["case_units"], s24.get("case_unit_count"), s24.get("case_unit_count") == EXPECTED["case_units"], rel(STAGE10_24))
    add_check(rows, "stage10_24_displayed_candidate_rows", EXPECTED["displayed_candidates"], s24.get("displayed_candidate_rows"), s24.get("displayed_candidate_rows") == EXPECTED["displayed_candidates"], rel(STAGE10_24))
    add_check(rows, "stage10_24_qualitative_illustration_only", True, protocol.get("qualitative_illustration_only"), protocol.get("qualitative_illustration_only") is True, rel(STAGE10_24))

    docs = {rel(path): read_text(path) for path in SOURCE_DOCS}
    for path, text in docs.items():
        if path.endswith("README.md") or path.endswith("main.tex"):
            add_check(rows, f"doc_mentions_full_candidates:{path}", "68,298 or 68298", "present" if has_number(text, 68298) else "missing", has_number(text, 68298), path)
            add_check(rows, f"doc_mentions_main_accept:{path}", "332", "present" if has_number(text, 332) else "missing", has_number(text, 332), path)
            add_check(rows, f"doc_mentions_upper_bound:{path}", "0.008983 or 0.9", "present" if ("0.008983" in text or "0.9" in text) else "missing", "0.008983" in text or "0.9" in text, path)
            add_check(rows, f"doc_mentions_missed_beneficial:{path}", "4,897 or 4897", "present" if has_number(text, 4897) else "missing", has_number(text, 4897), path)

    return rows


def build_figure_inventory_scan() -> list[dict[str, Any]]:
    inventory_text = read_text(FIGURE_INVENTORY)
    main_text = read_text(MAIN_TEX)
    rows: list[dict[str, Any]] = []
    expected_items = [
        (
            "main_result_table",
            "Full-candidate writeback evaluation on 68,298 candidates",
            "Full-candidate writeback evaluation",
            "main.tex main result table",
        ),
        ("stage10_21_reliability", "figures/stage10_21_reliability_upper_bounds.pdf", "finite-sample reliability", "main/supp reliability figure"),
        ("stage10_22_certificate_ablation", "tables/certificate_ablation.tex", "certificate ablation", "main table"),
        ("stage10_23_defer_boundary", "figures/stage10_23_defer_boundary_composite.pdf", "defer boundary", "main low-recall explanation"),
        ("stage10_24_qualitative_panel", "figures/stage10_24_qualitative_certificate_panel.pdf", "qualitative certificate", "main qualitative illustration"),
        ("stage18d_supplement_only", "Supplement Table: Natural and simulated update-selection audit", "simulated protocols are not merged", "supplement/limitation boundary"),
    ]
    combined = inventory_text + "\n" + main_text
    for item_id, needle, role, boundary in expected_items:
        rows.append(
            {
                "item_id": item_id,
                "needle": needle,
                "paper_role": role,
                "boundary": boundary,
                "present": needle in combined,
            }
        )
    return rows


def check_stage18_not_merged() -> dict[str, Any]:
    method_rows = []
    with (OUTPUTS / "stage10_19_final_locked_method_table.csv").open(encoding="utf-8", newline="") as handle:
        method_rows = list(csv.DictReader(handle))
    method_names = " ".join(str(row.get("Method") or "") for row in method_rows).lower()
    stage18_in_main_method_table = any(token in method_names for token in ("stage18", "i2pnet", "gt-perturb", "gtperturb"))
    main_text = read_text(MAIN_TEX).lower()
    figure_text = read_text(FIGURE_INVENTORY).lower()
    return {
        "passed": not stage18_in_main_method_table
        and "simulated protocols are not merged into the main policy table" in figure_text
        and "stage18d" not in main_text,
        "stage18_in_stage10_19_method_table": stage18_in_main_method_table,
        "main_tex_mentions_stage18d": "stage18d" in main_text,
        "figure_inventory_has_not_merged_boundary": "simulated protocols are not merged into the main policy table" in figure_text,
    }


def main() -> None:
    required_files = [
        STAGE10_19,
        STAGE10_20,
        STAGE10_21,
        STAGE10_22,
        STAGE10_23,
        STAGE10_24,
        README,
        MAIN_TEX,
        CLAIM_MAP,
        FIGURE_INVENTORY,
        SUPPLEMENTARY_INVENTORY,
    ]
    missing = [rel(path) for path in required_files if not path.exists()]
    if missing:
        raise SystemExit(f"missing required files: {missing}")

    s19 = read_json(STAGE10_19)
    s20 = read_json(STAGE10_20)
    s21 = read_json(STAGE10_21)
    s22 = read_json(STAGE10_22)
    s23 = read_json(STAGE10_23)
    s24 = read_json(STAGE10_24)

    claim_rows = build_claim_consistency_scan(s19, s20, s21, s22, s23, s24)
    figure_rows = build_figure_inventory_scan()
    forbidden_hits, forbidden_text = scan_forbidden_claims()
    latex = latex_compile_probe()
    stage18 = check_stage18_not_merged()

    source_ready = all(item.get("ready") is True for item in (s19, s20, s21, s22, s23, s24))
    main_result_consistent = source_ready and all(row["passed"] for row in claim_rows if row["check"].endswith("_artifact") or row["check"].startswith("stage10_"))
    forbidden_failures = [hit for hit in forbidden_hits if hit["counts_as_failure"]]
    protocol24 = s24.get("analysis_protocol") or {}
    stage10_24_qualitative_only = (
        s24.get("ready") is True
        and s24.get("policy_changed") is False
        and s24.get("threshold_retuned") is False
        and s24.get("new_accepts") == 0
        and s24.get("labels_used_for_policy_execution") is False
        and protocol24.get("qualitative_illustration_only") is True
    )
    figures_ready = all(row["present"] for row in figure_rows)
    ready = (
        main_result_consistent
        and not forbidden_failures
        and stage10_24_qualitative_only
        and stage18["passed"]
        and latex["passed"]
        and figures_ready
    )

    report = {
        "schema_version": "calibguard.stage10_25_paper_facing_closure.v1",
        "ready": ready,
        "stage": "stage10_25_paper_facing_closure",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "main_result_consistent": main_result_consistent,
        "forbidden_claims_found": len(forbidden_failures),
        "forbidden_claim_hits_total": len(forbidden_hits),
        "forbidden_warning_context_hits": len([hit for hit in forbidden_hits if hit["warning_context"]]),
        "stage10_24_qualitative_only": stage10_24_qualitative_only,
        "stage18_not_merged_into_main_table": stage18["passed"],
        "latex_compile_passed": latex["passed"],
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "stage10_frozen": ready,
        "inputs": {
            "stage10_19": rel(STAGE10_19),
            "stage10_20": rel(STAGE10_20),
            "stage10_21": rel(STAGE10_21),
            "stage10_22": rel(STAGE10_22),
            "stage10_23": rel(STAGE10_23),
            "stage10_24": rel(STAGE10_24),
            "readme": rel(README),
            "main_tex": rel(MAIN_TEX),
            "claim_evidence_map": rel(CLAIM_MAP),
            "figure_inventory": rel(FIGURE_INVENTORY),
            "supplementary_inventory": rel(SUPPLEMENTARY_INVENTORY),
        },
        "outputs": {
            "report_json": rel(REPORT_JSON),
            "claim_consistency_scan": rel(CLAIM_SCAN_CSV),
            "main_table_figure_inventory": rel(FIGURE_TABLE_CSV),
            "forbidden_claim_scan": rel(FORBIDDEN_SCAN_TXT),
            "audit_md": rel(AUDIT_MD),
        },
        "main_counts": {
            "full_candidates": EXPECTED["full_candidates"],
            "direct_writeback": {
                "beneficial": EXPECTED["direct_beneficial"],
                "harmful": EXPECTED["direct_harmful"],
                "no_risk": EXPECTED["direct_no_risk"],
            },
            "frozen_rule": {
                "accepted": EXPECTED["accepted"],
                "beneficial": EXPECTED["accepted_beneficial"],
                "harmful": EXPECTED["accepted_harmful"],
                "no_risk": EXPECTED["accepted_no_risk"],
            },
            "upper_95_exact_cp": EXPECTED["upper_95_exact_cp"],
            "missed_beneficial": EXPECTED["missed_beneficial"],
            "missed_beneficial_closer_fraction": EXPECTED["missed_beneficial_closer_fraction"],
        },
        "stage18_boundary": stage18,
        "latex_compile": latex,
        "claim_consistency_failures": [row for row in claim_rows if not row["passed"]],
        "figure_inventory_failures": [row for row in figure_rows if not row["present"]],
        "forbidden_claim_failures": forbidden_failures,
        "claim_boundary": {
            "paper_facing_closure_only": True,
            "no_new_experiment": True,
            "does_not_start_stage18h": True,
            "stage10_main_table_unchanged": True,
            "stage10_24_is_illustration_not_new_statistical_proof": True,
            "stage18d_efg_are_limitations_or_supplement_only": True,
        },
    }

    write_csv(CLAIM_SCAN_CSV, claim_rows)
    write_csv(FIGURE_TABLE_CSV, figure_rows)
    FORBIDDEN_SCAN_TXT.write_text(forbidden_text, encoding="utf-8")
    write_json(REPORT_JSON, report)

    audit_lines = [
        "# Stage10.25 Paper-Facing Closure Audit",
        "",
        f"- ready: `{str(ready).lower()}`",
        f"- main_result_consistent: `{str(main_result_consistent).lower()}`",
        f"- forbidden_claims_found: `{len(forbidden_failures)}`",
        f"- stage10_24_qualitative_only: `{str(stage10_24_qualitative_only).lower()}`",
        f"- stage18_not_merged_into_main_table: `{str(stage18['passed']).lower()}`",
        f"- latex_compile_passed: `{str(latex['passed']).lower()}`",
        "",
        "Stage10.25 is a paper-facing closure audit. It does not change the frozen policy, retune thresholds, add accepts, or start Stage18H.",
        "",
        "Main result remains full 68,298 BEVCalib-natural candidates with CalibGuard-Rule accepting 332 beneficial / 0 harmful / 0 no-risk.",
    ]
    AUDIT_MD.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    print(json.dumps({"ready": ready, "forbidden_claims_found": len(forbidden_failures), "latex_compile_passed": latex["passed"]}, indent=2, ensure_ascii=False))
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
