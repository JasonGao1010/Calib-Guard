#!/usr/bin/env python3
"""Read-only AAAI-27 submission-package readiness checker.

The checker intentionally ignores the historical Stage12--24 route.  It audits
only the current AAAI paper package and its frozen paper-facing evidence.
Without ``--output`` it prints JSON to stdout and never writes to the workspace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "calibguard.aaai27.submission_readiness.v1"
OFFICIAL_STYLE_SHA256 = "391bce82815bf698b8e382dd3ae7e30c75d7ab46df140cb295b1266016bc8623"
OFFICIAL_BST_SHA256 = "5db7765ba99de5c1e4686f9b3940a0add9c5e702f2164514462bec130ccb6e3c"
CLEAN_P3_FEATURE_SCHEMA_SHA256 = (
    "626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034"
)
FORBIDDEN_PACKAGES = {
    "a4",
    "a4wide",
    "anysize",
    "authblk",
    "fontspec",
    "fullpage",
    "geometry",
    "hyperref",
    "mathptmx",
    "navigator",
    "setspace",
    "times",
    "titlesec",
    "typearea",
}
FORBIDDEN_LAYOUT_COMMANDS = (
    r"\textwidth",
    r"\textheight",
    r"\oddsidemargin",
    r"\evensidemargin",
    r"\topmargin",
    r"\headheight",
    r"\headsep",
    r"\footskip",
    r"\columnsep",
)
ALLOWED_CHECKLIST_ANSWERS = {"yes", "no", "partial", "na"}


@dataclass
class Check:
    check_id: str
    category: str
    status: str
    required_for_paper_package: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.check_id,
            "category": self.category,
            "status": self.status,
            "required_for_paper_package": self.required_for_paper_package,
            "message": self.message,
            "details": self.details,
        }


class Audit:
    def __init__(self) -> None:
        self.checks: list[Check] = []

    def required(
        self,
        check_id: str,
        category: str,
        passed: bool,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.checks.append(
            Check(
                check_id=check_id,
                category=category,
                status="pass" if passed else "fail",
                required_for_paper_package=True,
                message=message,
                details=details or {},
            )
        )

    def boundary(
        self,
        check_id: str,
        category: str,
        ready: bool,
        ready_message: str,
        limited_message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.checks.append(
            Check(
                check_id=check_id,
                category=category,
                status="pass" if ready else "warn",
                required_for_paper_package=False,
                message=ready_message if ready else limited_message,
                details=details or {},
            )
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the current AAAI-27 manuscript, checklist, figures, and "
            "paper-facing evidence. Default execution is read-only."
        )
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="CalibGuard workspace root (default: inferred from this script).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Explicit JSON output path. Without this flag no file is written.",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        help="Optional Markdown report path; valid only together with --output.",
    )
    args = parser.parse_args(argv)
    if args.markdown is not None and args.output is None:
        parser.error("--markdown requires --output; default execution is read-only")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def strip_tex_comments(text: str) -> str:
    cleaned: list[str] = []
    for line in text.splitlines():
        output: list[str] = []
        for index, char in enumerate(line):
            if char == "%" and (index == 0 or line[index - 1] != "\\"):
                break
            output.append(char)
        cleaned.append("".join(output))
    return "\n".join(cleaned)


def extract_packages(tex: str) -> set[str]:
    packages: set[str] = set()
    for match in re.finditer(
        r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", strip_tex_comments(tex)
    ):
        packages.update(part.strip() for part in match.group(1).split(",") if part.strip())
    return packages


def extract_citations(tex: str) -> set[str]:
    citations: set[str] = set()
    pattern = (
        r"\\cite(?:t|p|alt|alp|author|year|yearpar)?\*?"
        r"(?:\[[^\]]*\])?(?:\[[^\]]*\])?\{([^}]*)\}"
    )
    for match in re.finditer(pattern, strip_tex_comments(tex)):
        citations.update(key.strip() for key in match.group(1).split(",") if key.strip())
    return citations


def extract_bib_keys(bib: str) -> list[str]:
    return re.findall(r"@[A-Za-z]+\s*\{\s*([^,\s]+)", bib)


def analyze_tex_source(tex: str, bib: str) -> dict[str, Any]:
    clean = strip_tex_comments(tex)
    packages = extract_packages(clean)
    forbidden_packages = sorted(packages & FORBIDDEN_PACKAGES)
    forbidden_layout = sorted(
        command
        for command in FORBIDDEN_LAYOUT_COMMANDS
        if re.search(
            rf"\\(?:setlength|addtolength)\s*\{{\s*{re.escape(command)}\s*\}}",
            clean,
        )
    )
    author_matches = re.findall(r"\\author\s*\{([^}]*)\}", clean, flags=re.DOTALL)
    affiliation_matches = re.findall(
        r"\\affiliations\s*\{([^}]*)\}", clean, flags=re.DOTALL
    )
    anonymous_author = (
        len(author_matches) == 1
        and re.sub(r"\s+", " ", author_matches[0]).strip().lower()
        == "anonymous submission"
    )
    affiliations_empty = not affiliation_matches or all(
        not re.sub(r"\s+", "", value) for value in affiliation_matches
    )
    identity_macros = sorted(
        macro
        for macro in (
            r"\thanks",
            r"\authornote",
            r"\authornotemark",
            r"\correspondingauthor",
            r"\institution",
            r"\email",
        )
        if macro in clean
    )
    acknowledgement = bool(re.search(r"\\(?:section|section\*)\s*\{acknowledg", clean, re.I))
    submission_mode = bool(
        re.search(r"\\usepackage\s*\[\s*submission\s*\]\s*\{aaai2027\}", clean)
    )
    letter_class = bool(
        re.search(r"\\documentclass\s*\[\s*letterpaper\s*\]\s*\{article\}", clean)
    )
    template_metadata = bool(
        re.search(r"/TemplateVersion\s*\(\s*2027\.1\s*\)", clean)
    )
    bibliography = re.findall(r"\\bibliography\s*\{([^}]*)\}", clean)
    bibliography_ok = bibliography == ["references"]
    manual_bibliography_style = bool(re.search(r"\\bibliographystyle\s*\{", clean))
    cited = extract_citations(clean)
    bib_keys_list = extract_bib_keys(bib)
    bib_keys = set(bib_keys_list)
    duplicate_bib_keys = sorted(
        key for key in bib_keys if bib_keys_list.count(key) > 1
    )
    missing_citations = sorted(cited - bib_keys)
    orphan_references = sorted(bib_keys - cited)
    included_graphics = [
        match.strip()
        for match in re.findall(
            r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean
        )
    ]
    return {
        "packages": sorted(packages),
        "forbidden_packages": forbidden_packages,
        "forbidden_layout_commands": forbidden_layout,
        "submission_mode": submission_mode,
        "letterpaper_documentclass": letter_class,
        "template_version_2027_1": template_metadata,
        "anonymous_author": anonymous_author,
        "affiliations_empty": affiliations_empty,
        "identity_macros": identity_macros,
        "acknowledgement_section": acknowledgement,
        "bibliography_references": bibliography_ok,
        "manual_bibliography_style": manual_bibliography_style,
        "cited_keys": sorted(cited),
        "bib_keys": sorted(bib_keys),
        "duplicate_bib_keys": duplicate_bib_keys,
        "missing_citation_keys": missing_citations,
        "orphan_reference_keys": orphan_references,
        "included_graphics": included_graphics,
    }


def run_readonly(command: list[str]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    if completed.returncode != 0:
        return False, (completed.stderr or completed.stdout).strip()
    return True, completed.stdout


def parse_pdfinfo_output(output: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def parse_pdffonts_output(output: str) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    for line in output.splitlines()[2:]:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        rows.append(
            {
                "name": parts[0],
                "type": " ".join(parts[1:-6]),
                "encoding": parts[-6],
                "embedded": parts[-5],
            }
        )
    rejected = [
        row
        for row in rows
        if row["type"].lower() == "type 3"
        or "cid" in row["type"].lower()
        or "identity-h" in row["encoding"].lower()
        or row["embedded"].lower() != "yes"
    ]
    return {"rows": rows, "rejected": rejected, "ready": bool(rows) and not rejected}


def audit_pdf(
    audit: Audit,
    check_prefix: str,
    category: str,
    path: Path,
    expected_pages: int,
    *,
    check_anonymity: bool = False,
) -> None:
    audit.required(
        f"{check_prefix}_exists",
        category,
        path.is_file(),
        f"{path.name} exists.",
        {"path": str(path)},
    )
    if not path.is_file():
        return
    info_ok, info_output = run_readonly(["pdfinfo", str(path)])
    info = parse_pdfinfo_output(info_output) if info_ok else {}
    pages = int(info.get("Pages", "0")) if info.get("Pages", "").isdigit() else 0
    page_size = info.get("Page size", "")
    letter = "612 x 792 pts" in page_size and "(letter)" in page_size.lower()
    audit.required(
        f"{check_prefix}_pages_letter",
        category,
        info_ok and pages == expected_pages and letter,
        f"{path.name} is {expected_pages} page(s) on US Letter.",
        {
            "pdfinfo_ok": info_ok,
            "pages": pages,
            "expected_pages": expected_pages,
            "page_size": page_size,
            "error": "" if info_ok else info_output,
        },
    )
    fonts_ok, fonts_output = run_readonly(["pdffonts", str(path)])
    font_audit = parse_pdffonts_output(fonts_output) if fonts_ok else {
        "rows": [],
        "rejected": [],
        "ready": False,
    }
    audit.required(
        f"{check_prefix}_fonts",
        category,
        fonts_ok and font_audit["ready"],
        f"{path.name} uses embedded non-Type3, non-CID fonts.",
        {
            "pdffonts_ok": fonts_ok,
            "font_count": len(font_audit["rows"]),
            "rejected": font_audit["rejected"],
            "error": "" if fonts_ok else fonts_output,
        },
    )
    if check_anonymity:
        text_ok, pdf_text = run_readonly(["pdftotext", str(path), "-"])
        lower = pdf_text.lower() if text_ok else ""
        identity_patterns = {
            "email": bool(re.search(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", lower)),
            "home_path": "/home/" in lower,
            "github": "github.com/" in lower,
            "acknowledgement": "acknowledg" in lower,
            "known_workspace_user": "jasongao" in lower or "jason gao" in lower,
        }
        metadata_author = info.get("Author", "").strip()
        anonymous_marker = "anonymous submission" in lower
        anonymous = (
            text_ok
            and anonymous_marker
            and not metadata_author
            and not any(identity_patterns.values())
        )
        audit.required(
            f"{check_prefix}_anonymous",
            category,
            anonymous,
            f"{path.name} has an anonymous review-facing text and metadata surface.",
            {
                "pdftotext_ok": text_ok,
                "anonymous_marker": anonymous_marker,
                "metadata_author": metadata_author,
                "identity_patterns": identity_patterns,
                "error": "" if text_ok else pdf_text,
            },
        )


def resolve_input_path(workspace: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return workspace / path


def display_path(workspace: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(workspace.resolve()))
    except ValueError:
        return str(path)


def verify_hash_map(
    workspace: Path, entries: dict[str, str]
) -> tuple[bool, list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    all_match = True
    for raw_path, expected in entries.items():
        path = resolve_input_path(workspace, raw_path)
        exists = path.is_file()
        observed = sha256_file(path) if exists else None
        match = exists and observed == expected
        all_match = all_match and match
        results.append(
            {
                "path": display_path(workspace, path),
                "exists": exists,
                "expected_sha256": expected,
                "observed_sha256": observed,
                "match": match,
            }
        )
    return all_match, results


def audit_style_and_tex(audit: Audit, workspace: Path) -> dict[str, Any]:
    paper = workspace / "paper/aaai2027"
    style_paths = [
        paper / "aaai2027.sty",
        paper / "author-kit/AuthorKit27/aaai2027.sty",
    ]
    bst_paths = [
        paper / "aaai2027.bst",
        paper / "author-kit/AuthorKit27/aaai2027.bst",
    ]
    style_results = [
        {
            "path": display_path(workspace, path),
            "exists": path.is_file(),
            "observed_sha256": sha256_file(path) if path.is_file() else None,
        }
        for path in style_paths
    ]
    bst_results = [
        {
            "path": display_path(workspace, path),
            "exists": path.is_file(),
            "observed_sha256": sha256_file(path) if path.is_file() else None,
        }
        for path in bst_paths
    ]
    audit.required(
        "official_aaai2027_style_hash",
        "official_template",
        all(
            row["exists"] and row["observed_sha256"] == OFFICIAL_STYLE_SHA256
            for row in style_results
        ),
        "The submission and vendored aaai2027.sty copies match the official hash.",
        {"expected_sha256": OFFICIAL_STYLE_SHA256, "files": style_results},
    )
    audit.required(
        "official_aaai2027_bst_hash",
        "official_template",
        all(
            row["exists"] and row["observed_sha256"] == OFFICIAL_BST_SHA256
            for row in bst_results
        ),
        "The submission and vendored aaai2027.bst copies match the official hash.",
        {"expected_sha256": OFFICIAL_BST_SHA256, "files": bst_results},
    )

    tex_path = paper / "main.tex"
    bib_path = paper / "references.bib"
    source_exists = tex_path.is_file() and bib_path.is_file()
    audit.required(
        "main_sources_exist",
        "manuscript_source",
        source_exists,
        "main.tex and references.bib exist.",
        {
            "main_tex": tex_path.is_file(),
            "references_bib": bib_path.is_file(),
        },
    )
    if not source_exists:
        return {}
    tex_analysis = analyze_tex_source(
        tex_path.read_text(encoding="utf-8"),
        bib_path.read_text(encoding="utf-8"),
    )
    format_ok = (
        tex_analysis["submission_mode"]
        and tex_analysis["letterpaper_documentclass"]
        and tex_analysis["template_version_2027_1"]
    )
    audit.required(
        "main_tex_official_submission_mode",
        "manuscript_source",
        format_ok,
        "main.tex uses the official anonymous AAAI-27 Letter submission mode.",
        {
            key: tex_analysis[key]
            for key in (
                "submission_mode",
                "letterpaper_documentclass",
                "template_version_2027_1",
            )
        },
    )
    anonymous_ok = (
        tex_analysis["anonymous_author"]
        and tex_analysis["affiliations_empty"]
        and not tex_analysis["identity_macros"]
        and not tex_analysis["acknowledgement_section"]
    )
    audit.required(
        "main_tex_anonymous",
        "manuscript_source",
        anonymous_ok,
        "main.tex contains only the anonymous review author surface.",
        {
            key: tex_analysis[key]
            for key in (
                "anonymous_author",
                "affiliations_empty",
                "identity_macros",
                "acknowledgement_section",
            )
        },
    )
    packages_ok = (
        not tex_analysis["forbidden_packages"]
        and not tex_analysis["forbidden_layout_commands"]
    )
    audit.required(
        "main_tex_forbidden_packages_and_layout",
        "manuscript_source",
        packages_ok,
        "main.tex does not load forbidden layout/font packages or override page geometry.",
        {
            "packages": tex_analysis["packages"],
            "forbidden_packages": tex_analysis["forbidden_packages"],
            "forbidden_layout_commands": tex_analysis["forbidden_layout_commands"],
        },
    )
    citations_ok = (
        tex_analysis["bibliography_references"]
        and not tex_analysis["manual_bibliography_style"]
        and not tex_analysis["duplicate_bib_keys"]
        and not tex_analysis["missing_citation_keys"]
        and not tex_analysis["orphan_reference_keys"]
    )
    audit.required(
        "main_tex_citations_and_bibliography",
        "citations",
        citations_ok,
        "All manuscript citations resolve exactly once and all bibliography entries are used.",
        {
            key: tex_analysis[key]
            for key in (
                "bibliography_references",
                "manual_bibliography_style",
                "duplicate_bib_keys",
                "missing_citation_keys",
                "orphan_reference_keys",
                "cited_keys",
                "bib_keys",
            )
        },
    )
    log_path = paper / "main.log"
    blg_path = paper / "main.blg"
    logs_exist = log_path.is_file() and blg_path.is_file()
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    blg_text = blg_path.read_text(encoding="utf-8", errors="replace") if blg_path.is_file() else ""
    unresolved = sorted(
        marker
        for marker in (
            "There were undefined references",
            "Citation `",
            "Reference `",
            "undefined citations",
        )
        if marker in log_text
    )
    bibtex_warning = bool(
        re.search(r"warning--|warning\$ -- [1-9]", blg_text, flags=re.IGNORECASE)
    )
    compile_logs_ok = logs_exist and not unresolved and not bibtex_warning
    audit.required(
        "main_compile_reference_logs",
        "citations",
        compile_logs_ok,
        "The final LaTeX/BibTeX logs contain no unresolved citation or reference warning.",
        {
            "main_log_exists": log_path.is_file(),
            "main_blg_exists": blg_path.is_file(),
            "unresolved_markers": unresolved,
            "bibtex_warning": bibtex_warning,
        },
    )
    return tex_analysis


def audit_checklist_source(audit: Audit, workspace: Path) -> None:
    paper = workspace / "paper/aaai2027"
    filled_path = paper / "ReproducibilityChecklist.tex"
    official_path = paper / "author-kit/AuthorKit27/ReproducibilityChecklist.tex"
    exists = filled_path.is_file() and official_path.is_file()
    audit.required(
        "checklist_sources_exist",
        "checklist",
        exists,
        "The filled and official checklist sources exist.",
        {
            "filled": filled_path.is_file(),
            "official": official_path.is_file(),
        },
    )
    if not exists:
        return
    filled = filled_path.read_text(encoding="utf-8")
    official = official_path.read_text(encoding="utf-8")
    question_pattern = re.compile(r"^\s*\\question\{.*$", re.MULTILINE)
    filled_questions = question_pattern.findall(filled)
    official_questions = question_pattern.findall(official)
    questions_preserved = filled_questions == official_questions and bool(filled_questions)
    answers: list[str] = []
    lines = filled.splitlines()
    for index, line in enumerate(lines):
        if not re.match(r"^\s*\\question\{", line):
            continue
        answer = ""
        for candidate in lines[index + 1 :]:
            stripped = candidate.strip()
            if not stripped or stripped.startswith("%"):
                continue
            answer = stripped.lower()
            break
        answers.append(answer)
    answers_valid = (
        len(answers) == len(filled_questions)
        and all(answer in ALLOWED_CHECKLIST_ANSWERS for answer in answers)
    )
    audit.required(
        "checklist_questions_and_answers",
        "checklist",
        questions_preserved and answers_valid,
        "The official checklist questions are preserved and every response is completed.",
        {
            "question_count": len(filled_questions),
            "official_question_count": len(official_questions),
            "questions_preserved": questions_preserved,
            "answers_valid": answers_valid,
            "answers": answers,
            "placeholder_instruction_occurrences": filled.count(
                "Type your response here"
            ),
        },
    )


def audit_p1(audit: Audit, workspace: Path) -> None:
    path = workspace / "outputs/aaai_p1_evidence_recovery_report.json"
    exists = path.is_file()
    audit.required(
        "p1_report_exists",
        "paper_evidence",
        exists,
        "P1 evidence-recovery report exists.",
        {"path": display_path(workspace, path)},
    )
    if not exists:
        return
    report = load_json(path)
    recovered = report.get("recovered_stage5_effect_trail", {})
    paper_scope_ready = bool(
        recovered.get("ready")
        and report.get("derived_aggregate_recovery_complete")
        and report.get("derived_reconstruction", {}).get(
            "derived_aggregate_recovery_ready"
        )
        and recovered.get("label_mismatches") == 0
    )
    audit.required(
        "p1_paper_evidence_ready",
        "paper_evidence",
        paper_scope_ready,
        "P1 recovered effect labels and the retrospective aggregate used by the paper are ready.",
        {
            "top_level_ready": report.get("ready"),
            "primary_effect_trail_recovered": report.get(
                "primary_effect_trail_recovered"
            ),
            "derived_aggregate_recovery_complete": report.get(
                "derived_aggregate_recovery_complete"
            ),
            "paper_boundary": report.get("current_paper_boundary"),
        },
    )
    file_status = recovered.get("file_status", {})
    entries = {
        raw_path: values.get("expected_sha256", "")
        for raw_path, values in file_status.items()
        if isinstance(values, dict) and values.get("expected_sha256")
    }
    hashes_ok, results = verify_hash_map(workspace, entries)
    recorded_hash_flags = all(
        isinstance(values, dict) and values.get("hash_match") is True
        for values in file_status.values()
    )
    audit.required(
        "p1_input_hashes",
        "paper_evidence",
        bool(entries) and hashes_ok and recorded_hash_flags,
        "Every P1 recovered effect-trail input matches its frozen SHA-256.",
        {"files": results, "recorded_hash_flags": recorded_hash_flags},
    )
    full_ready = bool(report.get("ready") and report.get("primary_recovery_complete"))
    audit.boundary(
        "p1_full_historical_provenance",
        "evidence_boundary",
        full_ready,
        "Full P1 historical controller provenance is available.",
        "Full historical controller provenance remains unavailable; the paper correctly uses P1 only as retrospective evidence.",
        {
            "top_level_ready": report.get("ready"),
            "primary_recovery_complete": report.get("primary_recovery_complete"),
            "historical_development_provenance_available": report.get(
                "historical_development_provenance_available"
            ),
        },
    )


def audit_p2(audit: Audit, workspace: Path) -> None:
    path = workspace / "outputs/aaai_p2_effect_label_sensitivity_report.json"
    exists = path.is_file()
    audit.required(
        "p2_report_exists",
        "paper_evidence",
        exists,
        "P2 effect-label sensitivity report exists.",
        {"path": display_path(workspace, path)},
    )
    if not exists:
        return
    report = load_json(path)
    audit.required(
        "p2_ready",
        "paper_evidence",
        report.get("ready") is True and not report.get("failures"),
        "P2 is ready and reports no audit failure.",
        {
            "ready": report.get("ready"),
            "failures": report.get("failures"),
            "schema_version": report.get("schema_version"),
        },
    )
    inputs = report.get("inputs", {})
    input_hashes = report.get("input_hashes", {})
    entries = {
        inputs[name]: expected
        for name, expected in input_hashes.items()
        if name in inputs
    }
    hashes_ok, results = verify_hash_map(workspace, entries)
    audit.required(
        "p2_input_hashes",
        "paper_evidence",
        len(entries) == len(input_hashes) and bool(entries) and hashes_ok,
        "Every P2 input matches the report's frozen SHA-256.",
        {"files": results},
    )


def audit_p3_v2(audit: Audit, workspace: Path) -> None:
    path = workspace / "outputs/aaai_p3_v2_stats/aaai_p3_v2_statistics_report.json"
    exists = path.is_file()
    audit.required(
        "p3_v2_report_exists",
        "paper_evidence",
        exists,
        "P3-v2 clustered statistics report exists.",
        {"path": display_path(workspace, path)},
    )
    if not exists:
        return
    report = load_json(path)
    audit.required(
        "p3_v2_ready",
        "paper_evidence",
        report.get("schema_version") == "calibguard.aaai27.p3_statistics.v3"
        and report.get("ready") is True
        and report.get("scope", {}).get("scenes") == 850
        and report.get("provenance", {}).get("feature_schema_sha256")
        == CLEAN_P3_FEATURE_SCHEMA_SHA256
        and report.get("provenance", {}).get(
            "known_label_derived_columns_excluded"
        )
        == ["coverage_category"]
        and report.get("main_result", {}).get(
            "all_learned_models_paired_auc_gap_ci_low_positive"
        )
        in {True, False},
        "P3-v2 is a leakage-repaired audit on all 850 scenes.",
        {
            "schema_version": report.get("schema_version"),
            "ready": report.get("ready"),
            "scope": report.get("scope"),
            "main_result": report.get("main_result"),
            "feature_schema_sha256": report.get("provenance", {}).get(
                "feature_schema_sha256"
            ),
        },
    )
    entries = report.get("provenance", {}).get("input_sha256", {})
    hashes_ok, results = verify_hash_map(workspace, entries)
    audit.required(
        "p3_v2_input_hashes",
        "paper_evidence",
        bool(entries) and hashes_ok,
        "Every P3-v2 input matches its recorded SHA-256.",
        {"files": results},
    )
    clean = report.get("provenance", {}).get("git_worktree_clean") is True
    audit.boundary(
        "p3_v2_generation_worktree_clean",
        "evidence_boundary",
        clean,
        "P3-v2 provenance records a clean generation worktree.",
        "P3-v2 records a dirty generation worktree; frozen input/output hashes remain the paper-facing authority.",
        {
            "git_commit": report.get("provenance", {}).get("git_commit"),
            "git_worktree_clean": report.get("provenance", {}).get(
                "git_worktree_clean"
            ),
        },
    )


def audit_p3_leakage_repair(audit: Audit, workspace: Path) -> None:
    incident_path = workspace / "outputs/aaai_p3_label_leakage_incident.json"
    incident_exists = incident_path.is_file()
    audit.required(
        "p3_label_leakage_incident_exists",
        "paper_evidence",
        incident_exists,
        "The P3 label-leakage incident report exists.",
        {"path": display_path(workspace, incident_path)},
    )
    if incident_exists:
        incident = load_json(incident_path)
        audit.required(
            "p3_label_leakage_repair_code",
            "paper_evidence",
            incident.get("leakage_confirmed") is True
            and incident.get("old_p3_results_valid") is False
            and incident.get("repair_code_ready_for_clean_rerun") is True,
            "The contaminated 44-feature result is invalidated and the repair guard is active.",
            {
                "leakage_confirmed": incident.get("leakage_confirmed"),
                "old_p3_results_valid": incident.get("old_p3_results_valid"),
                "repair_code_ready_for_clean_rerun": incident.get(
                    "repair_code_ready_for_clean_rerun"
                ),
            },
        )

    clean_path = workspace / "outputs/aaai_p3_observability_report.json"
    clean_exists = clean_path.is_file()
    audit.required(
        "p3_clean_report_exists",
        "paper_evidence",
        clean_exists,
        "The canonical leakage-repaired P3 report exists.",
        {"path": display_path(workspace, clean_path)},
    )
    if not clean_exists:
        return
    report = load_json(clean_path)
    integrity = report.get("integrity", {})
    scope = report.get("scope", {})
    audit.required(
        "p3_clean_integrity",
        "paper_evidence",
        report.get("schema_version")
        == "calibguard.aaai27.p3_scene_observability.v3"
        and report.get("ready") is True
        and scope.get("scenes") == 850
        and scope.get("feature_count") == 43
        and scope.get("feature_schema_sha256")
        == CLEAN_P3_FEATURE_SCHEMA_SHA256
        and integrity.get("feature_leakage_keys") == []
        and integrity.get("known_label_derived_columns_excluded")
        == ["coverage_category"]
        and integrity.get("linear_margin_score") == "raw_decision_function"
        and integrity.get("mlp_internal_row_validation") is False,
        "Canonical P3 uses the 43-feature leak-free schema and corrected model scoring.",
        {
            "schema_version": report.get("schema_version"),
            "ready": report.get("ready"),
            "scope": scope,
            "integrity": integrity,
        },
    )


def audit_figures(
    audit: Audit, workspace: Path, tex_analysis: dict[str, Any]
) -> None:
    manifest_path = workspace / "paper/aaai2027/figure_manifest.json"
    exists = manifest_path.is_file()
    audit.required(
        "figure_manifest_exists",
        "figures",
        exists,
        "The paper figure manifest exists.",
        {"path": display_path(workspace, manifest_path)},
    )
    if not exists:
        return
    manifest = load_json(manifest_path)
    input_ok, input_results = verify_hash_map(workspace, manifest.get("inputs", {}))
    output_ok, output_results = verify_hash_map(
        workspace, manifest.get("outputs", {})
    )
    audit.required(
        "figure_manifest_hashes",
        "figures",
        manifest.get("schema_version") == "calibguard.aaai27.figures.v2"
        and input_ok
        and output_ok
        and bool(input_results)
        and bool(output_results),
        "All figure inputs and exported outputs match the manifest hashes.",
        {
            "schema_version": manifest.get("schema_version"),
            "inputs": input_results,
            "outputs": output_results,
        },
    )
    figure_pdf_paths = [
        resolve_input_path(workspace, raw)
        for raw in manifest.get("outputs", {})
        if raw.lower().endswith(".pdf")
    ]
    font_results: list[dict[str, Any]] = []
    font_ready = bool(figure_pdf_paths)
    for path in figure_pdf_paths:
        ok, output = run_readonly(["pdffonts", str(path)])
        parsed = parse_pdffonts_output(output) if ok else {
            "rows": [],
            "rejected": [],
            "ready": False,
        }
        current_ready = ok and parsed["ready"]
        font_ready = font_ready and current_ready
        font_results.append(
            {
                "path": display_path(workspace, path),
                "ready": current_ready,
                "font_count": len(parsed["rows"]),
                "rejected": parsed["rejected"],
                "error": "" if ok else output,
            }
        )
    audit.required(
        "figure_pdf_fonts",
        "figures",
        font_ready,
        "Every manifested figure PDF uses embedded non-Type3, non-CID fonts.",
        {"figures": font_results},
    )
    included = tex_analysis.get("included_graphics", [])
    included_paths = [
        str((workspace / "paper/aaai2027" / raw).resolve())
        for raw in included
    ]
    manifest_pdf_paths = {str(path.resolve()) for path in figure_pdf_paths}
    included_ready = bool(included_paths) and all(
        path in manifest_pdf_paths for path in included_paths
    )
    audit.required(
        "main_tex_figures_manifested",
        "figures",
        included_ready,
        "Every figure included by main.tex is covered by the figure manifest.",
        {
            "included_graphics": included,
            "unmanifested": [
                included[index]
                for index, path in enumerate(included_paths)
                if path not in manifest_pdf_paths
            ],
        },
    )


def audit_reproducibility(audit: Audit, workspace: Path) -> bool:
    path = workspace / "outputs/aaai_reproducibility_readiness.json"
    exists = path.is_file()
    audit.required(
        "reproducibility_report_exists",
        "reproducibility",
        exists,
        "The analysis/perception reproducibility boundary report exists.",
        {"path": display_path(workspace, path)},
    )
    if not exists:
        return False
    report = load_json(path)
    readiness = report.get("readiness", {})
    claims = report.get("claim_boundary", {})
    derived_ready = bool(
        readiness.get("derived_statistical_reproduction_ready")
        and readiness.get("paper_analysis_ready")
        and report.get("analysis_environment", {}).get("ready")
        and report.get("frozen_analysis_artifacts", {}).get("ready")
        and claims.get("p1_p2_p3_can_be_recomputed_from_frozen_derived_inputs")
    )
    audit.required(
        "derived_paper_reproducibility_ready",
        "reproducibility",
        derived_ready,
        "The frozen P1/P2/P3 statistical analysis environment is reproducible.",
        {
            "readiness": readiness,
            "claim_boundary": claims,
            "analysis_environment_ready": report.get(
                "analysis_environment", {}
            ).get("ready"),
            "frozen_artifacts_ready": report.get(
                "frozen_analysis_artifacts", {}
            ).get("ready"),
        },
    )
    frozen_entries = {
        artifact["path"]: artifact["expected_sha256"]
        for artifact in report.get("frozen_analysis_artifacts", {}).get(
            "artifacts", []
        )
        if artifact.get("path") and artifact.get("expected_sha256")
    }
    frozen_ok, frozen_results = verify_hash_map(workspace, frozen_entries)
    audit.required(
        "derived_reproducibility_input_hashes",
        "reproducibility",
        bool(frozen_entries) and frozen_ok,
        "Every frozen analysis artifact matches the reproducibility report hash.",
        {"files": frozen_results},
    )
    end_to_end = bool(
        readiness.get("end_to_end_perception_reproduction_ready")
    )
    boundary_consistent = (
        not end_to_end
        and claims.get("full_workspace_is_end_to_end_reproducible") is False
        and claims.get("candidate_generation_can_be_rebuilt_from_current_workspace")
        is False
    )
    audit.required(
        "perception_boundary_honest",
        "reproducibility",
        boundary_consistent,
        "End-to-end perception reproduction is explicitly and consistently recorded as unavailable.",
        {
            "end_to_end_perception_reproduction_ready": end_to_end,
            "claim_boundary": claims,
        },
    )
    audit.boundary(
        "end_to_end_perception_ready",
        "evidence_boundary",
        end_to_end,
        "End-to-end candidate generation and perception replay are reproducible.",
        "End-to-end candidate generation and perception replay remain unavailable; this does not invalidate the frozen statistical paper package.",
        {
            "perception_asset_preflight_ready": readiness.get(
                "perception_asset_preflight_ready"
            ),
            "external_code_exact_reproduction_ready": readiness.get(
                "external_code_exact_reproduction_ready"
            ),
        },
    )
    return end_to_end


def collect_artifact_hashes(workspace: Path) -> dict[str, str]:
    paths = [
        "paper/aaai2027/main.tex",
        "paper/aaai2027/main.pdf",
        "paper/aaai2027/references.bib",
        "paper/aaai2027/aaai2027.sty",
        "paper/aaai2027/aaai2027.bst",
        "paper/aaai2027/ReproducibilityChecklist.tex",
        "paper/aaai2027/ReproducibilityChecklist.pdf",
        "paper/aaai2027/figure_manifest.json",
        "outputs/aaai_p1_evidence_recovery_report.json",
        "outputs/aaai_p2_effect_label_sensitivity_report.json",
        "outputs/aaai_p3_label_leakage_incident.json",
        "outputs/aaai_p3_observability_report.json",
        "outputs/aaai_p3_v2_stats/aaai_p3_v2_statistics_report.json",
        "outputs/aaai_reproducibility_readiness.json",
    ]
    return {
        raw: sha256_file(workspace / raw)
        for raw in paths
        if (workspace / raw).is_file()
    }


def evaluate(workspace: Path) -> dict[str, Any]:
    workspace = workspace.resolve()
    audit = Audit()
    tools = {
        name: shutil.which(name)
        for name in ("pdfinfo", "pdffonts", "pdftotext")
    }
    audit.required(
        "pdf_audit_tools_available",
        "runtime",
        all(tools.values()),
        "pdfinfo, pdffonts, and pdftotext are available for read-only PDF audit.",
        {"tools": tools},
    )
    tex_analysis = audit_style_and_tex(audit, workspace)
    if all(tools.values()):
        audit_pdf(
            audit,
            "main_pdf",
            "manuscript_pdf",
            workspace / "paper/aaai2027/main.pdf",
            7,
            check_anonymity=True,
        )
    audit_checklist_source(audit, workspace)
    if all(tools.values()):
        audit_pdf(
            audit,
            "checklist_pdf",
            "checklist",
            workspace / "paper/aaai2027/ReproducibilityChecklist.pdf",
            2,
        )
    audit_p1(audit, workspace)
    audit_p2(audit, workspace)
    audit_p3_leakage_repair(audit, workspace)
    audit_p3_v2(audit, workspace)
    if all(tools.values()):
        audit_figures(audit, workspace, tex_analysis)
    end_to_end_ready = audit_reproducibility(audit, workspace)
    required_failures = [
        check.check_id
        for check in audit.checks
        if check.required_for_paper_package and check.status != "pass"
    ]
    status_counts = {
        status: sum(check.status == status for check in audit.checks)
        for status in ("pass", "warn", "fail")
    }
    paper_package_ready = not required_failures
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "workspace": str(workspace),
        "paper_package_ready": paper_package_ready,
        "end_to_end_perception_ready": end_to_end_ready,
        "decision": (
            "paper_package_ready_with_explicit_end_to_end_boundary"
            if paper_package_ready and not end_to_end_ready
            else "paper_and_end_to_end_ready"
            if paper_package_ready and end_to_end_ready
            else "paper_package_not_ready"
        ),
        "summary": {
            "checks": len(audit.checks),
            "status_counts": status_counts,
            "required_failures": required_failures,
        },
        "checks": [check.as_dict() for check in audit.checks],
        "artifact_sha256": collect_artifact_hashes(workspace),
        "boundaries": [
            "paper_package_ready covers the anonymous AAAI-27 manuscript, checklist, figures, citations, and frozen derived statistical evidence",
            "end_to_end_perception_ready is reported separately and is not inferred from paper-package readiness",
            "P1 readiness is scoped to the recovered effect trail and retrospective aggregate actually used by the paper; missing historical controller provenance remains visible",
            "no check in this script relies on the legacy Stage12--24 opening or consistency route",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    verdict = (
        "The AAAI-27 paper package is ready under its stated retrospective and "
        "derived-evidence boundary."
        if report["paper_package_ready"]
        else "The AAAI-27 paper package still has required submission blockers."
    )
    lines = [
        "# AAAI-27 Submission Readiness",
        "",
        "## Verdict",
        "",
        verdict,
        "",
        f"- Paper package ready: **{str(report['paper_package_ready']).lower()}**",
        "- End-to-end perception ready: "
        f"**{str(report['end_to_end_perception_ready']).lower()}**",
        f"- Decision: `{report['decision']}`",
        "",
        "The second status is deliberately independent. A submission package can "
        "be internally reproducible from frozen derived inputs while original "
        "candidate generation and full perception replay remain unavailable.",
        "",
        "## Checks",
        "",
        "| Status | Required | Check | Finding |",
        "|---|:---:|---|---|",
    ]
    for check in report["checks"]:
        lines.append(
            f"| {check['status']} | "
            f"{'yes' if check['required_for_paper_package'] else 'no'} | "
            f"`{check['id']}` | {check['message']} |"
        )
    lines.extend(
        [
            "",
            "## Required blockers",
            "",
        ]
    )
    failures = report["summary"]["required_failures"]
    if failures:
        lines.extend(f"- `{failure}`" for failure in failures)
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Evidence boundary",
            "",
            "- P1 passes only for the recovered primary effect trail and the "
            "retrospective aggregate used in the manuscript. Historical controller "
            "development provenance is still unavailable.",
            "- P2 and P3-v2 are accepted only when their frozen inputs match the "
            "recorded SHA-256 values.",
            "- Figure readiness requires both manifest hashes and font-safe PDF "
            "exports.",
            "- Derived P1/P2/P3 analysis is reproducible. Original candidate caches "
            "and exact end-to-end perception reproduction remain unavailable.",
            "",
            "## Regeneration",
            "",
            "Read-only audit:",
            "",
            "```bash",
            "python scripts/check_aaai_submission_readiness.py",
            "```",
            "",
            "Formal JSON and Markdown artifacts:",
            "",
            "```bash",
            "python scripts/check_aaai_submission_readiness.py \\",
            "  --output outputs/aaai_submission_readiness.json \\",
            "  --markdown paper/aaai2027/submission_readiness.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(text)
        handle.flush()
    temporary.chmod(0o644)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = evaluate(args.workspace)
    rendered_json = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(rendered_json)
    else:
        output_path = (
            args.output
            if args.output.is_absolute()
            else args.workspace.resolve() / args.output
        )
        atomic_write_text(output_path, rendered_json)
        if args.markdown is not None:
            markdown_path = (
                args.markdown
                if args.markdown.is_absolute()
                else args.workspace.resolve() / args.markdown
            )
            atomic_write_text(markdown_path, render_markdown(report))
    return 0 if report["paper_package_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
