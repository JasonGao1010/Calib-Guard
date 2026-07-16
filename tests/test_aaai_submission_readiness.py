from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_aaai_submission_readiness.py"
CANONICAL_JSON = ROOT / "outputs/aaai_submission_readiness.json"
CANONICAL_MARKDOWN = ROOT / "paper/aaai2027/submission_readiness.md"


def load_checker():
    spec = importlib.util.spec_from_file_location("aaai_submission_readiness", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def snapshot(path: Path) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, None
    return True, hashlib.sha256(path.read_bytes()).hexdigest()


def test_font_parser_rejects_type3_cid_and_unembedded_fonts() -> None:
    checker = load_checker()
    safe = """\
name                                 type              encoding         emb sub uni object ID
------------------------------------ ----------------- ---------------- --- --- --- ---------
AAAAAA+Termes                        Type 1            Custom           yes yes yes      4  0
"""
    rejected = """\
name                                 type              encoding         emb sub uni object ID
------------------------------------ ----------------- ---------------- --- --- --- ---------
AAAAAA+Bad                           Type 3            Custom           yes yes yes      4  0
BBBBBB+CID                           CID TrueType      Identity-H       yes yes yes      5  0
CCCCCC+Loose                         TrueType          WinAnsi          no  no  yes      6  0
"""
    assert checker.parse_pdffonts_output(safe)["ready"] is True
    parsed = checker.parse_pdffonts_output(rejected)
    assert parsed["ready"] is False
    assert len(parsed["rejected"]) == 3


def test_tex_analysis_detects_forbidden_package_and_citation_mismatch() -> None:
    checker = load_checker()
    tex = r"""
\documentclass[letterpaper]{article}
\usepackage[submission]{aaai2027}
\usepackage{geometry}
\pdfinfo{/TemplateVersion (2027.1)}
\author{Anonymous Submission}
\affiliations{}
\begin{document}
\citep{known,missing}
\bibliography{references}
\end{document}
"""
    bib = r"""
@article{known, title={Known}, year={2026}}
@article{orphan, title={Orphan}, year={2026}}
"""
    result = checker.analyze_tex_source(tex, bib)
    assert result["forbidden_packages"] == ["geometry"]
    assert result["missing_citation_keys"] == ["missing"]
    assert result["orphan_reference_keys"] == ["orphan"]
    assert result["anonymous_author"] is True


def test_help_is_side_effect_free() -> None:
    before = {
        CANONICAL_JSON: snapshot(CANONICAL_JSON),
        CANONICAL_MARKDOWN: snapshot(CANONICAL_MARKDOWN),
    }
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "Default execution is read-only" in completed.stdout
    assert {
        CANONICAL_JSON: snapshot(CANONICAL_JSON),
        CANONICAL_MARKDOWN: snapshot(CANONICAL_MARKDOWN),
    } == before


def test_default_current_workspace_run_is_read_only() -> None:
    before = {
        CANONICAL_JSON: snapshot(CANONICAL_JSON),
        CANONICAL_MARKDOWN: snapshot(CANONICAL_MARKDOWN),
    }
    completed = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["paper_package_ready"] is True
    assert report["end_to_end_perception_ready"] is False
    assert report["summary"]["required_failures"] == []
    assert {
        CANONICAL_JSON: snapshot(CANONICAL_JSON),
        CANONICAL_MARKDOWN: snapshot(CANONICAL_MARKDOWN),
    } == before


def test_explicit_output_writes_json_and_markdown(tmp_path: Path) -> None:
    output = tmp_path / "readiness.json"
    markdown = tmp_path / "readiness.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["paper_package_ready"] is True
    assert report["end_to_end_perception_ready"] is False
    text = markdown.read_text(encoding="utf-8")
    assert "Paper package ready: **true**" in text
    assert "End-to-end perception ready: **false**" in text
