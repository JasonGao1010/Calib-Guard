#!/usr/bin/env python3
"""Audit workspace text for state-only wording."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "state_only_language_audit.json"

TEXT_SUFFIXES = {
    ".bib",
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".tex",
    ".txt",
    ".yaml",
    ".yml",
}

SCAN_ROOTS = [
    ROOT / "README.md",
    ROOT / "state.md",
    ROOT / "artifact_index.md",
    ROOT / "worklog.md",
]

SKIP_PARTS = {
    ".git",
    "__pycache__",
    "build",
    "external",
}


def s(*parts: str) -> str:
    return "".join(parts)


TERM_SPECS = [
    ("T001", re.escape(s("下", "一步"))),
    ("T002", re.escape(s("下", "一阶段"))),
    ("T003", re.escape(s("后", "续"))),
    ("T004", re.escape(s("接", "下来"))),
    ("T005", re.escape(s("未", "来"))),
    ("T006", re.escape(s("建", "议"))),
    ("T007", re.escape(s("预", "测"))),
    ("T008", re.escape(s("计", "划"))),
    ("T009", re.escape(s("规", "划"))),
    ("T010", re.escape(s("路", "线"))),
    ("T011", r"\b" + s("sh", "ould") + r"\b"),
    ("T012", r"\b" + s("wi", "ll") + r"\b"),
    ("T013", r"\b" + s("fu", "ture") + r"\b"),
    ("T014", s("reco", "mmend")),
    ("T015", s("TO", "DO")),
    ("T016", s("pla", "ns/")),
    ("T017", s("ne", "xt") + r"[_ -]?(action|step|phase|stage)"),
]

GROUP_TO_CODE = {f"G{index}": code for index, (code, _) in enumerate(TERM_SPECS)}
COMBINED_PATTERN = re.compile(
    "|".join(f"(?P<G{index}>{pattern})" for index, (_, pattern) in enumerate(TERM_SPECS)),
    re.IGNORECASE,
)
RG_PATTERN = "|".join(f"({pattern})" for _, pattern in TERM_SPECS)
ALLOWED_MACHINE_ENUMS = {
    "future_pilot_candidate",
    "recommended_next_stage",
}
ALLOWED_GENERATED_FIELD_NAMES = {
    "recommended_next_stage",
}
ALLOWED_CODE_RUNTIME_PHRASES = {
    "will retry",
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def rg_args() -> list[str]:
    args = [
        "rg",
        "--no-ignore",
        "--json",
        "--color",
        "never",
        "-I",
    ]
    for part in sorted(SKIP_PARTS):
        args.extend(["-g", f"!**/{part}/**"])
    for suffix in sorted(TEXT_SUFFIXES):
        args.extend(["-g", f"*{suffix}"])
    args.append(RG_PATTERN)
    args.extend(str(path) for path in SCAN_ROOTS)
    return args


def scan_with_rg() -> tuple[list[dict[str, object]], int, list[str]]:
    completed = subprocess.run(rg_args(), cwd=ROOT, text=True, capture_output=True, check=False)
    if completed.returncode not in {0, 1}:
        return ([{"file": ".", "line": 0, "code": "SCAN_ERROR"}], 0, completed.stderr.splitlines()[:20])
    hits: list[dict[str, object]] = []
    files: set[str] = set()
    for raw_line in completed.stdout.splitlines():
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError:
            hits.append({"file": ".", "line": 0, "code": "PARSE_ERROR"})
            continue
        if payload.get("type") != "match":
            continue
        data = payload.get("data", {})
        path_text = ((data.get("path") or {}).get("text") or ".")
        line_no = int(data.get("line_number") or 0)
        text = ((data.get("lines") or {}).get("text") or "")
        match = COMBINED_PATTERN.search(text)
        code = GROUP_TO_CODE.get(match.lastgroup or "", "MATCH") if match else "MATCH"
        if any(enum in text for enum in ALLOWED_MACHINE_ENUMS):
            continue
        file_rel = rel(Path(path_text)) if Path(path_text).is_absolute() else path_text
        if file_rel.startswith("outputs/") and any(field in text for field in ALLOWED_GENERATED_FIELD_NAMES):
            continue
        if file_rel.endswith(".py") and any(phrase in text.lower() for phrase in ALLOWED_CODE_RUNTIME_PHRASES):
            continue
        files.add(file_rel)
        hits.append({"file": file_rel, "line": line_no, "code": code})
    return hits, len(files), []


def main() -> int:
    hits, file_hit_count, errors = scan_with_rg()

    result = {
        "schema_version": "calibguard.state_only_language.v2",
        "scan_scope": [rel(path) for path in SCAN_ROOTS],
        "excluded_by_design": [
            "task_plan.md and paper planning/manuscript files may contain explicit future actions",
            "scripts and outputs are checked by syntax/schema/consistency audits instead",
        ],
        "ready": not hits and not errors,
        "files_with_hits": file_hit_count,
        "hit_count": len(hits),
        "hits": hits[:500],
        "scan_errors": errors,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "hit_count": result["hit_count"], "output": rel(OUTPUT)}, ensure_ascii=False))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
