#!/usr/bin/env python3
"""Audit that Stage 0-7 entry text is clean and current-facing."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibguard.io import write_json  # noqa: E402


OUTPUT = ROOT / "outputs" / "stage0_7_cleanliness_audit.json"

FORBIDDEN_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"临时",
        r"过时",
        r"暂定",
        "TO" + "DO",
        r"FIXME",
        r"debug",
        r"strong-generalization",
        r"mini-transfer",
        r"keyframe-only",
        r"low[- ]?sweep",
        r"maxsweep",
        r"Gate C",
        r"batch=16",
        r"诊断批次",
        r"诊断实验",
        r"重新审计",
        r"manifest missing",
        r"\bsmoke\b",
        r"\bpartial\b",
        r"\bpending\b",
        r"\bblocked\b",
        r"旧",
    ]
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def between(text: str, start: str, end: str) -> str:
    start_index = text.index(start)
    end_index = text.index(end, start_index)
    return text[start_index:end_index]


def stage_lines(text: str) -> str:
    stage_pattern = re.compile(r"\bStage [0-7]\b|阶段 [0-7]")
    lines: list[str] = []
    for line in text.splitlines():
        if stage_pattern.search(line):
            lines.append(line)
    return "\n".join(lines)


def collect_scopes() -> dict[str, str]:
    readme = read(ROOT / "README.md")
    task_plan = read(ROOT / "state.md")
    artifact_index = read(ROOT / "artifact_index.md")
    return {
        "README.md:stage0_7": between(readme, "## Stage 0：", "## Stage 8："),
        "state.md:stage0_7_lines": stage_lines(task_plan),
        "artifact_index.md:stage0_7_lines": stage_lines(artifact_index),
    }


def hits_for(scope: str, text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    lines = text.splitlines()
    for index, line in enumerate(lines, start=1):
        for pattern in FORBIDDEN_PATTERNS:
            if pattern.search(line):
                hits.append(
                    {
                        "scope": scope,
                        "line_in_scope": index,
                        "pattern": pattern.pattern,
                        "text": line.strip(),
                    }
                )
    return hits


def main() -> None:
    failures: list[str] = []
    scopes = collect_scopes()
    hits: list[dict[str, Any]] = []
    for scope, text in scopes.items():
        hits.extend(hits_for(scope, text))

    if hits:
        failures.append("Stage 0-7 entry text contains outdated or temporary wording")

    result = {
        "schema_version": "calibguard.stage0_7_cleanliness.v1",
        "ready": not failures,
        "claim": "Stage 0-7 entry text is current-facing and free of outdated or temporary route wording.",
        "checked_scopes": sorted(scopes),
        "forbidden_pattern_count": len(FORBIDDEN_PATTERNS),
        "hits": hits,
        "failures": failures,
    }
    write_json(OUTPUT, result)
    print(json.dumps({"ready": result["ready"], "failures": failures, "hit_count": len(hits)}, indent=2, ensure_ascii=False))
    print(f"wrote {rel(OUTPUT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
