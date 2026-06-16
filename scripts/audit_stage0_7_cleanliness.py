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
        r"TODO",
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


def until(text: str, start: str, end: str) -> str:
    start_index = text.index(start)
    end_index = text.index(end, start_index)
    return text[start_index:end_index]


def collect_scopes() -> dict[str, str]:
    readme = read(ROOT / "README.md")
    task_plan = read(ROOT / "task_plan.md")
    artifact_index = read(ROOT / "artifact_index.md")
    docs_readme = read(ROOT / "docs" / "README.md")
    nuscenes_route = read(ROOT / "docs" / "nuscenes_route.md")
    return {
        "README.md:stage0_7": between(readme, "## 阶段 0：", "## 阶段 8："),
        "task_plan.md:current_stage0_7": until(task_plan, "## 已具备", "## 下一步"),
        "artifact_index.md:stage0_7_summary": until(artifact_index, "## 当前主线", "## 核心脚本"),
        "docs/README.md:route_summary": docs_readme,
        "docs/nuscenes_route.md:stage0_7_summary": until(nuscenes_route, "## 数据和复现", "## 方法"),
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
        "forbidden_patterns": [pattern.pattern for pattern in FORBIDDEN_PATTERNS],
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
