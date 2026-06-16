#!/usr/bin/env python3
"""Audit that Stage 8 route text stays clean and current-facing."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibguard.io import read_json, write_json  # noqa: E402


OUTPUT = ROOT / "outputs" / "stage8_cleanliness_audit.json"
STAGE8_FREEZE = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"

FORBIDDEN_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bsmoke\b",
        r"\bordinary\b",
        r"\bkeyframe\b",
        r"\bscene\b",
        r"临时",
        r"暂定",
        r"TODO",
        r"FIXME",
        r"debug",
        r"\bpartial\b",
        r"\bblocked\b",
        r"方法效果已经变强",
        r"已降低有害候选接收率",
        r"已提高有益候选保留率",
    ]
]

REQUIRED_PHRASES = [
    "3 帧窗口覆盖 95.0218% 候选",
    "同一场景序列",
    "只证明时序数据基础",
    "不证明方法效果",
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def between(text: str, start: str, end: str) -> str:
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
        "README.md:stage8": between(readme, "## 阶段 8：", "## 阶段 9："),
        "task_plan.md:stage8": "\n".join(
            line for line in task_plan.splitlines() if "Stage 8" in line or "3 帧连续窗口" in line
        ),
        "artifact_index.md:stage8": "\n".join(
            line for line in artifact_index.splitlines() if "Stage 8" in line or "3 帧窗口覆盖" in line
        ),
        "docs/README.md:stage8": "\n".join(line for line in docs_readme.splitlines() if "Stage 8" in line),
        "docs/nuscenes_route.md:stage8": "\n".join(line for line in nuscenes_route.splitlines() if "Stage 8" in line),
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
    combined = "\n".join(scopes.values())
    hits: list[dict[str, Any]] = []
    for scope, text in scopes.items():
        hits.extend(hits_for(scope, text))
    if hits:
        failures.append("Stage 8 text contains temporary or overly internal wording")

    missing_phrases = [phrase for phrase in REQUIRED_PHRASES if phrase not in combined]
    if missing_phrases:
        failures.append(f"Stage 8 text misses required phrases: {missing_phrases}")

    freeze = read_json(STAGE8_FREEZE)
    if not freeze:
        failures.append(f"missing Stage 8 freeze audit: {rel(STAGE8_FREEZE)}")
    elif not freeze.get("ready") or not freeze.get("frozen"):
        failures.append("Stage 8 freeze audit is not ready and frozen")

    result = {
        "schema_version": "calibguard.stage8_cleanliness.v1",
        "ready": not failures,
        "claim": "Stage 8 route text is clean, current-facing, and bounded to temporal data support.",
        "checked_scopes": sorted(scopes),
        "required_phrases": REQUIRED_PHRASES,
        "forbidden_patterns": [pattern.pattern for pattern in FORBIDDEN_PATTERNS],
        "stage8_freeze_audit": rel(STAGE8_FREEZE) if STAGE8_FREEZE.exists() else None,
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
