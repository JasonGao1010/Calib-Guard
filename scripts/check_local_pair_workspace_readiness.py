#!/usr/bin/env python3
"""Check the active CalibGuard workspace contract."""

from __future__ import annotations

import json
from pathlib import Path

from semantic_temporal_readiness_common import build_state, write_result


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "local_pair_workspace_readiness.json"


def main() -> None:
    state = build_state()
    result = {
        "schema_version": "calibguard.workspace_readiness.semantic_temporal.v1",
        "ready": state["ready"],
        "active_mainline": state["active_mainline"],
        "current_stage": state["current_stage"],
        "next_phase": state["next_phase"],
        "active_docs": state["docs"]["active_docs"],
        "required_code_entries": state["code"]["required_code_entries"],
        "temporal_window": state["temporal_window"],
        "smoke_evidence": state["smoke_evidence"],
        "ordinary_evidence": state["ordinary_evidence"],
        "semantic_quality": state["semantic_quality"],
        "stage6_boundary": state["stage6_boundary"],
        "stage7_semantic_regions": state["stage7_semantic_regions"],
        "stage8_temporal_window": state["stage8_temporal_window"],
        "stage10_policy": state["stage10_policy"],
        "failures": state["failures"],
    }
    write_result(OUTPUT, result)
    print(json.dumps({"ready": result["ready"], "failures": result["failures"]}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
