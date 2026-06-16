#!/usr/bin/env python3
"""Check whether the current CalibGuard opening is coherent."""

from __future__ import annotations

import json
from pathlib import Path

from semantic_temporal_readiness_common import build_state, write_result


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "opening_readiness.json"


def main() -> None:
    state = build_state()
    result = {
        "schema_version": "calibguard.opening.semantic_temporal.v1",
        "gate": {
            "opening_docs_present": not state["docs"]["missing_docs"],
            "opening_core_patterns_present": not state["docs"]["missing_phrases"],
            "active_docs_clean": not state["docs"]["forbidden_hits"],
            "code_entries_present": state["code"]["ready"],
            "temporal_window_ready": state["temporal_window"]["ready"],
            "smoke_evidence_ready": (
                state["smoke_evidence"]["report_ready"]
                and state["smoke_evidence"]["pairwise_ready"]
                and state["smoke_evidence"]["safety_ready"]
            ),
            "ordinary_2048_ready": (
                state["ordinary_evidence"]["report_ready"]
                and state["ordinary_evidence"]["safety_ready"]
            ),
            "semantic_quality_ready": (
                state["semantic_quality"]["smoke_ready"]
                and state["semantic_quality"]["ordinary_ready"]
            ),
            "stage7_semantic_regions_ready": state["stage7_semantic_regions"]["ready"],
            "stage8_temporal_window_ready": state["stage8_temporal_window"]["ready"],
            "stage8_text_clean": state["stage8_temporal_window"]["clean"],
            "stage10_policy_ready": state["stage10_policy"]["ready"],
            "ready_for_next_stage": state["ready"],
            "current_stage": state["current_stage"],
            "next_phase": state["next_phase"],
        },
        "state": state,
    }
    write_result(OUTPUT, result)
    print(json.dumps(result["gate"], indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if not state["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
