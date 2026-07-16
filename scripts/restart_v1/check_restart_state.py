#!/usr/bin/env python3
"""Check that the retired route cannot masquerade as the active project."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs/restart_v1/opening_reset_state.json"

CORE_DOCS = (
    ROOT / "README.md",
    ROOT / "state.md",
    ROOT / "task_plan.md",
    ROOT / "artifact_index.md",
)
RESTART_DOCS = (
    ROOT / "docs/restart_20260716/research_restart_charter.md",
    ROOT / "docs/restart_20260716/failure_register.md",
)
INCIDENTS = {
    "feature_target_leakage": ROOT / "outputs/aaai_p3_label_leakage_incident.json",
    "controller_label_circularity": (
        ROOT / "outputs/aaai_historical_controller_label_circularity_incident.json"
    ),
    "source_context_confounding": (
        ROOT / "outputs/aaai_p3_source_and_context_confounding_audit.json"
    ),
}
RETIRED_NOTICES = (
    ROOT / "paper/aaai2027/README.md",
    ROOT / "paper/cvpr2027/README.md",
)


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {rel(path)}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    required = (*CORE_DOCS, *RESTART_DOCS, *INCIDENTS.values(), *RETIRED_NOTICES)
    missing = [rel(path) for path in required if not path.exists()]
    record("required_restart_files_exist", not missing, {"missing": missing})

    if not missing:
        core_text = {rel(path): path.read_text(encoding="utf-8") for path in CORE_DOCS}
        record(
            "active_state_has_no_positive_claim",
            "Active scientific claim: none." in core_text["state.md"]
            and "old route retired; no active positive claim"
            in core_text["task_plan.md"],
            {},
        )
        forbidden_active = ("Risk Is More Observable", "332/0/0")
        hits = {
            name: [phrase for phrase in forbidden_active if phrase in text]
            for name, text in core_text.items()
            if any(phrase in text for phrase in forbidden_active)
        }
        record("retired_headlines_absent_from_core_docs", not hits, {"hits": hits})
        record(
            "paper_packages_have_retired_notice",
            all(
                "Retired route notice" in path.read_text(encoding="utf-8")
                for path in RETIRED_NOTICES
            ),
            {"files": [rel(path) for path in RETIRED_NOTICES]},
        )

        leakage = load_json(INCIDENTS["feature_target_leakage"])
        controller = load_json(INCIDENTS["controller_label_circularity"])
        source = load_json(INCIDENTS["source_context_confounding"])
        record(
            "feature_leakage_incident_is_fail_closed",
            leakage.get("leakage_confirmed") is True
            and leakage.get("old_p3_results_valid") is False,
            {},
        )
        record(
            "controller_circularity_incident_is_fail_closed",
            controller.get("controller_label_circularity_confirmed") is True
            and controller.get("historical_controller_results_valid") is False,
            {},
        )
        record(
            "source_mixture_claim_is_not_active",
            source.get("within_source_direction", {}).get(
                "direction_source_invariant"
            )
            is False
            and source.get("decision", {}).get(
                "pooled_gap_has_unresolved_source_mixture_confounding"
            )
            is True,
            {},
        )

    ready_for_topic_selection = all(check["passed"] for check in checks)
    payload = {
        "schema_version": "calibguard.restart_v1.opening_reset_state.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "opening_reset",
        "ready_for_topic_selection": ready_for_topic_selection,
        "ready_for_new_experiment": False,
        "ready_for_submission": False,
        "active_scientific_claim": None,
        "old_route_status": "retired_forensic_only",
        "checks": checks,
        "next_required_artifacts": [
            "topic comparison",
            "live asset feasibility report",
            "clean protocol",
            "opening decision",
            "minimal pilot plan",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not ready_for_topic_selection:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
