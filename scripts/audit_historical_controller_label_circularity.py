#!/usr/bin/env python3
"""Audit the historical Stage10 controller for direct outcome selection."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STAGE10_6 = ROOT / "scripts/audit_stage10_6_quality_split_and_targeted_veto_probe.py"
STAGE10_9 = ROOT / "scripts/audit_stage10_9_controlled_wider_validation.py"
EVIDENCE = ROOT / "outputs/stage23b_prewriteback_evidence_table.csv"
STAGE23B_REPORT = ROOT / "outputs/stage23b_unified_prewriteback_evidence_report.json"
OUTPUT = ROOT / "outputs/aaai_historical_controller_label_circularity_incident.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def load_stage10_6() -> Any:
    spec = importlib.util.spec_from_file_location("stage10_6_circularity_probe", STAGE10_6)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE10_6}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dynamic_probe() -> dict[str, Any]:
    module = load_stage10_6()
    base = {
        "candidate_id": "label_invariance_probe",
        "stage10_4_decision": "accept",
    }
    outputs = {
        label: {
            "bucket": module.stage10_6_bucket(
                {**base, "R0_label_for_audit": label}
            )[0],
            "reason": module.stage10_6_bucket(
                {**base, "R0_label_for_audit": label}
            )[1],
        }
        for label in ("harmful", "no_risk_change", "beneficial")
    }
    return {
        "all_non_label_inputs_held_fixed": True,
        "outputs_by_R0_label": outputs,
        "bucket_invariance_passed": len(
            {result["bucket"] for result in outputs.values()}
        )
        == 1,
        "beneficial_maps_to_R0_safe_accept": (
            outputs["beneficial"]["bucket"] == "R0_safe_accept"
        ),
        "harmful_maps_to_defer": (
            outputs["harmful"]["bucket"] == "risk_conflict_defer"
        ),
    }


def main() -> None:
    required = (STAGE10_6, STAGE10_9, EVIDENCE, STAGE23B_REPORT)
    missing = [rel(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"missing controller-circularity audit inputs: {missing}")

    probe = dynamic_probe()
    stage10_6_text = STAGE10_6.read_text(encoding="utf-8")
    stage10_9_text = STAGE10_9.read_text(encoding="utf-8")
    direct_source_checks = {
        "stage10_6_reads_R0_label": (
            'label(row) == "harmful"' in stage10_6_text
            and 'label(row) == "no_risk_change"' in stage10_6_text
            and 'label(row) == "beneficial"' in stage10_6_text
        ),
        "stage10_6_beneficial_branch_returns_R0_safe_accept": (
            'return "R0_safe_accept"' in stage10_6_text
        ),
        "stage10_9_calls_stage10_6_bucket": (
            "stage10_6.stage10_6_bucket(row)" in stage10_9_text
        ),
    }

    frame = pd.read_csv(
        EVIDENCE,
        usecols=[
            "source",
            "rank",
            "audit_label_for_training_only",
            "policy_bucket_for_audit_only",
            "policy_action_for_audit_only",
        ],
        low_memory=False,
    )
    accepted = frame[frame["policy_bucket_for_audit_only"].eq("R0_safe_accept")]
    accepted_labels = (
        accepted["audit_label_for_training_only"].value_counts().to_dict()
    )
    stage23b = json.loads(STAGE23B_REPORT.read_text(encoding="utf-8"))
    stage23b_execution_flag = stage23b.get("checks", {}).get(
        "labels_used_for_policy_execution"
    )

    circularity_confirmed = bool(
        all(direct_source_checks.values())
        and probe["bucket_invariance_passed"] is False
        and probe["beneficial_maps_to_R0_safe_accept"] is True
        and len(accepted) == 332
        and accepted_labels == {"beneficial": 332}
    )
    payload = {
        "schema_version": "calibguard.aaai27.historical_controller_circularity.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ready": True,
        "controller_label_circularity_confirmed": circularity_confirmed,
        "historical_controller_results_valid": not circularity_confirmed,
        "root_cause": (
            "Stage10.6 maps R0 audit labels directly into policy buckets; "
            "Stage10.9 reuses that function for the frozen policy bucket."
        ),
        "source_checks": direct_source_checks,
        "label_invariance_probe": probe,
        "materialized_R0_safe_accept": {
            "rows": int(len(accepted)),
            "label_counts": {
                str(key): int(value) for key, value in accepted_labels.items()
            },
            "source_counts": {
                str(key): int(value)
                for key, value in accepted["source"].value_counts().to_dict().items()
            },
            "rank_counts": {
                str(key): int(value)
                for key, value in accepted["rank"].value_counts().to_dict().items()
            },
            "interpretation": (
                "outcome-selected historical artifact; not controller "
                "performance, a legal selective policy, or confirmation"
            ),
        },
        "stage23b_claim_conflict": {
            "reported_labels_used_for_policy_execution": stage23b_execution_flag,
            "interpretation": (
                "Stage23B itself materializes no new policy, but its historical "
                "policy bucket lineage contains an earlier direct R0-label branch."
            ),
        },
        "invalidated_claims": [
            "332/0/0 as executable controller performance",
            "R0_safe_accept as a pre-writeback-only policy bucket",
            "controller recall or clean-region claims derived from Stage10.6--10.19",
            "binomial or scene bounds interpreted as policy safety evidence",
        ],
        "preserved_boundaries": [
            "the identities and labels of the 332 materialized rows",
            "P1 effect-label recovery",
            "P2 metric and margin sensitivity",
        ],
        "provenance": {
            "input_sha256": {rel(path): sha256(path) for path in required},
            "output": rel(OUTPUT),
        },
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not circularity_confirmed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
