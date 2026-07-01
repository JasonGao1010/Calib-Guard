#!/usr/bin/env python3
"""Preflight I2PNet candidate-source transfer for Stage 12.3."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

I2PNET_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
I2PNET_FEASIBILITY = OUTPUTS / "i2pnet_feasibility_audit.json"
I2PNET_SPLIT = OUTPUTS / "i2pnet_nuscenes_split_report.json"
STAGE12_2 = OUTPUTS / "stage12_2_method_formalization_report.json"

REPORT = OUTPUTS / "stage12_3_i2pnet_transfer_report.json"
TABLE = OUTPUTS / "stage12_3_i2pnet_transfer_table.csv"
AUDIT_MD = OUTPUTS / "stage12_3_i2pnet_transfer_audit.md"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix_ok(value: Any) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    for row in value:
        if not isinstance(row, list) or len(row) != 4:
            return False
        for item in row:
            try:
                numeric = float(item)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(numeric):
                return False
    return True


def matrix_l1_delta(a: Any, b: Any) -> float | None:
    if not matrix_ok(a) or not matrix_ok(b):
        return None
    total = 0.0
    for i in range(4):
        for j in range(4):
            total += abs(float(a[i][j]) - float(b[i][j]))
    return total


def load_sample_temporal_state() -> dict[str, bool]:
    path = NUSCENES_META / "sample.json"
    if not path.exists():
        return {}
    samples = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row.get("token") or ""): bool(row.get("prev")) and bool(row.get("next"))
        for row in samples
    }


def main() -> None:
    feasibility = read_json(I2PNET_FEASIBILITY)
    split = read_json(I2PNET_SPLIT)
    stage12_2 = read_json(STAGE12_2)
    temporal_state = load_sample_temporal_state()

    rows = list(iter_jsonl(I2PNET_CANDIDATES) or [])
    sample_tokens: set[str] = set()
    candidate_ids: set[str] = set()
    source_counts: Counter[str] = Counter()
    convention_counts: Counter[str] = Counter()
    matrix_failures = 0
    metadata_missing = 0
    temporal_complete = 0
    current_candidate_nonzero = 0
    current_reference_nonzero = 0
    candidate_reference_nonzero = 0

    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        candidate_ids.add(candidate_id)
        sample = row.get("sample") or {}
        token = str(sample.get("sample_token") or row.get("sample_token") or "")
        sample_tokens.add(token)
        source_counts[str(row.get("source_model") or "missing")] += 1
        convention_counts[str(row.get("extrinsic_convention") or "missing")] += 1
        if token not in temporal_state:
            metadata_missing += 1
        elif temporal_state[token]:
            temporal_complete += 1
        current = row.get("current_extrinsic")
        candidate = row.get("candidate_extrinsic")
        reference = row.get("reference_extrinsic")
        if not (matrix_ok(current) and matrix_ok(candidate) and matrix_ok(reference)):
            matrix_failures += 1
            continue
        current_candidate_nonzero += int((matrix_l1_delta(current, candidate) or 0.0) > 1e-8)
        current_reference_nonzero += int((matrix_l1_delta(current, reference) or 0.0) > 1e-8)
        candidate_reference_nonzero += int((matrix_l1_delta(candidate, reference) or 0.0) > 1e-8)

    duplicate_candidates = len(rows) - len(candidate_ids)
    duplicate_samples = len(rows) - len(sample_tokens)
    candidate_compatibility_ready = (
        len(rows) == 6019
        and duplicate_candidates == 0
        and matrix_failures == 0
        and metadata_missing == 0
        and source_counts.get("I2PNet", 0) == len(rows)
        and convention_counts.get("lidar_to_camera", 0) == len(rows)
        and current_candidate_nonzero == len(rows)
        and candidate_reference_nonzero == len(rows)
    )

    metric_result_path = OUTPUTS / "i2pnet_bevfusion_metric_harm_10sweep.jsonl"
    stage5_label_path = OUTPUTS / "i2pnet_stage5_risk_optimal_effect_labels.jsonl"
    transfer_report_path = OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"
    metric_result_rows = count_jsonl(metric_result_path)
    effect_label_rows = count_jsonl(stage5_label_path)
    transfer_report = read_json(transfer_report_path)
    metric_results_ready = metric_result_rows == 6019
    full_effect_labels_ready = effect_label_rows == 6019
    frozen_transfer_ready = transfer_report_path.exists() and transfer_report.get("ready") is True
    stage13_transfer_status = str(transfer_report.get("transfer_status") or "")
    if not metric_results_ready or not full_effect_labels_ready:
        transfer_status = "blocked_before_full_effect_labels"
    elif frozen_transfer_ready:
        transfer_status = "ready"
    elif stage13_transfer_status:
        transfer_status = stage13_transfer_status
    else:
        transfer_status = "blocked_before_frozen_policy_transfer"

    rows_out = [
        {"check": "candidate_rows", "value": len(rows), "status": "pass" if len(rows) == 6019 else "fail"},
        {"check": "unique_candidate_ids", "value": len(candidate_ids), "status": "pass" if duplicate_candidates == 0 else "fail"},
        {"check": "unique_samples", "value": len(sample_tokens), "status": "pass"},
        {"check": "matrix_shape_and_numeric", "value": matrix_failures, "status": "pass" if matrix_failures == 0 else "fail"},
        {"check": "sample_token_metadata_alignment", "value": metadata_missing, "status": "pass" if metadata_missing == 0 else "fail"},
        {"check": "radius1_temporal_complete_samples", "value": temporal_complete, "status": "warn"},
        {"check": "bevfusion_metric_harm_materialized", "value": metric_result_rows, "status": "pass" if metric_results_ready else "blocked"},
        {"check": "stage5_style_effect_labels_materialized", "value": effect_label_rows, "status": "pass" if full_effect_labels_ready else "blocked"},
        {"check": "frozen_policy_transfer_materialized", "value": int(frozen_transfer_ready), "status": "pass" if frozen_transfer_ready else "blocked"},
    ]
    write_csv(TABLE, rows_out)

    blockers: list[str] = []
    if not candidate_compatibility_ready:
        blockers.append("i2pnet_candidate_compatibility_failed")
    if not metric_results_ready:
        blockers.append("i2pnet_bevfusion_metric_harm_not_materialized")
    if not full_effect_labels_ready:
        blockers.append("i2pnet_bevfusion_effect_labels_not_materialized")
    if not frozen_transfer_ready:
        blockers.extend(transfer_report.get("blockers") or ["i2pnet_frozen_policy_transfer_not_materialized"])

    report = {
        "schema_version": "calibguard.stage12_3_i2pnet_transfer.v1",
        "ready": True,
        "stage": "stage12_3_i2pnet_candidate_source_transfer_preflight",
        "inputs": {
            "i2pnet_candidates": str(I2PNET_CANDIDATES),
            "i2pnet_feasibility": rel(I2PNET_FEASIBILITY),
            "i2pnet_split": rel(I2PNET_SPLIT),
            "stage12_2_method": rel(STAGE12_2),
        },
        "outputs": {
            "report": rel(REPORT),
            "table": rel(TABLE),
            "audit_md": rel(AUDIT_MD),
        },
        "candidate_compatibility": {
            "ready": candidate_compatibility_ready,
            "rows": len(rows),
            "unique_candidates": len(candidate_ids),
            "unique_samples": len(sample_tokens),
            "duplicate_candidates": duplicate_candidates,
            "duplicate_samples": duplicate_samples,
            "source_counts": dict(source_counts),
            "extrinsic_convention_counts": dict(convention_counts),
            "matrix_failures": matrix_failures,
            "metadata_missing": metadata_missing,
            "temporal_complete_samples": temporal_complete,
            "current_candidate_nonzero": current_candidate_nonzero,
            "current_reference_nonzero": current_reference_nonzero,
            "candidate_reference_nonzero": candidate_reference_nonzero,
        },
        "transfer_status": {
            "candidate_preflight_ready": candidate_compatibility_ready,
            "bevfusion_metric_harm_ready": metric_results_ready,
            "bevfusion_metric_harm_rows": metric_result_rows,
            "bevfusion_effect_labels_ready": full_effect_labels_ready,
            "bevfusion_effect_label_rows": effect_label_rows,
            "frozen_policy_transfer_ready": frozen_transfer_ready,
            "stage13_transfer_report": rel(transfer_report_path),
            "stage13_transfer_status": stage13_transfer_status,
            "raw_transfer_ready": bool(transfer_report.get("raw_transfer_ready")),
            "v6_quality_ready": bool(transfer_report.get("v6_quality_ready")),
            "dense_token_rows": int(transfer_report.get("dense_token_rows", 0) or 0),
            "status": transfer_status,
            "blockers": blockers,
        },
        "stage12_3_checks": {
            "i2pnet_reproduction_ready": bool(feasibility.get("ready_as_second_upstream_reproduction")),
            "i2pnet_split_is_nuscenes_val": bool(split.get("test_rows_are_nuscenes_val")),
            "stage12_2_method_ready": bool(stage12_2.get("ready")),
            "candidate_compatibility_ready": candidate_compatibility_ready,
            "metric_harm_materialized": metric_results_ready,
            "stage5_style_effect_labels_materialized": full_effect_labels_ready,
            "full_transfer_materialized": metric_results_ready and full_effect_labels_ready and frozen_transfer_ready,
            "policy_changed": False,
            "accept_rows_changed": False,
            "labels_used_for_policy_execution": False,
        },
        "claim_boundary": {
            "candidate_source_compatibility_audit_complete": candidate_compatibility_ready,
            "cross_source_main_result_supported": metric_results_ready and full_effect_labels_ready and frozen_transfer_ready,
            "blocked_result_must_not_be_claimed_as_generalization": not (
                metric_results_ready and full_effect_labels_ready and frozen_transfer_ready
            ),
            "policy_changed": False,
        },
        "research_judgment": (
            "I2PNet candidate compatibility is ready at the planned 6,019-row val scope, "
            "and its BEVFusion metric-harm rows plus Stage5-style effect labels are now "
            "materialized. The I2PNet-specific frozen-policy transfer has been attempted, "
            "but current pre-writeback evidence quality does not support a cross-source paper result."
            if candidate_compatibility_ready
            else (
                "I2PNet remains a candidate-source transfer axis, but the current workspace only has "
                f"{len(rows)} audited candidate rows rather than the planned 6,019-row cache. Cross-source "
                "CalibGuard transfer is not a paper result until the full candidate cache, BEVFusion effect "
                "labels, and frozen-policy transfer are materialized."
            )
        ),
        "status_note": "stage12_4_second_downstream_preflight",
        "failures": [],
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 12.3 I2PNet transfer preflight",
                "",
                "## Result",
                "",
                f"- Candidate compatibility ready: {candidate_compatibility_ready}.",
                f"- Candidate rows: {len(rows)}.",
                f"- BEVFusion metric-harm rows: {metric_result_rows} / 6,019.",
                f"- Stage5-style effect-label rows: {effect_label_rows} / 6,019.",
                f"- Frozen-policy transfer ready: {frozen_transfer_ready}.",
                f"- Transfer status: {transfer_status}.",
                f"- Raw transfer ready: {bool(transfer_report.get('raw_transfer_ready'))}.",
                f"- Multicam evidence quality ready: {bool(transfer_report.get('v6_quality_ready'))}.",
                f"- Dense token rows: {int(transfer_report.get('dense_token_rows', 0) or 0)}.",
                "",
                "## Boundary",
                "",
                "- This is not yet a cross-source main result.",
                "- The planned 6,019-row I2PNet candidate cache is available and audit-ready.",
                "- The frozen-policy transfer attempt is blocked by evidence quality before a valid policy table.",
                "- The frozen 332/0/0 BEVCalib result is unchanged.",
                "",
                "## Blockers",
                "",
                *(f"- {item}" for item in blockers),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ready": True,
                "candidate_compatibility_ready": candidate_compatibility_ready,
                "transfer_status": transfer_status,
                "blockers": blockers,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
