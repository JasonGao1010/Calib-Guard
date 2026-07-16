#!/usr/bin/env python3
"""Audit the real multi-upstream generalization route.

Stage18E is a route scaffold and contract audit. It keeps the frozen
BEVCalib-natural result unchanged, then checks whether I2PNet-natural and
UniCalib-natural have legal manifests for the same T_base/T_prop/T_ref ->
pre-writeback evidence -> BEVFusion offline audit chain.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402
from calibguard.schemas import UpstreamCandidateManifestRecord  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OUTPUTS = ROOT / "outputs"

BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
I2PNET_RECOVERY_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_trainval.jsonl"
I2PNET_NATURAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"
UNICALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "unicalib_candidates_nuscenes_trainval.jsonl"

STAGE18D_SIM_REPORT = OUTPUTS / "stage18d_simulated_update_selection_report.json"
STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
I2PNET_FEASIBILITY = OUTPUTS / "i2pnet_feasibility_audit.json"
UPSTREAM_REPRODUCTION = OUTPUTS / "nuscenes_upstream_sota_reproduction.json"

REPORT_JSON = OUTPUTS / "stage18e_multi_upstream_generalization_report.json"
CONTRACT_CSV = OUTPUTS / "stage18e_multi_upstream_contract_audit.csv"
LADDER_CSV = OUTPUTS / "stage18e_multi_upstream_generalization_ladder.csv"
SMOKE_MANIFEST = OUTPUTS / "stage18e_multi_upstream_manifest_smoke.jsonl"

MANIFEST_SCHEMA_VERSION = "calibguard.stage18e_upstream_candidate_manifest.v1"
REPORT_SCHEMA_VERSION = "calibguard.stage18e_multi_upstream_generalization.v1"

MANIFEST_REQUIRED_FIELDS = [
    "candidate_id",
    "sample_token",
    "upstream_source",
    "protocol",
    "reproduction_label",
    "T_base",
    "T_prop",
    "T_ref",
    "matrix_convention",
    "candidate_source_file",
    "convention_selection_uses_labels",
    "convention_selection_uses_downstream_metrics",
    "reference_used_for_policy_execution",
    "labels_used_for_policy_execution",
    "downstream_used_for_policy_execution",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bevcalib-candidates", type=Path, default=BEVCALIB_CANDIDATES)
    parser.add_argument("--i2pnet-natural-candidates", type=Path, default=I2PNET_NATURAL_CANDIDATES)
    parser.add_argument("--i2pnet-recovery-candidates", type=Path, default=I2PNET_RECOVERY_CANDIDATES)
    parser.add_argument("--unicalib-candidates", type=Path, default=UNICALIB_CANDIDATES)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all rows")
    parser.add_argument("--smoke-manifest-rows", type=int, default=32)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def se3_valid(transform: np.ndarray) -> bool:
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        return False
    bottom_ok = np.max(np.abs(transform[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))) < 1e-6
    rot = transform[:3, :3]
    orth_ok = np.max(np.abs(rot.T @ rot - np.eye(3))) < 1e-5
    det_ok = abs(np.linalg.det(rot) - 1.0) < 1e-5
    return bool(bottom_ok and orth_ok and det_ok)


def sample_token(row: dict[str, Any]) -> str:
    sample = row.get("sample") if isinstance(row.get("sample"), dict) else {}
    return str(row.get("sample_token") or sample.get("sample_token") or "")


def manifest_record(
    row: dict[str, Any],
    *,
    upstream_source: str,
    protocol: str,
    reproduction_label: str,
    candidate_source_file: Path,
) -> UpstreamCandidateManifestRecord:
    record = UpstreamCandidateManifestRecord.from_candidate_row(
        row,
        upstream_source=upstream_source,
        protocol=protocol,
        reproduction_label=reproduction_label,  # type: ignore[arg-type]
        candidate_source_file=str(candidate_source_file),
    )
    payload = record.to_dict()
    payload["schema_version"] = MANIFEST_SCHEMA_VERSION
    return UpstreamCandidateManifestRecord(**{k: v for k, v in payload.items() if k != "schema_version"})


def audit_candidate_manifest(
    *,
    upstream_source: str,
    protocol: str,
    reproduction_label: str,
    path: Path,
    max_rows: int,
    smoke_manifest_rows: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    counts = Counter()
    contract_rows: list[dict[str, Any]] = []
    smoke_rows: list[dict[str, Any]] = []
    sample_tokens: set[str] = set()
    seen_ids: set[str] = set()

    if not path.exists():
        return (
            {
                "upstream_source": upstream_source,
                "protocol": protocol,
                "candidate_manifest": str(path),
                "file_exists": False,
                "rows": 0,
                "contract_passed": False,
                "blocker": "candidate_manifest_missing",
            },
            [
                {
                    "row_type": "upstream_contract_summary",
                    "upstream_source": upstream_source,
                    "protocol": protocol,
                    "candidate_manifest": str(path),
                    "rows": 0,
                    "contract_passed": False,
                    "issue": "candidate_manifest_missing",
                }
            ],
            smoke_rows,
            sample_tokens,
        )

    for index, row in enumerate(iter_jsonl(path) or []):
        if max_rows and index >= max_rows:
            break
        counts["rows"] += 1
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            counts["missing_candidate_id"] += 1
        elif candidate_id in seen_ids:
            counts["duplicate_candidate_id"] += 1
        else:
            seen_ids.add(candidate_id)

        token = sample_token(row)
        if token:
            sample_tokens.add(token)
        else:
            counts["missing_sample_token"] += 1

        try:
            record = manifest_record(
                row,
                upstream_source=upstream_source,
                protocol=protocol,
                reproduction_label=reproduction_label,
                candidate_source_file=path,
            )
            record_payload = record.to_dict()
        except Exception as exc:  # noqa: BLE001 - audit continues and reports the row.
            counts["record_build_failed"] += 1
            contract_rows.append(
                {
                    "row_type": "upstream_contract_row",
                    "upstream_source": upstream_source,
                    "protocol": protocol,
                    "candidate_id": candidate_id,
                    "sample_token": token,
                    "contract_passed": False,
                    "issue": f"record_build_failed:{type(exc).__name__}",
                }
            )
            continue

        missing_fields = [field for field in MANIFEST_REQUIRED_FIELDS if record_payload.get(field) in (None, "")]
        if missing_fields:
            counts["missing_required_fields"] += 1

        matrix_errors: list[str] = []
        for key in ("T_base", "T_prop", "T_ref"):
            try:
                transform = matrix(record_payload[key])
            except (KeyError, ValueError, TypeError) as exc:
                matrix_errors.append(f"{key}:{exc}")
                continue
            if not se3_valid(transform):
                matrix_errors.append(f"{key}:invalid_SE3")
        if matrix_errors:
            counts["invalid_matrix_rows"] += 1

        if record.convention_selection_uses_labels:
            counts["convention_selection_uses_labels"] += 1
        if record.convention_selection_uses_downstream_metrics:
            counts["convention_selection_uses_downstream_metrics"] += 1
        if record.reference_used_for_policy_execution:
            counts["reference_used_for_policy_execution"] += 1
        if record.labels_used_for_policy_execution:
            counts["labels_used_for_policy_execution"] += 1
        if record.downstream_used_for_policy_execution:
            counts["downstream_used_for_policy_execution"] += 1

        leaked_policy_keys = find_forbidden_prewriteback_keys(record.policy_input_view())
        if leaked_policy_keys:
            counts["policy_input_leakage_rows"] += 1

        if len(smoke_rows) < smoke_manifest_rows:
            smoke_payload = record_payload
            smoke_payload["schema_version"] = MANIFEST_SCHEMA_VERSION
            smoke_rows.append(smoke_payload)

        if missing_fields or matrix_errors or leaked_policy_keys:
            contract_rows.append(
                {
                    "row_type": "upstream_contract_row",
                    "upstream_source": upstream_source,
                    "protocol": protocol,
                    "candidate_id": candidate_id,
                    "sample_token": token,
                    "contract_passed": False,
                    "missing_required_fields": ";".join(missing_fields),
                    "matrix_errors": ";".join(matrix_errors),
                    "policy_input_leakage_keys": ";".join(leaked_policy_keys),
                }
            )

    contract_passed = (
        counts["rows"] > 0
        and counts["missing_candidate_id"] == 0
        and counts["duplicate_candidate_id"] == 0
        and counts["missing_sample_token"] == 0
        and counts["missing_required_fields"] == 0
        and counts["invalid_matrix_rows"] == 0
        and counts["convention_selection_uses_labels"] == 0
        and counts["convention_selection_uses_downstream_metrics"] == 0
        and counts["reference_used_for_policy_execution"] == 0
        and counts["labels_used_for_policy_execution"] == 0
        and counts["downstream_used_for_policy_execution"] == 0
        and counts["policy_input_leakage_rows"] == 0
    )
    summary = {
        "upstream_source": upstream_source,
        "protocol": protocol,
        "candidate_manifest": str(path),
        "file_exists": True,
        "rows": int(counts["rows"]),
        "unique_candidates": len(seen_ids),
        "unique_samples": len(sample_tokens),
        "reproduction_label": reproduction_label,
        "contract_passed": contract_passed,
        "counts": dict(counts),
    }
    contract_rows.insert(
        0,
        {
            "row_type": "upstream_contract_summary",
            "upstream_source": upstream_source,
            "protocol": protocol,
            "candidate_manifest": str(path),
            "rows": int(counts["rows"]),
            "unique_candidates": len(seen_ids),
            "unique_samples": len(sample_tokens),
            "reproduction_label": reproduction_label,
            "contract_passed": contract_passed,
            "issue": "" if contract_passed else "manifest_contract_failed",
        },
    )
    return summary, contract_rows, smoke_rows, sample_tokens


def bevcalib_g3_summary() -> dict[str, Any]:
    stage18d = read_json(STAGE18D_SIM_REPORT)
    natural = ((stage18d.get("protocol_summaries") or {}).get("BEVCalib-natural") or {})
    return {
        "protocol": "BEVCalib-natural",
        "level": "G3_frozen_zero_shot",
        "candidate_source": "BEVCalib",
        "candidate_rows": int(natural.get("num_candidates", 0) or 0),
        "evidence_ready_rows": int(natural.get("num_evidence_ready", 0) or 0),
        "accepted_beneficial": int(natural.get("calibguard_accepted_beneficial", 0) or 0),
        "accepted_harmful": int(natural.get("calibguard_accepted_harmful", 0) or 0),
        "accepted_no_risk": int(natural.get("calibguard_accepted_no_risk", 0) or 0),
        "direct_beneficial": int(natural.get("direct_beneficial", 0) or 0),
        "beneficial_recall_observed": float(natural.get("beneficial_recall_observed", 0.0) or 0.0),
        "minimum_clean_accept_bar_passed": (
            int(natural.get("calibguard_accepted_beneficial", 0) or 0) >= 20
            and int(natural.get("calibguard_accepted_harmful", 0) or 0) == 0
            and int(natural.get("calibguard_accepted_no_risk", 0) or 0) == 0
        ),
        "strong_success_bar_passed": (
            int(natural.get("calibguard_accepted_beneficial", 0) or 0) == 332
            and int(natural.get("calibguard_accepted_harmful", 0) or 0) == 0
            and int(natural.get("calibguard_accepted_no_risk", 0) or 0) == 0
        ),
        "claim_level": "main_anchor",
    }


def blocked_ladder_row(
    *,
    upstream_source: str,
    protocol: str,
    contract: dict[str, Any],
    blocker: str,
    recovery_cache_rows: int = 0,
) -> dict[str, Any]:
    if contract.get("contract_passed"):
        level = "G1_adapter_compatible"
        claim_level = "adapter_ready_needs_effect_labels_and_policy_audit"
        blocker = "effect_label_and_policy_audit_not_materialized"
    else:
        level = "G0_blocker"
        claim_level = "blocker"
    return {
        "protocol": protocol,
        "level": level,
        "candidate_source": upstream_source,
        "candidate_rows": int(contract.get("rows", 0) or 0),
        "evidence_ready_rows": 0,
        "accepted_beneficial": 0,
        "accepted_harmful": 0,
        "accepted_no_risk": 0,
        "direct_beneficial": 0,
        "beneficial_recall_observed": 0.0,
        "minimum_clean_accept_bar_passed": False,
        "strong_success_bar_passed": False,
        "claim_level": claim_level,
        "blocker": blocker,
        "recovery_cache_rows_not_counted_as_natural_protocol": recovery_cache_rows,
    }


def repo_evidence(path: Path) -> dict[str, Any]:
    files = list(path.rglob("*"))[:500] if path.exists() else []
    return {
        "path": str(path),
        "exists": path.exists(),
        "python_files_sampled": sum(1 for item in files if item.suffix == ".py"),
        "checkpoint_like_files_sampled": sum(
            1 for item in files if item.suffix.lower() in {".pth", ".pt", ".ckpt", ".onnx"}
        ),
    }


def main() -> None:
    args = parse_args()

    bev_contract, bev_rows, bev_smoke, bev_samples = audit_candidate_manifest(
        upstream_source="BEVCalib",
        protocol="BEVCalib-natural",
        reproduction_label="official_or_near_official_reproduction",
        path=args.bevcalib_candidates,
        max_rows=args.max_rows,
        smoke_manifest_rows=args.smoke_manifest_rows,
    )
    i2p_contract, i2p_rows, i2p_smoke, i2p_samples = audit_candidate_manifest(
        upstream_source="I2PNet",
        protocol="I2PNet-natural",
        reproduction_label="pending",
        path=args.i2pnet_natural_candidates,
        max_rows=args.max_rows,
        smoke_manifest_rows=args.smoke_manifest_rows,
    )
    uni_contract, uni_rows, uni_smoke, uni_samples = audit_candidate_manifest(
        upstream_source="UniCalib",
        protocol="UniCalib-natural",
        reproduction_label="pending",
        path=args.unicalib_candidates,
        max_rows=args.max_rows,
        smoke_manifest_rows=args.smoke_manifest_rows,
    )

    smoke_payloads = bev_smoke + i2p_smoke + uni_smoke
    SMOKE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with SMOKE_MANIFEST.open("w", encoding="utf-8") as handle:
        for row in smoke_payloads:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    i2p_semantics = read_json(STAGE13_I2PNET_SEMANTICS)
    i2p_feasibility = read_json(I2PNET_FEASIBILITY)
    upstream_repro = read_json(UPSTREAM_REPRODUCTION)
    recovery_cache_rows = line_count(args.i2pnet_recovery_candidates)

    ladder_rows = [
        bevcalib_g3_summary(),
        blocked_ladder_row(
            upstream_source="I2PNet",
            protocol="I2PNet-natural",
            contract=i2p_contract,
            blocker="natural_current_adapter_manifest_missing",
            recovery_cache_rows=recovery_cache_rows,
        ),
        blocked_ladder_row(
            upstream_source="UniCalib",
            protocol="UniCalib-natural",
            contract=uni_contract,
            blocker="official_or_near_official_manifest_missing",
        ),
    ]

    common_samples_all_three = sorted(bev_samples & i2p_samples & uni_samples)
    common_samples_bev_i2p = sorted(bev_samples & i2p_samples)
    contract_rows = bev_rows + i2p_rows + uni_rows
    contract_rows.extend(
        [
            {
                "row_type": "disallowed_existing_cache",
                "upstream_source": "I2PNet",
                "protocol": "I2PNet-recovery",
                "candidate_manifest": str(args.i2pnet_recovery_candidates),
                "rows": recovery_cache_rows,
                "contract_passed": False,
                "issue": "recovery_benchmark_cache_is_not_counted_as_I2PNet-natural_cross_source_transfer",
            }
        ]
    )

    write_csv(CONTRACT_CSV, contract_rows)
    write_csv(LADDER_CSV, ladder_rows)

    g3_ready = ladder_rows[0]["strong_success_bar_passed"] is True
    real_multi_ready = all(row.get("level") == "G3_frozen_zero_shot" for row in ladder_rows)

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "ready": True,
        "stage": "stage18e_real_multi_upstream_generalization_scaffold",
        "real_multi_upstream_generalization_ready": real_multi_ready,
        "fixed_downstream": "OpenPCDet-BEVFusion",
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_12_main_table_changed": False,
        "manifest_schema": {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "required_fields": MANIFEST_REQUIRED_FIELDS,
            "matrix_convention": "column_vector_lidar_to_camera_SE3",
            "policy_execution_must_ignore": [
                "T_ref",
                "reproduction_label",
                "effect labels",
                "GT",
                "downstream outputs",
                "old policy action/probability",
                "upstream confidence scores",
            ],
        },
        "generalization_ladder": {
            "G3_frozen_zero_shot": "reuse the frozen BEVCalib CalibGuard-Rule and thresholds without retuning",
            "G2_calibrated_transfer": "share the same interface and evidence builder, calibrate only on a calibration split",
            "G1_adapter_compatible": "candidate, evidence, effect-label and audit chain are legal, but no clean accept claim",
            "G0_blocker": "code, weights, semantics, coordinates, coverage, or reproduction assets block the route",
        },
        "success_criteria": {
            "main_table_requires_accepted_harmful": 0,
            "main_table_requires_accepted_no_risk": 0,
            "minimum_clean_accepts_for_new_upstream": 20,
            "strong_success_reference": "BEVCalib-natural 332/5229 beneficial recall",
            "sample_pool": "common sample/camera intersection for main comparison plus each upstream native full audit",
            "no_risk_policy": "no-risk may be reported only in safety-only analysis, not in the main generalization table",
        },
        "upstream_order": ["BEVCalib-natural", "I2PNet-natural", "UniCalib-natural"],
        "contracts": {
            "BEVCalib-natural": bev_contract,
            "I2PNet-natural": i2p_contract,
            "UniCalib-natural": uni_contract,
        },
        "current_ladder_rows": ladder_rows,
        "sample_intersections": {
            "all_three_common_samples": len(common_samples_all_three),
            "bevcalib_i2pnet_natural_common_samples": len(common_samples_bev_i2p),
            "note": "I2PNet recovery-cache rows are excluded from natural-protocol intersections.",
        },
        "i2pnet_boundary": {
            "feasibility_ready_as_second_upstream_reproduction": bool(
                i2p_feasibility.get("ready_as_second_upstream_reproduction")
            ),
            "recovery_cache_rows": recovery_cache_rows,
            "natural_current_adapter_manifest_exists": args.i2pnet_natural_candidates.exists(),
            "recovery_cache_disallowed_as_cross_source_transfer": True,
            "stage13_primary_blocker": (i2p_semantics.get("diagnosis") or {}).get("primary_blocker"),
            "blocker_status": "materialize_effect_labels_and_frozen_policy_audit_before_claiming_transfer_success",
        },
        "unicalib_boundary": {
            "local_repo": repo_evidence(ROOT / "external" / "UniCalib"),
            "candidate_manifest_exists": args.unicalib_candidates.exists(),
            "reproduction_label_policy": {
                "official_or_near_official_reproduction": "may enter main or supplementary upstream table",
                "engineering_reconstruction": "may only support adapter compatibility, not official reproduction",
            },
            "source_matrix_status": ((upstream_repro.get("evidence") or {}).get("source_matrix") or {}).get("UniCalib"),
            "blocker_status": "obtain_or_reconstruct_UniCalib_assets_and_record_reproduction_label",
        },
        "claim_boundary": {
            "bevcalib_natural_remains_main_anchor": g3_ready,
            "i2pnet_sim_is_not_i2pnet_natural": True,
            "engineering_reconstruction_is_not_official_reproduction": True,
            "fixed_downstream_first_stage_only": True,
            "mv2d_is_deferred_until_upstream_axis_is_valid": True,
            "do_not_claim_real_multi_upstream_success_until_all_new_upstreams_leave_G0": True,
        },
        "outputs": {
            "contract_audit": rel(CONTRACT_CSV),
            "generalization_ladder": rel(LADDER_CSV),
            "manifest_smoke": rel(SMOKE_MANIFEST),
            "report": rel(REPORT_JSON),
        },
    }
    write_json(REPORT_JSON, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage": report["stage"],
                "real_multi_upstream_generalization_ready": report[
                    "real_multi_upstream_generalization_ready"
                ],
                "current_ladder_rows": ladder_rows,
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
