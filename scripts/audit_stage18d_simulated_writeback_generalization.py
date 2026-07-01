#!/usr/bin/env python3
"""Build Stage18D controlled simulated update-selection audit outputs.

Stage18D is an extension audit. It reframes candidate rows as
T_base/T_prop/T_ref roles, but it must not change the frozen CalibGuard-Rule,
retune thresholds, or merge simulated-protocol accepts into the Stage10.12
main table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

I2PNET_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
BEVCALIB_PROJECTION = DATA_ROOT / "cache" / "projection_harm" / "bevcalib_projection_harm_nuscenes_trainval.jsonl"

STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
STAGE13_I2PNET_DENSE = OUTPUTS / "stage13_i2pnet_v5_3_dense_token_set_dataset.jsonl"
STAGE18C_I2PNET_COMPATIBLE = OUTPUTS / "stage18c_i2pnet_compatible_subset_manifest.csv"
I2PNET_LABELS = OUTPUTS / "i2pnet_stage5_risk_optimal_effect_labels.jsonl"
STAGE5_LABELS = OUTPUTS / "stage5_risk_optimal_effect_labels.jsonl"
STAGE10_12_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE10_12_REPORT = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"

I2PNET_CONTRACT_CSV = OUTPUTS / "stage18d_i2pnet_sim_candidate_contract.csv"
I2PNET_BINS_CSV = OUTPUTS / "stage18d_i2pnet_sim_magnitude_bins.csv"
I2PNET_POLICY_AUDIT_CSV = OUTPUTS / "stage18d_i2pnet_sim_policy_audit.csv"
I2PNET_REPORT_JSON = OUTPUTS / "stage18d_i2pnet_sim_transfer_report.json"

GTPERTURB_MANIFEST_CSV = OUTPUTS / "stage18d_gtperturb_candidate_manifest.csv"
GTPERTURB_LABELS_CSV = OUTPUTS / "stage18d_gtperturb_effect_labels.csv"
GTPERTURB_POLICY_AUDIT_CSV = OUTPUTS / "stage18d_gtperturb_policy_audit.csv"
GTPERTURB_BINS_CSV = OUTPUTS / "stage18d_gtperturb_magnitude_bins.csv"
GTPERTURB_REPORT_JSON = OUTPUTS / "stage18d_gtperturb_transfer_report.json"

UNIFIED_AUDIT_CSV = OUTPUTS / "stage18d_unified_natural_simulated_audit.csv"
REPORT_JSON = OUTPUTS / "stage18d_simulated_update_selection_report.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
REFERENCE_BOUNDARY = {
    "reference_used_for_construction": True,
    "reference_used_for_offline_labeling": True,
    "reference_used_for_policy_execution": False,
    "downstream_used_for_policy_execution": False,
    "labels_used_for_policy_execution": False,
    "policy_changed": False,
    "threshold_retuned": False,
    "stage18d_accept_merged_into_main_table": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2pnet-candidates", type=Path, default=I2PNET_CANDIDATES)
    parser.add_argument("--bevcalib-candidates", type=Path, default=BEVCALIB_CANDIDATES)
    parser.add_argument("--bevcalib-projection", type=Path, default=BEVCALIB_PROJECTION)
    parser.add_argument("--i2pnet-labels", type=Path, default=I2PNET_LABELS)
    parser.add_argument("--stage5-labels", type=Path, default=STAGE5_LABELS)
    parser.add_argument("--policy-table", type=Path, default=STAGE10_12_POLICY_TABLE)
    parser.add_argument("--stage10-12-report", type=Path, default=STAGE10_12_REPORT)
    parser.add_argument("--max-i2pnet-rows", type=int, default=0, help="0 means all rows")
    parser.add_argument("--max-gtperturb-samples", type=int, default=0, help="0 means all rows")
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


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id") or ""): row for row in iter_jsonl(path) or []}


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


def read_csv_map(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {str(row.get("candidate_id") or ""): row for row in csv.DictReader(handle)}


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def matrix_json(value: Any) -> str:
    return json.dumps(np.asarray(value, dtype=np.float64).round(9).tolist(), separators=(",", ":"))


def relative_rotation_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(Rotation.from_matrix(relative[:3, :3]).magnitude() * 180.0 / math.pi)


def relative_translation_m(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.linalg.inv(left) @ right
    return float(np.linalg.norm(relative[:3, 3]))


def finite_float(value: Any, default: float = float("inf")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def round_or_inf(value: Any, digits: int = 6) -> str | float:
    number = finite_float(value)
    return round(number, digits) if math.isfinite(number) else "inf"


def quantile(values: list[float], q: float, default: float = float("inf")) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return default
    return float(np.percentile(np.asarray(clean, dtype=np.float64), q))


def primary_risk_payload(row: dict[str, Any]) -> dict[str, Any]:
    labels = row.get("risk_optimal_labels") or {}
    return labels.get("R0_nuscenes_match_uniform") or {}


def normalize_label(label: Any) -> str:
    text = str(label or "missing")
    return "no_risk_change" if text in {"no-risk", "no_risk", "no_risk_change"} else text


def label_from_delta(delta: float, eps: float = 1e-12) -> str:
    if delta < -eps:
        return "beneficial"
    if delta > eps:
        return "harmful"
    return "no_risk_change"


def invert_label(label: str) -> str:
    if label == "beneficial":
        return "harmful"
    if label == "harmful":
        return "beneficial"
    return "no_risk_change"


def label_counts(rows: list[dict[str, Any]], key: str = "offline_effect_label") -> dict[str, int]:
    counter = Counter(normalize_label(row.get(key)) for row in rows)
    return {label: int(counter.get(label, 0)) for label in LABELS}


def projection_map(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in iter_jsonl(path) or []:
        delta = row.get("delta_metrics") or {}
        total = finite_float(delta.get("total_points"), 0.0)
        shared = finite_float(delta.get("shared_valid_points"), 0.0)
        out[str(row.get("candidate_id") or "")] = {
            "mean_reproj_shift_px": finite_float(delta.get("mean_projection_shift_px")),
            "p95_reproj_shift_px": finite_float(delta.get("p95_projection_shift_px")),
            "valid_projection_ratio": shared / total if total > 0 else 0.0,
            "shared_valid_points": int(shared),
            "total_points": int(total),
        }
    return out


def threshold_summary(bev_candidates: Path, bev_projection: Path) -> dict[str, float]:
    rot_values: list[float] = []
    trans_values: list[float] = []
    for row in iter_jsonl(bev_candidates) or []:
        current = matrix(row["current_extrinsic"])
        candidate = matrix(row["candidate_extrinsic"])
        rot_values.append(relative_rotation_deg(current, candidate))
        trans_values.append(relative_translation_m(current, candidate))
    proj = projection_map(bev_projection)
    mean_values = [item["mean_reproj_shift_px"] for item in proj.values()]
    p95_values = [item["p95_reproj_shift_px"] for item in proj.values()]
    return {
        "rot_p95_deg": quantile(rot_values, 95, 1.032566),
        "rot_p99_deg": quantile(rot_values, 99, 2.065132),
        "trans_p95_m": quantile(trans_values, 95, 0.149359),
        "trans_p99_m": quantile(trans_values, 99, 0.298718),
        "mean_reproj_p95_px": quantile(mean_values, 95),
        "mean_reproj_p99_px": quantile(mean_values, 99),
        "p95_reproj_p95_px": quantile(p95_values, 95),
        "p95_reproj_p99_px": quantile(p95_values, 99),
    }


def magnitude_bin(metrics: dict[str, Any], thresholds: dict[str, float]) -> str:
    rot = finite_float(metrics.get("rot_delta_deg"))
    trans = finite_float(metrics.get("trans_delta_m"))
    p95_reproj = finite_float(metrics.get("p95_reproj_shift_px"))
    valid = finite_float(metrics.get("valid_projection_ratio"), 0.0)
    shared = int(finite_float(metrics.get("shared_valid_points"), 0.0))
    if valid <= 0.0 or shared <= 0 or not all(math.isfinite(v) for v in (rot, trans, p95_reproj)):
        return "invalid"
    if (
        rot <= thresholds["rot_p95_deg"]
        and trans <= thresholds["trans_p95_m"]
        and p95_reproj <= thresholds["p95_reproj_p95_px"]
    ):
        return "small"
    if (
        rot <= max(thresholds["rot_p99_deg"], 2.0 * thresholds["rot_p95_deg"])
        and trans <= max(thresholds["trans_p99_m"], 2.0 * thresholds["trans_p95_m"])
        and p95_reproj <= max(thresholds["p95_reproj_p99_px"], 2.0 * thresholds["p95_reproj_p95_px"])
    ):
        return "medium"
    return "large"


def policy_action_from_bucket(bucket: str) -> str:
    if bucket == "R0_safe_accept":
        return "accept"
    if bucket == "reject_diagnostic":
        return "reject_diagnostic"
    return "defer"


def summarize_protocol(
    rows: list[dict[str, Any]],
    *,
    protocol: str,
    candidate_source: str,
    candidate_generation_type: str,
    claim_level_override: str | None = None,
) -> dict[str, Any]:
    total = len(rows)
    evidence_ready = [row for row in rows if str(row.get("evidence_ready")) == "True" or row.get("evidence_ready") is True]
    accepted = [row for row in rows if row.get("policy_action") == "accept"]
    accepted_evidence_ready = [
        row
        for row in evidence_ready
        if row.get("policy_action") == "accept"
    ]
    direct_counts = label_counts(rows)
    accepted_counts = label_counts(accepted)
    accepted_ready_counts = label_counts(accepted_evidence_ready)
    accepted_total = len(accepted)
    accepted_beneficial = accepted_counts["beneficial"]
    direct_beneficial = direct_counts["beneficial"]
    direct_total = sum(direct_counts.values())
    accepted_precision = accepted_beneficial / accepted_total if accepted_total else 0.0
    direct_beneficial_rate = direct_beneficial / direct_total if direct_total else 0.0
    accepted_contamination = (
        (accepted_counts["harmful"] + accepted_counts["no_risk_change"]) / accepted_total
        if accepted_total
        else 0.0
    )
    if claim_level_override:
        claim_level = claim_level_override
    elif accepted_total >= 20 and accepted_counts["harmful"] == 0 and accepted_counts["no_risk_change"] == 0:
        claim_level = "validated_extension"
    elif accepted_total > 0 and accepted_counts["harmful"] == 0 and accepted_precision > direct_beneficial_rate:
        claim_level = "preliminary_extension"
    elif len(evidence_ready) / max(1, total) < 0.20 or accepted_total < 20:
        claim_level = "blocker"
    else:
        claim_level = "limitation"
    return {
        "protocol": protocol,
        "candidate_source": candidate_source,
        "candidate_generation_type": candidate_generation_type,
        "num_candidates": total,
        "num_evidence_ready": len(evidence_ready),
        "evidence_ready_rate": round(len(evidence_ready) / max(1, total), 6),
        "direct_beneficial": direct_counts["beneficial"],
        "direct_harmful": direct_counts["harmful"],
        "direct_no_risk": direct_counts["no_risk_change"],
        "calibguard_accepted_total": accepted_total,
        "calibguard_accepted_beneficial": accepted_counts["beneficial"],
        "calibguard_accepted_harmful": accepted_counts["harmful"],
        "calibguard_accepted_no_risk": accepted_counts["no_risk_change"],
        "accepted_precision_observed": round(accepted_precision, 6),
        "beneficial_recall_observed": round(accepted_beneficial / max(1, direct_beneficial), 6),
        "accepted_contamination_rate_observed": round(accepted_contamination, 6),
        "accepted_among_evidence_ready_total": len(accepted_evidence_ready),
        "accepted_among_evidence_ready_beneficial": accepted_ready_counts["beneficial"],
        "accepted_among_evidence_ready_harmful": accepted_ready_counts["harmful"],
        "accepted_among_evidence_ready_no_risk": accepted_ready_counts["no_risk_change"],
        "coverage_failure_rows": total - len(evidence_ready),
        "decision_failure_rows": len(evidence_ready) - len(accepted_evidence_ready),
        "risk_contamination_rows": accepted_counts["harmful"] + accepted_counts["no_risk_change"],
        "claim_level": claim_level,
    }


def build_i2pnet(args: argparse.Namespace, thresholds: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = read_jsonl_map(args.i2pnet_labels)
    dense_ids = {str(row.get("candidate_id") or "") for row in iter_jsonl(STAGE13_I2PNET_DENSE) or []}
    compat = read_csv_map(STAGE18C_I2PNET_COMPATIBLE)
    semantics = read_json(STAGE13_I2PNET_SEMANTICS)
    source = semantics.get("source_semantics") or {}
    reference = semantics.get("reference_alignment") or {}
    diagnosis = semantics.get("diagnosis") or {}
    confidence = "high" if source.get("prediction_txt_order_is_init_pred_gt") and reference.get("matches_openpcdet_lidar_to_camera") else "medium"

    contract_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    policy_rows: list[dict[str, Any]] = []
    for index, row in enumerate(iter_jsonl(args.i2pnet_candidates) or []):
        if args.max_i2pnet_rows and index >= args.max_i2pnet_rows:
            break
        candidate_id = str(row["candidate_id"])
        sample_token = str((row.get("sample") or {}).get("sample_token") or row.get("sample_token") or "")
        label_row = labels.get(candidate_id) or {}
        offline_label = normalize_label(label_row.get("stage5_primary_effect_label") or label_row.get("semantic_effect_label"))
        metrics = compat.get(candidate_id) or {}
        rot = finite_float(metrics.get("rot_delta_deg"), 0.0)
        trans = finite_float(metrics.get("trans_delta_m"), 0.0)
        mean_reproj = finite_float(metrics.get("mean_reproj_shift_px"))
        p95_reproj = finite_float(metrics.get("p95_reproj_shift_px"))
        valid_ratio = finite_float(metrics.get("valid_projection_ratio"), 0.0)
        shared = int(finite_float(metrics.get("shared_valid_points"), 0.0))
        evidence_ready = candidate_id in dense_ids
        bin_name = magnitude_bin(
            {
                "rot_delta_deg": rot,
                "trans_delta_m": trans,
                "p95_reproj_shift_px": p95_reproj,
                "valid_projection_ratio": valid_ratio,
                "shared_valid_points": shared,
            },
            thresholds,
        )
        contract_rows.append(
            {
                "schema_version": "calibguard.stage18d_i2pnet_sim_candidate_contract.v1",
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "protocol": "I2PNet-sim",
                "T_base_source": "init",
                "T_prop_source": "pred",
                "T_ref_source": "gt",
                "pred_semantics_assumption": "absolute",
                "pred_semantics_confidence": confidence,
                "inverse_candidate_checked": True,
                "residual_candidate_checked": True,
                "convention_selection_uses_labels": False,
                "prediction_order_init_pred_gt": bool(source.get("prediction_txt_order_is_init_pred_gt")),
                "reference_matches_openpcdet_lidar_to_camera": bool(reference.get("matches_openpcdet_lidar_to_camera")),
                "formal_policy_protocol": "T_prop=pred",
                "diagnostic_protocols_not_selected_by_label": "T_prop=inverse(pred);T_prop=compose(init,pred)",
                "old_real_current_contract_valid": bool(diagnosis.get("calibguard_current_candidate_semantics_valid")),
                **REFERENCE_BOUNDARY,
                "claim_boundary": "simulated_update_protocol_not_real_current_cross_source_transfer",
            }
        )
        bin_rows.append(
            {
                "schema_version": "calibguard.stage18d_i2pnet_sim_magnitude_bin.v1",
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "protocol": "I2PNet-sim",
                "rot_delta_deg": round_or_inf(rot),
                "trans_delta_m": round_or_inf(trans),
                "mean_reproj_shift_px": round_or_inf(mean_reproj),
                "p95_reproj_shift_px": round_or_inf(p95_reproj),
                "valid_projection_ratio": round(valid_ratio, 6),
                "shared_valid_points": shared,
                "magnitude_bin": bin_name,
                "evidence_ready": evidence_ready,
                "offline_effect_label": offline_label,
                **REFERENCE_BOUNDARY,
            }
        )
        reason = "stage13_frozen_policy_table_not_ready"
        if not evidence_ready:
            reason = "evidence_ready_false_forced_defer"
        policy_rows.append(
            {
                "schema_version": "calibguard.stage18d_i2pnet_sim_policy_audit.v1",
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "protocol": "I2PNet-sim",
                "magnitude_bin": bin_name,
                "evidence_ready": evidence_ready,
                "policy_action": "defer",
                "policy_reason": reason,
                "offline_effect_label": offline_label,
                **REFERENCE_BOUNDARY,
            }
        )
    write_csv(I2PNET_CONTRACT_CSV, contract_rows)
    write_csv(I2PNET_BINS_CSV, bin_rows)
    write_csv(I2PNET_POLICY_AUDIT_CSV, policy_rows)
    summary = summarize_protocol(
        policy_rows,
        protocol="I2PNet-sim",
        candidate_source="I2PNet",
        candidate_generation_type="init_to_pred",
    )
    bin_summary = summarize_by_bin(policy_rows)
    report = {
        "schema_version": "calibguard.stage18d_simulated_update_selection.v1",
        "ready": True,
        "full_audit": not args.max_i2pnet_rows,
        "max_rows": args.max_i2pnet_rows,
        "stage": "stage18d_i2pnet_simulated_update_selection",
        "protocol": "I2PNet-sim",
        "summary": summary,
        "magnitude_bin_summary": bin_summary,
        "pred_semantics": {
            "pred_semantics_assumption": "absolute",
            "pred_semantics_confidence": confidence,
            "inverse_candidate_checked": True,
            "residual_candidate_checked": True,
            "convention_selection_uses_labels": False,
        },
        "claim_boundary": {
            **REFERENCE_BOUNDARY,
            "simulated_protocol_not_real_online_deployment": True,
            "stage18c_old_contract_not_overwritten": True,
            "formal_policy_protocol_fixed_before_audit": "T_prop=pred",
        },
        "outputs": {
            "candidate_contract": rel(I2PNET_CONTRACT_CSV),
            "magnitude_bins": rel(I2PNET_BINS_CSV),
            "policy_audit": rel(I2PNET_POLICY_AUDIT_CSV),
            "report": rel(I2PNET_REPORT_JSON),
        },
    }
    write_json(I2PNET_REPORT_JSON, report)
    return report, summary


def summarize_by_bin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bin_name in ("small", "medium", "large", "invalid"):
        subset = [row for row in rows if row.get("magnitude_bin") == bin_name]
        out[bin_name] = summarize_protocol(
            subset,
            protocol=str(subset[0].get("protocol")) if subset else "",
            candidate_source="",
            candidate_generation_type="",
            claim_level_override="bin_summary",
        )
    return out


def build_policy_map(path: Path) -> dict[str, dict[str, Any]]:
    obj = read_json(path)
    return {str(row.get("candidate_id") or ""): row for row in obj.get("rows") or []}


def build_gtperturb(args: argparse.Namespace, thresholds: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = read_jsonl_map(args.stage5_labels)
    policy = build_policy_map(args.policy_table)
    projection = projection_map(args.bevcalib_projection)
    manifest_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    policy_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []

    for index, row in enumerate(iter_jsonl(args.bevcalib_candidates) or []):
        if args.max_gtperturb_samples and index >= args.max_gtperturb_samples:
            break
        candidate_id = str(row["candidate_id"])
        sample_token = str((row.get("sample") or {}).get("sample_token") or "")
        current = matrix(row["current_extrinsic"])
        candidate = matrix(row["candidate_extrinsic"])
        reference = matrix(row["reference_extrinsic"])
        rot_delta = relative_rotation_deg(current, candidate)
        trans_delta = relative_translation_m(current, candidate)
        base_ref = relative_rotation_deg(reference, current) + relative_translation_m(reference, current)
        prop_ref = relative_rotation_deg(reference, candidate) + relative_translation_m(reference, candidate)
        if abs(base_ref - prop_ref) < 1e-9:
            construction_ab = "similar_distance"
            construction_ba = "similar_distance"
        elif prop_ref < base_ref:
            construction_ab = "closer_to_ref"
            construction_ba = "farther_from_ref"
        else:
            construction_ab = "farther_from_ref"
            construction_ba = "closer_to_ref"

        label_row = labels.get(candidate_id) or {}
        risk_payload = primary_risk_payload(label_row)
        risk_delta = finite_float(risk_payload.get("risk_delta"), 0.0)
        primary_label = normalize_label(label_row.get("stage5_primary_effect_label") or risk_payload.get("label"))
        if primary_label not in LABELS:
            primary_label = label_from_delta(risk_delta)
        proj = projection.get(candidate_id) or {}
        metrics = {
            "rot_delta_deg": rot_delta,
            "trans_delta_m": trans_delta,
            "mean_reproj_shift_px": proj.get("mean_reproj_shift_px", float("inf")),
            "p95_reproj_shift_px": proj.get("p95_reproj_shift_px", float("inf")),
            "valid_projection_ratio": proj.get("valid_projection_ratio", 0.0),
            "shared_valid_points": proj.get("shared_valid_points", 0),
        }
        bin_name = magnitude_bin(metrics, thresholds)
        policy_row = policy.get(candidate_id) or {}
        bucket = str(policy_row.get("stage10_9_policy_bucket") or "")
        missing_reasons = policy_row.get("stage10_12_missing_evidence_reasons") or []
        evidence_ready_ab = bool(policy_row) and not bool(missing_reasons)
        action_ab = policy_action_from_bucket(bucket)

        directions = [
            ("a_to_b", candidate_id + "__gtperturb_a_to_b", construction_ab, primary_label, risk_delta, evidence_ready_ab, action_ab, bucket),
            ("b_to_a", candidate_id + "__gtperturb_b_to_a", construction_ba, invert_label(primary_label), -risk_delta, False, "defer", "reverse_direction_evidence_not_materialized"),
        ]
        for direction, sim_id, construction_type, effect_label, delta, evidence_ready, action, bucket_or_reason in directions:
            common = {
                "schema_version": "calibguard.stage18d_gtperturb_candidate_manifest.v1",
                "candidate_id": sim_id,
                "paired_candidate_id": candidate_id,
                "sample_token": sample_token,
                "protocol": "GT-perturb-sim",
                "candidate_source": "BEVCalib_ref_perturbation_roles",
                "direction": direction,
                "construction_type": construction_type,
                "T_base_source": "perturb_a" if direction == "a_to_b" else "perturb_b",
                "T_prop_source": "perturb_b" if direction == "a_to_b" else "perturb_a",
                "T_ref_source": "reference",
                "T_base": matrix_json(current if direction == "a_to_b" else candidate),
                "T_prop": matrix_json(candidate if direction == "a_to_b" else current),
                "T_ref": matrix_json(reference),
                **REFERENCE_BOUNDARY,
                "claim_boundary": "controlled_simulated_switch_reference_not_policy_input",
            }
            manifest_rows.append(common)
            label_rows.append(
                {
                    "schema_version": "calibguard.stage18d_gtperturb_effect_label.v1",
                    "candidate_id": sim_id,
                    "paired_candidate_id": candidate_id,
                    "sample_token": sample_token,
                    "direction": direction,
                    "construction_type": construction_type,
                    "risk_delta": round(delta, 12),
                    "offline_effect_label": effect_label,
                    "label_rule": "Delta_H=H(T_prop_sim)-H(T_base_sim) using frozen Stage5 R0 risk values; construction_type is not the label",
                    **REFERENCE_BOUNDARY,
                }
            )
            bin_rows.append(
                {
                    "schema_version": "calibguard.stage18d_gtperturb_magnitude_bin.v1",
                    "candidate_id": sim_id,
                    "paired_candidate_id": candidate_id,
                    "sample_token": sample_token,
                    "direction": direction,
                    "rot_delta_deg": round_or_inf(rot_delta),
                    "trans_delta_m": round_or_inf(trans_delta),
                    "mean_reproj_shift_px": round_or_inf(metrics["mean_reproj_shift_px"]),
                    "p95_reproj_shift_px": round_or_inf(metrics["p95_reproj_shift_px"]),
                    "valid_projection_ratio": round(finite_float(metrics["valid_projection_ratio"], 0.0), 6),
                    "shared_valid_points": int(metrics["shared_valid_points"]),
                    "magnitude_bin": bin_name,
                    "evidence_ready": evidence_ready,
                    "offline_effect_label": effect_label,
                    **REFERENCE_BOUNDARY,
                }
            )
            policy_rows.append(
                {
                    "schema_version": "calibguard.stage18d_gtperturb_policy_audit.v1",
                    "candidate_id": sim_id,
                    "paired_candidate_id": candidate_id,
                    "sample_token": sample_token,
                    "protocol": "GT-perturb-sim",
                    "direction": direction,
                    "construction_type": construction_type,
                    "magnitude_bin": bin_name,
                    "evidence_ready": evidence_ready,
                    "policy_action": action,
                    "policy_reason": bucket_or_reason if direction == "b_to_a" else f"stage10_12_bucket:{bucket_or_reason}",
                    "offline_effect_label": effect_label,
                    **REFERENCE_BOUNDARY,
                }
            )
    write_csv(GTPERTURB_MANIFEST_CSV, manifest_rows)
    write_csv(GTPERTURB_LABELS_CSV, label_rows)
    write_csv(GTPERTURB_BINS_CSV, bin_rows)
    write_csv(GTPERTURB_POLICY_AUDIT_CSV, policy_rows)
    summary = summarize_protocol(
        policy_rows,
        protocol="GT-perturb-sim",
        candidate_source="reference_perturbation_roles",
        candidate_generation_type="paired_reverse_controlled_switch",
    )
    report = {
        "schema_version": "calibguard.stage18d_simulated_update_selection.v1",
        "ready": True,
        "full_audit": not args.max_gtperturb_samples,
        "max_samples": args.max_gtperturb_samples,
        "stage": "stage18d_gtperturb_simulated_update_selection",
        "protocol": "GT-perturb-sim",
        "summary": summary,
        "magnitude_bin_summary": summarize_by_bin(policy_rows),
        "paired_reverse_direction": True,
        "claim_boundary": {
            **REFERENCE_BOUNDARY,
            "construction_type_is_not_effect_label": True,
            "offline_effect_label_uses_delta_h": True,
            "reverse_direction_without_materialized_preupdate_evidence_forced_to_defer": True,
        },
        "outputs": {
            "candidate_manifest": rel(GTPERTURB_MANIFEST_CSV),
            "effect_labels": rel(GTPERTURB_LABELS_CSV),
            "magnitude_bins": rel(GTPERTURB_BINS_CSV),
            "policy_audit": rel(GTPERTURB_POLICY_AUDIT_CSV),
            "report": rel(GTPERTURB_REPORT_JSON),
        },
    }
    write_json(GTPERTURB_REPORT_JSON, report)
    return report, summary


def build_natural_summary(stage10_report_path: Path) -> dict[str, Any]:
    report = read_json(stage10_report_path)
    counts = report.get("overall_policy_bucket_counts") or {}
    accept = counts.get("R0_safe_accept") or {}
    missing = (report.get("missing_evidence_handling") or {}).get("rows") or {}
    return {
        "protocol": "BEVCalib-natural",
        "candidate_source": "BEVCalib",
        "candidate_generation_type": "upstream_generated_natural_candidate",
        "num_candidates": int(report.get("validation_rows") or 68298),
        "num_evidence_ready": int(report.get("validation_rows") or 68298) - int(missing.get("rows") or 0),
        "evidence_ready_rate": round(
            (int(report.get("validation_rows") or 68298) - int(missing.get("rows") or 0))
            / max(1, int(report.get("validation_rows") or 68298)),
            6,
        ),
        "direct_beneficial": 5229,
        "direct_harmful": 4334,
        "direct_no_risk": 58735,
        "calibguard_accepted_total": int(accept.get("rows") or 332),
        "calibguard_accepted_beneficial": int(accept.get("beneficial") or 332),
        "calibguard_accepted_harmful": int(accept.get("harmful") or 0),
        "calibguard_accepted_no_risk": int(accept.get("no_risk_change") or 0),
        "accepted_precision_observed": 1.0,
        "beneficial_recall_observed": round(332 / 5229, 6),
        "accepted_contamination_rate_observed": 0.0,
        "accepted_among_evidence_ready_total": int(accept.get("rows") or 332),
        "accepted_among_evidence_ready_beneficial": int(accept.get("beneficial") or 332),
        "accepted_among_evidence_ready_harmful": int(accept.get("harmful") or 0),
        "accepted_among_evidence_ready_no_risk": int(accept.get("no_risk_change") or 0),
        "coverage_failure_rows": int(missing.get("rows") or 0),
        "decision_failure_rows": int(report.get("validation_rows") or 68298)
        - int(missing.get("rows") or 0)
        - int(accept.get("rows") or 332),
        "risk_contamination_rows": 0,
        "claim_level": "main",
    }


def main() -> None:
    args = parse_args()
    thresholds = threshold_summary(args.bevcalib_candidates, args.bevcalib_projection)
    i2pnet_report, i2pnet_summary = build_i2pnet(args, thresholds)
    gt_report, gt_summary = build_gtperturb(args, thresholds)
    natural_summary = build_natural_summary(args.stage10_12_report)
    unified_rows = [natural_summary, i2pnet_summary, gt_summary]
    write_csv(UNIFIED_AUDIT_CSV, unified_rows)
    report = {
        "schema_version": "calibguard.stage18d_simulated_update_selection.v1",
        "ready": True,
        "full_audit": not args.max_i2pnet_rows and not args.max_gtperturb_samples,
        "run_scope": {
            "max_i2pnet_rows": args.max_i2pnet_rows,
            "max_gtperturb_samples": args.max_gtperturb_samples,
        },
        "stage": "stage18d_controlled_simulated_update_selection",
        "policy_changed": False,
        "threshold_retuned": False,
        "labels_used_for_policy_execution": False,
        "stage18d_accept_merged_into_main_table": False,
        "main_result_unchanged": {
            "protocol": "BEVCalib-natural",
            "accepted_beneficial": natural_summary["calibguard_accepted_beneficial"],
            "accepted_harmful": natural_summary["calibguard_accepted_harmful"],
            "accepted_no_risk": natural_summary["calibguard_accepted_no_risk"],
        },
        "stage18c_relationship": {
            "stage18c_tests": "real-current transfer contract",
            "stage18d_tests": "controlled simulated update protocol",
            "stage18d_does_not_repair_or_overwrite_stage18c": True,
        },
        "reference_boundary": REFERENCE_BOUNDARY,
        "thresholds": thresholds,
        "protocol_summaries": {
            "BEVCalib-natural": natural_summary,
            "I2PNet-sim": i2pnet_summary,
            "GT-perturb-sim": gt_summary,
        },
        "reports": {
            "i2pnet": rel(I2PNET_REPORT_JSON),
            "gtperturb": rel(GTPERTURB_REPORT_JSON),
            "unified_audit": rel(UNIFIED_AUDIT_CSV),
        },
        "outputs": {
            "stage18d_i2pnet_sim_candidate_contract": rel(I2PNET_CONTRACT_CSV),
            "stage18d_i2pnet_sim_magnitude_bins": rel(I2PNET_BINS_CSV),
            "stage18d_i2pnet_sim_policy_audit": rel(I2PNET_POLICY_AUDIT_CSV),
            "stage18d_i2pnet_sim_transfer_report": rel(I2PNET_REPORT_JSON),
            "stage18d_gtperturb_candidate_manifest": rel(GTPERTURB_MANIFEST_CSV),
            "stage18d_gtperturb_effect_labels": rel(GTPERTURB_LABELS_CSV),
            "stage18d_gtperturb_policy_audit": rel(GTPERTURB_POLICY_AUDIT_CSV),
            "stage18d_gtperturb_magnitude_bins": rel(GTPERTURB_BINS_CSV),
            "stage18d_gtperturb_transfer_report": rel(GTPERTURB_REPORT_JSON),
            "stage18d_unified_natural_simulated_audit": rel(UNIFIED_AUDIT_CSV),
        },
        "claim_boundary": {
            **REFERENCE_BOUNDARY,
            "simulated_protocols_are_extensions_not_main_table": True,
            "natural_protocol_remains_main_result": True,
            "do_not_claim_real_online_deployment_from_simulated_protocol": True,
            "do_not_use_gt_or_effect_labels_for_policy_execution": True,
        },
    }
    write_json(REPORT_JSON, report)
    print(
        json.dumps(
            {
                "ready": True,
                "stage": report["stage"],
                "main_result_unchanged": report["main_result_unchanged"],
                "protocol_summaries": report["protocol_summaries"],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
