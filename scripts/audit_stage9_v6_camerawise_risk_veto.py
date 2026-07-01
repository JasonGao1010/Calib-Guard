#!/usr/bin/env python3
"""Audit whether Stage 9 v6 preserved camera-wise risk veto evidence."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage9_v5_3_topk_risk_veto_aggregator as topk_audit  # noqa: E402


DEFAULT_ROWS = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe.jsonl"
DEFAULT_V53_DATASET = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_CAMERA_AUDIT = ROOT / "outputs" / "stage9_v6_camera_agreement_and_density_normalization_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v6_camerawise_risk_veto_audit.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--v5-3-token-set", type=Path, default=DEFAULT_V53_DATASET)
    parser.add_argument("--camera-density-audit", type=Path, default=DEFAULT_CAMERA_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--topk-risk", type=int, default=16)
    parser.add_argument("--topk-positive", type=int, default=24)
    parser.add_argument("--support-camera-threshold", type=float, default=0.20)
    parser.add_argument("--free-gain-risk-threshold", type=float, default=0.025)
    parser.add_argument("--support-loss-risk-threshold", type=float, default=-0.025)
    parser.add_argument("--target-loss-risk-threshold", type=float, default=-0.020)
    parser.add_argument("--front-risk-threshold", type=float, default=0.90)
    return parser.parse_args()


class TopkArgs:
    def __init__(self, topk_risk: int, topk_positive: int) -> None:
        self.topk_risk = topk_risk
        self.topk_positive = topk_positive


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return round(result, digits)


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def nested(row: dict[str, Any], *keys: str) -> Any:
    value: Any = row
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def label(row: dict[str, Any]) -> str:
    return str(row.get("stage5_primary_effect_label_for_offline_audit") or "missing")


def score(row: dict[str, Any]) -> float:
    return num(nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score"))


def load_v53(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            rows[candidate_id] = row
    return rows


def nonfront_camera_risk(camera: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    support = num(camera.get("candidate_support_fraction"))
    target = num(camera.get("candidate_target_fraction"))
    free_gain = num(camera.get("free_space_gain"))
    support_gain = num(camera.get("support_gain"))
    target_gain = num(camera.get("target_gain"))
    low_conf = num(camera.get("low_confidence_fraction"))
    supporting = support >= args.support_camera_threshold or target >= args.support_camera_threshold
    free_gain_risk = max(0.0, free_gain) / max(1e-9, args.free_gain_risk_threshold * 3.0)
    support_loss_risk = max(0.0, -support_gain) / max(1e-9, abs(args.support_loss_risk_threshold) * 3.0)
    target_loss_risk = max(0.0, -target_gain) / max(1e-9, abs(args.target_loss_risk_threshold) * 3.0)
    low_conf_risk = max(0.0, low_conf - 0.10) / 0.40
    risk_proxy = min(1.0, 0.45 * free_gain_risk + 0.30 * support_loss_risk + 0.20 * target_loss_risk + 0.05 * low_conf_risk)
    risk_flags = {
        "free_space_gain_risk": bool(free_gain >= args.free_gain_risk_threshold),
        "support_loss_risk": bool(support_gain <= args.support_loss_risk_threshold),
        "target_loss_risk": bool(target_gain <= args.target_loss_risk_threshold),
        "supporting_camera": bool(supporting),
        "supporting_camera_with_risk": bool(
            supporting
            and (
                free_gain >= args.free_gain_risk_threshold
                or support_gain <= args.support_loss_risk_threshold
                or target_gain <= args.target_loss_risk_threshold
            )
        ),
    }
    return {
        "camera": camera.get("camera"),
        "candidate_support_fraction": round_float(support),
        "candidate_target_fraction": round_float(target),
        "free_space_gain": round_float(free_gain),
        "support_gain": round_float(support_gain),
        "target_gain": round_float(target_gain),
        "low_confidence_fraction": round_float(low_conf),
        "risk_proxy": round_float(risk_proxy),
        "risk_flags": risk_flags,
    }


def front_risk(candidate_id: str, v53_rows: dict[str, dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    row = v53_rows.get(candidate_id)
    if not row:
        return {"available": False}
    scores = row.get("v5_3_topk_risk_veto_scores")
    if not isinstance(scores, dict):
        scores = topk_audit.score_row(row, TopkArgs(args.topk_risk, args.topk_positive))
    return {
        "available": True,
        "topk_risk_veto_score": round_float(scores["topk_risk_veto_score"]),
        "topk_positive_support_score": round_float(scores["topk_positive_support_score"]),
        "topk_veto_accept_score": round_float(scores["topk_veto_accept_score"]),
        "topk_risk_mass": round_float(scores["topk_risk_mass"]),
        "topk_risk_max": round_float(scores["topk_risk_max"]),
        "topk_risk_object_to_free_fraction": round_float(scores["topk_risk_object_to_free_fraction"]),
        "topk_risk_free_pressure": round_float(scores["topk_risk_free_pressure"]),
        "topk_risk_depth_pressure": round_float(scores["topk_risk_depth_pressure"]),
        "front_veto_flag_at_default_threshold": bool(scores["topk_risk_veto_score"] > args.front_risk_threshold),
    }


def attach_risk(rows: list[dict[str, Any]], v53_rows: dict[str, dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    attached: list[dict[str, Any]] = []
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        cameras = [nonfront_camera_risk(item, args) for item in row.get("camera_features") or []]
        supporting_risky = [item for item in cameras if (item.get("risk_flags") or {}).get("supporting_camera_with_risk")]
        item = dict(row)
        item["camera_wise_risk_veto"] = {
            "front_camera_token_risk": front_risk(candidate_id, v53_rows, args),
            "non_front_camera_risks": cameras,
            "supporting_non_front_risky_camera_count": len(supporting_risky),
            "max_non_front_camera_risk_proxy": round_float(max([num(item.get("risk_proxy")) for item in cameras] or [0.0])),
            "max_non_front_free_space_gain": round_float(max([num(item.get("free_space_gain")) for item in row.get("camera_features") or []] or [0.0])),
            "camera_wise_veto_pass_default": False,
        }
        front = item["camera_wise_risk_veto"]["front_camera_token_risk"]
        item["camera_wise_risk_veto"]["camera_wise_veto_pass_default"] = bool(
            front.get("available")
            and num(front.get("topk_risk_veto_score")) <= args.front_risk_threshold
            and len(supporting_risky) == 0
        )
        attached.append(item)
    return attached


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {item: int(counts.get(item, 0)) for item in LABELS}


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p75": None, "p90": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "p90": round_float(float(np.quantile(arr, 0.90))),
    }


def risk_group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "front_risk_veto_score": value_stats([
            num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_veto_score"))
            for row in rows
            if nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "available")
        ]),
        "front_risk_mass": value_stats([
            num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_mass"))
            for row in rows
            if nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "available")
        ]),
        "front_object_to_free_fraction": value_stats([
            num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_object_to_free_fraction"))
            for row in rows
            if nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "available")
        ]),
        "supporting_non_front_risky_camera_count": value_stats([
            num(nested(row, "camera_wise_risk_veto", "supporting_non_front_risky_camera_count"))
            for row in rows
        ]),
        "max_non_front_camera_risk_proxy": value_stats([
            num(nested(row, "camera_wise_risk_veto", "max_non_front_camera_risk_proxy"))
            for row in rows
        ]),
        "max_non_front_free_space_gain": value_stats([
            num(nested(row, "camera_wise_risk_veto", "max_non_front_free_space_gain"))
            for row in rows
        ]),
    }


def sweep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    fixed = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    for front_threshold in [0.65, 0.75, 0.85, 0.90, 0.93, 0.95]:
        for max_risky_cameras in [0, 1]:
            kept = [
                row for row in fixed
                if num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_veto_score")) <= front_threshold
                and int(num(nested(row, "camera_wise_risk_veto", "supporting_non_front_risky_camera_count"))) <= max_risky_cameras
            ]
            table.append(
                {
                    "front_risk_threshold": front_threshold,
                    "max_supporting_non_front_risky_cameras": max_risky_cameras,
                    "rows": len(kept),
                    "label_counts": label_counts(kept),
                }
            )
    return table


def risk_card(row: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "label": label(row),
        "v6_safe_score": round_float(score(row)),
        "fixed_gate_accept": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
        "camera_wise_risk_veto": row.get("camera_wise_risk_veto"),
    }


def main() -> None:
    args = parse_args()
    raw_rows = read_jsonl(args.rows)
    v53_rows = load_v53(args.v5_3_token_set)
    camera_density = read_json(args.camera_density_audit)
    failures: list[str] = []
    if not raw_rows:
        failures.append(f"missing v6 candidate rows: {rel(args.rows)}")
    if not v53_rows:
        failures.append(f"missing v5.3 token-set dataset: {rel(args.v5_3_token_set)}")
    if not camera_density.get("ready"):
        failures.append(f"camera agreement/density audit is not ready: {rel(args.camera_density_audit)}")

    rows = attach_risk(raw_rows, v53_rows, args)
    ranked = sorted(rows, key=score, reverse=True)
    accepted = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    accepted_beneficial = [row for row in accepted if label(row) == "beneficial"]
    accepted_harmful = [row for row in accepted if label(row) == "harmful"]
    accepted_no_risk = [row for row in accepted if label(row) == "no_risk_change"]
    top_contaminants = [row for row in ranked if label(row) != "beneficial"][:12]

    front_high_risk_top_contaminants = sum(
        1
        for row in top_contaminants
        if num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_veto_score"))
        > args.front_risk_threshold
    )
    fixed_contaminants = accepted_harmful + accepted_no_risk
    fixed_contaminants_front_high = sum(
        1
        for row in fixed_contaminants
        if num(nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "topk_risk_veto_score"))
        > args.front_risk_threshold
    )

    report = {
        "schema_version": "calibguard.stage9_v6_camerawise_risk_veto_audit.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v6 Camera-wise Risk Veto Audit",
        "claim_boundary": (
            "This audit compares v6 non-front semantic positives against existing CAM_FRONT dense token risk and "
            "non-front semantic risk proxies. Stage 5 labels are used only for offline outcome counts."
        ),
        "inputs": {
            "v6_candidate_rows": rel(args.rows),
            "v5_3_cam_front_token_set": rel(args.v5_3_token_set),
            "camera_density_audit": rel(args.camera_density_audit),
        },
        "outputs": {"audit": rel(args.output)},
        "rows_joined": len(rows),
        "v5_3_front_risk_rows_available": sum(
            1 for row in rows if nested(row, "camera_wise_risk_veto", "front_camera_token_risk", "available")
        ),
        "label_counts": label_counts(rows),
        "fixed_gate": {
            "rows": len(accepted),
            "label_counts": label_counts(accepted),
            "beneficial_risk_stats": risk_group_stats(accepted_beneficial),
            "harmful_risk_stats": risk_group_stats(accepted_harmful),
            "no_risk_risk_stats": risk_group_stats(accepted_no_risk),
        },
        "top_ranked_contaminants": [
            risk_card(row, rank)
            for rank, row in enumerate(ranked, start=1)
            if label(row) != "beneficial"
        ][:12],
        "veto_threshold_sweep_on_original_fixed_gate": sweep(rows),
        "main_diagnosis": {
            "front_risk_threshold_used_for_default_flag": args.front_risk_threshold,
            "top_ranked_contaminants": len(top_contaminants),
            "top_ranked_contaminants_with_high_front_risk": front_high_risk_top_contaminants,
            "fixed_gate_contaminants": len(fixed_contaminants),
            "fixed_gate_contaminants_with_high_front_risk": fixed_contaminants_front_high,
            "v6_positive_score_did_not_preserve_front_risk_veto": bool(front_high_risk_top_contaminants >= 4),
            "naive_strict_front_veto_is_too_aggressive": bool(
                min(
                    (
                        item["label_counts"].get("beneficial", 0)
                        for item in sweep(rows)
                        if item["front_risk_threshold"] <= 0.75
                    ),
                    default=0,
                )
                == 0
            ),
            "needs_v6_1_veto_preserving_multicam_gate": True,
        },
        "v6_1_rule_status_note": {
            "positive_evidence": "require target/support evidence in multiple cameras, but do not use camera count alone",
            "density": "normalize score by projected-point density and report high-density neutral cases",
            "risk_veto": (
                "preserve CAM_FRONT dense token risk and add non-front camera-wise risk proxies; a hard old v5.3 "
                "threshold alone is too strict, so v6.1 uses veto as a safety constraint with calibrated slack"
            ),
            "head_separation": "report target-only and structure-only positives separately before any Stage 10 learning",
        },
        "stage10_unblocked": False,
        "deepsets_started": False,
        "full_68298_started": False,
        "state_marker": "stage9_v6_1_camera_agreement_and_veto_preserving_multicam_gate",
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(args.output, report)
    print(json.dumps({"ready": report["ready"], "fixed_gate": report["fixed_gate"]["label_counts"]}, indent=2))
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
