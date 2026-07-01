#!/usr/bin/env python3
"""Audit whether missed beneficial rows are front-limited or BEV-visible."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ATTRIBUTION = ROOT / "outputs" / "stage9_v5_5_beneficial_visibility_attribution.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_5_front_vs_bev_visibility_gap.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, default=DEFAULT_ATTRIBUTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--front-weak-bev-visible-threshold", type=float, default=0.25)
    parser.add_argument("--front-visible-threshold", type=float, default=0.45)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
    }


def row_score(row: dict[str, Any]) -> dict[str, float]:
    front = row.get("front") or {}
    bev = row.get("bev") or {}
    front_positive = max(
        float(front.get("safe_cluster_score") or 0.0),
        float(front.get("positive_transition_rate") or 0.0) * 6.0,
        float(front.get("support_token_rate") or 0.0) * 2.0,
    )
    front_risk = max(
        float(front.get("risk_veto_score") or 0.0),
        float(front.get("risk_token_rate") or 0.0) * 2.0,
    )
    bev_positive = float(bev.get("bev_positive_proxy") or 0.0)
    bev_risk = float(bev.get("bev_risk_proxy") or 0.0)
    return {
        "front_positive_proxy": front_positive,
        "front_risk_proxy": front_risk,
        "bev_positive_proxy": bev_positive,
        "bev_risk_proxy": bev_risk,
        "bev_minus_front_positive": bev_positive - front_positive,
        "front_minus_bev_risk": front_risk - bev_risk,
    }


def examples(rows: list[dict[str, Any]], bucket: str, limit: int = 8) -> list[dict[str, Any]]:
    selected = [row for row in rows if row.get("visibility_bucket") == bucket]
    selected.sort(
        key=lambda row: (
            float((row.get("bev") or {}).get("bev_positive_proxy") or 0.0)
            - float((row.get("front") or {}).get("safe_cluster_score") or 0.0),
            float((row.get("bev") or {}).get("candidate_target_points") or 0.0),
        ),
        reverse=True,
    )
    output = []
    for row in selected[:limit]:
        score = row_score(row)
        output.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "visibility_bucket": row.get("visibility_bucket"),
                "front": {
                    "shared_projected_points": (row.get("front") or {}).get("shared_projected_points"),
                    "support_token_rate": (row.get("front") or {}).get("support_token_rate"),
                    "positive_transition_rate": (row.get("front") or {}).get("positive_transition_rate"),
                    "safe_cluster_score": (row.get("front") or {}).get("safe_cluster_score"),
                    "risk_veto_score": (row.get("front") or {}).get("risk_veto_score"),
                },
                "bev": {
                    "pointcloud_support_score": (row.get("bev") or {}).get("pointcloud_support_score"),
                    "raw_3d_positive_score": (row.get("bev") or {}).get("raw_3d_positive_score"),
                    "candidate_target_points": (row.get("bev") or {}).get("candidate_target_points"),
                    "candidate_support_sweeps": (row.get("bev") or {}).get("candidate_support_sweeps"),
                    "bev_positive_proxy": (row.get("bev") or {}).get("bev_positive_proxy"),
                    "bev_risk_proxy": (row.get("bev") or {}).get("bev_risk_proxy"),
                },
                "gap": {key: round_float(value) for key, value in score.items()},
            }
        )
    return output


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    attribution = read_json(args.attribution)
    if not attribution.get("ready"):
        failures.append(f"v5.5 attribution is not ready: {rel(args.attribution)}")
    rows = list(attribution.get("attribution_rows") or [])
    missed = [row for row in rows if row.get("group") == "missed_by_v5_v5_2_v5_4_R0_beneficial"]
    if not missed:
        failures.append("no missed R0 beneficial rows in attribution table")

    bucket_counts = Counter(str(row.get("visibility_bucket") or "") for row in missed)
    front_visible = sum(1 for row in missed if bool((row.get("front") or {}).get("front_visible")))
    bev_visible = sum(1 for row in missed if bool((row.get("bev") or {}).get("bev_visible")))
    front_weak_bev_visible = bucket_counts.get("front_weak_bev_visible", 0)
    front_weak_bev_visible_fraction = front_weak_bev_visible / max(1, len(missed))
    front_visible_fraction = front_visible / max(1, len(missed))
    score_rows = [row_score(row) for row in missed]
    positive_gap_stats = stats([row["bev_minus_front_positive"] for row in score_rows])
    risk_gap_stats = stats([row["front_minus_bev_risk"] for row in score_rows])

    if front_weak_bev_visible_fraction >= args.front_weak_bev_visible_threshold:
        route_decision = "move_to_full_pointcloud_or_bev_token_probe_before_more_cam_front_scoring"
    elif front_visible_fraction >= args.front_visible_threshold:
        route_decision = "continue_cam_front_positive_scoring_only_if_it_uses_stronger_token_structure"
    else:
        route_decision = "run_multicam_visibility_probe_before_committing_to_front_or_bev_route"

    result = {
        "schema_version": "calibguard.stage9_v5_5_front_vs_bev_visibility_gap.v1",
        "ready": bool(missed) and not failures,
        "stage": "Stage 9 v5.5 Front-vs-BEV Visibility Gap Audit",
        "claim_boundary": (
            "This audit summarizes the v5.5 attribution table. It uses R0 labels only for offline grouping and does "
            "not train a BEV, multi-camera, DeepSets, or Stage 10 policy."
        ),
        "inputs": {
            "attribution": rel(args.attribution),
        },
        "missed_R0_beneficial_rows": len(missed),
        "bucket_counts": dict(bucket_counts),
        "front_visible_fraction": round_float(front_visible_fraction),
        "bev_visible_fraction": round_float(bev_visible / max(1, len(missed))),
        "front_weak_bev_visible_fraction": round_float(front_weak_bev_visible_fraction),
        "front_positive_vs_bev_positive_gap": positive_gap_stats,
        "front_risk_vs_bev_risk_gap": risk_gap_stats,
        "examples": {
            "front_weak_bev_visible": examples(missed, "front_weak_bev_visible"),
            "front_visible_bev_weak": examples(missed, "front_visible_bev_weak"),
            "front_weak_and_bev_weak": examples(missed, "front_weak_and_bev_weak"),
        },
        "target_readiness": {
            "front_weak_bev_visible_threshold": args.front_weak_bev_visible_threshold,
            "front_visible_threshold": args.front_visible_threshold,
            "front_only_positive_scoring_near_ceiling": front_weak_bev_visible_fraction
            >= args.front_weak_bev_visible_threshold,
            "route_decision": route_decision,
            "stage10_unblocked": False,
            "deepsets_preconditions_met": False,
        },
        "state_marker": "audit_stage9_v5_5_multicam_candidate_visibility_probe",
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "missed_R0_beneficial_rows": len(missed),
                "bucket_counts": dict(bucket_counts),
                "front_weak_bev_visible_fraction": result["front_weak_bev_visible_fraction"],
                "route_decision": route_decision,
                "state_marker": result["state_marker"],
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
