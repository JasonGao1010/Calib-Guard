#!/usr/bin/env python3
"""Run the Stage 9 v6 visibility-guided multicam dense correspondence probe."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_probe.jsonl"
DEFAULT_QUALITY_AUDIT = ROOT / "outputs" / "stage9_v6_multicam_semantic_cache_quality_audit.json"
DEFAULT_STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe_audit.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--quality-audit", type=Path, default=DEFAULT_QUALITY_AUDIT)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--min-max-support", type=float, default=0.30)
    parser.add_argument("--min-max-target", type=float, default=0.20)
    parser.add_argument("--min-support-camera-count-01", type=int, default=5)
    parser.add_argument("--min-support-camera-count-02", type=int, default=4)
    parser.add_argument("--min-support-gain", type=float, default=0.01)
    parser.add_argument("--max-free-gain", type=float, default=0.07)
    parser.add_argument("--max-median-low-confidence", type=float, default=0.12)
    parser.add_argument("--min-best-projected-points", type=float, default=900.0)
    parser.add_argument("--first-harmful-beneficial-target", type=int, default=5)
    parser.add_argument("--target-beneficial", type=int, default=11)
    parser.add_argument("--target-harmful", type=int, default=2)
    parser.add_argument("--target-no-risk", type=int, default=80)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def as_float(value: Any, default: float = 0.0) -> float:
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


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for row in read_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        label = str(row.get("stage5_primary_effect_label") or "")
        if candidate_id and label:
            labels[candidate_id] = label
    return labels


def camera_feature(row: dict[str, Any]) -> dict[str, Any]:
    candidate = nested(row, "projected_semantics", "shared_candidate") or {}
    current = nested(row, "projected_semantics", "shared_current") or {}
    projection = row.get("projection") or {}
    support = as_float(candidate.get("support_fraction"))
    target = as_float(candidate.get("target_fraction"))
    structure = as_float(candidate.get("structure_fraction"))
    free_space = as_float(candidate.get("free_space_fraction"))
    low_conf = as_float(candidate.get("low_confidence_fraction"))
    current_support = as_float(current.get("support_fraction"))
    current_target = as_float(current.get("target_fraction"))
    current_free = as_float(current.get("free_space_fraction"))
    return {
        "camera": str(row.get("camera") or ""),
        "candidate_support_fraction": support,
        "candidate_target_fraction": target,
        "candidate_structure_fraction": structure,
        "candidate_free_space_fraction": free_space,
        "current_support_fraction": current_support,
        "current_target_fraction": current_target,
        "current_free_space_fraction": current_free,
        "support_gain": support - current_support,
        "target_gain": target - current_target,
        "free_space_gain": free_space - current_free,
        "low_confidence_fraction": low_conf,
        "candidate_projected_points": as_float(projection.get("candidate_projected_points")),
        "shared_projected_points": as_float(projection.get("shared_projected_points")),
    }


def build_candidate(row_group: list[dict[str, Any]], label_by_id: dict[str, str], args: argparse.Namespace) -> dict[str, Any]:
    first = row_group[0]
    candidate_id = str(first.get("candidate_id") or "")
    features = [camera_feature(row) for row in row_group]
    max_support = max(item["candidate_support_fraction"] for item in features)
    max_target = max(item["candidate_target_fraction"] for item in features)
    max_structure = max(item["candidate_structure_fraction"] for item in features)
    max_support_gain = max(item["support_gain"] for item in features)
    max_target_gain = max(item["target_gain"] for item in features)
    max_free_gain = max(item["free_space_gain"] for item in features)
    median_low_conf = float(np.median([item["low_confidence_fraction"] for item in features]))
    best_projected_points = max(item["candidate_projected_points"] for item in features)
    support_camera_count_01 = sum(1 for item in features if item["candidate_support_fraction"] >= 0.10)
    support_camera_count_02 = sum(1 for item in features if item["candidate_support_fraction"] >= 0.20)
    best_support_camera = max(features, key=lambda item: item["candidate_support_fraction"])
    visibility_guided_score = (
        0.55 * max(0.0, max_support_gain)
        + 0.25 * max(0.0, max_target_gain)
        + 0.08 * max_support
        + 0.08 * max_target
        + 0.04 * (support_camera_count_02 / 5.0)
        - 0.35 * max(0.0, max_free_gain)
        - 0.10 * median_low_conf
    )
    fixed_gate_accept = bool(
        max_support >= args.min_max_support
        and max_target >= args.min_max_target
        and support_camera_count_01 >= args.min_support_camera_count_01
        and support_camera_count_02 >= args.min_support_camera_count_02
        and max_support_gain >= args.min_support_gain
        and max_free_gain <= args.max_free_gain
        and median_low_conf <= args.max_median_low_confidence
        and best_projected_points >= args.min_best_projected_points
    )
    return {
        "schema_version": "calibguard.stage9_v6_visibility_guided_dense_correspondence_probe.v1",
        "candidate_id": candidate_id,
        "sample_token": str(first.get("sample_token") or ""),
        "cohort": str(first.get("cohort") or ""),
        "stage5_primary_effect_label_for_offline_audit": label_by_id.get(candidate_id),
        "camera_count": len(features),
        "best_support_camera": best_support_camera["camera"],
        "v6_visibility_guided_scores": {
            "visibility_guided_safe_score": round_float(visibility_guided_score),
            "max_candidate_support_fraction": round_float(max_support),
            "max_candidate_target_fraction": round_float(max_target),
            "max_candidate_structure_fraction": round_float(max_structure),
            "max_support_gain": round_float(max_support_gain),
            "max_target_gain": round_float(max_target_gain),
            "max_free_space_gain": round_float(max_free_gain),
            "median_low_confidence_fraction": round_float(median_low_conf),
            "best_candidate_projected_points": round_float(best_projected_points),
            "support_camera_count_ge_0_10": int(support_camera_count_01),
            "support_camera_count_ge_0_20": int(support_camera_count_02),
        },
        "v6_fixed_safe_multicam_gate_accept": fixed_gate_accept,
        "camera_features": [
            {
                key: (round_float(value) if isinstance(value, float) else value)
                for key, value in sorted(item.items())
            }
            for item in sorted(features, key=lambda item: item["camera"])
        ],
        "claim_boundary": (
            "Visibility-guided probe over non-front current/candidate projected semantic context. "
            "Stage 5 label is attached only for offline audit."
        ),
    }


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("stage5_primary_effect_label_for_offline_audit") or "missing") for row in rows))


def rank_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(
        rows,
        key=lambda row: as_float(nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score")),
        reverse=True,
    )
    beneficial_before = 0
    no_risk_before = 0
    first_harmful_rank = None
    first_harmful: dict[str, Any] | None = None
    for index, row in enumerate(ranked, start=1):
        label = row.get("stage5_primary_effect_label_for_offline_audit")
        if label == "harmful":
            first_harmful_rank = index
            first_harmful = row
            break
        if label == "beneficial":
            beneficial_before += 1
        elif label == "no_risk_change":
            no_risk_before += 1
    return {
        "first_harmful_rank": first_harmful_rank,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "top20_label_sequence": [
            {
                "rank": index,
                "label": row.get("stage5_primary_effect_label_for_offline_audit"),
                "candidate_id": row.get("candidate_id"),
                "score": nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score"),
                "fixed_gate_accept": row.get("v6_fixed_safe_multicam_gate_accept"),
            }
            for index, row in enumerate(ranked[:20], start=1)
        ],
        "first_harmful_example": {
            "candidate_id": first_harmful.get("candidate_id") if first_harmful else None,
            "score": nested(first_harmful, "v6_visibility_guided_scores", "visibility_guided_safe_score")
            if first_harmful
            else None,
            "scores": first_harmful.get("v6_visibility_guided_scores") if first_harmful else None,
        },
    }


def gate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    accepted_labels = label_counts(accepted)
    scores = [as_float(nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score")) for row in accepted]
    return {
        "accepted_rows": len(accepted),
        "label_counts": accepted_labels,
        "score_stats": value_stats(scores),
        "best_support_camera_counts": dict(Counter(str(row.get("best_support_camera") or "") for row in accepted)),
        "accepted_examples": [
            {
                "candidate_id": row.get("candidate_id"),
                "label": row.get("stage5_primary_effect_label_for_offline_audit"),
                "scores": row.get("v6_visibility_guided_scores"),
            }
            for row in sorted(
                accepted,
                key=lambda item: as_float(nested(item, "v6_visibility_guided_scores", "visibility_guided_safe_score")),
                reverse=True,
            )[:12]
        ],
    }


def main() -> None:
    args = parse_args()
    quality_audit = read_json(args.quality_audit)
    labels = load_labels(args.stage5_labels)
    camera_rows = read_jsonl(args.rows)
    failures: list[str] = []
    if not quality_audit.get("ready"):
        failures.append("v6 semantic cache quality audit is not ready")
    if not camera_rows:
        failures.append("v6 multicam semantic cache rows are missing")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in camera_rows:
        grouped[str(row.get("candidate_id") or "")].append(row)
    candidate_rows = [build_candidate(rows, labels, args) for _, rows in sorted(grouped.items())]
    written = write_jsonl(args.output, candidate_rows)

    gate = gate_summary(candidate_rows)
    rank = rank_summary(candidate_rows)
    all_counts = label_counts(candidate_rows)
    accepted_counts = gate["label_counts"]
    target_verdict = {
        "non_front_semantic_coverage": bool(quality_audit.get("cache_loop_ready")),
        "missed_beneficial_usable_non_front_semantics": bool(
            ((quality_audit.get("cross_camera_consistency") or {}).get("missed_beneficial") or {}).get(
                "any_usable_fraction"
            )
            == 1.0
        ),
        "first_harmful_before_beneficial_target_met": (
            (rank.get("beneficial_before_first_harmful") or 0) >= args.first_harmful_beneficial_target
        ),
        "strong_safe_gate_beneficial_target_met": accepted_counts.get("beneficial", 0) >= args.target_beneficial,
        "strong_safe_gate_harmful_target_met": accepted_counts.get("harmful", 0) <= args.target_harmful,
        "no_risk_target_met": accepted_counts.get("no_risk_change", 0) < args.target_no_risk,
        "positive_cluster_interpretable": (
            accepted_counts.get("beneficial", 0) >= args.target_beneficial
            and accepted_counts.get("harmful", 0) <= args.target_harmful
            and accepted_counts.get("no_risk_change", 0) < args.target_no_risk
        ),
    }
    stage10_unblocked = bool(
        target_verdict["first_harmful_before_beneficial_target_met"]
        and target_verdict["strong_safe_gate_beneficial_target_met"]
        and target_verdict["strong_safe_gate_harmful_target_met"]
        and target_verdict["no_risk_target_met"]
    )
    report = {
        "schema_version": "calibguard.stage9_v6_visibility_guided_dense_correspondence_probe_audit.v1",
        "ready": written > 0 and not failures,
        "stage": "Stage 9 v6 Visibility-guided Dense Correspondence Probe",
        "claim_boundary": (
            "This is a probe over ordinary v5.5 key samples and controls. It may identify a multicam subcluster, "
            "but it is not Stage 10, not DeepSets, not OOF learning, and not full 68,298-row evidence."
        ),
        "inputs": {
            "camera_rows": rel(args.rows),
            "quality_audit": rel(args.quality_audit),
            "stage5_labels": rel(args.stage5_labels),
            "stage5_labels_used_only_for_offline_audit": True,
        },
        "outputs": {
            "candidate_rows": rel(args.output),
            "audit": rel(args.report),
        },
        "rows_written": written,
        "label_counts": all_counts,
        "fixed_safe_multicam_gate": {
            "thresholds": {
                "min_max_support": args.min_max_support,
                "min_max_target": args.min_max_target,
                "min_support_camera_count_ge_0_10": args.min_support_camera_count_01,
                "min_support_camera_count_ge_0_20": args.min_support_camera_count_02,
                "min_support_gain": args.min_support_gain,
                "max_free_gain": args.max_free_gain,
                "max_median_low_confidence": args.max_median_low_confidence,
                "min_best_projected_points": args.min_best_projected_points,
            },
            **gate,
        },
        "rank_summary": rank,
        "target_verdict": target_verdict,
        "stage10_unblocked": stage10_unblocked,
        "deepsets_started": False,
        "oof_learning_started": False,
        "full_68298_started": False,
        "failure_count": len(failures),
        "failures": failures,
        "state_marker": (
            "do_not_start_stage10_diagnose_top_ranked_harmful_and_no_risk_inside_v6_multicam_subcluster"
            if not stage10_unblocked
            else "consider_small_ordinary_oof_learning_feasibility_before_any_full_68298_expansion"
        ),
    }
    write_json(args.report, report)


if __name__ == "__main__":
    main()
