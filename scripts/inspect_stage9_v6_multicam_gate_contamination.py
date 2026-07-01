#!/usr/bin/env python3
"""Inspect contamination inside the Stage 9 v6 multicam positive cluster."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe.jsonl"
DEFAULT_AUDIT = ROOT / "outputs" / "stage9_v6_visibility_guided_dense_correspondence_probe_audit.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v6_multicam_gate_contamination_inspection.json"

LABELS = ["beneficial", "harmful", "no_risk_change"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--v6-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-ranked-mix-limit", type=int, default=12)
    parser.add_argument("--support-threshold", type=float, default=0.20)
    parser.add_argument("--target-threshold", type=float, default=0.20)
    parser.add_argument("--positive-gain-threshold", type=float, default=0.0)
    return parser.parse_args()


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


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p25": None, "p75": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p25": round_float(float(np.quantile(arr, 0.25))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
        "max": round_float(float(np.max(arr))),
    }


def label(row: dict[str, Any]) -> str:
    return str(row.get("stage5_primary_effect_label_for_offline_audit") or "missing")


def score(row: dict[str, Any]) -> float:
    return num(nested(row, "v6_visibility_guided_scores", "visibility_guided_safe_score"))


def camera_features(row: dict[str, Any]) -> list[dict[str, Any]]:
    return list(row.get("camera_features") or [])


def candidate_features(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    features = camera_features(row)
    supports = sorted([num(item.get("candidate_support_fraction")) for item in features], reverse=True)
    targets = sorted([num(item.get("candidate_target_fraction")) for item in features], reverse=True)
    structures = sorted([num(item.get("candidate_structure_fraction")) for item in features], reverse=True)
    points = [num(item.get("candidate_projected_points")) for item in features]
    support_sum = sum(supports)
    target_sum = sum(targets)
    best_support = supports[0] if supports else 0.0
    second_support = supports[1] if len(supports) > 1 else 0.0
    best_target = targets[0] if targets else 0.0
    second_target = targets[1] if len(targets) > 1 else 0.0
    best_structure = structures[0] if structures else 0.0
    max_support_gain = max([num(item.get("support_gain")) for item in features] or [0.0])
    max_target_gain = max([num(item.get("target_gain")) for item in features] or [0.0])
    max_free_gain = max([num(item.get("free_space_gain")) for item in features] or [0.0])
    min_support_gain = min([num(item.get("support_gain")) for item in features] or [0.0])
    target_share = best_target / max(1e-9, best_target + best_structure)
    return {
        "safe_score": round_float(score(row)),
        "best_support_camera": row.get("best_support_camera"),
        "best_support_fraction": round_float(best_support),
        "second_support_fraction": round_float(second_support),
        "best_target_fraction": round_float(best_target),
        "second_target_fraction": round_float(second_target),
        "best_structure_fraction": round_float(best_structure),
        "best_target_share_of_target_plus_structure": round_float(target_share),
        "best_projected_points": round_float(max(points) if points else 0.0),
        "median_projected_points": round_float(float(np.median(points)) if points else 0.0),
        "support_camera_count_ge_0_20": sum(1 for value in supports if value >= args.support_threshold),
        "target_camera_count_ge_0_20": sum(1 for value in targets if value >= args.target_threshold),
        "positive_support_gain_camera_count": sum(
            1 for item in features if num(item.get("support_gain")) > args.positive_gain_threshold
        ),
        "positive_target_gain_camera_count": sum(
            1 for item in features if num(item.get("target_gain")) > args.positive_gain_threshold
        ),
        "best_support_share_of_all_cameras": round_float(best_support / max(1e-9, support_sum)),
        "best_target_share_of_all_cameras": round_float(best_target / max(1e-9, target_sum)),
        "max_support_gain": round_float(max_support_gain),
        "max_target_gain": round_float(max_target_gain),
        "max_free_space_gain": round_float(max_free_gain),
        "min_support_gain": round_float(min_support_gain),
    }


def summarize_group(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    features = [candidate_features(row, args) for row in rows]
    keys = [
        "safe_score",
        "best_support_fraction",
        "second_support_fraction",
        "best_target_fraction",
        "second_target_fraction",
        "best_structure_fraction",
        "best_target_share_of_target_plus_structure",
        "best_projected_points",
        "median_projected_points",
        "support_camera_count_ge_0_20",
        "target_camera_count_ge_0_20",
        "positive_support_gain_camera_count",
        "positive_target_gain_camera_count",
        "best_support_share_of_all_cameras",
        "best_target_share_of_all_cameras",
        "max_support_gain",
        "max_target_gain",
        "max_free_space_gain",
        "min_support_gain",
    ]
    return {
        "rows": len(rows),
        "label_counts": dict(Counter(label(row) for row in rows)),
        "feature_stats": {
            key: value_stats([num(item.get(key)) for item in features])
            for key in keys
        },
    }


def build_contamination_card(
    row: dict[str, Any],
    args: argparse.Namespace,
    beneficial_reference: dict[str, Any],
    rank: int,
    source: str,
) -> dict[str, Any]:
    features = candidate_features(row, args)
    stats = beneficial_reference.get("feature_stats") or {}

    def median_for(key: str) -> float:
        return num((stats.get(key) or {}).get("median"))

    best_support_share = num(features.get("best_support_share_of_all_cameras"))
    best_target_share = num(features.get("best_target_share_of_all_cameras"))
    target_count = int(features.get("target_camera_count_ge_0_20") or 0)
    support_count = int(features.get("support_camera_count_ge_0_20") or 0)
    best_points = num(features.get("best_projected_points"))
    density_p75 = num((stats.get("best_projected_points") or {}).get("p75"))
    best_target = num(features.get("best_target_fraction"))
    best_structure = num(features.get("best_structure_fraction"))
    flags = {
        "single_camera_support_dominance": bool(best_support_share >= 0.55 and support_count <= 2),
        "single_camera_target_dominance": bool(best_target_share >= 0.55 and target_count <= 1),
        "multi_camera_positive_evidence_present": bool(support_count >= 4 and target_count >= 2),
        "high_density_relative_to_beneficial_p75": bool(density_p75 > 0 and best_points >= density_p75),
        "structure_dominant_positive": bool(best_structure > best_target),
        "weak_positive_gain_relative_to_beneficial_median": bool(
            num(features.get("max_support_gain")) < median_for("max_support_gain")
            and num(features.get("max_target_gain")) < median_for("max_target_gain")
        ),
        "free_space_gain_above_beneficial_median": bool(
            num(features.get("max_free_space_gain")) > median_for("max_free_space_gain")
        ),
    }
    return {
        "rank": rank,
        "source": source,
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "label": label(row),
        "fixed_gate_accept": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
        "features": features,
        "diagnostic_flags": flags,
        "camera_features": row.get("camera_features"),
    }


def rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=score, reverse=True)


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.rows)
    v6_audit = read_json(args.v6_audit)
    failures: list[str] = []
    if not rows:
        failures.append(f"missing v6 candidate rows: {rel(args.rows)}")
    if not v6_audit.get("ready"):
        failures.append(f"v6 visibility-guided probe audit is not ready: {rel(args.v6_audit)}")

    ranked = rank_rows(rows)
    accepted = [row for row in rows if row.get("v6_fixed_safe_multicam_gate_accept")]
    accepted_beneficial = [row for row in accepted if label(row) == "beneficial"]
    accepted_contaminants = [row for row in accepted if label(row) != "beneficial"]
    top_ranked_mix = [row for row in ranked if label(row) != "beneficial"][: args.top_ranked_mix_limit]
    beneficial_reference = summarize_group(accepted_beneficial, args)

    rank_by_id = {str(row.get("candidate_id")): index for index, row in enumerate(ranked, start=1)}
    selected: dict[str, tuple[dict[str, Any], str]] = {}
    for row in accepted_contaminants:
        selected[str(row.get("candidate_id"))] = (row, "fixed_gate_contaminant")
    for row in top_ranked_mix:
        key = str(row.get("candidate_id"))
        if key in selected:
            selected[key] = (row, selected[key][1] + "+top_ranked_mix")
        else:
            selected[key] = (row, "top_ranked_mix")

    contamination_cards = [
        build_contamination_card(row, args, beneficial_reference, rank_by_id.get(str(row.get("candidate_id")), 0), source)
        for row, source in selected.values()
    ]
    contamination_cards.sort(key=lambda item: int(item["rank"] or 0))

    flag_counts: Counter[str] = Counter()
    for card in contamination_cards:
        for name, value in (card.get("diagnostic_flags") or {}).items():
            if value:
                flag_counts[name] += 1

    fixed_contaminants = [card for card in contamination_cards if "fixed_gate_contaminant" in str(card.get("source"))]
    single_camera_fixed = sum(
        1
        for card in fixed_contaminants
        if (card.get("diagnostic_flags") or {}).get("single_camera_support_dominance")
        or (card.get("diagnostic_flags") or {}).get("single_camera_target_dominance")
    )
    multicam_fixed = sum(
        1
        for card in fixed_contaminants
        if (card.get("diagnostic_flags") or {}).get("multi_camera_positive_evidence_present")
    )

    report = {
        "schema_version": "calibguard.stage9_v6_multicam_gate_contamination_inspection.v1",
        "ready": bool(rows) and not failures,
        "stage": "Stage 9 v6 Multicam Gate Contamination Inspection",
        "claim_boundary": (
            "Stage 5 labels are used only after v6 scoring to inspect harmful/no-risk contamination. "
            "This script does not train a model, does not start Stage 10, and does not expand to full 68,298 rows."
        ),
        "inputs": {
            "v6_candidate_rows": rel(args.rows),
            "v6_visibility_guided_probe_audit": rel(args.v6_audit),
        },
        "outputs": {"inspection": rel(args.output)},
        "rows_joined": len(rows),
        "label_counts": dict(Counter(label(row) for row in rows)),
        "fixed_gate_summary": {
            "accepted_rows": len(accepted),
            "label_counts": dict(Counter(label(row) for row in accepted)),
            "accepted_beneficial_reference": beneficial_reference,
            "accepted_contaminant_summary": summarize_group(accepted_contaminants, args),
        },
        "rank_summary": {
            "top20_label_sequence": [
                {
                    "rank": index,
                    "label": label(row),
                    "candidate_id": row.get("candidate_id"),
                    "score": round_float(score(row)),
                    "fixed_gate_accept": bool(row.get("v6_fixed_safe_multicam_gate_accept")),
                }
                for index, row in enumerate(ranked[:20], start=1)
            ],
            "first_harmful_rank": (v6_audit.get("rank_summary") or {}).get("first_harmful_rank"),
            "beneficial_before_first_harmful": (v6_audit.get("rank_summary") or {}).get(
                "beneficial_before_first_harmful"
            ),
        },
        "contamination_rows": contamination_cards,
        "diagnostic_flag_counts": dict(flag_counts),
        "main_diagnosis": {
            "fixed_gate_contaminants": len(fixed_contaminants),
            "fixed_gate_single_camera_like_contaminants": single_camera_fixed,
            "fixed_gate_multicamera_positive_like_contaminants": multicam_fixed,
            "single_camera_false_positive_is_primary": bool(single_camera_fixed >= max(1, len(fixed_contaminants) // 2 + 1)),
            "contamination_is_not_explained_by_camera_count_only": bool(multicam_fixed >= 2),
            "requires_density_and_veto_followup": True,
        },
        "stage10_unblocked": False,
        "deepsets_started": False,
        "full_68298_started": False,
        "state_marker": "audit_stage9_v6_camera_agreement_density_and_camerawise_risk_veto_before_v6_1",
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(args.output, report)
    print(json.dumps({"ready": report["ready"], "fixed_gate": report["fixed_gate_summary"]["label_counts"]}, indent=2))
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
