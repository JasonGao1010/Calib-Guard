#!/usr/bin/env python3
"""Audit pre-stage-10 evidence failure modes before decision tuning."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / "outputs" / "target_semantic_temporal_evidence_ordinary_2048.jsonl"
DEFAULT_TARGETS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "pre_stage10_evidence_failure_audit.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--accept-fraction", type=float, default=0.05)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def load_targets(path: Path) -> dict[str, str]:
    targets: dict[str, str] = {}
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        label = row.get("semantic_effect_label")
        if candidate_id and label:
            targets[candidate_id] = str(label)
    return targets


def score(row: dict[str, Any], name: str) -> float:
    value = row.get(name)
    return float(value) if value is not None else 0.0


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def max_token_value(row: dict[str, Any], name: str) -> float:
    values = [float(token.get(name, 0.0)) for token in row.get("top_local_tokens", [])]
    return max(values) if values else 0.0


def token_anomalies(row: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in row.get("top_local_tokens", []):
        enter = float(token.get("enter_ratio", 0.0))
        exit_ = float(token.get("exit_ratio", 0.0))
        current_count = int(token.get("current_count", 0))
        candidate_count = int(token.get("candidate_count", 0))
        shared_count = int(token.get("shared_count", 0))
        transition_count = int(token.get("transition_count", 0))
        enter_magnitude = float(token.get("enter_magnitude", enter))
        exit_magnitude = float(token.get("exit_magnitude", exit_))
        if enter > 1.0 or exit_ > 1.0:
            counts["ratio_above_one"] += 1
        if enter_magnitude > 1.0 or exit_magnitude > 1.0:
            counts["magnitude_above_one"] += 1
        if shared_count == 0 and current_count + candidate_count > 0:
            counts["no_shared_support"] += 1
        if transition_count and max(enter, exit_) > 0.8:
            counts["mostly_crossing"] += 1
    return counts


def row_features(row: dict[str, Any]) -> dict[str, Any]:
    temporal = row.get("token_summary", {}).get("temporal", {})
    frame_summaries = row.get("token_summary", {}).get("frame_summaries", [])
    anomalies = token_anomalies(row)
    return {
        "candidate_id": row.get("candidate_id"),
        "sample_token": row.get("sample_token"),
        "label": row.get("semantic_effect_label"),
        "decision": row.get("decision"),
        "gain": score(row, "gain_score"),
        "hazard": score(row, "hazard_score"),
        "uncertainty": score(row, "uncertainty_score"),
        "accept": score(row, "accept_score"),
        "reject": score(row, "reject_score"),
        "gain_minus_hazard": round(score(row, "gain_score") - score(row, "hazard_score"), 6),
        "token_count": int(row.get("token_count", 0)),
        "gain_stability": float(temporal.get("gain_stability", 0.0)),
        "hazard_stability": float(temporal.get("hazard_stability", 0.0)),
        "margin_std": float(temporal.get("margin_std", 0.0)),
        "target_region_coverage_mean": mean([float(item.get("target_region_coverage", 0.0)) for item in frame_summaries]),
        "target_relevance_mean": mean([float(item.get("target_relevance_mean", 0.0)) for item in frame_summaries]),
        "max_enter_ratio": round(max_token_value(row, "enter_ratio"), 6),
        "max_exit_ratio": round(max_token_value(row, "exit_ratio"), 6),
        "max_enter_magnitude": round(max_token_value(row, "enter_magnitude"), 6),
        "max_exit_magnitude": round(max_token_value(row, "exit_magnitude"), 6),
        "max_shift_p90": round(max_token_value(row, "shift_p90_px"), 6),
        "token_anomalies": dict(anomalies),
    }


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "gain_mean": mean([score(row, "gain_score") for row in rows]),
        "hazard_mean": mean([score(row, "hazard_score") for row in rows]),
        "uncertainty_mean": mean([score(row, "uncertainty_score") for row in rows]),
        "accept_mean": mean([score(row, "accept_score") for row in rows]),
        "target_region_coverage_mean": mean(
            [
                mean([float(item.get("target_region_coverage", 0.0)) for item in row.get("token_summary", {}).get("frame_summaries", [])])
                for row in rows
            ]
        ),
        "max_enter_ratio_mean": mean([max_token_value(row, "enter_ratio") for row in rows]),
        "ratio_above_one_rows": sum(1 for row in rows if token_anomalies(row).get("ratio_above_one", 0) > 0),
        "magnitude_above_one_rows": sum(1 for row in rows if token_anomalies(row).get("magnitude_above_one", 0) > 0),
        "no_shared_support_rows": sum(1 for row in rows if token_anomalies(row).get("no_shared_support", 0) > 0),
    }


def main() -> None:
    args = parse_args()
    targets = load_targets(args.targets)
    rows: list[dict[str, Any]] = []
    missing = 0
    for row in iter_jsonl(args.evidence):
        label = targets.get(str(row.get("candidate_id") or ""))
        if not label:
            missing += 1
            continue
        merged = dict(row)
        merged["semantic_effect_label"] = label
        rows.append(merged)

    totals = Counter(row["semantic_effect_label"] for row in rows)
    accept_count = max(1, int(round(len(rows) * args.accept_fraction)))
    accepted = sorted(rows, key=lambda row: score(row, "accept_score"), reverse=True)[:accept_count]
    missed_beneficial = [row for row in rows if row["semantic_effect_label"] == "beneficial" and row not in accepted]
    accepted_harmful = [row for row in accepted if row["semantic_effect_label"] == "harmful"]
    accepted_no_effect = [row for row in accepted if row["semantic_effect_label"] == "no_risk_change"]

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[row["semantic_effect_label"]].append(row)

    result = {
        "schema_version": "calibguard.pre_stage10_evidence_failure_audit.v1",
        "ready": bool(rows) and missing == 0,
        "claim_boundary": "evaluation-only diagnosis; labels are used after pre-writeback evidence extraction",
        "evidence": rel(args.evidence),
        "targets": rel(args.targets),
        "rows_joined": len(rows),
        "missing_target_rows": missing,
        "accept_fraction": args.accept_fraction,
        "accepted_rows": len(accepted),
        "semantic_effect_counts": dict(totals),
        "by_label_summary": {label: summarize_group(group_rows) for label, group_rows in sorted(buckets.items())},
        "failure_sets": {
            "accepted_harmful": {
                "rows": len(accepted_harmful),
                "examples": [row_features(row) for row in sorted(accepted_harmful, key=lambda item: score(item, "accept_score"), reverse=True)[:12]],
            },
            "missed_beneficial": {
                "rows": len(missed_beneficial),
                "examples": [row_features(row) for row in sorted(missed_beneficial, key=lambda item: score(item, "accept_score"))[:12]],
            },
            "accepted_no_risk_change": {
                "rows": len(accepted_no_effect),
                "examples": [row_features(row) for row in sorted(accepted_no_effect, key=lambda item: score(item, "accept_score"), reverse=True)[:12]],
            },
        },
        "diagnosis": {
            "ratio_normalization_warning": any(token_anomalies(row).get("ratio_above_one", 0) for row in rows),
            "relative_magnitude_above_one_present": any(token_anomalies(row).get("magnitude_above_one", 0) for row in rows),
            "low_support_common": sum(1 for row in rows if token_anomalies(row).get("no_shared_support", 0) > 0),
            "recommended_next_action": "use_bounded_ratios_for_explanation_and_relative_magnitudes_for_evidence_strength",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "accepted_harmful": len(accepted_harmful),
                "missed_beneficial": len(missed_beneficial),
                "ratio_normalization_warning": result["diagnosis"]["ratio_normalization_warning"],
                "output": rel(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
