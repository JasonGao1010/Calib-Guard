#!/usr/bin/env python3
"""Audit same-sample harmful-vs-beneficial ordering for local pair evidence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / "outputs" / "target_semantic_temporal_evidence_smoke.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "local_pair_conflict_pairwise_audit.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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


def score(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    return 0.0 if value is None else float(value)


def summarize_margins(margins: list[float]) -> dict[str, Any]:
    wins = sum(1 for value in margins if value > 0)
    ties = sum(1 for value in margins if value == 0)
    losses = sum(1 for value in margins if value < 0)
    total = max(1, len(margins))
    return {
        "pairs": len(margins),
        "beneficial_wins": wins,
        "ties": ties,
        "harmful_wins": losses,
        "pairwise_accuracy": round((wins + 0.5 * ties) / total, 6),
        "mean_beneficial_minus_harmful": round(mean(margins), 6) if margins else 0.0,
        "median_beneficial_minus_harmful": round(median(margins), 6) if margins else 0.0,
    }


def infer_next_action(evidence_path: Path) -> str:
    name = evidence_path.name
    if "ordinary_2048" in name:
        return "tune_semantic_temporal_fusion_after_ordinary_2048"
    if "target_semantic_temporal" in name:
        return "run_target_semantic_temporal_ordinary_2048"
    return "redesign_semantic_temporal_evidence_and_fusion"


def main() -> None:
    args = parse_args()
    labels = {
        str(row["candidate_id"]): str(row["semantic_effect_label"])
        for row in iter_jsonl(args.labels)
        if row.get("candidate_id") and row.get("semantic_effect_label")
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(args.evidence):
        effect = labels.get(str(row.get("candidate_id", "")))
        if effect not in {"harmful", "beneficial"}:
            continue
        merged = dict(row)
        merged["effect_for_pairwise_audit"] = effect
        grouped[str(row.get("sample_token") or "")].append(merged)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped_groups = 0
    for rows in grouped.values():
        harmful = [row for row in rows if row["effect_for_pairwise_audit"] == "harmful"]
        beneficial = [row for row in rows if row["effect_for_pairwise_audit"] == "beneficial"]
        if len(harmful) == 1 and len(beneficial) == 1:
            pairs.append((beneficial[0], harmful[0]))
        else:
            skipped_groups += 1

    profiles: dict[str, Callable[[dict[str, Any]], float]] = {
        "accept_score": lambda row: score(row, "accept_score"),
        "gain_score": lambda row: score(row, "gain_score"),
        "low_hazard_score": lambda row: -score(row, "hazard_score"),
        "low_reject_score": lambda row: -score(row, "reject_score"),
        "gain_minus_hazard": lambda row: score(row, "gain_score") - score(row, "hazard_score"),
        "trihead_margin_light_uncertainty": lambda row: score(row, "gain_score")
        - score(row, "hazard_score")
        - 0.25 * score(row, "uncertainty_score"),
        "low_hazard_gain_ratio": lambda row: score(row, "gain_score")
        / (1.0 + max(0.0, score(row, "hazard_score")) + max(0.0, score(row, "uncertainty_score"))),
    }
    pairwise = {
        name: summarize_margins([fn(beneficial) - fn(harmful) for beneficial, harmful in pairs])
        for name, fn in profiles.items()
    }
    result = {
        "schema_version": "calibguard.local_pair_conflict_pairwise_audit.v1",
        "ready": bool(pairs),
        "claim_boundary": "evaluation-only pairwise audit; effect labels are used only after evidence extraction",
        "evidence": rel(args.evidence),
        "labels": rel(args.labels),
        "pairs": len(pairs),
        "skipped_groups": skipped_groups,
        "pairwise_profiles": pairwise,
        "best_profile": max(pairwise.items(), key=lambda item: item[1]["pairwise_accuracy"])[0] if pairwise else None,
        "next_action": infer_next_action(args.evidence),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
