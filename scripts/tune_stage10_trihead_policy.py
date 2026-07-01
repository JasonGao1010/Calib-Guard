#!/usr/bin/env python3
"""Tune a Stage 10 policy on frozen Stage 9 v2 evidence.

The evidence file is pre-writeback only. Evaluation labels are joined here only
after evidence extraction to choose and audit an operating point.
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard/nuscenes")
DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_SMOKE_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage10_policy_from_stage9_v2_tuning.json"
DEFAULT_DECISIONS = ROOT / "outputs" / "stage10_policy_from_stage9_v2_decisions_ordinary_2048.jsonl"

DEFAULT_ACCEPT_FRACTIONS = [0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
REJECT_HAZARD_MIN = 0.50
REJECT_HAZARD_MARGIN = 1.30
POLICY_MODES = ["row", "sample_top"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--smoke-evidence", type=Path, default=DEFAULT_SMOKE_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--dataroot", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument("--accept-fraction", type=float, action="append", default=None)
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


def load_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_fold(value: str, folds: int = 5) -> str:
    return f"fold_{zlib.crc32(value.encode('utf-8')) % folds}"


def load_sample_context(dataroot: Path) -> dict[str, dict[str, str]]:
    trainval = dataroot / "v1.0-trainval"
    sample_path = trainval / "sample.json"
    scene_path = trainval / "scene.json"
    log_path = trainval / "log.json"
    if not (sample_path.exists() and scene_path.exists() and log_path.exists()):
        return {}

    samples = {str(row["token"]): row for row in load_json(sample_path)}
    scenes = {str(row["token"]): row for row in load_json(scene_path)}
    logs = {str(row["token"]): row for row in load_json(log_path)}
    context: dict[str, dict[str, str]] = {}
    for token, sample in samples.items():
        scene = scenes.get(str(sample.get("scene_token")), {})
        log = logs.get(str(scene.get("log_token")), {})
        scene_name = str(scene.get("name") or sample.get("scene_token") or "unknown_scene")
        log_name = str(log.get("logfile") or scene.get("log_token") or "unknown_log")
        location = str(log.get("location") or "unknown_location")
        context[token] = {
            "scene_name": scene_name,
            "log_name": log_name,
            "location": location,
            "scene_fold": stable_fold(scene_name),
            "log_fold": stable_fold(log_name),
        }
    return context


def score(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    return float(value) if value is not None else 0.0


def accept_score(row: dict[str, Any]) -> float:
    return score(row, "accept_score")


def gain_minus_hazard(row: dict[str, Any]) -> float:
    return score(row, "gain_score") - score(row, "hazard_score")


def trihead_margin_light_uncertainty(row: dict[str, Any]) -> float:
    return score(row, "gain_score") - score(row, "hazard_score") - 0.25 * score(row, "uncertainty_score")


def trihead_margin_medium_uncertainty(row: dict[str, Any]) -> float:
    return score(row, "gain_score") - score(row, "hazard_score") - 0.50 * score(row, "uncertainty_score")


def safety_first_margin(row: dict[str, Any]) -> float:
    return score(row, "gain_score") - 1.25 * score(row, "hazard_score") - 0.35 * score(row, "uncertainty_score")


def low_hazard_gain_ratio(row: dict[str, Any]) -> float:
    return score(row, "gain_score") / (
        1.0 + max(0.0, score(row, "hazard_score")) + max(0.0, score(row, "uncertainty_score"))
    )


PROFILE_FNS: dict[str, Callable[[dict[str, Any]], float]] = {
    "accept_score": accept_score,
    "gain_minus_hazard": gain_minus_hazard,
    "trihead_margin_light_uncertainty": trihead_margin_light_uncertainty,
    "trihead_margin_medium_uncertainty": trihead_margin_medium_uncertainty,
    "safety_first_margin": safety_first_margin,
    "low_hazard_gain_ratio": low_hazard_gain_ratio,
}


def load_labeled_rows(evidence: Path, labels: Path, dataroot: Path) -> tuple[list[dict[str, Any]], int]:
    targets = {
        str(row.get("candidate_id")): str(row.get("semantic_effect_label"))
        for row in iter_jsonl(labels)
        if row.get("candidate_id") and row.get("semantic_effect_label")
    }
    context = load_sample_context(dataroot)
    rows: list[dict[str, Any]] = []
    missing = 0
    for row in iter_jsonl(evidence):
        label = targets.get(str(row.get("candidate_id") or ""))
        if not label:
            missing += 1
            continue
        merged = dict(row)
        merged["semantic_effect_label"] = label
        merged.update(context.get(str(row.get("sample_token") or ""), {}))
        rows.append(merged)
    return rows, missing


def load_label_map(labels: Path) -> dict[str, str]:
    return {
        str(row.get("candidate_id")): str(row.get("semantic_effect_label"))
        for row in iter_jsonl(labels)
        if row.get("candidate_id") and row.get("semantic_effect_label")
    }


def keep_count(row_count: int, fraction: float) -> int:
    return max(1, int(round(row_count * fraction)))


def candidate_pool(rows: list[dict[str, Any]], profile: str, mode: str) -> list[dict[str, Any]]:
    if mode == "row":
        return list(rows)
    if mode == "sample_top":
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get("sample_token") or "")].append(row)
        top_rows: list[dict[str, Any]] = []
        for group_rows in grouped.values():
            top_rows.append(max(group_rows, key=PROFILE_FNS[profile]))
        return top_rows
    raise KeyError(f"unknown policy mode: {mode}")


def threshold_for_fraction(rows: list[dict[str, Any]], profile: str, fraction: float, mode: str) -> float:
    pool = candidate_pool(rows, profile, mode)
    ranked_scores = sorted((PROFILE_FNS[profile](row) for row in pool), reverse=True)
    if not ranked_scores:
        return 0.0
    index = min(len(ranked_scores) - 1, keep_count(len(rows), fraction) - 1)
    return round(float(ranked_scores[index]), 12)


def accepted_by_threshold(rows: list[dict[str, Any]], profile: str, threshold: float, mode: str) -> list[dict[str, Any]]:
    return [
        row
        for row in candidate_pool(rows, profile, mode)
        if PROFILE_FNS[profile](row) >= threshold
    ]


def accepted_by_fraction(
    rows: list[dict[str, Any]],
    profile: str,
    fraction: float,
    mode: str,
) -> tuple[list[dict[str, Any]], float]:
    threshold = threshold_for_fraction(rows, profile, fraction, mode)
    ranked = sorted(candidate_pool(rows, profile, mode), key=PROFILE_FNS[profile], reverse=True)
    accepted = ranked[: keep_count(len(rows), fraction)]
    return accepted, threshold


def summarize_acceptance(accepted: list[dict[str, Any]], totals: Counter[str], row_count: int) -> dict[str, Any]:
    counts = Counter(row["semantic_effect_label"] for row in accepted)
    harmful = counts.get("harmful", 0)
    beneficial = counts.get("beneficial", 0)
    total_harmful = totals.get("harmful", 0)
    total_beneficial = totals.get("beneficial", 0)
    accepted_rows = len(accepted)
    return {
        "accepted_rows": accepted_rows,
        "accepted_fraction_observed": round(accepted_rows / max(1, row_count), 6),
        "accepted_effect_counts": dict(counts),
        "harmful_accept_count": harmful,
        "beneficial_accept_count": beneficial,
        "harmful_accept_rate": round(harmful / max(1, total_harmful), 6),
        "accepted_harmful_share": round(harmful / max(1, accepted_rows), 6),
        "beneficial_retention": round(beneficial / max(1, total_beneficial), 6),
        "accepted_beneficial_share": round(beneficial / max(1, accepted_rows), 6),
        "defer_or_reject_fraction": round(1.0 - accepted_rows / max(1, row_count), 6),
    }


def candidate_summary(rows: list[dict[str, Any]], profile: str, fraction: float, mode: str) -> dict[str, Any]:
    totals = Counter(row["semantic_effect_label"] for row in rows)
    accepted, threshold = accepted_by_fraction(rows, profile, fraction, mode)
    return {
        "profile": profile,
        "policy_mode": mode,
        "target_accept_fraction": fraction,
        "threshold": threshold,
        "candidate_pool_rows": len(candidate_pool(rows, profile, mode)),
        **summarize_acceptance(accepted, totals, len(rows)),
    }


def grouped_summary(
    rows: list[dict[str, Any]],
    group_field: str,
    profile: str,
    threshold: float,
    mode: str,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_field) or "unknown")].append(row)

    groups: dict[str, Any] = {}
    for group, group_rows in sorted(grouped.items()):
        totals = Counter(row["semantic_effect_label"] for row in group_rows)
        accepted = accepted_by_threshold(group_rows, profile, threshold, mode)
        groups[group] = {
            "rows": len(group_rows),
            "semantic_effect_counts": dict(totals),
            "candidate_pool_rows": len(candidate_pool(group_rows, profile, mode)),
            **summarize_acceptance(accepted, totals, len(group_rows)),
        }
    return groups


def summarize_pairwise_margins(margins: list[float]) -> dict[str, Any]:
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
    }


def hard_pair_smoke_summary(smoke_evidence: Path, labels: Path) -> dict[str, Any]:
    if not smoke_evidence.exists():
        return {"ready": False, "reason": "missing_smoke_evidence", "evidence": rel(smoke_evidence)}

    label_map = load_label_map(labels)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(smoke_evidence):
        label = label_map.get(str(row.get("candidate_id") or ""))
        if label not in {"harmful", "beneficial"}:
            continue
        merged = dict(row)
        merged["semantic_effect_label"] = label
        grouped[str(row.get("sample_token") or "")].append(merged)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped_groups = 0
    for group_rows in grouped.values():
        harmful = [row for row in group_rows if row["semantic_effect_label"] == "harmful"]
        beneficial = [row for row in group_rows if row["semantic_effect_label"] == "beneficial"]
        if len(harmful) == 1 and len(beneficial) == 1:
            pairs.append((beneficial[0], harmful[0]))
        else:
            skipped_groups += 1

    profiles = {
        name: summarize_pairwise_margins([fn(beneficial) - fn(harmful) for beneficial, harmful in pairs])
        for name, fn in PROFILE_FNS.items()
    }
    best_profile = max(profiles.items(), key=lambda item: item[1]["pairwise_accuracy"])[0] if profiles else None
    return {
        "ready": bool(pairs),
        "claim_boundary": "evaluation-only hard-pair audit after frozen evidence extraction",
        "evidence": rel(smoke_evidence),
        "pairs": len(pairs),
        "skipped_groups": skipped_groups,
        "pairwise_profiles": profiles,
        "best_profile": best_profile,
    }


def cross_validated_thresholds(
    rows: list[dict[str, Any]],
    group_field: str,
    profile: str,
    fraction: float,
    mode: str,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_field) or "unknown")].append(row)

    folds: dict[str, Any] = {}
    total_harmful_accepted = 0
    total_beneficial_accepted = 0
    total_accepted = 0
    for group, test_rows in sorted(grouped.items()):
        train_rows = [row for row in rows if str(row.get(group_field) or "unknown") != group]
        threshold = threshold_for_fraction(train_rows, profile, fraction, mode)
        accepted = accepted_by_threshold(test_rows, profile, threshold, mode)
        totals = Counter(row["semantic_effect_label"] for row in test_rows)
        summary = summarize_acceptance(accepted, totals, len(test_rows))
        total_harmful_accepted += int(summary["harmful_accept_count"])
        total_beneficial_accepted += int(summary["beneficial_accept_count"])
        total_accepted += int(summary["accepted_rows"])
        folds[group] = {
            "threshold_from_other_folds": threshold,
            "rows": len(test_rows),
            "candidate_pool_rows": len(candidate_pool(test_rows, profile, mode)),
            "semantic_effect_counts": dict(totals),
            "small_positive_support_warning": totals.get("harmful", 0) < 3 or totals.get("beneficial", 0) < 3,
            **summary,
        }

    return {
        "folds": folds,
        "total_accepted_rows": total_accepted,
        "total_harmful_accept_count": total_harmful_accepted,
        "total_beneficial_accept_count": total_beneficial_accepted,
    }


def reject_rule(row: dict[str, Any]) -> bool:
    gain = score(row, "gain_score")
    hazard = score(row, "hazard_score")
    return hazard >= REJECT_HAZARD_MIN and hazard >= gain * REJECT_HAZARD_MARGIN


def build_decisions(rows: list[dict[str, Any]], profile: str, threshold: float, mode: str) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    accepted_ids = {
        str(row.get("candidate_id") or "")
        for row in accepted_by_threshold(rows, profile, threshold, mode)
    }
    for row in rows:
        policy_score = round(float(PROFILE_FNS[profile](row)), 6)
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in accepted_ids:
            decision = "accept"
            reason = "stage10_profile_above_accept_threshold"
        elif reject_rule(row):
            decision = "reject"
            reason = "hazard_dominates_gain"
        elif mode == "sample_top" and policy_score >= threshold:
            decision = "defer"
            reason = "another_same_sample_candidate_ranked_higher"
        else:
            decision = "defer"
            reason = "stage10_evidence_not_confident_enough"
        decisions.append(
            {
                "candidate_id": row.get("candidate_id"),
                "sample_token": row.get("sample_token"),
                "split": row.get("split"),
                "evidence_version": row.get("evidence_version"),
                "policy_version": "stage10_policy_from_stage9_v2.v1",
                "decision": decision,
                "decision_reason": reason,
                "semantic_effect_label": row.get("semantic_effect_label"),
                "profile": profile,
                "policy_mode": mode,
                "policy_score": policy_score,
                "accept_threshold": threshold,
                "gain_score": row.get("gain_score"),
                "hazard_score": row.get("hazard_score"),
                "uncertainty_score": row.get("uncertainty_score"),
            }
        )
    return decisions


def decision_effect_mix(rows: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    labels = {str(row.get("candidate_id")): str(row.get("semantic_effect_label")) for row in rows}
    mix: dict[str, Counter[str]] = defaultdict(Counter)
    for decision in decisions:
        label = labels.get(str(decision.get("candidate_id")), "unknown")
        mix[str(decision.get("decision"))][label] += 1
    return {name: dict(counts) for name, counts in sorted(mix.items())}


def decision_rates(rows: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    totals = Counter(row["semantic_effect_label"] for row in rows)
    labels = {str(row.get("candidate_id")): str(row.get("semantic_effect_label")) for row in rows}
    by_decision: dict[str, list[str]] = defaultdict(list)
    for decision in decisions:
        by_decision[str(decision.get("decision"))].append(labels.get(str(decision.get("candidate_id")), "unknown"))
    accepted = [{"semantic_effect_label": label} for label in by_decision.get("accept", [])]
    rejected = Counter(by_decision.get("reject", []))
    return {
        "accept": summarize_acceptance(accepted, totals, len(rows)),
        "reject_effect_counts": dict(rejected),
        "harmful_reject_rate": round(rejected.get("harmful", 0) / max(1, totals.get("harmful", 0)), 6),
        "beneficial_reject_rate": round(rejected.get("beneficial", 0) / max(1, totals.get("beneficial", 0)), 6),
        "defer_rate": round(len(by_decision.get("defer", [])) / max(1, len(rows)), 6),
    }


def choose_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    def key(candidate: dict[str, Any]) -> tuple[int, int, int, float, float, float, int]:
        return (
            int(candidate["harmful_accept_count"]),
            int(candidate["scene_fold_cv"]["total_harmful_accept_count"]),
            int(candidate["log_fold_cv"]["total_harmful_accept_count"]),
            -float(candidate["beneficial_retention"]),
            -float(candidate["target_accept_fraction"]),
            -float(candidate["accepted_rows"]),
            0 if candidate["policy_mode"] == "sample_top" else 1,
        )

    return sorted(candidates, key=key)[0]


def main() -> None:
    args = parse_args()
    fractions = args.accept_fraction or DEFAULT_ACCEPT_FRACTIONS
    rows, missing = load_labeled_rows(args.evidence, args.labels, args.dataroot)
    totals = Counter(row["semantic_effect_label"] for row in rows)
    hard_pair = hard_pair_smoke_summary(args.smoke_evidence, args.labels)

    candidates: list[dict[str, Any]] = []
    for profile in PROFILE_FNS:
        for mode in POLICY_MODES:
            for fraction in fractions:
                summary = candidate_summary(rows, profile, fraction, mode)
                summary["scene_fold_cv"] = cross_validated_thresholds(rows, "scene_fold", profile, fraction, mode)
                summary["log_fold_cv"] = cross_validated_thresholds(rows, "log_fold", profile, fraction, mode)
                candidates.append(summary)

    selected = choose_candidate(candidates) if candidates else {}
    selected_profile = str(selected.get("profile") or "trihead_margin_light_uncertainty")
    selected_mode = str(selected.get("policy_mode") or "row")
    selected_threshold = float(selected.get("threshold") or 0.0)
    decisions = build_decisions(rows, selected_profile, selected_threshold, selected_mode)

    args.decisions.parent.mkdir(parents=True, exist_ok=True)
    with args.decisions.open("w", encoding="utf-8") as handle:
        for row in decisions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    selected_details = dict(selected)
    selected_details["location_groups_at_global_threshold"] = grouped_summary(
        rows, "location", selected_profile, selected_threshold, selected_mode
    )
    selected_details["scene_fold_groups_at_global_threshold"] = grouped_summary(
        rows, "scene_fold", selected_profile, selected_threshold, selected_mode
    )
    selected_details["log_fold_groups_at_global_threshold"] = grouped_summary(
        rows, "log_fold", selected_profile, selected_threshold, selected_mode
    )
    selected_details["decision_file"] = rel(args.decisions)
    selected_details["decision_effect_mix"] = decision_effect_mix(rows, decisions)
    selected_details["decision_rates"] = decision_rates(rows, decisions)
    selected_details["hard_pair_smoke"] = (
        hard_pair.get("pairwise_profiles", {}).get(selected_profile, {}) if hard_pair.get("ready") else {}
    )

    result = {
        "schema_version": "calibguard.stage10_policy_from_stage9_v2_tuning.v1",
        "ready": bool(rows) and missing == 0 and bool(selected),
        "claim_boundary": "stage-10 policy tuning audit; effect labels are used only after frozen pre-writeback evidence extraction",
        "evidence": rel(args.evidence),
        "labels": rel(args.labels),
        "smoke_evidence": rel(args.smoke_evidence),
        "rows_joined": len(rows),
        "missing_label_rows": missing,
        "semantic_effect_counts": dict(totals),
        "candidate_count": len(candidates),
        "reject_rule": {
            "hazard_min": REJECT_HAZARD_MIN,
            "hazard_margin_over_gain": REJECT_HAZARD_MARGIN,
            "role": "reject only after an item fails the accept threshold",
        },
        "selection_rule": (
            "minimize accepted harmful rows first, then cross-fold harmful rows, "
            "then maximize beneficial retention and accepted fraction"
        ),
        "selected_policy": selected_details,
        "hard_pair_smoke": hard_pair,
        "all_candidates": candidates,
        "state_marker": "run_stage11_hard_pair_and_stage12_ordinary_policy_validation",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_joined": len(rows),
                "selected_profile": selected_profile,
                "selected_policy_mode": selected_mode,
                "selected_accept_fraction": selected.get("target_accept_fraction"),
                "selected_threshold": selected_threshold,
                "selected_accept": selected_details["decision_rates"]["accept"],
                "decision_file": rel(args.decisions),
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
