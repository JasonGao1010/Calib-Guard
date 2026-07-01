#!/usr/bin/env python3
"""Audit local paired CalibGuard evidence with evaluation-only effect targets."""

from __future__ import annotations

import argparse
import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard/nuscenes")
DEFAULT_EVIDENCE = ROOT / "outputs" / "local_pair_evidence.jsonl"
DEFAULT_TARGETS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "local_pair_safety_gate_audit.json"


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
    parser.add_argument("--dataroot", type=Path, default=DATA_ROOT)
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


def load_targets(path: Path) -> dict[str, str]:
    targets: dict[str, str] = {}
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id", ""))
        effect = row.get("semantic_effect_label")
        if candidate_id and effect:
            targets[candidate_id] = str(effect)
    return targets


def load_sample_context(dataroot: Path) -> dict[str, dict[str, str]]:
    trainval = dataroot / "v1.0-trainval"
    sample_path = trainval / "sample.json"
    scene_path = trainval / "scene.json"
    log_path = trainval / "log.json"
    if not (sample_path.exists() and scene_path.exists() and log_path.exists()):
        return {}

    samples = {row["token"]: row for row in json.loads(sample_path.read_text(encoding="utf-8"))}
    scenes = {row["token"]: row for row in json.loads(scene_path.read_text(encoding="utf-8"))}
    logs = {row["token"]: row for row in json.loads(log_path.read_text(encoding="utf-8"))}
    context: dict[str, dict[str, str]] = {}
    for token, sample in samples.items():
        scene = scenes.get(sample.get("scene_token"), {})
        log = logs.get(scene.get("log_token"), {})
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


def stable_fold(value: str, folds: int = 5) -> str:
    return f"fold_{zlib.crc32(value.encode('utf-8')) % folds}"


def score(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    if value is None:
        return 0.0
    return float(value)


def fusion_score(row: dict[str, Any], profile: str) -> float:
    gain = score(row, "gain_score")
    hazard = score(row, "hazard_score")
    uncertainty = score(row, "uncertainty_score")
    if profile == "v1_accept_score":
        return score(row, "accept_score")
    if profile == "gain_only":
        return gain
    if profile == "trihead_margin_light_uncertainty":
        return gain - hazard - 0.25 * uncertainty
    if profile == "hazard_guarded_gain":
        return gain - max(0.0, hazard - gain) - 0.25 * uncertainty
    if profile == "low_hazard_gain_ratio":
        return gain / (1.0 + max(0.0, hazard) + max(0.0, uncertainty))
    raise KeyError(f"unknown fusion profile: {profile}")


FUSION_PROFILES = [
    "v1_accept_score",
    "gain_only",
    "trihead_margin_light_uncertainty",
    "hazard_guarded_gain",
    "low_hazard_gain_ratio",
]


def infer_state_marker(evidence_path: Path, rows_joined: int) -> str:
    name = evidence_path.name
    if rows_joined >= 16000:
        return "redesign_local_pair_evidence_and_fusion"
    if "10sweep" in name and rows_joined >= 2000:
        return "redesign_local_pair_evidence_and_fusion"
    if rows_joined >= 4096:
        return "scale_local_pair_evidence_to_scene_log_splits"
    return "scale_local_pair_evidence"


def auc(rows: list[dict[str, Any]], positive: str, field: str, *, higher_is_positive: bool = True) -> float | None:
    pairs = []
    for row in rows:
        value = score(row, field)
        if not higher_is_positive:
            value = -value
        pairs.append((value, row["semantic_effect_label"] == positive))
    positives = sum(1 for _, is_positive in pairs if is_positive)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (rank + rank + (j - i) - 1) / 2.0
        rank_sum += avg_rank * sum(1 for _, is_positive in pairs[i:j] if is_positive)
        rank += j - i
        i = j
    return round((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives), 6)


def average_precision(rows: list[dict[str, Any]], positive: str, field: str, *, higher_is_positive: bool = True) -> float | None:
    ranked = []
    for row in rows:
        value = score(row, field)
        if not higher_is_positive:
            value = -value
        ranked.append((value, row["semantic_effect_label"] == positive))
    ranked.sort(key=lambda item: item[0], reverse=True)
    positives = sum(1 for _, is_positive in ranked if is_positive)
    if positives == 0:
        return None
    hit = 0
    precision_sum = 0.0
    for index, (_, is_positive) in enumerate(ranked, start=1):
        if is_positive:
            hit += 1
            precision_sum += hit / index
    return round(precision_sum / positives, 6)


def auc_by_values(values: list[tuple[float, bool]], *, higher_is_positive: bool = True) -> float | None:
    pairs = [(value if higher_is_positive else -value, label) for value, label in values]
    positives = sum(1 for _, is_positive in pairs if is_positive)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (rank + rank + (j - i) - 1) / 2.0
        rank_sum += avg_rank * sum(1 for _, is_positive in pairs[i:j] if is_positive)
        rank += j - i
        i = j
    return round((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives), 6)


def average_precision_by_values(values: list[tuple[float, bool]], *, higher_is_positive: bool = True) -> float | None:
    ranked = [(value if higher_is_positive else -value, label) for value, label in values]
    ranked.sort(key=lambda item: item[0], reverse=True)
    positives = sum(1 for _, is_positive in ranked if is_positive)
    if positives == 0:
        return None
    hit = 0
    precision_sum = 0.0
    for index, (_, is_positive) in enumerate(ranked, start=1):
        if is_positive:
            hit += 1
            precision_sum += hit / index
    return round(precision_sum / positives, 6)


def summarize(rows: list[dict[str, Any]], totals: Counter[str]) -> dict[str, Any]:
    counts = Counter(row["semantic_effect_label"] for row in rows)
    accepted = len(rows)
    harmful_accepted = counts.get("harmful", 0)
    total_harmful = totals.get("harmful", 0)
    return {
        "accepted_rows": accepted,
        "accepted_effect_counts": dict(counts),
        "harmful_accept_rate": round(harmful_accepted / max(1, total_harmful), 6),
        "accepted_harmful_share": round(harmful_accepted / max(1, accepted), 6),
        "beneficial_retention": round(counts.get("beneficial", 0) / max(1, totals.get("beneficial", 0)), 6),
        "harmful_retention": round(harmful_accepted / max(1, total_harmful), 6),
    }


def acceptance_curve_for_profile(
    rows: list[dict[str, Any]],
    totals: Counter[str],
    profile: str,
    fractions: list[float],
) -> list[dict[str, Any]]:
    ranked = sorted(rows, key=lambda row: fusion_score(row, profile), reverse=True)
    curve = []
    for fraction in fractions:
        keep = max(1, int(round(len(ranked) * fraction)))
        curve.append({"accept_fraction": fraction, **summarize(ranked[:keep], totals)})
    return curve


def split_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_split[str(row.get("split") or "unknown")][row["semantic_effect_label"]] += 1
    return {split: dict(counts) for split, counts in sorted(by_split.items())}


def decision_mix(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    mix: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        mix[str(row.get("decision") or "unknown")][row["semantic_effect_label"]] += 1
    return {decision: dict(counts) for decision, counts in sorted(mix.items())}


def profile_ranking(rows: list[dict[str, Any]], profile: str) -> dict[str, Any]:
    beneficial = [(fusion_score(row, profile), row["semantic_effect_label"] == "beneficial") for row in rows]
    harmful_low = [(fusion_score(row, profile), row["semantic_effect_label"] == "harmful") for row in rows]
    return {
        "beneficial_by_profile": {
            "auc": auc_by_values(beneficial, higher_is_positive=True),
            "auprc": average_precision_by_values(beneficial, higher_is_positive=True),
        },
        "harmful_by_low_profile": {
            "auc": auc_by_values(harmful_low, higher_is_positive=False),
            "auprc": average_precision_by_values(harmful_low, higher_is_positive=False),
        },
    }


def grouped_profile_stability(
    rows: list[dict[str, Any]],
    group_field: str,
    profile: str,
    fractions: list[float],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_field) or "unknown")].append(row)

    groups: dict[str, Any] = {}
    for group, group_rows in sorted(grouped.items()):
        totals = Counter(row["semantic_effect_label"] for row in group_rows)
        groups[group] = {
            "rows": len(group_rows),
            "semantic_effect_counts": dict(totals),
            "ranking": profile_ranking(group_rows, profile),
            "acceptance_curve": acceptance_curve_for_profile(group_rows, totals, profile, fractions),
        }
    return groups


def main() -> None:
    args = parse_args()
    fractions = args.accept_fraction or [0.05, 0.1, 0.25, 0.5, 0.75]
    targets = load_targets(args.targets)
    sample_context = load_sample_context(args.dataroot)
    rows: list[dict[str, Any]] = []
    missing = 0
    for row in iter_jsonl(args.evidence):
        effect = targets.get(str(row.get("candidate_id", "")))
        if not effect:
            missing += 1
            continue
        merged = dict(row)
        merged["semantic_effect_label"] = effect
        context = sample_context.get(str(row.get("sample_token") or ""), {})
        merged.update(context)
        rows.append(merged)

    totals = Counter(row["semantic_effect_label"] for row in rows)
    acceptance = acceptance_curve_for_profile(rows, totals, "v1_accept_score", fractions)

    ranking = {
        "harmful_by_hazard": {
            "auc": auc(rows, "harmful", "hazard_score", higher_is_positive=True),
            "auprc": average_precision(rows, "harmful", "hazard_score", higher_is_positive=True),
        },
        "harmful_by_reject_score": {
            "auc": auc(rows, "harmful", "reject_score", higher_is_positive=True),
            "auprc": average_precision(rows, "harmful", "reject_score", higher_is_positive=True),
        },
        "harmful_by_low_accept_score": {
            "auc": auc(rows, "harmful", "accept_score", higher_is_positive=False),
            "auprc": average_precision(rows, "harmful", "accept_score", higher_is_positive=False),
        },
        "beneficial_by_gain": {
            "auc": auc(rows, "beneficial", "gain_score", higher_is_positive=True),
            "auprc": average_precision(rows, "beneficial", "gain_score", higher_is_positive=True),
        },
        "beneficial_by_accept_score": {
            "auc": auc(rows, "beneficial", "accept_score", higher_is_positive=True),
            "auprc": average_precision(rows, "beneficial", "accept_score", higher_is_positive=True),
        },
    }
    fusion_profiles = {
        profile: {
            "ranking": profile_ranking(rows, profile),
            "acceptance_curve": acceptance_curve_for_profile(rows, totals, profile, fractions),
        }
        for profile in FUSION_PROFILES
    }
    result = {
        "schema_version": "calibguard.local_pair_safety_gate_audit.v1",
        "ready": bool(rows) and missing == 0,
        "claim_boundary": "evaluation audit only; effect targets are not used by the local evidence extractor",
        "active_mainline": "local paired evidence tri-head safety gate",
        "metric_definitions": {
            "harmful_accept_rate": "accepted harmful rows divided by all harmful rows in the joined evaluation slice",
            "accepted_harmful_share": "accepted harmful rows divided by all accepted rows",
            "beneficial_retention": "accepted beneficial rows divided by all beneficial rows in the joined evaluation slice",
            "harmful_retention": "backward-compatible alias for harmful_accept_rate",
        },
        "evidence": rel(args.evidence),
        "targets": rel(args.targets),
        "rows_joined": len(rows),
        "missing_target_rows": missing,
        "semantic_effect_counts": dict(totals),
        "split_semantic_effect_counts": split_counts(rows),
        "scene_fold_semantic_effect_counts": split_counts([{**row, "split": row.get("scene_fold")} for row in rows]),
        "log_fold_semantic_effect_counts": split_counts([{**row, "split": row.get("log_fold")} for row in rows]),
        "location_semantic_effect_counts": split_counts([{**row, "split": row.get("location")} for row in rows]),
        "decision_effect_mix": decision_mix(rows),
        "ranking": ranking,
        "acceptance_curve": acceptance,
        "fusion_profiles": fusion_profiles,
        "scene_fold_stability": grouped_profile_stability(rows, "scene_fold", "trihead_margin_light_uncertainty", fractions),
        "log_fold_stability": grouped_profile_stability(rows, "log_fold", "trihead_margin_light_uncertainty", fractions),
        "location_stability": grouped_profile_stability(rows, "location", "trihead_margin_light_uncertainty", fractions),
        "state_marker": infer_state_marker(args.evidence, len(rows)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "rows_joined": len(rows), "semantic_effect_counts": dict(totals), "output": rel(args.output)}, indent=2, ensure_ascii=False))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
