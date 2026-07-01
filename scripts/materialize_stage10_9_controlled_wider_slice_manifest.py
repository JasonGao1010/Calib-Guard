#!/usr/bin/env python3
"""Materialize the Stage 10.9 controlled-wider validation manifest.

This script only chooses candidates for validation. Stage 5 labels are used for
stratified sampling and final audit metadata; they are not policy inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_STAGE5_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_ORDINARY_TABLE = ROOT / "outputs" / "stage10_4_ordinary_1950_prewriteback_decision_table.json"
DEFAULT_PREFLIGHT_TABLE = ROOT / "outputs" / "stage10_9_controlled_wider_validation_preflight_table.json"
DEFAULT_MANIFEST = ROOT / "outputs" / "stage10_9_controlled_wider_validation_manifest.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage10_9_controlled_wider_validation_manifest_report.json"

DEFAULT_QUOTAS = {
    "R0_harmful_rich": 300,
    "R0_beneficial_rich": 300,
    "R0_no_risk_neutral": 150,
    "quality_like_R1_R5_beneficial": 450,
    "secondary_risk_like_no_risk": 450,
    "ordinary_background_reserve": 350,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--stage5-labels", type=Path, default=DEFAULT_STAGE5_LABELS)
    parser.add_argument("--ordinary-table", type=Path, default=DEFAULT_ORDINARY_TABLE)
    parser.add_argument("--preflight-table", type=Path, default=DEFAULT_PREFLIGHT_TABLE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--target-rows", type=int, default=2000)
    parser.add_argument("--max-per-sample", type=int, default=2)
    parser.add_argument("--seed", default="20260618_stage10_9_controlled_wider")
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def stable_key(seed: str, *parts: Any) -> str:
    payload = "|".join([seed, *[str(part) for part in parts]])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def load_stage5(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        risk_labels: dict[str, str] = {}
        for key, payload in (row.get("risk_optimal_labels") or {}).items():
            if not isinstance(payload, dict):
                continue
            risk_id = str(key).split("_", 1)[0]
            risk_labels[risk_id] = str(payload.get("label") or "")
        labels[candidate_id] = {
            "sample_token": row.get("sample_token"),
            "split": row.get("split"),
            "R0": row.get("stage5_primary_effect_label"),
            "R1_R5": {key: risk_labels.get(key) for key in ("R1", "R2", "R3", "R4", "R5")},
        }
    return labels


def table_ids(path: Path) -> set[str]:
    payload = read_json(path)
    return {
        str(row.get("candidate_id") or "")
        for row in payload.get("rows") or []
        if row.get("candidate_id")
    }


def planned_stratum(label_info: dict[str, Any]) -> str:
    r0 = str(label_info.get("R0") or "missing")
    rlabels = label_info.get("R1_R5") or {}
    has_secondary_harm = any(str(rlabels.get(key) or "") == "harmful" for key in ("R1", "R2", "R3", "R4", "R5"))
    has_quality_gain = str(rlabels.get("R1") or "") == "beneficial" or str(rlabels.get("R5") or "") == "beneficial"
    if r0 == "harmful":
        return "R0_harmful_rich"
    if r0 == "beneficial":
        return "R0_beneficial_rich"
    if r0 == "no_risk_change" and has_quality_gain and not has_secondary_harm:
        return "quality_like_R1_R5_beneficial"
    if r0 == "no_risk_change" and has_secondary_harm:
        return "secondary_risk_like_no_risk"
    if r0 == "no_risk_change":
        return "R0_no_risk_neutral"
    return "ordinary_background_reserve"


def normalized_quotas(target_rows: int) -> dict[str, int]:
    base_total = sum(DEFAULT_QUOTAS.values())
    if target_rows == base_total:
        return dict(DEFAULT_QUOTAS)
    quotas = {
        key: int(round(value * target_rows / base_total))
        for key, value in DEFAULT_QUOTAS.items()
    }
    drift = target_rows - sum(quotas.values())
    order = sorted(DEFAULT_QUOTAS, key=DEFAULT_QUOTAS.get, reverse=True)
    index = 0
    while drift != 0 and order:
        key = order[index % len(order)]
        if drift > 0:
            quotas[key] += 1
            drift -= 1
        elif quotas[key] > 0:
            quotas[key] -= 1
            drift += 1
        index += 1
    return quotas


def sample_rows(groups: dict[str, list[dict[str, Any]]], quotas: dict[str, int], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    per_sample = Counter()

    def try_take(row: dict[str, Any]) -> bool:
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        if not candidate_id or candidate_id in selected_ids:
            return False
        if args.max_per_sample > 0 and per_sample[sample_token] >= args.max_per_sample:
            return False
        selected.append(row)
        selected_ids.add(candidate_id)
        per_sample[sample_token] += 1
        return True

    for stratum, quota in quotas.items():
        taken = 0
        for row in groups.get(stratum, []):
            if taken >= quota:
                break
            if try_take(row):
                taken += 1

    if len(selected) < args.target_rows:
        leftovers = [
            row
            for rows in groups.values()
            for row in rows
            if str(row.get("candidate_id") or "") not in selected_ids
        ]
        leftovers.sort(key=lambda row: stable_key(args.seed, "fill", row.get("candidate_id")))
        for row in leftovers:
            if len(selected) >= args.target_rows:
                break
            try_take(row)

    selected.sort(key=lambda row: (str(row.get("planned_stratum") or ""), str(row.get("sample_token") or ""), str(row.get("candidate_id") or "")))
    return selected[: args.target_rows]


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    failures: list[str] = []
    if args.target_rows <= 0:
        failures.append("target rows must be positive")
    if not args.candidates.exists():
        failures.append(f"missing candidate cache: {args.candidates}")
    if not args.stage5_labels.exists():
        failures.append(f"missing Stage 5 labels: {rel(args.stage5_labels)}")
    if failures:
        return {"ready": False, "failures": failures}

    labels = load_stage5(args.stage5_labels)
    excluded_ids = table_ids(args.ordinary_table) | table_ids(args.preflight_table)
    quotas = normalized_quotas(args.target_rows)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    candidate_rows = 0
    missing_labels = 0

    for candidate in iter_jsonl(args.candidates):
        candidate_rows += 1
        candidate_id = str(candidate.get("candidate_id") or "")
        if not candidate_id or candidate_id in excluded_ids:
            continue
        label_info = labels.get(candidate_id)
        if not label_info:
            missing_labels += 1
            continue
        sample = candidate.get("sample") or {}
        sample_token = str(sample.get("sample_token") or label_info.get("sample_token") or "")
        stratum = planned_stratum(label_info)
        row = {
            "schema_version": "calibguard.stage10_9_controlled_wider_manifest.v1",
            "candidate_id": candidate_id,
            "sample_token": sample_token,
            "split": label_info.get("split"),
            "planned_stratum": stratum,
            "selection_source": "stage10_9_full_candidate_pool_excluding_stage10_8_ordinary_and_preflight",
            "labels_used_only_for_sampling_and_final_audit": True,
            "rules_frozen_from_stage10_8": True,
            "source_candidate_pool": "bevcalib_candidates_nuscenes_trainval_68298",
            "ordinary_1950_excluded": True,
            "stage10_9_preflight_rows_excluded": True,
        }
        groups[stratum].append(row)

    for stratum, rows in groups.items():
        rows.sort(key=lambda row, name=stratum: stable_key(args.seed, name, row.get("sample_token"), row.get("candidate_id")))

    selected = sample_rows(groups, quotas, args)
    written = write_jsonl(args.manifest, selected)
    planned_counts = Counter(str(row.get("planned_stratum") or "missing") for row in selected)
    sample_counts = Counter(str(row.get("sample_token") or "") for row in selected)
    report = {
        "schema_version": "calibguard.stage10_9_controlled_wider_manifest_report.v1",
        "ready": written == len(selected) and len(selected) > 0 and not failures,
        "stage": "stage10_9_controlled_wider_validation",
        "scope": "new_controlled_wider_slice_manifest",
        "target_rows": args.target_rows,
        "rows_written": written,
        "unique_samples": len(sample_counts),
        "max_per_sample": args.max_per_sample,
        "candidate_pool_rows_scanned": candidate_rows,
        "excluded_previous_rows": len(excluded_ids),
        "missing_stage5_label_rows": missing_labels,
        "quotas": quotas,
        "available_by_planned_stratum": {key: len(value) for key, value in sorted(groups.items())},
        "selected_by_planned_stratum": {key: int(planned_counts.get(key, 0)) for key in sorted(quotas)},
        "planned_strata_are_sampling_only": True,
        "evidence_derived_slices_to_check_after_materialization": [
            "v6_like_multicam_positive",
            "high_CAM_FRONT_risk_tail",
            "non_front_risk_tail",
            "low_confidence_semantic",
            "non_v6_like_ordinary",
        ],
        "forbidden_in_stage10_9": [
            "threshold search",
            "new exception rules",
            "using labels during policy execution",
            "merging high-confidence quality into R0-safe accept",
        ],
        "outputs": {"manifest": rel(args.manifest), "report": rel(args.report)},
        "failures": failures,
    }
    write_json(args.report, report)
    return report


def main() -> None:
    args = parse_args()
    report = build_manifest(args)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "target_rows": report.get("target_rows"),
                "rows_written": report.get("rows_written"),
                "unique_samples": report.get("unique_samples"),
                "selected_by_planned_stratum": report.get("selected_by_planned_stratum"),
                "outputs": report.get("outputs"),
                "failures": report.get("failures"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report.get("ready"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
