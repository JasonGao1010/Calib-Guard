#!/usr/bin/env python3
"""Build an evaluation-only manifest for same-sample harmful/beneficial conflicts."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "local_pair_conflict_probe_manifest.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "local_pair_conflict_probe_manifest_report.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    labels = {
        str(row["candidate_id"]): str(row["semantic_effect_label"])
        for row in iter_jsonl(args.labels)
        if row.get("candidate_id") and row.get("semantic_effect_label")
    }
    rows = list(iter_jsonl(args.manifest))
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        candidate_id = str(row.get("candidate_id", ""))
        effect = labels.get(candidate_id)
        if not effect:
            continue
        merged = dict(row)
        merged["semantic_effect_label_for_probe_selection"] = effect
        by_sample[str(row.get("sample_token") or "")].append(merged)

    selected: list[dict[str, Any]] = []
    conflict_samples = 0
    for sample_token, sample_rows in sorted(by_sample.items()):
        effects = {str(row["semantic_effect_label_for_probe_selection"]) for row in sample_rows}
        if {"harmful", "beneficial"}.issubset(effects):
            conflict_samples += 1
            for row in sample_rows:
                if row["semantic_effect_label_for_probe_selection"] in {"harmful", "beneficial"}:
                    clean = dict(row)
                    clean.pop("semantic_effect_label_for_probe_selection", None)
                    selected.append(clean)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(labels.get(str(row.get("candidate_id", "")), "missing") for row in selected)
    report = {
        "schema_version": "calibguard.local_pair_conflict_probe_manifest.v1",
        "ready": conflict_samples > 0 and counts.get("harmful", 0) > 0 and counts.get("beneficial", 0) > 0,
        "claim_boundary": "evaluation-only hard probe; labels are used only to choose stress-test rows, not by evidence extraction",
        "input_manifest": rel(args.manifest),
        "input_labels": rel(args.labels),
        "output": rel(args.output),
        "conflict_samples": conflict_samples,
        "rows_written": len(selected),
        "selected_effect_counts": dict(counts),
        "state_marker": "run_prewriteback_evidence_on_conflict_probe_manifest",
    }
    write_json(args.report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
