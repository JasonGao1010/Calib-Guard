#!/usr/bin/env python3
"""Audit statistical reliability for the frozen 332/0/0 accept bucket."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
SPLIT_TABLE = OUTPUTS / "stage10_16_full_split_robustness_table.csv"
ABLATION_TABLE = OUTPUTS / "stage10_17_full_baseline_ablation_table.csv"
STAGE12_4 = OUTPUTS / "stage12_4_second_downstream_preflight.json"

REPORT = OUTPUTS / "stage12_5_statistical_reliability_report.json"
TABLE = OUTPUTS / "stage12_5_statistical_reliability_table.csv"
AUDIT_MD = OUTPUTS / "stage12_5_statistical_reliability_audit.md"

LABELS = ("beneficial", "harmful", "no_risk_change")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def label(row: dict[str, Any]) -> str:
    return str(row.get("R0_label_for_audit") or "missing")


def load_scene_map() -> dict[str, str]:
    sample_path = NUSCENES_META / "sample.json"
    if not sample_path.exists():
        return {}
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    return {str(row.get("token") or ""): str(row.get("scene_token") or "") for row in samples}


def clopper_zero_upper(n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    return 1.0 - alpha ** (1.0 / n)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def counts_for(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {item: int(counts.get(item, 0)) for item in LABELS}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - index) + ordered[hi] * (index - lo)


def bootstrap_scene_rates(rows: list[dict[str, Any]], scene_map: dict[str, str], *, iterations: int = 1000) -> dict[str, Any]:
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing = 0
    for row in rows:
        scene = scene_map.get(str(row.get("sample_token") or ""))
        if not scene:
            missing += 1
            continue
        by_scene[scene].append(row)
    scenes = sorted(by_scene)
    rng = random.Random(20260620)
    contamination_rates: list[float] = []
    accepted_counts: list[int] = []
    harmful_counts: list[int] = []
    no_risk_counts: list[int] = []
    if scenes:
        for _ in range(iterations):
            sampled_rows: list[dict[str, Any]] = []
            for scene in (rng.choice(scenes) for _ in scenes):
                sampled_rows.extend(by_scene[scene])
            counts = counts_for(sampled_rows)
            accepted = len(sampled_rows)
            contamination = counts["harmful"] + counts["no_risk_change"]
            accepted_counts.append(accepted)
            harmful_counts.append(counts["harmful"])
            no_risk_counts.append(counts["no_risk_change"])
            contamination_rates.append(contamination / accepted if accepted else 0.0)
    return {
        "scene_count": len(scenes),
        "rows_with_scene": sum(len(items) for items in by_scene.values()),
        "rows_missing_scene": missing,
        "iterations": iterations if scenes else 0,
        "accepted_rows_mean": round(mean(accepted_counts), 3) if accepted_counts else 0.0,
        "harmful_count_p95": round(percentile([float(v) for v in harmful_counts], 0.95), 3),
        "no_risk_count_p95": round(percentile([float(v) for v in no_risk_counts], 0.95), 3),
        "contamination_rate_p50": round(percentile(contamination_rates, 0.50), 6),
        "contamination_rate_p95": round(percentile(contamination_rates, 0.95), 6),
    }


def baseline_by_method(rows: list[dict[str, str]], name: str) -> dict[str, str]:
    for row in rows:
        if row.get("method") == name:
            return row
    return {}


def main() -> None:
    policy = read_json(POLICY_TABLE)
    rows = list(policy.get("rows") or [])
    split_rows = read_csv(SPLIT_TABLE)
    baseline_rows = read_csv(ABLATION_TABLE)
    stage12_4 = read_json(STAGE12_4)
    scene_map = load_scene_map()

    accept_rows = [row for row in rows if row.get("stage10_9_policy_bucket") == "R0_safe_accept"]
    direct = baseline_by_method(baseline_rows, "direct writeback / accept all upstream candidates")
    naive = baseline_by_method(baseline_rows, "Stage 10.1 naive Gate F transfer")
    frozen_counts = counts_for(accept_rows)
    direct_accepted = as_int(direct.get("accepted_rows"))
    direct_harmful = as_int(direct.get("harmful"))
    direct_no_risk = as_int(direct.get("no_risk_change"))
    naive_accepted = as_int(naive.get("accepted_rows"))
    naive_harmful = as_int(naive.get("harmful"))
    naive_no_risk = as_int(naive.get("no_risk_change"))

    accept_n = len(accept_rows)
    zero_upper = clopper_zero_upper(accept_n)
    direct_contam = direct_harmful + direct_no_risk
    naive_contam = naive_harmful + naive_no_risk
    direct_ci = wilson_interval(direct_contam, direct_accepted)
    naive_ci = wilson_interval(naive_contam, naive_accepted)
    split_nonempty = [row for row in split_rows if as_int(row.get("r0_safe_accept_rows")) > 0]
    split_contaminated = [
        row.get("split_name")
        for row in split_nonempty
        if as_int(row.get("harmful")) + as_int(row.get("no_risk_change")) > 0
    ]

    accept_bootstrap = bootstrap_scene_rates(accept_rows, scene_map)
    direct_bootstrap = bootstrap_scene_rates(rows, scene_map)

    table_rows = [
        {
            "comparison": "frozen_policy_accept",
            "accepted_rows": accept_n,
            "beneficial": frozen_counts["beneficial"],
            "harmful": frozen_counts["harmful"],
            "no_risk_change": frozen_counts["no_risk_change"],
            "contamination_rate": 0.0,
            "ci95_low": 0.0,
            "ci95_high": round(zero_upper, 6),
            "meaning": "Clopper-Pearson upper bound for zero observed contamination.",
        },
        {
            "comparison": "direct_writeback",
            "accepted_rows": direct_accepted,
            "beneficial": as_int(direct.get("beneficial")),
            "harmful": direct_harmful,
            "no_risk_change": direct_no_risk,
            "contamination_rate": round(direct_contam / direct_accepted, 6) if direct_accepted else 0.0,
            "ci95_low": round(direct_ci[0], 6),
            "ci95_high": round(direct_ci[1], 6),
            "meaning": "Wilson interval for harmful plus no-risk contamination.",
        },
        {
            "comparison": "naive_gate_f_transfer",
            "accepted_rows": naive_accepted,
            "beneficial": as_int(naive.get("beneficial")),
            "harmful": naive_harmful,
            "no_risk_change": naive_no_risk,
            "contamination_rate": round(naive_contam / naive_accepted, 6) if naive_accepted else 0.0,
            "ci95_low": round(naive_ci[0], 6),
            "ci95_high": round(naive_ci[1], 6),
            "meaning": "Wilson interval for harmful plus no-risk contamination.",
        },
    ]
    write_csv(TABLE, table_rows)

    failures: list[str] = []
    if accept_n != 332 or frozen_counts != {"beneficial": 332, "harmful": 0, "no_risk_change": 0}:
        failures.append(f"frozen accept bucket drifted: {accept_n} {frozen_counts}")
    if split_contaminated:
        failures.append(f"split contamination detected: {split_contaminated}")
    if accept_bootstrap["rows_missing_scene"] != 0:
        failures.append("accepted rows missing scene metadata")

    report = {
        "schema_version": "calibguard.stage12_5_statistical_reliability.v1",
        "ready": not failures,
        "stage": "stage12_5_statistical_reliability",
        "inputs": {
            "policy_table": rel(POLICY_TABLE),
            "split_table": rel(SPLIT_TABLE),
            "ablation_table": rel(ABLATION_TABLE),
            "stage12_4": rel(STAGE12_4),
        },
        "outputs": {
            "report": rel(REPORT),
            "table": rel(TABLE),
            "audit_md": rel(AUDIT_MD),
        },
        "main_result": {
            "accepted_rows": accept_n,
            **frozen_counts,
            "zero_contamination_upper_95_rate": round(zero_upper, 6),
            "zero_contamination_upper_95_count": round(zero_upper * accept_n, 3),
        },
        "baseline_intervals": {
            "direct_writeback": table_rows[1],
            "naive_gate_f_transfer": table_rows[2],
        },
        "scene_bootstrap": {
            "frozen_accept": accept_bootstrap,
            "full_direct_pool_label_distribution": direct_bootstrap,
        },
        "split_level_audit": {
            "split_rows": len(split_rows),
            "nonempty_accept_splits": len(split_nonempty),
            "contaminated_accept_splits": split_contaminated,
            "all_nonempty_accept_splits_zero_contamination": not split_contaminated,
        },
        "stage12_5_checks": {
            "main_result_remains_332_0_0": not failures,
            "scene_metadata_available": bool(scene_map),
            "split_level_zero_contamination": not split_contaminated,
            "stage12_4_preflight_available": bool(stage12_4.get("ready")),
            "policy_changed": False,
            "accept_rows_changed": False,
            "labels_used_for_policy_execution": False,
        },
        "claim_boundary": {
            "statistical_audit_only": True,
            "zero_observed_contamination_has_upper_confidence_bound": True,
            "policy_changed": False,
            "accept_rows_changed": False,
            "main_claim_remains_332_0_0": not failures,
        },
        "research_judgment": (
            "The 332/0/0 result remains an observed zero-contamination accept bucket; "
            "the confidence interval is reported as reliability evidence, not as proof of zero true risk."
        ),
        "status_note": "stage12_6_cvpr_paper_package",
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 12.5 statistical reliability audit",
                "",
                "## Result",
                "",
                f"- Frozen accept bucket: {frozen_counts['beneficial']}/{frozen_counts['harmful']}/{frozen_counts['no_risk_change']}.",
                f"- One-sided 95% upper bound for zero observed contamination rate: {zero_upper:.6f}.",
                f"- Nonempty split contamination count: {len(split_contaminated)}.",
                "",
                "## Boundary",
                "",
                "- This is a reliability audit, not a claim that true risk is mathematically zero.",
                "- Direct-writeback and naive-transfer intervals remain comparison baselines.",
                "",
                "## Failures",
                "",
                *(f"- {item}" for item in failures),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"ready": report["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
