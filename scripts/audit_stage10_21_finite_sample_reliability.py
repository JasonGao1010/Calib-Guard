#!/usr/bin/env python3
"""Finite-sample reliability audit for the frozen 332/0/0 accept set.

Stage 10.21 is read-only with respect to the frozen policy.  It joins the
Stage 10.19 lock table with Stage 10.20 metadata, then reports finite-sample
uncertainty for the observed-clean accept region.
"""

from __future__ import annotations

import csv
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER_FIGURES = ROOT / "paper" / "cvpr2027" / "figures"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

LOCKED_CANDIDATE_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
METHOD_TABLE = OUTPUTS / "stage10_19_final_locked_method_table.csv"
ENRICHED_METADATA = OUTPUTS / "stage10_20_direct_writeback_update_space.csv"
RAW_GEOMETRIC = OUTPUTS / "stage10_12_full_68298_v3_raw_geometric.jsonl"
TRAIN_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = DATA_ROOT / "nuscenes" / "nuscenes_infos_10sweeps_val.pkl"

REPORT = OUTPUTS / "stage10_21_finite_sample_reliability_report.json"
BOOTSTRAP_CSV = OUTPUTS / "stage10_21_scene_bootstrap.csv"
JACKKNIFE_CSV = OUTPUTS / "stage10_21_leave_one_scene_out.csv"
STRATIFIED_CSV = OUTPUTS / "stage10_21_stratified_upper_bounds.csv"
AUDIT_MD = OUTPUTS / "stage10_21_finite_sample_reliability_audit.md"
FIGURE_PDF = PAPER_FIGURES / "stage10_21_reliability_upper_bounds.pdf"
FIGURE_PNG = PAPER_FIGURES / "stage10_21_reliability_upper_bounds.png"

EXPECTED_ROWS = 68_298
EXPECTED_ACCEPT = {"beneficial": 332, "harmful": 0, "no_risk_change": 0}
LABELS = ("beneficial", "harmful", "no_risk_change")
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20_260_629
STAGE = "stage10_21_finite_sample_reliability_audit"

CB = {
    "blue": "#0077BB",
    "cyan": "#33BBEE",
    "teal": "#009988",
    "orange": "#EE7733",
    "red": "#CC3311",
    "grey": "#BBBBBB",
    "darkgrey": "#555555",
    "black": "#000000",
}

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def num(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def as_int(value: Any) -> int:
    value = num(value)
    return int(value) if value is not None else 0


def round_float(value: Any, digits: int = 6) -> float | None:
    value = num(value)
    if value is None:
        return None
    return round(value, digits)


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 12)
    return value


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - index) + ordered[hi] * (index - lo)


def clopper_zero_upper(n: int, alpha: float = 0.05) -> float | None:
    if n <= 0:
        return None
    return 1.0 - alpha ** (1.0 / n)


def rule_of_three_upper(n: int) -> float | None:
    if n <= 0:
        return None
    return 3.0 / n


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("offline_label") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def accepted_label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return label_counts([row for row in rows if row.get("action") == "accept"])


def contamination_count(counts: dict[str, int]) -> int:
    return int(counts.get("harmful", 0)) + int(counts.get("no_risk_change", 0))


def load_locked_rows(failures: list[str]) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(LOCKED_CANDIDATE_AUDIT)
    by_id: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        if candidate_id in by_id and len(duplicates) < 20:
            duplicates.append(candidate_id)
        by_id[candidate_id] = row
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"Stage10.19 locked audit row count is {len(rows)}, expected {EXPECTED_ROWS}")
    if len(by_id) != EXPECTED_ROWS:
        failures.append(f"Stage10.19 locked audit unique candidate ids is {len(by_id)}, expected {EXPECTED_ROWS}")
    if duplicates:
        failures.append(f"Stage10.19 duplicate candidate ids first20: {duplicates}")
    return by_id


def load_metadata_rows(failures: list[str]) -> dict[str, dict[str, str]]:
    rows = read_csv(ENRICHED_METADATA)
    by_id: dict[str, dict[str, str]] = {}
    duplicates: list[str] = []
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        if candidate_id in by_id and len(duplicates) < 20:
            duplicates.append(candidate_id)
        by_id[candidate_id] = row
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"Stage10.20 metadata row count is {len(rows)}, expected {EXPECTED_ROWS}")
    if len(by_id) != EXPECTED_ROWS:
        failures.append(f"Stage10.20 metadata unique candidate ids is {len(by_id)}, expected {EXPECTED_ROWS}")
    if duplicates:
        failures.append(f"Stage10.20 duplicate candidate ids first20: {duplicates}")
    return by_id


def load_method_table(failures: list[str]) -> dict[str, Any]:
    rows = read_csv(METHOD_TABLE)
    rule_row = next((row for row in rows if row.get("Method") == "CalibGuard-Rule"), {})
    summary = {
        "rows": len(rows),
        "calibguard_rule": {
            "accepted": as_int(rule_row.get("Accepted")),
            "beneficial": as_int(rule_row.get("Beneficial")),
            "harmful": as_int(rule_row.get("Harmful")),
            "no_risk": as_int(rule_row.get("No-risk")),
        },
    }
    if not rule_row:
        failures.append(f"CalibGuard-Rule row missing from {rel(METHOD_TABLE)}")
    if summary["calibguard_rule"] != {"accepted": 332, "beneficial": 332, "harmful": 0, "no_risk": 0}:
        failures.append(f"Stage10.19 method table CalibGuard-Rule drifted: {summary['calibguard_rule']}")
    return summary


def load_target_depth(candidate_ids: set[str]) -> tuple[dict[str, float], dict[str, Any]]:
    depths: dict[str, float] = {}
    rows_seen = 0
    for row in read_jsonl(RAW_GEOMETRIC):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            continue
        rows_seen += 1
        value = num((row.get("depth_evidence") or {}).get("target_depth_median_mean_m"))
        if value is not None:
            depths[candidate_id] = value
    return depths, {
        "raw_geometric_rows_joined": rows_seen,
        "target_depth_rows_joined": len(depths),
        "target_depth_rows_missing": len(candidate_ids) - len(depths),
    }


def load_gt_counts(sample_tokens: set[str]) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    density: dict[str, dict[str, int]] = {}
    loaded_files: list[str] = []
    for path in (TRAIN_INFO, VAL_INFO):
        if not path.exists():
            continue
        loaded_files.append(str(path))
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        infos = payload.get("infos") if isinstance(payload, dict) else payload
        for row in infos or []:
            token = str(row.get("token") or "")
            if token not in sample_tokens:
                continue
            gt_boxes = row.get("gt_boxes")
            lidar_pts = row.get("num_lidar_pts")
            try:
                gt_count = int(len(gt_boxes))
            except TypeError:
                gt_count = 0
            try:
                gt_lidar_points = int(sum(int(x) for x in lidar_pts))
            except TypeError:
                gt_lidar_points = 0
            density[token] = {"gt_count": gt_count, "gt_lidar_points": gt_lidar_points}
    return density, {
        "loaded_files": loaded_files,
        "sample_tokens_requested": len(sample_tokens),
        "sample_tokens_joined": len(density),
        "sample_tokens_missing": len(sample_tokens) - len(density),
    }


def validate_lock_and_metadata(
    locked: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, str]],
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    lock_ids = set(locked)
    metadata_ids = set(metadata)
    missing_metadata = sorted(lock_ids - metadata_ids)[:20]
    extra_metadata = sorted(metadata_ids - lock_ids)[:20]
    action_mismatches: list[dict[str, str]] = []
    label_mismatches: list[dict[str, str]] = []

    if lock_ids != metadata_ids:
        failures.append("Stage10.19 and Stage10.20 candidate id sets differ")

    for candidate_id in sorted(lock_ids & metadata_ids):
        locked_row = locked[candidate_id]
        meta_row = metadata[candidate_id]
        if str(locked_row.get("action") or "") != str(meta_row.get("action") or ""):
            if len(action_mismatches) < 20:
                action_mismatches.append(
                    {
                        "candidate_id": candidate_id,
                        "stage10_19_action": str(locked_row.get("action") or ""),
                        "stage10_20_action": str(meta_row.get("action") or ""),
                    }
                )
        if str(locked_row.get("offline_label") or "") != str(meta_row.get("offline_label") or ""):
            if len(label_mismatches) < 20:
                label_mismatches.append(
                    {
                        "candidate_id": candidate_id,
                        "stage10_19_label": str(locked_row.get("offline_label") or ""),
                        "stage10_20_label": str(meta_row.get("offline_label") or ""),
                    }
                )

    if action_mismatches:
        failures.append("Stage10.19 and Stage10.20 action mismatch")
    if label_mismatches:
        failures.append("Stage10.19 and Stage10.20 label mismatch")

    return failures, {
        "candidate_id_sets_match": lock_ids == metadata_ids,
        "missing_metadata_first20": missing_metadata,
        "extra_metadata_first20": extra_metadata,
        "action_mismatches_first20": action_mismatches,
        "label_mismatches_first20": label_mismatches,
    }


def quantile_thresholds(values: list[float], qs: list[float]) -> list[float | None]:
    return [percentile(values, q) for q in qs]


def tertile_bucket(value: float | None, low: float | None, high: float | None, names: tuple[str, str, str]) -> str:
    if value is None or low is None or high is None:
        return "unknown"
    if value < low:
        return names[0]
    if value < high:
        return names[1]
    return names[2]


def near_far_bucket(value: float | None, median: float | None) -> str:
    if value is None or median is None:
        return "unknown"
    return "near" if value < median else "far"


def build_enriched_rows(
    locked: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, str]],
    depths: dict[str, float],
    density: dict[str, dict[str, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sample_tokens = {str(row.get("sample_token") or "") for row in metadata.values() if row.get("sample_token")}

    raw_values = {
        "target_depth": [value for value in depths.values() if math.isfinite(value)],
        "gt_count": [float(item["gt_count"]) for token, item in density.items() if token in sample_tokens],
        "pose_magnitude": [],
        "reprojection_shift": [],
    }

    pre_rows: list[dict[str, Any]] = []
    for candidate_id in sorted(locked):
        lock_row = locked[candidate_id]
        meta_row = metadata[candidate_id]
        rotation = num(meta_row.get("rotation_deg"))
        translation = num(meta_row.get("translation_m"))
        reprojection = num(meta_row.get("reprojection_shift_px"))
        pose_magnitude = None
        if rotation is not None and translation is not None:
            pose_magnitude = math.sqrt((rotation / 1.0) ** 2 + (translation / 0.1) ** 2)
            raw_values["pose_magnitude"].append(pose_magnitude)
        if reprojection is not None:
            raw_values["reprojection_shift"].append(reprojection)

        sample_token = str(meta_row.get("sample_token") or "")
        density_item = density.get(sample_token) or {}
        row = {
            "candidate_id": candidate_id,
            "sample_token": sample_token,
            "scene_name": str(meta_row.get("scene_name") or ""),
            "action": str(lock_row.get("action") or ""),
            "offline_label": str(lock_row.get("offline_label") or ""),
            "illumination_split": str(meta_row.get("illumination_split") or "unknown"),
            "weather_split": str(meta_row.get("weather_split") or "unknown"),
            "target_depth_median_mean_m": depths.get(candidate_id),
            "gt_count": density_item.get("gt_count"),
            "rotation_deg": rotation,
            "translation_m": translation,
            "pose_magnitude_norm": pose_magnitude,
            "reprojection_shift_px": reprojection,
        }
        pre_rows.append(row)

    gt_low, gt_high = quantile_thresholds(raw_values["gt_count"], [1.0 / 3.0, 2.0 / 3.0])
    pose_low, pose_high = quantile_thresholds(raw_values["pose_magnitude"], [1.0 / 3.0, 2.0 / 3.0])
    reproj_low, reproj_high = quantile_thresholds(raw_values["reprojection_shift"], [1.0 / 3.0, 2.0 / 3.0])
    depth_median = percentile(raw_values["target_depth"], 0.5)

    thresholds = {
        "target_depth_near_far_median_m": round_float(depth_median),
        "target_density_gt_count_tertiles": {
            "low_medium": round_float(gt_low),
            "medium_high": round_float(gt_high),
        },
        "pose_magnitude_norm_tertiles": {
            "small_medium": round_float(pose_low),
            "medium_large": round_float(pose_high),
        },
        "reprojection_shift_px_tertiles": {
            "small_medium": round_float(reproj_low),
            "medium_large": round_float(reproj_high),
        },
        "valid_value_counts": {key: len(value) for key, value in raw_values.items()},
        "bucket_policy": "full-pool empirical median/tertiles; audit strata, not physical-world guarantees",
    }

    for row in pre_rows:
        row["target_depth_bucket"] = near_far_bucket(row.get("target_depth_median_mean_m"), depth_median)
        row["target_density_bucket"] = tertile_bucket(
            num(row.get("gt_count")),
            gt_low,
            gt_high,
            ("low", "medium", "high"),
        )
        row["pose_magnitude_bucket"] = tertile_bucket(
            row.get("pose_magnitude_norm"),
            pose_low,
            pose_high,
            ("small", "medium", "large"),
        )
        row["reprojection_shift_bucket"] = tertile_bucket(
            row.get("reprojection_shift_px"),
            reproj_low,
            reproj_high,
            ("small", "medium", "large"),
        )
    return pre_rows, thresholds


def metrics_for(rows: list[dict[str, Any]]) -> dict[str, int]:
    accepted = [row for row in rows if row.get("action") == "accept"]
    counts = label_counts(accepted)
    return {
        "accepted": len(accepted),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
    }


def build_stratified_table(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    definitions = {
        ("illumination", "day"): "Day split from existing nuScenes scene/log metadata.",
        ("illumination", "night"): "Night split from existing nuScenes scene/log metadata.",
        ("weather", "rain"): "Rain/wet split from existing scene descriptions.",
        ("weather", "normal"): "Normal-weather split from existing scene descriptions.",
        ("target_depth", "near"): "Below full-pool median target depth.",
        ("target_depth", "far"): "At or above full-pool median target depth.",
        ("target_density", "low"): "Lower third of full-pool GT object count.",
        ("target_density", "medium"): "Middle third of full-pool GT object count.",
        ("target_density", "high"): "Upper third of full-pool GT object count.",
        ("pose_magnitude", "small"): "Lower third of normalized pose magnitude.",
        ("pose_magnitude", "medium"): "Middle third of normalized pose magnitude.",
        ("pose_magnitude", "large"): "Upper third of normalized pose magnitude.",
        ("reprojection_shift", "small"): "Lower third of full-pool reprojection shift.",
        ("reprojection_shift", "medium"): "Middle third of full-pool reprojection shift.",
        ("reprojection_shift", "large"): "Upper third of full-pool reprojection shift.",
    }
    families = [
        ("overall", "overall", "full_pool", ["full_all"]),
        ("illumination", "illumination_split", "illumination", ["day", "night", "unknown"]),
        ("weather", "weather_split", "weather", ["rain", "normal", "unknown"]),
        ("target_depth", "target_depth_bucket", "target_depth", ["near", "far", "unknown"]),
        ("target_density", "target_density_bucket", "target_density", ["low", "medium", "high", "unknown"]),
        ("pose_magnitude", "pose_magnitude_bucket", "pose_magnitude", ["small", "medium", "large", "unknown"]),
        (
            "reprojection_shift",
            "reprojection_shift_bucket",
            "reprojection_shift",
            ["small", "medium", "large", "unknown"],
        ),
    ]

    table_rows: list[dict[str, Any]] = []
    for family, field, threshold_key, bucket_order in families:
        for bucket in bucket_order:
            if family == "overall":
                members = rows
                bucket_name = "full_all"
            else:
                members = [row for row in rows if row.get(field) == bucket]
                bucket_name = bucket
            if not members and bucket == "unknown":
                continue
            stats = metrics_for(members)
            n_accept = stats["accepted"]
            exact = clopper_zero_upper(n_accept) if contamination_count(stats) == 0 else None
            rule3 = rule_of_three_upper(n_accept) if contamination_count(stats) == 0 else None
            table_rows.append(
                {
                    "split_family": family,
                    "bucket": bucket_name,
                    "definition": definitions.get((family, bucket_name), "Full candidate pool." if family == "overall" else "Missing metadata bucket."),
                    "threshold_key": threshold_key,
                    "candidate_rows": len(members),
                    "n_accept": n_accept,
                    "beneficial": stats["beneficial"],
                    "harmful": stats["harmful"],
                    "no_risk": stats["no_risk_change"],
                    "contamination": contamination_count(stats),
                    "contamination_upper_95_exact_cp": round_float(exact),
                    "contamination_upper_95_rule_of_three": round_float(rule3),
                    "observed_clean": contamination_count(stats) == 0,
                    "policy_changed": False,
                    "labels_used_for_policy_execution": False,
                }
            )
        if family == "overall":
            continue

    nonempty_requested = [
        row
        for row in table_rows
        if row["split_family"] != "overall"
        and row["bucket"] != "unknown"
        and int(row["n_accept"]) > 0
    ]
    contaminated = [row for row in nonempty_requested if int(row["contamination"]) != 0]
    return table_rows, {
        "rows": len(table_rows),
        "nonempty_requested_strata": len(nonempty_requested),
        "contaminated_nonempty_requested_strata": [
            {"split_family": row["split_family"], "bucket": row["bucket"]} for row in contaminated
        ],
        "all_nonempty_requested_strata_observed_clean": not contaminated,
        "thresholds": thresholds,
    }


def build_scene_summaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        scene = str(row.get("scene_name") or "")
        if not scene:
            scene = f"unknown_scene::{row.get('sample_token') or row.get('candidate_id')}"
        by_scene[scene].append(row)

    scene_stats: dict[str, dict[str, Any]] = {}
    for scene, members in by_scene.items():
        stats = metrics_for(members)
        scene_stats[scene] = {
            "scene_name": scene,
            "candidate_rows": len(members),
            **stats,
        }
    return scene_stats


def build_scene_bootstrap(scene_stats: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scenes = sorted(scene_stats)
    rng = random.Random(BOOTSTRAP_SEED)
    rows: list[dict[str, Any]] = []
    accept_counts: list[float] = []
    harmful_counts: list[float] = []
    no_risk_counts: list[float] = []
    contamination_rates: list[float] = []

    for iteration in range(BOOTSTRAP_ITERATIONS):
        accepted = beneficial = harmful = no_risk = 0
        sampled = [rng.choice(scenes) for _ in scenes]
        for scene in sampled:
            stats = scene_stats[scene]
            accepted += int(stats["accepted"])
            beneficial += int(stats["beneficial"])
            harmful += int(stats["harmful"])
            no_risk += int(stats["no_risk_change"])
        contamination = harmful + no_risk
        contamination_rate = contamination / accepted if accepted else 0.0
        accept_counts.append(float(accepted))
        harmful_counts.append(float(harmful))
        no_risk_counts.append(float(no_risk))
        contamination_rates.append(contamination_rate)
        rows.append(
            {
                "iteration": iteration,
                "scene_count": len(scenes),
                "unique_sampled_scenes": len(set(sampled)),
                "accepted_count": accepted,
                "beneficial": beneficial,
                "harmful": harmful,
                "no_risk": no_risk,
                "contamination": contamination,
                "contamination_rate": round(contamination_rate, 12),
            }
        )

    summary = {
        "iterations": BOOTSTRAP_ITERATIONS,
        "seed": BOOTSTRAP_SEED,
        "scene_count": len(scenes),
        "bootstrap_accept_count_mean": round(mean(accept_counts), 6),
        "bootstrap_accept_count_p05": round_float(percentile(accept_counts, 0.05)),
        "bootstrap_accept_count_p95": round_float(percentile(accept_counts, 0.95)),
        "bootstrap_harmful_count_max": int(max(harmful_counts) if harmful_counts else 0),
        "bootstrap_no_risk_count_max": int(max(no_risk_counts) if no_risk_counts else 0),
        "bootstrap_contamination_rate_p95": round_float(percentile(contamination_rates, 0.95)),
    }
    return rows, summary


def build_leave_one_scene_out(scene_stats: dict[str, dict[str, Any]], total: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    total_accept = int(total["accepted"])
    rows: list[dict[str, Any]] = []
    max_scene_accept = 0
    max_scene = ""
    for scene in sorted(scene_stats):
        stats = scene_stats[scene]
        removed_accept = int(stats["accepted"])
        max_scene_accept = max(max_scene_accept, removed_accept)
        if removed_accept == max_scene_accept:
            max_scene = scene
        accepted = total_accept - removed_accept
        beneficial = int(total["beneficial"]) - int(stats["beneficial"])
        harmful = int(total["harmful"]) - int(stats["harmful"])
        no_risk = int(total["no_risk_change"]) - int(stats["no_risk_change"])
        rows.append(
            {
                "scene_name": scene,
                "scene_candidate_rows": int(stats["candidate_rows"]),
                "removed_accepted_count": removed_accept,
                "scene_accept_share": round(removed_accept / total_accept, 12) if total_accept else "",
                "retained_accept_ratio": round(accepted / total_accept, 12) if total_accept else "",
                "accepted_count": accepted,
                "beneficial": beneficial,
                "harmful": harmful,
                "no_risk": no_risk,
                "contamination": harmful + no_risk,
                "observed_clean_after_removal": harmful + no_risk == 0,
            }
        )
    summary = {
        "scene_count": len(scene_stats),
        "max_removed_accepted_count": max_scene_accept,
        "max_removed_accepted_scene": max_scene,
        "max_scene_accept_share": round(max_scene_accept / total_accept, 12) if total_accept else 0.0,
        "scene_non_dominance_ready": (max_scene_accept / total_accept) < 0.10 if total_accept else False,
        "all_leave_one_scene_out_observed_clean": all(int(row["contamination"]) == 0 for row in rows),
    }
    return rows, summary


def make_reliability_figure(stratified_rows: list[dict[str, Any]]) -> None:
    display_order = [
        ("overall", "full_all", "Overall"),
        ("illumination", "day", "Day"),
        ("illumination", "night", "Night"),
        ("weather", "rain", "Rain/wet"),
        ("weather", "normal", "Normal"),
        ("target_depth", "near", "Near"),
        ("target_depth", "far", "Far"),
        ("target_density", "low", "Density low"),
        ("target_density", "medium", "Density medium"),
        ("target_density", "high", "Density high"),
        ("pose_magnitude", "small", "Pose small"),
        ("pose_magnitude", "medium", "Pose medium"),
        ("pose_magnitude", "large", "Pose large"),
        ("reprojection_shift", "small", "Reproj. small"),
        ("reprojection_shift", "medium", "Reproj. medium"),
        ("reprojection_shift", "large", "Reproj. large"),
    ]
    by_key = {(row["split_family"], row["bucket"]): row for row in stratified_rows}
    labels: list[str] = []
    uppers: list[float] = []
    accepts: list[int] = []
    colors: list[str] = []
    for family, bucket, label in display_order:
        row = by_key.get((family, bucket))
        if not row or int(row["n_accept"]) <= 0:
            continue
        upper = num(row.get("contamination_upper_95_exact_cp"))
        if upper is None:
            continue
        labels.append(label)
        uppers.append(upper * 100.0)
        accepts.append(int(row["n_accept"]))
        colors.append(CB["teal"] if int(row["n_accept"]) >= 30 else CB["orange"])

    y = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(4.9, 4.15))
    ax.barh(y, uppers, color=colors, edgecolor="black", linewidth=0.35)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("One-sided 95% contamination upper bound (%)")
    ax.grid(axis="x", color="#DDDDDD", lw=0.5)
    overall = by_key[("overall", "full_all")]
    overall_upper = float(overall["contamination_upper_95_exact_cp"]) * 100.0
    ax.axvline(overall_upper, color=CB["darkgrey"], lw=0.8, ls="--")
    ax.text(
        overall_upper,
        -0.75,
        "overall 0.9%",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=CB["darkgrey"],
    )
    for yi, (upper, n_accept) in enumerate(zip(uppers, accepts)):
        ax.text(upper + max(uppers) * 0.015, yi, f"n={n_accept}", va="center", ha="left", fontsize=6)
    ax.set_xlim(0, max(uppers) * 1.18)
    ax.text(
        0.98,
        0.03,
        "Orange bars are sparse accepted strata.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=CB["darkgrey"],
    )
    fig.tight_layout()
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PDF)
    fig.savefig(FIGURE_PNG)
    plt.close(fig)


def markdown_report(report: dict[str, Any], stratified_rows: list[dict[str, Any]]) -> str:
    main = report["main_result"]
    bounds = report["finite_sample_bounds"]
    bootstrap = report["scene_bootstrap_summary"]
    jackknife = report["leave_one_scene_out_summary"]
    lines = [
        "# Stage 10.21 finite-sample reliability audit",
        "",
        "## Judgment",
        "",
        report["research_judgment"],
        "",
        "## Main finite-sample bound",
        "",
        f"- Frozen accept result: {main['beneficial']} beneficial / {main['harmful']} harmful / {main['no_risk']} no-risk.",
        f"- Exact one-sided Clopper-Pearson 95% upper bound: {bounds['combined_contamination']['upper_95_exact_cp']:.6f}.",
        f"- Rule-of-three approximation: {bounds['combined_contamination']['upper_95_rule_of_three']:.6f}, about 0.9%.",
        "- This is an observed-clean finite-sample statement, not a true-zero-risk claim.",
        "",
        "## Scene resampling",
        "",
        f"- Bootstrap accepted count mean / p05 / p95: {bootstrap['bootstrap_accept_count_mean']:.3f} / {bootstrap['bootstrap_accept_count_p05']:.3f} / {bootstrap['bootstrap_accept_count_p95']:.3f}.",
        f"- Bootstrap harmful max / no-risk max: {bootstrap['bootstrap_harmful_count_max']} / {bootstrap['bootstrap_no_risk_count_max']}.",
        f"- Leave-one-scene-out max accepted share: {jackknife['max_scene_accept_share']:.6f} from {jackknife['max_removed_accepted_scene']}.",
        f"- Scene non-dominance ready: {jackknife['scene_non_dominance_ready']}.",
        "",
        "## Stratified upper bounds",
        "",
        "| split | bucket | n accept | beneficial | harmful | no-risk | upper 95% |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in stratified_rows:
        if row["split_family"] == "overall" or row["bucket"] == "unknown" or int(row["n_accept"]) <= 0:
            continue
        upper = row["contamination_upper_95_exact_cp"]
        upper_text = "" if upper in (None, "") else f"{float(upper):.6f}"
        lines.append(
            f"| {row['split_family']} | {row['bucket']} | {row['n_accept']} | {row['beneficial']} | "
            f"{row['harmful']} | {row['no_risk']} | {upper_text} |"
        )
    lines.extend(
        [
            "",
            "## Failures",
            "",
            *(f"- {item}" for item in report["failures"]),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    failures: list[str] = []
    locked = load_locked_rows(failures)
    metadata = load_metadata_rows(failures)
    method_table_summary = load_method_table(failures)
    join_failures, join_summary = validate_lock_and_metadata(locked, metadata)
    failures.extend(join_failures)

    candidate_ids = set(locked)
    depths, depth_summary = load_target_depth(candidate_ids)
    sample_tokens = {str(row.get("sample_token") or "") for row in metadata.values() if row.get("sample_token")}
    density, density_summary = load_gt_counts(sample_tokens)
    rows, thresholds = build_enriched_rows(locked, metadata, depths, density)

    total_stats = metrics_for(rows)
    main_counts = {
        "accepted_rows": total_stats["accepted"],
        "beneficial": total_stats["beneficial"],
        "harmful": total_stats["harmful"],
        "no_risk": total_stats["no_risk_change"],
    }
    combined_upper = clopper_zero_upper(total_stats["accepted"])
    combined_rule3 = rule_of_three_upper(total_stats["accepted"])

    if main_counts != {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk": 0}:
        failures.append(f"main result drifted: {main_counts}")
    if contamination_count(total_stats) != 0:
        failures.append("main accepted set has observed contamination")

    stratified_rows, stratified_summary = build_stratified_table(rows, thresholds)
    scene_stats = build_scene_summaries(rows)
    bootstrap_rows, bootstrap_summary = build_scene_bootstrap(scene_stats)
    jackknife_rows, jackknife_summary = build_leave_one_scene_out(scene_stats, total_stats)

    if not stratified_summary["all_nonempty_requested_strata_observed_clean"]:
        failures.append("one or more nonempty requested strata has observed contamination")
    if bootstrap_summary["bootstrap_harmful_count_max"] != 0 or bootstrap_summary["bootstrap_no_risk_count_max"] != 0:
        failures.append("scene bootstrap observed accepted contamination")
    if not jackknife_summary["scene_non_dominance_ready"]:
        failures.append("one scene contributes at least 10% of accepted rows")
    if not jackknife_summary["all_leave_one_scene_out_observed_clean"]:
        failures.append("leave-one-scene-out contamination detected")

    bootstrap_fields = [
        "iteration",
        "scene_count",
        "unique_sampled_scenes",
        "accepted_count",
        "beneficial",
        "harmful",
        "no_risk",
        "contamination",
        "contamination_rate",
    ]
    jackknife_fields = [
        "scene_name",
        "scene_candidate_rows",
        "removed_accepted_count",
        "scene_accept_share",
        "retained_accept_ratio",
        "accepted_count",
        "beneficial",
        "harmful",
        "no_risk",
        "contamination",
        "observed_clean_after_removal",
    ]
    stratified_fields = [
        "split_family",
        "bucket",
        "definition",
        "threshold_key",
        "candidate_rows",
        "n_accept",
        "beneficial",
        "harmful",
        "no_risk",
        "contamination",
        "contamination_upper_95_exact_cp",
        "contamination_upper_95_rule_of_three",
        "observed_clean",
        "policy_changed",
        "labels_used_for_policy_execution",
    ]
    write_csv(BOOTSTRAP_CSV, bootstrap_rows, bootstrap_fields)
    write_csv(JACKKNIFE_CSV, jackknife_rows, jackknife_fields)
    write_csv(STRATIFIED_CSV, stratified_rows, stratified_fields)
    make_reliability_figure(stratified_rows)

    report = {
        "schema_version": "calibguard.stage10_21_finite_sample_reliability.v1",
        "ready": not failures,
        "stage": STAGE,
        "inputs": {
            "locked_candidate_audit": rel(LOCKED_CANDIDATE_AUDIT),
            "method_table": rel(METHOD_TABLE),
            "enriched_metadata": rel(ENRICHED_METADATA),
            "target_depth": rel(RAW_GEOMETRIC),
            "train_info": str(TRAIN_INFO),
            "val_info": str(VAL_INFO),
        },
        "outputs": {
            "report": rel(REPORT),
            "scene_bootstrap": rel(BOOTSTRAP_CSV),
            "leave_one_scene_out": rel(JACKKNIFE_CSV),
            "stratified_upper_bounds": rel(STRATIFIED_CSV),
            "audit_md": rel(AUDIT_MD),
            "figure_pdf": rel(FIGURE_PDF),
            "figure_png": rel(FIGURE_PNG),
        },
        "validation": {
            "lock_metadata_join": join_summary,
            "method_table": method_table_summary,
            "target_depth_join": depth_summary,
            "density_join": density_summary,
        },
        "main_result": main_counts,
        "finite_sample_bounds": {
            "harmful": {
                "observed": 0,
                "n_accept": total_stats["accepted"],
                "upper_95_exact_cp": round_float(combined_upper),
                "upper_95_rule_of_three": round_float(combined_rule3),
            },
            "no_risk": {
                "observed": 0,
                "n_accept": total_stats["accepted"],
                "upper_95_exact_cp": round_float(combined_upper),
                "upper_95_rule_of_three": round_float(combined_rule3),
            },
            "combined_contamination": {
                "observed": 0,
                "n_accept": total_stats["accepted"],
                "upper_95_exact_cp": round_float(combined_upper),
                "upper_95_rule_of_three": round_float(combined_rule3),
                "upper_95_exact_count": round_float((combined_upper or 0.0) * total_stats["accepted"], 3),
                "upper_95_rule_of_three_count": 3.0,
            },
        },
        "scene_bootstrap_summary": bootstrap_summary,
        "leave_one_scene_out_summary": jackknife_summary,
        "stratified_summary": stratified_summary,
        "stage10_21_checks": {
            "main_result_remains_332_0_0": main_counts
            == {"accepted_rows": 332, "beneficial": 332, "harmful": 0, "no_risk": 0},
            "stage10_19_stage10_20_join_complete": join_summary["candidate_id_sets_match"]
            and not join_summary["action_mismatches_first20"]
            and not join_summary["label_mismatches_first20"],
            "stage10_19_method_table_matches_332_0_0": method_table_summary["calibguard_rule"]
            == {"accepted": 332, "beneficial": 332, "harmful": 0, "no_risk": 0},
            "bootstrap_rows": len(bootstrap_rows),
            "bootstrap_rows_match_expected": len(bootstrap_rows) == BOOTSTRAP_ITERATIONS,
            "leave_one_scene_out_rows": len(jackknife_rows),
            "stratified_rows": len(stratified_rows),
            "all_nonempty_requested_strata_observed_clean": stratified_summary[
                "all_nonempty_requested_strata_observed_clean"
            ],
            "scene_non_dominance_ready": jackknife_summary["scene_non_dominance_ready"],
            "figure_pdf_written": FIGURE_PDF.exists() and FIGURE_PDF.stat().st_size > 0,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
        },
        "claim_boundary": {
            "finite_sample_reliability_audit_only": True,
            "observed_clean_not_true_zero_risk": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "accepted_ids_changed": False,
            "labels_used_for_policy_execution": False,
            "bucket_policy": "full-pool quantile audit strata",
        },
        "paper_safe_sentence": (
            "We do not claim true zero risk; with 332 accepted updates and zero observed contamination, "
            "the finite-sample 95% upper bound on accepted contamination is approximately 0.9%."
        ),
        "research_judgment": (
            "The frozen 332/0/0 result remains an observed-clean accept region. "
            "Finite-sample bounds make the paper claim safer: the result supports high-precision, "
            "low-recall pre-update risk control, not deployment-grade high recall or true zero risk."
        ),
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(markdown_report(report, stratified_rows), encoding="utf-8")

    print(
        json.dumps(
            {
                "ready": report["ready"],
                "main_result": report["main_result"],
                "combined_upper_95_exact_cp": report["finite_sample_bounds"]["combined_contamination"][
                    "upper_95_exact_cp"
                ],
                "combined_upper_95_rule_of_three": report["finite_sample_bounds"]["combined_contamination"][
                    "upper_95_rule_of_three"
                ],
                "bootstrap_summary": report["scene_bootstrap_summary"],
                "leave_one_scene_out_summary": report["leave_one_scene_out_summary"],
                "outputs": report["outputs"],
                "failures": report["failures"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
