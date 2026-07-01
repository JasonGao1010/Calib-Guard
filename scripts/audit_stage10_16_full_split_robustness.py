#!/usr/bin/env python3
"""Build the Stage 10.16 full split robustness package.

The audit is deliberately read-only with respect to the frozen policy. It only
counts the Stage 10.12 R0-safe accept bucket under reviewer-facing splits.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
NUSCENES_META = NUSCENES_ROOT / "v1.0-trainval"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
TRANSFER_REPORT = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"
FINAL_AUDIT = OUTPUTS / "stage10_12_full_68298_final_audit_summary.json"
CANDIDATE_CACHE = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
VISIBILITY_PROBE = OUTPUTS / "stage10_12_full_68298_visibility_guided_probe.jsonl"
FRONT_SENSOR_CACHE = OUTPUTS / "stage10_12_full_68298_v5_full_sensor.jsonl"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

REPORT = OUTPUTS / "stage10_16_full_split_robustness_report.json"
TABLE = OUTPUTS / "stage10_16_full_split_robustness_table.csv"
AUDIT_MD = OUTPUTS / "stage10_16_full_split_robustness_audit.md"

LABELS = ("beneficial", "harmful", "no_risk_change")
ACCEPT_BUCKET = "R0_safe_accept"
STAGE = "stage10_16_full_split_robustness_package"
STATUS_MARKER = "stage10_17_paper_ablation_and_baseline_package"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def quantile(values: list[float], q: float) -> float | None:
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return round(result, digits)


def label(row: dict[str, Any]) -> str:
    value = str(row.get("R0_label_for_audit") or "")
    return value if value in LABELS else "missing"


def is_accept(row: dict[str, Any]) -> bool:
    return row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [row for row in rows if is_accept(row)]
    accept_counts = Counter(label(row) for row in accepted)
    all_counts = Counter(label(row) for row in rows)
    beneficial_total = int(all_counts.get("beneficial", 0))
    accept_beneficial = int(accept_counts.get("beneficial", 0))
    return {
        "candidate_rows": len(rows),
        "candidate_label_counts": {name: int(all_counts.get(name, 0)) for name in LABELS},
        "r0_safe_accept_rows": len(accepted),
        "label_counts": {name: int(accept_counts.get(name, 0)) for name in LABELS},
        "beneficial": accept_beneficial,
        "harmful": int(accept_counts.get("harmful", 0)),
        "no_risk_change": int(accept_counts.get("no_risk_change", 0)),
        "accept_rate_within_split": round(len(accepted) / len(rows), 6) if rows else None,
        "r0_beneficial_coverage": (
            round(accept_beneficial / beneficial_total, 6) if beneficial_total else None
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stable_scene_fold(scene_token: str) -> str:
    digest = hashlib.sha1(scene_token.encode("utf-8")).hexdigest()
    return "ABCD"[int(digest[:8], 16) % 4]


def parse_log_hour(logfile: str) -> int | None:
    # Example: n015-2018-11-21-19-38-26+0800.
    parts = logfile.split("-")
    if len(parts) < 6:
        return None
    try:
        return int(parts[4])
    except ValueError:
        return None


def load_scene_metadata() -> dict[str, dict[str, Any]]:
    sample_path = NUSCENES_META / "sample.json"
    scene_path = NUSCENES_META / "scene.json"
    log_path = NUSCENES_META / "log.json"
    if not (sample_path.exists() and scene_path.exists() and log_path.exists()):
        return {}

    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    scenes = {row["token"]: row for row in json.loads(scene_path.read_text(encoding="utf-8"))}
    logs = {row["token"]: row for row in json.loads(log_path.read_text(encoding="utf-8"))}
    meta: dict[str, dict[str, Any]] = {}
    for sample in samples:
        scene = scenes.get(sample.get("scene_token"))
        if not scene:
            continue
        log = logs.get(scene.get("log_token"), {})
        description = str(scene.get("description") or "")
        desc_lower = description.lower()
        logfile = str(log.get("logfile") or "")
        hour = parse_log_hour(logfile)
        night = "night" in desc_lower or (hour is not None and (hour >= 19 or hour < 6))
        rain = bool(re.search(r"\brain\b|rain,|rain\.|after rain|wet", desc_lower))
        scene_token = str(scene.get("token") or "")
        meta[str(sample.get("token") or "")] = {
            "scene_token": scene_token,
            "scene_name": scene.get("name"),
            "scene_description": description,
            "logfile": logfile,
            "location": log.get("location"),
            "hour": hour,
            "illumination_split": "night" if night else "day",
            "weather_split": "rain" if rain else "normal",
            "scene_fold": f"scene_split_{stable_scene_fold(scene_token)}" if scene_token else "scene_unknown",
        }
    return meta


def load_target_density(sample_tokens: set[str]) -> dict[str, dict[str, Any]]:
    density: dict[str, dict[str, Any]] = {}
    for path in (TRAIN_INFO, VAL_INFO):
        if not path.exists():
            continue
        with path.open("rb") as handle:
            infos = pickle.load(handle)
        if isinstance(infos, dict):
            infos = infos.get("infos") or []
        for row in infos:
            token = str(row.get("token") or "")
            if token not in sample_tokens:
                continue
            gt_boxes = row.get("gt_boxes")
            num_lidar_pts = row.get("num_lidar_pts")
            try:
                gt_count = int(len(gt_boxes))
            except TypeError:
                gt_count = 0
            try:
                lidar_points = int(sum(int(x) for x in num_lidar_pts))
            except TypeError:
                lidar_points = 0
            density[token] = {"gt_count": gt_count, "gt_lidar_points": lidar_points}
    return density


def load_candidate_magnitude(candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(CANDIDATE_CACHE) or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            continue
        perturb = row.get("perturbation") or {}
        angle = abs(num(perturb.get("sampled_angle_error_deg")))
        trans = abs(num(perturb.get("sampled_trans_error_m")))
        angle_range = max(abs(num(perturb.get("angle_range_deg"), 1.0)), 1e-9)
        trans_range = max(abs(num(perturb.get("trans_range_m"), 0.1)), 1e-9)
        magnitude = math.sqrt((angle / angle_range) ** 2 + (trans / trans_range) ** 2)
        result[candidate_id] = {
            "angle_error_abs_deg": angle,
            "translation_error_m": trans,
            "normalized_candidate_magnitude": magnitude,
            "seed": perturb.get("seed"),
        }
    return result


def load_visibility(candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(VISIBILITY_PROBE) or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            continue
        scores = row.get("v6_visibility_guided_scores") or {}
        best_camera = str(row.get("best_support_camera") or "")
        result[candidate_id] = {
            "best_support_camera": best_camera,
            "max_candidate_support_fraction": num(scores.get("max_candidate_support_fraction")),
            "max_candidate_target_fraction": num(scores.get("max_candidate_target_fraction")),
            "best_candidate_projected_points": num(scores.get("best_candidate_projected_points")),
            "support_camera_count_ge_0_20": num(scores.get("support_camera_count_ge_0_20")),
        }
    return result


def load_front_visibility(candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(FRONT_SENSOR_CACHE) or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            continue
        summary = row.get("semantic_region_summary") or {}
        image_target = ((row.get("image_feature_summary") or {}).get("target") or {})
        vector = row.get("frozen_feature_vector") or {}
        target_tokens = num(summary.get("target_token_count"))
        target_area = num(summary.get("target_area_ratio_sum"))
        target_coverage = num(image_target.get("coverage"))
        candidate_target_points = num(vector.get("v4.candidate_target_points"))
        result[candidate_id] = {
            "front_target_token_count": target_tokens,
            "front_target_area_ratio_sum": target_area,
            "front_image_target_coverage": target_coverage,
            "front_candidate_target_points": candidate_target_points,
            "front_visible_proxy": bool(
                target_tokens >= 1.0
                and (target_area >= 0.005 or target_coverage >= 0.001 or candidate_target_points >= 1.0)
            ),
        }
    return result


def attach_split_features(rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_ids = {str(row.get("candidate_id") or "") for row in rows}
    sample_tokens = {str(row.get("sample_token") or "") for row in rows}
    scene_meta = load_scene_metadata()
    target_density = load_target_density(sample_tokens)
    candidate_magnitude = load_candidate_magnitude(candidate_ids)
    visibility = load_visibility(candidate_ids)
    front_visibility = load_front_visibility(candidate_ids)

    magnitudes = [
        item["normalized_candidate_magnitude"]
        for item in candidate_magnitude.values()
        if math.isfinite(item["normalized_candidate_magnitude"])
    ]
    magnitude_median = quantile(magnitudes, 0.5)
    gt_counts = [item["gt_count"] for item in target_density.values()]
    gt_median = quantile([float(x) for x in gt_counts], 0.5)
    nonfront_support_values = [
        item["max_candidate_support_fraction"]
        for item in visibility.values()
        if math.isfinite(item["max_candidate_support_fraction"])
    ]
    nonfront_support_median = quantile(nonfront_support_values, 0.5)

    for row in rows:
        cid = str(row.get("candidate_id") or "")
        token = str(row.get("sample_token") or "")
        row["_scene_meta"] = scene_meta.get(token) or {}
        row["_target_density"] = target_density.get(token) or {}
        row["_candidate_magnitude"] = candidate_magnitude.get(cid) or {}
        row["_visibility"] = visibility.get(cid) or {}
        row["_front_visibility"] = front_visibility.get(cid) or {}

    return {
        "scene_metadata_coverage": len({row.get("sample_token") for row in rows if row.get("_scene_meta")})
        / len(sample_tokens)
        if sample_tokens
        else 0.0,
        "target_density_coverage": len({row.get("sample_token") for row in rows if row.get("_target_density")})
        / len(sample_tokens)
        if sample_tokens
        else 0.0,
        "candidate_magnitude_coverage": len(candidate_magnitude) / len(candidate_ids) if candidate_ids else 0.0,
        "nonfront_visibility_coverage": len(visibility) / len(candidate_ids) if candidate_ids else 0.0,
        "front_visibility_coverage": len(front_visibility) / len(candidate_ids) if candidate_ids else 0.0,
        "candidate_magnitude_median": round_float(magnitude_median),
        "target_gt_count_median": round_float(gt_median),
        "nonfront_support_fraction_median": round_float(nonfront_support_median),
    }


def row_split_memberships(
    row: dict[str, Any],
    thresholds: dict[str, Any],
) -> list[tuple[str, str, str]]:
    scene = row.get("_scene_meta") or {}
    target = row.get("_target_density") or {}
    magnitude = row.get("_candidate_magnitude") or {}
    vis = row.get("_visibility") or {}
    front = row.get("_front_visibility") or {}
    missing = set(row.get("stage10_12_missing_evidence_reasons") or [])

    memberships: list[tuple[str, str, str]] = [
        ("overall", "full_all", "All 68,298 Stage 10.12 frozen-policy candidates."),
        (
            "illumination",
            str(scene.get("illumination_split") or "illumination_unknown"),
            "night if scene description says night or log hour is >=19/<6; day otherwise.",
        ),
        (
            "weather",
            str(scene.get("weather_split") or "weather_unknown"),
            "rain if scene description mentions rain/wet/after rain; normal otherwise.",
        ),
        (
            "scene_fold",
            str(scene.get("scene_fold") or "scene_unknown"),
            "Four deterministic scene-token hash folds; rows from the same scene stay in one split.",
        ),
        (
            "temporal",
            "temporal_missing" if "temporal_incomplete" in missing else "temporal_complete",
            "temporal_missing means the full 3-frame evidence contract was incomplete and stayed defer.",
        ),
    ]

    mag_value = magnitude.get("normalized_candidate_magnitude")
    mag_median = thresholds.get("candidate_magnitude_median")
    if mag_value is None or mag_median is None:
        mag_split = "candidate_magnitude_unknown"
    elif num(mag_value) >= num(mag_median):
        mag_split = "high_candidate_magnitude"
    else:
        mag_split = "low_candidate_magnitude"
    memberships.append(
        (
            "candidate_magnitude",
            mag_split,
            "High/low split by median normalized BEVCalib sampled perturbation magnitude.",
        )
    )

    gt_count = target.get("gt_count")
    gt_median = thresholds.get("target_gt_count_median")
    if gt_count is None or gt_median is None:
        target_split = "target_density_unknown"
    elif num(gt_count) >= num(gt_median):
        target_split = "target_rich"
    else:
        target_split = "target_sparse"
    memberships.append(
        (
            "target_density",
            target_split,
            "Target-rich/sparse split by median GT object count per nuScenes sample; used only for audit stratification.",
        )
    )

    if front:
        front_split = "front_visible_proxy" if front.get("front_visible_proxy") else "front_weak_or_absent_proxy"
    else:
        front_split = "front_visibility_unknown"
    memberships.append(
        (
            "front_visibility",
            front_split,
            "CAM_FRONT frozen semantic target/token proxy from Stage 9 v5 full-sensor cache.",
        )
    )

    support = vis.get("max_candidate_support_fraction")
    support_median = thresholds.get("nonfront_support_fraction_median")
    if support is None or support_median is None:
        nonfront_split = "nonfront_support_unknown"
    elif num(support) >= num(support_median):
        nonfront_split = "non_front_dominant_proxy"
    else:
        nonfront_split = "non_front_not_dominant_proxy"
    memberships.append(
        (
            "nonfront_support",
            nonfront_split,
            "Non-front dominant proxy from best non-front support fraction in visibility-guided probe.",
        )
    )

    camera = str(vis.get("best_support_camera") or "camera_unknown")
    memberships.append(
        (
            "camera_dominance",
            camera,
            "Best non-front support camera from the full visibility-guided probe.",
        )
    )
    return memberships


def build_split_table(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for family, split_name, definition in row_split_memberships(row, thresholds):
            buckets[(family, split_name, definition)].append(row)

    preferred_order = [
        ("overall", "full_all"),
        ("illumination", "day"),
        ("illumination", "night"),
        ("weather", "rain"),
        ("weather", "normal"),
        ("front_visibility", "front_visible_proxy"),
        ("front_visibility", "front_weak_or_absent_proxy"),
        ("nonfront_support", "non_front_dominant_proxy"),
        ("nonfront_support", "non_front_not_dominant_proxy"),
        ("temporal", "temporal_complete"),
        ("temporal", "temporal_missing"),
        ("candidate_magnitude", "high_candidate_magnitude"),
        ("candidate_magnitude", "low_candidate_magnitude"),
        ("target_density", "target_rich"),
        ("target_density", "target_sparse"),
        ("scene_fold", "scene_split_A"),
        ("scene_fold", "scene_split_B"),
        ("scene_fold", "scene_split_C"),
        ("scene_fold", "scene_split_D"),
        ("camera_dominance", "CAM_FRONT_LEFT"),
        ("camera_dominance", "CAM_FRONT_RIGHT"),
        ("camera_dominance", "CAM_BACK_LEFT"),
        ("camera_dominance", "CAM_BACK"),
        ("camera_dominance", "CAM_BACK_RIGHT"),
    ]
    order = {item: index for index, item in enumerate(preferred_order)}

    table_rows: list[dict[str, Any]] = []
    for (family, split_name, definition), members in sorted(
        buckets.items(), key=lambda item: (order.get((item[0][0], item[0][1]), 10_000), item[0][0], item[0][1])
    ):
        item = {
            "split_family": family,
            "split_name": split_name,
            "split_definition": definition,
        }
        stats = metric(members)
        item.update(
            {
                "candidate_rows": stats["candidate_rows"],
                "candidate_beneficial": stats["candidate_label_counts"]["beneficial"],
                "candidate_harmful": stats["candidate_label_counts"]["harmful"],
                "candidate_no_risk": stats["candidate_label_counts"]["no_risk_change"],
                "r0_safe_accept_rows": stats["r0_safe_accept_rows"],
                "beneficial": stats["beneficial"],
                "harmful": stats["harmful"],
                "no_risk_change": stats["no_risk_change"],
                "accept_rate_within_split": stats["accept_rate_within_split"],
                "r0_beneficial_coverage": stats["r0_beneficial_coverage"],
            }
        )
        table_rows.append(item)
    return table_rows


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 10.16 full split robustness package",
        "",
        "This audit stratifies the frozen Stage 10.12 R0-safe accept bucket. It does not change the policy, relax defer, or add recovery accepts.",
        "",
        "| split | candidate rows | R0-safe beneficial | harmful | no-risk |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    paper_names = set(report["paper_table_split_names"])
    for row in report["split_robustness_table"]:
        if row["split_name"] not in paper_names:
            continue
        lines.append(
            f"| {row['split_name']} | {row['candidate_rows']} | {row['beneficial']} | "
            f"{row['harmful']} | {row['no_risk_change']} |"
        )
    checks = report["stage10_16_checks"]
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            f"- Full R0-safe accept remains: {checks['full_all_accept_beneficial']}/"
            f"{checks['full_all_accept_harmful']}/{checks['full_all_accept_no_risk']}",
            f"- Non-empty split rows with accepted cases all zero-contamination: {checks['all_nonempty_accept_splits_zero_contamination']}",
            f"- Accept rows changed: {report['claim_boundary']['accept_rows_changed']}",
            f"- Status note: {report['status_note']}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    policy = read_json(POLICY_TABLE)
    transfer = read_json(TRANSFER_REPORT)
    final_audit = read_json(FINAL_AUDIT)
    rows = list(policy.get("rows") or [])
    thresholds = attach_split_features(rows) if rows else {}
    split_table = build_split_table(rows, thresholds) if rows else []
    write_csv(TABLE, split_table)

    full_row = next((row for row in split_table if row["split_family"] == "overall" and row["split_name"] == "full_all"), {})
    accepted_splits = [row for row in split_table if int(row["r0_safe_accept_rows"] or 0) > 0]
    contaminated = [
        row
        for row in accepted_splits
        if int(row["harmful"] or 0) != 0 or int(row["no_risk_change"] or 0) != 0
    ]
    paper_table_split_names = [
        "full_all",
        "day",
        "night",
        "rain",
        "normal",
        "front_visible_proxy",
        "front_weak_or_absent_proxy",
        "non_front_dominant_proxy",
        "non_front_not_dominant_proxy",
        "temporal_complete",
        "temporal_missing",
        "high_candidate_magnitude",
        "low_candidate_magnitude",
        "target_rich",
        "target_sparse",
        "scene_split_A",
        "scene_split_B",
        "scene_split_C",
        "scene_split_D",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",
        "CAM_BACK",
        "CAM_BACK_RIGHT",
    ]

    failures: list[str] = []
    if not policy.get("ready") or len(rows) != 68298:
        failures.append(f"missing or incomplete Stage 10.12 policy table: {rel(POLICY_TABLE)}")
    if not transfer.get("ready"):
        failures.append(f"missing Stage 10.12 transfer report: {rel(TRANSFER_REPORT)}")
    if not final_audit.get("ready"):
        failures.append(f"missing Stage 10.12 final audit: {rel(FINAL_AUDIT)}")
    if contaminated:
        failures.append("one or more accepted split rows contain harmful or no-risk accepted cases")

    checks = {
        "source_is_stage10_12_full_transfer": bool(
            transfer.get("ready")
            and transfer.get("source_scope") == "full_68298_frozen_transfer"
            and int(transfer.get("validation_rows", 0) or 0) == 68298
        ),
        "full_rows": len(rows),
        "full_rows_match_expected": len(rows) == 68298,
        "full_all_accept_beneficial": int(full_row.get("beneficial", 0) or 0),
        "full_all_accept_harmful": int(full_row.get("harmful", 0) or 0),
        "full_all_accept_no_risk": int(full_row.get("no_risk_change", 0) or 0),
        "full_all_matches_332_0_0": (
            int(full_row.get("beneficial", 0) or 0) == 332
            and int(full_row.get("harmful", 0) or 0) == 0
            and int(full_row.get("no_risk_change", 0) or 0) == 0
        ),
        "split_rows": len(split_table),
        "nonempty_split_rows": sum(1 for row in split_table if int(row["candidate_rows"] or 0) > 0),
        "splits_with_accept_rows": len(accepted_splits),
        "all_nonempty_accept_splits_zero_contamination": not contaminated,
        "labels_used_for_policy_execution": False,
        "accept_policy_changed": False,
        "defer_recovery_started": False,
        "auxiliary_split_coverage": thresholds,
    }
    ready = (
        not failures
        and checks["source_is_stage10_12_full_transfer"]
        and checks["full_rows_match_expected"]
        and checks["full_all_matches_332_0_0"]
        and checks["all_nonempty_accept_splits_zero_contamination"]
    )
    report = {
        "schema_version": "calibguard.stage10_16_full_split_robustness.v1",
        "ready": ready,
        "stage": STAGE,
        "inputs": {
            "policy_table": rel(POLICY_TABLE),
            "transfer_report": rel(TRANSFER_REPORT),
            "final_audit": rel(FINAL_AUDIT),
            "candidate_cache": str(CANDIDATE_CACHE),
            "nuscenes_metadata": str(NUSCENES_META),
            "visibility_probe": rel(VISIBILITY_PROBE),
            "front_sensor_cache": rel(FRONT_SENSOR_CACHE),
            "train_info": str(TRAIN_INFO),
            "val_info": str(VAL_INFO),
        },
        "outputs": {
            "report": rel(REPORT),
            "split_table": rel(TABLE),
            "audit_markdown": rel(AUDIT_MD),
        },
        "split_robustness_table": split_table,
        "paper_table_split_names": paper_table_split_names,
        "stage10_16_checks": checks,
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "recovery_accepts_added": False,
            "rule_search_or_threshold_relaxation_started": False,
            "labels_used_for_policy_execution": False,
            "split_metadata_used_only_for_audit": True,
            "main_claim_remains_332_0_0": True,
            "stage10_16_is_robustness_table_not_recovery": True,
        },
        "research_judgment": (
            "The full-pool 332/0/0 result remains unchanged, and all non-empty split "
            "rows with accepted candidates preserve zero harmful and zero no-risk contamination. "
            "This strengthens the paper table without expanding accept."
        ),
        "status_note": STATUS_MARKER,
        "failures": failures,
    }
    return report


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    AUDIT_MD.write_text(build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "stage": report["stage"],
                "stage10_16_checks": report["stage10_16_checks"],
                "paper_table_preview": [
                    {
                        "split": row["split_name"],
                        "candidate_rows": row["candidate_rows"],
                        "beneficial": row["beneficial"],
                        "harmful": row["harmful"],
                        "no_risk_change": row["no_risk_change"],
                    }
                    for row in report["split_robustness_table"]
                    if row["split_name"] in report["paper_table_split_names"]
                ],
                "status_note": report["status_note"],
                "outputs": report["outputs"],
                "failures": report["failures"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
