#!/usr/bin/env python3
"""Audit whether the locked accepted updates are non-trivial.

Stage 10.20 is audit-only.  It reads the Stage 10.19 locked candidate audit,
joins pre-existing geometric/metadata evidence, and writes summary tables for
the accepted 332 beneficial updates.  It does not change policy actions, search
thresholds, rerun downstream evaluation, or add accepted rows.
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

LOCKED_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_19_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
EFFECT_LABEL_REPORT = OUTPUTS / "stage5_risk_optimal_effect_labels_report.json"
RAW_GEOMETRIC = OUTPUTS / "stage10_12_full_68298_v3_raw_geometric.jsonl"
DIRECT_MANIFEST = OUTPUTS / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

REPORT = OUTPUTS / "stage10_20_accepted_update_nontriviality_report.json"
AUDIT_MD = OUTPUTS / "stage10_20_accepted_update_nontriviality.md"
ACCEPTED_METRICS = OUTPUTS / "stage10_20_accepted_update_metrics.csv"
MAGNITUDE_BINS = OUTPUTS / "stage10_20_update_magnitude_bins.csv"
DIRECT_UPDATE_SPACE = OUTPUTS / "stage10_20_direct_writeback_update_space.csv"

EXPECTED_ROWS = 68298
EXPECTED_ACCEPTED = 332
LABELS = ("beneficial", "harmful", "no_risk_change")
BUCKETS = ("near_zero", "small_nonzero", "medium", "large", "unknown")
TIGHTENING_THRESHOLDS = (-0.001, -0.0025, -0.005, -0.01, -0.02)
STAGE = "stage10_20_accepted_update_nontriviality_audit"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("", encoding="utf-8")
        return
    names = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def num(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def round_float(value: Any, digits: int = 6) -> float | None:
    value = num(value)
    return round(value, digits) if value is not None else None


def quantile(values: list[float], q: float) -> float | None:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    pos = (len(clean) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return clean[lo]
    return clean[lo] * (hi - pos) + clean[hi] * (pos - lo)


def stats(values: list[float]) -> dict[str, Any]:
    clean = [value for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return {
            "n": 0,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    return {
        "n": len(clean),
        "min": round_float(min(clean), 12),
        "p05": round_float(quantile(clean, 0.05), 12),
        "p25": round_float(quantile(clean, 0.25), 12),
        "median": round_float(quantile(clean, 0.50), 12),
        "p75": round_float(quantile(clean, 0.75), 12),
        "p95": round_float(quantile(clean, 0.95), 12),
        "max": round_float(max(clean), 12),
    }


def label_name(value: Any) -> str:
    value = str(value or "")
    return value if value in LABELS else "missing"


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label_name(row.get("offline_label")) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def parse_sample_token(candidate_id: str) -> str:
    match = re.match(r"^nuscenes_([0-9a-f]{32})_", candidate_id)
    return match.group(1) if match else ""


def matmul4(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def inv_se3(matrix: list[list[float]]) -> list[list[float]]:
    rot = [[float(matrix[i][j]) for j in range(3)] for i in range(3)]
    rot_t = [[rot[j][i] for j in range(3)] for i in range(3)]
    trans = [float(matrix[i][3]) for i in range(3)]
    out = [[0.0 for _ in range(4)] for _ in range(4)]
    for i in range(3):
        for j in range(3):
            out[i][j] = rot_t[i][j]
        out[i][3] = -sum(rot_t[i][k] * trans[k] for k in range(3))
    out[3][3] = 1.0
    return out


def pose_delta(T_base: Any, T_prop: Any) -> tuple[float | None, float | None]:
    if not isinstance(T_base, list) or not isinstance(T_prop, list):
        return None, None
    try:
        delta = matmul4(inv_se3(T_base), T_prop)
        trace = delta[0][0] + delta[1][1] + delta[2][2]
        cos_angle = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
        rotation_deg = math.degrees(math.acos(cos_angle))
        translation_m = math.sqrt(sum(float(delta[i][3]) ** 2 for i in range(3)))
    except (TypeError, ValueError, IndexError):
        return None, None
    return rotation_deg, translation_m


def magnitude_bucket(rotation_deg: float | None, translation_m: float | None, reprojection_px: float | None) -> str:
    if rotation_deg is None or translation_m is None or reprojection_px is None:
        return "unknown"
    if rotation_deg < 0.05 and translation_m < 0.01 and reprojection_px < 5.0:
        return "near_zero"
    if rotation_deg < 0.25 and translation_m < 0.03 and reprojection_px < 10.0:
        return "small_nonzero"
    if rotation_deg < 0.75 and translation_m < 0.10 and reprojection_px < 30.0:
        return "medium"
    return "large"


def stable_scene_fold(scene_token: str) -> str:
    digest = hashlib.sha1(scene_token.encode("utf-8")).hexdigest()
    return "ABCD"[int(digest[:8], 16) % 4]


def parse_log_hour(logfile: str) -> int | None:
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

    metadata: dict[str, dict[str, Any]] = {}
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
        metadata[str(sample.get("token") or "")] = {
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
    return metadata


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


def load_locked_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in iter_jsonl(LOCKED_AUDIT):
        rotation_deg, translation_m = pose_delta(item.get("T_base"), item.get("T_prop"))
        candidate_id = str(item.get("candidate_id") or "")
        delta_h = num(item.get("DeltaH"))
        rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": parse_sample_token(candidate_id),
                "action": str(item.get("action") or ""),
                "bucket": str(item.get("bucket") or ""),
                "offline_label": label_name(item.get("offline_label")),
                "DeltaH": delta_h,
                "distance_to_zero": abs(delta_h) if delta_h is not None else None,
                "rotation_deg": rotation_deg,
                "translation_m": translation_m,
            }
        )
    return rows


def load_raw_geometric(candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not RAW_GEOMETRIC.exists():
        return result
    for row in iter_jsonl(RAW_GEOMETRIC):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            continue
        pixel = row.get("pixel_shift_evidence") or {}
        context = row.get("global_context") or {}
        result[candidate_id] = {
            "sample_token": str(row.get("sample_token") or ""),
            "split": str(row.get("split") or ""),
            "reprojection_shift_px": num(pixel.get("shift_p90_mean_px")),
            "reprojection_shift_q90_px": num(pixel.get("shift_p90_q90_px")),
            "semantic_boundary_crossing_rate": num(pixel.get("semantic_boundary_crossing_rate")),
            "v3_rotation_delta_deg": num(context.get("rotation_delta_deg")),
            "v3_translation_delta_m": num(context.get("translation_delta_m")),
        }
    return result


def load_direct_manifest(candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not DIRECT_MANIFEST.exists():
        return result
    for row in iter_jsonl(DIRECT_MANIFEST):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            continue
        signed = num(row.get("projection_delta_median_px"))
        result[candidate_id] = {
            "sample_token": str(row.get("sample_token") or ""),
            "split": str(row.get("split") or ""),
            "projection_delta_median_px": signed,
            "projection_delta_median_abs_px": abs(signed) if signed is not None else None,
            "fusion_grid_delta": num(row.get("fusion_grid_delta")),
            "upstream_score": num(row.get("upstream_score")),
            "upstream_score_bin": row.get("upstream_score_bin"),
        }
    return result


def attach_metadata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_ids = {row["candidate_id"] for row in rows}
    raw = load_raw_geometric(candidate_ids)
    direct = load_direct_manifest(candidate_ids)

    for row in rows:
        candidate_id = row["candidate_id"]
        raw_item = raw.get(candidate_id) or {}
        direct_item = direct.get(candidate_id) or {}
        if raw_item.get("sample_token"):
            row["sample_token"] = raw_item["sample_token"]
        elif direct_item.get("sample_token"):
            row["sample_token"] = direct_item["sample_token"]
        row["split"] = raw_item.get("split") or direct_item.get("split") or ""
        row["reprojection_shift_px"] = raw_item.get("reprojection_shift_px")
        row["reprojection_shift_q90_px"] = raw_item.get("reprojection_shift_q90_px")
        row["semantic_boundary_crossing_rate"] = raw_item.get("semantic_boundary_crossing_rate")
        row["projection_delta_median_px"] = direct_item.get("projection_delta_median_px")
        row["projection_delta_median_abs_px"] = direct_item.get("projection_delta_median_abs_px")
        row["fusion_grid_delta"] = direct_item.get("fusion_grid_delta")
        row["upstream_score"] = direct_item.get("upstream_score")
        row["upstream_score_bin"] = direct_item.get("upstream_score_bin")
        row["update_magnitude_bucket"] = magnitude_bucket(
            row.get("rotation_deg"),
            row.get("translation_m"),
            row.get("reprojection_shift_px"),
        )

    sample_tokens = {str(row.get("sample_token") or "") for row in rows if row.get("sample_token")}
    scene_metadata = load_scene_metadata()
    target_density = load_target_density(sample_tokens)
    gt_counts = [float(item["gt_count"]) for item in target_density.values()]
    gt_median = quantile(gt_counts, 0.5)

    for row in rows:
        token = str(row.get("sample_token") or "")
        scene = scene_metadata.get(token) or {}
        density = target_density.get(token) or {}
        row["illumination_split"] = scene.get("illumination_split") or "illumination_unknown"
        row["weather_split"] = scene.get("weather_split") or "weather_unknown"
        row["scene_fold"] = scene.get("scene_fold") or "scene_unknown"
        row["scene_name"] = scene.get("scene_name") or ""
        row["gt_count"] = density.get("gt_count")
        row["gt_lidar_points"] = density.get("gt_lidar_points")
        gt_count = density.get("gt_count")
        if gt_count is None or gt_median is None:
            row["target_density_split"] = "target_density_unknown"
        elif float(gt_count) >= gt_median:
            row["target_density_split"] = "target_rich"
        else:
            row["target_density_split"] = "target_sparse"

    return {
        "raw_geometric_rows_joined": len(raw),
        "direct_manifest_rows_joined": len(direct),
        "scene_metadata_sample_coverage": round(
            len({row.get("sample_token") for row in rows if row.get("sample_token") in scene_metadata})
            / len(sample_tokens),
            6,
        )
        if sample_tokens
        else 0.0,
        "target_density_sample_coverage": round(
            len({row.get("sample_token") for row in rows if row.get("sample_token") in target_density})
            / len(sample_tokens),
            6,
        )
        if sample_tokens
        else 0.0,
        "target_gt_count_median": round_float(gt_median),
    }


def csv_value(value: Any) -> Any:
    if isinstance(value, float):
        return round_float(value, 12)
    if value is None:
        return ""
    return value


def build_direct_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        result.append(
            {
                "candidate_id": row["candidate_id"],
                "sample_token": row.get("sample_token", ""),
                "split": row.get("split", ""),
                "action": row.get("action", ""),
                "accepted_by_rule": row.get("action") == "accept",
                "policy_bucket": row.get("bucket", ""),
                "offline_label": row.get("offline_label", ""),
                "DeltaH": csv_value(row.get("DeltaH")),
                "distance_to_zero": csv_value(row.get("distance_to_zero")),
                "rotation_deg": csv_value(row.get("rotation_deg")),
                "translation_m": csv_value(row.get("translation_m")),
                "reprojection_shift_px": csv_value(row.get("reprojection_shift_px")),
                "reprojection_shift_q90_px": csv_value(row.get("reprojection_shift_q90_px")),
                "projection_delta_median_abs_px": csv_value(row.get("projection_delta_median_abs_px")),
                "update_magnitude_bucket": row.get("update_magnitude_bucket", ""),
                "target_density_split": row.get("target_density_split", ""),
                "illumination_split": row.get("illumination_split", ""),
                "weather_split": row.get("weather_split", ""),
                "scene_fold": row.get("scene_fold", ""),
                "scene_name": row.get("scene_name", ""),
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )
    return result


def build_accepted_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    accepted = [row for row in rows if row.get("action") == "accept"]
    return build_direct_rows(accepted)


def median_for(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [num(row.get(key)) for row in rows]
    return round_float(quantile([value for value in values if value is not None], 0.5), 12)


def build_magnitude_bins(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        members = [row for row in rows if row.get("update_magnitude_bucket") == bucket]
        accepted = [row for row in members if row.get("action") == "accept"]
        direct_counts = label_counts(members)
        accepted_counts = label_counts(accepted)
        table.append(
            {
                "update_magnitude_bucket": bucket,
                "direct_writeback_rows": len(members),
                "direct_beneficial": direct_counts["beneficial"],
                "direct_harmful": direct_counts["harmful"],
                "direct_no_risk": direct_counts["no_risk_change"],
                "accepted_rows": len(accepted),
                "accepted_beneficial": accepted_counts["beneficial"],
                "accepted_harmful": accepted_counts["harmful"],
                "accepted_no_risk": accepted_counts["no_risk_change"],
                "accepted_share_within_bucket": round_float(len(accepted) / len(members), 12) if members else None,
                "accepted_median_DeltaH": median_for(accepted, "DeltaH"),
                "accepted_median_rotation_deg": median_for(accepted, "rotation_deg"),
                "accepted_median_translation_m": median_for(accepted, "translation_m"),
                "accepted_median_reprojection_shift_px": median_for(accepted, "reprojection_shift_px"),
                "direct_median_DeltaH": median_for(members, "DeltaH"),
                "direct_median_rotation_deg": median_for(members, "rotation_deg"),
                "direct_median_translation_m": median_for(members, "translation_m"),
                "direct_median_reprojection_shift_px": median_for(members, "reprojection_shift_px"),
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )
    return table


def split_memberships(row: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [
        ("overall", "full_all", "All locked Stage10.19 candidates."),
        ("target_density", row.get("target_density_split") or "target_density_unknown", "Median GT object count split, audit-only."),
        ("illumination", row.get("illumination_split") or "illumination_unknown", "Stage10.16 day/night metadata definition."),
        ("weather", row.get("weather_split") or "weather_unknown", "Stage10.16 rain/wet metadata definition."),
        ("scene_fold", row.get("scene_fold") or "scene_unknown", "Four deterministic scene-token folds."),
    ]


def build_split_distribution(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for membership in split_memberships(row):
            buckets[membership].append(row)

    preferred = [
        ("overall", "full_all"),
        ("target_density", "target_rich"),
        ("target_density", "target_sparse"),
        ("target_density", "target_density_unknown"),
        ("illumination", "day"),
        ("illumination", "night"),
        ("illumination", "illumination_unknown"),
        ("weather", "normal"),
        ("weather", "rain"),
        ("weather", "weather_unknown"),
        ("scene_fold", "scene_split_A"),
        ("scene_fold", "scene_split_B"),
        ("scene_fold", "scene_split_C"),
        ("scene_fold", "scene_split_D"),
        ("scene_fold", "scene_unknown"),
    ]
    order = {item: idx for idx, item in enumerate(preferred)}
    table: list[dict[str, Any]] = []
    for (family, split_name, definition), members in sorted(
        buckets.items(),
        key=lambda item: (order.get((item[0][0], item[0][1]), 10_000), item[0][0], item[0][1]),
    ):
        accepted = [row for row in members if row.get("action") == "accept"]
        direct_counts = label_counts(members)
        accepted_counts = label_counts(accepted)
        table.append(
            {
                "split_family": family,
                "split_name": split_name,
                "split_definition": definition,
                "candidate_rows": len(members),
                "candidate_beneficial": direct_counts["beneficial"],
                "candidate_harmful": direct_counts["harmful"],
                "candidate_no_risk": direct_counts["no_risk_change"],
                "accepted_rows": len(accepted),
                "accepted_beneficial": accepted_counts["beneficial"],
                "accepted_harmful": accepted_counts["harmful"],
                "accepted_no_risk": accepted_counts["no_risk_change"],
                "accepted_zero_contamination": (
                    accepted_counts["harmful"] == 0 and accepted_counts["no_risk_change"] == 0
                ),
            }
        )
    return table


def build_tightening_sweep(accepted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "deltaH_threshold": threshold,
            "accepted_retained": sum(1 for row in accepted if num(row.get("DeltaH")) is not None and row["DeltaH"] <= threshold),
            "retained_share": round_float(
                sum(1 for row in accepted if num(row.get("DeltaH")) is not None and row["DeltaH"] <= threshold)
                / len(accepted),
                12,
            )
            if accepted
            else None,
            "policy_changed": False,
            "label_redefined": False,
        }
        for threshold in TIGHTENING_THRESHOLDS
    ]


def build_markdown(report: dict[str, Any]) -> str:
    def fmt(value: Any) -> Any:
        return "-" if value is None else value

    accepted = report["accepted_nontriviality"]
    delta_stats = accepted["DeltaH_distribution"]
    pose = accepted["pose_magnitude_distribution"]
    reproj = accepted["reprojection_distribution"]
    lines = [
        "# Stage10.20 accepted update non-triviality audit",
        "",
        "## Judgment",
        "",
        (
            "The locked 332 accepted updates are not a near-zero no-op set. "
            f"Accepted rotation median is {pose['rotation_deg']['median']} deg, "
            f"translation median is {pose['translation_m']['median']} m, and "
            f"main reprojection-shift median is {reproj['shift_p90_mean_px']['median']} px."
        ),
        (
            "All accepted rows remain beneficial under the Stage10.19 lock: "
            f"{accepted['accepted_label_counts']['beneficial']} beneficial / "
            f"{accepted['accepted_label_counts']['harmful']} harmful / "
            f"{accepted['accepted_label_counts']['no_risk_change']} no-risk."
        ),
        "",
        "## DeltaH Tightening Sweep",
        "",
        "| DeltaH threshold | accepted retained | retained share |",
        "| ---: | ---: | ---: |",
    ]
    for row in report["deltaH_tightening_sweep"]:
        lines.append(f"| {row['deltaH_threshold']} | {row['accepted_retained']} | {row['retained_share']} |")
    lines.extend(
        [
            "",
            "## Magnitude Buckets",
            "",
            "| bucket | direct rows | accepted rows | accepted B/H/N | accepted median DeltaH | accepted median reproj px |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["magnitude_bucket_summary"]:
        lines.append(
            f"| {row['update_magnitude_bucket']} | {row['direct_writeback_rows']} | {row['accepted_rows']} | "
            f"{row['accepted_beneficial']}/{row['accepted_harmful']}/{row['accepted_no_risk']} | "
            f"{fmt(row['accepted_median_DeltaH'])} | {fmt(row['accepted_median_reprojection_shift_px'])} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Stage10.20 is audit-only and reads Stage10.19 as the locked source.",
            "- It does not change policy actions, retune thresholds, rerun downstream evaluation, or merge simulated/I2PNet results.",
            "- Tightening thresholds are reported only to diagnose near-threshold artifacts.",
            "",
            f"ready: {report['ready']}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    stage10_19 = read_json(STAGE10_19_REPORT)
    effect_label_report = read_json(EFFECT_LABEL_REPORT)
    rows = load_locked_rows()
    join_summary = attach_metadata(rows)
    accepted = [row for row in rows if row.get("action") == "accept"]
    accepted_counts = label_counts(accepted)
    all_counts = label_counts(rows)

    accepted_near_zero = [row for row in accepted if row.get("update_magnitude_bucket") == "near_zero"]
    accepted_nonzero_any = [row for row in accepted if row.get("update_magnitude_bucket") not in {"near_zero", "unknown"}]
    accepted_pose_and_reproj = [
        row
        for row in accepted
        if num(row.get("rotation_deg")) is not None
        and row["rotation_deg"] >= 0.05
        and num(row.get("translation_m")) is not None
        and row["translation_m"] >= 0.01
        and num(row.get("reprojection_shift_px")) is not None
        and row["reprojection_shift_px"] >= 5.0
    ]

    magnitude_table = build_magnitude_bins(rows)
    split_table = build_split_distribution(rows)
    tightening = build_tightening_sweep(accepted)

    accepted_delta = [row["DeltaH"] for row in accepted if row.get("DeltaH") is not None]
    accepted_distance = [row["distance_to_zero"] for row in accepted if row.get("distance_to_zero") is not None]
    accepted_rotation = [row["rotation_deg"] for row in accepted if row.get("rotation_deg") is not None]
    accepted_translation = [row["translation_m"] for row in accepted if row.get("translation_m") is not None]
    accepted_reproj = [row["reprojection_shift_px"] for row in accepted if row.get("reprojection_shift_px") is not None]
    accepted_reproj_abs = [
        row["projection_delta_median_abs_px"]
        for row in accepted
        if row.get("projection_delta_median_abs_px") is not None
    ]

    failures: list[str] = []
    if len(rows) != EXPECTED_ROWS:
        failures.append(f"expected {EXPECTED_ROWS} locked rows, got {len(rows)}")
    if len(accepted) != EXPECTED_ACCEPTED:
        failures.append(f"expected {EXPECTED_ACCEPTED} accepted rows, got {len(accepted)}")
    if accepted_counts != {"beneficial": 332, "harmful": 0, "no_risk_change": 0}:
        failures.append(f"accepted label counts changed: {accepted_counts}")
    if len(accepted_delta) != len(accepted):
        failures.append("accepted DeltaH coverage is incomplete")
    if len(accepted_rotation) != len(accepted) or len(accepted_translation) != len(accepted):
        failures.append("accepted pose magnitude coverage is incomplete")
    if len(accepted_reproj) != len(accepted):
        failures.append("accepted Stage10.12 v3 reprojection-shift coverage is incomplete")
    if len(accepted_near_zero) >= max(1, int(0.5 * len(accepted))):
        failures.append("accepted updates are concentrated in the near-zero bucket")
    if len(accepted_pose_and_reproj) < 50:
        failures.append("fewer than 50 accepted rows have nonzero pose and reprojection magnitude")

    contaminated_bucket_splits = [
        row
        for row in magnitude_table
        if int(row["accepted_rows"] or 0) > 0
        and (int(row["accepted_harmful"] or 0) != 0 or int(row["accepted_no_risk"] or 0) != 0)
    ]
    contaminated_metadata_splits = [
        row
        for row in split_table
        if int(row["accepted_rows"] or 0) > 0
        and (int(row["accepted_harmful"] or 0) != 0 or int(row["accepted_no_risk"] or 0) != 0)
    ]
    if contaminated_bucket_splits:
        failures.append("one or more magnitude buckets with accepted rows contain harmful/no-risk accepted rows")
    if contaminated_metadata_splits:
        failures.append("one or more metadata splits with accepted rows contain harmful/no-risk accepted rows")

    checks = {
        "stage10_19_ready": bool(stage10_19.get("ready")),
        "effect_label_report_ready": bool(effect_label_report.get("ready")),
        "full_rows_match_expected": len(rows) == EXPECTED_ROWS,
        "accepted_rows_match_expected": len(accepted) == EXPECTED_ACCEPTED,
        "accepted_counts_match_332_0_0": accepted_counts == {"beneficial": 332, "harmful": 0, "no_risk_change": 0},
        "accepted_deltaH_coverage_full": len(accepted_delta) == len(accepted),
        "accepted_pose_coverage_full": len(accepted_rotation) == len(accepted) and len(accepted_translation) == len(accepted),
        "accepted_reprojection_coverage_full": len(accepted_reproj) == len(accepted),
        "accepted_not_concentrated_near_zero": len(accepted_near_zero) < max(1, int(0.5 * len(accepted))),
        "accepted_nonzero_pose_or_reprojection_rows": len(accepted_nonzero_any),
        "accepted_nonzero_pose_and_reprojection_rows": len(accepted_pose_and_reproj),
        "accepted_nonzero_pose_and_reprojection_at_least_50": len(accepted_pose_and_reproj) >= 50,
        "magnitude_splits_zero_contamination": not contaminated_bucket_splits,
        "metadata_splits_zero_contamination": not contaminated_metadata_splits,
        "policy_changed": False,
        "threshold_retuned": False,
        "downstream_rerun": False,
        "labels_used_for_policy_execution": False,
        "stage18d_or_i2pnet_merged": False,
    }

    report = {
        "schema_version": "calibguard.stage10_20_accepted_update_nontriviality.v1",
        "ready": not failures,
        "stage": STAGE,
        "inputs": {
            "locked_candidate_audit": rel(LOCKED_AUDIT),
            "stage10_19_report": rel(STAGE10_19_REPORT),
            "effect_label_report": rel(EFFECT_LABEL_REPORT),
            "raw_geometric": rel(RAW_GEOMETRIC),
            "direct_manifest": rel(DIRECT_MANIFEST),
            "nuscenes_metadata": str(NUSCENES_META),
            "train_info": str(TRAIN_INFO),
            "val_info": str(VAL_INFO),
        },
        "outputs": {
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
            "accepted_update_metrics": rel(ACCEPTED_METRICS),
            "magnitude_bins": rel(MAGNITUDE_BINS),
            "direct_writeback_update_space": rel(DIRECT_UPDATE_SPACE),
        },
        "join_summary": join_summary,
        "full_pool_label_counts": all_counts,
        "accepted_nontriviality": {
            "accepted_rows": len(accepted),
            "accepted_label_counts": accepted_counts,
            "DeltaH_distribution": stats(accepted_delta),
            "distance_to_zero_distribution": stats(accepted_distance),
            "pose_magnitude_distribution": {
                "rotation_deg": stats(accepted_rotation),
                "translation_m": stats(accepted_translation),
            },
            "reprojection_distribution": {
                "shift_p90_mean_px": stats(accepted_reproj),
                "direct_manifest_projection_delta_abs_px": stats(accepted_reproj_abs),
            },
            "near_zero_accepted_rows": len(accepted_near_zero),
            "nonzero_pose_or_reprojection_rows": len(accepted_nonzero_any),
            "nonzero_pose_and_reprojection_rows": len(accepted_pose_and_reproj),
        },
        "deltaH_tightening_sweep": tightening,
        "magnitude_bucket_summary": magnitude_table,
        "metadata_split_distribution": split_table,
        "checks": checks,
        "failures": failures,
        "claim_boundary": {
            "audit_only": True,
            "source_anchor": "Stage10.19 final locked audit",
            "policy_changed": False,
            "threshold_retuned": False,
            "downstream_rerun": False,
            "new_accept_rows_added": False,
            "labels_used_for_policy_execution": False,
            "tightening_sweep_redefines_labels": False,
            "stage18d_or_i2pnet_results_merged": False,
            "observed_clean_not_true_zero_risk": True,
        },
        "input_hashes": {
            "locked_candidate_audit_sha256": sha256_file(LOCKED_AUDIT),
            "raw_geometric_sha256": sha256_file(RAW_GEOMETRIC),
            "direct_manifest_sha256": sha256_file(DIRECT_MANIFEST),
        },
    }
    return report


def main() -> None:
    report = build_report()

    rows = load_locked_rows()
    attach_metadata(rows)
    accepted_rows = build_accepted_rows(rows)
    direct_rows = build_direct_rows(rows)

    direct_fields = [
        "candidate_id",
        "sample_token",
        "split",
        "action",
        "accepted_by_rule",
        "policy_bucket",
        "offline_label",
        "DeltaH",
        "distance_to_zero",
        "rotation_deg",
        "translation_m",
        "reprojection_shift_px",
        "reprojection_shift_q90_px",
        "projection_delta_median_abs_px",
        "update_magnitude_bucket",
        "target_density_split",
        "illumination_split",
        "weather_split",
        "scene_fold",
        "scene_name",
        "policy_changed",
        "labels_used_for_policy_execution",
    ]
    write_csv(ACCEPTED_METRICS, accepted_rows, direct_fields)
    write_csv(DIRECT_UPDATE_SPACE, direct_rows, direct_fields)
    write_csv(MAGNITUDE_BINS, report["magnitude_bucket_summary"])
    write_json(REPORT, report)
    AUDIT_MD.write_text(build_markdown(report), encoding="utf-8")

    print(json.dumps({"ready": report["ready"], "failures": report["failures"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
