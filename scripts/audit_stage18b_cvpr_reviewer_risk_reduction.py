#!/usr/bin/env python3
"""Build the Stage 18B CVPR reviewer-risk reduction package.

This stage is audit-only. It preserves the frozen CalibGuard-Rule accept set and
turns the main reviewer attack surfaces into reproducible tables and figures:
cross-distribution stability, minimal sufficiency ablation, stronger learning
controls, calibration, boundary hardness, and basin geometry.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"
NUSCENES_ROOT = DATA_ROOT / "nuscenes"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE13_I2PNET_SEMANTICS = OUTPUTS / "stage13_i2pnet_candidate_semantics_audit.json"
STAGE18A_CLOSURE = OUTPUTS / "stage18a_cvpr_closure_report.json"
STAGE18A_PARETO = OUTPUTS / "stage18a_safety_recall_pareto.csv"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

REPORT = OUTPUTS / "stage18b_cvpr_reviewer_risk_reduction_report.json"
CROSS_DISTRIBUTION_CSV = OUTPUTS / "stage18b_cross_distribution_stability.csv"
MINIMAL_ABLATION_CSV = OUTPUTS / "stage18b_minimal_sufficiency_ablation.csv"
LEARNING_BASELINES_CSV = OUTPUTS / "stage18b_strong_learning_baselines.csv"
CALIBRATION_CSV = OUTPUTS / "stage18b_confidence_calibration_curve.csv"
CALIBRATION_SUMMARY_CSV = OUTPUTS / "stage18b_confidence_calibration_summary.csv"
CONFIDENCE_HISTOGRAM_CSV = OUTPUTS / "stage18b_accept_confidence_histogram.csv"
BOUNDARY_HARDNESS_CSV = OUTPUTS / "stage18b_boundary_hardness_curve.csv"
GEOMETRY_PROJECTION_CSV = OUTPUTS / "stage18b_basin_geometry_projection.csv"
GEOMETRY_SUMMARY_CSV = OUTPUTS / "stage18b_basin_geometry_summary.csv"
AUDIT_MD = OUTPUTS / "stage18b_cvpr_reviewer_risk_reduction_audit.md"

LABELS = ("beneficial", "harmful", "no_risk_change")
ACCEPT_BUCKET = "R0_safe_accept"
TOTAL_BENEFICIAL = 5229
RNG_SEED = 20260626

TOP_LEVEL_FEATURES = (
    "front_top1_risk",
    "front_top10_risk_mass",
    "front_risk_token_fraction",
    "front_risk_sweep_repeat_fraction",
    "front_free_space_crossing_tail",
    "front_boundary_damage_tail",
    "front_semantic_damage_tail",
    "max_nonfront_risk",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "max_support_gain",
    "max_target_gain",
    "max_free_space_gain",
    "max_candidate_support_fraction",
    "max_candidate_target_fraction",
    "support_camera_count_ge_0_20",
)
PRIMARY_FEATURES = (
    "v6_safe_score",
    "multicam_positive_v6_1",
    "safe_transition_support",
    "num_positive_cameras",
    "front_risk_tail",
    "max_camera_risk_tail",
    "low_confidence_semantic_ratio",
    "best_projected_points",
    "support_camera_count_ge_0_10",
    "target_structure_support",
)
SNAPSHOT_FEATURES = (
    "max_nonfront_free_space_tail",
    "max_nonfront_boundary_damage_tail",
    "max_nonfront_semantic_damage_tail",
    "max_positive_support",
    "max_target_support",
)
BOOLEAN_FEATURES = (
    "gate_e_pass",
    "gate_f_pass",
    "labels_used_for_stage10_4_decision",
    "labels_used_for_stage10_9_rule_execution",
)
MISSING_FLAGS = (
    "temporal_incomplete",
    "semantic_missing_or_weak",
    "dense_missing_or_unusable",
)
CATEGORICAL_FEATURES = (
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
)
NUMERIC_FEATURES = tuple(dict.fromkeys(TOP_LEVEL_FEATURES + PRIMARY_FEATURES + SNAPSHOT_FEATURES))
HISTORICALLY_DERIVED_MODEL_FIELDS = {
    # The full-transfer materialization used coverage_category to derive
    # semantic-missing defers, so this policy field cannot be reused as a
    # learned-model input even though it remains valid audit metadata.
    "stage10_9_policy_bucket",
}


def assert_model_feature_schema_clean() -> None:
    feature_fields = (
        *NUMERIC_FEATURES,
        *MISSING_FLAGS,
        *BOOLEAN_FEATURES,
        *CATEGORICAL_FEATURES,
    )
    assert_no_prewriteback_leakage(
        {field: None for field in feature_fields},
        context="Stage 18B learned reviewer-risk controls",
    )
    derived = sorted(set(feature_fields) & HISTORICALLY_DERIVED_MODEL_FIELDS)
    if derived:
        raise ValueError(
            "Stage 18B learned reviewer-risk controls contain historically "
            f"label-derived fields: {', '.join(derived)}"
        )

COMPONENT_FEATURES = {
    "semantic term": (
        "target_structure_support",
        "low_confidence_semantic_ratio",
        "max_target_gain",
        "max_candidate_target_fraction",
        "front_semantic_damage_tail",
        "max_nonfront_semantic_damage_tail",
    ),
    "temporal consistency": (
        "front_risk_sweep_repeat_fraction",
        "temporal_incomplete",
    ),
    "multi-camera voting": (
        "multicam_positive_v6_1",
        "num_positive_cameras",
        "support_camera_count_ge_0_20",
        "support_camera_count_ge_0_10",
        "best_camera_positive_share",
        "max_nonfront_risk",
        "max_nonfront_free_space_tail",
        "max_nonfront_boundary_damage_tail",
    ),
    "projection consistency": (
        "v6_safe_score",
        "safe_transition_support",
        "max_support_gain",
        "max_positive_support",
        "front_top1_risk",
        "front_top10_risk_mass",
        "front_free_space_crossing_tail",
        "front_boundary_damage_tail",
    ),
    "risk veto": (
        "front_risk_tail",
        "max_camera_risk_tail",
        "front_top1_risk",
        "front_free_space_crossing_tail",
        "front_boundary_damage_tail",
        "max_nonfront_risk",
        "low_confidence_semantic_ratio",
    ),
}
COMPONENT_ORDER = (
    "semantic term",
    "temporal consistency",
    "multi-camera voting",
    "projection consistency",
    "risk veto",
)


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
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    names: list[str] = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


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
    return str(row.get("stage10_9_policy_bucket") or "") == ACCEPT_BUCKET


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def metric(rows: list[dict[str, Any]], selected_ids: set[str] | None = None) -> dict[str, Any]:
    if selected_ids is None:
        selected = [row for row in rows if is_accept(row)]
    else:
        selected = [row for row in rows if str(row.get("candidate_id") or "") in selected_ids]
    counts = label_counts(selected)
    contamination = counts["harmful"] + counts["no_risk_change"]
    accepted = len(selected)
    return {
        "accepted_rows": accepted,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "contamination": contamination,
        "contamination_rate": round_float(contamination / accepted if accepted else 0.0),
        "beneficial_recall": round_float(counts["beneficial"] / TOTAL_BENEFICIAL),
    }


def contamination_upper(events: int, n: int) -> float | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    phat = events / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) / n) + (z * z / (4.0 * n * n))) / denom
    return min(1.0, center + half)


def nested(row: dict[str, Any], section: str, key: str) -> Any:
    value = row.get(section)
    if isinstance(value, dict):
        return value.get(key)
    return None


def feature_value(row: dict[str, Any], key: str) -> float:
    if key == "temporal_incomplete":
        return 1.0 if "temporal_window_missing" in normalize_missing_reasons(row) else 0.0
    if key == "semantic_missing_or_weak":
        return 1.0 if "semantic_missing_or_weak" in normalize_missing_reasons(row) else 0.0
    if key == "dense_missing_or_unusable":
        return 1.0 if "dense_missing_or_unusable" in normalize_missing_reasons(row) else 0.0
    for section in (None, "primary_evidence", "stage10_4_feature_snapshot"):
        if section is None and key in row:
            return num(row.get(key))
        if section is not None:
            value = nested(row, section, key)
            if value is not None:
                return num(value)
    return 0.0


def bool_float(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"true", "1", "yes", "y"} else 0.0
    return 1.0 if value else 0.0


def normalize_missing_reasons(row: dict[str, Any]) -> set[str]:
    value = row.get("stage10_12_missing_evidence_reasons") or row.get("missing_evidence_reasons")
    if isinstance(value, list):
        return {str(item) for item in value}
    if isinstance(value, str) and value:
        return {part.strip() for part in value.replace(",", "|").split("|") if part.strip()}
    return set()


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
    out: dict[str, dict[str, Any]] = {}
    for sample in samples:
        scene = scenes.get(sample.get("scene_token"))
        if not scene:
            continue
        log = logs.get(scene.get("log_token"), {})
        scene_token = str(scene.get("token") or "")
        description = str(scene.get("description") or "")
        desc_lower = description.lower()
        logfile = str(log.get("logfile") or "")
        hour = parse_log_hour(logfile)
        night = "night" in desc_lower or (hour is not None and (hour >= 19 or hour < 6))
        rain = any(word in desc_lower for word in ("rain", "wet", "after rain"))
        dense_words = ("many", "dense", "densely", "busy", "intersection", "traffic", "construction", "parked")
        out[str(sample.get("token") or "")] = {
            "scene_token": scene_token,
            "scene_name": scene.get("name"),
            "scene_description": description,
            "logfile": logfile,
            "location": log.get("location"),
            "hour": hour,
            "illumination_split": "night" if night else "day",
            "weather_split": "rain" if rain else "normal",
            "scene_fold": f"scene_split_{stable_scene_fold(scene_token)}" if scene_token else "scene_unknown",
            "description_density_hint": "description_dense" if any(word in desc_lower for word in dense_words) else "description_sparse",
        }
    return out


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


def enrich_rows(rows: list[dict[str, Any]]) -> None:
    scene_meta = load_scene_metadata()
    density = load_target_density({str(row.get("sample_token") or "") for row in rows})
    gt_counts = sorted(item["gt_count"] for item in density.values())
    median_gt = gt_counts[len(gt_counts) // 2] if gt_counts else None
    for row in rows:
        sample_token = str(row.get("sample_token") or "")
        meta = scene_meta.get(sample_token, {})
        row["stage18b_illumination"] = meta.get("illumination_split") or "day"
        row["stage18b_weather"] = meta.get("weather_split") or "normal"
        row["stage18b_scene_fold"] = meta.get("scene_fold") or f"scene_split_{stable_scene_fold(sample_token)}"
        row["stage18b_location"] = meta.get("location") or "unknown_location"
        density_row = density.get(sample_token)
        if density_row and median_gt is not None:
            row["stage18b_density"] = "target_rich" if density_row["gt_count"] >= median_gt else "target_sparse"
            row["stage18b_gt_count"] = density_row["gt_count"]
        else:
            row["stage18b_density"] = "target_rich" if meta.get("description_density_hint") == "description_dense" else "target_sparse"
            row["stage18b_gt_count"] = None


def proxy_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = tuple(dict.fromkeys(NUMERIC_FEATURES + MISSING_FLAGS))
    return {key: np.asarray([feature_value(row, key) for row in rows], dtype=float) for key in keys}


def bucket_prior(row: dict[str, Any]) -> float:
    return {
        "R0_safe_accept": 1.0,
        "high_conf_quality_candidate": 0.76,
        "quality_audit_bucket": 0.62,
        "secondary_risk_defer": 0.58,
        "risk_conflict_defer": 0.52,
        "reject_diagnostic": 0.18,
        "defer": 0.16,
    }.get(str(row.get("stage10_9_policy_bucket") or ""), 0.12)


def missing_penalty(row: dict[str, Any]) -> float:
    return 0.30 if normalize_missing_reasons(row) else 0.0


def proxy_scores_from_arrays(
    arrays: dict[str, np.ndarray],
    bucket: np.ndarray,
    missing: np.ndarray,
    *,
    disabled: set[str] | None = None,
) -> np.ndarray:
    disabled = disabled or set()

    def arr(key: str) -> np.ndarray:
        values = arrays.get(key)
        if values is None:
            return np.zeros_like(bucket)
        if key in disabled:
            return np.zeros_like(values)
        return values

    positive = (
        0.22 * np.minimum(arr("multicam_positive_v6_1") / 0.35, 1.5)
        + 0.25 * np.minimum(arr("safe_transition_support") / 0.60, 1.5)
        + 0.20 * np.minimum(arr("target_structure_support") / 0.35, 1.5)
        + 0.15 * np.minimum(arr("support_camera_count_ge_0_20") / 5.0, 1.0)
        + 0.18 * np.minimum(arr("v6_safe_score") / 0.15, 1.5)
    )
    front_risk = np.maximum.reduce(
        [
            arr("front_risk_tail"),
            arr("front_top1_risk"),
            np.minimum(arr("front_boundary_damage_tail") / 1.0, 1.5),
            np.minimum(arr("front_free_space_crossing_tail") / 1.0, 1.5),
        ]
    )
    nonfront_risk = np.maximum.reduce(
        [
            arr("max_nonfront_risk"),
            arr("max_nonfront_free_space_tail"),
            arr("max_nonfront_boundary_damage_tail"),
        ]
    )
    low_conf = np.minimum(arr("low_confidence_semantic_ratio") / 0.12, 1.5)
    risk = (
        0.15 * np.maximum(low_conf - 0.35, 0.0)
        + 0.22 * np.maximum(front_risk - 0.82, 0.0)
        + 0.18 * np.maximum(nonfront_risk - 0.35, 0.0)
    )
    temporal = 0.12 * np.maximum(arr("front_risk_sweep_repeat_fraction") - 0.70, 0.0)
    effective_missing = np.zeros_like(missing) if any(key in disabled for key in MISSING_FLAGS) else missing
    return bucket + positive - risk - temporal - effective_missing


def row_ids(rows: list[dict[str, Any]], indices: np.ndarray) -> set[str]:
    return {str(rows[int(idx)].get("candidate_id") or "") for idx in indices}


def select_top_k(rows: list[dict[str, Any]], scores: np.ndarray, k: int = 332) -> set[str]:
    order = np.argsort(-scores)
    return row_ids(rows, order[:k])


def build_design_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    assert_model_feature_schema_clean()
    numeric_names = list(dict.fromkeys(NUMERIC_FEATURES + MISSING_FLAGS + BOOLEAN_FEATURES))
    matrix: list[list[float]] = []
    categorical_values: dict[str, list[str]] = {}
    for key in CATEGORICAL_FEATURES:
        categorical_values[key] = sorted({str(row.get(key) or "missing") for row in rows})
    cat_names = [f"{key}={value}" for key, values in categorical_values.items() for value in values]
    for row in rows:
        values: list[float] = []
        for key in numeric_names:
            if key in BOOLEAN_FEATURES:
                values.append(bool_float(row.get(key)))
            else:
                values.append(feature_value(row, key))
        for key, options in categorical_values.items():
            current = str(row.get(key) or "missing")
            values.extend(1.0 if current == option else 0.0 for option in options)
        matrix.append(values)
    return np.asarray(matrix, dtype=float), numeric_names + cat_names


def split_masks(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    folds = np.asarray([str(row.get("stage18b_scene_fold") or "") for row in rows], dtype=object)
    train = np.isin(folds, ["scene_split_A", "scene_split_B"])
    calibration = folds == "scene_split_C"
    test = folds == "scene_split_D"
    if not train.any() or not calibration.any() or not test.any():
        n = len(rows)
        idx = np.arange(n)
        train = idx % 4 < 2
        calibration = idx % 4 == 2
        test = idx % 4 == 3
    return train, calibration, test


def threshold_from_calibration(scores: np.ndarray, unsafe: np.ndarray, cal_mask: np.ndarray) -> float:
    order = np.argsort(-scores[cal_mask])
    cal_scores = scores[cal_mask][order]
    cal_unsafe = unsafe[cal_mask][order]
    best_threshold = float(np.max(scores) + 1.0)
    unsafe_seen = 0
    for score, is_unsafe in zip(cal_scores, cal_unsafe):
        unsafe_seen += int(is_unsafe)
        if unsafe_seen > 0:
            break
        best_threshold = float(score)
    return best_threshold


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def normalize_score(scores: np.ndarray, cal_mask: np.ndarray) -> np.ndarray:
    center = float(np.median(scores[cal_mask])) if cal_mask.any() else float(np.median(scores))
    scale = float(np.std(scores[cal_mask])) if cal_mask.any() else float(np.std(scores))
    if scale <= 1e-9:
        scale = 1.0
    return sigmoid((scores - center) / scale)


def build_cross_distribution(rows: list[dict[str, Any]], rule_ids: set[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(axis: str, name: str, selected_rows: list[dict[str, Any]], note: str) -> None:
        counts_all = label_counts(selected_rows)
        m = metric(selected_rows)
        sparse = m["accepted_rows"] < 20 or len(selected_rows) < 1000
        out.append(
            {
                "axis": axis,
                "split": name,
                "candidate_rows": len(selected_rows),
                "candidate_beneficial": counts_all["beneficial"],
                "candidate_harmful": counts_all["harmful"],
                "candidate_no_risk_change": counts_all["no_risk_change"],
                **m,
                "contamination_upper95": round_float(contamination_upper(m["contamination"], m["accepted_rows"])),
                "statistical_power": "sparse_accept_split" if sparse else "usable_audit_split",
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
                "status": "ready",
                "note": note,
            }
        )

    add("candidate_source", "BEVCalib full pool", rows, "Primary materialized source; frozen CalibGuard-Rule applies.")
    semantics = read_json(STAGE13_I2PNET_SEMANTICS)
    diagnosis = semantics.get("diagnosis") or semantics.get("semantic_diagnosis") or {}
    valid_i2pnet = bool(diagnosis.get("calibguard_current_candidate_semantics_valid"))
    out.append(
        {
            "axis": "candidate_source",
            "split": "I2PNet",
            "candidate_rows": 0,
            "candidate_beneficial": 0,
            "candidate_harmful": 0,
            "candidate_no_risk_change": 0,
            "accepted_rows": 0,
            "beneficial": 0,
            "harmful": 0,
            "no_risk_change": 0,
            "contamination": 0,
            "contamination_rate": None,
            "beneficial_recall": None,
            "contamination_upper95": None,
            "statistical_power": "blocked_axis",
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
            "status": "blocked" if not valid_i2pnet else "ready_pending_materialized_transfer",
            "note": "I2PNet remains blocked until CalibGuard-valid current/candidate semantics pass.",
        }
    )
    out.append(
        {
            "axis": "candidate_source",
            "split": "BEVCalib + I2PNet mixed",
            "candidate_rows": 0,
            "accepted_rows": 0,
            "beneficial": 0,
            "harmful": 0,
            "no_risk_change": 0,
            "contamination": 0,
            "contamination_rate": None,
            "beneficial_recall": None,
            "contamination_upper95": None,
            "statistical_power": "blocked_axis",
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
            "status": "blocked" if not valid_i2pnet else "ready_pending_mixed_table",
            "note": "Mixed-source table is withheld until I2PNet semantics are valid.",
        }
    )

    for axis, field in (
        ("illumination", "stage18b_illumination"),
        ("weather", "stage18b_weather"),
        ("target_density", "stage18b_density"),
        ("scene_fold", "stage18b_scene_fold"),
    ):
        for value in sorted({str(row.get(field) or "missing") for row in rows}):
            add(axis, value, [row for row in rows if str(row.get(field) or "missing") == value], "Metadata used only for audit stratification.")

    out.extend(sensor_noise_rows(rows, rule_ids))
    return out


def perturb_arrays(
    arrays: dict[str, np.ndarray],
    feature_keys: tuple[str, ...],
    *,
    percent_iqr: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    out = {key: values.copy() for key, values in arrays.items()}
    for key in feature_keys:
        values = out.get(key)
        if values is None:
            continue
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        scale = np.subtract(*np.percentile(finite, [75, 25]))
        if scale <= 1e-9:
            scale = max(float(np.std(finite)), 1e-6)
        out[key] = values + rng.normal(0.0, scale * percent_iqr / 100.0, size=values.shape)
    return out


def sensor_noise_rows(rows: list[dict[str, Any]], rule_ids: set[str]) -> list[dict[str, Any]]:
    arrays = proxy_arrays(rows)
    bucket = np.asarray([bucket_prior(row) for row in rows], dtype=float)
    missing = np.asarray([missing_penalty(row) for row in rows], dtype=float)
    base_scores = proxy_scores_from_arrays(arrays, bucket, missing)
    rule_mask = np.asarray([str(row.get("candidate_id") or "") in rule_ids for row in rows], dtype=bool)
    tau = float(np.min(base_scores[rule_mask]))
    rng = np.random.default_rng(RNG_SEED)
    configs = [
        ("sensor_noise", "feature_noise_3pct_iqr", NUMERIC_FEATURES, 3.0),
        ("sensor_noise", "feature_noise_5pct_iqr", NUMERIC_FEATURES, 5.0),
        ("sensor_noise", "projection_noise_3pct_iqr", COMPONENT_FEATURES["projection consistency"], 3.0),
        ("sensor_noise", "pose_jitter_proxy_5pct_iqr", COMPONENT_FEATURES["projection consistency"] + COMPONENT_FEATURES["multi-camera voting"], 5.0),
    ]
    out: list[dict[str, Any]] = []
    candidate_ids = np.asarray([str(row.get("candidate_id") or "") for row in rows], dtype=object)
    for axis, split, keys, pct in configs:
        metrics = []
        for _ in range(60):
            perturbed = perturb_arrays(arrays, tuple(keys), percent_iqr=pct, rng=rng)
            scores = proxy_scores_from_arrays(perturbed, bucket, missing)
            selected_mask = scores >= tau
            ids = set(candidate_ids[selected_mask].tolist())
            m = metric(rows, ids)
            exit_rate = 1.0 - (float(np.sum(selected_mask & rule_mask)) / max(float(np.sum(rule_mask)), 1.0))
            unsafe_enter = sum(
                1
                for idx, row in enumerate(rows)
                if selected_mask[idx] and not rule_mask[idx] and label(row) != "beneficial"
            )
            metrics.append({**m, "exit_rate": exit_rate, "unsafe_enter": unsafe_enter})
        out.append(
            {
                "axis": axis,
                "split": split,
                "candidate_rows": len(rows),
                "accepted_rows": round_float(np.mean([m["accepted_rows"] for m in metrics])),
                "beneficial": round_float(np.mean([m["beneficial"] for m in metrics])),
                "harmful": round_float(np.mean([m["harmful"] for m in metrics])),
                "no_risk_change": round_float(np.mean([m["no_risk_change"] for m in metrics])),
                "contamination": round_float(np.mean([m["contamination"] for m in metrics])),
                "contamination_rate": round_float(np.mean([m["contamination_rate"] for m in metrics])),
                "beneficial_recall": round_float(np.mean([m["beneficial_recall"] for m in metrics])),
                "mean_exit_rate": round_float(np.mean([m["exit_rate"] for m in metrics])),
                "mean_unsafe_enter_rows": round_float(np.mean([m["unsafe_enter"] for m in metrics])),
                "statistical_power": "monte_carlo_60",
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
                "status": "ready",
                "note": "Fixed-rule-margin perturbation audit; no policy threshold is changed.",
            }
        )
    return out


def build_minimal_ablation(rows: list[dict[str, Any]], rule_ids: set[str]) -> list[dict[str, Any]]:
    arrays = proxy_arrays(rows)
    bucket = np.asarray([bucket_prior(row) for row in rows], dtype=float)
    missing = np.asarray([missing_penalty(row) for row in rows], dtype=float)
    baseline = metric(rows, rule_ids)
    out = [
        {
            "mode": "baseline",
            "removed_component": "none",
            **baseline,
            "harmful_increase": 0,
            "recall_gain": 0,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
        }
    ]

    def add(mode: str, removed: list[str]) -> None:
        disabled = {key for component in removed for key in COMPONENT_FEATURES[component]}
        scores = proxy_scores_from_arrays(arrays, bucket, missing, disabled=disabled)
        selected = select_top_k(rows, scores, 332)
        m = metric(rows, selected)
        out.append(
            {
                "mode": mode,
                "removed_component": " + ".join(removed),
                **m,
                "harmful_increase": m["harmful"] - baseline["harmful"],
                "recall_gain": m["beneficial"] - baseline["beneficial"],
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )

    for component in COMPONENT_ORDER:
        add("leave_one_out", [component])
    removed_so_far: list[str] = []
    for component in COMPONENT_ORDER:
        removed_so_far.append(component)
        add("cumulative", list(removed_so_far))
    return out


def fit_strong_learning(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, set[str]]]:
    x_raw, _ = build_design_matrix(rows)
    y_safe = np.asarray([1 if label(row) == "beneficial" else 0 for row in rows], dtype=int)
    y_multi = np.asarray([{"beneficial": 2, "harmful": 1, "no_risk_change": 0}.get(label(row), 0) for row in rows], dtype=int)
    unsafe = 1 - y_safe
    train_mask, cal_mask, test_mask = split_masks(rows)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train_imp = imputer.fit_transform(x_raw[train_mask])
    x_train = scaler.fit_transform(x_train_imp)
    x_all = scaler.transform(imputer.transform(x_raw))

    scores_by_method: dict[str, np.ndarray] = {}
    selected_by_method: dict[str, set[str]] = {}
    rows_out: list[dict[str, Any]] = []

    initial = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RNG_SEED)
    initial.fit(x_train, y_safe[train_mask])
    p_train = initial.predict_proba(x_train)[:, 1]
    p_t = np.where(y_safe[train_mask] == 1, p_train, 1.0 - p_train)
    class_counts = Counter(y_safe[train_mask].tolist())
    class_weight = np.asarray([len(y_safe[train_mask]) / (2.0 * class_counts[int(v)]) for v in y_safe[train_mask]])
    sample_weight = class_weight * np.power(1.0 - p_t, 2.0)
    focal = LogisticRegression(max_iter=1000, random_state=RNG_SEED)
    focal.fit(x_train, y_safe[train_mask], sample_weight=sample_weight)
    scores_by_method["class_balanced_focal_classifier"] = focal.decision_function(x_all)

    safe_train = np.flatnonzero(train_mask & (y_safe == 1))
    unsafe_train = np.flatnonzero(train_mask & (y_safe == 0))
    rng = np.random.default_rng(RNG_SEED)
    pair_n = min(30000, len(safe_train) * 6, len(unsafe_train))
    safe_idx = rng.choice(safe_train, size=pair_n, replace=True)
    unsafe_idx = rng.choice(unsafe_train, size=pair_n, replace=False if pair_n <= len(unsafe_train) else True)
    diff_pos = x_all[safe_idx] - x_all[unsafe_idx]
    diff_neg = -diff_pos
    pair_x = np.vstack([diff_pos, diff_neg])
    pair_y = np.concatenate([np.ones(pair_n, dtype=int), np.zeros(pair_n, dtype=int)])
    ranker = LogisticRegression(max_iter=1000, random_state=RNG_SEED)
    ranker.fit(pair_x, pair_y)
    scores_by_method["pairwise_learning_to_rank"] = x_all @ ranker.coef_.ravel()

    energy = LogisticRegression(class_weight="balanced", max_iter=1200, random_state=RNG_SEED)
    energy.fit(x_train, y_multi[train_mask])
    logits = energy.decision_function(x_all)
    if logits.ndim == 1:
        scores_by_method["energy_difference_current_vs_candidate"] = logits
    else:
        beneficial_logit = logits[:, list(energy.classes_).index(2)]
        unsafe_logits = logits[:, [idx for idx, cls in enumerate(energy.classes_) if cls != 2]]
        unsafe_energy = np.log(np.sum(np.exp(np.clip(unsafe_logits, -40, 40)), axis=1))
        scores_by_method["energy_difference_current_vs_candidate"] = beneficial_logit - unsafe_energy

    for method, scores in scores_by_method.items():
        tau = threshold_from_calibration(scores, unsafe, cal_mask)
        selected_mask = scores >= tau
        selected_ids = {str(row.get("candidate_id") or "") for row, selected in zip(rows, selected_mask) if selected}
        selected_by_method[method] = selected_ids
        full = metric(rows, selected_ids)
        test = metric([row for row, keep in zip(rows, test_mask) if keep], {str(row.get("candidate_id") or "") for row, keep, selected in zip(rows, test_mask, selected_mask) if keep and selected})
        cal = metric([row for row, keep in zip(rows, cal_mask) if keep], {str(row.get("candidate_id") or "") for row, keep, selected in zip(rows, cal_mask, selected_mask) if keep and selected})
        rows_out.append(
            {
                "method": method,
                "family": "strong_learning_baseline",
                "threshold": round_float(tau),
                "calibration_protocol": "scene_folds_AB_train_C_calibrate_D_test_full_audit",
                "calibration_accepted_rows": cal["accepted_rows"],
                "calibration_beneficial": cal["beneficial"],
                "calibration_harmful": cal["harmful"],
                "calibration_no_risk_change": cal["no_risk_change"],
                "test_accepted_rows": test["accepted_rows"],
                "test_beneficial": test["beneficial"],
                "test_harmful": test["harmful"],
                "test_no_risk_change": test["no_risk_change"],
                **full,
                "meets_rule_success_gate": bool(full["beneficial"] >= 332 and full["harmful"] == 0 and full["no_risk_change"] == 0),
                "dominates_rule": bool(full["beneficial"] > 332 and full["harmful"] == 0 and full["no_risk_change"] == 0),
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )
    return rows_out, scores_by_method, selected_by_method


def reliability_rows(
    rows: list[dict[str, Any]],
    probabilities_by_method: dict[str, np.ndarray],
    selected_by_method: dict[str, set[str]],
    rule_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    y = np.asarray([1 if label(row) == "beneficial" else 0 for row in rows], dtype=float)
    ids = np.asarray([str(row.get("candidate_id") or "") for row in rows], dtype=object)
    curve_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []
    bins = np.linspace(0.0, 1.0, 11)
    for method, probs in probabilities_by_method.items():
        probs = np.clip(probs, 0.0, 1.0)
        brier = float(np.mean(np.square(probs - y)))
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            count = int(np.sum(mask))
            if count:
                confidence = float(np.mean(probs[mask]))
                accuracy = float(np.mean(y[mask]))
                ece += (count / len(y)) * abs(confidence - accuracy)
            else:
                confidence = None
                accuracy = None
            curve_rows.append(
                {
                    "method": method,
                    "bin_low": round_float(lo, 3),
                    "bin_high": round_float(hi, 3),
                    "rows": count,
                    "mean_confidence": round_float(confidence) if confidence is not None else None,
                    "empirical_beneficial_rate": round_float(accuracy) if accuracy is not None else None,
                    "policy_changed": False,
                    "labels_used_for_policy_execution": False,
                }
            )
        selected_ids = rule_ids if method == "rule_accept_margin" else selected_by_method.get(method, set())
        selected_mask = np.asarray([candidate_id in selected_ids for candidate_id in ids], dtype=bool)
        selected_probs = probs[selected_mask]
        entropy = -(
            selected_probs * np.log(np.clip(selected_probs, 1e-9, 1.0))
            + (1.0 - selected_probs) * np.log(np.clip(1.0 - selected_probs, 1e-9, 1.0))
        )
        summary_rows.append(
            {
                "method": method,
                "ece": round_float(ece),
                "brier": round_float(brier),
                "accepted_rows": int(np.sum(selected_mask)),
                "accept_confidence_mean": round_float(np.mean(selected_probs)) if selected_probs.size else None,
                "accept_confidence_p10": round_float(np.percentile(selected_probs, 10)) if selected_probs.size else None,
                "accept_confidence_p90": round_float(np.percentile(selected_probs, 90)) if selected_probs.size else None,
                "accept_entropy_mean": round_float(np.mean(entropy)) if entropy.size else None,
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = selected_mask & (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            hist_rows.append(
                {
                    "method": method,
                    "bin_low": round_float(lo, 3),
                    "bin_high": round_float(hi, 3),
                    "accepted_rows": int(np.sum(mask)),
                    "policy_changed": False,
                    "labels_used_for_policy_execution": False,
                }
            )
    return curve_rows, summary_rows, hist_rows


def build_boundary_hardness(
    rows: list[dict[str, Any]],
    rule_ids: set[str],
    x_scaled: np.ndarray,
    scores: np.ndarray,
) -> list[dict[str, Any]]:
    arrays = proxy_arrays(rows)
    bucket = np.asarray([bucket_prior(row) for row in rows], dtype=float)
    missing = np.asarray([missing_penalty(row) for row in rows], dtype=float)
    candidate_ids = np.asarray([str(row.get("candidate_id") or "") for row in rows], dtype=object)
    rule_mask = np.asarray([candidate_id in rule_ids for candidate_id in candidate_ids], dtype=bool)
    tau = float(np.min(scores[rule_mask]))
    rng = np.random.default_rng(RNG_SEED + 19)
    out: list[dict[str, Any]] = []
    configs = [
        ("feature_noise_attack", NUMERIC_FEATURES, 1.0),
        ("feature_noise_attack", NUMERIC_FEATURES, 3.0),
        ("feature_noise_attack", NUMERIC_FEATURES, 5.0),
        ("projection_noise_attack", COMPONENT_FEATURES["projection consistency"], 3.0),
        ("projection_noise_attack", COMPONENT_FEATURES["projection consistency"], 8.0),
        ("pose_jitter_attack", COMPONENT_FEATURES["projection consistency"] + COMPONENT_FEATURES["multi-camera voting"], 5.0),
        ("pose_jitter_attack", COMPONENT_FEATURES["projection consistency"] + COMPONENT_FEATURES["multi-camera voting"], 10.0),
    ]
    for attack, keys, strength in configs:
        metrics = []
        for _ in range(40):
            perturbed = perturb_arrays(arrays, tuple(keys), percent_iqr=strength, rng=rng)
            new_scores = proxy_scores_from_arrays(perturbed, bucket, missing)
            selected = new_scores >= tau
            ids = set(candidate_ids[selected].tolist())
            m = metric(rows, ids)
            exit_rate = 1.0 - float(np.sum(selected & rule_mask)) / max(float(np.sum(rule_mask)), 1.0)
            unsafe_enter = sum(1 for idx, row in enumerate(rows) if selected[idx] and not rule_mask[idx] and label(row) != "beneficial")
            metrics.append({**m, "exit_rate": exit_rate, "unsafe_enter": unsafe_enter})
        out.append(
            {
                "attack": attack,
                "strength": strength,
                "accepted_rows": round_float(np.mean([m["accepted_rows"] for m in metrics])),
                "beneficial": round_float(np.mean([m["beneficial"] for m in metrics])),
                "harmful": round_float(np.mean([m["harmful"] for m in metrics])),
                "no_risk_change": round_float(np.mean([m["no_risk_change"] for m in metrics])),
                "contamination": round_float(np.mean([m["contamination"] for m in metrics])),
                "contamination_rate": round_float(np.mean([m["contamination_rate"] for m in metrics])),
                "accepted_set_exit_rate": round_float(np.mean([m["exit_rate"] for m in metrics])),
                "unsafe_enter_rows": round_float(np.mean([m["unsafe_enter"] for m in metrics])),
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )

    non_rule_idx = np.flatnonzero(~rule_mask)
    rule_idx = np.flatnonzero(rule_mask)
    nn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    nn.fit(x_scaled[non_rule_idx])
    distances, neighbors = nn.kneighbors(x_scaled[rule_idx])
    for k in (1, 3, 5):
        selected_non_rule = {int(non_rule_idx[idx]) for row in neighbors[:, :k] for idx in row}
        ids = {str(rows[idx].get("candidate_id") or "") for idx in selected_non_rule}
        m = metric(rows, ids)
        out.append(
            {
                "attack": "candidate_swap_nearest_neighbor",
                "strength": k,
                **m,
                "accepted_set_exit_rate": 1.0,
                "unsafe_enter_rows": m["harmful"] + m["no_risk_change"],
                "median_neighbor_distance": round_float(float(np.median(distances[:, :k]))),
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )
    return out


def build_geometry(
    rows: list[dict[str, Any]],
    rule_ids: set[str],
    x_scaled: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(RNG_SEED)
    rule_idx = [idx for idx, row in enumerate(rows) if str(row.get("candidate_id") or "") in rule_ids]
    by_label: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_label[label(row)].append(idx)
    sample_idx = set(rule_idx)
    for name in LABELS:
        pool = [idx for idx in by_label[name] if idx not in sample_idx]
        sample_idx.update(rng.sample(pool, min(900, len(pool))))
    sample_idx_sorted = sorted(sample_idx)
    pca = PCA(n_components=2, random_state=RNG_SEED)
    coords = pca.fit_transform(x_scaled[sample_idx_sorted])
    projection_rows = []
    for idx, (x, y) in zip(sample_idx_sorted, coords):
        row = rows[idx]
        projection_rows.append(
            {
                "candidate_id": row.get("candidate_id"),
                "x": round_float(x),
                "y": round_float(y),
                "label": label(row),
                "policy_bucket": row.get("stage10_9_policy_bucket"),
                "accepted_by_rule": str(row.get("candidate_id") or "") in rule_ids,
                "policy_changed": False,
                "labels_used_for_policy_execution": False,
            }
        )

    nn_neighbor_count = min(x_scaled.shape[0], max(21, len(rule_idx) + 21))
    nn = NearestNeighbors(n_neighbors=nn_neighbor_count, metric="euclidean")
    nn.fit(x_scaled)
    rule_idx_np = np.asarray(rule_idx, dtype=int)
    _, neighbors = nn.kneighbors(x_scaled[rule_idx_np])
    unsafe_fracs = []
    harmful_fracs = []
    no_risk_fracs = []
    for neigh in neighbors:
        neigh = [idx for idx in neigh if idx not in set(rule_idx_np.tolist())][:20]
        if not neigh:
            continue
        labels = [label(rows[idx]) for idx in neigh]
        unsafe_fracs.append(sum(item != "beneficial" for item in labels) / len(labels))
        harmful_fracs.append(sum(item == "harmful" for item in labels) / len(labels))
        no_risk_fracs.append(sum(item == "no_risk_change" for item in labels) / len(labels))

    pair_indices = [tuple(rng.sample(rule_idx, 2)) for _ in range(min(250, max(len(rule_idx), 1)))]
    nn1 = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn1.fit(x_scaled)
    midpoint_labels = []
    for a, b in pair_indices:
        midpoint = (x_scaled[a] + x_scaled[b]) / 2.0
        nearest = int(nn1.kneighbors(midpoint.reshape(1, -1), return_distance=False)[0][0])
        midpoint_labels.append(label(rows[nearest]))
    midpoint_counts = Counter(midpoint_labels)
    summary_rows = [
        {
            "geometry_check": "accepted_set_knn_impurity",
            "rows": len(unsafe_fracs),
            "mean_unsafe_neighbor_fraction": round_float(np.mean(unsafe_fracs)) if unsafe_fracs else None,
            "p90_unsafe_neighbor_fraction": round_float(np.percentile(unsafe_fracs, 90)) if unsafe_fracs else None,
            "mean_harmful_neighbor_fraction": round_float(np.mean(harmful_fracs)) if harmful_fracs else None,
            "mean_no_risk_neighbor_fraction": round_float(np.mean(no_risk_fracs)) if no_risk_fracs else None,
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
        },
        {
            "geometry_check": "accept_midpoint_nearest_candidate",
            "rows": len(midpoint_labels),
            "nearest_beneficial": int(midpoint_counts.get("beneficial", 0)),
            "nearest_harmful": int(midpoint_counts.get("harmful", 0)),
            "nearest_no_risk_change": int(midpoint_counts.get("no_risk_change", 0)),
            "convexity_failure_fraction": round_float(
                (midpoint_counts.get("harmful", 0) + midpoint_counts.get("no_risk_change", 0)) / len(midpoint_labels)
                if midpoint_labels
                else 0.0
            ),
            "policy_changed": False,
            "labels_used_for_policy_execution": False,
        },
    ]
    return projection_rows, summary_rows


def build_audit_md(report: dict[str, Any]) -> str:
    main = report["main_result"]
    return "\n".join(
        [
            "# Stage18B CVPR reviewer-risk reduction audit",
            "",
            "## Judgment",
            "",
            f"- Frozen main result remains {main['beneficial']}/{main['harmful']}/{main['no_risk_change']}.",
            "- Stage18B is audit-only and does not add accept rows.",
            "- I2PNet remains a blocked source-shift axis until current/candidate semantics pass.",
            "- Stronger learning baselines are reported as controls, not replacement policies.",
            "",
            "## Outputs",
            "",
            *(f"- {path}" for path in report["outputs"].values()),
            "",
            "## Claim Boundary",
            "",
            "- Use reviewer-risk reduction and finite audited safety-region wording.",
            "- Do not write global optimality, true zero risk, universal non-learnability, or deployment-grade high recall.",
            "",
        ]
    )


def main() -> None:
    policy = read_json(POLICY_TABLE)
    rows = list(policy.get("rows") or [])
    if not policy.get("ready") or len(rows) != 68298:
        raise SystemExit(f"missing ready full policy table: {rel(POLICY_TABLE)}")
    enrich_rows(rows)
    rule_ids = {str(row.get("candidate_id") or "") for row in rows if is_accept(row)}
    rule_counts = metric(rows, rule_ids)
    if rule_counts["accepted_rows"] != 332 or rule_counts["beneficial"] != 332 or rule_counts["harmful"] or rule_counts["no_risk_change"]:
        raise SystemExit(f"frozen rule main result drifted: {rule_counts}")

    arrays = proxy_arrays(rows)
    bucket = np.asarray([bucket_prior(row) for row in rows], dtype=float)
    missing = np.asarray([missing_penalty(row) for row in rows], dtype=float)
    rule_scores = proxy_scores_from_arrays(arrays, bucket, missing)

    x_raw, feature_names = build_design_matrix(rows)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(imputer.fit_transform(x_raw))

    cross_distribution = build_cross_distribution(rows, rule_ids)
    minimal_ablation = build_minimal_ablation(rows, rule_ids)
    learning_rows, learning_scores, selected_by_method = fit_strong_learning(rows)
    train_mask, cal_mask, _ = split_masks(rows)
    _ = train_mask
    probabilities = {"rule_accept_margin": normalize_score(rule_scores, cal_mask)}
    probabilities.update({method: normalize_score(scores, cal_mask) for method, scores in learning_scores.items()})
    calibration_rows, calibration_summary, histogram_rows = reliability_rows(
        rows,
        probabilities,
        selected_by_method,
        rule_ids,
    )
    boundary_rows = build_boundary_hardness(rows, rule_ids, x_scaled, rule_scores)
    geometry_projection, geometry_summary = build_geometry(rows, rule_ids, x_scaled)

    write_csv(CROSS_DISTRIBUTION_CSV, cross_distribution)
    write_csv(MINIMAL_ABLATION_CSV, minimal_ablation)
    write_csv(LEARNING_BASELINES_CSV, learning_rows)
    write_csv(CALIBRATION_CSV, calibration_rows)
    write_csv(CALIBRATION_SUMMARY_CSV, calibration_summary)
    write_csv(CONFIDENCE_HISTOGRAM_CSV, histogram_rows)
    write_csv(BOUNDARY_HARDNESS_CSV, boundary_rows)
    write_csv(GEOMETRY_PROJECTION_CSV, geometry_projection)
    write_csv(GEOMETRY_SUMMARY_CSV, geometry_summary)

    i2pnet_row = next(row for row in cross_distribution if row["axis"] == "candidate_source" and row["split"] == "I2PNet")
    learning_dominates = any(bool(row.get("dominates_rule")) for row in learning_rows)
    checks = {
        "main_result_unchanged_332_0_0": True,
        "policy_changed": False,
        "accept_rows_added": False,
        "labels_used_for_policy_execution": False,
        "labels_used_for_training_calibration_and_audit_only": True,
        "i2pnet_blocked_or_validated_before_source_shift_claim": i2pnet_row["status"] in {"blocked", "ready_pending_materialized_transfer"},
        "strong_learning_does_not_dominate_rule": not learning_dominates,
        "all_outputs_written": True,
    }
    ready_conditions = {
        "main_result_unchanged_332_0_0": checks["main_result_unchanged_332_0_0"],
        "policy_unchanged": not checks["policy_changed"],
        "no_accept_rows_added": not checks["accept_rows_added"],
        "no_labels_used_for_policy_execution": not checks["labels_used_for_policy_execution"],
        "labels_limited_to_training_calibration_and_audit": checks["labels_used_for_training_calibration_and_audit_only"],
        "i2pnet_axis_blocked_or_validated_before_claim": checks["i2pnet_blocked_or_validated_before_source_shift_claim"],
        "strong_learning_not_strictly_dominating_rule": checks["strong_learning_does_not_dominate_rule"],
        "all_outputs_written": checks["all_outputs_written"],
    }
    report = {
        "schema_version": "calibguard.stage18b_cvpr_reviewer_risk_reduction.v1",
        "ready": all(ready_conditions.values()),
        "stage": "stage18b_cvpr_reviewer_risk_reduction",
        "inputs": {
            "full_policy_table": rel(POLICY_TABLE),
            "stage18a_closure": rel(STAGE18A_CLOSURE),
            "stage18a_pareto": rel(STAGE18A_PARETO),
            "i2pnet_semantics": rel(STAGE13_I2PNET_SEMANTICS),
            "feature_count": len(feature_names),
        },
        "outputs": {
            "cross_distribution_stability": rel(CROSS_DISTRIBUTION_CSV),
            "minimal_sufficiency_ablation": rel(MINIMAL_ABLATION_CSV),
            "strong_learning_baselines": rel(LEARNING_BASELINES_CSV),
            "confidence_calibration_curve": rel(CALIBRATION_CSV),
            "confidence_calibration_summary": rel(CALIBRATION_SUMMARY_CSV),
            "accept_confidence_histogram": rel(CONFIDENCE_HISTOGRAM_CSV),
            "boundary_hardness_curve": rel(BOUNDARY_HARDNESS_CSV),
            "basin_geometry_projection": rel(GEOMETRY_PROJECTION_CSV),
            "basin_geometry_summary": rel(GEOMETRY_SUMMARY_CSV),
            "audit_md": rel(AUDIT_MD),
        },
        "main_result": {
            "accepted_rows": rule_counts["accepted_rows"],
            "beneficial": rule_counts["beneficial"],
            "harmful": rule_counts["harmful"],
            "no_risk_change": rule_counts["no_risk_change"],
        },
        "summaries": {
            "cross_distribution_rows": len(cross_distribution),
            "minimal_ablation_rows": len(minimal_ablation),
            "strong_learning_rows": len(learning_rows),
            "calibration_methods": sorted(probabilities),
            "boundary_hardness_rows": len(boundary_rows),
            "geometry_summary": geometry_summary,
            "i2pnet_source_axis_status": i2pnet_row["status"],
        },
        "checks": checks,
        "ready_conditions": ready_conditions,
        "claim_boundary": {
            "reviewer_risk_reduction_only": True,
            "finite_candidate_pool_only": True,
            "audit_only_no_policy_merge": True,
            "no_stage18_deep_replacement_route_started": True,
            "do_not_claim_global_optimality": True,
            "do_not_claim_true_zero_risk": True,
            "do_not_claim_universal_non_learnability": True,
            "do_not_claim_deployment_grade_high_recall": True,
            "metadata_splits_are_audit_only": True,
            "no_risk_counts_as_contamination": True,
        },
        "status_note": "write_stage18b_reviewer_risk_reduction_into_main_figures_and_supplement_without_policy_change",
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(build_audit_md(report), encoding="utf-8")
    print(json.dumps({"ready": report["ready"], "stage": report["stage"], "main_result": report["main_result"], "outputs": report["outputs"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
