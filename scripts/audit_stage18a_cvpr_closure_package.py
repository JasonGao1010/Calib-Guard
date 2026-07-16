#!/usr/bin/env python3
"""Build the Stage 18A CVPR reviewer-risk closure package.

This audit is deliberately read-only with respect to the frozen CalibGuard-Rule
policy. It reuses the full 68,298 candidate policy table and already materialized
learning-side outputs to answer reviewer questions about stability, Pareto
position, and boundary tightness.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE10_17_ABLATION = OUTPUTS / "stage10_17_full_baseline_ablation_table.csv"
RECOVERY_CANDIDATES = OUTPUTS / "stage10_13_low_risk_recovery_candidates.csv"
STAGE11_OOF = OUTPUTS / "stage11_0_oof_risk_decomposition_baseline.csv"
STAGE17_PREDICTIONS = OUTPUTS / "stage17_acceptance_field_predictions.csv"

SAFETY_REPORT = OUTPUTS / "stage18a_safety_basin_stability_report.json"
PARETO_CSV = OUTPUTS / "stage18a_safety_recall_pareto.csv"
BOUNDARY_CSV = OUTPUTS / "stage18a_boundary_stress_curve.csv"
RECOVERY_CSV = OUTPUTS / "stage18a_recovery_decomposition_curve.csv"
CLOSURE_REPORT = OUTPUTS / "stage18a_cvpr_closure_report.json"
AUDIT_MD = OUTPUTS / "stage18a_cvpr_closure_audit.md"

LABELS = ("beneficial", "harmful", "no_risk_change")
ACCEPT_BUCKET = "R0_safe_accept"
TOTAL_BENEFICIAL = 5229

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
MISSING_FLAGS = (
    "temporal_incomplete",
    "dense_missing_or_unusable",
    "semantic_missing_or_weak",
)
CATEGORICAL_FEATURES = (
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
)
NOISE_FEATURES = TOP_LEVEL_FEATURES + PRIMARY_FEATURES + SNAPSHOT_FEATURES
PROXY_FEATURES = (
    "multicam_positive_v6_1",
    "safe_transition_support",
    "target_structure_support",
    "support_camera_count_ge_0_20",
    "v6_safe_score",
    "front_risk_tail",
    "front_top1_risk",
    "front_boundary_damage_tail",
    "front_free_space_crossing_tail",
    "max_nonfront_risk",
    "max_nonfront_free_space_tail",
    "max_nonfront_boundary_damage_tail",
    "low_confidence_semantic_ratio",
)


def assert_model_feature_schema_clean() -> None:
    feature_fields = (
        *TOP_LEVEL_FEATURES,
        *PRIMARY_FEATURES,
        *SNAPSHOT_FEATURES,
        *MISSING_FLAGS,
        *CATEGORICAL_FEATURES,
    )
    assert_no_prewriteback_leakage(
        {field: None for field in feature_fields},
        context="Stage 18A same-feature learning inputs",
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
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits)


def label(row: dict[str, Any]) -> str:
    value = str(row.get("R0_label_for_audit") or row.get("label") or "")
    return value if value in LABELS else "missing"


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label(row) for row in rows)
    return {name: int(counts.get(name, 0)) for name in LABELS}


def selected_metric(
    rows: list[dict[str, Any]],
    selected_ids: set[str],
    *,
    method: str,
    family: str,
    detail: str,
    policy_action: str = "audit_only_no_policy_change",
) -> dict[str, Any]:
    selected = [row for row in rows if str(row.get("candidate_id") or "") in selected_ids]
    counts = label_counts(selected)
    contamination = counts["harmful"] + counts["no_risk_change"]
    accepted = len(selected)
    return {
        "method": method,
        "family": family,
        "detail": detail,
        "accepted_rows": accepted,
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "contamination": contamination,
        "contamination_rate": round_float(contamination / accepted if accepted else 0.0),
        "safe_rate": round_float(1.0 - contamination / accepted if accepted else 1.0),
        "beneficial_recall": round_float(counts["beneficial"] / TOTAL_BENEFICIAL),
        "contamination_upper95": round_float(wilson_upper(contamination, accepted)),
        "policy_action": policy_action,
    }


def wilson_upper(events: int, n: int) -> float | None:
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


def load_scene_map() -> dict[str, str]:
    sample_path = NUSCENES_META / "sample.json"
    if not sample_path.exists():
        return {}
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    return {
        str(row.get("token") or ""): f"scene_split_{stable_scene_fold(str(row.get('scene_token') or ''))}"
        for row in samples
        if row.get("token")
    }


def enrich_scene_folds(rows: list[dict[str, Any]]) -> None:
    scene_map = load_scene_map()
    for row in rows:
        existing = str(row.get("scene_fold") or "")
        if existing:
            row["stage18a_scene_fold"] = existing
            continue
        sample_token = str(row.get("sample_token") or "")
        row["stage18a_scene_fold"] = scene_map.get(sample_token) or f"scene_split_{stable_scene_fold(sample_token)}"


def proxy_scores_from_arrays(
    arrays: dict[str, np.ndarray],
    bucket_prior: np.ndarray,
    missing_penalty: np.ndarray,
    *,
    include_front: bool = True,
    include_nonfront: bool = True,
) -> np.ndarray:
    multicam = arrays["multicam_positive_v6_1"]
    safe_transition = arrays["safe_transition_support"]
    target = arrays["target_structure_support"]
    support_cameras = np.minimum(arrays["support_camera_count_ge_0_20"] / 5.0, 1.0)
    v6_score = arrays["v6_safe_score"]
    positive = (
        0.22 * np.minimum(multicam / 0.35, 1.5)
        + 0.25 * np.minimum(safe_transition / 0.60, 1.5)
        + 0.20 * np.minimum(target / 0.35, 1.5)
        + 0.15 * support_cameras
        + 0.18 * np.minimum(v6_score / 0.15, 1.5)
    )

    front_risk = np.maximum.reduce(
        [
            arrays["front_risk_tail"],
            arrays["front_top1_risk"],
            np.minimum(arrays["front_boundary_damage_tail"] / 1.0, 1.5),
            np.minimum(arrays["front_free_space_crossing_tail"] / 1.0, 1.5),
        ]
    )
    nonfront_risk = np.maximum.reduce(
        [
            arrays["max_nonfront_risk"],
            arrays["max_nonfront_free_space_tail"],
            arrays["max_nonfront_boundary_damage_tail"],
        ]
    )
    low_conf = np.minimum(arrays["low_confidence_semantic_ratio"] / 0.12, 1.5)
    risk = 0.15 * np.maximum(low_conf - 0.35, 0.0)
    if include_front:
        risk = risk + 0.22 * np.maximum(front_risk - 0.82, 0.0)
    if include_nonfront:
        risk = risk + 0.18 * np.maximum(nonfront_risk - 0.35, 0.0)
    return bucket_prior + positive - risk - missing_penalty


def proxy_cache(rows: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    arrays = {key: np.asarray([feature_value(row, key) for row in rows], dtype=float) for key in PROXY_FEATURES}
    bucket_prior_values = []
    missing_penalty_values = []
    for row in rows:
        bucket = str(row.get("stage10_9_policy_bucket") or "")
        bucket_prior_values.append(
            {
            "R0_safe_accept": 1.0,
            "high_conf_quality_candidate": 0.76,
            "quality_audit_bucket": 0.62,
            "secondary_risk_defer": 0.58,
            "risk_conflict_defer": 0.52,
            "reject_diagnostic": 0.18,
            "defer": 0.16,
            }.get(bucket, 0.12)
        )
        missing_penalty_values.append(0.30 if normalize_missing_reasons(row) else 0.0)
    return (
        arrays,
        np.asarray(bucket_prior_values, dtype=float),
        np.asarray(missing_penalty_values, dtype=float),
    )


def proxy_scores(rows: list[dict[str, Any]], *, include_front: bool = True, include_nonfront: bool = True) -> np.ndarray:
    arrays, bucket_prior, missing_penalty = proxy_cache(rows)
    return proxy_scores_from_arrays(
        arrays,
        bucket_prior,
        missing_penalty,
        include_front=include_front,
        include_nonfront=include_nonfront,
    )


def ids_from_indices(rows: list[dict[str, Any]], indices: np.ndarray) -> set[str]:
    return {str(rows[int(idx)].get("candidate_id") or "") for idx in indices}


def build_safety_basin(rows: list[dict[str, Any]], rule_ids: set[str]) -> dict[str, Any]:
    arrays, bucket_prior, missing_penalty = proxy_cache(rows)
    candidate_ids = np.asarray([str(row.get("candidate_id") or "") for row in rows], dtype=object)
    rule_mask = np.asarray([candidate_id in rule_ids for candidate_id in candidate_ids], dtype=bool)
    base_scores = proxy_scores_from_arrays(arrays, bucket_prior, missing_penalty)
    sorted_accept = sorted(
        [idx for idx, row in enumerate(rows) if str(row.get("candidate_id") or "") in rule_ids],
        key=lambda idx: base_scores[idx],
    )
    near_pool = [
        idx
        for idx, row in enumerate(rows)
        if str(row.get("candidate_id") or "") not in rule_ids
        and not normalize_missing_reasons(row)
        and str(row.get("stage10_4_decision") or row.get("decision") or "") == "accept"
    ]
    near_pool.sort(key=lambda idx: base_scores[idx], reverse=True)

    parameter_rows = [
        {
            **selected_metric(
                rows,
                rule_ids,
                method="frozen_rule",
                family="rule_parameter_perturbation",
                detail="baseline_exact_332",
                policy_action="frozen_policy_unchanged",
            ),
            "relaxation_percent": 0,
            "rule_accept_overlap": len(rule_ids),
        }
    ]
    for pct in (5, 10, 20):
        drop_n = max(1, int(round(len(rule_ids) * pct / 100.0)))
        strict_ids = rule_ids - ids_from_indices(rows, np.asarray(sorted_accept[:drop_n], dtype=int))
        strict = selected_metric(
            rows,
            strict_ids,
            method=f"stricten_{pct}pct_margin_proxy",
            family="rule_parameter_perturbation",
            detail=f"drop_bottom_{pct}pct_rule_margin",
        )
        strict["relaxation_percent"] = -pct
        strict["rule_accept_overlap"] = len(strict_ids & rule_ids)
        parameter_rows.append(strict)

        add_n = max(1, int(round(len(rule_ids) * pct / 100.0)))
        relaxed_ids = rule_ids | ids_from_indices(rows, np.asarray(near_pool[:add_n], dtype=int))
        relaxed = selected_metric(
            rows,
            relaxed_ids,
            method=f"relax_{pct}pct_margin_proxy",
            family="rule_parameter_perturbation",
            detail=f"add_top_{pct}pct_near_accept_margin_rows",
        )
        relaxed["relaxation_percent"] = pct
        relaxed["rule_accept_overlap"] = len(relaxed_ids & rule_ids)
        parameter_rows.append(relaxed)

    iqr = {}
    for key, values in arrays.items():
        q75, q25 = np.percentile(values, [75, 25])
        iqr[key] = float(max(q75 - q25, 1e-6))
    base_threshold = float(np.min(base_scores[rule_mask]))
    noise_detail_rows: list[dict[str, Any]] = []
    noise_summary_rows: list[dict[str, Any]] = []
    for pct in (1, 3, 5):
        metrics = []
        for seed in range(100):
            rng = np.random.default_rng(18000 + pct * 1000 + seed)
            noised_arrays = {
                key: values + rng.normal(0.0, iqr[key] * pct / 100.0, size=values.shape)
                for key, values in arrays.items()
            }
            noised_scores = proxy_scores_from_arrays(noised_arrays, bucket_prior, missing_penalty)
            selected_ids = set(candidate_ids[rule_mask & (noised_scores >= base_threshold)])
            metric = selected_metric(
                rows,
                selected_ids,
                method=f"feature_noise_{pct}pct_iqr_fixed_rule_margin",
                family="feature_noise",
                detail=f"seed_{seed:03d}",
            )
            metric["noise_percent_iqr"] = pct
            metric["seed"] = seed
            metric["rule_accept_overlap"] = len(selected_ids & rule_ids)
            noise_detail_rows.append(metric)
            metrics.append(metric)
        for key in ("accepted_rows", "beneficial", "harmful", "no_risk_change", "contamination", "rule_accept_overlap"):
            values = [float(item[key]) for item in metrics]
            if key == "accepted_rows":
                summary: dict[str, Any] = {
                    "method": f"feature_noise_{pct}pct_iqr_fixed_rule_margin",
                    "family": "feature_noise_summary",
                    "noise_percent_iqr": pct,
                }
                noise_summary_rows.append(summary)
            noise_summary_rows[-1][f"{key}_mean"] = round_float(np.mean(values))
            noise_summary_rows[-1][f"{key}_p05"] = round_float(np.percentile(values, 5))
            noise_summary_rows[-1][f"{key}_p95"] = round_float(np.percentile(values, 95))

    camera_rows = []
    for name, include_front, include_nonfront in (
        ("all_camera_evidence_proxy", True, True),
        ("drop_front_evidence_proxy", False, True),
        ("drop_nonfront_evidence_proxy", True, False),
        ("positive_only_no_camera_risk_proxy", False, False),
    ):
        scores = proxy_scores_from_arrays(
            arrays,
            bucket_prior,
            missing_penalty,
            include_front=include_front,
            include_nonfront=include_nonfront,
        )
        order = np.argsort(-scores)[: len(rule_ids)]
        selected_ids = ids_from_indices(rows, order)
        metric = selected_metric(rows, selected_ids, method=name, family="camera_subset_ablation", detail="top332_by_proxy")
        metric["rule_accept_overlap"] = len(selected_ids & rule_ids)
        camera_rows.append(metric)

    local_relax = [row for row in parameter_rows if row.get("relaxation_percent") == 5]
    fragile = any(int(row["harmful"]) + int(row["no_risk_change"]) > 0 for row in local_relax)
    verdict = (
        "fragile_local_basin_under_5pct_relaxation"
        if fragile
        else "stable_local_basin_with_contamination_only_after_wider_relaxation"
    )
    return {
        "schema_version": "calibguard.stage18a.safety_basin_stability.v1",
        "ready": True,
        "stage": "stage18a_cvpr_reviewer_risk_closure",
        "input": rel(POLICY_TABLE),
        "claim_boundary": {
            "audit_only_no_policy_change": True,
            "rule_parameter_rows_are_margin_proxy": True,
            "feature_noise_uses_prewriteback_numeric_fields_only": True,
            "feature_noise_measures_frozen_accept_margin_retention_not_new_acceptance": True,
            "labels_used_only_for_final_counting": True,
        },
        "rule_parameter_perturbation": parameter_rows,
        "feature_noise_summary": noise_summary_rows,
        "feature_noise_detail": noise_detail_rows,
        "camera_subset_ablation": camera_rows,
        "basin_verdict": verdict,
    }


def build_feature_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    assert_model_feature_schema_clean()
    vocab = {
        key: sorted({str(row.get(key) or "missing") for row in rows})
        for key in CATEGORICAL_FEATURES
    }
    names = []
    names.extend(TOP_LEVEL_FEATURES)
    names.extend(f"primary.{key}" for key in PRIMARY_FEATURES)
    names.extend(f"snapshot.{key}" for key in SNAPSHOT_FEATURES)
    names.extend(f"missing.{key}" for key in MISSING_FLAGS)
    names.extend(["missing.count", "primary.v6_fixed_gate_pass", "gate_f_pass", "gate_e_pass"])
    for key, values in vocab.items():
        names.extend(f"{key}={value}" for value in values)

    matrix = np.zeros((len(rows), len(names)), dtype=float)
    for row_idx, row in enumerate(rows):
        values: list[float] = []
        values.extend(feature_value(row, key) for key in TOP_LEVEL_FEATURES)
        values.extend(feature_value(row, key) for key in PRIMARY_FEATURES)
        values.extend(feature_value(row, key) for key in SNAPSHOT_FEATURES)
        missing = normalize_missing_reasons(row)
        values.extend(1.0 if key in missing else 0.0 for key in MISSING_FLAGS)
        values.extend(
            [
                float(len(missing)),
                bool_float(nested(row, "primary_evidence", "v6_fixed_gate_pass")),
                bool_float(row.get("gate_f_pass")),
                bool_float(row.get("gate_e_pass")),
            ]
        )
        for key, categories in vocab.items():
            value = str(row.get(key) or "missing")
            values.extend(1.0 if value == category else 0.0 for category in categories)
        matrix[row_idx, :] = values
    return matrix, names


def threshold_from_calibration(scores: np.ndarray, labels: np.ndarray, cal_mask: np.ndarray) -> float:
    unsafe = cal_mask & (labels != 1)
    if np.any(unsafe):
        max_unsafe = float(np.max(scores[unsafe]))
        return max_unsafe + max(1e-8, abs(max_unsafe) * 1e-8)
    return float(np.min(scores[cal_mask])) - 1e-8


def evaluate_scores(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
    *,
    method: str,
    family: str,
    detail: str,
) -> dict[str, Any]:
    selected_ids = {
        str(row.get("candidate_id") or "")
        for row, score in zip(rows, scores)
        if score >= threshold
    }
    metric = selected_metric(rows, selected_ids, method=method, family=family, detail=detail)
    metric["threshold"] = round_float(threshold, 8)
    return metric


def build_pareto(rows: list[dict[str, Any]], rule_ids: set[str]) -> list[dict[str, Any]]:
    enrich_scene_folds(rows)
    x, names = build_feature_matrix(rows)
    y = np.asarray([1 if label(row) == "beneficial" else 0 for row in rows], dtype=int)
    folds = np.asarray([str(row.get("stage18a_scene_fold") or "") for row in rows])
    train_mask = np.isin(folds, ["scene_split_A", "scene_split_B"])
    cal_mask = folds == "scene_split_C"
    test_mask = folds == "scene_split_D"
    if not np.any(train_mask) or not np.any(cal_mask) or not np.any(test_mask):
        raise RuntimeError("Scene split masks are empty; cannot build Stage18A Pareto audit.")

    rows_out = [
        {
            **selected_metric(
                rows,
                rule_ids,
                method="CalibGuard-Rule",
                family="frozen_rule",
                detail="exact_frozen_accept_set",
                policy_action="frozen_policy_unchanged",
            ),
            "feature_count": len(names),
            "calibration_protocol": "fixed_rule_no_calibration",
            "dominates_rule": False,
        }
    ]

    models = [
        (
            "linear_logistic_same_features",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=18101),
            ),
        ),
        (
            "mlp_same_features",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    max_iter=120,
                    early_stopping=True,
                    random_state=18102,
                ),
            ),
        ),
    ]
    for name, model in models:
        model.fit(x[train_mask], y[train_mask])
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(x)[:, 1]
        else:
            scores = model.decision_function(x)
        tau = threshold_from_calibration(scores, y, cal_mask)
        metric = evaluate_scores(rows, scores, tau, method=name, family="same_feature_learning", detail="calibrated_zero_unsafe_on_scene_split_C")
        metric["feature_count"] = len(names)
        metric["calibration_protocol"] = "train_AB_calibrate_C_audit_full"
        metric["test_accepts"] = int(np.sum((scores >= tau) & test_mask))
        metric["dominates_rule"] = bool(metric["beneficial"] >= 332 and metric["harmful"] == 0 and metric["no_risk_change"] == 0)
        rows_out.append(metric)

    stage17 = read_csv(STAGE17_PREDICTIONS)
    if stage17:
        by_id = {str(row.get("candidate_id") or ""): row for row in stage17}
        stage17_ids = {
            cid
            for cid, row in by_id.items()
            if str(row.get("accepted") or "").lower() == "true"
        }
        metric = selected_metric(rows, stage17_ids, method="stage17_acceptance_field_calibrated", family="stage17_learning", detail="reported_calibrated_field")
        metric["calibration_protocol"] = "stage17_scene_level_calibration"
        metric["dominates_rule"] = bool(metric["beneficial"] >= 332 and metric["harmful"] == 0 and metric["no_risk_change"] == 0)
        rows_out.append(metric)

        ordered = sorted(stage17, key=lambda row: num(row.get("field_f")), reverse=True)
        top332_ids = {str(row.get("candidate_id") or "") for row in ordered[:332]}
        top332 = selected_metric(rows, top332_ids, method="stage17_acceptance_field_top332", family="stage17_learning_diagnostic", detail="uncalibrated_top332_not_safety_claim")
        top332["calibration_protocol"] = "none_diagnostic_only"
        top332["dominates_rule"] = False
        rows_out.append(top332)

    for row in rows_out:
        row["rule_beneficial"] = 332
        row["rule_harmful"] = 0
        row["rule_no_risk_change"] = 0
    return rows_out


def build_boundary_curve(rows: list[dict[str, Any]], rule_ids: set[str]) -> list[dict[str, Any]]:
    bucket_groups = [
        ("baseline_rule", {ACCEPT_BUCKET}, "frozen CalibGuard-Rule accept set"),
        ("promote_high_conf_quality", {ACCEPT_BUCKET, "high_conf_quality_candidate"}, "promote high-confidence quality bucket"),
        ("promote_all_quality", {ACCEPT_BUCKET, "high_conf_quality_candidate", "quality_audit_bucket"}, "promote all quality-like candidates"),
        (
            "promote_secondary_risk",
            {ACCEPT_BUCKET, "high_conf_quality_candidate", "quality_audit_bucket", "secondary_risk_defer"},
            "promote secondary-risk defer rows",
        ),
        (
            "promote_risk_conflict",
            {ACCEPT_BUCKET, "high_conf_quality_candidate", "quality_audit_bucket", "secondary_risk_defer", "risk_conflict_defer"},
            "promote all named non-generic buckets",
        ),
        (
            "direct_writeback",
            {ACCEPT_BUCKET, "high_conf_quality_candidate", "quality_audit_bucket", "secondary_risk_defer", "risk_conflict_defer", "defer", "reject_diagnostic"},
            "accept the full candidate pool",
        ),
    ]
    out = []
    for step, (name, buckets, meaning) in enumerate(bucket_groups):
        selected_ids = {
            str(row.get("candidate_id") or "")
            for row in rows
            if str(row.get("stage10_9_policy_bucket") or "") in buckets
        }
        metric = selected_metric(rows, selected_ids, method=name, family="bucket_promotion_ladder", detail=meaning)
        metric["ladder_step"] = step
        metric["added_rows_over_rule"] = int(metric["accepted_rows"]) - len(rule_ids)
        out.append(metric)

    if STAGE10_17_ABLATION.exists():
        for item in read_csv(STAGE10_17_ABLATION):
            method = str(item.get("method") or "")
            if method in {"direct writeback / accept all upstream candidates", "Stage 10.8 frozen policy full transfer"}:
                continue
            accepted = int(float(item.get("accepted_rows") or 0))
            beneficial = int(float(item.get("beneficial") or 0))
            harmful = int(float(item.get("harmful") or 0))
            no_risk = int(float(item.get("no_risk_change") or 0))
            contamination = harmful + no_risk
            out.append(
                {
                    "method": method,
                    "family": "recorded_relaxed_rule_ablation",
                    "detail": item.get("interpretation") or "",
                    "accepted_rows": accepted,
                    "beneficial": beneficial,
                    "harmful": harmful,
                    "no_risk_change": no_risk,
                    "contamination": contamination,
                    "contamination_rate": round_float(contamination / accepted if accepted else 0.0),
                    "safe_rate": round_float(1.0 - contamination / accepted if accepted else 1.0),
                    "beneficial_recall": round_float(beneficial / TOTAL_BENEFICIAL),
                    "contamination_upper95": round_float(wilson_upper(contamination, accepted)),
                    "policy_action": "audit_only_no_policy_change",
                    "ladder_step": None,
                    "added_rows_over_rule": accepted - len(rule_ids),
                }
            )
    return out


def recovery_score(row: dict[str, Any]) -> float:
    positive = (
        0.30 * num(row.get("multicam_positive_v6_1"))
        + 0.30 * num(row.get("safe_transition_support"))
        + 0.25 * num(row.get("target_structure_support"))
        + 0.10 * min(num(row.get("support_camera_count_ge_0_20")) / 5.0, 1.0)
        + 0.05 * min(num(row.get("best_projected_points")) / 8000.0, 1.0)
    )
    risk = (
        0.25 * max(num(row.get("front_risk_tail")) - 0.45, 0.0)
        + 0.20 * max(num(row.get("max_camera_risk_tail")) - 0.45, 0.0)
        + 0.15 * max(num(row.get("max_nonfront_risk")) - 0.35, 0.0)
        + 0.20 * min(num(row.get("front_damage_tail")) / 1.0, 1.0)
        + 0.20 * min(num(row.get("low_confidence_semantic_ratio")) / 0.12, 1.0)
    )
    return positive - risk


def build_recovery_curve(policy_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recovery = [
        row
        for row in read_csv(RECOVERY_CANDIDATES)
        if "combined_recovery_pool" in str(row.get("recovery_pools") or "")
    ]
    policy_by_id = {str(row.get("candidate_id") or ""): row for row in policy_rows}
    stage11_by_id = {str(row.get("candidate_id") or ""): row for row in read_csv(STAGE11_OOF)}
    stage17_by_id = {str(row.get("candidate_id") or ""): row for row in read_csv(STAGE17_PREDICTIONS)}
    rows_out: list[dict[str, Any]] = []
    k_values = [1, 2, 5, 10, 20, 50, 100, len(recovery)]
    scorers = {
        "stage10_15a_evidence_score": lambda row: recovery_score(row),
        "stage11_oof_recovery_rank_score": lambda row: num(stage11_by_id.get(str(row.get("candidate_id") or ""), {}).get("oof_recovery_rank_score"), -999.0),
        "stage17_acceptance_field_score": lambda row: num(stage17_by_id.get(str(row.get("candidate_id") or ""), {}).get("field_f"), -999.0),
    }
    for scorer_name, scorer in scorers.items():
        ranked = sorted(recovery, key=scorer, reverse=True)
        for k in k_values:
            selected = ranked[:k]
            counts = label_counts(selected)
            contamination = counts["harmful"] + counts["no_risk_change"]
            rows_out.append(
                {
                    "ranking_method": scorer_name,
                    "k": k,
                    "rows": len(selected),
                    "beneficial": counts["beneficial"],
                    "harmful": counts["harmful"],
                    "no_risk_change": counts["no_risk_change"],
                    "contamination": contamination,
                    "contamination_rate": round_float(contamination / len(selected) if selected else 0.0),
                    "passes_20_0_le5_bar": bool(counts["beneficial"] >= 20 and counts["harmful"] == 0 and counts["no_risk_change"] <= 5),
                    "policy_action": "audit_only_no_accept_change",
                    "selected_overlap_with_rule": sum(
                        1 for row in selected if policy_by_id.get(str(row.get("candidate_id") or ""), {}).get("stage10_9_policy_bucket") == ACCEPT_BUCKET
                    ),
                }
            )
    return rows_out


def build_audit_markdown(report: dict[str, Any]) -> str:
    main = report["main_result"]
    pareto = report["pareto_summary"]
    tight = report["boundary_summary"]
    return "\n".join(
        [
            "# Stage18A CVPR reviewer-risk closure audit",
            "",
            "## Judgment",
            "",
            f"- Frozen main result remains {main['beneficial']}/{main['harmful']}/{main['no_risk_change']}.",
            f"- Pareto verdict: {pareto['verdict']}.",
            f"- Boundary verdict: {tight['verdict']}.",
            "- This package is audit-only and does not add accept rows.",
            "",
            "## Outputs",
            "",
            f"- {rel(SAFETY_REPORT)}",
            f"- {rel(PARETO_CSV)}",
            f"- {rel(BOUNDARY_CSV)}",
            f"- {rel(RECOVERY_CSV)}",
            "",
            "## Claim Boundary",
            "",
            "- Use bounded non-dominance in the audited finite setting.",
            "- Do not write global optimality, universal non-learnability, or true zero risk.",
            "- If a unmaterialized learned model reaches 332/0/0, it must be promoted only through a separate replacement-gate audit.",
            "",
        ]
    )


def main() -> None:
    payload = read_json(POLICY_TABLE)
    rows = list(payload.get("rows") or [])
    if not payload.get("ready") or len(rows) != 68298:
        raise SystemExit(f"missing ready full policy table: {rel(POLICY_TABLE)}")

    rule_ids = {
        str(row.get("candidate_id") or "")
        for row in rows
        if row.get("stage10_9_policy_bucket") == ACCEPT_BUCKET
    }
    rule_counts = label_counts([row for row in rows if str(row.get("candidate_id") or "") in rule_ids])
    safety = build_safety_basin(rows, rule_ids)
    pareto = build_pareto(rows, rule_ids)
    boundary = build_boundary_curve(rows, rule_ids)
    recovery = build_recovery_curve(rows)

    no_learning_dominates = not any(
        row.get("family") in {"same_feature_learning", "stage17_learning"}
        and int(row.get("beneficial") or 0) >= 332
        and int(row.get("harmful") or 0) == 0
        and int(row.get("no_risk_change") or 0) == 0
        for row in pareto
    )
    first_contaminated = next(
        (
            row
            for row in sorted(boundary, key=lambda item: (item.get("ladder_step") is None, item.get("ladder_step") or 999))
            if int(row.get("contamination") or 0) > 0
        ),
        None,
    )
    recovery_pass = any(row.get("passes_20_0_le5_bar") for row in recovery)
    closure_report = {
        "schema_version": "calibguard.stage18a_cvpr_reviewer_risk_closure.v1",
        "ready": True,
        "stage": "stage18a_cvpr_reviewer_risk_closure",
        "inputs": {
            "full_policy_table": rel(POLICY_TABLE),
            "stage10_17_ablation": rel(STAGE10_17_ABLATION),
            "recovery_candidates": rel(RECOVERY_CANDIDATES),
            "stage11_oof": rel(STAGE11_OOF),
            "stage17_predictions": rel(STAGE17_PREDICTIONS),
        },
        "outputs": {
            "safety_basin_report": rel(SAFETY_REPORT),
            "safety_recall_pareto": rel(PARETO_CSV),
            "boundary_stress_curve": rel(BOUNDARY_CSV),
            "recovery_decomposition_curve": rel(RECOVERY_CSV),
            "audit_md": rel(AUDIT_MD),
        },
        "main_result": {
            "accepted_rows": len(rule_ids),
            **rule_counts,
        },
        "pareto_summary": {
            "verdict": (
                "rule_non_dominated_in_audited_safety_regime"
                if no_learning_dominates
                else "learned_stage18_candidate_found_requires_separate_replacement_gate"
            ),
            "no_same_feature_learning_point_dominates_rule": no_learning_dominates,
        },
        "boundary_summary": {
            "verdict": (
                "no_smooth_recovery_path_observed"
                if first_contaminated and not recovery_pass
                else "candidate_recovery_path_requires_manual_review"
            ),
            "first_contaminated_ladder_step": first_contaminated,
            "any_recovery_curve_passes_20_0_le5": recovery_pass,
        },
        "checks": {
            "main_result_unchanged_332_0_0": len(rule_ids) == 332 and rule_counts == {"beneficial": 332, "harmful": 0, "no_risk_change": 0},
            "labels_used_for_rule_execution": False,
            "labels_used_for_training_calibration_and_audit_only": True,
            "policy_changed": False,
            "accept_rows_added": False,
            "outputs_written": True,
        },
        "claim_boundary": {
            "finite_candidate_pool_only": True,
            "audited_model_family_only": True,
            "do_not_claim_global_optimality": True,
            "do_not_claim_universal_non_learnability": True,
            "do_not_claim_true_zero_risk": True,
        },
    }

    write_json(SAFETY_REPORT, safety)
    write_csv(PARETO_CSV, pareto)
    write_csv(BOUNDARY_CSV, boundary)
    write_csv(RECOVERY_CSV, recovery)
    write_json(CLOSURE_REPORT, closure_report)
    AUDIT_MD.write_text(build_audit_markdown(closure_report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": closure_report["ready"],
                "stage": closure_report["stage"],
                "main_result": closure_report["main_result"],
                "pareto": closure_report["pareto_summary"],
                "boundary": closure_report["boundary_summary"]["verdict"],
                "outputs": closure_report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
