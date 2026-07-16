#!/usr/bin/env python3
"""Audit a learned surrogate for the frozen defer-first policy.

Stage 11.1 intentionally distills the frozen Stage 10.8/10.12 policy action.
It does not train a beneficial-vs-non-beneficial accept model and does not add
accept rows to the main policy table.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

FULL_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
FULL_AUDIT_SUMMARY = OUTPUTS / "stage10_12_full_68298_final_audit_summary.json"
PAPER_CONSOLIDATION = OUTPUTS / "stage10_18_paper_table_consolidation_report.json"
STAGE11_0_REPORT = OUTPUTS / "stage11_0_learning_readiness_report.json"

REPORT = OUTPUTS / "stage11_1_policy_distillation_surrogate_report.json"
OOF_PREDICTIONS = OUTPUTS / "stage11_1_policy_distillation_oof_predictions.csv"
ACTION_CONFUSION = OUTPUTS / "stage11_1_policy_distillation_action_confusion.csv"
ACCEPT_THRESHOLD_AUDIT = OUTPUTS / "stage11_1_policy_distillation_accept_threshold_audit.csv"
FEATURE_IMPORTANCE = OUTPUTS / "stage11_1_policy_distillation_feature_importance.csv"
AUDIT_MD = OUTPUTS / "stage11_1_policy_distillation_surrogate_audit.md"

STAGE = "stage11_1_learned_surrogate_of_frozen_defer_first_policy"
STATUS_MARKER = "write_stage11_1_distillation_as_structural_validation_without_accept_expansion"

ACTION_LABELS = (
    "R0_safe_accept",
    "risk_conflict_defer",
    "secondary_risk_defer",
    "missing_evidence_defer",
    "generic_defer",
    "quality_audit",
)
LABELS = ("beneficial", "harmful", "no_risk_change")

NUMERIC_FEATURES = (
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
PRIMARY_EVIDENCE_FEATURES = (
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
)
CATEGORICAL_FEATURES = (
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
)
MISSING_REASON_FEATURES = (
    "temporal_incomplete",
    "dense_missing_or_unusable",
    "semantic_missing_or_weak",
)
FORBIDDEN_FEATURE_FIELDS = {
    "R0_label_for_audit",
    "R1_R5_labels_for_audit",
    "coverage_category",
    "decision",
    "decision_reason",
    "stage10_4_decision",
    "stage10_4_reason",
    "stage10_9_policy_bucket",
    "stage10_9_policy_reason",
    "labels_used_only_for_audit",
    "labels_used_for_stage10_4_decision",
    "labels_used_for_stage10_9_rule_execution",
    "labels_used_only_for_stage10_9_sampling_and_audit",
}


def assert_model_feature_schema_clean() -> None:
    feature_fields = (
        *NUMERIC_FEATURES,
        *PRIMARY_EVIDENCE_FEATURES,
        *SNAPSHOT_FEATURES,
        *CATEGORICAL_FEATURES,
        *MISSING_REASON_FEATURES,
    )
    assert_no_prewriteback_leakage(
        {field: None for field in feature_fields},
        context="Stage 11.1 policy-distillation model features",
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        if names:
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


def parse_log_hour(logfile: str) -> int | None:
    parts = logfile.split("-")
    if len(parts) < 6:
        return None
    try:
        return int(parts[4])
    except ValueError:
        return None


def stable_scene_fold(scene_token: str) -> str:
    digest = hashlib.sha1(scene_token.encode("utf-8")).hexdigest()
    return "ABCD"[int(digest[:8], 16) % 4]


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
            "logfile": logfile,
            "location": log.get("location"),
            "illumination_split": "night" if night else "day",
            "weather_split": "rain" if rain else "normal",
            "scene_fold": f"scene_split_{stable_scene_fold(scene_token)}" if scene_token else "scene_unknown",
        }
    return meta


def normalize_missing_reasons(row: dict[str, Any]) -> list[str]:
    reasons = row.get("stage10_12_missing_evidence_reasons")
    if isinstance(reasons, list):
        return [str(item) for item in reasons]
    if isinstance(reasons, str) and reasons:
        return [part for part in reasons.split("|") if part]
    reason_text = str(row.get("stage10_9_policy_reason") or "")
    if reason_text.startswith("missing_evidence_defer:"):
        return [part for part in reason_text.split(":", 1)[1].split(",") if part]
    return []


def frozen_policy_action(row: dict[str, Any]) -> str:
    bucket = str(row.get("stage10_9_policy_bucket") or "")
    reason = str(row.get("stage10_9_policy_reason") or "")
    if bucket == "R0_safe_accept":
        return "R0_safe_accept"
    if bucket == "risk_conflict_defer":
        return "risk_conflict_defer"
    if bucket == "secondary_risk_defer":
        return "secondary_risk_defer"
    if reason.startswith("missing_evidence_defer") or normalize_missing_reasons(row):
        return "missing_evidence_defer"
    if bucket in {"high_conf_quality_candidate", "quality_audit_bucket"}:
        return "quality_audit"
    return "generic_defer"


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def nested_value(row: dict[str, Any], container: str, key: str) -> Any:
    value = row.get(container)
    if isinstance(value, dict):
        return value.get(key)
    return None


def bool_float(value: Any) -> float:
    return 1.0 if bool(value) else 0.0


def enrich_rows(raw_rows: list[dict[str, Any]], scene_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        item = dict(row)
        scene = scene_meta.get(str(row.get("sample_token") or "")) or {}
        item["scene_token"] = scene.get("scene_token") or ""
        item["scene_name"] = scene.get("scene_name") or ""
        item["scene_fold"] = scene.get("scene_fold") or "scene_unknown"
        item["illumination_split"] = scene.get("illumination_split") or ""
        item["weather_split"] = scene.get("weather_split") or ""
        item["frozen_policy_action"] = frozen_policy_action(row)
        item["missing_reasons"] = normalize_missing_reasons(row)
        rows.append(item)
    return rows


def categorical_vocab(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    vocab: dict[str, list[str]] = {}
    for field in CATEGORICAL_FEATURES:
        vocab[field] = sorted({str(row.get(field) or "missing") for row in rows})
    return vocab


def feature_names(vocab: dict[str, list[str]]) -> list[str]:
    names = list(NUMERIC_FEATURES)
    names.extend(f"primary_evidence.{name}" for name in PRIMARY_EVIDENCE_FEATURES)
    names.extend(f"stage10_4_feature_snapshot.{name}" for name in SNAPSHOT_FEATURES)
    names.extend(f"missing_reason.{name}" for name in MISSING_REASON_FEATURES)
    names.extend(
        [
            "missing_reason_count",
            "primary_evidence.v6_fixed_gate_pass",
            "stage10_4_rule_inputs_are_prewriteback",
        ]
    )
    for field, values in vocab.items():
        names.extend(f"{field}={value}" for value in values)
    return names


def build_matrix(rows: list[dict[str, Any]], vocab: dict[str, list[str]]) -> np.ndarray:
    matrix: list[list[float]] = []
    for row in rows:
        values: list[float] = [num(row.get(field)) for field in NUMERIC_FEATURES]
        values.extend(num(nested_value(row, "primary_evidence", field)) for field in PRIMARY_EVIDENCE_FEATURES)
        values.extend(num(nested_value(row, "stage10_4_feature_snapshot", field)) for field in SNAPSHOT_FEATURES)
        missing = set(str(item) for item in row.get("missing_reasons") or [])
        values.extend(1.0 if reason in missing else 0.0 for reason in MISSING_REASON_FEATURES)
        values.extend(
            [
                float(len(missing)),
                bool_float(nested_value(row, "primary_evidence", "v6_fixed_gate_pass")),
                bool_float(row.get("stage10_4_rule_inputs_are_prewriteback")),
            ]
        )
        for field, categories in vocab.items():
            value = str(row.get(field) or "missing")
            values.extend(1.0 if value == category else 0.0 for category in categories)
        matrix.append(values)
    return np.array(matrix, dtype=float)


def scene_split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scene: dict[str, set[str]] = defaultdict(set)
    by_fold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[str(row.get("scene_token") or "scene_unknown")].add(str(row.get("scene_fold") or "scene_unknown"))
        by_fold[str(row.get("scene_fold") or "scene_unknown")].append(row)
    leakage = {scene: sorted(folds) for scene, folds in by_scene.items() if len(folds) > 1}
    fold_rows = []
    for fold, group in sorted(by_fold.items()):
        action_counts = Counter(row["frozen_policy_action"] for row in group)
        counts = label_counts(group)
        fold_rows.append(
            {
                "scene_fold": fold,
                "rows": len(group),
                "unique_scenes": len({row.get("scene_token") for row in group}),
                "beneficial": counts["beneficial"],
                "harmful": counts["harmful"],
                "no_risk_change": counts["no_risk_change"],
                "action_counts": {action: int(action_counts.get(action, 0)) for action in ACTION_LABELS},
            }
        )
    return {
        "rows": len(rows),
        "unique_samples": len({row.get("sample_token") for row in rows}),
        "unique_scenes": len({row.get("scene_token") for row in rows}),
        "scene_metadata_coverage": (
            sum(1 for row in rows if row.get("scene_token")) / len(rows) if rows else 0.0
        ),
        "fold_count": len(by_fold),
        "fold_rows": fold_rows,
        "scene_leakage_detected": bool(leakage),
        "leaked_scenes": leakage,
    }


def action_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for action in ACTION_LABELS:
        group = [row for row in rows if row["frozen_policy_action"] == action]
        result[action] = {
            "rows": len(group),
            "label_counts": label_counts(group),
        }
    return result


def train_oof_policy(rows: list[dict[str, Any]], x: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y = np.array([ACTION_LABELS.index(row["frozen_policy_action"]) for row in rows], dtype=int)
    folds = np.array([str(row.get("scene_fold") or "scene_unknown") for row in rows])
    unique_folds = sorted(set(folds))
    proba = np.zeros((len(rows), len(ACTION_LABELS)), dtype=float)
    pred = np.zeros(len(rows), dtype=int)
    fold_metrics = []

    for fold in unique_folds:
        test_mask = folds == fold
        train_mask = ~test_mask
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=111,
            ),
        )
        model.fit(x[train_mask], y[train_mask])
        fold_proba = model.predict_proba(x[test_mask])
        for class_idx, model_class in enumerate(model.classes_):
            proba[test_mask, int(model_class)] = fold_proba[:, class_idx]
        pred[test_mask] = np.argmax(proba[test_mask], axis=1)
        y_test = y[test_mask]
        fold_metrics.append(
            {
                "heldout_fold": fold,
                "test_rows": int(test_mask.sum()),
                "accuracy": round_float(accuracy_score(y_test, pred[test_mask])),
                "balanced_accuracy": round_float(balanced_accuracy_score(y_test, pred[test_mask])),
                "macro_f1": round_float(f1_score(y_test, pred[test_mask], average="macro", zero_division=0)),
            }
        )

    output = []
    for idx, row in enumerate(rows):
        item = dict(row)
        item["predicted_policy_action"] = ACTION_LABELS[int(pred[idx])]
        item["policy_action_agreement"] = item["predicted_policy_action"] == item["frozen_policy_action"]
        for action_idx, action in enumerate(ACTION_LABELS):
            item[f"oof_prob_{action}"] = float(proba[idx, action_idx])
        output.append(item)

    metrics = {
        "model": "scene_held_out_balanced_multinomial_logistic_regression",
        "accuracy": round_float(accuracy_score(y, pred)),
        "balanced_accuracy": round_float(balanced_accuracy_score(y, pred)),
        "macro_f1": round_float(f1_score(y, pred, average="macro", zero_division=0)),
        "fold_metrics": fold_metrics,
        "classes": list(ACTION_LABELS),
    }
    return output, metrics


def confusion_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for actual in ACTION_LABELS:
        group = [row for row in rows if row["frozen_policy_action"] == actual]
        pred_counts = Counter(row["predicted_policy_action"] for row in group)
        for predicted in ACTION_LABELS:
            result.append(
                {
                    "actual_action": actual,
                    "predicted_action": predicted,
                    "rows": int(pred_counts.get(predicted, 0)),
                }
            )
    return result


def per_action_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for action in ACTION_LABELS:
        tp = sum(
            1
            for row in rows
            if row["frozen_policy_action"] == action and row["predicted_policy_action"] == action
        )
        actual = sum(1 for row in rows if row["frozen_policy_action"] == action)
        predicted = sum(1 for row in rows if row["predicted_policy_action"] == action)
        result[action] = {
            "actual_rows": actual,
            "predicted_rows": predicted,
            "true_positive_rows": tp,
            "precision": round_float(tp / predicted if predicted else 0.0),
            "recall": round_float(tp / actual if actual else 0.0),
            "f1": round_float((2 * tp) / (actual + predicted) if (actual + predicted) else 0.0),
        }
    return result


def predicted_accept_summary(rows: list[dict[str, Any]], selected: list[dict[str, Any]]) -> dict[str, Any]:
    counts = label_counts(selected)
    rule_accept_ids = {
        row["candidate_id"] for row in rows if row["frozen_policy_action"] == "R0_safe_accept"
    }
    selected_ids = {row["candidate_id"] for row in selected}
    overlap = len(rule_accept_ids & selected_ids)
    extra = len(selected_ids - rule_accept_ids)
    return {
        "accepted_rows": len(selected),
        "beneficial": counts["beneficial"],
        "harmful": counts["harmful"],
        "no_risk_change": counts["no_risk_change"],
        "rule_accept_overlap": overlap,
        "extra_non_rule_accept_rows": extra,
        "accept_agreement_with_rule": round_float(overlap / len(rule_accept_ids) if rule_accept_ids else 0.0),
        "false_accept_contamination": counts["harmful"] + counts["no_risk_change"],
    }


def accept_threshold_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fixed_thresholds = [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995]
    output = []
    for threshold in fixed_thresholds:
        selected = [
            row
            for row in rows
            if row["predicted_policy_action"] == "R0_safe_accept"
            and num(row.get("oof_prob_R0_safe_accept")) >= threshold
        ]
        output.append(
            {
                "selection": "argmax_accept_and_min_probability",
                "threshold": threshold,
                **predicted_accept_summary(rows, selected),
            }
        )

    ranked = sorted(
        [row for row in rows if row["predicted_policy_action"] == "R0_safe_accept"],
        key=lambda row: num(row.get("oof_prob_R0_safe_accept")),
        reverse=True,
    )
    best_zero: dict[str, Any] | None = None
    for idx, row in enumerate(ranked, start=1):
        selected = ranked[:idx]
        summary = predicted_accept_summary(rows, selected)
        if summary["harmful"] == 0 and summary["no_risk_change"] == 0:
            best_zero = {
                "selection": "best_zero_contamination_oof_prefix_argmax_accept",
                "threshold": round_float(row.get("oof_prob_R0_safe_accept"), 8),
                **summary,
            }
        else:
            break
    if best_zero is None:
        best_zero = {
            "selection": "best_zero_contamination_oof_prefix_argmax_accept",
            "threshold": None,
            **predicted_accept_summary(rows, []),
        }
    output.append(best_zero)

    argmax_selected = [row for row in rows if row["predicted_policy_action"] == "R0_safe_accept"]
    argmax_summary = predicted_accept_summary(rows, argmax_selected)
    rule_accept_probs = [
        num(row.get("oof_prob_R0_safe_accept"))
        for row in rows
        if row["frozen_policy_action"] == "R0_safe_accept"
    ]
    prob_summary = {
        "min": round_float(min(rule_accept_probs)) if rule_accept_probs else None,
        "median": round_float(float(np.median(rule_accept_probs))) if rule_accept_probs else None,
        "mean": round_float(float(np.mean(rule_accept_probs))) if rule_accept_probs else None,
        "max": round_float(max(rule_accept_probs)) if rule_accept_probs else None,
    }
    success = {
        "argmax_accept_summary": argmax_summary,
        "best_zero_contamination_summary": best_zero,
        "rule_accept_probability_summary": prob_summary,
        "minimum_success": (
            best_zero["beneficial"] >= 250
            and best_zero["harmful"] == 0
            and best_zero["no_risk_change"] == 0
            and best_zero["accept_agreement_with_rule"] >= 0.80
        ),
        "good_success": (
            best_zero["beneficial"] >= 300
            and best_zero["harmful"] == 0
            and best_zero["no_risk_change"] == 0
            and best_zero["accept_agreement_with_rule"] >= 0.90
        ),
        "strong_success": (
            best_zero["beneficial"] >= 320
            and best_zero["harmful"] == 0
            and best_zero["no_risk_change"] == 0
            and best_zero["accept_agreement_with_rule"] >= 0.95
        ),
    }
    return output, success


def prediction_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "candidate_id",
        "sample_token",
        "scene_fold",
        "frozen_policy_action",
        "predicted_policy_action",
        "policy_action_agreement",
        "R0_label_for_audit",
        "stage10_9_policy_bucket",
        "stage10_9_policy_reason",
    ]
    fields.extend(f"oof_prob_{action}" for action in ACTION_LABELS)
    result = []
    for row in rows:
        item = {field: row.get(field, "") for field in fields}
        for key, value in list(item.items()):
            if isinstance(value, float):
                item[key] = round(value, 8)
        result.append(item)
    return result


def feature_importance_rows(x: np.ndarray, y: np.ndarray, names: list[str]) -> list[dict[str, Any]]:
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=111,
        ),
    )
    model.fit(x, y)
    clf = model.named_steps["logisticregression"]
    coefs = clf.coef_
    class_to_row = {int(label): idx for idx, label in enumerate(clf.classes_)}
    accept_idx = class_to_row[ACTION_LABELS.index("R0_safe_accept")]
    rows = []
    for idx, name in enumerate(names):
        rows.append(
            {
                "feature": name,
                "mean_abs_coefficient": round_float(float(np.mean(np.abs(coefs[:, idx]))), 8),
                "accept_coefficient": round_float(float(coefs[accept_idx, idx]), 8),
                "abs_accept_coefficient": round_float(abs(float(coefs[accept_idx, idx])), 8),
            }
        )
    return sorted(rows, key=lambda row: row["mean_abs_coefficient"] or 0.0, reverse=True)


def build_audit_markdown(report: dict[str, Any]) -> str:
    accept = report["accept_surrogate_summary"]["best_zero_contamination_summary"]
    argmax = report["accept_surrogate_summary"]["argmax_accept_summary"]
    metrics = report["distillation_metrics"]
    lines = [
        "# Stage 11.1 policy distillation surrogate audit",
        "",
        "Stage 11.1 distills the frozen defer-first policy action. It does not replace the policy.",
        "",
        "## Main judgment",
        "",
        (
            f"- Frozen policy main result remains {report['main_result']['beneficial']}/"
            f"{report['main_result']['harmful']}/{report['main_result']['no_risk_change']}."
        ),
        (
            f"- OOF policy-action agreement: {metrics['accuracy']}; "
            f"balanced agreement: {metrics['balanced_accuracy']}."
        ),
        (
            f"- Argmax learned accept: {argmax['beneficial']}/"
            f"{argmax['harmful']}/{argmax['no_risk_change']}."
        ),
        (
            f"- Best zero-contamination learned accept prefix: {accept['beneficial']}/"
            f"{accept['harmful']}/{accept['no_risk_change']}, "
            f"rule overlap {accept['rule_accept_overlap']}/332."
        ),
        "",
        "## Boundary",
        "",
        "- The target is frozen policy action, not R0 beneficial label.",
        "- Scene-held-out OOF split is used.",
        "- Learned accept is audit-only and is not merged into the main table.",
        "- DeepSets and direct recovery accept learning are not used.",
    ]
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    assert_model_feature_schema_clean()
    failures: list[str] = []
    policy = read_json(FULL_POLICY_TABLE)
    full_summary = read_json(FULL_AUDIT_SUMMARY)
    paper = read_json(PAPER_CONSOLIDATION)
    stage11_0 = read_json(STAGE11_0_REPORT)
    scene_meta = load_scene_metadata()

    for path, data in (
        (FULL_POLICY_TABLE, policy),
        (FULL_AUDIT_SUMMARY, full_summary),
        (PAPER_CONSOLIDATION, paper),
        (STAGE11_0_REPORT, stage11_0),
    ):
        if not data.get("ready"):
            failures.append(f"missing ready input: {rel(path)}")
    raw_rows = policy.get("rows") if isinstance(policy.get("rows"), list) else []
    if len(raw_rows) != 68298:
        failures.append(f"policy table rows expected 68298, got {len(raw_rows)}")
    if not scene_meta:
        failures.append(f"missing nuScenes scene metadata: {NUSCENES_META}")
    if failures:
        return {
            "schema_version": "calibguard.stage11_1_policy_distillation.v1",
            "stage": STAGE,
            "ready": False,
            "failures": failures,
        }

    rows = enrich_rows(raw_rows, scene_meta)
    vocab = categorical_vocab(rows)
    names = feature_names(vocab)
    x = build_matrix(rows, vocab)
    y = np.array([ACTION_LABELS.index(row["frozen_policy_action"]) for row in rows], dtype=int)
    oof_rows, metrics = train_oof_policy(rows, x)
    action_metrics = per_action_metrics(oof_rows)
    thresholds, accept_summary = accept_threshold_rows(oof_rows)
    importance = feature_importance_rows(x, y, names)

    main_counts = (
        ((paper.get("paper_main_claim") or {}).get("frozen_policy_full_transfer") or {})
        or ((full_summary.get("overall_policy_bucket_counts") or {}).get("R0_safe_accept") or {})
    )
    checks = {
        "stage10_18_ready_before_distillation": bool(paper.get("ready")),
        "stage11_0_learning_boundary_available": bool(stage11_0.get("ready")),
        "full_policy_table_ready": bool(policy.get("ready")) and len(raw_rows) == 68298,
        "scene_level_oof_ready": (
            scene_split_summary(rows)["scene_metadata_coverage"] == 1.0
            and scene_split_summary(rows)["fold_count"] == 4
            and not scene_split_summary(rows)["scene_leakage_detected"]
        ),
        "distillation_target_is_policy_action": True,
        "direct_beneficial_accept_classifier_trained": False,
        "recovery_accepts_added": False,
        "deepsets_started": False,
        "forbidden_label_fields_used_as_features": False,
        "frozen_policy_changed": False,
        "main_result_remains_332_0_0": (
            int(main_counts.get("beneficial", 0) or 0) == 332
            and int(main_counts.get("harmful", 0) or 0) == 0
            and int(main_counts.get("no_risk_change", 0) or 0) == 0
        ),
        "minimum_policy_distillation_success": bool(accept_summary["minimum_success"]),
        "good_policy_distillation_success": bool(accept_summary["good_success"]),
        "strong_policy_distillation_success": bool(accept_summary["strong_success"]),
    }

    report = {
        "schema_version": "calibguard.stage11_1_policy_distillation.v1",
        "stage": STAGE,
        "ready": True,
        "inputs": {
            "full_policy_table": rel(FULL_POLICY_TABLE),
            "full_audit_summary": rel(FULL_AUDIT_SUMMARY),
            "paper_consolidation": rel(PAPER_CONSOLIDATION),
            "stage11_0_learning_boundary": rel(STAGE11_0_REPORT),
            "nuscenes_metadata": str(NUSCENES_META),
        },
        "outputs": {
            "report": rel(REPORT),
            "oof_predictions": rel(OOF_PREDICTIONS),
            "action_confusion": rel(ACTION_CONFUSION),
            "accept_threshold_audit": rel(ACCEPT_THRESHOLD_AUDIT),
            "feature_importance": rel(FEATURE_IMPORTANCE),
            "audit_md": rel(AUDIT_MD),
        },
        "main_result": {
            "beneficial": int(main_counts.get("beneficial", 0) or 0),
            "harmful": int(main_counts.get("harmful", 0) or 0),
            "no_risk_change": int(main_counts.get("no_risk_change", 0) or 0),
        },
        "policy_action_distribution": action_distribution(rows),
        "scene_split_summary": scene_split_summary(rows),
        "feature_set": {
            "model_family": "balanced_multinomial_logistic_regression",
            "feature_count": len(names),
            "numeric_features": list(NUMERIC_FEATURES),
            "primary_evidence_features": list(PRIMARY_EVIDENCE_FEATURES),
            "snapshot_features": list(SNAPSHOT_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "missing_reason_features": list(MISSING_REASON_FEATURES),
            "forbidden_feature_fields": sorted(FORBIDDEN_FEATURE_FIELDS),
        },
        "distillation_metrics": metrics,
        "per_action_metrics": action_metrics,
        "accept_surrogate_summary": accept_summary,
        "stage11_1_checks": checks,
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "recovery_accepts_added": False,
            "learned_surrogate_only": True,
            "scene_held_out_oof_only": True,
            "target_is_frozen_policy_action": True,
            "target_is_not_R0_label": True,
            "direct_beneficial_accept_classifier_trained": False,
            "deepsets_started": False,
            "labels_used_for_policy_execution": False,
            "learned_accept_not_in_main_table": True,
            "main_claim_remains_332_0_0": True,
        },
        "research_judgment": {
            "stage11_1_verdict": (
                "policy_distillation_supports_structural_validation"
                if accept_summary["minimum_success"]
                else "policy_distillation_does_not_yet_recover_clean_accept_region"
            ),
            "paper_safe_sentence": (
                "A scene-held-out learned surrogate is trained to reproduce the frozen defer-first policy, "
                "using policy action rather than effect labels as the learning target; it is reported only as "
                "structural validation and does not expand the 332/0/0 main result."
            ),
        },
        "status_note": STATUS_MARKER,
        "failures": failures,
    }

    write_csv(OOF_PREDICTIONS, prediction_rows(oof_rows))
    write_csv(ACTION_CONFUSION, confusion_rows(oof_rows))
    write_csv(ACCEPT_THRESHOLD_AUDIT, thresholds)
    write_csv(FEATURE_IMPORTANCE, importance[:80])
    return report


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    if report.get("ready"):
        AUDIT_MD.write_text(build_audit_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "main_result": report.get("main_result"),
                "distillation_metrics": report.get("distillation_metrics"),
                "accept_surrogate_summary": report.get("accept_surrogate_summary"),
                "stage11_1_checks": report.get("stage11_1_checks"),
                "status_note": report.get("status_note"),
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
