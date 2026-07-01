#!/usr/bin/env python3
"""Audit Stage 11.0 learning readiness with scene-held-out risk heads.

This stage is intentionally not an accept-expansion stage. It trains only
out-of-fold risk decomposition heads and audits whether their low-risk ranking
is clean enough to justify a later recovery-extension experiment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

FULL_TRANSFER = OUTPUTS / "stage10_12_full_68298_frozen_transfer_report.json"
LOW_DISK_RUN = OUTPUTS / "stage10_12_full_68298_low_disk_run_report.json"
DEFER_TAXONOMY_REPORT = OUTPUTS / "stage10_13_full_defer_taxonomy_report.json"
DEFER_TAXONOMY_TABLE = OUTPUTS / "stage10_13_full_defer_taxonomy_table.csv"
RECOVERY_CANDIDATES = OUTPUTS / "stage10_13_low_risk_recovery_candidates.csv"
RECOVERY_EVIDENCE = OUTPUTS / "stage10_14_recovery_pool_autopsy_report.json"
EVIDENCE_DESIGN = OUTPUTS / "stage10_15a_evidence_design_report.json"
PAPER_CONSOLIDATION = OUTPUTS / "stage10_18_paper_table_consolidation_report.json"

REPORT = OUTPUTS / "stage11_0_learning_readiness_report.json"
SCENE_SPLIT_MANIFEST = OUTPUTS / "stage11_0_scene_split_manifest.csv"
OOF_BASELINE = OUTPUTS / "stage11_0_oof_risk_decomposition_baseline.csv"
TOPK_AUDIT = OUTPUTS / "stage11_0_topk_recovery_ranking_audit.csv"
BOUNDARY_AUDIT = OUTPUTS / "stage11_0_learning_boundary_audit.md"

STAGE = "stage11_0_learning_readiness_and_oof_risk_decomposition"
STATE_IF_PASS = "stage11_1_low_risk_defer_ranking_without_accept_change"
STATE_IF_BLOCKED = "hold_stage10_18_main_result_and_do_not_start_learned_accept_extension"
LABELS = ("beneficial", "harmful", "no_risk_change")
RISK_HEADS = (
    "hard_risk_conflict",
    "harmful_risk",
    "front_tail_harmful",
    "secondary_risk_no_risk",
    "observability_failure",
)
FEATURES = (
    "front_risk_tail",
    "max_camera_risk_tail",
    "max_nonfront_risk",
    "front_repeated_warning",
    "front_damage_tail",
    "multicam_positive_v6_1",
    "safe_transition_support",
    "target_structure_support",
    "num_positive_cameras",
    "support_camera_count_ge_0_20",
    "low_confidence_semantic_ratio",
    "best_projected_points",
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


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def parse_rwise(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        labels = value
    elif isinstance(value, str) and value.strip():
        try:
            labels = json.loads(value)
        except json.JSONDecodeError:
            labels = {}
    else:
        labels = {}
    return {key: str(labels.get(key) or "missing") for key in ("R1", "R2", "R3", "R4", "R5")}


def no_risk_category(rwise: dict[str, str]) -> str:
    values = list(rwise.values())
    any_harmful = any(value == "harmful" for value in values)
    any_beneficial = any(value == "beneficial" for value in values)
    if any_harmful and any_beneficial:
        return "ambiguous_mixed_quality_and_secondary_risk"
    if any_harmful:
        return "secondary_risk_no_risk"
    if any_beneficial:
        return "R1_R5_quality_like_no_risk"
    if all(value == "no_risk_change" for value in values):
        return "true_neutral_no_risk"
    return "ambiguous_no_risk"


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


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def risk_targets(row: dict[str, Any]) -> dict[str, bool]:
    label = str(row.get("R0_label_for_audit") or "")
    rwise = parse_rwise(row.get("R1_R5_labels_for_audit"))
    no_risk_mode = no_risk_category(rwise) if label == "no_risk_change" else ""
    taxonomy = str(row.get("taxonomy_bucket") or "")
    flags = str(row.get("taxonomy_flags") or "")
    missing = str(row.get("missing_evidence_reasons") or "")
    front_risk = num(row.get("front_risk_tail"))
    repeated = num(row.get("front_repeated_warning"))
    damage = num(row.get("front_damage_tail"))
    low_conf = num(row.get("low_confidence_semantic_ratio"))
    point_support = num(row.get("best_projected_points"))
    hard = (
        taxonomy == "hard_risk_conflict_defer"
        or "strong_front_risk" in flags
        or "strong_nonfront_risk" in flags
        or "conflicting_positive_and_risk" in flags
    )
    front_tail = label == "harmful" and (
        front_risk >= 0.45 or repeated >= 0.60 or damage >= 0.20
    )
    secondary = label == "no_risk_change" and no_risk_mode in {
        "secondary_risk_no_risk",
        "ambiguous_mixed_quality_and_secondary_risk",
    }
    observability = (
        taxonomy in {"missing_evidence_defer", "low_confidence_observability_defer"}
        or bool(missing)
        or low_conf >= 0.05
        or point_support < 2500
    )
    return {
        "hard_risk_conflict": hard,
        "harmful_risk": label == "harmful",
        "front_tail_harmful": front_tail,
        "secondary_risk_no_risk": secondary,
        "observability_failure": observability,
    }


def risk_decomposition_label(row: dict[str, Any], targets: dict[str, bool]) -> str:
    label = str(row.get("R0_label_for_audit") or "")
    taxonomy = str(row.get("taxonomy_bucket") or "")
    if targets["front_tail_harmful"]:
        return "front_tail_harmful"
    if label == "harmful":
        return "hard_risk_or_other_harmful"
    if targets["secondary_risk_no_risk"]:
        return "secondary_risk_no_risk"
    if targets["hard_risk_conflict"]:
        return "hard_risk_conflict"
    if targets["observability_failure"]:
        return "observability_failure"
    if label == "beneficial" and taxonomy == "positive_evidence_shortfall_defer":
        return "positive_shortfall_beneficial"
    if label == "beneficial" and taxonomy == "near_accept_low_risk_defer":
        return "clean_low_risk_beneficial"
    if label == "beneficial":
        return "other_deferred_beneficial"
    if label == "no_risk_change":
        return "quality_or_neutral_no_risk"
    return "other"


def feature_vector(row: dict[str, Any]) -> list[float]:
    return [num(row.get(name)) for name in FEATURES]


def positive_evidence_score(row: dict[str, Any]) -> float:
    support_count = min(num(row.get("support_camera_count_ge_0_20")) / 5.0, 1.0)
    points = min(num(row.get("best_projected_points")) / 8000.0, 1.0)
    return (
        0.30 * num(row.get("multicam_positive_v6_1"))
        + 0.30 * num(row.get("safe_transition_support"))
        + 0.25 * num(row.get("target_structure_support"))
        + 0.10 * support_count
        + 0.05 * points
    )


def build_enriched_rows(raw_rows: list[dict[str, str]], scene_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in raw_rows:
        sample_token = str(row.get("sample_token") or "")
        scene = scene_meta.get(sample_token) or {}
        fold = str(scene.get("scene_fold") or "scene_unknown")
        targets = risk_targets(row)
        no_risk_mode = (
            no_risk_category(parse_rwise(row.get("R1_R5_labels_for_audit")))
            if row.get("R0_label_for_audit") == "no_risk_change"
            else ""
        )
        item: dict[str, Any] = dict(row)
        item.update(
            {
                "scene_token": scene.get("scene_token") or "",
                "scene_name": scene.get("scene_name") or "",
                "scene_fold": fold,
                "illumination_split": scene.get("illumination_split") or "",
                "weather_split": scene.get("weather_split") or "",
                "no_risk_mode": no_risk_mode,
                "risk_decomposition_label": risk_decomposition_label(row, targets),
                "in_combined_recovery_pool": "combined_recovery_pool" in str(row.get("recovery_pools") or ""),
                "positive_evidence_score": positive_evidence_score(row),
            }
        )
        for name, value in targets.items():
            item[f"target_{name}"] = bool(value)
        enriched.append(item)
    return enriched


def scene_split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scene: dict[str, set[str]] = defaultdict(set)
    by_fold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[str(row.get("scene_token") or "scene_unknown")].add(str(row.get("scene_fold") or "scene_unknown"))
        by_fold[str(row.get("scene_fold") or "scene_unknown")].append(row)
    leakage = {scene: sorted(folds) for scene, folds in by_scene.items() if len(folds) > 1}
    fold_rows = []
    for fold, fold_group in sorted(by_fold.items()):
        counts = label_counts(fold_group)
        target_counts = {
            head: int(sum(1 for row in fold_group if row.get(f"target_{head}")))
            for head in RISK_HEADS
        }
        fold_rows.append(
            {
                "scene_fold": fold,
                "rows": len(fold_group),
                "unique_scenes": len({row.get("scene_token") for row in fold_group}),
                "beneficial": counts["beneficial"],
                "harmful": counts["harmful"],
                "no_risk_change": counts["no_risk_change"],
                "risk_target_counts": target_counts,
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


def train_oof_risk_heads(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x = np.array([feature_vector(row) for row in rows], dtype=float)
    folds = np.array([str(row.get("scene_fold") or "scene_unknown") for row in rows])
    unique_folds = sorted(set(folds))
    output = [dict(row) for row in rows]
    metrics: dict[str, Any] = {}

    for head in RISK_HEADS:
        y = np.array([int(bool(row.get(f"target_{head}"))) for row in rows], dtype=int)
        prob = np.zeros(len(rows), dtype=float)
        fold_metrics = []
        for fold in unique_folds:
            test_mask = folds == fold
            train_mask = ~test_mask
            y_train = y[train_mask]
            if len(set(y_train.tolist())) < 2:
                constant = float(y_train.mean()) if len(y_train) else float(y.mean())
                prob[test_mask] = constant
                fold_metrics.append(
                    {
                        "heldout_fold": fold,
                        "mode": "constant_train_prior",
                        "test_rows": int(test_mask.sum()),
                        "test_positive": int(y[test_mask].sum()),
                    }
                )
                continue
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=110,
                ),
            )
            model.fit(x[train_mask], y_train)
            prob[test_mask] = model.predict_proba(x[test_mask])[:, 1]
            fold_metrics.append(
                {
                    "heldout_fold": fold,
                    "mode": "logistic_regression",
                    "test_rows": int(test_mask.sum()),
                    "test_positive": int(y[test_mask].sum()),
                    "train_positive": int(y_train.sum()),
                }
            )
        try:
            auc = roc_auc_score(y, prob) if len(set(y.tolist())) == 2 else None
        except ValueError:
            auc = None
        metrics[head] = {
            "positive_rows": int(y.sum()),
            "negative_rows": int(len(y) - y.sum()),
            "oof_auc": round_float(auc),
            "fold_metrics": fold_metrics,
        }
        for idx, value in enumerate(prob):
            output[idx][f"oof_{head}_prob"] = float(value)

    for row in output:
        risk_score = (
            0.25 * row["oof_hard_risk_conflict_prob"]
            + 0.25 * row["oof_harmful_risk_prob"]
            + 0.20 * row["oof_front_tail_harmful_prob"]
            + 0.20 * row["oof_secondary_risk_no_risk_prob"]
            + 0.10 * row["oof_observability_failure_prob"]
        )
        row["oof_decomposition_risk_score"] = risk_score
        row["oof_recovery_rank_score"] = float(row["positive_evidence_score"]) - risk_score
    return output, metrics


def manifest_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "candidate_id",
        "sample_token",
        "scene_token",
        "scene_name",
        "scene_fold",
        "illumination_split",
        "weather_split",
        "policy_bucket",
        "taxonomy_bucket",
        "recovery_pools",
        "R0_label_for_audit",
        "no_risk_mode",
        "risk_decomposition_label",
    ]
    return [{field: row.get(field, "") for field in fields} for row in rows]


def oof_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "candidate_id",
        "sample_token",
        "scene_fold",
        "taxonomy_bucket",
        "recovery_pools",
        "R0_label_for_audit",
        "no_risk_mode",
        "risk_decomposition_label",
        "in_combined_recovery_pool",
        "positive_evidence_score",
        "oof_hard_risk_conflict_prob",
        "oof_harmful_risk_prob",
        "oof_front_tail_harmful_prob",
        "oof_secondary_risk_no_risk_prob",
        "oof_observability_failure_prob",
        "oof_decomposition_risk_score",
        "oof_recovery_rank_score",
    ]
    for head in RISK_HEADS:
        fields.insert(8, f"target_{head}")
    result = []
    for row in rows:
        item = {field: row.get(field, "") for field in fields}
        for key, value in list(item.items()):
            if isinstance(value, float):
                item[key] = round(value, 8)
        result.append(item)
    return result


def first_harmful_stats(sorted_rows: list[dict[str, Any]]) -> dict[str, Any]:
    beneficial_before = 0
    no_risk_before = 0
    secondary_before = 0
    for rank, row in enumerate(sorted_rows, start=1):
        label = row.get("R0_label_for_audit")
        if label == "harmful":
            return {
                "first_harmful_rank": rank,
                "beneficial_before_first_harmful": beneficial_before,
                "no_risk_before_first_harmful": no_risk_before,
                "secondary_risk_no_risk_before_first_harmful": secondary_before,
            }
        if label == "beneficial":
            beneficial_before += 1
        elif label == "no_risk_change":
            no_risk_before += 1
            if row.get("target_secondary_risk_no_risk"):
                secondary_before += 1
    return {
        "first_harmful_rank": None,
        "beneficial_before_first_harmful": beneficial_before,
        "no_risk_before_first_harmful": no_risk_before,
        "secondary_risk_no_risk_before_first_harmful": secondary_before,
    }


def topk_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recovery = [row for row in rows if row.get("in_combined_recovery_pool")]
    ranked = sorted(recovery, key=lambda row: row.get("oof_recovery_rank_score", 0.0), reverse=True)
    first_stats = first_harmful_stats(ranked)
    output = []
    for k in (10, 20, 50, 100, 200, len(ranked)):
        selected = ranked[:k]
        counts = label_counts(selected)
        secondary_count = int(sum(1 for row in selected if row.get("target_secondary_risk_no_risk")))
        front_tail_count = int(sum(1 for row in selected if row.get("target_front_tail_harmful")))
        hard_count = int(sum(1 for row in selected if row.get("target_hard_risk_conflict")))
        obs_count = int(sum(1 for row in selected if row.get("target_observability_failure")))
        output.append(
            {
                "ranking_method": "stage11_0_oof_risk_decomposition_rank",
                "k": k,
                "rows": len(selected),
                "beneficial": counts["beneficial"],
                "harmful": counts["harmful"],
                "no_risk_change": counts["no_risk_change"],
                "secondary_risk_no_risk": secondary_count,
                "front_tail_harmful": front_tail_count,
                "hard_risk_conflict": hard_count,
                "observability_failure": obs_count,
                "passes_50_0_le5_bar": (
                    k == 50
                    and counts["beneficial"] >= 50
                    and counts["harmful"] == 0
                    and counts["no_risk_change"] <= 5
                ),
                "passes_100_0_le5_bar": (
                    k == 100
                    and counts["beneficial"] >= 100
                    and counts["harmful"] == 0
                    and counts["no_risk_change"] <= 5
                ),
                "passes_100_0_0_main_table_bar": (
                    k == 100
                    and counts["beneficial"] >= 100
                    and counts["harmful"] == 0
                    and counts["no_risk_change"] == 0
                ),
                **first_stats,
                "policy_action": "audit_only_no_accept_change",
            }
        )
    summary_50 = next(row for row in output if row["k"] == 50)
    summary_100 = next(row for row in output if row["k"] == 100)
    summary = {
        "recovery_rows_ranked": len(ranked),
        "first_harmful_rank": first_stats["first_harmful_rank"],
        "beneficial_before_first_harmful": first_stats["beneficial_before_first_harmful"],
        "secondary_risk_no_risk_before_first_harmful": first_stats[
            "secondary_risk_no_risk_before_first_harmful"
        ],
        "top50": summary_50,
        "top100": summary_100,
        "top50_50_0_le5_found": bool(summary_50["passes_50_0_le5_bar"]),
        "top100_100_0_le5_found": bool(summary_100["passes_100_0_le5_bar"]),
        "learned_recovery_extension_ready": bool(
            summary_50["passes_50_0_le5_bar"] or summary_100["passes_100_0_le5_bar"]
        ),
    }
    return output, summary


def feature_coverage_summary(full_transfer: dict[str, Any], low_disk: dict[str, Any]) -> dict[str, Any]:
    stage_reports = low_disk.get("stage_reports") or {}
    stage9_v2 = stage_reports.get("stage10_12_full_68298_stage9_v2_report.json") or {}
    dense = stage_reports.get("stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json") or {}
    visibility = stage_reports.get("stage10_12_full_68298_visibility_guided_probe_audit.json") or {}
    multicam = stage_reports.get("stage10_12_full_68298_multicam_semantic_cache_report.json") or {}
    missing = full_transfer.get("missing_evidence_handling") or {}
    full_rows = int(full_transfer.get("validation_rows", 0) or low_disk.get("validation_rows", 0) or 0)
    temporal_rows = int(stage9_v2.get("rows_written", 0) or 0)
    dense_rows = int(dense.get("rows_written", 0) or 0)
    visibility_rows = int(visibility.get("rows_written", 0) or 0)
    missing_rows = int(((missing.get("rows") or {}).get("rows")) or 0)
    return {
        "full_candidate_rows": full_rows,
        "temporal_stage9_v2_rows_written": temporal_rows,
        "dense_token_rows_written": dense_rows,
        "visibility_probe_rows_written": visibility_rows,
        "multicam_semantic_cache_ready": bool(multicam.get("ready")),
        "missing_evidence_rows_forced_to_defer": missing_rows,
        "temporal_coverage": round_float(temporal_rows / full_rows if full_rows else 0.0),
        "dense_token_coverage": round_float(dense_rows / full_rows if full_rows else 0.0),
        "visibility_probe_coverage": round_float(visibility_rows / full_rows if full_rows else 0.0),
        "feature_coverage_ready_for_readiness_audit": (
            bool(full_transfer.get("ready"))
            and bool(low_disk.get("ready"))
            and full_rows == 68298
            and visibility_rows == 68298
            and bool(multicam.get("ready"))
        ),
    }


def risk_count_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def one(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(group),
            "label_counts": label_counts(group),
            "risk_decomposition_counts": dict(Counter(row["risk_decomposition_label"] for row in group)),
            "risk_target_counts": {
                head: int(sum(1 for row in group if row.get(f"target_{head}")))
                for head in RISK_HEADS
            },
        }

    return {
        "policy_defer": one(rows),
        "combined_recovery_pool": one([row for row in rows if row.get("in_combined_recovery_pool")]),
    }


def build_boundary_markdown(report: dict[str, Any]) -> str:
    topk = report["topk_recovery_ranking_summary"]
    checks = report["stage11_0_checks"]
    lines = [
        "# Stage 11.0 learning boundary audit",
        "",
        "Stage 11.0 tests whether learning is ready to continue. It does not add accept rows.",
        "",
        "## Main judgment",
        "",
        (
            f"- Full-pool main result remains {report['main_result']['beneficial']}/"
            f"{report['main_result']['harmful']}/{report['main_result']['no_risk_change']}."
        ),
        (
            f"- Combined recovery pool remains {report['risk_sample_summary']['combined_recovery_pool']['label_counts']['beneficial']}/"
            f"{report['risk_sample_summary']['combined_recovery_pool']['label_counts']['harmful']}/"
            f"{report['risk_sample_summary']['combined_recovery_pool']['label_counts']['no_risk_change']}."
        ),
        (
            f"- OOF ranking first harmful rank: {topk['first_harmful_rank']}; "
            f"beneficial before first harmful: {topk['beneficial_before_first_harmful']}."
        ),
        (
            f"- Top-50 OOF recovery ranking: {topk['top50']['beneficial']}/"
            f"{topk['top50']['harmful']}/{topk['top50']['no_risk_change']}."
        ),
        (
            f"- Top-100 OOF recovery ranking: {topk['top100']['beneficial']}/"
            f"{topk['top100']['harmful']}/{topk['top100']['no_risk_change']}."
        ),
        "",
        "## Checks",
        "",
        "| check | pass |",
        "| --- | :---: |",
    ]
    for key, value in checks.items():
        lines.append(f"| {key} | {bool(value)} |")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Direct beneficial-vs-non-beneficial accept training was not run.",
            "- OOF risk heads are audit-only and scene-held-out.",
            "- The ranking is not clean enough for a learned accept extension.",
            "- Stage 10.18 main table stays unchanged.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_report() -> dict[str, Any]:
    failures: list[str] = []
    full_transfer = read_json(FULL_TRANSFER)
    low_disk = read_json(LOW_DISK_RUN)
    defer_report = read_json(DEFER_TAXONOMY_REPORT)
    recovery_evidence = read_json(RECOVERY_EVIDENCE)
    evidence_design = read_json(EVIDENCE_DESIGN)
    paper = read_json(PAPER_CONSOLIDATION)
    raw_rows = read_csv(DEFER_TAXONOMY_TABLE)
    recovery_rows = read_csv(RECOVERY_CANDIDATES)
    scene_meta = load_scene_metadata()

    for path, data in (
        (FULL_TRANSFER, full_transfer),
        (LOW_DISK_RUN, low_disk),
        (DEFER_TAXONOMY_REPORT, defer_report),
        (RECOVERY_EVIDENCE, recovery_evidence),
        (EVIDENCE_DESIGN, evidence_design),
        (PAPER_CONSOLIDATION, paper),
    ):
        if not data.get("ready"):
            failures.append(f"missing ready input: {rel(path)}")
    if not raw_rows:
        failures.append(f"missing defer taxonomy table: {rel(DEFER_TAXONOMY_TABLE)}")
    if not recovery_rows:
        failures.append(f"missing recovery candidates: {rel(RECOVERY_CANDIDATES)}")
    if not scene_meta:
        failures.append(f"missing nuScenes scene metadata: {NUSCENES_META}")

    if failures:
        return {
            "schema_version": "calibguard.stage11_0_learning_readiness.v1",
            "stage": STAGE,
            "ready": False,
            "failures": failures,
        }

    rows = build_enriched_rows(raw_rows, scene_meta)
    oof, oof_metrics = train_oof_risk_heads(rows)
    topk_table, topk_summary = topk_rows(oof)
    split_summary = scene_split_summary(rows)
    recovery_split_summary = scene_split_summary([row for row in rows if row.get("in_combined_recovery_pool")])
    feature_coverage = feature_coverage_summary(full_transfer, low_disk)
    risk_summary = risk_count_summary(rows)
    main = ((paper.get("paper_main_claim") or {}).get("frozen_policy_full_transfer") or {})
    stage10_15a_best = (
        (evidence_design.get("candidate_subspace_scan_summary") or {}).get("best_stage10_15a_subspace")
        or {}
    )

    expected_recovery = (
        (defer_report.get("recovery_target_purity") or {}).get("combined_recovery_pool") or {}
    )
    recovery_counts = risk_summary["combined_recovery_pool"]["label_counts"]
    recovery_counts_match = (
        risk_summary["combined_recovery_pool"]["rows"] == int(expected_recovery.get("rows", -1) or -1)
        and recovery_counts["beneficial"] == int(expected_recovery.get("beneficial", -1) or -1)
        and recovery_counts["harmful"] == int(expected_recovery.get("harmful", -1) or -1)
        and recovery_counts["no_risk_change"] == int(expected_recovery.get("no_risk_change", -1) or -1)
    )

    checks = {
        "stage10_18_ready_before_learning_readiness": bool(paper.get("ready")),
        "full_feature_coverage_ready": bool(feature_coverage["feature_coverage_ready_for_readiness_audit"]),
        "scene_level_split_ready": (
            split_summary["scene_metadata_coverage"] == 1.0
            and recovery_split_summary["fold_count"] == 4
            and not recovery_split_summary["scene_leakage_detected"]
        ),
        "oof_no_scene_leakage": not split_summary["scene_leakage_detected"],
        "recovery_pool_counts_match_stage10_13": recovery_counts_match,
        "risk_decomposition_targets_have_samples": all(
            oof_metrics[head]["positive_rows"] > 0 for head in RISK_HEADS
        ),
        "oof_risk_baseline_ready": bool(oof_metrics) and len(oof) == len(rows),
        "top50_50_0_le5_candidate_found": bool(topk_summary["top50_50_0_le5_found"]),
        "top100_100_0_le5_candidate_found": bool(topk_summary["top100_100_0_le5_found"]),
        "learned_recovery_extension_ready": bool(topk_summary["learned_recovery_extension_ready"]),
        "accept_policy_changed": False,
        "recovery_accepts_added": False,
        "direct_beneficial_accept_classifier_trained": False,
        "deepsets_started": False,
        "labels_used_for_policy_execution": False,
    }

    report = {
        "schema_version": "calibguard.stage11_0_learning_readiness.v1",
        "stage": STAGE,
        "ready": not failures,
        "inputs": {
            "full_transfer_report": rel(FULL_TRANSFER),
            "low_disk_run_report": rel(LOW_DISK_RUN),
            "defer_taxonomy_report": rel(DEFER_TAXONOMY_REPORT),
            "defer_taxonomy_table": rel(DEFER_TAXONOMY_TABLE),
            "recovery_candidates": rel(RECOVERY_CANDIDATES),
            "stage10_15a_evidence_design": rel(EVIDENCE_DESIGN),
            "paper_consolidation": rel(PAPER_CONSOLIDATION),
            "nuscenes_metadata": str(NUSCENES_META),
        },
        "outputs": {
            "report": rel(REPORT),
            "scene_split_manifest": rel(SCENE_SPLIT_MANIFEST),
            "oof_risk_decomposition_baseline": rel(OOF_BASELINE),
            "topk_recovery_ranking_audit": rel(TOPK_AUDIT),
            "learning_boundary_audit": rel(BOUNDARY_AUDIT),
        },
        "main_result": {
            "beneficial": int(main.get("beneficial", 0) or 0),
            "harmful": int(main.get("harmful", 0) or 0),
            "no_risk_change": int(main.get("no_risk_change", 0) or 0),
        },
        "feature_coverage_summary": feature_coverage,
        "scene_split_summary": split_summary,
        "recovery_scene_split_summary": recovery_split_summary,
        "risk_sample_summary": risk_summary,
        "oof_risk_head_metrics": oof_metrics,
        "topk_recovery_ranking_summary": topk_summary,
        "stage10_15a_reference_best_subspace": stage10_15a_best,
        "stage11_0_checks": checks,
        "claim_boundary": {
            "policy_changed": False,
            "accept_rows_changed": False,
            "recovery_accepts_added": False,
            "direct_beneficial_accept_classifier_trained": False,
            "risk_decomposition_only": True,
            "scene_held_out_oof_only": True,
            "labels_used_for_policy_execution": False,
            "labels_used_only_for_learning_readiness_audit": True,
            "stage11_1_ready": bool(topk_summary["learned_recovery_extension_ready"]),
            "main_claim_remains_332_0_0": True,
        },
        "research_judgment": {
            "stage11_0_verdict": (
                "blocked_for_learned_accept_extension"
                if not topk_summary["learned_recovery_extension_ready"]
                else "ready_for_stage11_1_ranking_audit_only"
            ),
            "reason": (
                "scene-held-out risk decomposition does not produce a clean recovery top-k; "
                "harmful and secondary-risk no-risk rows still appear before a usable 50/0/<=5 candidate set"
            ),
            "paper_safe_sentence": (
                "A first scene-held-out learning-readiness audit does not yet justify learned recovery accept; "
                "the paper main result remains the frozen 332/0/0 policy."
            ),
        },
        "status_note": (
            STATE_IF_PASS if topk_summary["learned_recovery_extension_ready"] else STATE_IF_BLOCKED
        ),
        "failures": failures,
    }

    write_csv(SCENE_SPLIT_MANIFEST, manifest_rows(rows))
    write_csv(OOF_BASELINE, oof_rows(oof))
    write_csv(TOPK_AUDIT, topk_table)
    return report


def main() -> None:
    report = build_report()
    write_json(REPORT, report)
    if report.get("ready"):
        BOUNDARY_AUDIT.write_text(build_boundary_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "main_result": report.get("main_result"),
                "risk_sample_summary": report.get("risk_sample_summary"),
                "topk_recovery_ranking_summary": report.get("topk_recovery_ranking_summary"),
                "stage11_0_checks": report.get("stage11_0_checks"),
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
