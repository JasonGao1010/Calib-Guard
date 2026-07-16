#!/usr/bin/env python3
"""Stage 16.2 freedom and identifiability audit.

This is a read-only audit. It fits diagnostic score replayers from already
exported Stage 16 scores, but it never trains an action policy, tunes an accept
threshold, or writes a new policy table. R0 labels are used only for the final
offline audit sections.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

MANIFEST = OUTPUTS / "stage16_observable_manifest.jsonl"
MANIFEST_REPORT = OUTPUTS / "stage16_observable_manifest_report.json"
SCORES = OUTPUTS / "stage16_training_scores.csv"
COMPLEMENT_FREEZE = OUTPUTS / "stage16_complement_index_freeze.json"
STAGE16_FINAL_AUDIT = OUTPUTS / "stage16_final_audit_report.json"
FROZEN_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
MULTICAM_CACHE = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
TEMPORAL_EVIDENCE = OUTPUTS / "stage10_12_full_68298_stage9_v2.jsonl"

REPORT = OUTPUTS / "stage16_2_freedom_identifiability_report.json"
EXPANSION_CURVE = OUTPUTS / "stage16_2_freedom_expansion_curve.csv"
WITHIN_BUCKET_TABLE = OUTPUTS / "stage16_2_within_bucket_residual_audit.csv"
RANK_TRANSFORM_TABLE = OUTPUTS / "stage16_2_rank_transform_audit.csv"

LABELS = ("beneficial", "harmful", "no_risk_change")
CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
RESIDUAL_FEATURES = (
    "risk_dense",
    "risk_free_space",
    "risk_boundary",
    "risk_depth",
    "risk_multicam_disagreement",
    "stability_temporal",
    "stability_sweep",
    "stability_projection",
    "utility_struct",
    "utility_projection",
    "utility_agreement",
    "camera_support_count",
)
PROJECTION_FEATURES = (
    "nearest_core_distance",
    "utility_proxy",
    "candidate_magnitude",
    "temporal_stable",
    "temporal_mixed",
    "temporal_unstable",
    "camera_high_disagreement",
    "camera_positive_agreement",
    "camera_low_structure",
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
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{rel(path)}:{line_number} is invalid JSONL") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def rankdata(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(xs: list[float], ys: list[float]) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float("nan")
    return pearson(rankdata(x.tolist()).tolist(), rankdata(y.tolist()).tolist())


def kendall_tau(xs: list[float], ys: list[float], max_pairs: int = 200_000) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    if n < 3:
        return float("nan")
    total_pairs = n * (n - 1) // 2
    if total_pairs > max_pairs:
        step = max(1, total_pairs // max_pairs)
    else:
        step = 1
    concordant = 0
    discordant = 0
    seen = 0
    for i in range(n):
        for j in range(i + 1, n):
            if seen % step != 0:
                seen += 1
                continue
            seen += 1
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            prod = dx * dy
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = concordant + discordant
    if denom == 0:
        return float("nan")
    return float((concordant - discordant) / denom)


def auc_binary(scores: list[float], labels: list[int]) -> float:
    score_arr = np.asarray(scores, dtype=np.float64)
    label_arr = np.asarray(labels, dtype=np.int64)
    mask = np.isfinite(score_arr)
    score_arr = score_arr[mask]
    label_arr = label_arr[mask]
    pos = int(label_arr.sum())
    neg = int(label_arr.size - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(score_arr.tolist()) + 1.0
    pos_rank_sum = float(ranks[label_arr == 1].sum())
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("label") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def vector_l1(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def decile(value: float, values: list[float]) -> int:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return 0
    rank = float(np.sum(arr <= value)) / max(float(arr.size), 1.0)
    return int(max(0, min(9, math.floor(rank * 10.0))))


def load_policy_rows() -> dict[str, dict[str, Any]]:
    payload = read_json(FROZEN_POLICY_TABLE)
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
    return {str(row.get("candidate_id") or ""): row for row in rows if row.get("candidate_id")}


def load_manifest_rows() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(MANIFEST):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            rows[candidate_id] = row
    return rows


def load_multicam_signatures(requested: set[str]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, row in iter_jsonl(MULTICAM_CACHE):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in requested:
            grouped[candidate_id].append(row)
    signatures: dict[str, dict[str, Any]] = {}
    for candidate_id, rows in grouped.items():
        camera_scores = {camera: 0.0 for camera in CAMERAS}
        camera_shared = {camera: 0.0 for camera in CAMERAS}
        usable = 0
        for row in rows:
            if not (
                bool(row.get("image_readable"))
                and bool(row.get("cache_ready"))
                and bool(row.get("projection_aligned"))
                and bool(row.get("usable_projected_semantics"))
            ):
                continue
            usable += 1
            camera = str(row.get("camera") or "")
            projected = row.get("projected_semantics") or {}
            current = projected.get("current_all") or {}
            candidate = projected.get("candidate_all") or {}
            projection = row.get("projection") or {}
            gain = (
                safe_float(candidate.get("support_fraction"))
                + safe_float(candidate.get("target_fraction"))
                - safe_float(candidate.get("free_space_fraction"))
                - safe_float(current.get("support_fraction"))
                - safe_float(current.get("target_fraction"))
                + safe_float(current.get("free_space_fraction"))
            )
            if camera in camera_scores:
                camera_scores[camera] = gain
                camera_shared[camera] = safe_float(projection.get("shared_projected_fraction_of_points"))
        vector = [camera_scores[camera] for camera in CAMERAS]
        shared_vector = [camera_shared[camera] for camera in CAMERAS]
        dominant_camera = CAMERAS[int(np.argmax(np.asarray(vector, dtype=np.float64)))] if vector else "missing"
        signatures[candidate_id] = {
            "usable_camera_rows": usable,
            "camera_gain_vector": vector,
            "camera_shared_vector": shared_vector,
            "dominant_camera": dominant_camera,
            "camera_assignment_key": "|".join(
                camera for camera, _ in sorted(camera_scores.items(), key=lambda item: item[1], reverse=True)
            ),
        }
    return signatures


def load_temporal_signatures(requested: set[str]) -> dict[str, dict[str, Any]]:
    signatures: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(TEMPORAL_EVIDENCE):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in requested:
            continue
        summary = row.get("token_summary") or {}
        frames = summary.get("frame_summaries") if isinstance(summary.get("frame_summaries"), list) else []
        ordered = sorted(frames, key=lambda item: int(item.get("frame_offset", 0) or 0))
        gain = [safe_float(frame.get("gain_top_mean")) for frame in ordered]
        hazard = [safe_float(frame.get("hazard_top_mean")) for frame in ordered]
        signatures[candidate_id] = {
            "temporal_gain_vector": gain,
            "temporal_hazard_vector": hazard,
            "temporal_order_key": "|".join(
                "g" if g > h else "h" if h > g else "t" for g, h in zip(gain, hazard)
            ),
            "temporal_frame_count": len(ordered),
        }
    return signatures


def projection_vector(row: dict[str, Any]) -> list[float]:
    temporal = str(row.get("temporal_signature") or "")
    camera = str(row.get("camera_pattern") or "")
    return [
        float(row["nearest_core_distance"]),
        float(row["utility_proxy"]),
        float(row["candidate_magnitude"]),
        1.0 if temporal == "stable_temporal" else 0.0,
        1.0 if temporal == "mixed_temporal" else 0.0,
        1.0 if temporal == "unstable_temporal" else 0.0,
        1.0 if camera == "high_camera_disagreement" else 0.0,
        1.0 if camera == "positive_camera_agreement" else 0.0,
        1.0 if camera == "low_camera_structure" else 0.0,
    ]


def fit_ridge(features: np.ndarray, target: np.ndarray, alpha: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std <= 1e-12] = 1.0
    xz = (x - mean) / std
    design = np.concatenate([np.ones((xz.shape[0], 1)), xz], axis=1)
    eye = np.eye(design.shape[1], dtype=np.float64)
    eye[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + alpha * eye, design.T @ y)
    pred = design @ coef
    return coef, pred


def topk_overlap(rows: list[dict[str, Any]], a_key: str, b_key: str, k: int) -> float:
    if not rows:
        return 0.0
    k = min(k, len(rows))
    top_a = {row["candidate_id"] for row in sorted(rows, key=lambda item: float(item[a_key]), reverse=True)[:k]}
    top_b = {row["candidate_id"] for row in sorted(rows, key=lambda item: float(item[b_key]), reverse=True)[:k]}
    return float(len(top_a & top_b) / max(k, 1))


def expansion_rows(
    rows: list[dict[str, Any]],
    domain_name: str,
    score_key: str,
    ks: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ranked = sorted(rows, key=lambda item: float(item[score_key]), reverse=True)
    curve_rows: list[dict[str, Any]] = []
    first_harmful_rank: int | None = None
    best_zero_harmful_delta = 0
    best_zero_harmful_zero_norisk_delta = 0
    running = Counter()
    for rank, row in enumerate(ranked, start=1):
        label = str(row.get("label") or "missing")
        running[label] += 1
        if label == "harmful" and first_harmful_rank is None:
            first_harmful_rank = rank
        if running["harmful"] == 0:
            best_zero_harmful_delta = rank
            if running["no_risk_change"] == 0:
                best_zero_harmful_zero_norisk_delta = rank
    for k in ks:
        selected = ranked[: min(k, len(ranked))]
        counts = label_counts(selected)
        curve_rows.append(
            {
                "domain": domain_name,
                "score": score_key,
                "delta_k": k,
                "evaluated_delta_rows": len(selected),
                "delta_beneficial": counts["beneficial"],
                "delta_harmful": counts["harmful"],
                "delta_no_risk_change": counts["no_risk_change"],
                "delta_harmful_zero": counts["harmful"] == 0,
                "delta_no_risk_zero": counts["no_risk_change"] == 0,
                "policy_action": "audit_only_no_policy_merge",
            }
        )
    summary = {
        "rows": len(ranked),
        "score": score_key,
        "first_harmful_rank": first_harmful_rank,
        "best_zero_harmful_delta": best_zero_harmful_delta,
        "best_zero_harmful_zero_norisk_delta": best_zero_harmful_zero_norisk_delta,
        "label_counts": label_counts(ranked),
    }
    return curve_rows, summary


def choose_donor(
    row: dict[str, Any],
    bucket_rows: list[dict[str, Any]],
    transform: str,
) -> dict[str, Any] | None:
    candidates = [item for item in bucket_rows if item["candidate_id"] != row["candidate_id"]]
    if not candidates:
        return None
    if transform == "geometry_residual_swap":
        def key(item: dict[str, Any]) -> float:
            return vector_l1(row["geometry_vector"], item["geometry_vector"])

    elif transform == "camera_assignment_swap":
        def key(item: dict[str, Any]) -> float:
            return (
                1.0 if item.get("dominant_camera") != row.get("dominant_camera") else 0.0
            ) + vector_l1(row["camera_gain_vector"], item["camera_gain_vector"])

    elif transform == "temporal_order_swap":
        def key(item: dict[str, Any]) -> float:
            return (
                1.0 if item.get("temporal_order_key") != row.get("temporal_order_key") else 0.0
            ) + vector_l1(row["temporal_gain_vector"], item["temporal_gain_vector"])

    else:
        def key(item: dict[str, Any]) -> float:
            return abs(float(item["residual_score"]) - float(row["residual_score"]))

    donor = max(candidates, key=key)
    if key(donor) <= 1e-12:
        return None
    return donor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", default="1,2,5,10,20,50,100,200,500,1000")
    parser.add_argument("--min-bucket-size", type=int, default=12)
    args = parser.parse_args()

    failures: list[str] = []
    for path in (
        MANIFEST,
        MANIFEST_REPORT,
        SCORES,
        COMPLEMENT_FREEZE,
        STAGE16_FINAL_AUDIT,
        FROZEN_POLICY_TABLE,
        MULTICAM_CACHE,
        TEMPORAL_EVIDENCE,
    ):
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")

    manifest_report = read_json(MANIFEST_REPORT)
    stage16_final = read_json(STAGE16_FINAL_AUDIT)
    complement = read_json(COMPLEMENT_FREEZE)
    if not bool(manifest_report.get("ready")):
        failures.append("Stage 16 observable manifest report is not ready")
    if not bool(stage16_final.get("ready")):
        failures.append("Stage 16 final audit is not ready")
    if not bool(complement.get("ready")):
        failures.append("Stage 16 complement freeze is not ready")

    rows: list[dict[str, Any]] = []
    projection_summary: dict[str, Any] = {}
    rule_independence: dict[str, Any] = {}
    within_summary: dict[str, Any] = {}
    rank_transform_summary: dict[str, Any] = {}
    expansion_summary: dict[str, Any] = {}
    verdict = "blocked_inputs_missing"
    verdict_reason = "required Stage 16 inputs were not available"

    if not failures:
        manifest_by_id = load_manifest_rows()
        score_by_id = {str(row.get("candidate_id") or ""): row for row in read_csv(SCORES)}
        policy_by_id = load_policy_rows()
        requested = set(manifest_by_id)
        multicam = load_multicam_signatures(requested)
        temporal = load_temporal_signatures(requested)
        strict_indices = set(int(idx) for idx in complement.get("strict_complement_indices") or [])
        diagnostic_indices = set(int(idx) for idx in complement.get("diagnostic_complement_indices") or [])

        distance_values: list[float] = []
        utility_values: list[float] = []
        magnitude_values: list[float] = []
        staged_rows: list[dict[str, Any]] = []
        for candidate_id, manifest in manifest_by_id.items():
            score = score_by_id.get(candidate_id)
            policy = policy_by_id.get(candidate_id)
            if not score or not policy:
                continue
            if not bool(manifest.get("evidence_complete")):
                continue
            signature = manifest.get("signature") or {}
            features = manifest.get("observable_features") or {}
            targets = manifest.get("observable_targets") or {}
            manifest_index = int(manifest.get("manifest_index", -1))
            anchor = str(manifest.get("anchor_stratum") or "")
            nearest = safe_float(signature.get("nearest_core_safe_distance"))
            utility = safe_float(targets.get("delta_utility"))
            magnitude = safe_float(features.get("candidate_magnitude"))
            row = {
                "candidate_id": candidate_id,
                "manifest_index": manifest_index,
                "anchor_stratum": anchor,
                "label": str(policy.get("R0_label_for_audit") or "missing"),
                "policy_bucket": str(policy.get("stage10_9_policy_bucket") or ""),
                "scene_fold": str(manifest.get("scene_fold") or ""),
                "scene_token": str(manifest.get("scene_token") or ""),
                "nearest_core_distance": nearest,
                "utility_proxy": utility,
                "candidate_magnitude": magnitude,
                "temporal_signature": str(signature.get("temporal_signature") or ""),
                "camera_pattern": str(signature.get("camera_disagreement_pattern") or ""),
                "learned_score": safe_float(score.get("log_gated_score")),
                "risk_score": safe_float(score.get("risk_score")),
                "utility_score": safe_float(score.get("utility_score")),
                "in_strict_complement": manifest_index in strict_indices,
                "in_diagnostic_complement": manifest_index in diagnostic_indices,
                "is_core_safe": anchor == "core_safe_332" or str(policy.get("stage10_9_policy_bucket")) == "R0_safe_accept",
                "geometry_vector": [
                    safe_float(features.get("risk_dense")),
                    safe_float(features.get("risk_free_space")),
                    safe_float(features.get("risk_boundary")),
                    safe_float(features.get("risk_depth")),
                ],
            }
            for key in RESIDUAL_FEATURES:
                row[key] = safe_float(features.get(key))
            camera_sig = multicam.get(candidate_id) or {}
            temporal_sig = temporal.get(candidate_id) or {}
            row["camera_gain_vector"] = list(camera_sig.get("camera_gain_vector") or [])
            row["dominant_camera"] = str(camera_sig.get("dominant_camera") or "missing")
            row["camera_assignment_key"] = str(camera_sig.get("camera_assignment_key") or "missing")
            row["temporal_gain_vector"] = list(temporal_sig.get("temporal_gain_vector") or [])
            row["temporal_order_key"] = str(temporal_sig.get("temporal_order_key") or "missing")
            staged_rows.append(row)
            if not row["is_core_safe"]:
                distance_values.append(nearest)
                utility_values.append(utility)
                magnitude_values.append(magnitude)

        if not staged_rows:
            failures.append("no joined Stage 16 rows available for freedom audit")
        else:
            for row in staged_rows:
                row["distance_decile"] = decile(float(row["nearest_core_distance"]), distance_values)
                row["utility_decile"] = decile(float(row["utility_proxy"]), utility_values)
                row["magnitude_decile"] = decile(float(row["candidate_magnitude"]), magnitude_values)
                row["rule_bucket"] = (
                    f"d{row['distance_decile']}_u{row['utility_decile']}_"
                    f"m{row['magnitude_decile']}_{row['scene_fold']}"
                )
            rows = [row for row in staged_rows if not row["is_core_safe"]]

    if not failures:
        y = np.asarray([float(row["learned_score"]) for row in rows], dtype=np.float64)
        x_projection = np.asarray([projection_vector(row) for row in rows], dtype=np.float64)
        _, projection_pred = fit_ridge(x_projection, y)
        residual = y - projection_pred
        for row, pred, residual_score in zip(rows, projection_pred, residual):
            row["projection_score"] = float(pred)
            row["residual_score"] = float(residual_score)

        learned = [float(row["learned_score"]) for row in rows]
        projection = [float(row["projection_score"]) for row in rows]
        residual_scores = [float(row["residual_score"]) for row in rows]
        labels_beneficial = [1 if row["label"] == "beneficial" else 0 for row in rows]
        labels_harmful = [1 if row["label"] == "harmful" else 0 for row in rows]
        ss_res = float(np.sum((y - projection_pred) ** 2))
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
        projection_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        projection_summary = {
            "rows": len(rows),
            "features": list(PROJECTION_FEATURES),
            "r2_explaining_learned_score": round(projection_r2, 8),
            "learned_vs_projection_spearman": finite_or_none(round(spearman(learned, projection), 8)),
            "learned_vs_projection_kendall_tau": finite_or_none(round(kendall_tau(learned, projection), 8)),
            "top20_overlap": round(topk_overlap(rows, "learned_score", "projection_score", 20), 8),
            "top50_overlap": round(topk_overlap(rows, "learned_score", "projection_score", 50), 8),
            "top100_overlap": round(topk_overlap(rows, "learned_score", "projection_score", 100), 8),
            "learned_beneficial_auc": finite_or_none(round(auc_binary(learned, labels_beneficial), 8)),
            "projection_beneficial_auc": finite_or_none(round(auc_binary(projection, labels_beneficial), 8)),
            "residual_beneficial_auc": finite_or_none(round(auc_binary(residual_scores, labels_beneficial), 8)),
            "learned_harmful_auc": finite_or_none(round(auc_binary(learned, labels_harmful), 8)),
            "projection_harmful_auc": finite_or_none(round(auc_binary(projection, labels_harmful), 8)),
            "residual_harmful_auc": finite_or_none(round(auc_binary(residual_scores, labels_harmful), 8)),
        }
        rule_independence = {
            "learned_vs_nearest_core_distance": {
                "pearson": finite_or_none(round(pearson(learned, [row["nearest_core_distance"] for row in rows]), 8)),
                "spearman": finite_or_none(round(spearman(learned, [row["nearest_core_distance"] for row in rows]), 8)),
            },
            "learned_vs_utility_proxy": {
                "pearson": finite_or_none(round(pearson(learned, [row["utility_proxy"] for row in rows]), 8)),
                "spearman": finite_or_none(round(spearman(learned, [row["utility_proxy"] for row in rows]), 8)),
            },
            "residual_vs_nearest_core_distance": {
                "pearson": finite_or_none(round(pearson(residual_scores, [row["nearest_core_distance"] for row in rows]), 8)),
                "spearman": finite_or_none(round(spearman(residual_scores, [row["nearest_core_distance"] for row in rows]), 8)),
            },
            "residual_vs_utility_proxy": {
                "pearson": finite_or_none(round(pearson(residual_scores, [row["utility_proxy"] for row in rows]), 8)),
                "spearman": finite_or_none(round(spearman(residual_scores, [row["utility_proxy"] for row in rows]), 8)),
            },
        }

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["rule_bucket"])].append(row)
        within_rows: list[dict[str, Any]] = []
        eligible_bucket_aucs: list[float] = []
        clean_top1 = 0
        rows_in_eligible_buckets = 0
        for bucket, bucket_rows in grouped.items():
            if len(bucket_rows) < args.min_bucket_size:
                continue
            labels = [1 if row["label"] == "beneficial" else 0 for row in bucket_rows]
            if sum(labels) == 0 or sum(labels) == len(labels):
                continue
            bucket_residual = [float(row["residual_score"]) for row in bucket_rows]
            bucket_learned = [float(row["learned_score"]) for row in bucket_rows]
            residual_auc = auc_binary(bucket_residual, labels)
            learned_auc = auc_binary(bucket_learned, labels)
            ranked_residual = sorted(bucket_rows, key=lambda item: float(item["residual_score"]), reverse=True)
            counts_top1 = label_counts(ranked_residual[:1])
            counts_top3 = label_counts(ranked_residual[: min(3, len(ranked_residual))])
            if counts_top1["beneficial"] == 1:
                clean_top1 += 1
            rows_in_eligible_buckets += len(bucket_rows)
            if math.isfinite(residual_auc):
                eligible_bucket_aucs.append(residual_auc)
            within_rows.append(
                {
                    "rule_bucket": bucket,
                    "rows": len(bucket_rows),
                    "beneficial": int(sum(labels)),
                    "harmful": int(sum(1 for row in bucket_rows if row["label"] == "harmful")),
                    "no_risk_change": int(sum(1 for row in bucket_rows if row["label"] == "no_risk_change")),
                    "residual_beneficial_auc": round(float(residual_auc), 8) if math.isfinite(residual_auc) else "",
                    "learned_beneficial_auc": round(float(learned_auc), 8) if math.isfinite(learned_auc) else "",
                    "top1_beneficial": counts_top1["beneficial"],
                    "top1_harmful": counts_top1["harmful"],
                    "top1_no_risk_change": counts_top1["no_risk_change"],
                    "top3_beneficial": counts_top3["beneficial"],
                    "top3_harmful": counts_top3["harmful"],
                    "top3_no_risk_change": counts_top3["no_risk_change"],
                }
            )
        write_csv(
            WITHIN_BUCKET_TABLE,
            within_rows,
            [
                "rule_bucket",
                "rows",
                "beneficial",
                "harmful",
                "no_risk_change",
                "residual_beneficial_auc",
                "learned_beneficial_auc",
                "top1_beneficial",
                "top1_harmful",
                "top1_no_risk_change",
                "top3_beneficial",
                "top3_harmful",
                "top3_no_risk_change",
            ],
        )
        within_summary = {
            "eligible_buckets": len(within_rows),
            "rows_in_eligible_buckets": rows_in_eligible_buckets,
            "mean_residual_beneficial_auc": finite_or_none(round(float(np.mean(eligible_bucket_aucs)), 8))
            if eligible_bucket_aucs
            else None,
            "clean_top1_beneficial_buckets": clean_top1,
            "table": rel(WITHIN_BUCKET_TABLE),
        }

        transform_rows: list[dict[str, Any]] = []
        rank_transform_summary = {}
        for transform in ("geometry_residual_swap", "camera_assignment_swap", "temporal_order_swap"):
            paired: list[dict[str, Any]] = []
            for bucket_rows in grouped.values():
                if len(bucket_rows) < args.min_bucket_size:
                    continue
                for row in bucket_rows:
                    donor = choose_donor(row, bucket_rows, transform)
                    if donor is None:
                        continue
                    transformed_score = float(row["projection_score"]) + float(donor["residual_score"])
                    paired.append({**row, "transformed_score": transformed_score, "donor_id": donor["candidate_id"]})
            if not paired:
                rank_transform_summary[transform] = {"paired_rows": 0}
                continue
            original_scores = [float(row["learned_score"]) for row in paired]
            transformed_scores = [float(row["transformed_score"]) for row in paired]
            shift = [abs(a - b) for a, b in zip(original_scores, transformed_scores)]
            summary = {
                "paired_rows": len(paired),
                "score_shift_abs_mean": round(float(np.mean(shift)), 8),
                "score_shift_abs_p95": round(float(np.quantile(shift, 0.95)), 8),
                "rank_spearman_original_vs_transformed": finite_or_none(
                    round(spearman(original_scores, transformed_scores), 8)
                ),
                "rank_kendall_original_vs_transformed": finite_or_none(
                    round(kendall_tau(original_scores, transformed_scores), 8)
                ),
                "top20_overlap": round(topk_overlap(paired, "learned_score", "transformed_score", 20), 8),
                "top50_overlap": round(topk_overlap(paired, "learned_score", "transformed_score", 50), 8),
                "top100_overlap": round(topk_overlap(paired, "learned_score", "transformed_score", 100), 8),
            }
            rank_transform_summary[transform] = summary
            for row in paired[:1000]:
                transform_rows.append(
                    {
                        "transform": transform,
                        "candidate_id": row["candidate_id"],
                        "donor_id": row["donor_id"],
                        "rule_bucket": row["rule_bucket"],
                        "label": row["label"],
                        "learned_score": round(float(row["learned_score"]), 8),
                        "projection_score": round(float(row["projection_score"]), 8),
                        "residual_score": round(float(row["residual_score"]), 8),
                        "transformed_score": round(float(row["transformed_score"]), 8),
                        "score_shift": round(abs(float(row["transformed_score"]) - float(row["learned_score"])), 8),
                    }
                )
        write_csv(
            RANK_TRANSFORM_TABLE,
            transform_rows,
            [
                "transform",
                "candidate_id",
                "donor_id",
                "rule_bucket",
                "label",
                "learned_score",
                "projection_score",
                "residual_score",
                "transformed_score",
                "score_shift",
            ],
        )

        ks = [int(part) for part in args.ks.split(",") if part.strip()]
        broad_rows = [row for row in rows if not row["in_diagnostic_complement"]]
        diagnostic_rows = [row for row in rows if row["in_diagnostic_complement"]]
        strict_rows = [row for row in rows if row["in_strict_complement"]]
        curve_rows: list[dict[str, Any]] = []
        expansion_summary = {}
        for domain, domain_rows in (
            ("broad_non_core_non_diagnostic", broad_rows),
            ("strict_complement", strict_rows),
            ("diagnostic_complement", diagnostic_rows),
        ):
            expansion_summary[domain] = {}
            for score_key in ("learned_score", "residual_score"):
                curve, summary = expansion_rows(domain_rows, domain, score_key, ks)
                curve_rows.extend(curve)
                expansion_summary[domain][score_key] = summary
        write_csv(
            EXPANSION_CURVE,
            curve_rows,
            [
                "domain",
                "score",
                "delta_k",
                "evaluated_delta_rows",
                "delta_beneficial",
                "delta_harmful",
                "delta_no_risk_change",
                "delta_harmful_zero",
                "delta_no_risk_zero",
                "policy_action",
            ],
        )

        residual_auc = projection_summary.get("residual_beneficial_auc")
        if residual_auc is None:
            residual_auc_value = float("nan")
        else:
            residual_auc_value = float(residual_auc)
        broad_clean = int(
            (expansion_summary.get("broad_non_core_non_diagnostic") or {})
            .get("learned_score", {})
            .get("best_zero_harmful_zero_norisk_delta", 0)
            or 0
        )
        mean_transform_spearman = np.mean(
            [
                float(summary.get("rank_spearman_original_vs_transformed"))
                for summary in rank_transform_summary.values()
                if summary.get("rank_spearman_original_vs_transformed") is not None
            ]
            or [1.0]
        )
        within_auc = within_summary.get("mean_residual_beneficial_auc")
        within_auc_value = float(within_auc) if within_auc is not None else float("nan")
        projection_like = (
            projection_r2 >= 0.90
            and abs(float(projection_summary.get("learned_vs_projection_spearman") or 0.0)) >= 0.95
            and (not math.isfinite(residual_auc_value) or residual_auc_value <= 0.55)
            and broad_clean == 0
        )
        manifold_like = (
            math.isfinite(residual_auc_value)
            and residual_auc_value >= 0.60
            and mean_transform_spearman < 0.90
            and broad_clean > 0
        )
        partial_like = (
            (
                math.isfinite(residual_auc_value)
                and residual_auc_value >= 0.55
            )
            or (
                math.isfinite(within_auc_value)
                and within_auc_value >= 0.55
            )
            or mean_transform_spearman < 0.95
        )
        if manifold_like:
            verdict = "A_learned_manifold_exists"
            verdict_reason = (
                "Residual score has label-audited structure, rule-preserving transforms "
                "change ranking, and non-diagnostic expansion has a clean prefix."
            )
        elif projection_like:
            verdict = "C_rule_projection_sufficient_statistic"
            verdict_reason = (
                "Projection baseline explains the learned ordering and residual score "
                "does not support clean non-diagnostic expansion."
            )
        elif partial_like:
            verdict = "B_partial_freedom_but_saturated"
            verdict_reason = (
                "Some residual or rank-transform freedom exists, but clean non-diagnostic "
                "accept expansion is weak or absent."
            )
        else:
            verdict = "C_rule_projection_sufficient_statistic"
            verdict_reason = (
                "No convincing residual freedom or clean non-diagnostic expansion was found."
            )

    report = {
        "schema_version": "calibguard.stage16_2_freedom_identifiability.v1",
        "stage": "stage16_2_freedom_identifiability_audit",
        "ready": not failures,
        "inputs": {
            "manifest": rel(MANIFEST),
            "manifest_report": rel(MANIFEST_REPORT),
            "training_scores": rel(SCORES),
            "complement_index_freeze": rel(COMPLEMENT_FREEZE),
            "stage16_final_audit": rel(STAGE16_FINAL_AUDIT),
            "frozen_policy_table_for_final_audit": rel(FROZEN_POLICY_TABLE),
            "multicam_cache_for_camera_assignment_probe": rel(MULTICAM_CACHE),
            "temporal_evidence_for_temporal_order_probe": rel(TEMPORAL_EVIDENCE),
        },
        "outputs": {
            "expansion_curve": rel(EXPANSION_CURVE),
            "within_bucket_table": rel(WITHIN_BUCKET_TABLE),
            "rank_transform_table": rel(RANK_TRANSFORM_TABLE),
        },
        "row_summary": {
            "joined_non_core_rows": len(rows),
            "label_counts": label_counts(rows) if rows else {},
        },
        "rule_distance_independence": rule_independence,
        "projection_baseline": projection_summary,
        "within_bucket_residual_structure": within_summary,
        "rank_invariance_under_rule_preserving_transform": rank_transform_summary,
        "expansion_falsifier": expansion_summary,
        "verdict": {
            "abc": verdict,
            "reason": verdict_reason,
        },
        "claim_boundary": {
            "audit_only_no_policy_merge": True,
            "labels_used_only_for_final_audit": True,
            "projection_baseline_uses_no_labels": True,
            "rank_transforms_preserve_rule_distance_utility_magnitude_and_scene_fold": True,
            "calibguard_rule_changed": False,
            "new_accepts_merged_to_main_table": False,
            "original_332_accept_removed": False,
            "diagnostic_complement_not_used_for_strong_claim": True,
        },
        "research_judgment": (
            "Stage 16.2 tests whether the Stage 16 learned score has identifiable "
            "freedom beyond rule distance and utility projection."
        ),
        "status_note": (
            "route_stage16_2_verdict_to_paper_claim_boundary_without_policy_merge"
        ),
        "failures": failures,
    }
    write_json(REPORT, report)


if __name__ == "__main__":
    main()
