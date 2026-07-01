#!/usr/bin/env python3
"""Build Stage 16 observable-only manifest and frozen complement indices.

Stage 16 is an offline side-route. This builder intentionally keeps Stage 5
labels, GT/downstream metrics, and policy decisions out of the training
manifest. Frozen rule metadata is used only to isolate the 332 baseline anchor
and to define the rule-complement candidate set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

STAGE14_MANIFEST = OUTPUTS / "stage14_ssl_manifest.jsonl"
STAGE14_MANIFEST_REPORT = OUTPUTS / "stage14_ssl_manifest_report.json"
DENSE_TOKEN_SET = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"
TEMPORAL_EVIDENCE = OUTPUTS / "stage10_12_full_68298_stage9_v2.jsonl"
MULTICAM_CACHE = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
FROZEN_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE14_EMBEDDINGS = OUTPUTS / "stage14_ssl_candidate_embeddings.npz"
STAGE14_EMBEDDING_INDEX = OUTPUTS / "stage14_ssl_candidate_embedding_index.csv"

MANIFEST = OUTPUTS / "stage16_observable_manifest.jsonl"
MANIFEST_REPORT = OUTPUTS / "stage16_observable_manifest_report.json"
COMPLEMENT_FREEZE = OUTPUTS / "stage16_complement_index_freeze.json"
UTILITY_AUDIT = OUTPUTS / "stage16_utility_normalization_audit.json"
MASK_AUDIT = OUTPUTS / "stage16_mask_alignment_audit.json"

FORBIDDEN_PATTERNS = (
    "label",
    "r0",
    "r1",
    "r2",
    "r3",
    "r4",
    "r5",
    "risk_delta",
    "semantic_effect",
    "selection_label",
    "downstream",
    "gt",
    "annotation",
    "bevfusion",
    "nds",
    "decision",
)

FEATURE_NAMES = [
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
    "utility_delta_scene_norm",
    "utility_delta_neighborhood_norm",
    "candidate_magnitude",
    "camera_support_count",
]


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


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def compact(value: Any, digits: int = 8) -> float:
    return round(safe_float(value), digits)


def robust_z(value: float, values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    scale = mad * 1.4826 if mad > 1e-9 else float(np.std(arr))
    if scale <= 1e-9:
        return 0.0
    return float(max(-5.0, min(5.0, (value - median) / scale)))


def percentile_rank(value: float, values: list[float]) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float((np.sum(arr <= value)) / len(arr))


def load_scene_metadata() -> dict[str, dict[str, str]]:
    sample_path = NUSCENES_META / "sample.json"
    scene_path = NUSCENES_META / "scene.json"
    if not (sample_path.exists() and scene_path.exists()):
        return {}
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    scenes = {row["token"]: row for row in json.loads(scene_path.read_text(encoding="utf-8"))}
    meta: dict[str, dict[str, str]] = {}
    for sample in samples:
        scene = scenes.get(sample.get("scene_token"))
        if not scene:
            continue
        meta[str(sample.get("token") or "")] = {
            "scene_token": str(scene.get("token") or ""),
            "scene_name": str(scene.get("name") or ""),
        }
    return meta


def stable_scene_fold(scene_token: str, sample_token: str) -> str:
    key = scene_token or sample_token
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return f"scene_split_{'ABCD'[int(digest[:8], 16) % 4]}"


def load_stage14_rows(max_candidates: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, row in iter_jsonl(STAGE14_MANIFEST):
        rows.append(row)
        if max_candidates > 0 and len(rows) >= max_candidates:
            break
    return rows


def load_policy_buckets() -> dict[str, str]:
    payload = read_json(FROZEN_POLICY_TABLE)
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
    result: dict[str, str] = {}
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        result[candidate_id] = str(row.get("stage10_9_policy_bucket") or "")
    return result


def load_dense_features(requested: set[str]) -> dict[str, dict[str, Any]]:
    dense: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(DENSE_TOKEN_SET):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in requested and candidate_id not in dense:
            dense[candidate_id] = row
            if len(dense) == len(requested):
                break
    return dense


def load_temporal_features(requested: set[str]) -> dict[str, dict[str, Any]]:
    temporal: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(TEMPORAL_EVIDENCE):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in requested and candidate_id not in temporal:
            temporal[candidate_id] = row
            if len(temporal) == len(requested):
                break
    return temporal


def load_multicam_features(requested: set[str]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, row in iter_jsonl(MULTICAM_CACHE):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in requested:
            grouped[candidate_id].append(row)
    return grouped


def load_embedding_lookup() -> tuple[dict[str, int], np.ndarray]:
    index_rows = read_csv(STAGE14_EMBEDDING_INDEX)
    with np.load(STAGE14_EMBEDDINGS, allow_pickle=False) as data:
        emb = data["embeddings"].astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    lookup = {
        str(row.get("candidate_id") or ""): int(row.get("embedding_row") or -1)
        for row in index_rows
        if row.get("candidate_id")
    }
    return lookup, emb


def dense_observables(row: dict[str, Any]) -> dict[str, float]:
    comp = row.get("compressed_feature_vector_for_provenance") or {}
    token_set = row.get("dense_token_set") or {}
    token_count = max(1, int(token_set.get("token_count", 0) or 0))
    return {
        "dense_risk": clip01(0.50 * safe_float(comp.get("dense.risk.dense_risk_p95")) + 0.50 * safe_float(comp.get("dense.risk.risk_token_rate"))),
        "free_space": clip01(
            0.45 * safe_float(comp.get("dense.risk.free_space_crossing_rate"))
            + 0.35 * safe_float(comp.get("dense.risk.free_space_distance_crossing_rate"))
            + 0.20 * safe_float(comp.get("dense.heuristic.free_space_crossing_score"))
        ),
        "boundary": clip01(
            0.50 * safe_float(comp.get("dense.risk.target_damage_rate"))
            + 0.25 * max(0.0, -safe_float(comp.get("dense.margin.target_core_mean")))
            + 0.25 * max(0.0, -safe_float(comp.get("dense.margin.support_mean")))
        ),
        "depth": clip01(
            0.60 * safe_float(comp.get("dense.depth.conflict_delta_p95"))
            + 0.40 * safe_float(comp.get("dense.heuristic.depth_conflict_score"))
        ),
        "temporal_sign": clip01(safe_float(comp.get("dense.temporal.sign_consistency"), 0.0)),
        "temporal_std": min(1.0, abs(safe_float(comp.get("dense.temporal.margin_std")))),
        "sweep_fraction": clip01(safe_float(comp.get("dense.temporal.sweep_count")) / 10.0),
        "shared_ratio": clip01(safe_float(comp.get("dense.observability.shared_projected_ratio"))),
        "displacement": min(1.0, safe_float(comp.get("dense.displacement.p90_px")) / 80.0),
        "utility_struct": (
            safe_float(comp.get("dense.score.positive_mean"))
            + 0.5 * safe_float(comp.get("dense.score.positive_token_rate"))
            + safe_float(comp.get("dense.transition.free_to_object_rate"))
            - safe_float(comp.get("dense.transition.object_to_free_rate"))
        ),
        "utility_projection": (
            safe_float(comp.get("dense.observability.shared_projected_ratio"))
            - 0.25 * safe_float(comp.get("dense.depth.conflict_delta_mean"))
            - 0.10 * min(1.0, safe_float(comp.get("dense.displacement.mean_px")) / 80.0)
        ),
        "token_count_norm": clip01(token_count / 512.0),
    }


def temporal_observables(row: dict[str, Any]) -> dict[str, float]:
    summary = row.get("token_summary") or {}
    frames = summary.get("frame_summaries") if isinstance(summary.get("frame_summaries"), list) else []
    hazard = [safe_float(frame.get("hazard_top_mean")) for frame in frames]
    gain = [safe_float(frame.get("gain_top_mean")) for frame in frames]
    shared = [safe_float(frame.get("shared_projected_points")) for frame in frames]
    hazard_std = float(np.std(hazard)) if hazard else 0.0
    gain_signs = [1 if value > 0 else -1 if value < 0 else 0 for value in gain]
    sign_consistency = 1.0
    if gain_signs:
        sign_counts = Counter(gain_signs)
        sign_consistency = max(sign_counts.values()) / len(gain_signs)
    shared_stability = 1.0
    if shared and max(shared) > 0:
        shared_stability = 1.0 - min(1.0, float(np.std(shared)) / max(shared))
    return {
        "complete": 1.0 if bool(summary.get("complete_window")) else 0.0,
        "frame_count": clip01(len(frames) / 3.0),
        "hazard_stability": 1.0 - min(1.0, hazard_std),
        "gain_sign_consistency": clip01(sign_consistency),
        "shared_projection_stability": clip01(shared_stability),
    }


def multicam_observables(rows: list[dict[str, Any]]) -> dict[str, float]:
    support_gains: list[float] = []
    target_gains: list[float] = []
    free_gains: list[float] = []
    shared_fracs: list[float] = []
    low_conf: list[float] = []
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
        projected = row.get("projected_semantics") or {}
        current = projected.get("current_all") or {}
        candidate = projected.get("candidate_all") or {}
        projection = row.get("projection") or {}
        support_gain = safe_float(candidate.get("support_fraction")) - safe_float(current.get("support_fraction"))
        target_gain = safe_float(candidate.get("target_fraction")) - safe_float(current.get("target_fraction"))
        free_gain = safe_float(candidate.get("free_space_fraction")) - safe_float(current.get("free_space_fraction"))
        support_gains.append(support_gain)
        target_gains.append(target_gain)
        free_gains.append(free_gain)
        shared_fracs.append(safe_float(projection.get("shared_projected_fraction_of_points")))
        low_conf.append(safe_float(candidate.get("low_confidence_fraction")))
    if not support_gains:
        return {
            "usable_cameras": 0.0,
            "support_gain_mean": 0.0,
            "target_gain_mean": 0.0,
            "free_gain_mean": 0.0,
            "gain_disagreement": 1.0,
            "positive_gain_fraction": 0.0,
            "shared_projected_fraction_mean": 0.0,
            "low_confidence_mean": 1.0,
        }
    gain_mix = np.asarray(support_gains) + np.asarray(target_gains) - np.asarray(free_gains)
    return {
        "usable_cameras": float(usable),
        "support_gain_mean": float(np.mean(support_gains)),
        "target_gain_mean": float(np.mean(target_gains)),
        "free_gain_mean": float(np.mean(free_gains)),
        "gain_disagreement": float(min(1.0, np.std(gain_mix) * 10.0)),
        "positive_gain_fraction": float(np.mean(gain_mix > 0.0)),
        "shared_projected_fraction_mean": float(np.mean(shared_fracs)),
        "low_confidence_mean": float(np.mean(low_conf)),
    }


def temporal_signature(features: dict[str, float]) -> str:
    if features["stability_temporal"] >= 0.75 and features["stability_sweep"] >= 0.70:
        return "stable_temporal"
    if features["stability_temporal"] < 0.45 or features["stability_sweep"] < 0.45:
        return "unstable_temporal"
    return "mixed_temporal"


def camera_pattern(features: dict[str, float]) -> str:
    if features["risk_multicam_disagreement"] >= 0.45:
        return "high_camera_disagreement"
    if features["utility_agreement"] >= 0.65:
        return "positive_camera_agreement"
    return "low_camera_structure"


def build_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_rows = load_stage14_rows(args.max_candidates)
    requested = {str(row.get("candidate_id") or "") for row in manifest_rows}
    scene_meta = load_scene_metadata()
    policy_bucket = load_policy_buckets()
    dense_by_id = load_dense_features(requested)
    temporal_by_id = load_temporal_features(requested)
    multicam_by_id = load_multicam_features(requested)
    embedding_lookup, embeddings = load_embedding_lookup()

    rows: list[dict[str, Any]] = []
    utility_by_scene: dict[str, list[float]] = defaultdict(list)
    utility_by_neighborhood: dict[tuple[str, int], list[float]] = defaultdict(list)

    for manifest_index, item in enumerate(manifest_rows):
        candidate_id = str(item.get("candidate_id") or "")
        sample_token = str(item.get("sample_token") or "")
        scene = scene_meta.get(sample_token) or {}
        scene_token = scene.get("scene_token") or f"scene_unknown_{sample_token}"
        dense = dense_observables(dense_by_id.get(candidate_id) or {})
        temporal = temporal_observables(temporal_by_id.get(candidate_id) or {})
        multicam = multicam_observables(multicam_by_id.get(candidate_id) or [])
        risk_dense = dense["dense_risk"]
        risk_free = dense["free_space"]
        risk_boundary = dense["boundary"]
        risk_depth = dense["depth"]
        risk_multicam = clip01(
            0.60 * multicam["gain_disagreement"]
            + 0.25 * max(0.0, multicam["free_gain_mean"] * 10.0)
            + 0.15 * multicam["low_confidence_mean"]
        )
        stability_temporal = clip01(
            0.35 * temporal["complete"]
            + 0.25 * temporal["gain_sign_consistency"]
            + 0.20 * temporal["hazard_stability"]
            + 0.20 * temporal["shared_projection_stability"]
        )
        stability_sweep = clip01(
            0.50 * dense["temporal_sign"]
            + 0.30 * dense["sweep_fraction"]
            + 0.20 * (1.0 - dense["temporal_std"])
        )
        stability_projection = clip01(0.55 * dense["shared_ratio"] + 0.45 * multicam["shared_projected_fraction_mean"])
        utility_struct = (
            dense["utility_struct"]
            + multicam["support_gain_mean"]
            + multicam["target_gain_mean"]
            - multicam["free_gain_mean"]
        )
        utility_projection = dense["utility_projection"] + multicam["shared_projected_fraction_mean"] - dense["displacement"]
        utility_agreement = multicam["positive_gain_fraction"] - multicam["gain_disagreement"]
        delta_u_raw = (utility_struct + utility_projection + utility_agreement) / 3.0
        magnitude_bin = int(min(9, max(0, math.floor(dense["displacement"] * 10.0))))
        features = {
            "risk_dense": risk_dense,
            "risk_free_space": risk_free,
            "risk_boundary": risk_boundary,
            "risk_depth": risk_depth,
            "risk_multicam_disagreement": risk_multicam,
            "stability_temporal": stability_temporal,
            "stability_sweep": stability_sweep,
            "stability_projection": stability_projection,
            "utility_struct": utility_struct,
            "utility_projection": utility_projection,
            "utility_agreement": utility_agreement,
            "utility_delta_scene_norm": 0.0,
            "utility_delta_neighborhood_norm": 0.0,
            "candidate_magnitude": dense["displacement"],
            "camera_support_count": clip01(multicam["usable_cameras"] / 6.0),
        }
        observable_risk = clip01(np.mean([risk_dense, risk_free, risk_boundary, risk_depth, risk_multicam]))
        observable_stability = clip01(np.mean([stability_temporal, stability_sweep, stability_projection]))
        policy = policy_bucket.get(candidate_id, "")
        anchor = "core_safe_332" if policy == "R0_safe_accept" else "non_core_candidate"
        row = {
            "schema_version": "calibguard.stage16_observable_manifest.v1",
            "manifest_index": manifest_index,
            "candidate_id": candidate_id,
            "sample_token": sample_token,
            "scene_token": scene_token,
            "scene_name": scene.get("scene_name") or "",
            "scene_fold": stable_scene_fold(scene_token, sample_token),
            "embedding_row": int(embedding_lookup.get(candidate_id, -1)),
            "anchor_stratum": anchor,
            "core_safe_332_isolation": anchor == "core_safe_332",
            "evidence_complete": bool(candidate_id in dense_by_id and candidate_id in temporal_by_id and candidate_id in multicam_by_id),
            "observable_features": {key: compact(value) for key, value in features.items()},
            "observable_targets": {
                "risk": compact(observable_risk),
                "stability": compact(observable_stability),
                "delta_utility_raw": compact(delta_u_raw),
                "abstain": compact(clip01(0.65 * observable_risk + 0.35 * (1.0 - observable_stability))),
            },
            "signature": {
                "temporal_signature": "",
                "camera_disagreement_pattern": "",
                "nearest_core_safe_distance": None,
                "nearest_core_safe_temporal_signature": "",
                "nearest_core_safe_camera_pattern": "",
                "geometrically_distinct_from_core": False,
            },
            "training_feature_names": FEATURE_NAMES,
            "training_feature_vector": [],
        }
        utility_by_scene[scene_token].append(delta_u_raw)
        utility_by_neighborhood[(scene_token, magnitude_bin)].append(delta_u_raw)
        row["_delta_u_raw"] = delta_u_raw
        row["_magnitude_bin"] = magnitude_bin
        rows.append(row)

    for row in rows:
        scene_token = row["scene_token"]
        magnitude_bin = row.pop("_magnitude_bin")
        raw = float(row.pop("_delta_u_raw"))
        scene_norm = robust_z(raw, utility_by_scene[scene_token])
        neighborhood_norm = robust_z(raw, utility_by_neighborhood[(scene_token, magnitude_bin)])
        row["observable_features"]["utility_delta_scene_norm"] = compact(scene_norm)
        row["observable_features"]["utility_delta_neighborhood_norm"] = compact(neighborhood_norm)
        row["observable_targets"]["delta_utility"] = compact(0.5 * scene_norm + 0.5 * neighborhood_norm)
        row["signature"]["temporal_signature"] = temporal_signature(row["observable_features"])
        row["signature"]["camera_disagreement_pattern"] = camera_pattern(row["observable_features"])
        row["training_feature_vector"] = [
            compact(row["observable_features"].get(name, 0.0)) for name in FEATURE_NAMES
        ]

    core_rows = [row for row in rows if row["anchor_stratum"] == "core_safe_332" and row["embedding_row"] >= 0]
    core_indices = [int(row["embedding_row"]) for row in core_rows]
    if core_indices:
        core_emb = embeddings[core_indices]
        core_signatures = {
            int(row["embedding_row"]): (
                row["signature"]["temporal_signature"],
                row["signature"]["camera_disagreement_pattern"],
            )
            for row in core_rows
        }
        valid_rows = [row for row in rows if row["embedding_row"] >= 0]
        valid_indices = [int(row["embedding_row"]) for row in valid_rows]
        valid_emb = embeddings[valid_indices]
        sims = valid_emb @ core_emb.T
        nearest = np.argmax(sims, axis=1)
        distances = 1.0 - np.max(sims, axis=1)
        by_embedding_row = {int(row["embedding_row"]): row for row in valid_rows}
        distance_by_embedding: dict[int, float] = {}
        nearest_core_by_embedding: dict[int, int] = {}
        for idx, row in enumerate(valid_rows):
            emb_idx = int(row["embedding_row"])
            core_emb_idx = core_indices[int(nearest[idx])]
            distance_by_embedding[emb_idx] = float(distances[idx])
            nearest_core_by_embedding[emb_idx] = int(core_emb_idx)
            nearest_sig = core_signatures.get(core_emb_idx, ("", ""))
            row["signature"]["nearest_core_safe_distance"] = compact(distances[idx])
            row["signature"]["nearest_core_safe_temporal_signature"] = nearest_sig[0]
            row["signature"]["nearest_core_safe_camera_pattern"] = nearest_sig[1]
            row["signature"]["geometrically_distinct_from_core"] = (
                row["signature"]["temporal_signature"] != nearest_sig[0]
                and row["signature"]["camera_disagreement_pattern"] != nearest_sig[1]
            )
        non_core_distances = [
            value for emb_idx, value in distance_by_embedding.items()
            if by_embedding_row[emb_idx]["anchor_stratum"] != "core_safe_332"
        ]
        distance_threshold = max(
            args.min_core_distance,
            float(np.quantile(non_core_distances, args.distance_quantile)) if non_core_distances else args.min_core_distance,
        )
    else:
        distance_threshold = args.min_core_distance

    risk_by_scene: dict[str, list[float]] = defaultdict(list)
    stability_by_scene: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["anchor_stratum"] == "core_safe_332":
            continue
        risk_by_scene[row["scene_token"]].append(float(row["observable_targets"]["risk"]))
        stability_by_scene[row["scene_token"]].append(float(row["observable_targets"]["stability"]))

    complement_indices: list[int] = []
    strict_complement_indices: list[int] = []
    diagnostic_complement_indices: list[int] = []
    rule_near_indices: list[int] = []
    forced_missing_indices: list[int] = []
    for row in rows:
        if row["anchor_stratum"] == "core_safe_332":
            continue
        manifest_index = int(row["manifest_index"])
        if row["embedding_row"] < 0 or not row["evidence_complete"]:
            row["anchor_stratum"] = "forced_missing"
            forced_missing_indices.append(manifest_index)
            continue
        risk_rank = percentile_rank(float(row["observable_targets"]["risk"]), risk_by_scene[row["scene_token"]])
        stability_rank = percentile_rank(float(row["observable_targets"]["stability"]), stability_by_scene[row["scene_token"]])
        distance = safe_float(row["signature"].get("nearest_core_safe_distance"))
        distinct = bool(row["signature"].get("geometrically_distinct_from_core"))
        row["signature"]["risk_scene_percentile_rank"] = compact(risk_rank)
        row["signature"]["stability_scene_percentile_rank"] = compact(stability_rank)
        row["signature"]["temporal_signature_differs_from_nearest_core"] = (
            row["signature"]["temporal_signature"] != row["signature"]["nearest_core_safe_temporal_signature"]
        )
        row["signature"]["camera_pattern_differs_from_nearest_core"] = (
            row["signature"]["camera_disagreement_pattern"] != row["signature"]["nearest_core_safe_camera_pattern"]
        )
        if (
            risk_rank <= args.risk_percentile
            and stability_rank >= args.stability_percentile
            and distance >= distance_threshold
            and distinct
        ):
            row["anchor_stratum"] = "rule_complement"
            complement_indices.append(manifest_index)
            strict_complement_indices.append(manifest_index)
        else:
            row["anchor_stratum"] = "rule_near_or_not_low_risk"
            rule_near_indices.append(manifest_index)

    if (
        args.allow_diagnostic_complement_fallback
        and len(complement_indices) < args.min_complement_rows
    ):
        needed = max(0, args.min_complement_rows - len(complement_indices))
        diagnostic_pool: list[tuple[float, int, dict[str, Any]]] = []
        for row in rows:
            if row.get("anchor_stratum") != "rule_near_or_not_low_risk":
                continue
            if row["embedding_row"] < 0 or not row["evidence_complete"]:
                continue
            risk_rank = safe_float(row["signature"].get("risk_scene_percentile_rank"), 1.0)
            stability_rank = safe_float(row["signature"].get("stability_scene_percentile_rank"), 0.0)
            distance = safe_float(row["signature"].get("nearest_core_safe_distance"))
            temporal_diff = bool(row["signature"].get("temporal_signature_differs_from_nearest_core"))
            camera_diff = bool(row["signature"].get("camera_pattern_differs_from_nearest_core"))
            if not (
                risk_rank <= args.diagnostic_risk_percentile
                and stability_rank >= args.diagnostic_stability_percentile
                and distance >= args.min_core_distance
                and (temporal_diff or camera_diff)
            ):
                continue
            score = (
                risk_rank
                - 0.35 * stability_rank
                - 0.20 * min(1.0, distance / max(distance_threshold, 1e-6))
                - (0.15 if camera_diff else 0.0)
                - (0.15 if temporal_diff else 0.0)
            )
            diagnostic_pool.append((score, int(row["manifest_index"]), row))
        diagnostic_pool.sort(key=lambda item: (item[0], item[1]))
        selected = diagnostic_pool[:needed]
        selected_indices = {idx for _, idx, _ in selected}
        for _, manifest_index, row in selected:
            row["anchor_stratum"] = "diagnostic_rule_complement"
            row["signature"]["diagnostic_fallback_reason"] = (
                "strict_temporal_and_camera_signature_separation_empty_in_current_subset"
            )
            complement_indices.append(manifest_index)
            diagnostic_complement_indices.append(manifest_index)
        rule_near_indices = [idx for idx in rule_near_indices if idx not in selected_indices]

    stats = {
        "rows": len(rows),
        "core_safe_332_rows": int(sum(1 for row in rows if row["anchor_stratum"] == "core_safe_332")),
        "rule_complement_rows": len(complement_indices),
        "strict_rule_complement_rows": len(strict_complement_indices),
        "diagnostic_rule_complement_rows": len(diagnostic_complement_indices),
        "rule_near_or_not_low_risk_rows": len(rule_near_indices),
        "forced_missing_rows": len(forced_missing_indices),
        "distance_threshold": compact(distance_threshold),
        "risk_percentile_threshold": args.risk_percentile,
        "stability_percentile_threshold": args.stability_percentile,
        "diagnostic_fallback_enabled": bool(args.allow_diagnostic_complement_fallback),
        "complement_source": "strict" if not diagnostic_complement_indices else "strict_plus_diagnostic_fallback",
        "strong_expansion_claim_eligible": bool(strict_complement_indices) and not diagnostic_complement_indices,
    }
    utility_stats = {
        "scene_groups": len(utility_by_scene),
        "neighborhood_groups": len(utility_by_neighborhood),
        "min_scene_group_size": min((len(v) for v in utility_by_scene.values()), default=0),
        "median_scene_group_size": int(np.median([len(v) for v in utility_by_scene.values()])) if utility_by_scene else 0,
        "no_cross_scene_statistics_accumulation": True,
        "normalization_scope": "per_scene_then_per_scene_candidate_magnitude_neighborhood",
    }
    return rows, {
        "stats": stats,
        "utility_stats": utility_stats,
        "complement_indices": complement_indices,
        "strict_complement_indices": strict_complement_indices,
        "diagnostic_complement_indices": diagnostic_complement_indices,
        "rule_near_indices": rule_near_indices,
        "forced_missing_indices": forced_missing_indices,
    }


def forbidden_hits(row: dict[str, Any]) -> list[str]:
    hits: list[str] = []

    def visit(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                next_path = f"{path}.{key}" if path else str(key)
                lowered = next_path.lower()
                if any(pattern in lowered for pattern in FORBIDDEN_PATTERNS):
                    hits.append(next_path)
                visit(value, next_path)
        elif isinstance(obj, list):
            for idx, value in enumerate(obj[:1]):
                visit(value, f"{path}[{idx}]")

    visit(row)
    return sorted(set(hits))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--risk-percentile", type=float, default=0.45)
    parser.add_argument("--stability-percentile", type=float, default=0.50)
    parser.add_argument("--distance-quantile", type=float, default=0.25)
    parser.add_argument("--min-core-distance", type=float, default=0.01)
    parser.add_argument("--min-complement-rows", type=int, default=128)
    parser.add_argument("--diagnostic-risk-percentile", type=float, default=0.70)
    parser.add_argument("--diagnostic-stability-percentile", type=float, default=0.30)
    parser.add_argument(
        "--allow-diagnostic-complement-fallback",
        action="store_true",
        help=(
            "Allow a clearly marked diagnostic complement when the strict rule-complement "
            "set is empty in a smoke subset. This keeps implementation locks testable but "
            "does not create a strong expansion claim."
        ),
    )
    args = parser.parse_args()

    failures: list[str] = []
    for path in (
        STAGE14_MANIFEST,
        STAGE14_MANIFEST_REPORT,
        DENSE_TOKEN_SET,
        TEMPORAL_EVIDENCE,
        MULTICAM_CACHE,
        FROZEN_POLICY_TABLE,
        STAGE14_EMBEDDINGS,
        STAGE14_EMBEDDING_INDEX,
    ):
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")
    if not bool(read_json(STAGE14_MANIFEST_REPORT).get("ready")):
        failures.append("Stage 14 manifest is not ready")

    rows: list[dict[str, Any]] = []
    build: dict[str, Any] = {"stats": {}, "utility_stats": {}, "complement_indices": []}
    if not failures:
        rows, build = build_rows(args)
        if not rows:
            failures.append("no Stage 16 observable rows were built")
        row_hits = {
            str(row.get("candidate_id")): forbidden_hits(
                {
                    "candidate_id": row.get("candidate_id"),
                    "sample_token": row.get("sample_token"),
                    "scene_token": row.get("scene_token"),
                    "scene_fold": row.get("scene_fold"),
                    "anchor_stratum": row.get("anchor_stratum"),
                    "observable_features": row.get("observable_features"),
                    "observable_targets": row.get("observable_targets"),
                    "signature": row.get("signature"),
                    "training_feature_names": row.get("training_feature_names"),
                    "training_feature_vector": row.get("training_feature_vector"),
                }
            )
            for row in rows[:200]
        }
        row_hits = {key: value for key, value in row_hits.items() if value}
        if row_hits:
            failures.append("observable manifest contains forbidden training fields")
    else:
        row_hits = {}

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    core_safe_indices = [
        int(row["manifest_index"]) for row in rows if row.get("anchor_stratum") == "core_safe_332"
    ]
    complement = build.get("complement_indices", [])
    mask_failures = []
    if set(core_safe_indices) & set(complement):
        mask_failures.append("core-safe indices leaked into complement")
    if any(idx < 0 or idx >= len(rows) for idx in complement):
        mask_failures.append("complement index is out of manifest range")
    complement_freeze = {
        "schema_version": "calibguard.stage16_complement_index_freeze.v1",
        "ready": bool(rows) and not mask_failures,
        "manifest": rel(MANIFEST),
        "softmax_domain": "frozen_rule_complement_indices_only",
        "warm_start_fraction": 0.20,
        "learned_refresh_allowed_after_warm_start": True,
        "core_safe_indices": core_safe_indices,
        "complement_indices": complement,
        "strict_complement_indices": build.get("strict_complement_indices", []),
        "diagnostic_complement_indices": build.get("diagnostic_complement_indices", []),
        "complement_source": (build.get("stats", {}) or {}).get("complement_source", "strict"),
        "strong_expansion_claim_eligible": bool(
            (build.get("stats", {}) or {}).get("strong_expansion_claim_eligible")
        ),
        "rule_near_or_not_low_risk_count": len(build.get("rule_near_indices", [])),
        "forced_missing_count": len(build.get("forced_missing_indices", [])),
        "hard_locks": {
            "complement_indices_precomputed": True,
            "forward_pass_must_not_recompute_membership": True,
            "core_safe_excluded_from_complement": not bool(set(core_safe_indices) & set(complement)),
            "diagnostic_fallback_is_not_a_strong_claim": not bool(build.get("diagnostic_complement_indices", []))
            or not bool((build.get("stats", {}) or {}).get("strong_expansion_claim_eligible")),
        },
        "stats": build.get("stats", {}),
        "failures": mask_failures,
    }
    utility_audit = {
        "schema_version": "calibguard.stage16_utility_normalization_audit.v1",
        "ready": bool(rows),
        "manifest": rel(MANIFEST),
        "utility_normalization": build.get("utility_stats", {}),
        "hard_locks": {
            "no_cross_scene_running_mean_or_ema": True,
            "no_global_batch_norm_for_delta_u": True,
            "no_distributed_cross_scene_utility_memory_bank": True,
        },
        "failures": [],
    }
    mask_audit = {
        "schema_version": "calibguard.stage16_mask_alignment_audit.v1",
        "ready": complement_freeze["ready"],
        "manifest_rows": len(rows),
        "core_safe_indices": len(core_safe_indices),
        "complement_indices": len(complement),
        "softmax_domain": "complement_only",
        "mask_alignment_checks": {
            "all_complement_indices_in_range": not any(idx < 0 or idx >= len(rows) for idx in complement),
            "core_safe_not_in_complement": not bool(set(core_safe_indices) & set(complement)),
            "padding_rows_present": False,
            "distributed_gather_used": False,
        },
        "failures": mask_failures,
    }
    report = {
        "schema_version": "calibguard.stage16_observable_manifest_report.v1",
        "stage": "stage16_observable_risk_manifold_manifest",
        "ready": not failures and complement_freeze["ready"],
        "inputs": {
            "stage14_manifest": rel(STAGE14_MANIFEST),
            "dense_token_set": rel(DENSE_TOKEN_SET),
            "temporal_evidence": rel(TEMPORAL_EVIDENCE),
            "multicam_cache": rel(MULTICAM_CACHE),
            "stage14_embeddings": rel(STAGE14_EMBEDDINGS),
            "frozen_policy_table_for_anchor_only": rel(FROZEN_POLICY_TABLE),
        },
        "outputs": {
            "manifest": rel(MANIFEST),
            "complement_index_freeze": rel(COMPLEMENT_FREEZE),
            "utility_normalization_audit": rel(UTILITY_AUDIT),
            "mask_alignment_audit": rel(MASK_AUDIT),
        },
        "feature_names": FEATURE_NAMES,
        "stats": build.get("stats", {}),
        "claim_boundary": {
            "offline_side_route_only": True,
            "stage5_labels_used": False,
            "gt_or_downstream_used": False,
            "rule_decision_used_as_supervision": False,
            "rule_metadata_used_only_for_anchor_and_preservation": True,
            "diagnostic_complement_fallback_used": bool(build.get("diagnostic_complement_indices", [])),
            "diagnostic_fallback_not_valid_for_strong_expansion_claim": bool(
                build.get("diagnostic_complement_indices", [])
            ),
            "calibguard_rule_changed": False,
            "new_accepts_merged_to_main_table": False,
        },
        "forbidden_field_audit": {
            "checked_rows": min(200, len(rows)),
            "forbidden_patterns": list(FORBIDDEN_PATTERNS),
            "hits": row_hits,
        },
        "research_judgment": (
            "Stage 16 manifest contains observable geometry, projection, multicam, "
            "and temporal signals for an offline side-route. It is not an action policy."
        ),
        "status_note": "train_stage16_observable_manifold_with_frozen_complement_indices",
        "failures": failures,
    }
    write_json(COMPLEMENT_FREEZE, complement_freeze)
    write_json(UTILITY_AUDIT, utility_audit)
    write_json(MASK_AUDIT, mask_audit)
    write_json(MANIFEST_REPORT, report)


if __name__ == "__main__":
    main()
