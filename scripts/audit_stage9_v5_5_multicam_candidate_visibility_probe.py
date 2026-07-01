#!/usr/bin/env python3
"""Probe whether missed beneficial rows are visible outside CAM_FRONT."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage9_v4_multisweep_3d_occupancy_evidence as v4_gen  # noqa: E402
import generate_stage9_v5_2_dense_correspondence_tokens as v52_gen  # noqa: E402
import run_target_semantic_temporal_evidence as temporal  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_ATTRIBUTION = ROOT / "outputs" / "stage9_v5_5_beneficial_visibility_attribution.json"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_5_multicam_candidate_visibility_probe.json"
STAGE9_V6_STATUS_MARKER = "stage9_v6_multicam_semantic_cache_and_visibility_guided_dense_probe"

CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, default=DEFAULT_ATTRIBUTION)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--info-pkl", type=Path, default=DEFAULT_INFO)
    parser.add_argument("--fallback-info-pkl", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all missed beneficial rows")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--max-points-per-sweep", type=int, default=1600)
    parser.add_argument("--patch-radius-px", type=int, default=5)
    parser.add_argument("--cache-samples", type=int, default=4)
    parser.add_argument("--cache-images", type=int, default=8)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "median": None, "mean": None, "p75": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "p75": round_float(float(np.quantile(arr, 0.75))),
    }


def matrix_from_cam(cam: dict[str, Any]) -> np.ndarray:
    rotation = np.asarray(cam.get("sensor2lidar_rotation"), dtype=np.float64)
    translation = np.asarray(cam.get("sensor2lidar_translation"), dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("missing camera sensor2lidar transform")
    cam_to_lidar = np.eye(4, dtype=np.float64)
    cam_to_lidar[:3, :3] = rotation
    cam_to_lidar[:3, 3] = translation
    return np.linalg.inv(cam_to_lidar)


def intrinsic_from_cam(cam: dict[str, Any]) -> np.ndarray:
    intrinsic = np.asarray(cam.get("camera_intrinsics"), dtype=np.float64)
    if intrinsic.shape != (3, 3):
        raise ValueError("missing camera intrinsic")
    return intrinsic


def image_shape(cam: dict[str, Any], dataroot: Path) -> tuple[int, int]:
    path = dataroot / str(cam.get("data_path") or "")
    if path.exists():
        with Image.open(path) as image:
            return int(image.size[1]), int(image.size[0])
    return 900, 1600


def semantic_context(
    cam: dict[str, Any],
    args: argparse.Namespace,
    id_to_name: dict[int, str],
    cache: OrderedDict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    path = args.dataroot / str(cam.get("data_path") or "")
    if not path.exists():
        return None
    try:
        return v52_gen.load_image_context(path, args, id_to_name, cache)
    except FileNotFoundError:
        return None


def transition_proxy(current_front: np.ndarray, candidate_front: np.ndarray) -> np.ndarray:
    return np.linalg.inv(current_front) @ candidate_front


def camera_projection_summary(
    points: np.ndarray,
    cam_name: str,
    cam: dict[str, Any],
    current_extrinsic: np.ndarray,
    candidate_extrinsic: np.ndarray,
    args: argparse.Namespace,
    id_to_name: dict[int, str],
    image_cache: OrderedDict[str, dict[str, Any]],
) -> dict[str, Any]:
    intrinsic = intrinsic_from_cam(cam)
    shape = image_shape(cam, args.dataroot)
    cur_idx, cur_pixels, _ = v52_gen.project_with_depth(points, current_extrinsic, intrinsic, shape)
    cand_idx, cand_pixels, _ = v52_gen.project_with_depth(points, candidate_extrinsic, intrinsic, shape)
    shared, cur_pos, cand_pos = np.intersect1d(cur_idx, cand_idx, assume_unique=True, return_indices=True)
    projected_any = len(set(cur_idx.tolist()) | set(cand_idx.tolist()))
    semantic_available = False
    target_support_rate = 0.0
    support_rate = 0.0
    positive_transition_rate = 0.0
    risk_transition_rate = 0.0
    semantic_cache_path = None
    if len(shared):
        context = semantic_context(cam, args, id_to_name, image_cache)
        if context is not None:
            semantic_available = True
            semantic_cache_path = str(context.get("semantic_cache_path"))
            cur_ctx = v52_gen.sample_context(context, cur_pixels[cur_pos], args.patch_radius_px)
            cand_ctx = v52_gen.sample_context(context, cand_pixels[cand_pos], args.patch_radius_px)
            target_margin = cand_ctx["target_core"] - cur_ctx["target_core"]
            support_margin = cand_ctx["support_score"] - cur_ctx["support_score"]
            free_margin = cand_ctx["free_score"] - cur_ctx["free_score"]
            target_support = cand_ctx["target_core"] > 0.35
            support = cand_ctx["support_score"] > 0.35
            positive = (target_margin > 0.08) | (support_margin > 0.10)
            risk = free_margin > 0.12
            target_support_rate = float(np.mean(target_support)) if len(target_support) else 0.0
            support_rate = float(np.mean(support)) if len(support) else 0.0
            positive_transition_rate = float(np.mean(positive)) if len(positive) else 0.0
            risk_transition_rate = float(np.mean(risk)) if len(risk) else 0.0
    visibility_score = min(1.0, len(cand_idx) / 1400.0)
    semantic_support_score = min(1.0, 0.60 * support_rate + 0.40 * positive_transition_rate)
    candidate_positive_proxy = min(1.0, 0.55 * visibility_score + 0.45 * semantic_support_score)
    return {
        "camera": cam_name,
        "current_projected_points": int(len(cur_idx)),
        "candidate_projected_points": int(len(cand_idx)),
        "shared_projected_points": int(len(shared)),
        "any_projected_points": int(projected_any),
        "candidate_projected_fraction_of_points": round_float(len(cand_idx) / max(1, len(points))),
        "semantic_available": bool(semantic_available),
        "semantic_cache_path": semantic_cache_path,
        "candidate_target_support_rate": round_float(target_support_rate),
        "candidate_support_rate": round_float(support_rate),
        "positive_transition_rate": round_float(positive_transition_rate),
        "risk_transition_rate": round_float(risk_transition_rate),
        "candidate_positive_proxy": round_float(candidate_positive_proxy),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0}
    camera_best_counts = Counter(str(row.get("best_non_front_camera") or "") for row in rows)
    front_counts = Counter(str(row.get("front_camera_status") or "") for row in rows)
    side_stronger = sum(1 for row in rows if row.get("non_front_projection_stronger"))
    semantic_available = sum(1 for row in rows if row.get("any_non_front_semantic_available"))
    return {
        "rows": len(rows),
        "front_camera_status_counts": dict(front_counts),
        "best_non_front_camera_counts": dict(camera_best_counts),
        "non_front_projection_stronger_rows": side_stronger,
        "non_front_projection_stronger_fraction": round_float(side_stronger / len(rows)),
        "any_non_front_semantic_available_fraction": round_float(semantic_available / len(rows)),
        "best_non_front_candidate_points": value_stats([
            float(row.get("best_non_front_candidate_projected_points") or 0.0) for row in rows
        ]),
        "front_candidate_points": value_stats([
            float(row.get("front_candidate_projected_points") or 0.0) for row in rows
        ]),
    }


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    attribution = read_json(args.attribution)
    if not attribution.get("ready"):
        failures.append(f"v5.5 attribution is not ready: {rel(args.attribution)}")
    source_rows = [
        row for row in attribution.get("attribution_rows") or []
        if row.get("group") == "missed_by_v5_v5_2_v5_4_R0_beneficial"
    ]
    if args.max_rows:
        source_rows = source_rows[: args.max_rows]
    needed_ids = {str(row.get("candidate_id") or "") for row in source_rows}
    needed_samples = {str(row.get("sample_token") or "") for row in source_rows}
    if not source_rows:
        failures.append("no missed beneficial rows available for multi-camera probe")
    candidates = v4_gen.load_candidate_map(args.candidates, needed_ids)
    infos = v4_gen.load_info_subset(args.info_pkl, needed_samples)
    missing_samples = needed_samples - set(infos)
    if missing_samples:
        infos.update(v4_gen.load_info_subset(args.fallback_info_pkl, missing_samples))
    missing_candidates = sorted(needed_ids - set(candidates))
    missing_infos = sorted(needed_samples - set(infos))
    if missing_candidates:
        failures.append(f"missing candidate rows: {missing_candidates[:5]}")
    if missing_infos:
        failures.append(f"missing nuScenes info rows: {missing_infos[:5]}")
    id_to_name = v52_gen.load_id_to_name(args)
    if not id_to_name:
        failures.append("missing semantic id2label config for multi-camera semantic probe")

    sample_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    image_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    probe_rows: list[dict[str, Any]] = []
    for row in source_rows:
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        candidate = candidates.get(candidate_id)
        sample = infos.get(sample_token)
        if candidate is None or sample is None:
            continue
        try:
            points_blob = v52_gen.load_multisweep_cached(sample_token, sample, args, sample_cache)
            points = points_blob["points"]
            current_front = v4_gen.matrix(candidate["current_extrinsic"])
            candidate_front = v4_gen.matrix(candidate["candidate_extrinsic"])
            lidar_delta = transition_proxy(current_front, candidate_front)
            camera_summaries = []
            cams = sample.get("cams") or {}
            for cam_name in CAMERAS:
                cam = cams.get(cam_name)
                if not cam:
                    continue
                current_extrinsic = current_front if cam_name == "CAM_FRONT" else matrix_from_cam(cam)
                if cam_name == "CAM_FRONT":
                    candidate_extrinsic = candidate_front
                else:
                    candidate_extrinsic = current_extrinsic @ lidar_delta
                camera_summaries.append(
                    camera_projection_summary(
                        points,
                        cam_name,
                        cam,
                        current_extrinsic,
                        candidate_extrinsic,
                        args,
                        id_to_name,
                        image_cache,
                    )
                )
            front = next((item for item in camera_summaries if item["camera"] == "CAM_FRONT"), {})
            non_front = [item for item in camera_summaries if item["camera"] != "CAM_FRONT"]
            best_non_front = max(non_front, key=lambda item: int(item.get("candidate_projected_points") or 0), default={})
            best_positive = max(non_front, key=lambda item: float(item.get("candidate_positive_proxy") or 0.0), default={})
            front_points = int(front.get("candidate_projected_points") or 0)
            best_non_front_points = int(best_non_front.get("candidate_projected_points") or 0)
            non_front_stronger = best_non_front_points >= max(200, int(front_points * 1.20))
            any_non_front_semantic = any(bool(item.get("semantic_available")) for item in non_front)
            if front_points < 500 and non_front_stronger:
                front_status = "front_weak_non_front_projection_stronger"
            elif front_points >= 500 and non_front_stronger:
                front_status = "front_visible_but_non_front_projection_stronger"
            elif front_points >= 500:
                front_status = "front_projection_available"
            else:
                front_status = "all_camera_projection_weak"
            probe_rows.append(
                {
                    "candidate_id": candidate_id,
                    "sample_token": sample_token,
                    "front_visibility_bucket_from_v5_5": row.get("visibility_bucket"),
                    "front_candidate_projected_points": front_points,
                    "best_non_front_camera": best_non_front.get("camera"),
                    "best_non_front_candidate_projected_points": best_non_front_points,
                    "best_non_front_positive_camera": best_positive.get("camera"),
                    "best_non_front_positive_proxy": best_positive.get("candidate_positive_proxy"),
                    "non_front_projection_stronger": bool(non_front_stronger),
                    "any_non_front_semantic_available": bool(any_non_front_semantic),
                    "front_camera_status": front_status,
                    "camera_summaries": camera_summaries,
                }
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{candidate_id}: {type(exc).__name__}: {exc}")
            if len(failures) >= 12:
                break

    summary = summarize_rows(probe_rows)
    stronger_fraction = float(summary.get("non_front_projection_stronger_fraction") or 0.0)
    semantic_fraction = float(summary.get("any_non_front_semantic_available_fraction") or 0.0)
    if stronger_fraction >= 0.25 and semantic_fraction >= 0.50:
        route_decision = "multicam_visibility_is_plausible_and_should_be_tested_as_v6_probe"
    elif stronger_fraction >= 0.25:
        route_decision = "multicam_projection_promising_but_requires_semantic_cache_before_v6_dense_correspondence"
    elif semantic_fraction < 0.50:
        route_decision = "projection_probe_done_but_multicam_semantic_cache_must_be_built_before_dense_multicam_claim"
    else:
        route_decision = "cam_front_or_bev_route_remains_more_supported_than_multicam_for_now"

    result = {
        "schema_version": "calibguard.stage9_v5_5_multicam_candidate_visibility_probe.v1",
        "ready": bool(probe_rows) and not failures,
        "stage": "Stage 9 v5.5 Multicam Candidate Visibility Probe",
        "claim_boundary": (
            "This is a projection and optional frozen-semantic visibility probe. Non-front candidate projection uses "
            "the same LiDAR-frame delta inferred from CAM_FRONT current/candidate extrinsics as a diagnostic proxy; "
            "it is not a trained six-camera model and does not unblock Stage 10."
        ),
        "inputs": {
            "attribution": rel(args.attribution),
            "candidates": str(args.candidates),
            "info_pkl": str(args.info_pkl),
            "fallback_info_pkl": str(args.fallback_info_pkl),
            "semantic_cache_dir": str(args.semantic_cache_dir),
            "semantic_model_source": v52_gen.model_source(args),
        },
        "rows_requested": len(source_rows),
        "rows_probed": len(probe_rows),
        "max_sweeps": int(args.max_sweeps),
        "max_points_per_sweep": int(args.max_points_per_sweep),
        "cameras": CAMERAS,
        "summary": summary,
        "route_decision": {
            "decision": route_decision,
            "non_front_projection_stronger_fraction": summary.get("non_front_projection_stronger_fraction"),
            "any_non_front_semantic_available_fraction": summary.get("any_non_front_semantic_available_fraction"),
            "stage10_unblocked": False,
            "multicam_model_started": False,
        },
        "probe_rows": probe_rows,
        "state_marker": (
            STAGE9_V6_STATUS_MARKER
            if route_decision == "multicam_visibility_is_plausible_and_should_be_tested_as_v6_probe"
            else (
                STAGE9_V6_STATUS_MARKER
                if route_decision
                == "multicam_projection_promising_but_requires_semantic_cache_before_v6_dense_correspondence"
                else "decide_between_bev_token_evidence_and_multicam_cache_completion"
            )
        ),
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "rows_probed": len(probe_rows),
                "summary": summary,
                "decision": route_decision,
                "state_marker": result["state_marker"],
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
