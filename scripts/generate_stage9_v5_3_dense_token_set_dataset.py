#!/usr/bin/env python3
"""Generate Stage 9 v5.3 dense token-set dataset.

This keeps the Stage 6 pre-writeback boundary. The dataset stores bounded
candidate-level token lists derived from v5.2 dense correspondence generation,
but it does not join Stage 5 labels or downstream detector results.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage9_v4_multisweep_3d_occupancy_evidence as v4_gen  # noqa: E402
import generate_stage9_v5_2_dense_correspondence_tokens as v52_gen  # noqa: E402
import generate_stage9_v5_full_sensor_feature_cache as v5_gen  # noqa: E402
import run_target_semantic_temporal_evidence as temporal  # noqa: E402
from calibguard.io import write_json, write_jsonl  # noqa: E402
from calibguard.leakage import assert_no_prewriteback_leakage  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_SOURCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_STAGE9_V5 = ROOT / "outputs" / "stage9_v5_full_sensor_feature_cache_ordinary_2048.jsonl"
DEFAULT_STAGE9_V51 = ROOT / "outputs" / "stage9_v5_1_local_alignment_feature_cache_ordinary_2048.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
DEFAULT_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
DEFAULT_TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
DEFAULT_OUTPUT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048.jsonl"
DEFAULT_REPORT = ROOT / "outputs" / "stage9_v5_3_dense_token_set_dataset_ordinary_2048_report.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-evidence", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--stage9-v5", type=Path, default=DEFAULT_STAGE9_V5)
    parser.add_argument("--stage9-v5-1", type=Path, default=DEFAULT_STAGE9_V51)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--info-pkl", type=Path, default=DEFAULT_INFO)
    parser.add_argument("--fallback-info-pkl", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--semantic-local-files-only", dest="semantic_local_files_only", action="store_true", default=True)
    parser.add_argument("--semantic-allow-remote", dest="semantic_local_files_only", action="store_false")
    parser.add_argument(
        "--semantic-on-the-fly-no-cache",
        action="store_true",
        help="If a CAM_FRONT semantic cache is missing, compute it in memory without writing a new .npz cache.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all source rows")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--max-points-per-sweep", type=int, default=1600)
    parser.add_argument("--patch-radius-px", type=int, default=5)
    parser.add_argument("--depth-bin-px", type=int, default=24)
    parser.add_argument("--cache-samples", type=int, default=4)
    parser.add_argument("--cache-images", type=int, default=8)
    parser.add_argument("--max-token-examples", type=int, default=10)
    parser.add_argument("--max-token-set-tokens", type=int, default=512)
    parser.add_argument("--top-positive-tokens", type=int, default=128)
    parser.add_argument("--top-risk-tokens", type=int, default=128)
    parser.add_argument("--top-displacement-tokens", type=int, default=64)
    parser.add_argument("--transition-tokens", type=int, default=96)
    parser.add_argument("--temporal-inconsistent-tokens", type=int, default=64)
    parser.add_argument("--stratified-background-tokens", type=int, default=96)
    return parser.parse_args()


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def value_stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min": round_float(float(np.min(arr))),
        "median": round_float(float(np.median(arr))),
        "mean": round_float(float(np.mean(arr))),
        "max": round_float(float(np.max(arr))),
    }


def to_v53_payload(v52_payload: dict[str, Any]) -> dict[str, Any]:
    token_set = v52_payload.get("dense_token_set") or {}
    payload = {
        "schema_version": "calibguard.stage9_v5_3_dense_token_set_dataset.v1",
        "evidence_version": "stage9_v5_3_dense_token_set_dataset.v1",
        "candidate_id": v52_payload.get("candidate_id"),
        "sample_token": v52_payload.get("sample_token"),
        "split": v52_payload.get("split"),
        "source_evidence_versions": {
            **(v52_payload.get("source_evidence_versions") or {}),
            "stage9_v5_2_generator": "stage9_v5_2_dense_current_candidate_correspondence.v1",
        },
        "source_boundary": (
            "pre-writeback dense token set from raw CAM_FRONT image, frozen semantic cache, raw nuScenes 10-sweep "
            "LiDAR, camera intrinsics, and current/candidate extrinsics only; no Stage 5 labels, GT boxes, "
            "downstream metrics, detector internals, or upstream scores"
        ),
        "representation": {
            "stage": "Stage 9 v5.3 Dense Token-Set Aggregator Feasibility",
            "unit": "candidate-level set of dense current-candidate LiDAR point tokens",
            "purpose": (
                "preserve risk-tail and positive-cluster token structure before any Stage 10 policy tuning"
            ),
            "token_set_not_66d_summary": True,
            "lightweight_aggregator_input": True,
        },
        "dense_correspondence_summary": v52_payload.get("dense_correspondence_summary") or {},
        "v5_2_heuristic_scores": v52_payload.get("v5_2_heuristic_scores") or {},
        "compressed_feature_vector_for_provenance": v52_payload.get("frozen_feature_vector") or {},
        "dense_token_set": token_set,
    }
    assert_no_prewriteback_leakage(payload, context="Stage 9 v5.3 dense token-set dataset")
    return payload


def main() -> None:
    args = parse_args()
    args.include_token_set = True
    failures: list[str] = []
    source_rows = v4_gen.load_source_rows(args.source_evidence, args.max_rows)
    needed_ids = {str(row.get("candidate_id") or "") for row in source_rows if row.get("candidate_id")}
    needed_samples = {str(row.get("sample_token") or "") for row in source_rows if row.get("sample_token")}
    candidates = v4_gen.load_candidate_map(args.candidates, needed_ids)
    infos = v4_gen.load_info_subset(args.info_pkl, needed_samples)
    missing_after_primary = needed_samples - set(infos)
    if missing_after_primary:
        infos.update(v4_gen.load_info_subset(args.fallback_info_pkl, missing_after_primary))
    v5_index = v5_gen.load_index(args.stage9_v5)
    v51_index = v5_gen.load_index(args.stage9_v5_1)
    missing_candidates = sorted(needed_ids - set(candidates))
    missing_infos = sorted(needed_samples - set(infos))
    missing_v5 = sorted(needed_ids - set(v5_index))
    missing_v51 = sorted(needed_ids - set(v51_index))
    if missing_candidates:
        failures.append(f"missing candidate rows: {missing_candidates[:5]}")
    if missing_infos:
        failures.append(f"missing nuScenes info rows: {missing_infos[:5]}")
    if missing_v5:
        failures.append(f"missing v5 rows: {missing_v5[:5]}")
    if missing_v51:
        failures.append(f"missing v5.1 rows: {missing_v51[:5]}")

    id_to_name = v52_gen.load_id_to_name(args)
    if not id_to_name:
        failures.append("missing semantic id2label config for dense semantic context")

    written = 0
    unique_samples: set[Any] = set()
    token_counts: list[float] = []
    shared_counts: list[float] = []
    token_feature_names: list[str] = []
    sample_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    image_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(source_rows, start=1):
            candidate_id = str(row.get("candidate_id") or "")
            sample_token = str(row.get("sample_token") or "")
            candidate = candidates.get(candidate_id)
            sample = infos.get(sample_token)
            v5 = v5_index.get(candidate_id)
            v51 = v51_index.get(candidate_id)
            if candidate is None or sample is None or v5 is None or v51 is None:
                continue
            try:
                v52_payload = v52_gen.build_dense_payload(
                    row,
                    candidate,
                    sample,
                    v5,
                    v51,
                    args,
                    id_to_name,
                    sample_cache,
                    image_cache,
                )
                payload = to_v53_payload(v52_payload)
                token_set = payload.get("dense_token_set") or {}
                if not token_set.get("tokens"):
                    failures.append(f"row {index} {candidate_id}: empty dense token set")
                    continue
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                written += 1
                unique_samples.add(payload.get("sample_token"))
                token_counts.append(float(token_set.get("token_count") or 0))
                shared_counts.append(float(token_set.get("source_shared_projected_points") or 0))
                if not token_feature_names:
                    token_feature_names = list(token_set.get("token_feature_names") or [])
                if written % 100 == 0:
                    print(f"progress rows_written={written}/{len(source_rows)}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"row {index} {candidate_id}: {type(exc).__name__}: {exc}")
                if len(failures) >= 12:
                    break
    report = {
        "schema_version": "calibguard.stage9_v5_3_dense_token_set_dataset_report.v1",
        "ready": written > 0 and not failures and not missing_candidates and not missing_infos and not missing_v5 and not missing_v51,
        "stage": "Stage 9 v5.3 Dense Token-Set Dataset",
        "claim_boundary": (
            "This dataset is still pre-writeback evidence. It preserves bounded dense token lists for aggregator "
            "feasibility, but Stage 5 labels are not written into the dataset."
        ),
        "inputs": {
            "source_evidence": rel(args.source_evidence),
            "stage9_v5": rel(args.stage9_v5),
            "stage9_v5_1": rel(args.stage9_v5_1),
            "candidates": str(args.candidates),
            "info_pkl": str(args.info_pkl),
            "fallback_info_pkl": str(args.fallback_info_pkl),
            "semantic_cache_dir": str(args.semantic_cache_dir),
            "semantic_model_source": v52_gen.model_source(args),
            "semantic_on_the_fly_no_cache": bool(args.semantic_on_the_fly_no_cache),
        },
        "output": rel(args.output),
        "rows_requested": len(source_rows),
        "rows_written": written,
        "unique_samples": len(unique_samples),
        "max_token_set_tokens": int(args.max_token_set_tokens),
        "token_count_stats": value_stats(token_counts),
        "shared_projected_point_stats": value_stats(shared_counts),
        "token_feature_count": len(token_feature_names),
        "token_feature_names": token_feature_names,
        "selection_policy": {
            "top_positive_tokens": int(args.top_positive_tokens),
            "top_risk_tokens": int(args.top_risk_tokens),
            "top_displacement_tokens": int(args.top_displacement_tokens),
            "transition_tokens": int(args.transition_tokens),
            "temporal_inconsistent_tokens": int(args.temporal_inconsistent_tokens),
            "stratified_background_tokens": int(args.stratified_background_tokens),
        },
        "state_marker": "audit_stage9_v5_3_topk_risk_veto_aggregator",
        "failures": failures,
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "rows_written": written,
                "unique_samples": report["unique_samples"],
                "token_count_stats": report["token_count_stats"],
                "failure_count": len(failures),
                "state_marker": report["state_marker"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {rel(args.output)}")
    print(f"wrote {rel(args.report)}")
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
