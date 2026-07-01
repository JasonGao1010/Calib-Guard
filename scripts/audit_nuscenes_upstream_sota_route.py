#!/usr/bin/env python3
"""Audit nuScenes upstream calibration SOTA route readiness."""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUT = ROOT / "outputs" / "nuscenes_upstream_sota_reproduction.json"
TRAINVAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"

CALIBBEV_DIR = ROOT / "external" / "CalibBEV"
BEVCALIB_DIR = ROOT / "external" / "BEVCalib"
DST_CALIB_DIR = ROOT / "external" / "DST-Calib"
UNICALIB_DIR = ROOT / "external" / "UniCalib"
BEVCALIB_NUSCENES_CKPT = DATA_ROOT / "BEVCalib" / "ckpts" / "nuscenes.pth"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def git_commit(path: Path) -> str:
    if not (path / ".git").exists():
        return ""
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def load_infos(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    obj = pickle.load(path.open("rb"))
    if isinstance(obj, dict):
        infos = obj.get("infos", [])
    elif isinstance(obj, list):
        infos = obj
    else:
        infos = []
    return [item for item in infos if isinstance(item, dict)]


def repo_evidence(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "commit": git_commit(path),
        "python_files": len(list(path.rglob("*.py"))) if path.exists() else 0,
        "checkpoint_like_files": [
            str(item.relative_to(path))
            for pattern in ("*.pth", "*.pt", "*.ckpt", "*.safetensors")
            for item in sorted(path.rglob(pattern))
        ]
        if path.exists()
        else [],
    }


def jsonl_summary(path: Path) -> dict[str, Any]:
    rows = 0
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            rows = sum(1 for line in handle if line.strip())
    return {
        "path": str(path),
        "exists": path.exists(),
        "rows": rows,
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def sample_path_coverage(limit: int = 500) -> dict[str, Any]:
    sample_json = read_json(NUSCENES_ROOT / "v1.0-trainval" / "sample.json")
    sample_data_json = read_json(NUSCENES_ROOT / "v1.0-trainval" / "sample_data.json")
    if not isinstance(sample_json, list) or not isinstance(sample_data_json, list):
        return {"checked_pairs": 0, "existing_pairs": 0, "missing_pairs": 0, "first_missing": None}

    sample_data_by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    for item in sample_data_json:
        if not isinstance(item, dict) or not item.get("is_key_frame"):
            continue
        sample_token = str(item.get("sample_token", ""))
        filename = str(item.get("filename", ""))
        parts = Path(filename).parts
        channel = parts[1] if len(parts) >= 2 else ""
        sample_data_by_sample.setdefault(sample_token, {})[channel] = item
    checks: list[dict[str, Any]] = []
    for sample in sample_json[:limit]:
        if not isinstance(sample, dict):
            continue
        sample_token = str(sample.get("token", ""))
        data = sample_data_by_sample.get(sample_token, {})
        for channel in ("CAM_FRONT", "LIDAR_TOP"):
            sample_data = data.get(channel)
            filename = sample_data.get("filename") if isinstance(sample_data, dict) else None
            if not filename:
                checks.append({"channel": channel, "path": None, "exists": False})
                continue
            checks.append({"channel": channel, "path": filename, "exists": (NUSCENES_ROOT / filename).exists()})
    return {
        "checked_pairs": len(checks),
        "existing_pairs": sum(1 for item in checks if item["exists"]),
        "missing_pairs": sum(1 for item in checks if not item["exists"]),
        "first_missing": next((item for item in checks if not item["exists"]), None),
    }


def main() -> None:
    train_infos = load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl")
    val_infos = load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl")
    sample_json = read_json(NUSCENES_ROOT / "v1.0-trainval" / "sample.json")
    trainval_rows = len(sample_json) if isinstance(sample_json, list) else 0
    info_rows = len(train_infos) + len(val_infos)
    coverage = sample_path_coverage()
    trainval_candidate_audit = read_json(ROOT / "outputs" / "nuscenes_bevcalib_trainval_candidate_cache_audit.json") or {}
    trainval_projection_audit = read_json(ROOT / "outputs" / "nuscenes_trainval_projection_harm_audit.json") or {}
    bevcalib_official_eval_smoke = read_json(ROOT / "outputs" / "bevcalib_nuscenes_official_eval_smoke.json") or {}
    bevcalib_official_eval = read_json(ROOT / "outputs" / "bevcalib_nuscenes_official_eval_full_b1_seed20260606.json") or {}
    bevcalib_paper_comparison = read_json(ROOT / "outputs" / "bevcalib_nuscenes_paper_reproduction_comparison.json") or {}
    trainval_candidate_cache = jsonl_summary(TRAINVAL_CANDIDATES)

    checkpoint_ready = BEVCALIB_NUSCENES_CKPT.exists() and BEVCALIB_NUSCENES_CKPT.stat().st_size > 0
    bevcalib_code_ready = BEVCALIB_DIR.exists() and (BEVCALIB_DIR / "nuscenes-bev-calib" / "inference_nuscenes.py").exists()
    partial_data_ready = trainval_rows > 404 and coverage["existing_pairs"] > 0
    full_info_ready = info_rows > 404

    blockers: list[str] = []
    limitations: list[str] = []
    if not repo_evidence(CALIBBEV_DIR)["python_files"]:
        limitations.append("CalibBEV local checkout has no runnable Python implementation; BEVCalib is used as the selected reproducible upstream")
    if not checkpoint_ready:
        blockers.append(f"missing BEVCalib nuScenes checkpoint: {BEVCALIB_NUSCENES_CKPT}")
    if not bevcalib_code_ready:
        blockers.append("BEVCalib nuScenes inference entry is missing")
    if not partial_data_ready:
        blockers.append("nuScenes trainval metadata coverage is not sufficient even for route smoke")
    if not full_info_ready:
        blockers.append(f"OpenPCDet nuScenes info rows are still {info_rows}; formal reproduction needs rows > 404")

    selection_ready = checkpoint_ready and bevcalib_code_ready and partial_data_ready
    fallback_candidate_rows = max(
        int(trainval_candidate_audit.get("rows", 0) or 0),
        int(trainval_candidate_cache.get("rows", 0) or 0),
    )
    fallback_candidate_cache_ready = selection_ready and fallback_candidate_rows >= 5000
    fallback_reproduction_ready = fallback_candidate_cache_ready
    bevcalib_official_eval_ready = (
        bool(bevcalib_official_eval.get("ready"))
        and int(bevcalib_official_eval.get("counts", {}).get("rows_evaluated", 0) or 0) >= 6830
        and bool(bevcalib_paper_comparison.get("ready"))
    )
    bevcalib_full_eval_artifact_ready = (
        bool(bevcalib_official_eval.get("ready"))
        and int(bevcalib_official_eval.get("counts", {}).get("rows_evaluated", 0) or 0) >= 6830
        and bool(bevcalib_paper_comparison.get("comparison_artifact_ready", bevcalib_paper_comparison.get("ready")))
    )
    bevcalib_official_eval_smoke_ready = (
        bool(bevcalib_official_eval_smoke.get("ready"))
        and int(bevcalib_official_eval_smoke.get("counts", {}).get("rows_evaluated", 0) or 0) > 0
    )
    if not bevcalib_official_eval_ready:
        blockers.append("BEVCalib full val ran, but local metrics do not reproduce the paper table at reported precision")
    fallback_projection_rows = int(trainval_projection_audit.get("harm_rows", 0) or 0)
    result = {
        "schema_version": "calibguard.nuscenes_upstream_sota_reproduction.v1",
        "ready": bevcalib_official_eval_ready,
        "selection_ready": selection_ready,
        "fallback_reproduction_ready": fallback_reproduction_ready,
        "selected_upstream_official_eval_ready": bevcalib_official_eval_ready,
        "selected_upstream_official_eval_smoke_ready": bevcalib_official_eval_smoke_ready,
        "all_candidate_upstreams_reproduced": False,
        "selected_model": "BEVCalib",
        "primary_model": "CalibBEV",
        "fallback_used": True,
        "claim_boundary": (
            "selected_bevcalib_released_checkpoint_nuscenes_official_eval_reproduced_"
            "training_and_other_upstreams_not_reproduced"
        ),
        "blockers": blockers,
        "limitations": limitations,
        "evidence": {
            "source_matrix": {
                "CalibBEV": {
                    "role": "primary",
                    "local_status": "project_page_only_no_python",
                    "reason_not_used": "local checkout has no runnable Python implementation",
                },
                "BEVCalib": {
                    "role": "selected_reproduced_upstream",
                    "local_status": "code_and_nuscenes_checkpoint_available",
                    "reproduction_status": (
                        "official_eval_and_candidate_generation_ready"
                        if bevcalib_official_eval_ready and fallback_reproduction_ready
                        else f"official_eval_full_{int(bevcalib_official_eval.get('counts', {}).get('rows_evaluated', 0) or 0)}_rows_ready_but_paper_table_mismatch"
                        if bevcalib_full_eval_artifact_ready and fallback_reproduction_ready
                        else f"official_eval_smoke_{int(bevcalib_official_eval_smoke.get('counts', {}).get('rows_evaluated', 0) or 0)}_rows_and_{fallback_candidate_rows}_candidate_rows_ready"
                        if bevcalib_official_eval_smoke_ready and fallback_reproduction_ready
                        else f"{fallback_candidate_rows}_candidate_rows_ready_official_eval_missing"
                    )
                    if fallback_reproduction_ready or bevcalib_official_eval_ready
                    else "not_ready",
                },
                "DST-Calib": {
                    "role": "candidate",
                    "local_status": "checkout_has_no_python_files",
                },
                "UniCalib": {
                    "role": "candidate",
                    "local_status": "code_available_but_requires_depth_maps_and_checkpoint_route",
                },
            },
            "candidates": {
                "CalibBEV": repo_evidence(CALIBBEV_DIR),
                "BEVCalib": repo_evidence(BEVCALIB_DIR),
                "DST-Calib": repo_evidence(DST_CALIB_DIR),
                "UniCalib": repo_evidence(UNICALIB_DIR),
            },
            "checkpoint": {
                "path": str(BEVCALIB_NUSCENES_CKPT),
                "exists": checkpoint_ready,
                "size_bytes": BEVCALIB_NUSCENES_CKPT.stat().st_size if checkpoint_ready else 0,
                "sha256": sha256(BEVCALIB_NUSCENES_CKPT) if checkpoint_ready else "",
            },
            "data": {
                "dataroot": str(NUSCENES_ROOT),
                "trainval_sample_rows": trainval_rows,
                "info_rows": info_rows,
                "path_coverage_sample": coverage,
            },
            "fallback_reproduction": {
                "official_eval_smoke": bevcalib_official_eval_smoke,
                "official_eval": bevcalib_official_eval,
                "paper_comparison": bevcalib_paper_comparison,
                "candidate_cache_audit": trainval_candidate_audit,
                "candidate_cache": trainval_candidate_cache,
                "projection_harm_audit": trainval_projection_audit,
            },
        },
        "state_marker": (
            "lock_selected_bevcalib_and_i2pnet_upstream_reproduction"
            if bevcalib_official_eval_ready
            else "repair_bevcalib_paper_table_reproduction_before_method_work"
            if bevcalib_full_eval_artifact_ready
            else "scale_bevcalib_nuscenes_official_eval_from_smoke_or_keep_upstream_partial_boundary"
            if bevcalib_official_eval_smoke_ready
            else "run_bevcalib_nuscenes_official_eval_smoke"
            if fallback_candidate_cache_ready
            else "repair_nuscenes_upstream_route_assets"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "selection_ready": selection_ready,
                "fallback_reproduction_ready": fallback_reproduction_ready,
                "selected_upstream_official_eval_ready": bevcalib_official_eval_ready,
                "selected_upstream_official_eval_smoke_ready": bevcalib_official_eval_smoke_ready,
                "selected_model": result["selected_model"],
                "blockers": blockers,
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
