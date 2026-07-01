#!/usr/bin/env python3
"""Audit nuScenes downstream fusion SOTA route readiness."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUT = ROOT / "outputs" / "nuscenes_downstream_sota_reproduction.json"

MV2D_DIR = ROOT / "external" / "MV2D"
BEVFUSION_DIR = ROOT / "external" / "BEVFusion"
OPENPCDET_DIR = ROOT / "external" / "OpenPCDet"
SPARSELIF_DIR = ROOT / "external" / "SparseLIF"

MV2D_CONFIG = MV2D_DIR / "configs" / "mv2d" / "exp" / "mv2d_r50_frcnn_two_frames_1408x512_ep72.py"
BEVFUSION_CONFIG = BEVFUSION_DIR / "configs" / "nuscenes" / "det" / "transfusion" / "secfpn" / "camera+lidar" / "swint_v0p075" / "convfuser.yaml"
OPENPCDET_CONFIG = OPENPCDET_DIR / "tools" / "cfgs" / "nuscenes_models" / "bevfusion.yaml"
OPENPCDET_TRANSFUSION_CONFIG = OPENPCDET_DIR / "tools" / "cfgs" / "nuscenes_models" / "transfusion_lidar.yaml"
BEVFUSION_CKPT = DATA_ROOT / "checkpoints" / "bevfusion" / "bevfusion-det.pth"
OPENPCDET_BEVFUSION_CKPT = DATA_ROOT / "checkpoints" / "openpcdet_bevfusion" / "openpcdet-bevfusion.pth"
OPENPCDET_SWINT_CKPT = DATA_ROOT / "checkpoints" / "openpcdet_bevfusion" / "swint-nuimages-pretrained.pth"
OPENPCDET_TRANSFUSION_CKPT = DATA_ROOT / "checkpoints" / "openpcdet_transfusion" / "transfusion_lidar.pth"
MV2D_DATA_CKPT = DATA_ROOT / "checkpoints" / "mv2d" / "mv2d_t_r50_two_frames_ep72.pth"
OPENPCDET_OFFICIAL_10SWEEP_METRICS = (
    OPENPCDET_DIR
    / "output"
    / "nuscenes_models"
    / "bevfusion"
    / "calibguard_trainval"
    / "eval"
    / "epoch_no_number"
    / "val"
    / "official_10sweep_fullval_20260607"
    / "final_result"
    / "data"
    / "metrics_summary.json"
)
OPENPCDET_TRANSFUSION_10SWEEP_METRICS = (
    OPENPCDET_DIR
    / "output"
    / "nuscenes_models"
    / "transfusion_lidar"
    / "calibguard_trainval"
    / "eval"
    / "epoch_no_number"
    / "val"
    / "official_10sweep_fullval_20260607"
    / "final_result"
    / "data"
    / "metrics_summary.json"
)
TEN_SWEEP_BLOB_AUDIT = ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_evidence(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "sha256": sha256(path) if path.exists() and path.is_file() else "",
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def repo_evidence(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "python_files": len(list(path.rglob("*.py"))) if path.exists() else 0,
    }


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


def main() -> None:
    train_infos = load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl")
    val_infos = load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl")
    info_rows = len(train_infos) + len(val_infos)

    mv2d_checkpoint_files = [
        path
        for pattern in ("*.pth", "*.pt", "*.ckpt")
        for path in (MV2D_DIR / "weights").glob(pattern)
    ] if (MV2D_DIR / "weights").exists() else []
    if MV2D_DATA_CKPT.exists():
        mv2d_checkpoint_files.append(MV2D_DATA_CKPT)

    primary_mv2d_ready = MV2D_DIR.exists() and MV2D_CONFIG.exists() and bool(mv2d_checkpoint_files)
    fallback_bevfusion_ready = BEVFUSION_DIR.exists() and BEVFUSION_CONFIG.exists() and BEVFUSION_CKPT.exists()
    engineering_fallback_ready = (
        OPENPCDET_DIR.exists()
        and OPENPCDET_CONFIG.exists()
        and OPENPCDET_BEVFUSION_CKPT.exists()
        and OPENPCDET_SWINT_CKPT.exists()
    )
    transfusion_assets_ready = (
        OPENPCDET_DIR.exists()
        and OPENPCDET_TRANSFUSION_CONFIG.exists()
        and OPENPCDET_TRANSFUSION_CKPT.exists()
    )
    full_info_ready = info_rows > 404

    official_10sweep_metrics = read_json(OPENPCDET_OFFICIAL_10SWEEP_METRICS)
    transfusion_10sweep_metrics = read_json(OPENPCDET_TRANSFUSION_10SWEEP_METRICS)
    ten_sweep_blob_audit = read_json(TEN_SWEEP_BLOB_AUDIT)
    official_10sweep_data_ready = bool(ten_sweep_blob_audit.get("official_10sweep_ready"))
    official_10sweep_eval_ready = (
        OPENPCDET_OFFICIAL_10SWEEP_METRICS.exists()
        and official_10sweep_metrics.get("mean_ap") is not None
        and official_10sweep_metrics.get("nd_score") is not None
    )
    transfusion_10sweep_eval_ready = (
        OPENPCDET_TRANSFUSION_10SWEEP_METRICS.exists()
        and transfusion_10sweep_metrics.get("mean_ap") is not None
        and transfusion_10sweep_metrics.get("nd_score") is not None
    )

    blockers: list[str] = []
    non_selected_route_gaps: list[str] = []
    if not primary_mv2d_ready:
        non_selected_route_gaps.append("MV2D route is not selected because local code/config assets are incomplete")
    else:
        non_selected_route_gaps.append(
            "MV2D has a local checkpoint, but its official old OpenMMLab/PyTorch stack is not countable on RTX 5080"
        )
    if not SPARSELIF_DIR.exists():
        non_selected_route_gaps.append("SparseLIF route is not selected because code is not present locally")
    if not full_info_ready:
        blockers.append(f"OpenPCDet nuScenes info rows are still {info_rows}; formal downstream eval needs rows > 404")
    if not (fallback_bevfusion_ready or engineering_fallback_ready):
        blockers.append("no BEVFusion fallback has both config and checkpoint")
    if not official_10sweep_data_ready:
        missing_refs = ten_sweep_blob_audit.get("data", {}).get("missing_lidar_sweep_refs")
        blockers.append(
            "official 10-sweep BEVFusion reproduction is blocked by missing sweep files"
            if missing_refs is None
            else f"official 10-sweep BEVFusion reproduction is blocked by {missing_refs} missing sweep files"
        )
    elif not official_10sweep_eval_ready:
        blockers.append("official 10-sweep BEVFusion metrics have not been run after LiDAR sweep extraction")
    if not transfusion_assets_ready:
        blockers.append("OpenPCDet TransFusion-Lidar config/checkpoint assets are incomplete")
    elif not transfusion_10sweep_eval_ready:
        blockers.append("OpenPCDet TransFusion-Lidar official 10-sweep metrics have not been run")

    runtime_assets_ready = fallback_bevfusion_ready or engineering_fallback_ready
    reproduced_downstream_routes = []
    if official_10sweep_eval_ready:
        reproduced_downstream_routes.append("OpenPCDet-BEVFusion-official-10sweep")
    if transfusion_10sweep_eval_ready:
        reproduced_downstream_routes.append("OpenPCDet-TransFusion-Lidar-official-10sweep")
    downstream_two_route_ready = len(reproduced_downstream_routes) >= 2
    ready = (
        runtime_assets_ready
        and official_10sweep_data_ready
        and official_10sweep_eval_ready
        and transfusion_10sweep_eval_ready
    )
    result = {
        "schema_version": "calibguard.nuscenes_downstream_sota_reproduction.v1",
        "ready": ready,
        "runtime_assets_ready": runtime_assets_ready,
        "official_10sweep_data_ready": official_10sweep_data_ready,
        "official_10sweep_eval_ready": official_10sweep_eval_ready,
        "selected_model": "BEVFusion + TransFusion-Lidar",
        "selected_models": ["OpenPCDet-BEVFusion", "OpenPCDet-TransFusion-Lidar"],
        "primary_model": "MV2D / MV2DFusion-e",
        "fallback_used": True,
        "reproduced_downstream_routes": reproduced_downstream_routes,
        "downstream_two_route_ready": downstream_two_route_ready,
        "claim_boundary": (
            "openpcdet_bevfusion_and_transfusion_lidar_official_10sweep_val_metrics_reproduced"
            if downstream_two_route_ready
            else "openpcdet_bevfusion_official_10sweep_val_metrics_reproduced"
            if official_10sweep_eval_ready
            else "bevfusion_10sweep_data_ready_but_official_metrics_not_run"
            if official_10sweep_data_ready
            else "bevfusion_official_10sweep_reproduction_blocked"
        ),
        "blockers": blockers,
        "non_selected_route_gaps": non_selected_route_gaps,
        "evidence": {
            "primary_mv2d": {
                "repo": repo_evidence(MV2D_DIR),
                "config": file_evidence(MV2D_CONFIG),
                "local_checkpoint_count": len(mv2d_checkpoint_files),
                "data_checkpoint": file_evidence(MV2D_DATA_CKPT),
                "runtime_boundary": "official PyTorch 1.11/cu113 stack imports after MKL downgrade but cannot use RTX 5080 sm_120 kernels",
            },
            "sparselif": repo_evidence(SPARSELIF_DIR),
            "bevfusion": {
                "repo": repo_evidence(BEVFUSION_DIR),
                "config": file_evidence(BEVFUSION_CONFIG),
                "checkpoint": file_evidence(BEVFUSION_CKPT),
            },
            "openpcdet_bevfusion": {
                "repo": repo_evidence(OPENPCDET_DIR),
                "config": file_evidence(OPENPCDET_CONFIG),
                "checkpoint": file_evidence(OPENPCDET_BEVFUSION_CKPT),
                "swint_pretrain": file_evidence(OPENPCDET_SWINT_CKPT),
                "official_10sweep_metrics": {
                    "path": str(OPENPCDET_OFFICIAL_10SWEEP_METRICS),
                    "exists": official_10sweep_eval_ready,
                    "mean_ap": official_10sweep_metrics.get("mean_ap"),
                    "nd_score": official_10sweep_metrics.get("nd_score"),
                    "eval_time": official_10sweep_metrics.get("eval_time"),
                    "max_sweeps": 10,
                    "val_samples": len(val_infos),
                    "paper_val_reference": {
                        "model": "BEVFusion validation row from external/BEVFusion README",
                        "mean_ap": 0.6852,
                        "nd_score": 0.7138,
                    },
                    "claim_boundary": "released_checkpoint_openpcdet_bevfusion_10sweep_val_reproduction_not_training_from_scratch",
                },
                "ten_sweep_blob_requirement": {
                    "path": str(TEN_SWEEP_BLOB_AUDIT),
                    "exists": bool(ten_sweep_blob_audit),
                    "ready": ten_sweep_blob_audit.get("ready"),
                    "missing_lidar_sweep_refs": ten_sweep_blob_audit.get("data", {}).get(
                        "missing_lidar_sweep_refs"
                    ),
                    "all_trainval_lidar_blobs_compressed_gib": ten_sweep_blob_audit.get("budget", {}).get(
                        "all_trainval_lidar_blobs_compressed_gib"
                    ),
                    "remaining_budget_gib": ten_sweep_blob_audit.get("budget", {}).get("remaining_budget_gib"),
                    "full_lidar_blobs_fit_remaining_budget": ten_sweep_blob_audit.get("budget", {}).get(
                        "full_lidar_blobs_fit_remaining_budget"
                    ),
                },
            },
            "openpcdet_transfusion_lidar": {
                "repo": repo_evidence(OPENPCDET_DIR),
                "config": file_evidence(OPENPCDET_TRANSFUSION_CONFIG),
                "checkpoint": file_evidence(OPENPCDET_TRANSFUSION_CKPT),
                "official_10sweep_metrics": {
                    "path": str(OPENPCDET_TRANSFUSION_10SWEEP_METRICS),
                    "exists": transfusion_10sweep_eval_ready,
                    "mean_ap": transfusion_10sweep_metrics.get("mean_ap"),
                    "nd_score": transfusion_10sweep_metrics.get("nd_score"),
                    "eval_time": transfusion_10sweep_metrics.get("eval_time"),
                    "max_sweeps": 10,
                    "val_samples": len(val_infos),
                    "paper_val_reference": {
                        "model": "TransFusion-Lidar validation row from external/OpenPCDet README",
                        "mean_ap": 0.6458,
                        "nd_score": 0.6943,
                    },
                    "claim_boundary": "released_checkpoint_openpcdet_transfusion_lidar_10sweep_val_reproduction_not_training_from_scratch",
                },
            },
            "data": {
                "dataroot": str(NUSCENES_ROOT),
                "info_rows": info_rows,
            },
        },
        "state_marker": (
            "lock_downstream_models"
            if ready
            else "run_openpcdet_transfusion_lidar_10sweep_metrics"
            if runtime_assets_ready and official_10sweep_eval_ready and transfusion_assets_ready
            else "run_official_10sweep_bevfusion_metrics"
            if runtime_assets_ready and official_10sweep_data_ready
            else "fetch_missing_sweeps_for_official_10sweep_route"
            if runtime_assets_ready
            else "prepare_no_new_data_runtime_smoke"
            if runtime_assets_ready
            else "repair_nuscenes_downstream_route_assets"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "runtime_assets_ready": runtime_assets_ready,
                "selected_model": result["selected_model"],
                "reproduced_downstream_routes": reproduced_downstream_routes,
                "blockers": blockers,
                "non_selected_route_gaps": non_selected_route_gaps,
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
