#!/usr/bin/env python3
"""Audit the extra nuScenes blobs needed for official 10-sweep BEVFusion."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
MANIFEST = ROOT / "outputs" / "nuscenes_trainval_a0_manifest.json"
BUDGET = ROOT / "outputs" / "nuscenes_trainval_new_data_budget.json"
OUTPUT = ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json"
LOCAL_ARCHIVE_AUDIT = ROOT / "outputs" / "nuscenes_local_lidar_archive_audit.json"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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


def compressed_total(manifest: dict[str, Any], cls: str) -> tuple[float, list[dict[str, Any]]]:
    objects = [
        obj for obj in manifest.get("objects", [])
        if isinstance(obj, dict) and obj.get("class") == cls
    ]
    total = sum(float(obj.get("compressed_size_gb", 0.0) or 0.0) for obj in objects)
    return total, objects


def main() -> None:
    manifest = read_json(MANIFEST)
    budget = read_json(BUDGET)
    infos = (
        load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl")
        + load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl")
    )
    sweep_refs: set[str] = set()
    missing_sweeps: set[str] = set()
    for info in infos:
        for sweep in info.get("sweeps", []):
            lidar_path = sweep.get("lidar_path")
            if not lidar_path:
                continue
            path = Path(str(lidar_path))
            if not path.is_absolute():
                path = NUSCENES_ROOT / path
            sweep_refs.add(str(path))
            if not path.exists():
                missing_sweeps.add(str(path))

    lidar_total_gb, lidar_parts = compressed_total(manifest, "trainval_lidar_blobs")
    camera_total_gb, camera_parts = compressed_total(manifest, "trainval_camera_blobs")
    remaining_budget_gib = float(budget.get("remaining_budget_gib", 0.0) or 0.0)
    local_archive_audit = read_json(LOCAL_ARCHIVE_AUDIT)
    existing_lidar_sweeps = len(list((NUSCENES_ROOT / "sweeps" / "LIDAR_TOP").glob("*.pcd.bin")))
    first_four_lidar_gb = sum(float(obj.get("compressed_size_gb", 0.0) or 0.0) for obj in lidar_parts[:4])

    official_10sweep_ready = len(missing_sweeps) == 0
    full_lidar_blobs_fit_remaining_budget = lidar_total_gb <= remaining_budget_gib
    local_archives = {
        "audit_path": str(LOCAL_ARCHIVE_AUDIT.relative_to(ROOT)),
        "ready": bool(local_archive_audit.get("ready", False)),
        "archive_dirs": local_archive_audit.get("archive_dirs"),
        "archive_move_complete": local_archive_audit.get("archive_move_complete"),
        "archives_found": local_archive_audit.get("archives_found"),
        "compressed_total_gib": local_archive_audit.get("compressed_total_gib"),
        "e_wsl_drive_free_gib": (local_archive_audit.get("host_free_gib") or {}).get("e_wsl_drive"),
        "estimated_missing_lidar_extract_gib": local_archive_audit.get("estimated_missing_lidar_extract_gib"),
        "full_extraction_space_ready": local_archive_audit.get("full_extraction_space_ready"),
        "decision": local_archive_audit.get("decision"),
    }
    if official_10sweep_ready:
        local_archives["decision"] = "local LiDAR sweeps are already extracted; archived pre-extraction storage decision is superseded"
        local_archives["superseded_by_current_sweep_audit"] = True

    result = {
        "schema_version": "calibguard.nuscenes_10sweep_blob_requirement.v1",
        "ready": official_10sweep_ready,
        "official_10sweep_ready": official_10sweep_ready,
        "claim_boundary": (
            "official_10sweep_lidar_data_ready_for_bridge_metric_harm"
            if official_10sweep_ready
            else "trainval_ready_but_official_10sweep_requires_lidar_sweeps"
        ),
        "data": {
            "info_rows": len(infos),
            "unique_lidar_sweep_refs": len(sweep_refs),
            "missing_lidar_sweep_refs": len(missing_sweeps),
            "existing_lidar_sweep_files": existing_lidar_sweeps,
            "first_missing_lidar_sweeps": sorted(missing_sweeps)[:20],
        },
        "budget": {
            "remaining_budget_gib": remaining_budget_gib,
            "all_trainval_lidar_blobs_compressed_gib": lidar_total_gb,
            "all_trainval_camera_blobs_compressed_gib": camera_total_gb,
            "first_four_lidar_blobs_compressed_gib": first_four_lidar_gb,
            "full_lidar_blobs_fit_remaining_budget": full_lidar_blobs_fit_remaining_budget,
        },
        "local_archives": local_archives,
        "archives": {
            "trainval_lidar_blobs": [
                {
                    "archive_name": obj.get("archive_name"),
                    "compressed_size_gb": obj.get("compressed_size_gb"),
                    "https_url": obj.get("https_url"),
                }
                for obj in lidar_parts
            ],
            "trainval_camera_blobs": [
                {
                    "archive_name": obj.get("archive_name"),
                    "compressed_size_gb": obj.get("compressed_size_gb"),
                    "https_url": obj.get("https_url"),
                }
                for obj in camera_parts
            ],
        },
        "blockers": [] if official_10sweep_ready else [
            "official 10-sweep BEVFusion needs LiDAR sweeps extracted under the nuScenes dataroot",
            (
                "local LiDAR archives are available but WSL/E drive lacks safe full-extraction space"
                if local_archive_audit.get("ready") and not local_archive_audit.get("full_extraction_space_ready")
                else "all trainval LiDAR blob archives still need to be supplied or mounted locally"
            ),
        ],
        "state_marker": (
            "continue_official_10sweep_metric_harm_queue_and_bridge_safety_repair"
            if official_10sweep_ready
            else "add_storage_or_use_on_demand_local_archive_extraction_before_official_10sweep"
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "info_rows": len(infos),
                "unique_lidar_sweep_refs": len(sweep_refs),
                "missing_lidar_sweep_refs": len(missing_sweeps),
                "remaining_budget_gib": remaining_budget_gib,
                "all_trainval_lidar_blobs_compressed_gib": lidar_total_gb,
                "full_lidar_blobs_fit_remaining_budget": full_lidar_blobs_fit_remaining_budget,
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not official_10sweep_ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
