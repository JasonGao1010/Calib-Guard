#!/usr/bin/env python3
"""Audit whether full nuScenes trainval evidence is feasible under the current data cap."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUT = ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json"
NEW_DATA_CAP_GB = 130.0


def size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / 1024**3
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total / 1024**3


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
    return [info for info in infos if isinstance(info, dict)]


def path_coverage(infos: list[dict[str, Any]], limit: int = 200) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for info in infos[:limit]:
        for key in ("lidar_path", "cam_front_path"):
            value = info.get(key)
            if not value:
                continue
            path = NUSCENES_ROOT / str(value)
            checks.append({"key": key, "path": str(value), "exists": path.exists()})
    return {
        "checked": len(checks),
        "exists": sum(1 for item in checks if item["exists"]),
        "missing": sum(1 for item in checks if not item["exists"]),
        "first_missing": next((item for item in checks if not item["exists"]), None),
    }


def main() -> None:
    train_infos = load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl")
    val_infos = load_infos(NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl")
    mini_sample_json = NUSCENES_ROOT / "v1.0-mini" / "sample.json"
    trainval_sample_json = NUSCENES_ROOT / "v1.0-trainval" / "sample.json"

    current_size = size_gb(DATA_ROOT)
    nuscenes_size = size_gb(NUSCENES_ROOT)
    local_trainval_ready = trainval_sample_json.exists()
    local_info_rows = len(train_infos) + len(val_infos)
    local_info_matches_mini = mini_sample_json.exists() and local_info_rows == 404

    blockers: list[str] = []
    if not local_trainval_ready:
        blockers.append("missing v1.0-trainval metadata under /home/jasongao/Data/CalibGuard/nuscenes")
    if local_info_matches_mini:
        blockers.append("existing OpenPCDet train/val info files cover 404 mini rows, not full trainval")
    if local_info_rows < 1000:
        blockers.append(f"too few local nuScenes info rows for full trainval: {local_info_rows}")

    result = {
        "schema_version": "calibguard.nuscenes_trainval_80gb_feasibility.v1",
        "ready_for_full_trainval": not blockers,
        "new_data_cap_gb": NEW_DATA_CAP_GB,
        "current_data_root_size_gb": current_size,
        "current_nuscenes_size_gb": nuscenes_size,
        "local_state": {
            "nuscenes_root": str(NUSCENES_ROOT),
            "v1_0_mini_sample_json": mini_sample_json.exists(),
            "v1_0_trainval_sample_json": trainval_sample_json.exists(),
            "train_info_rows": len(train_infos),
            "val_info_rows": len(val_infos),
            "total_info_rows": local_info_rows,
            "train_path_coverage_sample": path_coverage(train_infos),
            "val_path_coverage_sample": path_coverage(val_infos),
        },
        "official_structure_requirement": (
            "The nuScenes devkit expects samples, sweeps, maps, and v1.0-* "
            "metadata consolidated under one dataroot for trainval loading."
        ),
        "decision": (
            "do_not_claim_full_trainval"
            if blockers
            else "full_trainval_local_evidence_available"
        ),
        "recommended_next_action": (
            "Keep the formal nuScenes route blocked, then increase storage or mount "
            "a complete trainval source before rebuilding upstream/downstream SOTA. "
            "Do not treat partial archives as trainval-scale CalibGuard evidence."
            if blockers
            else "Run nuScenes upstream SOTA selection and candidate generation."
        ),
        "blockers": blockers,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready_for_full_trainval": result["ready_for_full_trainval"],
                "current_data_root_size_gb": round(current_size, 2),
                "current_nuscenes_size_gb": round(nuscenes_size, 2),
                "total_info_rows": local_info_rows,
                "decision": result["decision"],
                "blockers": blockers,
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if blockers:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
