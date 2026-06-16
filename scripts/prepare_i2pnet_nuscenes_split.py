#!/usr/bin/env python3
"""Prepare I2PNet nuScenes pickle split lists from local OpenPCDet infos."""

from __future__ import annotations

import json
import os
import pickle
import argparse
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NUSC_ROOT = Path("/home/jasongao/Data/CalibGuard/nuscenes")
SOURCE_DIR = ROOT / "external" / "I2PNet"
SPLIT_DIR = SOURCE_DIR / "nuScenes_datasplit"
I2PNET_DATA_ROOT = Path("/home/jasongao/Data/CalibGuard/I2PNet/nuscenes_root")
OUTPUT = ROOT / "outputs" / "i2pnet_nuscenes_split_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Prepare I2PNet nuScenes split lists")
    parser.add_argument(
        "--test-source",
        choices=["val", "trainval"],
        default="val",
        help="Rows written to I2PNet test split.",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def load_infos(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        return list(data.get("infos", data.get("data_list", [])))
    return list(data)


def lidar_to_cam_from_info(info: dict[str, Any]) -> np.ndarray:
    cam = info["cams"]["CAM_FRONT"]
    cam_to_lidar = np.eye(4, dtype=np.float32)
    cam_to_lidar[:3, :3] = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float32)
    cam_to_lidar[:3, 3] = np.asarray(cam["sensor2lidar_translation"], dtype=np.float32)
    lidar_to_cam = np.linalg.inv(cam_to_lidar).astype(np.float32)
    return lidar_to_cam


def convert(infos: list[dict[str, Any]]) -> list[tuple[tuple[str, str], np.ndarray, np.ndarray, bool]]:
    rows = []
    for info in infos:
        lidar = info["lidar_path"]
        cam = info["cams"]["CAM_FRONT"]["data_path"]
        intrinsic = np.asarray(info["cams"]["CAM_FRONT"]["camera_intrinsics"], dtype=np.float32)
        rows.append(((lidar, cam), intrinsic, lidar_to_cam_from_info(info), False))
    return rows


def write_pickle(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)


def ensure_link(path: Path, target: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() and Path(os.readlink(path)) == target:
        return "ok"
    if path.exists() and not path.is_symlink():
        return "exists_not_symlink"
    if path.is_symlink():
        path.unlink()
    path.symlink_to(target, target_is_directory=True)
    return "created"


def main() -> None:
    args = parse_args()
    train_infos = load_infos(NUSC_ROOT / "nuscenes_infos_10sweeps_train.pkl")
    val_infos = load_infos(NUSC_ROOT / "nuscenes_infos_10sweeps_val.pkl")

    train_rows = convert(train_infos)
    val_rows = convert(val_infos)
    test_rows = val_rows if args.test_source == "val" else [*train_rows, *val_rows]

    write_pickle(SPLIT_DIR / "train_dataset_randominfo_proj_day.list", train_rows)
    write_pickle(SPLIT_DIR / "val_dataset_randominfo_proj_day.list", val_rows)
    write_pickle(SPLIT_DIR / "test_dataset_randominfo_proj_day.list", test_rows)

    link_state = {
        "trainval": ensure_link(I2PNET_DATA_ROOT / "trainval", NUSC_ROOT),
        "test": ensure_link(I2PNET_DATA_ROOT / "test", NUSC_ROOT),
    }

    report = {
        "ready": True,
        "source": "local_openpcdet_nuscenes_10sweeps_infos",
        "i2pnet_source_dir": str(SOURCE_DIR),
        "i2pnet_data_root": str(I2PNET_DATA_ROOT),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "test_source": args.test_source,
        "test_rows_are_nuscenes_val": args.test_source == "val",
        "test_rows_are_nuscenes_trainval": args.test_source == "trainval",
        "link_state": link_state,
        "files": {
            "train": str(SPLIT_DIR / "train_dataset_randominfo_proj_day.list"),
            "val": str(SPLIT_DIR / "val_dataset_randominfo_proj_day.list"),
            "test": str(SPLIT_DIR / "test_dataset_randominfo_proj_day.list"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
