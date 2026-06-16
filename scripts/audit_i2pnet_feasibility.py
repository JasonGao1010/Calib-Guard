#!/usr/bin/env python3
"""Audit whether I2PNet can become the second nuScenes upstream axis."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OUTPUT = ROOT / "outputs" / "i2pnet_feasibility_audit.json"
ZIP_PATH = DATA_ROOT / "checkpoints" / "i2pnet" / "nus_large.zip"
EXTRACTED_ROOT = DATA_ROOT / "checkpoints" / "i2pnet" / "nus_large" / "log_nus_corr_proj_raw_xyzcenter"
SOURCE_DIR = ROOT / "external" / "I2PNet"
KEYFILE_DIR = DATA_ROOT / "sources" / "I2PNet-keyfiles"
KEY_EVAL_PROJ = KEYFILE_DIR / "evaluation_proj.py"
KEY_EVAL_ANALYSIS = KEYFILE_DIR / "evaluation_analysis.py"
METRICS = EXTRACTED_ROOT / "info_test" / "metrics_2024_02_28_16_05_02.npz"
PREDICTION = EXTRACTED_ROOT / "info_test" / "prediction.txt"
LOCAL_METRICS_GLOB = "metrics_2026_*.npz"
SPLIT_REPORT = ROOT / "outputs" / "i2pnet_nuscenes_split_report.json"


def file_state(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else 0,
    }


def zip_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False, "valid_zip": False}
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
    except zipfile.BadZipFile:
        return {"path": str(path), "exists": True, "valid_zip": False}
    return {
        "path": str(path),
        "exists": True,
        "valid_zip": True,
        "member_count": len(names),
        "checkpoint_members": [
            name for name in names if name.endswith((".pt", ".pth", ".ckpt"))
        ],
        "has_metrics_npz": any(name.endswith(".npz") for name in names),
        "has_prediction_txt": any(name.endswith("prediction.txt") for name in names),
    }


def metrics_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    data = np.load(path)
    out: dict[str, Any] = {"path": str(path), "exists": True, "keys": list(data.files)}
    for key in data.files:
        arr = data[key]
        out[key] = {
            "shape": list(arr.shape),
            "count": int(arr.size),
            "mean": float(arr.mean()) if arr.size else None,
            "std": float(arr.std()) if arr.size else None,
            "median": float(np.median(arr)) if arr.size else None,
        }
    return out


def text_has(path: Path, needle: str) -> bool:
    if not path.exists():
        return False
    return needle in path.read_text(encoding="utf-8", errors="replace")


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        return sum(1 for _ in handle)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def latest_local_metrics_state() -> dict[str, Any]:
    info_dir = EXTRACTED_ROOT / "info_test"
    candidates = sorted(info_dir.glob(LOCAL_METRICS_GLOB), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return {"exists": False, "path": None}
    return metrics_state(candidates[-1])


def main() -> None:
    zip_info = zip_state(ZIP_PATH)
    checkpoint_dir = EXTRACTED_ROOT / "checkpoints_new" / "run_00005"
    checkpoints = sorted(checkpoint_dir.glob("*.pt")) if checkpoint_dir.exists() else []
    source_ready = SOURCE_DIR.exists() and (SOURCE_DIR / "evaluation_proj.py").exists()
    key_eval_entry_ready = KEY_EVAL_PROJ.exists() and KEY_EVAL_ANALYSIS.exists()
    source_pack_ready = all(
        (EXTRACTED_ROOT / name).exists()
        for name in ("network.py", "dataset.py", "config.py")
    )
    official_eval_entry_ready = source_ready or key_eval_entry_ready
    source_tree_ready = source_ready and (SOURCE_DIR / "src").exists()
    metrics = metrics_state(METRICS)
    local_metrics = latest_local_metrics_state()
    split_report = read_json(SPLIT_REPORT)
    historical_metrics_ready = bool(
        metrics.get("exists")
        and metrics.get("RRE", {}).get("count")
        and metrics.get("RTE", {}).get("count")
    )
    nuScenes_split_lists_ready = (
        source_ready
        and (SOURCE_DIR / "nuScenes_datasplit").exists()
        and all(
            (SOURCE_DIR / "nuScenes_datasplit" / name).exists()
            for name in (
                "train_dataset_randominfo_proj_day.list",
                "val_dataset_randominfo_proj_day.list",
                "test_dataset_randominfo_proj_day.list",
            )
        )
    )
    checkpoint_ready = bool(checkpoints)
    ready_for_local_eval = (
        checkpoint_ready
        and official_eval_entry_ready
        and source_tree_ready
        and nuScenes_split_lists_ready
    )
    local_eval_count = int(local_metrics.get("RRE", {}).get("count") or 0)
    local_eval_ready = bool(
        local_metrics.get("exists")
        and local_eval_count == 6019
        and local_metrics.get("RTE", {}).get("count") == 6019
        and split_report.get("test_rows_are_nuscenes_val") is True
    )
    local_metrics_rows_ready = bool(
        local_metrics.get("exists")
        and local_eval_count == 6019
        and local_metrics.get("RTE", {}).get("count") == 6019
    )

    blockers: list[str] = []
    if not checkpoint_ready:
        blockers.append("missing_i2pnet_nuscenes_checkpoint")
    if not official_eval_entry_ready:
        blockers.append("missing_i2pnet_official_eval_entry")
    if not source_tree_ready:
        blockers.append("missing_i2pnet_source_tree_or_src_modules")
    if not nuScenes_split_lists_ready:
        blockers.append("missing_i2pnet_nuscenes_datasplit_lists")
    if not ready_for_local_eval:
        blockers.append("i2pnet_local_eval_not_runnable")
    elif local_metrics_rows_ready and split_report.get("test_rows_are_nuscenes_val") is not True:
        blockers.append("i2pnet_val_split_mapping_not_verified")
    elif not local_eval_ready:
        blockers.append("i2pnet_local_eval_missing_or_incomplete")

    result = {
        "schema_version": "calibguard.i2pnet_feasibility_audit.v1",
        "ready_for_local_eval": ready_for_local_eval,
        "ready_as_second_upstream_reproduction": local_eval_ready,
        "claim_boundary": (
            "i2pnet_local_nuscenes_val_6019_reproduction_ready"
            if local_eval_ready
            else "i2pnet_checkpoint_and_historical_metrics_only_not_local_fullval_reproduction"
        ),
        "official_reference": {
            "paper_family": "I2PNet TRO 2025",
            "repo_url": "https://github.com/IRMVLab/I2PNet",
            "checkpoint_folder": "https://drive.google.com/drive/folders/17GsyvvzoS5Cia16_V7Af4Wh-1PHL3kCt?usp=sharing",
            "readme_claim": "official README provides pretrained checkpoints on KITTI and nuScenes",
        },
        "assets": {
            "zip": zip_info,
            "extracted_root": str(EXTRACTED_ROOT),
            "source_dir": str(SOURCE_DIR),
            "keyfile_dir": str(KEYFILE_DIR),
            "source_ready": source_ready,
            "key_eval_entry_ready": key_eval_entry_ready,
            "source_tree_ready": source_tree_ready,
            "source_pack_ready": source_pack_ready,
            "official_eval_entry_ready": official_eval_entry_ready,
            "key_eval_files": [file_state(path) for path in (KEY_EVAL_PROJ, KEY_EVAL_ANALYSIS)],
            "checkpoint_count": len(checkpoints),
            "checkpoints": [file_state(path) for path in checkpoints],
            "metrics": metrics,
            "local_metrics": local_metrics,
            "split_report": split_report,
            "local_metrics_rows_ready": local_metrics_rows_ready,
            "historical_metrics_ready": historical_metrics_ready,
            "prediction": {
                **file_state(PREDICTION),
                "line_count": line_count(PREDICTION),
            },
            "train_config_mentions_nuscenes": text_has(EXTRACTED_ROOT / "config.py", "dataset_type = 1"),
            "dataset_loader_mentions_nuscenes": text_has(EXTRACTED_ROOT / "dataset.py", "nuScenesLoader"),
            "source_download_attempt": {
                "git_clone": "failed_due_to_local_proxy_127.0.0.1_7897_then_direct_connection_stalled",
                "github_zipball": "failed_due_to_github_connect_timeout",
                "raw_keyfiles": "official key files recovered; pointnet2 fallback and fused CUDA extension prepared locally",
            },
        },
        "blockers": blockers,
        "recommended_next_action": (
            "lock_i2pnet_nuscenes_val_reproduction"
            if local_eval_ready
            else "recreate_or_verify_i2pnet_nuscenes_val_split_report"
            if ready_for_local_eval and local_metrics_rows_ready
            else "run_i2pnet_nuscenes_eval"
            if ready_for_local_eval
            else "download_i2pnet_source_or_reconstruct_eval_entry_and_prepare_nuscenes_datasplit"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready_for_local_eval": ready_for_local_eval,
                "ready_as_second_upstream_reproduction": local_eval_ready,
                "local_metrics_rows_ready": local_metrics_rows_ready,
                "checkpoint_count": len(checkpoints),
                "historical_metrics_ready": historical_metrics_ready,
                "metrics_count": metrics.get("RRE", {}).get("count"),
                "local_metrics_count": local_eval_count,
                "local_rre_mean": local_metrics.get("RRE", {}).get("mean"),
                "local_rte_mean": local_metrics.get("RTE", {}).get("mean"),
                "blockers": blockers,
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
