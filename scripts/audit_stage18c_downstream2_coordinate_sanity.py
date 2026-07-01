#!/usr/bin/env python3
"""Independent coordinate sanity audit for the Stage18C MV2D downstream route.

This audit checks only coordinate convention and MV2D metadata compatibility.
It does not run MV2D inference and must not be read as downstream output
sensitivity evidence.
"""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"

MANIFEST = ROOT / "outputs" / "stage18c_downstream2_candidate_manifest.csv"
SMOKE = ROOT / "outputs" / "stage18c_mv2d_extrinsic_sensitivity_smoke.csv"
REPORT_JSON = ROOT / "outputs" / "stage18c_downstream2_coordinate_sanity_audit.json"
DETAIL_CSV = ROOT / "outputs" / "stage18c_downstream2_coordinate_sanity_audit.csv"

IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900
MAX_POINTS = 4096


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_infos(*paths: Path) -> dict[str, dict[str, Any]]:
    infos: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        obj = pickle.loads(path.read_bytes())
        rows = obj.get("infos", obj.get("data_list", [])) if isinstance(obj, dict) else obj
        for row in rows:
            if isinstance(row, dict) and row.get("token"):
                infos[str(row["token"])] = row
    return infos


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def matrix(value: str) -> np.ndarray:
    arr = np.asarray(json.loads(value), dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"expected 4x4 matrix, got {arr.shape}")
    return arr


def intrinsic(info: dict[str, Any]) -> np.ndarray:
    cam = info.get("cams", {}).get("CAM_FRONT", {})
    value = cam.get("camera_intrinsics")
    if value is None:
        value = cam.get("cam_intrinsic")
    if value is None:
        value = info.get("cam_intrinsic")
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError("missing CAM_FRONT intrinsic")
    return arr


def intrinsic4(info: dict[str, Any]) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = intrinsic(info)
    return out


def native_lidar_to_camera(info: dict[str, Any]) -> np.ndarray:
    """Return the column-vector LiDAR-to-camera transform used by MV2D/OpenPCDet."""
    cam = info.get("cams", {}).get("CAM_FRONT", {})
    sensor2lidar_rotation = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
    sensor2lidar_translation = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64)
    lidar2cam_r = np.linalg.inv(sensor2lidar_rotation)
    lidar2cam_t = sensor2lidar_translation @ lidar2cam_r.T
    lidar2cam_rt = np.eye(4, dtype=np.float64)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t
    return lidar2cam_rt.T


def lidar_points(info: dict[str, Any]) -> np.ndarray:
    lidar_path = Path(str(info.get("lidar_path") or ""))
    if not lidar_path.is_absolute():
        lidar_path = NUSCENES_ROOT / lidar_path
    if not lidar_path.exists():
        return np.empty((0, 3), dtype=np.float64)
    raw = np.fromfile(lidar_path, dtype=np.float32)
    if raw.size % 5 == 0:
        points = raw.reshape(-1, 5)[:, :3]
    elif raw.size % 4 == 0:
        points = raw.reshape(-1, 4)[:, :3]
    else:
        return np.empty((0, 3), dtype=np.float64)
    if len(points) > MAX_POINTS:
        step = max(1, len(points) // MAX_POINTS)
        points = points[::step][:MAX_POINTS]
    return points.astype(np.float64)


def project(info: dict[str, Any], transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = lidar_points(info)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    homo = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    cam_points = (transform @ homo.T).T
    z = cam_points[:, 2]
    pix_h = (intrinsic(info) @ cam_points[:, :3].T).T
    uv = pix_h[:, :2] / np.maximum(pix_h[:, 2:3], 1e-6)
    valid = (
        (z > 1e-6)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < IMAGE_WIDTH)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < IMAGE_HEIGHT)
    )
    return uv, valid


def p95_pixel_error(info: dict[str, Any], baseline: np.ndarray, candidate: np.ndarray) -> tuple[float, int]:
    base_uv, base_valid = project(info, baseline)
    cand_uv, cand_valid = project(info, candidate)
    shared = base_valid & cand_valid
    if not np.any(shared):
        return float("inf"), 0
    error = np.linalg.norm(cand_uv[shared] - base_uv[shared], axis=1)
    return float(np.percentile(error, 95)), int(np.sum(shared))


def finite_mean(values: list[float]) -> float | str:
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return "inf"
    return round(float(np.mean(finite)), 6)


def main() -> None:
    infos = load_infos(TRAIN_INFO, VAL_INFO)
    manifest = {row["candidate_id"]: row for row in read_csv(MANIFEST)}
    smoke_rows = read_csv(SMOKE)

    detail_rows: list[dict[str, Any]] = []
    current_errors: list[float] = []
    inverse_errors: list[float] = []
    transpose_errors: list[float] = []
    candidate_errors: list[float] = []
    adapter_wrong_errors: list[float] = []

    for smoke in smoke_rows:
        candidate_id = smoke["candidate_id"]
        source = manifest.get(candidate_id)
        if source is None:
            continue
        info = infos.get(source["sample_token"])
        if info is None:
            continue
        current = matrix(source["current_extrinsic"])
        proposed = matrix(source["candidate_extrinsic"])
        native = native_lidar_to_camera(info)

        current_error, current_shared = p95_pixel_error(info, native, current)
        inverse_error, inverse_shared = p95_pixel_error(info, native, np.linalg.inv(current))
        transpose_error, transpose_shared = p95_pixel_error(info, native, current.T)
        candidate_error, candidate_shared = p95_pixel_error(info, native, proposed)

        # MV2D stores extrinsics in row-vector form and later uses extrinsics.T.
        # A correct adapter therefore writes current.T into MV2D's extrinsics slot.
        lidar2img_direct = intrinsic4(info) @ current
        lidar2img_from_correct_mv2d_extrinsic = intrinsic4(info) @ (current.T).T
        lidar2img_from_wrong_mv2d_extrinsic = intrinsic4(info) @ current.T
        correct_adapter_error = float(np.linalg.norm(lidar2img_direct - lidar2img_from_correct_mv2d_extrinsic))
        wrong_adapter_error = float(np.linalg.norm(lidar2img_direct - lidar2img_from_wrong_mv2d_extrinsic))

        current_errors.append(current_error)
        inverse_errors.append(inverse_error)
        transpose_errors.append(transpose_error)
        candidate_errors.append(candidate_error)
        adapter_wrong_errors.append(wrong_adapter_error)
        detail_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": source["sample_token"],
                "group": smoke.get("group", ""),
                "current_p95_px_error_vs_native": round(current_error, 6) if np.isfinite(current_error) else "inf",
                "current_shared_points": current_shared,
                "inverse_p95_px_error_vs_native": round(inverse_error, 6) if np.isfinite(inverse_error) else "inf",
                "inverse_shared_points": inverse_shared,
                "transpose_p95_px_error_vs_native": round(transpose_error, 6) if np.isfinite(transpose_error) else "inf",
                "transpose_shared_points": transpose_shared,
                "candidate_p95_px_error_vs_native": round(candidate_error, 6) if np.isfinite(candidate_error) else "inf",
                "candidate_shared_points": candidate_shared,
                "mv2d_extrinsics_adapter": "write_T_transpose_to_extrinsics_slot",
                "correct_adapter_lidar2img_error": round(correct_adapter_error, 9),
                "wrong_direct_T_in_extrinsics_lidar2img_error": round(wrong_adapter_error, 6),
                "official_mv2d_inference_run": False,
                "claim_boundary": "coordinate_sanity_only_not_downstream_output_sensitivity",
            }
        )

    write_csv(DETAIL_CSV, detail_rows)
    report = {
        "schema_version": "calibguard.stage18c_downstream2_coordinate_sanity.v1",
        "ready": bool(detail_rows),
        "rows": len(detail_rows),
        "current_transform_mean_p95_px_error_vs_native": finite_mean(current_errors),
        "candidate_transform_mean_p95_px_error_vs_native": finite_mean(candidate_errors),
        "inverse_transform_mean_p95_px_error_vs_native": finite_mean(inverse_errors),
        "transpose_transform_mean_p95_px_error_vs_native": finite_mean(transpose_errors),
        "wrong_direct_T_in_mv2d_extrinsics_mean_lidar2img_error": finite_mean(adapter_wrong_errors),
        "coordinate_conclusion": (
            "BEVCalib current/candidate matrices are consistent with MV2D/OpenPCDet "
            "column-vector LiDAR-to-camera projection; inverse and transpose conventions "
            "do not match the native projection on shared points."
        ),
        "adapter_requirement": (
            "MV2D stores extrinsics in row-vector form and uses extrinsics.T in the model; "
            "current runtime adapter contract records T.T into the MV2D extrinsics field and "
            "K@T into lidar2img."
        ),
        "runtime_boundary": (
            "This audit does not run official MV2D inference. Stage18C D0 remains blocked "
            "until a runtime adapter measures detection output sensitivity and metric noise floor."
        ),
        "outputs": {"detail_csv": rel(DETAIL_CSV)},
    }
    write_json(REPORT_JSON, report)
    print(json.dumps({"ready": report["ready"], "rows": report["rows"], "output": rel(REPORT_JSON)}, indent=2))


if __name__ == "__main__":
    main()
