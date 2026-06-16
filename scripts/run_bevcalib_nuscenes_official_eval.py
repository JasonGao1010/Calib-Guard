#!/usr/bin/env python3
"""Run BEVCalib nuScenes evaluation with an auditable JSON report.

This follows the upstream BEVCalib nuScenes inference protocol:
v1.0-trainval, deterministic 80/20 random split with seed 114514,
CAM_FRONT/LIDAR_TOP pairs, 20 degree and 1.5 m perturbation by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
BEVCALIB_ROOT = ROOT / "external" / "BEVCalib"
BEVCALIB_NUSCENES_DIR = BEVCALIB_ROOT / "nuscenes-bev-calib"
DEFAULT_CKPT = DATA_ROOT / "BEVCalib" / "ckpts" / "nuscenes.pth"
DEFAULT_OUTPUT = ROOT / "outputs" / "bevcalib_nuscenes_official_eval.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run BEVCalib nuScenes official-style evaluation")
    parser.add_argument("--dataset-root", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--angle-range-deg", type=float, default=20.0)
    parser.add_argument("--trans-range", type=float, default=1.5)
    parser.add_argument("--split-seed", type=int, default=114514)
    parser.add_argument("--perturb-seed", type=int, default=20260606)
    parser.add_argument(
        "--no-perturb-seed",
        action="store_true",
        help="Do not fix numpy/torch perturbation seeds, matching the released upstream inference script more closely.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crop_and_resize(item: Any, size: tuple[int, int], intrinsics: np.ndarray, crop: bool = True) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.cvtColor(np.array(item), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    if crop:
        mid_width = w // 2
        start_x = (w - mid_width) // 2
        cropped = img[:, start_x : start_x + mid_width]
        resized = cv2.resize(cropped, size)
        new_cx = intrinsics[0, 2] - start_x
        scale_x = size[0] / mid_width
    else:
        resized = cv2.resize(img, size)
        new_cx = intrinsics[0, 2]
        scale_x = size[0] / w
    scale_y = size[1] / h
    new_intrinsics = np.array(
        [
            [intrinsics[0, 0] * scale_x, 0, new_cx * scale_x],
            [0, intrinsics[1, 1] * scale_y, intrinsics[1, 2] * scale_y],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    return resized, new_intrinsics


def collate_fn(batch: list[Any]) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[Any], list[np.ndarray]]:
    target_size = (704, 256)
    processed = [crop_and_resize(item[0], target_size, item[3]) for item in batch]
    imgs = [item[0] for item in processed]
    intrinsics = [item[1] for item in processed]
    gt_t_to_camera = [item[2] for item in batch]

    max_num_points = max(item[1].shape[0] for item in batch)
    pcs = []
    masks = []
    for item in batch:
        pc = item[1]
        masks.append(np.concatenate([np.ones(pc.shape[0]), np.zeros(max_num_points - pc.shape[0])], axis=0))
        if pc.shape[0] < max_num_points:
            pc = np.concatenate([pc, np.full((max_num_points - pc.shape[0], pc.shape[1]), 999999)], axis=0)
        pcs.append(pc)
    return imgs, pcs, np.asarray(masks, dtype=np.float32), gt_t_to_camera, intrinsics


def rotation_matrix_to_euler_xyz(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sy = torch.sqrt(matrix[:, 0, 0] ** 2 + matrix[:, 1, 0] ** 2)
    singular = sy < 1e-6
    roll = torch.where(
        ~singular,
        torch.atan2(matrix[:, 2, 1], matrix[:, 2, 2]),
        torch.atan2(-matrix[:, 1, 2], matrix[:, 1, 1]),
    )
    pitch = torch.atan2(-matrix[:, 2, 0], sy)
    yaw = torch.where(
        ~singular,
        torch.atan2(matrix[:, 1, 0], matrix[:, 0, 0]),
        torch.zeros_like(roll),
    )
    return roll * 180.0 / torch.pi, pitch * 180.0 / torch.pi, yaw * 180.0 / torch.pi


def mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def vector_mean_std(values: list[list[float]]) -> dict[str, list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": np.mean(arr, axis=0).tolist(), "std": np.std(arr, axis=0).tolist()}


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(BEVCALIB_ROOT))
    sys.path.insert(0, str(BEVCALIB_NUSCENES_DIR))
    from core.bev_calib import BEVCalib
    from core.tools import generate_single_perturbation_from_T
    from nuscenes_dataset import NuscenesDataset

    if not args.no_perturb_seed:
        np.random.seed(args.perturb_seed)
        torch.manual_seed(args.perturb_seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = NuscenesDataset(str(args.dataset_root), version="v1.0-trainval")
    generator = torch.Generator().manual_seed(args.split_seed)
    train_size = int(0.8 * len(dataset))
    _, val_dataset = random_split(dataset, [train_size, len(dataset) - train_size], generator=generator)

    eval_indices = list(range(len(val_dataset)))
    if args.start_index:
        eval_indices = eval_indices[args.start_index :]
    if args.max_samples is not None:
        eval_indices = eval_indices[: args.max_samples]
    eval_dataset = Subset(val_dataset, eval_indices)

    loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    model = BEVCalib(deformable=False, bev_encoder=True).to(device)
    checkpoint = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    losses: dict[str, list[float]] = {
        "total_loss": [],
        "translation_loss": [],
        "rotation_loss": [],
        "quat_norm_loss": [],
        "PC_reproj_loss": [],
    }
    final_translation_abs_xyz: list[list[float]] = []
    final_rotation_abs_rpy_deg: list[list[float]] = []
    final_translation_abs_scalar: list[float] = []
    final_translation_l2_m: list[float] = []
    final_rotation_abs_scalar_deg: list[float] = []
    final_rotation_l2_deg: list[float] = []
    init_translation_magnitudes: list[float] = []
    init_rotation_degrees: list[float] = []
    failures: list[str] = []

    started = time.time()
    rows = 0
    with torch.no_grad():
        for batch_idx, (imgs, pcs, masks, gt_t_to_camera, intrinsics) in enumerate(loader):
            try:
                gt_np = np.asarray(gt_t_to_camera, dtype=np.float32)
                init_np, init_angle_deg, init_trans_m = generate_single_perturbation_from_T(
                    gt_np,
                    angle_range_deg=args.angle_range_deg,
                    trans_range=args.trans_range,
                )
                image_tensor = torch.from_numpy(np.asarray(imgs)).permute(0, 3, 1, 2).float().to(device)
                pc_tensor = torch.from_numpy(np.asarray(pcs)[:, :, :3]).float().to(device)
                gt_tensor = torch.from_numpy(gt_np).float().to(device)
                init_tensor = torch.from_numpy(init_np.astype(np.float32)).float().to(device)
                post_cam2ego = torch.eye(4).unsqueeze(0).repeat(gt_tensor.shape[0], 1, 1).float().to(device)
                intrinsic_tensor = torch.from_numpy(np.asarray(intrinsics, dtype=np.float32)).float().to(device)
                mask_tensor = torch.from_numpy(masks).float().to(device)

                pred_t, _, loss = model(
                    image_tensor,
                    pc_tensor,
                    gt_tensor,
                    init_tensor,
                    post_cam2ego,
                    intrinsic_tensor,
                    masks=mask_tensor,
                    out_init_loss=False,
                )
                for key in losses:
                    losses[key].append(float(loss[key].detach().cpu()))

                trans_abs = torch.abs(pred_t[:, :3, 3] - gt_tensor[:, :3, 3]).detach().cpu().numpy()
                rot_abs = torch.abs(
                    torch.stack(
                        rotation_matrix_to_euler_xyz(pred_t[:, :3, :3] @ gt_tensor[:, :3, :3].transpose(-2, -1)),
                        dim=1,
                    )
                ).detach().cpu().numpy()
                final_translation_abs_xyz.extend(trans_abs.tolist())
                final_rotation_abs_rpy_deg.extend(rot_abs.tolist())
                final_translation_abs_scalar.extend(np.mean(trans_abs, axis=1).tolist())
                final_translation_l2_m.extend(np.linalg.norm(trans_abs, axis=1).tolist())
                final_rotation_abs_scalar_deg.extend(np.mean(rot_abs, axis=1).tolist())
                final_rotation_l2_deg.extend(np.linalg.norm(rot_abs, axis=1).tolist())

                init_translation = np.abs(init_np[:, :3, 3] - gt_np[:, :3, 3])
                init_translation_magnitudes.extend(np.linalg.norm(init_translation, axis=1).tolist())
                init_rotation_degrees.extend(np.asarray(init_angle_deg, dtype=np.float64).reshape(-1).tolist())
                rows += gt_np.shape[0]
            except Exception as exc:  # noqa: BLE001
                failures.append(f"batch {batch_idx}: {type(exc).__name__}: {exc}")
                break

            if batch_idx == 0 or (batch_idx + 1) % 100 == 0:
                print(json.dumps({"batch": batch_idx + 1, "rows": rows, "elapsed_sec": round(time.time() - started, 2)}))

    report: dict[str, Any] = {
        "schema_version": "calibguard.bevcalib_nuscenes_official_eval.v1",
        "ready": rows > 0 and not failures and rows == len(eval_dataset),
        "claim_boundary": "bevcalib_upstream_nuscenes_official_style_eval_not_bridge_candidate_generation",
        "protocol": {
            "source": "external/BEVCalib README nuScenes evaluation command and inference_nuscenes.py split",
            "dataset": "nuScenes",
            "version": "v1.0-trainval",
            "camera": "CAM_FRONT",
            "lidar": "LIDAR_TOP",
            "split": "random_split_80_20",
            "split_seed": args.split_seed,
            "perturb_seed": None if args.no_perturb_seed else args.perturb_seed,
            "perturb_seed_fixed": not args.no_perturb_seed,
            "angle_range_deg": args.angle_range_deg,
            "trans_range_m": args.trans_range,
            "batch_size": args.batch_size,
            "max_samples": args.max_samples,
            "start_index": args.start_index,
        },
        "paths": {
            "dataset_root": str(args.dataset_root),
            "checkpoint": str(args.ckpt_path),
            "checkpoint_sha256": sha256(args.ckpt_path),
            "bevcalib_commit": None,
        },
        "counts": {
            "dataset_len": len(dataset),
            "train_split_len": train_size,
            "val_split_len": len(val_dataset),
            "eval_len": len(eval_dataset),
            "rows_evaluated": rows,
        },
        "runtime": {
            "device": str(device),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "elapsed_sec": time.time() - started,
        },
        "losses": {key: mean_std(value) for key, value in losses.items() if value},
        "errors": {
            "translation_abs_mean_xyz_m": vector_mean_std(final_translation_abs_xyz),
            "rotation_abs_mean_rpy_deg": vector_mean_std(final_rotation_abs_rpy_deg),
            "translation_abs_scalar_m": mean_std(final_translation_abs_scalar),
            "translation_l2_m": mean_std(final_translation_l2_m),
            "rotation_abs_scalar_deg": mean_std(final_rotation_abs_scalar_deg),
            "rotation_l2_deg": mean_std(final_rotation_l2_deg),
        },
        "initial_perturbation": {
            "translation_magnitude_m": mean_std(init_translation_magnitudes),
            "rotation_angle_deg": mean_std(init_rotation_degrees),
        },
        "failures": failures,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": report["ready"], "rows": rows, "failures": failures, "output": str(args.output)}, indent=2))
    if failures or rows == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
