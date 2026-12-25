"""Coordinate transforms and projection for the writeback protocol.

Every transform is a column-vector LiDAR-to-camera SE(3) matrix:

    point_camera = T_lidar_to_camera @ point_lidar
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


MATRIX_CONVENTION = "column_vector_lidar_to_camera"
TRANSFORM_SEMANTICS = "reference_lidar_to_camera_at_image_time"


def transform_sha256(value: Any) -> str:
    """Hash a validated transform together with its declared semantics."""
    matrix = as_se3(value).astype("<f8", copy=False)
    payload = f"{MATRIX_CONVENTION}\n{TRANSFORM_SEMANTICS}\n".encode() + matrix.tobytes(
        order="C"
    )
    return hashlib.sha256(payload).hexdigest()


def as_se3(value: Any, *, name: str = "transform") -> np.ndarray:
    """Return a validated floating-point SE(3) matrix."""
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains a non-finite value")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7):
        raise ValueError(f"{name} has an invalid homogeneous bottom row")

    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if not math.isclose(determinant, 1.0, abs_tol=1e-5):
        raise ValueError(f"{name} rotation determinant is not +1")
    return matrix.copy()


def invert(transform: Any) -> np.ndarray:
    """Invert an SE(3) transform without a generic matrix inverse."""
    matrix = as_se3(transform)
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def relative_update(current: Any, candidate: Any) -> np.ndarray:
    """Map coordinates in the current camera frame to the candidate frame."""
    return as_se3(candidate, name="T_candidate") @ invert(
        as_se3(current, name="T_current")
    )


def update_magnitude(current: Any, candidate: Any) -> tuple[float, float]:
    """Return candidate rotation in degrees and translation in metres."""
    update = relative_update(current, candidate)
    cosine = float(np.clip((np.trace(update[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
    rotation_deg = math.degrees(math.acos(cosine))
    translation_m = float(np.linalg.norm(update[:3, 3]))
    return rotation_deg, translation_m


def openpcdet_lidar_to_camera(camera_info: dict[str, Any]) -> np.ndarray:
    """Convert OpenPCDet camera-to-LiDAR fields to LiDAR-to-camera SE(3)."""
    rotation = np.asarray(camera_info["sensor2lidar_rotation"], dtype=np.float64)
    translation = np.asarray(
        camera_info["sensor2lidar_translation"], dtype=np.float64
    ).reshape(3)
    if rotation.shape != (3, 3):
        raise ValueError(f"sensor2lidar_rotation must be 3x3, got {rotation.shape}")
    camera_to_lidar = np.eye(4, dtype=np.float64)
    camera_to_lidar[:3, :3] = rotation
    camera_to_lidar[:3, 3] = translation
    return invert(camera_to_lidar)


def openpcdet_camera_to_ego(camera_info: dict[str, Any]) -> np.ndarray:
    quaternion = np.asarray(camera_info["sensor2ego_rotation"], dtype=np.float64)
    translation = np.asarray(
        camera_info["sensor2ego_translation"], dtype=np.float64
    ).reshape(3)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("sensor2ego_rotation must be a finite wxyz quaternion")
    norm = float(np.linalg.norm(quaternion))
    if not math.isclose(norm, 1.0, abs_tol=1e-6):
        raise ValueError("sensor2ego_rotation quaternion must have unit norm")
    # SciPy stores quaternions as xyzw; nuScenes stores them as wxyz.
    xyzw = quaternion[[1, 2, 3, 0]]
    camera_to_ego = np.eye(4, dtype=np.float64)
    camera_to_ego[:3, :3] = Rotation.from_quat(xyzw).as_matrix()
    camera_to_ego[:3, 3] = translation
    return as_se3(camera_to_ego, name="camera_to_ego")


def _wxyz(rotation: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rotation).as_quat()
    wxyz = xyzw[[3, 0, 1, 2]]
    # q and -q encode the same rotation; fixing the sign makes output stable.
    return -wxyz if wxyz[0] < 0.0 else wxyz


def patch_openpcdet_camera(
    info: dict[str, Any],
    lidar_to_camera: Any,
    *,
    camera: str,
) -> dict[str, Any]:
    """Copy an info row and replace one camera extrinsic."""
    requested = as_se3(lidar_to_camera, name="lidar_to_camera")
    patched = copy.deepcopy(info)
    if camera not in patched.get("cams", {}):
        raise KeyError(f"camera {camera!r} is absent from OpenPCDet info")

    camera_info = patched["cams"][camera]
    current = openpcdet_lidar_to_camera(camera_info)
    current_camera_to_ego = openpcdet_camera_to_ego(camera_info)

    # Keep camera-to-ego and camera-to-reference-LiDAR fields consistent.
    candidate_camera_to_ego = current_camera_to_ego @ current @ invert(requested)
    camera_info["sensor2ego_rotation"] = _wxyz(candidate_camera_to_ego[:3, :3])
    camera_info["sensor2ego_translation"] = candidate_camera_to_ego[:3, 3]

    camera_to_lidar = invert(requested)
    camera_info["sensor2lidar_rotation"] = camera_to_lidar[:3, :3]
    camera_info["sensor2lidar_translation"] = camera_to_lidar[:3, 3]

    recovered = openpcdet_lidar_to_camera(camera_info)
    if not np.allclose(recovered, requested, atol=1e-7):
        raise RuntimeError("OpenPCDet extrinsic conversion failed its round trip")
    return patched


@dataclass(frozen=True)
class Projection:
    """Visible LiDAR point identities and their image coordinates."""

    indices: np.ndarray
    pixels: np.ndarray
    depths: np.ndarray


def project_points(
    points: Any,
    lidar_to_camera: Any,
    intrinsic: Any,
    image_size: tuple[int, int],
    *,
    min_depth: float = 1e-3,
) -> Projection:
    """Project visible LiDAR points into an image without changing point identity."""
    if not np.isfinite(min_depth) or min_depth < 0:
        raise ValueError("min_depth must be finite and nonnegative")
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError(f"points must have shape (N, >=3), got {xyz.shape}")
    xyz = xyz[:, :3]
    transform = as_se3(lidar_to_camera)
    # Keep indices in the original cloud even when sensor slots contain NaN or infinity.
    source = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    camera_points = xyz[source] @ transform[:3, :3].T + transform[:3, 3]

    height, width = image_size
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image size: {image_size}")
    calibration = np.asarray(intrinsic, dtype=np.float64)
    if calibration.shape != (3, 3) or not np.isfinite(calibration).all():
        raise ValueError("intrinsic must be a finite 3x3 matrix")
    if not np.allclose(calibration[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("intrinsic must use the normalized pinhole convention")
    if calibration[0, 0] <= 0.0 or calibration[1, 1] <= 0.0:
        raise ValueError("intrinsic focal lengths must be positive")

    finite = np.isfinite(camera_points).all(axis=1)
    in_front = camera_points[:, 2] > min_depth
    eligible = finite & in_front
    eligible_indices = np.flatnonzero(eligible)
    if not len(eligible_indices):
        return Projection(
            indices=np.empty(0, dtype=np.int64),
            pixels=np.empty((0, 2), dtype=np.float64),
            depths=np.empty(0, dtype=np.float64),
        )

    visible_camera = camera_points[eligible_indices]
    homogeneous = visible_camera @ calibration.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    inside = (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    return Projection(
        indices=source[eligible_indices[inside]],
        pixels=pixels[inside],
        depths=visible_camera[inside, 2],
    )
