"""Compare a composed nuScenes projection with a step-by-step pose chain."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import ijson
import numpy as np
from pyquaternion import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from data import split_scenes  # noqa: E402
from geometry import openpcdet_lidar_to_camera, project_points  # noqa: E402


def rows(path):
    with path.open("rb") as stream:
        yield from ijson.items(stream, "item", use_float=True)


def matrix(record):
    transform = np.eye(4)
    transform[:3, :3] = Quaternion(record["rotation"]).rotation_matrix
    transform[:3, 3] = record["translation"]
    return transform


def check(root, scene_name):
    meta = root / "v1.0-trainval"
    scenes = list(rows(meta / "scene.json"))
    split = split_scenes(s["token"] for s in scenes)
    print("Scene split", dict(Counter(split.values())))
    (scene,) = (s for s in scenes if s["name"] == scene_name)
    token = scene["first_sample_token"]
    (sample,) = (s for s in rows(meta / "sample.json") if s["token"] == token)
    assert sample["scene_token"] == scene["token"]
    channels = {s["token"]: s["channel"] for s in rows(meta / "sensor.json")}
    sensors = {s["token"]: s for s in rows(meta / "calibrated_sensor.json")}
    pair = {}
    for row in rows(meta / "sample_data.json"):
        if row["sample_token"] != token or not row["is_key_frame"]:
            continue
        sensor = sensors[row["calibrated_sensor_token"]]
        channel = channels[sensor["sensor_token"]]
        if channel in ("LIDAR_TOP", "CAM_FRONT"):
            assert channel not in pair
            pair[channel] = (row, sensor)
    laser, ls = pair["LIDAR_TOP"]
    camera, cs = pair["CAM_FRONT"]
    required = {laser["ego_pose_token"], camera["ego_pose_token"]}
    poses = {r["token"]: r for r in rows(meta / "ego_pose.json") if r["token"] in required}
    lp, cp = (poses[s["ego_pose_token"]] for s in (laser, camera))
    cloud = np.fromfile(root / laser["filename"], "<f4").reshape(-1, 5)[:, :3].astype(float)
    k = np.asarray(cs["camera_intrinsic"])
    size = camera["height"], camera["width"]

    # Compose camera-to-reference-LiDAR fields using each sensor's own ego pose.
    relative = np.linalg.solve(matrix(lp) @ matrix(ls), matrix(cp) @ matrix(cs))
    effective = openpcdet_lidar_to_camera(
        {
            "sensor2lidar_rotation": relative[:3, :3],
            "sensor2lidar_translation": relative[:3, 3],
        }
    )
    actual = project_points(cloud, effective, k, size)

    # Independent path: carry each point through sensor, ego and world frames.
    xyz = cloud
    for record in (ls, lp):
        xyz = xyz @ Quaternion(record["rotation"]).rotation_matrix.T + record["translation"]
    for record in (cp, cs):
        xyz = (xyz - record["translation"]) @ Quaternion(record["rotation"]).rotation_matrix
    valid = np.flatnonzero(xyz[:, 2] > 1e-3)
    homogeneous = xyz[valid] @ k.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    visible = ((pixels >= 0) & (pixels < size[::-1])).all(axis=1)
    assert visible.any()
    np.testing.assert_array_equal(actual.indices, valid[visible])
    np.testing.assert_allclose(actual.pixels, pixels[visible], rtol=0, atol=1e-6)
    np.testing.assert_allclose(actual.depths, xyz[valid[visible], 2], rtol=0, atol=1e-8)
    print(f"{scene_name}, first keyframe: {len(cloud)} points, {len(actual.indices)} visible")
    print(f"Camera minus LiDAR time: {camera['timestamp'] - laser['timestamp']} us")
    print(
        f"Maximum absolute coordinate difference: {np.max(np.abs(actual.pixels - pixels[visible])):.3g} px"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scene", default="scene-0001")
    args = parser.parse_args()
    check(args.root, args.scene)
