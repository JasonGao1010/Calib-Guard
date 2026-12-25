# A two-timestamp projection on nuScenes

[Overview](README.md) · [Projection test](tests/projection.py) · [Code revision](https://github.com/JasonGao1010/Calib-Guard/tree/6854f802f3f1563e4491b6a597c94a4234d4ee12)

## Scene 0001

The front camera and roof LiDAR record the first keyframe at different timestamps. The check compares two paths for the same measured cloud.

1. Compose the time-dependent camera-to-LiDAR transform, encode it in OpenPCDet fields and project through [geometry.py](scripts/geometry.py).
2. Carry each point through LiDAR, ego, world and camera coordinates one operation at a time. Project using the camera intrinsics.

| Measurement | Result |
| --- | ---: |
| Camera time minus LiDAR time | −36.907 ms |
| Input returns | 34,720 |
| Points inside the image in both paths | 3,364 |
| Point identity disagreements | 0 |
| Maximum absolute pixel-coordinate difference | 3.39 × 10⁻¹¹ px |

Both paths use positive depth above 0.001 m and half-open image boundaries. Numerical agreement checks transform direction, timestamps and point identity.

## Reproduce

Install [requirements.txt](requirements.txt). The check reads `scene.json`, `sample.json`, `sensor.json`, `calibrated_sensor.json`, `sample_data.json` and `ego_pose.json` from `v1.0-trainval/` plus the referenced `samples/LIDAR_TOP/` scan.

```bash
python tests/projection.py "$HOME/Data/nuScenes" --scene scene-0001
```

The same command assigns the 850 official scene tokens using the recorded default seed 20260824. This experiment uses 510 training scenes, 170 development scenes and 170 confirmation scenes. The split is fixed before candidate filtering. The [paired replay guide](docs/reproduction.md#workflow) describes how to assess a fitted policy on those partitions.
