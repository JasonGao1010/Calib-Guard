# Task Definition

## Decision

An upstream calibration backend has returned one candidate transform for an official nuScenes sample. Before writeback, the policy chooses:

- `keep_current`: retain `T_current`;
- `write_candidate`: replace it with `T_candidate`.

Both matrices map reference-LiDAR coordinates to the selected camera coordinates at the image timestamp. The calibration computation has already occurred, so this task makes no claim about saving backend computation.

For I2PNet, the first output matrix is an artificial initialization and is not the deployed current transform. `T_current` comes from the matching natural OpenPCDet information row; the second output matrix is the candidate; the third is an offline reference that must agree with the corresponding natural reference.

## Applied input

The policy receives the current and candidate transforms, the associated current image and reference-LiDAR point cloud, camera intrinsics, official sensor-record identities and timestamps, and optional confidence genuinely produced with the candidate. One manifest contains one candidate per sample.

## Offline target

One frozen multimodal detector processes paired inputs under `T_current` and `T_candidate`. Replay preparation updates both `sensor2ego` and `sensor2lidar` consistently for the selected camera. An arm-specific token binds every prediction to the exact action and transform.

A predeclared detector-specific sample score `Q` produces:

```text
raw_effect = Q(candidate replay, ground truth) - Q(current replay, ground truth)
```

A predeclared margin `m` defines the practical target:

```text
practical_effect = 0          when abs(raw_effect) <= m
practical_effect = raw_effect otherwise
```

The policy learns practical effect from pre-writeback evidence. Candidate replay output, ground truth, effects, labels, and confirmation outcomes are offline-only and never enter `apply`.
