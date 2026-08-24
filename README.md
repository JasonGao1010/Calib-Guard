# Camera–LiDAR Calib v2

Camera–LiDAR Calib v2 studies one decision made after a calibration backend has produced a candidate transform and before that transform is written to a perception system:

```text
keep_current    retain the deployed transform
write_candidate replace it with the candidate transform
```

The policy compares the two transforms using proposal-time geometry and the current image and point cloud. Paired detector replays provide a detector-specific offline target for training and evaluation. Reference calibration, annotations, candidate-arm detector output, paired effects, and confirmation outcomes never enter policy application.

This task is distinct from Camera–LiDAR Calib v1. Version 1 decides whether calibration should be triggered; version 2 assumes calibration has already run and decides whether its candidate should be written back.

Status: this repository is a method implementation and experiment scaffold. It includes no fitted policy, empirical result, deployment-safety claim, formal nuScenes improvement, or cross-detector generalization claim.

## Method

For each sample, the repository represents exactly one candidate update. It then:

1. binds the candidate to an official nuScenes sample, camera, backend, sensor records, timestamps, and one frozen scene split;
2. obtains the deployed `T_current` from the matching OpenPCDet information record and keeps the backend proposal as `T_candidate`;
3. compares the transforms through update magnitude, projected-point visibility, image-edge agreement, and local depth coherence;
4. replays one frozen multimodal detector on paired inputs that differ in the selected camera transform;
5. maps paired effects inside a predeclared practical margin to zero;
6. fits small effect regressors on training scenes and fixes one model and write threshold on development scenes;
7. applies the frozen policy to label-free confirmation evidence, then evaluates the recorded decisions against separately constructed confirmation effects.

The paired sample score is a development proxy, not a formal nuScenes metric or a universal measure of calibration quality. Formal dataset evaluation remains a separate experiment.

| Available to the applied policy | Offline supervision only |
|---|---|
| Current image and reference-LiDAR point cloud | Ground-truth boxes and classes |
| Current and candidate transforms | Reference calibration |
| Projections under both transforms | Detector output from the candidate replay |
| Genuine proposal-time backend confidence | Raw effect, practical effect, and effect label |

The exact boundary is in [docs/bound.md](docs/bound.md).

## Repository layout

```text
README.md       Problem, method, data contracts, and commands
AGENTS.md       Scientific and implementation rules for contributors
requirements.txt
scripts/
  data.py       Candidate records, strict JSONL I/O, and frozen scene splits
  geometry.py   SE(3), OpenPCDet transforms, hashing, and projection
  candidate.py  Canonical and I2PNet candidate adapters
  effect.py     Replay preparation, prediction adaptation, noise, and effects
  evidence.py   Legal pre-writeback evidence extraction
  decide.py     Separate fit, label-free apply, and confirmation commands
tests/
  test_protocol.py
docs/
  task.md       Decision and offline target
  bound.md      Applied and offline information boundary
  plan.md       Experimental sequence
  claim.md      Current claim boundary
```

Generated manifests, replay inputs, predictions, effects, models, and reports belong under `out/`, which is ignored by Git.

## Coordinate and identity contract

Every candidate matrix is a column-vector transform satisfying

```text
point_camera = T_reference_lidar_to_camera @ point_reference_lidar
```

The required transform semantics are:

```text
reference_lidar_to_camera_at_image_time
```

This detail matters for nuScenes. OpenPCDet's `sensor2lidar_rotation` and `sensor2lidar_translation` encode the effective camera-to-reference-LiDAR transform after composing sensor and ego poses across timestamps, as shown in its official [nuScenes information builder](https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/datasets/nuscenes/nuscenes_utils.py). A backend that outputs only a static sensor-to-sensor extrinsic must compose it with the relevant ego motion before using this adapter.

Replay preparation updates both representations used by the selected camera record. It writes the inverse candidate transform to `sensor2lidar_rotation` and `sensor2lidar_translation`, and updates `sensor2ego_rotation` and `sensor2ego_translation` so the camera-to-ego and camera-to-reference-LiDAR fields remain mutually consistent. Other cameras are preserved.

The repository validates SE(3) structure, declared matrix direction, internal OpenPCDet round trips, and explicit sample-identity fields. A real nuScenes info-to-loader projection-equivalence check is still required before scientific use.

## Data contracts

### Scene universe

Create the split once from the complete, predeclared scene population rather than from one backend's candidate coverage:

```json
{"scene_id": "scene-001"}
```

The resulting split-manifest hash is carried through candidates, evidence, effects, policies, and decisions. Later candidate pools reuse the same manifest; undeclared scenes are rejected.

### nuScenes sample manifest

`loader_samples.jsonl` binds every backend index to official nuScenes identities and microsecond timestamps:

```json
{
  "backend_index": 0,
  "sample_token": "sample-001",
  "scene_id": "scene-001",
  "camera": "CAM_FRONT",
  "lidar_sample_data_token": "lidar-sd-001",
  "camera_sample_data_token": "camera-sd-001",
  "point_timestamp_us": 1710000000000000,
  "image_timestamp_us": 1710000000040000
}
```

These values must come from the corresponding official nuScenes `sample`, `scene`, and `sample_data` records. The adapter hashes the complete manifest and carries that hash in every normalized candidate. It checks each selected OpenPCDet row against the sample token, camera sample-data token, and point and image timestamps. A later raw-observation row must match the candidate's manifest hash, both sensor-record tokens, and both timestamps.

### Candidate

After normalization and split assignment, a candidate row contains:

```json
{
  "candidate_id": "sample-001:CAM_FRONT:I2PNet:0",
  "sample_token": "sample-001",
  "scene_id": "scene-001",
  "camera": "CAM_FRONT",
  "backend": "I2PNet",
  "split": "train",
  "split_manifest_sha256": "<sha256>",
  "sample_manifest_sha256": "<sha256>",
  "lidar_sample_data_token": "lidar-sd-001",
  "camera_sample_data_token": "camera-sd-001",
  "point_timestamp_us": 1710000000000000,
  "image_timestamp_us": 1710000000040000,
  "matrix_convention": "column_vector_lidar_to_camera",
  "transform_semantics": "reference_lidar_to_camera_at_image_time",
  "T_current": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
  "T_candidate": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
}
```

An unsplit canonical input omits `split` and `split_manifest_sha256`; the normalizer adds them. `T_reference_offline` may be present for offline validation, but `Candidate.online()` removes it and free-form metadata before evidence extraction. One manifest may contain only one candidate per `sample_token`; alternative backends or camera updates require separate manifests until a joint-update schema exists.

For I2PNet text output, each row contains an index and three matrices. The first matrix is the artificial initialization used by the backend experiment and is not treated as the deployed transform. `T_current` is reconstructed from the matching natural OpenPCDet record supplied through `--info`; the second matrix is `T_candidate`; the third is an offline reference and must agree with the corresponding natural reference after conversion. The selected prediction section and sample manifest must contain exactly the same index set.

### Raw observation

Evidence extraction uses the same official sensor identities and timestamps:

```json
{
  "sample_token": "sample-001",
  "camera": "CAM_FRONT",
  "sample_manifest_sha256": "<sha256>",
  "lidar_sample_data_token": "lidar-sd-001",
  "camera_sample_data_token": "camera-sd-001",
  "point_timestamp_us": 1710000000000000,
  "image_timestamp_us": 1710000000040000,
  "image_path": "images/sample-001.jpg",
  "point_path": "lidar/sample-001.bin",
  "point_width": 5,
  "point_frame": "reference_lidar",
  "intrinsic_size": [1600, 900],
  "intrinsic": [[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]]
}
```

Relative paths are resolved from the observation-manifest directory. Empty or non-finite point clouds, malformed intrinsics, image-size mismatches, or identity and timestamp disagreements fail closed.

### Detector predictions and ground truth

`effect.py prepare` assigns an arm-specific `replay_token` to every current and candidate input. OpenPCDet propagates this value as native `metadata.token`; `effect.py adapt` requires the exact expected token set and records the action, transform hash, detector config and checkpoint hashes, class map, box frame, and paired `run_id`.

Prepared replay information files are for inference only: their top-level `token` is replaced by the arm-specific replay token. Do not pass those tokens directly to OpenPCDet's official nuScenes evaluator, which expects the original nuScenes sample token. A formal dataset evaluation must use the preserved `sample_token` through a separate evaluation path.

Native prediction pickles use `boxes_lidar`, `name`, `score`, and `metadata.token`. Canonical prediction JSONL uses `boxes`, `names`, and `scores` with the recorded identity fields. Only trusted pickle and joblib files should be loaded.

Ground-truth JSONL is split-specific:

```json
{
  "sample_token": "sample-001",
  "class_map_id": "nuscenes-detection-10",
  "box_frame": "reference_lidar",
  "gt_boxes": [[0, 0, 0, 4, 2, 2, 0]],
  "gt_names": ["car"]
}
```

The implemented sample proxy filters predictions by a fixed score threshold, performs class-constrained optimal center matching within `max_distance`, gives each match credit `1 - distance / max_distance`, subtracts a fixed false-positive penalty, and normalizes by the ground-truth count. It is intentionally separate from formal nuScenes evaluation.

## Workflow

Install local dependencies:

```bash
python -m pip install -r requirements.txt
```

### 1. Normalize candidates and freeze the scene split

For I2PNet output:

```bash
python scripts/candidate.py i2pnet \
  --prediction prediction.txt \
  --samples loader_samples.jsonl \
  --info nuscenes_infos.pkl \
  --section 0 \
  --input-convention column_vector_lidar_to_camera \
  --transform-semantics reference_lidar_to_camera_at_image_time \
  --scene-universe scenes.jsonl \
  --split-manifest out/scene_split.json \
  --create-split-manifest \
  --output out/candidates.jsonl
```

For an already canonical candidate file, use `candidate.py normalize` instead. When reusing an existing split, omit `--create-split-manifest` and `--scene-universe`.

### 2. Prepare paired detector inputs

The detector must be multimodal and must actually consume the selected camera extrinsic.

```bash
python scripts/effect.py prepare \
  --candidates out/candidates.jsonl \
  --info nuscenes_infos.pkl \
  --split train development \
  --current-out out/train_dev_current.pkl \
  --candidate-out out/train_dev_candidate.pkl
```

Run the same frozen detector on both files, then adapt the native outputs with one shared paired-run identity:

```bash
python scripts/effect.py adapt \
  --candidates out/candidates.jsonl \
  --prediction detector_current.pkl \
  --action keep_current \
  --detector-id multimodal-detector \
  --detector-config detector.yaml \
  --detector-checkpoint detector.pth \
  --class-map-id nuscenes-detection-10 \
  --box-frame reference_lidar \
  --run-id train-dev-main \
  --split train development \
  --output out/train_dev_current.jsonl

python scripts/effect.py adapt \
  --candidates out/candidates.jsonl \
  --prediction detector_candidate.pkl \
  --action write_candidate \
  --detector-id multimodal-detector \
  --detector-config detector.yaml \
  --detector-checkpoint detector.pth \
  --class-map-id nuscenes-detection-10 \
  --box-frame reference_lidar \
  --run-id train-dev-main \
  --split train development \
  --output out/train_dev_candidate.jsonl
```

### 3. Fix the practical margin

Prepare a training-only replay pair, run both arms twice, and adapt the four native outputs. The current and candidate arms within repeat A share one `run_id`; repeat B uses a second `run_id`. Then compare repeated paired effects:

```bash
python scripts/effect.py noise \
  --candidates out/candidates.jsonl \
  --current-a out/train_current_a.jsonl \
  --candidate-a out/train_candidate_a.jsonl \
  --current-b out/train_current_b.jsonl \
  --candidate-b out/train_candidate_b.jsonl \
  --ground-truth train_ground_truth.jsonl \
  --split train \
  --output out/noise.json
```

Combine the measured paired-effect variation with practical relevance to predeclare the margin. The noise summary is diagnostic evidence, not an automatically selected margin.

### 4. Construct training and development tables

```bash
python scripts/effect.py label \
  --candidates out/candidates.jsonl \
  --current-pred out/train_dev_current.jsonl \
  --candidate-pred out/train_dev_candidate.jsonl \
  --ground-truth train_dev_ground_truth.jsonl \
  --margin 0.02 \
  --split train development \
  --output out/train_dev_effects.jsonl

python scripts/evidence.py \
  --candidates out/candidates.jsonl \
  --observations raw_observations.jsonl \
  --split train development \
  --output out/train_dev_evidence.jsonl \
  --schema-output out/feature_schema.json
```

The margin above is an example, not a result or recommendation.

### 5. Fit and freeze the policy

```bash
python scripts/decide.py fit \
  --evidence out/train_dev_evidence.jsonl \
  --effects out/train_dev_effects.jsonl \
  --model out/policy.joblib \
  --report out/development_report.json
```

The implementation fits Ridge and histogram gradient-boosting effect regressors on training scenes, selects the model and threshold on development scenes using practical effect, and records fixed comparison baselines. It does not use confirmation rows.

### 6. Apply before constructing confirmation effects

First prepare and run the paired confirmation replay and adapt both native outputs with one confirmation `run_id`. Generate legal confirmation evidence separately:

```bash
python scripts/effect.py prepare \
  --candidates out/candidates.jsonl \
  --info nuscenes_infos.pkl \
  --split confirmation \
  --current-out out/confirmation_current_info.pkl \
  --candidate-out out/confirmation_candidate_info.pkl

python scripts/effect.py adapt \
  --candidates out/candidates.jsonl \
  --prediction confirmation_current_predictions.pkl \
  --action keep_current \
  --detector-id multimodal-detector \
  --detector-config detector.yaml \
  --detector-checkpoint detector.pth \
  --class-map-id nuscenes-detection-10 \
  --box-frame reference_lidar \
  --run-id confirmation-main \
  --split confirmation \
  --output out/confirmation_current.jsonl

python scripts/effect.py adapt \
  --candidates out/candidates.jsonl \
  --prediction confirmation_candidate_predictions.pkl \
  --action write_candidate \
  --detector-id multimodal-detector \
  --detector-config detector.yaml \
  --detector-checkpoint detector.pth \
  --class-map-id nuscenes-detection-10 \
  --box-frame reference_lidar \
  --run-id confirmation-main \
  --split confirmation \
  --output out/confirmation_candidate.jsonl

python scripts/evidence.py \
  --candidates out/candidates.jsonl \
  --observations raw_observations.jsonl \
  --split confirmation \
  --output out/confirmation_evidence.jsonl \
  --schema-output out/confirmation_feature_schema.json
```

Apply the frozen model before constructing or inspecting confirmation effects:

```bash
python scripts/decide.py apply \
  --model out/policy.joblib \
  --evidence out/confirmation_evidence.jsonl \
  --decisions out/confirmation_decisions.jsonl
```

Only afterward construct the confirmation effects and evaluate the recorded decisions:

```bash
python scripts/effect.py label \
  --candidates out/candidates.jsonl \
  --current-pred out/confirmation_current.jsonl \
  --candidate-pred out/confirmation_candidate.jsonl \
  --ground-truth confirmation_ground_truth.jsonl \
  --margin 0.02 \
  --split confirmation \
  --output out/confirmation_effects.jsonl

python scripts/decide.py confirm \
  --model out/policy.joblib \
  --evidence out/confirmation_evidence.jsonl \
  --decisions out/confirmation_decisions.jsonl \
  --effects out/confirmation_effects.jsonl \
  --report out/confirmation_report.json
```

`confirm` recomputes the policy and baseline decisions from the supplied frozen model and confirmation evidence, requires exact agreement with the recorded decisions, and validates effect identity and margin semantics. This structural check does not itself prove that the operator respected the temporal order above.

## Local checks

```bash
pytest -q
ruff check scripts tests
python -m compileall -q scripts tests
```

These checks cover implementation invariants only. External nuScenes assets, calibration backends, detector source trees, configs, checkpoints, real replay execution, formal metrics, and independent real-data coordinate validation are not included.
