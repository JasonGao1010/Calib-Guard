# Information Boundary

## Applied phase

The applied phase begins after candidate generation and ends before writeback.

Allowed inputs are:

- the current image and reference-LiDAR point cloud;
- official sample, scene, camera, sensor-record, and timestamp identities;
- camera intrinsics and image dimensions;
- `T_current` and `T_candidate` under the declared complete transform semantics;
- projections and alignment statistics computed under either transform;
- genuine proposal-time backend confidence.

Forbidden inputs are:

- reference calibration or controlled-perturbation truth;
- boxes, classes, depth labels, or semantic annotations;
- downstream predictions produced under `T_candidate`;
- raw or practical paired effects and their labels;
- future frames;
- confirmation outcomes or any statistic fitted on them;
- a competing candidate in the current single-candidate task.

## Structural separation

`Candidate.online()` removes the offline reference and free-form metadata while retaining validated sample-identity fields. `evidence.py` accepts online candidates and current raw observations. `decide.py fit` accepts training and development effects but refuses confirmation rows. `apply` accepts only a frozen policy and evidence.

`confirm` receives the frozen policy, the same confirmation evidence, the recorded label-free decisions, and separately constructed confirmation effects. It recomputes policy and baseline decisions, requires exact agreement with the recorded file, checks the policy and split identities, and validates the effect action, transform, margin, and label. It has no fitting or threshold-selection path.

The policy hash identifies the supplied model artifact. Decision recomputation binds that artifact to the supplied evidence and recorded decisions. Neither mechanism proves that an operator respected the required temporal order; confirmation effects must still be constructed or opened only after `apply`.

## Replay boundary

Replay preparation uses a positive allowlist for the supported OpenPCDet nuScenes information schema. For the selected camera, `sensor2ego` and `sensor2lidar` are updated as two consistent representations of the requested transform. Other cameras and raw sensor paths are preserved.

Each arm receives a transform-bound `replay_token`, propagated by OpenPCDet as prediction `metadata.token`. Current and candidate outputs within one pair share a `run_id`; repeated-noise estimation compares paired effects across two distinct run IDs.

Replay information files are inference-only because their top-level token is arm-specific. Formal nuScenes evaluation must use the preserved official `sample_token` through a separate evaluation path.

## Feature lineage

Every feature declares its source objects, availability phase, and transform role, together with flags for ground truth, effects, post-writeback detector output, future frames, and fitted state. A legal applied feature has all prohibited-use flags set to false.
