# Repository Instructions

## Scientific boundary

- Study only the decision made after a calibration backend has produced a candidate and before that candidate is written back.
- Keep exactly two actions: `keep_current` and `write_candidate`.
- Applied decisions may use the current raw observation, `T_current`, `T_candidate`, and genuine proposal-time backend confidence.
- Applied decisions must never use reference calibration, annotations, future frames, candidate-arm detector output, offline effects, effect labels, or confirmation outcomes.
- Treat every paired effect as a detector-specific sample proxy. Do not present it as formal dataset performance or universal calibration quality.

## Data and coordinates

- Join by validated identity, never row position. Preserve candidate, sample, scene, camera, backend, split-manifest hash, sample-manifest hash, sensor-record tokens, timestamps, action, transform, detector, class-map, and box-frame identities wherever the corresponding stage requires them.
- Build the sample manifest from official nuScenes sample, scene, and sample-data records. Candidates and raw observations must agree on its hash, both sensor-record tokens, and timestamps. Matching OpenPCDet rows must agree on the sample token, camera sample-data token, and point and image timestamps.
- Keep one candidate per sample in a manifest. Evaluate competing backends or cameras separately until a joint-update protocol exists.
- Use only column-vector `reference_lidar_to_camera_at_image_time` transforms. A static sensor extrinsic must be composed with timestamped ego motion before entering this repository.
- For I2PNet, exclude the artificial initialization from `T_current`. Obtain `T_current` from the matching OpenPCDet record, use the second matrix as `T_candidate`, and require the offline reference to agree with the corresponding natural reference.
- Create one scene split from the complete declared scene universe. Never recreate it from a backend-specific candidate subset. Carry its hash through all downstream artifacts.
- Build replay inputs from the supported positive OpenPCDet allowlist. Update `sensor2ego` and `sensor2lidar` consistently for the selected camera.

## Replay and decision protocol

- Assign each replay arm a transform-bound `replay_token`, and require native detector output to propagate it through `metadata.token`.
- Use the same non-empty `run_id` for the current and candidate arms in one paired replay. Repeated-noise estimation must compare two paired effects produced under two distinct run IDs.
- Record detector config and checkpoint hashes, class-map identity, box frame, quality parameters, feature configuration, transform hashes, and the practical margin.
- `decide.py fit` must reject confirmation rows. `apply` must remain label-free. `confirm` must recompute decisions from the supplied confirmation evidence and frozen policy, require exact agreement with the recorded decisions, and must not fit a model or select a threshold.
- Use practical effect for fitting, selection, regret, and primary confirmation metrics. Report raw effect only as secondary context.

## Implementation and claims

- Maintain one authoritative implementation in each existing script. Do not add wrappers, migration scripts, parallel entry points, or version-suffixed copies.
- Keep paths command-line supplied or repository-relative. Never add personal absolute paths.
- Keep core comments concise and in English. Explain coordinate meaning, scientific assumptions, information boundaries, and non-obvious invariants.
- Store generated manifests, replay inputs, predictions, effects, models, and reports under `out/`; do not commit them.
- Keep the active tree limited to the current method implementation and its directly supporting documentation and tests.
- Run `pytest -q`, `ruff check scripts tests`, and `python -m compileall -q scripts tests` after code changes.
- Passing local checks establishes only tested implementation invariants. It does not establish real-data correctness, policy utility, safety, novelty, formal metric improvement, or generalization.
