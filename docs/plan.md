# Experimental Plan

1. Build a backend-indexed sample manifest from official nuScenes sample, scene, and sample-data records. Record the sample-manifest hash, sensor-record tokens, and microsecond timestamps.
2. Declare the complete scene population and create one train/development/confirmation split before outcome construction. Carry the split-manifest hash through every downstream artifact.
3. Parse one candidate per sample. For I2PNet, exclude the artificial initialization, derive natural `T_current` from the matching OpenPCDet row, retain the second matrix as `T_candidate`, and require the offline reference to agree with the natural reference.
4. Validate on real nuScenes data that normalized transforms and patched OpenPCDet information rows produce the expected projections through the actual loader.
5. Prepare annotation-free current and candidate replay inputs. Update `sensor2ego` and `sensor2lidar` consistently, run the same multimodal detector on both arms, and bind native predictions through arm-specific replay tokens and one paired `run_id`.
6. On one training or development split, run both arms twice under distinct paired run IDs. Use repeated paired-effect variation and practical relevance to predeclare the effect margin.
7. Construct detector-specific paired effects with one fixed quality protocol. Extract the fixed legal evidence schema separately from current raw observations.
8. Fit candidate-pair regressors on training scenes. Select one model and one write threshold on development scenes, then save the frozen artifact.
9. Prepare confirmation evidence and run `apply` before constructing or inspecting confirmation effects. Preserve the recorded decisions.
10. Construct confirmation effects, then run `confirm` with the same evidence. Recompute the frozen decisions, require exact agreement, and report scene-level uncertainty.
11. Run formal dataset-level evaluation for selected confirmation transforms. Evaluate another detector, backend, or dataset before making the corresponding transfer claim.

The repository implements the method contracts and local execution path. External data, calibration backends, detector assets, real replays, formal metrics, and confirmation evidence are not included.
