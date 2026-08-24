# Claim Boundary

## Implemented method contracts

- SE(3) validation with explicit declared matrix convention and transform semantics;
- a nuScenes sample-manifest schema for sample and sensor-record identities, positive microsecond timestamps, and whole-file hashing;
- frozen scene assignment with split-manifest identity;
- one candidate per sample and exact backend-index binding;
- I2PNet artificial-initialization exclusion, OpenPCDet-derived natural `T_current`, and offline-reference agreement checks;
- positive-allowlist OpenPCDet replay construction with consistent `sensor2ego` and `sensor2lidar` updates;
- transform-bound replay tokens, paired run identities, and native prediction adaptation;
- class-constrained optimal center matching under one recorded detector protocol;
- repeated paired-effect variation and separate raw and practical effects;
- fixed pre-writeback projection evidence with explicit feature lineage;
- separate training/development fitting, label-free application, and confirmation-time decision recomputation.

## Not established

- equivalence through a real OpenPCDet loader on real nuScenes samples;
- independent confirmation that a supplied sample manifest was extracted from official nuScenes records;
- correctness or availability of any external calibration backend or detector installation;
- predictive utility of the current evidence on real data;
- improvement in formal nuScenes metrics;
- deployment safety or robustness to distribution shift;
- generalization across scenes, datasets, detectors, cameras, or calibration backends;
- novelty relative to current literature or readiness for a publication venue.

The repository contains no performance value, selected policy, accepted candidate set, or manuscript result.
