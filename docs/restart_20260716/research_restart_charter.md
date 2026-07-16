# Research Restart Charter

## Purpose

Restart CalibGuard from the opening stage without inheriting the scientific
assumptions, labels, policies, features, splits, or claims of the previous
route.

The workspace is not being erased. Historical work is retained as forensic
evidence, while the new research chain is built in a separate namespace.

## Scientific target

Find a problem that is:

- practically meaningful for LiDAR--camera calibration or robust fusion;
- novel against the closest peer-reviewed work;
- falsifiable with available or recoverable assets;
- strong enough to justify a top-tier submission only if positive evidence is
  obtained;
- reproducible from declared data, source, checkpoint, config, and environment.

## Candidate core question

Given a current extrinsic and a proposed correction, can evidence available
before applying the correction predict its downstream effect and support a
write/defer decision?

This question is not frozen. It competes with alternative calibration-risk
topics in the opening audit.

## Restart stages

### O0: quarantine and failure analysis

- retire all old scientific claims;
- preserve incident reports;
- prohibit old labels, features, policies, and splits from entering new work.

Exit: complete.

### O1: topic and novelty

- compare at least three candidate topics;
- name closest peer-reviewed work;
- define one central claim and at least one falsifier;
- state why the result would matter beyond this repository.

Exit: one topic selected or all topics rejected.

### O2: benchmark and asset feasibility

- verify datasets, licenses, checkpoints, commits, configs, environments, and
  perturbation/inference interfaces;
- estimate storage and runtime;
- identify which assets can be archived in this repository.

Exit: minimum experiment is runnable from an exact manifest.

### O3: data and intervention generation

- freeze raw samples and scene split;
- define exact `T_base`, `T_prop`, and `T_ref` construction;
- serialize every transform and generation seed;
- keep development and confirmation scenes separate from the start.

Exit: transform, coordinate, and duplicate audits pass.

### O4: effect and metric protocol

- choose the downstream estimand before model development;
- measure detector/repeated-inference noise;
- define meaningful margins and costs;
- isolate labels from all legal input features.

Exit: label stability and invariance audits pass.

### O5: minimal pilot

- run direct source/magnitude/calibration-confidence baselines;
- show that the detector responds to the intervention;
- show that the task is neither trivial nor indistinguishable from noise.

Exit: predeclared pilot pass; otherwise redesign or stop.

### O6: formal method and experiments

- freeze features, models, baselines, metrics, and splits;
- run development once, then sealed confirmation;
- include multi-detector and perturbation-distribution transfer.

Exit: central claim passes all required evidence.

### O7: paper and review

- create the manuscript only from promoted artifacts;
- run multi-role review and reproduce the full package;
- keep failed routes in internal history, not as inflated contributions.

## Clean-room namespace

- `configs/restart_v1/`
- `scripts/restart_v1/`
- `outputs/restart_v1/`

Every promoted artifact must record:

- raw input hashes;
- source commit and patch status;
- checkpoint/config hashes;
- command and environment;
- data split and random seed;
- output hashes;
- allowed claim and known boundary.

## Stop rules

- Direct target or downstream-outcome input: invalidate the experiment family.
- Policy or threshold selected from final labels: invalidate the policy family.
- No stable detector effect above noise: stop the route.
- No improvement over source/magnitude baselines: stop the method claim.
- No second-detector or sealed-confirmation path: do not claim generalization.
- Missing exact assets: report blocked; do not substitute a different model and
  call it reproduction.
