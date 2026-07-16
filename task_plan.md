# Task Plan

## Current State

- Goal: restart the project from topic selection and build a fully traceable,
  falsifiable research chain.
- Phase: opening and feasibility audit.
- Status: old route retired; no active positive claim.
- Active blocker: the new topic, estimand, detector/data assets, and untouched
  confirmation protocol are not yet frozen.
- Next step: compare candidate topics, finish the live asset audit, and freeze
  the smallest clean pilot.

## Opening deliverables

1. Topic comparison with novelty, value, feasibility, and stop conditions.
2. Live inventory of datasets, checkpoints, inference paths, perturbation
   injection, storage, licenses, and runtime.
3. Clean protocol defining `T_base`, `T_prop`, `T_ref`, legal inputs, labels,
   noise floor, development/confirmation split, baselines, metrics, and
   statistical unit.
4. Machine-checkable opening decision and claim-evidence map.
5. One minimal pilot command with exact inputs, outputs, log, and failure rule.

## Candidate route under evaluation

Controlled calibration intervention:

- construct current and proposed extrinsics from predeclared SE(3)
  perturbations;
- replay multiple fusion detectors under keep/write;
- predict detector-specific effect using only pre-application evidence;
- evaluate risk-coverage or cost-sensitive write/defer decisions;
- test cross-detector and perturbation-distribution transfer.

This is a candidate, not yet the frozen topic.

## Hard guardrails

- Do not reuse old Stage labels, policies, accepted IDs, learned features,
  splits, scores, thresholds, or paper results.
- Do not write a new paper before the evidence route passes.
- Do not call synthetic candidates natural online-calibration evidence.
- Do not choose the effect metric, margin, feature family, or confirmation split
  after viewing final outcomes.
- Do not claim generalization without a second detector and explicit transfer
  test.
- Do not use another workspace's outputs as evidence without copying the exact
  source/config/checkpoint lineage into this project.

## Decision rules

- Opening pass: specific falsifiable claim, verified novelty boundary, runnable
  minimum experiment, known assets/licenses, and a result that would kill the
  route.
- Pilot pass: data/transform integrity, detector sensitivity above measured
  noise, label stability, legal-feature invariance, and nontrivial baselines.
- Method pass: improvement over source/magnitude/calibration-confidence
  baselines under frozen splits and costs.
- Generalization pass: predeclared detector/perturbation transfer with no
  threshold retuning on the confirmation set.
- Any direct label/policy circularity: immediate route invalidation.

## Evidence Pointers

- Restart charter: `docs/restart_20260716/research_restart_charter.md`
- Failure register: `docs/restart_20260716/failure_register.md`
- Live state: `state.md`
- New artifact index: `artifact_index.md`
- Historical incidents:
  `outputs/aaai_p3_label_leakage_incident.json`,
  `outputs/aaai_historical_controller_label_circularity_incident.json`,
  `outputs/aaai_p3_source_and_context_confounding_audit.json`
