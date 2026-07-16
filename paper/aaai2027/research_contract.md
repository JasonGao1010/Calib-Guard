# AAAI-27 Corrective Research Contract

Version: leakage-corrected contract, 2026-07-16.

This document is the paper-facing authority for the current sprint. It
withdraws the historical “risk is much more observable than utility” contract
and all method/controller routes that depended on the contaminated 44-feature
analysis.

## Paper identity

- Working title: **Auditing LiDAR--Camera Calibration Writeback: Feature
  Lineage, Effect Semantics, and a Corrective nuScenes Reanalysis**.
- Target under evaluation: AAAI-27 Main Technical Track.
- Current paper type: critical empirical audit and corrective reanalysis.
- Current scientific status: internally useful, but not yet recommended as an
  AAAI Main submission.
- Scope: one detector-specific, retrospective nuScenes candidate population;
  no online controller, deployment guarantee, or cross-detector
  generalization.

## Core question

> Given a concrete LiDAR--camera extrinsic proposal, what evidence available
> before writeback can support a decision to keep the current transform or
> apply the proposal, and how can that evidence be audited without allowing
> downstream outcomes to flow back into the input representation?

This question is distinct from estimating an extrinsic transform or detecting
whether the current calibration is inaccurate. It concerns the downstream
effect of an intervention.

## Research questions

- **RQ1 -- Effect validity.** Can each keep/write label be traced to a paired
  downstream replay, and how does its interpretation change with the risk view
  and minimum meaningful effect?
- **RQ2 -- Information validity.** Do all model inputs remain invariant when
  offline effect labels are changed while raw pre-writeback evidence is held
  fixed?
- **RQ3 -- Corrective predictability.** After removing direct target-derived
  inputs, what retrospective discrimination remains under scene-grouped OOF,
  raw-lineage, source-blind, and cross-source audits?
- **RQ4 -- Reproducibility boundary.** Which results can be recomputed from
  tracked/hash-locked derived artifacts, and which historical perception steps
  are blocked by missing assets or provenance?

## Frozen contribution set

1. **Candidate-specific action-effect formulation.** Separate calibration
   state estimation, proposal generation, pre-writeback evidence, action, and
   offline downstream effect.
2. **Effect-semantics audit.** Recover the primary effect trail, establish that
   nonzero R0 signs are discrete matched-GT-count changes, and show that the
   same historical accepted set changes under alternative risk views and
   positive margins.
3. **Feature-lineage failure and repair.** Document that
   `coverage_category` directly read R0/R1/R5 labels, demonstrate failure of a
   label-invariance probe, classify the historical 44 fields by lineage, and
   enforce a 43-feature clean schema.
4. **Leakage-repaired negative reanalysis.** Report the weak residual
   discrimination, failed predeclared gate, source/base-rate sensitivity, and
   inability to derive an executable utility policy.

The leakage incident is not claimed as a new general theory. Its value is the
mechanically traceable corrective case study and the resulting scientific
reversal.

## Information boundary

Execution/model inputs may use only quantities computable before applying
`T_prop`:

- current observations and candidate transform summaries;
- projection, geometric, semantic, multi-camera, and temporal evidence;
- candidate-source metadata, only when explicitly audited for shortcut risk;
- historically label-tuned rules only as a disclosed sensitivity layer.

They may not use:

- ground truth, `T_ref`, offline effect labels, or post-writeback detector
  metrics;
- deterministic or learned transformations of those labels;
- historical policy actions, buckets, probabilities, or oracle choices;
- scene identity or any final-audit-derived representation change.

The legality test is value lineage and label invariance, not a name blacklist.

## Evidence populations

- **Pool A:** 68,298 BEVCalib rows used for raw effect recovery, R0--R5
  sensitivity, and the retrospective 332-row composition.
- **Pool B:** 68,298 rank-0 rows, 34,149 samples, 850 scenes, and two proposal
  sources used for the corrective predictive audit.
- Equal row counts do not make the pools interchangeable. Every table and
  paragraph must identify its population.

## Evaluation contract

- Four learned families: logistic regression, linear margin, gradient-boosted
  trees, and a small MLP.
- Five deterministic scene-disjoint outer folds and one scene-held inner
  validation group per outer fold.
- Five fit seeds contribute to one ensemble score; they are not independent
  dataset replications.
- Primary metrics: pooled OOF ROC--AUC, average precision, AP lift over
  prevalence, and scene-clustered 95% intervals.
- Ranking audit: top-50/100/200/500 composition, complete-score prefixes, and
  score-tie accounting.
- Required sensitivities:
  - 43-feature leakage-repaired schema;
  - 38-feature raw-lineage schema excluding five historically label-tuned
    summaries;
  - source/protocol-blind schema;
  - train-one-source/test-the-other transfer;
  - positive R0 margin 0.005.

The harmful-vs-safe and beneficial-vs-no-risk tasks have different positives
and comparison populations. Their AUC difference is descriptive, not a common
estimand or treatment effect.

## Decisions already fixed by evidence

- The historical 44-feature P3/P3-v2 family is invalid.
- Four model families, scene grouping, nested selection, multiple seeds, and
  clustered bootstrap do not repair row-level target leakage.
- The leakage-repaired 43-feature run has only weak discrimination and fails
  the historical observability gate.
- The raw-lineage 38-feature run also has weak discrimination; it does not
  recover the old large gap.
- The 332-row set is a retrospective R0-specific composition. It is not
  metric-independent utility or a controller validation.
- Label-aware oracle headroom is not method performance.
- Derived statistical reproducibility does not imply end-to-end perception
  reproducibility.

## Pending decision gate

Source identity and its duplicate protocol field encode different harmful
base rates across the two proposal sources. Therefore:

- pooled differences cannot be interpreted until the source-blind audit
  completes;
- within-source reversal on BEVCalib already blocks any claim that the
  risk-over-utility direction is source-invariant;
- cross-source results may diagnose transfer failure, but cannot create
  external generalization from two internally developed proposal sources.

If source-blind or cross-source audits remove the residual direction, the
paper must report no stable observability asymmetry. If a small direction
remains, it is still a retrospective detector/proxy-specific difference, not a
general property of calibration writeback.

## Forbidden claims

- risk is intrinsically or universally more observable than utility;
- true risk is zero or writeback safety is guaranteed;
- the 43-feature or 38-feature score is an executable controller;
- the historical 332 rows are untouched confirmation;
- R0-specific benefit is official nuScenes utility or metric-independent;
- source subgroup evaluation establishes transfer;
- safety generalization implies effectiveness generalization;
- the current repository reproduces the complete perception chain;
- a single leakage incident is itself a novel general leakage method.

## Submission stop rule

The current evidence is not sufficient for an AAAI Main recommendation. A
stronger submission would normally require a predeclared combination of:

- an official or noise-aware downstream effect target;
- a second detector with a different fusion mechanism;
- an untouched scene split or new dataset;
- comparison to the closest monitoring/selective-decision baselines;
- a frozen, label-agnostic representation and complete end-to-end lineage.

The present sprint may still produce a complete, honest corrective manuscript
and reproducibility package. “Complete package” must not be equated with
“scientifically competitive AAAI Main result.”

## Reproducibility layers

1. **Tracked derived analysis:** P1 aggregates, P2 tables, clean P3 OOF family,
   statistics, figures, tests, and paper compilation.
2. **Current-host raw effect validation:** locally recovered P1 raw trail,
   subject to data/redistribution constraints.
3. **Historical perception chain:** blocked by missing candidate transforms,
   exact checkpoints, policy locks, upstream inputs, external source patches,
   and a portable perception environment.

Every release/readiness statement must identify the layer it certifies.
