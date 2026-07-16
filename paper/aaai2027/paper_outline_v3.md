# Paper Outline v3

Structure pattern: concise empirical conference paper.

Target body length: about 4,600 English words before references. The page budget
is controlled by the official AAAI-27 template, two full-width figures, and no
more than three compact tables.

## Overview

The paper starts from a candidate-specific decision that prior calibration and
monitoring work does not directly answer: given a proposed extrinsic update,
should the system keep the current calibration or write the proposal before its
downstream effect is observable? The empirical study then separates harmful
risk from strict benefit, audits the validity and metric dependence of the
offline labels, and evaluates both tasks under the same scene-grouped protocol.
The final discussion explains why a strong risk ranking does not yield a
high-utility writeback policy.

## Detailed outline

### Abstract (170--190 words)

Purpose: state the candidate-specific decision problem, frozen retrospective
protocol, main risk--utility gap, metric-dependence result, and limitations.

Evidence:

- 68,298 rank-0 candidate rows, 34,149 samples, 850 scenes, two sources.
- P3-v2 pooled clustered ROC/AP results.
- P2 accepted-set R2/R5 and margin sensitivity.

### 1. Introduction (600--700 words)

Purpose: explain why calibration accuracy and miscalibration detection do not
answer whether a concrete update improves a downstream task.

Content:

- Calibration estimators and monitors can output a correction or alarm, but a
  writeback changes system state and can help, harm, or leave the measured task
  unchanged.
- Define the candidate-specific pre-writeback decision.
- State the narrow novelty relative to online calibration, monitoring, robust
  fusion, selective prediction, and decision-focused learning.
- Contributions:
  1. a candidate-level action-effect audit protocol with legal pre-writeback
     evidence and scene grouping;
  2. empirical risk--utility separability results across a frozen model menu;
  3. an effect-definition audit showing that beneficial utility and clean
     controller composition are metric-dependent;
  4. evidence that candidate headroom does not imply executable utility
     identification.

Transition: the distinction is meaningful only after locating it precisely
against state estimation, robust perception, and selective decision work.

### 2. Related Work (500--600 words)

Purpose: establish the exact gap without claiming that online monitoring or
downstream-aware calibration is new.

Content:

- Calibration estimation and monitoring: Levinson--Thrun, CalibNet, LCCNet,
  self-check/recalibration, Cal or No Cal.
- Robust fusion under misalignment: TransFusion, BEVFusion, fusion robustness
  benchmark, GraphBEV, downstream-aware misalignment correction.
- Selective and decision-focused learning: SelectiveNet, learning to defer,
  conformal risk control, decision-focused learning.
- Positioning sentence: this paper audits a fixed candidate update's
  detector-specific counterfactual effect; it does not introduce a calibrated
  deployment guarantee or a new online estimator.

Transition: the next section formalizes the action, labels, legal evidence, and
two evaluation populations.

### 3. Problem and Audit Protocol (900--1,000 words)

Purpose: make the study reproducible and prevent population, label, and leakage
ambiguities.

Content:

#### 3.1 Candidate-specific action effect

- Current transform, proposed transform, keep/write action.
- Offline task-risk delta and three labels.
- Distinguish calibration state detection from candidate action-effect
  prediction.

#### 3.2 Populations and downstream proxy

- Pool A: 68,298 BEVCalib proposals used for recovered Stage5/P2 analysis.
- Pool B: 68,298 two-source rank-0 rows, 34,149 paired samples, 850 scenes used
  for P3.
- Explain the fixed BEVFusion/OpenPCDet downstream evaluator.
- Define R0 as a matched-GT risk proxy; state explicitly that it is not
  official nuScenes mAP/NDS.
- Summarize R1--R5 as sensitivity views.

#### 3.3 Legal representation and diagnostic tasks

- Frozen 44-feature historical pre-writeback representation.
- Prohibited GT, post-writeback metrics, labels, old actions, and oracle choice.
- Harmful-vs-safe and beneficial-vs-no-risk tasks.
- Representation-development caveat.

#### 3.4 Scene-grouped evaluation and statistics

- Five outer scene folds; inner scene validation.
- Four learned families; five score seeds form an ensemble, not five
  independent studies.
- Clustered pooled ROC-AUC and AP confidence intervals over all 850 scenes.
- Source/night strata, sample-constrained ranking, tie-block analysis.
- Label-margin retraining and source-blind/cross-source ablations.

Transition: the protocol first asks whether the labels themselves support a
general utility interpretation.

### 4. Results (1,400--1,550 words)

Purpose: lead with scientific findings, not implementation chronology.

Content:

#### 4.1 R0 signs are discrete, but utility is metric-dependent

- All non-zero R0 raw deltas are integer matched-GT proxy changes.
- Full-pool and accepted-set margin sensitivity.
- Accepted 332: R0 332/0/0; R2 326/4/2; R5 225/107/0; margin 0.005 gives
  296/0/36.
- Conclusion: R0 is not floating-point jitter, but neither is it
  metric-independent calibration utility.

#### 4.2 Harmful risk is more separable than strict benefit

- P3-v2 pooled clustered ROC/AP table for four models.
- Report prevalence and AP lift, not only ROC-AUC.
- State the representation- and model-menu-specific gap.

#### 4.3 The direction persists, with clear boundaries

- Source-stratified results.
- Night/dark degradation.
- Source-blind and train-one-source/test-other results.
- Label-margin retraining at 0.005 and 0.01.

#### 4.4 High scores do not yield a strict-benefit policy

- Sample-constrained top-50/100/200/500 composition.
- Tie-block realizability for linear margin.
- No beneficial-only utility prefix.
- Neutral outcomes dominate high-ranked utility candidates.

#### 4.5 Retrospective case composition and oracle headroom

- Treat 332 rows as R0-specific case study, with sample/scene units and
  post-selection caveat.
- Report label-aware oracle as sample coverage, not method accuracy.
- Keep Pool A and Pool B comparisons separate.

Transition: the results diagnose a decision bottleneck but do not identify a
universal information limit.

### 5. Discussion and Limitations (650--750 words)

Purpose: state what the evidence changes and where the claim stops.

Content:

- Risk vetoes may be more feasible than autonomous strict-benefit selection in
  the audited representation.
- Estimator uncertainty, calibration state, and downstream action utility are
  different objects.
- Alternative explanation: features were historically engineered around risk;
  the result is representation-specific.
- Single detector and custom downstream proxy.
- Offline candidate-level counterfactuals, not sequential online writeback.
- Missing original controller provenance and end-to-end candidate generation.
- Description-derived night label and no measured repeat-noise floor.
- Future confirmation requires predeclared utility, frozen representation,
  independent scenes, at least one second detector, and sequence-level update
  simulation.

Transition: a concise conclusion states the durable empirical result.

### 6. Conclusion (140--180 words)

Purpose: leave one qualified takeaway.

Content:

- In this frozen nuScenes/BEVFusion audit, harmful candidate updates are much
  easier to rank than strict beneficial updates.
- Utility labels and apparently clean accepted sets depend on the task metric.
- Safe deployment and general calibration improvement remain unestablished.

## Evidence map

| Section | Workspace evidence | Literature role |
|---|---|---|
| Introduction | P1/P2/P3 reports | Calibration monitoring, robust fusion, decision-focused learning |
| Related Work | `literature_matrix.md` | 35 verified formal papers |
| Protocol | P3 protocol, feature/fold manifests, P2 report | nuScenes/BEVFusion and selective-risk definitions |
| Results 4.1 | P2 report and four CSVs | Metric validity and downstream utility |
| Results 4.2--4.4 | P3-v2 reports/tables | Scene-clustered evaluation and selective ranking |
| Results 4.5 | P1 report, oracle tables | Finite retrospective composition and headroom |
| Discussion | Reproducibility readiness, review audits | External validity and deployment boundary |

## Figure and table plan

- Figure 1: candidate-specific writeback decision and legal/offline information
  boundary.
- Figure 2: P3-v2 risk versus utility ROC/AP confidence intervals, with source
  and night boundary in compact panels.
- Figure 3, only if page budget permits: sample-constrained top-k composition
  and label-margin sensitivity.
- Table 1: populations, labels, units, and evidence roles.
- Table 2: primary P3-v2 model metrics.
- Table 3: compact P2/strata/top-k sensitivity summary.
