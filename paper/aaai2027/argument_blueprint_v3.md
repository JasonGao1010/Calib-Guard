# Argument Blueprint v3

## Central thesis

For the frozen historical pre-writeback representation audited on nuScenes,
harmful LiDAR--camera calibration candidates are consistently easier to rank
than candidates that deliver strict detector-specific benefit. The gap is
empirical and representation-specific. Because benefit labels and apparently
clean accepted sets change with the downstream risk definition and minimum
effect size, neither calibration-state confidence nor a zero-contamination
retrospective subset is sufficient evidence for general writeback utility.

## Sub-argument 1: candidate writeback is a distinct decision problem

- Claim: detecting miscalibration or estimating a corrective pose does not
  determine whether one concrete proposal should replace the current transform.
- Evidence: prior online calibration, monitoring, and self-check/recalibration
  work; formal keep/write counterfactual in this study.
- Reasoning: the action is comparative and downstream-dependent. A plausible or
  more accurate pose can still be neutral or harmful to a fixed detector.
- Strongest counter-argument: recent downstream-aware correction and robust
  fusion already link misalignment to detector performance.
- Response: concede that downstream awareness is not new. Restrict novelty to
  candidate-specific action-effect auditing under the same pre-writeback
  representation and split protocol.

Strength: strong positioning claim if Related Work names the P0 papers directly.

## Sub-argument 2: harmful risk is more separable than strict benefit

- Claim: across the frozen model menu, scene-grouped risk ranking is materially
  stronger than strict utility ranking.
- Evidence: P3/P3-v2 pooled clustered ROC/AP, paired gap, four model families,
  sample-constrained ranking, and source/night strata.
- Reasoning: agreement across model families and scene resampling reduces the
  chance that the gap is an artifact of one estimator or one random row split.
- Strongest counter-argument: the 44 features were historically engineered
  around risk and may encode the answer for harm while omitting utility signals.
- Response: concede representation-selection bias and name the result
  "separability within the audited representation and model menu." Do not use
  "information-theoretic boundary" or universal impossibility language.

Strength: strong retrospective empirical claim; moderate external validity.

## Sub-argument 3: benefit is not a metric-independent property here

- Claim: R0 signs are discrete count changes, but accepted-set utility changes
  under alternative risk definitions and minimum-effect margins.
- Evidence: P2 R0 raw integer deltas; accepted 332 becomes 326/4/2 under R2,
  225/107/0 under R5, 296/0/36 at margin 0.005, and 138/0/194 at margin 0.01.
- Reasoning: numerical discreteness answers the floating-point-jitter objection,
  while cross-risk disagreement shows that "beneficial calibration" must name
  the downstream objective.
- Strongest counter-argument: R5 confidence quality is only a proxy and may be
  less meaningful than missed-GT risk.
- Response: treat R1--R5 as sensitivity views, not alternative ground truth.
  The four R2 harmful rows are enough to reject metric-independent wording even
  without making R5 primary.

Strength: strong metric-dependence claim; does not validate official mAP/NDS.

## Sub-argument 4: headroom does not imply an executable utility selector

- Claim: an offline candidate bank contains beneficial choices, but legal
  utility rankings remain neutral-dominated and have no beneficial-only prefix.
- Evidence: label-aware oracle sample coverage, P3-v2 sample-constrained top-k,
  tie-block analysis, and clean-prefix results.
- Reasoning: oracle choice conditions on the outcome, whereas an executable
  selector must rank candidates before observing that outcome.
- Strongest counter-argument: a more expressive representation or
  decision-focused learner might recover the benefit.
- Response: agree. The paper diagnoses the current representation and protocol;
  it does not prove that future utility learning is impossible.

Strength: strong negative result for the frozen benchmark, not a general
learning impossibility.

## Counter-argument register

| Risk | Required response in manuscript |
|---|---|
| Feature-development leakage | Retrospective representation-specific wording in abstract, methods, and limitations |
| Single detector | Use “BEVFusion-specific task effect”; no calibration-quality generalization |
| Custom R0 proxy | Exact definition, integer-delta audit, R1--R5 sensitivity, no official NDS claim |
| No sequential execution | Use “offline pre-writeback audit”; remove closed-loop language |
| Missing controller provenance | Case study only; no confirmatory interval or deployment guarantee |
| Candidate-row dependence | Report sample and scene units; use scene-clustered inference |
| Linear score ties | Report whole tie block or random-tie interval; do not present arbitrary top-500 as a threshold |
| Night degradation | State it as a boundary, not a secondary success |

## Logical flow

Problem distinction -> precise prior-work gap -> action/label protocol -> label
validity and metric dependence -> risk/utility separability -> ranking and
strata boundaries -> retrospective case/oracle separation -> qualified system
implications.

## Claim language

Allowed:

- “within the audited representation and model menu”
- “retrospective scene-grouped evidence”
- “detector-specific task-risk proxy”
- “empirical risk--utility separability gap”
- “candidate-bank headroom”

Disallowed:

- “information-theoretically unidentifiable”
- “safe online calibration controller”
- “zero-risk update”
- “general calibration improvement”
- “cross-detector generalization”
- “conformal guarantee”
