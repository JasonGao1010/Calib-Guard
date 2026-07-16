# AAAI-27 Research Contract

Version: P2 evidence amendment on 2026-07-16.

This contract is the paper-facing authority for the AAAI-27 sprint. It replaces the earlier CVPR-style method-expansion route and any plan that treats RUDA, a new selector, or another internal stage as the next requirement. P2 reopened only the controller contribution because the recovered labels falsified metric-independent utility wording.

## Paper identity

- Working title: **Risk Is More Observable Than Utility in LiDAR–Camera Calibration Writeback**
- Target: AAAI-27 Main Technical Track
- Paper type: critical empirical paper
- Scope: pre-writeback decision making for online LiDAR–camera calibration updates
- Method name: CalibGuard may appear as the bounded controller or subtitle, but the scientific subject is the general decision problem.

## Core question and RQs

> Without observing post-writeback downstream outcomes, can an online system tell whether a candidate update will cause harm and whether it will deliver strict benefit?

- RQ1: Can legal pre-writeback evidence identify harmful updates?
- RQ2: Can the same evidence distinguish beneficial updates from no-risk updates?
- RQ3: How sensitive are beneficial/harmful conclusions to the downstream risk definition and minimum meaningful effect?
- RQ4: Do the safety filter and the observability asymmetry persist across candidate sources under the same downstream protocol?

## Frozen contribution set

| ID | Contribution | Required evidence | Current status at P0 |
|---|---|---|---|
| C1 | Define action-dependent update selection, including `T_base`, `T_prop`, legal execution evidence, actions, and offline effect labels. | Protocol, code path, leakage audit. | Supported; final wording still needs paper audit. |
| C2 | Establish an empirical risk–utility observability asymmetry across predeclared model families and scene-level uncertainty estimates. | Common split, common legal features, multi-model metrics, clustered CI, coverage curves. | Preliminary Stage24 evidence exists; final claim pending P3. |
| C3 | Audit how effect definition and minimum-effect margins change utility labels and retrospective controller composition. | Recovered row-level R0--R5 outcomes, exact label agreement, effect-size grid, accepted-set sensitivity. | Supported by P2; the result is metric dependence, not controller confirmation. |
| C4 | Show that candidate headroom and an R0-specific retrospective clean composition do not imply executable strict-utility identification. | Label-aware oracle, diagnostic rankings, clean-prefix/coverage results, provenance boundary. | Supported in direction; final P3-v2 statistics pending. |

No fifth contribution may be added during the sprint without explicitly reopening this contract and recording why one of the four above became invalid.

## Information boundary

Execution may use only evidence available before applying `T_prop`:

- current sensor observations;
- projection and geometric evidence;
- semantic support computed without offline annotations at execution time;
- multi-camera and same-scene temporal evidence;
- candidate-source metadata that exists before writeback and is not label-derived.

Execution may not use:

- ground truth or `T_ref` as a policy input;
- offline effect labels or post-writeback detector metrics;
- old policy actions, buckets, probabilities, or labels as execution features;
- oracle source/rank choice;
- any representation selected after inspecting final-audit labels.

Offline outcomes may be used only for development targets, statistical audit, and paper evaluation. Every table must mark whether a result is executable, diagnostic, or oracle.

## Development and confirmation boundary

The earlier Stage23–24 held-out split has been inspected repeatedly and influenced later evidence design. It is not an untouched final test set.

P1 must classify every headline row into one of four groups:

1. development-visible;
2. row-disjoint but scene-overlapping;
3. scene-disjoint confirmation;
4. provenance unresolved.

The main paper will prefer scene-disjoint confirmation. If historical provenance cannot be recovered, the full 68,298 result may only be described as a retrospective full-pool audit. Nested scene cross-validation is the fallback for the observability study when no truly untouched split exists.

## Frozen evaluation protocol

The same legal features, scene splits, missing-value policy, and preprocessing must be used across the predeclared model families:

- logistic regression;
- linear or kernel margin method;
- gradient-boosted trees;
- small MLP;
- existing pairwise/ranking model;
- rule projection and simple geometric scores.

Two diagnostic tasks are evaluated separately:

1. harmful vs safe, where safe combines beneficial and no-risk;
2. beneficial vs no-risk.

Required reporting:

- ROC-AUC and PR-AUC with scene-clustered 95% confidence intervals;
- top-50/100/200/500 beneficial, harmful, and no-risk composition;
- longest harmful-free and beneficial-only prefixes;
- benefit, harm, and contamination versus coverage;
- calibration error;
- weather, day/night, update-magnitude, and candidate-source strata;
- at least five random seeds;
- 10,000 scene bootstrap resamples and leave-one-scene-out analysis.

## Predeclared decisions

Controller result:

- The recorded 332-row set is a retrospective R0-specific case study, not a paper-level controller pass/fail claim.
- At minimum effect margin 0.005, the same rows become 296 beneficial / 0 harmful / 36 neutral.
- Under R2 strict localization they become 326 / 4 / 2; under R5 confidence quality they become 225 / 107 / 0.
- Recovering policy provenance can improve chronology and reproducibility, but cannot make these outcomes metric-independent.

Observability asymmetry:

- harmful-vs-safe scene-level CI lower bound remains above 0.90;
- strongest legal beneficial-vs-no-risk CI upper bound remains below 0.80;
- at least three model families show the same direction;
- strict-benefit clean prefix stays short;
- no-risk remains the main contaminant.

Method-route exception, valid only through 2026-07-19:

- legal beneficial-vs-no-risk AUC at least 0.75;
- benefit rate at least twice the Stage23-C reference;
- clean prefix greater than 36;
- all three conditions persist in the final audit.

If this exception does not pass in time, the paper remains empirical-critical. Passing it authorizes a route review, not an automatic paper rewrite.

## Forbidden claims

- true risk is zero;
- global or population optimality;
- utility is information-theoretically unidentifiable;
- all learned models cannot solve the problem;
- cross-detector generalization is established;
- B2 or RUDA is an executable selector;
- the 6,280 oracle is method performance;
- no-risk is beneficial;
- safety generalization implies effectiveness generalization.
- R0-specific beneficial composition is metric-independent calibration utility.

## Falsifiers and stop rules

- If an alternative risk definition changes accepted rows from beneficial to harmful, the controller remains a metric-specific case study and cannot return to the main contribution set without a new, predeclared utility target.
- If the multi-model observability gap disappears, the current central claim is withdrawn and AAAI submission value is reassessed.
- If provenance cannot be reconstructed and headline numbers conflict, the paper does not proceed as an AAAI main-track submission until the scientific protocol is repaired.
- A second downstream is attempted only if checkpoint, input path, and official inference interface are already runnable and output-sensitivity preflight can finish within 12 hours without delaying the 2026-07-20 result freeze.
- After 2026-07-20, no new feature design, RUDA training, final-audit threshold tuning, primary-label replacement, or large detector/data engineering may enter the main paper.

## P2 amendment decision

The critical empirical route remains active. P2 shows that R0 labels are discrete matched-GT proxy changes rather than floating-point jitter, but accepted-set utility is definition-dependent. The paper therefore promotes label validity and metric dependence into the empirical contribution and permanently demotes the 332-row controller to a retrospective R0 case study.
