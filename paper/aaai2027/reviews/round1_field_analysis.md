# Round-1 Field Analysis

Role: field analyst  
Target: AAAI-27 Main Technical Track  
Manuscript reviewed: `main.pdf`, seven pages including references  
Review date: 2026-07-16

## Field fit

The manuscript sits at the intersection of multimodal perception, sensor
calibration, selective decision making, and empirical machine-learning
evaluation. The strongest AAAI fit is not a new calibration method. It is a
critical empirical study of an action-dependent decision problem: given a
candidate extrinsic update, can legal pre-writeback evidence identify harmful
actions and strict downstream benefit?

This framing is credible for AAAI if the paper is evaluated as an empirical ML
paper. It would be a weak fit if presented as a new online calibration or
deployment-safety method, because the current evidence does not execute an
online controller, reproduce the original candidate-generation chain, or test
another downstream detector.

## Novelty assessment

The literature already contains online calibration, miscalibration detection,
self-checking and recalibration, robust fusion under misalignment, and
downstream-aware correction. The manuscript should not claim novelty for
monitoring calibration state or for showing that misalignment can damage
perception.

The defensible distinction is narrower:

1. the input is a concrete proposed transform rather than a calibration-state
   diagnosis;
2. the decision is comparative keep versus write under a fixed downstream
   evaluator;
3. harmful-risk observability and strict-benefit observability are audited as
   different tasks;
4. candidate-bank headroom, retrospective accepted composition, legal
   diagnostic ranking, and executable policy performance are kept separate.

This is a useful conceptual distinction, but its novelty is primarily problem
formulation plus evidence discipline. The manuscript must therefore make the
empirical audit unusually clear and rigorous.

## Expected evidence for this paper type

For an AAAI empirical paper, reviewers will expect:

- a frozen and leak-free representation;
- scene-level split integrity and uncertainty;
- imbalance-aware metrics;
- explicit handling of repeated candidates from the same sample;
- sensitivity to the effect definition;
- evidence that source identity alone does not explain the result;
- a clear distinction between subgroup persistence and transfer;
- exact limits on retrospective and post-selected evidence;
- reproducible paper-facing statistics even if the perception stack cannot be
  fully released.

The current paper satisfies most of the reporting expectations. The remaining
high-value checks are the full `m=0.005` refit and an explicit explanation that
the two AUCs describe different binary tasks and should not be interpreted as
two estimates of one common probability.

## Main field-level risks

### F1. Representation asymmetry may partly manufacture the headline result

The 44-feature vector was historically engineered with substantial attention
to harm. The manuscript acknowledges this, but the title can still be read as a
general statement about calibration writeback. The title, abstract, and
conclusion must retain the audited-representation qualifier. A source-blind or
feature-family ablation would strengthen the paper, but lack of such an
ablation is not fatal if the claim remains explicitly representation-specific.

### F2. The work is retrospective rather than a clean prospective benchmark

Scenes and labels influenced earlier feature design, and the final OOF analysis
does not create untouched confirmation data. This limits the result to a
retrospective empirical diagnosis. The paper is appropriately candid, but this
boundary must remain prominent rather than being confined to the limitations
section.

### F3. Single-detector labels constrain scientific generality

All beneficial, harmful, and no-risk labels are tied to one BEVFusion-based
risk proxy. A robust fusion architecture may change both prevalence and
ranking. Cross-detector effectiveness is therefore an open question, not a
minor omitted experiment.

### F4. The negative utility result can be overread

Moderate utility AUC and neutral-dominated top ranks do not prove that utility
is intrinsically unobservable or that future representations cannot solve the
task. The present wording mostly avoids this error. The final revision should
retain “within the frozen representation and model menu” whenever the
observability gap is summarized.

## Field recommendation

Current field-level verdict: **borderline / major revision before submission**.

The paper has a coherent AAAI-relevant question and a defensible empirical
contribution. Its acceptance ceiling is controlled by claim discipline:
complete the frozen margin refit, report it without post-hoc score reuse,
clarify the non-comparable task populations, and ensure that no sentence turns
the retrospective representation-specific result into a universal property of
online calibration.
