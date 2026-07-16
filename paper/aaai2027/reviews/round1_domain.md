# Round-1 Domain Review

## Reviewer identity

Peer Reviewer 2 (Domain): senior researcher and AAAI area-chair-level reviewer
in online LiDAR--camera calibration, multimodal 3D detection robustness, and
candidate update selection.

## Recommendation

**Weak Reject / Major Revision**

## Confidence

**5 / 5.** LiDAR--camera calibration, calibration-sensitive multimodal
perception, and decision-making over candidate extrinsic updates are directly
within my area of expertise. Page references below correspond to a clean
seven-page build of the current manuscript source
(`main.tex` SHA256:
`d244cdf14742b5d666373d3083c3b750b76e3d99d2398af04f980247b3fee0c6`).

## Summary assessment

The paper studies a useful but underexamined decision that occurs after an
upstream calibration module proposes an extrinsic update: should the system
keep the current transform or write the candidate transform, given only
pre-writeback evidence? On a retrospective nuScenes population evaluated by a
fixed BEVFusion-based detector, the authors find that a historically developed
44-feature representation ranks updates that worsen a custom missed-ground-
truth proxy much more reliably than it ranks updates that strictly improve that
proxy.

The manuscript is substantially more careful than a typical calibration paper
about separating calibration-state confidence, candidate confidence, and
downstream action utility. It also correctly acknowledges that online
monitoring, miscalibration detection, correction, robust fusion, and selective
prediction are established areas. The candidate-specific action-effect audit is
a legitimate and potentially useful empirical contribution.

The present evidence, however, does not yet support an AAAI-level general claim
that calibration writeback risk is more observable than utility. The primary
labels come from one detector and a nonstandard recall-oriented proxy; the
representation was deliberately engineered around harm; the two-source claim
does not establish source-independent behavior; and the paper provides no
direct empirical comparison with the nearest state-monitoring,
misalignment-uncertainty, or candidate-confidence alternatives. The main result
could therefore be a property of this evaluator and historical feature design
rather than a durable finding about calibration writeback. I would encourage
resubmission after the claim is narrowed and at least one independent detector,
metric, or frozen confirmation setting is added.

## Strengths

### S1. The paper identifies the correct intervention-level question

The Introduction on p. 1 distinguishes estimating calibration state from
deciding whether to apply a particular update. The formulation on p. 2 then
defines the relative keep/write effect for a concrete candidate. This is
conceptually sound: a small pose error, high estimator confidence, or plausible
cross-modal alignment does not by itself imply that applying the proposed
transform will improve a fixed detector. This distinction is relevant to
practical calibration systems and is more precise than treating every
recalibration trigger as authorization to write a correction.

### S2. The closest literature is acknowledged rather than hidden

The three-part Related Work section on p. 2 covers calibration estimation and
monitoring, robust multimodal perception under misalignment, and
selective/decision-focused learning. In particular, the manuscript explicitly
states that monitoring and correction are not new, identifies *Cal or No Cal?*
as a close calibration-state classifier, discusses Xia et al. as a downstream-
aware misalignment method, and explains why TransFusion and GraphBEV may change
the action-effect labels. CalibBEV and UniCalib are also used appropriately as
examples of modern candidate estimators rather than claimed as writeback
selectors.

### S3. Candidate-bank headroom is correctly separated from identifiability

The oracle analysis on p. 5 makes an important domain distinction. Showing that
18.39% of samples contain a beneficial candidate does not show that a
pre-writeback policy can identify those candidates. The paper keeps this
label-aware headroom result separate from the legal OOF rankings and from the
historical accepted set. This prevents a common but serious error in
calibration-selection papers.

### S4. The limitations are unusually candid

The Discussion on pp. 5--6 states that the representation was historically
harm-engineered, that all labels come from one BEVFusion-based detector, that
\(R_0\) is neither nuScenes mAP nor NDS, that robust fusion may change the
labels, and that the study is offline and nonsequential. The abstract and
conclusion also avoid claiming an online controller or deployment guarantee.
These disclosures make the narrow empirical observation interpretable even
though they also reveal why the broader title is not yet justified.

## Weaknesses

### W1. The novelty boundary is stated conceptually but not demonstrated empirically

**Location:** p. 1, contribution paragraph; p. 2, all three Related Work
paragraphs; p. 5, Discussion paragraph beginning “The study also separates.”

**Problem:** The manuscript distinguishes its question from *Cal or No Cal?*,
Xia et al., robust fusion, CalibBEV/UniCalib, SelectiveNet, learning to defer,
and decision-focused learning. The distinction is plausible, but the
experiments compare only four generic classifiers trained on the same
historical feature vector. There is no empirical baseline representing:

- calibration-state or miscalibration confidence;
- estimator residual, uncertainty, or proposal confidence;
- simple pose-magnitude and candidate-source heuristics;
- a downstream-aware uncertainty score similar in role to Xia et al.; or
- a selective risk--coverage or cost-sensitive keep/write rule.

Consequently, the paper shows that its historical representation separates its
own two labels differently, but not that candidate-specific action-effect
auditing adds information beyond the closest established signals.

**Why it matters:** “We ask the question after a candidate has been proposed”
is a useful problem statement, but by itself it is a modest reframing rather
than a strong AAAI contribution. The paper needs evidence that the reframing
changes what can be predicted or what decision would be made.

**Executable fix:** Add a compact nearest-neighbor comparison table with
columns for input, predicted object, action, downstream objective, and output
policy. More importantly, benchmark at least the following on the same outer
folds: source-only, pose-magnitude-only, estimator/candidate-confidence-only,
and a small calibration-state baseline. If an implementation of the closest
published method cannot be reproduced on this candidate population, provide a
faithful proxy using the signals that method would expose and state the
limitation. Demonstrate whether the 44-feature action-effect model adds value
beyond those signals. Replace “formalize” with “operationalize” unless a
genuinely new theoretical formulation or learning objective is introduced.

**Severity:** Critical for novelty at AAAI.

### W2. \(R_0\) does not support the manuscript's generic “risk,” “utility,” or “safe” language

**Location:** p. 1, title and abstract; p. 2, “Candidate-Specific Action
Effect”; pp. 3--4, primary result; p. 6, conclusion.

**Problem:** The primary \(R_0\) effect averages missed-ground-truth risk over
classes and center-distance thresholds. It is a detector-specific
recall-oriented proxy based on matched-ground-truth counts, not the official
nuScenes detection objective. It does not, in its primary form, fully account
for false positives, confidence calibration, class-specific operating costs,
or NDS components. Nevertheless, the title and early abstract call its labels
“risk,” “utility,” “harmful,” and “safe” before this restricted meaning is
known.

The paper's own sensitivity audit shows that the semantic choice is not benign.
The same historical 332 rows change from 332/0/0 under zero-margin \(R_0\) to
225/107/0 under the confidence-quality view \(R_5\), and positive effect
margins convert many “beneficial” rows to neutral. Yet the observability models
are reported only for zero-margin \(R_0\).

**Why it matters:** A proposal that is non-harmful under a missed-GT proxy is
not “safe” in the autonomous-driving sense. Likewise, improved matched-GT
counts are only one form of downstream utility. The current title reads as a
field-level regularity even though the paper demonstrates a proxy-specific
ranking asymmetry.

**Executable fix:** Rename the evaluated outcomes throughout as
“\(R_0\)-harmful,” “\(R_0\)-beneficial,” and “\(R_0\)-neutral,” and replace
“safe” with “non-harmful under \(R_0\).” Put the definition “custom
BEVFusion missed-GT proxy, not mAP/NDS” in the first half of the abstract.
Complete the scene-grouped refit for at least one positive margin and one
false-positive-aware or confidence-aware risk view. Preferably, add official
nuScenes mAP/NDS deltas or a transparent vector of class-wise TP, FP, and
localization changes. If those analyses are infeasible, retitle the paper as a
detector- and proxy-specific audit and remove any broader safety language.

**Severity:** Critical for claim validity.

### W3. A single BEVFusion-based evaluator is insufficient for the claimed domain insight

**Location:** p. 1, abstract and experimental overview; p. 2, “Two Populations
and One Downstream Evaluator”; p. 5, limitations; p. 6, conclusion.

**Problem:** Every beneficial, harmful, and neutral label is assigned by one
BEVFusion-based replay. Robust multimodal detectors respond differently to
extrinsic error. TransFusion's soft association, GraphBEV's explicit
misalignment handling, and other alignment-aware architectures can reduce or
redistribute the effect of a calibration update. The manuscript recognizes
this, but treats a second detector as future confirmation rather than evidence
needed for the main domain claim.

The paper also does not report enough information in the main text to establish
the evaluator's domain validity: the precise detector configuration,
checkpoint, clean-calibration mAP/NDS, and sensitivity profile under controlled
extrinsic perturbations are absent.

**Why it matters:** Action effect is explicitly defined as
detector-dependent. Therefore, cross-detector label stability is central to
whether the paper has discovered a property of calibration writeback or only a
property of one replay stack.

**Executable fix:** Evaluate a confirmation subset with a detector using a
meaningfully different fusion mechanism, ideally TransFusion or an
alignment-robust model such as GraphBEV. Report candidate-level label agreement,
effect-sign agreement, and the harm-versus-benefit ranking gap for that
detector. At minimum, report the BEVFusion variant, checkpoint provenance,
clean baseline performance, and controlled misalignment response. If only one
detector can be retained, make “BEVFusion-specific” explicit in the title,
abstract result sentence, contribution statement, and conclusion.

**Severity:** Major, and effectively critical if the broad title is retained.

### W4. “Two-source” evidence is weaker than the wording suggests

**Location:** p. 1, abstract and experimental overview; p. 2, Pool B and
representation paragraphs; p. 4, subsection titled “The Direction Persists
across Sources.”

**Problem:** One source is BEVCalib, whereas the other is described as
“I2PNet-derived.” The cited I2PNet work is a 2D--3D registration method for
vehicle localization, not a standard online LiDAR--camera extrinsic calibration
system. The manuscript does not explain in enough domain detail how its output
is converted into a physically valid sensor-extrinsic update, what coordinate
frame and temporal assumptions are used, or what “rank-0” means for either
source.

Moreover, the reported source-stratified results use models trained on the
combined population, and candidate-source metadata is included among the
features. Those results show that both strata contain the pooled direction;
they do not show source-independent learning, transfer, or robustness. The
manuscript says this in the body, but the subsection heading and repeated
“two-source” wording remain stronger than the evidence.

**Why it matters:** A balanced pair of proposal generators is not equivalent
to independent confirmation across calibration methods. If the second source
is an internal adapter or shares substantial upstream evidence with the first,
the apparent breadth is further reduced.

**Executable fix:** Add a candidate-provenance table specifying, for each
source, the original task, input evidence, transform parameterization,
coordinate frame, proposal-generation rule, ranking rule, and whether the
candidate can be applied as a sensor extrinsic without additional conversion.
Run source-blind models and train-on-one-source/test-on-the-other analyses.
Either add candidates from a dedicated modern calibration estimator such as
CalibBEV or UniCalib, or consistently call the current inputs “two proposal
generators” rather than evidence across two calibration methods. Rename the
subsection to “The pooled direction is observed within both source strata.”

**Severity:** Major.

### W5. The central asymmetry may be designed into the representation, and the manuscript is not result-frozen

**Location:** p. 2, representation paragraph; p. 4, paragraph beginning “At a
stricter \(m=0.005\)”; pp. 5--6, limitations; p. 1, title and contribution
paragraph.

**Problem:** The paper states that the 44-feature representation was
historically engineered with substantial attention to harm. Risk-tail and
boundary-damage features may therefore encode the primary harmful label far
more directly than the beneficial label. The reported asymmetry can be read as
evidence about this engineering history rather than about pre-writeback
information in general. No label-agnostic representation, newly frozen
confirmation scenes, or independent candidate population is used to separate
those explanations.

In addition, p. 4 states that the \(m=0.005\) refit “was running at result
freeze.” A paper under review should not describe a central robustness
experiment as still running. This is especially problematic because the label
margin materially changes the outcome composition.

**Why it matters:** The current strongest result may be real but
self-fulfilling: features optimized to detect harm detect harm better than
features not optimized to detect benefit. That is a useful project diagnosis,
but not yet a general scientific finding. The unfinished margin experiment
also makes the claimed evidence boundary visibly provisional.

**Executable fix:** Evaluate a compact, predeclared label-agnostic feature set
containing only candidate pose, estimator residual/confidence, and generic
cross-modal alignment evidence. If possible, freeze the representation and
metric before evaluating untouched scenes. Report how much of the
risk--utility gap remains. Complete and freeze the \(m=0.005\) analysis before
submission, or remove it from the claimed robustness story. Change
“establish a large risk--utility separability gap” to “observe a large gap in
the historically harm-oriented representation.”

**Severity:** Major.

## Detailed domain comments

### Title and abstract

The title, “Risk Is More Observable than Utility in LiDAR--Camera Calibration
Writeback,” is memorable but reads as a general law. The qualifiers arrive
only near the end of the abstract. A more accurate title would be:

> **Auditing Harm and Benefit Observability for Candidate LiDAR--Camera
> Calibration Writeback**

or, if the current evidence boundary is retained:

> **A BEVFusion-Specific Audit of \(R_0\) Harm and Benefit in
> LiDAR--Camera Calibration Writeback**

The abstract should state the custom proxy, single detector, and historically
harm-oriented representation before the headline AUC values. “Four frozen
model families” should be changed to “four model families fixed for the final
evaluation” unless the entire representation and model menu were predeclared
before outcome inspection.

### Introduction and contribution statement

The separation among calibration-state confidence, candidate confidence, and
action utility is the manuscript's strongest conceptual content. It should be
introduced as a problem decomposition, not presented as a new theory. The
contributions should be reordered:

1. an operational candidate-level keep/write audit with a strict information
   boundary;
2. a bounded empirical observation under one detector, proxy, representation,
   and candidate population;
3. an audit showing that the conclusion depends on effect semantics and
   margin; and
4. a distinction between candidate-bank headroom and executable
   identification.

Use “observe” rather than “establish,” and “operationalize” rather than
“formalize.” The current formulation is mathematically straightforward and
does not itself constitute a theoretical contribution.

### Literature review and theoretical positioning

Coverage is generally strong and includes the most important collision points:
*Cal or No Cal?*, online self-checking/recalibration, Xia et al., TransFusion,
GraphBEV, CalibBEV, UniCalib, SelectiveNet, learning to defer, conformal risk
control, and decision-focused learning. I do not see a fatal missing citation.

The problem is integration into the experimental argument. The manuscript
explains why each family is not identical to the proposed audit, but does not
test whether the signals exposed by those families already solve most of the
harm-ranking task. A one-page taxonomy plus direct simple baselines would be
more valuable than adding another list of citations.

Selective prediction and decision-focused learning currently function as
analogies. The paper neither reports a risk--coverage curve with a predeclared
cost nor trains a decision-focused objective. This is acceptable if the paper
stays a retrospective audit. If these frameworks remain prominent in the
motivation, the authors should add a cost-sensitive keep/defer/write analysis
or explicitly say that they provide only diagnostic evidence needed before
such a method can be built.

### Accuracy of the effect semantics

The formal keep/write comparison is correct, but the terminology should follow
the measured quantity. \(R_0\) harm is a loss of matched-ground-truth coverage
under the chosen thresholds; it is not complete detector harm, system risk, or
driving safety. “Utility” likewise means strict improvement of that proxy. The
paper should never use “safe” without the qualifier “under \(R_0\).”

The discreteness audit is useful because it rules out floating-point sign
noise, but a one-count change can still be inference variability or an
operationally negligible effect. The missing repeated-inference noise floor and
the strong margin sensitivity should be treated as central evidence, not only
as limitations.

### Interpretation of the two candidate sources

The manuscript should explain whether BEVCalib and the I2PNet-derived pipeline
propose the same physical object: a six-degree-of-freedom LiDAR-to-camera
extrinsic update at the same time index. If one source instead estimates
camera/vehicle localization and is algebraically converted into a sensor
extrinsic, that conversion is part of the scientific method and must be
documented. “Rank-0” also requires a domain definition: rank according to which
score, over what candidate bank, and using information available before
writeback?

The current within-source results are valid descriptive strata. They should
not be used as evidence of source transfer because source is visible to the
model and both sources occur in training.

### Domain significance of the candidate-specific audit

The audit has genuine domain value. It warns against a common deployment
assumption: that a plausible or confident calibration correction should be
applied automatically. It also suggests that a conservative harm veto may be
easier than benefit selection.

To become an AAAI main-track contribution, the paper needs to show that this is
more than a post-hoc diagnosis of one historical stack. The most persuasive
minimal package would be:

1. direct state-confidence and candidate-confidence baselines;
2. one positive-margin or official-metric confirmation;
3. one detector with a different fusion strategy; and
4. one source-blind or cross-source test.

Without that package, the work is better positioned as a careful empirical
finding, benchmark note, or negative-result study than as a general
calibration-writeback principle.

### Discussion and conclusion

The Discussion correctly separates safety generalization from effectiveness
generalization. Keep that distinction. However, the conclusion should not
repeat the unqualified phrase “risk is more observable than utility.” A
reviewer-safe final sentence would be:

> In the audited BEVFusion replay, zero-margin \(R_0\) labels, historical
> 44-feature representation, and two-generator candidate population, harmful
> updates were substantially more rankable than strictly beneficial updates.

This wording states exactly what the evidence establishes and leaves the
cross-detector, metric, and confirmation questions open.

## Required revision package before acceptance

1. **Claim repair:** narrow the title, abstract, contribution statement, and
   conclusion to the detector, proxy, representation, and candidate
   population actually evaluated.
2. **Nearest-work baselines:** compare against calibration-state,
   candidate-confidence, source-only, and pose-only signals.
3. **Effect validation:** complete a positive-margin refit and add an official
   or false-positive-aware detector effect.
4. **Architecture confirmation:** add a second fusion detector or explicitly
   make the entire paper BEVFusion-specific.
5. **Source audit:** document the I2PNet-derived transform and run source-blind
   and cross-source analyses.
6. **Submission freeze:** remove all “running at result freeze” wording and
   submit only fully frozen results.

## Questions for the authors

1. **I2PNet-derived proposal (pp. 1--2):** What exact output of I2PNet is used,
   and how is it converted into a time-aligned LiDAR-to-camera sensor-extrinsic
   update? Does the conversion use any downstream or post-writeback
   information?

2. **Operational meaning of \(R_0\) (pp. 2--3):** Why should an average of
   matched-ground-truth count losses across four center-distance thresholds be
   the primary writeback objective? Do the beneficial/harmful signs agree with
   official mAP/NDS deltas or a false-positive-aware metric?

3. **Closest practical baseline (pp. 1--2):** If a deployed estimator already
   exposes pose residual, uncertainty, or a calibrated/miscalibrated score,
   how much additional harm-ranking performance is provided by the proposed
   44-feature audit?

4. **Detector dependence (pp. 5--6):** On what fraction of candidates would a
   second fusion detector assign the same action-effect sign? What evidence
   supports treating the current asymmetry as a calibration-writeback result
   rather than a BEVFusion response characteristic?

5. **Representation history (pp. 2 and 5):** Which features were designed
   after inspecting harmful outcomes, and is there any scene or candidate set
   that was not used, directly or indirectly, during feature and metric
   development?

## Minor issues

- **p. 1, abstract:** Define “rank-0” or remove it from the abstract. It is not
  standard terminology across calibration methods.
- **p. 1, abstract:** Replace “harmful-versus-safe” with
  “\(R_0\)-harmful-versus-non-harmful.”
- **p. 1, contribution paragraph:** “The primary signs” is awkward; use
  “the primary nonzero effects” or “the signs of the primary effect.”
- **p. 2, Related Work:** BEVCalib and CalibBEV are different systems with
  easily confused names. Add one sentence making that distinction explicit.
- **p. 2, Pool B:** State whether the two proposals for a sample use identical
  sensor frames, timestamps, sweeps, and camera views.
- **p. 4, source subsection:** Replace “persists across sources” with
  “is observed within both source strata under joint training.”
- **p. 4, pending-refit paragraph:** Remove the sentence saying an experiment
  “was running at result freeze.” Complete it or state only which robustness
  claim is not evaluated.
- **p. 5, Discussion:** “Safety-oriented veto” should be “\(R_0\)-harm veto”
  unless actual system-safety costs are modeled.
- **Figures 2--3:** Use “\(R_0\) harm” and “\(R_0\) benefit” in axes and
  captions so figures remain interpretable when separated from the text.
- **References:** DeepFusion, GraphAlign, and MetaBEV would strengthen the
  architecture-dependence discussion if space permits, but direct experimental
  comparison with the already cited closest work is a higher priority than
  adding more citations.

