# Round-1 Perspective Review

## Reviewer Identity

Peer Reviewer 3 (Perspective): an autonomous-driving systems and safety-assurance
researcher reviewing the work from the standpoint of practical perception
integration, runtime decision making, interpretability, and reproducible system
evidence. I treat the statistical validity of the estimators as Reviewer 1's
domain and the completeness of the calibration literature as Reviewer 2's
domain.

## Overall Recommendation

**Major Revision**

## Confidence

**4 / 5.** The system and autonomous-driving implications are within my area of
expertise. I place less weight on the fine details of the statistical
estimators, which should be assessed independently by the methodology reviewer.

## Summary Assessment

The paper reframes LiDAR--camera calibration writeback as an action-specific
decision: whether to retain the current extrinsic or apply a proposed update
before the downstream detector effect is known. Its main empirical finding is
that, for one historical 44-feature representation, one BEVFusion-based
detector, and a two-source nuScenes candidate pool, harmful updates are much
more rankable than strictly beneficial updates. From a systems perspective,
this is a useful correction to the common assumption that an estimator's
confidence or geometric plausibility directly determines writeback utility.

The strongest aspect is the paper's unusually explicit separation among
diagnostic ranking, historical accepted-set composition, label-aware oracle
headroom, and deployable policy evidence. The tie analysis, night/dark
boundary, and end-to-end reproduction disclosure materially reduce the risk of
unsafe over-interpretation. The main weakness is that the practical conclusion
currently stops one step too early. High retrospective harm AUC does not yet
specify an operating point, system cost, temporal rule, or safety case, while
the representation was itself engineered with substantial attention to harm.
The full representation also depends on paired-source relations, making its
runtime assumptions narrower than the phrase "two candidate sources" may
suggest. A single detector and custom task-risk proxy further limit the
generality of the diagnosis. I would support the paper after substantial
revision that sharpens the claim, completes or removes unfinished analyses, and
turns the empirical asymmetry into a precise set of system-design implications.

## Strengths

### S1. The paper prevents a diagnostic result from being mistaken for a controller

The abstract explicitly calls the study an "offline, detector-specific,
candidate-level retrospective audit" and rejects online-controller,
cross-detector, and deployment claims (`main.tex`, lines 31--44). Figure 1 makes
the execution/evaluation boundary immediately legible. This is important in
autonomous-driving work, where a high offline discrimination score can easily
be misreported as a runtime safety guarantee.

### S2. The action-centric framing has real systems value

The distinction among calibration-state plausibility, candidate confidence,
and action utility (`main.tex`, lines 426--433) is conceptually useful beyond
this particular detector. It exposes a real integration failure mode: a
geometrically credible correction may still be neutral or harmful for the
downstream perception stack. This gives calibration and perception teams a
shared decision object rather than treating pose error and task utility as
interchangeable.

### S3. The top-k and tie treatment is operationally honest

The linear model's 1,251-sample cutoff tie is reported as non-threshold-
realizable, including the full tie composition and the range of possible
benefit and harm under arbitrary tie selection (`main.tex`, lines 391--397).
This is exactly the kind of detail that is usually hidden when a ranking is
converted into an apparent policy. The manuscript correctly refuses to present
the deterministic candidate-ID order as an executable result.

### S4. Adverse-condition and objective sensitivity are visible rather than buried

The night/dark degradation is named as a boundary, and the paper does not treat
description-derived lighting as measured illumination (`main.tex`, lines
364--371). The accepted-set composition is also shown to change under
alternative risk views and effect margins (`main.tex`, lines 272--279). These
analyses make the reader less likely to interpret the main AUC as
condition-invariant or objective-invariant.

### S5. Reproducibility is described in layers

The paper and accompanying reproducibility statement distinguish recomputable
derived statistics from missing candidate caches, incomplete historical policy
provenance, and non-portable external code state. This is a more useful
disclosure than a binary "code available" claim. It allows a reader to know
which conclusions can be audited now and which parts of the original pipeline
cannot be reconstructed.

## Weaknesses

### W1. The practical implication "a safety-oriented veto appears more plausible" is not yet an operational result

**Problem.** The Discussion moves from strong harm ranking to the possibility
of a conservative veto (`main.tex`, lines 417--424), but no harm-score
threshold, abstention coverage, false-veto cost, missed-harm rate, update
frequency, or temporal transition rule is evaluated. ROC--AUC and AP describe
ranking over a retrospective pool; they do not tell a vehicle integrator where
or whether to intervene.

**Why it matters.** In a runtime calibration system, unnecessary vetoes may
freeze a genuinely degraded calibration, while missed harmful writes may
degrade perception. Those costs are asymmetric and state-dependent. Without an
operating-point analysis, "more plausible" can still be read as a system
recommendation despite the paper's disclaimers.

**Suggestion.** Add a compact "Operational interpretation" paragraph or table
that maps each current result to what it does and does not authorize. Ideally,
report harm recall, false-veto rate, and retained coverage over a small set of
predeclared operating points or cost ratios, with scene-clustered uncertainty.
If no such analysis is added, replace "a safety-oriented veto appears more
plausible" with the narrower statement that the representation supports
retrospective harm prioritization and that a veto remains a future hypothesis.

**Severity.** Major.

### W2. The central asymmetry may primarily reflect representation design, and the paper does not yet explain what makes harm observable

**Problem.** The manuscript acknowledges that the 44-feature representation was
historically engineered with substantial attention to harm and contains
risk-tail and boundary-damage features (`main.tex`, lines 226--235 and
435--439). However, the paper provides no feature-family ablation, stable
importance analysis, or comparison with a task-neutral feature subset.

**Why it matters.** From a practical and interpretability perspective,
"harm is more observable than utility" has two very different readings:
(1) pre-writeback evidence generally contains asymmetric information, or
(2) a harm-oriented historical representation is better at recovering the
target it was designed around. The paper carefully avoids an
information-theoretic claim, but the title and headline result still invite the
broader reading.

**Suggestion.** Add a feature-family table and a scene-grouped ablation using
shared geometric/source-agnostic features versus harm-tail or
boundary-specific features. A cross-model permutation-importance stability
summary would also help identify the mechanism. If this analysis is not
feasible, narrow the title and contribution wording to "in a frozen
harm-oriented representation" and make the design-bias explanation part of the
main result rather than only a limitation.

**Severity.** Major.

### W3. The objective and detector scope are too narrow for the current headline without one stronger robustness bridge

**Problem.** All observability labels come from one BEVFusion-based detector and
the custom matched-ground-truth proxy \(R_0\). The alternative \(R_2\) and
\(R_5\) views are applied to the historical 332-row set, but the main
risk--utility observability experiment is not repeated under those objectives.
The manuscript also contains an unfinished status statement saying that the
\(m=0.005\) refit "was running at result freeze" (`main.tex`, lines 373--380).

**Why it matters.** A system engineer needs to know whether the asymmetry
survives a reasonable change in what "harm" means. The observed reversal of
107 accepted rows under \(R_5\) shows that this is not a cosmetic issue. A
single fusion architecture also prevents the result from supporting even a
weak cross-stack safety lesson.

**Suggestion.** Before submission, replace the running-status paragraph with a
completed, frozen result or remove the analysis from the manuscript. The
\(m=0.005\) scene-grouped refit is the minimum useful robustness bridge. A
second risk view or a second detector would materially improve AAAI-level
significance; if neither is possible, the title, abstract, and conclusion
should explicitly identify \(R_0\) and the BEVFusion-based detector as part of
the headline claim.

**Severity.** Major overall; the unfinished "running" statement is a
submission-blocking presentation issue.

### W4. The runtime input assumption is narrower than the paper-facing description suggests

**Problem.** The representation includes paired-source relations
(`main.tex`, lines 226--230), and the reproducibility statement records that
seven features require both candidate sources for every sample. The main paper
does not explain this operational dependency or its compute/availability
implications. The within-source numbers are subgroup evaluations of a model
trained with the combined two-source representation, as the manuscript
correctly notes (`main.tex`, lines 357--362); they are not evidence that either
upstream can be deployed alone.

**Why it matters.** Running two candidate generators may change latency,
resource use, failure modes, and the set of samples for which a score exists.
A reader could otherwise interpret the source-stratified results as robustness
to whichever estimator happens to be available.

**Suggestion.** State in the Methods and Limitations that the full diagnostic
requires paired proposals and quantify the seven paired-source features. Add a
simple system diagram annotation showing that both sources are prerequisites.
If a source-blind ablation is unavailable, explicitly say that single-upstream
operation is untested and avoid describing the source strata as practical
source robustness.

**Severity.** Major.

### W5. Top-500 is well audited but not operationally motivated, and external reproduction remains local-machine dependent

**Problem.** Figure 2a and the main discussion emphasize one candidate per
sample at \(k=500\), but no update budget or system capacity motivates 500.
The P3-v2 artifact contains multiple \(k\) values, yet the paper does not show
whether the neutral-dominated conclusion is stable across coverage. Separately,
the frozen derived tables can be recomputed only on the audited machine; large
derived artifacts are not guaranteed to be present in a clone, and
candidate-generation caches are missing.

**Why it matters.** A fixed \(k\) can look like a policy choice even when it is
only a diagnostic slice. External readers also need to distinguish "the authors
can rerun the analysis locally" from "an independent reviewer can reproduce
the result from the submitted artifacts."

**Suggestion.** Replace or supplement the single top-500 panel with a compact
top-50/100/200/500 or coverage curve, retaining explicit tie intervals. Add one
sentence in the paper distinguishing audited-machine reproducibility from
external artifact reproducibility. Before release, provide a manifest that
states exactly which frozen derived inputs are packaged, their hashes and
licenses, and which inputs remain unavailable. Reconcile the current
paper-facing artifacts as well: `claim_evidence_map.md` and
`p3_observability_report.md` still contain the older 1,497-row tie and older
top-500 compositions, while the manuscript and P3-v2 table use the
sample-constrained 1,251-row tie and 83/13/404 composition.

**Severity.** Major.

## Assumption Audit

### Explicit assumptions

- The detector-specific effect \(R(T_{\mathrm{prop}})-R(T_{\mathrm{base}})\)
  is an appropriate object for a retrospective decision audit. This is
  reasonable and clearly defined, but it is only one task proxy.
- Legal pre-writeback evidence may support different levels of harm and benefit
  ranking. The paper tests this carefully within its frozen representation.
- Scene-grouped OOF prediction is used as retrospective evidence, not untouched
  confirmation. This limitation is stated correctly.

### Implicit assumptions

- Both candidate sources and their paired relations are available at runtime.
  This is not a harmless implementation detail; it changes the deployable input
  surface.
- Candidate-level immediate detector effect is informative about sequential
  calibration operation. The paper disclaims sequential validation, but its
  practical motivation still leans on this bridge.
- A custom missed-ground-truth proxy captures the operational costs that matter
  to an autonomous-driving stack. The \(R_5\) reversal shows that this
  assumption is unsettled.
- Historical feature engineering has not predetermined the direction of the
  main comparison. The current disclosure is honest, but an ablation is needed
  to evaluate this assumption.

### Paradigmatic assumptions

The study equates "observable" with rank-separable under a frozen supervised
representation and model menu. That is a defensible empirical definition, but
it is narrower than causal observability, physical identifiability, or runtime
monitorability. The manuscript should state this definition once in plain
language so that readers from controls, robotics, and safety engineering do not
import a stronger meaning.

## Practical Impact Assessment

### Is the diagnosis practically meaningful?

Yes, within a narrow role. The result warns calibration teams not to convert
pose confidence directly into writeback decisions and suggests an asymmetric
architecture: preserve the baseline by default, investigate harm-oriented
screening, and treat benefit selection as unresolved. That is a useful system
design lesson even without a new estimator.

It is not yet an actionable controller. The paper supplies no threshold,
temporal policy, cost model, latency analysis, failure-recovery behavior, or
prospective validation. Its practical contribution is therefore a diagnostic
and evaluation protocol, not a runtime component.

### Stakeholders and failure consequences

- **Perception and calibration engineers** gain a clearer contract between
  estimator confidence and downstream action utility.
- **Vehicle safety and validation teams** need operating-point and
  adverse-condition evidence before any harm score enters a safety case.
- **Researchers comparing calibration methods** should not treat \(R_0\)
  benefit as physical calibration improvement or official nuScenes quality.
- **Road users** bear the consequence if high retrospective AUC is
  over-interpreted as certification. The night/dark degradation is especially
  relevant because weaker monitoring under adverse visibility can concentrate
  risk in precisely the conditions where perception is already fragile.

### Cross-disciplinary connections that would strengthen the paper

The work could be connected more explicitly to runtime assurance and safety
cases: an unverified learned monitor may propose a veto, but a deployment claim
requires a hazard model, operating design domain, threshold-validation
protocol, and fallback behavior. Off-policy evaluation and decision theory also
offer useful language for separating retrospective action-effect labels from
prospective policy value. These connections would help AAAI readers understand
why the paper matters beyond one calibration pipeline without pretending that
the missing guarantees have already been obtained.

## Reader Usability and Figure Assessment

- **Figure 1 is effective.** It communicates the most important boundary before
  the reader reaches the statistical results.
- **Figure 2 is readable and appropriately imbalance-aware.** Panel (c) should
  retain the words "subgroup, not transfer" in either the caption or nearby
  text because the paired-source representation makes this distinction
  unusually important.
- **Figure 3 handles the tie honestly.** A multi-\(k\) or coverage view would
  make it more useful to practitioners than the single top-500 slice.
- **The manuscript is dense but coherent.** Pool A and Pool B are carefully
  separated, although the identical row count still imposes avoidable
  cognitive load. A one-row comparison table could reduce rereading.
- **The title remains broader than the evidence.** A safer alternative would be
  "Risk Is More Observable than Utility in a Retrospective LiDAR--Camera
  Calibration Writeback Audit" or wording that names the frozen
  representation.

## Acceptance Impact of the Requested Boundaries

| Boundary | Effect on AAAI acceptability | Perspective verdict |
|---|---|---|
| Single downstream detector | High external-validity penalty | Not fatal for a clearly bounded empirical paper, but the current headline needs a stronger scope qualifier or one second-stack bridge. |
| Offline retrospective design | High confirmation and practical-feasibility penalty | Compatible with a diagnostic contribution; incompatible with controller or safety claims. |
| Historical harm-oriented representation | High alternative-explanation penalty | The largest threat to the broad interpretation of the title; ablation or stronger narrowing is needed. |
| Top-k and score ties | Mostly a strength, with one remaining usability gap | Tie handling is exemplary; the arbitrary \(k=500\) choice needs coverage sensitivity or an explicit diagnostic rationale. |
| Missing end-to-end reproduction | Medium-to-high reproducibility penalty | Does not invalidate frozen derived statistics, but prevents a strong independent-reproduction claim and should be visible in the main paper. |
| Paired two-source feature dependency | High practical-feasibility penalty | Must be disclosed as a runtime prerequisite; within-source subgroup performance is not single-source transfer. |

## Required Revisions Before Re-Review

1. Replace the "running at result freeze" paragraph with a frozen verified
   result or remove it from the submission.
2. State clearly that the 44-feature diagnostic requires both candidate sources
   and that the reported source strata do not test single-source deployment.
3. Narrow the title/headline claim or add a feature-family ablation that tests
   whether the asymmetry survives removal of harm-oriented features.
4. Add a concise operational-meaning section that separates retrospective harm
   ranking from a validated veto and names the missing threshold, cost,
   temporal, and fallback evidence.
5. Show top-k/coverage sensitivity with tie-aware uncertainty rather than
   relying on a single unexplained \(k=500\) slice.
6. Reconcile the P3 and P3-v2 paper-facing artifacts so that top-k counts and
   tie-block size have one current authority.
7. Make the local-versus-external reproducibility boundary explicit in the main
   paper and submission manifest.

## Questions for the Authors

1. What concrete runtime decision, if any, do the authors envision for the
   harm score, and which asymmetric costs would determine its operating point?
2. Are both BEVCalib and I2PNet-derived proposals required for every score at
   runtime? What happens when one upstream is unavailable or too expensive to
   run?
3. Does the risk--utility gap persist after removing the harm-tail and
   boundary-damage feature families, or under the completed \(m=0.005\) refit?
4. Which exact derived inputs will an external AAAI reviewer receive, and which
   headline results can be reproduced from those packaged files without access
   to the authors' audited machine?

## Minor Issues

- Define "observable" explicitly as retrospective rank separability the first
  time it appears.
- Replace the phrase "running at result freeze"; experimental status text
  should not remain in a submission manuscript.
- State why \(k=500\) was chosen, even if it is only a conventional diagnostic
  budget.
- Consider labeling Figure 2(c) as "combined-model subgroup evaluation" to
  prevent a transfer interpretation.
- The source documents should use one notation for "no-risk change" versus
  "neutral" and explain that the margin-defined neutral class differs from
  exact zero at \(m=0\).

## Perspective Dimension Scores

| Dimension | Score | Assessment |
|---|---:|---|
| Practical significance | 74 / 100 | The decision framing is valuable, but actionable system implications are incomplete. |
| Reader usability | 84 / 100 | Strong figures and unusually clear claim boundaries. |
| Interpretability | 58 / 100 | The paper shows that separation exists but not which evidence creates it. |
| Cross-stack and objective validity | 47 / 100 | One detector, one primary proxy, retrospective feature design, and no source-independent test. |
| Reproducibility transparency | 78 / 100 | The disclosure is strong; independent end-to-end reproduction is not available. |
| Safety communication | 90 / 100 | Non-claims, tie handling, and adverse-condition caveats are exemplary. |
| **Overall perspective score** | **70 / 100** | **Promising critical empirical paper; major revision required.** |
