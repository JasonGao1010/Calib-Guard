# Round-1 Methodology Review

## Reviewer identity

Peer Reviewer 1 (Methodology): specialist in scene-grouped machine-learning
evaluation, clustered resampling, selective prediction, and reliability
assessment for autonomous perception systems.

## Recommendation

**Weak Reject / Major Revision**

## Confidence

**5 / 5.** The review is based on the current manuscript source, the compiled
paper, the frozen P1/P2/P3 reports, the P3-v2 statistical audit, the fold and
feature manifests, the OOF score table, and the relevant analysis code.

## Summary assessment

This is a careful retrospective audit of calibration writeback rather than a
new online controller. The central zero-margin result is supported within its
declared scope: on the frozen two-source rank-0 population, with the historical
44-feature representation, the fixed BEVFusion-based evaluator, and the four
reported model families, harmful-versus-safe ranking is consistently much
stronger than beneficial-versus-no-risk ranking. I found no direct outer-fold
scene leakage, no mismatch in the two 68,298-row population counts, no error in
the inclusive margin definition, and no arithmetic discrepancy in the reported
pooled AUC/AP, clustered intervals, 332-row composition, or oracle counts.

The paper is also unusually candid about the missing Stage10 provenance,
post-selection of the 332 rows, the label-aware nature of the oracle, the
single-detector boundary, and the lack of end-to-end reproduction. Those
qualifications prevent several otherwise fatal overclaims.

The remaining concerns are still substantial for AAAI. Most importantly, the
44-feature representation was developed with access to the same historical
scenes and harm labels later used in the OOF audit. Scene-grouped model fitting
does not remove this representation-level adaptivity. The manuscript also
presents a post-hoc pooled clustered analysis as the primary statistical audit,
although the frozen P3 protocol predeclared scene-macro inference. The two
binary tasks do not use symmetric comparison populations, the linear-margin
top-\(k\) tie is partly created by a clipped score transformation, and the
current tie audit does not propagate equal-score uncertainty through the
within-sample candidate choice. These issues do not overturn the narrow
zero-margin empirical direction, but they weaken the interpretation and make
several prominent statements look more general than the evidence warrants.

The pending \(m=0.005\) refit is not itself a fatal defect because the paper
correctly withholds its result. The current evidence supports only the declared
zero-margin \(R_0\) diagnosis; robustness across meaningful effect margins
remains open.

## Strengths

### S1. The action-effect question and information boundary are well defined

The formulation on p. 2, “Candidate-Specific Action Effect,” cleanly separates
the current transform, a candidate transform, the keep/write action, and the
offline detector effect. Figure 1 and the surrounding text explicitly exclude
ground truth, post-writeback scores, effect labels, historical actions, and
oracle choices from model inputs. This is the correct methodological boundary
for evaluating a pre-writeback score.

### S2. Direct scene leakage is controlled in the outer evaluation

The split paragraph on p. 3 assigns all rows from a scene to one of five outer
folds and keeps the two source candidates for each sample together. The frozen
artifacts confirm 850 scenes, 170 scenes per outer fold, two candidates per
sample, and no sample or scene crossing folds. The selected configuration is
evaluated only on the held-out outer fold. This supports an honest OOF estimate
of the fixed training procedure, subject to the earlier representation-design
bias discussed below.

### S3. The effect-label audit is precise and appropriately cautious

The label definition on p. 2 correctly treats exact zero as neutral at
\(m=0\), and uses inclusive thresholds \(\Delta R\leq-m\) and
\(\Delta R\geq m\) for \(m>0\). The p. 3 sensitivity results match the frozen
audit: Pool B changes from 5,130/6,015/57,153 at \(m=0\) to
4,434/5,303/58,561 at \(m=0.005\), while the historical 332 rows become
296/0/36. The manuscript also states that no repeated-inference noise floor is
available. This is an appropriate distinction between numerical discreteness
and operational significance.

### S4. The clustered pooled analysis is mechanically sound within its scope

The p. 3 statistical paragraph and Table 1 on p. 4 use scene-cluster
resampling, recompute pooled ROC--AUC, AP, prevalence, and AP lift within each
replicate, and use the same sampled scenes for the risk-minus-utility gap.
Candidate and sample dependence are therefore contained within the scene
cluster. The reported intervals and point estimates match the frozen P3-v2
artifacts. The manuscript also correctly states that the five fit seeds form
one ensemble score and are not independent replications.

### S5. The 332-row and oracle analyses are kept separate from method accuracy

The p. 5 paragraphs on the historical 332 rows and the offline oracle make the
right distinctions. The binomial upper bounds are described as conditional,
post-selected summaries rather than deployment guarantees. The oracle is
explicitly beneficial-only by construction and is used only to quantify
candidate-bank headroom. Neither result is substituted for a legal learned
selector.

## Weaknesses

### W1. Outcome-informed feature development remains the main internal-validity threat

**Location:** p. 1, Introduction, paragraph beginning “We conduct a
retrospective study”; pp. 2--3, “Representation, Tasks, and Splits,” first
paragraph; p. 6, limitations paragraph beginning “Third, the study is
offline.”

**Problem:** The 44-feature vector is frozen before the final P3 model run, but
it was historically engineered with substantial attention to harm using the
same scene and label history. Several fields are themselves outputs of earlier
risk-oriented design choices, including gate indicators, risk-tail summaries,
and a historical safe score. The OOF split prevents the final classifiers from
directly seeing an outer scene's labels during fitting, but it cannot make the
feature definition independent of those labels.

**Why it matters:** The very large harm AUC may partly measure successful
adaptive feature engineering for harm, while the utility task receives no
equally developed representation. The paper can establish that this
historically optimized representation encodes harm better than benefit. It
cannot establish a more general asymmetry in what is observable before
writeback. The current title and the word “establish” on p. 1 remain broader
than this design supports, even though later limitations narrow the claim.

**Required revision:** Provide a feature-lineage table stating when each
feature family was created, which scenes and labels were visible, and whether
any scenes were untouched by representation development. If no untouched
scenes exist, consistently label the study as a post-development retrospective
audit in the title, abstract, contribution statement, Table 1 caption, and
conclusion. A stronger paper would freeze a label-agnostic or predeclared
representation and evaluate it on independent scenes.

**Severity:** Major.

### W2. The reported “paired gap” compares different tasks, and the pooled inference is post-hoc

**Location:** p. 3, task-definition paragraph and statistical-audit paragraph;
p. 4, first results paragraph and Table 1; p. 6, limitations.

**Problem:** Harm is evaluated as harmful versus beneficial-plus-no-risk on all
68,298 rows. Utility is evaluated as beneficial versus no-risk after excluding
harmful rows. Their AUCs therefore have different negative classes and
different evaluation populations. Resampling the same scenes makes the metric
difference paired with respect to scene composition, but it does not turn the
two AUCs into the same estimand. In addition, the frozen P3 protocol
predeclared scene-macro AUC inference, whereas the pooled scene-cluster
bootstrap and AP-lift analysis were added as a post-hoc P3-v2 audit. The
manuscript currently calls the latter “the primary statistical audit” without
identifying it as post-hoc.

**Why it matters:** Part of the gap could arise from the task construction
rather than an intrinsic difference between harm and benefit observability.
The post-hoc pooled analysis is statistically reasonable and agrees in
direction with the original scene-macro analysis, but readers need to know
which quantities were predeclared. Otherwise the analysis history appears
cleaner than it was.

**Required revision:** Report at least one symmetric sensitivity comparison,
such as harmful versus no-risk and beneficial versus no-risk, with the same
scene-clustered inference. Retain both the predeclared scene-macro result and
the post-hoc pooled result, explicitly naming the latter as a corrective or
supplementary reanalysis. Describe the gap as a paired scene-bootstrap
difference between task-specific ranking metrics, not as a paired
candidate-level effect.

**Severity:** Major.

### W3. The linear-model tie is partly a scoring artifact, and the tie audit is only one-level

**Location:** p. 1, abstract sentence beginning “Utility rankings remain”;
p. 4, Figure 2 caption; p. 5, paragraph beginning “The linear model's
candidate-ID ordering.”

**Problem:** The linear model uses modified-Huber SGD but obtains the ranking
score through `predict_proba`. For this loss, scikit-learn clips the raw
decision function to \([-1,1]\) before mapping it to \([0,1]\). The resulting
OOF table contains 1,497 utility rows exactly at score 1.0. Thus, the prominent
1,251-sample cutoff tie is partly induced by the score transformation rather
than necessarily by the underlying linear ordering.

The sample-constrained audit also first resolves equal-scoring source
candidates within a sample using candidate ID and only then audits the global
top-\(k\) cutoff tie. A direct check of the frozen OOF table finds 955
within-sample utility-score ties for the linear model, 110 of which have
different labels. At score 1.0, 246 samples have both source candidates tied.
Consequently, the reported exact-\(500\) ranges of 0--219 beneficial and 0--29
harmful are conditional on the earlier candidate-ID winner choice. They do not
cover the full two-level tie uncertainty.

**Why it matters:** The claim that the linear model cannot realize an exact
top-500 threshold remains true for the reported clipped score, but it should
not be presented as evidence about linear-margin information content. The
current uncertainty ranges are also incomplete for an operational one-action-
per-sample rule.

**Required revision:** Recompute ranking metrics with the raw
`decision_function`, or justify and name the clipped modified-Huber score as
the intended estimator. Propagate ties in two stages: enumerate permissible
within-sample winners first, then audit the global cutoff block. Update the
abstract, Figure 2, and p. 5 ranges accordingly. Calibration metrics, if
retained, should use a separately calibrated score rather than forcing the
ranking score to serve both purposes.

**Severity:** Major for the linear-model and tie-specific claims; it does not
invalidate the multi-model zero-margin direction.

### W4. Model selection and uncertainty remain conditional on a narrow training procedure

**Location:** p. 3, split paragraph; p. 4, Table 1 caption; p. 6, paragraph
beginning “Third, the study is offline.”

**Problem:** Hyperparameters are selected on one deterministic inner
scene-held-out group rather than a full inner cross-validation, and selection
uses only the first fit seed. During the outer-training refit, the MLP performs
row-level internal early stopping, so paired candidates and scenes can be split
between its internal fit and validation rows. This does not leak the outer test
fold, but it breaks the otherwise scene-grouped training discipline. Finally,
the reported scene-bootstrap intervals resample frozen OOF predictions; they do
not refit the models and therefore omit feature-development, hyperparameter,
fold-model, and training-randomness uncertainty.

**Why it matters:** The outer estimates remain valid for this exact,
pre-specified training algorithm, but the confidence intervals are conditional
and should not be read as full uncertainty for retraining the method. The
single inner holdout and first-seed selection may also make the chosen
configuration unnecessarily sensitive to one partition or stochastic fit.

**Required revision:** Use scene-grouped early stopping or disable early
stopping and tune the epoch budget inside the scene-grouped inner procedure.
Report sensitivity to rotating the four inner groups, or explain why the small
two-value hyperparameter menus make the single holdout adequate. Include the
existing per-seed metric ranges in the paper or supplement. Label the current
intervals as conditional scene-composition intervals over frozen OOF
predictions.

**Severity:** Major for uncertainty interpretation; moderate for the observed
direction because all reported model families and outer-fold results preserve
the gap.

### W5. The two evidence populations are not independent, and external reproduction is not yet possible

**Location:** p. 2, “Two Populations and One Downstream Evaluator”; p. 5,
historical-332 and oracle paragraphs; p. 6, reproducibility paragraph.

**Problem:** The manuscript correctly says that Pool A and Pool B have
different roles despite both containing 68,298 rows. It does not state that
they overlap in 34,149 BEVCalib rank-0 candidates. Pool A is the 68,298-row
BEVCalib rank-0/rank-1 bank; Pool B contains those 34,149 BEVCalib rank-0 rows
plus 34,149 I2PNet rank-0 rows. P1/P2 and P3 are therefore linked evidence
surfaces, not independent replications. The historical 332 rows also span both
BEVCalib ranks and are reconstructed from a later table after the original
policy lock and development split were lost.

The manuscript is honest that end-to-end reproduction is false. At present,
however, an external AAAI reviewer cannot reproduce even the complete derived
analysis from a clean clone unless the ignored frozen tables and OOF scores are
packaged. Candidate caches are missing, and several external repositories have
uncommitted historical patches.

**Why it matters:** Without explicit overlap, “separate label audit” can be
misread as independent corroboration. Without a portable artifact, the
methodological checks remain internally auditable but not externally
reproducible.

**Required revision:** Add a compact population/provenance table showing
sources, ranks, sample counts, row counts, exact overlap, and permitted claims
for Pool A, Pool B, the 332 rows, and the oracle bank. Package the legally
redistributable frozen derived inputs, hashes, environment lock, and patch
manifests needed to rerun P1/P2/P3/P3-v2. If this cannot be done before
submission, use “internally rerunnable on the audited machine,” not
“reproducible,” for the derived pipeline.

**Severity:** Major for reproducibility and evidence independence; not an
arithmetic defect in the current results.

## Detailed methodological comments

### Research question and design

The research question is answerable as a bounded retrospective question. The
methods support: “Does this historical representation rank harmful proposals
more reliably than strict-benefit proposals under the zero-margin \(R_0\)
effect definition?” They do not support an information-theoretic, causal, or
deployment-level claim about calibration writeback in general.

### The two 68,298-row pools

The counts and roles are internally consistent. Pool A is the BEVCalib
candidate bank used for label recovery and retrospective controller
composition. Pool B is the two-source rank-0 common-input bank used for P3.
Their identical row totals are indeed coincidental, but their 34,149-row
BEVCalib rank-0 overlap should be explicit. Results from the two pools must not
be described as independent validation.

### Scene grouping and candidate dependence

The outer grouping is correct and keeps both candidates from a sample in the
same fold. Scene-level resampling is an appropriate choice because it also
contains sample-level and candidate-level dependence. The MLP's internal
row-level validation is the only clear break from the otherwise consistent
grouping policy.

### Statistical reporting adequacy

**Assessment: Needs Improvement.** AUC point estimates and scene-clustered
intervals are reported correctly. AP lift is preferable to comparing raw AP
under different prevalences, but Table 1 omits the AP and AP-lift intervals
that already exist in the statistical artifacts. The paper should also report
fit-seed ranges and state that all bootstrap intervals are conditional on the
frozen OOF predictions. No multiplicity claim should be attached to the
source/night subgroup scans.

### The historical 332 rows

The paper's current wording is acceptable only because it repeatedly labels the
set post-selected and provenance-incomplete. The 0/332, 0/308, and 0/193
binomial calculations should remain descriptive. Resampling observed all-clean
scenes cannot estimate unseen contamination, and the 332 rows must not be used
as validation of the learned P3 scores.

### Oracle analysis

The oracle interpretation is correct. The 4,400-sample BEVCalib top-\(m\)
headroom and 6,280-sample two-source top-\(m\) headroom show that useful
candidates exist in the bank. They do not show that the representation can
identify them before observing outcomes. The phrase “beneficial-only by
construction” should remain adjacent to every oracle number.

### Current conclusion support

The current evidence supports the following narrow conclusion:

> Under the zero-margin \(R_0\) definition, the historically developed
> 44-feature representation and frozen four-family model menu rank harmful
> proposals substantially better than beneficial proposals on the observed
> two-source nuScenes scene population.

It does not yet support margin-robust observability, an intrinsic
risk-versus-utility law, an executable selective policy, cross-source training
transfer, cross-detector effectiveness, sequential writeback reliability, or
external deployment safety.

## Questions for the authors

1. **Feature-development exposure (pp. 2--3):** Which of the 850 P3 scenes and
   labels were visible when each of the 44 feature families, gate thresholds,
   and the historical safe score were designed? Is any scene set genuinely
   untouched at the representation level?

2. **Task comparability (p. 3 and Table 1):** Why is harm defined against
   beneficial-plus-no-risk while benefit is defined only against no-risk? Will
   the authors report scene-clustered harmful-versus-no-risk and
   beneficial-versus-no-risk results on symmetric task populations?

3. **Linear score and ties (pp. 4--5):** Why is modified-Huber
   `predict_proba`, which clips the decision margin, used for ranking? How will
   the authors account for equal-scoring source candidates within a sample
   before computing the global cutoff-tie range?

4. **External artifact boundary (p. 6):** Which frozen derived inputs and
   external-code patches can legally be packaged so that a reviewer can rerun
   P1/P2/P3/P3-v2 from a clean clone? If they cannot be packaged, what exact
   level of reproduction will be claimed?

## Minor issues

- **p. 2, Pool A paragraph:** State explicitly that Pool A contains the two
  BEVCalib ranks and that Pool B shares its 34,149 rank-0 BEVCalib rows.
- **p. 3, statistical-audit paragraph:** Replace “primary statistical audit”
  with wording that distinguishes the predeclared scene-macro analysis from
  the post-hoc P3-v2 pooled cluster bootstrap.
- **Table 1, p. 4:** Add AP or AP-lift 95% intervals, or point readers to a
  clearly identified supplementary table.
- **Figure 2 and p. 5:** Mark the linear-model composition and reported ranges
  as conditional on candidate-ID resolution of within-sample ties until the
  two-level audit is completed.
- **p. 4, pending \(m=0.005\) paragraph:** The current wording is appropriately
  conservative. Do not replace it with preliminary numbers until all folds,
  model families, seeds, and clustered audits are complete.
- At review time, `main.tex` was newer than `main.pdf`. A clean temporary build
  of the current source also left the two newly added calibration citations
  unresolved. Regenerate the submission PDF from the final source and
  bibliography before the next review round.
