# Round-1 Editor-in-Chief Assessment

Role: editor-in-chief simulation  
Target: AAAI-27 Main Technical Track  
Review date: 2026-07-16

## Editorial summary

The manuscript presents a careful retrospective audit of LiDAR--camera
calibration writeback. Its central observation is that, within a frozen
historical representation and four model families, harmful proposals are much
easier to rank than proposals producing strict detector benefit. The paper also
shows that a historically clean accepted set is sensitive to the risk view and
minimum effect margin.

The submission is unusually honest about its evidence boundaries. It does not
claim a new calibration estimator, an executable controller, a conformal
guarantee, cross-detector transfer, or end-to-end perception reproducibility.
That discipline is a strength. The principal editorial question is whether the
remaining contribution is broad and conclusive enough for the AAAI main track.

## Significance and originality

The candidate-specific keep/write formulation is a meaningful distinction from
calibration-state monitoring and pose correction. The empirical separation
between harm screening and benefit identification is potentially useful for
designing conservative update systems. However, the finding is tied to a
historically harm-oriented representation, one dataset, one downstream
detector, and retrospectively inspected scenes. The paper therefore offers a
diagnosis and evaluation framework more than a general method.

## Evidentiary status

The pooled scene-clustered statistics, class-imbalance reporting, sample-level
top-k audit, tie analysis, and label sensitivity are appropriate. Three issues
must be resolved before submission:

1. The manuscript currently states that the `m=0.005` refit was still running.
   A paper should either include the frozen result or remove the unfinished
   experiment from its result narrative.
2. The headline AUC gap compares two deliberately different binary tasks and
   different evaluation populations. This is scientifically permissible, but
   the text must say so directly and avoid suggesting a paired difference
   between commensurate probability-estimation problems.
3. The title is broad relative to the evidence. The abstract and conclusion
   contain the required qualifiers, but the final title or subtitle should make
   the empirical scope unmistakable if the authors retain the current wording.

## Editorial decision

**Current decision: weak reject, suitable for resubmission after major
revision.**

This is not a rejection of the core result. It reflects an unfinished frozen
robustness experiment and a risk that the headline can be overgeneralized
beyond the audited representation. A revised version can become competitive if
it:

- completes and audits the predeclared minimum-effect refit;
- incorporates independent methodology and domain-review corrections;
- keeps the historical 332 rows as a metric-specific retrospective case only;
- states the task-population difference adjacent to the primary table;
- preserves the single-detector, post-hoc, non-deployment boundary throughout;
- passes an automated anonymous-template, citation, figure, and evidence-hash
  audit.

No new selector, controller threshold, detector-scale engineering, or
unfrozen feature design is required for this revision. Those additions would
change the scientific question and would not repair the current evidentiary
boundary.
