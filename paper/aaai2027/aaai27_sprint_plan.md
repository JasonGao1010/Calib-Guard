# AAAI-27 12-Day Sprint Plan

The active route is a critical empirical paper. RUDA, new selector design, and open-ended stage expansion are paused.

Official deadlines are 2026-07-21 for abstracts, 2026-07-28 for full papers, and 2026-07-31 for supplementary material and code, all at 23:59 UTC-12. AAAI-27 limits main content to seven pages and total length to nine pages, with pages after seven reserved for references: <https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/>.

## Phase plan

| Phase | Date | Main work | Deliverable | Exit condition |
|---|---|---|---|---|
| P0 | 07-16 | Freeze title, RQs, contributions, non-claims, evaluation and stop rules | research contract, claim map v2 | No unresolved change to the main question |
| P1 | 07-17 | Restore evidence entrypoints; reconstruct development/confirmation provenance | evidence manifest, scene split report | Every headline number has one source |
| P2 | 07-17 to 07-19 | Confirmation audit, I2PNet audit, clustered statistics | main result table, statistics report | Predeclared strong/weak/fail decision is possible |
| P3 | 07-18 to 07-20 | Multi-model observability audit | observability report, final plot data | Gap is stable or withdrawn |
| P4 | 07-17 to 07-20 | Literature matrix and scientific outline | literature matrix, paper blueprint | Novelty is separated from close work |
| P5 | 07-20 to 07-21 | Freeze results and write abstract | results manifest, final abstract | Abstract uses only frozen results |
| P6 | 07-21 to 07-24 | Rewrite Results and Methods first, then full paper | AAAI draft v2 | Complete seven-page official-template draft |
| P7 | 07-25 to 07-26 | Integrity audit and two review rounds | integrity report, review round 2 | No fatal issue; severe issues closed or demoted |
| P8 | 07-26 to 07-27 | Revision, page compression, figure and language QA | final candidate PDF | Every main claim is traceable |
| P9 | 07-28 | Anonymous and format checks; submission packaging | submission-ready package | PDF, source, metadata agree |
| Supplement | 07-29 to 07-31 | Extended tables, algorithms, audit details | supplementary PDF and code/data package | Main conclusions stand without it |

## WP1: provenance and confirmation split

1. Recover candidate ID, sample token, and scene token for every row used in Stage9/10 rule design, error analysis, and threshold selection.
2. Partition the 68,298 rows into development-visible, row-disjoint/scene-overlapping, scene-disjoint confirmation, and unresolved provenance.
3. Report accept count, beneficial/harmful/no-risk composition, beneficial recall, accept rate, and scene count for each partition.
4. Apply the same scene analysis to the fixed I2PNet rank0 pool without retuning the 186/0/0 policy result.
5. Prefer scene-disjoint confirmation in the main paper; keep the full pool as a retrospective audit.

## WP2: observability audit

- Freeze common legal features, splits, preprocessing, missing-value handling, and model families before the final run.
- Evaluate harmful-vs-safe and beneficial-vs-no-risk separately.
- Report AUC, AP, scene-clustered confidence intervals, top-k composition, clean prefixes, coverage curves, calibration, strata, five seeds, 10,000 scene bootstraps, and leave-one-scene-out.
- Treat the previously viewed Stage23–24 held-out results as retrospective/development evidence, not an untouched confirmation set.
- Keep the empirical route unless the time-bounded method exception in `research_contract.md` passes by 2026-07-19.

## WP3: statistical reliability

- Candidate-level binomial bound with an explicit dependence caveat.
- Scene bootstrap and leave-one-scene-out.
- Accepted-row concentration by scene and maximum single-scene contribution.
- Zero-contamination scene counts among scenes containing accepts.
- Paired BEVCalib/I2PNet scene comparison where common scenes are valid.
- Accepted update magnitude and reprojection shift to rule out near-zero no-op explanations.

## WP4: baselines and ablations

Main comparison pool:

- accept all;
- early positive gate;
- positive-only;
- remove local-risk veto;
- intermediate rule;
- remove secondary-risk;
- promote quality-like;
- same-feature linear and MLP;
- pairwise ranker;
- safety-first utility score;
- label-aware oracle, marked only as an upper bound.

The main paper will contain one primary/cross-source table, one baseline/ablation table, and one observability diagnostic figure or table.

## WP5: second-downstream stop-loss

Start only if all are true by 2026-07-17:

- a runnable checkpoint, data input, and official inference interface already exist;
- output-sensitivity preflight can finish within 12 hours;
- no large external reconstruction is needed;
- the 2026-07-20 result freeze is unaffected.

Otherwise record the second downstream as a limitation and stop spending sprint time on it.

## Literature and paper structure

The literature matrix covers online/targetless calibration, miscalibration detection, uncertainty-aware calibration, selective prediction/risk control, and counterfactual or safe intervention. Each core novelty sentence needs a verified primary source and checked DOI or publication page.

The manuscript is written in evidence order:

1. Results;
2. Method and audit protocol;
3. figures, tables, and captions;
4. problem formulation;
5. related work;
6. introduction;
7. discussion and limitations;
8. conclusion;
9. abstract.

Internal stage names do not appear in the paper. Every paragraph follows claim, evidence, and boundary. Explanation is not presented as observation.

## Completion definition

- Official AAAI-27 template and anonymous source package.
- Seven pages of main content; at most nine pages total.
- Title, abstract, prose, tables, figures, and claim map agree.
- Controller, cross-source, observability, and oracle evidence are traceable.
- 25–35 verified primary references.
- No unresolved fatal or severe review finding.
- No missing citation/reference, overflow, unreadable figure, or structured-artifact parse failure.
- Root narrative, state, artifact index, worklog, paper package, Git, and GitHub are synchronized.
