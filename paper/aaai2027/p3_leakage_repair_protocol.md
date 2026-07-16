# P3 Leakage-Repair Protocol

Status: frozen after the Round-1 devil review on 2026-07-16 and before the
corrective full rerun.

## Why the first P3 result is invalid

The first P3 audit treated `coverage_category` as a legal pre-writeback
feature. Its historical definition reads `R0_label_for_audit` directly and
also uses R1/R5 audit labels. On the rank-0 pool, the category
`true_harmful_like` contains 5,043 harmful rows and no beneficial or no-risk
rows. Scene grouping, nested fitting, and bootstrap resampling cannot repair a
row-level label-derived input.

All first-run P3, P3-v2, figure, and manuscript statistics that used the
44-feature schema are invalidated. They remain provenance only and cannot be
cited as scientific evidence.

## Corrective scope

- Input table and row population remain fixed:
  `outputs/stage23b_prewriteback_evidence_table.csv`,
  SHA-256
  `1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c`.
- Population remains 68,298 rank-0 rows, 34,149 samples, 850 scenes, and two
  proposal generators.
- Labels remain 5,130 beneficial, 6,015 harmful, and 57,153 no-risk under the
  zero-margin R0 protocol.
- The five outer scene folds, four inner scene groups, model families,
  hyperparameter menus, fit seeds, and task definitions remain unchanged.
- `coverage_category` is removed. The corrective schema has 43 features:
  30 numeric and 13 categorical, with schema SHA-256
  `626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034`.
- The unified Stage23-B table may retain `coverage_category` as historical
  audit metadata, but it is removed from `EXECUTION_FEATURE_COLUMNS` and is
  registered as a forbidden label-derived key.

## Additional scoring repairs

Two Round-1 methodology findings are repaired in the same rerun:

1. the modified-Huber linear model uses its raw `decision_function` for
   ranking instead of the clipped `predict_proba` transformation;
2. the small MLP disables row-level internal early stopping, so all validation
   used for model choice remains scene-grouped.

Raw linear margins are not probabilities. Brier score and ECE are therefore
reported as not applicable for that model; ROC-AUC and AP use the raw ranking
score.

## Evaluation and reporting

The corrective run must:

- complete all four learned families, five outer folds, and five fit seeds;
- write first to an explicit staging directory;
- verify the 43-feature schema and forbidden-key registry;
- preserve paired candidates within scene folds;
- report the original scene-macro statistics as retrospective diagnostics;
- feed a separate post-hoc pooled scene-clustered reanalysis;
- propagate both within-sample and global-cutoff score ties;
- run the inclusive absolute-effect-margin 0.005 retraining only after the
  zero-margin corrective result passes integrity checks.

Canonical publication requires an explicit `--publish-canonical` run and an
independent audit of the staged hashes. No old 44-feature result may be reused
to fill a missing corrected statistic.

## Claim boundary

Even a successful corrective rerun remains a post-development,
representation-specific, single-detector retrospective audit. It cannot
establish an online controller, deployment safety, information-theoretic
observability, cross-detector generalization, or source-independent operation.
