# P3 Scene-Grouped Observability Protocol

Status: frozen before the P3 run on 2026-07-16.

This protocol is the authority for the final retrospective observability audit. It does not restore an untouched test set. Its purpose is to replace the repeatedly viewed Stage24 split with scene-grouped out-of-fold estimates whose model selection is confined to the corresponding outer-training scenes.

## Scientific question

Using only evidence available before writing an extrinsic update, compare:

1. harmful versus safe, where safe combines beneficial and no-risk updates;
2. beneficial versus no-risk.

The audit asks whether harmful-risk remains more observable than strict utility across model families, random seeds, scene folds, candidate sources, and scene resampling.

## Frozen data scope

- Primary input: `outputs/stage23b_prewriteback_evidence_table.csv`.
- Input SHA-256: `1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c`.
- Pool: rank0 common-input rows only.
- Expected scope: 68,298 rows, 34,149 samples, 850 scenes, two candidate sources.
- Expected labels: 5,130 beneficial, 6,015 harmful, and 57,153 no-risk.
- Each scene is assigned to exactly one outer fold. The two source candidates for a sample always remain together.

The full 136,596-row top-m bank is excluded because I2PNet rank1 does not have the complete scene assignment and legal-feature trail required by the common-input audit. Separate offline labels, where available, do not repair that execution-feature gap. Missing fields will not be imputed or reconstructed from oracle choices.

## Legal information boundary

The model receives the Stage23B execution-feature columns except `scene_split` and the constant rank field. Candidate IDs, sample IDs, scene IDs, offline effect labels, `DeltaH`, downstream metrics, old policy actions or buckets, source-relation labels, and oracle choices are forbidden.

Candidate source metadata is allowed because it exists before writeback. Scene identity and nuScenes descriptions are evaluation metadata only. They are used to form folds and strata, never as model inputs.

## Scene-grouped nested evaluation

- Outer audit: five scene-disjoint folds. The 850 scene names are SHA-256 sorted with salt `aaai_p3_outer_v1` and assigned round-robin, yielding 170 scenes per fold.
- Inner selection: for each outer fold, its training scenes are independently SHA-256 sorted with an outer-fold-specific salt and assigned round-robin to four groups. Group 0 is the inner validation set; groups 1-3 are the inner fit set.
- Hyperparameter selection is task-specific and model-specific, uses inner ROC-AUC only, and never sees the outer fold.
- After selection, the model is refit on all outer-training scenes and evaluated once on the outer fold.
- Five fixed training seeds are used: 20260716-20260720. Hyperparameters are selected with the first seed and then held fixed across all five refits.
- Final candidate scores are out-of-fold scores. The primary ranking uses the mean across the five seed-specific out-of-fold scores; seed dispersion remains visible in the statistical tables.

This is a systematic retrospective audit. It is not an untouched confirmation experiment.

## Frozen model families

All learned families use the same legal feature columns and the same missing-value policy.

1. Logistic regression: balanced classes; `C` selected from `{0.1, 1.0}`.
2. Linear margin model: modified-Huber SGD; `alpha` selected from `{1e-4, 1e-3}`.
3. Histogram gradient-boosted trees: `max_leaf_nodes` selected from `{15, 31}`, with 80 boosting iterations.
4. Small MLP: one hidden layer selected from `{32, 64}` units, early stopping, and balanced sample weights.

Deterministic rule projection and geometric magnitude are reported as non-trained references. The existing Stage23-C pairwise score is retained only as an adaptively viewed legacy reference; it cannot determine the P3 claim or hyperparameters.

## Frozen statistics and outputs

For each learned family and task, report:

- pooled out-of-fold ROC-AUC, PR-AUC, Brier score, and 10-bin expected calibration error;
- five-seed distribution and outer-fold metrics;
- per-scene AUC/AP where both classes occur;
- 10,000 resamples of the per-scene macro AUC distribution;
- leave-one-scene-out influence on the scene-macro AUC;
- top-50/100/200/500 beneficial, harmful, and no-risk composition;
- harmful-free and beneficial-only prefix lengths;
- benefit, harm, and strict-contamination rates over the frozen coverage grid;
- source, weather, day/night, and update-magnitude strata.

Weather and day/night strata are derived from official nuScenes scene descriptions. Update magnitude strata use label-free tertiles of the combined normalized rotation/translation magnitude. Scene-macro confidence intervals describe variation among observed scenes; they do not establish population-level or deployment guarantees.

## Decision rule

The empirical observability-gap claim passes only if:

- at least three learned model families have harmful-vs-safe scene-macro AUC greater than beneficial-vs-no-risk scene-macro AUC;
- the best learned harmful-vs-safe scene-bootstrap 95% lower bound exceeds 0.90;
- the best learned beneficial-vs-no-risk scene-bootstrap 95% upper bound remains below 0.80;
- the beneficial-only prefix remains short and no-risk remains the main top-ranked contaminant.

The method-route exception is evaluated but cannot be activated after its frozen time boundary. It requires, simultaneously, beneficial-vs-no-risk AUC at least 0.75, top-ranked benefit rate at least twice the Stage23-C reference, and a beneficial-only prefix above 36. A positive diagnostic result would still require a separate executable-policy protocol.

## Stop conditions

- If leakage is detected, no result is written as ready.
- If a fold contains only one task class, the audit is blocked rather than silently dropping the fold.
- If fewer than three learned families complete five-seed out-of-fold evaluation, the multi-model claim is blocked.
- P3 results do not change the frozen controller, select a writeback threshold, add accepts, or authorize RUDA.

## Post-run reproducibility clarification

This clarification was added after the first full run in response to an independent output audit; it does not alter the model menu, features, folds, labels, hyperparameter selection, AUC statistics, or decision thresholds.

- Exact score ties use candidate ID ascending as the frozen secondary ordering key. Top-k rows report the cutoff tie-block size and B/H/N composition.
- Harmful-free and beneficial-only prefixes include only complete score blocks. An equal-score block is never split to create a cleaner threshold.
- A canonical full run requires the frozen nuScenes `scene.json` SHA-256 and complete coverage of all 850 audited scenes. Missing or changed metadata blocks the full report instead of silently dropping weather/lighting strata.
