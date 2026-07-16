# Failure Register for the Retired Route

This register is a design constraint for the restart. It is not a contribution
list for a new paper.

## F1: direct target-derived model input

`coverage_category` read R0 and R1/R5 effect labels and entered the historical
44-feature model.

Consequence: all downstream learned scores, statistics, figures, and claims
that consumed the field are invalid.

Prevention:

- field-level value lineage;
- label-permutation/invariance tests;
- target-derived fields confined to audit-only schemas.

## F2: outcome-selected controller bucket

The historical Stage10 bucket mapped the R0 label directly into
`R0_safe_accept` or defer/reject, and a later frozen-policy path reused it.

Consequence: 332/0/0 is not selector performance. It is an outcome-selected
historical set.

Prevention:

- policy code cannot import or read evaluation labels;
- dynamic action-invariance tests;
- policy thresholds frozen on development data only.

## F3: repeated adaptive use of the same scenes

Features, rules, labels, and narrative were repeatedly redesigned after viewing
the same scene population.

Consequence: grouped OOF does not create an untouched confirmation experiment.

Prevention:

- scene split before feature design;
- separate development and sealed confirmation manifests;
- one-way promotion of final results.

## F4: unstable effect semantics

The primary target was a custom matched-GT proxy without a measured repeated
inference noise floor. Alternative risk views and margins changed labels.

Consequence: broad words such as safe, utility, or beneficial were stronger
than the actual estimand.

Prevention:

- official or clearly justified detector metric;
- repeated-inference/noise study;
- metric and margin preregistered before model development;
- use metric-specific labels such as `R0-worsening`.

## F5: incomparable tasks and source mixture

Harm and benefit AUCs used different comparison populations. Source and
protocol were duplicate fields, proposal sources had different base rates and
pose distributions, and the within-source direction reversed.

Consequence: pooled task differences could not be interpreted as an intrinsic
observability law.

Prevention:

- estimand-specific reporting;
- source-only and magnitude-only baselines;
- matched distributions and cross-source tests;
- no pooled headline if subgroup direction reverses.

## F6: problem/feature mismatch

The claimed object was an arbitrary candidate-specific decision, while seven
features required a paired second generator.

Consequence: the deployment assumption and model input contract were
inconsistent.

Prevention:

- freeze the deployment contract before feature design;
- separate single-candidate and multi-generator arbitration tasks.

## F7: incomplete end-to-end provenance

Exact candidate transforms, checkpoints, policy locks, caches, source patches,
and environment state were missing.

Consequence: derived statistics could be recomputed, but the historical
perception chain could not be reproduced exactly.

Prevention:

- archive transform manifests, configs, commits, patches, checkpoints, and
  environment before large runs;
- fresh-clone rehearsal before promotion.

## F8: stale narrative and checker agreement

README, paper, state files, and machine checks continued to report retired
claims after evidence changed.

Consequence: structural consistency created a false appearance of scientific
readiness.

Prevention:

- one authoritative state file;
- route-versioned checkers;
- claim-evidence checks that validate semantics, not only file existence.

## F9: stage proliferation without independent confirmation

Many later stages refined the same evidence pool instead of obtaining new
independent evidence.

Consequence: engineering volume obscured the absence of a clean confirmatory
test.

Prevention:

- every stage must close a named scientific uncertainty;
- after two failed variants, change hypothesis rather than add another stage;
- no paper-facing promotion before a sealed confirmation result.
