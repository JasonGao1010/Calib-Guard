# AAAI-P3 Leakage-Repaired Scene-Grouped Observability Report

Generated: 2026-07-16T09:54:42.019120+00:00.

## Decision

After excluding the target-derived feature, all four learned families retain only a modest task-specific scene-macro AUC difference (0.048--0.077); risk AUC is 0.591--0.610 and utility AUC is 0.536--0.548. The predeclared observability gate fails, so the previous large-gap claim is not supported.

This is a retrospective scene-grouped out-of-fold audit. It is not an untouched confirmation experiment and it does not define an executable selector.

## Multi-model result

| Model | Harm-vs-safe pooled AUC | Scene AUC [95% CI] | Benefit-vs-no-risk pooled AUC | Scene AUC [95% CI] | Utility top-500 B/H/N | Utility clean prefix |
|---|---:|---:|---:|---:|---:|---:|
| logistic | 0.6485 | 0.6072 [0.5968, 0.6175] | 0.6152 | 0.5372 [0.5249, 0.5494] | 60/145/295 | 0 |
| linear_margin | 0.6438 | 0.6103 [0.6001, 0.6204] | 0.6017 | 0.5359 [0.5238, 0.5481] | 62/85/353 | 0 |
| gradient_boosted | 0.6528 | 0.6041 [0.5934, 0.6151] | 0.6236 | 0.5481 [0.5365, 0.5596] | 70/90/340 | 1 |
| small_mlp | 0.6422 | 0.5908 [0.5799, 0.6017] | 0.6193 | 0.5456 [0.5336, 0.5576] | 61/97/342 | 0 |

## Gate interpretation

- Learned families with risk AUC above utility AUC: 4 / 4.
- Best risk familywise scene-bootstrap lower bound: 0.6001.
- Strongest utility familywise scene-bootstrap upper bound: 0.5601.
- Best utility beneficial-only prefix: 1.
- No-risk is the main utility top-500 contaminant: true.
- Learned model/stratum comparisons preserving the risk-over-utility direction: 28 / 36.
- Description-derived night/dark harmful-vs-safe AUC range: 0.6277–0.6379. This is not measured illumination ground truth.

## Boundary

The leakage-repaired result does not support the previously reported observability-gap claim on the observed nuScenes scenes, the frozen rank0 common-input pool, and the corrected 43-feature model menu. It does not support information-theoretic impossibility, failure of all learning methods, deployment safety, or external generalization.
