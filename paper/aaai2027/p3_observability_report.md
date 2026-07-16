# AAAI-P3 Scene-Grouped Observability Report

Generated: 2026-07-16T06:42:34.667025+00:00.

## Decision

Across the predeclared learned families, scene-grouped out-of-fold evidence supports a retrospective risk-utility observability asymmetry; harmful-risk identification is weaker in descriptions mentioning night or dark conditions.

This is a retrospective scene-grouped out-of-fold audit. It is not an untouched confirmation experiment and it does not define an executable selector.

## Multi-model result

| Model | Harm-vs-safe pooled AUC | Scene AUC [95% CI] | Benefit-vs-no-risk pooled AUC | Scene AUC [95% CI] | Utility top-500 B/H/N | Utility clean prefix |
|---|---:|---:|---:|---:|---:|---:|
| logistic | 0.9813 | 0.9625 [0.9549, 0.9695] | 0.6715 | 0.5881 [0.5760, 0.6002] | 101/14/385 | 0 |
| linear_margin | 0.9727 | 0.9522 [0.9437, 0.9601] | 0.6673 | 0.5880 [0.5759, 0.6004] | 80/18/402 | 0 |
| gradient_boosted | 0.9886 | 0.9698 [0.9638, 0.9752] | 0.6810 | 0.6024 [0.5910, 0.6138] | 113/85/302 | 0 |
| small_mlp | 0.9851 | 0.9684 [0.9625, 0.9739] | 0.6839 | 0.6050 [0.5930, 0.6169] | 133/24/343 | 0 |

## Gate interpretation

- Learned families with risk AUC above utility AUC: 4 / 4.
- Best risk familywise scene-bootstrap lower bound: 0.9643.
- Strongest utility familywise scene-bootstrap upper bound: 0.6171.
- Best utility beneficial-only prefix: 0.
- No-risk is the main utility top-500 contaminant: True.
- Learned model/stratum comparisons preserving the risk-over-utility direction: 36 / 36.
- Description-derived night/dark harmful-vs-safe AUC range: 0.8415–0.9052. This stratum is weaker and is not measured illumination ground truth.
- linear_margin utility top-500 cuts through a 1,497-row equal-score block (257/46/1194 B/H/N); the reported top-500 uses candidate-ID ascending as the frozen secondary key.

## Boundary

The result supports only an empirical observability asymmetry on the observed nuScenes scenes, the frozen rank0 common-input pool, and the predeclared legal feature/model menu. It does not support information-theoretic impossibility, failure of all learning methods, deployment safety, or cross-dataset generalization.
