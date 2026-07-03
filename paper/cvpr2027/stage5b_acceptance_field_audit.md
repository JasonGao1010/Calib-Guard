# Stage 5B Acceptance-Field Audit

Date: 2026-06-26, Asia/Shanghai

## Judgment

The constrained level-set deep mainline has been implemented as a Stage17 audit, but it is **not ready to replace** the bounded CalibGuard-Rule mainline.

The current result is clean only because calibration becomes extremely conservative: the main calibrated field accepts 4 beneficial candidates and 0 harmful / 0 no-risk candidates on the full 68,298-candidate audit. This is far below the replacement gate of at least 332 beneficial accepts with 0 harmful and 0 no-risk.

## Implemented Object

The implementation trains a direct scalar acceptance field:

\[
F_\theta(x)=G_\theta(x)-\lambda u_\theta(x)
\]

where `G_theta` is a primary energy head and `u_theta` is an evidence uncertainty field. Auxiliary 3-class logits are trained for diagnosis, but they do not define the acceptance region. The acceptance region is calibrated on the scene-level calibration split.

The script is:

- `scripts/audit_stage17_acceptance_field.py`

The main outputs are:

- `outputs/stage17_acceptance_field_report.json`
- `outputs/stage17_acceptance_field_predictions.csv`
- `outputs/stage17_acceptance_field_calibration_curve.csv`
- `outputs/stage17_acceptance_field_geometry_audit.csv`
- `outputs/stage17_acceptance_field_ablation.csv`

Additional retrain variants were also run:

- `outputs/stage17_acceptance_field_report_no_lipschitz.json`
- `outputs/stage17_acceptance_field_report_no_stage14_embeddings.json`
- `outputs/stage17_acceptance_field_report_large200.json`

## Protocol

The candidate-level input uses pre-writeback observable evidence only: Stage14 token-set embedding, risk/support numeric evidence, temporal/multicam evidence completeness, and missing/quality indicators. The frozen rule action, policy bucket, and learned policy probabilities are not used as training inputs.

Scene-level split is fixed:

- Train: scene folds A/B
- Calibration: scene fold C
- Test: scene fold D

The calibration split selects `lambda` and `tau`. Test and full 68,298 audit are used only for reporting.

## Main Result

Main calibrated field:

| Scope | beneficial | harmful | no-risk | total accepted |
|---|---:|---:|---:|---:|
| Test split | 0 | 0 | 0 | 0 |
| Full 68,298 audit | 4 | 0 | 0 | 4 |

Hard gate:

- Test accepted harmful = 0
- Test accepted no-risk = 0
- Full accepted harmful = 0
- Full accepted no-risk = 0
- Full accepted beneficial >= 332: **false**

Verdict: `not_ready_to_replace_mainline`.

## Ablation Evidence

The most important failure signal is the uncalibrated top-332 composition:

| Variant | Full beneficial | Full harmful | Full no-risk |
|---|---:|---:|---:|
| Main calibrated field | 4 | 0 | 0 |
| Remove uncertainty field | 4 | 0 | 0 |
| Auxiliary logit ratio only | 9 | 0 | 1 |
| Remove calibration, accept top-332 | 135 | 17 | 180 |
| Full-label oracle safe threshold | 4 | 0 | 0 |

This means the field ranking does not contain a 332-sized clean acceptance region. Calibration is not merely being overly pessimistic; without calibration, harmful and no-risk candidates enter quickly.

Retrain variants do not change the conclusion:

| Variant | Full beneficial | Full harmful | Full no-risk |
|---|---:|---:|---:|
| No Lipschitz penalty | 5 | 0 | 0 |
| No Stage14 embedding | 0 | 0 | 1 |
| Larger 200-epoch model | 0 | 0 | 0 |

## Geometry Audit

The main field has a local perturbation flip rate of 0.0 in the sampled perturbation audit and empirical Lipschitz p95 of 0.9608. This supports only a local stability audit of the learned scalar field. It does not make the learned field useful enough for the paper main result.

## Manuscript Boundary

Do not replace the current manuscript mainline with this deep acceptance field.

Paper-safe wording:

> We implemented a constrained level-set acceptance-field variant as an offline audit. Under scene-level calibration, the field preserved zero observed harmful/no-risk accepts but collapsed to 4 accepted beneficial candidates on the full audit, far below the frozen 332/0/0 controller. We therefore keep the bounded controller as the main reported method.

Do not write:

- The deep model replaces CalibGuard-Rule.
- The learned field discovers a clean 332-sized acceptance region.
- The learning route proves safe expansion.
- The observed clean 4/0/0 field is a deployment-ready zero-risk guarantee.
