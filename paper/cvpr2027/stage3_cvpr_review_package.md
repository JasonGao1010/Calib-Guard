# Stage 3 CVPR-Style Review Record

Review date: 2026-06-26, Asia/Shanghai

Manuscript: `main.tex`

Target venue style: CVPR / top-tier computer vision conference

Stage verdict at this snapshot: **Major Revision before external submission**

## Paper Identity At Review Time

The strongest identity recorded by the panel was:

> A selective pre-writeback risk-control layer for online extrinsic update candidates, audited on a large nuScenes BEVCalib-to-BEVFusion candidate pool.

The review record treats this as a bounded-controller paper, not a new calibration network, broad online calibration benchmark, or deployment-ready automatic update system.

## Reviewer Configuration

| Reviewer | Identity | Main lens |
| --- | --- | --- |
| EIC | CVPR area chair for autonomous-driving perception systems | Venue fit, contribution shape, claim discipline |
| R1 Methodology | Experimental validation reviewer for 3D perception and safety evaluation | Protocol, leakage boundary, ablation, statistics |
| R2 Domain | LiDAR-camera calibration and multi-sensor fusion expert | Novelty against calibration / fusion literature |
| R3 Perspective | Autonomy safety and system deployment reviewer | Practical value, operational risk, stakeholder view |
| Devil's Advocate | Internal stress-test reviewer | Strongest attacks a hostile reviewer could make |

## Recorded Strengths

- The information boundary was already explicit: the guard does not use effect labels, GT boxes, downstream metrics, or detector internals.
- The main empirical result was precise and well-bounded: 332 beneficial / 0 harmful / 0 no-risk on 68,298 candidates.
- Direct writeback and relaxed policies were already shown to absorb harmful or no-risk candidates.
- SSL, observable-learning, I2PNet, and TransFusion-Lidar were kept as boundary evidence rather than positive claims.

## Recorded Weaknesses

- The method section did not yet expose the fixed rule, thresholds, feature definitions, and veto ordering in an inspectable form.
- The paper still looked like an audited project report rather than a compact CVPR method paper.
- The external-validity case was weak because cross-source and cross-detector axes were blocked.
- The practical value of a 332-candidate low-recall accept set was under-explained at this snapshot.
- Figures and formatting were not submission-grade at this snapshot.

## Panel Decision

| Reviewer | Decision | Confidence | Main reason |
| --- | --- | ---: | --- |
| EIC | Major Revision | 4 | Good bounded paper core, not yet CVPR-ready. |
| R1 Methodology | Major Revision | 4 | Protocol and rule details were under-specified. |
| R2 Domain | Major Revision | 4 | Novelty and generalization had weak defense. |
| R3 Perspective | Major Revision | 3 | Operational utility of low recall was not quantified. |
| Devil's Advocate | Stress-test only | - | Strongest attack: narrow audited bucket, not yet a general method. |

## Consensus Record

- Method details were the dominant blocker.
- Claim boundary discipline was a strength.
- Placeholder figures and non-CVPR layout were submission risks.
- The blocked I2PNet and second-detector axes were the largest scientific risk.
- Low recall was not fatal, but the value argument was incomplete.

## Later Resolution Status

- Stage 4 added method contract, label protocol, policy-freeze wording, operational examples, and component ablations.
- Stage 4b/4c/4d repackaged manuscript language, rebuilt figures, and added operational examples.
- Stage 4.5 found no citation, numerical-claim, or manuscript-process-wording blocker.
- Stage 3' re-review downgraded the bounded-controller version to Minor Revision.
- Stage 4' added the fixed decision procedure and fixed-threshold explanation.

This file is a historical review record. It does not define the current workspace state.
