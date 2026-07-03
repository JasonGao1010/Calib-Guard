# Stage 3' Focused Re-Review Record

Review date: 2026-06-26, Asia/Shanghai

Mode: ARS academic-paper-reviewer re-review

Inputs:

- Original review package: `stage3_cvpr_review_package.md`
- Revised manuscript: `main.tex`
- Response draft: `stage4_response_to_reviewers.md`
- Revision log: `stage4_revision_log.md`
- Final integrity audit: `stage4_5_final_integrity_audit.md`
- Compiled PDF: `main.pdf`

## Decision At This Snapshot

**Minor Revision before finalization, on the bounded-controller track.**

The decision applies to a bounded pre-writeback risk-control study over one validated BEVCalib-to-BEVFusion route. Under that framing, the revised manuscript had addressed most first-round blockers: label protocol, method contract, ablations, operational examples, paper-facing figures, and factual integrity.

Broader cross-source, cross-detector, or deployment-ready generalization remained Major Revision-level risk because the second validation axis was not present.

## Field Re-Analysis

| Dimension | Current assessment |
| --- | --- |
| Primary discipline | Autonomous-driving perception / LiDAR-camera calibration |
| Secondary disciplines | Selective prediction, runtime risk control, perception-system validation |
| Methodology type | Empirical method paper with audit-style evaluation |
| Target venue style | CVPR / top-tier computer vision |
| Paper maturity | Revised draft, near pre-submission for bounded-controller framing; not yet final package |
| Current manuscript size | 8-page compiled draft, 13 references, 6 figures, 3 tables |

## Re-Review Checklist Record

| ID | Original review item | Re-review status | Evidence location |
| --- | --- | --- | --- |
| R1 | Full rule algorithm and inspectable method contract | Partially addressed at re-review; later addressed in Stage 4' | Method, Table 1, Stage 4' log |
| R2 | Offline effect-label protocol | Addressed | Problem Setting and Experimental Setup |
| R3 | Policy-freeze and tuning-history disclosure | Partially addressed at re-review; later strengthened | Method and Stage 4' log |
| R4 | Related work | Improved enough to remove the skeletal-related-work blocker | Related Work |
| R5 | Generalization strategy | Bounded scope retained with explicit I2PNet and second-detector boundaries | Generalization Boundaries and Limitations |
| R6 | Operational utility analysis | Addressed for a bounded manuscript | Results and operational examples |
| R7 | Rule-component ablations | Addressed | Results table and strategy comparison figure |
| R8 | Placeholder figures | Addressed | Figures and figure generation script |

## Residual Weaknesses At Re-Review

- The fixed controller was still spread across prose/table rather than a compact algorithm box.
- Freeze-history wording was present but compressed.
- Runtime validation / safety monitor positioning remained thin.
- Final package fields were not yet complete at the re-review snapshot; they were filled later from author-provided information.

## Later Resolution Status

- Stage 4' added the `CalibGuard-Rule` fixed decision procedure and fixed-threshold explanation.
- Author contribution, funding, conflict, and data-release statements were filled later.
- Venue-specific template status remained outside the scientific evidence package.

This file is a historical re-review record. It does not define the current workspace state.
