# Stage 4' Short Revision Log

Revision date: 2026-06-26, Asia/Shanghai

Input re-review package: `stage3_prime_focused_re_review_package.md`

Revised manuscript: `main.tex`

Status: **short revision completed**

## Revision Judgment

Stage 3' lowered the bounded-controller manuscript to Minor Revision and identified two manuscript-side fixes that did not require new experiments: add a compact algorithmic form of the fixed rule, and make the fixed-threshold / no-label-retuning boundary easier to see. This Stage 4' revision addresses those two items only. It does not change the main result, add new accept rows, or broaden the generalization claim.

## Changes Made

| Re-review item | Change | Status |
| --- | --- | --- |
| RR1: Add compact algorithm box for `CalibGuard-Rule`. | Added a boxed fixed decision procedure in the Method section. It lists inputs, outputs, evidence check, positive support, risk vetoes, accept rule, and forbidden evidence. | Resolved for current draft |
| RR2: Add one freeze-protocol sentence or supplementary pointer. | Replaced the prior prose-only execution sentence with a pointer to the algorithmic form and a clearer statement that the rule and thresholds are fixed before the full-candidate evaluation. | Resolved for current draft |

## Claim Boundary

- Main result remains 332 beneficial / 0 harmful / 0 neutral accepts on 68,298 candidates.
- No new experiment was added.
- No threshold or rule component was changed.
- The I2PNet and second-detector axes remain unresolved boundaries.
- The paper remains a bounded pre-writeback controller manuscript.

## Verification

| Check | Result |
| --- | --- |
| `latexmk -pdf -outdir=/tmp/calibguard_cvpr_stage4prime_build -interaction=nonstopmode main.tex` | Passed |
| Final LaTeX log unresolved citation/reference scan | Clean |
| `pdfinfo` | 8 pages, PDF 1.5 |
| `main.tex` project-process term scan | 0 matches |
| Compiled PDF project-process term scan | 0 matches apart from normal algorithm text |
| Visual contact sheet | Algorithm box visible on page 3; no page-count or placement issue observed |

## Remaining Items

The author contribution, funding, conflict, and data-release statements have now been filled from author-provided information. The remaining final-package issue is official CVPR template conversion. The only research-strategy decision left is whether to keep the bounded-controller track or spend more time on a second camera-sensitive detector / clean candidate-source axis.
