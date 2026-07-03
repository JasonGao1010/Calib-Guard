# Stage 5A Submission Transition Audit

Audit date: 2026-06-26, Asia/Shanghai

Status: **pre-submission transition ready, not venue-format ready**

## Judgment

The current manuscript package is scientifically coherent for the bounded-controller track. The remaining blocker recorded by this audit is venue transition state: official CVPR-style source, anonymous review variant, and compact supplement are not materialized in the workspace.

The recorded submission identity is:

> CalibGuard studies pre-writeback risk control for online LiDAR-camera extrinsic updates. Under a strict information boundary, a fixed conservative controller isolates a small observed-clean accept subset on a 68,298-candidate nuScenes evaluation; direct writeback, relaxed rules, recovery heuristics, and current learned side branches do not justify broader acceptance.

## Venue-Format Source Check

| Source | What was checked | Finding |
| --- | --- | --- |
| CVPR 2026 Author Guidelines, https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines | Current CVPR-family submission rules visible from the official CVF site. | Main papers are limited to 8 pages including figures/tables; cited references may take additional pages. Non-anonymized or non-template submissions are desk-rejection risks. |
| cvpr-org author-kit, https://github.com/cvpr-org/author-kit | Official CVF LaTeX author-kit repository. | Repository provides the official LaTeX template for CVPR/ICCV/3DV, including `cvpr.sty`, `main.tex`, `rebuttal.tex`, and bibliography style. |
| cvpr-org releases, https://github.com/cvpr-org/author-kit/releases | Latest visible official release. | Latest visible official release was CVPR2026. A CVPR2027-specific author kit was not visible in the checked official sources on 2026-06-26. |

## Current Package State

| Item | Current state | Submission implication |
| --- | --- | --- |
| Main source | `main.tex`, author draft, 328 lines. | Content is stable enough to migrate, but the source is still an `article`-style draft. |
| Main PDF | `main.pdf`, 8 pages, PDF metadata lists Jinze Gao. | Good for internal review and advisor circulation. Not an anonymous CVPR review submission. |
| Page budget | Data Availability begins on page 7; references begin on page 8 in the current draft. | Main content appears close to the limit. Official `cvpr.sty` may change spacing. |
| Figures | Seven paper-local figures plus one inline algorithm box. | Figure assets are local and reproducible. No external report path is used by `main.tex`. |
| References | 13 cited references, all previously verified. | No dangling or orphan citation issue recorded in Stage 4.5. |
| Disclosures | Data availability, ethics, author contribution, conflict, funding, AI usage all present. | Author draft is complete. Anonymous review variant is absent from the workspace. |
| Data/code release | No new dataset or derived candidate/effect-record release accompanies this manuscript. | No release package license clearance exists for the current draft. |

## Desk-Rejection Risk Matrix

| Risk | Current status | Audit fact |
| --- | --- | --- |
| Wrong template | Open | No CVPR author-kit variant exists in the workspace. |
| Non-anonymized review file | Open for review submission | The current `main.tex` is an author draft. |
| Over page budget after template migration | Open | No `cvpr.sty` migration build is present. |
| External-link policy | Unchecked for final package | The current author draft is self-contained as a PDF. |
| Prompt-injection / hidden text | No issue found in current PDF/text scan | Scan covered the current PDF/text snapshot. |
| Data/license release ambiguity | Resolved for current draft | No release is declared. |
| Claim overreach | Controlled | Deployment, high-recall, cross-source, cross-detector, and learned-expansion claims are absent from the bounded author draft. |

## Supplement Scope Record

| Supplement section | Source evidence |
| --- | --- |
| S1. Offline effect-label protocol | Stage 5 risk-label records and Stage 4.5 numerical audit. |
| S2. Fixed controller details | Stage 13.5 policy contract and current algorithm box. |
| S3. Full baseline and split tables | Stage 10.16 and Stage 10.17 tables. |
| S4. Deferred-candidate analysis | Stage 10.13-10.15A records. |
| S5. Generalization blockers | Stage 13 addenda. |
| S6. Learning-side negative evidence | Stage 15, Stage 16, Stage 16.2, and Stage17 records. |
| S7. Reproducibility index | `scripts/make_cvpr_figures.py`, local figures, `references.bib`, Stage 4.5 audit. |

This file is a transition audit record. It does not define action items.
