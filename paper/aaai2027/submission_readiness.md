# AAAI-27 Submission Readiness

## Verdict

The AAAI-27 paper package is ready under its stated retrospective and derived-evidence boundary.

- Paper package ready: **true**
- End-to-end perception ready: **false**
- Decision: `paper_package_ready_with_explicit_end_to_end_boundary`

The second status is deliberately independent. A submission package can be internally reproducible from frozen derived inputs while original candidate generation and full perception replay remain unavailable.

## Checks

| Status | Required | Check | Finding |
|---|:---:|---|---|
| pass | yes | `pdf_audit_tools_available` | pdfinfo, pdffonts, and pdftotext are available for read-only PDF audit. |
| pass | yes | `official_aaai2027_style_hash` | The submission and vendored aaai2027.sty copies match the official hash. |
| pass | yes | `official_aaai2027_bst_hash` | The submission and vendored aaai2027.bst copies match the official hash. |
| pass | yes | `main_sources_exist` | main.tex and references.bib exist. |
| pass | yes | `main_tex_official_submission_mode` | main.tex uses the official anonymous AAAI-27 Letter submission mode. |
| pass | yes | `main_tex_anonymous` | main.tex contains only the anonymous review author surface. |
| pass | yes | `main_tex_forbidden_packages_and_layout` | main.tex does not load forbidden layout/font packages or override page geometry. |
| pass | yes | `main_tex_citations_and_bibliography` | All manuscript citations resolve exactly once and all bibliography entries are used. |
| pass | yes | `main_compile_reference_logs` | The final LaTeX/BibTeX logs contain no unresolved citation or reference warning. |
| pass | yes | `main_pdf_exists` | main.pdf exists. |
| pass | yes | `main_pdf_pages_letter` | main.pdf is 7 page(s) on US Letter. |
| pass | yes | `main_pdf_fonts` | main.pdf uses embedded non-Type3, non-CID fonts. |
| pass | yes | `main_pdf_anonymous` | main.pdf has an anonymous review-facing text and metadata surface. |
| pass | yes | `checklist_sources_exist` | The filled and official checklist sources exist. |
| pass | yes | `checklist_questions_and_answers` | The official checklist questions are preserved and every response is completed. |
| pass | yes | `checklist_pdf_exists` | ReproducibilityChecklist.pdf exists. |
| pass | yes | `checklist_pdf_pages_letter` | ReproducibilityChecklist.pdf is 2 page(s) on US Letter. |
| pass | yes | `checklist_pdf_fonts` | ReproducibilityChecklist.pdf uses embedded non-Type3, non-CID fonts. |
| pass | yes | `p1_report_exists` | P1 evidence-recovery report exists. |
| pass | yes | `p1_paper_evidence_ready` | P1 recovered effect labels and the retrospective aggregate used by the paper are ready. |
| pass | yes | `p1_input_hashes` | Every P1 recovered effect-trail input matches its frozen SHA-256. |
| warn | no | `p1_full_historical_provenance` | Full historical controller provenance remains unavailable; the paper correctly uses P1 only as retrospective evidence. |
| pass | yes | `p2_report_exists` | P2 effect-label sensitivity report exists. |
| pass | yes | `p2_ready` | P2 is ready and reports no audit failure. |
| pass | yes | `p2_input_hashes` | Every P2 input matches the report's frozen SHA-256. |
| pass | yes | `p3_v2_report_exists` | P3-v2 clustered statistics report exists. |
| pass | yes | `p3_v2_ready` | P3-v2 is ready on all 850 scenes with positive paired AUC-gap lower bounds. |
| pass | yes | `p3_v2_input_hashes` | Every P3-v2 input matches its recorded SHA-256. |
| warn | no | `p3_v2_generation_worktree_clean` | P3-v2 records a dirty generation worktree; frozen input/output hashes remain the paper-facing authority. |
| pass | yes | `figure_manifest_exists` | The paper figure manifest exists. |
| pass | yes | `figure_manifest_hashes` | All figure inputs and exported outputs match the manifest hashes. |
| pass | yes | `figure_pdf_fonts` | Every manifested figure PDF uses embedded non-Type3, non-CID fonts. |
| pass | yes | `main_tex_figures_manifested` | Every figure included by main.tex is covered by the figure manifest. |
| pass | yes | `reproducibility_report_exists` | The analysis/perception reproducibility boundary report exists. |
| pass | yes | `derived_paper_reproducibility_ready` | The frozen P1/P2/P3 statistical analysis environment is reproducible. |
| pass | yes | `derived_reproducibility_input_hashes` | Every frozen analysis artifact matches the reproducibility report hash. |
| pass | yes | `perception_boundary_honest` | End-to-end perception reproduction is explicitly and consistently recorded as unavailable. |
| warn | no | `end_to_end_perception_ready` | End-to-end candidate generation and perception replay remain unavailable; this does not invalidate the frozen statistical paper package. |

## Required blockers

- None.

## Evidence boundary

- P1 passes only for the recovered primary effect trail and the retrospective aggregate used in the manuscript. Historical controller development provenance is still unavailable.
- P2 and P3-v2 are accepted only when their frozen inputs match the recorded SHA-256 values.
- Figure readiness requires both manifest hashes and font-safe PDF exports.
- Derived P1/P2/P3 analysis is reproducible. Original candidate caches and exact end-to-end perception reproduction remain unavailable.

## Regeneration

Read-only audit:

```bash
python scripts/check_aaai_submission_readiness.py
```

Formal JSON and Markdown artifacts:

```bash
python scripts/check_aaai_submission_readiness.py \
  --output outputs/aaai_submission_readiness.json \
  --markdown paper/aaai2027/submission_readiness.md
```
