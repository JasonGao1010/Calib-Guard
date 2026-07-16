# AAAI-27 Corrective Figure Contract

Backend: Python/matplotlib only.

Target: anonymous AAAI-27 two-column paper. PDF is the publication master;
SVG, 350-dpi PNG, and 600-dpi LZW TIFF are derivative inspection/export
formats.

## Figure 1: Action-effect boundary and lineage failure

- Core conclusion: a field is legal because of how its value is produced, not
  because its name sounds pre-writeback.
- Left-to-right logic: current transform and proposal -> pre-writeback
  evidence -> diagnostic model -> offline keep/write replay.
- Historical failure: `coverage_category` was computed from R0/R1/R5 effect
  labels and flowed backward into the 44-feature model input.
- Corrective schema: 38 row-computation label-free fields, 5 historically
  label-tuned but execution-computable fields, and 1 direct label-derived field
  removed from the 43-feature rerun.
- Reviewer risk addressed: the diagram must make the target-to-input path
  visually explicit and must not imply an executable controller.
- Sources:
  `paper/aaai2027/feature_lineage_manifest.json`,
  `outputs/aaai_p3_label_leakage_incident.json`.

## Figure 2: Effect semantics change the apparent outcome

- Core conclusion: the primary R0 sign is a discrete matched-GT-count change,
  but the same historical 332-row set is not uniformly beneficial under other
  risk views or minimum-effect margins.
- Panel a: full 68,298-row BEVCalib population under R0--R5.
- Panel b: full 68,298-row two-source rank-0 population under R0 margins 0,
  0.0025, 0.005, 0.01, and 0.02.
- Reviewer risks addressed: R1--R5 are sensitivity views rather than
  alternative ground truth; zero observed R0 harm is not a deployment
  guarantee; the historical 332-row set is omitted because a separate audit
  shows that its bucket path directly read R0 labels.
- Sources:
  `outputs/aaai_p2_risk_view_counts.csv`,
  `outputs/aaai_p2_effect_margin_counts.csv`.

## Figure 3: Leakage-repaired retrospective reanalysis

- Core conclusion: after deleting the direct target-derived field, both
  prediction tasks are weak and the predeclared observability gate fails.
- Panel a: pooled OOF ROC-AUC with scene-clustered 95% intervals for four
  learned families.
- Panel b: AP lift over prevalence with scene-clustered 95% intervals.
- Panel c: sample-constrained utility top-500 composition; no-risk outcomes
  remain the largest component and the best beneficial-only complete-score
  prefix is one.
- Statistical unit: 850 scenes. Five fit seeds form one ensemble score and are
  not independent replications.
- Reviewer risks addressed: the two tasks use different comparison
  populations; a small positive AUC difference is not an intrinsic
  observability law; top-k ordering is not an executable threshold.
- Sources:
  `outputs/aaai_p3_v2_stats/aaai_p3_v2_clustered_metrics.csv`,
  `outputs/aaai_p3_topk_composition.csv`.

## Export and integrity

- Generator: `paper/aaai2027/make_figures.py`.
- Hash manifest: `paper/aaai2027/figure_manifest.json`.
- Every manifest records exact input and output SHA-256 hashes.
- Final PDFs must pass `pdffonts` with embedded Type 1 fonts and no Type 3 or
  CID/Identity-H entries.
- Visual QA must check clipped labels, panel overlap, grayscale legibility, and
  that no invalid historical AUC appears in a performance figure.
