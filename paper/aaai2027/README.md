# CalibGuard AAAI 2027 working package

This directory contains the evidence-bounded AAAI rewrite. It does not overwrite the longer CVPR working package.

## Current status

- P0 was frozen on 2026-07-16. The active route is a critical empirical paper about risk–utility observability, not a RUDA or new-selector paper.
- `research_contract.md` is the authority for the title, RQs, contribution set, non-claims, evaluation decisions, and stop rules.
- `aaai27_sprint_plan.md` records the 12-day execution schedule and work packages.
- `main.tex` now uses the P3 common-protocol scene-grouped OOF result and removes the old incomparable Figure 2/3 comparisons. It still uses a temporary generic two-column preamble and must be moved to the official AAAI-27 author kit.
- `claim_evidence_map.md` is the P0 claim map v2 and distinguishes supported, partial, blocked, diagnostic, and oracle evidence.
- `rewrite_blueprint.md` is an earlier seven-page architecture. Where it differs from the P0 contract or sprint plan, the newer files govern.
- `internal_review_round1.md` records the first post-rewrite peer-review assessment and mandatory revision risks.
- `make_figures.py` regenerates the three manuscript figures from existing repository evidence using Python only.
- `figures/` contains editable PDF/SVG, review PNG, and local 600 dpi TIFF exports. TIFF files are intentionally not tracked because of their size.
- `p3_observability_protocol.md` is the pre-run freeze and `p3_observability_report.md` is the completed human-readable result. The canonical decision is `RetrospectiveObservabilityGapSupportedWithNightStratumCaveat`.
- P3 covers 68,298 rank-0 common-input rows, 34,149 samples, 850 scenes, four learned families, five outer scene folds, five seeds, 10,000 scene-bootstrap replicates, LOSO influence, top-k/coverage, and source/description/magnitude strata. It does not define an executable selector.
- Stage10.19, Stage18I, and Stage24-B2 machine families are currently missing from the checkout. Their narrative counts are not treated as final paper evidence until restored and audited.
- P1 must also reconstruct development-visible, scene-overlapping, scene-disjoint, and unresolved-provenance subsets before the 332/0/0 result receives confirmatory wording.
- `p1_evidence_recovery_report.md` records the recovery boundary. A recovered primary Stage5 trail reconstructs direct-writeback labels; the surviving Stage23B table reconstructs aggregate 332/0/0 composition. Policy lock/hash, I2PNet 186/0/0, Stage24-B2, and historical development provenance remain blocked.

## Build

From this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The bibliography and selected figures are reused from `paper/cvpr2027` to avoid duplicating tracked assets.
