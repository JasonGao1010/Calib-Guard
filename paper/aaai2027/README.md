# CalibGuard AAAI 2027 working package

This directory contains the evidence-bounded AAAI rewrite. It does not overwrite the longer CVPR working package.

## Current status

- `main.tex` is a from-scratch working draft organized around selective writeback and the risk–utility observability gap. It still uses a temporary generic two-column preamble; replace it with the official AAAI-27 author kit before submission.
- `claim_evidence_map.md` separates independently recomputable claims from narrative-only claims whose machine artifacts are missing.
- `rewrite_blueprint.md` records the approved research question, argument chains, and seven-page architecture.
- `internal_review_round1.md` records the first post-rewrite peer-review assessment and mandatory revision risks.
- `make_figures.py` regenerates the three manuscript figures from existing repository evidence using Python only.
- `figures/` contains editable PDF/SVG, review PNG, and local 600 dpi TIFF exports. TIFF files are intentionally not tracked because of their size.
- The main text uses only the frozen 332/0/0 result, directly recomputable arithmetic/statistics, and Stage22–24 diagnostic tables present in the repository.
- I2PNet 186/0/0 and Stage24-B2 are excluded from the main quantitative argument until their source artifacts are restored.

## Build

From this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The bibliography and selected figures are reused from `paper/cvpr2027` to avoid duplicating tracked assets.
