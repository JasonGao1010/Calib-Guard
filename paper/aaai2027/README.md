# CalibGuard AAAI 2027 working package

This directory contains the evidence-bounded AAAI rewrite. It does not overwrite the longer CVPR working package.

## Current status

- `main.tex` is a compact working draft organized for the AAAI seven-page main-content constraint. It still uses a temporary generic two-column preamble; replace it with the official AAAI-27 author kit before submission.
- `claim_evidence_map.md` separates independently recomputable claims from narrative-only claims whose machine artifacts are missing.
- The main text uses only the frozen 332/0/0 result, directly recomputable arithmetic/statistics, and Stage22–24 diagnostic tables present in the repository.
- I2PNet 186/0/0 and Stage24-B2 are excluded from the main quantitative argument until their source artifacts are restored.

## Build

From this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The bibliography and selected figures are reused from `paper/cvpr2027` to avoid duplicating tracked assets.
