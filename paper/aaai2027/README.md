# CalibGuard AAAI-27 Submission Package

This directory is the current paper authority. The older
`paper/cvpr2027/` directory is historical and does not define the AAAI claims.

## Scientific verdict

The paper is a critical empirical study of candidate-specific calibration
writeback. Its supported result is representation-specific: harmful proposals
are much easier to rank than proposals that deliver strict detector benefit.
The paper does not claim an online controller, calibrated deployment risk,
cross-detector generalization, or metric-independent calibration utility.

The historical 332-row set is retained only as a retrospective R0-specific
composition. Its original policy lock and development provenance are missing,
and P2 shows that its composition changes with the risk definition and minimum
effect margin.

## Current paper-facing evidence

- Main observability pool: 68,298 rows, 34,149 paired samples, 850 scenes, and
  two rank-0 candidate sources.
- Four model families under five scene-disjoint outer folds.
- P3-v2 pooled scene-clustered risk ROC-AUC: 0.9727--0.9886.
- P3-v2 pooled scene-clustered utility ROC-AUC: 0.6673--0.6839.
- Risk AP lift over prevalence: 10.28--10.68; utility: 1.64--1.85.
- Every paired all-scene AUC-gap interval has a positive lower bound.
- The night/dark description subgroup preserves the direction but has weaker
  harmful-risk AUC, 0.8415--0.9052.
- One-candidate-per-sample utility top-500 sets remain no-risk dominated.
- The primary label signs are discrete matched-count changes, while alternative
  risk views and minimum-effect margins change the utility conclusion.

## Key files

- `main.tex`, `main.pdf`: official AAAI-27 anonymous manuscript.
- `references.bib`: verified paper bibliography.
- `aaai2027.sty`, `aaai2027.bst`: byte-identical copies from the official kit.
- `author-kit/`: downloaded official kit, source URL, and SHA-256 manifest.
- `ReproducibilityChecklist.tex`, `ReproducibilityChecklist.pdf`: separately
  compiled checklist.
- `reproducibility.md`: exact reproducibility levels, commands, dependencies,
  and blockers.
- `research_contract.md`: frozen RQs, contributions, and forbidden claims.
- `claim_evidence_map.md`: claim-to-evidence boundary.
- `paper_outline_v3.md`, `argument_blueprint_v3.md`: final paper structure and
  logic.
- `literature_matrix.md`: targeted 35-paper positioning audit.
- `make_figures.py`, `figure_contract.md`, `figure_manifest.json`: figure
  generation, argument contract, and source/output hashes.
- `reviews/`: simulated reviewer reports and revision records.

## Build

From this directory:

```bash
latexmk -C main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Regenerate figures from the repository root:

```bash
.venv-aaai-analysis/bin/python paper/aaai2027/make_figures.py
```

Compile the independent checklist:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  ReproducibilityChecklist.tex
```

Final QA must confirm US Letter, anonymous metadata, no visible page numbers,
no unresolved references, and no Type 3 or CID/Identity-H fonts in either the
paper or embedded figures.

## Reproduction boundary

Derived statistical reproduction is ready on the audited machine. Exact
end-to-end perception reproduction is not ready because primary candidate
caches, the historical Stage10 policy family, and a portable archive of all
external-code patches are absent. The manuscript and checklist state this
directly; no public-release promise is made.
# Retired route notice

This package belongs to the invalidated pre-restart research route. It is kept
only for forensic review and must not be submitted or cited as current
evidence. The active project state starts at the repository root and under
`docs/restart_20260716/`.
