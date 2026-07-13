# Internal peer review — round 1

## Verdict

**Major revision before submission; coherent first full rewrite.** The paper now has a defensible research question and a clear empirical thesis, but it is not yet an AAAI-ready final package.

## Dimension scores

| Dimension | Score | Assessment |
|---|---:|---|
| Originality | 6.5/10 | The estimator-to-writeback separation and risk–utility observability gap are potentially useful. The fixed rule alone would not carry sufficient novelty. |
| Methodological rigor | 6.0/10 | The information boundary and diagnostic roles are explicit. The missing Stage10 per-candidate lock weakens independent verification of the headline result. |
| Evidence sufficiency | 5.5/10 | Stage22–24 diagnostic numbers are machine-verifiable. The main 332/0/0 aggregate is internally consistent but cannot be reconstructed from a surviving source table. |
| Argument coherence | 8.0/10 | The manuscript follows one question from formulation through controller, finite audit, observability diagnosis, and limitations. |
| Writing quality | 8.0/10 | The paper is concise, avoids stage-by-stage project history, and compiles cleanly. |
| **Weighted overall** | **6.6/10** | **Major revision / borderline minor under the internal rubric.** |

## Strengths

1. The manuscript now distinguishes calibration estimation from writeback control immediately.
2. The central scientific point is the risk–utility observability gap, not the raw 332 count.
3. Oracle, diagnostic, and executable evidence are separated throughout.
4. Finite-sample zero contamination is paired with an explicit upper confidence bound.
5. Missing artifacts and unresolved cross-system generalization are disclosed directly.

## Major issues

### 1. Headline-result provenance

The aggregate 332/0/0 result is consistent across repository records, but the current checkout lacks the Stage10 per-candidate lock and frozen method table. This blocks a strong reproducibility or artifact claim.

**Required action:** restore the exact source artifacts without rerunning experiments, or retain the present disclosure and accept a substantial evidence-sufficiency penalty.

### 2. Related-work depth

The current related-work section establishes the basic categories but uses only a small reference set. It does not yet map calibration confidence, safe model update, intervention gating, and selective decision literature closely enough to make novelty easy to judge.

**Required action:** conduct a primary-source literature update and build a compact comparison matrix. Do not add references that merely share the word “calibration.”

### 3. Method reproducibility

The controller is described by evidence families and decision order, but exact fixed predicates are absent. This improves readability but may appear insufficiently reproducible.

**Required action:** add a compact formal algorithm or supplementary policy contract from existing records, while keeping implementation-stage vocabulary out of the main narrative.

### 4. Evaluation breadth

One candidate generator and one downstream camera-sensitive detector support the main result. The paper correctly avoids broad generalization, but reviewers may still see the evaluation as narrow.

**Required action:** frame this as a controlled information-boundary study and avoid claiming a general autonomous-driving safety mechanism. Existing I2PNet narrative results should remain excluded unless their machine artifacts are restored.

## Minor issues

- Replace the temporary article preamble with the official AAAI-27 kit when available.
- Decide whether required declarations belong in the manuscript or submission form under the final AAAI instructions.
- Redesign Figure 1 for the final paper rather than relying on the older CVPR asset.
- Verify every BibTeX entry against a primary publication page and add available DOI fields.

## Revision decision

No second writing round is applied automatically here. The current draft is a complete from-scratch rewrite and a stable base for the next evidence and literature revision.
