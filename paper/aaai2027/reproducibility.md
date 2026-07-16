# AAAI-27 Reproducibility Statement

## Current verdict

The current workspace supports **derived statistical reproduction**, not
end-to-end perception reproduction.

- P1 aggregate recovery, P2 effect-label sensitivity, P3 scene-grouped
  analysis, the post-hoc P3 clustered statistics, and manuscript figures can be
  recomputed from the frozen derived inputs that are present on the audited
  machine.
- The original candidate-generation and perception-evaluation chain cannot be
  rebuilt exactly from the current workspace.
- This document does not claim that a complete public release exists, and it
  does not promise a future release or license.

The machine-readable authority for this boundary is
`outputs/aaai_reproducibility_readiness.json`.

## Reproduction levels

| Level | Current status | What it means |
|---|---|---|
| Derived paper statistics | Ready on the audited machine | The pinned analysis environment and frozen derived artifacts pass version and SHA-256 checks. |
| P1 primary effect trail | Partially ready | The recovered BEVCalib Stage5 trail rebuilds 68,298 labels with zero mismatch, but the historical Stage10 policy lock and development provenance remain absent. |
| P2 effect-label sensitivity | Ready | The R0 margin and R0--R5 sensitivity tables can be recomputed from the recovered labels and Stage23B table. |
| P3 retrospective observability audit | Ready | The frozen 68,298-row common rank-0 table supports five-fold scene-grouped OOF analysis. This is not an untouched confirmation experiment. |
| Candidate generation | Not ready | The primary BEVCalib and I2PNet candidate caches are absent. |
| CUDA perception inference | Not ready for exact reproduction | nuScenes and one BEVFusion checkpoint are present locally, but the required candidate caches and a clean, archived external-code state are not. |
| Full end-to-end paper reproduction | Not ready | The workspace cannot regenerate candidates, all downstream effect packets, the historical controller lock, and the final paper statistics from raw public inputs alone. |

## Frozen analysis environment

The isolated analysis environment is intentionally separate from the older
CUDA perception stacks.

- Python: 3.13.12
- Platform used for the latest verification:
  Linux 6.6.87.2 under WSL2, x86-64
- Frozen environment files:
  - `requirements-aaai-analysis.txt`
  - `requirements-aaai-analysis-lock.txt`
  - `environment-aaai-analysis.yml`
- Principal frozen packages:
  - NumPy 2.4.6
  - pandas 3.0.3
  - scikit-learn 1.8.0
  - SciPy 1.17.1
  - Matplotlib 3.10.9
  - seaborn 0.13.2
  - PyArrow 24.0.0
  - joblib 1.5.3

Paper generation additionally requires a TeX Live installation with
`latexmk`, `pdflatex`, BibTeX, NewTX fonts, and Poppler utilities
(`pdfinfo`, `pdffonts`, and `pdftocairo`). Figure PDFs are generated with
embedded Type 1 NewTX fonts; raster and SVG previews are converted from those
PDFs with `pdftocairo`.

One way to construct the environment is:

```bash
conda env create -f environment-aaai-analysis.yml
conda activate calibguard-aaai-analysis
python -m pip check
```

The current verification host exposes 8 CPU threads, approximately 19 GiB of
RAM, and an NVIDIA GeForce RTX 5080 Laptop GPU with 16 GiB memory. These values
describe the latest verification host only. They are not presented as a
complete historical hardware record for all perception runs.

## Data and external assets

The study uses nuScenes v1.0-trainval. nuScenes is an existing cited dataset and
is not redistributed by this project; users must obtain it under its own terms.

The current local asset preflight reports:

- nuScenes trainval layout: present;
- BEVFusion checkpoint: present locally, SHA-256 recorded in the readiness
  report;
- BEVCalib candidate cache: missing;
- historical I2PNet candidate cache: missing;
- I2PNet-natural trainval candidate cache: missing.

The portable path template is
`configs/aaai27/reproduction_paths.example.toml`. Copy it to an untracked local
file and replace the placeholders:

```toml
nuscenes_root = "/path/to/nuScenes"
bevfusion_checkpoint = "/path/to/bevfusion-lidar-camera-checkpoint.pth"
candidate_cache_root = "/path/to/CalibGuard/cache/candidates"
external_repo_root = "external"
```

Do not add dataset credentials, private paths, or checkpoint licenses to Git.

## Frozen derived inputs

The readiness checker validates the following local derived inputs:

| Artifact | Role | SHA-256 status |
|---|---|---|
| `recovery/p1_stage5_raw/stage5_risk_optimal_effect_labels.rebuilt.jsonl` | Recovered BEVCalib effect labels | Matches frozen hash |
| `outputs/stage23b_prewriteback_evidence_table.csv` | P2/P3 candidate-level derived evidence | Matches frozen hash |
| `outputs/stage23b_sample_relation_table.csv` | Same-sample relation evidence | Matches frozen hash |
| `outputs/aaai_p3_oof_scores.csv` | Frozen P3 OOF predictions | Matches frozen hash |

This is a local readiness statement, not a release statement. Several large
files, including the recovered Stage5 JSONL files, the P3 OOF table, and P3-v2
statistics, are ignored or otherwise not guaranteed to be present in a cloned
repository. A submission artifact must package them explicitly, subject to
dataset and checkpoint licensing, before an external reviewer can run the same
commands.

## Derived-analysis commands

Run commands from the repository root in the frozen analysis environment.
These commands may rewrite their named derived outputs; preserve the frozen
inputs and verify hashes first.

### Readiness report

```bash
python scripts/check_aaai_reproducibility.py \
  --config /path/to/private-reproduction-paths.toml
```

Expected high-level result in the current workspace:

```text
derived_statistical_reproduction_ready = true
paper_analysis_ready = true
end_to_end_perception_reproduction_ready = false
```

### P1: recovered effect trail and retrospective composition

```bash
python scripts/audit_aaai_p1_evidence_recovery.py
```

Primary outputs:

- `outputs/aaai_p1_evidence_recovery_report.json`
- `outputs/aaai_p1_evidence_manifest.csv`
- `outputs/aaai_p1_scene_split_report.csv`
- `outputs/aaai_p1_scene_bootstrap.csv`
- `outputs/aaai_p1_leave_one_scene_out.csv`

The expected report is not globally `ready`: the primary effect trail is
recovered, while historical policy/development provenance and scene-disjoint
controller confirmation remain false.

### P2: effect-label and minimum-effect sensitivity

```bash
python scripts/audit_aaai_p2_effect_label_sensitivity.py
```

Primary outputs:

- `outputs/aaai_p2_effect_label_sensitivity_report.json`
- `outputs/aaai_p2_effect_margin_counts.csv`
- `outputs/aaai_p2_risk_function_agreement.csv`
- `outputs/aaai_p2_accepted_set_sensitivity.csv`

The expected result is
`PrimaryR0EffectDiscreteControllerUtilityMetricDependent`. This result supports
effect-definition sensitivity; it does not restore controller confirmation.

### P3: retrospective scene-grouped OOF audit

```bash
python scripts/audit_aaai_p3_scene_observability.py \
  --output-dir /tmp/calibguard-aaai-p3-reproduction
```

The canonical full run uses:

- 68,298 rank-0 rows;
- 34,149 paired samples;
- 850 scenes;
- five outer scene folds;
- four model families;
- five fit seeds;
- 10,000 scene-bootstrap replicates.

Primary outputs include:

- `outputs/aaai_p3_observability_report.json`
- `outputs/aaai_p3_feature_manifest.csv`
- `outputs/aaai_p3_fold_manifest.csv`
- `outputs/aaai_p3_model_metrics.csv`
- `outputs/aaai_p3_oof_scores.csv`

The paths above name the frozen canonical artifacts. A normal reproduction run
must use an explicit staging directory, as shown in the command. Replacing the
canonical artifacts requires the separate `--publish-canonical` authorization
flag and should be reserved for an intentional result-freeze operation.

The expected result is
`RetrospectiveObservabilityGapSupportedWithNightStratumCaveat`. It is a
retrospective diagnostic result, not an executable selector, untouched
confirmation, deployment guarantee, or external generalization result.

### P3-v2: clustered and tie-aware statistical audit

```bash
python scripts/audit_aaai_p3_v2_statistics.py \
  --output-dir outputs/aaai_p3_v2_stats \
  --bootstrap-replicates 2000 \
  --stratum-bootstrap-replicates 1000
```

This post-hoc audit reads the frozen P3 OOF predictions and writes only to its
dedicated output directory. It recomputes scene-clustered pooled ROC-AUC and
average precision, paired gaps, prevalence-normalized AP, seed behavior, and
sample-constrained tie-aware top-k summaries. It does not retrain P3 or create a
new test set.

### Figures

```bash
python paper/aaai2027/make_figures.py
```

Figure generation consumes existing derived evidence. It does not regenerate
candidate proposals or downstream detector outputs.

## Randomness and evaluation

P3 uses the fixed fit seeds 20260716--20260720. Hyperparameters are selected
inside each outer-training partition using scene-grouped inner validation.
Scores from the five fits are averaged as an ensemble. The five seeds are not
treated as independent dataset replications.

Reported uncertainty includes scene-cluster bootstrap intervals, paired
risk-minus-utility gaps, seed behavior, and leave-one-scene-out influence.
Post-hoc P3-v2 statistics resample all 850 observed scenes as clusters.

## Known blockers and non-claims

### Historical controller provenance

The Stage10.19 frozen policy table, per-candidate transform lock, original hash
manifest, and historical development-visible scene lists are absent. The later
surviving table can reconstruct the recorded 332-row R0 composition, but it
cannot independently establish when or how the policy was frozen. P2 also shows
that this composition is metric-dependent. No confirmation or metric-independent
utility claim is reproducible.

### External code state

The readiness report records exact local commits, but only the BEVFusion
external repository is clean. BEVCalib, MV2D, and OpenPCDet contain uncommitted
local changes. Those patches have not been packaged as a complete, portable
patch series, so exact external-code reproduction is false.

### Path portability

The readiness audit currently finds 74 references to a legacy absolute data
root across 69 files. The example TOML improves new entry points but does not
make every historical script portable.

### Single downstream detector

The final quantitative effect labels use one OpenPCDet-BEVFusion downstream
pipeline. Other detector routes remain blocker or contract-only evidence.
Cross-detector effectiveness and deployment generalization are not reproduced
or claimed.

### Cross-source feature availability

Seven P3 features use the paired candidate source, including counterpart pose
magnitudes, cross-source absolute differences, and joint evidence-availability
flags. Reproducing the full 44-feature P3 audit therefore requires both rank-0
candidate sources for every sample; it is not a single-upstream deployment
experiment.

## Validation checks

The focused analysis checks can be run with:

```bash
python -m pytest -q \
  tests/test_aaai_reproducibility_checker.py \
  tests/test_aaai_p3_helpers.py \
  tests/test_aaai_p3_v2_statistics.py \
  tests/test_core_helpers.py
```

For a release candidate, also verify:

```bash
python -m compileall -q calibguard scripts
git diff --check
```

Passing these checks establishes code and derived-artifact consistency within
their declared scope. It does not upgrade the end-to-end perception status.

## Checklist rationale

The official checklist is filled conservatively:

- theoretical contribution: no;
- dataset and computational experiments: yes;
- method outline, code completeness, infrastructure, statistical testing, and
  final hyperparameter reporting: partial where historical or perception-chain
  evidence is incomplete;
- future public source release: no, because no release and license commitment
  has been established;
- end-to-end reproducibility: not claimed.
