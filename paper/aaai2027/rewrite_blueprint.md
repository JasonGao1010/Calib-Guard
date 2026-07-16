# CalibGuard AAAI 2027 full-rewrite blueprint

> Status note (2026-07-16): this is an earlier architecture draft. `research_contract.md`, `claim_evidence_map.md`, and `aaai27_sprint_plan.md` are authoritative for the active P0-frozen critical empirical route. Any conflict below is resolved in favor of those files.

## Phase 0 — Paper Configuration Record

| Field | Frozen configuration |
|---|---|
| Paper type | AAAI main-track critical empirical paper |
| Field | AI for autonomous perception; selective decision-making; sensor calibration |
| Target | AAAI 2027 Main Technical Track |
| Language | English main manuscript |
| Output | LaTeX and compiled PDF |
| Main-content budget | Seven pages, with references after the main-content limit |
| Evidence policy | Restore source artifacts, reconstruct provenance, and run the predeclared confirmation/statistical audits before result freeze |
| Main result | BEVCalib–BEVFusion finite audit: 68,298 candidates; direct writeback 5,229/4,334/58,735; frozen controller 332/0/0 |
| Statistical boundary | Observed-clean finite sample; one-sided 95% contamination upper bound 0.008983; no zero-risk guarantee |
| Diagnostic evidence | Existing Stage22–24 artifacts are retrospective starting points; P3 supplies the final common-protocol multi-model audit |
| Excluded quantitative claims | I2PNet 186/0/0, Stage24-B2, and confirmatory wording for 332/0/0 until their source/provenance requirements are restored |
| Citation basis | Verified references already in the repository; any new citation must be checked against a primary source |
| Anonymity | Anonymous review draft |

## New research question

> Without observing post-writeback downstream outcomes, can an online system tell whether a candidate update will cause harm and whether it will deliver strict benefit?

This question makes the paper about a decision problem rather than another calibration estimator. It also gives the negative results a clear role: they identify the boundary between risk observability and strict utility observability.

## Central thesis

Pre-writeback evidence supports a useful but asymmetric decision capability. It can identify a small finite subset of proposals with no observed harmful or neutral accept, and it can distinguish harmful degradation from safe outcomes with high held-out accuracy. The same evidence is substantially weaker at distinguishing beneficial updates from neutral changes. CalibGuard should therefore be presented as a selective risk controller with an empirically identified information boundary, not as a high-recall calibration method or a deployment safety guarantee.

## Contribution hierarchy

1. **Problem formulation:** define action-dependent update selection and its legal pre-writeback information boundary.
2. **Observability asymmetry:** test whether harmful-risk remains more observable than strict utility across predeclared model families and scene-level uncertainty estimates.
3. **Finite observed-clean subsets:** audit bounded BEVCalib and I2PNet acceptance regions without turning zero observations into zero-risk guarantees.
4. **Headroom versus identification:** separate the 6,280-candidate label-aware oracle from the failure of current executable evidence to identify comparable utility.

The fourth contribution is the main AAAI-facing distinction. It turns low recall and failed recovery routes into a coherent scientific result instead of presenting them as a list of engineering audits.

## Claim–evidence chains

### Chain A — A separate writeback decision is necessary

- Evidence: direct writeback contains 4,334 harmful and 58,735 neutral outcomes among 68,298 candidates.
- Warrant: estimator output quality alone does not determine downstream usefulness.
- Claim: online calibration requires an explicit accept/defer decision after candidate generation.
- Boundary: the counts apply only to the recorded BEVCalib–BEVFusion protocol.

### Chain B — Conservative selection can isolate a finite observed-clean subset

- Evidence: the frozen controller accepts 332 beneficial, 0 harmful, and 0 neutral candidates across repository narrative records.
- Statistical qualification: 0 observed contaminations imply a one-sided 95% upper bound of 0.008983, not zero underlying risk.
- Claim: a small high-confidence subset exists under the finite audit.
- Boundary: the current checkout lacks the referenced Stage10 per-candidate locked table; artifact/reproducibility claims remain blocked.

### Chain C — Low coverage follows an information asymmetry

- Evidence: P3 evaluates four predeclared learned families with scene-grouped nested OOF on the 68,298-row two-source rank0 common pool.
- Evidence: harmful-vs-safe scene AUC is 0.9522–0.9698, beneficial-vs-neutral scene AUC is 0.5880–0.6050, and every paired gap 95% lower bound exceeds 0.355.
- Evidence: all four utility top-500 sets are no-risk dominated and all beneficial-only prefixes are 0. The direction holds for both candidate sources; night/dark descriptions attenuate harmful-risk AUC to 0.8415–0.9052.
- Claim: current legal evidence represents degradation more clearly than strict benefit under the audited population, feature set, and model menu.
- Boundary: these are retrospective diagnostics, not execution policies, untouched confirmation, or an impossibility result.

### Chain D — Candidate scarcity is not the primary bottleneck

- Evidence: a label-aware multi-source top-m oracle identifies 6,280 beneficial candidates.
- Warrant: useful proposals exist in the candidate bank, but offline labels are required to identify the oracle set.
- Claim: the bottleneck is executable utility evidence, not merely proposal availability.
- Boundary: oracle results cannot be described as controller performance.

## Proposed seven-page architecture

### Page 1 — Problem and thesis

- Title and abstract.
- Introduction begins with the estimator-to-writeback gap.
- State one research question and the risk–utility asymmetry.
- Contributions use the four-level hierarchy above.
- Figure 1: compact estimator → controller → accept/defer/flag diagram.

### Page 2 — Related work and formal setting

- Calibration estimators: CalibNet, LCCNet, BEVCalib.
- Selective prediction and risk control.
- Explain the difference from post-hoc confidence and conformal guarantees.
- Define allowed/forbidden evidence, actions, offline labels, and finite audited objective.

### Page 3 — CalibGuard method

- Evidence representation grouped into positive support, observability/completeness, and risk evidence.
- Defer-first decision rule in a compact algorithm or table.
- Explain why neutral outcomes count as contamination for strict writeback utility.
- Avoid listing stage numbers or implementation history.

### Page 4 — Experimental protocol and primary result

- nuScenes, BEVCalib candidate source, BEVFusion downstream evaluator.
- Label definition and no-leakage protocol.
- Main table: no update, direct writeback, CalibGuard-Rule.
- Coverage and finite-sample confidence bound.
- Explicitly separate observed composition from real-world probability.

### Page 5 — Information-boundary experiments

- P3 common-protocol risk and utility observability experiment.
- Table comparing four-model pooled AUC/AP, scene AUC/CI, and paired gaps.
- Common-population top-500 composition demonstrating no-risk utility contamination.
- Interpret why a strong risk detector does not imply a high-precision benefit selector.

### Page 6 — Headroom, counterarguments, and discussion

- Oracle headroom 6,280/0/0 as evidence that useful candidates exist.
- Held-out Stage23 top-500 failure as evidence against naive score expansion.
- Address three reviewer attacks:
  1. “332/0/0 is threshold cherry-picking.”
  2. “A hand-written rule has limited novelty.”
  3. “Zero observed harm means deployment safety.”
- Rebut with frozen decision boundary, information-boundary contribution, and finite-sample language.

### Page 7 — Limitations and conclusion

- Low recall, one candidate generator, one downstream detector, finite offline labels, missing release-grade Stage10 artifact.
- Separate safety generalization from effectiveness generalization.
- Conclude with the decision-layer result and the open problem of utility observability.
- Required declarations should be moved to the appropriate AAAI submission fields or compact end matter according to the final author kit.

## Figures and tables

| Item | Role | Evidence status |
|---|---|---|
| Figure 1: decision-layer overview | Defines the new problem | Existing figure can be redesigned; no new experimental data |
| Table 1: legal information boundary | Prevents label leakage ambiguity | Method/protocol statement |
| Table 2: primary writeback result | Supports the finite observed-clean subset | Aggregate main result; source artifact restoration still required |
| Table: P3 risk–utility observability gap | Carries the AAAI-facing empirical insight | Completed scene-grouped OOF evidence; four learned families and common rank0 pool |
| Table 3: diagnostic and oracle boundary | Separates executable controller, diagnostic probes, and label oracle | Existing Stage22–24 artifacts |

## Content explicitly removed from the old narrative

- Chronological Stage10–24 storytelling.
- Long lists of audits, gates, scripts, buckets, and internal route names.
- Unsupported cross-detector or broad cross-source implications.
- Stage24-B2 quantitative claims whose machine artifacts are absent.
- I2PNet 186/0/0 as a main quantitative result while Stage18I source artifacts are absent.
- “Non-dominance” or “maximality” propositions that rely on missing policy-family artifacts.
- Repetitive statements that zero observed contamination is not zero risk; the qualification will be stated once in the abstract, once with the confidence interval, and once in limitations.

## Drafting gate

The P3 results pass has updated `paper/aaai2027/main.tex`. The remaining drafting gate is official-template migration plus claim/citation and provenance audit; no legacy Stage24 single-split number may return as a headline.
