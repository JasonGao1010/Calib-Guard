# AAAI-27 Claim–Evidence Map v2

Frozen on 2026-07-16. `research_contract.md` defines the allowed scientific route. This map records current support and the work required before result freeze.

Status meanings: **supported** is directly usable within the stated boundary; **partial** requires narrower wording or confirmation; **blocked** is excluded until its named evidence is restored; **oracle** is offline upper-bound evidence only.

| ID | RQ | Paper claim | Current evidence | Status at P0 | Required before P5 | Forbidden extension |
|---|---|---|---|---|---|---|
| Q1 | RQ1 | Pre-writeback evidence carries strong information about harmful updates. | Stage24-A harmful-vs-safe held-out AUC/AP 0.9804/0.9180; Stage24-B safety diagnostics. | Partial: machine-verifiable but adaptively viewed. | Common multi-model scene protocol, clustered CI, seeds, bootstrap, LOSO. | Deployment guarantee, execution performance, universal detectability. |
| Q2 | RQ2 | Strict benefit is less observable than harmful risk under the audited legal evidence. | Stage24-A beneficial-vs-no-risk AUC/AP 0.6861/0.1457; Stage24-B 0.6882/0.1496 with top-500 85/10/405. | Partial: central retrospective evidence. | Same final protocol as Q1; confirm CI upper bound, clean prefix, and no-risk contamination. | Information-theoretic impossibility or failure of all learning methods. |
| Q3a | RQ3 | The frozen BEVCalib controller identifies a finite observed-clean subset. | A recovered legacy-complete Stage5 raw trail rebuilds direct 5,229/4,334/58,735 with 0 label mismatches across all 68,298 Stage23B BEVCalib candidates. The later Stage23B table reconstructs frozen accept 332/0/0; 332 rows span 193 scenes and the largest scene contributes 3.01%. Stage10 policy lock and historical development provenance remain absent. | Partial: effect-label provenance is primary-recovered and controller composition is machine-corroborated; confirmatory wording remains blocked. | Restore Stage10.19 policy family and historical development lists, or use retrospective full-pool wording; retain clustered dependence caveat. | True zero risk, high recall, global optimality, frozen-policy lock reconstruction, or scene-disjoint confirmation. |
| Q3b | RQ3/RQ4 | The unchanged controller identifies an I2PNet supplement subset of 186/0/0. | Narrative agreement only; Stage18I machine family is absent. | Blocked. | Restore Stage18I family; verify no retuning; scene breakdown and paired source comparison. | Main-table merge, complete multi-upstream generalization, cross-detector evidence. |
| Q4 | RQ4 | The safety filter and observability direction can be compared across candidate sources under a common downstream protocol. | Common-input candidate bank and Stage22-C labels exist; BEVCalib/I2PNet oracle and diagnostic tables exist. | Partial. | Source-stratified final audit with common split and legal features. | Safety generalization implies effectiveness generalization. |
| H1 | RQ4 | Candidate headroom exists beyond the executable controller. | Stage22-C top-m bank oracle is 6,280/0/0. | Oracle. | Keep oracle/executable separation in every table and caption. | Method performance, selector output, or deployable acceptance. |
| D1 | RQ1/RQ2 | Safety-first utility ordering removes top-500 harmful but does not produce a strict-benefit clean prefix. | Narratives record Stage24-B2 105/0/395, AUC/AP 0.7157/0.1674, clean prefix 0. Machine family absent. | Blocked. | Restore Stage24-B2 family and rerun its audit without changing features or thresholds. | RUDA readiness, executable selector, or confirmation evidence. |

## Directly recomputable quantities

These quantities may be recomputed after Q3a is restored:

- beneficial coverage: `332 / 5,229 = 6.3492%`;
- all-candidate acceptance: `332 / 68,298 = 0.4861%`;
- candidate-level one-sided 95% upper bound for 0/332 contamination: `0.008983`;
- rule-of-three approximation: `3 / 332 = 0.009036`.

The binomial bound treats candidate outcomes as independent. The paper must pair it with scene-clustered analysis and state that dependence can make the candidate-level interval optimistic.

The P1 derived audit also reports 0 observed contaminated scenes among 193 scenes containing accepts, a scene-event one-sided 95% bound of 1.5402%, 10,000 observed-scene bootstrap replicates, and leave-one-scene-out clean composition. These are retrospective resampling results over observed clean scenes; they cannot reveal unseen contamination or repair the missing historical split.

## Evidence-level wording

| Evidence level | Allowed wording |
|---|---|
| Executable controller | Uses legal pre-writeback features and a frozen decision rule; report accepted composition only after provenance audit. |
| Diagnostic model | Measures separability or ranking under an audit split; does not add accepted updates. |
| Label-aware oracle | Measures candidate-bank headroom using offline outcomes; never described as a policy. |
| Supplement evidence | Supports bounded cross-source discussion; does not replace the primary BEVCalib result. |

## Active paper boundary

The intended paper studies a finite nuScenes-based pre-writeback decision problem. The final strength depends on P1–P3. It will separate observed composition from population risk, safety generalization from effectiveness generalization, and executable decisions from diagnostic and oracle evidence.
