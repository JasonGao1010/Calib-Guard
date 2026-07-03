# Workspace Digest for CVPR Draft

## Current State

Live stage: `stage18d_controlled_simulated_update_selection_completed`, with Stage18E real multi-upstream scaffold materialized.

The current paper package is a bounded-controller baseline draft. CalibGuard-Rule is the main reported method. Stage18D is controlled simulated update-selection extension evidence. Stage18E is a real multi-upstream evaluation gate with current blockers. SSL / observable / acceptance-field learning branches remain boundary evidence.

The accepted set is fixed at 332 beneficial / 0 harmful / 0 no-risk on the full 68,298-candidate pool.

The current research judgment is:

> Online LiDAR-camera extrinsic update has a pre-writeback risk-control problem. Under a strict information boundary, CalibGuard-Rule identifies a small high-confidence observed-clean subset and defers the rest; direct writeback, relaxed baselines, recovery heuristics, current learned side branches, and current real multi-upstream blockers do not support broader accept expansion in this workspace.

## Canonical Evidence

| Paper role | Evidence artifact | Key fact |
|---|---|---|
| Current live state | `outputs/opening_readiness.json`, `outputs/reproduction_gate_readiness.json`, `outputs/workspace_consistency_audit.json` | Gates are ready for the bounded-controller baseline; Stage18D is complete and Stage18E is materialized as a scaffold. |
| Mathematical bounded contract | `outputs/mathematical_claim_contract_audit.json` | Current finite artifacts pass the claim contract; this is not proof of true zero risk. |
| Pre-writeback input boundary | `outputs/stage6_prewriteback_boundary_audit.json`, `outputs/stage12_2_method_contract.md` | Guard execution inputs exclude GT, effect labels, downstream metrics, detector internals, and old policy outputs. |
| Full main result | `outputs/stage10_12_full_68298_frozen_transfer_report.json`, `outputs/stage10_18_consolidated_paper_main_table.csv` | Frozen policy accepts 332 beneficial and 0 harmful / 0 no-risk candidates. |
| Direct writeback baseline | `outputs/stage10_17_full_baseline_ablation_table.csv` | Accept-all contains 5,229 beneficial / 4,334 harmful / 58,735 no-risk candidates. |
| Relaxed baseline contamination | `outputs/stage10_18_consolidated_paper_main_table.csv` | Naive and intermediate policies accept more candidates but absorb harmful/no-risk rows. |
| Split robustness | `outputs/stage10_16_full_split_robustness_table.csv` | Non-empty accept splits keep 0 harmful / 0 no-risk, with sparse splits clearly bounded. |
| Statistical reliability | `outputs/stage12_5_statistical_reliability_report.json` | Observed 0 contamination with 95% upper bound 0.008983; not proof of zero true risk. |
| Recovery boundary | `outputs/stage10_13_full_defer_taxonomy_report.json`, `outputs/stage10_14_recovery_pool_autopsy_report.json`, `outputs/stage10_15a_evidence_design_report.json` | Combined recovery pool is 43 beneficial / 35 harmful / 304 no-risk; best zero-harm subspace is only 7 / 0 / 13. |
| CVPR baseline package | `outputs/stage12_6_cvpr_enhancement_package_report.json` | Main claim remains high-precision observed-clean subset; no deployment or generalization claim. |
| Generalization boundary | `outputs/stage13_generalization_addendum_report.json`, `outputs/stage13_i2pnet_candidate_semantics_audit.json` | I2PNet branch is blocked by candidate semantics/evidence quality; second camera-sensitive downstream is not ready. |
| Rule freeze | `outputs/stage13_5_calibguard_rule_baseline_freeze_report.json` | CalibGuard-Rule remains the frozen baseline and is not replaced by side-branch scores. |
| SSL side branch | `outputs/stage15_ssl_baseline_preserving_extension_report.json` | Full SSL extension verdict is `quality_audit_only_candidate`; first harmful rank is 50. |
| Observable side branch | `outputs/stage16_final_audit_report.json` | Strict complement is empty; diagnostic complement does not support strong expansion. |
| Identifiability boundary | `outputs/stage16_2_freedom_identifiability_report.json` | Projection baseline explains learned score with R2 0.9216 and Spearman 0.9942; verdict is `C_rule_projection_sufficient_statistic`. |
| Stage17 acceptance field | `outputs/stage17_acceptance_field_report.json`, `outputs/stage17_acceptance_field_ablation.csv` | Calibrated full audit is 4 beneficial / 0 harmful / 0 no-risk; uncalibrated top-332 is contaminated with 17 harmful and 180 no-risk. |
| Controlled update-selection extension | `outputs/stage18d_simulated_update_selection_report.json`, `outputs/stage18d_unified_natural_simulated_audit.csv` | BEVCalib-natural remains main; I2PNet-sim is blocker; GT-perturb-sim is validated simulated extension, not a main-table replacement. |
| Real multi-upstream scaffold | `outputs/stage18e_multi_upstream_generalization_report.json`, `outputs/stage18e_multi_upstream_generalization_ladder.csv` | BEVCalib-natural is G3 main anchor; I2PNet-natural and UniCalib-natural are G0 blockers because natural-current or near-official manifests are absent. |

## Draft Thesis

This paper argues that pre-writeback risk control is a separate decision layer between online extrinsic calibration and downstream perception. A defer-first controller provides a small observed-clean writeback subset under a strict information boundary, while naive expansion, recovery-pool release, and current learned branches do not support observed-clean accept expansion in this workspace.

## Current Manuscript Boundaries

- The manuscript uses "observed zero harmful/no-risk accepted candidates" rather than "zero true risk".
- The manuscript uses "high-precision, low-recall observed-clean subset" rather than "deployment-ready online update".
- The manuscript uses "blocked generalization addendum" rather than "cross-source failure" or "cross-source success".
- The manuscript uses "real multi-upstream scaffold with G0 blockers" rather than "multi-upstream generalization success".
- The manuscript uses "quality-audit-only SSL side branch" rather than "learned safe expansion".
- The manuscript uses "rule / utility projection explains the learned ordering" rather than "learned manifold exists".
- The manuscript records Stage17 as implemented but below the replacement gate.
