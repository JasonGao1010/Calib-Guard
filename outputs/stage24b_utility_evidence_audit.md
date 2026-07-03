# Stage24-B Targeted Utility Evidence Audit

Stage24-B is a diagnostic utility-evidence audit. It does not train RUDA, select an execution threshold, add accepts, change Stage10 / Stage18I, generate extrinsics, or rerun downstream.

## Main Reading

Stage24-B derives targeted utility realization evidence, but the diagnostic gate is still not strong enough to justify RUDA selector training.

## Key Held-Out Readings

- Stage24-A beneficial-vs-no-risk AUC/AP: `0.6861380268918295` / `0.1456768990698493`
- Stage24-B beneficial-vs-no-risk AUC/AP: `0.6881971444940556` / `0.1496455448160282`
- Held-out rank0 top-500 counts: `85/10/405`
- Stage23-C2 false moat suppression rate in held-out rank0 top-500: `0.7328605200945626`
- Held-out all-candidate beneficial clean prefix: `0`

## Boundary

- `policy_changed=false`
- `threshold_retuned=false`
- `threshold_selected_for_policy=false`
- `new_accepts=0`
- `ruda_training_started=false`
- `labels_used_for_policy_execution=false`
- `heldout_used_for_training=false`
- `heldout_used_for_threshold_selection=false`

## Outputs

- report: `outputs/stage24b_targeted_utility_evidence_report.json`
- support_realization_delta: `outputs/stage24b_support_realization_delta.csv`
- noop_proxy_audit: `outputs/stage24b_noop_proxy_audit.csv`
- temporal_utility_persistence: `outputs/stage24b_temporal_utility_persistence.csv`
- multicamera_causal_agreement: `outputs/stage24b_multicamera_causal_agreement.csv`
- risk_utility_spatial_coupling: `outputs/stage24b_risk_utility_spatial_coupling.csv`
- source_rank_contrast: `outputs/stage24b_source_rank_contrast.csv`
- false_moat_suppression_diagnostic: `outputs/stage24b_false_moat_suppression_diagnostic.csv`
- audit_md: `outputs/stage24b_utility_evidence_audit.md`
