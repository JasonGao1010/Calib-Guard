# Stage24-A Observability Gap Audit

Stage24-A is a diagnostic audit. It does not train RUDA, select a policy threshold, add accepts, or change Stage10 / Stage18I.

## Main Observation

Pre-writeback evidence shows a risk-utility observability gap: harmful degradation is more observable than strict beneficial utility, while no-risk candidates remain the main false-moat mode.

## Key Held-Out Readings

- Harmful-vs-safe held-out AUC: `0.9804063086173129`
- Beneficial-vs-no-risk held-out AUC: `0.6861380268918295`
- Safe prefix from low-harmful ordering: `7583`
- Beneficial clean prefix from utility ordering: `0`
- Stage23-C held-out false moat rows: `423`

## Boundary

- `policy_changed=false`
- `threshold_retuned=false`
- `new_accepts=0`
- `new_model_trained_for_policy=false`
- `labels_used_for_policy_execution=false`
- `heldout_used_for_training=false`
- `heldout_used_for_threshold_selection=false`

## Outputs

- report: `outputs/stage24a_observability_gap_report.json`
- pairwise_separability_table: `outputs/stage24a_pairwise_separability_table.csv`
- topk_objective_gap: `outputs/stage24a_topk_objective_gap.csv`
- clean_prefix_by_task: `outputs/stage24a_clean_prefix_by_task.csv`
- split_gap_table: `outputs/stage24a_split_gap_table.csv`
- source_rank_observability: `outputs/stage24a_source_rank_observability.csv`
- false_moat_reproduction: `outputs/stage24a_false_moat_reproduction.csv`
- hard_boundary_pair_audit: `outputs/stage24a_hard_boundary_pair_audit.csv`
- audit_md: `outputs/stage24a_observability_gap_audit.md`
