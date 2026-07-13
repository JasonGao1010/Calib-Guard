# AAAI 2027 claim–evidence map

This map records what the AAAI working draft may claim from the artifacts currently present in the repository. Missing source artifacts are treated as an evidence limitation even when several narrative files agree.

| Claim | Current evidence | Submission status | Forbidden extension |
|---|---|---|---|
| Direct writeback contains 5,229 beneficial, 4,334 harmful, and 58,735 neutral candidates among 68,298 rows. | `outputs/stage22c_topm_oracle_method_table.csv`; arithmetic cross-check. | Independently recomputable. | Different detector, candidate generator, dataset, or deployment population. |
| CalibGuard-Rule accepts 332 beneficial, 0 harmful, and 0 neutral candidates. | Consistent in `README.md`, `state.md`, `artifact_index.md`, `worklog.md`, and the CVPR manuscript. The Stage10 per-candidate and locked method-table artifacts referenced by those documents are currently missing. | Narrative-consistent; retain in manuscript with explicit artifact limitation. Restore source artifact before reproducibility or artifact claims. | True zero risk, deployment safety, global optimality, or independently reproduced result from the current checkout. |
| Beneficial coverage is 6.3492%; all-candidate acceptance is 0.4861%. | Recomputed as 332/5,229 and 332/68,298. | Independently recomputable conditional on the aggregate 332 count. | High recall. |
| One-sided 95% contamination upper bound is 0.008983; rule-of-three is 0.009036. | Direct binomial calculation for 0 contaminations among 332 accepts. | Independently recomputable conditional on the aggregate 332 count. | True contamination is zero. |
| Held-out harmful-vs-safe AUC/AP is 0.9804/0.9180; beneficial-vs-neutral is 0.6861/0.1457. | `outputs/stage24a_pairwise_separability_table.csv`. | Independently machine-verifiable. | Execution-policy performance or deployment guarantee. |
| Targeted utility evidence reaches AUC/AP 0.6882/0.1496 and held-out rank0 top-500 85/10/405. | `outputs/stage24b_targeted_utility_evidence_report.json`, `outputs/stage24b_false_moat_suppression_diagnostic.csv`. | Independently machine-verifiable as diagnostic evidence. | A trained or approved selector, new accepts, or RUDA readiness. |
| The multi-source top-m bank has 6,280 beneficial oracle headroom. | `outputs/stage22c_topm_oracle_method_table.csv`, `outputs/stage22c_best_source_rank_oracle.csv`. | Independently machine-verifiable; oracle-only. | Executable selector or writeback performance. |
| I2PNet frozen-policy supplement is 186/0/0. | Narrative agreement across root documents and CVPR draft; Stage18I machine artifacts are currently missing. | Excluded from the AAAI main quantitative argument until source artifacts are restored. | Main-table result, complete transfer, multi-upstream generalization, or cross-detector evidence. |
| Stage24-B2 reaches 0.7157/0.1674 and remains NO-GO. | Narrative records only; Stage24-B2 report and CSVs are currently missing. | Excluded from the AAAI draft. | Machine-verified improvement or method result. |

## Active paper boundary

The paper presents a finite observed-clean subset under one nuScenes–BEVCalib–BEVFusion evaluation protocol. It separates safety generalization from effectiveness generalization and makes neither a deployment guarantee nor a broad cross-system claim.
