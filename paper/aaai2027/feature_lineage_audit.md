# P3 Frozen-Feature Lineage Audit

Audit date: 2026-07-16  
Scope: the 44-feature schema that generated the first P3/P3-v2 results from
`outputs/stage23b_prewriteback_evidence_table.csv`.

## Verdict

The first 44-feature P3 result is invalid as scientific evidence.
`coverage_category` is a row-level label-derived feature, not a legal
pre-writeback observation. Its historical definition reads the R0 label
directly and, in another branch, reads the R1/R5 labels. On the 68,298-row
rank-0 pool, a single-column scene-grouped diagnostic gives harmful-vs-safe
ROC-AUC 0.9580 for this field alone. Scene-disjoint folds, nested model
selection, and clustered bootstrap cannot repair a target-derived input.

No second row-level effect-label or downstream-metric dependency was found
among the other 43 fields. Five of them are nevertheless post-development
features whose thresholds or categories were selected using earlier labeled
audits. They are executable without a label at inference time, but they must
be described as label-tuned historical controller summaries, not as
independent raw measurements.

The mandatory repair is exact: delete `coverage_category` from every learned
model input, invalidate every statistic produced with the 44-feature schema,
and rerun from the frozen 68,298-row table with the remaining 43 fields. The
live code has started this correction, but the canonical feature manifest and
P3 result files inspected for this audit still describe the old 44-feature
run. Old and corrected statistics must not be mixed.

## Audit method

The audit followed the value path in both directions:

1. P3 `FROZEN_FEATURES` and the Stage23-B execution-column declaration;
2. Stage23-B `policy_features()` and `relation_features()`;
3. the Stage10/Stage18I frozen-policy table builders;
4. Stage10.1 `compact_source_row()`, `coverage_category()`, and
   `make_decision_row()`;
5. the Stage9 v6/v6.1 projection, semantic, risk-tail, and gate functions;
6. the Stage22-A candidate-bank contract and pose-delta calculation.

The current 68,298-row CSV was also checked for internal identities and
categorical association with the labels. The reported one-column AUC values
are diagnostic only: a one-hot logistic model was fitted in five
scene-disjoint folds using the same stable P3 scene assignment. They are not
new paper results.

## Exact dependency classification

### A. Direct row-level label leakage — delete

- `coverage_category`

Its source is:

- `is_true_harmful_like()`: requires
  `R0_label_for_audit == "harmful"` before returning the
  `true_harmful_like` category;
- `is_positive_r0_no_risk()`: requires
  `R0_label_for_audit == "no_risk_change"` and either R1 or R5 to be
  `beneficial` before returning `positive_but_R0_no_risk`;
- `coverage_category()`: places these label-dependent branches before the
  default `v6_like_covered` branch.

This is not merely a poorly named proxy. The value changes when the offline
target changes while every executable observation stays fixed.

### B. Label-tuned but execution-computable — retain with an explicit boundary

- `gate_e_pass`
- `gate_f_pass`
- `risk_tail_status`
- `positive_status`
- `low_confidence_status`

These five fields do not read the current row's R0/R1–R5 label when applied.
However:

- Gate E thresholds were selected by ranking candidate thresholds using
  harmful, beneficial, and no-risk counts.
- Gate F adds rules designed around the labeled remaining-harmful and
  contradictory-positive autopsies.
- `risk_tail_status` and `low_confidence_status` reuse those thresholds.
- `positive_status` is partly a recoding of Gate E/Gate F outcomes.

They are therefore legal execution-time features but not independent
confirmatory measurements. Keeping them is acceptable only under the
manuscript's retrospective, post-development boundary. A stricter future
confirmation should either freeze them before collecting labels or report a
raw-feature-only ablation.

### C. Row-computation label-free — retain

The following 38 fields have no static path from R0/R1–R5, `DeltaH`, an
offline effect label, a policy audit bucket, or a downstream detector metric:

- `source`
- `protocol`
- `native_candidate_count_for_sample`
- `pose_delta_rot_deg`
- `pose_delta_trans_m`
- `dense_token_available`
- `semantic_cache_available`
- `token_available`
- `max_nonfront_risk`
- `front_top1_risk`
- `front_top10_risk_mass`
- `front_risk_token_fraction`
- `front_risk_sweep_repeat_fraction`
- `front_free_space_crossing_tail`
- `front_boundary_damage_tail`
- `front_semantic_damage_tail`
- `positive_camera_entropy`
- `best_camera_positive_share`
- `max_support_gain`
- `max_target_gain`
- `max_free_space_gain`
- `support_camera_count_ge_0_20`
- `primary_v6_safe_score`
- `primary_multicam_positive_v6_1`
- `primary_safe_transition_support`
- `primary_num_positive_cameras`
- `primary_front_risk_tail`
- `primary_max_camera_risk_tail`
- `primary_low_confidence_semantic_ratio`
- `primary_best_projected_points`
- `primary_target_structure_support`
- `counterpart_source_available`
- `counterpart_rank0_pose_delta_rot_deg`
- `counterpart_rank0_pose_delta_trans_m`
- `rank0_pose_delta_rot_absdiff`
- `rank0_pose_delta_trans_absdiff`
- `rank0_both_dense_token_available`
- `rank0_both_semantic_cache_available`

“Label-free” here means that the row value is computable without reading an
effect label or downstream evaluation result. It does not prove that every
hand-written coefficient was designed before the authors inspected labels.
The workspace has no preregistration or time-stamped feature-design record
that would establish that stronger claim.

## Grouped lineage table

| Field group | Exact fields | Immediate value source | Label/downstream status | Recommendation |
|---|---|---|---|---|
| Candidate/source identity | `source`, `protocol`, `native_candidate_count_for_sample` | Stage22-A candidate grouping; native count is `len(candidates)` | Label-free | Keep |
| Proposal magnitude | `pose_delta_rot_deg`, `pose_delta_trans_m` | SE(3) delta `inv(T_base) @ T_prop`; rotation angle and translation norm | Uses neither `T_ref` nor a downstream metric | Keep |
| Evidence availability | `dense_token_available`, `semantic_cache_available`, `token_available` | Candidate membership in dense-token, semantic-cache, and Stage21B token manifests | Label-free availability flags | Keep |
| Historical gate summaries | `gate_e_pass`, `gate_f_pass`, `risk_tail_status`, `positive_status`, `low_confidence_status` | Stage10.1/Stage9 v6.1 gate and status functions | Label-tuned thresholds; row execution is label-free | Keep with retrospective boundary |
| Historical coverage taxonomy | `coverage_category` | Stage10.1 `coverage_category()` | Direct R0 and R1/R5 leakage | Delete |
| Dense/front risk tail | `max_nonfront_risk`, `front_top1_risk`, `front_top10_risk_mass`, `front_risk_token_fraction`, `front_risk_sweep_repeat_fraction`, `front_free_space_crossing_tail`, `front_boundary_damage_tail`, `front_semantic_damage_tail` | Dense-token margins and current/candidate projected semantic transitions | Pre-writeback proxy; no detector metric | Keep |
| Multi-camera positive evidence | `positive_camera_entropy`, `best_camera_positive_share`, `max_support_gain`, `max_target_gain`, `max_free_space_gain`, `support_camera_count_ge_0_20` | Current/candidate projected semantic fractions and their camera-wise gains | Pre-writeback proxy; no effect label | Keep |
| Primary evidence snapshot | all nine `primary_*` fields | `primary_evidence` copied from the same Stage9/Stage10 executable evidence | No row-level label dependency; composite formulas are post-development | Keep |
| Paired-source relation | all seven `counterpart_*`/`rank0_*` fields | Same-sample rank-0 proposal magnitudes and availability conjunctions | Label-free | Keep |

The Stage10 policy table also contains fields such as
`stage10_9_policy_bucket`, policy action, R0/R1–R5 labels, and audit
membership. Some of those historical buckets use labels directly. They are
not members of the 44-feature P3 vector, so no additional leakage path through
those excluded columns was found.

## Categorical crosstabs and single-column AUC

Counts below are ordered as beneficial / harmful / no-risk. AUCs are
scene-grouped one-column diagnostics for harmful-vs-safe and
beneficial-vs-no-risk, respectively.

| Field | Category crosstab | Risk AUC | Utility AUC |
|---|---|---:|---:|
| `source` | BEVCalib 2609/2167/29373; I2PNet 2521/3848/27780 | 0.5716 | 0.5007 |
| `protocol` | identical to `source` | 0.5716 | 0.5007 |
| `dense_token_available` | false 251/329/2863; true 4879/5686/54290 | 0.5087 | 0.4978 |
| `semantic_cache_available` | true 5130/6015/57153 | 0.4933 | 0.5023 |
| `token_available` | false 251/329/2863; true 4879/5686/54290 | 0.5087 | 0.4978 |
| `gate_e_pass` | false 4508/5257/51524; true 622/758/5629 | 0.5008 | 0.5054 |
| `gate_f_pass` | false 4574/5346/51897; true 556/669/5256 | 0.4987 | 0.5020 |
| `coverage_category` | positive-R0-no-risk 0/0/5922; risk-conflict 1634/0/13349; semantic-weak 304/367/5678; true-harmful-like 0/5043/0; v6-like 3192/605/32204 | **0.9580** | **0.5903** |
| `risk_tail_status` | no-clear 2255/2404/28794; elevated 1547/1765/17159; near-max 1040/1403/8618; strong-positive-near-max 249/393/2189; front-above-Gate-E 16/29/214; repeated-front-tail 23/21/179 | 0.5658 | 0.5364 |
| `positive_status` | partial 4197/4931/47830; Gate-F 556/669/5256; insufficient 154/154/2602; v6-without-strict-veto 157/172/1092; Gate-E-deferred 66/89/373 | 0.5143 | 0.5204 |
| `low_confidence_status` | within 4260/4955/47999; above 615/768/6516; near 255/292/2638 | 0.5116 | 0.5008 |
| `counterpart_source_available` | true 5130/6015/57153 | 0.4933 | 0.5023 |
| `rank0_both_dense_token_available` | false 251/330/2867; true 4879/5685/54286 | 0.5088 | 0.4978 |
| `rank0_both_semantic_cache_available` | true 5130/6015/57153 | 0.4933 | 0.5023 |

The small deviations from 0.5 for constant fields come from fold-specific
class prevalence and are not meaningful. The important result is structural:
`coverage_category` alone nearly identifies the harmful target because 5,043
of the 6,015 harmful rows are placed into a category that contains no safe
rows.

## Internal consistency checks

The surviving canonical Stage23-B table passed the following table-internal
checks:

- `source == protocol` for all 68,298 rank-0 rows;
- normalized `dense_token_available == token_available` for all rows;
- counterpart rotation and translation values match the other source's
  same-sample rank-0 row for all rows;
- both absolute-difference fields equal the recomputed paired magnitude
  differences for all rows within CSV precision;
- both paired availability conjunctions are correct for all rows.

These checks support the local relation logic. They do not replace upstream
reproduction.

## What cannot be independently verified now

The dependency class of every field is determined from source code; there is
no field whose direct label dependency remains unknown. The stronger
value-provenance claim is not currently available.

The live workspace no longer contains the Stage22-A candidate contract, the
BEVCalib and I2PNet frozen policy tables, the Stage21B token manifest, the
full multicamera/dense-token caches, or the original candidate caches under
`/home/jasongao/Data/CalibGuard`. Consequently, the 37 non-relation values
cannot be regenerated byte-for-byte from their original inputs in the current
environment. The canonical Stage23-B CSV is a hash-locked surviving
materialization, not an end-to-end reproducible feature build.

This limitation affects provenance, not the leakage verdict: the
label-reading branch is explicit in the tracked source and its target
association is directly observable in the surviving table.

## Exact keep/delete decision

### Delete from every model input

- `coverage_category`

### Keep in the corrective 43-feature rerun

- `source`
- `protocol`
- `native_candidate_count_for_sample`
- `pose_delta_rot_deg`
- `pose_delta_trans_m`
- `dense_token_available`
- `semantic_cache_available`
- `token_available`
- `gate_e_pass`
- `gate_f_pass`
- `risk_tail_status`
- `positive_status`
- `low_confidence_status`
- `max_nonfront_risk`
- `front_top1_risk`
- `front_top10_risk_mass`
- `front_risk_token_fraction`
- `front_risk_sweep_repeat_fraction`
- `front_free_space_crossing_tail`
- `front_boundary_damage_tail`
- `front_semantic_damage_tail`
- `positive_camera_entropy`
- `best_camera_positive_share`
- `max_support_gain`
- `max_target_gain`
- `max_free_space_gain`
- `support_camera_count_ge_0_20`
- `primary_v6_safe_score`
- `primary_multicam_positive_v6_1`
- `primary_safe_transition_support`
- `primary_num_positive_cameras`
- `primary_front_risk_tail`
- `primary_max_camera_risk_tail`
- `primary_low_confidence_semantic_ratio`
- `primary_best_projected_points`
- `primary_target_structure_support`
- `counterpart_source_available`
- `counterpart_rank0_pose_delta_rot_deg`
- `counterpart_rank0_pose_delta_trans_m`
- `rank0_pose_delta_rot_absdiff`
- `rank0_pose_delta_trans_absdiff`
- `rank0_both_dense_token_available`
- `rank0_both_semantic_cache_available`

For a minimal causal repair, do not simultaneously remove redundant or
constant fields. In this snapshot, `protocol` duplicates `source`,
`token_available` duplicates `dense_token_available`, and several paired
availability fields are constant. They can be studied in a later compactness
ablation, but changing them now would confound the leakage repair.

## Acceptance conditions for the repair

1. The feature manifest reports exactly 43 features, 30 numeric and 13
   categorical, and contains no `coverage_category`.
2. The forbidden-key checker rejects `coverage_category`.
3. All old 44-feature P3, P3-v2, figure, and manuscript numbers are marked
   invalid provenance and are not copied into corrected outputs.
4. The zero-margin full scene-grouped run is completed before any margin
   sensitivity rerun.
5. The manuscript calls the remaining Gate/status fields post-development,
   label-tuned, execution-computable summaries.
6. The paper does not claim end-to-end feature reproduction while the original
   candidate, policy, token, and semantic-cache inputs remain absent.
