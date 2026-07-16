# `coverage_category` 标签泄漏全工作区影响审计

审计日期：2026-07-16  
审计方式：只读追踪字段生成、特征清单、模型输入、下游产物和论文引用。除本报告外未修改代码或产物。

## 结论

这是致命的目标泄漏，不是普通的特征命名问题。

`coverage_category` 的历史定义直接读取当前候选的离线效果标签：

- `true_harmful_like` 要求 `R0_label_for_audit == "harmful"`；
- `positive_but_R0_no_risk` 要求
  `R0_label_for_audit == "no_risk_change"`，并读取 R1/R5 标签；
- Stage23-B 随后把该字段放进了执行特征清单；
- P3、Stage23-C/C3/C4、Stage24-A/B/B2 及若干更早的学习分支把它编码为模型输入。

因此，所有基于原 44 维特征模式的 AAAI-P3 学习结果都必须作废。场景隔离、
多随机种子、cluster bootstrap 和正 margin 重训都不能修复逐行目标已经进入输入的
问题。当前论文不能继续引用原 P3/P3-v2 数字，也不能保持
`paper_package_ready=true`。

这个问题不改变样本、标签或固定集合本身。P1/P2 标签恢复与敏感性、样本规模、
固定 332 行在不同效果定义下的重标记、以及显式 label-aware oracle 仍可保留。
历史 332 行的零 margin 组成也不会因为删除 `coverage_category` 而改变；但这不补回
缺失的 controller freeze/provenance，更不能把它升级成可执行策略证据。

审计时的 live worktree 已出现部分未提交修复：Stage23-B/P3 的当前源码已开始把
该字段移出 execution/frozen feature list，核心 leakage registry 也已加入显式禁用。
这只能说明修复方向正确。现存 canonical P3/P3-v2、Stage24-A/B、figure manifest
和 submission-readiness 仍是旧 44-feature 结果；Stage11/18/24-B/B2 的硬编码
feature list 也仍需处理。因此当前状态仍是 blocked，不能把源码 patch 当成结果修复。

## 泄漏强度

在 `outputs/stage23b_prewriteback_evidence_table.csv` 的 68,298 个 rank-0 行上，
该字段与 P3 目标的关系为：

| `coverage_category` | beneficial | harmful | no-risk |
|---|---:|---:|---:|
| `true_harmful_like` | 0 | 5,043 | 0 |
| `positive_but_R0_no_risk` | 0 | 0 | 5,922 |
| `risk_conflict` | 1,634 | 0 | 13,349 |
| `semantic_unavailable_or_weak` | 304 | 367 | 5,678 |
| `v6_like_covered` | 3,192 | 605 | 32,204 |

`true_harmful_like` 单独以 100% precision 标出 5,043 个 harmful，占全部
6,015 个 harmful 的 83.84%。把五个类别按同一批数据中的 harmful rate 排序，
单列描述性 ROC-AUC 已达到约 0.9588、AP 约 0.8801；原论文四模型的 harm AUC
为 0.9727--0.9886、AP 为 0.905--0.940。这个单列计算不是可报告的 OOF
估计，只用于说明泄漏足以解释 headline 的大部分强度。

`outputs/aaai_p3_feature_manifest.csv` 也明确记录了该字段为 categorical、
零缺失、五种取值，并被所有 learned models 使用。原检查器只根据字段名匹配
`label`、`metric`、GT 等禁用词，没有追踪字段依赖，因此错误地给出了
“no execution feature leakage”。

## 直接消费者

### 生成、展示和分层

| 脚本 | 用法 | 对决策的影响 | 主要产物与影响 |
|---|---|---|---|
| `scripts/audit_stage10_1_ordinary_1950_multicam_expansion.py` | 生成该字段；按类别做覆盖、失败和样例分解 | `stage10_small.decide` 先执行，类别后写入；Stage10.1 原 decision 不由该字段决定 | `stage10_1_ordinary_1950_decision_table.json` 的 decision 本身不受此字段影响；`coverage_decomposition`、按类别的 failure narrative 不能再解释为合法写回前分层 |
| `scripts/audit_stage10_2_failure_type_diagnosis.py` | 用 `true_harmful_like` 判定 `risk_captured`，并按类别解释 failure | 不改变 controller action | `stage10_2_harmful_accept_autopsy.json`、shift/component diagnosis 中“风险已被特征捕获”的部分是循环论证，需撤销或用原始风险特征重算 |
| `scripts/audit_stage10_3_r_aware_secondary_risk_defer_gate.py` | 仅把字段复制到审计样例 | 无 | action/count 可保留；展示字段应标成 audit-only |
| `scripts/audit_stage10_5_residual_contamination_diagnosis.py` | 仅做样例和分组计数 | 无 | category-based decomposition 需降级为标签后验描述 |
| `scripts/audit_stage10_6_quality_split_and_targeted_veto_probe.py` | 仅复制到 compact row | `coverage_category` 本身不参与 `stage10_6_bucket` | 此字段不改变 Stage10.6 数值；但 Stage10.6 另有直接使用效果标签定义 bucket 的独立 provenance 问题，不能据此宣称 executable controller |
| `scripts/audit_stage10_9_controlled_wider_validation.py` | 用于 `v6_like_multicam_positive_slice` 抽样 | 不进入 `frozen_policy_bucket` | preflight slice/manifest 需重建；冻结 bucket 不是由该字段决定 |
| `scripts/audit_stage10_9_controlled_wider_policy_transfer.py` | 用于审计 slice；`semantic_unavailable_or_weak` 还会触发 missing-evidence defer | 有一个直接 decision alias | 该特定类别由 `is_semantic_weak` 的首个分支产生，本身不依赖标签，预期可由原始 semantic availability predicate 等价替换；仍必须做集合等价重跑，不能继续消费混合 lineage 字段 |
| `scripts/audit_stage10_13_full_defer_taxonomy.py` | 把 `semantic_unavailable_or_weak` 当低置信度 flag，影响 taxonomy/recovery membership | 不改变冻结 accept，影响后验 recovery 分类 | taxonomy、recovery pool 和相关 Stage18A recovery 输入需重算或证明与原始 semantic predicate 完全等价 |
| `scripts/audit_stage23c2_heldout_no_risk_contamination_autopsy.py` | 作为 context feature 展示/对比 | 不训练新分数 | context 对比本身混入标签后验；同时它消费已污染的 Stage23-C score，所以整套 C2 结果需在 C 重跑后重建 |

### 训练、打分和“合法特征”判断

下表中的结果不能通过改文案保留，必须在去掉该字段后重新训练。

| 脚本 | 泄漏进入方式 | 受影响产物/claim |
|---|---|---|
| `scripts/audit_stage11_1_policy_distillation_surrogate.py` | `CATEGORICAL_FEATURES` 直接 one-hot 编码该字段 | `stage11_1_policy_distillation_*` 全部学习结果；“能蒸馏大类 defer、不能干净复现 accept”需重跑 |
| `scripts/audit_stage18a_cvpr_closure_package.py` | same-feature design matrix 直接包含该字段 | learned Pareto rows、`rule_non_dominated_in_audited_safety_regime` 以及“没有学习模型支配 rule”需撤销到 clean rerun；固定规则的 332 行本身不变 |
| `scripts/audit_stage18b_cvpr_reviewer_risk_reduction.py` | strong-learning design matrix 直接包含该字段；同一矩阵还进入部分 calibration/boundary/geometry 分析 | strong-learning、confidence、boundary/basin 的混合产物需整族重跑；固定 accept-set 的按 scene 计数不因本字段改变 |
| `scripts/audit_stage23b_unified_prewriteback_evidence_table.py` | 原版本把字段列入 `EXECUTION_FEATURE_COLUMNS` | evidence table 的其他列和行对齐仍可用；原 report 中“execution leakage=0”“legal execution feature”结论无效 |
| `scripts/audit_stage23c_rank0_moat_ranker_diagnostic.py` | 从 Stage23-B report 动态读取全部 execution features，ExtraTrees 直接训练 | `stage23c_rank0_moat_scores.csv`、source arbitration、top-k、threshold、pair/triplet、uncertainty、report 全部作废 |
| `scripts/audit_stage23c3_split_stable_no_gain_head.py` | 再次动态读取 Stage23-B execution features，并继承 Stage23-C 污染分数 | benefit/harm/no-gain/informativeness heads 及全部 C3 top-k/clean-prefix claim 作废 |
| `scripts/audit_stage23c4_legal_feature_separability.py` | `all_legal_features` 动态纳入该字段；另有 Stage23-C/C3 score families | “legal-feature separability”“best clean prefix 36”“representation bottleneck”需重跑；不能把现有 C4 当 clean upper bound |
| `scripts/audit_stage24a_observability_gap.py` | 从 Stage23-B execution list 动态建模 | held-out 0.9804/0.6861 AUC、0.9180/0.1457 AP、safe prefix 7,583 等全部作废 |
| `scripts/audit_stage24b_targeted_utility_evidence.py` | `MODEL_CATEGORICAL_FEATURES` 显式包含该字段 | 0.6882/0.1496、85/10/405、false-moat suppression 等全部作废 |
| `scripts/audit_stage24b2_utility_realization_redesign.py` | 继承 Stage24-B 的 categorical feature list | 历史 0.7157/0.1674、105/0/395 和 No-go 数字不能继续作为 clean diagnostic；当前 machine family 本来也缺失 |
| `scripts/audit_aaai_p3_scene_observability.py` 原 44-feature 版本 | `FROZEN_FEATURES` 与 `FROZEN_CATEGORICAL_FEATURES` 直接包含该字段，四个 learned families 全部使用 | 所有 learned OOF、AUC/AP、scene bootstrap、LOSO、source/night strata、coverage、top-k、feature manifest、report 和 Markdown 作废 |
| `scripts/run_aaai_p3_v2_retraining.py` 原版本 | 调用 P3 的同一 `load_frame` 和 feature schema | 零 margin 之外的 margin/source-transfer 重训即使跑完也仍污染；旧/中断任务不能发布 |

## 继承污染的消费者

这些脚本不一定直接写出 `coverage_category`，但读取了已污染分数、报告或
“leakage=0”结论，所以同样需要失效标记或重跑。

| 消费者 | 继承来源 | 必须处理的结果 |
|---|---|---|
| `scripts/audit_aaai_p3_v2_statistics.py` | 原 P3 OOF score 与 feature manifest | `outputs/aaai_p3_v2_stats/` 的 clustered metrics、paired gaps、bootstrap、tie-aware top-k、seed behavior 和 report 全部作废 |
| `scripts/audit_stage23c2_heldout_no_risk_contamination_autopsy.py` | Stage23-C scores/arbitration/top-k | 423-row false-moat autopsy、原因桶和 split distribution 需重建 |
| `scripts/audit_stage23l_label_objective_sensitivity.py` | Stage23-C/C3 排序 | 77/0/423、80/1/419、safe prefix 603 等排序解释需重建；no-risk 标签语义本身不受影响 |
| `scripts/audit_stage23qa_substrate_integrity.py` | C/C2/C3 数字和原 feature legality | “无 blocking issue”不再成立 |
| `scripts/audit_stage24_0_workspace_substrate_review.py` | Stage23 链和 name-only leakage check | `SubstrateReadyForStage24A` 与 `execution feature leakage=0` 作废 |
| `scripts/audit_mathematical_claim_contract.py` | 强制匹配 Stage18/23/24 旧数字 | 旧 contract pass 只能说明污染产物自洽，不能说明 claim 正确；必须更新 expected state |
| `scripts/audit_aaai_p1_evidence_recovery.py` 的 Stage24 对照段 | 读取 Stage24-A/B 作为历史证据 | P1 原始标签恢复不受影响；涉及 Stage24 观测性结论的附带叙述需去掉或换成 clean rerun |
| `scripts/check_aaai_submission_readiness.py` | 只检查旧 P3-v2 ready/hash，没有 feature lineage hard gate | 当前 `outputs/aaai_submission_readiness.json` 和 `paper/aaai2027/submission_readiness.md` 的 `paper_package_ready=true` 必须撤销 |
| `paper/aaai2027/make_figures.py` | P3-v2 metrics 与 top-k | Figure 2 全部、Figure 3a 作废；Figure 3b 的 P2 label sensitivity 可保留 |

## 当前 AAAI 论文必须撤销的内容

### 整体作废，等待 clean rerun

- 标题级和结论级“risk is more observable than utility”科学结论；
- abstract 中 0.973--0.989、0.667--0.684、AP lift 和 top-500 tie 结果；
- Introduction 中“effect labels are excluded”和“44 pre-writeback features”；
- Contributions 中“establish a large risk--utility separability gap”；
- Representation 小节的 44 = 30 numeric + 14 categorical 合法特征口径；
- Table 1 全部 P3-v2 数字；
- Figure 2 全部；
- Figure 3a 的 utility top-500；
- source subgroup、night/dark subgroup和 paired-gap 结论；
- 零 margin P3、任何复用旧 schema 的 `m=0.005` 重训和 source-transfer 结果；
- Conclusion 中四模型一致支持 observability gap 的表述；
- `paper_package_ready=true`、derived P3 reproducible/ready 以及相应 checker 输出。

Figure 1 的问题定义仍有价值，但 panel b 的
“No post-writeback evidence enters the score”与当前实际流水线不一致。在 clean
rerun 完成前，现有 Figure 1 也不能作为真实实现边界图使用。

### 可以保留

- P1 对 68,298 行原始 R0 效果标签的恢复与离散 count-change 审计；
- P2 的风险视图和 margin 敏感性：
  332 行在 R0/R2/R5 和 0.005/0.01 margin 下的重标记；
- 68,298 rank-0 行、34,149 samples、850 scenes、两候选源及标签总数；
- scene/sample fold assignment 本身；
- 历史 332 行的固定集合、场景分布和条件式 binomial upper bounds；
- Stage22 的显式 label-aware candidate-bank oracle headroom；
- Figure 3b 的 P2 组成敏感性；
- 论文格式、引用、匿名性和字体检查。

这些保留项仍受各自原有边界约束。特别是 332 行只有回顾性固定集合意义，
oracle 只有离线 headroom 意义。

## 历史 controller 结果的准确边界

删除 `coverage_category` 不会直接改变 Stage10.1 的原 decision，因为代码先调用
`stage10_small.decide`，再计算并附加该类别。Stage10.3/5/6 也只展示或复制该字段。
Stage10.9 的 `frozen_policy_bucket` 不读取该字段；full-transfer 中唯一 action 相关
用法是把 `semantic_unavailable_or_weak` 当 missing-evidence alias，该值由最前面的
原始 semantic-weak predicate 决定，可替换为同一原始 predicate 后做集合等价审计。

所以，coverage 泄漏本身不推翻“同一历史 fixed set 在 R0 下为 332/0/0”这个数值。
它推翻的是把该字段和由它训练出的分数称为合法写回前证据。

同时必须避免反向过度解释：Stage10.6 的 bucket 代码直接读取效果标签，Stage10.19
freeze/provenance 当前又缺失。因此，即使 332 集合不受这一个字段影响，也仍不能称为
当前可完整复现的无标签 controller。论文现在把它降为 retrospective composition
是正确边界。

本报告以 `coverage_category` 为主线，但这个追踪还暴露出一个独立边界：
Stage18B 把 `stage10_9_policy_bucket` 放入 categorical design matrix，而该 bucket
可追溯到 Stage10.6 的标签分流。若要恢复 Stage18A/B 为“合法写回前学习对照”，
不能只删 `coverage_category`，还必须把 historical action/bucket 全部保留为 target
或 audit metadata，禁止作为输入。否则旧分支仍不满足 pre-writeback claim。

## 最小安全修复清单

1. 把 `coverage_category` 注册为已知 label-derived audit metadata；从
   Stage23-B `EXECUTION_FEATURE_COLUMNS`、P3 frozen schema 和所有显式
   `CATEGORICAL_FEATURES` / `MODEL_CATEGORICAL_FEATURES` 中删除。
2. 如果仍需历史展示，优先改名为 `coverage_category_for_audit_only`。若为减少
   136,596 行表重建成本而保留原列名，必须有独立 audit-only registry，并让任何
   model/execution feature builder 遇到该列立即失败。
3. Stage10.9/10.13 不再读取混合类别；需要 semantic weak 时直接调用只依赖原始
   写回前量的 predicate，并验证新旧 semantic-weak ID 集合完全相同。
4. 泄漏检查从名称黑名单升级为 lineage 检查。每个执行特征至少记录
   `source_columns`、`uses_effect_label`、`uses_postwrite_metric`、
   `uses_historical_action`。
5. 增加标签不变性测试：固定所有原始写回前证据，置换 R0/R1--R5 标签后重算特征；
   任何 legal feature 都不得变化。
6. 增加消费者测试：动态和硬编码模型特征集合均必须与 audit-only/label-derived
   registry 交集为空；readiness checker 把此项设为 required hard failure。
7. 对 Stage18 等历史学习分支，同时禁止 `stage10_9_policy_bucket`、historical
   action/reason 和其它由离线标签定义的 bucket 作为模型输入。
8. 原 P3 协议已触发自己的 leakage stop condition。修复后应使用新的
   “post-discovery leakage-repair”协议和 43-feature schema
   （30 numeric + 13 categorical），不能把 clean rerun称为原预声明协议成功。
9. 旧 44-feature outputs 保留为 provenance 时，必须显式标记
   `invalid_due_to_label_lineage_leak`，不能继续由 checker、图表或 TeX 自动读取。

## 需要重跑的范围和顺序

### AAAI 当前投稿的最小闭合范围

1. 修复并重建 Stage23-B report/feature contract；表可以保留 audit-only 列，但
   execution list、schema hash、lineage audit 必须更新。
2. 从 clean 43-feature schema 重跑 AAAI-P3：
   四个 learned families、五个 outer folds、五个 seeds、全部 OOF 和完整性检查。
3. 用新的 OOF 重跑 P3-v2 clustered statistics、paired task differences、
   source/lighting strata、sample-constrained top-k 和两级 tie audit。
4. 零 margin 通过后，再重跑 inclusive `m=0.005`；任何旧分数重标记都不能替代 refit。
5. 重画 Figure 1 的真实边界、Figure 2 和 Figure 3a；Figure 3b 从 P2 原表复用。
6. 重写 abstract、Representation、Results、Limitations 和 Conclusion；clean
   结果若不再支持 headline，必须改论文主线。
7. 重新运行 submission checker、reproducibility checker、数学/claim contract、
   TeX 编译、字体、匿名性、引用和 figure hash 检查。

### 全工作区历史结果若继续保留为证据

按依赖顺序重跑：

1. Stage11.1；
2. Stage18A、Stage18B 的全部混合 artifact families；
3. Stage23-C → C2 → C3 → C4 → L → QA；
4. Stage24_0 → Stage24-A → Stage24-B → Stage24-B2；
5. 根 README、`state.md`、`task_plan.md`、`artifact_index.md`、
   `worklog.md`、CVPR claim map 和所有 readiness/audit JSON。

如果这些旧分支不再承担 AAAI 论证，成本更低也更安全的做法是明确标成
historical-invalidated，不重跑、不再引用数字。

## clean rerun 的放行条件

只有同时满足以下条件，P3 科学结论才可重新进入论文：

- 模型输入中不存在 `coverage_category` 或任何其它 label-derived alias；
- feature-lineage 与 label-permutation invariance 测试通过；
- 43-feature schema、代码提交、输入和所有输出 hash 冻结一致；
- 四模型、五 folds、五 seeds 无缺失 OOF；
- source/night、top-k、tie、margin 统计都来自 clean OOF 或 clean refit；
- readiness checker 对旧 44-feature artifacts 必须失败，对新 artifact family 才能通过；
- 最终 TeX、PDF、figure manifest、README/state/claim map 引用同一批 clean 数字。

在这些条件满足前，工作区的正确状态应是：
`AAAI submission blocked by fatal feature-lineage leakage; P1/P2 retained,
P3 withdrawn pending clean rerun.`
