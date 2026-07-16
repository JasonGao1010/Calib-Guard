# 泄漏修正后的 AAAI 论文重构策略

日期：2026-07-16  
证据状态：基于 live `aaai_p3_clean_staging`，尚未把 staging 当作 canonical
发布结果。本文只设计论文路线，不替代最终 hash、编译和 submission-readiness
审计。

## 研究判断

这项工作仍能写成一篇诚实的论文，但论文类型已经变了。它不再是一篇证明
“风险远比收益更可观测”的方法或发现论文，而应是一篇
**calibration writeback 的纠正性实证审计**：先恢复效果标签的来源，检查效果定义
是否稳健，再追踪特征谱系，最后报告删除目标派生字段后的负向复分析。

clean P3 的结论很明确。修正后的 43-feature、68,298-row、850-scene
scene-grouped OOF 结果中，四类学习模型的 harm-vs-safe scene-macro AUC 为
0.591--0.610，benefit-vs-no-risk 为 0.536--0.548，任务差异只有
0.048--0.077；四类模型方向一致，但预声明的 observability gate 失败。这个结果
可以支持“旧的大差异主张不成立”和“严格收益识别仍弱”，不能支持普遍的
observability asymmetry、在线控制器或部署安全。

## 标题

### 推荐标题

**Auditing LiDAR--Camera Calibration Writeback: Feature Lineage, Effect
Semantics, and a Corrective nuScenes Reanalysis**

这个标题准确标明了论文是 audit 和 corrective reanalysis，也把 feature lineage、
effect semantics 与 nuScenes 范围写进标题，不暗示新控制器或跨系统规律。

### 可用备选

1. **A Corrective Audit of LiDAR--Camera Calibration Writeback on nuScenes**
2. **Can Pre-Writeback Evidence Predict Calibration Effects? A
   Leakage-Repaired Retrospective Study**
3. **Calibration Writeback Under Metric and Lineage Uncertainty: A
   Retrospective BEVFusion Study**
4. **When Audit Metadata Encodes Outcomes: Reassessing Calibration Writeback
   on nuScenes**

第 4 个标题更醒目，但容易让审稿人期待一个跨任务、跨数据的通用 leakage
benchmark；按现有证据，推荐标题更稳。

### 禁止继续使用

- `Risk Is More Observable than Utility in LiDAR--Camera Calibration Writeback`
- 任何把 `safe`, `utility`, `generalizable`, `controller` 或 `deployment`
  放在无范围限定标题位置的版本

## 一句话 central claim

**On a 68,298-candidate retrospective nuScenes audit, effect conclusions change
with the metric and minimum-effect margin, and removing one target-derived
feature reduces the previously reported large separation to a weak
task-specific difference that fails the predeclared gate, showing that feature
lineage and effect semantics must be audited before interpreting calibration
writeback scores.**

这句话同时覆盖 P2、泄漏事故和 clean P3，不把弱差异写成普遍规律。

## 论文类型与论证主线

论文应自称：

> a critical empirical audit and corrective reanalysis

不应自称：

- a new calibration method;
- a writeback controller;
- a deployment-safety framework;
- a benchmark with external generalization;
- a proof that utility is intrinsically unobservable.

论证顺序应固定为：

1. **问题层**：估计一个外参更新，不等于知道是否应该写回。
2. **效果层**：离线 keep/write 效果可以定义，但“beneficial”依赖 detector、
   risk view 和最小效果阈值。
3. **谱系层**：任何声称 pre-writeback legal 的特征都必须沿值生成路径检查，
   名称黑名单不够。
4. **纠正层**：历史 44-feature 分析包含目标派生字段，整组结果失效；删除该字段
   后重新冻结并运行 43-feature protocol。
5. **结果层**：修正后仅有弱的任务特定差异，且两项任务本身不是同一 estimand；
   预声明 gate 失败，高分 utility 排名也不能形成干净写回前缀。
6. **意义层**：本例支持先做 effect-definition 和 lineage audit，再讨论 selector；
   不支持从当前分数直接设计 veto 或 accept policy。

## 保留、降级与撤销的贡献

### 保留为主要贡献

1. **候选级 keep/write 问题定义**

   把 calibration state estimation、proposal generation 和 downstream action
   effect 分开。该定义本身清楚、实用，也能与 calibration monitoring、robust
   fusion 和 selective decision work 建立准确边界。

2. **效果语义审计**

   P2 证明非零 R0 变化来自整数 matched-GT count change，而非浮点符号噪声；
   同时，332-row 历史集合在 R2 下变为 326/4/2，在 R5 下变为
   225/107/0，在 0.005 margin 下变为 296/0/36。这是当前最扎实、最有独立
   科学意义的实证结果。

3. **特征谱系事故与修复协议**

   `coverage_category` 直接读取 R0 和 R1/R5 label，却曾被声明为 execution
   feature。论文应说明为什么 scene-disjoint OOF、nested selection、多模型和
   bootstrap 都无法修复 row-level target-derived input，并给出
   audit-only/label-tuned/row-computation-label-free 三类谱系划分。

4. **泄漏修正后的负向复分析**

   43-feature clean P3 显示四类模型只保留 0.048--0.077 的弱任务差异，
   risk AUC 约 0.60、utility AUC 约 0.54，预声明 gate 失败。负向结果要作为
   论文结论，不得包装成“仍然显著，所以原结论基本成立”。

5. **分层复现边界**

   论文统计、标签恢复、clean P3 和图表可由保存下来的 hash-locked
   materialization 复算；原始 candidate generation、historical policy lock、
   token/semantic caches 和完整 perception stack 不能端到端重建。把这两层
   分开，是可信度的一部分。

### 仅保留为支撑性案例

- P1 的 68,298-row Stage5 effect trail 零错配恢复；
- 历史 332/0/0，只能称为 retrospective R0 composition；
- 332 rows 的 scene concentration、bootstrap 和 finite-sample upper bound，
  只能描述 observed-clean 样本；
- 两个 proposal sources 的同池描述，只能作为 strata，不是 source transfer；
- label-aware oracle 只能说明 candidate-bank headroom，不是方法性能。

### 必须撤销

- 旧 44-feature P3/P3-v2 的全部 AUC、AP、paired gap、source/night、top-k、
  tie 和 margin-retraining 主张；
- “risk is much more observable than utility”标题级结论；
- 四个模型一致就构成独立确认的说法；
- `coverage_category` 是 legal pre-writeback feature 或
  Stage23B execution-leakage=0 的旧判断；
- 历史 332 是 metric-independent utility 或部署 guarantee；
- harm score 可以直接发展为 safety veto 的暗示；
- 两源结果代表跨 source 泛化或单源可执行；
- 当前工作可从公共原始输入端到端复现；
- 单一 BEVFusion/R0 结果代表 LiDAR--camera calibration writeback 的一般规律。

## 七页结构

目标是约 3,700--4,000 个英文单词，正文控制在约六页，参考文献约一页。不要
保留旧稿中围绕“大 observability gap”展开的 Results/Discussion 结构。

| 页码 | 内容 | 目标字数 | 该页必须完成的判断 |
|---|---|---:|---|
| 1 | Abstract + 1 Introduction | 650--750 | 提出 writeback action-effect 问题；摘要直接报告泄漏修正、弱差异和 gate failed |
| 2 | 2 Related Work + 3.1 Action-effect definition | 550--650 | 与 calibration estimation/monitoring、robust fusion、selective learning 划清边界 |
| 3 | 3.2 Evidence populations + 3.3 Feature-lineage protocol | 700--800 | 交代 P1/P2/P3 的不同 population、43-feature schema、post-development 边界和 Figure 1/Table 1 |
| 4 | 4 Effect semantics and provenance results | 550--650 | 先给 P1/P2：标签可追溯、R0 非浮点噪声、metric/margin 改变历史集合解释；放 Figure 2 |
| 5 | 5 Leakage-repaired reanalysis | 650--750 | 报告 clean P3、predeclared gate failed、task population 不同、top-k 不可用；放 Figure 3/Table 2 |
| 6 | 6 Discussion, limitations, and conclusion | 500--600 | 解释事故意义、剩余 label-tuned features、单 detector/proxy、无 untouched confirmation、无端到端复现 |
| 7 | References | -- | 只保留直接参与问题定位与方法边界的文献 |

### 各节写作要求

#### Abstract

四句话完成：

1. concrete proposal 的 keep/write effect 不能由 calibration accuracy 自动推出；
2. P2 显示 effect semantics 和 margin 会改变历史“clean”解释；
3. feature-lineage audit 发现目标派生字段，clean rerun 后 AUC 只剩约
   0.60/0.54 且 gate failed；
4. 本文是 single-detector retrospective corrective audit，不是 controller 或
   safety guarantee。

摘要中不出现旧污染 AUC。

#### Introduction

贡献列表最多四项，对应问题定义、effect audit、lineage audit、corrective
negative result。不要把 provenance recovery 单独包装为算法贡献，也不要用
“first”除非后续文献审计能严格支撑。

#### Protocol

必须明确：

- Pool A 与 Pool B 虽然都是 68,298 rows，但不是同一科学 population；
- harm-vs-safe 与 benefit-vs-no-risk 的正类、负类和行数不同，两个 AUC
  不能解释成同一二分类问题的 paired treatment effect；
- clean protocol 是 **post-discovery frozen corrective protocol**，不是原始
  predeclared protocol 成功通过；
- 43 features 中 5 个仍是 label-tuned but execution-computable historical
  summaries，因此没有 untouched representation-level confirmation；
- Stage23B 是 surviving hash-locked materialization，不是可从原始 candidate
  cache 端到端重建的 feature build。

#### Results

按“effect validity -> lineage failure -> clean reanalysis”的顺序写。泄漏发现是
validity result，不应塞进 limitations。clean P3 的主要表达应是：

> All four learned families place harm above strict benefit in retrospective
> scene-macro ranking, but both tasks remain weakly separated and the
> predeclared gate fails.

紧接一句说明两个任务不共享相同的 comparison population。不要把
0.048--0.077 当成可泛化 effect size。

#### Discussion

讨论重点是：一个看似严格的 scene-grouped pipeline 仍可因 feature lineage
失败而产生可信外观；效果标签的语义变化又会改变“clean controller”的解释。
可提出的实践建议只有“先做 lineage/effect audit”，不能提出已经验证的 veto。

## 三张图

### Figure 1: Action-effect boundary and feature-lineage repair

**要传达的结论**

合法信息边界由值的生成路径决定，不由字段名决定；offline effect labels 只能用于
evaluation，`coverage_category` 从 label 侧回流到 model input，因此旧分析必须
整体失效，clean path 只保留 43 个允许字段。

**建议构图**

- 左：current transform、proposal、pre-writeback evidence；
- 中：43-feature model path；
- 右：offline keep/write replay 与 R0/R1--R5 labels；
- 红色虚线：历史 `coverage_category` label-to-feature 回流，带删除符号；
- 角标：38 row-computation label-free、5 label-tuned execution-computable、
  1 direct label-derived audit-only。

**数据与事实来源**

- `paper/aaai2027/feature_lineage_manifest.json`
- `paper/aaai2027/feature_lineage_audit.md`
- `outputs/aaai_p3_label_leakage_incident.json`
- `paper/aaai2027/p3_leakage_repair_protocol.md`

这张图是协议/事故图，不是 performance figure。可以标注
5,043/6,015 harmful rows 进入 `true_harmful_like`，但必须写成 leakage
diagnostic。

### Figure 2: Effect meaning changes across risk views and margins

**要传达的结论**

R0 的非零符号不是浮点噪声，但历史 332-row “clean”组成依赖测量目标和最小效果
阈值；因此它不能被称为一般 utility guarantee。

**建议构图**

- Panel (a)：R0、R2、R5 下 332 rows 的 beneficial/harmful/no-risk stacked bars；
- Panel (b)：margin 0、0.0025、0.005、0.01、0.02 下同一集合的组成；
- 图注写明 R1--R5 是 sensitivity views，不是 alternative ground truths。

**数据来源**

- `outputs/aaai_p2_accepted_set_sensitivity.csv`
- `outputs/aaai_p2_effect_margin_counts.csv`
- `outputs/aaai_p2_effect_label_sensitivity_report.json`

### Figure 3: Leakage-repaired task-wise ranking and operational composition

**要传达的结论**

修正后，四类模型的 harm ranking 约为 0.60、strict-benefit ranking 约为
0.54，差异小于旧主张且未通过预声明门；utility top-500 仍混入大量 no-risk 和
harmful rows，不能直接变成 accept threshold。

**建议构图**

- Panel (a)：四个 learned families 加两个 deterministic references 的两项
  scene-macro AUC 与 95% scene-bootstrap CI；
- Panel (b)：四个 learned families 的 utility top-500 B/H/N composition；
- 不画把两项任务当成同一 estimand 的显著性括号；
- 可在图注报告 task-wise row counts：68,298 与 62,283。

**数据来源**

- `outputs/aaai_p3_clean_staging/aaai_p3_model_metrics.csv`
- `outputs/aaai_p3_clean_staging/aaai_p3_bootstrap_summary.csv`
- `outputs/aaai_p3_clean_staging/aaai_p3_topk_composition.csv`
- `outputs/aaai_p3_clean_staging/aaai_p3_observability_report.json`

最终绘图必须改读 canonical clean 输出；staging 只用于当前设计。

## 两张表

### Table 1: Evidence ledger and claim boundary

**结论**

P1、P2、clean P3、历史 332 和旧 44-feature P3 的证据角色不同，不能相互替代。

**建议列**

`Evidence item | Population/unit | Live status | Allowed paper use | Forbidden
interpretation`

**建议行**

- P1 recovered Stage5 effect trail；
- P2 metric/margin sensitivity；
- historical 332-row composition；
- clean 43-feature P3；
- contaminated 44-feature P3；
- end-to-end perception reproduction。

**数据来源**

- `outputs/aaai_p1_evidence_recovery_report.json`
- `outputs/aaai_p2_effect_label_sensitivity_report.json`
- `outputs/aaai_p3_clean_staging/aaai_p3_observability_report.json`
- `outputs/aaai_p3_label_leakage_incident.json`
- `paper/aaai2027/reviews/reproducibility_gap_audit.md`

### Table 2: Leakage-repaired P3 exact results

**结论**

所有 learned families 都只有弱 scene-level separability；utility top ranks
没有形成干净、可执行的 strict-benefit region。

**建议列**

`Model | Harm scene AUC [95% CI] | Benefit scene AUC [95% CI] | Utility
top-500 B/H/N | Beneficial-only prefix`

**当前 staging 数字**

| Model | Harm scene AUC [95% CI] | Benefit scene AUC [95% CI] | Utility top-500 B/H/N | Clean prefix |
|---|---:|---:|---:|---:|
| Logistic | 0.607 [0.597, 0.618] | 0.537 [0.525, 0.549] | 60/145/295 | 0 |
| Linear margin | 0.610 [0.600, 0.620] | 0.536 [0.524, 0.548] | 62/85/353 | 0 |
| Gradient boosted | 0.604 [0.593, 0.615] | 0.548 [0.537, 0.560] | 70/90/340 | 1 |
| Small MLP | 0.591 [0.580, 0.602] | 0.546 [0.534, 0.558] | 61/97/342 | 0 |

表下注明：linear margin 使用 raw decision score；两个任务的 comparison
population 不同；`clean prefix` 按完整 score block 计算。

## 如何写污染前后，而不把旧结果当证据

### 可以写

1. 在 Method/Integrity Audit 中说明旧 44-feature run 的目标派生路径和协议
   stop-condition 被触发。
2. 旧 apparent AUC 范围最多出现一次，用于量化事故影响，并标记为
   **invalid diagnostic output**。
3. 明确写出：旧结果不进入 contribution、abstract、main result table、
   statistical inference 或 conclusion。
4. clean 43-feature run 是 post-discovery corrective reanalysis；它回答的是
   “删除已确认泄漏后，原问题还剩多少证据”。
5. 旧 artifacts 放在带 `invalid`/`contaminated` 标记的 provenance 目录，方便
   审计，不让绘图和 checker 自动读取。

### 禁止写

- “性能从 0.98 降到 0.60”作为模型性能比较；
- “删除一个特征导致 38% AUC drop”；
- 对 contaminated 与 clean run 做显著性检验；
- 把旧 run 称为 baseline、full model 或 ablation；
- 因 clean gap 的 CI 为正就说“原结论仍被验证”；
- 用“the leakage only inflated magnitude”淡化它对 central claim 的失效作用。

### 推荐段落

> A feature-lineage audit found that one historical audit category was a
> deterministic function of the offline effect labels and had been promoted
> into the model input. We therefore invalidate the complete 44-feature result
> family rather than treating the field as an ordinary ablation. Under a
> post-discovery protocol frozen before rerunning the models, we remove this
> field, preserve the population, folds, model menu, and task definitions, and
> report only the resulting 43-feature analysis as scientific evidence.

如果需要交代旧 apparent numbers，可放紧接的一句：

> The invalidated run is retained only as incident provenance; none of its
> estimates or intervals contributes to the claims below.

## 主要审稿风险

| 风险 | 严重度 | 当前能否靠写作修复 | 处理方式 |
|---|---|---|---|
| 自我发现的 leakage 被视为工程 debugging，而非 AAAI 贡献 | 致命/高 | 不能 | 把论文定位为可迁移的 integrity question，但若没有多 pipeline 验证，承认 novelty ceiling |
| clean P3 gate failed，中心实证信号弱 | 高 | 不能 | 把负向纠正结果作为结论，不制造新 broad claim |
| 剩余 5 个特征仍是 label-tuned historical summaries | 高 | 部分 | 主文披露；最好补 raw-primitives-only 或去 historical-gate ablation |
| 单一 BEVFusion evaluator 与自定义 R0 proxy | 高 | 不能 | 标题和结论绑定 BEVFusion/R0/nuScenes；AAAI 若继续投稿，最好补第二 detector 或 official metric bridge |
| 两项 AUC 比较不同任务与不同 population | 高 | 能 | task-wise 报告，paired gap 只作描述，不作为统一 effect size |
| 历史 332 缺 policy lock 和 development-scene provenance | 高 | 能限制，不能补证据 | 只作 retrospective R0 case，不放在主贡献首位 |
| 无 repeated-inference noise floor | 中高 | 不能 | margin 只称 sensitivity，不能称 calibrated significance threshold |
| 两个 source 同时进入表示，未测 source transfer | 中高 | 部分 | 明确 runtime dependency；不写 generalization |
| 原始 candidates/caches/patches 缺失，不能端到端复现 | 高 | 不能 | 使用 derived-statistics reproducibility 口径，Table 1 明示 |
| 事故后 reviewer 对全工作区产生信任折扣 | 高 | 部分 | machine-readable lineage manifest、label-invariance tests、fresh hashes、canonical-only figures 和 hard-fail checker |

## 建议投稿 verdict

### 对当前证据的判断

**不建议把修正后的现有证据直接投稿 AAAI Main Technical Track。预期 verdict
仍是 Reject 或 Weak Reject。**

原因不是论文不能写，而是 AAAI 主赛道的贡献上限不够：

- 原中心现象在 clean rerun 后未通过预声明门；
- 新主线主要是一次本工作区的 feature-lineage 事故与纠正性复分析；
- 没有第二 detector、official detector metric、untouched confirmation 或跨
  pipeline 验证；
- end-to-end perception reproduction 仍不成立。

在不新增关键证据的情况下，这份稿子更适合作为技术报告、arXiv corrective
preprint、reproducibility/negative-results workshop，或后续更完整研究的
integrity case study。它应当继续重写，因为这能把工作区事实收干净，但
“稿子写完”不能等同于“达到 AAAI main 投稿线”。

### 若仍以 AAAI 为目标，最低增补线

至少完成下列三类中的两类，并且第一类不可缺：

1. **表示独立性**：raw-primitives-only 或删除全部 historical
   gate/status summaries 的 scene-grouped clean ablation；
2. **效果外部性**：第二 fusion detector，或 official mAP/NDS/false-positive-aware
   effect 加 repeated-inference noise floor；
3. **审计一般性**：把 lineage/invariance audit 应用于至少一个独立
   calibration/action-selection pipeline，而不是只解释本项目事故。

derived artifact 应整理成外部机器可运行的最小包；如果仍无法端到端生成
candidate features，主文要保持“paper-facing derived statistics reproducible”
口径。

## 重写时的最后约束

- 任何图表和 TeX 只读取 clean canonical 输出，不能读取旧 canonical P3/P3-v2；
- abstract、title、contribution、results、discussion、conclusion 使用同一 claim
  boundary；
- 旧 broad headline 在 README、claim map、checker 和 paper package 中一起撤销；
- staging 转 canonical 后重新核对本策略中的精确数字；
- final reviewer round 的首要问题不是“写得是否漂亮”，而是“是否仍有一句话把
  weak corrective result 写成 broad scientific law”。
