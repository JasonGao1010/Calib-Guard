# 旧污染 P3 / P3-v2 主张清单

审计快照：2026-07-16 当前工作树。  
范围：live docs、AAAI/CVPR paper-facing 文档、图表生成链、submission /
reproducibility / workspace / claim checkers、相关测试。本文不重新判定
P1/P2；只追踪 `coverage_category` 标签谱系泄漏后仍残留的旧 P3、P3-v2
及其 Stage23/24 下游结论。

## 结论

当前工作区已经在 `README.md:9-26`、`state.md:7-20` 和
`paper/aaai2027/p3_leakage_repair_protocol.md` 正确记录致命泄漏，但大量
live 文档、正文、图表、历史 gate 和一致性 checker 仍把污染结果写成
`ready`、`supported` 或当前事实。因此当前状态仍是：

- 原 44-feature P3/P3-v2 的 AUC、AP、paired gap、source/night strata、
  top-k、clean-prefix 和 tie 结论全部撤销；
- Stage11.1、Stage18A/B、Stage23-C/C2/C3/QA/C4/L、
  Stage24_0/A/B/B2 中消费 `coverage_category` 或污染分数的学习/排序结论
  全部降为 `historical-invalidated`；
- P1 标签恢复、P2 风险定义与 effect-margin 敏感性、Stage22 label-aware
  oracle 的“候选库 headroom”角色可保留；
- 原 P3 协议、旧报告和旧 reviewer 意见可以保留为事故 provenance，但
  不能继续被 current docs、TeX、figure 或 checker 当成有效证据。

本文采用四种处理建议：

- **撤销**：从当前 claim、readiness 和 paper-facing 数字中删除；
- **重写**：待 43-feature clean full rerun 后用新结果替换；
- **历史失效保留**：保留原文/原产物用于 provenance，但加醒目的
  `invalid_due_to_label_lineage_leak` 标记，且不再被 checker 消费；
- **保留**：内容本身未被这次泄漏推翻。

## 一、根目录 live truth 文档

| 文件与行号 | 当前残留 | 建议 |
|---|---|---|
| `README.md:7`、`README.md:35` | 仍把 “Risk Is More Observable than Utility” 和 risk–utility gap 写成已收束投稿主线。 | **重写/暂存为候选标题**。在 clean full result 冻结前只能写“待重新判定”；若 gap 消失，标题和四条主线中的 observability contribution 必须撤销。 |
| `README.md:49-67`、`README.md:153-162`、`README.md:193-202` | Stage23-C/C2/C3/QA/C4/L、Stage24_0/A/B/B2 的旧 top-500、clean prefix、AUC/AP 和 `ready/result_level` 仍以陈述语气出现。 | **历史失效保留**。整段加统一前缀：这些排序/学习结果消费了标签派生特征或污染分数，数字只作事故前历史，不是当前证据。Stage22 oracle 和 no-risk 标签语义可单独保留。 |
| `README.md:1291-1293` | 写成 P3 已进入正文主表，AAAI observability headline 以旧 P3 为准。 | **撤销**。改成旧主表、PDF 和图已失效，clean P3 尚未冻结。 |
| `README.md:1315-1320` | “可以写”的 Stage23-C 至 Stage24_0 数字仍被授权。 | **撤销授权**，改成 `historical-invalidated`。 |
| `README.md:1322` | 明确授权旧 P3 scene AUC 0.9522–0.9698、utility 0.5880–0.6050、paired gap 和 clean prefix。 | **撤销**。这是最直接的 stale paper-facing claim。 |
| `README.md:9-26`、`README.md:39-45` | 已明确泄漏、43-feature 修复、P1/P2 保留和 PDF 不可投稿。 | **保留**，并作为 README 的当前 master verdict。 |
| `state.md:22`、`state.md:27` | 当前 paper type 和 frozen contribution set 仍把 observability asymmetry 写成既定贡献。 | **重写为 provisional**，待 clean result 决定保留还是转 leakage/integrity negative paper。 |
| `state.md:183-223` | Stage23-C 至 Stage24-B 仍为 `ready=true` 当前事实，并保留全部污染排序数字。 | **改成 historical-invalidated 索引**；不得继续写成当前已验证状态。 |
| `state.md:251-259` | “可写事实”仍授权 Stage23-C/C2/C3/QA/C4/L、Stage24_0 和旧 AAAI-P3 数字。 | **撤销/改写**。`state.md:258` 已把 Stage24-A/B 降成 legacy，但 `state.md:251-257,259` 仍与 `state.md:48-49` 冲突。 |
| `state.md:285-286` | “已验证状态”仍把旧 P3 报告写成 `ready=true`，并称 44 个合法特征、200 fits、10,000 bootstrap 已通过。 | **撤销**。改成“旧 canonical 报告是污染 provenance；clean v3 尚未发布/已由新报告替换”。 |
| `state.md:7-20`、`state.md:37-49` | 已正确宣告旧 P3/P3-v2 和全部下游消费链失效。 | **保留**，并让后文服从这两段。 |
| `task_plan.md:27-34`、`task_plan.md:45` | working title、贡献 2 和 P3 exit condition 仍预设 gap 成立。 | **改成条件式**：clean rerun 若支持才保留；否则启动 leakage/integrity paper 方案。 |
| `task_plan.md:71-72` | observability pass gate 尚可作为预声明门，但 method-route 仍以污染 Stage23-C benefit rate / clean prefix 36 为参照。 | `task_plan.md:71` **保留为 clean P3 判定门**；`task_plan.md:72` **撤销**，Stage23-C reference 已失效。 |
| `task_plan.md:83` | 把 Stage24-A/B outputs 称为 current machine-verifiable anchors。 | **撤销**。只可称 historical-invalidated artifacts。 |
| `task_plan.md:89-93` | 旧协议、旧 P3-v2 AUC/AP、top-500、tie 和 result level 仍列为 evidence pointers。 | **撤销/历史失效保留**。新增 clean repair protocol 和 clean v3 report 作为唯一 active pointer。 |
| `artifact_index.md:7` | 核心文档简介仍把 Stage23/24 链作为当前完成证据。 | **改写**，在索引层标记 affected families 为 historical-invalidated。 |
| `artifact_index.md:25` | `aaai_reproducibility_readiness` 被解释成 paper analysis ready。 | **撤销**，旧 checker 只验证了污染 OOF hash。 |
| `artifact_index.md:37-44` | 当前投稿主线、main.tex 状态和原 P3 protocol 仍按旧结果叙述。 | **重写**；原协议改为 failed/superseded provenance，repair protocol 成为 active authority。 |
| `artifact_index.md:74-84` | P3 family 标为 completed，旧报告、AUC、top-k 和 decision 被列为主结论。 | **历史失效保留**，标题改为 “invalidated first P3 run”；不得列在 current completed evidence 中。 |
| `artifact_index.md:521-649` | Stage23-C 至 Stage24-B2 的报告与数字仍标 `ready=true` 或当前读法。 | **整段降级为 historical-invalidated**。Stage23-B 的行对齐表可保留，但原 execution-feature legality 结论不能保留。 |
| `artifact_index.md:736-737` | 再次称 AAAI-P3 当前可机验且主门通过。 | **撤销**。 |
| `worklog.md:26` | 写“这次事故不改变 P1/P3 数字”。 | **补充更正**：Stage23-B 覆盖事故本身未改数字，但随后发现的 feature-lineage 事故确实推翻 P3。 |
| `worklog.md:28-35` | 旧 44-feature P3 被记录为完成结果。 | **历史失效保留**，不要删除历史；在其前新增 superseding incident entry，明确所有数字不可引用。 |
| `worklog.md:67-95`、`worklog.md:114-160` | Stage24-B2/B/A/0 和 Stage23-L/C4/QA/C3/C2/C 的旧结论使用“当前结果/判断”。 | **历史失效保留**；用一个后续 correction entry 统一覆盖，避免逐条改写历史日志。 |

## 二、claim map、research contract 与 paper authority

| 文件与行号 | 当前残留 | 建议 |
|---|---|---|
| `paper/aaai2027/claim_evidence_map.md:9-10` | Q1/Q2 把旧 P3 scene AUC、paired gap、top-500 和 clean prefix 标为 supported。 | **撤销**，状态改为 blocked pending clean rerun；clean result 冻结后再重建。 |
| `paper/aaai2027/claim_evidence_map.md:14` | Q4 把两 source 的旧 AUC 方向标 supported。 | **撤销**；source-stratified 模型同样使用污染特征。 |
| `paper/aaai2027/claim_evidence_map.md:16` | D1 把旧四模型 top-500、clean prefix 和 1,497-row tie 标 supported。 | **撤销**。 |
| `paper/aaai2027/claim_evidence_map.md:17` | Stage24-B2 仅因 machine family 缺失而 blocked。 | **改写 blocker 原因**：即使恢复文件，该分支也因 `coverage_category`/污染 Stage24 链而失效，必须 clean rerun 才能恢复。 |
| `paper/aaai2027/claim_evidence_map.md:11-12` | P1/P2 的 332 composition、R0 离散性和 metric dependence。 | **保留**。 |
| `paper/aaai2027/claim_evidence_map.md:15` | Stage22-C label-aware oracle 6,280/0/0 只作 headroom。 | **保留 oracle 角色**，不得与污染 selector 排名混合。 |
| `paper/cvpr2027/claim_evidence_map.md:41` | Stage23-B 被写成排除了 labels 的 legal execution table。 | **改成历史失效**：行对齐/物化仍可用，原 execution-feature boundary 错误。 |
| `paper/cvpr2027/claim_evidence_map.md:42-51` | Stage23-C 至 Stage24-B2 全部仍标 supported。 | **历史失效保留**。CVPR map 已是历史目录，但仍应加文件级 banner，避免被 live checker 或写作脚本误用。 |
| `paper/aaai2027/research_contract.md:9`、`paper/aaai2027/research_contract.md:17-22` | 标题和 RQ1/RQ2/RQ4 仍把 observability 作为 active paper identity。 | **版本升级并改成 provisional**。 |
| `paper/aaai2027/research_contract.md:29`、`paper/aaai2027/research_contract.md:31` | C2/C4 仍等待 P3/P3-v2，但未记录 first P3 已因泄漏失败。 | **改写状态**：first P3 invalid；clean repair audit pending。C4 的 P2/oracle 部分可保留，ranking 部分待重算。 |
| `paper/aaai2027/research_contract.md:104-117` | observability gate 可作 clean rerun 的预声明；method-route 仍绑定 Stage23-C 和 clean prefix 36。 | clean P3 gate **保留**；Stage23-C-based method exception **撤销**。 |
| `paper/aaai2027/research_contract.md:137` | 已预声明 gap 消失即撤销 central claim。 | **保留并记录已触发“重新评估”状态**，直到 clean result 作出最终判断。 |
| `paper/aaai2027/claim_intent_manifest.json:24-33` | C-002 仍是 active separability claim。 | **改成 conditional/withdrawn_pending_clean_rerun**。 |
| `paper/aaai2027/claim_intent_manifest.json:48-60` | C-004 的 oracle-vs-executable distinction。 | 其中 oracle/headroom 逻辑 **保留**；若引用旧 learned ranking，则必须换成 clean result。 |

## 三、当前稿件和 paper-facing 文档

### 1. `main.tex` / `main.pdf`

| 行号 | 当前残留 | 建议 |
|---|---|---|
| `paper/aaai2027/main.tex:20` | 旧 headline title。 | **重写/条件保留**，取决于 clean full result。 |
| `paper/aaai2027/main.tex:28-44` | 摘要中的 0.973–0.989、0.667–0.684、AP lift、top-500 tie 和 observability conclusion。 | **全部撤销并重写**。 |
| `paper/aaai2027/main.tex:62-71` | 声称 effect labels 被严格排除，但旧 representation 实际含其派生字段。 | **改写为事故与修复后的信息边界**；不能把旧 run 描述成合规。 |
| `paper/aaai2027/main.tex:84-108` | 44-feature representation、四模型和“大 risk–utility gap”贡献。 | **重写**为 43-feature clean schema 和实际 clean 结果；若 gap 不成立，改成 lineage-audit / corrective reanalysis contribution。 |
| `paper/aaai2027/main.tex:189-198` | Figure 1 caption 声称 offline labels 未进入 score。 | 作为理想协议可以保留，但必须明确 first run 违反了该边界；现图建议重画。 |
| `paper/aaai2027/main.tex:224-259` | 44 features、14 categoricals、旧 MLP row-level early stopping、旧统计口径。 | **重写**：43 features、13 categoricals、raw linear margin、无 row-level MLP internal validation，并引用 repair protocol。 |
| `paper/aaai2027/main.tex:281-293` | Figure 3a 的旧 utility top-500/tie；Figure 3b 为 P2。 | Figure 3a **撤销重画**；Figure 3b **可保留数据**，但 composite figure 必须重新生成。 |
| `paper/aaai2027/main.tex:295-353` | 旧 P3-v2 主结果段、Table 1 和 Figure 2。 | **全部撤销并用 clean statistics 替换**。 |
| `paper/aaai2027/main.tex:355-397` | source/night strata、旧 top-500 和 tie-block 解释。 | **全部重算/重写**。 |
| `paper/aaai2027/main.tex:415-424`、`paper/aaai2027/main.tex:435-453` | discussion 仍从污染 gap 推出 safety veto plausibility，并只把 representation bias 当 limitation。 | **重写**：direct label lineage 是 validity failure，不是普通 limitation。 |
| `paper/aaai2027/main.tex:471-483` | conclusion 明确宣称四模型一致证明 risk 更可观测。 | **撤销并重写**。 |

`paper/aaai2027/main.pdf` 是上述 stale TeX 的编译物，必须整体重新编译，不能
继续作为 submission candidate。

### 2. Paper package README、报告和复现说明

| 文件与行号 | 当前残留 | 建议 |
|---|---|---|
| `paper/aaai2027/README.md:8-12` | 旧科学 verdict。 | **撤销/重写**。 |
| `paper/aaai2027/README.md:19-32` | 旧 P3-v2 AUC/AP、paired gap、night、top-500 被列为 current paper-facing evidence。 | **全部撤销**；P1/P2 条目保留。 |
| `paper/aaai2027/p3_observability_report.md:1-33` | 原 44-feature P3 完整报告。 | **历史失效保留**，文件首部加醒目 invalid banner；不得覆盖成 clean report，以保留事故 provenance。clean report 应由 v3 canonical 输出重新生成。 |
| `paper/aaai2027/p3_observability_protocol.md:3-5` | 自称 final authority。 | **改成 failed original protocol / superseded**，active authority 指向 `p3_leakage_repair_protocol.md`。 |
| `paper/aaai2027/p3_observability_protocol.md:27-31` | 原 legal boundary 未识别 `coverage_category`。 | **历史失效保留并注明违反**。 |
| `paper/aaai2027/p3_observability_protocol.md:51` | 旧 MLP early stopping。 | **不改写历史协议本体**；由 repair protocol 记录取消。 |
| `paper/aaai2027/p3_observability_protocol.md:53`、`paper/aaai2027/p3_observability_protocol.md:80` | Stage23-C reference / method-route anchor。 | **标记失效**。 |
| `paper/aaai2027/p3_observability_protocol.md:84` | “发现泄漏不得 ready”的 stop condition。 | **保留**，这是认定原 run 失败的重要 provenance。 |
| `paper/aaai2027/reproducibility.md:8-11`、`paper/aaai2027/reproducibility.md:24-30` | 宣称 P3、P3-v2 和 figures 可复现且 ready。 | **撤销**，改成“污染 run 可重现但不科学有效；clean run pending/ready 状态另列”。 |
| `paper/aaai2027/reproducibility.md:100-116` | 把旧 OOF hash 当 frozen valid input。 | **更新为 clean canonical hash**；旧 hash只放 incident provenance。 |
| `paper/aaai2027/reproducibility.md:131-137` | expected `paper_analysis_ready=true`。 | **改成当前 false**，直到 clean P3、P3-v2、figures 和 TeX 全部冻结。 |
| `paper/aaai2027/reproducibility.md:174-207` | P3 命令和 expected old result level。 | 命令可保留 staging/publish 边界；expected result level **撤销并改为由 clean report 决定**。 |
| `paper/aaai2027/reproducibility.md:209-242` | P3-v2 说明默认读取旧 frozen OOF。 | **更新 clean hashes和 v3 provenance**。 |
| `paper/aaai2027/reproducibility.md:275-281` | 仍称 full 44-feature P3。 | **改为 43-feature clean audit**；旧 44-feature 只作 incident history。 |
| `paper/aaai2027/submission_readiness.md:5-9`、`paper/aaai2027/submission_readiness.md:42-58`、`paper/aaai2027/submission_readiness.md:63-65` | 旧生成报告写 `paper_package_ready=true`、P3-v2 pass、无 required blocker。 | **立即作废并重生成**。当前至少应因 clean P3、clean P3-v2、stale figures 和 stale TeX 失败。 |
| `outputs/aaai_submission_readiness.json:883-886` | 机器输出仍为 `paper_package_ready=true`。 | **作废并由修复后的 checker 重生成**。 |

### 3. Draft / outline / configuration 文件

| 文件与行号 | 建议 |
|---|---|
| `paper/aaai2027/manuscript_content_v4.md:1,5,15,17,68,78,94-125,141,147,155` | **历史失效保留或整体重写**；包含旧标题、44-feature、全部旧主表/source/top-k/tie 和结论。 |
| `paper/aaai2027/rewrite_blueprint.md:27,36,61-62,79,107-115,136` | **重写**；旧 P3 数字和 Stage23 top-500 不能继续承载 paper argument。 |
| `paper/aaai2027/paper_outline_v3.md:25,30,49,104,138,207,215,220` | **重写**为 clean-result 或 leakage/integrity paper outline。 |
| `paper/aaai2027/argument_blueprint_v3.md:33,38,66,88,94,105` | **条件重写**；tie-handling原则可保留，旧 P3/P3-v2 evidence pointer 和 separability conclusion 不可保留。 |
| `paper/aaai2027/paper_configuration_record.md:15,24` | **更新标题和 evidence family 状态**。 |
| `paper/aaai2027/internal_review_round1.md:11,21` | **历史失效保留**，加“pre-leakage review, superseded by round1_devil”标记；不可继续当最终 reviewer score。 |

## 四、图表和绘图链

| 文件与行号 | 当前残留 | 建议 |
|---|---|---|
| `paper/aaai2027/make_figures.py:2`、`paper/aaai2027/make_figures.py:31-34` | generator 明确读取旧 P3-v2 metrics/top-k。 | **更新 clean P3-v2 inputs**。 |
| `paper/aaai2027/make_figures.py:456-558` | Figure 2 完全由污染 P3-v2 AUC/AP/source/night 数据生成。 | **全部重画**。 |
| `paper/aaai2027/make_figures.py:561-697` | Figure 3a 使用污染 utility top-k；Figure 3b 使用有效 P2 sensitivity。 | **重做 composite**；保留 3b 数据，替换 3a。 |
| `paper/aaai2027/make_figures.py:700-729` | manifest 仍可为旧 inputs/outputs 生成“hash 一致”。 | **增加 clean schema/report hash 与 incident gate**；hash 一致不能替代科学有效性。 |
| `paper/aaai2027/figure_contract.md:19-35` | Figure 2 结论和 source data 是旧 P3-v2。 | **撤销/重写**。 |
| `paper/aaai2027/figure_contract.md:37-51` | Figure 3a 旧 top-500 和 1,251 tie。 | **重写**；3b P2 contract 可保留。 |
| `paper/aaai2027/figure_manifest.json:2-23` | manifest 锁定旧 P3-v2 inputs 和三张旧图。 | **作废并重生成**。 |

受影响的实际图文件：

- `fig2_observability_statistics.{pdf,svg,png,tif}`：**全部作废**；
- `fig3_ranking_and_label_sensitivity.{pdf,svg,png,tif}`：因 panel a 污染，
  **整体作废后重生成**；
- `fig1_problem_and_boundary.{pdf,svg,png,tif}`：概念图可复用布局，但当前
  图/正文暗示旧 run 遵守 boundary，建议重画并显式区分“failed historical
  representation”和“repaired legal representation”。

## 五、checkers、训练/审计脚本和历史分支

### 1. AAAI 主链

| 文件与行号 | 当前状态 | 建议 |
|---|---|---|
| `scripts/audit_aaai_p3_scene_observability.py:77-137`、`scripts/audit_aaai_p3_scene_observability.py:1566-1574`、`scripts/audit_aaai_p3_scene_observability.py:1690-1707` | 已是 43-feature repair schema，明确排除 `coverage_category`，并宣布 Stage23-C anchor 失效。 | **保留**；以 full clean run 的 staged/canonical 输出为准。 |
| `scripts/audit_aaai_p3_v2_statistics.py:46-50` | 仍硬编码旧污染 canonical P3 五个 SHA-256。 | **必须更新为 clean canonical hashes 后才能运行正式 P3-v2**。 |
| `scripts/audit_aaai_p3_v2_statistics.py:154-193` | schema-v3 验证逻辑正确，但当前 hash 常量会阻塞/指向旧输入。 | 保留 clean-schema hard gate；更新 hashes，并把错误文案中的 `legacy` 改为 `source/canonical` 以免混淆。 |
| `scripts/run_aaai_p3_v2_retraining.py` | 已继承当前 P3 feature schema，但 margin checkpoint 尚需与 label/margin context 隔离。 | clean zero-margin 冻结前不要运行；若运行，checkpoint fingerprint 必须包含 label/margin context，严禁复用 zero-margin model checkpoint。 |
| `scripts/check_aaai_submission_readiness.py:819-948` | 当前代码已经加入 clean P3/P3-v2 schema、43-feature、raw linear score、MLP boundary 和 incident hard gate。 | **保留**。问题在旧生成的 readiness JSON/Markdown，不在这一段新 checker。 |
| `scripts/check_aaai_submission_readiness.py:1191-1192` | 先查 leakage repair，再查 P3-v2。 | **保留顺序**。 |
| `scripts/check_aaai_reproducibility.py:39-52` | 仍把污染 OOF SHA 当 frozen valid artifact。 | **撤销旧 hash，加入 clean P3 report/schema/integrity hashes**。 |
| `scripts/check_aaai_reproducibility.py:358`、`scripts/check_aaai_reproducibility.py:373-374`、`scripts/check_aaai_reproducibility.py:390-392` | 只要包版本和旧 hash 存在就宣告 P1/P2/P3/figures、paper analysis ready。 | **修复为语义 gate**：incident resolved + clean P3 v3 + clean P3-v2 v3 + current figure manifest 才可 ready。 |

### 2. 旧 Stage23/24 checker 链

| 文件与行号 | 当前残留 | 建议 |
|---|---|---|
| `scripts/audit_stage23qa_substrate_integrity.py:94-106`、`scripts/audit_stage23qa_substrate_integrity.py:713-750` | local forbidden list 未包含 `coverage_category`，所以产生了错误的 QA pass。 | **加入中央 lineage registry 或显式禁用项**；旧 QA 输出作废，clean Stage23-C/C3 后重跑才可恢复。 |
| `scripts/audit_stage24_0_workspace_substrate_review.py:98-118`、`scripts/audit_stage24_0_workspace_substrate_review.py:437-496` | name-only forbidden set漏掉 `coverage_category`，曾输出 execution leakage=0。 | **修复 checker；旧 `SubstrateReadyForStage24A` 作废**。 |
| `scripts/audit_stage24_0_workspace_substrate_review.py:562-614` | 硬编码复现 77/0/423、80/1/419、clean prefix 36 等污染数字。 | **不得再作为 pass condition**；若保留脚本，只能核对 historical-invalidated provenance。 |
| `scripts/audit_stage24a_observability_gap.py:120-144`、`scripts/audit_stage24a_observability_gap.py:381-390` | local forbidden set漏掉 `coverage_category`，从 Stage23-B execution list 动态建模。 | **接入中央 lineage registry**。 |
| `scripts/audit_stage24a_observability_gap.py:300-360`、`scripts/audit_stage24a_observability_gap.py:1048-1066` | 以 Stage23 污染数字为 hard reproduction，并输出 `ObservabilityGapConfirmedProceedStage24B`。 | **旧输出作废；脚本重跑前移除污染 anchors**。 |
| `scripts/audit_stage24b_targeted_utility_evidence.py:129-136` | `MODEL_CATEGORICAL_FEATURES` 直接包含 `coverage_category`。 | **删除该字段并加 runtime leakage assertion**。 |
| `scripts/audit_stage24b_targeted_utility_evidence.py:553`、`scripts/audit_stage24b_targeted_utility_evidence.py:797-804` | 默认旧 Stage24-A AUC 0.6861，并据此给旧 verdict。 | **撤销旧 fallback 和 verdict**；只有 clean upstream 可运行。 |
| `scripts/audit_stage24b2_utility_realization_redesign.py:36`、`scripts/audit_stage24b2_utility_realization_redesign.py:107`、`scripts/audit_stage24b2_utility_realization_redesign.py:810` | 继承 Stage24-B 的污染 categorical feature list。 | **历史输出作废**；若保留分支，先修 Stage24-B feature contract，再全链重跑。 |
| `scripts/check_workspace_consistency.py:2133-2180`、`scripts/check_workspace_consistency.py:2238-2296`、`scripts/check_workspace_consistency.py:2414-2484` | 接受 Stage23-C/C3/C4 的旧 `ready`、数字和 name-only forbidden report。 | **改为要求 explicit lineage-clean schema；旧 families 应触发 invalidated 而不是 pass**。 |
| `scripts/check_workspace_consistency.py:2541-2735` | 硬编码 Stage24_0/A/B 的污染 result levels、AUC、top-500 和 leakage=0。 | **删除这些 current pass obligations**，或改成 historical-invalidated family checks。 |
| `scripts/audit_mathematical_claim_contract.py:1538-1815` | Stage23-C/C2/C3/QA/C4/L 被编码成 P1 supported obligations。 | **撤销/降级**。 |
| `scripts/audit_mathematical_claim_contract.py:1817-2038` 及后续 B2 obligation | Stage24_0/A/B/B2 的污染数字和 `ready` 被编码成数学 claim contract。 | **撤销/降级**；P1/P2、label semantics、oracle/executable boundary 可单独保留。 |

### 3. 明确含标签派生字段的旧学习分支

| 文件与行号 | 影响 | 建议 |
|---|---|---|
| `scripts/audit_stage11_1_policy_distillation_surrogate.py:92-97` | categorical model input 含 `coverage_category`。 | 删除字段并加 lineage assertion；旧 Stage11.1 learned output **historical-invalidated**。 |
| `scripts/audit_stage18a_cvpr_closure_package.py:93-98` | model categorical input 含 `coverage_category`。 | 同上；旧 Stage18A learned closure 数字作废。 |
| `scripts/audit_stage18b_cvpr_reviewer_risk_reduction.py:98-116` | 同时含 `coverage_category` 和 label/policy-derived `stage10_9_policy_bucket`。 | 两者从 model input 删除；旧 Stage18B learned reviewer-risk results 作废。 |
| `scripts/audit_stage23c_rank0_moat_ranker_diagnostic.py:170-176`、`scripts/audit_stage23c_rank0_moat_ranker_diagnostic.py:582-599` | 历史运行动态读入旧 Stage23-B execution list。当前中央 leakage registry 已能阻断，但旧输出已污染。 | 代码可在 repaired Stage23-B report 上重跑；现存 Stage23-C family 一律作废。 |
| `scripts/audit_stage23c3_split_stable_no_gain_head.py:235-244`、`scripts/audit_stage23c3_split_stable_no_gain_head.py:916-930` | 动态继承旧 execution features，并叠加污染 Stage23-C scores。 | clean Stage23-C 后才能重跑；现存 C3 family 作废。 |
| `scripts/audit_stage23c4_legal_feature_separability.py:381-392` | `all_legal_features` 动态继承旧 Stage23-B，另消费污染 C/C3 scores。 | clean C/C3 后重跑；现存 clean prefix 36/representation bottleneck 结论作废。 |
| `scripts/audit_stage23c2_heldout_no_risk_contamination_autopsy.py:109-117`、`scripts/audit_stage23c2_heldout_no_risk_contamination_autopsy.py:133-149` | 把 `coverage_category` 当 context，并强依赖污染 Stage23-C score/top-k。 | category 只能标 `audit-only label-derived`，不能用于因果解释；旧 423-row autopsy 作废。 |

根因代码应保留作为 provenance：

- `scripts/audit_stage10_1_ordinary_1950_multicam_expansion.py:251-257`：
  `positive_but_R0_no_risk` 直接读取 R0 和 R1/R5 labels；
- `scripts/audit_stage10_1_ordinary_1950_multicam_expansion.py:260-278`：
  `true_harmful_like` 直接读取 R0 harmful label；
- `scripts/audit_stage10_1_ordinary_1950_multicam_expansion.py:281-293`：
  该后验 category 被写入行表。

修复后的 Stage23-B contract 可保留：

- `scripts/audit_stage23b_unified_prewriteback_evidence_table.py:94-99` 已把
  `coverage_category` 定为 audit-only label-derived；
- `scripts/audit_stage23b_unified_prewriteback_evidence_table.py:730-750`
  已把 execution list 与 audit-only list 分开。

## 六、测试

| 文件与行号 | 当前问题 | 建议 |
|---|---|---|
| `tests/test_aaai_submission_readiness.py:112-114`、`tests/test_aaai_submission_readiness.py:142-145` | 测试硬编码当前 workspace 必须 `paper_package_ready=true` 且无 required failures。 | **改写**：在 stale/clean 未完成状态应允许并要求 false；另用临时 fixture 构造完整 clean package 测试 true 路径，避免测试依赖工作区当前状态。 |
| `tests/test_aaai_reproducibility_checker.py:14-38` | 只测候选文件、nuScenes layout 和 checkpoint hash，没有测试污染 OOF / feature lineage 会阻断 `paper_analysis_ready`。 | 新增 regression：旧 OOF hash或 44-feature/`coverage_category` report 必须使 paper analysis false。 |
| `tests/test_aaai_p3_label_leakage.py`、`tests/test_aaai_p3_helpers.py`、`tests/test_core_helpers.py`、`tests/test_aaai_p3_v2_statistics.py` | 已覆盖 incident、禁用字段、raw linear score、two-level tie/common-no-risk helper。 | **保留**。clean canonical hashes 冻结后再加 end-to-end report contract test。 |

## 七、应保留为 reviewer / incident provenance 的文件

以下文件即使引用旧数值也不应改成“好像当时没有发生过”，但必须与当前
paper claim 隔离：

- `paper/aaai2027/reviews/round1_devil.md`：致命泄漏审稿结论，**保留**；
- `paper/aaai2027/reviews/coverage_category_impact_audit.md`：影响面审计，
  **保留**；
- `paper/aaai2027/feature_lineage_audit.md`：43-feature 修复依据，**保留**；
- `paper/aaai2027/p3_leakage_repair_protocol.md`：active repair protocol，
  **保留**；
- `paper/aaai2027/reviews/round1_methodology.md`、
  `round1_domain.md`、`round1_perspective.md`：作为 pre-correction reviewer
  reports **历史保留**，建议加 superseded banner，不把其中旧数值作为证据；
- 原 `p3_observability_protocol.md`、原 `p3_observability_report.md` 和
  worklog 历史段：作为 failed-protocol provenance **保留但隔离**。

## 八、最小收口顺序

1. 先发布 43-feature clean P3 canonical，并冻结 report、OOF、feature/fold/
   model hashes。
2. 更新 P3-v2 hash 常量并重跑 clean clustered/tie-aware statistics。
3. 根据 clean result 重写 research contract、claim map、README/state/
   task plan；若 gap 不成立，立即换题为 leakage/integrity corrective
   reanalysis，不再保留旧 headline。
4. 重写 `main.tex`，重画 Figure 1/2/3，重生成 manifest 和 PDF。
5. 修复 reproducibility/workspace/claim checkers，使
   `historical-invalidated` 不能再通过 current readiness。
6. 重生成 reproducibility、submission readiness 和所有 canonical audit
   JSON/Markdown；最后再运行测试、TeX、PDF/font/anonymity QA。

