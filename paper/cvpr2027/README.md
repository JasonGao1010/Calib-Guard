# CalibGuard CVPR 写作包

这个目录是当前 bounded-controller 论文包。当前主判断是：CalibGuard-Rule 在 full 68,298 个候选外参上得到 332 beneficial / 0 harmful / 0 no-risk 的高精度写回子集；Stage18B 已补上 reviewer-risk reduction 证据，支持“当前有限候选池里的 observed-clean safety region”写法。Stage18D 的证据级别是 controlled simulated update-selection extension；Stage18E/F/G 的证据级别是真实多上游接入门、I2PNet-natural G1 adapter-compatible / U3 pool-ready 状态和 UniCalib blocker，不是多上游 transfer success。Stage 13 泛化、Stage 15 SSL、Stage 16/16.2 learning side branch 和 Stage17 constrained level-set acceptance field 都不新增 accept，也不替代规则主线。

## 文件

- `main.tex`：英文 CVPR-style 作者稿。
- `main.pdf`：当前已编译成稿 PDF。
- `references.bib`：已联网核过的核心公开文献条目。
- `workspace_digest.md`：当前工作区证据盘点，按论文 claim 组织。
- `claim_evidence_map.md`：可写 claim、对应证据和禁止写法。
- `figure_inventory.md`：当前正文图来源和边界。
- `supplementary_inventory.md`：补充材料清单。
- `stage2_5_integrity_audit.md`：ARS Stage 2.5 预审完整性报告，记录引用、数字、claim 边界和 AI failure-mode 检查。
- `stage3_cvpr_review_package.md`：ARS Stage 3 CVPR-style 审稿记录，包含 reviewer panel、editorial decision 和当时的风险标注。
- `stage4_revision_log.md`：ARS Stage 4 第一轮正文修订日志，记录 reviewer concern 的处理状态。
- `stage4_response_to_reviewers.md`：Stage 4 reviewer response 草稿。
- `stage4b_paper_repackaging_log.md`：论文语境重包装记录，说明从 `main.tex` 移除的工作区表述。
- `stage4c_figure_redesign_log.md`：论文图重画记录，说明五张正文图的来源和当前边界。
- `stage4d_operational_examples_log.md`：qualitative / operational examples 记录，说明真实样例图的来源和 claim 边界。
- `stage4_5_final_integrity_audit.md`：ARS Stage 4.5 最终完整性检查，记录引用、数值 claim、工程词扫描、PDF 编译和投稿包状态。
- `stage3_prime_focused_re_review_package.md`：ARS Stage 3' focused re-review 记录。
- `stage4_prime_short_revision_log.md`：ARS Stage 4' 短修订记录，说明 algorithm box 和 fixed-threshold 说明已补入正文。
- `stage5a_submission_transition_audit.md`：ARS Stage 5A 投稿前转换审计，记录官方模板来源检查、匿名评审版本风险和页数风险。
- `stage5b_acceptance_field_audit.md`：Stage17 constrained level-set acceptance field 审计，记录 deep branch 的实现、校准结果、消融和不能替换 332/0/0 主线的原因。
- `figures/`：当前 `main.tex` 使用的论文本地图源。
- `scripts/make_cvpr_figures.py`：可复现制图脚本，生成当前正文使用的 PDF/PNG 图。

## 当前写作定位

论文主线是 constrained selective pre-writeback risk control：

- 研究对象：在线 LiDAR-camera 外参候选写回前的风险控制。
- 主结果：full 68,298 上 332/0/0，强调 high precision 和 defer-first。
- 实际意义：直接写回或放宽规则会吸入 harmful/no-risk 候选，写回前 gate 有必要。
- Stage18B 结论：在当前有限数据和已审计条件内，CalibGuard-Rule 对应 observed-clean accept region；组件移除、强学习对照和扰动边界都未给出更强主方法。
- 边界：不是部署级高召回自动更新，不证明跨候选源/跨检测器泛化，不证明真实多上游泛化已成功，不证明全局最优或 universal non-learnability。

## 当前完成状态

- Paper Configuration Record 已按当前工作区隐式固定。
- Outline / argument blueprint 已写入 `workspace_digest.md` 和 `claim_evidence_map.md`。
- 初稿已写入 `main.tex`。
- Stage 2.5 预审报告已写入 `stage2_5_integrity_audit.md`，当前 verdict 是 PASS WITH NOTES。
- Stage 3 审稿包已写入 `stage3_cvpr_review_package.md`，当前 editorial decision 是 Major Revision before external submission。
- Stage 4 第一轮修订已写入 `main.tex`、`references.bib`、`stage4_revision_log.md` 和 `stage4_response_to_reviewers.md`。该轮处理了方法合同、label protocol、policy freeze、operational footprint、rule-component ablation 和 related work 初步扩展。
- Stage 4b 已把 `main.tex` 从工作区叙事改成论文叙事：正文不使用 Stage、workspace、cache、route、bucket、audit、placeholder 等项目工程用语；图路径已迁移到 `figures/...`。
- Stage 4c 已重画五张正文图：问题定义、方法概览、策略对比、分组稳定性和延迟候选构成。当前图已由脚本生成，并通过整稿编译检查。
- Stage 4d 已新增真实帧 qualitative / operational examples，把写回前可见证据和离线效果标签分开展示；该图不改变 332/0/0 主结果。
- Stage 4.5 已完成最终完整性检查，当前 verdict 是 PASS WITH NOTES。13 条引用、核心数值 claim、正文/图/PDF 工程词扫描和整稿编译均通过；作者贡献、funding/conflict 和数据释放声明已按作者信息补齐；CVPR2027 专属 author kit 未在本轮官方来源检查中确认。
- Stage 3' focused re-review 已完成。bounded-controller 版本从 Major Revision 降为 Minor Revision；跨候选源/跨检测器泛化论文仍是 Major Revision 级风险。
- Stage 4' 短修订已完成。正文新增 `CalibGuard-Rule` fixed decision procedure，并补清 rule / threshold fixed-before-evaluation 的表述；主结果和 claim boundary 不变。
- Stage 5A 已完成投稿前转换审计。当前作者稿科学内容仍是 bounded-controller paper；官方 CVPR author-kit 迁移、匿名 review variant、页数复核和 supplement typesetting 未在本工作区物化。
- Stage 5B / Stage17 已完成 constrained level-set acceptance field 审计。该 branch 实现了 direct scalar field、uncertainty field、scene-level calibration、Lipschitz audit 和 accept-composition ablation；正式 full audit 只有 4 beneficial / 0 harmful / 0 no-risk，低于 332 replacement gate。它是 deep side branch negative evidence，不进入 `main.tex` 主方法替换。
- Stage18A 已完成 reviewer-risk closure package。新增 safety basin stability、safety-recall Pareto、boundary stress、recovery decomposition 和有限形式化；该阶段不改变 332/0/0 主结果，也不新增 accept。
- Stage18B 已完成 reviewer-risk reduction package。新增 cross-distribution stability、minimal sufficiency ablation、strong learning baselines、confidence calibration、boundary hardness 和 basin geometry；四张新图已由 `scripts/make_cvpr_figures.py` 生成。该阶段不改变 332/0/0 主结果，也不新增 accept。
- Stage10.22 已完成 certificate ablation final table。`tables/certificate_ablation.tex` 对齐 Stage10.19 final lock 和 Stage18B leave-one-out evidence，正文写法收束为 clean certificate requires all constraints；`figures/certificate_ablation.pdf` 是补充诊断图。

## 当前编译状态

- 当前 `main.pdf` 已存在。
- 当前作者稿仍使用本目录内的 `main.tex`、`references.bib`、`figures/` 和 `scripts/make_cvpr_figures.py`。
# Retired route notice

This package belongs to the invalidated pre-restart research route. It is kept
only for forensic review and is not an active submission package.
