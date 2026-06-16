# CalibGuard 工作记录

## 2026-06-15：工作区收束为唯一主线

本轮按 ordinary 分布结果重新梳理课题，只保留 v1 语义时序安全门。2026-06-16 换成 Stage 5 的 R0 主标签后，当前 ordinary 2,048 有效 1,950 行里策略接受 38 个候选，其中 harmful 1 个、beneficial 4 个、no risk change 33 个；它只能当待加强的安全门原型，不能当强主结果。

已经清掉未升为主线的候选探索脚本和派生结果。根目录文档、计划、产物索引和检查脚本已同步到唯一主线口径。2026-06-16 复查 Stage 0-5 时，又把 Stage 4 原始 68,298 行里的旧标签字段清掉，冻结审计新增了对应检查。

当前边界保持不变：effect labels 只用于 evaluation；选定上游候选来源已经可复现、可审计，但不能扩写成所有上游方法都完整复现；方法侧先把 R0 口径下的 harmful accept 压回 0，再提高 beneficial retention，不再开旁支方法。

## 2026-06-16 11:48 Stage 0-8 完整复查

- Trigger: 用户要求仔细检查 Stage 0-8 是否完全完成、文件层面是否整理干净并冻结。
- Outcome: Stage 0-8 的现场冻结审计全部通过。Stage 0-2、Stage 3、Stage 4、Stage 5、Stage 6、Stage 7、Stage 8 均为 ready:true / frozen:true；Stage 0-7 和 Stage 8 文档整洁审计均为 ready:true。
- Evidence: 复现总门六项全 ready；opening readiness 和 workspace consistency 均 ready；数据治理 ready；README 可视化真实性审计 ready。
- Boundary: 研究文件层面可以确认 Stage 0-8 已整理干净并冻结；但 git 状态仍显示根文档、代码和脚本为 untracked，版本控制层面的冻结还没有通过提交或 tag 完成。
- Verification: Stage 0-8 冻结链、语义质量、上游/下游复现、直接写回基准、Stage 5 R0 标签、数据治理、opening、复现总门和工作区一致性检查均通过。

## 2026-06-16 02:18 Stage 8 连续帧窗口冻结审计

- Trigger: 用户要求仔细检查 Stage 8，未完成就持续推进直至正确完成。
- Outcome: Stage 8 从 readiness 记录升级为可审计冻结。nuScenes trainval 34,149 个样本、850 个 scene 可用；候选缓存 68,298 行覆盖全部样本；3 帧窗口覆盖 95.0218% 候选。
- Evidence: 后续小样本 216 行和普通分布 1,950 行证据都确认使用完整前一帧、当前帧、后一帧；没有跨场景序列窗口。
- Boundary: Stage 8 只证明同一 scene 连续 keyframe 窗口可用，不证明 Stage 10 已降低 harmful accept 或提高 beneficial retention。10-sweep LiDAR 支持和连续帧窗口继续分开表述。
- Changed: 新增 `scripts/audit_stage8_temporal_window_freeze.py` 和 `outputs/stage8_temporal_window_freeze_audit.json`，并接入 opening、复现总门、工作区一致性、工作区卫生、README、task_plan、artifact_index 和 docs。
- Verification: Stage 8 冻结审计、opening、复现总门、README 可视化审计、工作区卫生、数据治理和一致性检查均通过。

## 2026-06-16 02:26 Stage 8 文档收束

- Trigger: 用户要求顺便把 Stage 8 整理干净。
- Outcome: README 的 Stage 8 段落已收束成“检查什么、为什么要连续帧、凭什么算完成、不能误解成什么”；根目录文档和路线文档同步为同一口径。
- Boundary: 本轮没有改变实验结果。Stage 8 仍只证明同一场景序列内连续关键帧窗口可用，不证明方法效果。
- Changed: 新增 `scripts/audit_stage8_cleanliness.py` 和 `outputs/stage8_cleanliness_audit.json`，并接入 opening、复现总门、工作区一致性、工作区卫生、task_plan 和 artifact_index。
- Verification: Stage 8 文档整洁审计、opening、复现总门、README 可视化审计、工作区卫生、数据治理和一致性检查均通过。

## 2026-06-16 01:25 Stage 7 语义区域冻结审计

- Trigger: 用户要求仔细检查 Stage 7，未完成就持续推进直至正确完成。
- Outcome: Stage 7 从“语义质量审计可用”升级为可审计冻结。smoke 318 帧和 ordinary 256 帧语义质量审计均 ready，本地冻结语义模型和语义缓存可用。
- Boundary: Stage 7 只负责从原始图像的冻结语义分割中提取目标/结构连通区域；低置信、碎片化或弱目标区域只进入 Uncertainty，不能读取 GT box、effect labels、下游检测结果或下游模型内部特征。
- Changed: 新增 `scripts/audit_stage7_semantic_regions_freeze.py` 和 `outputs/stage7_semantic_regions_freeze_audit.json`，并接入 opening、复现总门、工作区一致性和产物索引。
- Verification: Stage 7 冻结审计、opening、复现总门、README 可视化审计、工作区治理、数据治理和一致性检查均通过。

## 2026-06-16 01:37 Stage 7 文档收束

- Trigger: 用户要求把 Stage 7 整理干净。
- Outcome: README 的 Stage 7 段落已收束成“做什么、为什么做、当前凭什么算完成、不能误解成什么”；task_plan、artifact_index 和 docs 同步成同一口径。
- Boundary: 本轮没有改变实验结果、策略和审计阈值，只整理 Stage 7 表达。Stage 7 仍只负责语义区域提取，不判断候选外参好坏。
- Verification: Stage 7 审计、opening、复现总门、工作区卫生和一致性检查均通过。

## 2026-06-16 01:57 Stage 0-7 整洁审计

- Trigger: 用户要求确保 Stage 0-7 整洁干净，不含过时或临时内容。
- Outcome: README、task_plan、artifact_index 和 docs 的 Stage 0-7 叙事已收束为当前冻结口径，去掉历史治理痕迹、临时路线字样和旧产物描述。
- Changed: 新增 `scripts/audit_stage0_7_cleanliness.py` 和 `outputs/stage0_7_cleanliness_audit.json`，并接入必跑检查、workspace hygiene、opening code entries 和最终一致性检查。
- Boundary: 本轮没有改变 Stage 0-7 的实验结论，只改变入口表达和审计约束。
- Verification: Stage 0-7 cleanliness、Stage 0-7 各冻结审计、opening、复现总门、工作区卫生、数据治理和一致性检查均通过。

## 2026-06-16 01:12 Stage 6 文档收束

- Trigger: 用户要求把 Stage 6 整理干净。
- Outcome: Stage 6 README 段落已收束成“能看什么、不能看什么、为什么防止偷看答案、当前如何确认”的结构；task_plan、artifact_index 和 docs 同步为同一口径。
- Boundary: 本轮没有改变方法策略和实验结果，只整理写回前输入边界表达，并保持 Stage 6 审计作为冻结约束。
- Changed: `README.md`, `task_plan.md`, `artifact_index.md`, `docs/README.md`, `docs/nuscenes_route.md`, `scripts/audit_stage6_prewriteback_boundary.py`。
- Verification: compileall、Stage 6 审计、opening、复现总门、README 可视化审计和工作区一致性检查均通过。

## 2026-06-16 01:05 Stage 6 写回前边界冻结审计

- Trigger: 用户要求仔细检查 Stage 6，未完成就持续推进直至正确完成。
- Outcome: Stage 6 从文本完成改成可审计冻结。新增写回前边界审计，并把它接入复现总门、工作区一致性和产物索引。
- Fix: 清掉 Stage 9 smoke 216 行和 ordinary 1,950 行证据里的上游置信分数字段；该字段没有参与旧策略打分，但不属于 Stage 6 白名单，不能作为写回前证据保留。
- Boundary: Stage 9 证据只允许当前/候选外参、原始图像、LiDAR、冻结语义分割、语义连通区域、投影几何和同 scene 连续帧。Stage 5 标签、下游检测指标、GT box、下游内部特征和上游置信分数都不进入写回前输入。
- Changed: `calibguard/leakage.py`, `scripts/run_target_semantic_temporal_evidence.py`, `scripts/audit_stage6_prewriteback_boundary.py`, `scripts/semantic_temporal_readiness_common.py`, `scripts/check_reproduction_gates.py`, `scripts/check_workspace_consistency.py`, `scripts/audit_workspace_hygiene.py`, README、task_plan、artifact_index 和 docs。
- Verification: Stage 6 审计 ready/frozen；Stage 0-5 冻结、上下游专项、Stage 5 重建、复现总门、数据治理、README 可视化、工作区清洁和一致性检查均通过。

## 2026-06-16 00:32 Stage 4/5 清理和双冻结

- Trigger: 用户要求整理干净 Stage 4 和 Stage 5，只保留最新风险最优化划分方式，过时内容清理掉，并分别冻结。
- Outcome: Stage 4 只保留 full 10-sweep 68,298 行 current-vs-candidate 原始直接写回基准；Stage 5 只保留风险最优化多 R effect labels，R0 为主口径，R1-R5 为敏感性分析。
- Boundary: 旧 metric label、旧一主多辅辅助标签、旧 safety-first semantic effect 标签都不再作为当前 Stage 4/5 产物。Stage 4 原始行也不再嵌入旧标签字段；Stage 5 标签仍然只用于 evaluation，不能进入写回前输入。
- Changed: `scripts/run_nuscenes_bevfusion_metric_harm.py`, `scripts/audit_nuscenes_bevfusion_metric_harm.py`, `scripts/build_stage5_risk_optimal_effect_labels.py`, `scripts/audit_stage4_freeze.py`, `scripts/audit_stage5_freeze.py`, `scripts/check_reproduction_gates.py`, `scripts/check_workspace_consistency.py`, `scripts/audit_workspace_hygiene.py`, `scripts/audit_workspace_data_governance.py`, `scripts/summarize_nuscenes_direct_pairing.py`, README 和路线文档。
- Verification: Stage 4/5 构建与冻结、Stage 10、复现总门、数据治理、README 可视化、工作区清洁和一致性检查均已按 R0 主标签重跑并通过。

## 2026-06-15 23:58 Stage 4 风险最优化多 R 标签

- Trigger: 用户要求 Stage 4 改成数学意义上的最优划分，并允许多个 R 来体现不同风险偏好。
- Outcome: 新增风险最优化标签构建。每个候选按 ΔR = R(candidate) - R(current) 划分；R0 为 nuScenes 官方类别和距离阈值均权主口径，R1 到 R5 分别检查 NDS 权重代理、严格定位、VRU 安全、误检压力和置信质量。
- Boundary: 数学最优只在 R 已固定后成立；不存在不选 R 的唯一最优标签。所有风险标签都来自 GT 和写回后的下游检测结果，只能用于 evaluation，不能进入 CalibGuard 写回前输入。
- Changed: 旧 Stage 4 风险标签脚本已在 2026-06-16 清理，当前入口改为 `scripts/build_stage5_risk_optimal_effect_labels.py` 和 `scripts/audit_stage5_freeze.py`。
- Verification: Stage 4 风险最优化标签构建、Stage 4 冻结审计、复现总门、上下游专项审计、数据治理、工作区清洁和一致性检查均通过。

## 2026-06-15 23:31 Stage 4 一主多辅标签诊断

- Trigger: 用户认可 Stage 4 采用一个主标签协议加多个辅助诊断标签。
- Outcome: 新增 Stage 4 辅助标签构建。主标签保持 safety-first effect label；辅助标签覆盖严重度、稳定性、类别影响、关键类别影响、未匹配预测压力和阈值敏感性。
- Boundary: 辅助标签只解释直接写回风险，不替代主标签，也不能进入 CalibGuard 写回前输入。未匹配预测压力只是 false-positive 风险 proxy，不是独立误检 benchmark。
- Changed: 旧 Stage 4 辅助标签脚本和产物已在 2026-06-16 清理，不再作为当前可运行入口。
- Verification: Stage 4 辅助标签构建、Stage 4 冻结审计、复现总门、工作区清洁和一致性检查。

## 2026-06-15 23:18 Stage 4 直接写回风险基准检查

- Trigger: 用户要求仔细检查 Stage 4，未完成就持续推进。
- Outcome: Stage 4 判定为完成并冻结。full 10-sweep canonical 直接写回基准有 68,298 行，missing 为 0；harmful 31,329 行、beneficial 36,685 行、neutral 284 行。
- Boundary: Stage 4 只证明“无安全门直接写回不可靠”，不证明 CalibGuard 已经提高 beneficial retention；历史小样本探针不再作为当前工作区口径。
- Changed: `scripts/audit_stage4_freeze.py`, `scripts/check_workspace_consistency.py`, `scripts/audit_workspace_hygiene.py`, `README.md`, `task_plan.md`, `artifact_index.md`, `docs/README.md`, `docs/nuscenes_route.md`。
- Verification: Stage 4 冻结审计、复现总门、Stage 0-2 冻结审计、Stage 3 冻结审计、工作区清洁和一致性检查。

## 2026-06-15 23:07 Stage 冻结口径位置调整

- Trigger: 用户要求冻结口径分别放在每个 stage 后面。
- Outcome: README 现在变成 Stage 0 正文后接 Stage 0 冻结口径，Stage 1 正文后接 Stage 1 冻结口径，Stage 2 正文后接 Stage 2 冻结口径。
- Changed: `README.md`, `scripts/audit_stage0_2_freeze.py`, `worklog.md`。
- Verification: Stage 0-2 冻结审计、复现总门和工作区一致性检查。

## 2026-06-15 23:03 Stage 0-2 冻结口径拆分

- Trigger: 用户要求把 Stage 0-2 的冻结口径拆开，写成和 Stage 3 冻结口径一样清楚。
- Outcome: README 里的合并冻结段已拆成 Stage 0、Stage 1、Stage 2 三个独立冻结段。Stage 0 管系统位置，Stage 1 管真实数据基础，Stage 2 管上游候选来源。
- Boundary: 三段仍共用一个冻结审计入口，但审计输出和文档表达都按阶段拆开。这个改动不改变实验结果，只改变口径结构。
- Changed: `README.md`, `task_plan.md`, `artifact_index.md`, `docs/README.md`, `docs/nuscenes_route.md`, `scripts/audit_stage0_2_freeze.py`。
- Verification: Stage 0-2 冻结审计、Stage 3 冻结审计、复现总门、数据治理和工作区一致性检查。

## 2026-06-15 22:50 Stage 3 下游评估检查

- Trigger: 用户要求仔细检查 Stage 3，未完成就持续推进。
- Outcome: Stage 3 判定为完成。OpenPCDet-BEVFusion 和 OpenPCDet-TransFusion-Lidar 都已有 nuScenes full val、10-sweep、公开权重评估指标；复现总门里的下游门为 ready。
- Evidence: BEVFusion mAP 0.677539、NDS 0.709800；TransFusion-Lidar mAP 0.645635、NDS 0.694351；下游专项审计 ready:true、downstream_two_route_ready:true。
- Boundary: 这些下游结果只用于事后 evaluation，不进入 CalibGuard 写回前输入。当前不声明 MV2D 或 SparseLIF 路线已经复现。
- Changed: `scripts/audit_nuscenes_downstream_sota_route.py`, `README.md`, `task_plan.md`, `artifact_index.md`, `docs/nuscenes_route.md`。
- Verification: `python scripts/audit_nuscenes_downstream_sota_route.py`; `python scripts/check_reproduction_gates.py`; `python scripts/audit_stage0_2_freeze.py`。

## 2026-06-15 23:05 Stage 3 冻结

- Trigger: 用户要求把 Stage 3 整理干净并冻结。
- Outcome: Stage 3 正式冻结为后续方法工作的下游 evaluation 标尺：OpenPCDet-BEVFusion 和 OpenPCDet-TransFusion-Lidar 的 nuScenes full val、10-sweep、公开权重评估已复核。
- Boundary: 冻结口径只允许声明下游评估标尺已复核；不声明检测器从零训练复现，也不声明 MV2D 或 SparseLIF 已复现。
- Changed: `scripts/audit_stage3_freeze.py`, `scripts/check_workspace_consistency.py`, `README.md`, `task_plan.md`, `artifact_index.md`, `docs/README.md`, `docs/nuscenes_route.md`。
- Verification: Stage 3 冻结审计、复现总门、Stage 0-2 冻结审计、数据治理、README 可视化审计、工作区清洁和一致性检查均通过。

## 2026-06-15 22:24 Stage 0-2 冻结

- Trigger: 用户要求把 Stage 0-2 整理干净并冻结。
- Outcome: Stage 0-2 正式冻结为后续方法工作的固定基础：CalibGuard 是候选外参写回前安全门；nuScenes trainval、10-sweep 输入、候选缓存和 3 帧窗口可用；BEVCalib 表格级复现和 I2PNet val 指标支撑选定上游候选来源。
- Boundary: 冻结口径只允许声明选定上游候选来源可复现、可审计；不声明所有上游方法都完整复现，也不声明 BEVCalib 隐藏未四舍五入数值逐位一致。
- Changed: `scripts/audit_stage0_2_freeze.py`, `README.md`, `task_plan.md`, `artifact_index.md`, `docs/README.md`, `docs/nuscenes_route.md`, `scripts/check_workspace_consistency.py`。
- Verification: Stage 0-2 冻结审计、BEVCalib 表格对照、上游路线审计、复现总门、数据治理、工作区一致性检查通过。

## 2026-06-15 22:02 Stage 0-2 清理

- Trigger: 用户要求把 Stage 0-2 整理干净。
- Outcome: Stage 0-2 已收束为三件事：CalibGuard 是候选外参写回前安全门；nuScenes trainval、10-sweep 输入、候选缓存和 3 帧窗口是当前真实数据基础；BEVCalib 表格复现和 I2PNet val 指标支撑选定上游候选来源。
- Boundary: 当前可以声明选定上游候选来源可复现、可审计；不能声明所有上游方法都已完整复现。
- Changed: `README.md`, `task_plan.md`, `artifact_index.md`, `docs/README.md`, `docs/nuscenes_route.md`, `scripts/audit_workspace_data_governance.py`。
- Verification: BEVCalib 表格对照、上游路线审计、复现总门、数据治理、工作区一致性检查均通过。

## 2026-06-15 21:27 Stage 2 上游复现基础检查与改判

- Trigger: 用户要求仔细检查 Stage 2，未完成就持续推进直至正确完成。
- Outcome: Stage 2 已完成到论文表格口径。BEVCalib batch=1 full val official-style eval 跑完 6,830 条，本地结果在论文报告精度内复现 nuScenes 表格；I2PNet split 报告恢复为 val 口径，6,019 行本地指标可作为第二上游轴。
- Evidence: 上游候选缓存 68,298 行；BEVCalib batch=1 comparison 为 reported_precision_match；I2PNet ready_as_second_upstream_reproduction 为 true；复现总门全部 ready。
- Changed: `external/BEVCalib/core/img_branch/img_encoders.py`, `scripts/compare_bevcalib_nuscenes_paper_numbers.py`, `scripts/audit_nuscenes_upstream_sota_route.py`, `README.md`, `task_plan.md`, `docs/README.md`, `docs/nuscenes_route.md`, `artifact_index.md`。
- Verification: `python scripts/audit_i2pnet_feasibility.py`; `python scripts/audit_nuscenes_upstream_sota_route.py`; `python scripts/check_reproduction_gates.py`。
- Next: 回到方法侧，查 deferred beneficial、accepted no risk change 和 accepted harmful 的排序问题，先把 harmful accept 压回 0。

## 2026-06-15 21:09 /00 严格工作区 review 与修复

- Trigger: 用户要求完整严格 review，并修复代码、逻辑和结论问题。
- Outcome: 当时发现方法链已能跑通，但上游论文表格复现证据还缺口；这个旧判断已经被 21:27 的 BEVCalib full val 表格复现覆盖。
- Superseded: 这条是 21:27 之前的历史判断；上游缺口已由后续 BEVCalib full val 表格复现修正为 selected upstream ready。
- Evidence: direct-writeback canonical full 10-sweep 为 68,298 行；这条旧记录使用的是 2026-06-15 标签口径，已被 2026-06-16 Stage 5 R0 主标签结果替代。
- Changed: `scripts/summarize_nuscenes_direct_pairing.py`, `scripts/check_workspace_consistency.py`, `scripts/check_semantic_model_cache.py`, `scripts/run_target_semantic_temporal_evidence.py`, `README.md`, `task_plan.md`, `docs/README.md`, `docs/nuscenes_route.md`, `artifact_index.md`。
- Verification: `python -m compileall -q calibguard scripts`; opening/local/reproduction/workspace consistency/data governance/readme visualization/effect-label/stage10/semantic-quality checks均通过。
- Next: 已由后续复现完成上游表格对齐；当前方法增强继续查 deferred beneficial、accepted no risk change 和 accepted harmful 的排序原因。
