# CalibGuard 任务计划

## 当前目标

只沿一条主线推进：冻结语义分割给语义区域，LiDAR 投影给几何变化，连续帧给稳定性，三者形成 Gain / Hazard / Uncertainty，再输出 accept / defer / reject。

当前 v1 语义时序安全门是工作区里最强的一条线，但换成 Stage 5 的 R0 主标签后，当前策略还不够安全。ordinary 2,048 中有效样本 1,950 行，当前策略接受 38 个候选，其中 harmful 1 个、beneficial 4 个、no risk change 33 个；harmful accept rate 为 0.009615，beneficial retention 为 0.029630。它只能说明“写回前风险筛查有基础”，还不能说明当前策略已经可用。

## 已具备

- Stage 0 已冻结：CalibGuard 的系统位置固定为候选外参写回前安全门。
- Stage 1 已冻结：nuScenes trainval、10-sweep 输入、候选缓存和 3 帧连续窗口可用。
- Stage 2 已冻结：BEVCalib 表格级复现和 I2PNet val 指标支撑选定上游候选来源。
- Stage 3 已冻结：BEVFusion 和 TransFusion-Lidar 的 10-sweep full val 公开权重评估已复核，不再把未选下游路线当当前 blocker。
- Stage 4 已冻结：直接写回风险基准使用 full 10-sweep 68,298 行 current-vs-candidate 原始比较，只保留原始数值证据。
- Stage 5 已冻结：风险最优化多 R effect labels 覆盖 68,298 行；R0 为主口径，R1-R5 为敏感性分析。
- Stage 6 已冻结：写回前输入边界已经收干净；Stage 9 证据只保留语义区域、投影几何和连续帧稳定性，不能包含上游置信分数、Stage 5 标签、下游检测指标、GT box 或下游模型内部特征。
- Stage 7 已冻结：语义区域来自原始图像上的冻结语义分割连通区域；小样本 318 帧、普通分布 256 帧质量审计通过，5,781 个语义缓存文件可用。
- Stage 8 已冻结：同一场景序列内 3 帧连续窗口覆盖 95.0218% 候选；后续小样本和普通分布证据都确认使用完整前中后 3 帧窗口。
- nuScenes trainval 数据和候选缓存可用。
- 3 帧连续窗口可构造，5 帧和 7 帧窗口覆盖率也已记录，当前只把 3 帧作为主线默认窗口。
- 下游检测可作为 evaluation：BEVFusion 和 TransFusion-Lidar 的 10-sweep full val 公开权重评估已复核。
- 直接写回风险和语义效果标签可作为 evaluation。
- 上游候选来源已经可审计：BEVCalib 68,298 行候选缓存可用，6,830 条 full val 在论文报告精度内复现表格；I2PNet val 指标可作为第二上游轴。
- v1 语义时序证据、hard-pair 小样本、ordinary 2,048 和 Stage 10 策略结果已保留。
- 工作区已清掉未升为主线的候选探索和派生结果。

## 当前边界

这条路线不能读取写回后的检测结果、GT box、effect labels 或下游模型内部特征。上游置信分数也不作为 CalibGuard 写回前证据保留。effect labels 只用于 evaluation，不能回流到 Stage 9 证据生成。

Stage 0 的边界是系统位置，不能把 CalibGuard 改写成新的校准网络或检测网络。Stage 1 的边界是真实数据基础，不能换成更小或不一致的数据范围。Stage 2 的边界是选定上游候选来源可复现、可审计，不能声明所有上游方法都完整复现。

Stage 0、Stage 1、Stage 2 的冻结检查必须保持通过，后续方法实验不能重新引入错误批次或诊断产物作为当前证据。

Stage 3 下游评估基础已经冻结。当前只声明 OpenPCDet-BEVFusion 和 OpenPCDet-TransFusion-Lidar 的公开权重 10-sweep full val 评估已复核，不声明检测器从零训练复现，也不声明 MV2D 或 SparseLIF 已复现。

Stage 4 直接写回风险基准已经冻结。当前只声明 BEVCalib 到 OpenPCDet-BEVFusion 的 full 10-sweep 68,298 行 current-vs-candidate 原始比较证明“无安全门直接写回不可靠”，不声明所有上游和下游组合都已跑完。Stage 4 原始结果只保留数值指标和多阈值匹配统计。

Stage 5 标签口径已经冻结为风险最优化多 R。数学定义是：固定 R 后比较 ΔR = R(candidate) - R(current)，ΔR > 0 为 harmful，ΔR < 0 为 beneficial，ΔR = 0 为 no risk change。R0 使用 nuScenes 官方类别和 0.5/1/2/4m 距离阈值均权，作为主口径；R1 到 R5 只做置信质量、严格定位、VRU 安全、误检压力等敏感性分析。

Stage 7 语义区域提取已经冻结。它只回答“哪些图像区域值得和 LiDAR 投影比较”，不能把语义分割当成新的检测器，也不能读取 GT box、effect labels 或下游检测结果。低置信、碎片化或弱目标区域必须留给 Uncertainty。

Stage 8 连续帧窗口已经冻结。它只回答“有没有真实同场景时序窗口可用”，不能把 10-sweep LiDAR 支持当成连续帧证据，也不能把窗口可用性写成方法已经降低有害候选接收率或提高有益候选保留率。

当前方法结果只能称为待加强的安全门原型。它的主要问题是 R0 口径下仍接受了 1 个 harmful，同时 beneficial retention 低。

## 下一步

下一步回到方法侧，只围绕 v1 主线做强化：先把 R0 口径下的 harmful accept 压回 0，再提高 ordinary 分布中 beneficial 的识别能力。

方法增强时优先检查三类问题：

- 被 defer 的 beneficial 是否有稳定语义区域和连续帧支持。
- accepted no risk change 为什么排在 beneficial 前面。
- Gain / Hazard / Uncertainty 的阈值是否过度保守。

如果 beneficial retention 仍长期上不去，论文口径应收缩为“写回前风险筛查原型”，不要包装成完整校准改进方法。

## 必跑检查

```bash
python scripts/check_opening_readiness.py
python scripts/check_local_pair_workspace_readiness.py
python scripts/audit_stage0_2_freeze.py
python scripts/audit_stage3_freeze.py
python scripts/summarize_nuscenes_direct_pairing.py
python scripts/audit_stage4_freeze.py
python scripts/build_stage5_risk_optimal_effect_labels.py
python scripts/audit_stage5_freeze.py
python scripts/audit_stage6_prewriteback_boundary.py
python scripts/audit_stage0_7_cleanliness.py
python scripts/audit_semantic_segmentation_quality.py
python scripts/audit_semantic_segmentation_quality.py --evidence outputs/target_semantic_temporal_evidence_ordinary_2048.jsonl --output outputs/semantic_segmentation_quality_audit_ordinary_256.json --max-samples 256
python scripts/audit_stage7_semantic_regions_freeze.py
python scripts/audit_temporal_window_readiness.py
python scripts/audit_stage8_temporal_window_freeze.py
python scripts/audit_stage8_cleanliness.py
python scripts/compare_bevcalib_nuscenes_paper_numbers.py
python scripts/audit_nuscenes_upstream_sota_route.py
python scripts/audit_nuscenes_downstream_sota_route.py
python scripts/check_reproduction_gates.py
python scripts/summarize_nuscenes_direct_pairing.py
python scripts/audit_readme_visualization_integrity.py
python scripts/audit_workspace_hygiene.py
python scripts/check_workspace_consistency.py
python scripts/audit_workspace_data_governance.py
```
