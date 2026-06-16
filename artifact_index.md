# CalibGuard 产物索引

## 当前主线

当前工作区只保留 v1 语义时序安全门主线。它使用冻结语义分割、LiDAR 投影和连续帧稳定性，在写回前输出 Gain / Hazard / Uncertainty，并由 Stage 10 策略转成 accept / defer / reject。

当前结果：ordinary 2,048 中有效 1,950 行；换成 Stage 5 的 R0 主标签后，Stage 10 策略接受 38 个候选，其中 harmful 1 个、beneficial 4 个、no risk change 33 个，harmful accept rate 为 0.009615，beneficial retention 为 0.029630。这个结果只能作为待加强的安全门原型，不足以作为强主结果。

上游复现基础已经补成 ready：BEVCalib 68,298 行候选缓存可用，6,830 条 full val 在论文报告精度内复现表格，I2PNet val 指标作为第二上游轴可审计。下游 Stage 3 也已补成 ready：BEVFusion 和 TransFusion-Lidar 的 10-sweep full val 公开权重评估已复核。当前面向论文的硬伤转回方法侧，主要是 beneficial retention 低。

Stage 0 已冻结：CalibGuard 的系统位置固定为候选外参写回前安全门，不能改写成新的校准网络或检测网络。

Stage 1 已冻结：nuScenes trainval、10-sweep 输入、候选缓存和 3 帧连续窗口作为当前真实数据基础，不能换成更小或不一致的数据范围。

Stage 2 已冻结：选定上游候选来源可复现、可审计。冻结边界是“BEVCalib 表格级复现 + I2PNet 第二上游轴可审计”，不能扩写成所有上游方法都完整复现。

Stage 3 已冻结：下游 evaluation 标尺固定为 OpenPCDet-BEVFusion 和 OpenPCDet-TransFusion-Lidar 的 10-sweep full val 公开权重评估。冻结边界是“评估标尺已复核”，不是“检测器从零训练复现”，也不是“MV2D / SparseLIF 已复现”。

Stage 4 已冻结：直接写回风险基准固定为 BEVCalib 到 OpenPCDet-BEVFusion 的 full 10-sweep 68,298 行 current-vs-candidate 原始比较。冻结边界是“直接写回不可靠，需要安全门”，不是“CalibGuard 已经提高 beneficial retention”，也不是“所有上游和下游组合都已完成”。Stage 4 只保留原始数值证据，不保留标签划分。

Stage 5 已冻结：效果标签固定为风险最优化多 R 划分。R0 使用 nuScenes 官方类别和距离阈值均权作为主口径，R1 到 R5 作为置信质量、严格定位、VRU 安全和误检压力敏感性分析。

Stage 6 已冻结：写回前输入边界固定为当前外参、候选外参、原始图像、LiDAR 点云、冻结语义分割、语义连通区域、投影几何和同 scene 连续帧。Stage 9 证据产物不能保留上游置信分数、Stage 5 标签、下游检测指标、GT box 或下游模型内部特征；小样本 216 行和普通分布 1,950 行证据已通过边界审计。

Stage 7 已冻结：目标和结构区域来自原始图像上的冻结语义分割连通区域。小样本 318 帧、普通分布 256 帧质量审计通过，5,781 个语义缓存文件可用；低置信、碎片化或弱目标区域只作为 Uncertainty。

Stage 8 已冻结：同一场景序列内连续关键帧窗口可用。3 帧窗口覆盖 95.0218% 候选；5 帧为 90.0436%，7 帧为 85.0654%。后续小样本 216 行和普通分布 1,950 行都确认使用完整 3 帧窗口。这个阶段只证明时序数据基础，不证明方法效果。

## 核心脚本

- `scripts/run_target_semantic_temporal_evidence.py`
- `scripts/audit_local_pair_conflict_pairwise.py`
- `scripts/audit_local_pair_safety_gate.py`
- `scripts/audit_pre_stage10_evidence_failures.py`
- `scripts/audit_semantic_segmentation_quality.py`
- `scripts/audit_temporal_window_readiness.py`
- `scripts/tune_stage10_trihead_policy.py`
- `scripts/check_semantic_model_cache.py`
- `scripts/summarize_nuscenes_direct_pairing.py`
- `scripts/visualize_target_semantic_temporal_examples.py`
- `scripts/visualize_readme_stage_real_scene_examples.py`
- `scripts/audit_readme_visualization_integrity.py`
- `scripts/audit_stage0_2_freeze.py`
- `scripts/audit_stage3_freeze.py`
- `scripts/audit_stage4_freeze.py`
- `scripts/build_stage5_risk_optimal_effect_labels.py`
- `scripts/audit_stage5_freeze.py`
- `scripts/audit_stage6_prewriteback_boundary.py`
- `scripts/audit_stage0_7_cleanliness.py`
- `scripts/audit_stage7_semantic_regions_freeze.py`
- `scripts/audit_stage8_temporal_window_freeze.py`
- `scripts/audit_stage8_cleanliness.py`
- `scripts/check_opening_readiness.py`
- `scripts/check_local_pair_workspace_readiness.py`
- `scripts/check_reproduction_gates.py`
- `scripts/check_workspace_consistency.py`
- `scripts/run_bevcalib_nuscenes_official_eval.py`
- `scripts/compare_bevcalib_nuscenes_paper_numbers.py`
- `scripts/audit_nuscenes_upstream_sota_route.py`
- `scripts/audit_nuscenes_downstream_sota_route.py`
- `scripts/audit_i2pnet_feasibility.py`
- `scripts/prepare_i2pnet_nuscenes_split.py`
- `scripts/audit_workspace_data_governance.py`

## 核心输出

- `outputs/target_semantic_temporal_evidence_smoke.jsonl`
- `outputs/target_semantic_temporal_evidence_smoke_report.json`
- `outputs/target_semantic_temporal_pairwise_audit_smoke.json`
- `outputs/target_semantic_temporal_safety_audit_smoke.json`
- `outputs/target_semantic_temporal_evidence_ordinary_2048.jsonl`
- `outputs/target_semantic_temporal_evidence_ordinary_2048_report.json`
- `outputs/target_semantic_temporal_safety_audit_ordinary_2048.json`
- `outputs/pre_stage10_evidence_failure_audit.json`
- `outputs/stage10_trihead_policy_tuning.json`
- `outputs/stage10_trihead_policy_decisions_ordinary_2048.jsonl`
- `outputs/stage0_7_cleanliness_audit.json`
- `outputs/semantic_segmentation_quality_audit.json`
- `outputs/semantic_segmentation_quality_audit_ordinary_256.json`
- `outputs/stage7_semantic_regions_freeze_audit.json`
- `outputs/temporal_window_readiness.json`
- `outputs/stage8_temporal_window_freeze_audit.json`
- `outputs/stage8_cleanliness_audit.json`

## Evaluation 基础

- `outputs/nuscenes_downstream_sota_reproduction.json`
- `outputs/nuscenes_bevfusion_metric_harm_10sweep.jsonl`
- `outputs/nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl`
- `outputs/nuscenes_bevfusion_metric_harm_audit.json`
- `outputs/nuscenes_direct_pairing_no_calibguard_summary.json`
- `outputs/stage4_freeze_audit.json`
- `outputs/stage5_freeze_audit.json`
- `outputs/stage5_risk_optimal_effect_labels.jsonl`
- `outputs/stage5_risk_optimal_effect_labels_report.json`

`outputs/nuscenes_direct_pairing_no_calibguard_summary.json` 的 canonical 口径只依赖 BEVCalib 到 OpenPCDet-BEVFusion 的 full 10-sweep 68,298 行原始直接写回基准。标签划分只看 Stage 5 风险最优化产物。

## 复现与治理

- Stage 0 / Stage 1 / Stage 2 拆分冻结审计：`outputs/stage0_2_freeze_audit.json`
- Stage 3 冻结审计：`outputs/stage3_freeze_audit.json`
- Stage 4 冻结审计：`outputs/stage4_freeze_audit.json`
- Stage 5 冻结审计：`outputs/stage5_freeze_audit.json`
- Stage 6 写回前边界审计：`outputs/stage6_prewriteback_boundary_audit.json`
- Stage 0-7 文档整洁审计：`outputs/stage0_7_cleanliness_audit.json`
- Stage 7 语义区域冻结审计：`outputs/stage7_semantic_regions_freeze_audit.json`
- Stage 8 连续帧窗口冻结审计：`outputs/stage8_temporal_window_freeze_audit.json`
- Stage 8 文档整洁审计：`outputs/stage8_cleanliness_audit.json`
- `outputs/nuscenes_trainval_80gb_feasibility.json`
- `outputs/nuscenes_10sweep_blob_requirement_audit.json`
- `outputs/nuscenes_upstream_sota_reproduction.json`
- `outputs/bevcalib_nuscenes_official_eval_smoke.json`
- `outputs/bevcalib_nuscenes_official_eval_full_b1_seed20260606.json`
- `outputs/bevcalib_nuscenes_paper_reproduction_comparison.json`
- `outputs/i2pnet_nuscenes_split_report.json`
- `outputs/i2pnet_feasibility_audit.json`
- `outputs/opening_readiness.json`
- `outputs/local_pair_workspace_readiness.json`
- `outputs/reproduction_gate_readiness.json`
- `outputs/workspace_hygiene_audit.json`
- `outputs/workspace_consistency_audit.json`
- `outputs/workspace_data_governance_audit.json`
- `outputs/readme_visualization_integrity_audit.json`

## 可视化

- `outputs/visualizations/readme_stage_real_scene_examples/readme_stage_real_scene_contact_sheet.png`
- `outputs/visualizations/readme_stage_real_scene_examples/stage_visualization_index.md`
- `outputs/visualizations/readme_stage_real_scene_examples/stage_09_semantic_detail_examples/semantic_examples_contact_sheet.png`
- `outputs/visualizations/readme_stage_real_scene_examples/stage_09_semantic_detail_examples/visualization_report.json`

可视化只解释当前主线的输入和证据，不作为性能证明。

## 外部数据

共享数据仍放在 `/home/jasongao/Data/CalibGuard`。工作区只保留代码、轻量审计结果和少量可视化。
