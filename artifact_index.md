# CalibGuard 产物索引

这个文件只做索引，不移动文件。`scripts/` 和 `outputs/` 保持原位，避免破坏已有 gate。阅读顺序按“类别 + 流程”组织。

## 1. 核心文档

- `README.md`：课题总入口。先讲问题、当前证据、Stage10.19 final locked audit、Stage10.20 accepted update 非平凡性审计、Stage18B 风险压缩证据、Stage18C 泛化 blocker、Stage18D controlled simulated update selection、Stage18E 真实多上游接入 scaffold、Stage18H/I I2PNet-natural supplement evidence、Stage20-B/C0 第二下游 D0-D5 ladder、consumer blocker 边界、Stage21-D/E 证据利用与 full-res/full-point 边界、Stage22-A/B/C 契约审计、candidate-bank oracle 上限和 I2PNet top-m label materialization，Stage23-A/B/C/C2/C3/QA/C4/L hard-boundary dataset、unified evidence table、rank0 Moat Ranker diagnostic、held-out no-risk autopsy、split-stable no-gain head diagnostic、substrate integrity audit、legal-feature separability audit 和 label-objective sensitivity audit，以及 Stage24_0 RUDA 前 workspace substrate review、Stage24-A observability gap audit、Stage24-B targeted utility evidence audit 和 Stage24-B2 utility realization redesign No-go audit。
- `task_plan.md`：AAAI-27 当前阶段、阻塞、12 天日程、冻结门和下一动作。
- `state.md`：当前事实、证据边界和已完成审计状态。
- `artifact_index.md`：当前文件。
- `worklog.md`：压缩后的关键历史。

## 2. 当前状态 gate

这些是判断工作区是否一致的 canonical outputs：

- `outputs/opening_readiness.json`：早期 semantic-temporal / Stage18D opening gate 的兼容状态输出；其中 `current_stage=stage18d_controlled_simulated_update_selection_completed` 是 legacy route marker，不作为当前总进度入口。当前事实以 `state.md`、本索引的 Stage18H/I、Stage20/21/22 条目和对应 audit report 为准。
- `outputs/reproduction_gate_readiness.json`：数据、上游、下游、direct writeback、effect labels 和 CalibGuard method gates。
- `outputs/workspace_consistency_audit.json`：文档、脚本、输出引用和状态一致性。
- `outputs/workspace_hygiene_audit.json`：根目录、报告包和 canonical outputs 的整理状态。
- `outputs/workspace_data_governance_audit.json`：共享数据、候选缓存、E 盘空间和数据治理状态。
- `outputs/state_only_language_audit.json`：工作区事实口径审计状态。
- `outputs/mathematical_claim_contract_audit.json`：有限证据上的 claim contract。它不证明真实世界风险为 0，只检查当前本地产物是否互相一致。
- `outputs/stage18e_multi_upstream_generalization_report.json`：真实多上游接入 scaffold 的当前状态。它必须保持 `real_multi_upstream_generalization_ready=false`；Stage18F/H/I 后 I2PNet-natural 可以写成 trainval-pool ready plus supplement-level frozen-policy evidence，UniCalib-natural 仍写成 G0 blocker，不能写成完整真实多上游泛化结果。

## 3. 论文包

`paper/aaai2027/` 是当前投稿主线。P0 已冻结为 critical empirical route。

- `paper/aaai2027/research_contract.md`：标题、RQ、四项贡献、信息边界、确认门、禁用 claim 和止损条件。
- `paper/aaai2027/aaai27_sprint_plan.md`：2026-07-16 至 2026-07-31 的阶段日程、WP 和完成定义。
- `paper/aaai2027/claim_evidence_map.md`：claim map v2；区分 supported、partial、blocked、diagnostic 和 oracle。
- `paper/aaai2027/main.tex`、`paper/aaai2027/main.pdf`：当前工作稿；P1-P3 前数字和结果段不视为冻结稿。
- `paper/aaai2027/rewrite_blueprint.md`：早期七页结构草案；与 P0 文件冲突时，以 research contract 和 sprint plan 为准。
- `paper/aaai2027/p3_observability_protocol.md`：P3 运行前冻结的 rank0 common-input、scene-grouped nested evaluation、模型族、统计量和判定门。

当前阻塞：Stage10.19、Stage18I、Stage24-B2 的机器产物族缺失；development-visible / scene-overlap / scene-disjoint provenance 未重建。两项完成前，332/0/0、186/0/0 和 B2 不得升级为 final confirmatory wording。

P1 recovery family:

- `scripts/audit_aaai_p1_evidence_recovery.py`：只从仍在 Git 中的派生表恢复可验证聚合，不冒充缺失 primary trail。
- `outputs/aaai_p1_evidence_recovery_report.json`：恢复判定、missing inputs/outputs、332/0/0 二次重建、scene concentration 和统计边界。
- `outputs/aaai_p1_evidence_manifest.csv`：primary/derived/diagnostic artifact existence、hash 和允许用途。
- `outputs/aaai_p1_scene_split_report.csv`：later-stage post-hoc scene split；不能当 Stage9/10 historical confirmation split。
- `outputs/aaai_p1_scene_bootstrap.csv`、`outputs/aaai_p1_leave_one_scene_out.csv`：10,000 scene bootstrap 与 193 个 leave-one-scene-out 记录；只描述 observed scenes。
- `paper/aaai2027/p1_evidence_recovery_report.md`：human-readable paper boundary。

初始派生恢复已经重建 BEVCalib direct 5,229/4,334/58,735、frozen accept 332/0/0 和 I2PNet rank0 direct 2,521/3,848/27,780；其后 raw-trail recovery 又补回 BEVCalib effect-label primary trail。I2PNet frozen 186/0/0、Stage24-B2 和原始 Stage10 policy lock 仍不可恢复。

P1 Stage5 raw-trail recovery:

- `recovery/p1_stage5_raw/README.md` 与 tracked rebuilt report：两份 Git unreachable blobs 的对象 ID、内容 hash、重建命令、外部压缩镜像和 claim boundary。
- 本地大文件包括 68,298 行 legacy-complete downstream metrics、对应 manifest 和隔离重建 labels；按 `.gitignore` 不推入 Git。
- `scripts/build_stage5_risk_optimal_effect_labels.py` 已修复相对 CLI 输出路径在写完文件后触发 `Path.relative_to` 崩溃的问题。
- 当前 P1 machine result 为 `PrimaryEffectTrailRecoveredPolicyTrailBlocked`：effect-label provenance 已恢复；frozen policy、candidate transforms、Stage10.19 lock/hash 和历史开发 scene 仍缺。

P3 observability family（pre-run frozen）：

- 主池固定为两个候选源共享且证据完整的 rank0 common-input pool：68,298 行、34,149 个 sample、850 个 scene。
- 完整 top-m 池缺少 I2PNet rank1 的标签和合法特征，不进入主诊断，也不使用 oracle 选择补写。
- 预定输出由 `scripts/audit_aaai_p3_scene_observability.py` 生成；运行前只以 `paper/aaai2027/p3_observability_protocol.md` 为准，旧 Stage24 fixed-split 数字只作 legacy reference。

`paper/cvpr2027/` 是当前 bounded-controller baseline 稿，不是深度学习新稿。

- `paper/cvpr2027/main.tex`、`paper/cvpr2027/main.pdf`：当前英文作者稿。
- `paper/cvpr2027/README.md`：论文包说明。
- `paper/cvpr2027/workspace_digest.md`：按论文 claim 整理证据。
- `paper/cvpr2027/claim_evidence_map.md`：可写 claim、证据和禁止写法。
- `paper/cvpr2027/figure_inventory.md`：正文图来源和边界。
- `paper/cvpr2027/stage5b_acceptance_field_audit.md`：Stage17 deep route 的 paper-facing 边界说明。
- `paper/cvpr2027/supplementary_inventory.md`：补充材料清单。
- 论文图生成脚本：位于 `paper/cvpr2027/scripts/`，文件名为 `make_cvpr_figures.py`。

`paper/cvpr2027/` 的定位是 bounded-controller evidence package，并已加入 Stage18A/18B reviewer-risk evidence。Stage18C 的证据级别是泛化接口 blocker；Stage18D 的证据级别是 controlled simulated switch extension 或 limitation；Stage18E/F/G 的证据级别是真实多上游接入门、I2PNet-natural G1 adapter-compatible / U3 pool-ready 状态和 UniCalib blocker；Stage18H/I 的证据级别是 I2PNet-natural direct-label risk baseline 和 frozen-policy supplement audit；Stage20-B/C0 的证据级别是第二下游 D0-D5 readiness ladder、PointPainting consumer blocker 和 claim-boundary localization。深度学习分支当前没有达到主方法替换门槛。

## 4. 导师/组会汇报包

`reports/` 是当前汇报包，不并入论文包。

- `reports/advisor_topic_report.tex`
- `reports/advisor_topic_report.pdf`
- `reports/figures/advisor_topic_report/figure_manifest.json`
- `reports/figures/advisor_topic_report/figure_qa_report.json`

这组材料适合给导师或组会解释课题，不作为 CVPR official-template 投稿源。

## 5. 核心代码

- `calibguard/schemas.py`：候选、证据和策略相关 schema。
- `calibguard/leakage.py`：写回前输入泄漏检查。
- `calibguard/policy.py`：策略相关基础逻辑。
- `calibguard/io.py`：输入输出辅助。
- `pytest.ini`、`tests/test_core_helpers.py`：本项目默认 pytest 入口和核心 helper 回归测试，避免误收集 `external/` 第三方仓库测试。

当前代码边界：Stage 6 已冻结，执行输入不能包含 GT、effect labels、下游指标或 prior policy 输出。

## 6. 流程产物

### Stage 0-2：对象、数据、候选源

- `outputs/stage0_2_freeze_audit.json`
- `outputs/nuscenes_trainval_80gb_feasibility.json`
- `outputs/nuscenes_10sweep_blob_requirement_audit.json`
- `outputs/nuscenes_upstream_sota_reproduction.json`
- `outputs/bevcalib_nuscenes_paper_reproduction_comparison.json`
- `outputs/i2pnet_nuscenes_split_report.json`

作用：确认真实数据、10-sweep 输入和候选外参来源可审计。

### Stage 3-6：评价标签和写回前边界

- `outputs/stage3_freeze_audit.json`
- `outputs/stage4_freeze_audit.json`
- `outputs/stage5_freeze_audit.json`
- `outputs/stage5_risk_optimal_effect_labels_report.json`
- `outputs/stage6_prewriteback_boundary_audit.json`
- `outputs/stage12_2_method_contract.md`

作用：区分 evaluation 和 controller input。Stage 3-5 只做离线评价；Stage 6 固定写回前输入边界。

### Stage 7-9：写回前证据探索

- `outputs/stage7_semantic_regions_freeze_audit.json`
- `outputs/stage8_temporal_window_freeze_audit.json`
- `outputs/stage8_cleanliness_audit.json`
- `outputs/stage9_paired_semantic_temporal_fusion_audit.json`
- `outputs/stage9_score_compression_observable_beneficial_audit.json`
- `outputs/stage9_repaired_positive_interface_freeze_audit.json`
- `outputs/stage9_v5_full_sensor_pairwise_evidence_audit.json`
- `outputs/stage9_v6_multicam_semantic_cache_quality_audit.json`
- `outputs/stage9_v6_visibility_guided_dense_correspondence_probe_audit.json`
- `outputs/stage9_v6_1_veto_preserving_multicam_gate_report.json`
- `outputs/stage9_v6_1_plus_cvpr_robustness_report.json`

读法：Stage 9 v2 / Gain_v2 是冻结失败诊断基线；Stage 9 v6 证明非前视语义有用，但仍不支撑全量安全写回。

### Stage 10：当前主结果

- `outputs/stage10_12_full_68298_frozen_transfer_report.json`
- `outputs/stage10_12_full_68298_final_audit_summary.json`
- `outputs/stage10_12_full_68298_frozen_policy_table.json`
- `outputs/stage10_16_full_split_robustness_table.csv`
- `outputs/stage10_17_full_baseline_ablation_table.csv`
- `outputs/stage10_18_consolidated_paper_main_table.csv`
- `outputs/stage10_18_results_section_draft.md`
- `outputs/stage10_19_final_locked_full_audit_report.json`
- `outputs/stage10_19_final_locked_method_table.csv`
- `outputs/stage10_19_final_locked_candidate_audit.jsonl`
- `outputs/stage10_19_final_locked_full_audit.md`
- `outputs/stage10_20_accepted_update_nontriviality_report.json`
- `outputs/stage10_20_accepted_update_nontriviality.md`
- `outputs/stage10_20_accepted_update_metrics.csv`
- `outputs/stage10_20_update_magnitude_bins.csv`
- `outputs/stage10_20_direct_writeback_update_space.csv`
- `outputs/stage10_21_finite_sample_reliability_report.json`
- `outputs/stage10_21_scene_bootstrap.csv`
- `outputs/stage10_21_leave_one_scene_out.csv`
- `outputs/stage10_21_stratified_upper_bounds.csv`
- `outputs/stage10_21_finite_sample_reliability_audit.md`
- `paper/cvpr2027/figures/stage10_21_reliability_upper_bounds.pdf`
- `outputs/stage10_22_certificate_ablation_final_table.csv`
- `outputs/stage10_22_certificate_ablation_cumulative_table.csv`
- `outputs/stage10_22_certificate_ablation_report.json`
- `outputs/stage10_22_certificate_ablation_audit.md`
- `paper/cvpr2027/tables/certificate_ablation.tex`
- `paper/cvpr2027/tables/certificate_ablation_cumulative.tex`
- `paper/cvpr2027/figures/certificate_ablation.pdf`
- `outputs/stage10_23_defer_boundary_report.json`
- `outputs/stage10_23_bucket_label_composition.csv`
- `outputs/stage10_23_nearest_neighbor_ambiguity.csv`
- `outputs/stage10_23_promotion_contamination_curve.csv`
- `outputs/stage10_23_ambiguous_case_pairs.jsonl`
- `outputs/stage10_23_defer_boundary_audit.md`
- `paper/cvpr2027/figures/stage10_23_defer_boundary_composite.pdf`
- `paper/cvpr2027/figures/stage10_23_bucket_label_composition.pdf`
- `paper/cvpr2027/figures/stage10_23_nearest_neighbor_ambiguity.pdf`
- `paper/cvpr2027/figures/stage10_23_promotion_contamination_curve.pdf`
- `outputs/stage10_24_qualitative_case_manifest.json`
- `outputs/stage10_24_qualitative_case_audit.md`
- `outputs/stage10_24_case_metadata.csv`
- `outputs/stage10_24_case_panels.jsonl`
- `paper/cvpr2027/figures/stage10_24_qualitative_certificate_panel.pdf`
- `paper/cvpr2027/figures/stage10_24_ambiguity_case_pairs.pdf`
- `paper/cvpr2027/figures/stage10_24_supplement_failure_modes.pdf`
- `outputs/stage10_25_paper_facing_closure_report.json`
- `outputs/stage10_25_claim_consistency_scan.csv`
- `outputs/stage10_25_main_table_figure_inventory.csv`
- `outputs/stage10_25_forbidden_claim_scan.txt`
- `outputs/stage10_25_paper_closure_audit.md`

读法：这是当前最重要的 canonical evidence。主结果是 full 68,298 上 332 beneficial / 0 harmful / 0 no-risk。Stage10.19 是论文提交前的 final locked audit：它把 BEVCalib-natural full candidate pool、frozen policy、逐候选 `T_base / T_prop / action / bucket / offline_label / DeltaH` 和 sha256 hash 固定在一起。Stage10.20 只读 Stage10.19，检查 accepted 332 不是近零 no-op 或 label-threshold artifact；accepted rotation median 约 0.605 deg、translation median 约 0.0815 m、主 reprojection shift median 约 18.87 px，near-zero accepted 为 0。Stage10.21 只读 Stage10.19/10.20，把 332/0/0 写成 finite-sample observed-clean reliability：精确 95% contamination upper bound 为 0.008983，rule-of-three 近似为 0.009036，不能读成真实风险严格为 0。Stage10.22 只读 Stage10.19 和 Stage18B，把 certificate ablation 整理成最终主文表；它证明任一关键证据族缺失都会污染 clean accept，不证明某个模块单独贡献最大。Stage10.23 只读 Stage10.19/10.20/Stage11 OOF 和 frozen policy table，把低召回解释成 defer-boundary evidence：4,897 个 missed beneficial 在当前 pre-update 特征空间里与 harmful/no-risk 混叠，四条 release order 都会早期污染；它不改 policy，不新增 accept。Stage10.24 只读 Stage10.19/10.23 审计链和真实 nuScenes 图像/点云，把 clean accept、harmful defer、no-risk defer 和 ambiguity pairs 做成定性说明图；它不提供新统计证明，不改 policy，不新增 accept。Stage10.25 只做 paper-facing closure audit：检查主文、README、claim map、figure inventory 与 Stage10.19-10.24 产物是否一致；它不新增实验、不改 policy、不新增 accept，完成后 Stage10 主线可冻结。

### Stage 11-12：学习负边界和 CVPR baseline package

- `outputs/stage11_0_learning_readiness_report.json`
- `outputs/stage11_1_policy_distillation_surrogate_report.json`
- `outputs/stage12_1_risk_coverage_curves.json`
- `outputs/stage12_2_method_formalization_report.json`
- `outputs/stage12_5_statistical_reliability_report.json`
- `outputs/stage12_6_cvpr_enhancement_package_report.json`
- `outputs/stage12_6_claim_evidence_map.csv`
- `outputs/stage12_6_cvpr_results_addendum.md`

读法：这些产物支持 bounded-controller 论文，但不支持 learned safe expansion。

### Stage 13：泛化边界

- `outputs/stage13_generalization_addendum_report.json`
- `outputs/stage13_i2pnet_candidate_semantics_audit.json`
- `outputs/stage13_i2pnet_frozen_policy_transfer_report.json`
- `outputs/stage13_second_downstream_bounded_attempt.json`

读法：I2PNet 轴和第二下游轴当前 blocked。不能写成跨候选源/跨检测器泛化成功，也不能写成 CalibGuard 方法泛化失败。

### Stage 13.5-17：学习旁路和深度边界

- `outputs/stage13_5_calibguard_rule_baseline_freeze_report.json`
- `outputs/stage14_ssl_manifest_report.json`
- `outputs/stage14_ssl_training_report.json`
- `outputs/stage15_ssl_baseline_preserving_extension_report.json`
- `outputs/stage16_final_audit_report.json`
- `outputs/stage16_2_freedom_identifiability_report.json`
- `outputs/stage17_acceptance_field_report.json`
- `outputs/stage17_acceptance_field_ablation.csv`
- `outputs/stage17_acceptance_field_geometry_audit.csv`
- `outputs/stage17_acceptance_field_calibration_curve.csv`

读法：Stage17 constrained level-set acceptance field 已实现但未通过替换门槛；verdict 是 `not_ready_to_replace_mainline`。这些产物不合入 policy，不新增 accept。

### Stage 18A：CVPR reviewer-risk closure

- `outputs/stage18a_safety_basin_stability_report.json`
- `outputs/stage18a_safety_recall_pareto.csv`
- `outputs/stage18a_boundary_stress_curve.csv`
- `outputs/stage18a_recovery_decomposition_curve.csv`
- `outputs/stage18a_cvpr_closure_report.json`
- `outputs/stage18a_cvpr_closure_audit.md`
- `paper/cvpr2027/figures/safety_recall_pareto.pdf`
- `paper/cvpr2027/figures/contamination_emergence_curve.pdf`
- `paper/cvpr2027/figures/recovery_space_decomposition.pdf`

读法：Stage18A 不改 policy，不新增 accept。它证明的是当前有限候选池和已审计规则/学习模型族内，332/0/0 未被严格支配；不能读成全局最优。

### Stage 18B：CVPR reviewer-risk reduction

- `outputs/stage18b_cvpr_reviewer_risk_reduction_report.json`
- `outputs/stage18b_cross_distribution_stability.csv`
- `outputs/stage18b_minimal_sufficiency_ablation.csv`
- `outputs/stage18b_strong_learning_baselines.csv`
- `outputs/stage18b_confidence_calibration_curve.csv`
- `outputs/stage18b_confidence_calibration_summary.csv`
- `outputs/stage18b_accept_confidence_histogram.csv`
- `outputs/stage18b_boundary_hardness_curve.csv`
- `outputs/stage18b_basin_geometry_projection.csv`
- `outputs/stage18b_basin_geometry_summary.csv`
- `outputs/stage18b_cvpr_reviewer_risk_reduction_audit.md`
- `paper/cvpr2027/figures/stage18b_cross_distribution_stability.pdf`
- `paper/cvpr2027/figures/stage18b_minimal_sufficiency_ablation.pdf`
- `paper/cvpr2027/figures/stage18b_learning_calibration.pdf`
- `paper/cvpr2027/figures/stage18b_boundary_hardness_geometry.pdf`

读法：Stage18B 不改 policy，不新增 accept。它覆盖 cross-distribution、minimal sufficiency、strong learning、calibration、boundary hardness 和 basin geometry。I2PNet source axis 仍 blocked，只能写 blocked-risk。

### Stage 18C：generalization closure blocker audit

- `outputs/stage18c_mv2d_calibration_contract.csv`
- `outputs/stage18c_mv2d_extrinsic_sensitivity_smoke.csv`
- `outputs/stage18c_downstream2_metric_noise_floor.csv`
- `outputs/stage18c_downstream2_candidate_manifest.csv`
- `outputs/stage18c_downstream2_effect_labels.csv`
- `outputs/stage18c_downstream2_transfer_audit.csv`
- `outputs/stage18c_downstream2_report.json`
- `outputs/stage18c_i2pnet_candidate_contract.csv`
- `outputs/stage18c_i2pnet_compatible_subset_manifest.csv`
- `outputs/stage18c_i2pnet_transfer_report.json`
- `outputs/stage18c_generalization_closure_report.json`
- `outputs/stage18c_generalization_closure_audit.md`

读法：Stage18C 不改 policy，不新增 accept，不合入主表。MV2D D0 当前为 blocker：几何张量变化已确认，但检测输出外参敏感性和 metric noise floor 未建立，`downstream2_extrinsic_sensitive=false`。I2PNet 当前为 candidate-semantics 和 pose/reprojection compatibility blocker，`i2pnet_coordinate_contract_passed=false`。只能写 `generalization_claim_level=blocker`。

### Stage 18D：controlled simulated update selection

- `outputs/stage18d_i2pnet_sim_candidate_contract.csv`
- `outputs/stage18d_i2pnet_sim_magnitude_bins.csv`
- `outputs/stage18d_i2pnet_sim_policy_audit.csv`
- `outputs/stage18d_i2pnet_sim_transfer_report.json`
- `outputs/stage18d_gtperturb_candidate_manifest.csv`
- `outputs/stage18d_gtperturb_effect_labels.csv`
- `outputs/stage18d_gtperturb_policy_audit.csv`
- `outputs/stage18d_gtperturb_magnitude_bins.csv`
- `outputs/stage18d_gtperturb_transfer_report.json`
- `outputs/stage18d_unified_natural_simulated_audit.csv`
- `outputs/stage18d_simulated_update_selection_report.json`
- `outputs/stage18d_unified_io_contract_report.json`
- `outputs/stage18d_unified_io_contract_audit.csv`

读法：Stage18D 把问题统一成 `T_base / T_prop / T_ref` 的 extrinsic update selection。BEVCalib-natural 仍是 `claim_level=main` 和 332 beneficial / 0 harmful / 0 no-risk。I2PNet-sim 当前是 `claim_level=blocker`：6,019 rows 中 evidence-ready 只有 8 rows，accept 为 0。GT-perturb-sim 当前是 `claim_level=validated_extension`：136,596 paired-direction rows 中 accept 332 beneficial / 0 harmful / 0 no-risk，direct simulated switch 为 9,563 beneficial / 9,563 harmful / 117,470 no-risk。统一 I/O 契约审计显示：两个上游能压成同一个 `T_base / T_prop / T_ref` 几何接口；两个下游在几何上都消费 `K@T`，MV2D 的字段表示为 `extrinsics=T.T`。full runtime switch 当前为 not ready，因为 MV2D 专用 30f camera-sweep info 和 official inference adapter 没物化。simulated protocols 不合入 Stage10.12 主表。硬边界是 `reference_used_for_policy_execution=false`、`downstream_used_for_policy_execution=false`、`labels_used_for_policy_execution=false`、`policy_changed=false`、`threshold_retuned=false`、`stage18d_accept_merged_into_main_table=false`。

### Stage 18E：真实多上游接入 scaffold

- `outputs/stage18e_multi_upstream_generalization_report.json`
- `outputs/stage18e_multi_upstream_contract_audit.csv`
- `outputs/stage18e_multi_upstream_generalization_ladder.csv`
- `outputs/stage18e_multi_upstream_manifest_smoke.jsonl`

读法：Stage18E 固定第一阶段下游为 OpenPCDet-BEVFusion，只测试上游轴。BEVCalib-natural 是 `G3_frozen_zero_shot` 主锚点，保持 332 beneficial / 0 harmful / 0 no-risk。Stage18F/H/I 后，I2PNet-natural 已有 trainval natural-current manifest、34,149 个 rank0 common-input samples、full direct-writeback labels 和 frozen-policy supplement audit。I2PNet prediction cache 只作为 `T_prop` 来源，不能直接写成 natural cross-source transfer。UniCalib-natural 当前仍是 `G0_blocker`，因为 official / near-official manifest 未物化。Stage18E/F/G/H/I 不改 policy，不重调阈值，不改 Stage10.12 主表。

### Stage 18F：I2PNet-natural materialization

- `outputs/stage18f_i2pnet_natural_candidate_manifest.csv`
- `outputs/stage18f_i2pnet_natural_contract_audit.csv`
- `outputs/stage18f_i2pnet_natural_magnitude_bins.csv`
- `outputs/stage18f_i2pnet_natural_compatible_subset_manifest.csv`
- `outputs/stage18f_i2pnet_natural_transfer_report.json`

读法：Stage18F/H/I 把 I2PNet-natural 从 val-only adapter 推到 trainval-pool `G1_adapter_compatible`，并补齐 rank0 full pool 的 direct-label 与 frozen-policy supplement audit。Stage18F 用 nuScenes/OpenPCDet CAM_FRONT 当前外参作为 natural `T_base`，用 I2PNet `pred` 作为 fixed absolute `T_prop`，不使用 I2PNet artificial init。全量 68,298 行 manifest contract 通过，覆盖 34,149 个 samples；4,918 行通过几何 compatible subset。Stage18I 的 accepted 结果为 186 beneficial / 0 harmful / 0 no-risk，但它不合入 Stage10 主表，也不把 Stage18F native compatible subset 当主池。

### Stage 18G：Universal upstream pool protocol

- `outputs/stage18g_universal_upstream_pool_manifest.csv`
- `outputs/stage18g_upstream_pool_coverage_audit.csv`
- `outputs/stage18g_upstream_pool_missing_samples.csv`
- `outputs/stage18g_common_input_candidate_manifest.csv`
- `outputs/stage18g_universal_common_input_protocol_report.json`

读法：Stage18G 把上游目标池固定为 BEVCalib-natural 完整 nuScenes trainval 输入：34,149 个 CAM_FRONT/LIDAR_TOP samples。BEVCalib-natural 和 I2PNet-natural 都覆盖 34,149 / 34,149，都是 `U3_full_common_input_ready`；UniCalib-natural 是 `U0_blocker`。I2PNet-natural 的 full upstream pool 来自真实 trainval `T_prop` materialization；Stage18H/I 后可以写 direct-label risk baseline 和 frozen-policy supplement audit，但不能把 U3 pool ready 本身写成主表级 transfer success。

### Stage 18H：I2PNet-natural direct writeback effect-label audit

- `outputs/stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl`
- `outputs/stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl`
- `outputs/stage18h_i2pnet_natural_metric_harm_audit.json`
- `outputs/stage18h_i2pnet_natural_effect_labels.csv`
- `outputs/stage18h_i2pnet_natural_direct_writeback_audit.csv`
- `outputs/stage18h_i2pnet_natural_magnitude_bins.csv`
- `outputs/stage18h_i2pnet_natural_compatible_subset_diagnostic.csv`
- `outputs/stage18h_i2pnet_natural_effect_label_report.json`
- `outputs/stage18h_i2pnet_natural_effect_label_audit.md`

读法：Stage18H 固定读取 Stage18G common-input manifest 中 I2PNet-natural rank0 的 34,149 行，只审计 direct writeback effect labels。当前 `audit_ready=true`、`ready=true`：OpenPCDet-BEVFusion 10-sweep metric-harm 已物化 34,149 / 34,149 行，direct-writeback labels 为 2,521 beneficial / 3,848 harmful / 27,780 no-risk。BEVCalib full anchor、BEVCalib rank0 comparable pool 和 I2PNet rank0 full pool 被分别写在 direct writeback audit 中，不能混成 Stage10 主表。compatible subset 只做诊断：rank0 compatible subset 是 2,463 行，结果为 135 / 140 / 2,188；Stage18F native compatible 4,918 行只作为参考计数。

### Stage 18I：I2PNet-natural frozen-policy audit

- `outputs/stage18i_i2pnet_natural_run_report.json`
- `outputs/stage18i_i2pnet_natural_policy_transfer_raw_report.json`
- `outputs/stage18i_i2pnet_natural_frozen_policy_table.json`
- `outputs/stage18i_i2pnet_natural_frozen_policy_audit.csv`
- `outputs/stage18i_i2pnet_natural_bucket_composition.csv`
- `outputs/stage18i_i2pnet_natural_magnitude_evidence_shift.csv`
- `outputs/stage18i_i2pnet_natural_compatible_diagnostic.csv`
- `outputs/stage18i_i2pnet_natural_transfer_report.json`
- `outputs/stage18i_i2pnet_natural_transfer_audit.md`

读法：Stage18I 在 Stage18H 的 34,149 行 I2PNet-natural rank0 common-input pool 上执行冻结 Stage10 CalibGuard-Rule。`ready=true`、`transfer_status=clean_transfer_with_supplement_level_coverage`：direct-writeback baseline 是 2,521 beneficial / 3,848 harmful / 27,780 no-risk；`R0_safe_accept` 是唯一 accepted bucket，得到 186 beneficial / 0 harmful / 0 no-risk。high-confidence 和 quality buckets 只作诊断，Stage18H labels 只作 audit labels，`policy_changed=false`、`threshold_retuned=false`、`stage18i_accept_merged_into_main_table=false`。compatible diagnostic 必须同时记录 Stage18H rank0 compatible subset 2,463 和 Stage18F native compatible rows 4,918，不能混用。

### Stage 20-B：second-downstream replacement screening

- `outputs/stage20b_second_downstream_screening_report.json`
- `outputs/stage20b_second_downstream_candidate_table.csv`
- `outputs/stage20b_downstream_ladder.csv`
- `outputs/stage20b_second_downstream_runtime_contract.csv`
- `outputs/stage20b_second_downstream_repeat_noise.csv`
- `outputs/stage20b_second_downstream_output_diff.csv`
- `outputs/stage20b_second_downstream_audit.md`
- `outputs/stage20c0_pointpainting_detector_consumer_report.json`
- `outputs/stage20c0_pointpainting_detector_consumer_cases.csv`
- `outputs/stage20c0_pointpainting_detector_consumer_audit.md`

读法：Stage20-B 在 MV2D Stage20-A blocked 后把第二下游改成 D0-D5 readiness ladder。当前 `ready=false`、`best_level=B1_contract_only`、`best_downstream_ladder_level=D1_geometry_compatible_runtime_output_blocker`、`d2_ready=false`、`d3_ready=false`、`d4_ready=false`、`d5_ready=false`。MV2D 是 D1 geometry-compatible runtime-output blocker；PointPainting-style 是 D1 feature-contract only；BEVDepth/BEVDet 与 BEVFormer 是 D0 asset blocker；MIT-BEVFusion implementation-2 是 D0 runtime-dependency blocker。Stage20-C0 进一步检查 PointPainting detector consumer，当前 `ready=false`、`downstream_ladder_level=D1_plus_consumer_blocker`、`stop_reason=real_detector_consumer_not_materialized`。它只能写 downstream ladder screening / consumer blocker localization，不能写 alternative downstream output sensitivity 或 cross-detector generalization。

### Stage 21-A：safety certificate compiler

- `outputs/stage21a_certificate_compiler_report.json`
- `outputs/stage21a_primitive_library.csv`
- `outputs/stage21a_compiled_certificates.csv`
- `outputs/stage21a_scene_split_audit.csv`
- `outputs/stage21a_full_audit_comparison.csv`
- `outputs/stage21a_i2pnet_transfer_audit.csv`
- `outputs/stage21a_certificate_search_frontier.csv`
- `outputs/stage21a_certificate_compiler_audit.md`
- `paper/cvpr2027/tables/stage21a_compiled_certificate_table.tex`
- `paper/cvpr2027/figures/stage21a_certificate_search_frontier.pdf`

读法：Stage21-A 是方法化审计，问题是能否从写回前 primitive 自动编译出 safety certificate。当前 `ready=true`、`result_level=Fail`：compiled certificate 在 BEVCalib full、held-out 和 I2PNet-natural audit 上 accepted 都是 0 / 0 / 0。它没有恢复满足 calibration clean 且 `min_accept>=20` 的非平凡 clean accept region。边界是 `stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_compilation=false`、`forbidden_leakage_fields_used=[]`。因此它只能写成 methodization boundary evidence，不能写成自动证书编译已替代 frozen CalibGuard-Rule。

### Stage 21-B：token evidence head

- `outputs/stage21b_token_evidence_head_report.json`
- `outputs/stage21b_token_manifest.jsonl`
- `outputs/stage21b_training_split_audit.csv`
- `outputs/stage21b_calibration_curve.csv`
- `outputs/stage21b_full_policy_audit.csv`
- `outputs/stage21b_i2pnet_transfer_audit.csv`
- `outputs/stage21b_token_evidence_case_panel.jsonl`
- `outputs/stage21b_token_evidence_audit.md`

读法：Stage21-B 是方法化学习审计，问题是 token-level evidence head 加 calibration-only certificate 能否恢复 clean accept region。当前 `ready=true`、`result_level=Fail`：没有找到非平凡 calibration-clean certificate，BEVCalib full、held-out 和 I2PNet-natural audit 上 formal accepted 都是 0 / 0 / 0；`subthreshold_clean_certificate_diagnostic` 只找到 3 beneficial / 0 harmful / 0 no-risk 的 calibration-clean 小岛，低于 `min_accept=20` 且 `used_for_decision=false`。边界是 `stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`threshold_source_calibration_only=true`、`full_pool_used_for_threshold_selection=false`、`i2pnet_used_for_training=false`、`forbidden_execution_fields_used=[]`。因此它只能写成 learning-boundary evidence，不能写成 token evidence head 已替代 frozen CalibGuard-Rule。

### Stage 21-C：clause/veto grammar induction

- `outputs/stage21c_clause_veto_induction_report.json`
- `outputs/stage21c_positive_islands.csv`
- `outputs/stage21c_veto_clauses.csv`
- `outputs/stage21c_compiled_disjunctive_certificates.csv`
- `outputs/stage21c_calibration_audit.csv`
- `outputs/stage21c_full_audit.csv`
- `outputs/stage21c_i2pnet_audit.csv`
- `outputs/stage21c_clause_veto_audit.md`
- `paper/cvpr2027/tables/stage21c_clause_veto_certificate_table.tex`
- `paper/cvpr2027/figures/stage21c_positive_island_veto_frontier.pdf`
- `paper/cvpr2027/figures/stage21c_disjunctive_certificate_diagram.pdf`

读法：Stage21-C 是方法化结构审计，问题是 positive islands + local veto clauses 能否自动恢复 disjunctive clean certificate。当前 `ready=true`、`result_level=Fail`：calibration union 为 6 beneficial / 0 harmful / 0 no-risk，但 held-out 为 0 / 1 / 10，BEVCalib full 为 6 / 1 / 11，I2PNet-natural 为 3 / 4 / 17。它说明当前 clause/veto grammar 能找到极小 calibration-clean island，但不能形成可泛化 clean accept certificate。边界是 `stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_threshold_selection=false`、`i2pnet_used_for_threshold_selection=false`、`forbidden_leakage_fields_used=[]`。因此它只能写成 structure-boundary evidence，不能写成 clause/veto induction 已替代 frozen CalibGuard-Rule。

### Stage 21-D：evidence utilization inventory

- `outputs/stage21d_evidence_utilization_report.json`
- `outputs/stage21d_evidence_utilization_inventory.csv`
- `outputs/stage21d_gap_priority_table.csv`
- `outputs/stage21d_missing_token_label_breakdown.csv`
- `outputs/stage21d_camera_sweep_coverage.csv`
- `outputs/stage21d_evidence_utilization_audit.md`

读法：Stage21-D 是只读诊断盘点，问题是当前低召回更像哪些证据没有完整可用或没有被当前表示完整利用。当前 `ready=true`、`result_level=DiagnosticOnly`：Stage10 主锚点保持 68,298 rows 上 332 beneficial / 0 harmful / 0 no-risk，`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。token coverage 固定为 BEVCalib 64,850 / 68,298、I2PNet 32,430 / 34,149；missing-token breakdown 为 BEVCalib 280 beneficial / 254 harmful / 2,914 no-risk，I2PNet 123 / 201 / 1,395。camera/sweep 表把 CAM_FRONT dense tokens 与 five non-front semantic cache 分开：BEVCalib non-front cache 341,490 camera rows，其中 332,990 为 10-sweep rows、8,500 为 1-sweep fallback rows；I2PNet non-front cache 170,745 camera rows，其中 166,495 为 10-sweep rows、4,250 为 1-sweep fallback rows。它只提供 gap 类型和优先级表，不能写成 full-res/raw-point pilot、candidate top-m selection 或 D2 second-downstream audit 已执行。

### Stage 21-E：bounded full-res/full-point pilot

- `outputs/stage21e_bounded_fullres_fullpoint_report.json`
- `outputs/stage21e_subset_manifest.csv`
- `outputs/stage21e_subset_manifest.jsonl`
- `outputs/stage21e_fullres_fullpoint_features.jsonl`
- `outputs/stage21e_diagnostic_scores.csv`
- `outputs/stage21e_topk_curve.csv`
- `outputs/stage21e_bounded_fullres_fullpoint_audit.md`

读法：Stage21-E 是 audit-only compression-gap pilot，问题是 full-resolution image 和 fuller point evidence 是否能在 near-boundary candidates 上提供更稳定的排序信息。当前 `ready=true`、`result_level=NegativeOrMixedDiagnosticSignal`。bounded subset 为 2786 行：BEVCalib-natural 2319 行、I2PNet-natural 467 行，标签为 1113 beneficial / 821 harmful / 852 no-risk。它比较 `current`、`full_res_image`、`full_point`、`full_res+full_point`，并同时输出 heuristic 和 calibration-only ranker。held-out top-k 有局部改善，但 I2PNet supplement 上污染没有稳定推迟；边界是 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`、`i2pnet_used_for_training=false`、`heldout_used_for_training=false`。因此它只能写成 bounded diagnostic negative/mixed evidence，不能写成 full-res/full-point 已支持 Stage22，不能新增 accept。

### Stage 22-A/B/C：data-to-downstream contract, candidate-bank oracle, top-m label materialization

- `outputs/stage22a_prewriteback_input_contract.csv`
- `outputs/stage22a_prewriteback_input_contract.json`
- `outputs/stage22a_candidate_bank_contract.csv`
- `outputs/stage22a_candidate_bank_contract.jsonl`
- `outputs/stage22a_downstream_packet_contract.csv`
- `outputs/stage22a_downstream_packet_contract.json`
- `outputs/stage22a_full_data_to_downstream_contract_report.json`
- `outputs/stage22a_full_data_to_downstream_contract_audit.md`
- `outputs/stage22b_oracle_method_table.csv`
- `outputs/stage22b_oracle_decisions.jsonl`
- `outputs/stage22b_source_agreement_table.csv`
- `outputs/stage22b_label_availability_audit.csv`
- `outputs/stage22b_candidate_bank_oracle_report.json`
- `outputs/stage22b_candidate_bank_oracle_audit.md`
- `outputs/stage22c_i2pnet_topm_direct_metric_harm_manifest.jsonl`
- `outputs/stage22c_i2pnet_topm_bevfusion_metric_harm_10sweep.jsonl`
- `outputs/stage22c_i2pnet_topm_metric_harm_audit.json`
- `outputs/stage22c_i2pnet_rank1_effect_labels.csv`
- `outputs/stage22c_i2pnet_topm_effect_labels.csv`
- `outputs/stage22c_label_availability_audit.csv`
- `outputs/stage22c_topm_oracle_method_table.csv`
- `outputs/stage22c_topm_oracle_decisions.jsonl`
- `outputs/stage22c_best_source_rank_oracle.csv`
- `outputs/stage22c_source_rank_disagreement.csv`
- `outputs/stage22c_i2pnet_topm_label_materialization_report.json`
- `outputs/stage22c_i2pnet_topm_label_materialization_audit.md`

读法：Stage22-A/B/C 是只读候选库上限和标签物化审计，不改 Stage10 主表。Stage22-A 把问题重新盘成三张契约：34,149 个 sample 的 pre-writeback input contract、136,596 个已有 BEVCalib/I2PNet native candidates 的 candidate-bank contract、68,298 个 rank0 downstream packet rows 的 packet contract。Stage22-B 只用 offline labels 做 rank0 headroom oracle：BEVCalib native top-m oracle 为 4,400 / 0 / 0，BEVCalib rank0 oracle 为 2,609 / 0 / 0，I2PNet rank0 oracle 为 2,521 / 0 / 0，BEVCalib+I2PNet rank0 bank oracle 为 4,586 / 0 / 0。Stage22-C 已补齐 I2PNet rank1/top-m 34,149 行 metric-harm 和 effect labels，rank1 标签为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，I2PNet top-m label table 为 68,298 rows、label missing 为 0；I2PNet native top-m oracle 为 2,907 / 0 / 0，BEVCalib+I2PNet top-m bank oracle 为 6,280 / 0 / 0。这个结果只能写成 offline label-aware upper bound；不能直接写 CalibGuard-v2 已训练、已替代 frozen rule、或 top-m oracle 可执行。

### Stage 23-A：hard-boundary dataset

- `outputs/stage23a_hard_boundary_candidates.csv`
- `outputs/stage23a_hard_boundary_pairs.csv`
- `outputs/stage23a_hard_boundary_triplets.csv`
- `outputs/stage23a_source_disagreement_table.csv`
- `outputs/stage23a_evidence_missing_table.csv`
- `outputs/stage23a_hard_boundary_composition.csv`
- `outputs/stage23a_hard_boundary_dataset_report.json`
- `outputs/stage23a_hard_boundary_dataset_audit.md`

读法：Stage23-A 把 Stage10.23 的 missed-beneficial ambiguity、Stage21-C 的 pollution rows、Stage21-E 的 near-boundary subset 和 Stage22-A/B/C 的 candidate-bank disagreement 合成 hard-boundary 训练/审计材料。当前 `ready=true`、`result_level=DatasetReadyNoPolicy`：25,214 个 hard candidate、23,630 个 hard pair、4,897 个 triplet、34,149 行 source-disagreement table 和 19 组 evidence-missing composition。它不训练 Moat Ranker、不选 threshold、不新增 accept、不生成新外参、不重跑下游；offline labels 只作为训练/审计 target，不进入 policy execution。

### Stage 23-B：unified pre-writeback evidence table

- `outputs/stage23b_prewriteback_evidence_table.csv`
- `outputs/stage23b_sample_relation_table.csv`
- `outputs/stage23b_feature_availability_composition.csv`
- `outputs/stage23b_unified_prewriteback_evidence_report.json`
- `outputs/stage23b_unified_prewriteback_evidence_audit.md`

读法：Stage23-B 把 Stage22-A candidate bank、Stage10/Stage18I policy evidence、Stage21-B token manifest 和 Stage23-A source relation 对齐成统一写回前证据表。当前 `ready=true`、`result_level=EvidenceTableReadyNoPolicy`：136,596 行 candidate evidence、34,149 行 rank0 relation table、19 组 feature-availability composition；policy table available rows 为 102,447，token available rows 为 97,280。它不训练 selector、不选 threshold、不新增 accept；offline labels、DeltaH、旧 policy action 和 label-based source relation category 都是 training/audit 字段。

### Stage 23-C：rank0 Moat Ranker diagnostic

- `outputs/stage23c_rank0_moat_scores.csv`
- `outputs/stage23c_rank0_source_arbitration.csv`
- `outputs/stage23c_rank0_topk_audit.csv`
- `outputs/stage23c_rank0_calibration_threshold_audit.csv`
- `outputs/stage23c_hard_pair_score_audit.csv`
- `outputs/stage23c_hard_triplet_score_audit.csv`
- `outputs/stage23c_uncertainty_suppression_audit.csv`
- `outputs/stage23c_rank0_moat_ranker_report.json`
- `outputs/stage23c_rank0_moat_ranker_audit.md`

读法：Stage23-C 是 rank0 source-arbitration score audit，不是可执行 policy。当前 `ready=true`、`result_level=DiagnosticBlockedHeldoutTop500Contaminated`：68,298 个 rank0 candidate scores、34,149 个 source-arbitration rows；full top-500 为 500 beneficial / 0 harmful / 0 no-risk，calibration-only diagnostic threshold 在 full table 上为 2,252 / 0 / 0，但 held-out top-500 为 77 / 0 / 423，validation top-500 为 92 / 2 / 406。它改善了 hard-pair 排序，source-disagreement beneficial-vs-unsafe pairwise accuracy 为 0.879；但 held-out no-risk 污染阻断 Stage23-D。`threshold_selected_for_policy=false`、`new_accepts=0`，不能合入 Stage10 主表。

### Stage 23-C2：held-out no-risk contamination autopsy

- `outputs/stage23c2_heldout_no_risk_autopsy.csv`
- `outputs/stage23c2_beneficial_vs_norisk_feature_contrast.csv`
- `outputs/stage23c2_false_moat_reason_table.csv`
- `outputs/stage23c2_split_score_distribution.csv`
- `outputs/stage23c2_no_risk_contamination_report.json`
- `outputs/stage23c2_no_risk_contamination_audit.md`

读法：Stage23-C2 是 held-out no-risk false-moat autopsy，不是 selector。当前 `ready=true`、`result_level=NoRiskAutopsyReady`：它重建 Stage23-C held-out source-arbitration top-500，并完整解剖其中 423 个 no-risk rows。主要原因桶是 `hazard_score_too_low` 423/423、`split_distribution_shift` 423/423、`positive_evidence_high_but_no_actual_gain` 395/423、`evidence_complete_but_semantically_uninformative` 392/423、`counterpart_relation_misleading` 341/423；`uncertainty_score_too_low` 为 0/423，`source_arbitration_chose_wrong_source` 为 21/423。它不训练新模型、不选 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。C3 方向记录为 Stage23-C3 split-stable calibration plus no-gain/evidence-informativeness head。

### Stage 23-C3：split-stable no-gain head diagnostic

- `outputs/stage23c3_no_gain_head_scores.csv`
- `outputs/stage23c3_split_stable_arbitration.csv`
- `outputs/stage23c3_clean_prefix_audit.csv`
- `outputs/stage23c3_norisk_suppression_audit.csv`
- `outputs/stage23c3_hard_pair_triplet_audit.csv`
- `outputs/stage23c3_split_stability_report.json`
- `outputs/stage23c3_split_stability_audit.md`

读法：Stage23-C3 是 split-stable no-gain / evidence-informativeness diagnostic，不是 execution selector。当前 `ready=true`、`result_level=NoGainHeadDiagnosticMixedStillBlocked`：primary held-out top-500 为 80 beneficial / 1 harmful / 419 no-risk；相对 Stage23-C baseline 77 / 0 / 423，只减少 4 个 no-risk、增加 1 个 harmful，held-out clean prefix delta 为 0。它训练诊断头，但不选 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游；Stage23-D 仍暂停。

### Stage 23-QA：substrate integrity audit before C4

- `outputs/stage23qa_candidate_alignment_audit.csv`
- `outputs/stage23qa_arbitration_reconstruction_audit.csv`
- `outputs/stage23qa_label_consistency_audit.csv`
- `outputs/stage23qa_split_protocol_audit.csv`
- `outputs/stage23qa_feature_leakage_audit.csv`
- `outputs/stage23qa_dtype_bool_numeric_audit.csv`
- `outputs/stage23qa_topk_reproduction_audit.csv`
- `outputs/stage23qa_counterpart_relation_audit.csv`
- `outputs/stage23qa_policy_evidence_merge_audit.csv`
- `outputs/stage23qa_substrate_integrity_report.json`
- `outputs/stage23qa_substrate_integrity_audit.md`

读法：Stage23-QA 是 C4 前的底座契约审计，不是方法阶段。当前 `ready=true`、`result_level=MinorIssuesProceedWithCaveats`：candidate alignment、source-arbitration reconstruction、label consistency、dtype/bool/numeric parsing、top-k reproduction、counterpart relation 和 policy evidence merge 都没有 blocking issue；Stage23-C/C2/C3 的关键 top-k 与 no-risk autopsy 数完全复现。caveat 是 Stage23-C3 使用 calibration + validation labels 训练诊断头，所以 C3 validation 指标只能作为 development diagnostic；held-out 仍是 audit-only。Stage23-QA 不训练新模型、不选 threshold、不新增 accept，不证明 representation bottleneck。

### Stage 23-C4：legal-feature separability / representation bottleneck audit

- `outputs/stage23c4_feature_space_neighbor_audit.csv`
- `outputs/stage23c4_feature_family_separability.csv`
- `outputs/stage23c4_c3_delta_autopsy.csv`
- `outputs/stage23c4_stage10_anchor_vs_false_moat.csv`
- `outputs/stage23c4_clean_prefix_upper_bound.csv`
- `outputs/stage23c4_representation_bottleneck_report.json`
- `outputs/stage23c4_representation_bottleneck_audit.md`

读法：Stage23-C4 是 legal-feature separability / representation bottleneck audit，不是 execution selector。当前 `ready=true`、`result_level=MixedNeedEvidenceAndProtocol`：它把 calibration + validation 作为 development，只把 held-out 作为关键泛化审计。最佳 held-out clean prefix 为 36，最佳 held-out top-500 contamination 为 408；Stage23-C 的 423 个 held-out false-moat no-risk 中，C3 压下 32 个、保留 391 个，并换入 28 个新的 no-risk 和 1 个 harmful。它说明 current legal features 有局部可用 signal，但还不足以直接 threshold；当前分叉口径是 Stage23-C5 targeted verifier 加 Stage24-A targeted evidence enrichment。`threshold_selected_for_policy=false`、`new_accepts=0`、`stage23d_entered=false`。

### Stage 23-L：label objective sensitivity audit

- `outputs/stage23l_label_objective_method_table.csv`
- `outputs/stage23l_topk_objective_sensitivity.csv`
- `outputs/stage23l_safe_vs_beneficial_prefix_audit.csv`
- `outputs/stage23l_norisk_semantics_audit.csv`
- `outputs/stage23l_label_objective_sensitivity_report.json`
- `outputs/stage23l_label_objective_sensitivity_audit.md`

读法：Stage23-L 是 label-objective sensitivity audit，不是 policy change。当前 `ready=true`、`result_level=ObjectiveMismatchLikely`：它确认 no-risk 在标签语义上是 `DeltaH` 近 0、`optimal_action=indifferent`，不是 harmful，也不是 beneficial。Stage23-C held-out top-500 在 strict-benefit 下为 77 / 0 / 423，strict contamination rate 为 0.846；在 safe-nondegrading 下为 500 safe / 0 harmful，benefit rate 为 0.154，safe prefix 为 603。Stage23-C3 primary held-out top-500 为 80 / 1 / 419，safe prefix 为 441，因此 C3 不能写成更安全的 controller。Stage23-L 不改 Stage10 主表、不改 Stage18I supplement、不选 threshold、不新增 accept、不进入 Stage23-D。

### Stage24_0 RUDA 前 workspace substrate review

- `scripts/audit_stage24_0_workspace_substrate_review.py`
- `outputs/stage24_0_workspace_substrate_review_report.json`
- `outputs/stage24_0_candidate_alignment_audit.csv`
- `outputs/stage24_0_label_source_audit.csv`
- `outputs/stage24_0_execution_feature_leakage_audit.csv`
- `outputs/stage24_0_split_integrity_audit.csv`
- `outputs/stage24_0_remote_sync_gap_audit.md`

读法：Stage24_0 是 RUDA / CalibGuard-v2 前的底座审查，不是训练阶段。当前 `ready=true`、`result_level=SubstrateReadyForStage24A`：candidate bank 为 136,596 行、34,149 个 sample，final top-m label missing 为 0，split overlap 为 0，execution feature leakage 为 0，review-critical remote sync gap 为 0；关键读数可重建，包括 Stage22-C top-m oracle 6,280 / 0 / 0、Stage23-C held-out top-500 77 / 0 / 423、Stage23-C3 held-out top-500 80 / 1 / 419、Stage23-C4 held-out clean prefix 36 和 Stage23-L safe-nondegrading 500 safe / 0 harmful。`recommended_next_stage` 字段为 Stage24-A observability gap audit；RUDA 训练和主结果改写仍未开始。

### Stage24-A observability gap audit

- `scripts/audit_stage24a_observability_gap.py`
- `outputs/stage24a_observability_gap_report.json`
- `outputs/stage24a_pairwise_separability_table.csv`
- `outputs/stage24a_topk_objective_gap.csv`
- `outputs/stage24a_clean_prefix_by_task.csv`
- `outputs/stage24a_split_gap_table.csv`
- `outputs/stage24a_source_rank_observability.csv`
- `outputs/stage24a_false_moat_reproduction.csv`
- `outputs/stage24a_hard_boundary_pair_audit.csv`
- `outputs/stage24a_observability_gap_audit.md`

读法：Stage24-A 是 observability gap diagnostic，不是 RUDA training，也不是 execution selector。当前 `ready=true`、`result_level=ObservabilityGapConfirmedProceedStage24B`：Stage22/23 关键旧数字全部复现；held-out harmful-vs-safe AUC 为 0.9804、AP 为 0.9180，beneficial-vs-no-risk AUC 为 0.6861、AP 为 0.1457。按低 harmful 风险排序，held-out safe prefix 为 7,583；按 strict utility 排序，beneficial clean prefix 为 0。当前判断是写回前证据更容易识别 harmful-risk，true beneficial utility 更难和 no-risk 区分。`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`、`heldout_used_for_training=false`；`recommended_next_stage=Stage24-B targeted utility evidence`。

### Stage24-B targeted utility evidence audit

- `scripts/audit_stage24b_targeted_utility_evidence.py`
- `outputs/stage24b_targeted_utility_evidence_report.json`
- `outputs/stage24b_support_realization_delta.csv`
- `outputs/stage24b_noop_proxy_audit.csv`
- `outputs/stage24b_temporal_utility_persistence.csv`
- `outputs/stage24b_multicamera_causal_agreement.csv`
- `outputs/stage24b_risk_utility_spatial_coupling.csv`
- `outputs/stage24b_source_rank_contrast.csv`
- `outputs/stage24b_false_moat_suppression_diagnostic.csv`
- `outputs/stage24b_utility_evidence_audit.md`

读法：Stage24-B 是 targeted utility-realization evidence diagnostic，不是 RUDA training，也不是 execution selector。当前 `ready=true`、`result_level=TargetedUtilityEvidenceMixedStillBlocked`：它把现有写回前证据整理成 support realization、no-op proxy、temporal persistence、multi-camera agreement、risk-utility spatial coupling 和 source/rank contrast 六类诊断证据。beneficial-vs-no-risk held-out AUC/AP 只从 Stage24-A 的 0.6861 / 0.1457 小幅到 0.6882 / 0.1496；Stage23-C2 false moat 在 held-out rank0 top-500 中压下 310 / 423，但 top-500 仍为 85 / 10 / 405，beneficial clean prefix 仍为 0。`policy_changed=false`、`threshold_selected_for_policy=false`、`ruda_training_started=false`、`new_accepts=0`；当前不能进入 RUDA training。

### Stage24-B2 utility realization redesign audit

- `scripts/audit_stage24b2_utility_realization_redesign.py`
- `outputs/stage24b2_source_rank_contrast_repair_report.json`
- `outputs/stage24b2_counterfactual_support_delta.csv`
- `outputs/stage24b2_temporal_neighbor_persistence.csv`
- `outputs/stage24b2_noop_mimic_density_audit.csv`
- `outputs/stage24b2_safety_filtered_utility_topk.csv`
- `outputs/stage24b2_go_nogo_report.json`

读法：Stage24-B2 是历史 utility-realization redesign diagnostic，不是 RUDA training，也不是 execution selector。当前 machine family 缺失；`NO_GO_RUDA`、0.7157 / 0.1674、105 / 0 / 395 和 clean prefix 0 只作为待恢复读数登记，不能写成当前 checkout 已机验结论。

## 7. 关键脚本索引

脚本保持在 `scripts/` 根下，不按目录移动。

### 当前 gate

- `scripts/check_opening_readiness.py`
- `scripts/check_local_pair_workspace_readiness.py`
- `scripts/check_reproduction_gates.py`
- `scripts/audit_mathematical_claim_contract.py`
- `scripts/check_workspace_consistency.py`
- `scripts/audit_workspace_data_governance.py`
- `scripts/audit_workspace_hygiene.py`
- `scripts/audit_state_only_language.py`
- `scripts/semantic_temporal_readiness_common.py`

### 当前主结果和论文证据

- `scripts/audit_stage10_16_full_split_robustness.py`
- `scripts/audit_stage10_17_paper_ablation_and_baseline.py`
- `scripts/audit_stage10_18_paper_table_consolidation.py`
- `scripts/audit_stage10_19_final_locked_full_audit.py`
- `scripts/audit_stage10_20_accepted_update_nontriviality.py`
- `scripts/audit_stage10_21_finite_sample_reliability.py`
- `scripts/audit_stage10_22_certificate_ablation_final_table.py`
- `scripts/audit_stage10_23_defer_boundary.py`
- `scripts/audit_stage10_24_qualitative_cases.py`
- `scripts/audit_stage12_5_statistical_reliability.py`
- `scripts/audit_stage12_6_cvpr_paper_package.py`

### 泛化和学习边界

- `scripts/audit_stage13_i2pnet_candidate_semantics.py`
- `scripts/audit_stage13_i2pnet_frozen_policy_transfer.py`
- `scripts/audit_stage13_second_downstream_bounded_attempt.py`
- `scripts/audit_stage13_generalization_addendum.py`
- `scripts/audit_stage15_ssl_offline_extension.py`
- `scripts/audit_stage16_rule_complement_expansion.py`
- `scripts/audit_stage16_2_freedom_identifiability.py`
- `scripts/audit_stage17_acceptance_field.py`
- `scripts/audit_stage18a_cvpr_closure_package.py`
- `scripts/audit_stage18b_cvpr_reviewer_risk_reduction.py`
- `scripts/audit_stage18c_generalization_closure.py`
- `scripts/audit_stage18d_simulated_writeback_generalization.py`
- `scripts/audit_stage18e_multi_upstream_generalization.py`
- `scripts/audit_stage18f_i2pnet_natural_materialization.py`
- `scripts/audit_stage18g_universal_common_input_protocol.py`
- `scripts/audit_stage18h_i2pnet_natural_effect_labels.py`
- `scripts/audit_stage18i_i2pnet_natural_frozen_policy.py`
- `scripts/run_stage18i_i2pnet_natural_frozen_policy.py`
- `scripts/run_stage20b_second_downstream_screening.py`
- `scripts/run_stage20c0_pointpainting_detector_consumer_check.py`
- `scripts/audit_stage21a_certificate_compiler.py`
- `scripts/audit_stage21b_token_evidence_head.py`
- `scripts/audit_stage21c_clause_veto_induction.py`
- `scripts/audit_stage21d_evidence_utilization_inventory.py`
- `scripts/audit_stage21e_bounded_fullres_fullpoint_pilot.py`
- `scripts/audit_stage22a_full_data_to_downstream_contract.py`
- `scripts/audit_stage22b_candidate_bank_headroom_oracle.py`
- `scripts/audit_stage22c_i2pnet_topm_label_materialization.py`
- `scripts/audit_stage23a_hard_boundary_dataset.py`
- `scripts/audit_stage23b_unified_prewriteback_evidence_table.py`
- `scripts/audit_stage23c_rank0_moat_ranker_diagnostic.py`
- `scripts/audit_stage23c2_heldout_no_risk_contamination_autopsy.py`
- `scripts/audit_stage23c3_split_stable_no_gain_head.py`
- `scripts/audit_stage23qa_substrate_integrity.py`
- `scripts/audit_stage23c4_legal_feature_separability.py`
- `scripts/audit_stage23l_label_objective_sensitivity.py`
- `scripts/audit_stage24_0_workspace_substrate_review.py`
- `scripts/audit_stage24a_observability_gap.py`
- `scripts/audit_stage24b_targeted_utility_evidence.py`
- `scripts/audit_stage24b2_utility_realization_redesign.py`

### 图和汇报

- `scripts/visualize_advisor_topic_report_figures.py`
- 论文图生成脚本位于 `paper/cvpr2027/scripts/`，文件名为 `make_cvpr_figures.py`。

## 8. Legacy / supporting 产物

`outputs/` 里还有大量 smoke、intermediate、inspection、ablation 和历史探索文件。它们当前不移动、不删除，统一视为 supporting / legacy evidence。当前 canonical gate、论文包、导师报告和 Stage18 blocker 边界仍可引用其中一部分产物。

## 9. 当前审计状态

- opening、local-pair、reproduction、mathematical claim contract、workspace consistency、data governance 和 workspace hygiene 均有对应 canonical audit output。
- Stage10.19 final locked full audit family 当前缺失；332/0/0 是历史冻结主结果，恢复前不能宣称当前 checkout 可独立复验。
- Stage10.20 accepted update non-triviality audit 当前为 ready；它只证明 accepted update 不是 no-op，不改 policy、不新增 accept。
- Stage10.24 qualitative case panel 当前为 ready；它只说明 Stage10.23 defer-boundary 的真实案例形态，不改 policy、不新增 accept。
- Stage18A-H 的主要审计入口仍可检索；Stage18I machine family 当前缺失，186/0/0 仅保留为待恢复的历史 supplement result。
- Stage21-A safety certificate compiler 当前为 ready，但 `result_level=Fail`；它是 methodization boundary evidence，不改 Stage10 主表。
- Stage21-B token evidence head 当前为 ready，但 `result_level=Fail`；formal certificate 为 0/0/0，诊断小岛为 3/0/0 且不用于决策；它是 learning-boundary evidence，不改 Stage10 主表。
- Stage21-C clause/veto grammar induction 当前为 ready，但 `result_level=Fail`；calibration union 为 6/0/0，BEVCalib full 为 6/1/11，I2PNet 为 3/4/17；它是 structure-boundary evidence，不改 Stage10 主表。
- Stage21-D evidence utilization inventory 当前为 ready，`result_level=DiagnosticOnly`；它记录 token coverage、missing-token label breakdown、camera/sweep coverage 和 gap priority，不改 Stage10 主表。
- Stage21-E bounded full-res/full-point pilot 当前为 ready，`result_level=NegativeOrMixedDiagnosticSignal`；它记录 2786 行 bounded subset、四种 feature version 的 diagnostic scores 和 top-k curves，不改 Stage10 主表。
- Stage22-A full data-to-downstream contract audit 当前为 ready；它记录 34,149 sample rows、136,596 candidate-bank rows 和 68,298 rank0 downstream packet rows，不生成新外参、不改 Stage10 主表。
- Stage22-B candidate-bank headroom oracle 当前为 ready；primary rank0 bank oracle 为 4,586 beneficial / 0 harmful / 0 no-risk，`oracle_used_for_policy_execution=false`。
- Stage22-C I2PNet top-m label materialization 当前为 ready；I2PNet rank1/top-m 34,149 / 34,149 行 labels 已补齐，rank1 标签为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，BEVCalib+I2PNet top-m bank oracle 为 6,280 beneficial / 0 harmful / 0 no-risk，`oracle_used_for_policy_execution=false`、`policy_changed=false`、`threshold_retuned=false`。
- Stage23-A hard-boundary dataset 当前为 ready；它记录 25,214 个 hard candidate、23,630 个 hard pair、4,897 个 triplet 和 34,149 行 source-disagreement table，不训练 selector、不改 Stage10 主表。
- Stage23-B unified pre-writeback evidence table 当前为 ready；它记录 136,596 行 candidate evidence 和 34,149 行 rank0 relation table，不训练 selector、不改 Stage10 主表。
- Stage23-C rank0 Moat Ranker diagnostic 当前为 ready，但 `result_level=DiagnosticBlockedHeldoutTop500Contaminated`；full top-500 为 500/0/0，held-out top-500 为 77/0/423，不选 threshold、不新增 accept。
- Stage23-C2 held-out no-risk autopsy 当前为 ready，`result_level=NoRiskAutopsyReady`；它定位 423 个 held-out no-risk false-moat rows 的污染来源，不训练 selector、不选 threshold、不新增 accept，Stage23-D 仍暂停。
- Stage23-C3 split-stable no-gain head diagnostic 当前为 ready，`result_level=NoGainHeadDiagnosticMixedStillBlocked`；primary held-out top-500 为 80/1/419，相比 baseline 77/0/423 没有形成 clean prefix，不选 threshold、不新增 accept，Stage23-D 仍暂停。
- Stage23-QA substrate integrity audit 当前为 ready，`result_level=MinorIssuesProceedWithCaveats`；它没有发现 blocking substrate mismatch，但把 C3 validation 降级为 development diagnostic。
- Stage23-C4 legal-feature separability audit 当前为 ready，`result_level=MixedNeedEvidenceAndProtocol`；最佳 held-out clean prefix 为 36，最佳 held-out top-500 contamination 为 408，不选 threshold、不新增 accept，Stage23-D 仍暂停。
- Stage23-L label objective sensitivity audit 当前为 ready，`result_level=ObjectiveMismatchLikely`；Stage23-C held-out top-500 在 safe-nondegrading 下为 500 safe / 0 harmful，benefit rate 为 0.154；C3 held-out top-500 仍有 1 harmful，不选 threshold、不新增 accept，Stage23-D 仍暂停。
- Stage24_0 workspace substrate review 当前为 ready，`result_level=SubstrateReadyForStage24A`；candidate bank、final labels、split、feature leakage、remote sync 和 Stage22/23 critical count reproduction 都无 blocking issue。`recommended_next_stage` 字段为 Stage24-A observability gap audit；RUDA 训练和新增 accept 均未开始。
- Stage24-A observability gap audit 当前为 ready，`result_level=ObservabilityGapConfirmedProceedStage24B`；held-out harmful-vs-safe AUC 为 0.9804，beneficial-vs-no-risk AUC 为 0.6861，safe prefix 为 7,583，beneficial clean prefix 为 0。它确认当前写回前证据的 harmful-risk 可观测性强于 strict utility 可观测性；不训练 RUDA、不选 threshold、不新增 accept。`recommended_next_stage=Stage24-B targeted utility evidence`。
- Stage24-B targeted utility evidence audit 当前为 ready，`result_level=TargetedUtilityEvidenceMixedStillBlocked`；beneficial-vs-no-risk held-out AUC/AP 为 0.6882 / 0.1496，held-out rank0 top-500 为 85 / 10 / 405，Stage23-C2 false moat suppression 为 310 / 423，beneficial clean prefix 为 0。它说明 targeted utility evidence 仍不足以进入 RUDA training。
- Stage24-B2 machine family 当前缺失；历史叙事记录为 `NO_GO_RUDA`、0.7157 / 0.1674、105 / 0 / 395 和 beneficial clean prefix 0，恢复前不得当作当前可机验结果。
- `paper/cvpr2027/main.pdf` 是当前已编译作者稿。
