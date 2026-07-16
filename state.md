# CalibGuard 当前状态

这个文件只记录当前工作区事实、证据边界和已完成审计状态；不记录行动指令、待执行事项或未验证结论。

## AAAI-27 paper route

- P0 route freeze completed on 2026-07-16.
- The active paper type is a critical empirical paper about risk–utility observability in pre-writeback decision making.
- The frozen contribution set is: action-dependent update selection; empirical harmful-risk versus strict-utility observability; finite observed-clean subsets; candidate headroom versus executable utility identification.
- RUDA, new selector design, and open-ended Stage expansion are not part of the active submission route.
- The previously viewed Stage23–24 held-out split is retrospective audit evidence, not an untouched final test set.
- A legacy-complete 68,298-row Stage5 downstream metric trail and manifest were recovered from unreachable Git blobs, mirrored outside WSL, and rebuilt in isolation. The rebuilt BEVCalib labels match all 68,298 surviving Stage23B candidate IDs with zero label mismatch.
- Stage10.19 frozen-policy/transform/provenance artifacts, Stage18I, and Stage24-B2 machine families remain absent. Their controller or diagnostic results remain blocked from final confirmatory wording until restored.
- Final controller wording depends on a development-visible / scene-overlapping / scene-disjoint / unresolved-provenance audit.
- P1 now has a recovered primary effect-label trail for BEVCalib direct 5,229 / 4,334 / 58,735. Frozen accept 332 / 0 / 0 is still reconstructed from the later Stage23B table and is not a reconstruction of the missing Stage10 policy lock.
- The 332 accepted rows span 193 observed scenes; the largest scene contributes 10 rows (3.01%). Candidate-level and scene-event one-sided 95% zero-contamination upper bounds are 0.8983% and 1.5402%, with explicit independence and retrospective-resampling caveats.
- `paper/aaai2027/research_contract.md` and `paper/aaai2027/claim_evidence_map.md` define the current paper boundary.

## 主结果

- 当前主结果是 BEVCalib-natural 上的 frozen CalibGuard-Rule。
- Full 68,298 个候选中，CalibGuard-Rule 接受 332 beneficial / 0 harmful / 0 no-risk。
- Stage 10.8 frozen policy、Stage 10.12 full action table、Stage 10.18 主表和 Stage10.19 final locked audit 保持为主证据锚点。
- Stage10.19 已固定 BEVCalib-natural full 68,298、frozen policy、逐候选 `T_base / T_prop / action / bucket / offline_label / DeltaH` 和 sha256 manifest。
- 直接写回、naive gate、intermediate rule 和放宽策略都会吸入 harmful 或 no-risk。
- 当前证据支持 high-precision / low-recall pre-update risk control，不支持 deployment-grade high-recall online update。
- Stage10.23 已把低召回解释为 full-pool defer-boundary evidence：非 accept 中仍有 4,897 beneficial，但它们在当前 pre-update 特征空间里与 harmful/no-risk 高度混叠，简单 release order 会早期污染。
- Stage10.24 已把 Stage10.23 的边界解释转成真实 nuScenes qualitative case panel：12 个 case units 覆盖 clean accept、risk-conflict harmful defer、secondary-risk no-risk defer 和 missed-beneficial ambiguity pairs；它只做定性说明，不新增 policy、不调阈值、不新增 accept。
- Stage10.25 已完成 paper-facing closure audit：主文、README、claim map、figure inventory 和 Stage10.19-10.24 核心产物口径一致，禁用正向 claim 为 0，LaTeX 临时强制编译通过；Stage10 主线可正式冻结。

## 信息边界

- Stage 6 已冻结：执行时只使用写回前可见证据。
- 执行输入不包含 GT、effect labels、下游检测结果、下游模型内部特征、旧 policy action 或旧 policy probability。
- 离线 effect labels、GT 和下游指标只用于训练后审计、统计和论文评价。
- `T_ref` 只用于离线构造和审计，不进入 policy execution。

## 学习分支状态

- Stage 14/15 SSL 是 representation / quality audit，没有新增 observed-clean accepts。
- Stage 16 严格 complement 为空，只支持 offline protocol smoke。
- Stage 16.2 的 verdict 是 `C_rule_projection_sufficient_statistic`；learned ordering 大多能被规则/utility 投影解释。
- Stage17 constrained level-set acceptance field 的 verdict 是 `not_ready_to_replace_mainline`。
- Stage17 calibrated full audit 为 4 beneficial / 0 harmful / 0 no-risk；uncalibrated top-332 为 135 beneficial / 17 harmful / 180 no-risk。
- Pairwise ranker 在 full audit 上打平 332/0/0，但没有在零污染下严格超过 CalibGuard-Rule。

## 历史证据边界

- Stage 9 v2 / Gain_v2 是冻结失败诊断基线。
- Stage 9 v6 记录非前视语义证据；结论是多相机语义有用，但单独不足以支撑 full 68,298 安全写回。

## Stage18 状态

- Stage18A 是 reviewer-risk closure evidence，不改 policy，不新增 accept。
- Stage18B 是 reviewer-risk reduction evidence，不改 policy，不新增 accept。
- Stage18C 是 generalization blocker audit，不是正向泛化结果。
- Stage18C 中，MV2D 已确认静态外参链路和几何张量变化；detection output sensitivity 与 metric noise floor 没有建立。
- Stage18C 中，I2PNet 的 candidate semantics 与 pose/reprojection compatible subset 审计结果为 blocker；final compatible rows 为 0。
- Stage18D 是 controlled simulated update-selection audit，不修复也不覆盖 Stage18C。
- Stage18D 中，BEVCalib-natural 保持 `claim_level=main` 和 332/0/0。
- Stage18D 中，I2PNet-sim 是 blocker；6,019 rows 中 evidence-ready 只有 8 rows。
- Stage18D 中，GT-perturb-sim 是 `validated_extension`；136,596 paired-direction rows 中 accept 332 beneficial / 0 harmful / 0 no-risk。
- Stage18D 的 simulated accepts 没有合入 Stage10.12 主表。
- Stage18D hard boundary 为 `reference_used_for_policy_execution=false`、`downstream_used_for_policy_execution=false`、`labels_used_for_policy_execution=false`、`policy_changed=false`、`threshold_retuned=false`、`stage18d_accept_merged_into_main_table=false`。
- Stage18D unified I/O contract 显示 `coordinate_formula_logic_contract_passed=true`。
- Stage18D unified I/O contract 同时显示 `fully_flexible_runtime_switch_ready=false`。
- Stage18E 是真实多上游接入 scaffold，不是多上游泛化成功结论。
- Stage18E 中，BEVCalib-natural 是 `G3_frozen_zero_shot` 主锚点，保持 332 beneficial / 0 harmful / 0 no-risk。
- Stage18F 中，I2PNet-natural 已从 val-only adapter 推到 trainval-pool adapter：68,298 行 natural-current manifest contract 通过，覆盖 34,149 个 samples，4,918 行通过几何 compatible subset。
- Stage18F 中，I2PNet-natural 的 full direct-writeback effect-label audit 已由 Stage18H 物化；frozen policy audit 已由 Stage18I 在 rank0 full common-input pool 上物化。Stage18F 自身仍是 materialization stage，不改变 Stage10 主表。
- Stage18E 中，UniCalib-natural 是 `G0_blocker`，blocker 为 official / near-official manifest 未物化。
- Stage18G 中，`target_common_input_pool` 固定为 BEVCalib-natural 完整 trainval 输入 34,149 个 CAM_FRONT/LIDAR_TOP samples，不随第二上游当前覆盖率变化。
- Stage18G 中，BEVCalib-natural 和 I2PNet-natural 都是 `U3_full_common_input_ready`：各覆盖 34,149 / 34,149 个 target samples；UniCalib-natural 是 `U0_blocker`。
- Stage18G 中，I2PNet-natural 的 full upstream pool 来自真实 trainval `T_prop` materialization；不能用 U3 pool ready 直接替代 effect-label audit 或 frozen-policy audit。
- Stage18H 中，I2PNet-natural rank0 direct-writeback effect-label audit 已完成 canonical 34,149 行主池，结果为 2,521 beneficial / 3,848 harmful / 27,780 no-risk。
- Stage18H 中，`ready=true`、`audit_ready=true`、`full_pool_effect_labels_materialized=true`；OpenPCDet-BEVFusion metric-harm 为 34,149 / 34,149 行。
- Stage18H 中，compatible subset 只做诊断：rank0 compatible subset 2,463 行，为 135 beneficial / 140 harmful / 2,188 no-risk；Stage18F native 4,918 compatible rows 只作为参考计数。
- Stage18I 中，I2PNet-natural frozen-policy audit 已完成 canonical 34,149 rank0 full common-input pool。冻结 Stage10 CalibGuard-Rule 只把 `R0_safe_accept` 计为 accepted，结果为 186 beneficial / 0 harmful / 0 no-risk，missing label 为 0。
- Stage18I 中，direct-writeback label baseline 仍是 Stage18H 的 2,521 beneficial / 3,848 harmful / 27,780 no-risk；这说明直接写回污染严重，但 frozen policy 可以筛出一个 supplement-level clean subset。
- Stage18I 中，compatible subset 只做诊断：Stage18H rank0 compatible subset 2,463 行，为 135 beneficial / 140 harmful / 2,188 no-risk，frozen policy accept 5 行且全部 beneficial；Stage18F native 4,918 compatible rows 只作为参考计数。
- Stage18E/F/G/H/I 不改 policy、不重调阈值、不改 Stage10.12 主表；Stage18H 不执行 frozen CalibGuard policy，Stage18I 执行 frozen policy 但不把结果合入 Stage10 主表。

## Stage20 状态

- Stage20-A 已把 MV2D 保持为 downstream-2 blocker：输入契约通过，但 official runtime 未完成三条件 inference，detection output sensitivity 与 repeat noise floor 仍未建立。
- Stage20-B 已完成 downstream D0-D5 readiness ladder。MV2D 为 `D1_geometry_compatible_runtime_output_blocker`，PointPainting-style 为 `D1_feature_contract_only`。
- BEVDepth/BEVDet 和 BEVFormer 当前是 `D0_asset_blocker`；MIT-BEVFusion implementation-2 是 `D0_runtime_dependency_blocker`。
- Stage20-B 的兼容旧字段仍是 `best_level=B1_contract_only`，但 paper-facing 读法看 `best_downstream_ladder_level=D1_geometry_compatible_runtime_output_blocker`。
- Stage20-B 没有建立 D2：`prediction_boxes_materialized=false`、`output_shift_exceeds_repeat_noise=false`、`d2_ready=false`，D3-D5 也均为 false。
- Stage20-C0 已完成 PointPainting detector-consumer check。当前 `ready=false`、`downstream_ladder_level=D1_plus_consumer_blocker`、`stop_reason=real_detector_consumer_not_materialized`。
- Stage20-C0 确认本地没有训练好的 PointPainting checkpoint，也没有 nuScenes painted-feature detector config；BEVFusion loader hook 和 OpenPCDet ONCE helper 不能算真实 detector consumer。
- Stage20-B/C0 不改 policy、不调 threshold、不改 Stage10 主表、不改 Stage18I supplement evidence、不训练模型、不生成 effect labels、不使用 toy boxes。

## Stage21 状态

- Stage21-A safety certificate compiler 已完成，stage 为 `stage21a_safety_certificate_compiler`，当前 `result_level=Fail`。
- Stage21-A 只使用写回前 primitive 做 certificate compilation；禁用字段包括 offline label、`DeltaH`、旧 action/bucket/decision/gate-pass 和旧 policy 输出。离线 label 只用于 calibration constraints 和 audit counts，不进入 policy execution。
- Stage21-A scene split 固定为 seed `20260701`，60% calibration / 20% validation / 20% held-out by scene，且 `scene_split_overlap=false`。
- Stage21-A 当前编译证书 accepted 为 0 beneficial / 0 harmful / 0 no-risk；held-out 和 I2PNet-natural audit 也都是 0 / 0 / 0。它没有恢复满足 calibration clean 且 `min_accept>=20` 的非平凡 clean accept region。
- Stage21-A 边界固定为 `policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_compilation=false`。它不替代 frozen CalibGuard-Rule，也不合入 Stage10 主表。
- Stage21-B token evidence head 已完成，stage 为 `stage21b_token_evidence_head`，当前 `result_level=Fail`。
- Stage21-B 复用 dense token-set 和 candidate-level multicam/missing/risk 辅助证据，训练 `E_pos / E_risk / E_missing / E_conflict / E_secondary` 五个 evidence heads；labels 和 bucket 只用于 calibration-scene weak supervision，不进入 policy execution。
- Stage21-B threshold 只从 calibration scenes 选择；validation、held-out、full BEVCalib 和 I2PNet-natural 都是 audit-only。当前没有找到非平凡 calibration-clean certificate，BEVCalib full、held-out 和 I2PNet-natural formal accepted 都是 0 beneficial / 0 harmful / 0 no-risk；诊断上只存在 3 beneficial / 0 harmful / 0 no-risk 的 calibration-clean 小岛，低于 `min_accept=20`，不作为执行证书。
- Stage21-B 覆盖边界：BEVCalib policy rows 为 68,298，其中 token rows available 为 64,850；I2PNet-natural policy rows 为 34,149，其中 token rows available 为 32,430。缺 token rows 显式按 `E_missing=1.0` defer。
- Stage21-B 边界固定为 `policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_training=false`、`full_pool_used_for_threshold_selection=false`、`i2pnet_used_for_training=false`。它不替代 frozen CalibGuard-Rule，也不合入 Stage10 主表。
- Stage21-C clause/veto grammar induction 已完成，stage 为 `stage21c_clause_veto_induction`，当前 `result_level=Fail`。
- Stage21-C 复用 Stage21-A primitive library，只在 calibration scenes 上搜索 positive-island conjunction 和 local veto clauses；Stage21-B learned scores 只作为诊断参照，不进入 execution feature 或 threshold selection。
- Stage21-C 当前能在 calibration 上组成 3 个 clean islands，union 为 6 beneficial / 0 harmful / 0 no-risk；但 held-out 为 0 beneficial / 1 harmful / 10 no-risk，BEVCalib full 为 6 beneficial / 1 harmful / 11 no-risk，I2PNet-natural 为 3 beneficial / 4 harmful / 17 no-risk。
- Stage21-C 边界固定为 `policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_threshold_selection=false`、`i2pnet_used_for_threshold_selection=false`。它不替代 frozen CalibGuard-Rule，也不合入 Stage10 主表。
- Stage21-D evidence utilization inventory 已完成，stage 为 `stage21d_evidence_utilization_inventory`，当前 `result_level=DiagnosticOnly`。
- Stage21-D 只盘点证据利用率和 gap priority，不执行 full-res/raw-point pilot，不执行 candidate top-m selection，不建立第二下游 D2 output sensitivity。
- Stage21-D 当前确认 Stage10 主锚点保持 68,298 rows 上 332 beneficial / 0 harmful / 0 no-risk；`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。
- Stage21-D 覆盖事实：BEVCalib token rows 为 64,850 / 68,298，missing token rows 为 3,448；I2PNet-natural token rows 为 32,430 / 34,149，missing token rows 为 1,719。
- Stage21-D missing-token label breakdown 显示 BEVCalib missing token rows 中 280 beneficial、254 harmful、2,914 no-risk；I2PNet-natural missing token rows 中 123 beneficial、201 harmful、1,395 no-risk。二者 join missing rows 均为 0。
- Stage21-D camera/sweep coverage 把 CAM_FRONT dense token 和 five non-front semantic cache 分开：BEVCalib non-front cache 为 341,490 camera rows，其中 332,990 为 10-sweep rows、8,500 为 1-sweep fallback rows；I2PNet non-front cache 为 170,745 camera rows，其中 166,495 为 10-sweep rows、4,250 为 1-sweep fallback rows。
- Stage21-E bounded full-res/full-point pilot 已完成，stage 为 `stage21e_bounded_fullres_fullpoint_pilot`，当前 `result_level=NegativeOrMixedDiagnosticSignal`。
- Stage21-E 固定 2786 行 near-boundary subset：BEVCalib-natural 2319 行、I2PNet-natural 467 行；标签分布为 1113 beneficial、821 harmful、852 no-risk。subset 包含 332 accepted anchor、500 missed beneficial、nearest harmful/no-risk 各 500、Stage21-C pollution、1-sweep fallback 和 token-missing strata。
- Stage21-E 比较 `current`、`full_res_image`、`full_point`、`full_res+full_point` 四个 feature versions，并同时输出 label-blind heuristic 与 calibration-only ranker。ranker 只用 BEVCalib calibration rows 训练，validation 选参，held-out 和 I2PNet-natural 只作 audit。
- Stage21-E 当前读数是 mixed/negative：held-out 上 full_res+full_point 在部分 top-k 中降低 contamination，但 I2PNet supplement 上污染没有推迟，ranker top-100 held-out 还出现 contamination 增加。因此它不能支持 Stage22 risk-moat expansion，也不能支持新增 accept。
- Stage21-E 边界固定为 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`i2pnet_used_for_training=false`、`heldout_used_for_training=false`。它不替代 frozen CalibGuard-Rule，也不合入 Stage10 主表。

## Stage22 状态

- Stage22-A full data-to-downstream contract audit 已完成，stage 为 `stage22a_full_data_to_downstream_contract_audit`，当前 `ready=true`。
- Stage22-A 固定 34,149 个 common-input samples，登记 BEVCalib-natural 和 I2PNet-natural 的 136,596 个已有 native candidates，其中 rank0 candidate rows 为 68,298。
- Stage22-A downstream packet contract 确认 68,298 个 rank0 packet row 可生成；`T_downstream_if_accept_source=selected T_prop`，`T_downstream_if_defer_source=T_base`，不生成新 `T`。
- Stage22-A 边界固定为 `generated_new_extrinsics=false`、`policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`downstream_used_for_policy_execution=false`。
- Stage22-A label availability 在 Stage22-C 前显示：BEVCalib rank0 为 2,609 beneficial / 2,167 harmful / 29,373 no-risk，BEVCalib rank1 为 2,620 / 2,167 / 29,362，I2PNet rank0 为 2,521 / 3,848 / 27,780；I2PNet rank1 的 34,149 行当时缺 label。
- Stage22-B candidate-bank headroom oracle 已完成，stage 为 `stage22b_candidate_bank_headroom_oracle`，当前 `ready=true`。
- Stage22-B 是 offline-label upper-bound audit：`oracle_uses_offline_labels=true`、`oracle_used_for_policy_execution=false`、`generated_new_extrinsics=false`、`stage10_main_table_unchanged=true`。
- Stage22-B 方法表显示：BEVCalib native direct writeback 为 5,229 / 4,334 / 58,735；BEVCalib rank0 direct writeback 为 2,609 / 2,167 / 29,373；I2PNet rank0 direct writeback 为 2,521 / 3,848 / 27,780；BEVCalib+I2PNet rank0 direct writeback 为 5,130 / 6,015 / 57,153。
- Stage22-B oracle 上限为：BEVCalib native top-m oracle 4,400 / 0 / 0，BEVCalib rank0 oracle 2,609 / 0 / 0，I2PNet rank0 oracle 2,521 / 0 / 0，BEVCalib+I2PNet rank0 bank oracle 4,586 / 0 / 0。
- Stage22-B 当前判定为 `headroom_verdict=strong_headroom_stage22c_first`：rank0 bank 有强 headroom，但它只是 Stage22-C 前的 offline oracle，不是可执行 selector。
- Stage22-C I2PNet top-m label materialization 已完成，stage 为 `stage22c_i2pnet_topm_label_materialization`，当前 `ready=true`、`audit_ready=true`。
- Stage22-C 已补齐 I2PNet rank1/top-m 34,149 / 34,149 行 metric-harm 和 effect labels；rank1 labels 为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，I2PNet top-m label table 为 68,298 rows，label missing 为 0。
- Stage22-C oracle 上限为：I2PNet native top-m oracle 2,907 / 0 / 0，BEVCalib+I2PNet top-m bank oracle 6,280 / 0 / 0，比 rank0 bank oracle 多 1,694 个 beneficial。
- Stage22-C 边界固定为 `labels_used_for_policy_execution=false`、`oracle_used_for_policy_execution=false`、`policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`、`generated_new_extrinsics=false`。它只能写成 offline label-aware headroom，不是 CalibGuard-v2。

## Stage23 状态

- Stage23-A hard-boundary dataset 已完成，stage 为 `stage23a_hard_boundary_dataset`，当前 `ready=true`、`result_level=DatasetReadyNoPolicy`。
- Stage23-A 只读 Stage10.23、Stage21-C、Stage21-E 和 Stage22-A/B/C 的既有产物，把 missed beneficial、nearest harmful/no-risk、Stage21-C pollution、Stage21-E near-boundary subset、candidate-bank disagreement 和 evidence-missing strata 整理成训练/审计材料。
- Stage23-A 当前产物包含 25,214 个 hard candidate、23,630 个 hard pair、4,897 个 triplet、34,149 行 rank0 source-disagreement table 和 19 组 evidence-missing composition。
- Stage23-A 的 rank0 source disagreement 显示：BEVCalib beneficial / I2PNet unsafe 为 2,065 个 samples，I2PNet beneficial / BEVCalib unsafe 为 1,977 个 samples，双源都 beneficial 为 544 个 samples。这个结果解释了 Stage22-B 的 4,586/0/0 oracle headroom 来自 source agreement 和 source switching 的组合。
- Stage23-A 不训练 selector、不选择 threshold、不新增 accept、不生成新外参、不重跑下游；offline labels 只作为训练/审计 target，不进入 policy execution。
- Stage23-B unified pre-writeback evidence table 已完成，stage 为 `stage23b_unified_prewriteback_evidence_table`，当前 `ready=true`、`result_level=EvidenceTableReadyNoPolicy`。
- Stage23-B 把 Stage22-A 的 136,596 个 candidate-bank rows 与 Stage10/Stage18I policy evidence、Stage21-B token manifest 和 Stage23-A source relation 对齐，得到 136,596 行 evidence table、34,149 行 rank0 relation table 和 19 组 feature-availability composition。
- Stage23-B 当前 policy table available rows 为 102,447，token available rows 为 97,280；Stage22-C 已补齐 I2PNet rank1/top-m labels，但 Stage23-B 本身仍不执行 selector、不选 threshold。
- Stage23-B 不训练 selector、不选择 threshold、不新增 accept、不生成新外参、不重跑下游；offline labels、DeltaH、旧 policy action 和 label-based source relation category 只作为 training/audit 字段，execution feature columns 不包含 forbidden leakage keys。
- Stage23-C rank0 Tri-safe Moat Ranker diagnostic 已完成，stage 为 `stage23c_rank0_moat_ranker_diagnostic`，当前 `ready=true`、`result_level=DiagnosticBlockedHeldoutTop500Contaminated`。
- Stage23-C 只在 BEVCalib/I2PNet rank0 完整标签池上训练和审计 score：68,298 个 rank0 candidate rows、34,149 个 source-arbitration samples。它不生成新外参、不重跑下游、不改 Stage10 主表、不选择 execution threshold、不新增 accept。
- Stage23-C 的积极信号是：source-arbitration full top-500 为 500 beneficial / 0 harmful / 0 no-risk，calibration-only diagnostic threshold 在 full arbitration table 上为 2,252 / 0 / 0；hard-pair 排序中 source-disagreement beneficial-vs-unsafe 的 pairwise accuracy 为 0.879。
- Stage23-C 的 blocker 是 held-out no-risk 污染：held-out source-arbitration top-500 为 77 beneficial / 0 harmful / 423 no-risk，validation top-500 为 92 / 2 / 406。这个结果不能进入 Stage23-D threshold selection，也不能写成 CalibGuard-v2 可执行。
- Stage23-C 中 token/dense missing rows 被 uncertainty 压制，top-500 arbitration 中 token_missing 和 dense_token_missing 都为 0；但这没有解决 no-risk 泛化问题。
- Stage23-C2 held-out no-risk contamination autopsy 已完成，stage 为 `stage23c2_no_risk_contamination_autopsy`，当前 `ready=true`、`result_level=NoRiskAutopsyReady`。
- Stage23-C2 只解剖 held-out source-arbitration top-500 中的 423 个 no-risk rows；它不训练新模型、不选择 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。
- Stage23-C2 的主要定位是：held-out no-risk 假高分来自 split 内相对排序污染、positive evidence 与 beneficial 高度重合、完整证据缺少语义区分力，以及 hazard/no-risk 头没有给足惩罚。计数上，`hazard_score_too_low` 为 423/423，`split_distribution_shift` 为 423/423，`positive_evidence_high_but_no_actual_gain` 为 395/423，`evidence_complete_but_semantically_uninformative` 为 392/423，`counterpart_relation_misleading` 为 341/423。
- Stage23-C2 没有显示 uncertainty 本身是主因：`uncertainty_score_too_low` 为 0/423；也没有显示 source-switch 错源是唯一主因：`source_arbitration_chose_wrong_source` 为 21/423。C3 方向记录为 split-stable calibration plus no-gain/evidence-informativeness head，而不是直接进入 Stage23-D。
- Stage23-C3 split-stable no-gain / evidence-informativeness head diagnostic 已完成，stage 为 `stage23c3_split_stable_no_gain_head_diagnostic`，当前 `ready=true`、`result_level=NoGainHeadDiagnosticMixedStillBlocked`。
- Stage23-C3 训练 benefit、harmful-risk、no-gain、evidence-informativeness 和 split-instability 诊断头；labels 只用于 training / calibration / audit，held-out labels 只用于 audit。它不选择 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。
- Stage23-C3 primary held-out top-500 为 80 beneficial / 1 harmful / 419 no-risk；相对 Stage23-C baseline 的 77 / 0 / 423，只减少 4 个 no-risk、增加 1 个 harmful，held-out clean prefix delta 为 0。这个结果说明当前 no-gain head 只能轻微改变排序，不能形成 split-stable clean prefix，Stage23-D 继续暂停。
- Stage23-QA substrate integrity audit 已完成，stage 为 `stage23qa_substrate_integrity_audit`，当前 `ready=true`、`result_level=MinorIssuesProceedWithCaveats`。
- Stage23-QA 不训练模型、不选择 threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游，也没有进入 Stage23-C4 或 Stage23-D。
- Stage23-QA 当前 blocking issue 为 0，warning 为 3。candidate alignment、source-arbitration reconstruction、label consistency、dtype/bool/numeric parsing、top-k reproduction、counterpart relation 和 policy evidence merge 均无 blocking mismatch。它复现了 Stage23-C full top-500 500/0/0、held-out top-500 77/0/423、validation top-500 92/2/406、C2 held-out no-risk 423 行，以及 C3 primary held-out top-500 80/1/419 和 clean-prefix delta 0。
- Stage23-QA 的 caveat 是协议边界：Stage23-C3 使用 calibration + validation labels 训练诊断头，因此 C3 validation 读数不能作为 pure validation audit，只能写 development diagnostic；held-out 仍保持 audit-only。Stage23-QA 只允许带 caveat 进入 C4，不证明 representation bottleneck。
- Stage23-C4 legal-feature separability / representation bottleneck audit 已完成，stage 为 `stage23c4_legal_feature_separability_audit`，当前 `ready=true`、`result_level=MixedNeedEvidenceAndProtocol`。
- Stage23-C4 把 calibration + validation 合成 development 来拟合诊断 probe，held-out 只用于 audit。它不训练 executable selector、不选择 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游，也没有进入 Stage23-D。
- Stage23-C4 当前关键读数是：最佳 held-out clean prefix 为 36，最佳 held-out top-500 contamination 为 408；Stage23-C 的 423 个 held-out false-moat no-risk 中，C3 压下 32 个、保留 391 个，并换入 28 个新的 no-risk 和 1 个 harmful。这个结果说明 current legal features 有局部 signal，但不足以直接 threshold；当前分叉口径是 Stage23-C5 targeted verifier plus Stage24-A targeted evidence enrichment。
- Stage23-L label objective sensitivity audit 已完成，stage 为 `stage23l_label_objective_sensitivity`，当前 `ready=true`、`result_level=ObjectiveMismatchLikely`。
- Stage23-L 只重新统计已有结果的评价目标，不训练 selector、不选择 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游，也没有进入 Stage23-D。
- Stage23-L 确认 no-risk 在标签语义上对应 `DeltaH` 近 0、`optimal_action=indifferent`，不是 harmful；但在 strict-benefit 主目标下 no-risk 仍是无收益污染，不能写成 beneficial。
- Stage23-L 当前关键读数是：Stage23-C held-out top-500 在 strict-benefit 下为 77 beneficial / 0 harmful / 423 no-risk，strict contamination rate 为 0.846；在 safe-nondegrading 下为 500 safe / 0 harmful，benefit rate 为 0.154，safe prefix 为 603。Stage23-C3 primary held-out top-500 为 80 / 1 / 419，safe prefix 为 441，因此 C3 不能写成更安全的 controller。
- Stage23-L 的当前解释是 `ObjectiveMismatchLikely`：Stage23-C 的失败有目标定义成分，主要是安全不变坏和收益筛选被混在一起；但 C3 的 1 个 harmful 说明 harmful-risk veto 仍必须作为第一层。Stage23-L report 记录的 route mapping 是 Stage23-M two-objective controller audit，而不是 Stage23-D threshold selection。

## Stage24 状态

- Stage24_0 workspace substrate review 已完成，stage 为 `stage24_0_workspace_substrate_review`，当前 `ready=true`、`result_level=SubstrateReadyForStage24A`。
- Stage24_0 只做 RUDA / CalibGuard-v2 前的底座审计：不训练模型、不选择 threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。
- Stage24_0 当前确认 candidate bank 为 136,596 行、34,149 个 sample；Stage22-C 后最终 top-m label missing 为 0；sample / candidate / scene split overlap 均为 0；execution feature leakage 为 0；review-critical Stage22-C / Stage23 files 的 remote sync gap 为 0。
- Stage24_0 复现的关键读数包括：Stage22-C top-m bank oracle 6,280 / 0 / 0，Stage23-C held-out top-500 77 / 0 / 423，Stage23-C3 held-out top-500 80 / 1 / 419，Stage23-C4 best held-out clean prefix 36，Stage23-L safe-nondegrading Stage23-C held-out top-500 500 safe / 0 harmful。
- Stage24_0 只允许进入 Stage24-A observability gap audit。它不证明 RUDA selector 已经可执行，也不把 6,280/0/0 oracle 转成 policy。
- Stage24-A observability gap audit 已完成，stage 为 `stage24a_observability_gap_audit`，当前 `ready=true`、`result_level=ObservabilityGapConfirmedProceedStage24B`。
- Stage24-A 只做可观测性诊断：可以训练 calibration-only diagnostic probes 来度量 separability，但不训练 RUDA、不选择 execution threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement。
- Stage24-A 已复现 Stage22-C top-m oracle 6,280 / 0 / 0、Stage23-C full top-500 500 / 0 / 0、Stage23-C held-out top-500 77 / 0 / 423、Stage23-C3 held-out top-500 80 / 1 / 419、Stage23-C4 clean prefix 36 和 Stage23-L safe prefix 603。
- Stage24-A 当前关键读数是：held-out harmful-vs-safe AUC 0.9804、AP 0.9180；beneficial-vs-no-risk AUC 0.6861、AP 0.1457；low-harmful ordering 的 held-out safe prefix 为 7,583，而 strict utility ordering 的 beneficial clean prefix 为 0。
- Stage24-A 的当前解释是：写回前证据更容易观察 harmful-risk，true beneficial utility 更难和 no-risk 区分；Stage23-C 的 held-out false moat 主要来自 no-risk，而不是 harmful 泄漏。`recommended_next_stage=Stage24-B targeted utility evidence`，仍不能启动 RUDA selector。
- Stage24-B targeted utility evidence audit 已完成，stage 为 `stage24b_targeted_utility_evidence_audit`，当前 `ready=true`、`result_level=TargetedUtilityEvidenceMixedStillBlocked`。
- Stage24-B 只把现有写回前证据整理成 support realization delta、no-op proxy、temporal utility persistence、multi-camera causal agreement、risk-utility spatial coupling 和 source/rank contrast 六类 targeted utility evidence；不训练 RUDA、不选择 execution threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement。
- Stage24-B 当前关键读数是：beneficial-vs-no-risk held-out AUC/AP 从 Stage24-A 的 0.6861 / 0.1457 小幅到 0.6882 / 0.1496；Stage23-C2 的 423 个 no-risk false moat 在 held-out rank0 top-500 中压下 310 个，suppression rate 为 0.7329；但 held-out rank0 top-500 仍为 85 beneficial / 10 harmful / 405 no-risk，beneficial clean prefix 仍为 0。
- Stage24-B 的当前解释是：targeted utility evidence 有一点诊断信号，也能压下一部分旧 false moat，但没有形成 zero-harmful、strict-benefit clean prefix；`recommended_next_stage=redesign utility realization evidence before RUDA training`，仍不能启动 RUDA selector。
- Stage24-B2 historical audit is recorded as `UtilityRealizationRedesignNoGoRUDABlocked / NO_GO_RUDA`, but its machine family is absent from the current checkout and is excluded from final quantitative claims until restored.
- Stage24-B2 先审计 Stage24-B source/rank contrast 产物，当前文件存在且非空，行数为 34,149，`repair_needed=false`；B2 的合法 source/rank margin 不使用 oracle source/rank，也不使用 offline labels 执行 policy。
- Stage24-B2 当前关键读数是：counterfactual support delta 覆盖 136,596 个候选，其中 dense-summary rows 为 97,280，aggregate-proxy rows 为 39,316；temporal neighbor persistence 覆盖 136,596 行。beneficial-vs-no-risk held-out AUC/AP 为 0.7157 / 0.1674，harmful-vs-safe held-out AUC/AP 为 0.9808 / 0.9201。
- Stage24-B2 safety-filtered held-out rank0 top-500 为 105 beneficial / 0 harmful / 395 no-risk，benefit rate 为 0.210，是 Stage23-C 0.154 的 1.36 倍；beneficial clean prefix 仍为 0，Stage23-C2 false moat 仍有 72 个留在 top-500。
- Stage24-B2 的当前解释是：safety-first utility ordering 可以消掉 held-out rank0 top-500 harmful，并把 utility AUC 推过 0.70，但还没有达到 0.75+、2x benefit rate 或超过 Stage23-C4 clean prefix 36 的硬门槛；因此 RUDA training 继续封住，不新增 accept，不改 Stage10 或 Stage18I。

## 论文口径

- 可写事实：pre-update risk control。
- 可写事实：332 beneficial / 0 harmful / 0 no-risk observed-clean subset。
- 可写事实：final locked audit fixes the full 68,298 BEVCalib-natural pool, frozen policy, per-candidate audit rows, and sha256 manifest。
- 可写事实：direct writeback and relaxed baselines are contaminated。
- 可写事实：within the current finite audited family, the rule is non-dominated in the observed safety regime。
- 可写事实：low recall is consistent with observable ambiguity in the current pre-update evidence space; Stage10.23 reports bucket composition, nearest-neighbor ambiguity, and promotion-contamination curves without changing the frozen policy。
- 可写事实：Stage10.24 qualitatively illustrates the Stage10.23 boundary with audited real cases; offline labels are displayed only for audit and are not policy inputs。
- 可写事实：learning and generalization branches are bounded or blocked under current evidence。
- 可写事实：Stage18C is a blocker audit with `generalization_claim_level=blocker`。
- 可写事实：Stage18D is controlled simulated update-selection extension evidence, not a main-table replacement。
- 可写事实：Stage18F materializes I2PNet-natural as a trainval-pool G1 adapter-compatible second upstream; Stage18H/I separately materialize direct labels and frozen-policy supplement evidence。
- 可写事实：Stage18G fixes the universal upstream target pool at 34,149 samples; I2PNet-natural now reaches U3 full common-input readiness for the BEVCalib-I2PNet pairwise pool。
- 可写事实：Stage18H materializes a full I2PNet-natural direct-writeback effect-label audit on 34,149 / 34,149 rank0 common-input rows, with 2,521 beneficial / 3,848 harmful / 27,780 no-risk; this is direct-writeback risk evidence。
- 可写事实：Stage18I materializes a frozen Stage10 CalibGuard-Rule audit on the same 34,149-row I2PNet-natural rank0 common-input pool; `R0_safe_accept` contains 186 beneficial / 0 harmful / 0 no-risk, with `policy_changed=false`, `threshold_retuned=false`, and Stage18H labels used only for audit。
- 可写事实：Stage20-B/C0 screened camera-sensitive downstream readiness through a D0-D5 ladder and localized blockers. MV2D and PointPainting-style reached only D1 contract evidence; no candidate reached D2 output-sensitive or D3-D5 transfer readiness。
- 可写事实：Stage21-A attempted constrained safety certificate compilation from pre-update primitives; current result is Fail, with compiled certificate accepted 0 beneficial / 0 harmful / 0 no-risk and `full_pool_used_for_compilation=false`。
- 可写事实：Stage21-B attempted token-level evidence learning plus a calibration-only safety certificate; current result is Fail, with formal token certificate accepted 0 beneficial / 0 harmful / 0 no-risk, a diagnostic subthreshold clean island of only 3 beneficial / 0 harmful / 0 no-risk, and `full_pool_used_for_threshold_selection=false`。
- 可写事实：Stage21-C attempted positive-island plus local-veto grammar induction from pre-update primitives; current result is Fail, with calibration-clean union 6/0/0 but BEVCalib full 6/1/11 and I2PNet-natural 3/4/17, and `full_pool_used_for_threshold_selection=false`。
- 可写事实：Stage21-D materializes a diagnostic evidence-utilization inventory: Stage10 main table remains 332/0/0, token coverage gaps are quantified, CAM_FRONT dense tokens are separated from five non-front camera cache rows, and the priority table stays non-executing。
- 可写事实：Stage21-E materializes a bounded full-res/full-point diagnostic pilot on 2786 near-boundary rows; current result is `NegativeOrMixedDiagnosticSignal`, with local held-out top-k gains but no stable I2PNet supplement pollution delay。
- 可写事实：Stage22-A/B materialize the data-to-downstream contract and rank0 candidate-bank headroom oracle without policy mutation; Stage22-C has since completed all 34,149 I2PNet rank1/top-m labels and reports the 6,280 / 0 / 0 top-m oracle upper bound。
- 可写事实：Stage23-C audits a rank0 Tri-safe Moat Ranker score: full top-500 is 500/0/0, but held-out top-500 is 77/0/423, so the score is diagnostic-only and not threshold-ready。
- 可写事实：Stage23-C2 localizes the Stage23-C held-out no-risk false-moat contamination. It reports 423/423 held-out top-500 no-risk rows with low hazard penalties relative to calibration unsafe rows, split-local score shift, and evidence-complete but weakly discriminative positive support; it does not define an executable selector。
- 可写事实：Stage23-C3 trains diagnostic no-gain / evidence-informativeness heads, but the primary held-out top-500 remains contaminated at 80 / 1 / 419 and does not improve the held-out clean prefix, so Stage23-D is still not ready。
- 可写事实：Stage23-QA audits the Stage23-A/B/C/C2/C3 substrate before C4. It finds no blocking candidate/label/source/score/top-k/counterpart/policy-merge mismatch and reproduces the critical C/C2/C3 counts, but records C3 validation metrics as development diagnostics because validation labels were used in C3 diagnostic-head training。
- 可写事实：Stage23-C4 audits legal-feature separability after QA. It finds mixed evidence: the best held-out clean prefix is 36 and the best held-out top-500 still has 408 contaminated rows; the current route boundary is targeted verifier design plus targeted evidence enrichment rather than Stage23-D threshold selection。
- 可写事实：Stage23-L audits label-objective sensitivity. It shows no-risk is not harmful by label semantics, but also not beneficial. Stage23-C held-out top-500 is safe-clean under safe-nondegrading with 0 harmful and benefit rate 0.154, while C3 introduces 1 harmful and therefore does not become a safer controller。
- 可写事实：Stage24_0 audits the workspace substrate before RUDA work. It confirms candidate alignment, final top-m labels, split integrity, feature-leakage boundary, remote sync and Stage22/23 critical count reproduction, with `result_level=SubstrateReadyForStage24A`。
- 可写事实：Stage24-A audits the observability gap in pre-writeback evidence. It finds held-out harmful-vs-safe AUC 0.9804 versus beneficial-vs-no-risk AUC 0.6861, with safe prefix 7,583 but beneficial clean prefix 0, supporting a risk-utility observability gap rather than an executable selector。
- 可写事实：Stage24-B audits targeted utility-realization evidence. It slightly improves beneficial-vs-no-risk held-out AUC/AP to 0.6882 / 0.1496 and suppresses 310 / 423 Stage23-C2 false-moat no-risk rows from held-out rank0 top-500, but the diagnostic top-500 still has 85 beneficial / 10 harmful / 405 no-risk and clean prefix 0, so RUDA remains blocked。
- 待恢复事实：历史记录把 Stage24-B2 写成 `NO_GO_RUDA`，读数为 0.7157 / 0.1674、105 / 0 / 395 和 clean prefix 0；当前 machine family 缺失，因此不能作为 AAAI 最终量化证据。
- 无证据支撑：部署级高召回在线更新。
- 无证据支撑：完整跨候选源或跨检测器泛化已成立。
- 无证据支撑：替代第二下游 detection output sensitivity 已建立。
- 无证据支撑：Stage17、SSL 或 pairwise ranker 已经替代 CalibGuard-Rule。
- 无证据支撑：Stage21-A 已经把 frozen rule 成功自动编译成可替代主方法的 certificate。
- 无证据支撑：Stage21-B 已经学习出可替代 frozen rule 的 token-level certificate。
- 无证据支撑：Stage21-C 已经用 clause/veto grammar induction 恢复出可替代 frozen rule 的 clean certificate。
- 无证据支撑：Stage21-D 已经执行 full-res/raw-point pilot、candidate top-m selection 或第二下游 D2 output-sensitivity audit。
- 无证据支撑：Stage21-E 已经证明 full-res/full-point 可以稳定推迟污染、支持 Stage22 risk-moat expansion 或新增 accept。
- 无证据支撑：Stage22-B/C oracle 是可执行 policy、Stage22-A/B/C 已经训练 CalibGuard-v2、4,586/0/0 或 6,280/0/0 已经可以合入 Stage10 主表，或 I2PNet top-m labels 可以用于 policy execution。
- 无证据支撑：Stage23-C 已经形成可执行 selector、已经选择 threshold、已经新增 accept，或可以进入 Stage23-D。
- 无证据支撑：Stage23-C2 已经修复 Stage23-C、已经训练 no-risk veto head、已经选择 split-stable threshold，或已经允许进入 Stage23-D。
- 无证据支撑：Stage23-C3 已经修复 no-risk false moat、已经得到 split-stable clean prefix、已经选择 policy threshold、已经新增 accept，或已经允许进入 Stage23-D。
- 无证据支撑：Stage23-QA 改进了方法、增加了 accept、证明了 representation bottleneck，或可以替代 Stage23-C4。
- 无证据支撑：Stage23-C4 已经训练出 executable selector、已经选择 policy threshold、已经新增 accept、已经允许 Stage23-D，或已经证明只靠当前 legal feature space 就能形成稳定 clean prefix。
- 无证据支撑：Stage23-L 已经改变评价标签、把 no-risk 变成 beneficial、修改任何现有 policy/threshold/accept，或允许 Stage23-D。
- 无证据支撑：Stage24_0 已经训练 RUDA、选择执行 threshold、新增 accept、替代 Stage10 frozen rule，或允许跳过 Stage24-A/24-B。
- 无证据支撑：Stage24-A 已经训练 RUDA、选择 execution threshold、新增 accept、替代 Stage10 frozen rule、把 Stage22-C oracle 转成 policy，或证明 deployment-grade utility recovery。
- 无证据支撑：Stage24-B 已经训练 RUDA、形成 executable selector、选择 execution threshold、新增 accept、解决 beneficial-vs-no-risk 可分性，或允许进入 RUDA training。
- 无证据支撑：Stage24-B2 已经训练 RUDA、形成 executable selector、选择 execution threshold、新增 accept、证明 strict-benefit selector 可执行、把 no-risk 写成 beneficial，或允许进入 RUDA training。
- 无证据支撑：真实风险严格为 0。

## 已验证状态

- `outputs/workspace_consistency_audit.json` 当前为 `ready=false`；它准确记录了 Stage10.19、Stage18I 和 Stage24-B2 canonical families 在当前 checkout 中缺失。恢复并重跑前不能沿用旧 pass。
- `outputs/mathematical_claim_contract_audit.json` 当前为 ready。
- `outputs/reproduction_gate_readiness.json` 当前为 ready。
- `outputs/stage10_19_final_locked_full_audit_report.json` 当前缺失；332 beneficial / 0 harmful / 0 no-risk 仍是历史冻结主结果，但当前 checkout 尚不能从 primary locked family 独立复验。
- `outputs/stage10_23_defer_boundary_report.json` 当前为 ready，主结论为 `defer_boundary_supported_by_observable_ambiguity`，且 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`。
- `outputs/stage10_24_qualitative_case_manifest.json` 当前为 ready，包含 12 个 case units、18 个展示候选，且 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。
- `outputs/stage10_25_paper_facing_closure_report.json` 当前为 ready，且 `main_result_consistent=true`、`forbidden_claims_found=0`、`stage10_24_qualitative_only=true`、`stage18_not_merged_into_main_table=true`、`latex_compile_passed=true`。
- `outputs/stage18e_multi_upstream_generalization_report.json` 当前为 ready，且 `real_multi_upstream_generalization_ready=false`。
- `outputs/stage18f_i2pnet_natural_transfer_report.json` 当前为 ready，且 `generalization_level=G1_adapter_compatible`。
- `outputs/stage18g_universal_common_input_protocol_report.json` 当前为 ready，且 `target_common_input_pool=34149`、`full_common_input_comparison_ready=true`。
- `outputs/stage18h_i2pnet_natural_effect_label_report.json` 当前为 `audit_ready=true`、`ready=true`，已物化 34,149 / 34,149 行 direct-writeback labels。
- `outputs/stage18i_i2pnet_natural_transfer_report.json` 当前缺失；186 beneficial / 0 harmful / 0 no-risk 只保留为历史叙事一致的 supplement result，恢复机器 family 前不进入 AAAI 最终量化论证。
- `outputs/stage20b_second_downstream_screening_report.json` 当前为 `schema_version=calibguard.stage20b_second_downstream_screening.v2`、`ready=false`、`best_level=B1_contract_only`、`best_downstream_ladder_level=D1_geometry_compatible_runtime_output_blocker`、`d2_ready=false`。
- `outputs/stage20c0_pointpainting_detector_consumer_report.json` 当前为 `ready=false`、`downstream_ladder_level=D1_plus_consumer_blocker`、`stop_reason=real_detector_consumer_not_materialized`，未建立替代第二下游 detection output sensitivity。
- `outputs/stage21a_certificate_compiler_report.json` 当前为 `ready=true`、`result_level=Fail`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_compilation=false`、`forbidden_leakage_fields_used=[]`。
- `outputs/stage21b_token_evidence_head_report.json` 当前为 `ready=true`、`result_level=Fail`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`threshold_source_calibration_only=true`、`full_pool_used_for_threshold_selection=false`、`forbidden_execution_fields_used=[]`；`subthreshold_clean_certificate_diagnostic` 为 3/0/0 且 `used_for_decision=false`。
- `outputs/stage21c_clause_veto_induction_report.json` 当前为 `ready=true`、`result_level=Fail`、`stage10_main_table_unchanged=true`、`labels_used_for_policy_execution=false`、`full_pool_used_for_threshold_selection=false`、`i2pnet_used_for_threshold_selection=false`、`forbidden_leakage_fields_used=[]`；full audit 为 6/1/11，I2PNet 为 3/4/17。
- `outputs/stage21d_evidence_utilization_report.json` 当前为 `ready=true`、`result_level=DiagnosticOnly`、`stage10_main_table_unchanged=true`、`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`；token coverage 为 BEVCalib 64,850 / 68,298、I2PNet 32,430 / 34,149。
- `outputs/stage21e_bounded_fullres_fullpoint_report.json` 当前为 `ready=true`、`result_level=NegativeOrMixedDiagnosticSignal`、`stage10_main_table_unchanged=true`、`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`、`i2pnet_used_for_training=false`、`heldout_used_for_training=false`；bounded subset 为 2786 行，top-k 结果不支持进入 Stage22。
- `outputs/stage22a_full_data_to_downstream_contract_report.json` 当前为 `ready=true`，包含 34,149 sample rows、136,596 candidate-bank rows 和 68,298 downstream packet rows，且 `generated_new_extrinsics=false`、`stage10_main_table_unchanged=true`。
- `outputs/stage22b_candidate_bank_oracle_report.json` 当前为 `ready=true`，primary rank0 bank oracle 为 4,586 beneficial / 0 harmful / 0 no-risk，`headroom_verdict=strong_headroom_stage22c_first`。这是 Stage22-C 前的 rank0 oracle，不是可执行 policy。
- `outputs/stage22c_i2pnet_topm_label_materialization_report.json` 当前为 `ready=true`、`audit_ready=true`，已补齐 I2PNet rank1/top-m 34,149 / 34,149 行 metric-harm 和 effect labels；rank1 labels 为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，I2PNet top-m label table 为 68,298 rows，label missing 为 0。BEVCalib+I2PNet top-m bank oracle 为 6,280 beneficial / 0 harmful / 0 no-risk，仍是 offline-label upper bound，且 `policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`、`oracle_used_for_policy_execution=false`。
- `outputs/stage23a_hard_boundary_dataset_report.json` 当前为 `ready=true`，包含 25,214 个 hard candidate、23,630 个 hard pair、4,897 个 triplet 和 34,149 行 rank0 source-disagreement table，且 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。
- `outputs/stage23b_unified_prewriteback_evidence_report.json` 当前为 `ready=true`，包含 136,596 行 pre-writeback evidence table、34,149 行 rank0 relation table 和 19 组 feature-availability composition，且 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。
- `outputs/stage23c_rank0_moat_ranker_report.json` 当前为 `ready=true`、`result_level=DiagnosticBlockedHeldoutTop500Contaminated`，包含 68,298 个 rank0 candidate scores 和 34,149 个 source-arbitration rows；full top-500 为 500/0/0，held-out top-500 为 77/0/423，且 `threshold_selected_for_policy=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。
- `outputs/stage23c2_no_risk_contamination_report.json` 当前为 `ready=true`、`result_level=NoRiskAutopsyReady`，held-out top-500 no-risk autopsy rows 为 423；主要原因桶为 hazard too low、split distribution shift、positive evidence high without actual gain、evidence complete but semantically uninformative 和 counterpart relation misleading；`threshold_selected_for_policy=false`、`new_accepts=0`、`new_selector_trained=false`、`stage23d_entered=false`。
- `outputs/stage23c3_split_stability_report.json` 当前为 `ready=true`、`result_level=NoGainHeadDiagnosticMixedStillBlocked`，primary held-out top-500 为 80 beneficial / 1 harmful / 419 no-risk；相对 Stage23-C baseline 77 / 0 / 423 的 delta 为 +3 beneficial、+1 harmful、-4 no-risk、clean-prefix delta 0，且 `threshold_selected_for_policy=false`、`new_accepts=0`、`stage23d_ready=false`、`stage23d_entered=false`。
- `outputs/stage23qa_substrate_integrity_report.json` 当前为 `ready=true`、`result_level=MinorIssuesProceedWithCaveats`，blocking issue 为 0、warning 为 3；所有 alignment / label / arbitration / dtype / top-k / counterpart / policy-merge blocking checks 通过，且 `new_model_trained=false`、`new_accepts=0`、`stage23c4_entered=false`、`stage23d_entered=false`。
- `outputs/stage23c4_representation_bottleneck_report.json` 当前为 `ready=true`、`result_level=MixedNeedEvidenceAndProtocol`，最佳 held-out clean prefix 为 36，最佳 held-out top-500 contamination 为 408；C3 false-moat no-risk 为 32 suppressed、391 remained、28 new false moat，且 `threshold_selected_for_policy=false`、`new_accepts=0`、`stage23d_ready=false`、`stage23d_entered=false`。
- `outputs/stage24_0_workspace_substrate_review_report.json` 当前为 `ready=true`、`result_level=SubstrateReadyForStage24A`，blocking issue 为 0；candidate bank 为 136,596 rows / 34,149 samples，final label missing 为 0，split overlap 为 0，execution feature leakage 为 0，remote sync gap 为 0，且 `ruda_training_started=false`、`stage24a_entered=false`、`new_accepts=0`。
- `outputs/stage24a_observability_gap_report.json` 当前为 `ready=true`、`result_level=ObservabilityGapConfirmedProceedStage24B`；critical reproduction failed 为 false，held-out harmful-vs-safe AUC 为 0.9804，beneficial-vs-no-risk AUC 为 0.6861，safe prefix 为 7,583，beneficial clean prefix 为 0，且 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`、`heldout_used_for_training=false`。
- `outputs/stage24b_targeted_utility_evidence_report.json` 当前为 `ready=true`、`result_level=TargetedUtilityEvidenceMixedStillBlocked`；beneficial-vs-no-risk held-out AUC/AP 为 0.6882 / 0.1496，held-out rank0 top-500 为 85 beneficial / 10 harmful / 405 no-risk，Stage23-C2 false moat suppression 为 310 / 423，beneficial clean prefix 为 0，且 `policy_changed=false`、`threshold_selected_for_policy=false`、`ruda_training_started=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`、`heldout_used_for_training=false`。
- `outputs/stage24b2_go_nogo_report.json` 当前缺失；0.7157 / 0.1674、105 / 0 / 395、clean prefix 0 和 `NO_GO_RUDA` 目前只有历史叙事记录，恢复机器 family 前不进入 AAAI 最终量化论证。
