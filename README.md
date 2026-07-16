# CalibGuard 课题完整说明与方法原理

这份 README 面向第一次接触本工作区的人。它按课题问题、方法原理、证据链和阶段流程解释：这个课题研究什么、为什么要做、CalibGuard 怎样判断一次外参更新是否值得执行、每一步得到什么证据、当前证据边界在哪里。脚本名、缓存名和日志名只在影响结论时出现。

## 当前投稿主线（2026-07-16）

AAAI-27 投稿类型已经冻结为 critical empirical paper，研究对象是“写回前能否同时判断风险与真实收益”，不再把 RUDA、新 selector 或继续扩 Stage 当作投稿前提。暂定标题为 **When Should an Online Calibration Update Be Applied? Risk–Utility Observability in Pre-Writeback Decision Making**。

P0 已完成：研究问题、四项贡献、禁止结论、确认门和止损条件已写入 `paper/aaai2027/research_contract.md`；12 天进度见 `paper/aaai2027/aaai27_sprint_plan.md`；当前执行入口见 `task_plan.md`。P1 已从 Git 不可达对象隔离恢复 68,298 行 Stage5 downstream raw trail，并重建出 BEVCalib direct 5,229/4,334/58,735；重建标签与 Stage23B 的 68,298 个 BEVCalib candidate IDs 全重合，label mismatch 为 0。Stage23B 仍可二次复核 frozen accept 332/0/0；332 个 accept 分布在 193 个 scene，最大单 scene 占 3.01%。但 frozen-policy table、原始 `T_base/T_prop`、Stage10 lock/hash、I2PNet 的 186 accepted bucket和 Stage9/10 开发 scene 列表仍缺。因此 332/0/0 只能作为 retrospective controller composition；186/0/0 和 B2 仍不进入最终量化论证。

论文最终只保留四条主线：写回决策问题定义、risk–utility 经验可观测性差异、小型 finite observed-clean 接受区域，以及 candidate headroom 与 executable utility identification 的差距。旧阶段编号只用于内部检索，不进入正文。

## 一句话结论

CalibGuard 研究相机-LiDAR 外参的 **extrinsic update selection / pre-update risk control**：给定 `T_base / T_prop / T_ref`，只用更新前可见证据判断是否允许从 `T_base` 切换到 `T_prop`。BEVCalib-natural 仍是主结果：full 68,298 个候选上，冻结的 CalibGuard-Rule 接受 332 beneficial / 0 harmful / 0 no-risk。Stage18C 保留为 real-current transfer contract blocker；Stage18D 已完成 controlled simulated update-selection 审计：I2PNet-sim 是 blocker，GT-perturb-sim 是 validated_extension，但不合并进主表。Stage18G 已把通用上游比较池固定为 BEVCalib-natural 的完整 nuScenes trainval 输入：`target_common_input_pool=34,149`；I2PNet-natural 现在也用真实 trainval `T_prop` 覆盖 34,149 个 sample，达到 `U3_full_common_input_ready`。Stage18H 已完成 rank0 direct-writeback effect-label audit：34,149 / 34,149 行全部 materialized，得到 2,521 beneficial / 3,848 harmful / 27,780 no-risk。Stage18I 在同一个 rank0 full common-input pool 上执行冻结 Stage10 CalibGuard-Rule：只把 `R0_safe_accept` 计为接受，得到 186 beneficial / 0 harmful / 0 no-risk。这是 supplement-level I2PNet-natural frozen-policy transfer evidence；Stage10 主表仍保持 332/0/0，不改 policy，不调 threshold。Stage20-B 已把第二下游改成 D0-D5 readiness ladder：MV2D 和 PointPainting-style 只到 D1 contract evidence，BEVDepth/BEVDet、BEVFormer 和 MIT-BEVFusion implementation-2 仍是 D0 asset/runtime blocker；Stage20-C0 又检查 PointPainting-style 是否有真实 detector consumer，结果没有物化 detector boxes。Stage21-A `stage21a_safety_certificate_compiler` 已作为方法化审计执行，`full_pool_used_for_compilation=false`，但 Stage21-A 当前是 Fail：单正证据 clause + 自动 veto 的 certificate compiler 没有恢复满足 calibration clean 且 `min_accept>=20` 的非平凡接受区域，full / held-out / I2PNet 编译证书 accepted 均为 0。Stage21-B `stage21b_token_evidence_head` 进一步训练 token-level evidence head，并只在 calibration scenes 选 certificate threshold；当前同样是 Fail，未找到非平凡 calibration-clean certificate，formal full / held-out / I2PNet accepted 仍为 0/0/0；诊断上只存在 3 beneficial / 0 harmful / 0 no-risk 的 calibration-clean 小岛，低于 `min_accept=20`，不作为执行证书。Stage21-C `stage21c_clause_veto_induction` 进一步把问题改成 positive islands + local veto grammar，但仍是 Fail：calibration union 为 6 beneficial / 0 harmful / 0 no-risk，full audit 变成 6 / 1 / 11，I2PNet-natural 为 3 / 4 / 17，说明这种结构语法能找到很小的校准干净岛，但不能形成可泛化 clean certificate。Stage21-D `stage21d_evidence_utilization_inventory` 已完成只读诊断盘点：Stage10 主表保持 68,298 rows 和 332/0/0，BEVCalib token coverage 为 64,850 / 68,298，I2PNet token coverage 为 32,430 / 34,149，并把 CAM_FRONT dense tokens、five non-front semantic cache、10-sweep / 1-sweep fallback 分开记录。Stage21-E `stage21e_bounded_fullres_fullpoint_pilot` 已完成 bounded compression-gap pilot：2786 行 near-boundary subset 上比较 current、full-res image、full-point 和 full-res+full-point 两条诊断排序，结果为 `NegativeOrMixedDiagnosticSignal`；held-out 有局部 top-k 改善，但 I2PNet supplement 上污染没有推迟，因此不能直接进入 risk-moat expansion，也不能新增 accept。Stage22-A/B/C 已把 Stage22 重心改成候选库契约、oracle 上限和 top-m label materialization：Stage22-A 盘清 34,149 个 sample、136,596 个已有候选、68,298 个 rank0 downstream packet；Stage22-B 的 BEVCalib+I2PNet rank0 candidate-bank oracle 为 4,586 beneficial / 0 harmful / 0 no-risk；Stage22-C 补齐 I2PNet rank1/top-m 34,149 行 effect labels，rank1 标签为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，BEVCalib+I2PNet top-m bank oracle 为 6,280 beneficial / 0 harmful / 0 no-risk。这个 6,280/0/0 仍是 offline-label upper bound，不是可执行策略，不改 Stage10 主表。Stage23-A 已把 Stage10.23、Stage21C/E 和 Stage22A/B/C 暴露的失败边界整理成 hard-boundary dataset：25,214 个 hard candidate、23,630 个 pair、4,897 个 triplet 和 34,149 行 rank0 source-disagreement table；Stage23-B 又把 136,596 个已有候选统一成 pre-writeback evidence table，并输出 34,149 行 rank0 relation table。Stage23-A/B 都是 Stage23 selector 的训练/审计材料，不是可执行 policy，不新增 accept。因此当前仍没有 D2 output sensitivity，也没有 D3-D5 跨检测器 effect-label 或 frozen-policy transfer，自动证书编译、token evidence learning、clause/veto induction、bounded full-res/full-point pilot、Stage22 oracle 和 Stage23-A/B dataset 都还不能替代 frozen rule。

Stage23-C 已完成 rank0 Tri-safe Moat Ranker diagnostic。它只在 BEVCalib/I2PNet rank0 完整标签池上做 score audit，不选执行 threshold、不新增 accept。当前读数是：source-arbitration full top-500 为 500 / 0 / 0，calibration-only diagnostic threshold 在 full table 上为 2,252 / 0 / 0；但 held-out top-500 只有 77 beneficial / 0 harmful / 423 no-risk，说明这个 score island 主要是训练 split 内部现象，不能进入 Stage23-D threshold selection。

Stage23-C2 已完成 held-out no-risk contamination autopsy。它只解剖 Stage23-C held-out top-500 中的 423 个 no-risk rows，不训练新模型、不选 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。主要定位是：hazard/no-risk 头没有给足惩罚、no-risk 的正证据和完整证据与 beneficial 高度重合、held-out top-k 存在 split 内相对排序污染，counterpart relation 也会误导。uncertainty 过低不是主因，source-switch 错源也不是唯一主因。C3 方向记录为 split-stable calibration plus no-gain/evidence-informativeness head，Stage23-D 继续暂停。

Stage23-C3 已完成 split-stable no-gain / evidence-informativeness head diagnostic。它训练 benefit、harmful-risk、no-gain、evidence-informativeness 和 split-instability 诊断头，但不选择 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement。primary C3 held-out top-500 从 Stage23-C baseline 的 77 beneficial / 0 harmful / 423 no-risk 变成 80 beneficial / 1 harmful / 419 no-risk，no-risk 只少 4 个，还引入 1 个 harmful，held-out clean prefix 没变。因此 C3 当前是 `NoGainHeadDiagnosticMixedStillBlocked`，不是 CalibGuard-v2 selector，Stage23-D 仍不成立。

Stage23-QA 已完成 C4 前的 substrate integrity / alignment audit。它不训练模型、不调分、不新增 accept，只重建和复核 Stage23-A/B/C/C2/C3 的 candidate、sample、source、rank、label、score、split、counterpart relation 和 policy evidence merge。结果为 `MinorIssuesProceedWithCaveats`：candidate alignment、source-arbitration reconstruction、label consistency、dtype/numeric parsing、top-k reproduction、counterpart relation 和 policy evidence merge 都没有 blocking issue；关键读数可复现，包括 Stage23-C full top-500 500/0/0、held-out top-500 77/0/423、validation top-500 92/2/406、C2 held-out no-risk 423 行、C3 primary held-out top-500 80/1/419 和 clean-prefix delta 0。唯一需要写清楚的协议 caveat 是 Stage23-C3 使用 calibration + validation labels 训练诊断头，所以 C3 的 validation 读数只能叫 development diagnostic；held-out 仍是 audit-only。Stage23-QA 允许带 caveat 进入 Stage23-C4，但还没有证明 representation bottleneck，也不是 policy evidence。

Stage23-C4 已完成 legal-feature separability / representation bottleneck audit。它把 calibration + validation 明确合成 development，只把 held-out 当关键审计；不训练 executable selector、不选 policy threshold、不新增 accept。当前 verdict 是 `MixedNeedEvidenceAndProtocol`：最佳 label-aware diagnostic upper-bound 的 held-out clean prefix 只有 36，held-out top-500 仍有 408 个污染；C3 对 no-risk false moat 的改变主要是重排，Stage23-C 的 423 个 held-out no-risk 里有 32 个被压下，但 391 个仍留在 C3 top-500，且又换入 28 个新的 no-risk 和 1 个 harmful。这个结果说明现有 legal features 里有局部信号，但不足以直接进入 Stage23-D；当前分叉口径是 Stage23-C5 targeted verifier 加 Stage24-A targeted evidence enrichment。

Stage23-L 已完成 label objective sensitivity audit。它不改 Stage10、Stage18I 或 Stage23 的任何 policy / threshold / accept，只把同一批结果同时按 strict-benefit 和 safe-nondegrading 两套目标重算。结论是 `ObjectiveMismatchLikely`：Stage23-C held-out top-500 在 strict-benefit 下仍是 77 beneficial / 0 harmful / 423 no-risk 的失败，但在 safe-nondegrading 下是 500 safe / 0 harmful，其中 benefit rate 只有 0.154，safe prefix 到 603 后才出现第一个 harmful。Stage23-C3 不能被解释成更好的安全控制器，因为 primary held-out top-500 为 80 / 1 / 419，safe prefix 只有 441。当前更清楚的判断是：Stage23-C 暴露的是目标定义和收益排序问题，C3 又暴露了 harmful veto 仍要保住；report 记录的 route mapping 是 two-layer controller audit，而不是直接进入 Stage23-D。

Stage24_0 已完成 RUDA / CalibGuard-v2 前的 workspace substrate review。它只检查底座，不训练模型、不选 threshold、不新增 accept。当前结果为 `SubstrateReadyForStage24A`：Stage22-C / Stage23-B / Stage23-C/C3/C4/L 的关键文件本地可读且已同步到远端；candidate bank 为 136,596 行、34,149 个 sample，最终 top-m 标签缺失为 0，split overlap 为 0，execution feature leakage 为 0，并复现 Stage22-C top-m oracle 6,280/0/0、Stage23-C held-out top-500 77/0/423、Stage23-C3 held-out top-500 80/1/419、Stage23-C4 best held-out clean prefix 36 和 Stage23-L safe-nondegrading 500 safe / 0 harmful。它只授权进入 Stage24-A observability gap audit，不授权 RUDA 训练。

Stage24-A 已完成 observability gap audit。它只训练 calibration-only diagnostic probes 来度量可分性，不训练 RUDA，不选择 execution threshold，不新增 accept，不改 Stage10 主表或 Stage18I supplement。当前结果为 `ObservabilityGapConfirmedProceedStage24B`：Stage22/23 关键旧数字全部复现；在 held-out 上，harmful-vs-safe AUC 为 0.9804、AP 为 0.9180，而 beneficial-vs-no-risk AUC 为 0.6861、AP 为 0.1457；按低 harmful 风险排序，held-out safe prefix 为 7,583，但 strict utility 排序的 beneficial clean prefix 为 0。这个结果把 Stage23-C 的现象钉清楚了：写回前证据更容易识别 harmful-risk，true beneficial utility 更难和 no-risk 区分。`recommended_next_stage=Stage24-B targeted utility evidence`，不是 RUDA selector 训练。

Stage24-B 已完成 targeted utility evidence audit。它把现有写回前特征整理成 support realization、no-op proxy、temporal persistence、multi-camera agreement、risk-utility spatial coupling 和 source/rank contrast 六类诊断证据，但仍不训练 RUDA、不选择执行阈值、不新增 accept。当前结果是 `TargetedUtilityEvidenceMixedStillBlocked`：beneficial-vs-no-risk held-out AUC/AP 只从 Stage24-A 的 0.6861 / 0.1457 小幅变到 0.6882 / 0.1496；Stage23-C2 的 423 个 no-risk false moat 在 held-out rank0 top-500 中压下 310 个，但新的 top-500 仍是 85 beneficial / 10 harmful / 405 no-risk，beneficial clean prefix 仍为 0。因此 Stage24-B 暂时不能进入 RUDA training，当前 blocker 记录为 utility realization evidence redesign。

Stage24-B2 的历史审计记录为 utility realization redesign No-go：beneficial-vs-no-risk held-out AUC/AP 0.7157 / 0.1674，safety-filtered held-out rank0 top-500 为 105 beneficial / 0 harmful / 395 no-risk，benefit rate 0.210，beneficial clean prefix 0，因此没有达到 RUDA 门槛。当前 checkout 缺 B2 machine family，这组数字只用于恢复清单，恢复前不进入 AAAI 最终量化论证。

当前主线分成三个层次：BEVCalib-natural 是主 evidence，可解释为真实 current -> candidate 的 writeback control；I2PNet-sim 和 GT-perturb-sim 是 Stage18D controlled simulated switch extension，只能作为扩展或 limitation evidence；Stage18E/F/G/H/I 是真实多上游接入门、I2PNet-natural trainval adapter、通用上游池、direct-label 风险基线和 frozen-policy supplement audit，不是 Stage10 主表替代，也不是所有上游都成立的泛化结论。论文主结果已生成 Stage10.19 final locked audit，带 policy / manifest / per-candidate audit hash。Stage10.20 进一步审计 accepted 332 是否只是近零扰动或阈值伪影；结果显示 accepted 更新具有非零 pose / reprojection 变化，且不改变 332/0/0 主结果。Stage10.23 已完成 defer-boundary 审计，把低召回写成可观测混叠边界：missed beneficial 在 pre-update 特征空间里贴近 harmful/no-risk，简单释放会很早污染。Stage10.24 已把这个边界转成真实 nuScenes 定性 case panel，用于解释 accept/defer 逻辑，不新增统计证明。

## 这个课题到底在解决什么

真实车载系统里，相机和 LiDAR 的外参可能会随时间漂移。上游在线标定方法会提出一个新的候选外参，看起来可能比当前外参更好。但车辆系统不能只因为上游给了一个候选，就立刻把它写回。写错外参会影响下游 3D 检测、融合感知和车辆决策。

CalibGuard 放在“候选外参生成”和“系统更新选择”之间。它只做一个判断：

- `accept`：证据足够安全，可以执行这次外参更新；在 natural protocol 中可理解为 writeback。
- `defer`：证据不够稳定，暂时不切换，等待更多证据。
- `reject` / `reject_diagnostic`：存在明显风险，不能切换；当前主要作为诊断桶使用。

这个课题的核心价值在于把“是否允许从 baseline 外参切换到 proposed 外参”从上游标定问题里单独拆出来。上游负责提出候选，CalibGuard 负责判断这次切换是否有足够安全证据。

## 读这个工作区需要先理解的概念

### Baseline、proposed、reference 外参

- `T_base`：本次更新选择的 baseline 外参。BEVCalib-natural 中它是系统当前外参；simulated protocol 中它是离线构造的 baseline。
- `T_prop`：本次更新选择的 proposed 外参。BEVCalib-natural 中它是上游候选；I2PNet-sim 中当前固定为 `pred`。
- `T_ref`：离线构造和审计用 reference。它可以用于构造模拟样本和离线标注，不能进入 CalibGuard 执行。

数学上，可以把每个外参写成一个刚体变换 `T in SE(3)`。对第 `i` 个候选，记 baseline 为 `T_i^base`，proposed 为 `T_i^prop`，reference 为 `T_i^ref`。CalibGuard 执行时只能比较 `T_i^base` 和 `T_i^prop` 在当前传感器观测里造成的变化；`T_i^ref` 只能帮助离线构造和审计，不能参与更新前决策。

CalibGuard 的输入只能来自更新前能看到的信息。离线标签、GT、下游检测结果只能用于训练后审计或论文评价，不能成为执行时的输入。Stage18D 的硬约束是 `reference_used_for_policy_execution=false`、`labels_used_for_policy_execution=false`、`stage18d_accept_merged_into_main_table=false`。

### beneficial / harmful / no-risk

本工作区用离线 effect labels 判断从 `T_base` 切到 `T_prop` 后的结果：

- beneficial：候选外参让主风险指标变好。
- harmful：候选外参让主风险指标变差。
- no-risk：主风险指标没有观察到变好；按标签语义它不是 harmful，而是当前风险目标下写不写近似无差别。

记离线主风险为 `H_i(T)`，数值越大表示风险越高。对一次更新定义 `Delta H_i = H_i(T_i^prop) - H_i(T_i^base)`。在冻结的 effect-label protocol 下，`Delta H_i` 足够小表示 beneficial，足够大表示 harmful，剩余没有明确更新收益的候选进入 no-risk。具体阈值属于离线标签协议，不进入 CalibGuard 执行输入。

当前主结果采用 strict-benefit 目标：只接受 beneficial，且 accepted harmful = 0、accepted no-risk = 0。Stage23-L 另行审计了 safe-nondegrading 目标：在这个目标下 no-risk 只能算安全但无收益，不能并入 beneficial。

### 写回前证据和离线评价证据

写回前证据包括图像、LiDAR、语义区域、投影几何、多相机可见性和同一场景时序信息。它们是 CalibGuard 可以使用的证据。

离线评价证据包括下游检测结果、GT、effect labels、R0-R5 标签和统计审计。它们用于判断方法做得好不好，不能在执行时泄漏给 CalibGuard。

可以把写回前输入记为 `X_i^pre`，它包含原始图像、点云、相机内参、`T_i^cur`、`T_i^cand`、语义区域、多帧和多相机可见性。离线评价记为 `Y_i^off`，它包含 effect label、GT、下游指标和审计标签。CalibGuard 的决策函数只能写成 `pi(X_i^pre)`，不能写成 `pi(X_i^pre, Y_i^off)`。

### 安全锚点

当前 332 beneficial / 0 harmful / 0 no-risk 是冻结安全锚点。当前学习分支和规则放松分支都没有在零污染条件下严格超过这个结果。

设冻结规则接受集合为 `A_rule = {i | pi_rule(X_i^pre) = accept}`。当前 full audit 中 `|A_rule| = 332`，且 `A_rule` 内离线标签计数为 332 beneficial / 0 harmful / 0 no-risk。这个集合是当前所有分支的主参照，不是可随意重调的训练目标。

## 当前总判断

1. CalibGuard-Rule 是当前唯一能进入主结果表的策略。它保持 332 beneficial / 0 harmful / 0 no-risk。
2. 直接写回和放宽策略都会混入 harmful 或 no-risk 候选。当前证据支持“高精度、低召回”的保守写回控制。
3. Stage18C 已重新审计 I2PNet 和第二 camera-sensitive downstream。MV2D 通过了静态外参链路和几何张量变化 smoke，但没有证明检测输出受写回外参影响；I2PNet 仍卡在 current/candidate 语义、pose magnitude 和 reprojection magnitude 双门控。两条轴都不能写成泛化成功，也不能写成 CalibGuard 方法泛化失败。
4. Stage 14/15/16/16.2 的学习旁路还不能替代规则。Stage 16.2 的 verdict 是 `C_rule_projection_sufficient_statistic`，说明 learned ordering 基本能被规则/utility 投影解释。
5. Stage17 constrained level-set acceptance field 已经实现，但 verdict 是 `not_ready_to_replace_mainline`。calibrated full audit 只有 4 beneficial / 0 harmful / 0 no-risk；uncalibrated top-332 会混入 17 harmful 和 180 no-risk。
6. Stage18B CVPR reviewer-risk reduction 包已经生成。Stage10.22 已把其中 certificate ablation 对齐到 Stage10.19 final lock，形成最终主文表：移除 semantic、temporal、multi-camera、projection 或 risk veto 都会引入 harmful 或 no-risk contamination。安全写法是：clean accept 依赖完整结构化 certificate，而不是某个单独阈值。
7. Stage18C generalization closure 包已经生成。MV2D 在 Stage20-B 中被重新登记为 `D1_geometry_compatible_runtime_output_blocker`：patch 后 `lidar2img` 几何张量 20/20 发生变化，但 MV2D official runtime / output sensitivity 没建立，所以不能进入 D2 主实验。I2PNet compatible subset 最终为 0 行，只能写接口 blocker。
8. Stage18D controlled simulated update selection 把问题统一成 `T_base / T_prop / T_ref`。BEVCalib-natural 的 `332/0/0` 仍是 `claim_level=main`；I2PNet-sim 当前为 `claim_level=blocker`，主要问题是 evidence-ready coverage 只有 8/6,019；GT-perturb-sim 为 `claim_level=validated_extension`，accepted 为 332 beneficial / 0 harmful / 0 no-risk，而 direct simulated switch 是 9,563 beneficial / 9,563 harmful / 117,470 no-risk。
9. Stage18D 统一 I/O 契约审计已完成：BEVCalib / I2PNet 都能压成同一个 `T_base / T_prop / T_ref` 几何接口；OpenPCDet-BEVFusion 和 MV2D 在投影公式上都能压成 `K @ T`。MV2D 的差别是字段表示，必须写 `extrinsics=T.T`，不能直接写 `T`。
10. Stage18E 真实多上游接入 scaffold 已完成。固定第一阶段下游为 OpenPCDet-BEVFusion，按 `G3 frozen zero-shot -> G2 calibrated transfer -> G1 adapter-compatible -> G0 blocker` 降级。当前 BEVCalib-natural 是 G3 主锚点；Stage18F 已把 I2PNet-natural natural-current trainval manifest 物化为 68,298 行，覆盖 34,149 个 sample；Stage18I 又在 rank0 full common-input pool 上给出 supplement-level frozen-policy evidence；UniCalib-natural 因 official / near-official manifest 未物化为 G0。
11. Stage18G universal upstream pool protocol 已完成。上游目标池固定为 34,149 个 CAM_FRONT/LIDAR_TOP trainval samples，不随第二上游覆盖率收缩；BEVCalib-natural 和 I2PNet-natural 都是 `U3_full_common_input_ready`，pairwise executable pool 是 34,149，UniCalib-natural 是 `U0_blocker`。
12. 第二下游还没有 full runtime switch ready。当前 OpenPCDet 10-sweep info 缺 MV2D 官方 two-frame/30f camera-sweep 输入，缺 `cam_intrinsic` alias 和 camera sweep 的 `lidar2img / intrinsics / extrinsics`；MV2D detection output 仍是 `detection_output_evaluated=false`。
13. Stage18D 不是修复 Stage18C，Stage18E/F/G/H/I 也不是完整多上游成功结论。Stage18C 测 real-current transfer contract，Stage18D 测 simulated update protocol，Stage18E/F/G 物化真实多上游接入门、I2PNet-natural adapter 和固定上游池，Stage18H/I 只覆盖 I2PNet-natural rank0 full pool 的标签基线和冻结策略审计；这些证据不能互相覆盖。
14. 观测 0 harmful 不等于真实风险严格为 0。当前论文口径只能写 observed-clean high-precision subset；它不是部署级高召回在线更新。
15. Stage10.19 final locked audit 已把 BEVCalib-natural full 68,298、Stage10.8 frozen CalibGuard-Rule、逐候选 `T_base / T_prop / action / bucket / offline_label / DeltaH` 和方法对照表锁到同一份 manifest。主结果仍是 332 beneficial / 0 harmful / 0 no-risk。
16. Stage10.20 accepted update non-triviality audit 已完成。accepted 332 的 rotation median 约 0.605 deg，translation median 约 0.0815 m，主 reprojection shift median 约 18.87 px；near-zero accepted 为 0，330 个 accepted 同时具有非零 pose 和 reprojection magnitude。它只说明 332 accept 不是 no-op 或近阈值伪影，不新增 accept，不改 policy。
17. Stage10.22 certificate ablation final table 已完成。主表固定到 Stage10.19 的 `332/332/0/0`，并把 Stage18B leave-one-out 结果整理成 reviewer-facing 表：w/o semantic 为 `195/1/136`，w/o temporal 为 `161/3/168`，w/o multi-camera 为 `207/0/125`，w/o projection 为 `288/0/44`，w/o risk veto 为 `167/2/163`。补充 cumulative 表采用 gate-shrink 诊断口径，最终由 risk veto 和 evidence completeness 收束到 clean accept region。
18. Stage10.23 defer boundary audit 已完成。67,966 个非 accept 候选中仍有 4,897 beneficial，但 bucket composition、nearest-neighbor ambiguity 和 promotion contamination curve 都显示这些 beneficial 被 harmful/no-risk 包围：99.8% 的 missed beneficial 离最近 harmful/no-risk 比离 accepted beneficial 更近；positive-evidence、near-accept、relaxed-certificate 和 recovery 排序都会在 top-k 很早出现 contamination。这一步支撑的是低召回来自当前写回前证据的可辨识边界，不新增 accept，不改 policy。
19. Stage10.24 qualitative case panel 已完成。它固定 12 个 case units：accepted beneficial、deferred harmful、deferred no-risk 和 Stage10.23 ambiguity pairs；主图只放 4 个 reviewer-facing panels，补充图放完整 case set。所有 case 都来自 Stage10.19 / Stage10.23 审计链，离线 label 只作为 audit 展示，不参与 policy execution。
20. Stage18H I2PNet-natural direct writeback effect-label audit 已完成 canonical rank0 主池。OpenPCDet-BEVFusion 10-sweep metric-harm 为 34,149 / 34,149 行，direct-writeback labels 为 2,521 beneficial / 3,848 harmful / 27,780 no-risk。它可以写成 second upstream direct-writeback risk evidence，但 Stage18H 本身不是 frozen-policy transfer。
21. Stage18I I2PNet-natural frozen-policy audit 已完成 canonical 34,149 rank0 common-input pool。冻结 Stage10 CalibGuard-Rule 不改 policy、不调 threshold，只把 `R0_safe_accept` 计为接受；结果为 186 beneficial / 0 harmful / 0 no-risk，`transfer_status=clean_transfer_with_supplement_level_coverage`。high-confidence 和 quality buckets 只做诊断，Stage18H labels 只作 audit labels，Stage18I 不合入 Stage10 主表。
22. Stage20-B downstream ladder screening 已完成。MV2D 是 `D1_geometry_compatible_runtime_output_blocker`，PointPainting-style 是 `D1_feature_contract_only`；BEVDepth/BEVDet 和 BEVFormer 是 `D0_asset_blocker`，MIT-BEVFusion implementation-2 是 `D0_runtime_dependency_blocker`。Stage20-C0 继续查 PointPainting-style 是否有真实 detector consumer，结论是 `D1_plus_consumer_blocker`：本地只有 loader hook 和参考 detector，没有训练好的 PointPainting detector boxes。没有候选达到 D2，也没有 D3-D5 跨检测器证据。
23. Stage21-A safety certificate compiler 已完成方法化审计。它只用写回前 primitive，在 scene-level calibration split 上搜索 certificate，并把 full pool、held-out 和 I2PNet 只作为 audit；`policy_changed=false`、`labels_used_for_policy_execution=false`、`full_pool_used_for_compilation=false`、`scene_split_overlap=false`。当前结果是 Fail：compiled certificate 为 0 beneficial / 0 harmful / 0 no-risk，说明这个自动编译设置没有恢复非平凡 clean accept region，不能替代 frozen CalibGuard-Rule，也不能写成方法化成功。
24. Stage21-B token evidence head 已完成方法化学习审计。它复用 full dense token-set 和 I2PNet-natural token-set，训练 token MLP + pooled evidence heads，输出 `E_pos / E_risk / E_missing / E_conflict / E_secondary`，但 threshold 只从 calibration scenes 选择，full / held-out / I2PNet 只作 audit。当前结果是 Fail：没有找到非平凡 calibration-clean certificate，BEVCalib full、held-out 和 I2PNet-natural formal accepted 都是 0 / 0 / 0；诊断小证书最多只有 3 calibration beneficial / 0 harmful / 0 no-risk，低于 `min_accept=20`，不进入执行。它说明现有 token evidence head 也不足以自动恢复 clean accept region，不能替代 frozen CalibGuard-Rule。
25. Stage21-C clause/veto grammar induction 已完成方法化审计。它复用 Stage21-A primitive library，只在 calibration scenes 上寻找多个 positive islands，并为每个 island 学 local veto clauses；full pool、held-out 和 I2PNet-natural 只作 audit，Stage21-B learned scores 只作诊断参照。当前结果是 Fail：calibration union 为 6 beneficial / 0 harmful / 0 no-risk，但 BEVCalib full 为 6 / 1 / 11，held-out 为 0 / 1 / 10，I2PNet-natural 为 3 / 4 / 17。这说明当前 clause/veto grammar 能找到极小校准干净岛，但不能恢复可泛化的 clean accept certificate。
26. Stage21-D evidence utilization inventory 已完成只读诊断审计。它盘点 token coverage、CAM_FRONT dense tokens、five non-front camera cache、10-sweep / 1-sweep fallback、temporal/multisweep coverage、semantic boundary/confidence、LiDAR raw fields、candidate rank/top-m、I2PNet supplement 和 second-downstream D-ladder；不改 Stage10 frozen policy、不调 threshold、不新增 accept、不用 labels 执行 policy。当前结果是 `DiagnosticOnly`：Stage10 主锚点保持 68,298 rows 上 332 beneficial / 0 harmful / 0 no-risk；BEVCalib token rows 为 64,850 / 68,298，I2PNet token rows 为 32,430 / 34,149；BEVCalib five non-front cache 为 341,490 camera rows，I2PNet 为 170,745 camera rows。
27. Stage21-E bounded full-res/full-point pilot 已完成 audit-only compression-gap 审计。它固定 2786 行 near-boundary subset，其中 BEVCalib-natural 2319 行、I2PNet-natural 467 行，标签分布为 1113 beneficial / 821 harmful / 852 no-risk；比较 current、full-res image、full-point、full-res+full-point 的 heuristic 和 calibration-only ranker top-k。当前结果是 `NegativeOrMixedDiagnosticSignal`：held-out top-50/top-100 有局部污染下降，但 I2PNet supplement 同步出现污染不推迟或变差。它不改 policy、不调 threshold、不新增 accept，不执行 candidate top-m，不建立第二下游 D2。
28. Stage22-A/B/C 已完成只读契约、候选库上限和 top-m label materialization 审计。Stage22-A 确认 34,149 个 common-input samples、136,596 个已有 BEVCalib/I2PNet native candidates、68,298 个 rank0 downstream packet rows 均可审计，且不生成新外参。Stage22-B 用 offline labels 做 rank0 oracle，上限为 BEVCalib native top-m 4,400/0/0、BEVCalib rank0 2,609/0/0、I2PNet rank0 2,521/0/0、BEVCalib+I2PNet rank0 bank 4,586/0/0。Stage22-C 已补齐 I2PNet rank1/top-m 34,149 行标签：rank1 为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，I2PNet native top-m oracle 为 2,907/0/0，BEVCalib+I2PNet top-m bank oracle 为 6,280/0/0。这个结果说明候选库 headroom 更大，但它仍是 offline oracle，不是 CalibGuard-v2，不改 policy、不调 threshold、不新增 accept。
29. Stage23-A hard-boundary dataset 已完成。它把 Stage10.23 的 missed-beneficial ambiguity、Stage21-C 的污染小岛、Stage21-E 的 near-boundary subset 和 Stage22-A/B/C 的 candidate-bank disagreement 合成训练/审计材料：25,214 个 hard candidate、23,630 个 hard pair、4,897 个 triplet、34,149 行 source-disagreement table 和 19 组 evidence-missing composition。Stage23-A 不训练 selector、不选 threshold、不新增 accept；它的价值是把旧失败边界转成 Moat Ranker 可用的学习对象。
30. Stage23-B unified pre-writeback evidence table 已完成。它把 Stage22-A 的 136,596 个 candidate-bank rows 与 Stage10/Stage18I policy evidence、Stage21-B token manifest、Stage23-A source relation 对齐，得到 136,596 行 evidence table、34,149 行 rank0 relation table 和 19 组 feature-availability composition。Stage23-B 不训练 selector、不选 threshold、不新增 accept；offline labels、DeltaH、旧 policy action 和 source-relation label category 只保留为 training/audit 字段，不属于 execution feature columns。
31. Stage23-C rank0 Tri-safe Moat Ranker diagnostic 已完成。它只在 68,298 个 BEVCalib/I2PNet rank0 candidate rows 和 34,149 个 source-arbitration samples 上做 score audit；`policy_changed=false`、`threshold_selected_for_policy=false`、`new_accepts=0`。当前 full top-500 为 500/0/0，hard-pair 排序对 source-disagreement beneficial-vs-unsafe 达到 0.879，但 held-out top-500 为 77/0/423，说明 no-risk 泛化没有过关，Stage23-D 暂时不成立。
32. Stage23-C2 held-out no-risk contamination autopsy 已完成。它只解剖 Stage23-C held-out top-500 中的 423 个 no-risk rows，不训练 selector、不调 threshold、不新增 accept。主要原因桶是 hazard too low 423/423、split distribution shift 423/423、positive evidence high but no actual gain 395/423、evidence complete but semantically uninformative 392/423、counterpart relation misleading 341/423；uncertainty too low 为 0/423，source arbitration wrong-source 为 21/423。它把 blocker 定位到 no-gain / evidence-informativeness / split-stability 问题，不修复 Stage23-C，也不进入 Stage23-D。
33. Stage23-C3 split-stable no-gain / evidence-informativeness head diagnostic 已完成。它训练诊断头来压制“证据完整但没有收益”的 no-risk 假高分，但仍不是 execution selector。primary C3 held-out top-500 为 80 / 1 / 419，相比 Stage23-C baseline 77 / 0 / 423 只减少 4 个 no-risk，并引入 1 个 harmful，held-out clean prefix 没有增长。当前 `result_level=NoGainHeadDiagnosticMixedStillBlocked`，Stage23-D 继续暂停。
34. Stage23-QA substrate integrity audit 已完成。它在 C4 前重建 Stage23-C/C3 source arbitration、复核 Stage23-B candidate/label/split/source/counterpart/policy merge，并逐项重算关键 top-k。当前 `result_level=MinorIssuesProceedWithCaveats`、blocking issue 为 0、warning 为 3；这些 warning 是协议边界，不是底层错位。C3 validation 指标必须降级为 development diagnostic，held-out 结论仍可作为 audit-only 证据。
35. Stage23-C4 legal-feature separability audit 已完成。它把 calibration + validation 作为 development 来拟合诊断 probe，把 held-out 保持为唯一关键泛化审计。当前 `result_level=MixedNeedEvidenceAndProtocol`：最佳 held-out clean prefix 只有 36，最佳 held-out top-500 仍有 408 个污染；C3 false-moat no-risk 是 32 个被压下、391 个保留、28 个新换入，并引入 1 个 harmful。这一步支持“现有 legal features 有局部可用信号，但不足以直接 threshold”的判断；当前分叉口径是 Stage23-C5 targeted verifier 加 Stage24-A targeted evidence enrichment，而不是 Stage23-D。
36. Stage23-L label objective sensitivity audit 已完成。它确认 no-risk 在标签语义上是 `DeltaH` 近 0、`optimal_action=indifferent`，不是 harmful；但在当前 strict-benefit 主目标下仍不能算 clean accept。Stage23-C held-out top-500 在 safe-nondegrading 下为 500 safe / 0 harmful，但 benefit rate 只有 0.154；C3 held-out top-500 仍有 1 harmful。它把问题拆成 harmful-risk veto 和 beneficial-priority ranking 两层，不改变 Stage10 主表，也不把 no-risk 写成 beneficial。
37. Stage24_0 workspace substrate review 已完成。它把 Stage22-C top-m labels、Stage23-B evidence table、Stage23-C/C3/C4/L 关键读数和远端同步状态合成进入 Stage24-A 之前的底座门。当前 `result_level=SubstrateReadyForStage24A`：candidate bank、最终标签、split、泄漏、关键数字和 review-critical remote files 均无 blocking issue。它不训练 RUDA、不选 policy threshold、不新增 accept。
38. Stage24-A observability gap audit 已完成。它在 136,596 行 candidate bank 上做 calibration-only diagnostic separability audit，并复现 Stage22-C top-m oracle 6,280/0/0、Stage23-C held-out 77/0/423、Stage23-C3 held-out 80/1/419、Stage23-C4 clean prefix 36 和 Stage23-L safe prefix 603。当前 `result_level=ObservabilityGapConfirmedProceedStage24B`：held-out harmful-vs-safe AUC 0.9804，beneficial-vs-no-risk AUC 0.6861；safe prefix 7,583，beneficial clean prefix 0。它确认 risk 比 strict utility 更可观测；`recommended_next_stage=Stage24-B targeted utility evidence`，不是 RUDA training。
39. Stage24-B targeted utility evidence audit 已完成。它把 existing pre-writeback evidence 改造成六类 targeted utility evidence 并做 held-out 审计。当前结论是 mixed/blocked：AUC/AP 只有小幅改善，false moat 有所压制，但 top-500 仍含 harmful 和大量 no-risk，clean prefix 仍为 0，所以不能进入 RUDA training。
40. Stage24-B2 utility realization redesign audit 已完成。它确认 Stage24-B source/rank contrast 产物为非空 34,149 行，并补入 counterfactual support delta、temporal neighbor persistence、no-op mimic density 和 safety-filtered utility top-k 审计。当前 `result_level=UtilityRealizationRedesignNoGoRUDABlocked`：beneficial-vs-no-risk held-out AUC/AP 为 0.7157 / 0.1674，safety-filtered held-out rank0 top-500 为 105 / 0 / 395，benefit rate 为 0.210，beneficial clean prefix 仍为 0。它支持 safety-first utility ordering 的诊断价值，但不授权 RUDA training。

## 研究流程总图

整个工作区可以按下面的链条理解：

1. 固定研究对象：在线 LiDAR-camera 外参候选写回前风险控制。
2. 固定真实数据：nuScenes trainval、10-sweep 输入和连续帧窗口。
3. 固定候选来源：BEVCalib 主候选源，I2PNet 作为第二候选源轴。
4. 固定下游评价：OpenPCDet-BEVFusion 等下游检测只用于离线评价。
5. 建立直接写回基准：证明候选外参不能默认写回。
6. 构建 effect labels：把候选写回效果分成 beneficial / harmful / no-risk。
7. 冻结写回前输入边界：防止训练或执行时泄漏离线标签。
8. 寻找写回前证据：语义、投影、时序、多相机、dense token 等。
9. 形成冻结策略：CalibGuard-Rule 得到 332/0/0。
10. 做 final locked full audit：固定候选池、冻结 policy、逐候选输出、baseline 表和哈希。
11. 做论文增强：baseline、split robustness、risk coverage、统计可靠性、claim map。
12. 检查学习分支：当前 SSL、observable branch、Stage17 deep field 都不能替代规则。
13. 完成 Stage18A：稳定性、rule-vs-learning Pareto、边界紧性、recovery 分解和有限形式化。
14. 完成 Stage18B：跨分布、最小消融、强学习对照、置信校准、边界扰动和 basin geometry。
15. 完成 Stage18C：MV2D 外参敏感性 D0、downstream-2 noise-floor 前置、I2PNet candidate contract、pose + reprojection compatible subset、combined claim contract。
16. 执行 Stage18D：I2PNet-sim 采用固定 `T_prop=pred` 协议和 pred semantics sanity audit；GT-perturb-sim 采用 paired reverse direction，并用 `construction_type` 区分构造类型。
17. 执行 Stage18E：固定 BEVFusion 下游，建立 BEVCalib / I2PNet-natural / UniCalib-natural 的真实多上游 manifest 规范、G3-G0 泛化阶梯和 blocker 审计。
18. 执行 Stage18F：把 I2PNet-natural 的 natural-current trainval manifest 物化，确认 68,298 行 contract ready 和 4,918 行 compatible subset；截至 Stage18F 当时 effect-label 和 frozen-policy audit 尚未物化，随后由 Stage18H/I 补齐历史结果。
19. 执行 Stage18G：把通用上游目标池固定为 34,149 个 samples，并确认 I2PNet-natural 通过真实 trainval `T_prop` 达到 `U3_full_common_input_ready`。
20. 执行 Stage18H：固定 I2PNet-natural rank0 common-input pool，直接审计 `T_prop` 写回后的 offline effect label；当前 34,149 / 34,149 已完成，不执行 CalibGuard policy，不改 Stage10 主表。
21. 执行 Stage18I：在同一 I2PNet-natural rank0 full common-input pool 上物化写回前证据，执行冻结 Stage10 CalibGuard-Rule，只把 `R0_safe_accept` 计为接受，并把 Stage18H labels 仅用于审计。
22. 执行 Stage20-B/C0：在 MV2D Stage20-A blocked 后，把第二下游统一登记到 D0-D5 ladder。当前 MV2D 和 PointPainting-style 都只到 D1，PointPainting consumer check 停在 `real_detector_consumer_not_materialized`，没有进入 D2 output sensitivity。
23. 执行 Stage22-A/B/C：先把 full data-to-downstream contract、candidate bank oracle 上限和 I2PNet top-m labels 物化；当前 rank0 bank oracle 有 4,586/0/0，top-m bank oracle 有 6,280/0/0，但二者都是 offline-label upper bound，不是执行策略。
24. 执行 Stage23-A：把 Stage10.23、Stage21-C/E 和 Stage22-A/B/C 暴露出的混叠、污染和 source disagreement 整理成 hard-boundary dataset。这个阶段只做训练材料和审计表，不执行新策略。
25. 执行 Stage23-B：把 candidate-bank 几何、规则证据、token/semantic availability 和 rank0 source relation 对齐到统一 pre-writeback evidence table。这个阶段仍只做训练材料和审计表，不执行新策略。
26. 执行 Stage23-C：只做 rank0 Moat Ranker diagnostic，检查 source arbitration score 是否能跨 split 稳定压住 harmful/no-risk。当前 held-out no-risk 污染很重，不进入 Stage23-D。
27. 执行 Stage23-C2：只做 held-out no-risk contamination autopsy，解释 423 个 held-out no-risk 为什么排进 top-500。当前结论指向 split-stable calibration plus no-gain/evidence-informativeness head；这一步不是 threshold selection。
28. 执行 Stage23-C3：训练 no-gain / evidence-informativeness 诊断头并做 split-stability audit。当前结果为 mixed/blocked，不能进入 Stage23-D。
29. 执行 Stage23-QA：在 C4 前做底座契约审计，确认 Stage23-A/B/C/C2/C3 的对齐、label、split、score sort、counterpart relation 和 policy merge 没有 blocking bug；若结果为 caveated pass，只允许进入 C4 继续查 representation bottleneck，不允许把 QA 写成方法提升。
30. 执行 Stage23-C4：把当前 legal pre-writeback features 按 feature family 做 neighbor、separability、C3 delta、Stage10 anchor 对照和 clean-prefix upper-bound 审计。当前结论是 mixed：可以看到局部 feature signal，但 held-out clean prefix 远不够，Stage23-D 仍暂停。
31. 执行 Stage23-L：把已有 Stage10/18/22/23 结果同时按 strict-benefit 和 safe-nondegrading 两套目标重算。当前结论是目标敏感性成立：Stage23-C 更像安全不变坏但收益率低，C3 仍有 harmful caveat；这一步只改解释，不改 policy。
32. 执行 Stage24_0：在 RUDA / CalibGuard-v2 前先做 workspace substrate review。当前底座门已过，只允许继续 Stage24-A observability gap audit；RUDA 训练、threshold selection 和主表替换仍未开始。
33. 执行 Stage24-A：用 calibration-only diagnostic probes 和旧结果复现审计可观测性差距。当前结论是 harmful-risk 可观测性明显强于 beneficial-vs-no-risk utility 可观测性；`recommended_next_stage=Stage24-B targeted utility evidence`，仍不能启动 RUDA selector 或新增 accept。
34. 执行 Stage24-B：把 existing pre-writeback evidence 改造成六类 targeted utility evidence 并做 held-out 审计。当前结论是 mixed/blocked：AUC/AP 只有小幅改善，false moat 有所压制，但 top-500 仍含 harmful 和大量 no-risk，clean prefix 仍为 0，所以不能进入 RUDA training。
35. 执行 Stage24-B2：重做 utility realization evidence 审计，并把 safety filtering 放到 utility ranking 之前。当前结论是 No-go：top-500 harmful 被消掉，但 beneficial rate 只有 0.210，clean prefix 仍为 0，不能启动 RUDA training。

## CalibGuard 方法原理

这一章是 README 最核心的部分。前面的内容回答“课题是什么”，这一章回答“方法为什么这样做”。

### 1. 写回前控制本质上是带拒判的安全选择问题

对每个候选外参，CalibGuard 面临三个事实：

- 候选可能真的比当前外参好，写回后下游风险下降。
- 候选可能更差，写回后下游风险上升。
- 候选可能看起来有变化，但对主要风险没有可用收益。

如果把所有候选都写回，beneficial 会被保留下来，但 harmful 和大量 no-risk 也会一起进入系统。当前 full 68,298 的直接写回结果就是 5,229 beneficial / 4,334 harmful / 58,735 no-risk。这个比例说明：上游候选里确实有有用更新，但有用更新被大量不该写回的候选包围。

CalibGuard 的设计因此采用 selective decision。它不要求每次都给出 accept。证据不足时，`defer` 是正常输出。这个选择让方法从“尽量多写回”转成“只在写回前证据足够强时写回”。

形式上，CalibGuard 是一个带拒判的决策函数：

```text
pi: X_i^pre -> {accept, defer, reject}
```

这里 `accept` 是强承诺，`defer` 是安全拒判，`reject` 当前主要用于诊断。论文主结果只统计 `accept` 的离线 effect label；`defer` 中仍有 beneficial 不会削弱 332/0/0 的安全性，但会暴露召回不足。

### 2. 候选外参怎样变成可观测风险

外参本身是 3D 坐标变换。它对下游的影响不会直接写在一个标量里，主要通过图像和 LiDAR 的对齐关系表现出来。

对同一个 LiDAR 点，使用 current 外参和 candidate 外参会得到两个不同投影位置。这个变化会带来几类可观测现象：

- 点从目标区域移到结构区域、free-space 或低置信区域。
- 点在多个相机中的可见性发生变化。
- 点云在目标边界附近的投影变得更稳定或更混乱。
- 同一 scene 的连续帧中，候选带来的变化可能稳定，也可能只在单帧偶然出现。
- 前视相机证据和非前视相机证据可能一致，也可能冲突。

对 LiDAR 点 `p_L = [x, y, z, 1]^T`，外参 `T` 先把它变到相机坐标系，再由相机内参 `K` 投影到图像平面：

```text
q_C(T) = T p_L
tilde u(T) = K q_C(T)[:3]
u(T) = (tilde u_x / tilde u_z, tilde u_y / tilde u_z)
```

current 和 candidate 的投影差异为 `Delta u_i(p) = u(T_i^cand, p) - u(T_i^cur, p)`。CalibGuard 不直接判断 `T_i^cand` 是否“更接近参考外参”，而是判断这些 `Delta u` 在语义区域、目标边界、多相机和连续帧中是否形成安全写回证据。

这些现象都是写回前能看到的。它们不需要 GT box，不需要下游检测结果，也不需要先把 candidate 写进系统。

### 3. 证据分成正证据和风险证据

CalibGuard-Rule 的核心是两类证据的组合，不能用单一分数概括。

正证据回答：候选外参有没有表现出“可能更好”的迹象。

- 点投影是否更贴近目标或结构区域。
- target / structure support 是否增强。
- 多相机里是否有一致的支持。
- 连续帧里是否反复出现类似改善。
- 非前视相机是否提供了前视相机看不到的补充支持。

风险证据回答：候选外参有没有表现出“不应写回”的迹象。

- 点是否进入 free-space、边界损伤区域或低置信语义区域。
- front camera 是否出现 risk-tail。
- 非前视相机是否和前视相机发生明显冲突。
- 正证据是否只来自少数不稳定区域。
- 当前证据是否缺失、稀疏或不可观测。
- 候选是否带来 secondary risk，即主指标未变好但其他风险形态已出现。

这个区分很重要。beneficial 候选通常需要正证据；clean accept 还要求风险证据没有发出强警报。只看正证据会把 harmful 和 no-risk 带进来；只看风险证据又会把大量 potentially beneficial 候选全部挡住。

可以把正证据写成 `E_i^+(X_i^pre)`，风险证据写成 `E_i^-(X_i^pre)`，证据缺失写成 `M_i(X_i^pre)`，secondary risk 写成 `S_i(X_i^pre)`。它们都只能由写回前输入计算。离线 label 只在审计时用来检查 `pi` 是否把 harmful 或 no-risk 放进了 accept。

### 4. 风险优先于收益

当前冻结规则采用“风险优先”的判断顺序。它背后的原则很简单：写回外参是系统动作，错误写回的代价高于晚一点写回。

判断顺序可以理解为：

1. 先检查证据是否足够完整。缺失时直接 `defer`。
2. 再检查明显风险。front risk-tail、camera conflict、low observability 等风险出现时，优先 `defer` 或诊断性 `reject`。
3. 再检查 secondary risk。主收益不明确但风险形态存在时，不能当成 accept。
4. 最后看正证据是否足够强、足够一致、足够稳定。
5. 只有同时满足“正证据强”和“风险证据未触发”的候选，才进入 R0-safe accept。

简化成约束形式，可以写成：

```text
accept only if
  M_i = 0
  E_i^+ >= alpha
  E_i^- <= beta
  S_i = 0
```

这里 `alpha` 和 `beta` 表示冻结规则里的正证据和风险证据门槛。真实规则由多个 evidence bucket 组成，不是单一阈值；这个式子只表达原则：缺证据、风险冲突或 secondary risk 出现时，不能 accept。

这就是 CalibGuard-Rule 能保持 332 beneficial / 0 harmful / 0 no-risk 的主要原因。它牺牲了召回，把不确定样本推迟处理。

### 5. 为什么 no-risk 也不能写回

直觉上，no-risk 好像没有 harmful 严重。但在 CalibGuard 里，no-risk 也不能被 accept。

原因有三点：

- no-risk 没有形成明确写回收益，写回会制造系统状态变化，却没有带来主风险改善。
- no-risk 很容易和 secondary risk 混在一起，某些候选主指标不坏，但其他风险证据已经变差。
- 如果 accept 里混入大量 no-risk，方法会被伪装成“更新很多”，实际却没有可靠收益。

所以当前主结果要求 accepted harmful = 0，accepted no-risk = 0。332/0/0 的意义不只是没有 harmful，也包括没有把无收益更新当成成功写回。

如果把 beneficial 集合记为 `B`，harmful 集合记为 `H`，no-risk 集合记为 `N`，那么当前主 claim 是：

```text
|A_rule cap B| = 332
|A_rule cap H| = 0
|A_rule cap N| = 0
```

这里的 `cap` 表示集合交集。它是有限数据集上的观测结论，不等价于真实世界风险严格为 0。

### 6. 为什么直接放宽规则会失败

Stage 10 后半段反复检查过 defer 中是否还能安全释放更多 accept。结果显示，很多 missed beneficial 周围都贴着 harmful 和 no-risk。

典型失败模式包括：

- 正证据看起来强，但风险尾部也被观测到了。
- 多相机支持看起来丰富，但 front camera 已经有损伤信号。
- 某些 no-risk 具备局部改善迹象，却没有形成主风险收益。
- 候选在单帧中看起来更好，连续帧不稳定。
- 非前视相机提供补充支持，但不同相机之间不一致。

这解释了为什么“降低阈值”不能直接解决低召回。降低阈值会释放一部分 beneficial，也会释放 harmful 和 no-risk。

Stage10.23 把这件事做成 full-pool 解释审计。非 accept 候选被整理成 risk-conflict、secondary-risk、missing-evidence、low-confidence 和 generic defer 五类；每一类都能看到 harmful/no-risk 混入，secondary-risk 类本身全是 no-risk。最近邻审计显示，4,897 个 missed beneficial 里，99.8% 在当前 pre-update 特征空间中更接近 harmful/no-risk，而非 332 个 clean accepted beneficial。按正证据、离 accepted region 的距离、relaxed certificate score 或 recovery OOF score 释放候选时，contamination 都在很早出现。这个结果把低召回解释为 observable ambiguity，比“实现失误”或“单个阈值过紧”的说法更稳。Stage10.24 只把这个结论可视化：clean accept、risk-conflict defer、secondary-risk defer 和 missed-beneficial ambiguity pair 各用真实样本展示，不把个例写成新的统计证明。

### 7. 332/0/0 为什么能作为安全锚点

332/0/0 的可信度来自几个约束同时成立：

- policy 在 full audit 前冻结，full 68,298 不作为调参池。
- 执行时不使用 effect labels、R0-R5、GT 或下游检测结果。
- 缺失证据不会被乐观处理，统一进入 defer。
- risk-conflict、secondary-risk 和 low-confidence 不被强行写回。
- 直接写回、naive gate 和 intermediate rule 都作为对照，显示放宽策略会污染。
- split robustness 显示有 accept 的分组仍保持 0 harmful / 0 no-risk。

这个锚点的正确读法是：在当前 nuScenes + BEVCalib 主线上，冻结的写回前控制器找到了一个 observed-clean high-precision subset。它不能读成真实世界任意候选都安全，也不能读成高召回部署策略已经完成。

在 full 68,298 上，直接写回的 beneficial 总数是 5,229。因此当前冻结规则的 observed accept precision 是 `332 / 332 = 1.0`，observed beneficial recall 是 `332 / 5229 ~= 6.35%`。这正好说明它是高精度、低召回的安全锚点。

### 8. 为什么当前方法低召回

低召回主要来自方法边界，不能简单归因于工程实现。

第一，写回前证据本来就不完整。只有一部分候选具有足够清晰的图像-LiDAR 对齐变化、语义支持和连续帧稳定性。

第二，beneficial 和 harmful/no-risk 在可观测空间中有重叠。很多 beneficial 的局部正证据形态，也会出现在 secondary-risk no-risk 或 harmful 候选里。

第三，风险 tail 往往只出现在少量区域。一个候选大部分区域看起来好，少数区域出现强风险，CalibGuard 仍应优先 defer。

第四，多相机证据既能救回前视相机漏掉的 beneficial，也会引入相机间冲突。非前视支持不能无条件当成安全证据。

所以当前规则的低召回有研究含义：它暴露了更新前可观测证据和离线更新收益之间的 gap。Stage18A 记录规则放松和当前学习分支的边界；Stage18B 记录跨分布、组件必要性、强学习对照、置信校准和扰动边界；Stage18C 记录 real-current transfer contract 在第二下游和第二候选源上的 blocker；Stage18D 记录 controlled simulated update selection，把 I2PNet 的 `init / pred / gt` 和 GT perturbation 映射到 `T_base / T_prop / T_ref`，但只作为 extension/limitation evidence；Stage18I 记录 I2PNet-natural full pool 上冻结规则仍能筛出一个 clean supplement accept subset，但不改变 BEVCalib-natural 主表。

从数学上看，低召回来自 `X_i^pre` 对 `Y_i^off` 的不完全可辨识。存在一些候选 `i, j`，它们的写回前证据很接近，即 `d(X_i^pre, X_j^pre)` 很小，但离线标签不同。只要这种近邻混叠存在，任何只使用 `X^pre` 的方法都需要在 recall 和 contamination 之间取舍。

### 9. CalibGuard-Rule 的 bucket 逻辑

CalibGuard-Rule 最终会把候选分到几个决策桶里。理解这些桶，比记住单个分数或阈值更重要。

- R0-safe accept：正证据足够强，风险证据没有触发，当前唯一进入主结果表的 accept。
- risk-conflict defer：有正证据，但也有明显风险冲突。
- secondary-risk defer：主收益不成立或不稳定，同时有次级风险形态。
- missing-evidence defer：证据缺失、不可观测或质量不足。
- quality audit：可疑的质量候选，只能审计，不能写回。
- generic defer：没有足够理由 accept，也没有必要写成 reject。
- reject diagnostic：明显不适合写回的诊断桶，主要用于分析失败模式。

这个桶结构让论文可以解释“为什么没有接受更多候选”。它把低召回拆成不同原因，避免把所有未接受样本混成一个黑箱。

也可以把 bucket 看成一个中间函数 `b_i = b(X_i^pre)`。最终决策由 bucket 决定：`b_i = R0_safe_accept` 时才允许 `pi_i = accept`，其他 bucket 默认 `defer` 或诊断性 `reject`。这样做的好处是每个非 accept 都有可解释原因。

### 10. 学习分支为什么不能直接替代 CalibGuard-Rule

深度学习分支的失败原因并非“不能用学习”。真正的问题在于：当前证据下，学习模型还没有学到比冻结规则更安全、更有辨识力的 accept 边界。

Stage 11 的 learned recovery 检查发现，defer pool 里 beneficial、harmful 和 no-risk 混得很近。top-k 很快出现 harmful，说明直接从 defer 里学一个 recovery accept classifier 风险很高。

Stage 11.1 的 policy distillation 说明，模型能学到大类 defer，但干净 accept 区域学不好。argmax accept 会混入 harmful 和 no-risk。

Stage 14/15 的 SSL 表示学习说明，写回前 token-set 表达可以建起来，但 embedding 排序不能自动变成 safe accept。表示可用和决策可用是两件事。

Stage 16/16.2 进一步检查可辨识性。`C_rule_projection_sufficient_statistic` 表示当前 learned ordering 大部分能被规则/utility 投影解释，residual 对 beneficial 的辨别接近随机。这个结果说明，当前学习信号没有提供足够新的可观测结构。

Stage17 constrained level-set acceptance field 实现了直接 acceptance field。calibrated full audit 只有 4 beneficial / 0 harmful / 0 no-risk，说明校准后过于保守；uncalibrated top-332 会混入 17 harmful 和 180 no-risk，说明不校准又会污染。因此 Stage17 的结论是 `not_ready_to_replace_mainline`，不能新增 accept，不能合入 policy。

学习分支可以统一写成一个分数函数 `s_theta(X_i^pre)` 或接受场 `F_theta(X_i^pre)`。如果直接取 top-k，等价于按分数排序后选前缀；Stage17 的 uncalibrated top-332 说明这种前缀会污染。若用 calibration threshold `tau_cal`，则 `A_theta = {i | F_theta(X_i^pre) >= tau_cal}`；Stage17 的 calibrated set 太小，只得到 4/0/0。因此当前学习分数既没有安全地扩大 `A_rule`，也没有形成可替代的接受集合。

### 11. 可观测决策边界和不可辨识问题

CalibGuard 的难点可以用“可观测决策边界”来理解。执行时只能看写回前证据，所以任何方法都只能在可观测空间里判断候选。

如果两个候选在写回前证据上非常接近，但离线 effect label 一个是 beneficial、一个是 harmful，那么仅靠当前可观测证据很难稳定分开它们。换一个分类器通常不能自动解决这个问题。

当前规则做的是保守投影：只接受那些在可观测空间里同时满足强正证据和低风险的候选。Stage16.2 发现 learned ordering 基本被规则/utility 投影解释，说明现有学习分支没有找到新的可观测维度。

这个判断已经进入 Stage18A-I 的审计链。Stage18A 把该问题写成可审计的 Pareto 和边界压力测试；Stage18B 加入强学习对照、置信校准和 basin geometry；Stage18C 把泛化轴拆成接口合约；Stage18D 把自然候选和模拟候选放到同一个 update-selection schema 下；Stage18E 把真实多上游接入改成 G3/G2/G1/G0 阶梯；Stage18I 给出 I2PNet-natural 的冻结策略补充审计。当前证据显示，把已有规则变成一个平滑分数不足以替代 frozen CalibGuard-Rule；多上游主表级结论仍受限于 UniCalib 和第二下游 blocker。

可以把当前规则特征和 utility 投影记为 `z_i^rule`。Stage16.2 的结果相当于发现 learned score `s_theta(X_i^pre)` 基本可由某个投影函数 `g(z_i^rule)` 解释，且残差 `s_theta - g(z_i^rule)` 对 beneficial 的区分接近随机。这就是 `C_rule_projection_sufficient_statistic` 的含义：当前学习分支没有提供超出规则投影的有效自由度。

### 12. Stage18A / Stage18B / Stage18C / Stage18D / Stage18E / Stage18I 封口了哪些 reviewer 风险

Stage18A、Stage18B、Stage18C、Stage18D、Stage18E 和 Stage18I 的目标是压低拒稿攻击面。它们不新增 Stage10 主表 accept，不改冻结 policy，只把 reviewer 会问的问题拆成可审计证据。

第一，332/0/0 是否偶然。Stage18A 做了规则参数扰动、feature-noise 固定 accept margin 保留率、camera evidence 子集代理诊断。Stage18B 继续按 day/night、weather、target-density、scene-fold 和 sensor noise 分层。常规 scene splits 保持 accepted set clean；sensor noise 行明确显示边界扰动后会 collapse。

第二，为什么不是 learning 替代。Stage18A 用相同 pre-writeback features 审计 linear logistic、MLP 和 Stage17 acceptance field。Stage18B 又加入 class-balanced focal classifier、pairwise ranker 和 energy-difference model。pairwise ranker 在 full audit 上打平 332/0/0，但没有在零污染下超过 rule；其他强学习对照更保守或召回更低。因此当前只能写 rule 未被严格支配，不能写 learning 永远不行。

第三，规则是不是任意 heuristic。Stage10.22 把 Stage18B 的 leave-one-out ablation 对齐到 Stage10.19 final lock，生成最终主文表。移除 semantic、temporal、multi-camera、projection 或 risk veto 都会引入 harmful 或 no-risk，说明 clean accept 依赖完整结构化 certificate，不是单个阈值调出来的结果。

第四，332/0/0 是否过度保守。Stage18A 的 bucket promotion curve 显示，第一个简单放松就从 332/0/0 变成 487 accepted，其中 155 个是 no-risk。Stage18B 的边界扰动显示 feature/projection/pose jitter 和 candidate swap 会迅速产生 unsafe accepted rows。这个结果支持“边界很硬”的写法，但不能写成真实世界零风险。

Stage10.23/10.24 把低召回的解释补齐：定量审计说明 missed beneficial 与 harmful/no-risk 混叠，定性 case panel 让 reviewer 直接看到为什么正证据不足以释放候选、为什么 no-risk 不能当 safe success。Stage10.24 的角色是 illustration，不是新 policy 或新统计证据。

第五，理论表述是否过强。Stage18A/18B 只写有限命题：在当前 68,298 候选池和已审计规则/学习模型族内，CalibGuard-Rule 未被严格支配。不能写全局最优、真实零风险或 universal non-learnability。

第六，泛化是不是已经成立。Stage18C 明确给出历史否定边界：MV2D 是 camera-sensitive detector，但当前只证明了 CalibGuard patch 会改变 `lidar2img` 几何张量，没有证明 MV2D detection output 随外参写回变化。Stage20-B 把第二下游改成 D0-D5 ladder 后，MV2D 和 PointPainting-style 只到 D1：一个是几何契约通过但 runtime-output blocker，另一个是 painted feature 会变但没有 detector boxes。Stage20-C0 进一步确认本地没有真实 PointPainting detector consumer，因此仍不能写 D2 output sensitivity。早期 I2PNet 实验轴也因 candidate semantics 和 compatible subset 阻塞。Stage18F/G/H/I 修复的是 I2PNet-natural 的真实上游池、direct labels 和冻结策略审计：可以写 I2PNet-natural supplement-level frozen-policy evidence，不能写跨检测器泛化已成立，也不能把它合入 Stage10 主表。

第七，模拟协议会不会被 reviewer 认为 GT 泄漏。Stage18D 明确分开 construction/offline labeling 和 policy execution：`reference_used_for_policy_execution=false`，`downstream_used_for_policy_execution=false`，`labels_used_for_policy_execution=false`，`stage18d_accept_merged_into_main_table=false`。I2PNet-sim 固定 `T_prop=pred`，只用 pred semantics sanity audit 决定 convention；GT-perturb-sim 用 paired reverse direction 和 `construction_type`，真正的 `offline_effect_label` 只由 `Delta H = H(T_prop) - H(T_base)` 决定。

第八，真实多上游是不是已经成立。Stage18E 固定第一阶段下游为 OpenPCDet-BEVFusion，把 BEVCalib-natural、I2PNet-natural 和 UniCalib-natural 放进同一套 manifest / ladder 审计。当前只有 BEVCalib-natural 是 `G3_frozen_zero_shot` 主锚点；Stage18F/G 后 I2PNet-natural 已达到 trainval upstream pool U3，Stage18H 给出 full direct-writeback labels，Stage18I 给出 frozen-policy supplement accept set；UniCalib-natural 仍是 `G0_blocker`。安全写法是“真实多上游评估门和降级阶梯已经建立，I2PNet-natural 上游池和 frozen-policy 补充审计已物化”，不能写成真实多上游泛化整体成功。

### 13. 深度分支的当前缺口

当前深度分支的缺口不是模型规模，而是四个已观测问题。

第一，representation。现有分数表达没有保留足够的 token-level / set-level 局部结构，多相机、时序和语义变化被压成少数统计量后，安全边界没有扩张。

第二，risk separation。现有学习审计显示 harmful 和 no-risk contamination 很快出现在 top-k 前缀里，只优化 beneficial recall 会污染 accept set。

第三，abstention。`defer` 是 CalibGuard 的一等决策。现有学习分支没有形成比 frozen rule 更干净的 accept/defer 分离。

第四，calibration。Stage17 calibrated set 只有 4/0/0，uncalibrated top-332 被污染。当前学习分支没有形成可替代的 calibrated accept set。

### 14. 读完整方法时最容易误解的点

下面这些误解会直接导致论文 claim 写偏。

- 332/0/0 证明的是当前冻结规则找到了 observed-clean high-precision subset，不能理解为所有风险都消失。
- `defer` 属于安全控制的一部分，不能理解成单纯失败输出。
- no-risk 没有形成明确写回收益，不能当作“可以接受”。
- 多相机证据需要和风险证据一起读，它也可能带来相机间冲突。
- 深度学习分支还没有达到替代 CalibGuard-Rule 的证据标准。
- 早期 I2PNet blocker 来自 candidate semantics mismatch，不能写成 CalibGuard 方法泛化失败；Stage18I 只支持 I2PNet-natural rank0 full pool 的补充审计，不等于所有第二上游问题都解决。
- 第二下游仍未建立 detection-output sensitivity；Stage20-B/C0 只定位到 MV2D / PointPainting D1 contract evidence 和其他候选 D0 asset/runtime blocker，不能写成跨检测器泛化已成立。

### 15. 实现思路：一行候选如何流过系统

从实现角度看，CalibGuard 围绕“候选外参行”组织。每一行候选至少包含 scene、sample、camera、当前外参、候选外参和对应传感器观测。所有证据、标签和策略结果都挂在这行候选上。

完整流动顺序如下。

起点是上游方法产生候选。对同一个样本，系统保留 `T_i^cur` 和 `T_i^cand`，并给这对外参一个稳定的候选 ID。这个 ID 贯穿全链路证据和审计，防止不同阶段把样本对错。

第二步，构建写回前证据。系统读取图像、LiDAR、相机内参、当前外参和候选外参，把 LiDAR 点分别投影到 current 和 candidate 图像坐标，再计算语义转移、目标/结构支持、free-space 风险、相机可见性、时序稳定性和证据缺失情况。这一步只产生 `X_i^pre` 的派生证据，不读取 effect label 或下游检测结果。

第三步，离线构建 effect label。系统另外运行下游评价，比较 current 和 candidate 写回后的风险差异，得到 `y_i in {beneficial, harmful, no-risk}`。这一步只服务于训练、审计和论文统计，不能参与执行时的 `pi(X_i^pre)`。

第四步，策略只看写回前证据。CalibGuard-Rule 根据 `X_i^pre` 的证据 bucket 输出 `accept / defer / reject_diagnostic`。如果证据缺失、风险冲突或 secondary risk 出现，即使有局部正证据，也不能进入 R0-safe accept。

第五步，用离线标签审计策略。策略输出后，才把 `pi(X_i^pre)` 和 `y_i` 对齐，统计 accepted beneficial、accepted harmful 和 accepted no-risk。这一步回答“方法做得好不好”，不改变策略。

这个流程可以写成：

```text
candidate row
  -> pre-writeback evidence X_i^pre
  -> policy decision pi(X_i^pre)
  -> offline audit with y_i
  -> accepted-label counts
```

这也是为什么 README 反复区分“写回前证据”和“离线评价证据”。如果把第三步提前给策略看，332/0/0 就会变成标签泄漏结果。

### 16. 实现思路：为什么要保留冻结表和审计表

这个工作区没有把最终结论只存在一段文字里，而是用几类表互相约束。

- 候选表：说明 full pool 里有哪些候选，候选来自哪里，current/candidate 的语义是什么。
- 证据表：说明每个候选在写回前能看到哪些语义、投影、时序、多相机和风险证据。
- policy table：说明冻结规则对每个候选输出什么动作。
- audit summary：说明动作和离线 effect label 对齐后得到什么计数。
- split / baseline / ablation 表：说明 332/0/0 是否只来自偶然切分，直接写回和放宽策略会不会污染。
- final locked audit：把逐候选 `T_base / T_prop / action / bucket / offline_label / DeltaH`、方法表和 sha256 manifest 固定到同一份报告里。
- claim contract：说明 README、`state.md`、论文包和输出结果有没有把边界写错。

这种实现方式的目的很直接：防止结果漂移。当前审计约束是：策略、阈值或学习分支发生变化时，对应 full audit 和 claim contract 会重新定义证据状态；先看 full 结果再倒推规则不属于当前主结果协议。

### 17. 实现思路：为什么 README 不列出所有脚本

README 的角色是解释工作区的研究判断和证据边界，不是文件清单。文件清单放在 `artifact_index.md`。README 解释每类产物在研究里承担什么角色。

当前文档关系：

1. README 记录问题、方法、数学定义、当前结果和边界。
2. `state.md` 记录当前事实、证据边界和已验证状态。
3. `artifact_index.md` 记录对应阶段的 canonical outputs。
4. `worklog.md` 记录关键历史，只保留会影响判断的研究转折。
5. `outputs/` 里的 JSON / CSV / Markdown 结果记录数字来源。
6. `scripts/` 记录对应审计的生成逻辑。

这种顺序能避免两个错误：一是只看 README 就把边界写大；二是直接看脚本和输出，反而看不懂这些产物服务于哪个研究问题。

### 18. 当前 README 仍然故意不覆盖的内容

为了让 README 保持研究说明书的角色，下面内容不会在正文里逐项展开：

- 每个中间 smoke 文件的完整字段。
- 每个候选的逐行证据值。
- 每个脚本的参数和调用细节。
- 所有历史失败分支的完整日志。
- 论文 LaTeX 的排版细节。

这些内容没有被忽略，位置在 `artifact_index.md`、`outputs/`、`scripts/` 和 `paper/cvpr2027/` 中。README 覆盖它们的研究意义和结论边界，不复制所有原始产物。

## Stage 0：确定系统位置

### 目的

Stage 0 回答 CalibGuard 在系统里的位置。它不承担上游标定网络或 3D 检测器的角色，只负责候选外参写回前的风险判断。

### 原理

外参在线更新可以分成两件事：

- 上游方法提出候选外参。
- 写回前控制器判断候选是否值得进入车辆系统。

CalibGuard 只做第二件事。这样可以把“候选是否看起来更准”和“候选写回后是否安全”分开讨论。

### 当前结论

系统位置已经固定：CalibGuard 输出 `accept / defer / reject`。当前证据不支持把它改写成上游标定器或下游检测器。

## Stage 1：固定真实数据和样本范围

### 目的

Stage 1 固定真实数据基础。外参写回风险只有放在真实街景、真实稀疏点云和真实下游检测里，才有研究意义。

### 当前数据基础

- 使用 nuScenes trainval。
- 使用相机图像、LiDAR 点云、相机内参、当前外参、候选外参和相邻关键帧。
- 10-sweep 检测输入可用。
- 同一 scene 内连续帧窗口可用。

### 当前结论

当前方法有真实数据基础。边界是：这些证据只支撑当前 nuScenes 主线，不能直接写成跨数据集泛化已经成立。

## Stage 2：生成候选外参

### 目的

CalibGuard 需要判断的对象是候选外参。没有候选外参，就没有写回风险控制问题。

### 当前候选源

- BEVCalib 是当前主候选源，候选缓存有 68,298 行。
- I2PNet 是第二候选源轴，已有 34,149 个 nuScenes trainval samples 的 natural-current 上游候选池，另有历史 val-only 指标和候选相关产物。
- UniCalib 被保留为第三候选源轴，但当前没有 official / near-official 候选 manifest。

### 当前结论

选定候选来源已复现、可审计。边界是：BEVCalib 是当前唯一主结果候选源；I2PNet recovery cache 不能写成 I2PNet-natural 跨源泛化；UniCalib engineering reconstruction 不能写成 official reproduction。

## Stage 3：固定下游评价对象

### 目的

CalibGuard 不能在执行时偷看下游检测结果，但研究评价需要知道候选外参写回后对感知有没有伤害。因此 Stage 3 固定下游评价对象。

### 当前评价对象

下游评估以 OpenPCDet-BEVFusion 等 3D 检测流程为主。下游结果只用于离线评价和 effect labels，不进入写回前输入。

### 当前结论

下游评价标尺已经固定。边界是：下游检测器不属于 CalibGuard 的组成部分，不能把检测结果或检测器内部特征放入执行输入。

## Stage 4：建立直接写回风险基准

### 目的

Stage 4 回答一个基础问题：如果直接相信上游候选外参并写回，会发生什么。

### 原理

对每个候选外参，比较 current 和 candidate 写回后的下游表现。这个阶段只记录原始事实，不决定策略。

如果把直接写回看成一个策略，它就是 `pi_all(X_i^pre) = accept`。离线审计再计算 `H_i(T_i^cand)` 和 `H_i(T_i^cur)` 的差值，得到每个候选的 effect label。这个基准的作用是证明“全接受”会发生什么，而不是给 CalibGuard 提供执行输入。

### 当前结果

full 68,298 个候选中，直接写回包含 5,229 beneficial / 4,334 harmful / 58,735 no-risk。

### 当前结论

直接写回风险很大。这个结果支撑 CalibGuard 的必要性：上游候选不能默认写回。

## Stage 5：构建 effect labels

### 目的

Stage 5 把 Stage 4 的原始比较转成可审计标签：beneficial / harmful / no-risk。

### 原理

先固定主风险函数，再看候选外参相对当前外参让风险变好、变坏，还是没有形成写回收益。标签只服务于离线评价、训练审计和论文统计。

形式上，effect label 是一个离线函数：

```text
y_i = label(Delta H_i)
Delta H_i = H_i(T_i^cand) - H_i(T_i^cur)
y_i in {beneficial, harmful, no-risk}
```

CalibGuard 训练或审计可以读取 `y_i`，但执行时的 `pi(X_i^pre)` 不能读取 `y_i`。这条分离是防止标签泄漏的核心。

### 当前结论

effect labels 已冻结。它们不能进入 CalibGuard 执行输入。离线监督实验只在训练阶段使用标签，并记录 split、calibration 和 held-out audit；full audit 不作为调参集。

## Stage 6：冻结写回前输入边界

### 目的

Stage 6 是整个课题最重要的边界。它规定 CalibGuard 执行时能看什么，不能看什么。

### 允许输入

- 当前外参和候选外参。
- 原始图像和 LiDAR。
- 冻结语义区域。
- LiDAR 点投影到图像后的几何变化。
- 多相机可见性和支持度。
- 同一 scene 内的连续帧证据。
- 写回前可计算的不确定性和证据完整性。

可以写成：

```text
X_i^pre = {
  I_t, P_t, K,
  T_i^cur, T_i^cand,
  semantic regions,
  projection changes,
  multi-camera visibility,
  temporal window evidence,
  pre-writeback uncertainty
}
```

### 禁止输入

- GT box。
- effect labels。
- 下游检测结果。
- 下游模型内部特征。
- prior policy action 或 prior policy probability。
- 任何需要先写回 candidate 才能获得的信息。

禁止集合可以写成：

```text
X_i^forbidden = {
  GT boxes,
  effect label y_i,
  downstream metrics H_i(T),
  downstream model features,
  previous policy action/probability,
  post-writeback-only observations
}
```

合法控制器必须满足 `pi_i = pi(X_i^pre)`，不能依赖 `X_i^forbidden`。

### 当前结论

Stage 6 已冻结。当前所有规则方法和深度学习方法均以这条边界为执行约束。

## Stage 7：冻结语义区域

### 目的

语义区域帮助 CalibGuard 理解投影变化落在什么位置。例如目标区域、结构区域、free-space 区域对风险含义不同。

### 原理

LiDAR 点投影到图像上后，current 和 candidate 可能落入不同语义区域。候选外参如果把点从合理目标区域移动到不合理区域，可能意味着写回风险。

记冻结语义分割函数为 `S_c(u)`，其中 `c` 是相机，`u` 是图像坐标。对同一个 LiDAR 点，current 和 candidate 会产生 `S_c(u_cur)` 与 `S_c(u_cand)`。如果大量点从 target / structure 区域转入 free-space、low-confidence 或边界损伤区域，风险证据会增强；如果点更稳定地落入目标相关区域，正证据会增强。

### 当前结论

语义区域可用，但单独语义证据有限。它需要和投影几何、时序稳定性、多相机支持一起使用。

## Stage 8：固定时序窗口

### 目的

单帧证据容易偶然。Stage 8 检查同一场景内前后帧是否可用，用来判断候选外参带来的变化是否稳定。

### 原理

如果候选只在单帧看起来好，但连续帧不稳定，写回风险会更高。时序窗口提供了写回前可见的稳定性证据。

对候选 `i`，可以把同一场景内的窗口写成 `W_i = {t-k, ..., t, ..., t+k}`。CalibGuard 比较每个时间点的投影变化 `Delta u_{i,t}` 和语义转移，再聚合成时序稳定性证据。稳定正证据会支持 accept；单帧强、跨帧弱或跨帧冲突会推向 defer。

### 当前结论

连续帧窗口可用，支撑语义时序证据审计。边界是：时序覆盖证明数据基础可用，不直接证明方法效果。

## Stage 9：寻找写回前证据

Stage 9 是证据探索阶段。它不断尝试回答：哪些写回前证据能区分 beneficial、harmful 和 no-risk。

### Stage 9 v2 / Gain_v2：冻结失败诊断基线

早期语义时序证据形成了 Stage 9 v2 / Gain_v2。它能提供一些信号，但无法在普通分布上打开干净的全量安全写回。

当前结论：Stage 9 v2 / Gain_v2 是冻结失败诊断基线，用来说明简单语义时序证据不足。

### Stage 9 v3-v4：几何和 3D occupancy

v3 尝试 R-aware 几何证据，v4 尝试 multi-sweep 3D occupancy。它们说明几何证据有一定信号，但仍不能稳定区分 clean beneficial 和 harmful/no-risk。

当前结论：几何分支提供辅助理解，但没有打开 Stage 10 所需的安全门。

### Stage 9 v5-v5.5：full-sensor、local patch、dense token 和可见性归因

v5 系列逐步加入更细的图像-LiDAR 对齐、dense correspondence、token-set 表达和 missed beneficial 可见性分析。它们揭示了一个重要问题：压缩统计特征会丢失局部结构，beneficial 正证据和 harmful/no-risk 仍然纠缠。

当前结论：dense token 有价值，但当时还没有形成可直接写回的 clean accept 规则。

### Stage 9 v6：非前视语义

Stage 9 v6 补入非前视语义。它证明 missed beneficial 里有大量候选在非前视相机中更可见，多相机证据确实有用。

当前结论：Stage 9 v6 说明非前视语义能提供有用正证据，但风险 veto 和 positive evidence 还没有在普通分布上同时保住，所以不能直接支撑 full 68,298 安全写回。

### Stage 9 v6.1 / v6.1+

v6.1 把多相机正证据和 camera-wise risk-tail veto 合在一起，小范围上可以做到接近安全的 prototype。v6.1+ 做 remaining harmful autopsy、no-risk decomposition、negative controls 和 bootstrap。

当前结论：这一步足够支撑小范围 Stage 10 prototype，但不能写成全量策略完成。

## Stage 10：形成当前冻结主结果

Stage 10 是当前工作区最核心的阶段。它把前面的证据探索收束成 policy，并把 policy 推到 full 68,298。

### Stage 10 small-scope prototype

先在 Stage 9 v6 覆盖的小范围候选上做 `accept / defer / reject_diagnostic`。小范围结果能达到 18 beneficial / 0 harmful / 2 no-risk 左右的干净雏形，但范围太小。

### Stage 10.1-10.7：普通分布扩展和失败诊断

把小范围规则扩到 ordinary 1,950 后，污染明显出现：accept 里混入 harmful 和 no-risk。Stage10 审计把污染拆成 risk-tail captured but gate ignored、positive evidence misleading、R-conflict harmful、secondary-risk no-risk 等类型。

这一段的意义是找出失败结构，不能急着放宽阈值。

### Stage 10.8：冻结 paper-facing policy

Stage 10.8 固定了一个保守策略：严格 accept 少数 R0-safe rows，其余 missing evidence、risk-conflict、secondary-risk 和 low-confidence 多数 defer。

### Stage 10.12：full 68,298 frozen transfer

这是当前主结果来源。冻结 policy 推到 full 68,298 后，得到：

- R0-safe accept：332 beneficial / 0 harmful / 0 no-risk。
- 大量候选进入 defer。
- 缺失证据全部 defer。
- 规则和阈值没有在 full pool 上重新搜索。

### Stage 10.13-10.15A：解释低召回和 recovery pool

full defer 中还有很多 beneficial。工作区检查过是否能从 defer 里恢复更多 accept。结果显示 recovery pool 混有 harmful 和 no-risk：

- combined recovery pool：43 beneficial / 35 harmful / 304 no-risk。
- 最好的 zero-harm 子空间仍只有 7 beneficial / 0 harmful / 13 no-risk。

当前结论：不能直接释放 recovery pool，也不能简单降低阈值。

### Stage 10.16：split robustness

把 332/0/0 按 day/night、rain/normal、scene split、相机支持、candidate magnitude 等维度拆开。有 accept 的 split 保持 0 harmful / 0 no-risk。

边界：split robustness 增强可信度，但不能写成全场景强泛化证明。

### Stage 10.17：baseline / ablation

直接写回和放宽规则都会污染：

- direct writeback：5,229 beneficial / 4,334 harmful / 58,735 no-risk。
- naive Gate F full transfer：604 / 510 / 5,689。
- intermediate rule full transfer：354 / 271 / 3,265。
- frozen CalibGuard-Rule：332 / 0 / 0。

当前结论：保守策略的意义在于阻止 harmful/no-risk 写回，不在于高召回。

### Stage 10.18：论文主表整理

Stage 10.18 把主结果、split robustness、baseline / ablation 和 recovery boundary 整合成 paper table 和 Results draft。

### Stage 10.19-10.20：final lock 和 accepted-update 非平凡性

Stage10.19 把 full 68,298 候选、冻结 policy、逐候选 `T_base / T_prop / action / bucket / offline_label / DeltaH` 和 hash trail 锁到同一份 final audit。

Stage10.20 只读 Stage10.19，审计 332 个 accepted beneficial 是否只是很小扰动或 label threshold artifact。结果是：

- accepted 332 仍为 332 beneficial / 0 harmful / 0 no-risk。
- near-zero magnitude bucket 中 accepted 为 0。
- accepted rotation median 约 0.605 deg，translation median 约 0.0815 m，主 reprojection shift median 约 18.87 px。
- tightening sweep 中 `DeltaH <= -0.005` 仍保留 296/332。

当前结论：Stage 10 是 bounded-controller 论文的核心证据，也是当前所有替代分支未超过的安全锚点。Stage10.20 证明 accepted update 有实际几何变化和风险收益，不是“什么都没做”的 no-op 集合。

## Stage 11：学习分支负边界

### Stage 11.0：learning readiness

Stage 11.0 用 scene-held-out 和 OOF 风险分解检查 recovery pool 是否适合学习扩展。结果显示 first harmful rank 很靠前，top-k 里仍混入 harmful/no-risk。

当前结论：不能直接训练 recovery accept classifier 来新增 accept。

### Stage 11.1：policy distillation surrogate

Stage 11.1 尝试蒸馏冻结 policy action，而非直接学 beneficial-vs-non-beneficial。结果显示模型能复现大类 defer，但不能干净复现 accept 区域；argmax accept 会混入 harmful 和 no-risk。

当前结论：轻量学习不能替代 CalibGuard-Rule，也不能合入主表。

## Stage 12：CVPR baseline package

Stage 12 把 Stage 10 的核心证据整理成论文可用包。

### 包含内容

- risk-coverage curves。
- 方法合同和写回前输入边界。
- I2PNet / second downstream 预检。
- 统计可靠性。
- claim-evidence map。
- CVPR results addendum。

### 当前结论

Stage 12 支持 bounded-controller 稿件，但不能支撑部署级高召回、跨候选源泛化、跨检测器泛化或 learned safe expansion。

## Stage 13：泛化补强和阻塞项

### I2PNet 候选源轴

I2PNet 历史 val-only cache 已有 6,019 行候选、metric-harm rows 和 Stage5-style effect labels。Stage18F/G 进一步跑通 trainval natural-current adapter，形成 68,298 行候选、覆盖 34,149 个 samples 的上游 pool。Stage18H/I 在 rank0 common-input pool 上补齐 direct labels 和 frozen-policy audit。但 candidate semantics audit 的历史教训仍保留：I2PNet export 里的 init / pred / gt 语义和 CalibGuard current / candidate / reference 约定不能混用；natural protocol 必须用 nuScenes/OpenPCDet 当前外参作 `T_base`，用 I2PNet `pred` 作 fixed absolute `T_prop`。

当前结论：早期 I2PNet blocker 不能写成 CalibGuard 方法泛化失败；Stage18I 可以作为 I2PNet-natural supplement-level frozen-policy evidence，但不改变 BEVCalib-natural 主表。

### 第二 camera-sensitive downstream

第二 camera-sensitive downstream 仍未跑通。TransFusion-Lidar 是 LiDAR-only，不能作为相机-LiDAR 外参写回泛化证据。

当前结论：泛化轴仍是重要缺口。

## Stage 13.5：冻结 CalibGuard-Rule baseline

Stage 13.5 把当前手写规则主线固定为 CalibGuard-Rule baseline。

### 固定内容

- 主结果：332/0/0。
- missing evidence、risk-conflict、secondary-risk、low-confidence 全部 defer。
- quality bucket 只做审计。
- baseline 表固定为 direct writeback、naive / positive-only / intermediate rules 和 frozen CalibGuard-Rule。

### 当前结论

学习分支属于 side analysis，不能覆盖 CalibGuard-Rule。

## Stage 14：SSL 表示学习

Stage 14 构建自监督 token-set representation。

### 原理

训练只用写回前可见的 token-set、时序、多相机和投影证据，目标是学习候选外参的观测结构。训练不读取 R0-R5、effect labels、GT、downstream 输出或 policy action。

### 当前结果

full manifest / training rows 为 63,370，覆盖 full 68,298 中约 92.78% 的候选，并覆盖原 332 accept。

### 当前结论

SSL 表示链路可用，但表示可用不等于安全 accept 可扩展。

## Stage 15：SSL baseline-preserving audit

Stage 15 检查 SSL embedding 是否能从 defer 里找到更多 clean accept。

### 当前结果

- first harmful rank = 50。
- zero-harmful / zero-no-risk 前缀没有 beneficial。
- zero-harmful 且 no-risk <= 5 时最多只有 1 beneficial。
- verdict 是 `quality_audit_only_candidate`。

### 当前结论

SSL 不能新增 accept，不能写成 learned safe coverage improvement。

## Stage 16：observable risk manifold smoke

Stage 16 实现 observable-only offline protocol，重点检查深度分支是否遵守写回前边界。

### 检查点

- utility 不跨 scene 泄漏。
- complement mask 预先冻结。
- softmax 只在 frozen complement 内归一化。
- 原 332 accept 不进入隐式梯度路径。
- 训练不读取 R0-R5、GT、downstream metrics 或 rule decision outputs。

### 当前结果

strict complement 为空，只能用 diagnostic complement 验证链路。final audit 保留原 332/0/0，但不支持 learned expansion。

### 当前结论

Stage 16 证明实现协议可跑，不能证明 learned safe region 成立。

## Stage 16.2：freedom / identifiability audit

Stage 16.2 检查 learned score 是否真的学到了超出规则/utility projection 的新信息。

### 当前结果

- projection baseline R2 = 0.9216。
- learned-vs-projection Spearman = 0.9942。
- residual beneficial AUC = 0.502。
- broad non-core non-diagnostic pool 的 learned-score top-2 已出现 harmful。
- verdict = `C_rule_projection_sufficient_statistic`。

### 当前结论

当前 learned ordering 大部分能被已有规则/utility 投影解释。它支持边界解释，不支持 learned manifold exists 或 learned safe expansion。

## Stage 17：constrained level-set acceptance field

Stage17 实现直接 acceptance field。

### 原理

它训练 direct scalar field `F_theta = G_theta - lambda * u_theta`：

- `G_theta` 表示候选的接受能量。
- `u_theta` 表示证据不确定性。
- scene-level calibration 选择阈值。
- auxiliary logits 只用于训练和诊断。

对应的接受集合可以写成：

```text
F_theta(X_i^pre) = G_theta(X_i^pre) - lambda * u_theta(X_i^pre)
A_theta(tau) = {i | F_theta(X_i^pre) >= tau}
```

`tau` 不能在 full audit 上搜索，必须由 held-out calibration 决定。若 `tau` 太松，`A_theta` 会混入 harmful/no-risk；若 `tau` 太紧，`A_theta` 会很小。Stage17 的结果正好暴露了这个校准矛盾。

### 当前结果

- calibrated full audit：4 beneficial / 0 harmful / 0 no-risk。
- uncalibrated top-332：135 beneficial / 17 harmful / 180 no-risk。
- verdict：`not_ready_to_replace_mainline`。

### 当前结论

Stage17 已经实现，但没有达到替代主线的 hard gate。它不能新增 accept，不能合入 policy，不能改写 `paper/cvpr2027/main.tex` 的主方法。

它的价值在于给 Stage18 提供失败边界：简单 scalar field 太保守，不校准又会污染，当前审计没有得到可替代的 token-level / set-level 安全接受集合。

## Stage 18A：CVPR reviewer-risk 封口证据包

Stage18A 是 Stage18B 之前的 reviewer-risk 封口阶段。它不改变冻结 policy，不新增 accept，只读 full 68,298 policy table 和已有学习/恢复产物。

### 核心产物

- `outputs/stage18a_safety_basin_stability_report.json`
- `outputs/stage18a_safety_recall_pareto.csv`
- `outputs/stage18a_boundary_stress_curve.csv`
- `outputs/stage18a_recovery_decomposition_curve.csv`
- `outputs/stage18a_cvpr_closure_report.json`
- `outputs/stage18a_cvpr_closure_audit.md`
- `paper/cvpr2027/figures/safety_recall_pareto.pdf`
- `paper/cvpr2027/figures/contamination_emergence_curve.pdf`
- `paper/cvpr2027/figures/recovery_space_decomposition.pdf`

### 当前结果

- 主结果保持 332 beneficial / 0 harmful / 0 no-risk。
- feature-noise 固定 accept margin 保留率在 5% IQR 噪声下仍约 329--332，未出现 harmful/no-risk retained accept。
- 规则放松不是平滑收益路径：5% near-accept 放松已经引入 17 个 no-risk。
- bucket promotion 的第一步从 332/0/0 变成 487 accepted，其中 155 个 no-risk。
- same-feature linear、MLP 和 Stage17 acceptance field 都没有在已审计安全区间支配 CalibGuard-Rule。
- recovery top-k 在三个排序分数下都没有达到 20+/0/<=5 的 expansion bar。

### 论文安全写法

可以写：在当前有限候选池和已审计规则/学习模型族内，CalibGuard-Rule 的 332/0/0 accept set 未被严格支配。

不能写：CalibGuard-Rule 全局最优、learning 不可能、真实世界零风险、所有 recovery path 都被证明不可能。

## Stage 18B：CVPR reviewer-risk reduction 实验包

Stage18B 继续冻结 332/0/0 主结果，新增六类 reviewer-risk 审计：cross-distribution stability、minimal sufficiency ablation、strong learning baselines、confidence calibration、boundary hardness 和 basin geometry。

### 核心产物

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

### 当前结果

- 主结果保持 332 beneficial / 0 harmful / 0 no-risk。
- BEVCalib 主源和常规 scene splits 保持 clean accept composition；I2PNet source axis 在 Stage18B 当时仍是 blocked，Stage18I 只补充 I2PNet-natural frozen-policy evidence，不能反写成 Stage18B 的跨源泛化证明。
- 移除 semantic、temporal、multi-camera、projection 或 risk veto 都会带来 contamination。
- class-balanced focal classifier、pairwise ranker、energy-difference model 已加入对照；pairwise ranker 在 full audit 上打平 332/0/0，但没有严格超过 rule。
- accept confidence histogram 显示 rule accept 集中在高置信区间；校准指标只作为审计读数，不进入执行。
- feature/projection/pose jitter 和 nearest candidate swap 会产生 unsafe accepted rows，说明边界扰动后很快失稳。

### 论文安全写法

可以写：CalibGuard-Rule 在当前可观测特征空间里形成一个受约束的 observed-clean accept region，并且这个 region 对组件移除和边界扰动敏感。

不能写：完整跨候选源泛化已成立、真实零风险、global optimality、universal non-learnability、deployment-grade high recall。

## Stage 18C：generalization closure blocker audit

Stage18C 的目标是补第二下游和第二候选源泛化证据，但它仍然不改 332/0/0 主结果。它的执行顺序是 `18C-D0 -> 18C-D1 -> 18C-D2 -> 18C-S0/S1/S2 -> 18C-F`。当前只完成到 clean blocker：`generalization_claim_level=blocker`。

### 核心产物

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

### 当前结果

- 主结果保持 332 beneficial / 0 harmful / 0 no-risk。
- MV2D D0：静态代码合约显示 MV2D 使用 `lidar2img` / `extrinsics` / query geometry 相关链路；20/20 smoke rows 在 patch `T_cur -> T_cand` 后几何张量 hash 改变。
- MV2D 坐标公式审计通过：给定同一个 column-vector LiDAR-to-camera `T`，OpenPCDet-BEVFusion 通过 `sensor2lidar` 字段重建 `T`，MV2D 必须写 `lidar2img=K@T` 且 `extrinsics=T.T`。如果把 `T` 直接写进 MV2D `extrinsics` 字段，`lidar2img` 会错。
- MV2D D0 仍为 `D0-F`。当前环境没有可计入论文的 official MV2D inference smoke，检测输出变化没有建立，所以 `downstream2_extrinsic_sensitive=false`，metric noise floor 只生成占位 blocker，不进入 D2 主实验。当前 OpenPCDet 10-sweep info 也不是 MV2D 官方 two-frame/30f camera-sweep 输入。
- I2PNet S0/S1：candidate semantics 已检查，pose magnitude + reprojection magnitude 双门控已生成；最终 compatible rows 为 0，`i2pnet_coordinate_contract_passed=false`。
- Stage18C 没有重调阈值，没有使用标签执行 policy，没有把任何 Stage18C accept 合入主表。

### 论文安全写法

可以写：Stage18C identifies concrete interface blockers for generalization. Stage20-B audits second-downstream readiness through a D0-D5 ladder: MV2D and PointPainting-style reach only D1 contract evidence, while other candidates remain D0 asset/runtime blockers. Stage20-C0 finds no real PointPainting detector consumer, so D2 output sensitivity is still unestablished. I2PNet remains blocked until current/candidate semantics and compatible projection magnitude are repaired.

不能写：MV2D proves cross-downstream generalization；Stage20-B/C0 establishes alternative downstream output sensitivity；D1 contract evidence is D2 output sensitivity；I2PNet proves cross-source transfer；I2PNet failure proves CalibGuard generalization failure。

## Stage 18D：controlled simulated update selection

Stage18D 的目标是把问题写成更一般的 extrinsic update selection：给定 `T_base / T_prop / T_ref`，只用更新前可见证据判断是否允许从 `T_base` 切到 `T_prop`。BEVCalib-natural 仍是主结果；I2PNet-sim 和 GT-perturb-sim 是 controlled simulated switch，不等价于真实车端 online writeback。

### 核心产物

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

### 当前协议边界

- BEVCalib-natural：`claim_level=main`，主结果固定为 332 beneficial / 0 harmful / 0 no-risk。
- I2PNet-sim：`init / pred / gt` 映射为 `T_base / T_prop / T_ref`；正式 policy audit 固定 `T_prop=pred`，不按 label 或下游结果在 `pred`、`inverse(pred)`、`compose(init,pred)` 中挑结果。当前全量审计为 blocker：6,019 rows 中 evidence-ready 只有 8 rows，accept 为 0。
- GT-perturb-sim：`construction_type` 只表示 `closer_to_ref`、`farther_from_ref` 或 `similar_distance`；真正的 `offline_effect_label` 只看 `Delta H = H(T_prop) - H(T_base)`。当前全量审计为 validated_extension：136,596 paired-direction rows 中 accept 332 beneficial / 0 harmful / 0 no-risk。
- GT-perturb-sim 使用 `paired_candidate_id` 和 `direction=a_to_b / b_to_a`，同一对扰动外参形成双向 update。
- Unified I/O contract：坐标/公式/逻辑契约通过。I2PNet 的 `pred` 被固定为 absolute `T_prop`，`inverse(pred)` 和 residual compose 只作为诊断；两个下游在几何上都消费同一个 `K@T`。full runtime switch 仍未 ready，因为 MV2D 专用 30f camera-sweep info 和 official inference adapter 没物化。
- 所有 Stage18D 报告都必须保持 `reference_used_for_policy_execution=false`、`downstream_used_for_policy_execution=false`、`labels_used_for_policy_execution=false`、`policy_changed=false`、`threshold_retuned=false`、`stage18d_accept_merged_into_main_table=false`。

### 论文安全写法

可以写：Stage18D audits CalibGuard as a pre-update risk-control rule under natural and controlled simulated update-selection protocols; simulated protocols are reported as extension or limitation evidence with separate `claim_level`.

不能写：Stage18D 修复了 Stage18C；Stage18D 证明真实在线部署泛化成功；Stage18D 结果可以合并到 Stage10.12 主 policy table。

## Stage 18E：真实多上游接入 scaffold

Stage18E 的目标是把“多个真实上游能否进入同一条 CalibGuard 链路”变成可审计问题。它不改变 BEVCalib-natural 主结果，也不把 simulated protocol 写成真实泛化。第一阶段固定下游为 OpenPCDet-BEVFusion，只测试上游来源是否能合法进入 `T_base / T_prop / T_ref -> X_pre -> CalibGuard -> offline audit`。

### 核心产物

- `outputs/stage18e_multi_upstream_generalization_report.json`
- `outputs/stage18e_multi_upstream_contract_audit.csv`
- `outputs/stage18e_multi_upstream_generalization_ladder.csv`
- `outputs/stage18e_multi_upstream_manifest_smoke.jsonl`

### 当前协议边界

- BEVCalib-natural：`G3_frozen_zero_shot`，主锚点保持 332 beneficial / 0 harmful / 0 no-risk。
- I2PNet-natural：`G1_adapter_compatible`。Stage18F 已用 nuScenes/OpenPCDet CAM_FRONT 当前外参作为 `T_base`、I2PNet `pred` 作为 absolute `T_prop`，生成 68,298 行 trainval natural-current manifest，覆盖 34,149 个 samples；其中 4,918 行通过几何 compatible subset。Stage18I 另行在 rank0 full common-input pool 上完成 frozen-policy supplement audit。I2PNet prediction cache 只是 `T_prop` 来源，不能直接当成 natural-current cross-source transfer。
- UniCalib-natural：`G0_blocker`。只有 official / near-official reproduction 才能进入主表或补充表；自行补条件生成的候选只能标成 engineering reconstruction。
- 新上游主表成功门槛保持 accepted harmful = 0、accepted no-risk = 0，且 clean accepts 至少 20 个。若 G3 zero-shot 失败，只能按 G2 calibrated transfer、G1 adapter-compatible、G0 blocker 降级。

## Stage 18F：I2PNet-natural materialization

Stage18F 的目标是把 I2PNet-natural 从缺 manifest 的 G0 推到合法 adapter，而不是证明第二上游已经成功泛化。它保持 BEVCalib-natural 的 332/0/0 主锚点不变，不改 CalibGuard-Rule，不重调阈值，不改 Stage10.12 主表。

### 核心产物

- `outputs/stage18f_i2pnet_natural_candidate_manifest.csv`
- `outputs/stage18f_i2pnet_natural_contract_audit.csv`
- `outputs/stage18f_i2pnet_natural_magnitude_bins.csv`
- `outputs/stage18f_i2pnet_natural_compatible_subset_manifest.csv`
- `outputs/stage18f_i2pnet_natural_transfer_report.json`

### 当前协议边界

- `T_base` 来自 nuScenes/OpenPCDet CAM_FRONT 当前系统外参，不使用 I2PNet artificial init。
- `T_prop` 固定为 I2PNet prediction 的 absolute lidar-to-camera `pred`，不按 labels 或 downstream metrics 选择 convention。
- `T_ref` 只用于离线审计，不进入 policy execution。
- 全量 68,298 行 I2PNet-natural trainval manifest contract 通过，覆盖 34,149 个 samples；4,918 行通过 p99 pose + reprojection compatible subset。
- full direct-writeback effect-label audit 已由 Stage18H 物化；frozen policy audit 已由 Stage18I 在 rank0 full common-input pool 上物化，结果是 186 beneficial / 0 harmful / 0 no-risk。Stage18F 自身仍只是 materialization stage，不执行 frozen policy，也不改变 Stage18E ladder 的主锚点定义。

### 论文安全写法

可以写：Stage18E/F/G establishes the contract, fallback ladder, and full trainval upstream pool for real multi-upstream evaluation. BEVCalib-natural remains the only Stage10 main-anchor source, while I2PNet-natural is trainval-pool ready and has Stage18H direct-label plus Stage18I frozen-policy supplement evidence.

不能写：Stage18E/F 已经证明真实多上游泛化；I2PNet-sim 等价于 I2PNet-natural；I2PNet-natural 的 G1 adapter-ready 等价于 Stage10 主表扩展；UniCalib engineering reconstruction 等价于 official reproduction。

## Stage 18G：Universal upstream pool protocol

Stage18G 的目标是把“上游泛化比较用哪批输入”一次性锁死。`target_common_input_pool` 固定为 BEVCalib-natural 已覆盖的完整 nuScenes trainval 输入：34,149 个 CAM_FRONT/LIDAR_TOP samples。这个目标池不随第二上游覆盖率变化；I2PNet-natural 现在通过真实 trainval `T_prop` 覆盖完整目标池。

### 核心产物

- `outputs/stage18g_universal_upstream_pool_manifest.csv`
- `outputs/stage18g_upstream_pool_coverage_audit.csv`
- `outputs/stage18g_upstream_pool_missing_samples.csv`
- `outputs/stage18g_common_input_candidate_manifest.csv`
- `outputs/stage18g_universal_common_input_protocol_report.json`

### 当前协议边界

- 主比较每个上游每个 sample 只允许 1 个 rank-0 candidate；BEVCalib 第二候选只进 native supplement。
- BEVCalib-natural 覆盖 34,149 / 34,149 个 target samples，级别是 `U3_full_common_input_ready`。
- I2PNet-natural 覆盖 34,149 / 34,149 个 target samples，级别是 `U3_full_common_input_ready`。
- UniCalib-natural 尚无合法 manifest，级别是 `U0_blocker`。
- 当前 BEVCalib-I2PNet pairwise common-input pool 已 ready；Stage18H 已完成 full direct-writeback effect labels，Stage18I 已完成 frozen-policy supplement audit。full upstream generalization 仍不能扩展到 UniCalib 或第二下游。

### 论文安全写法

可以写：Stage18G fixes the target common-input pool at 34,149 samples and shows that I2PNet-natural now covers the full pairwise upstream pool with real trainval `T_prop`.

不能写：I2PNet-natural 的 U3 pool ready 已经证明完整上游泛化；复制、扰动或重命名 `T_prop` 可以补齐缺失样本；G1 adapter-ready 等价于 G3 zero-shot transfer。

## Stage 18H：I2PNet-natural direct writeback effect-label audit

Stage18H 只问一个问题：在 Stage18G 固定的 34,149 个 common-input samples 上，I2PNet-natural 的 rank0 `T_prop` 如果直接写回，会产生多少 beneficial / harmful / no-risk。它不执行 CalibGuard policy，不调 threshold，不改 Stage10 主表；Stage18I 是独立 frozen-policy audit。

当前 canonical 主池来自 `outputs/stage18g_common_input_candidate_manifest.csv` 中 `protocol=I2PNet-natural`、`candidate_rank=0` 的 34,149 行。OpenPCDet-BEVFusion 10-sweep metric-harm 已全部物化，direct-writeback labels 为 2,521 beneficial / 3,848 harmful / 27,780 no-risk，说明 I2PNet-natural 直接写回已经出现大量 harmful/no-risk 风险。Stage18H 是 full direct-writeback result；frozen-policy transfer result 由 Stage18I 单独记录。

核心输出：

- `outputs/stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl`
- `outputs/stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl`
- `outputs/stage18h_i2pnet_natural_metric_harm_audit.json`
- `outputs/stage18h_i2pnet_natural_effect_labels.csv`
- `outputs/stage18h_i2pnet_natural_direct_writeback_audit.csv`
- `outputs/stage18h_i2pnet_natural_magnitude_bins.csv`
- `outputs/stage18h_i2pnet_natural_compatible_subset_diagnostic.csv`
- `outputs/stage18h_i2pnet_natural_effect_label_report.json`
- `outputs/stage18h_i2pnet_natural_effect_label_audit.md`

direct writeback audit 同时保留三行，避免把比较口径混在一起：BEVCalib 68,298 full anchor 是 5,229 beneficial / 4,334 harmful / 58,735 no-risk；BEVCalib rank0 comparable pool 是 2,609 / 2,167 / 29,373；I2PNet rank0 Stage18H full pool 是 2,521 / 3,848 / 27,780。compatible subset 只是诊断：rank0 compatible subset 为 2,463 行，结果是 135 beneficial / 140 harmful / 2,188 no-risk；Stage18F native 4,918 compatible rows 只作为参考计数。

可以写：Stage18H materializes a full I2PNet-natural direct-writeback effect-label audit on the fixed rank0 common-input pool, and the 34,149-row pool contains 3,848 harmful and 27,780 no-risk direct writebacks.

不能写：Stage18H 自身证明 CalibGuard zero-shot transfers to I2PNet-natural；Stage18H 是 frozen-policy audit；compatible subset 参与了 convention 选择。

## Stage 18I：I2PNet-natural frozen-policy audit

Stage18I 只问 frozen CalibGuard-Rule 在第二真实上游的同一批 rank0 common-input rows 上会怎样。它读取 Stage18H 的 34,149 行 direct metric-harm manifest，物化 full pre-writeback evidence，并执行冻结 Stage10 policy。Stage18H labels 只在最终 audit 中用来数 beneficial / harmful / no-risk；policy execution 不读取 labels、GT 或 downstream results。

核心输出：

- `outputs/stage18i_i2pnet_natural_run_report.json`
- `outputs/stage18i_i2pnet_natural_policy_transfer_raw_report.json`
- `outputs/stage18i_i2pnet_natural_frozen_policy_table.json`
- `outputs/stage18i_i2pnet_natural_frozen_policy_audit.csv`
- `outputs/stage18i_i2pnet_natural_bucket_composition.csv`
- `outputs/stage18i_i2pnet_natural_magnitude_evidence_shift.csv`
- `outputs/stage18i_i2pnet_natural_compatible_diagnostic.csv`
- `outputs/stage18i_i2pnet_natural_transfer_report.json`
- `outputs/stage18i_i2pnet_natural_transfer_audit.md`

当前 full result：canonical full pool 为 34,149 行，direct-writeback label baseline 仍是 2,521 beneficial / 3,848 harmful / 27,780 no-risk。冻结 policy 的 `R0_safe_accept` 为 186 行，全部是 beneficial，harmful 为 0，no-risk 为 0，missing label 为 0。`transfer_status=clean_transfer_with_supplement_level_coverage`。

bucket 口径必须固定：Stage18I 只把 `R0_safe_accept` 计为 accepted。`high_conf_quality_candidate`、`quality_audit_bucket`、`secondary_risk_defer`、`risk_conflict_defer`、`reject_diagnostic` 和普通 defer 全部只作诊断。compatible subset 也只作诊断：Stage18H rank0 compatible subset 为 2,463 行，direct labels 为 135 beneficial / 140 harmful / 2,188 no-risk，其中 frozen policy accept 5 行且全部 beneficial；Stage18F native compatible rows 为 4,918，只是参考计数，不能和 2,463 混用。

可以写：Stage18I materializes a frozen-policy audit on the full 34,149-row I2PNet-natural rank0 common-input pool, with `policy_changed=false`, `threshold_retuned=false`, and 186 beneficial / 0 harmful / 0 no-risk accepted under `R0_safe_accept` only.

不能写：Stage18I 修改 Stage10 main table；Stage18H labels 进入 policy execution；high-confidence 或 quality buckets 也算 accepted；compatible subset 替代 full pool；I2PNet-natural supplement evidence 证明真实多上游或跨检测器泛化整体成立。

## Stage 20-B：second-downstream replacement screening

Stage20-B 是在 MV2D Stage20-A blocked 之后开的第二下游 readiness ladder。它不再只写 pass/blocker，而是把候选分成 D0-D5：

- D0：asset/runtime blocker。
- D1：geometry/feature contract compatible，但没有 detection boxes。
- D2：boxes materialized，同一 `T` repeat stable，`T_perturb` 的 box 变化超过 repeat noise。
- D3：metric noise floor 和 downstream effect labels 可构造。
- D4：frozen policy 在 pilot labels 上 observed-clean。
- D5：full pool labels + frozen audit，可支撑 strong cross-detector evidence。

Stage20-B 不做 full transfer，不做 full-val，不训练模型，不改 Stage10 policy，也不把任何结果合入 332/0/0 主表。旧 B0/B1/B2/B3 字段保留为兼容字段，paper-facing 读法看 D-ladder。

当前结果是：

- MV2D：`D1_geometry_compatible_runtime_output_blocker`。几何契约成立，但 official runtime 未完成稳定 prediction boxes。
- PointPainting-style：`D1_feature_contract_only`。外参 patch 会改变 painted feature signature，同一 `T` 重复稳定，但没有 detector 消费 painted points 并输出 prediction boxes。
- BEVDepth/BEVDet：`D0_asset_blocker`。本地只有 config proxy，缺 official repo/checkpoint。
- BEVFormer：`D0_asset_blocker`。缺本地 repo/checkpoint。
- MIT-BEVFusion implementation-2：`D0_runtime_dependency_blocker`。repo/config/checkpoint 在本地，但隔离 runtime 缺少 old OpenMMLab/torchpack import。

Stage20-C0 只检查 PointPainting-style 能不能接上真实 detector consumer。当前结果是 `D1_plus_consumer_blocker`：本地 BEVFusion 有 PointPainting loader hook，OpenPCDet ONCE 有 point-painting helper，但没有 nuScenes painted-feature detector config，也没有训练好的 PointPainting checkpoint；OpenPCDet-BEVFusion / TransFusion-Lidar / MIT-BEVFusion 只能作为参考 detector，不能算消费 painted features 的真实 consumer。C0 没有使用 toy boxes，没有生成 effect labels，没有执行 frozen policy。

可以写：Stage20-B/C0 audits second-downstream readiness through a D0-D5 ladder and localizes blockers to D1 contract evidence or D0 asset/runtime failures.

不能写：Stage20-B/C0 establishes alternative downstream output sensitivity；D1 contract evidence is D2；Stage20-C0 proves cross-detector generalization；Stage20-C1 metric-label pilot is ready。

## 学习/深度分支边界（Stage 14-17）

学习/深度分支不是当前主结果。这里主要指 Stage14-17，以及 Stage18A/18B 中作为对照出现的学习模型。当前已完成证据显示：

- full 68,298 上没有超过 332/0/0 的 learned accept set。
- accepted harmful = 0 与 accepted no-risk = 0 的约束仍由 frozen CalibGuard-Rule 保持。
- 原 332 accept 没有被学习分支替代。
- Stage17 calibrated set 只有 4/0/0。
- Stage17 uncalibrated top-332 存在 17 harmful 和 180 no-risk。
- 执行输入边界仍由 Stage 6 约束。

## 当前论文状态

`paper/cvpr2027/` 是 bounded-controller baseline 稿，并已接入 Stage18A/18B 的 reviewer-risk 证据。Stage18C 只能作为泛化接口 blocker 写入 limitation 或 supplement。Stage18D 可以作为 protocol extension 小表或补充材料，但不能把 simulated result 合并进 BEVCalib-natural 主表。Stage18E/F/G 可以作为真实多上游评估门、I2PNet-natural G1 adapter-compatible / U3 pool-ready 状态和 UniCalib blocker 写入 limitation、supplement 或工作区状态说明。Stage18H 可以作为 full direct-writeback risk audit；Stage18I 可以作为 I2PNet-natural frozen-policy supplement evidence。Stage20-B/C0 只能作为第二下游 D0-D5 readiness ladder 和 consumer-blocker localization。Stage22-A/B/C 只能写成 candidate-bank upper-bound 与 label-materialization audit：它证明已有候选库里存在更大的 label-aware top-m headroom，但还没有学习出可执行选择器。Stage23-A/B 只能写成 hard-boundary dataset 与 unified evidence table materialization。Stage23-C 只能写成 rank0 score diagnostic：它显示训练 split 内有干净前缀，但 held-out no-risk 污染严重，还没有形成可执行 selector。Stage23-C2 只能写成 held-out no-risk false-moat contamination autopsy：它定位 no-risk 假高分原因，不提供 executable threshold。Stage23-C3 只能写成 split-stable no-gain / evidence-informativeness diagnostic：它验证当前 no-gain head 只能轻微压低 no-risk，且会引入 harmful，不能进入 threshold selection。Stage23-C4 只能写成 legal-feature separability / representation bottleneck audit：它显示现有 legal features 有局部信号，但 held-out clean prefix 仍远不够。Stage23-L 只能写成 objective-sensitivity evidence：no-risk 不是 harmful，但也不是 beneficial；Stage23-C 在 safe-nondegrading 下 held-out top-500 为 500 safe / 0 harmful，C3 仍有 1 harmful。它们都不能改写 Stage10 主表，也不能写成完整真实多上游或跨检测器泛化已经成立。

论文安全口径：

- 可以写：pre-writeback risk control。
- 可以写：332 beneficial / 0 harmful / 0 no-risk observed-clean subset。
- 可以写：final locked audit fixes the full 68,298 BEVCalib-natural pool, frozen policy, per-candidate audit rows, and sha256 manifest。
- 可以写：Stage10.20 shows the accepted 332 updates are non-trivial in pose/reprojection magnitude and not merely near-threshold no-op updates。
- 可以写：direct writeback and relaxed baselines are contaminated。
- 可以写：within the current finite audited family, the rule is non-dominated in the observed safety regime。
- 可以写：learning branches are currently bounded, and generalization evidence is split between blockers and supplement-level I2PNet-natural audit results。
- 可以写：Stage18C is a blocker audit with `generalization_claim_level=blocker`。
- 可以写：Stage18D is controlled simulated update-selection extension evidence, not a main-table replacement。
- 可以写：Stage18E/F/G establishes a real multi-upstream evaluation gate with I2PNet-natural at G1 adapter-compatible / U3 pool-ready and UniCalib-natural still at G0/U0 blocker；Stage18H adds a full direct-writeback risk audit, and Stage18I adds frozen-policy supplement evidence for I2PNet-natural。
- 可以写：Stage20-B/C0 screens camera-sensitive downstream readiness through a D0-D5 ladder and localizes why D2 detection-output sensitivity is not yet established。
- 可以写：Stage21-A audits whether a safety certificate can be compiled automatically from pre-update primitives; current result is Fail with 0 accepted rows, so it is methodization boundary evidence rather than a replacement method。
- 可以写：Stage21-B audits whether a token-level evidence head plus calibration-only certificate can recover a clean accept region; current result is Fail with formal 0 accepted rows, while the best diagnostic clean island has only 3 calibration beneficial rows below `min_accept=20`, so it is learning-boundary evidence rather than a replacement method。
- 可以写：Stage21-C audits whether positive-island plus local-veto induction can recover a disjunctive clean certificate; current result is Fail because calibration-clean islands contaminate on held-out/full/I2PNet audit, so it supports a structure-mismatch boundary rather than method replacement。
- 可以写：Stage21-D inventories evidence utilization and gap priority without changing the frozen policy; it keeps Stage10 at 332/0/0, records BEVCalib token coverage as 64,850 / 68,298, I2PNet token coverage as 32,430 / 34,149, and separates CAM_FRONT dense tokens from five non-front camera semantic cache rows。
- 可以写：Stage22-A/B/C audits the full data-to-downstream contract, candidate-bank headroom, and I2PNet top-m label materialization without changing policy; the BEVCalib+I2PNet rank0 label-aware oracle reaches 4,586 beneficial / 0 harmful / 0 no-risk, and the top-m bank oracle reaches 6,280 beneficial / 0 harmful / 0 no-risk as an offline upper bound。
- 可以写：Stage23-A materializes hard-boundary training and audit tables from missed beneficial, unsafe neighbors, Stage21-C pollution, Stage21-E near-boundary rows, source disagreement, and evidence-missing strata; it keeps `policy_changed=false`, `threshold_retuned=false`, and `new_accepts=0`。
- 可以写：Stage23-B materializes a unified pre-writeback evidence table with 136,596 candidate rows and 34,149 rank0 relation rows; it aligns geometry, rule evidence, token/semantic availability, and same-sample source relation while keeping labels and old policy actions audit-only。
- 可以写：Stage23-C audits a rank0 Tri-safe Moat Ranker score for source arbitration; full top-500 is clean, but held-out top-500 is 77 beneficial / 0 harmful / 423 no-risk, so it is diagnostic evidence rather than a threshold-ready selector。
- 可以写：Stage23-C2 localizes held-out no-risk false-moat contamination: all 423 held-out top-500 no-risk rows fall below the calibration diagnostic threshold, with hazard/no-risk under-penalization, split-local score shift, and evidence-complete but weakly discriminative positive support。
- 可以写：Stage23-C3 trains diagnostic no-gain and evidence-informativeness heads, but the primary held-out top-500 is 80 beneficial / 1 harmful / 419 no-risk versus the Stage23-C baseline 77 / 0 / 423, so it remains a mixed diagnostic result and not a selector。
- 可以写：Stage23-C4 audits whether current legal pre-writeback features can separate beneficial from no-risk false-moat rows. The best held-out clean prefix is 36 and the best held-out top-500 still has 408 contaminated rows, so the result is `MixedNeedEvidenceAndProtocol` rather than threshold-ready evidence。
- 可以写：Stage23-L audits label-objective sensitivity. Under strict-benefit, Stage23-C held-out top-500 remains 77 / 0 / 423 and fails the beneficial-only objective; under safe-nondegrading, the same set is 500 safe / 0 harmful with benefit rate 0.154. C3 is not safer because its held-out top-500 includes 1 harmful。
- 可以写：Stage24_0 audits whether the workspace substrate is ready before RUDA work. It confirms 136,596 candidate-bank rows, 0 final top-m label missing, 0 split overlap, 0 execution feature leakage, 0 remote sync gaps for the review-critical files, and reproduces the Stage22/23 critical counts. It only authorizes Stage24-A observability-gap audit.
- 可以写：Stage24-A audits the risk-utility observability gap in pre-writeback evidence. On held-out rows, harmful-vs-safe AUC is 0.9804 and AP is 0.9180, while beneficial-vs-no-risk AUC is 0.6861 and AP is 0.1457. Low-harmful ordering gives safe prefix 7,583, but strict utility ordering gives beneficial clean prefix 0, so no-risk false moat is the main strict-benefit blocker.
- 可以写：Stage24-B audits targeted utility-realization evidence. It slightly improves beneficial-vs-no-risk held-out AUC/AP to 0.6882 / 0.1496 and suppresses 310 / 423 Stage23-C2 false-moat no-risk rows from held-out rank0 top-500, but the diagnostic top-500 still contains 85 beneficial / 10 harmful / 405 no-risk and clean prefix remains 0, so RUDA remains blocked.
- 恢复后才可以写：Stage24-B2 historical records describe a `NO_GO_RUDA` diagnostic with 0.7157 / 0.1674 and 105 / 0 / 395; the current checkout does not contain the machine family needed to use those numbers in the final paper.
- 不能写：部署级高召回在线更新。
- 不能写：完整跨候选源或跨检测器泛化已成立。
- 不能写：Stage20-B/C0 已经建立替代第二下游 output sensitivity，或可进入 Stage20-C1 metric-label pilot。
- 不能写：Stage17 或 SSL 已经替代 CalibGuard-Rule。
- 不能写：Stage21-A 已经把规则成功自动编译成可替代主方法的 certificate。
- 不能写：Stage21-B 已经学习出可替代 frozen rule 的 token evidence certificate。
- 不能写：Stage21-C 已经用 clause/veto induction 恢复出可替代 frozen rule 的 clean certificate。
- 不能写：Stage21-D 已经执行 full-res/raw-point pilot、candidate top-m selection 或第二下游 D2 output-sensitivity audit。
- 不能写：Stage22-B/C oracle 是可执行 policy、Stage22-A/B/C 已经训练 CalibGuard-v2、4,586/0/0 或 6,280/0/0 可以直接并入 Stage10 主表、或 I2PNet top-m labels 被用于 policy execution。
- 不能写：Stage23-A/B/C 已经选择新 execution threshold、已经新增 accept、已经证明 CalibGuard-v2 可执行，或 Stage23-C 可以进入 Stage23-D。
- 不能写：Stage23-C2 已经修复 Stage23-C、训练了 no-risk veto head、选择了 split-stable threshold，或允许 Stage23-D 启动。
- 不能写：Stage23-C3 已经修复 no-risk false moat、已经得到 split-stable clean prefix、已经允许 Stage23-D 启动，或已经形成 CalibGuard-v2 可执行 selector。
- 不能写：Stage23-C4 已经证明 representation bottleneck 完全成立、已经选出 executable verifier、已经允许 Stage23-D 启动，或已经新增 accept。
- 不能写：Stage23-L 把 no-risk 合并成 beneficial、改变了 Stage10/18I/23 的 policy 结果、允许 Stage23-D 启动，或证明 Stage23-C 已经是可执行 CalibGuard-v2。
- 不能写：Stage24_0 已经训练 RUDA、已经选择执行 threshold、已经新增 accept、已经把 6,280/0/0 oracle 转成 policy，或已经允许跳过 Stage24-A/24-B。
- 不能写：Stage24-A 已经训练 RUDA、已经选择 execution threshold、已经新增 accept、已经把 Stage22-C oracle 转成 policy、已经替代 frozen rule，或已经证明 deployment-grade utility recovery。
- 不能写：Stage24-B 已经训练 RUDA、已经形成 executable selector、已经选择 execution threshold、已经新增 accept、已经解决 beneficial-vs-no-risk 可分性，或已经允许进入 RUDA training。
- 不能写：Stage24-B2 已经训练 RUDA、形成 executable selector、选择 execution threshold、新增 accept、证明 strict-benefit selector 可执行、把 no-risk 写成 beneficial，或允许进入 RUDA training。
- 不能写：真实多上游泛化已成立。
- 不能写：真实风险严格为 0。

## 工作区文件怎么读

当前 active 根目录文档是 `README.md`、`task_plan.md`、`state.md`、`artifact_index.md` 和 `worklog.md`。`docs/` 下旧说明只作历史检索，不作为当前入口。

- `README.md`：完整课题说明。
- `task_plan.md`：AAAI-27 当前阶段、阻塞、冻结门和下一动作。
- `state.md`：当前事实状态、证据边界和已完成审计状态。
- `artifact_index.md`：按类别和流程顺序整理证据入口。
- `worklog.md`：关键历史记录。
- `paper/aaai2027/`：当前 AAAI-27 critical empirical 投稿主线。
- `paper/cvpr2027/`：历史 bounded-controller 证据与 provenance 来源，不是当前投稿主线。
- `reports/`：导师/组会汇报包。
- `outputs/`：所有实验结果和审计结果，保持原位。
- `scripts/`：所有生成、审计和检查脚本，保持原位。

## 当前审计状态

- Workspace consistency：ready。
- Mathematical claim contract：ready。
- Reproduction gates：ready。
- Stage18E multi-upstream scaffold：ready。
- `real_multi_upstream_generalization_ready=false`。
- Stage10.19 final locked full audit：ready。
- Stage20-B downstream ladder screening：ready=false，best_level=`B1_contract_only`，best_downstream_ladder_level=`D1_geometry_compatible_runtime_output_blocker`，D2-D5 均未成立。
- Stage20-C0 PointPainting detector-consumer check：ready=false，downstream_ladder_level=`D1_plus_consumer_blocker`，stop_reason=`real_detector_consumer_not_materialized`。
- Stage10.20 accepted update non-triviality audit：ready。
- Stage10.24 qualitative case panel：ready。
- Stage10.25 paper-facing closure audit：ready。
- Stage18I I2PNet-natural frozen-policy audit：ready，supplement-level only。
- Stage21-A safety certificate compiler：ready，result_level=`Fail`，compiled certificate accepted 0/0/0，methodization boundary only。
- Stage21-B token evidence head：ready，result_level=`Fail`，formal token certificate accepted 0/0/0；diagnostic subthreshold clean island 为 3/0/0，learning-boundary only。
- Stage21-C clause/veto grammar induction：ready，result_level=`Fail`，calibration union 为 6/0/0，但 full 为 6/1/11，I2PNet 为 3/4/17；structure-boundary only。
- Stage21-D evidence utilization inventory：ready，result_level=`DiagnosticOnly`；token coverage 为 BEVCalib 64,850 / 68,298、I2PNet 32,430 / 34,149；five non-front camera cache 为 BEVCalib 341,490 rows、I2PNet 170,745 rows；`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`。
- Stage22-A full data-to-downstream contract audit：ready；34,149 samples、136,596 native candidates、68,298 rank0 downstream packet rows；`generated_new_extrinsics=false`、`stage10_main_table_unchanged=true`。
- Stage22-B candidate-bank headroom oracle：ready；BEVCalib+I2PNet rank0 bank oracle 为 4,586/0/0，`oracle_uses_offline_labels=true`、`oracle_used_for_policy_execution=false`、`headroom_verdict=strong_headroom_stage22c_first`。
- Stage22-C I2PNet top-m label materialization：ready；34,149 / 34,149 rank1 metric-harm rows 和 effect labels 已物化，rank1 labels 为 2,502 beneficial / 3,842 harmful / 27,805 no-risk，I2PNet top-m label table 为 68,298 rows，label missing 为 0；BEVCalib+I2PNet top-m bank oracle 为 6,280/0/0，且 `policy_changed=false`、`threshold_retuned=false`、`stage10_main_table_unchanged=true`。
- Stage23-C rank0 Moat Ranker diagnostic：ready，result_level=`DiagnosticBlockedHeldoutTop500Contaminated`；full top-500 为 500/0/0，held-out top-500 为 77/0/423；`threshold_selected_for_policy=false`、`new_accepts=0`。
- Stage23-C2 held-out no-risk contamination autopsy：ready，result_level=`NoRiskAutopsyReady`；held-out top-500 no-risk autopsy rows 为 423；主要原因桶为 hazard too low、split distribution shift、positive evidence high but no actual gain、evidence complete but semantically uninformative、counterpart relation misleading；`threshold_selected_for_policy=false`、`new_accepts=0`、`new_selector_trained=false`、`stage23d_entered=false`。
- Stage23-C3 split-stable no-gain head diagnostic：ready，result_level=`NoGainHeadDiagnosticMixedStillBlocked`；primary held-out top-500 为 80/1/419，相比 Stage23-C baseline 77/0/423 只减少 4 个 no-risk、增加 1 个 harmful，held-out clean prefix delta 为 0；`threshold_selected_for_policy=false`、`new_accepts=0`、`stage23d_ready=false`、`stage23d_entered=false`。
- Stage23-C4 legal-feature separability audit：ready，result_level=`MixedNeedEvidenceAndProtocol`；最佳 held-out clean prefix 为 36，最佳 held-out top-500 contamination 为 408；C3 false-moat no-risk 为 32 suppressed、391 remained、28 new false moat，且 harmful introduced 为 1；`threshold_selected_for_policy=false`、`new_accepts=0`、`stage23d_ready=false`、`stage23d_entered=false`。
- Stage23-L label objective sensitivity audit：ready，result_level=`ObjectiveMismatchLikely`；Stage23-C held-out top-500 在 safe-nondegrading 下为 500 safe / 0 harmful，benefit rate 为 0.154，safe prefix 为 603；Stage23-C3 held-out top-500 为 80/1/419，safe prefix 为 441；`objective_changed_for_existing_results=false`、`new_accepts=0`、`stage23d_entered=false`。
- Stage24_0 workspace substrate review：ready，result_level=`SubstrateReadyForStage24A`；candidate bank 为 136,596 rows / 34,149 samples，final top-m label missing 为 0，split overlap 为 0，execution feature leakage 为 0，remote sync gaps 为 0；复现 Stage22-C 6,280/0/0、Stage23-C held-out 77/0/423、Stage23-C3 held-out 80/1/419、Stage23-C4 clean prefix 36；`ruda_training_started=false`、`stage24a_entered=false`、`new_accepts=0`。
- Stage24-A observability gap audit：ready，result_level=`ObservabilityGapConfirmedProceedStage24B`；held-out harmful-vs-safe AUC 为 0.9804，beneficial-vs-no-risk AUC 为 0.6861，safe prefix 为 7,583，beneficial clean prefix 为 0；`policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`、`heldout_used_for_training=false`。
- Stage24-B targeted utility evidence audit：ready，result_level=`TargetedUtilityEvidenceMixedStillBlocked`；beneficial-vs-no-risk held-out AUC/AP 为 0.6882 / 0.1496，held-out rank0 top-500 为 85 / 10 / 405，Stage23-C2 false moat suppression 为 310 / 423，beneficial clean prefix 为 0；`policy_changed=false`、`threshold_selected_for_policy=false`、`ruda_training_started=false`、`new_accepts=0`。
- Stage24-B2 utility realization redesign audit：machine family missing；历史记录为 `NO_GO_RUDA`、0.7157 / 0.1674、105 / 0 / 395、beneficial clean prefix 0，恢复前不得当作当前可机验结果。

这些检查通过只说明当前工作区口径一致、证据链可读。它们不代表课题已经达到 CVPR 稳定接收。
