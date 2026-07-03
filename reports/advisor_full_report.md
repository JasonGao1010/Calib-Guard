# CalibGuard 课题完整汇报

## 候选外参的写回前风险控制 —— 在线标定结果的更新选择层

**2026 年 7 月**

---

## 一、课题问题

### 1.1 背景

车载感知系统依赖相机和激光雷达（LiDAR）之间的外参——一个 4×4 的刚体变换矩阵，描述两个传感器的空间关系。车辆长期运行后，振动、温度变化、维修等因素会导致外参缓慢漂移。一旦外参不准，图像中的像素和 LiDAR 点云中的三维点就对不齐了，下游的 3D 目标检测、融合感知都会受影响。

为此，学术界提出了一系列**在线标定方法**（如 BEVCalib、I2PNet 等），它们能在车辆运行过程中，利用当前传感器数据提出新的外参候选，就像不断给出"我觉得应该换成这个新参数"的建议。

### 1.2 核心矛盾

上游标定方法关注的是"候选外参在几何上是否更合理"，但**几何上更合理不等于写回后下游感知一定变好**。一个候选可能在重投影误差上看起来更小，但写进系统之后反而让检测器漏检或误检——因为检测器是在特定外参分布下训练的，外参的变化会和检测器的内部表示发生复杂的相互作用。

换句话说，上游负责"提建议"，但**没有人负责判断这个建议是否应该被执行**。CalibGuard 填补的就是这个空白。

### 1.3 问题定义

CalibGuard 研究的问题可以精确表述为：

> 在仅使用写回前可观测证据（图像、点云、语义区域、投影几何、多相机可见性、连续帧时序）的条件下，判断是否允许从当前外参 T_base 切换到候选外参 T_prop。离线标签、真值标注和下游检测结果只能用于训练后审计，不能进入决策。

这个定位意味着 CalibGuard 既不是标定算法，也不是检测器。它是在标定和检测之间插入的一个**安全控制层**，输出三种动作：

| 动作 | 含义 |
|------|------|
| accept | 证据足够安全，允许执行外参更新 |
| defer | 证据不够稳定，暂时维持当前外参（这是正常的安全策略，不是失败） |
| reject | 存在明显风险，不能切换（当前主要作诊断用途） |

---

## 二、数据与实验基础

### 2.1 数据平台

全部实验建立在 nuScenes 数据集上，这是自动驾驶领域最广泛使用的公开基准之一，包含 1000 个真实街景场景、6 个相机、1 个 LiDAR 的完整传感器配置。实验使用 trainval 划分，每个样本包含 10 帧 LiDAR 扫描（10-sweep）聚合作为下游检测输入，以及同一场景内的连续帧窗口用于时序证据。

### 2.2 候选外参来源

| 候选源 | 角色 | 候选数量 | 状态 |
|--------|------|----------|------|
| BEVCalib-natural | 主候选源 | 68,298 行 | 主结果锚点 |
| I2PNet-natural | 第二候选源 | 34,149 行（rank0 pool） | supplement 审计 |
| UniCalib-natural | 第三候选源 | — | 阻塞（缺官方 manifest） |

BEVCalib 是当前唯一产生主结果（332/0/0）的候选源。I2PNet 在 2026 年 7 月完成了全量 trainval pool 的 direct-label 基线（2,521 beneficial / 3,848 harmful / 27,780 no-risk）和冻结策略补充审计（186/0/0），作为第二候选源的独立证据。

### 2.3 下游评价标尺

下游检测以 OpenPCDet 框架中的 BEVFusion（相机-LiDAR 融合检测器）为主，使用 10-sweep 点云输入。检测结果仅用于离线计算 effect labels 和审计 CalibGuard 的策略质量，绝不在执行时泄漏给 CalibGuard。

---

## 三、核心概念

### 3.1 三种外参角色

对每个候选，系统维护三个外参：

| 符号 | 含义 | 策略执行时可用？ |
|------|------|:---:|
| T_base | 系统当前外参 | 是 |
| T_prop | 上游提出的候选外参 | 是 |
| T_ref | 离线构造的参考外参（如 GT 标定值） | **否**（仅离线审计） |

CalibGuard 执行时只能比较 T_base 和 T_prop 在当前传感器观测中的投影差异，绝不能偷看 T_ref。

### 3.2 三类效果标签

定义一个离线主风险函数 H(T)，衡量在外参 T 下下游检测的表现（数值越大越差）。对每个候选，计算 ΔH = H(T_prop) - H(T_base)：

| 标签 | 判定 | 在 68,298 个候选中的数量 |
|------|------|--------------------------:|
| beneficial | ΔH 显著为负，候选让下游变好 | 5,229 |
| harmful | ΔH 显著为正，候选让下游变差 | 4,334 |
| no-risk | ΔH 接近零，写不写对下游无明显影响（但也无收益） | 58,735 |

这些标签是离线计算的标准答案，用于审计策略的好坏。CalibGuard 执行时严禁读取。

### 3.3 信息边界：最重要的一条规则

整个课题最核心的约束只有一句话：**CalibGuard 的决策函数 π 只能以写回前可见证据 X_pre 为输入，绝不能依赖离线效果标签、GT 标注框、下游检测结果或任何需要先写回才能获得的信息。**

违反这条边界，332/0/0 就变成了标签泄漏的产物，没有任何研究价值。

---

## 四、方法原理

### 4.1 基本思路：从投影变化中感知风险

外参本身是一个抽象的数学对象，它对下游的影响不会直接写在一个标量里。但外参的变化会通过投影几何产生可观测的现象。

对 LiDAR 点云中的一个三维点 p_L，用不同外参投影到图像平面：

```
q_C = T · p_L              （变换到相机坐标系）
u = K · q_C[:3]            （投影到像素坐标）
```

用 T_base 和 T_prop 分别投影同一个点，产生像素差异 Δu。关键不在于 Δu 的大小，而在于**这些投影变化发生在图像的哪些语义区域**：

- 点从"目标区域"移到"free-space"或"低置信区域" → 风险信号
- 点更稳定地落在目标/结构区域 → 正信号
- 多帧连续出现相同趋势 → 稳定性证据
- 多相机一致支持 → 更强正信号
- 前视相机和非前视相机冲突 → 风险信号

所有这些现象的分析不需要 GT 框、不需要先写回候选、不需要下游检测结果——只需要图像、点云、内参、外参和语义分割，全都是写回前就能拿到的。

### 4.2 证据的二分结构

CalibGuard 的核心设计是将证据分为不混淆的两类：

**正证据（E+）**——回答"候选可能更好吗？"
- 点投影是否更贴近目标/结构区域
- 多相机是否一致支持
- 连续帧是否反复出现相同改善
- 非前视相机是否提供了前视相机看不到的补充证据

**风险证据（E-）**——回答"候选有没有不该写回的迹象？"
- 点是否进入 free-space、边界损伤区域或低置信语义区域
- 前视相机是否出现风险尾部信号
- 相机之间是否冲突
- 正证据是否只来自少数不稳定区域
- 是否存在 secondary risk（主指标未变好，但其他风险形态已出现）
- 证据是否缺失或不可观测

### 4.3 判断逻辑：风险优先于收益

CalibGuard-Rule 采用严格的"风险优先"判断顺序。背后的直觉很简单：**写错外参的代价远大于晚一点写对外参**。判断流程如下：

1. 先检查证据是否足够完整（缺失则直接 defer）
2. 再检查是否有明显风险信号（有则 defer 或 reject）
3. 再检查是否有 secondary risk（有就不能 accept）
4. 最后看正证据是否足够强、足够一致、足够稳定
5. 只有同时满足"正证据强"且"零风险信号触发"的候选，才进入 R0-safe accept

可以形式化地写成约束式：

```
accept only if:
  M_i = 0       （证据无缺失）
  E_i^+ ≥ α     （正证据足够强）
  E_i^- ≤ β     （风险证据充分低）
  S_i = 0        （无 secondary risk）
```

真实规则比这个约束式复杂得多——它由多个 evidence bucket 组成，不是单一阈值。但这个式子表达了核心原则：**任一条件不满足，就不能 accept**。

### 4.4 决策桶：让每个 defer 都有解释

CalibGuard 的最终决策通过"桶"结构呈现：

| 决策桶 | 触发条件 | 动作 |
|--------|----------|:---:|
| R0-safe accept | 正证据强 + 零风险触发 | **accept** |
| risk-conflict defer | 有正证据但也有明显风险 | defer |
| secondary-risk defer | 主收益不成立，有次级风险 | defer |
| missing-evidence defer | 证据缺失或质量不足 | defer |
| generic defer | 无足够理由 accept 也无需 reject | defer |
| reject diagnostic | 明显不适合写回 | 诊断用 |

这个设计的价值在于：67,966 个被 defer 的候选，每一个都能解释"为什么没被接受"。低召回不再是黑箱，而是可分解、可审计的决策边界。

### 4.5 为什么 no-risk 也不能接受？

直觉上，no-risk（写不写都没差）似乎没有 harmful 严重。但 CalibGuard 的主结果要求 accepted no-risk 也必须为零，原因有三：

1. **没有收益的写回是无意义的系统扰动**：写回会改变系统的内部状态，但如果连主风险指标都没有改善，这次写回没有创造任何价值。
2. **no-risk 容易和 secondary risk 混杂**：一个候选主指标看起来没变，但其他风险信号可能已经在恶化。
3. **防止"注水"**：如果 accept 里混入大量 no-risk，结果会被伪装成"接受了 5000 个更新"，但实际有真实收益的可能仍然只有几百个，掩盖了方法的真实能力。

---

## 五、主结果：332 / 0 / 0

### 5.1 数值含义

在全部 68,298 个 BEVCalib-natural 候选上，冻结的 CalibGuard-Rule 输出：

| | 数量 |
|---:|
| accepted beneficial | 332 |
| accepted harmful | 0 |
| accepted no-risk | 0 |
| **总接受数** | **332** |

这 332 个被接受的更新，每一个的离线标签都确认为 beneficial。**精度 = 332/332 = 100%（观测值），召回 = 332/5,229 ≈ 6.35%**。

### 5.2 各方法的对照

| 方法 | beneficial | harmful | no-risk |
|------|----------:|-------:|-------:|
| 直接全部写回 | 5,229 | 4,334 | 58,735 |
| naive Gate F | 604 | 510 | 5,689 |
| intermediate rule | 354 | 271 | 3,265 |
| **CalibGuard-Rule（冻结）** | **332** | **0** | **0** |

这个对照表清晰展示了从"全接受"到"保守筛选"的递进：每一步放松约束，就会引入更多污染。332/0/0 是当前约束下的安全上限。

### 5.3 接受更新的质量验证

Stage10.20 专门审计了这 332 个被接受的更新是不是"什么都没变"的平凡近零扰动。结果不是：

- rotation median：约 0.605°
- translation median：约 0.0815 m
- 主 reprojection shift median：约 18.87 像素
- near-zero accepted：0 个

这证明 CalibGuard 接受的确实是**有实际几何变化且带来下游收益**的更新，不是 threshold artifact。

### 5.4 有限样本可靠性

Stage10.21 提供了统计视角：基于 68,298 个独立候选的有限样本，精确 95% 污染率上界约为 **0.009**。这意味着如果同样的分布中每接受 1000 个更新，最坏情况下（95% 置信）可能有约 9 个实际有害。

这与"真实风险严格为零"是完全不同的陈述。论文中的安全表述是：**"在当前数据集上观测到一个高精度安全子集"**（observed-clean high-precision subset）。

### 5.5 Certificate 消融：每条证据都不可少

Stage10.22 的证书消融实验是最有力的证据——逐一移除一个证据族，观察污染是否出现：

| 配置 | beneficial | harmful | no-risk |
|------|----------:|-------:|-------:|
| 完整 CalibGuard-Rule | 332 | 0 | 0 |
| 移除语义证据 | 195 | 1 | 136 |
| 移除时序证据 | 161 | 3 | 168 |
| 移除多相机证据 | 207 | 0 | 125 |
| 移除投影证据 | 288 | 0 | 44 |
| 移除风险否决 | 167 | 2 | 163 |

无一例外，任一关键证据族缺失都会引入污染。这证明了 clean accept 依赖的是**完整结构化证据链的联合作用**，不是某个单独模块或某个单一阈值。

---

## 六、低召回的本质：可观测混叠

### 6.1 问题：为什么不能接受更多？

67,966 个被 defer 的候选中，仍有 4,897 个 beneficial。直觉上，如果能"降低阈值"，是不是就能接受更多？

答案是：不能。原因可以用 Stage10.23 的定量审计结果说明。

### 6.2 最近邻审计

在写回前证据构成的特征空间中，计算每个 missed beneficial（被 defer 的 beneficial）与最近的 accepted beneficial、最近的 harmful、最近的 no-risk 的距离：

**99.8% 的 missed beneficial 在特征空间中，离最近的 harmful/no-risk 比离最近的 accepted beneficial 更近。**

这意味着 beneficial 被 harmful 和 no-risk **包围**了。任何简单的"扩大接受区域"都会先纳入大量 harmful/no-risk，然后才多纳入少数 beneficial。

### 6.3 四条释放路线的污染曲线

Stage10.23 测试了四条从 defer 池中释放候选的排序策略：

1. **按正证据排序释放** → 很早出现 harmful/no-risk
2. **按离 accepted region 的距离释放** → 同样很早污染
3. **按 relaxed certificate score 释放** → 仍然很早污染
4. **按 recovery OOF score 释放** → 依然很早污染

所有路线的污染都在 top-k 的早期出现。这说明低召回不是工程失误（比如阈值调得不好），而是**当前写回前证据空间对 beneficial 和 harmful/no-risk 的内在可分性上限**导致的。

### 6.4 数学直觉

存在候选 i 和 j，它们在写回前证据上几乎不可区分（d(X_i_pre, X_j_pre) 很小），但离线标签一个是 beneficial，另一个是 harmful。只要这种近邻混叠存在，任何只使用 X_pre 的方法都必须面临 **recall-contamination tradeoff**——要么保守地少接受，要么接受更多但同时引入污染。这不是模型容量的问题，是信息边界决定的。

---

## 七、学习分支的全面尝试与边界

### 7.1 问题：深度学习能替代冻结规则吗？

为了回答这个问题，课题组在多个方向上做了系统性的尝试。当前结论是：**所有学习分支都还没有在零污染条件下严格超过冻结规则**。

### 7.2 各分支的结果汇总

| 阶段 | 方法 | 最佳结果 | 结论 |
|------|------|----------|------|
| Stage 11 | 从 defer 池学习 recovery classifier | top-k 很早就出现 harmful | 不能训练 recovery accept classifier |
| Stage 11.1 | policy distillation surrogate | 能复现大类 defer，不能干净复现 accept | 轻量学习不可替代 |
| Stage 14/15 | SSL 表示学习 | embedding 能建起来，但不能自动变成 safe accept | 表示可用 ≠ 决策可用 |
| Stage 16.2 | 可辨识性审计 | learned ordering 基本被规则/utility 投影解释 | 学习没有提供超出规则的全新自由度 |
| Stage 17 | constrained level-set acceptance field | calibrated: 4/0/0；uncalibrated top-332: 135/17/180 | 校准后太保守，不校准就污染 |
| Stage 18A/B | 强学习对照（linear/MLP/focal/pairwise ranker/energy-difference） | pairwise ranker 打平 332/0/0，但未超过 | 规则未被严格支配，但也不能写"永远不可学" |
| Stage 23-C | Moat Ranker diagnostic | full top-500: 500/0/0；held-out top-500: 77/0/423 | held-out no-risk 污染严重，不能选 threshold |

### 7.3 关键洞察：C_rule_projection_sufficient_statistic

Stage16.2 的结论具有特殊意义。它用严格的统计方法检查了：当前的 learned ordering（学到的排序）是否提供了**超出规则/utility 投影之外的有效自由度**？

答案是：**基本上没有**。学习排序的大部分方差可以被"现有规则特征 + 效用投影"的组合解释，残差部分对 beneficial 的区分能力接近随机水平。

这意味着瓶颈不在模型架构或训练技巧上，而在**输入信息本身**——当前写回前证据空间里，能用来区分 beneficial 和 harmful/no-risk 的有效信号，大部分已经被规则用上了。学习模型没有"发现"规则看不到的新维度。

### 7.4 为什么 pairwise ranker 打平但不算超越？

pairwise ranker 在 full audit 上拿到了和冻结规则一样的 332/0/0，但没有在零污染下接受更多 beneficial。在科学研究中，"打平"不能作为"替代"的证据——要替代一个更简单、更可解释的冻结规则，新方法必须在同等安全约束下展现出明显的收益优势。目前没有方法做到这一点。

---

## 八、泛化尝试：多候选源与多检测器

### 8.1 第二候选源：I2PNet-natural

I2PNet 是不同于 BEVCalib 的另一套上游标定方法。在完成了一系列前置工作（manifest materialization、universal pool protocol、direct-label baseline）后：

- Direct writeback：2,521 beneficial / 3,848 harmful / 27,780 no-risk（在 34,149 个样本上）
- 冻结 CalibGuard-Rule：**186 beneficial / 0 harmful / 0 no-risk**
- 结论：冻结规则在第二候选源上也能筛出一个干净的 accept 子集，但这是 **supplement-level evidence**（补充证据），不是"跨候选源泛化已成立"。

### 8.2 第二检测器：MV2D 等

CalibGuard 的主检测器是 BEVFusion（相机-LiDAR 融合检测器）。一个重要问题是：如果换一个检测器，CalibGuard 的结论还成立吗？

课题组系统性地筛查了多个候选检测器，建立了 D0-D5 就绪阶梯：

| 检测器 | 阶梯 | 阻塞原因 |
|--------|:---:|------|
| MV2D | D1 | 几何契约通过（lidar2img 张量会随外参变化），但 runtime output sensitivity 未建立 |
| PointPainting | D1+ | painted feature 合约成立，但没有训练好的 detector checkpoint |
| BEVDepth/BEVDet | D0 | 资产缺失 |
| BEVFormer | D0 | 资产缺失 |
| MIT-BEVFusion | D0 | 运行时依赖阻塞 |

**没有一个候选检测器达到 D2（output sensitivity），即证明检测输出确实随外参写回而变化。** 因此，"跨检测器泛化已成立"目前没有证据支撑。

---

## 九、自动化证书编译的失败与启示

### 9.1 为什么尝试自动化

冻结规则是人设计的，包含大量手工证据族和阈值。一个自然的科学问题是：**能不能从写回前 primitive 自动搜索出一个同样干净甚至更好的安全证书？**

如果能，这意味着 CalibGuard 的方法论不是"这个规则好用"，而是"写回前证据空间本身就支持安全选择"——规则只是一个可行的实例化。

### 9.2 三次尝试，三次失败

| 尝试 | 方法 | 最佳 formal 结果 | 失败原因 |
|------|------|:---:|------|
| Stage 21-A | 从 primitive 自动编译 certificate | 0/0/0 | 单正证据 clause + 自动 veto 无法恢复非平凡 clean accept 区域 |
| Stage 21-B | 训练 token-level evidence heads + calibration threshold | 0/0/0 | 诊断小岛只有 3/0/0，低于 min_accept=20 |
| Stage 21-C | positive islands + local veto grammar | 6/1/11（full pool） | calibration island 为 6/0/0，但 held-out 为 0/1/10 |

三次尝试的相同模式是：**在 calibration 上能找到干净小岛，但推不到 held-out 和 full pool**。这说明当前写回前证据的 clean signal 是稀疏且局部的，不能简单地用一个全局搜索算法自动恢复。

### 9.3 启示

这些失败有积极的研究价值：它们从反面证明了 **CalibGuard-Rule 的 332/0/0 不是平庸的结果**。如果自动化方法能轻易达到甚至超越它，那只能说明问题本身太简单。三次自动化尝试的失败恰恰说明，在这个证据约束下找到 332 个干净 accept 是非平凡的。

---

## 十、深度诊断：可观测性差距

### 10.1 问题拆解

进入 Stage 24 后，课题组换了一个更根本的问法：**在当前的写回前证据空间中，不同类型的区分任务，难度到底差多少？**

### 10.2 核心发现

Stage24-A 用 calibration-only diagnostic probes（诊断探针，不是可执行策略）度量了可分性：

| 区分任务 | held-out AUC | held-out AP |
|----------|:---:|:---:|
| harmful vs safe（含 beneficial + no-risk）| **0.9804** | **0.9180** |
| beneficial vs no-risk | **0.6861** | **0.1457** |

这个对比揭示了一个关键事实：**写回前证据很容易看出哪些候选是"危险的"（harmful），但很难区分哪些是"真正有益的"（beneficial）和哪些是"看起来有变化但实际没收益的"（no-risk）。**

这就是为什么 332/0/0 的安全锚点成立、但所有提高召回的尝试都失败的根本原因：harmful 可以被高置信度地排除（AUC 0.98），所以 accepted harmful 可以是 0；但 beneficial 和 no-risk 很难区分（AUC 0.69），所以扩大接受区域首先涌入的是大量 no-risk 而不是 beneficial。

### 10.3 后续尝试

Stage24-B 和 B2 尝试了更有针对性的 utility evidence 设计——包括 support realization delta、no-op proxy、temporal persistence、multi-camera agreement、risk-utility spatial coupling、counterfactual support 等：

| 阶段 | beneficial-vs-no-risk AUC | held-out top-500 安全排序 | Go/No-Go |
|------|:---:|------|:---:|
| 24-A (baseline) | 0.6861 | — | 观察 |
| 24-B | 0.6882 | 85 B / 10 H / 405 N | 仍然 blocked |
| 24-B2 | **0.7157** | **105 B / 0 H / 395 N** | **NO_GO_RUDA** |

Stage24-B2 的进展是：通过 safety-first utility ordering，可以把 top-500 中的 harmful 清零，AUC 推过 0.70。但 beneficial rate 只有 0.210（约 21%），beneficial clean prefix 仍为 0（意味着按 strict-benefit 排，top-1 就已经不是 beneficial 了）。距离 RUDA（Representation-Utility Decomposition Agent，计划的 CalibGuard-v2 训练框架）的门槛——2 倍 benefit rate 或 clean prefix ≥ 36——还有很长的路。

---

## 十一、当前整体状态

### 11.1 三条主线的确认关系

```
BEVCalib-natural (68,298 候选)
  └─ CalibGuard-Rule: 332 B / 0 H / 0 N  ← 唯一主结果

I2PNet-natural (34,149 候选)
  └─ CalibGuard-Rule: 186 B / 0 H / 0 N  ← supplement-level 证据，不合入主表

GT-perturb-sim (136,596 候选)
  └─ CalibGuard-Rule: 332 B / 0 H / 0 N  ← validated_extension，不合入主表

学习分支（Stage 11-17, 21, 23）
  └─ 全部未超越冻结规则 ← 方法边界的反面证据

自动化证书编译（Stage 21-A/B/C）
  └─ 全部 Fail ← 证明 332/0/0 非平凡

候选库上限（Stage 22-C, offline oracle only）
  └─ 6,280 B / 0 H / 0 N ← 理论上限，不是可执行策略

RUDA / CalibGuard-v2（Stage 24）
  └─ 当前 NO_GO ← 被 beneficial-vs-no-risk 可分性瓶颈阻挡
```

### 11.2 可以写的 claim

- 写回前风险控制是一个独立于标定精度的问题
- 在 nuScenes + BEVCalib 主线上，冻结规则筛出了一个 332/0/0 的高精度安全子集
- 直接写回和放宽策略都会造成污染
- 低召回与当前写回前证据空间的可观测混叠一致
- 在当前已审计的方法族内，CalibGuard-Rule 未被严格支配
- harmful-risk 的可观测性（AUC 0.98）远强于 beneficial utility 的可观测性（AUC 0.69-0.72）
- 多次自动化方法化尝试均未能恢复非平凡 clean accept 区域，说明规则结果非平凡

### 11.3 不能写的 claim

- 真实世界风险为零（只有有限样本观测）
- 部署级高召回在线更新（召回只有 6.35%）
- 跨候选源泛化已成立（I2PNet 只是 supplement-level，UniCalib 仍 blocked）
- 跨检测器泛化已成立（没有一个候选检测器达到 D2）
- 深度学习已替代规则（所有学习分支都未在零污染下超过规则）
- 自动化证书编译已成功（全部 Fail）

---

## 十二、开放问题与下一步

### 12.1 已确认的科学问题

1. **可观测性不对称**：为什么 harmful-risk 很容易识别（AUC 0.98），但 beneficial utility 很难和 no-risk 区分（AUC 0.69-0.72）？这指向写回前证据空间本身的信息结构。
2. **no-risk 的本质**：在 strict-benefit 目标下，no-risk 被当成污染（因为没有收益）；在 safe-nondegrading 目标下，no-risk 算安全（因为没有害）。哪种目标定义更符合实际？还是需要分两层控制？
3. **表示瓶颈**：Stage16.2 和 Stage23-C4 都指向同一个结论——当前 legal pre-writeback features 的有效自由度接近饱和。突破需要更丰富的证据表示（不是更复杂的模型架构）。

### 12.2 可选的方向

1. **两层控制器**：第一层只负责 harmful-risk veto（这个已经有 AUC 0.98 的可行性），第二层再尝试 beneficial-priority ranking。这样可以把安全约束和收益优化解耦。
2. **定向证据富集**：在现有 semantic/projection/temporal/multicamera 证据族之外，探索新的写回前证据维度（更细粒度的 token-level 结构、跨候选比较、LiDAR 原始反射率等）。
3. **候选库利用**：Stage22-C 的 6,280/0/0 oracle 说明候选库里还有大量 beneficial 可以挖掘。问题是从 offline oracle 到 online executable selector 的 gap 怎么桥接。
4. **收紧论文 scope**：如果 beneficial utility 的可观测性短期内难以突破，可以考虑把论文主 claim 收在"写回前有害过滤"上（harmful-risk veto 已经有 AUC 0.98 + safe prefix 7,583 的强证据），把"收益选择"作为 discussion 中的 open challenge。

---

## 十三、总结

CalibGuard 课题回答了一个明确的问题：**在自动驾驶系统中，外参候选不能默认写回；但也不需要在写回前完全缺乏判断依据。** 当前写回前证据空间里，识别"危险的候选"比识别"真正有益的候选"容易得多。冻结规则通过保守的证据链组合，找到了一个 332/0/0 的观测干净子集，证明了"高精度安全选择"是可行的。但如何在保持零污染的前提下提高召回——也就是如何把"这一小撮肯定安全的"变成"大部分安全的都能接受"——仍然是开放问题。

这本质上不是一个工程调参问题，而是一个**信息边界问题**：写回前能看到的东西，对"谁真正有益"的区分力有其上限。突破这个上限，可能需要更丰富的证据表示，或者重新定义问题的优化目标。
