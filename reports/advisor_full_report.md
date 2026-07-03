# CalibGuard 课题汇报

## 候选外参的写回前风险控制

**2026 年 7 月**

---

## 一、课题是什么

车载感知系统中，相机和 LiDAR 之间的外参（一个 4×4 的刚体变换矩阵，描述两个传感器的空间关系）会随时间漂移。学术界提出了多种在线标定方法（如 BEVCalib、I2PNet），它们能在车辆运行中根据传感器数据提出新的外参候选。

这些上游方法关注的是"候选外参在几何上是否更准确"，但几何上更准确并不等于写回后下游检测一定变好。当前系统里，没有一层机制专门判断"这个候选外参是否应该被写回"。

CalibGuard 就做这一件事。它不负责标定，不负责检测，只站在候选外参和系统写回之间，回答一个问题：

> 仅凭写回前能看到的传感器数据，是否允许从当前外参（T_base）切换到候选外参（T_prop）？

它的输出是三个动作之一：**accept**（允许更新）、**defer**（证据不足，维持现状）、**reject**（有明显风险，不切换）。

---

## 二、实验平台

**数据集**：nuScenes trainval，包含 1000 个真实街景场景、6 个相机、1 个 LiDAR。每个样本使用 10 帧 LiDAR 扫描（10-sweep）作为下游检测输入，并利用同一场景内的连续帧作为时序证据。

**候选外参来源**：

| 候选源 | 角色 | 候选数量 |
|--------|------|--------:|
| BEVCalib-natural | 主候选源 | 68,298 行 |
| I2PNet-natural | 第二候选源 | 34,149 行（rank0 pool） |
| UniCalib-natural | 第三候选源 | 阻塞（缺官方 manifest） |

**下游评价**：以 OpenPCDet-BEVFusion（相机-LiDAR 融合 3D 检测器）为主评价标尺。检测结果只在离线审计时使用，不进入 CalibGuard 执行。

---

## 三、核心概念

### 3.1 三类外参

| 符号 | 含义 | 策略执行时可用？ |
|------|------|:---:|
| T_base | 系统当前外参 | 是 |
| T_prop | 上游提出的候选外参 | 是 |
| T_ref | 离线构造的参考外参 | 否（仅用于离线审计） |

### 3.2 三类效果标签

定义一个主风险函数 H(T)，衡量外参 T 下下游检测表现（数值越大越差）。对每个候选计算 ΔH = H(T_prop) - H(T_base)：

| 标签 | 含义 | 全量 68,298 中的数量 |
|------|------|-----:|
| beneficial | ΔH 显著为负，候选让下游变好 | 5,229 |
| harmful | ΔH 显著为正，候选让下游变差 | 4,334 |
| no-risk | ΔH 接近零，无明显变化也没有收益 | 58,735 |

这些标签是离线计算的，用于审计策略的好坏。CalibGuard 执行时严禁读取。

### 3.3 信息边界

CalibGuard 的决策函数 π 只能以写回前可见证据为输入——图像、LiDAR 点云、相机内参、外参、语义分割区域、投影几何变化、多相机可见性、连续帧时序。不能读取 GT 框、effect label、下游检测结果或任何需要先写回才能获得的信息。

---

## 四、方法

### 4.1 原理

对 LiDAR 点云中的一个三维点 p_L，用不同外参 T 投影到图像平面会产生不同的像素位置：

```
q_C = T · p_L          （变换到相机坐标系）
u = K · q_C[:3]        （投影到像素位置）
```

比较 T_base 和 T_prop 下同一个点的投影差异 Δu，并分析这些投影变化落在图像的哪些语义区域：
- 点从目标/结构区域移动到 free-space 或低置信区域 → 风险信号
- 点更稳定地落在目标/结构区域 → 正信号
- 多相机一致 + 连续帧稳定 → 更强正信号
- 相机间冲突 → 风险信号

这些分析只需要图像、点云、内参、外参和语义分割，都是写回前能拿到的，不需要 GT 标注或下游检测结果。

### 4.2 证据分类

**正证据**——候选可能更好：
- 点投影更贴近目标/结构区域
- 多相机一致支持
- 连续帧反复出现相似改善
- 非前视相机提供前视相机看不到的补充支持

**风险证据**——候选不该写回：
- 点进入 free-space、边界损伤或低置信区域
- 前视相机的风险尾部信号
- 相机间冲突
- 正证据只来自少数不稳定区域
- secondary risk（主指标未变好但其他风险形态已出现）
- 证据缺失或稀疏

### 4.3 判断顺序

风险优先于收益：先查证据完整性，再查明显风险，再查 secondary risk，最后看正证据。只有同时满足"正证据强 + 零风险触发"才进入 R0-safe accept。任一条件不满足就 defer。

### 4.4 决策桶

| 决策桶 | 动作 |
|--------|:---:|
| R0-safe accept | accept |
| risk-conflict | defer |
| secondary-risk | defer |
| missing-evidence | defer |
| generic | defer |
| reject diagnostic | 诊断用 |

---

## 五、主结果

### 5.1 核心数字

冻结的 CalibGuard-Rule 在全部 68,298 个 BEVCalib-natural 候选上的输出：

| | 数量 |
|---:|
| accepted beneficial | 332 |
| accepted harmful | 0 |
| accepted no-risk | 0 |

精度观测值 332/332 = 100%，召回 332/5,229 ≈ 6.35%。

### 5.2 方法对照

| 方法 | beneficial | harmful | no-risk |
|------|----------:|-------:|-------:|
| 直接全部写回 | 5,229 | 4,334 | 58,735 |
| naive Gate F | 604 | 510 | 5,689 |
| intermediate rule | 354 | 271 | 3,265 |
| CalibGuard-Rule | 332 | 0 | 0 |

### 5.3 接受更新的质量

被接受的 332 个更新都不是近零扰动：rotation median 约 0.605°，translation median 约 0.0815 m，主 reprojection shift median 约 18.87 像素。

### 5.4 统计可靠性

基于有限样本的 95% 污染率上界约为 0.009（每接受 1000 个更新，最坏情况下约 9 个实际有害）。

### 5.5 按场景维度拆分

按 day/night、rain/normal、不同场景 split 等维度拆分，有 accept 的分组均保持 0 harmful / 0 no-risk。

### 5.6 证书消融

逐一移除一个证据族：

| 配置 | beneficial | harmful | no-risk |
|------|----------:|-------:|-------:|
| 完整 | 332 | 0 | 0 |
| 无语义 | 195 | 1 | 136 |
| 无时序 | 161 | 3 | 168 |
| 无多相机 | 207 | 0 | 125 |
| 无投影 | 288 | 0 | 44 |
| 无风险否决 | 167 | 2 | 163 |

任一证据族缺失都引入污染。

---

## 六、低召回分析

67,966 个被 defer 的候选中有 4,897 个 beneficial。为什么不能接受更多？

Stage10.23 的最近邻审计：**99.8% 的 missed beneficial 在写回前特征空间中，离最近的 harmful/no-risk 比离最近的 accepted beneficial 更近。**

四条不同的释放排序（按正证据、按离 accepted region 距离、按 relaxed certificate、按 recovery score）都显示 contamination 在 top-k 早期出现。

低召回来自当前写回前证据对 beneficial 和 harmful/no-risk 的内在可分性上限，不是单个阈值的松紧问题。

---

## 七、学习分支尝试

### 7.1 各分支结果

| 方向 | 最佳结果 | 是否超过冻结规则 |
|------|----------|:---:|
| Recovery classifier（Stage 11） | top-k 早期污染 | 否 |
| Policy distillation（Stage 11.1） | 复现大类 defer，不能干净复现 accept | 否 |
| SSL 表示学习（Stage 14/15） | embedding 可用但不能自动 safe accept | 否 |
| 可辨识性审计（Stage 16.2） | learned ordering 基本被规则投影解释 | 否 |
| Acceptance field（Stage 17） | calibrated: 4/0/0；uncalibrated top-332: 135/17/180 | 否 |
| 强学习对照（Stage 18A/B） | pairwise ranker 打平 332/0/0 | 未超过 |
| Moat Ranker（Stage 23-C） | full top-500: 500/0/0；held-out: 77/0/423 | 否 |

### 7.2 Stage16.2 的发现

learned ordering 的大部分方差可以被"现有规则特征 + 效用投影"解释，残差部分对 beneficial 的区分接近随机水平。当前学习模型没有发现现有规则看不到的有效新维度。

### 7.3 Stage17 的情况

calibrated full audit 只接受 4 个（太保守），uncalibrated top-332 混入 17 harmful / 180 no-risk（被污染）。说明校准后的接受场过小，不校准又会污染。

### 7.4 Stage18A/B 强学习对照

测试了 linear logistic、MLP、class-balanced focal classifier、pairwise ranker 和 energy-difference model。pairwise ranker 在 full audit 上拿到 332/0/0，与规则持平但没有接受更多 beneficial。其他强学习对照更保守或召回更低。

---

## 八、第二候选源：I2PNet-natural

I2PNet 是不同于 BEVCalib 的另一套上游标定方法。在完成 manifest materialization 和 universal pool protocol 后：

- Direct writeback（34,149 样本）：2,521 beneficial / 3,848 harmful / 27,780 no-risk
- 冻结 CalibGuard-Rule：**186 beneficial / 0 harmful / 0 no-risk**
- 这是 supplement-level evidence，不合入 Stage10 主表

---

## 九、第二检测器

对 MV2D、PointPainting、BEVDepth/BEVDet、BEVFormer 和 MIT-BEVFusion 五个候选检测器做了 D0-D5 就绪阶梯筛查：

| 检测器 | 最高阶梯 | 阻塞原因 |
|--------|:---:|------|
| MV2D | D1 | lidar2img 几何张量会随外参变化，但 detection output sensitivity 未建立 |
| PointPainting | D1+ | painted feature 合约成立，但无训练好的 detector checkpoint |
| BEVDepth/BEVDet | D0 | 资产缺失 |
| BEVFormer | D0 | 资产缺失 |
| MIT-BEVFusion | D0 | 运行时依赖阻塞 |

D2 的定义是 detection output 确实随外参写回而变化。目前没有任何检测器达到 D2。

---

## 十、自动化证书编译

尝试从写回前 primitive 自动搜索安全证书，作为对 CalibGuard-Rule 的方法化验证：

| 尝试 | 方法 | full pool formal 结果 |
|------|------|:---:|
| Stage 21-A | 从 primitive 编译 certificate | 0 / 0 / 0 |
| Stage 21-B | token evidence heads + calibration threshold | 0 / 0 / 0 |
| Stage 21-C | positive islands + local veto clauses | 6 / 1 / 11 |

三次尝试共同模式：calibration 上能找到干净小岛，但 held-out 和 full pool 上迅速污染。没有一次恢复到非平凡（≥ 20 accept）的 clean accept 区域。

---

## 十一、候选库上限估计

Stage22-C 使用离线标签计算了"如果从已有候选池里按标签 oracle 选择"的理论上限：

| 范围 | oracle 上限 |
|------|:---:|
| BEVCalib rank0 only | 2,609 / 0 / 0 |
| I2PNet rank0 only | 2,521 / 0 / 0 |
| BEVCalib + I2PNet rank0 | 4,586 / 0 / 0 |
| BEVCalib + I2PNet top-m | **6,280 / 0 / 0** |

这是离线标签下的理论上限（知道所有正确答案再选），不是可执行策略。

---

## 十二、Moat Ranker 诊断（Stage 23）

训练了一个 source-arbitration score（跨候选源仲裁分数），尝试给每个样本选更好的候选源：

| 范围 | top-500 结果 |
|------|:---:|
| full pool | 500 / 0 / 0 |
| held-out | 77 beneficial / 0 harmful / **423 no-risk** |
| validation | 92 / 2 / 406 |

full pool 上看起来很好，但 held-out 被 423 个 no-risk 污染。

对 423 个 held-out no-risk 的逐行解剖（Stage 23-C2）：
- hazard score 过低：423/423
- split 分布偏移：423/423
- 正证据高但无实际收益：395/423
- 证据完整但语义缺乏区分力：392/423
- 不确定性过高：0/423（非主因）

后续的 no-gain/evidence-informativeness head（Stage 23-C3）和 legal-feature separability audit（Stage 23-C4）发现现有特征有局部信号，但最佳 held-out clean prefix 只有 36，仍不足以选 threshold。Stage23-D（Moat Ranker 转为可执行策略）继续暂停。

---

## 十三、可观测性差距（Stage 24）

Stage 24 系列度量了不同区分任务在当前写回前证据空间中的可分性：

| 区分任务 | held-out AUC | held-out AP |
|----------|:---:|:---:|
| harmful vs safe（beneficial + no-risk）| 0.9804 | 0.9180 |
| beneficial vs no-risk | 0.6861 | 0.1457 |

按低 harmful 风险排序时，held-out safe prefix 为 7,583（前 7,583 个都安全）。但按 strict utility 排序时，beneficial clean prefix 为 0（第一个就已经被污染）。

后续尝试针对 beneficial-vs-no-risk 进行了多轮 evidence redesign（Stage 24-B 和 24-B2）：

| 阶段 | beneficial-vs-no-risk AUC | safety-filtered top-500 |
|------|:---:|------|
| 24-A | 0.6861 | — |
| 24-B | 0.6882 | 85 B / 10 H / 405 N |
| 24-B2 | 0.7157 | 105 B / 0 H / 395 N |

Stage24-B2 通过 safety-first utility ordering 消掉了 top-500 中的 harmful，但 beneficial rate 为 0.210，beneficial clean prefix 仍为 0。RUDA（CalibGuard-v2）训练当前是 NO_GO 状态，被 beneficial-vs-no-risk 可分性瓶颈阻挡。

---

## 十四、当前状态汇总

### 主结果

BEVCalib-natural 上冻结 CalibGuard-Rule：**332 beneficial / 0 harmful / 0 no-risk**。这是当前唯一进入主表的结果。Stage10.19 已完成 final locked audit（全量候选、冻结策略、逐候选审计行和 sha256 hash 固定）。

### 补充证据

- I2PNet-natural frozen-policy audit：186 beneficial / 0 harmful / 0 no-risk（supplement-level，不合入主表）
- GT-perturb-sim frozen-policy audit：332 beneficial / 0 harmful / 0 no-risk（validated extension，不合入主表）

### 学习分支

所有学习分支（SSL、acceptance field、certificate compiler、token evidence head、clause/veto induction、Moat Ranker）均未在零污染下超过冻结规则。

### 泛化

- 第二候选源：I2PNet-natural 有 supplement-level evidence
- 第二检测器：五个候选最高只到 D1，无一个达到 D2 output sensitivity
- 第三候选源 UniCalib：阻塞

### 候选库上限

offline oracle 为 6,280 / 0 / 0，说明候选池中还有很大 headroom，但目前没有方法在不使用离线标签的情况下安全利用它。

### 核心瓶颈

写回前证据对 harmful-risk 的可分性（AUC 0.98）远强于对 beneficial utility 的可分性（AUC 0.69-0.72），这是所有提高召回尝试受阻的深层原因。
