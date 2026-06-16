# nuScenes 路线

CalibGuard 当前只使用 nuScenes 上的一条路线：写回前语义时序安全门。

输入来自真实 nuScenes trainval：前视图像、LiDAR 点云、当前外参、候选外参、冻结语义分割和同一 scene 内连续帧。下游检测结果和 effect labels 只在 evaluation 阶段使用，不能进入写回前判断。

## 数据和复现

nuScenes trainval 数据可用，3 帧连续窗口覆盖约 95% 候选。BEVCalib 68,298 行候选缓存可用；按上游默认设置跑完 6,830 条 full val 后，本地结果已经在论文报告精度内复现 BEVCalib 表格。I2PNet 也有 6,019 行 nuScenes val 本地指标作为第二上游轴。

Stage 0 已冻结：CalibGuard 的系统位置固定为候选外参写回前安全门。

Stage 1 已冻结：nuScenes trainval、10-sweep 输入、候选缓存和 3 帧连续窗口可用。这只支撑当前 nuScenes 语义时序主线，不能扩写成跨数据集泛化已经成立。

Stage 2 已冻结：选定上游候选来源已经可复现、可审计。BEVCalib 表格级复现和 I2PNet val 指标作为当前上游基础；这个口径不能扩写成所有上游方法都完整复现。

Stage 3 已冻结为当前路线需要的 evaluation 标尺：BEVFusion 和 TransFusion-Lidar 的 10-sweep full val 公开权重评估已复核。BEVFusion 为 mAP 0.677539、NDS 0.709800；TransFusion-Lidar 为 mAP 0.645635、NDS 0.694351。它们只用于回答候选外参写回后有没有伤害下游感知，不进入写回前判断；当前不声明 MV2D 或 SparseLIF 已复现。

Stage 4 已冻结为当前路线需要的直接写回风险基准：BEVCalib 到 OpenPCDet-BEVFusion 的 full 10-sweep 68,298 行 current-vs-candidate 原始比较显示，不能默认相信候选外参。这个基准只用于 evaluation，不进入写回前判断。Stage 4 只保留数值指标和多阈值匹配统计；标签划分交给 Stage 5。

Stage 5 已冻结为风险最优化多 R effect labels：固定一个风险函数 R 后，比较 ΔR = R(candidate) - R(current)，从而得到该 R 下唯一的最优划分。R0 使用 nuScenes 官方类别和 0.5/1/2/4m 距离阈值均权，是默认汇报口径；R1 到 R5 用来查看置信质量、严格定位、VRU 安全和误检压力权重变化带来的差异。

Stage 6 已冻结为写回前输入边界：CalibGuard 方法只允许使用当前外参、候选外参、原始图像、LiDAR 点云、冻结语义分割、语义连通区域、投影几何和同 scene 连续帧。Stage 5 标签、下游检测指标、GT box、下游模型内部特征和上游置信分数都不能进入写回前判断；Stage 10 只能在证据生成后用这些标签做 evaluation。

Stage 7 已冻结为语义区域提取层：目标和结构区域来自原始图像上的冻结语义分割连通区域。低置信、碎片化或弱目标区域只进入 Uncertainty，不能单独当成候选外参安全的证据。

Stage 8 已冻结为连续帧窗口层：同一场景序列内 3 帧窗口覆盖 95.0218% 候选，是当前方法默认时序窗口。5 帧和 7 帧窗口覆盖率已经记录，但当前不把更长窗口作为主线结论。这个阶段只说明有真实时序数据基础，不说明 Stage 10 策略已经更安全。

## 方法

当前方法只看写回前证据：

- 语义分割区域是否提供稳定目标或结构支持。
- LiDAR 投影在当前外参和候选外参下是否更一致。
- 连续帧里这种变化是否稳定。

Stage 10 把这些证据融合成 Gain / Hazard / Uncertainty，并输出 accept / defer / reject。

## 当前结果

ordinary 2,048 中有效样本 1,950 行。换成 Stage 5 的 R0 主标签后，当前策略接受 38 个候选，其中 harmful 1 个、beneficial 4 个、no risk change 33 个；harmful accept rate 为 0.009615，beneficial retention 为 0.029630。

这说明路线有风险筛查基础，但当前策略还不够安全。下一步先把 R0 口径下的 harmful accept 压回 0，再提升 beneficial retention。
