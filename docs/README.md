# CalibGuard 文档入口

这里的文档只解释当前路线，不当历史实验记录。

当前路线是 v1 语义时序安全门：冻结语义分割提供区域，LiDAR 投影提供几何变化，连续帧提供稳定性，最后用 Gain / Hazard / Uncertainty 输出 accept / defer / reject。

核心判断很简单：Stage 0 系统位置、Stage 1 真实数据基础、Stage 2 上游候选来源、Stage 3 下游 evaluation 标尺、Stage 4 直接写回原始基准、Stage 5 风险最优化效果标签、Stage 6 写回前输入边界、Stage 7 语义区域提取和 Stage 8 连续帧窗口都已冻结。写回前证据只保留语义区域、投影几何和连续帧稳定性，不能包含上游置信分数、Stage 5 标签、下游检测指标或 GT box。

Stage 8 只证明同一场景序列内 3 帧窗口可用，不证明方法效果。

ordinary 2,048 上当前策略接受 38 个候选，其中 harmful 1 个、beneficial 4 个、no risk change 33 个，方法侧下一步先把 harmful accept 压回 0。

推荐阅读：

- `../README.md`：课题判断。
- `../task_plan.md`：当前计划。
- `../artifact_index.md`：保留产物。
- `nuscenes_route.md`：nuScenes 路线和评估边界。
