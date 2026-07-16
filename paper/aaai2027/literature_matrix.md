# CalibGuard AAAI-27 literature-positioning matrix

检索日期：2026-07-16  
用途：重写 Related Work、Introduction 的 novelty statement，以及 reviewer
对照实验设计。  
范围：35 篇已核验的正式会议/期刊论文；只把正式论文页、出版社页面或 DOI
作为存在性依据。

## 先给结论

CalibGuard 不能再把“在线标定需要监控”或“标定误差会伤害融合感知”当成新颖
主张。这两点从 Levinson--Thrun 到 2025 年的 *Cal or No Cal?*、联合
misalignment/detection 模型和鲁棒融合 benchmark，已经有直接工作。

本稿还能成立的差异是更窄的一层：

> 输入不是“当前系统是否失准”，而是一个已经生成的候选外参更新；动作不是
> 直接估计/纠正外参，而是在看不到 post-writeback 标签时，判断该候选是否应
> 写回，并分别审计 downstream harmful risk 与 strict beneficial utility 的
> 可观测性。

这一定义必须保持为 **offline, detector-specific, candidate-level
counterfactual audit**。现有证据还不能支撑通用在线闭环、跨 detector 安全保证，
也不能把 retrospective `332/0/0` 写成新方法的独立确认结果。

## 检索与筛选记录

- 数据源：AAAI Proceedings、Robotics Proceedings、CVF Open Access、ECVA、
  IEEE/DOI、IOP、Springer、PMLR、OpenReview、NeurIPS Proceedings。
- 关键词族：
  - `online LiDAR camera calibration`, `self calibration`, `recalibration`
  - `miscalibration detection`, `sensor monitoring`, `self-checking`
  - `sensor misalignment`, `robust LiDAR-camera fusion`, `feature alignment`
  - `downstream utility`, `decision-focused learning`, `writeback`
  - `selective prediction`, `learning to defer`, `conformal risk control`
- 时间范围：重点 2017--2026；保留 2013 年 Levinson--Thrun 作为奠基工作。
- 纳入：正式发表、与问题定义/实验边界/统计口径直接相关的原始研究。
- 排除：只做离线靶标标定、与相机--LiDAR 无关的泛化传感器综述、只有二手
  摘要且找不到正式论文页的条目。
- 这是一份投稿定位用的 targeted review，不冒充 PRISMA systematic review。

优先级说明：`P0` 为正文必须正面区分；`P1` 为 related work 或实验设计强相关；
`P2` 为补充背景。

## A. Online calibration、miscalibration detection 与 monitoring

| # | 优先级 | 已核验来源 | 它实际解决什么 | 与 CalibGuard 的差异 | 可支撑/限制的 claim |
|---:|:---:|---|---|---|---|
| 1 | P0 | Levinson and Thrun, “Automatic Online Calibration of Cameras and Lasers,” RSS 2013. [DOI](https://doi.org/10.15607/RSS.2013.IX.029), [official page](https://www.roboticsproceedings.org/rss09/p29.html) | 实时检测突发失准，并连续优化外参以跟踪漂移。 | 判断的是“当前标定是否偏离并如何修正”，不是在多个候选更新中按 downstream task effect 决定写回。 | 只能把 estimator-to-writeback gap 说成尚未被充分研究，不能说在线监控/触发本身是新问题。 |
| 2 | P1 | Schneider et al., “RegNet: Multimodal Sensor Registration Using Deep Neural Networks,” IEEE IV 2017. [DOI](https://doi.org/10.1109/IVS.2017.7995968) | 用深度网络回归多模态传感器配准。 | 优化外参估计误差；没有候选动作的 harm/utility 决策。 | 支撑“学习式在线标定主要关注 pose recovery accuracy”。 |
| 3 | P1 | Iyer et al., “CalibNet: Geometrically Supervised Extrinsic Calibration Using 3D Spatial Transformer Networks,” IROS 2018. [DOI](https://doi.org/10.1109/IROS.2018.8593693) | 几何监督的端到端相机--LiDAR 外参回归。 | 产生修正外参，不评价一次具体写回对 downstream detector 的相对影响。 | 作为学习式 calibration estimator 基线；不能代表 writeback selector。 |
| 4 | P1 | Yuan, Guo, and Wang, “RGGNet: Tolerance Aware LiDAR-Camera Online Calibration With Geometric Deep Learning and Generative Model,” RA-L 2020. [DOI](https://doi.org/10.1109/LRA.2020.3026958) | 面向初始误差容限的学习式在线标定。 | tolerance 指 pose recovery 范围，不是对 beneficial/neutral/harmful 写回结果的选择性覆盖。 | 支撑“估计器鲁棒性不等于更新效用可识别”。 |
| 5 | P1 | Zhu, Li, and Zhang, “Online Camera-LiDAR Calibration with Sensor Semantic Information,” ICRA 2020. [DOI](https://doi.org/10.1109/ICRA40945.2020.9196627) | 用跨模态语义一致性优化在线外参。 | 语义匹配是 calibration objective；本稿的 label 是写回前后 detector risk 差。 | 可作为 semantic calibration 近作；不能用来证明本稿的 utility label。 |
| 6 | P1 | Shi et al., “CalibRCNN: Calibrating Camera and LiDAR by Recurrent Convolutional Neural Network and Geometric Constraints,” IROS 2020. [DOI](https://doi.org/10.1109/IROS45743.2020.9341147) | 迭代回归和几何约束的外参修正。 | 仍是 pose-error minimization，不含 accept/defer policy。 | 支撑 estimator family 背景。 |
| 7 | P1 | Cramariuc et al., “Learning Camera Miscalibration Detection,” ICRA 2020. [DOI](https://doi.org/10.1109/ICRA40945.2020.9197378) | 学习判断相机内参是否需要重新标定。 | 单相机 intrinsic fault detection；不比较候选写回后的 downstream utility。 | 支撑“检测是否需要重标定”和“选择哪个更新”是不同任务。 |
| 8 | P1 | Lv et al., “LCCNet: LiDAR and Camera Self-Calibration Using Cost Volume Network,” CVPRW 2021. [DOI](https://doi.org/10.1109/CVPRW53098.2021.00324), [CVF](https://openaccess.thecvf.com/content/CVPR2021W/WAD/html/Lv_LCCNet_LiDAR_and_Camera_Self-Calibration_Using_Cost_Volume_Network_CVPRW_2021_paper.html) | 用 cost volume、迭代 refinement 和 temporal filtering 回归外参偏差。 | 评价 rotation/translation error；本稿评价候选动作相对当前外参的 detector effect。 | 必须避免把 pose accuracy 与 writeback utility 混为同一指标。 |
| 9 | P0 | Chen, Liu, and Pei, “Cross-Modal Matching CNN for Autonomous Driving Sensor Data Monitoring,” ICCVW 2021. [DOI](https://doi.org/10.1109/ICCVW54120.2021.00346), [CVF](https://openaccess.thecvf.com/content/ICCV2021W/AVVision/html/Chen_Cross-Modal_Matching_CNN_for_Autonomous_Driving_Sensor_Data_Monitoring_ICCVW_2021_paper.html) | 以跨模态匹配检测传感器异常、不同步并做数据质量评估。 | 输出 anomaly/quality 状态，不判断某个候选外参是否会改善 detector。 | 本稿不能声称“pre-writeback cross-modal evidence for monitoring”本身新颖。 |
| 10 | P1 | Ye, Pan, and Gao, “Keypoint-Based LiDAR-Camera Online Calibration With Robust Geometric Network,” IEEE TIM 2022. [DOI](https://doi.org/10.1109/TIM.2021.3129882) | 基于关键点和几何网络做在线 calibration。 | 直接预测/优化 calibration；没有 action utility audit。 | 支撑近年几何学习式 online calibration 发展。 |
| 11 | P1 | Zhu et al., “Robust Online Calibration of LiDAR and Camera Based on Cross-Modal Graph Neural Network,” IEEE TIM 2023. [DOI](https://doi.org/10.1109/TIM.2023.3302384) | 用跨模态图网络提高在线 calibration 的鲁棒性。 | robust 指外参估计对场景/噪声的稳定性；本稿审计 detector-specific writeback effect。 | 用于限定“robust calibration”与“safe writeback”不能互相替代。 |
| 12 | P1 | Jing, Yuan, and Hong, “Online Calibration Between Camera and LiDAR With Spatial-Temporal Photometric Consistency,” RA-L 2024. [DOI](https://doi.org/10.1109/LRA.2023.3341768) | 用时空 photometric consistency 发现并修正 miscalibration。 | consistency objective 不等于 downstream benefit，尤其不能区分 beneficial 与 neutral。 | 支撑本稿为何要单列 utility observability。 |
| 13 | P1 | Duan et al., “A Robust LiDAR-Camera Self-Calibration Via Rotation-Based Alignment and Multi-Level Cost Volume,” RA-L 2024. [DOI](https://doi.org/10.1109/LRA.2023.3336250) | rotation alignment 与多层 cost volume 的 self-calibration。 | 仍以 ground-truth pose error 为终点。 | 作为强 estimator 语境；不能作为 policy baseline 替代。 |
| 14 | P0 | Peng et al., “Automatic Miscalibration Detection and Correction of LiDAR and Camera Using Motion Cues,” *Chinese Journal of Mechanical Engineering* 2024. [DOI](https://doi.org/10.1186/s10033-024-01035-3) | 连续监测 drift，触发后自动校正，在线实验评估检测与修正。 | 触发依据是跨模态 motion inconsistency；没有比较候选更新在 downstream detector 上的 harm 与 strict benefit。 | 相关工作必须承认 detection-plus-correction pipeline 已存在。 |
| 15 | P0 | Wei et al., “Online LiDAR-Camera Extrinsic Parameters Self-Checking and Recalibration,” *Measurement Science and Technology* 2024. [DOI](https://doi.org/10.1088/1361-6501/ad6469) | 在线 self-check，判定失准后重新估计外参。 | 决策是需不需要 recalibration；不是候选级写回 utility selection。 | 是“self-check + recalibration”最直接的 novelty 对照之一。 |
| 16 | P1 | Herau et al., “SOAC: Spatio-Temporal Overlap-Aware Multi-Sensor Calibration Using Neural Radiance Fields,” CVPR 2024. [DOI](https://doi.org/10.1109/CVPR52733.2024.01433), [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Herau_SOAC_Spatio-Temporal_Overlap-Aware_Multi-Sensor_Calibration_using_Neural_Radiance_Fields_CVPR_2024_paper.html) | 用时空 overlap-aware NeRF 联合校准多传感器。 | 解决跨传感器时空参数估计；不是有限候选动作的 selective intervention。 | 支撑“最新 calibration 方法已跨越单帧和简单投影”。 |
| 17 | P0 | Tahiraj et al., “Cal or No Cal?—Real-Time Miscalibration Detection of LiDAR and Camera Sensors,” IROS 2025. [DOI](https://doi.org/10.1109/IROS60139.2025.11246797), [preprint](https://arxiv.org/abs/2504.01040) | 将回归外参转为 calibrated/miscalibrated 二分类，强调实时监测成本。 | 最接近“是否执行 calibration”的题目，但它识别 calibration state；本稿识别候选写回的 detector-specific effect。 | 标题和 novelty statement 必须正面区分，不能只引用在背景末尾。 |
| 18 | P1 | Pan, Wang, and Zhang, “A Robust Online Miscalibration Detection and Correction Method for LiDAR-Camera,” ICASSP 2025. [DOI](https://doi.org/10.1109/ICASSP49660.2025.10889101) | 在线检测并校正 LiDAR--camera miscalibration。 | 仍是 state detection + correction；未形成 candidate-bank 的 downstream utility ranking。 | 进一步说明 detection/correction 组合不是本稿的新颖点。 |
| 19 | P1 | D’Addeo et al., “CalibBEV: LiDAR-Camera Calibration via BEV Alignment,” WACV 2026. [DOI](https://doi.org/10.1109/WACV61042.2026.00423), [CVF](https://openaccess.thecvf.com/content/WACV2026/html/DAddeo_CalibBEV_LiDAR-Camera_Calibration_via_BEV_Alignment_WACV_2026_paper.html) | 在共享 BEV 表征中回归并细化 calibration。 | 以 calibration accuracy 为目标；本稿需要把任一 candidate generator 当上游，而不能把 BEVCalib 的输出质量直接当 utility。 | 新稿应避免与名称相近的 `BEVCalib/CalibBEV` 混淆，并准确写明上游。 |
| 20 | P1 | Han et al., “UniCalib: Targetless LiDAR-Camera Calibration via Probabilistic Flow on Unified Depth Representations,” WACV 2026. [DOI](https://doi.org/10.1109/WACV61042.2026.00190), [CVF](https://openaccess.thecvf.com/content/WACV2026/html/Han_UniCalib_Targetless_LiDAR-camera_Calibration_via_Probabilistic_Flow_on_Unified_Depth_WACV_2026_paper.html) | 用概率 flow 和 reliability map 处理不可靠 correspondence。 | 其 uncertainty 面向 correspondence/calibration；本稿的 uncertainty 需要关联实际写回 action outcome。 | 支撑“有 uncertainty 的 estimator 仍不自动给出 task-utility policy”。 |

## B. Robust fusion、alignment 与 downstream perception

| # | 优先级 | 已核验来源 | 它实际解决什么 | 与 CalibGuard 的差异 | 可支撑/限制的 claim |
|---:|:---:|---|---|---|---|
| 21 | P0 | Xia et al., “Robust Long-Range Perception Against Sensor Misalignment in Autonomous Vehicles,” WACV 2025. [DOI](https://doi.org/10.1109/WACV61041.2025.00562), [CVF](https://openaccess.thecvf.com/content/WACV2025/html/Xia_Robust_Long-Range_Perception_Against_Sensor_Misalignment_in_Autonomous_Vehicles_WACV_2025_paper.html) | 将 misalignment prediction head 与检测联合训练，输出 uncertainty，并用预测修正输入。 | 已把 calibration error 与 detector performance 直接相连，但动作仍是估计并自修正；没有比较“保持当前外参”与“写入给定候选”的反事实效用。 | 是 downstream-aware 最近工作；本稿必须承认并把 novelty 收窄到 candidate writeback selection。 |
| 22 | P0 | Bai et al., “TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection With Transformers,” CVPR 2022. [DOI](https://doi.org/10.1109/CVPR52688.2022.00116), [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Bai_TransFusion_Robust_LiDAR-Camera_Fusion_for_3D_Object_Detection_With_Transformers_CVPR_2022_paper.html) | 用 soft association 降低图像退化和 calibration error 对融合检测的影响。 | 通过改变 detector/fusion architecture 提高鲁棒性；CalibGuard 不改 detector，而决定是否写回上游候选。 | 支撑“安全泛化”和“有效性泛化”需要分开；robust detector 可能改变 policy labels。 |
| 23 | P1 | Li et al., “DeepFusion: Lidar-Camera Deep Fusion for Multi-Modal 3D Object Detection,” CVPR 2022. [DOI](https://doi.org/10.1109/CVPR52688.2022.01667), [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Li_DeepFusion_Lidar-Camera_Deep_Fusion_for_Multi-Modal_3D_Object_Detection_CVPR_2022_paper.html) | InverseAug 与 cross-attention 对齐深层多模态特征，并评估 corruption/OOD。 | 处理 feature alignment 与 detector robustness，不选择 calibration update。 | 支撑 detector architecture 会影响 misalignment harm，故单 detector 结论必须写明边界。 |
| 24 | P0 | Liu et al., “BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird’s-Eye View Representation,” ICRA 2023. [DOI](https://doi.org/10.1109/ICRA48891.2023.10160968), [project](https://github.com/mit-han-lab/bevfusion) | 统一 BEV 中的多传感器、多任务融合。 | 它是本稿 downstream evaluator/实验对象之一，不是 policy 证据；换 detector 可能改变 utility label。 | 必须把结论写成 BEVFusion-specific，除非补跨 detector 确认。 |
| 25 | P0 | Yu et al., “Benchmarking the Robustness of LiDAR-Camera Fusion for 3D Object Detection,” CVPRW 2023. [DOI](https://doi.org/10.1109/CVPRW59228.2023.00321), [CVF](https://openaccess.thecvf.com/content/CVPR2023W/E2EAD/html/Yu_Benchmarking_the_Robustness_of_LiDAR-Camera_Fusion_for_3D_Object_Detection_CVPRW_2023_paper.html) | 系统注入传感器噪声、时序错位和 calibration misalignment，比较融合 detector 的鲁棒性。 | 它评估外部 corruption 对 detector 的影响；本稿评估候选更新相对当前外参的 action effect。 | 为故障注入、severity sweep 和跨 detector 评价提供直接实验先例。 |
| 26 | P1 | Song et al., “GraphAlign: Enhancing Accurate Feature Alignment by Graph Matching for Multi-Modal 3D Object Detection,” ICCV 2023. [DOI](https://doi.org/10.1109/ICCV51070.2023.00311), [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Song_GraphAlign_Enhancing_Accurate_Feature_Alignment_by_Graph_matching_for_Multi-Modal_ICCV_2023_paper.html) | 用图匹配改善多模态 feature alignment。 | 将 alignment robustness 内化到 detector；不输出 accept/defer action。 | 支撑“pre-writeback feature separability”不能外推到所有融合架构。 |
| 27 | P1 | Yan et al., “Cross Modal Transformer: Towards Fast and Robust 3D Object Detection,” ICCV 2023. [DOI](https://doi.org/10.1109/ICCV51070.2023.01675), [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Yan_Cross_Modal_Transformer_Towards_Fast_and_Robust_3D_Object_Detection_ICCV_2023_paper.html) | 无显式 view transformation 的多模态 detector，并测试传感器缺失。 | detector 自身容错；本稿是在固定 detector 下审计更新动作。 | 支撑跨 architecture 验证的重要性。 |
| 28 | P1 | Ge et al., “MetaBEV: Solving Sensor Failures for 3D Detection and Map Segmentation,” ICCV 2023. [DOI](https://doi.org/10.1109/ICCV51070.2023.00801), [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Ge_MetaBEV_Solving_Sensor_Failures_for_3D_Detection_and_Map_Segmentation_ICCV_2023_paper.html) | 面向多种 corruption 和传感器缺失的鲁棒多任务 BEV。 | 解决 detector 在失败输入下继续工作；不决定某个 calibration proposal 是否值得应用。 | 用于讨论系统级替代策略：defer update 与 robust perception 可以互补。 |
| 29 | P0 | Song et al., “GraphBEV: Towards Robust BEV Feature Alignment for Multi-Modal 3D Object Detection,” ECCV 2024. [DOI](https://doi.org/10.1007/978-3-031-73347-5_20), [ECVA](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03796.pdf) | 针对不准确 calibration 引起的局部/全局 BEV feature misalignment 做显式对齐。 | 通过鲁棒 detector 降低 calibration sensitivity；本稿不修 detector，而量化 update risk/utility observability。 | 说明跨 detector effectiveness generalization 很可能不成立，必须实测。 |

## C. Selective decision、risk control 与 downstream utility

| # | 优先级 | 已核验来源 | 它实际解决什么 | 与 CalibGuard 的差异 | 可支撑/限制的 claim |
|---:|:---:|---|---|---|---|
| 30 | P0 | Geifman and El-Yaniv, “SelectiveNet: A Deep Neural Network with an Integrated Reject Option,” ICML 2019. [PMLR](https://proceedings.mlr.press/v97/geifman19a.html) | 联合学习预测与 reject option，评价 risk--coverage trade-off。 | 标准 selective prediction 的 label 是预测正确性；写回是会改变系统状态的 intervention，且 neutral 也可被定义为 strict utility failure。 | 可借用 coverage/risk 语言，但不能直接把分类 risk 保证移植到 writeback。 |
| 31 | P1 | Mozannar and Sontag, “Consistent Estimators for Learning to Defer to an Expert,” ICML 2020. [PMLR](https://proceedings.mlr.press/v119/mozannar20b.html) | 学习预测或 defer 给下游专家的联合决策。 | CalibGuard 的 defer 是保留当前外参，不是把同一标签交给人类专家；动作结果依赖 counterfactual detector evaluation。 | 支撑 defer 作为合法系统动作，但需要独立定义成本和 action outcome。 |
| 32 | P0 | Angelopoulos et al., “Conformal Risk Control,” ICLR 2024. [OpenReview](https://openreview.net/forum?id=33XGfHLtZg), [official research page](https://research.google/pubs/conformal-risk-control/) | 对单调 loss 提供有限样本、分布无关的期望风险控制。 | 当前 `332/0/0` 的 Clopper--Pearson 上界是 post-selection finite-sample description，不等于预先校准的 conformal procedure。 | 可以引用风险控制目标；在没有独立 calibration/test 和 exchangeability 条件前，不得声称 conformal guarantee。 |
| 33 | P0 | Ovadia et al., “Can You Trust Your Model’s Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift,” NeurIPS 2019. [official page](https://papers.nips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) | 大规模评价 uncertainty/calibration 在 dataset shift 下的退化。 | 本稿的 night/source/scene stratification 是 shift audit 的局部版本，不足以证明 deployment calibration。 | 支撑夜间 caveat、跨 source/cross-detector 验证和不确定性口径收缩。 |
| 34 | P1 | Guo et al., “On Calibration of Modern Neural Networks,” ICML 2017. [PMLR](https://proceedings.mlr.press/v70/guo17a.html) | 研究 confidence calibration，并提出 temperature scaling。 | P3 使用 class-weighted models 时，raw probability 和 Brier score不能直接当校准后的风险概率。 | 支撑删除/重写未经校准的 probability claim，并要求 calibration split。 |
| 35 | P0 | Wilder, Dilkina, and Tambe, “Melding the Data-Decisions Pipeline: Decision-Focused Learning for Combinatorial Optimization,” AAAI 2019. [DOI](https://doi.org/10.1609/aaai.v33i01.33011658), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/3982) | 直接按 downstream decision quality 训练预测模型，说明预测误差不是决策效用的可靠代理。 | CalibGuard 当前是 retrospective observability audit 和规则 case study，不是 end-to-end decision-focused training。 | 强力支撑“pose accuracy/风险分数不等于 writeback utility”，但不能把本稿包装成已完成的 decision-focused learner。 |

## 正文建议：最小相关工作结构

建议只保留三段，每段都先讲已有工作已经做到哪里，再落到本稿的精确差异。

1. **Calibration estimation and monitoring.**  
   从 Levinson--Thrun 到 CalibNet/LCCNet、motion-cue monitoring、self-checking
   and recalibration、*Cal or No Cal?*。结尾明确：这些工作估计/检测 calibration
   state，本稿审计给定 candidate update 的 downstream action effect。

2. **Robust multimodal perception under misalignment.**  
   引 TransFusion、robustness benchmark、GraphBEV 和 robust long-range
   perception。结尾明确：它们修改 detector 以容忍错误，本稿固定 detector
   后决定是否改变 extrinsic；因此单 detector 是明确限制。

3. **Selective and decision-focused learning.**  
   引 SelectiveNet、learning to defer、Conformal Risk Control、decision-focused
   learning。结尾明确：本稿借用 accept/defer 与 downstream utility 视角，
   但当前统计证据是 retrospective finite audit，不声称 conformal 或 deployment
   safety guarantee。

## 审稿人最可能追问的对照

- 对 *Cal or No Cal?*：为什么不直接做 calibrated/miscalibrated detection？
- 对 Xia et al. 2025：联合 misalignment head 与 detector 已经使用 downstream
  supervision，本稿新信息到底是什么？
- 对 robust fusion：换 TransFusion/GraphBEV 后 harmful/beneficial label 是否保持？
- 对 CRC/SelectiveNet：为什么 `332/0/0` 不是 threshold selection 后的乐观偏差？
- 对 decision-focused learning：既然 utility 难观测，为什么不直接用
  decision-focused training 或可微 detector effect？

当前 reviewer-safe 回答只能是：本稿的主贡献是对一个固定、可审计
representation/model menu 做风险--效用可分性诊断，并把规则结果降为
retrospective case study。若想把方法性 claim 做强，必须补独立 policy freeze、
跨 detector 确认和真正的 candidate-level utility selector。

