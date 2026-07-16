# Task Plan

## Current State

- Goal: 以 AAAI-27 Main Technical Track 为目标，把 CalibGuard 收束成一篇 critical empirical paper。
- Active route: `risk–utility observability in pre-writeback decision making`。
- Status: P0 路线已冻结；P1 已恢复完整 Stage5 downstream/effect-label trail；P2 已完成 effect-label/margin 审计；P3 scene-grouped OOF 已完成首版，正在补 clustered pooled ROC/AP、sample-constrained ranking 和跨来源审计。
- Active blocker: Stage10.19 的 frozen policy、candidate transform cache 和历史开发列表仍缺；Stage18I、Stage24-B2 的原始缓存和若干上游表也不在当前机器。P2 又确认 332/0/0 只对主 R0 proxy 成立，不能升级为 metric-independent utility。
- Next step: 完成 P3-v2 统计收口和 P4 文献定位，随后冻结结果。controller 永久降为 retrospective R0-specific case study，不再承担论文方法主贡献。
- Reproduction boundary: isolated AAAI analysis environment 已建立并通过；nuScenes trainval 与一个 BEVFusion checkpoint 可读，但 primary candidate caches 缺失、外部仓库含未封存补丁、69 个脚本仍含 legacy absolute path，因此 perception end-to-end reproduction 仍 blocked。

## Submission Constraints

- Abstract deadline: 2026-07-21 23:59 UTC-12。
- Full paper deadline: 2026-07-28 23:59 UTC-12。
- Supplement/code deadline: 2026-07-31 23:59 UTC-12。
- Format: AAAI-27 official author kit；正文 7 页，总页数最多 9 页，7 页之后只能放参考文献。
- Official source: <https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/>。

## Frozen Paper Contract

- Working title: **Risk Is More Observable Than Utility in LiDAR–Camera Calibration Writeback**。
- Paper type: critical empirical paper；不以新 selector 或 RUDA 为投稿前提。
- Core question: 在不能访问写回后下游结果时，系统能否判断候选更新会不会造成伤害，以及是否真正带来收益？
- Frozen contribution set:
  1. action-dependent update selection 的问题定义与合法信息边界；
  2. harmful-risk 与 strict utility 的经验可观测性差异；
  3. effect definition 与 minimum-effect margin 对“收益”结论的影响；
  4. candidate headroom、retrospective clean composition 与 executable utility identification 之间的差距。
- Full contract: `paper/aaai2027/research_contract.md`。
- Claim map: `paper/aaai2027/claim_evidence_map.md`。

## 12-Day Schedule

| Phase | Date | Deliverable | Exit condition |
|---|---|---|---|
| P0 route freeze | 07-16 | research contract, claim map v2, sprint plan | RQ、贡献、非主张和止损门固定 |
| P1 evidence recovery | 07-17 | evidence manifest, scene split report | 每个主数字有唯一来源 |
| P2 confirmation/statistics | 07-17 to 07-19 | main result table, clustered statistics | 按预定门得出 pass/weak/fail |
| P3 observability audit | 07-18 to 07-20 | multi-model report, final figure data | gap 对模型选择和 scene resampling 稳定 |
| P4 literature/structure | 07-17 to 07-20 | literature matrix, paper blueprint | novelty 与最近工作可精确区分 |
| P5 result freeze/abstract | 07-20 to 07-21 | results manifest, abstract | 摘要只引用冻结结果 |
| P6 full rewrite | 07-21 to 07-24 | AAAI draft v2 | official template 内完整 7 页 |
| P7 integrity/review | 07-25 to 07-26 | integrity report, two review rounds | 无 fatal 问题；严重问题均关闭或降级 |
| P8 final revision | 07-26 to 07-27 | final candidate PDF | 所有主张有证据，图表和数字一致 |
| P9 submission | 07-28 | submission-ready package | PDF、源文件和系统信息一致 |
| Supplement | 07-29 to 07-31 | supplement/code package | 主结论不依赖补充材料 |

## Hard Guardrails

- RUDA、新 selector、新特征路线和无期限 Stage 扩展暂停。
- Stage24 已被多次查看；不能再把旧 held-out 称为 untouched final audit。
- final audit 不用于继续改特征、标签、阈值或模型族。
- offline label、旧 policy action、oracle source choice 和下游结果不得进入 execution features。
- 6,280/0/0 只能叫 label-aware oracle headroom。
- no-risk 不能写成 beneficial。
- 0 observed contamination 不能写成 true zero risk。
- 332/0/0 只能写成 R0-specific retrospective composition，不能写成 metric-independent utility。
- 不写全局最优、信息论不可识别、所有学习模型失败、跨检测器泛化成立或 RUDA 已可执行。
- 2026-07-20 结果冻结后，不再设计新特征、训练 RUDA、调 final-audit 阈值、换主标签或新增大型数据/检测器工程。

## Decision Rules

- Controller 不再设置投稿主贡献 pass gate；当前 332 rows 永久按 retrospective R0-specific case study 处理。
- 即使历史 policy provenance 恢复，也必须分别报告 risk definition 与 effect margin，不能把 R0 composition 外推到其他 utility definitions。
- Observability gap pass: harmful-vs-safe scene-level CI lower bound > 0.90；best legal beneficial-vs-no-risk CI upper bound < 0.80；至少三个模型族方向一致；strict-benefit clean prefix 仍短；no-risk 是主要污染。
- Method-route review only before 2026-07-19: legal model AUC >= 0.75，benefit rate >= 2x Stage23-C，clean prefix > 36，并在最终 audit 同时成立。否则保持 empirical route。
- If provenance cannot be recovered: 332/0/0 只能写 retrospective full-pool audit，不得写确认性结果。
- If the observability gap disappears: 停止当前主张，重新判断是否投稿 AAAI-27。

## Evidence Pointers

- Master narrative: `README.md`。
- Current facts: `state.md`。
- Artifact lookup: `artifact_index.md`。
- Compressed history: `worklog.md`。
- AAAI package: `paper/aaai2027/`。
- Current machine-verifiable diagnostic anchors: Stage22-C, Stage24-A, Stage24-B outputs。
- Missing before final result freeze: Stage10.19 locked audit family, Stage18I transfer family, Stage24-B2 report family。
- P1 recovery: `outputs/aaai_p1_evidence_recovery_report.json`、`outputs/aaai_p1_evidence_manifest.csv`、`outputs/aaai_p1_scene_split_report.csv`、`paper/aaai2027/p1_evidence_recovery_report.md`。
- Derived recovery reproduces BEVCalib direct 5,229/4,334/58,735 and frozen accept 332/0/0 from the tracked Stage23B table. It does not recreate `T_base/T_prop`, original hashes, I2PNet 186/0/0, or historical development provenance。
- P1 raw recovery: `recovery/p1_stage5_raw/README.md`；68,298 行 Stage5 raw trail 重建标签后与 Stage23B BEVCalib candidate IDs 全重合且 0 label mismatch。它恢复 effect-label provenance，不恢复 frozen policy 或 historical confirmation。
- P2 effect-label sensitivity: `outputs/aaai_p2_effect_label_sensitivity_report.json`、`outputs/aaai_p2_effect_margin_counts.csv`、`outputs/aaai_p2_risk_function_agreement.csv`、`outputs/aaai_p2_accepted_set_sensitivity.csv`。R0 非零变化均对应整数 matched-GT proxy count change；但 accepted 332 在 R2 为 326/4/2、R5 为 225/107/0，且 0.005 margin 下为 296/0/36。
- P3 frozen protocol: `paper/aaai2027/p3_observability_protocol.md`；只使用完整的 68,298-row rank0 common-input pool，不补写缺失的 I2PNet rank1 标签。
- P3 result: `outputs/aaai_p3_observability_report.json`、`paper/aaai2027/p3_observability_report.md`。四个 learned families 的 scene-macro risk AUC 为 0.9522–0.9698，utility AUC 为 0.5880–0.6050；四个 paired gap CI lower 均高于 0.355，utility clean prefix 均为 0。
- P3 boundary: `RetrospectiveObservabilityGapSupportedWithNightStratumCaveat`；两个 rank0 source 均保持 risk > utility，但 description-derived night/dark harmful-risk AUC 降到 0.8415–0.9052。P3 不选 execution threshold、不新增 accept、不授权 RUDA。

## Historical Compatibility Anchors

- Stage 9 v2 / Gain_v2 是冻结失败诊断基线。
- Stage 9 v6 记录非前视语义证据。
- 这些短语只用于旧 gate 兼容，不进入论文正文。
