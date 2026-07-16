# CalibGuard 工作日志

这个文件保留关键研究进展，不再记录每个脚本的流水账。详细脚本和产物入口见 `artifact_index.md`。

## 2026-07-16 15:50 /03-/04 P2 effect-label and minimum-effect audit

- 从恢复的 68,298-row Stage5 R0--R5 label trail 和 tracked Stage23-B table 独立审计效应定义。所有非零 R0 raw delta 都是整数 matched-GT proxy count change；最小绝对 raw change 为 1，说明 `EPS=1e-12` 没有把纯浮点抖动标成收益或伤害。
- 这不等于每个非零变化都具有足够实际意义。按 minimum normalized R0 improvement 0.005，历史 accepted 332 变成 296 beneficial / 0 harmful / 36 no-risk；0.01 时为 138 / 0 / 194。
- 风险定义敏感性否掉了 metric-independent utility wording：accepted 332 在 R1 和 R3 仍为 332/0/0，在 R2 strict localization 为 326/4/2，在 R4 为 331/0/1，在 R5 confidence quality 为 225/107/0。
- 研究路线据此修订：controller 永久降为 retrospective R0-specific case study；P2 的 effect-definition dependence 升为 critical empirical evidence。恢复 Stage10 policy chronology 仍有复现价值，但不能消除指标依赖。

## 2026-07-16 16:02 /03 analysis environment and reproducibility split

- 新增 pinned AAAI analysis requirements、full transitive lock、Conda spec、portable path example 和 machine-readable reproducibility checker；统计环境与 nuScenes/CUDA perception 环境正式拆开。
- `.venv-aaai-analysis` 使用 Python 3.13.12，精确匹配 NumPy 2.4.6、pandas 3.0.3、scikit-learn 1.8.0、SciPy 1.17.1、matplotlib 3.10.9、pyarrow 24.0.0 等版本。`pip check` 无冲突，隔离环境内 25 个相关 tests 通过。
- checker 当前给出：`derived_statistical_reproduction_ready=true`、`paper_analysis_ready=true`；nuScenes trainval 与 SHA256 为 `e68c6c...a9bb3ab` 的 BEVFusion checkpoint 可读。
- perception 主链仍 blocked：三个 primary candidate cache 均缺；BEVCalib、MV2D、OpenPCDet 外部仓库分别有 2、16、4 个 dirty entries；69 个脚本仍有 74 处 legacy absolute data root。已建立 `/home/jasongao/Data/CalibGuard/nuscenes` 到 live nuScenes 的 compatibility symlink，但它不替代代码路径治理或缺失候选缓存。

## 2026-07-16 15:32 strict reproducibility audit and Stage23-B publication guard

- 完整复现审计发现一个会破坏正式证据的高风险缺陷：Stage23-B builder 在关键上游缺失时仍会继续打开并覆盖 canonical CSV。审计实际触发了该路径，两张表被写空并由自动同步记录。
- 已停止自动同步，按 P3 冻结输入的原始 SHA256 从提交 `0b87e99` 恢复两张 tracked canonical 表；恢复提交为 `9974cd1`。恢复后的 evidence table hash 为 `1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c`，relation table hash 为 `dd3c0f1fd689b6797083534e66a59dc53491fb8bf0a384a970c9242bad64d741`。
- Stage23-B builder 现在先完成依赖与行数校验，失败时不会打开正式输出；文本和 CSV 改为同目录临时文件完成后原子替换。另加 canonical-hash 约束的 derived-metadata repair 模式，只恢复 ignored summary artifacts，不伪造缺失的 Stage10/18I provenance。
- 新增 preservation regression tests，覆盖缺输入时保留既有字节和原子文本替换。与 core/P3 helper 一起动态回归为 7 passed；真实缺输入调用也已验证为 fail-before-write，两个 canonical hash 保持不变。
- 核心 candidate manifest schema 原本允许空 candidate/sample ID 和 `T_base/T_prop/T_ref=None` 进入 typed record。现在运行时强制非空身份字段、4x4 finite homogeneous matrix、正交旋转和 `det(R)=+1`，并让 Stage18F 审计把 invalid row 记录为 schema failure 而不是崩溃或继续传播。
- 这次事故不改变 P1/P3 数字，但说明旧工作区不能仅凭 `ready=true` 称为完整可复现。后续 full/smoke 入口必须默认写隔离目录，只有输入、schema、hash 和完整性检查都通过后才能发布 canonical 产物。

## 2026-07-16 14:06 /03-/04 P3 scene-grouped observability audit

- 按运行前冻结协议完成 68,298-row rank0 common-input retrospective audit：34,149 samples、850 scenes、两个 candidate sources、44 个 legal features、五个 outer scene folds、inner scene validation、四个 learned families 和五个 seeds，共完成 200 个 outer fits。
- 四模型 scene-macro harmful-vs-safe AUC 为 0.9522–0.9698，beneficial-vs-no-risk AUC 为 0.5880–0.6050；四个 paired scene-AUC gap 的 95% lower bound 均高于 0.355。familywise best-risk lower bound 为 0.9643，strongest-utility upper bound 为 0.6171。
- 四个 utility top-500 分别为 101/14/385、80/18/402、113/85/302、133/24/343，全部以 no-risk 为主要污染，beneficial-only clean prefix 均为 0。linear-margin 的 cutoff 位于 1,497-row equal-score block，按 candidate ID 冻结二级排序；预声明 method-route exception 三个条件全部失败，RUDA 和新 selector 继续暂停。
- 两个 source 均保持 risk AUC 高于 utility AUC；36/36 learned model-by-stratum 比较方向一致。description-derived night/dark harmful-risk AUC 只有 0.8415–0.9052，因此结果等级固定为 `RetrospectiveObservabilityGapSupportedWithNightStratumCaveat`。
- 旧 Stage24 fixed-split 数字降为 legacy reference；旧 Figure 2/3 因混用候选单位和不同 population 从 AAAI 正文撤下，改用统一 P3 OOF 主表和 evidence-role 分池表。
- 边界不变：P3 不选 execution threshold、不新增 accept、不授权 RUDA，不声称 untouched confirmation、部署安全、信息论不可识别或外部泛化。

## 2026-07-16 13:07 /03 P1 Stage5 raw-trail recovery

- 从两个可能被 Git garbage collection 清除的 unreachable blobs 隔离恢复 68,298 行 downstream metric raw trail 和 68,298 行 manifest，并在 E 盘保存 34 MB 压缩镜像。
- Stage5 label builder 在相对 CLI 输出路径下会写完文件后崩溃；已修复路径显示逻辑并重新运行成功。
- 重建 R0 labels 为 5,229 beneficial / 4,334 harmful / 58,735 no-risk；与 Stage23B 的 68,298 个 BEVCalib candidate IDs 全重合，label mismatch 为 0。
- P1 升级为 `PrimaryEffectTrailRecoveredPolicyTrailBlocked`。这恢复 effect-label provenance，但不恢复 frozen policy、candidate transforms、Stage10.19 lock/hash、I2PNet 186/0/0 或历史 scene confirmation。

## 2026-07-16 12:47 /03 P3 pre-run protocol freeze

- P3 主池固定为 BEVCalib/I2PNet 共享且完整的 rank0 common-input pool：68,298 行、34,149 个 sample、850 个 scene；完整 top-m 池因 I2PNet rank1 标签和合法特征缺失而排除。
- 运行前冻结 scene-grouped outer audit、inner scene validation、四个 learned model families、五个 seeds、10,000 scene bootstrap、LOSO influence、coverage 和分层统计。
- Stage24 fixed-split 数字降为 legacy reference；旧 split 已被多次查看，不能承担最终 headline claim。P3 不改 controller、不选执行 threshold、不新增 accept，也不授权 RUDA。
- Evidence: `paper/aaai2027/p3_observability_protocol.md`；该协议随后由 `scripts/audit_aaai_p3_scene_observability.py` 完整执行。

## 2026-07-16 AAAI-P1 derived evidence recovery

- 三组缺失产物不能直接靠末端脚本恢复：Stage10.19 缺 7 个 primary inputs，Stage18I 缺候选缓存和 Stage18H/I 上游，Stage24-B2 缺 5 个关键输入。强行运行只会写出失败或改变证据覆盖的产物。
- 新增 P1 recovery audit，从仍在 Git 中的 136,596 行 Stage23B 派生表独立重算：BEVCalib direct 5,229/4,334/58,735、frozen accept 332/0/0、I2PNet rank0 direct 2,521/3,848/27,780，七项聚合检查全部通过。
- 332 个 accept 覆盖 308 个 sample、193 个 scene；最大单 scene 10 行，占 3.01%。candidate-level 0/332 单侧 95% 上界为 0.8983%，scene-event 0/193 上界为 1.5402%；10,000 次 observed-scene bootstrap 和 193 次 leave-one-scene-out 都保持 observed-clean，但不能发现未观测污染。
- P1 当前是 partial：派生聚合已恢复，primary lock/hash、`T_base/T_prop`、历史 development-visible scenes、I2PNet 186/0/0 和 Stage24-B2 仍 blocked。论文只能先用 retrospective wording。
- 修复同步工具缺口：补回 `scripts/git_sync_all_stable.sh`，恢复 AGENTS 中 `git sync-all` alias 的实际入口。

## 2026-07-16 AAAI-27 P0 route and claim freeze

- 按 12 天冲刺方案把投稿类型固定为 critical empirical paper，暂停 RUDA、新 selector 和继续扩 Stage。研究问题收束为：写回后结果不可见时，写回前证据能否识别 harmful update，并区分 beneficial 与 no-risk。
- 冻结四项贡献：action-dependent update selection、risk–utility observability asymmetry、finite observed-clean subsets、candidate headroom 与 executable utility identification 的差距。
- 新增 `task_plan.md`、AAAI research contract、12 天 sprint plan 和 claim map v2；同步 README、state、artifact index、paper README、旧 blueprint 以及工作稿标题。
- P0 判定为通过。P1 的首要阻塞是当前 checkout 缺 Stage10.19、Stage18I、Stage24-B2 机器产物，以及 Stage9/10 development-visible 与 scene-disjoint confirmation provenance 尚未恢复。
- Git 同步前发现 `calibguard-auto-sync.service` 被误指向已不存在的 CalibNeed-v2；已恢复到 CalibGuard。WSL 当前 DNS 无上游，但本机 127.0.0.1:7897 HTTP CONNECT 代理可用，仓库 SSH 已切到该路径，原先超前的 3 个提交已推送到 `origin/main`。

## 2026-07-03 Stage24-B2 utility realization redesign audit

- 新增 Stage24-B2 utility realization redesign audit。它没有写 RUDA training 脚本，而是围绕 utility realization evidence 做只读诊断：source/rank contrast row-count repair audit、counterfactual support delta、temporal neighbor persistence、no-op mimic density 和 safety-filtered utility top-k。
- live 审计显示 `outputs/stage24b_source_rank_contrast.csv` 当前不是空表，包含 34,149 行；B2 记录为 `repair_needed=false`，并明确 B2 的合法 source/rank margin 不使用 oracle source/rank。
- 关键读数：beneficial-vs-no-risk held-out AUC/AP 提高到 0.7157 / 0.1674，harmful-vs-safe held-out AUC/AP 保持 0.9808 / 0.9201；safety-filtered held-out rank0 top-500 为 105 beneficial / 0 harmful / 395 no-risk，benefit rate 为 0.210，Stage23-C2 false moat 仍有 72 个留在 top-500，beneficial clean prefix 仍为 0。
- 判断：Stage24-B2 当前是 `UtilityRealizationRedesignNoGoRUDABlocked`。它说明 safety-first utility ordering 可以把 harmful 从 top-500 里消掉，也把 utility AUC 推过 0.70；但收益率没有达到 Stage23-C 的 2 倍，clean prefix 没超过 Stage23-C4 的 36，所以不能进入 RUDA training。
- 边界保持不变：不训练 RUDA、不选 execution threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、held-out 只作 audit。Go/No-go 口径固定为 `NO_GO_RUDA`。

## 2026-07-03 Stage24-B targeted utility evidence audit

- 本轮先修复 Stage24-A 原始产物远端缺口：9 个 Stage24-A JSON/CSV/MD 输出已 force-add 并推到 `origin/main`；随后补入当前 mathematical claim contract 和 state-only language audit JSON。
- 新增 Stage24-B targeted utility evidence audit。它只读现有写回前证据和审计表，把 utility realization 拆成 support realization、no-op proxy、temporal persistence、multi-camera agreement、risk-utility spatial coupling 和 source/rank contrast 六类诊断证据。
- 关键读数：beneficial-vs-no-risk held-out AUC/AP 从 Stage24-A 的 0.6861 / 0.1457 小幅到 0.6882 / 0.1496；Stage23-C2 false moat 在 held-out rank0 top-500 中压下 310 / 423，但 top-500 仍为 85 beneficial / 10 harmful / 405 no-risk，beneficial clean prefix 仍为 0。
- 判断：Stage24-B 当前是 `TargetedUtilityEvidenceMixedStillBlocked`。它说明 targeted utility evidence 有一点诊断信号，但仍不能进入 RUDA training；当前 blocker 记录为 utility realization evidence redesign，而不是 selector training。
- 边界保持不变：不训练 RUDA、不选 execution threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、held-out 只作 audit。

## 2026-07-03 Stage24-A observability gap audit sync

- 本轮根据附件要求检查 Stage24-A，但 live workspace 已经存在 Stage24-A 脚本和输出；复跑审计后确认结果稳定：`result_level=ObservabilityGapConfirmedProceedStage24B`。
- 关键判断：写回前证据对 harmful-risk 的可观测性明显强于 strict utility。held-out harmful-vs-safe AUC 为 0.9804，beneficial-vs-no-risk AUC 为 0.6861；safe prefix 为 7,583，beneficial clean prefix 为 0。
- 修复同步缺口：把 Stage24-A 加入 workspace consistency 和 mathematical claim contract，并补齐 `artifact_index.md`、`state.md`、`README.md` 和 `paper/cvpr2027/claim_evidence_map.md` 的 Stage24-A 入口。
- 边界保持不变：不训练 RUDA、不选 execution threshold、不新增 accept、不把 Stage22-C oracle 写成 policy；`recommended_next_stage=Stage24-B targeted utility evidence`。

## 2026-07-02 Stage24_0 RUDA 前 workspace substrate review

- 新增 Stage24_0 workspace substrate review，作为 RUDA / CalibGuard-v2 主线前的进入门。它只审查底座，不训练模型、不选 threshold、不新增 accept、不改 Stage10 主表。
- 本轮先发现附件点名的 Stage22-C / Stage23 review-critical outputs 本地可读但未进 Git，remote sync gap 为 10；已 force-add 并由 auto-sync 推到 `origin/main`，复跑后 remote sync gap 为 0。
- 当前结果为 `SubstrateReadyForStage24A`：candidate bank 为 136,596 rows / 34,149 samples；final top-m label missing 为 0；sample / candidate / scene split overlap 为 0；execution feature leakage 为 0；Stage22-C top-m oracle 6,280/0/0、Stage23-C held-out 77/0/423、Stage23-C3 held-out 80/1/419、Stage23-C4 clean prefix 36 和 Stage23-L safe-nondegrading 500 safe / 0 harmful 均可重建。
- 研究判断：现在可以进入 Stage24-A observability gap audit，但还不能训练 RUDA，也不能把 6,280/0/0 oracle 当成 policy 或主表升级。

## 2026-07-02 strict workspace review, pytest collection repair, and Stage23 schema cleanup

- 本轮按 final-package / reviewer-risk review 重新核对 live docs、claim map、核心代码、gate scripts、Stage10/18/20/21/22/23 证据链和最新 outputs。
- 动态复跑 opening、local-pair、reproduction、workspace consistency、mathematical claim contract、data governance、hygiene、state-only language、README visualization、Stage10.25 paper closure、Stage18G/H/I、Stage20B/C0、Stage21A-E、Stage22A/B/C、Stage23A/B/C/C2/C3/QA/C4/L，并做 Python compile、pytest、`git diff --check` 和全量结构化产物解析。
- 修复：默认 `python -m pytest -q` 会误收集 `external/` 第三方仓库里的测试文件并因 `mmcv` 缺失失败；已新增 `pytest.ini` 和 `tests/test_core_helpers.py`，把默认测试入口收束到本项目，并覆盖 JSONL limit 与 pre-writeback leakage 递归检测。
- 修复：`scripts/audit_stage23c_rank0_moat_ranker_diagnostic.py`、`scripts/audit_stage23c3_split_stable_no_gain_head.py`、`scripts/audit_stage23c4_legal_feature_separability.py` 和 `scripts/audit_stage23l_label_objective_sensitivity.py` 中的嵌套 JSON audit rows 原本把部分 false 边界写成字符串；已改为布尔值，CSV 输出仍由 serializer 转成表格文本。
- 修复：`scripts/audit_stage23qa_substrate_integrity.py` 的 markdown 报告里有行动口吻字段，触发 state-only language；已改成 protocol boundary 事实口径，并把 pytest 缓存加入 `.gitignore` 与 hygiene 规则。
- 回归结果：workspace consistency、mathematical claim contract、data governance、hygiene、state-only language、Stage10.25 closure 和 Stage23C/C3/QA/C4/L 均为 ready；pytest 2 passed；结构化解析覆盖 922 个 JSON、792 个 JSONL、224 个 CSV，bad count 为 0。
- 当前判断不变：BEVCalib-natural 主结果仍是 frozen 332 beneficial / 0 harmful / 0 no-risk；Stage18I 是 I2PNet-natural supplement-level 186 / 0 / 0；Stage21/22/23 仍是 blocker、oracle、diagnostic 或 objective-sensitivity evidence，不能替代 frozen rule。

## 2026-07-02 Stage22-C I2PNet top-m label materialization

- 完成 Stage22-C I2PNet rank1/top-m effect-label materialization。先生成 34,149 行 rank1/top-m metric-harm manifest，再用 OpenPCDet-BEVFusion 10-sweep full protocol 补齐 34,149 / 34,149 行 metric-harm 结果，最后生成 rank1 effect labels、I2PNet top-m label table、label availability audit 和 top-m oracle tables。
- 关键读数：rank1 labels 为 2,502 beneficial / 3,842 harmful / 27,805 no-risk；I2PNet top-m label table 为 68,298 rows，label missing 为 0。Stage22-B rank0 bank oracle 保持 4,586 / 0 / 0；Stage22-C 后 I2PNet native top-m oracle 为 2,907 / 0 / 0，BEVCalib+I2PNet top-m bank oracle 为 6,280 / 0 / 0，相对 rank0 oracle 增加 1,694 个 beneficial。
- 执行边界固定为：labels / oracle 只用于 offline training/audit 和 headroom 估计；不改 Stage10 frozen policy、不调 threshold、不新增 accept、不生成新外参、不把 top-m oracle 并入主表。
- 研究判断：这一步证明“已有候选库”还有更大的可标注 headroom，也把 Stage22-B 的 top-m label 缺口关掉；但它仍然不是 CalibGuard-v2，也不是 deployment guarantee。当前更合理的主线是 targeted evidence enrichment 和 two-layer controller audit，而不是继续把主线押在单一 strict-benefit selector / rank0 Moat 排序上。

## 2026-07-02 Stage23-L label objective sensitivity audit

- 新增 Stage23-L label objective sensitivity audit。它只重算已有 Stage10/18/22/23 结果在两套评价目标下的读数：strict-benefit 把 accepted clean 定义为 beneficial only；safe-nondegrading 只把 harmful 算 unsafe，no-risk 保留为安全但无收益。
- 标签语义复核通过：Stage5/18H 都把 no-risk 写成 `DeltaH` 或 `DeltaR` 近 0，`optimal_action=indifferent`；它不是 harmful，但也不能并入 beneficial。
- 结果：`stage23l_label_objective_sensitivity` 当前 `ready=true`、`result_level=ObjectiveMismatchLikely`。Stage23-C held-out top-500 在 strict-benefit 下仍是 77 / 0 / 423，strict contamination rate 为 0.846；在 safe-nondegrading 下为 500 safe / 0 harmful，benefit rate 为 0.154，safe prefix 为 603。
- C3 caveat 很重要：Stage23-C3 primary held-out top-500 为 80 / 1 / 419，safe prefix 为 441，所以 C3 不能写成更安全的 controller。
- 判断：Stage23-C 的失败有目标定义成分，安全不变坏和收益筛选被混在一起；report 记录的 route mapping 是 Stage23-M two-objective controller audit，先保 harmful-risk veto，再做 beneficial-priority ranking。Stage23-L 不改 policy、不调 threshold、不新增 accept、不进入 Stage23-D。

## 2026-07-02 Stage23-C4 legal-feature separability audit

- 新增 Stage23-C4 legal-feature separability / representation bottleneck audit。它把 current legal pre-writeback features 拆成 geometry、positive evidence、risk evidence、availability、temporal/multicamera、source relation、Stage23-C score、Stage23-C3 score 和 all-legal feature families，做 neighbor、separability、C3 delta、Stage10 anchor 对照和 clean-prefix upper-bound 审计。
- 协议边界固定为：calibration + validation 合称 development；held-out 只作 audit；不训练 executable selector、不选 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游、不进入 Stage23-D。
- 当前结论为 `MixedNeedEvidenceAndProtocol`。最佳 held-out clean prefix 为 36，最佳 held-out top-500 contamination 为 408；C3 对 Stage23-C held-out false-moat no-risk 的改变主要是局部重排：423 个 no-risk 中 32 个被压下、391 个保留，同时新换入 28 个 no-risk 和 1 个 harmful。
- 研究判断：当前 legal feature space 有局部可用 signal，但不足以直接做 threshold selection。当前分叉口径不是 Stage23-D，而是 Stage23-C5 targeted verifier 加 Stage24-A targeted evidence enrichment。
- 同步更新了 workspace consistency 和 mathematical claim contract gate；两者均已回归为 ready。

## 2026-07-02 Stage23-QA substrate integrity audit before C4

- 新增 Stage23-QA deep substrate integrity audit。它插在 Stage23-C4 之前，只检查 Stage23-A/B/C/C2/C3 的底座契约：candidate/sample/source/rank/label/score/split/arbitration/counterpart relation/policy evidence merge 是否一致。
- 执行边界固定为：不训练模型、不选 threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游，也没有进入 Stage23-C4 或 Stage23-D。
- 结果：`stage23qa_substrate_integrity_audit` 当前 `ready=true`、`result_level=MinorIssuesProceedWithCaveats`。blocking issue 为 0，warning 为 3。
- 关键复核全部通过：Stage23-B 为 136,596 个 unique candidate；rank0 为 68,298 行、34,149 个 sample，且每个 sample 正好一个 BEVCalib-natural 和一个 I2PNet-natural rank0。Stage23-C/C3 source arbitration 均能逐样本重建；Stage23-C full/held-out/validation top-500 分别复现 500/0/0、77/0/423、92/2/406；C2 的 423 个 held-out no-risk rows 与 Stage23-C held-out top-500 完全对齐；C3 primary held-out top-500 复现 80/1/419，clean-prefix delta 为 0。
- 当前 caveat：Stage23-C3 使用 calibration + validation labels 训练诊断头，所以 C3 validation 读数必须降级为 development diagnostic；held-out 仍是 audit-only。Stage23-QA 没有证明 representation bottleneck，只是说明 C4 可以在这个 caveat 下继续做。

## 2026-07-02 Stage23-C3 split-stable no-gain head diagnostic

- 新增 Stage23-C3 split-stable no-gain / evidence-informativeness head diagnostic。它训练 benefit、harmful-risk、no-gain、evidence-informativeness 和 split-instability 诊断头，目标是检查 C2 定位出的“证据完整但没有收益”的 no-risk 假高分是否能被压下去。
- 执行边界固定为：labels 只用于 training / calibration / audit；held-out labels 只用于 audit；不选择 policy threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。
- 结果：`stage23c3_split_stable_no_gain_head_diagnostic` 当前 `ready=true`、`result_level=NoGainHeadDiagnosticMixedStillBlocked`。primary held-out top-500 为 80 beneficial / 1 harmful / 419 no-risk；Stage23-C baseline 为 77 / 0 / 423。
- 当前判断：no-gain / evidence-informativeness 是正确的诊断轴，但当前 head 只把 no-risk 少量压低，并把 1 个 harmful 推进 held-out top-500；held-out clean prefix delta 为 0。它没有修复 Stage23-C，不能进入 Stage23-D threshold selection。

## 2026-07-02 Stage23-C2 held-out no-risk contamination autopsy

- 新增 Stage23-C2 held-out no-risk contamination autopsy。它只读 Stage23-C score/arbitration 结果和 Stage23-B execution features，定位 held-out top-500 no-risk 假高分来源；不训练新模型、不调 threshold、不新增 accept、不改 Stage10 主表、不改 Stage18I supplement、不生成新外参、不重跑下游。
- 结果：`stage23c2_no_risk_contamination_autopsy` 当前 `ready=true`、`result_level=NoRiskAutopsyReady`。held-out source-arbitration top-500 仍为 77 beneficial / 0 harmful / 423 no-risk，423 个 no-risk rows 已逐候选解剖；validation top-500 为 92 / 2 / 406，full top-500 为 500 / 0 / 0。
- 主要污染桶：`hazard_score_too_low` 为 423/423，`split_distribution_shift` 为 423/423，`positive_evidence_high_but_no_actual_gain` 为 395/423，`evidence_complete_but_semantically_uninformative` 为 392/423，`counterpart_relation_misleading` 为 341/423；`uncertainty_score_too_low` 为 0/423，`source_arbitration_chose_wrong_source` 只有 21/423。
- 当前判断：held-out no-risk 不是因为证据缺失而被放进 top-500，而是正证据和完整证据在 no-risk 与 beneficial 间高度重合，hazard/no-risk 头没有给足惩罚，同时 held-out 的 top-k 是 split 内相对排序污染。这一步只定位 blocker，不修复 Stage23-C，也不进入 Stage23-D。
- C3 方向记录为 Stage23-C3 split-stable calibration plus no-gain/evidence-informativeness head；source-switch verifier 只属于次要备选，不能直接做 threshold selection。

## 2026-07-02 Stage23-C rank0 Moat Ranker diagnostic

- 新增 Stage23-C rank0 Tri-safe Moat Ranker diagnostic。它只用 Stage23-B 的 execution feature columns 训练和审计 rank0 source-arbitration score；offline labels 只用于训练、calibration 和 audit，不进入 policy execution。
- 执行边界固定为：不改 Stage10 frozen policy、不调 threshold、不新增 accept、不生成新外参、不重跑下游；当时 I2PNet rank1/top-m 34,149 行尚未完成 Stage22-C label materialization，该缺口已在本日 Stage22-C 关闭。
- 结果：`stage23c_rank0_moat_ranker_diagnostic` 当前 `ready=true`、`result_level=DiagnosticBlockedHeldoutTop500Contaminated`。产物包含 68,298 个 rank0 score rows、34,149 个 source-arbitration rows、top-k / calibration-threshold audit、hard-pair / triplet audit 和 uncertainty suppression audit。
- 关键读数：source-arbitration full top-500 为 500 beneficial / 0 harmful / 0 no-risk，calibration-only diagnostic threshold 在 full table 上为 2,252 / 0 / 0；但 held-out top-500 为 77 / 0 / 423，validation top-500 为 92 / 2 / 406。
- 排序信号不是空的：source-disagreement beneficial-vs-unsafe hard pairs 的 pairwise accuracy 为 0.879，missed beneficial vs nearest harmful 为 0.923，missed beneficial vs nearest no-risk 为 0.716；token/dense missing rows 在 top-500 arbitration 中为 0。
- 当前判断：Stage23-C 证明 rank0 source-arbitration route 有可学习信号，但 no-risk 泛化仍未过关。full clean prefix 不能写成方法成功，Stage23-D threshold selection 暂时不成立。

## 2026-07-02 Stage23-A hard-boundary dataset

- 本轮把当前研究重点从“继续包装 frozen rule”转到“把失败边界整理成新方法的训练对象”。依据是 Stage10.23 已证明 missed beneficial 与 harmful/no-risk 混叠，Stage21-C 小岛外推会污染，Stage21-E full-res/full-point 只是 mixed diagnostic，Stage22-B 又显示 rank0 candidate bank 存在 4,586/0/0 的 label-aware headroom。
- 新增 Stage23-A hard-boundary dataset audit。它只读现有 Stage10.23、Stage21-C、Stage21-E 和 Stage22-A/B 产物，不生成新外参、不重跑下游、不改 Stage10 frozen policy、不调 threshold、不新增 accept。
- 结果：`stage23a_hard_boundary_dataset` 当前 `ready=true`、`result_level=DatasetReadyNoPolicy`。产物包含 25,214 个 hard candidate、23,630 个 hard pair、4,897 个 triplet、34,149 行 rank0 source-disagreement table 和 19 组 evidence-missing composition。
- source-disagreement 关键读数：BEVCalib beneficial / I2PNet unsafe 为 2,065 个 samples，I2PNet beneficial / BEVCalib unsafe 为 1,977 个 samples，双源都 beneficial 为 544 个 samples；这解释了 Stage22-B rank0 bank oracle 的 4,586/0/0 headroom 来自 source agreement 与 source switching 的组合。
- 当前判断：Stage23-A 还不是 CalibGuard-v2，也不是 Moat Ranker 成功。它只是把旧失败、混叠、候选上限和证据缺口变成可学习、可审计的数据结构；Stage23-B/C 的方法审计必须在不泄漏 offline labels 的执行特征上训练 gain/hazard/uncertainty/moat，并通过 split calibration 审计。
- 新增 Stage23-B unified pre-writeback evidence table。它把 Stage22-A candidate bank、Stage10/Stage18I policy evidence、Stage21-B token manifest 和 Stage23-A source relation 对齐到 candidate_id / sample_token。
- 结果：`stage23b_unified_prewriteback_evidence_table` 当前 `ready=true`、`result_level=EvidenceTableReadyNoPolicy`。产物包含 136,596 行 candidate evidence、34,149 行 rank0 relation table 和 19 组 feature-availability composition；policy table available rows 为 102,447，token available rows 为 97,280。
- 当前判断：Stage23-B 补齐的是 Moat Ranker 训练前的数据对齐层。offline labels、DeltaH、旧 policy action 和 label-based source relation category 只保留为 training/audit 字段；execution feature columns 不含 forbidden leakage keys，也没有新增 accept。

## 2026-07-02 strict workspace review and checker-boundary repair

- 本轮按 final-package / reviewer-risk review 重新核对根目录四件套、论文包、claim map、核心代码、gate scripts 和当前 Stage10/18/20/21/22 证据链。
- 动态复跑 opening、local-pair、reproduction、workspace consistency、mathematical claim contract、data governance、workspace hygiene、state-only language、README visualization、Stage10.25 paper closure、Stage18G/H/I、Stage20B/C0、Stage21A-E、Stage22A/B，并做 Python compile、LaTeX build、`git diff --check` 和全量结构化产物解析。
- 修复：`scripts/audit_workspace_hygiene.py` 原本把根目录 `AGENTS.md` 当成异常文件，且 current-route canonical output 清单停在较早 Stage18B；已允许 `AGENTS.md`，并把 Stage10.19-10.25、Stage18C-I、Stage20/21/22 关键产物纳入 hygiene 审计。
- 修复：`scripts/audit_state_only_language.py` 对 Python 运行日志里的英文“重试”提示产生误报；已增加窄范围 runtime-log 豁免，state-only 审计重新通过。
- 修复：`artifact_index.md` 将 `opening_readiness.json` 的 Stage18D `current_stage` 明确标成 legacy route marker，避免把旧 opening gate 误读成当前总进度。
- 回归结果：workspace consistency、mathematical claim contract、data governance、hygiene、state-only language 和 Stage10.25 closure 均为 ready；论文 `main.pdf` 编译通过；结构化解析覆盖 874 个 JSON、786 个 JSONL、169 个 CSV，bad count 为 0。
- 当前判断不变：BEVCalib-natural 主结果仍是 frozen 332 beneficial / 0 harmful / 0 no-risk；Stage18I 是 I2PNet-natural supplement-level 186 / 0 / 0；Stage20/21/22 仍是 blocker、boundary 或 oracle evidence，不能替代 frozen rule。

## 2026-07-01 Stage22-A/B contract audit and candidate-bank oracle

- 新增 Stage22-A full data-to-downstream contract audit：把 Stage22 问题整理成 pre-writeback input、candidate bank 和 downstream calibration packet 三张契约表。
- Stage22-A 的执行边界固定为：不改 Stage10 frozen policy、不调 threshold、不新增 accept；`T_ref`、effect label 和 `DeltaH` 只作为 audit 字段；不生成、融合或优化新外参。
- 结果：34,149 个 common-input samples、136,596 个已有 BEVCalib/I2PNet native candidates、68,298 个 rank0 downstream packet rows 全部物化，report 为 ready。
- 新增 Stage22-B candidate-bank headroom oracle：只用 offline labels 估计“如果只能从已有候选里选一个或 defer”的理论上限，oracle 不作为执行 policy。
- 关键读数：BEVCalib native top-m oracle 为 4,400 / 0 / 0，BEVCalib rank0 oracle 为 2,609 / 0 / 0，I2PNet rank0 oracle 为 2,521 / 0 / 0，BEVCalib+I2PNet rank0 bank oracle 为 4,586 / 0 / 0。
- 当时判断：rank0 candidate bank 有明显 headroom；但 I2PNet rank1/top-m 34,149 行尚未完成 label materialization，所以 4,586/0/0 不能直接写成新方法结果。这个 label 前置项已在本日 Stage22-C 关闭，但 oracle 仍不能写成可执行 policy。

## 2026-07-01 Stage21-E bounded full-res/full-point pilot

- 新增 Stage21-E audit-only compression-gap pilot：固定 near-boundary subset，比较 `current`、`full_res_image`、`full_point`、`full_res+full_point` 四种诊断特征版本，并同时输出 label-blind heuristic 与 calibration-only ranker。
- Stage21-E 的执行边界固定为：不改 Stage10 frozen policy、不调 threshold、不新增 Stage10 accept；labels 只用于 diagnostic training / audit counts，不进入 policy execution；I2PNet-natural 和 held-out 不参与训练；不执行 candidate top-m，不建立第二下游 D2。
- 结果：`stage21e_bounded_fullres_fullpoint_pilot` 当前 `result_level=NegativeOrMixedDiagnosticSignal`。bounded subset 为 2786 行，其中 BEVCalib-natural 2319 行、I2PNet-natural 467 行，标签分布为 1113 beneficial / 821 harmful / 852 no-risk。
- top-k 读数：heuristic 的 full_res+full_point 在 held-out top-50 从 current 的 22 / 13 / 15 变成 28 / 5 / 17，ranker top-50 从 34 / 9 / 7 变成 36 / 6 / 8；但 I2PNet supplement 没有稳定推迟污染，ranker top-100 还从 32 / 33 / 35 变成 30 / 37 / 33。
- 当前判断：full-res/full-point 有局部 held-out 排序信号，但不是稳定 safety moat。Stage21-E 不支持 Stage22 risk-moat expansion，不支持新增 accept；它更稳的价值是把 compression-gap axis 从“有希望”收缩成 mixed/negative bounded evidence。

## 2026-07-01 Stage21-D evidence utilization inventory

- 新增 Stage21-D 只读证据利用率审计：盘点 token coverage、CAM_FRONT dense tokens、five non-front camera cache、10-sweep / 1-sweep fallback、temporal/multisweep coverage、semantic boundary/confidence、LiDAR raw fields、candidate rank/top-m、I2PNet supplement 和 second-downstream D-ladder。
- Stage21-D 的执行边界固定为：不改 Stage10 frozen policy、不调 threshold、不新增 Stage10 accept；labels 只用于 audit breakdown，不进入 policy execution；不执行 full-res/raw-point pilot，不执行 candidate top-m selection，不建立第二下游 D2 output sensitivity。
- 结果：`stage21d_evidence_utilization_inventory` 当前 `result_level=DiagnosticOnly`。Stage10 主锚点保持 68,298 rows 上 332 beneficial / 0 harmful / 0 no-risk；BEVCalib token coverage 为 64,850 / 68,298，I2PNet token coverage 为 32,430 / 34,149；missing-token label breakdown 分别为 BEVCalib 280 / 254 / 2,914 和 I2PNet 123 / 201 / 1,395。
- camera/sweep 表把 CAM_FRONT dense-token evidence 和 five non-front camera cache 分开：BEVCalib non-front cache 为 341,490 camera rows，其中 332,990 为 10-sweep rows、8,500 为 1-sweep fallback rows；I2PNet non-front cache 为 170,745 camera rows，其中 166,495 为 10-sweep rows、4,250 为 1-sweep fallback rows。
- 当前判断：这一步没有提高 recall，也没有产生新 accept。它把低召回排查从“盲目加分辨率”收束成证据利用率清单：先看 missing-token label/bucket breakdown，再看 bounded full-res/full-point pilot、temporal/multisweep full-pool stratification、all-camera attribution、semantic boundary/confidence、LiDAR raw-field enrichment、candidate top-m supplement 和 second-downstream D2 readiness。

## 2026-07-01 Stage21-C clause/veto grammar induction

- 新增 Stage21-C 方法化结构审计：复用 Stage21-A primitive library，只在 calibration scenes 上寻找 positive islands，并为每个 island 学 local veto clauses，最后形成 disjunctive certificate。
- Stage21-C 的执行边界固定为：不改 Stage10 frozen policy、不调 threshold、不新增 Stage10 accept；labels 只用于 calibration constraints 和 audit counts；full pool、held-out 和 I2PNet-natural 都只作 audit；Stage21-B learned scores 只作诊断参照，不进入 execution feature。
- 结果：`stage21c_clause_veto_induction` 当前 `result_level=Fail`。它选出 3 个 calibration-clean islands，union 在 calibration 上为 6 beneficial / 0 harmful / 0 no-risk，但 BEVCalib full 变成 6 beneficial / 1 harmful / 11 no-risk，held-out 为 0 / 1 / 10，I2PNet-natural 为 3 / 4 / 17。
- 当前判断：这一步比 Stage21-A/B 更直接地验证了“安全接受区域是 positive island + veto grammar”的假设，但当前 grammar 仍不能恢复可泛化 clean certificate。它更稳的论文价值是 structure-mismatch boundary evidence，而不是方法化成功。

## 2026-07-01 Stage21-B token evidence head

- 新增 Stage21-B 方法化学习审计：复用 full dense token-set、I2PNet-natural token-set 和 candidate-level multicam/missing/risk 辅助证据，训练 token MLP + pooled evidence heads，输出 `E_pos / E_risk / E_missing / E_conflict / E_secondary`。
- Stage21-B 的执行边界固定为：不改 Stage10 frozen policy、不调原 threshold、不新增 Stage10 accept；labels 和 bucket 只用于 calibration-scene weak-supervision targets，policy execution 只用 evidence scores；full pool、held-out 和 I2PNet 都只作 audit。
- 严格复核时发现首版弱监督把部分 `R0_safe_accept` 同时标成 risk/conflict，且风险 token 聚合过硬，旧的 0 accept 不能直接作为结论；已修复 target conflict 和 risk blending 后重跑 full。
- 结果：`stage21b_token_evidence_head` 当前 `result_level=Fail`。没有找到非平凡 calibration-clean certificate，BEVCalib full、held-out 和 I2PNet-natural audit 上 formal accepted 都是 0 beneficial / 0 harmful / 0 no-risk；严格复核后发现只存在 3 beneficial / 0 harmful / 0 no-risk 的 subthreshold clean island，低于 `min_accept=20`，并标记为 `used_for_decision=false`。
- 当前判断：Stage21-B 不能写成 token evidence head 成功替代 frozen rule。它和 Stage21-A 合在一起说明，当前 clean 332/0/0 不是简单 primitive compiler 或小 token head 自动恢复出来的；但更准确地说，Stage21-B 并非完全没有干净分数岛，而是干净岛太小，不能构成非平凡 method candidate。

## 2026-07-01 Stage21-A safety certificate compiler

- 新增 Stage21-A 方法化审计：把写回前 semantic / projection / temporal / multi-camera positive evidence 与 risk / missing / secondary veto 拆成 primitive library，在 scene-level calibration split 上尝试自动编译 safety certificate。
- Stage21-A 的执行边界固定为：不改 Stage10 frozen policy、不调 threshold、不新增 Stage10 accept；offline label 只用于 calibration constraints 和 audit counts，`full_pool_used_for_compilation=false`，held-out / full / I2PNet 只作 audit。
- 结果：`stage21a_safety_certificate_compiler` 当前 `result_level=Fail`。compiled certificate 在 BEVCalib full、held-out 和 I2PNet-natural audit 上 accepted 都是 0 beneficial / 0 harmful / 0 no-risk，没有恢复满足 calibration clean 且 `min_accept>=20` 的非平凡 clean accept region。
- 当前判断：这个结果不能写成“自动证书编译成功”，只能写成 methodization boundary evidence。它反而说明当前 clean 332/0/0 仍依赖人工结构化 certificate 先验；若继续解决“规则味太重”，当前证据指向 Stage21-B token-level evidence head 或更强 certificate grammar，而不是把 Stage21-A 包装成主方法。

## 2026-07-01 Stage20 downstream ladder and C0 consumer check

- 更新 `scripts/run_stage20b_second_downstream_screening.py` 到 schema v2：保留旧 B0/B1/B2/B3 字段，同时新增 D0-D5 downstream ladder 字段和 `outputs/stage20b_downstream_ladder.csv`。
- 当前 ladder：MV2D 为 `D1_geometry_compatible_runtime_output_blocker`；PointPainting-style 为 `D1_feature_contract_only`；BEVDepth/BEVDet 与 BEVFormer 为 `D0_asset_blocker`；MIT-BEVFusion implementation-2 为 `D0_runtime_dependency_blocker`。
- 新增 `scripts/run_stage20c0_pointpainting_detector_consumer_check.py`，只检查 PointPainting-style 是否存在真实 detector consumer，不用 toy boxes 冒充 detection output。
- C0 结果：`ready=false`、`downstream_ladder_level=D1_plus_consumer_blocker`、`stop_reason=real_detector_consumer_not_materialized`。本地没有训练好的 PointPainting checkpoint，也没有 nuScenes painted-feature detector config；BEVFusion loader hook 和 OpenPCDet ONCE helper 只能作为接口线索，不能算真实 consumer。
- 当前判断：第二下游仍没有 D2 output sensitivity，没有 D3 effect-label readiness，也没有 D4/D5 frozen-policy 或 full cross-detector evidence。Stage10 主表保持 332/0/0，Stage18I 仍是 supplement-level evidence。

## 2026-07-01 Stage20-B second-downstream replacement screening

- 新增 `scripts/run_stage20b_second_downstream_screening.py`，按 B0/B1/B2/B3 四级 outcome 筛选替代第二下游，并固定 `claim_allowed`，防止把 contract smoke 写成 cross-detector result。
- 先跑 `--candidate-table-only`，再跑 PointPainting-style one-case A/B/C screen。未安装依赖，未修改 base CalibGuard 环境。
- 输出：`outputs/stage20b_second_downstream_screening_report.json`、`outputs/stage20b_second_downstream_candidate_table.csv`、`outputs/stage20b_second_downstream_runtime_contract.csv`、`outputs/stage20b_second_downstream_repeat_noise.csv`、`outputs/stage20b_second_downstream_output_diff.csv`、`outputs/stage20b_second_downstream_audit.md`。
- 结果：PointPainting-style 达到 `B1_contract_only`，painted feature signature 随外参 patch 改变，同一 `T` 重复稳定，但没有 detector 消费 painted points 并输出 boxes；BEVDepth/BEVDet 与 BEVFormer 是 asset/checkpoint blocker；MIT-BEVFusion implementation-2 是隔离 runtime import blocker。
- 当前判断：Stage20-B 只能写 replacement screening / blocker localization。没有候选达到 `B2_output_sensitive` 或 `B3_pilot_ready`，因此不触发 Stage20-C，也不能写跨检测器泛化成立。

## 2026-07-01 strict review, state-only wording repair, and helper boundary fix

- 本轮按 final-package review 重新核对 `README.md`、`state.md`、`artifact_index.md`、`worklog.md`、`paper/cvpr2027/main.tex` 和 `claim_evidence_map.md`，重点检查 Stage10 主表、Stage18H/I supplement evidence、论文边界和机器审计是否一致。
- 动态重跑 opening、local-pair、reproduction、workspace consistency、mathematical claim contract、data governance、workspace hygiene、state-only language、README visualization integrity、Stage10.25 closure、Stage18G/H/I 审计，结果均为 ready。
- 修复：state-only language audit 命中 README/worklog 中 6 处容易被当成行动指令的词，已改成事实口径；不改变 332/0/0 主结果、不改 policy、不调 threshold。
- 修复：`calibguard/io.py` 的 `iter_jsonl(limit<=0)` 边界原本会在极端调用下多读一行，已改为返回空迭代，并用临时 JSONL 做动态断言。
- 工程回归：全量 Python compile、`git diff --check` 和 `latexmk` 通过；论文编译为 13 页，只有 underfull 类排版警告。结构化产物解析覆盖 857 个 JSON、776 个 JSONL、123 个 CSV，bad count 为 0。
- 当前判断：BEVCalib-natural 主线仍是 frozen CalibGuard-Rule 的 332 beneficial / 0 harmful / 0 no-risk observed-clean subset；Stage18H/I 只支持 I2PNet-natural direct-label baseline 和 frozen-policy supplement evidence，不改 Stage10 主表，也不证明完整多上游或跨检测器泛化。

## 2026-06-30 Stage18I I2PNet-natural frozen-policy audit

- 用户要求把 Stage18H 作为 supplement / generalization-boundary evidence，并在同一 I2PNet-natural rank0 common-input pool 上执行 frozen Stage10 CalibGuard-Rule audit。边界固定为：不改 policy、不调 threshold、不把结果合入 Stage10 主表，Stage18H labels 只用于 audit。
- 新增 `scripts/run_stage18i_i2pnet_natural_frozen_policy.py` 和 `scripts/audit_stage18i_i2pnet_natural_frozen_policy.py`，并扩展 frozen-policy transfer interface 的 `source_scope=stage18i_i2pnet_natural_full_common_input`。Stage18I 只把 `R0_safe_accept` 算 accepted；high-confidence、quality 和 compatible subset 都是 diagnostic。
- 先跑 128-row smoke，确认 pathing、schema、frozen policy flags、accepted-bucket semantics 和 semantic cache write 禁用口径。smoke 结果 ready，但标记为 `smoke_only_not_a_transfer_claim`。
- 全量 34,149 行运行完成：direct-writeback baseline 保持 Stage18H 的 2,521 beneficial / 3,848 harmful / 27,780 no-risk；frozen policy `R0_safe_accept` 为 186 beneficial / 0 harmful / 0 no-risk，`transfer_status=clean_transfer_with_supplement_level_coverage`。
- 输出：`outputs/stage18i_i2pnet_natural_run_report.json`、`outputs/stage18i_i2pnet_natural_policy_transfer_raw_report.json`、`outputs/stage18i_i2pnet_natural_frozen_policy_table.json`、`outputs/stage18i_i2pnet_natural_frozen_policy_audit.csv`、`outputs/stage18i_i2pnet_natural_bucket_composition.csv`、`outputs/stage18i_i2pnet_natural_magnitude_evidence_shift.csv`、`outputs/stage18i_i2pnet_natural_compatible_diagnostic.csv`、`outputs/stage18i_i2pnet_natural_transfer_report.json`、`outputs/stage18i_i2pnet_natural_transfer_audit.md`。
- 诊断边界：Stage18H rank0 compatible subset 是 2,463 行，direct labels 为 135 / 140 / 2,188，frozen policy accept 5 行且全为 beneficial；Stage18F native compatible rows 为 4,918，只是参考计数。semantic cache file/byte delta 为 0。
- 当前判断：Stage18I 可以写成 I2PNet-natural frozen-policy supplement evidence。它不是 Stage10 main table update，不是真实多上游整体成功，也不证明跨检测器泛化。

## 2026-06-30 Stage18H I2PNet-natural direct writeback effect-label audit

- 用户当时要求按 Stage18H protocol 推进，但保持 Stage10 冻结：不改 CalibGuard policy、不调 threshold、不改 BEVCalib-natural 主表，且本阶段不启动 Stage18I。
- 新增 `scripts/audit_stage18h_i2pnet_natural_effect_labels.py`。它从 Stage18G common-input manifest 中抽取 I2PNet-natural rank0 的 34,149 行，生成 Stage18H direct metric-harm manifest，并用 Stage5 risk-optimal label 规则生成 direct-writeback effect labels。
- 输出：`outputs/stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl`、`outputs/stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl`、`outputs/stage18h_i2pnet_natural_metric_harm_audit.json`、`outputs/stage18h_i2pnet_natural_effect_labels.csv`、`outputs/stage18h_i2pnet_natural_direct_writeback_audit.csv`、`outputs/stage18h_i2pnet_natural_magnitude_bins.csv`、`outputs/stage18h_i2pnet_natural_compatible_subset_diagnostic.csv`、`outputs/stage18h_i2pnet_natural_effect_label_report.json`、`outputs/stage18h_i2pnet_natural_effect_label_audit.md`。
- 当前结果：metric-harm / effect-label 已物化 34,149 / 34,149 行，direct-writeback labels 为 2,521 beneficial / 3,848 harmful / 27,780 no-risk；`audit_ready=true`、`ready=true`、`full_pool_effect_labels_materialized=true`。
- 诊断边界：BEVCalib full anchor 仍是 5,229 / 4,334 / 58,735，BEVCalib rank0 comparable pool 是 2,609 / 2,167 / 29,373，I2PNet rank0 full pool 是 2,521 / 3,848 / 27,780。rank0 compatible subset 为 2,463 行，结果为 135 / 140 / 2,188；Stage18F native 4,918 compatible rows 只作参考计数。
- full queue 已完成并通过完整性检查：manifest/result 均为 34,149 行，unique result candidate 为 34,149，无 missing、extra、duplicate，claim boundary 正确，0.5/1/2/4m effect metrics 完整。`scripts/run_openpcdet_metric_harm_queue.py` 保留 `--batch-size`、`--workers`、`--max-chunks` 作为断点型队列复用参数。
- 当前判断：Stage18H 自身只能写 full direct-writeback risk evidence，不能写 frozen-policy transfer 或 CalibGuard generalized to I2PNet；frozen-policy transfer 由 Stage18I 单独记录。

## 2026-06-30 Stage10.25 paper-facing closure audit

- 用户要求先完成 Stage10.25，把 Stage10.19-10.24 主证据链做成论文收口审计。
- 新增 Stage10.25 closure audit。它只读 Stage10.19-10.24 canonical outputs、README、主文、claim map、figure inventory 和 supplementary inventory；不改 policy、不调阈值、不新增 accept，也不启动 Stage18H。
- 输出：`outputs/stage10_25_paper_facing_closure_report.json`、`outputs/stage10_25_claim_consistency_scan.csv`、`outputs/stage10_25_main_table_figure_inventory.csv`、`outputs/stage10_25_forbidden_claim_scan.txt`、`outputs/stage10_25_paper_closure_audit.md`。
- 结果：`main_result_consistent=true`、`forbidden_claims_found=0`、`stage10_24_qualitative_only=true`、`stage18_not_merged_into_main_table=true`、`latex_compile_passed=true`。主结果仍是 68,298 full candidates 上 332 beneficial / 0 harmful / 0 no-risk。
- 当前判断：Stage10 主线已经具备 paper-facing freeze 条件；新增实验从 Stage18H/I2PNet-natural effect-label audit 另起，不再改 Stage10 主表。

## 2026-06-30 Stage10.24 qualitative case panel

- 用户要求把 Stage10.23 的低召回 / observable ambiguity 结论转成 reviewer-facing 真实案例图。
- 新增 Stage10.24 qualitative case audit。它只读 Stage10.19 locked audit、Stage10.20 update metadata、Stage10.23 ambiguous pairs、BEVCalib-natural candidate manifest 和本地 nuScenes 图像/点云；不改 policy、不调阈值、不新增 accept。
- 输出：`outputs/stage10_24_qualitative_case_manifest.json`、`outputs/stage10_24_qualitative_case_audit.md`、`outputs/stage10_24_case_metadata.csv`、`outputs/stage10_24_case_panels.jsonl`，以及 `paper/cvpr2027/figures/stage10_24_qualitative_certificate_panel.pdf`、`stage10_24_ambiguity_case_pairs.pdf`、`stage10_24_supplement_failure_modes.pdf`。
- 结果：12 个 case units、18 个展示候选，覆盖 accepted beneficial、deferred harmful、deferred no-risk、nearest harmful/no-risk ambiguity pairs。Manifest ready，且 `policy_changed=false`、`threshold_retuned=false`、`new_accepts=0`、`labels_used_for_policy_execution=false`。
- 当前判断：Stage10.24 支持把 Stage10.23 的边界讲清楚；它是 qualitative illustration，不是新统计证明，也不启动 Stage18H/I。

## 2026-06-29 Stage10.23 defer boundary / observable ambiguity audit

- 用户要求把低召回从弱点改写成 defer boundary：missed beneficial 是否在写回前可观测空间里与 harmful/no-risk 混叠，简单放宽是否会污染。
- 新增 Stage10.23 audit。它只读 Stage10.19 final locked candidate audit、Stage10.20 update-space metadata、Stage11 OOF recovery ranking 和 frozen policy table；不改 policy、不调阈值、不新增 accept。
- 输出：`outputs/stage10_23_defer_boundary_report.json`、`outputs/stage10_23_bucket_label_composition.csv`、`outputs/stage10_23_nearest_neighbor_ambiguity.csv`、`outputs/stage10_23_promotion_contamination_curve.csv`、`outputs/stage10_23_ambiguous_case_pairs.jsonl`、`outputs/stage10_23_defer_boundary_audit.md`，以及 `paper/cvpr2027/figures/stage10_23_defer_boundary_composite.pdf` 等图。
- 结果：non-accept pool 为 67,966 行，其中 missed beneficial 为 4,897。bucket composition 显示 risk-conflict、secondary-risk、missing-evidence、low-confidence 和 generic defer 都带有 harmful/no-risk 风险。最近邻审计显示 99.8% 的 missed beneficial 离 harmful/no-risk 比离 accepted beneficial 更近。positive-evidence、near-accept、relaxed-certificate 和 recovery 排序都很早出现 contamination。
- 当前判断：Stage10.23 支持把低召回写成 observable ambiguity / defer-boundary 结果；它不支持新增 accept，也不支持写成规则全局最优。

## 2026-06-29 Stage10.22 certificate ablation final table

- 用户要求把 Stage18B minimal sufficiency ablation 重新对齐到 Stage10.19 final lock，整理成 reviewer-facing final table。
- 新增 Stage10.22 audit。它只读 Stage10.19 final locked audit、Stage18B minimal sufficiency / boundary hardness / learning baseline outputs，以及 Stage10.19 指向的 frozen policy table；不改 policy、不调阈值、不新增 accept。
- 输出：`outputs/stage10_22_certificate_ablation_final_table.csv`、`outputs/stage10_22_certificate_ablation_cumulative_table.csv`、`outputs/stage10_22_certificate_ablation_report.json`、`outputs/stage10_22_certificate_ablation_audit.md`、`paper/cvpr2027/tables/certificate_ablation.tex`、`paper/cvpr2027/figures/certificate_ablation.pdf`。
- 结果：Full CalibGuard 仍是 332 beneficial / 0 harmful / 0 no-risk。移除 semantic、temporal、multi-camera、projection 或 risk veto 后都会产生 harmful 或 no-risk contamination。
- 当前判断：这一步补强的是“clean certificate requires all constraints”的论文表述；不能写成某个单独模块贡献最大，也不能写成 true zero risk 或 global optimality。

## 2026-06-29 Stage10.21 finite-sample reliability audit

- 用户要求把 332/0/0 从 “zero harmful” 改写成 finite-sample reliability：observed-clean accept region with contamination upper bounds。
- 新增 Stage10.21 audit。它只读 Stage10.19 final locked candidate audit、Stage10.20 metadata、raw geometric target depth 和 nuScenes density metadata；不改 policy、不调阈值、不新增 accept。
- 输出：`outputs/stage10_21_finite_sample_reliability_report.json`、`outputs/stage10_21_scene_bootstrap.csv`、`outputs/stage10_21_leave_one_scene_out.csv`、`outputs/stage10_21_stratified_upper_bounds.csv`、`outputs/stage10_21_finite_sample_reliability_audit.md`、`paper/cvpr2027/figures/stage10_21_reliability_upper_bounds.pdf`。
- 结果：主结果仍是 332 beneficial / 0 harmful / 0 no-risk；exact one-sided Clopper-Pearson 95% contamination upper bound 为 0.008983，rule-of-three 为 0.009036，约 0.9%。scene bootstrap 的 harmful/no-risk max 均为 0；leave-one-scene-out 最大单 scene accept share 为 3.0%。
- 当前判断：这一步补强的是论文安全表述。可以写 observed-clean finite-sample accept region，不能写真实风险严格为 0，也不能写 deployment-grade high recall。

## 2026-06-29 Stage10.20 accepted update non-triviality audit

- 用户要求补实验 2，审计 332 个 accepted beneficial 是否只是小扰动、无意义更新或 label threshold artifact。
- 新增 Stage10.20 audit。它只读 Stage10.19 locked candidate audit、Stage5 effect-label protocol、Stage10.12 v3 raw geometry、direct manifest 和 Stage10.16 同款 scene / weather / target-density metadata；不重跑下游、不改 policy、不调阈值、不新增 accept。
- 输出：`outputs/stage10_20_accepted_update_nontriviality_report.json`、`outputs/stage10_20_accepted_update_nontriviality.md`、`outputs/stage10_20_accepted_update_metrics.csv`、`outputs/stage10_20_update_magnitude_bins.csv`、`outputs/stage10_20_direct_writeback_update_space.csv`。
- 结果：accepted 332 仍是 332 beneficial / 0 harmful / 0 no-risk；near-zero accepted 为 0；rotation median 约 0.605 deg，translation median 约 0.0815 m，主 reprojection shift median 约 18.87 px；330 个 accepted 同时具有非零 pose 和 reprojection magnitude。
- `DeltaH` tightening sweep 显示：`DeltaH <= -0.005` 仍保留 296/332，`DeltaH <= -0.01` 保留 138/332。当前判断：accepted update 不是 no-op 集合，也不是纯阈值边缘噪声；但这仍是 audit-only evidence，不改变 332/0/0 主 claim。

## 2026-06-29 Stage10.19 final locked full audit

- 用户要求在论文提交前把主结果彻底锁死，防止 reviewer 质疑 full set 后调参。
- 新增 Stage10.19 final locked audit。它只读 BEVCalib-natural full 68,298 candidate manifest、Stage10.8/10.12 frozen policy table、Stage5 effect labels 和已存在 baseline report，不做 threshold search、不改 policy、不新增 accept。
- 输出逐候选锁定表：每行包含 `candidate_id / T_base / T_prop / action / bucket / offline_label / DeltaH`。三方 join 全部通过，`DeltaH` 无缺失。
- 锁定方法表：No update 为 0/0/0；direct writeback 为 68,298 accepted、5,229 beneficial / 4,334 harmful / 58,735 no-risk；naive Gate F 为 6,803 accepted、604 / 510 / 5,689；intermediate rule 为 3,890 accepted、354 / 271 / 3,265；CalibGuard-Rule 为 332 / 0 / 0。
- 当前判断：主结果通过 final lock，仍是 observed-clean high-precision subset。这个包加强的是 reproducibility 和 anti-leakage 可信度，不改变“非部署级高召回”的边界。

## 2026-06-29 strict mainline review and evidence-boundary repair

- 用户要求按主线流程做完整严格 review，并修复代码、逻辑、结论和数学口径问题。
- 本轮动态重跑 opening、reproduction、local-pair、workspace consistency、mathematical claim contract、data governance、workspace hygiene、README visualization integrity、Stage18E ladder、Stage18D unified I/O smoke、Python compile、LaTeX compile，以及 outputs JSON/JSONL/CSV 全量解析。
- 修复 1：`scripts/audit_workspace_data_governance.py` 仍按 Stage18E 旧口径要求 I2PNet-natural 为 G0、recovery rows 为 6,019；已改为接受当前 Stage18F/G 后的 G1 adapter-compatible / U3 pool-ready 状态，同时继续要求 effect-label audit 和 frozen-policy audit 未物化时不得写成 transfer success。
- 修复 2：README 可视化审计发现 Stage 0-8 图包缺图且早于生成脚本；已重新生成真实场景图包，并重跑 integrity audit 到 ready。
- 修复 3：论文包 `main.tex`、`paper/cvpr2027/README.md` 和 `claim_evidence_map.md` 还保留 “I2PNet-natural 缺 natural-current manifest / G0” 的旧表述；已同步为当前事实：I2PNet-natural 已有 68,298 行 trainval natural-current manifest、覆盖 34,149 个 samples，是 G1 adapter-compatible / U3 pool-ready，但还不是 zero-shot transfer success；UniCalib-natural 仍为 G0/U0 blocker。
- 当前判断：主结果仍是 BEVCalib-natural frozen CalibGuard-Rule 的 332 beneficial / 0 harmful / 0 no-risk observed-clean subset。Stage18E/F/G 只支持真实多上游评估门和输入池准备，不支持正向多上游泛化。有限 claim contract 通过，但不能写真实风险严格为 0。

## 2026-06-27 Stage18H I2PNet-natural full upstream pool materialization

- 用户要求把 I2PNet-natural 从 val-only adapter 推进到完整上游 pool，而不是用 6,019 个 val samples 代表 trainval。
- 修复并启用 `scripts/run_i2pnet_trainval_candidate_pipeline.py`：先写 I2PNet trainval test split，再跑 seed7/seed11 的 I2PNet inference，两个 seed 各写出 34,149 行，合计 68,298 行 trainval candidate cache。
- Stage18F 默认切到 trainval cache，写出 `/home/jasongao/Data/CalibGuard/cache/candidates/i2pnet_natural_candidates_nuscenes_trainval.jsonl`。结果：68,298 行 manifest contract 通过，覆盖 34,149 个 unique samples；4,918 行通过几何 compatible subset。
- Stage18G 重新审计后，BEVCalib-natural 和 I2PNet-natural 都是 `U3_full_common_input_ready`，pairwise executable pool 为 34,149；UniCalib-natural 仍是 `U0_blocker`。
- 当时判断：I2PNet-natural 上游 pool 已实现，但 effect-label audit 和 frozen policy audit 在该时间点还没有跑，不能写成第二上游 zero-shot transfer。这个判断已由 Stage18H/I 更新为 direct-label risk baseline plus frozen-policy supplement evidence。

## 2026-06-27 Stage18G universal upstream pool protocol

- 用户要求把上游比较的 sample pool 一次性限定清楚，不再被当前第二上游只覆盖 6,019 个 val samples 的现状牵制。
- 新增 `scripts/audit_stage18g_universal_common_input_protocol.py`，把 `target_common_input_pool` 固定为 BEVCalib-natural 完整 nuScenes trainval 输入：34,149 个 CAM_FRONT/LIDAR_TOP samples。
- 新增 Stage18G 输出：`outputs/stage18g_universal_upstream_pool_manifest.csv`、`outputs/stage18g_upstream_pool_coverage_audit.csv`、`outputs/stage18g_upstream_pool_missing_samples.csv`、`outputs/stage18g_common_input_candidate_manifest.csv`、`outputs/stage18g_universal_common_input_protocol_report.json`。
- 当前覆盖已由 Stage18H 更新：BEVCalib-natural 和 I2PNet-natural 都是 `U3_full_common_input_ready`，覆盖 34,149 / 34,149；UniCalib-natural 是 `U0_blocker`。
- 判断更新：I2PNet-natural full upstream pool 已由真实 trainval `T_prop` materialization 实现，但 full transfer claim 仍必须等 effect-label audit 和 frozen-policy audit。

## 2026-06-27 Stage18F I2PNet-natural materialization

- 用户要求按 Stage18F protocol 推进 I2PNet-natural，目标是从 manifest-missing G0 推到至少 G1，而不是先证明第二上游成功泛化。
- 新增 `scripts/audit_stage18f_i2pnet_natural_materialization.py`。它从旧 I2PNet recovery cache 读取 `pred` 作为 absolute `T_prop`，从 nuScenes/OpenPCDet CAM_FRONT 标定重建 natural-current `T_base`，不使用 I2PNet artificial init。
- 新增 Stage18F 输出：`outputs/stage18f_i2pnet_natural_candidate_manifest.csv`、`outputs/stage18f_i2pnet_natural_contract_audit.csv`、`outputs/stage18f_i2pnet_natural_magnitude_bins.csv`、`outputs/stage18f_i2pnet_natural_compatible_subset_manifest.csv`、`outputs/stage18f_i2pnet_natural_transfer_report.json`。
- 全量结果已由 Stage18H 更新：I2PNet-natural trainval manifest 写出 68,298 行，contract 通过；4,918 行通过几何 compatible subset。Stage18E ladder 仍同步为 I2PNet-natural `G1_adapter_compatible`，UniCalib-natural 仍是 G0。
- 当时判断：I2PNet-natural 已成为合法第二上游 adapter；Stage18H 后已有 full direct-writeback labels，但 frozen policy audit 在该时间点还没有跑。这个判断已由 Stage18I 更新为 186 beneficial / 0 harmful / 0 no-risk 的 supplement-level frozen-policy evidence。

## 2026-06-27 strict workspace review and Stage18E contract hardening

- 本轮按 final-package review 重新跑 opening、reproduction、local-pair、Stage18B/C/D/E、I/O contract、figure generation、workspace consistency、data governance、mathematical claim contract、Python compile 和 whitespace check。
- 结论：当前主结果仍是 BEVCalib-natural 332 beneficial / 0 harmful / 0 no-risk；Stage18C 仍是 real-current transfer blocker；Stage18D 是 controlled simulated update-selection extension；Stage18E 只是真实多上游接入 scaffold，不是多上游泛化成功。
- 修复：把 Stage18E 接入 workspace consistency、data governance 和 mathematical claim contract。Stage18F 后，contract 允许 I2PNet-natural 处于 G1 adapter-compatible，但继续拦截真实多上游成功的未否定表述。
- 修复：核心 schema 接受当前主线使用的 `no_risk_change` effect label；Stage18E 审计脚本现在会输出简短 JSON，避免静默通过。
- 清理：删除 Python `__pycache__` 和 LaTeX aux/log/out/bbl/blg/fls/fdb/xdv 类编译副产物；保留 PDF、figure、preview 和 canonical outputs。
- 判断：本轮没有改 policy、没有重调阈值、没有把 Stage18D/E 合进 Stage10.12 主表。当前可说的是有限本地证据链一致，不可说真实风险严格为 0 或真实多上游泛化已完成。

## 2026-06-27 Stage18E real multi-upstream generalization scaffold

- 用户要求把上游模型板块整理成真实多上游泛化审计，顺序锁定为 BEVCalib-natural、I2PNet-natural、UniCalib-natural；第一阶段固定下游为 OpenPCDet-BEVFusion。
- 新增 `scripts/audit_stage18e_multi_upstream_generalization.py` 和 schema `UpstreamCandidateManifestRecord`，统一候选 manifest 字段：`candidate_id / sample_token / upstream_source / protocol / reproduction_label / T_base / T_prop / T_ref / matrix_convention / source file / leakage flags`。
- 新增 Stage18E 输出：`outputs/stage18e_multi_upstream_generalization_report.json`、`outputs/stage18e_multi_upstream_contract_audit.csv`、`outputs/stage18e_multi_upstream_generalization_ladder.csv`、`outputs/stage18e_multi_upstream_manifest_smoke.jsonl`。
- 当前结果已由 Stage18H 更新：BEVCalib-natural 是 `G3_frozen_zero_shot`，保持 332 beneficial / 0 harmful / 0 no-risk；I2PNet-natural 是 `G1_adapter_compatible`，已有 68,298 行 trainval natural-current manifest、4,918 行 compatible subset 和 full direct-writeback labels，但 frozen-policy audit 仍未完成；UniCalib-natural 是 `G0_blocker`，因为 official / near-official manifest 未物化。
- 判断：Stage18E 落地的是真实多上游接入门和降级阶梯，不是多上游泛化成功。主结果不改，policy 不重调，Stage10.12 主表不覆盖。

## 2026-06-27 Stage18D unified upstream/downstream I/O contract audit

- 用户怀疑第二上游/下游可能存在错误坐标系、公式或逻辑处理，要求严格检查能否把第一/第二上游和第一/第二下游同化成同一个接口。
- 新增统一 I/O 契约审计。全量结果显示 `coordinate_formula_logic_contract_passed=true`：BEVCalib 和 I2PNet 都能表示成 `T_base / T_prop / T_ref`；I2PNet 的 `pred` 按源码和几何诊断固定为 absolute `T_prop`，不使用 labels 或 downstream metrics 选 convention。
- 下游公式审计通过：OpenPCDet-BEVFusion 通过 `sensor2lidar` 字段重建同一个 LiDAR-to-camera `T`；MV2D 几何上也消费 `K@T`，但其 `extrinsics` 字段必须写 `T.T`，直接写 `T` 会造成错误投影。
- 当前 `fully_flexible_runtime_switch_ready=false`。原因不是 CalibGuard 参数，也不是已证实坐标方向错，而是 MV2D official runtime/input adapter 未物化：当前 OpenPCDet 10-sweep info 缺 MV2D two-frame/30f camera-sweep 输入、`cam_intrinsic` alias，以及 camera sweep 的 `lidar2img / intrinsics / extrinsics`。
- 判断：理论同化成立，几何/公式层通过；第二下游当前不能写成 cross-downstream 成功。

## 2026-06-26 Stage18D controlled simulated update selection

- 用户要求把 CalibGuard 从单一 online writeback controller 改写成 **extrinsic update selection / pre-update risk control**：给定 `T_base / T_prop / T_ref`，只用更新前可见证据判断是否允许切换。
- 新增 Stage18D 审计包。BEVCalib-natural 仍是主结果 332 beneficial / 0 harmful / 0 no-risk；Stage18C 保留为 real-current transfer contract blocker；Stage18D 测 controlled simulated update protocol，不修复也不覆盖 Stage18C。
- I2PNet-sim 把 `init / pred / gt` 映射为 `T_base / T_prop / T_ref`。正式 policy audit 固定 `T_prop=pred`，pred semantics sanity audit 记录 absolute / inverse / residual diagnostic，但不能用 labels 或 downstream metrics 选择 convention。
- GT-perturb-sim 改用 `construction_type`，并生成 paired reverse direction：同一对扰动外参形成 `a_to_b` 和 `b_to_a` 两个 update。真正 `offline_effect_label` 只由 `Delta H = H(T_prop) - H(T_base)` 决定。
- Full audit 结果：BEVCalib-natural 保持 332 beneficial / 0 harmful / 0 no-risk；I2PNet-sim 因 evidence-ready 只有 8/6,019，当前为 blocker；GT-perturb-sim 在 136,596 paired-direction rows 上 accepted 332 beneficial / 0 harmful / 0 no-risk，为 validated_extension。
- 统一 hard boundary：`reference_used_for_policy_execution=false`、`downstream_used_for_policy_execution=false`、`labels_used_for_policy_execution=false`、`policy_changed=false`、`threshold_retuned=false`、`stage18d_accept_merged_into_main_table=false`。
- 判断：Stage18D 的证据级别是 extension evidence 或 simulated-source limitation；不影响 BEVCalib-natural 主结果。

## 2026-06-26 Stage18C generalization closure blocker audit

- 用户要求按修正版 Stage18C 执行：先做 MV2D extrinsic sensitivity D0，再决定是否跑第二下游主实验；I2PNet 先做 candidate contract 和 pose + reprojection compatible subset。
- 新增 Stage18C 审计包。主结果保持 332 beneficial / 0 harmful / 0 no-risk，不改 frozen policy，不重调阈值，不把 Stage18C accept 合入主表。
- 结果：MV2D 静态合约显示 `lidar2img` / `extrinsics` / query geometry 链路存在；20/20 smoke rows 在 patch `T_cur -> T_cand` 后几何张量变化。但当前 official runtime / detection output sensitivity 没建立，所以 D0 为 blocker，`downstream2_extrinsic_sensitive=false`，metric noise floor 未计入可用估计。
- 结果：I2PNet candidate semantics 已检查，pose magnitude + reprojection magnitude 双门控已生成；final compatible rows 为 0，`i2pnet_coordinate_contract_passed=false`。
- 判断：Stage18C 的价值是把泛化失败从“方法失败”改写成清楚的接口 blocker。当前只能写 `generalization_claim_level=blocker`，不能写 MV2D cross-downstream generalization，也不能写 I2PNet cross-source transfer 成立或失败。

## 2026-06-26 Stage18B CVPR reviewer-risk reduction

- 用户要求工作重点切到 CVPR reviewer-risk reduction，覆盖 cross-distribution、minimal sufficiency、strong learning、calibration、boundary hardness 和 basin geometry 六类攻击面。
- 新增 Stage18B 审计包。主结果保持 332 beneficial / 0 harmful / 0 no-risk，不改 frozen policy，不新增 accept。
- 结果：BEVCalib 主源和常规 scene splits 保持 clean accept composition；I2PNet source axis 仍 blocked；sensor noise 和 candidate swap 会迅速产生 unsafe accepted rows。
- 结果：leave-one-out / cumulative ablation 显示移除 semantic、temporal、multi-camera、projection 或 risk veto 都会引入 contamination；三类强学习对照中 pairwise ranker 打平 332/0/0，但没有严格超过 rule。
- 论文包新增四张图：cross-distribution stability、minimal sufficiency ablation、learning calibration、boundary hardness and geometry。
- 判断：Stage18B 支持把主张写成有限候选池内的 observed-clean safety region，但仍不能写 global optimality、true zero risk、universal non-learnability 或 deployment-grade high recall。

## 2026-06-26 Stage18A CVPR reviewer-risk closure

- 用户要求先暂停深度学习替代主线，补齐 CVPR reviewer 会卡的四组证据：稳定性、rule-vs-learning Pareto、边界紧性和形式化表述。
- 新增 Stage18A 审计包。主结果保持 332 beneficial / 0 harmful / 0 no-risk，不改 frozen policy，不新增 accept。
- 结果：same-feature linear、MLP 和 Stage17 acceptance field 都没有在已审计安全区间支配 CalibGuard-Rule；5% near-accept 放松已经引入 17 个 no-risk；bucket promotion 第一步引入 155 个 no-risk；recovery top-k 没有达到 20+/0/<=5 expansion bar。
- 论文包新增三张图：safety-recall Pareto、contamination emergence、recovery-space decomposition。正文新增有限 non-dominance proposition，只限定在当前 68,298 候选池和已审计模型族内。
- 判断：Stage18A 支持“有限审计内的结构化安全边界发现”写法，但仍不能写全局最优、真实零风险或 learning 不可能。

## 2026-06-26 工作区整理和 Stage18 状态收束

- 本次整理把根目录四件套改成研究工作台入口：`README.md` 讲课题和当前判断，`state.md` 讲当前事实和证据边界，`artifact_index.md` 讲证据入口，`worklog.md` 讲关键历史。
- `scripts/` 和 `outputs/` 不移动、不删除。整理方式改为在索引里标注 canonical / supporting / legacy，避免破坏已有 gate。
- 当前论文包 `paper/cvpr2027/` 保留为 bounded-controller baseline。
- 边界不变：Stage17 是 deep branch negative evidence，不能新增 accept，不能合入 policy。

## 2026-06-26 Stage17 constrained level-set acceptance field audit

- 用户要求实现 constrained level-set estimation over observable decision manifold，并覆盖 direct scalar acceptance field、uncertainty field、calibration、Lipschitz boundary audit 和 accept-composition ablation。
- 结果：Stage17 完成实现和审计，但 verdict 是 `not_ready_to_replace_mainline`。主 run 的 full audit 为 4 beneficial / 0 harmful / 0 no-risk；uncalibrated top-332 为 135 beneficial / 17 harmful / 180 no-risk。
- 判断：这条 deep branch 没有达到 replacement gate，不能替代 332/0/0，也不能改论文主方法。

## 2026-06-26 strict workspace review and mathematical claim contract

- 用户要求做严格工作区 review，并追问数学意义上是否无误。
- 本轮重跑 readiness、reproduction、workspace consistency、data governance、hygiene，以及关键 Stage 10-16 审计；全量 Python compile 和 outputs JSON/JSONL 解析通过。
- 新增数学 claim contract，把当前有限本地产物压成可机器检查的 proof obligations。
- 结论：当前本地证据链一致，但这不是对真实世界风险为 0 的证明。观测 0 harmful 不等于真实风险严格为 0。

## 2026-06-25 Stage16 / Stage16.2 observable branch

- Stage16 实现 observable-only offline side branch，检查 utility normalization、frozen complement mask、invariance sensitivity、softmax complement-only 和 332 isolation。
- Stage16 严格 complement 为空，只能用 diagnostic complement 验证链路；它证明 implementation protocol 可跑，不证明 learned safe expansion。
- Stage16.2 做 freedom / identifiability audit。projection baseline 对 learned score 的解释 R2 为 0.9216，learned-vs-projection Spearman 为 0.9942，residual beneficial AUC 为 0.502。
- 结论：`C_rule_projection_sufficient_statistic`。当前 learned ordering 没有提供独立安全扩展证据。

## 2026-06-22 Stage13.5 / Stage14 / Stage15 SSL branch

- 冻结 CalibGuard-Rule baseline，主结果保持 full 68,298 上 332 beneficial / 0 harmful / 0 no-risk。
- Stage14 构建 SSL manifest 并训练 token-set representation。训练不读取 R0-R5、Stage 5 effect labels、GT、downstream 输出或 Stage 10 policy action。
- Stage15.1 full-scale SSL audit 覆盖 63,370 行，覆盖原 332 accept；但 zero-harmful / zero-no-risk 前缀没有新增 beneficial，verdict 是 `quality_audit_only_candidate`。
- 结论：SSL 只能作为表示审计和失败边界，不能写成 learned safe accept expansion。

## 2026-06-21 Stage13 泛化补强和语义诊断

- I2PNet val-only 6,019 行候选缓存、metric-harm rows 和 Stage5-style effect labels 已物化。
- 语义诊断确认 I2PNet prediction export 是 init / pred / gt；当前 cache 把人工扰动 init 当成 CalibGuard current，导致 current-candidate 幅度远大于 BEVCalib 主线。
- 结论：Stage13 blocker 不能写成 CalibGuard 方法泛化失败，也不能写成 I2PNet 模型坏。第二 camera-sensitive downstream 仍未形成合法泛化证据。

## 2026-06-20 Stage12 CVPR baseline package

- Stage12 补齐 risk-coverage curves、方法合同、候选源/第二下游预检、统计可靠性和 claim-evidence map。
- 主结果保持 332/0/0，不把 learned surrogate 或 recovery pool 合入主表。
- 结论：这一步形成 bounded-controller CVPR baseline package，但仍有泛化和深度学习方法风险。

## 2026-06-20 Stage10.16-10.18 主结果整理

- Stage10.16 做 full split robustness：有 accept 的 split 全部保持 0 harmful / 0 no-risk。
- Stage10.17 做 full-pool baseline / ablation：直接写回、positive-only、naive Gate F 和中间规则都会混入 harmful 或 no-risk。
- Stage10.18 把主结果、split robustness、baseline / ablation 和 recovery-pool 负边界整理成论文主表和 Results draft。
- 结论：CalibGuard-Rule 的价值是 high-precision / low-recall，不是高召回部署级自动更新。

## 2026-06-18 to 2026-06-20 Stage10 full frozen transfer

- Stage10.12 完成 full 68,298 frozen transfer。
- 最终 R0-safe accept 为 332 beneficial / 0 harmful / 0 no-risk。
- 缺失证据、risk-conflict、secondary-risk 和 low-confidence 继续 defer。
- 结论：这是当前工作区的安全锚点；深度分支的替换门槛是 332/0/0。

## 压缩历史

- Stage 0-2：固定系统位置、真实 nuScenes 数据和候选外参来源。
- Stage 3-5：固定下游评价、direct writeback 风险基准和 effect labels；这些只用于离线 evaluation。
- Stage 6 已冻结：写回前输入边界固定，不能读取 GT、effect labels、下游结果或下游模型内部特征。
- Stage 7-8：冻结语义区域和同一场景连续帧数据基础。
- Stage 9 v2 / Gain_v2：冻结失败诊断基线。
- Stage 9 v6：非前视语义能提供正证据，但不能直接支撑 full safe policy。
- Stage 10：形成并冻结 332/0/0 主结果。
- Stage 11：轻量学习和 policy distillation 不能替代干净 accept。
- Stage 12：形成 bounded-controller CVPR baseline package。
- Stage 13：泛化轴 blocked。
- Stage 14-17：学习旁路和 deep branch 均未达到替代主线门槛。
## 2026-07-16 18:20 /00 Full research restart

- Trigger: two independent audits found direct label leakage in the predictive
  features and direct label use in the historical controller bucket; the user
  requested a complete restart from topic selection.
- Outcome: stopped all CalibGuard reruns and paper repair; retired the old
  controller/observability route and cleared every positive claim from the
  active state.
- Evidence:
  `outputs/aaai_p3_label_leakage_incident.json`,
  `outputs/aaai_historical_controller_label_circularity_incident.json`,
  `outputs/aaai_p3_source_and_context_confounding_audit.json`.
- Changed: rewrote the root entry/state/plan/index and added a restart charter
  plus failure register. Historical artifacts remain in place as Tier-2
  forensic evidence.
- Verification: no CalibGuard experiment process remains; the unrelated
  `/home/jasongao/Study/AAAI` run was not touched.
- Next: finish topic selection, live asset feasibility, and the clean
  intervention protocol before creating any new experiment.
