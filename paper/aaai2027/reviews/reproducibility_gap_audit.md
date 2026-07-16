# CalibGuard AAAI Reproducibility Gap Audit

审计时间：2026-07-16  
审计对象：当前工作树、Git tracked 边界、AAAI 分析环境、外部感知仓库、数据与权重、readiness JSON，以及 P1/P2/P3/论文图表的重建路径。  
审计方式：只读检查和低成本环境探针；未安装大依赖，未触碰正在运行的 clean P3。

## 结论

当前工作区不能称为“从 nuScenes 原始输入到论文结果的端到端可复现仓库”。

更准确的分层结论是：

| 复现层级 | 当前结论 | 解释 |
|---|---|---|
| 只克隆 Git 仓库 | **不完整** | 分析代码、环境声明、两张 Stage23B 大表和多数论文材料在 Git 中，但 P1 raw trail、P3 OOF/P3-v2 数据、外部仓库、权重和大量历史输入不在仓库。 |
| 在当前审计主机重算派生统计 | **部分可行** | 隔离分析环境可靠；P1 派生聚合与 P2 可依赖本机 hash-locked 文件重算。clean P3 尚未完成正式冻结，旧 canonical P3 又已因标签泄漏失效。 |
| 从公开 nuScenes + 权重重跑候选、检测、effect labels | **阻塞** | 候选缓存、候选外参矩阵、精确下游权重、历史策略锁、外部补丁和感知环境冻结均不完整。 |
| 完整重建整篇论文、图、表和全部主张 | **阻塞** | 当前图表依赖的部分大表是 ignored local artifacts；旧 P3 统计不可继续使用，clean 结果尚未形成完整 release family。 |

这不是“小修一下 requirements”就能解决的问题。真正缺的是实验 lineage：哪些源码、补丁、权重、候选矩阵和策略锁共同生成了每一行最终标签。

## 1. 当前可复现的部分

### 1.1 AAAI 统计、绘图和测试环境

隔离环境 `.venv-aaai-analysis` 当前通过 `pip check`，核心版本与 tracked lock 一致：

- Python 3.13.12
- NumPy 2.4.6
- pandas 3.0.3
- scikit-learn 1.8.0
- SciPy 1.17.1
- Matplotlib 3.10.9
- seaborn 0.13.2
- PyArrow 24.0.0
- joblib 1.5.3

对应入口均已 tracked：

- `requirements-aaai-analysis.txt`
- `requirements-aaai-analysis-lock.txt`
- `environment-aaai-analysis.yml`
- `configs/aaai27/reproduction_paths.example.toml`

这套环境适合 P1/P2/P3 统计、测试和绘图，不包含 PyTorch、nuScenes devkit 或 CUDA 感知栈。这个拆分是合理的。

本机还具备论文编译工具：TeX Live 2023、`latexmk`、`pdflatex`、BibTeX、Poppler。它们目前只是系统级现状，没有进入可移植容器或系统依赖锁。

### 1.2 Git 中可直接取得的主要派生数据

两张关键大表已强制加入 Git，并有固定 SHA-256：

| 文件 | tracked | 大小 | SHA-256 | 能支持什么 |
|---|---:|---:|---|---|
| `outputs/stage23b_prewriteback_evidence_table.csv` | 是 | 90,816,634 B | `1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c` | P1 派生聚合、P3 rank-0 特征/标签主表 |
| `outputs/stage23b_sample_relation_table.csv` | 是 | 10,295,305 B | `dd3c0f1fd689b6797083534e66a59dc53491fb8bf0a384a970c9242bad64d741` | 两候选源的同样本关系审计 |

仅依赖 Stage23B 表，P1 脚本可以重建以下**后验聚合**：

- BEVCalib direct writeback：5,229 beneficial / 4,334 harmful / 58,735 no-risk；
- retrospective accepted composition：332 / 0 / 0；
- I2PNet rank-0 direct writeback：2,521 / 3,848 / 27,780；
- scene concentration、bootstrap 和 leave-one-scene-out 描述。

这些数字可以从 tracked materialization 重算，但不能恢复候选矩阵、历史策略冻结时间线或 scene-disjoint confirmation。

### 1.3 nuScenes 本地数据

本机 `/home/jasongao/Data/Nuscenes` 当前约 257 GiB，以下布局均存在：

- `v1.0-trainval`
- `samples`
- `sweeps`
- `maps`
- `can_bus`

当前文件计数包括 409,778 个 sample blob 和 320,564 个 sweep blob；trainval metadata 与 OpenPCDet info PKL 也在本机。数据足以支撑既定 trainval / 10-sweep 输入检查。

边界是：nuScenes 不属于本仓库，复现者仍需自行取得数据授权。当前存在的
`/home/jasongao/Data/CalibGuard/nuscenes -> /home/jasongao/Data/Nuscenes`
只是本机兼容 symlink，不是数据发布或路径可移植性方案。

## 2. 只能依赖 hash-locked materialization 的部分

### 2.1 Stage23B 无法从它声明的上游输入重新生成

Stage23B builder 完整物化需要以下七个输入；当前七个都缺失且未 tracked：

1. `outputs/stage22a_full_data_to_downstream_contract_report.json`
2. `outputs/stage22a_candidate_bank_contract.csv`
3. `outputs/stage10_12_full_68298_frozen_policy_table.json`
4. `outputs/stage18i_i2pnet_natural_frozen_policy_table.json`
5. `outputs/stage21b_token_manifest.jsonl`
6. `outputs/stage23a_hard_boundary_dataset_report.json`
7. `outputs/stage23a_source_disagreement_table.csv`

因此当前两张 Stage23B canonical 表属于“保存下来的、哈希锁定的中间物化”，不是可从更早原始输入重建的结果。`--repair-derived-from-canonical` 只能恢复 summary/report，不能恢复上述 lineage。

### 2.2 P1 raw effect trail 只在本机和 E 盘镜像存在

以下三个大文件存在于当前机器，但被 `.gitignore` 排除：

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `recovery/p1_stage5_raw/nuscenes_bevfusion_metric_harm_10sweep.legacy_complete.jsonl` | 283,215,453 B | `b2beebeea8b2211333bf6aba18a63e97608fb18aeb4036c015e234e7b98c7152` |
| `recovery/p1_stage5_raw/nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl` | 45,742,550 B | `d82f49ffaa543e2d8d0dbf9e807675fda4a9b88b4eedb33bafc8ef75b19af719` |
| `recovery/p1_stage5_raw/stage5_risk_optimal_effect_labels.rebuilt.jsonl` | 171,714,003 B | `26579132bdb4db2fa996a5f40a8b4ebf6fe3df147f88e132f63c7dc0dfb6e310` |

前两项来自当前 Git 对象库中的 unreachable blobs；普通 clone 不会取得这些对象。E 盘另有
`/mnt/e/CalibGuard_recovery/p1_stage5_raw_20260716.tar.zst`
本地镜像，约 34 MiB。这个镜像提升了本机灾难恢复能力，但不是投稿附件或公开复现资产。

所以 P1 目前是：

- 本机：可验证 raw metric trail 与 Stage23B 标签零错配；
- 干净 clone：只能重建后验聚合，不能验证 raw metric trail；
- 外部审稿人：除非另行提供压缩包和许可说明，否则不能完整重算 P2 的 R0--R5 sensitivity。

### 2.3 P3/P3-v2 当前不是可发布的冻结 family

当前 `outputs/aaai_p3_feature_manifest.csv` 仍是旧 44-feature family，并包含
`coverage_category`。机器审计已经确认该字段直接读取离线 effect labels：

- `true_harmful_like` 本身对 harmful 的 ROC-AUC 为 0.9192；
- 目标排序后的类别 ROC-AUC 为 0.9588；
- 因此旧 P3、P3-v2、结果图和 submission readiness 均无效。

当前清理后的 43-feature P3 正在另一路径运行，本审计没有触碰它。在 clean canonical 正式发布、重新计算哈希和 P3-v2 之前，不能把任何 P3 family 写成“可复现主结果”。

旧 `outputs/aaai_p3_oof_scores.csv` 还存在一个发布问题：它约 27 MiB、被 `outputs/` ignore、未 tracked。P3-v2 的主要输出目录同样未 tracked。即使旧结果没有泄漏，干净 clone 也无法直接重算 P3-v2 或重新绘制当前 Figure 2/3。

## 3. 无法端到端复现的确切原因

### 3.1 三个 primary candidate cache 全部缺失

当前 live 路径下均不存在：

- `bevcalib_candidates_nuscenes_trainval.jsonl`
- `i2pnet_candidates_nuscenes_trainval.jsonl`
- `i2pnet_natural_candidates_nuscenes_trainval.jsonl`

历史 readiness JSON 中“candidate cache exists=true”是旧快照，不能代表当前文件系统。没有这些文件，候选生成、候选外参写入和后续 detector replay 无法启动。

### 3.2 候选的完整几何 provenance 缺失

Stage23B 只保留：

- candidate ID；
- sample token；
- 旋转/平移幅度；
- 部分派生 pre-writeback feature；
- 离线 label 和 DeltaH。

它没有保存每个候选的完整 `T_base` / `T_prop` 4×4 矩阵。历史 Stage10.19 per-candidate lock、transform cache 和原始 hash manifest 也已缺失。

因此无法从 Stage23B 反推出 detector 真实接收的外参，更不能逐行重放 current/candidate 两次感知推理。

### 3.3 当前检查的 BEVFusion 权重不是历史 effect-label 路线的同一权重

当前 AAAI readiness checker 检查的是：

- `/home/jasongao/Study/AAAI/checkpoints/bevfusion_lidar-cam_nuscenes.pth`
- SHA-256 `e68c6c084d8971f4f879751b0ed3981f575c24ee3cf385a1e39197c26a9bb3ab`
- 文件未 tracked，且位于另一个工作区。

历史 OpenPCDet-BEVFusion 10-sweep readiness 记录的权重是：

- `/home/jasongao/Data/CalibGuard/checkpoints/openpcdet_bevfusion/openpcdet-bevfusion.pth`
- SHA-256 `3030d7a9f46b0cef0a1d0cddf26472dc32ba8d85826b0c752c713c95185486e9`

后者当前已不存在。两者哈希不同，不能互相替代。P1 raw metric JSONL 只写了
`OpenPCDet-BEVFusion MAX_SWEEPS=10`
这一逻辑 route，没有逐行冻结 checkpoint hash、OpenPCDet commit、配置 hash 和补丁 hash。

这意味着：即使当前有“一份 BEVFusion 权重”，也不能声称能重现历史 effect labels。

### 3.4 其他历史模型资产也已不存在

2026-07-13 的历史 JSON 曾记录以下本地资产 ready：

- BEVCalib checkpoint `72c93f5d...`;
- I2PNet repo、checkpoint zip 和三份 checkpoint；
- OpenPCDet-BEVFusion checkpoint `3030d7a9...`;
- Swin-T pretrain `cc8189aa...`;
- TransFusion-Lidar checkpoint `70422866...`;
- MV2D checkpoint `1b78943d...`.

当前 `/home/jasongao/Data/CalibGuard` 只剩 nuScenes symlink，上述 checkpoint/cache/source 目录均已删除。对应历史 `ready=true` 只能作为 provenance 记录，不能作为 live readiness。

### 3.5 外部代码没有进入主仓库的可移植边界

`external/` 整体被 `.gitignore` 排除，不是 submodule。干净 clone 不包含以下仓库：

| 仓库 | 当前 commit | live 状态 | 复现影响 |
|---|---|---|---|
| BEVCalib | `185a59952fb8415ea62c556a677d0286da69aa0c` | 2 个源码修改 | `local_files_only` 和移除 Open3D import 的补丁未归档 |
| BEVFusion | `326653dc06e0938edf1aae7d01efcd158ba83de5` | 源码 clean | commit 可记录，但 clone/bootstrap 未集成 |
| MV2D | `7f87e32d005cacd21d1f3744d6660b6b4bebcfaa` | 16 个未跟踪 `__pycache__` | checker 把字节码误算成 source dirty；源码本身未见 diff，但运行栈仍未冻结 |
| OpenPCDet | `233f849829b6ac19afb8af8837a0246890908755` | 4 个源码修改 | 包含 NumPy 兼容、可选 Argo2、batch collate 等本机补丁，未归档 |

MV2D 的 16 个 dirty entries 只是 `__pycache__`，不是历史源码补丁。当前 checker 对“源码是否精确”判得过粗；但 MV2D 仍因环境、输入 info 和 checkpoint 缺失而不能运行。

### 3.6 没有感知链的完整环境锁

根目录只有 AAAI analysis 环境锁，没有对应以下真实本机感知栈的 environment/container：

- Python 3.13.12
- PyTorch 2.12.0+cu130
- CUDA toolkit 13.2
- NVIDIA driver 610.74
- NumPy 2.4.6
- spconv 2.3.8
- nuscenes-devkit 1.2.0
- 本机编译的 OpenPCDet CPython 3.13 CUDA 扩展

名为 `calibguard-bevfusion` 的 conda 环境当前只有 Python 3.10、pip 和 setuptools，没有 torch 或感知依赖，不能承担环境复现入口。

BEVCalib 自带 requirements 又声明 Torch 2.0.1/cu118、NumPy 1.23.5、Open3D 0.16.1 等旧栈，与当前实际运行栈明显不同。现在“能跑”依赖本机已有包、局部补丁和编译产物，而这些状态没有被单一 lock/container 描述。

### 3.7 路径仍不便携

当前 checker 发现 69 个脚本中有 74 处
`/home/jasongao/Data/CalibGuard`
硬编码。clean P3 另外硬编码
`/home/jasongao/Data/Nuscenes/v1.0-trainval/scene.json`。

现有 TOML 只覆盖新 AAAI readiness 入口，不能驱动历史候选生成、semantic cache、Stage10、Stage18 或 OpenPCDet metric-harm scripts。

### 3.8 历史策略和确认性 provenance 缺失

以下内容仍无法恢复：

- Stage10.19 frozen policy table；
- per-candidate `T_base/T_prop/action/bucket/DeltaH` lock；
- 原始 SHA-256 manifest；
- Stage9/10 development-visible sample/scene lists；
- scene-overlap 与 scene-disjoint confirmation 划分；
- Stage18I frozen-policy primary family；
- Stage24-B2 primary family。

所以 332/0/0 最多是从后期 materialization 重建的 retrospective composition，不能成为“ untouched confirmation”或“metric-independent utility”。

## 4. readiness JSON 的可信边界

### 4.1 `aaai_reproducibility_readiness.json`

当前 live checker 正确给出：

- `perception_asset_preflight_ready=false`
- `external_code_exact_reproduction_ready=false`
- `end_to_end_perception_reproduction_ready=false`

但它同时给出：

- `derived_statistical_reproduction_ready=true`
- `paper_analysis_ready=true`
- `p1_p2_p3_can_be_recomputed_from_frozen_derived_inputs=true`

这三个 `true` 目前只能解释为“这台机器上指定文件存在且哈希匹配”，不能解释为“提交附件或 fresh clone 可复现”，原因有四个：

1. P1 recovered labels 和 P3 OOF 是 ignored local files，checker 不检查 tracked/release availability；
2. 旧 P3 OOF 已被确认存在直接标签泄漏，字节哈希匹配不代表科学有效；
3. checker 只检查一份 BEVFusion 权重是否存在，不检查它是否等于历史 effect-label route 的精确 checkpoint；
4. external repo dirty 检查把 `__pycache__` 与源码补丁混在一起。

因此这个 checker 需要升级 schema 后才能成为投稿 readiness authority。

### 4.2 2026-07-13 的历史 readiness family

以下 tracked JSON 的 mtime 为 2026-07-13，并仍包含已删除路径的 `ready=true`：

- `outputs/reproduction_gate_readiness.json`
- `outputs/nuscenes_upstream_sota_reproduction.json`
- `outputs/nuscenes_downstream_sota_reproduction.json`
- `outputs/semantic_model_cache_readiness.json`
- `outputs/local_pair_workspace_readiness.json`

它们是历史阶段快照，不是当前 live asset readiness。论文、README 和 checker 不应直接继承其中的 ready 字段。

## 5. AAAI 审稿风险分级

### 致命问题

1. **旧 P3 主统计已因直接标签泄漏失效。** clean 结果完成前，论文的 observability headline、主表和结果图没有可用证据。
2. **完整 perception chain 不可重放。** 候选缓存、候选矩阵和精确历史 detector checkpoint 均缺失。
3. **“derived reproducible”当前只是本机状态。** 关键 P1/P3 大表不在 Git 或正式 artifact bundle 中。
4. **外部代码和补丁未冻结。** fresh clone 无法得到生成历史结果的 exact source tree。

### 主要问题

5. 感知环境没有可重建 lock/container；当前 compiled extensions 是机器特定产物。
6. Stage10 policy chronology 和 confirmation split 不可恢复，限制 332/0/0 的证据级别。
7. readiness checker 没有区分 live local、tracked clone 和 submission artifact 三种可用性。
8. figure regeneration 依赖 ignored P3-v2 source tables，当前图不是完整 source-backed release。
9. 69 个历史脚本仍绑定本机绝对路径。

### 次要问题

10. analysis lock 固定了版本，但没有 wheel hash；TeX/Poppler 也未容器化。
11. 当前 worktree 非 clean，clean P3 repair code、统计脚本和对应 tests 尚未形成一个已提交、已推送的 release commit。
12. 主仓库没有顶层 license；投稿 artifact 若分发派生表、第三方补丁或权重，需要逐项确认许可证和 nuScenes 条款。

## 6. 最小修复方案

### A. 先把论文限定为“派生统计可复现”

这是当前最现实、风险最低的投稿边界。需要完成：

1. 完成 clean 43-feature P3，并独立复核；
2. 冻结 clean P3 report、feature/fold manifest、OOF、P3-v2 statistics 和 source-data hash；
3. 将 P1 recovered labels、P2 必需输入、clean P3 OOF/P3-v2 source tables 打入一个明确的 submission artifact；
4. 为 artifact 生成 `SHA256SUMS`、文件角色、生成命令、license/redistribution status；
5. fresh clone 加 artifact bundle 后，一条命令重算 P1/P2/P3、全部图和论文 PDF；
6. 论文明确写：candidate generation 与 perception replay 不在本次可复现边界内。

若 P1 raw JSONL 不能公开分发，应至少公开可合法分发的 P2 source table，或把 P2 降为本机审计结果并在 checklist 中说明。

### B. 若坚持端到端复现，必须额外补齐

1. 恢复或重新生成三个 candidate cache；
2. 保存每个候选完整 `T_base/T_prop` 和 candidate-generation manifest；
3. 恢复历史 OpenPCDet-BEVFusion checkpoint `3030d7a9...` 与 Swin-T `cc8189aa...`，或使用新权重从头重生成全部 effect labels；
4. 把 BEVCalib/OpenPCDet 补丁保存为 patch series，或 fork 到固定 commit；
5. 将外部仓库改成 submodule/lock manifest，并校验 remote URL、commit、patch hash；
6. 提供感知链 Docker/Apptainer image 或 `conda-lock` + CUDA extension rebuild script；
7. 恢复 Stage10.19 policy/transform/hash lock 和历史 development split；
8. 从 raw nuScenes 重跑 current/candidate detector inference，逐层对齐 candidate IDs、effect labels、Stage23B 和论文统计。

如果无法恢复历史 `3030d7a9...` route，最诚实的办法是把旧 effect labels 降为不可端到端复核的 frozen evidence，并在新 checkpoint 下建立一条新的、完整 provenance chain；不能把 `e68c6c...` 权重直接当作等价替代。

### C. readiness checker 必须增加的硬检查

1. 报告每个输入的 availability：
   - `tracked_in_git`
   - `present_in_submission_artifact`
   - `local_only`
   - `licensed_external`
2. clean P3 必须检查 43-feature schema，明确拒绝 `coverage_category`；
3. checkpoint 按实验角色检查 exact SHA，而不是“任意 BEVFusion checkpoint 存在”；
4. external repo dirty 检查忽略 `__pycache__`，但对源码 diff 输出 patch hash；
5. readiness JSON 必须记录当前 Git commit、worktree clean 状态、输入 mtime/hash 和生成时间；
6. 历史快照必须有 `historical_snapshot=true`，不能被总 readiness 自动提升；
7. `derived_statistical_reproduction_ready` 必须同时要求 fresh-clone/artifact availability，而不只是本机文件存在。

### D. 路径和运行入口

1. 把 `nuscenes_root`、checkpoint、candidate cache、external repos、output root 全部收进单一配置；
2. 历史脚本停止直接引用 `/home/jasongao/...`；
3. 提供：
   - `reproduce_derived.sh`
   - `verify_derived.sh`
   - 可选的 `reproduce_perception.sh`
4. 默认输出到 staging 目录，只有显式 publish 才覆盖 canonical artifacts。

## 7. 投稿前通过标准

### 派生统计复现通过

只有同时满足以下条件，才能在 AAAI checklist 中写 derived reproducibility ready：

- clean clone 能建立 analysis 环境；
- submission artifact 中包含所有非公开输入或给出合法下载方法；
- P1/P2/P3/figures/PDF 可按 README 顺序重建；
- clean P3 与 P3-v2 的 source/output hashes 一致；
- 不依赖任何 `/home/jasongao/...` 路径；
- readiness checker 在 clean clone + artifact 环境中通过；
- 论文明确写 end-to-end perception reproduction=false。

### 完整端到端复现通过

还需额外满足：

- public/authorized nuScenes 数据布局通过；
- exact upstream/downstream repos、patches、weights、configs 和 CUDA environment 可重建；
- candidate cache 可由模型重新生成；
- `T_base/T_prop` 可逐候选检查；
- current/candidate detector replay 可重建 raw effect trail；
- raw trail 可重建 Stage5/P2 标签；
- Stage23B 可从它声明的七个上游输入重新物化；
- 最终论文数字和图可由 raw chain 重新得到。

当前工作区距离“派生统计复现通过”还有可执行的修复距离；距离“完整端到端复现通过”仍有明显的资产和 provenance 缺口。

## 8. 建议写入论文的复现口径

> The submission artifact supports reconstruction of the released derived
> statistical analyses from frozen candidate-level tables and audited source
> data. It does not reproduce candidate generation or perception replay from
> raw nuScenes inputs. The historical controller lock and several external
> perception assets are unavailable; consequently, controller composition is
> reported as a retrospective finite-sample audit rather than an untouched
> confirmation result.

在 clean P3 完成前，还需加一句：

> The previous 44-feature observability analysis was invalidated after a
> label-derived audit category was found among the model inputs; only the
> leakage-repaired 43-feature rerun may be used for paper-facing results.
