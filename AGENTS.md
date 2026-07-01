# CalibGuard Workspace Instructions

## Output Style

- 默认用清晰、自然的普通话回答。
- 先给研究判断和实际意义，再给必要证据。
- 面向本科生研究汇报水平解释：不装腔，不幼稚，不堆术语。
- 不要把文件名、函数名、脚本名、日志名当主叙事，除非它们直接影响结论。
- 避免模板腔和空泛词，例如“此外”“综上”“至关重要”“显著提升”“充分证明”“展现了”“赋能”“闭环”“抓手”“底座”等。
- 不确定的结果不要说成已经成功。

## Workspace Truth

- 做研究判断、路线判断、review、复现或论文口径判断前，先看 live workspace，不要只靠记忆。
- 默认入口是 `README.md`、`state.md`、`artifact_index.md`、`worklog.md`、`paper/cvpr2027/claim_evidence_map.md`，以及 `outputs/` 里的 readiness/audit JSON。
- 如果 `task_plan.md` 存在，也要一起检查；如果不存在，不要假装它是当前事实入口。
- README 是对外 master narrative；`state.md` 记录当前事实；`artifact_index.md` 负责检索；`worklog.md` 记录压缩历史。
- 根目录叙事、paper package、gate/checker、audit JSON 必须同步，不接受“产物更新了但文档/检查器还是旧口径”。

## Research Boundaries

- 当前主线判断必须区分 frozen main result、supplement evidence、blocker audit 和 side route。
- 不能把 blocker 或 supplement 过早写成主结果。
- 不能把 frozen policy 的审计结果写成 deployment guarantee。
- paper-safe 表述优先使用 observed-clean finite-sample、contamination upper bound、bounded controller、supplement-level evidence 这类口径。
- 讨论泛化时要区分 safety generalization 和 effectiveness generalization。

## Review And Verification

- 用户说“严格 review”“确保正确无误”“修复全部问题”时，默认要做 live 审计、动态验证和必要修复，不只给静态意见。
- 常规 strict-review 顺序：先读 live docs 建立当前事实，再跑 opening/reproduction/consistency/math/data-governance/hygiene/README-visualization 等相关检查，最后做编译、格式和结构化解析回归。
- 如果改了 claim、route、stage、paper wording 或 evidence boundary，要同步更新 docs、gate scripts、claim map 和相关 audit 输出。
- 如果发现 helper、IO、schema 或 checker 的边界 bug，即使当前下游暂时没炸，也默认修掉并补最小验证。

## GitHub Synchronization

- 本工作区要求 GitHub 与本地保持同步：新增、修改、删除都要同步。
- 远端是 `git@github.com:JasonGao1010/CalibGuard.git`，`main` 跟踪 `origin/main`。
- 手动同步命令是 `git sync-all "Sync latest workspace state"`；它使用 `git add -A`，会记录新增、修改和删除。
- 自动同步由 `scripts/auto_git_sync.py` 和用户级 systemd service 管理。默认检测到变更后等待短暂稳定期，再自动 commit/push。
- 服务名是 `calibguard-auto-sync.service`，可用 `systemctl --user status calibguard-auto-sync.service` 查看状态。
- 新的大体积缓存、数据、外部仓库和日志默认不进 Git；遵守 `.gitignore`。已经被 Git 跟踪的文件即使位于 ignored 目录下，修改和删除仍会被同步。
- 不要把密码、token、私钥、数据集授权文件或其他秘密写入 Git-tracked 文件。

## Environment

- 缺依赖时可以自动补依赖，不要绕路。
- WSL 的真实剩余空间按 E 盘剩余空间理解。
- 不要把本地 sudo 密码写入仓库、脚本、日志或提交历史。
