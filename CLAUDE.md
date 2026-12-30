# kernel-agent-rsi 项目协作约定

## 目标与部署场景
- 面向国产卡 C600/MACA 与 CUDA/ROCm 的 DeepSeek FlashMLA / DSA 算子自治优化底座。
- 研发环境支持内网无 Docker 隔离容器与真机评测；由外部编码代理（Claude Code / Codex / Antigravity）编写内核，统一控制面负责选题、评测漏斗、ABBA 计时、防篡改封存账本与经验飞轮。

## 技术基线与分层
- 架构：单一 Go 控制面二进制 `bin/kernel-agent-rsi`（`CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`）+ Rust 确定性验证核 `karsi-verify`（`crates/karsi-core`）。控制面保持零 Python，运行时状态默认收拢在 `.karsi/`（`KARSI_ROOT`）。
- 机器可读架构契约见 `docs/arch-contract.json`，说明见 `docs/architecture.md`。严格遵循 L0→L4 下三角依赖：
  - `L0`：`verify`, `patch`, `codeslice`, `kb`, `proc`, `store`, `memory`, `probe`
  - `L1`：`adapter`, `runner`, `profiler`, `funnel`, `tools`, `evo`, `campaign`, `datarsi`, `rsi`, `harness`, `queue`
  - `L2`：`gateway`（唯一出站 LLM HTTP 出口与凭证代填网关）, `scheduler`（统一跨进程 POSIX `flock` GPU/Profile 槽位锁、探针预检与作业收据）
  - `L3`：`search`（`CampaignService` 与确定性评测/进化引擎）, `mcp`, `bench`
  - `L4`：`cmd/kernel-agent-rsi`
- 六大规范面：子进程隔离→`internal/proc`，存储→`internal/store`，探针→`internal/probe`，工具→`internal/tools`，LLM 网关→`internal/gateway`，资源调度→`internal/scheduler`。禁止在其他包另起平行栈、直发 LLM HTTP 或直调 SMI/读 `/proc`。

## 真边界与架构门禁
- 新增功能或宣称完成前，必须通过：`make test`（含 `-timeout 120s`）、`make test-race`（覆盖 `./internal/... ./cmd/...`）、`make check`（含 `arch_lint.sh` A1–A10 覆盖 `internal/` 与 `cmd/`、`real_boundary_audit.sh` C1–C20 及其 `--selftest`、`go vet`、原生 `leak-check` 0 命中、`demo`）。
- 契约守卫：CLI `usage()`、MCP `tools/list` 与根目录限制、`LoadOptimizeConfigFile` 零值/覆写、跨进程 `scheduler` `flock`、SQLite 表读写闭环、`internal/*` 零孤儿导出、聚焦 MCP `<hint>` 工具可达及 `DefaultEnforcers()` 路径有效性均由脚本或测试强校验，禁止绕过。
- 审查和修复审查发现时按 `REVIEW.md` 执行：每条发现按类别登记进 `docs/defect-classes.json`，C20 校验台账并按性质拦截同类新增。
- 禁止把 mock 测试全绿、合成适配器或“改常数”测试脚本冒充真实 GPU 闭环；示例文件必须存在且自过 T0 `karsi-verify lint`，核心校验 API 与 `internal/` 包不得 0 生产调用方。
- 遇到不确定的优化重点或硬件行为时，先读 `docs/campaign-lessons-flash-c600.md`、`scratch/2026-12-22-review/report.md` 与揭榜挂帅 / `UQ-agent` 原始记录，禁止盲猜。

## 多代理并行纪律
- 同仓并行开发优先使用 `git worktree` 隔离，避免共享工作区堆叠未提交改动。
- 新起 `specs/YYYY-MM-DD-*.md` 必须显式引用 `docs/arch-contract.json` 与 `L0→L4`、带下三角设计矩阵、点名规范包并通过 `spec_lint.py`；`specs/` 同时活跃规格上限 2 份。
- 动手前看 `git status`；提交前只暂存自己负责的文件，禁止把并行代理未完成改动混入 commit。

## 实验数据集增量入库与本机瘦身
- **每次实验必入库**：所有实验（本机战役、远端主机战役、独立 ABBA、计时控制与硬件微基准）收尾后必须增量并入统一四层数据集（`runs`/`steps`/`measurements`/CAS `blobs`）与三轨基准（`Calib-Bench`/`Campaign-Bench`/`Evol-Corpus`）。本机战役由 `campaign finish` 自动归档；远端或独立实验完成后执行只读回传并运行 `./scripts/sync_github_dataset.sh`（内部执行增量 `rsi harvest --strict` + 双重 `leak-check` 并推送公开仓 `err0r4eve3/karsi-dataset`）。
- **上云 GitHub 与全量透明红线**：所有硬件架构（CUDA `sm_*`、ROCm `gfx*`、MACA `C500`/`C550`/`C600`/`N260` `xcore1000`/`xcore1020`/`xcore1500` 及 CPU）的实验记录与内核源码均全量公开透明入库（无硬件保密屏蔽，仅支持显式 `nda-private` 标记隔离）；外发前剥离本机路径、密钥、IP 与个人 SSH 主机别名并通过 `VerifyCorpusIntegrity` 与原生 `leak-check`（0 命中），脱敏索引 `docs/dataset-catalog.json` 随主仓推送，`public/` 数据集与 `benchmarks/` 由 `./scripts/sync_github_dataset.sh` 增量推送至公开仓库 `github.com/err0r4eve3/karsi-dataset`。
- **本机少留重物**：确认实验记录与源码 `blobs/` 已入库对账（`unparsed_errors = 0`）并同步至 `err0r4eve3/karsi-dataset` 后，立即清理本机 `scratch/` 下的权重缓存、二进制构建包、`.venv`/`node_modules`、第三方克隆代码树与已入库的原始 `.db`/`.tar.gz` 快照，本机仅保留代码、轻量报告与当前活跃工作态。

## 实验与研究诚实门禁
- 任何方法实验与报告（含 `scratch/`）必须事先设计并如实并列四项对照：① **更简单替代（单变量消融）**（如固定初值去控制器、同损失简单基线、随机输入+切片+普通容差），禁止把多组件总包收益挂在单一卖点名下；② **A/A 噪声自检与双侧显著性**（小样本比例算双侧 Fisher $p$ 值，计时反转扣自检噪声并取两侧 $p<0.05$，$p\ge 0.05$ 直写统计不显著）；③ **调参集与冻结留出集硬隔离**（按算子手写探针禁并入自动分母，循环定义的通过补集禁充当真值好核分母，参考输出直接翻转禁称“坏核”）；④ **同目录 JSON/日志/源码全指标透明对账**（终值质量、退化率、热态对照窗、引文原分母与 `usually small` 限定全保留），由 `PostToolUse` + `Stop` 钩子自动调用 `~/.claude/scripts/research-report-audit.py` 硬拦截。

## 交付与沟通
- 在本仓库通过全部验证与 `leak-check` 后，本地 `git commit` 并直接 `git push origin main`（强推或改写历史除外）。
- 汇报直接说人话：先给真实结论和证据（区分已验证/推断/未验证），不堆术语和防御性套话。
