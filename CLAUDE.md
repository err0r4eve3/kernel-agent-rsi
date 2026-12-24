# kernel-agent-rsi 项目协作约定

## 目标与部署场景
- 面向国产卡 C600/MACA 与 CUDA/ROCm 的 DeepSeek FlashMLA / DSA 算子自治优化底座。
- 真实研发环境为内网隔离容器（无 Docker），经 LiteLLM 接入极慢弱模型（GLM-5.3 medium + DeepSeek-Flash v4.1 high）；外网强模型仅通过 `karsi-relay` 脱敏中继协作。

## 技术基线与分层
- 架构：Go 控制面（`CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`）+ Rust 确定性验证核（`crates/karsi-core`）。控制面保持零 Python。
- 机器可读架构契约见 `docs/arch-contract.json`，说明见 `docs/architecture.md`。严格遵循 L0→L4 下三角依赖：
  - `L0`：`verify`, `patch`, `codeslice`, `kb`, `proc`, `store`, `memory`, `probe`
  - `L1`：`adapter`, `runner`, `profiler`, `funnel`, `brief`, `tools`, `evo`, `campaign`, `datarsi`, `rsi`, `harness`, `queue`
  - `L2`：`gateway`（唯一出站 LLM HTTP 出口）, `scheduler`（统一 GPU/Profile/LLM 准入与预检）
  - `L3`：`orchestrate`, `search`, `relay`, `mcp`, `bench`
  - `L4`：`cmd/kernel-agent-rsi`, `cmd/karsi-ctl`, `cmd/karsi-relay`, `cmd/karsi-rsi`
- 六大规范面：子进程隔离→`internal/proc`，存储→`internal/store`，探针→`internal/probe`，工具→`internal/tools`，LLM 网关→`internal/gateway`，资源调度→`internal/scheduler`。禁止在其他包另起平行栈、直发 LLM HTTP 或直调 SMI/读 `/proc`。

## 真边界与架构门禁
- 新增功能或宣称完成前，必须通过：`make test`（含 `-timeout 120s`）、`make test-race`、`make check`（含 `arch_lint.sh` A1–A8 与 `real_boundary_audit.sh` C1–C11 及其 `--selftest`、`go vet`、原生 `leak-check` 0 命中、`demo`）。
- 契约守卫：CLI `usage()`、MCP `tools/list` 与根目录限制、`optimize --config` 零值/覆写、单一 `buildTurn` 请求构造、`RunOptimize` 真门禁覆盖、冻结包（`internal/orchestrate`、`internal/relay`）导入隔离、SQLite 表读写闭环、`internal/*` 零孤儿导出、聚焦 MCP `<hint>` 工具可达及 `DefaultEnforcers()` 路径有效性均由脚本或测试强校验，禁止绕过。
- 禁止把 mock 测试全绿、合成适配器或“改常数”测试脚本冒充真实 GPU 闭环；示例文件必须存在且自过 T0 `karsi-verify lint`，核心校验 API 与 `internal/` 包不得 0 生产调用方。
- 遇到不确定的优化重点或硬件行为时，先读 `docs/campaign-lessons-flash-c600.md`、`scratch/2026-12-22-review/report.md` 与揭榜挂帅 / `UQ-agent` 原始记录，禁止盲猜。

## 多代理并行纪律
- 同仓并行开发优先使用 `git worktree` 隔离，避免共享工作区堆叠未提交改动。
- 新起 `specs/YYYY-MM-DD-*.md` 必须显式引用 `docs/arch-contract.json` 与 `L0→L4`、带下三角设计矩阵、点名规范包并通过 `spec_lint.py`；`specs/` 同时活跃规格上限 2 份。
- 动手前看 `git status`；提交前只暂存自己负责的文件，禁止把并行代理未完成改动混入 commit。

## 交付与沟通
- 在本仓库通过全部验证与 `leak-check` 后，本地 `git commit` 并直接 `git push origin main`（强推或改写历史除外）。
- 汇报直接说人话：先给真实结论和证据（区分已验证/推断/未验证），不堆术语和防御性套话。
