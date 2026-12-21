# 架构收口：统一探针、调度、网关与防违规门禁

状态：已交付　日期：2026-12-22　时间预算：1 个会话

## 问题

当前仓库存在多套平行烟囱：探针分散在 `adapter`/`profiler`/`runner`/`gateway` 且 4 处各自调用宿主机检查；调度分裂在 `queue`/`relay`/`search`；`internal/search/proposer.go` 直发 `net/http` 未走 `internal/gateway`；`evo`/`campaign`/`orchestrate`/`store` 与主搜索循环未接线；`specs/` 堆积 4 份活跃规格且 `real_boundary_audit.sh` C1 报 `parent_mla.cu` 缺失。

## 目标

1. 建立 `docs/arch-contract.json` 与 `docs/architecture.md` 契约，并修复缺失的 `examples/flash_mla_playbook/parent_mla.cu`。
2. 收口 L0 基础原语：`internal/proc` 统一进程隔离，`internal/store` 升 v3 吸收运行态与 Data RSI 表，`internal/probe` 统一探针面并由 L1 委托。
3. 补强 L2 `internal/gateway` 并落地 `internal/scheduler` 统一资源调度与探针预检门禁。
4. 接线 L3：`search` 删除直发 `net/http` 并接入 `gateway`/`scheduler`/`probe`/`orchestrate`/`evo`/`campaign`/`store`；修复 `relay` 护栏空白失配；`mcp` 复用 `internal/tools`。
5. 对齐 L4 CLI（`probe` 子命令、`karsi-ctl watch` 统一视图）、`Makefile` 与 CI 流水线。
6. 落地 `scripts/arch_lint.sh`（A1–A6）并升级全局 `spec_lint.py` 强制校验未来 SPEC 遵守 `docs/arch-contract.json` 与 L0→L4。

## 非目标

- 引入 Python 控制面依赖或 CGO（维持 `CGO_ENABLED=0` 静态构建）。
- 重写 `crates/karsi-core` 的 7 态判决引擎或 ABBA/BAAB 配对统计核心。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 的 L0→L4 下三角依赖与六大规范包归属（读自 `CLAUDE.md`）。
- 兼容现有 `OpenAICompatProposer`、`adapter.Monitor`、`adapter.CheckHostGuard` 与 `karsi-ctl`/`karsi-relay` CLI 签名（读自各包 `*_test.go`）。
- 允许纯 Go `modernc.org/sqlite`（读自 `go.mod` 与 `docs/decisions.md`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 机器可读 `docs/arch-contract.json` 为唯一真源 | 同时驱动 `arch_lint.sh` 与 `spec_lint.py`，避免文档和检查漂移 | 仅写 Markdown 规范：无法在写 SPEC 和 CI 时自动拦截 |
| 新增 `internal/proc`、`internal/probe`、`internal/scheduler` | 消除重复 exec、分散预检与平行调度，接口最小且向后兼容 | 在 `internal/search` 继续打补丁：加剧耦合与孤岛包 |
| 扩展 `spec_lint.py` 按仓读取契约 | 只对含 `docs/arch-contract.json` 的仓库启用严格归属检查，零误伤他仓 | 硬编码规则进全局脚本：跨项目不可复用 |

## 设计矩阵

| 目标 \ 设计参数 | P1 契约与样例 | P2 L0 原语 | P3 L2 网关调度 | P4 L3 接线 | P5 L4 入口 | P6 双机械门禁 |
|---|---|---|---|---|---|---|
| 1 契约与 C1 修复 | X | | | | | |
| 2 L0 原语与委托 | X | X | | | | |
| 3 L2 网关与调度 | X | X | X | | | |
| 4 L3 统一接线 | X | X | X | X | | |
| 5 L4 CLI 与 CI | X | X | X | X | X | |
| 6 代码与 SPEC 门禁 | X | X | X | X | X | X |

## 验收标准

1. 当运行 `./target/release/karsi-verify lint kernel examples/flash_mla_playbook/parent_mla.cu` 时，返回 `passed: true`。验证：命令退出 0 且输出含 `"passed": true`。
2. 当并发运行 `internal/proc`、`internal/store`、`internal/probe` 与委托后的 L1 包测试时，全绿且无数据竞争。验证：`go test -race ./internal/proc/... ./internal/store/... ./internal/probe/... ./internal/adapter/... ./internal/runner/... ./internal/profiler/... ./internal/queue/...`。
3. 当探针失败或同槽位并发提交 GPU 任务时，`internal/scheduler` 阻断执行并写入 `probe_events`/`scheduler_jobs`。验证：`go test -race ./internal/gateway/... ./internal/scheduler/...`。
4. 当检查 `internal/search` 依赖时无 `net/http`，且 `search`/`orchestrate`/`relay`/`mcp`/`evo`/`campaign` 均通过竞争检测。验证：`go test -race ./internal/search/... ./internal/orchestrate/... ./internal/relay/... ./internal/mcp/... ./internal/tools/... ./internal/evo/... ./internal/campaign/...`。
5. 当运行 `./bin/kernel-agent-rsi probe --host --gpu mock --db <tmp>/t.db` 并执行 `./bin/karsi-ctl watch --db <tmp>/t.db --once` 时，输出含最新探针与调度视图。验证：实机运行 4 个静态二进制并检查输出。
6. 当运行 `./scripts/arch_lint.sh --selftest`、`./scripts/real_boundary_audit.sh` 与 `spec_lint.py` 测试时，全部坏样例被拦且真仓 `fails=0 warns=0`。验证：`./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 契约 JSON、架构文档、SPEC、`parent_mla.cu` | 1 |
| M2 | `internal/proc`、`internal/store` v3、`internal/probe` 与 L1 委托 | 2 |
| M3 | `internal/gateway` 补强与 `internal/scheduler` | 3 |
| M4 | `internal/search` 去 HTTP 与全栈接线、`relay`、`mcp` | 4 |
| M5 | L4 CLI、`watch`、`Makefile`、CI | 5 |
| M6 | `scripts/arch_lint.sh`、`real_boundary_audit.sh`、`spec_lint.py` 升级与归档 | 6 |

## 待决定

- 无（按 `/goal` 自主执行全部里程碑并推送 `origin/main`）。
