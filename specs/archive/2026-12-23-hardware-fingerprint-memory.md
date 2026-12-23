# 硬件环境指纹与实测指标知识库

状态：已交付　日期：2026-12-23　时间预算：1 个会话

## 问题

当前 GPU 规格只靠只读 `ArchSpec` 10 个标量人工手填；`kb/` 只存通用文字卡片；`.karsi-memory/` 面向算子成败查重而非硬件画像。Agent 摸索出的实测带宽、延迟、驻留红线与编译器怪癖无法跨算子复用，换驱动/编译器后也缺少自动失效判定。

## 目标

1. 在 L0 `internal/memory` 建立硬件环境指纹与实测指标存储（`.karsi-memory/hardware/`）及公开种子目录 `hardware/profiles/`，支持双层指纹匹配、工具链漂移 `stale` 标记、L2 溯源门禁、`ArchSpec` 合并与导出。
2. 在 L0 `internal/probe` 新增环境指纹探针（复用 `internal/proc` 隔离执行），自动采集 GPU 拓扑身份、驱动/编译器版本与过滤后的关键环境变量，并支持 mock 注入与 `probe_events` 落库。
3. 在 L1 `internal/brief` 与 `internal/tools` 及 L3 `internal/mcp` 接入压缩硬件摘要注入（保持 APC 前缀稳定）与 `hw_get`/`hw_record` 共享工具。
4. 在 L3 `internal/search`/`internal/relay` 与 L4 `cmd/kernel-agent-rsi` 接入 `hw probe|list|show|record|import|export`、`probe --env`、`optimize` 自动匹配补全与全仓门禁。

## 非目标

- 不在 `internal/store` 新建平行硬件 SQLite 表（运行时真源留在 `.karsi-memory/hardware/` 文件）。
- 不把 JSON 硬件画像塞进 `kb/`（避免污染 `internal/kb` BM25 卡片检索）。
- 不修改 Rust `karsi-core` 的统计判决核心或 `internal/gateway` 思考方言。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范面：`internal/probe`、`internal/proc`、`internal/tools`、`internal/store`（读自 `docs/arch-contract.json`）。
- L0 包互不 import：`internal/memory` 与 `internal/probe` 彼此解耦，由 L3/L4 转换数据。
- 公开种子与内存库均保留真实未脱敏硬件参数；仅通过 Rust `RedactSecrets` 清理自由文本备注/证据中的凭据、token 与家目录路径（用户已确认）。
- `cmd/kernel-agent-rsi/cli_contract_test.go`、`optimize_config_test.go` 与 `internal/mcp/tool_defs_test.go` 契约守卫必须保持通过。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 独立公开目录 `hardware/profiles/` + `.karsi-memory/hardware/` | 公开种子可随仓分发，本地采集与导入可复用同一 schema 且互不污染 | 放进 `kb/`：`internal/kb` 会把所有 JSON/MD 当文本卡检索造成噪音 |
| 保留真实未脱敏硬件参数，仅脱敏自由文本里的密钥/路径 | 满足公开硬件知识库目标，同时避免凭据误入仓库 | 全量遮蔽芯片名与实测数字：破坏知识库跨算子/跨机器复用价值 |
| 双层指纹（`HardwareFingerprint` + `ToolchainFingerprint`） | 换编译器/驱动时仅标 `toolchain` 项 `stale`，保留物理硬件事实 | 单一扁平哈希：每次升级编译器都会作废全部硬件拓扑数据 |
| 代理写入 `verified` 强制要求 L2 `episode_id`（种子允许 `datasheet`） | 防止弱模型幻觉污染 Roofline 与静态剪枝上界 | 允许无证据直接写 `verified`：无法核验且易导致错剪枝 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `memory` 硬件库与种子 | P2 `probe` 环境指纹探针 | P3 `brief` / `tools` / `mcp` | P4 `search` / `relay` / `hw` CLI |
|---|---|---|---|---|
| 1 硬件指纹存储与公开种子 | X | | | |
| 2 环境指纹采集与解析 | | X | | |
| 3 摘要注入与共享工具面 | X | | X | |
| 4 闭环自动匹配与 CLI 门禁 | X | X | X | X |

## 验收标准

1. 当写入、匹配或导出硬件画像时，系统支持双层指纹精确/漂移匹配（漂移仅标 `toolchain` 项 `stale`）、拒收无 L2 证据的 `verified` 写入、合并 `ArchSpec`、解析 Day-0 探针输出并加载 `hardware/profiles/` 种子。验证：`go test -race ./internal/memory/...`。
2. 当运行环境指纹探针（mock 或真实 SMI）时，系统通过 `internal/proc` 采集硬件与编译器版本、过滤敏感环境变量，并产出 `KindEnvironment` `Report`。验证：`go test -race ./internal/probe/...`。
3. 当构造 `ImmutablePrefix` 或调用 `hw_get`/`hw_record`（含 MCP）时，系统在字节上限内稳定注入已验证事实、拒收无证据 `verified` 写入，且 MCP 工具清单与实现一一对应。验证：`go test -race ./internal/brief/... ./internal/tools/... ./internal/mcp/...`。
4. 当运行 `hw probe|list|show|record|import|export`、`probe --env`、`optimize` 自动匹配及全仓门禁时，全部测试与审计通过且 `leak-check` 0 命中。验证：`make test && make test-race && make check`。

## 待决定

- 无（用户已确认公开知识库与完整实施范围）。
