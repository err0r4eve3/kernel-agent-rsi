# 双库硬隔离、四轨解耦 RSI 门禁与离线蒸馏

状态：已交付　日期：2026-12-23　时间预算：1 个会话

## 问题

静态 `kb/` 缺少精确 `arch`/`wave_mode` 隔离与未截断按需拉取工具 `kb_get`；`hardware_wiki` 缺 `Exact and Fail-Loud` 匹配与 `gfx1100` 微架构细节；在线 `rsi_gates_passed` 为 0（`maybeDream` 传空用例、`online_curate.go` 绕过 `AdmitSlowFastPair`、`storeGain` 缺反例与回写）。

## 目标

1. 在 `L0 internal/memory` 与 `hardware/profiles/` 补全 `gfx1100` 微架构边界指标与 `MatchHardwareProfileExact`（零命中显式报错）。
2. 在 `L0 internal/kb` 实现 `clean-1.3`/`karsi-kb-card/v1` JSON 解析、`RequireArch`/`RequireWaveMode` 硬隔离、单行索引与 `Get(id)`；透传到 `L1 internal/brief`/`internal/tools` 与 `L3 internal/mcp`/`internal/search`。
3. 在 `L0 internal/store`、`L1 internal/rsi`/`internal/datarsi` 与 `L3 internal/search` 修复 `AdmitSlowFastPair` 旁路、实现四轨解耦准入门禁、工具链漂移重验、自动回放集与 ACE `helpful/harmful` 回写，并修正 Rust `KP21` 告警文案。
4. 洗库导入合规开源精简 JSON 卡片至 `kb/curated/`，并在 `L1 internal/datarsi` + `L4 cmd/karsi-rsi` 新增零 Python 的 `distill` 单步离线蒸馏命令（经 `L2 internal/gateway` 调用）。

## 非目标

- 不改动主工作区未提交的 R4 改动，不触碰 `feat/systems-methods` 正在编辑的 `internal/funnel/episode.go` 与 `internal/search/candidate_eval.go`。
- 不引入 Python 控制面、CGO 或外部向量库；不新增 `internal/` 包。
- 不用 W7900（48GB/800GB/s）覆盖 RX 7900 XTX（24GB/960GB/s）。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范包：`internal/store`、`internal/tools`、`internal/gateway`、`internal/probe`（控制面保持零 Python 与 `CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`）。
- 蒸馏 LLM 调用经 `L2 internal/gateway` 统一出口；`L1 internal/datarsi` 不 import `net/http` 或 `internal/gateway`。
- 保持 `cli_contract_test.go`、`optimize_config_test.go`、`tool_defs_test.go` 与 `roots_test.go` 契约守卫全绿。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在既有 `internal/kb`、`internal/rsi`、`internal/datarsi` 内扩展 | 零新增包，避免扩大 `docs/arch-contract.json` 契约面 | 新建平行 `wiki` 包：产生双套检索与契约负担 |
| `DistillCaller` 函数注入解耦 L1 与 L2 | 保持 `internal/datarsi`（L1）不依赖 `internal/gateway`（L2） | 在 `datarsi` 直调 `net/http`：违背 `arch_lint.sh` A1/A2 |
| 动态 `HardwareLimits` 参数化四轨门禁 | 兼容 C600/MACA、CUDA Hopper/Blackwell 与 RDNA3 | 写死 `65536` LDS / `1.05x`：误杀高 SMEM 或小 shape 算子 |

## 设计矩阵

| 目标 \ 层级 | L0 `memory`/`kb`/`store` | L1 `brief`/`tools`/`rsi`/`datarsi` | L2 `gateway` | L3 `mcp`/`search` | L4 `karsi-rsi` |
|---|---|---|---|---|---|
| 1 硬件精确匹配与 gfx1100 细项 | X | X | | X | |
| 2 KB 硬隔离、单行索引与 `kb_get` | X | X | | X | |
| 3 四轨门禁、反例回写与 `KP21` | X | X | | X | |
| 4 洗库卡片与 `distill` 离线蒸馏 | X | X | X | | X |

## 验收标准

1. `MatchHardwareProfileExact` 对错卡/零命中显式报错；`kb_search` 严格隔离 `arch`/`wave_mode`；`kb_get` 返回未截断原文且 MCP 契约全绿。
2. `online_curate.go` 经 `AdmitSlowFastPair` 准入；`EvaluateCandidateCard` 四轨与防捏造校验、`ReconcileToolchainLineage`、`BuildAutoReplayCases` 单测通过；`slow_llm_e2e_test.go` 实测 `RSIGatesPassed > 0`。
3. `kb/curated/` 通过 `kb.Load`、架构隔离测试与 `leak-check` 0 命中；`karsi-rsi distill` 通过确定性离线与 mock `gateway` 端到端测试。
4. `make test && make test-race && make check` 全绿，且主工作区与 `feat/systems-methods` 未受修改。
