# 源码交叉审查缺陷清零、弱测试加固与低风险精简

状态：已交付　日期：2026-12-29　时间预算：3 个会话

## 问题

`scratch/2026-12-29-source-review/REPORT.md` 对全仓 731 个文件完成双 Agent 交叉审查，复现并确认 13 项优先处理问题（`R11` 已由 `bd7efed` 修复，余 12 项未修：含 `score` 被 ABAB 拦截复用旧 `quick`、历史冠军漏采、`/home/` 路径漏扫、`gc` 误删计量行、Rust `sanitizer`/`ptxas` 误判、`mcp --write-config` 空值崩溃与 `none` 哨兵失效、手动 `workflow_dispatch` 可覆写正式 Release 及 3 项恒真测试），另有 `decisions.tsv` 中高风险缺陷、120 项弱测试、2,482 行低风险重复代码及 8 个污染 `./...` 的 `scratch/` Go 草稿。

## 目标

1. 清零 `REPORT.md` 优先处理表全部未修项（`S155`、`S237`、`DA13`、`DA278`、`N06`、`N05`、`DA56`、`DA55`、`N01`、`DA115`、`N56`、`N55`），复核 `R11` 并发稳态并隔离 `R06` 的 `scratch/` Go 草稿。
2. 按模块分批修复 `decisions.tsv` 复核确认的其余高风险行为错误与异常处理缺陷，补齐写入后读回与跨边界失败回归保护。
3. 加固 `decisions.tsv` 复核确认的 120 项弱测试，保证删去被测目标逻辑后对应测试必红（独立期望值，零 `0 == 0` 自证）。
4. 分批精简 `decisions.tsv` 低风险重复实现、不可达分支与薄包装（目标净减约 2,482 行），保持既有 CLI、MCP 与评测契约行为不变。

## 非目标

- 不新增业务功能、CLI 子命令、MCP 工具或修改 `internal/store` 的 SQLite SchemaVersion。
- 不改动计时采样数、预载时长、评测容差或触发远端 GitHub Release 实际发布。
- 不在无仓外契约核实前删除 `decisions.tsv` 标为“保留”或“待证”的兼容路径。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层与规范归属：路径与 SQLite 归 `internal/store`，子进程隔离与原子写归 `internal/proc`，探针归 `internal/probe`，调度锁与收据归 `internal/scheduler`，出站 LLM 归 `internal/gateway`，工具注册归 `internal/tools`，架构归一归 `internal/verify`，加速比换算归 `internal/memory`。
- 涉及 CLI、Flag、MCP 配置表面或代码精简时，执行子进程参数与文档、`README*`、`SKILL.md` 字符串反扫（`TestDocumentedCommandsExist`、`TestSubcommandsRefuseForeignFlags`），不删改公开命令与 JSON 键。
- `wiring_audit.py`、`complexity_delta.py`、`dsm.py` 与 `leak-check` 全程零新增违规。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 先清零 `REPORT.md` 13 项有复现证据的优先项再按模块推进台账 | 优先阻断账本串用、计量误删、漏扫与发布误触发等高危路径 | 先做全仓代码精简：大面积行号漂移会掩盖缺陷复现与定位 |
| `S237` 优先从 `campaign_contracts.config_json` 解析任务并回退 `metadata_json`，按源码 SHA-256 去重且不设 8 条硬截断 | `StartLedger` 权威配置写在 `contract.ConfigJSON`，硬截断会漏验历史冠军致新微反例误杀 | 改 `StartLedger` 双写 `metadata_json`：无法修复既有历史账本中的已关账活动 |
| `DA13` 目录跳过规则仅匹配相对于扫描根的子路径，不匹配 `absRoot` 祖先前缀 | Linux `/home/<user>/...` 绝对路径祖先含 `/home/`，匹配全路径会导致整库 0 文件静默漏采 | 删掉 `/home/` 过滤：会把 `scratch/` 内沙盒 `$HOME` 副本误采入公开语料 |
| `N01` 的 `publish` 任务同时要求 `github.event_name == 'push'` 与 `refs/tags/v*` | 彻底隔离手动 `workflow_dispatch` 演练与正式发版 | 仅改输入默认值：API 仍可在 tag ref 上手动触发覆盖线上资产 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `REPORT.md` 优先项精准修复与草稿隔离 | P2 高风险异常与边界契约收口 | P3 弱测试变异可证伪加固 | P4 低风险重复代码归并精简 |
|---|---|---|---|---|
| 1 优先缺陷与草稿清零 | X | | | |
| 2 高风险缺陷分批收口 | X | X | | |
| 3 弱测试防假绿加固 | X | X | X | |
| 4 低风险重复代码精简 | X | X | X | X |

## 验收标准

1. 当重跑 `scratch/2026-12-29-source-review/proofs/` 全部复现场景（交替 `quick/score` 提交、历史冠军跨进程写入与按任务命中读回且单位一致、含 `/home/` 段路径采集、`gc --dry-run` 保留 `profile`/`gpu-lock-wait` 计量行、`karsi-verify sanitizer/ptxas` CLI 子进程、`mcp --write-config` 处理 `null` 与 `none` 哨兵、`.github/workflows/release.yml` 条件门禁）时，系统全部按契约通过且 `wiring_audit.py` 0 失败。验证：真实 CLI/MCP 子进程回归测试与 `wiring_audit.py`。
2. 当注入 `decisions.tsv` 高风险缺陷对应的畸形输入、I/O 失败或跨边界状态不一致时，系统显式报错或回滚，且持久化的账本、记忆与状态跨进程按真实查询条件可准确查到并读回一致内容。验证：分包单元测试与 `go test -race ./internal/... ./cmd/...`。
3. 当逐项回撤被测目标分支或委托规则（含 `DA115` 嵌 `</script>` 反序列化、`N56` 带 `@triton.jit` 委托拦截、`N55` 候选夹具数量断言及 120 项弱测试目标逻辑）时，对应测试必红，恢复实现后全绿。验证：`three_arm_proof.py` 抽检与 `make test`。
4. 当完成低风险重复代码精简后，全套测试、竞态检测、架构门禁、文档命令反扫与离线打包校验全部通过。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 清零 `REPORT.md` 优先处理表全部未修项，复验 `R11` `-race` 稳态并隔离 `R06` `scratch/` 草稿 | 1 |
| M2 | 按 `store/memory/rsi` → `adapter/funnel/verify` → `search/harness/datarsi/cmd` 分批清零其余高风险缺陷 | 2 |
| M3 | 加固 `decisions.tsv` 120 项弱测试并验证目标逻辑撤回可检出 | 3 |
| M4 | 分批归并 `decisions.tsv` 低风险重复实现与死分支（约 2,482 行）并跑通全套门禁 | 4 |

## 待决定

- 本次执行范围：已定：自本会话起按 M1→M2→M3→M4 持续推进全部高优缺陷、120 项弱测试与 2,482 行低风险精简，按里程碑分批验证提交。
- `scratch/2026-12-29-worktree-cleanup` 8 个 Go 草稿污染 `./...` 的隔离方式：已定：补 `//go:build ignore` 保留历史快照原文件不动，清零 `wiring_audit` 报错。
- `karsi-verify sanitizer` 空日志或缺失摘要头时的判定策略：已定：Fail-closed，空日志或缺失 `COMPUTE-SANITIZER` / `ERROR SUMMARY` 摘要头一律判 `passed=false`。
