# 精简缓慢、偶发失败与冗余单元测试并缩短 CI 墙钟耗时

状态：已交付　日期：2026-12-30　时间预算：1 个会话

## 问题

10 轮无缓存全套单测均值 73.7s（Go 66.0s、Rust 3.2s、Python 1.5s），全量 `-race` 达 153.7s，GitHub Actions CI 墙钟均值 165.0s（最新 `4c480a2` 173s，瓶颈为 `go-race (search)` 159s、`go-race (core)` 123s、`go-cmd-zero-cgo` 118s）；近 30 天 179 次 CI 中存在 `TestBridgeSIGKILLKillsStep`（`internal/proc` 看门狗创建窗口竞态）等无故偶发失败，且 root 容器下 `TestS125` 10/10 轮因 `0o555` 权限假定失败。

## 目标

1. 修复偶发与环境脆弱测试：消除 `internal/proc` `GuardGroup` 启动竞态、root 容器 `0o555` 假定、Python BF16 随机舍入及 `internal/probe` `ForeignProcsSettled` 尾部空睡，完整保留 252 个曾拦截错误或绑定门禁的受保护有效测试。
2. 剔除经代码核实的无价值冗余测试：删除 100% 断言子集、与 `scripts/arch_lint.sh` 静态分层检查重复、仅校验标准库 JSON 确定性或已被合并的里程碑包装用例。
3. 精简高耗时测试并打开隔离并行度：将 `crates/karsi-core` 核检查正则提升为 `OnceLock` 缓存，收敛 `cmd/kernel-agent-rsi`、`internal/search`、`internal/funnel`、`internal/adapter`、`internal/store`、`internal/datarsi`、`internal/memory`、`internal/campaign` 中的冗余睡眠、过密采样循环与伪 `t.Setenv` 阻塞，安全补齐 `t.Parallel()` 与独立设备槽位。
4. 通过附带前后耗时对比的 PR 实测缩短 GitHub Actions CI 墙钟时间，若 CI 墙钟未缩短则继续消解关键路径阻塞点。

## 非目标

- 不新增或删改任何生产 CLI 子命令、Flag、MCP 工具面（`internal/tools`）或 `internal/store` 的 SQLite SchemaVersion。
- 不删除或弱化 252 个受保护有效测试与 `internal/rsi` `DefaultEnforcers`、`docs/defect-classes.json` 登记的回归夹具断言。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范归属：子进程与原子写归 `internal/proc`，探针归 `internal/probe`，存储归 `internal/store`，工具归 `internal/tools`，LLM 网关归 `internal/gateway`，资源调度归 `internal/scheduler`，架构分类归 `internal/verify`，加速比换算归 `internal/memory`。
- 公开命令与文档字符串保持零变更（`TestDocumentedCommandsExist`、`TestSubcommandsRefuseFlagsTheyDoNotRead` 全绿），调用 `t.Setenv`、`t.Chdir` 或读写包级可变全局变量的测试严禁加 `t.Parallel()`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `internal/proc.GuardGroup` 改为先派生看门狗管道进程、主进程 `Start` 后即刻写入 `pgid` | 消除 `-race` 下 `Start` 到看门狗 `forkExec` 之间被 `SIGKILL` 留下孤儿进程的窗口 | 仅拉长测试 `sleep`：掩盖真实孤儿逃逸竞态且拖慢套件 |
| `cmd/kernel-agent-rsi` 以文件门控及 `200ms` 节流替代 `harness.sh` 全局 `sleep 1`，默认 `paired_procs` 设为 3 | 既满足 `karsi-verify` 默认 `min_pairs=3` 门限并消除状态竞态，又将 4 个 15–44s 用例压缩至数秒内且不减断言 | 全局调高 `make test` `120s` 超时上限：纵容无效空等并拖慢 CI |
| 仅对零 `t.Setenv`/`Chdir`/全局写且独享 `TempDir` 与设备锁槽位的测试启用 `t.Parallel()` | 释放多核并发并杜绝 `-race` 数据竞争与 `gpu-0.lock` 隐式串行 | 全包盲目批量插入 `t.Parallel()`：会触发 `Setenv` panic 与全局切片竞态 |

## 设计矩阵

| 目标 \ 设计参数 | P1 竞态与环境脆弱点根因修复 | P2 无价值冗余用例剔除 | P3 慢测瘦身、正则缓存与隔离并行化 | P4 PR 实测与 CI 关键路径核验 |
|---|---|---|---|---|
| 1 偶发与脆弱测试清零 | X | | | |
| 2 无价值冗余用例剔除 | X | X | | |
| 3 慢测瘦身与并行提速 | X | X | X | |
| 4 PR 墙钟缩短实测闭环 | X | X | X | X |

## 验收标准

1. 当在 root 容器与非 root 环境下连续运行 10 轮无缓存完整套件（Python + Rust + Go）及全量 `go test -race` 时，系统 10/10 轮零失败且 252 个受保护有效测试与 `DefaultEnforcers` 夹具全部保留通过。验证：在 `meowboxjp` 连跑 10 轮无缓存套件与 `make test-race`。
2. 当运行全套架构与真边界门禁时，系统在剔除冗余测试与精简慢测后零编译、零分层、零契约与零泄漏违规。验证：`make test && make check`。
3. 当对比精简前后同环境 10 轮套件均值与 `-race` 总耗时时，系统总测试耗时与 `-race` 关键分片（`internal/search`、`cmd/kernel-agent-rsi`、`internal/funnel`、`core`）耗时均显著下降。验证：前后 10 轮 JSONL 计时与 `-race` 分包对比表。
4. 当向远端提交附带前后耗时对比的 PR 并触发真实 GitHub Actions CI 时，系统全部状态检查通过且 PR 的 CI 墙钟时间较基线（均值 165s / 最新 173s）明确缩短。验证：`gh pr checks` 与 `gh run view` 实测墙钟耗时。

## 待决定

- 范围与交付形式：已定：基于 `origin/main` 建独立分支执行修复、剔除与精简，通过 10 轮套件及 `-race` 复测后创建附带前后耗时对比的 GitHub PR 并实测核验 CI 墙钟缩短。
