# 长程轨迹降本增效优化（Token / 墙钟 / 漏斗对称性）

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1 小时）

## 问题

`muse_swa_qknorm_gated_decode` 长程 `1800s`/臂对照（`long1800_r1`）暴露三类可量化浪费与漏斗缺陷：其一，`claude` 默认放开 `max_tokens=32000` 且推理端点忽略 `thinking.budget_tokens=1536`，仅 `thinking` 就占助手输出字符 `82.19%`（`553,794/673,771`），前 2 个失控回合耗去 `413.8s`（占总 LLM 时间 `25.0%`）；其二，`measureDraft`/`campaign_sweep` 先冷卡测候选再热卡测父代（`s0016` 提交原样 `s0007` 自比仅得 `0.581x` `PASS_SLOWER_THAN_PARENT`），`quick` 缺内联 `case_us`，`sweep` 同步晋升门槛过松（`+0.3%`），且 `300s`/`600s` 无 `score` 冠军时 `finish` 不自动晋升最佳 `quick`；其三，`python_router_synth.go` 的 `splitPenalty=0.002*N` 让 `s0026` 在同核噪声上引入第 3 变体 `s0023`，且 `trajectory_audit` 对已合成冠军误报缺合成动作。

## 目标

1. 在 `L1`（`internal/harness` 与 `internal/datarsi`）收紧默认战役提示词以抑制整文件 `Write`、冗长思考与无效 `Read(workloads.json)`，并消除 `bucket_router_synthesis` 冠军且零基准退化时的误报合成建议。
2. 在 `L3`（`internal/search`）修复 `quick`/`sweep` 对称暖卡计时序与等价父代自比守卫、内联 `case_us`、抬升 `sweep` 噪声门槛并同步等待晋升、`finish` 自动晋升最佳 `quick` 候选（仅在无非 `root` 冠军时），以及路由器相邻段噪声剪枝。
3. 在 `L4`（`cmd/kernel-agent-rsi`）通过子进程环境变量封顶 `claude` 单回合 `thinking`/`output` token 上限，并在跨会话续跑时将工作区脏 `kernel` 同步回当前最佳父代。

## 非目标

- 不在 `Submit` 中把手动 `purpose="quick"`（`auto_promote=false`）强行改写为 `purpose="score"`（保留 `campaign_test.go` 既有契约）。
- 不修改 `internal/store` 的 SQLite schema，也不向 `claude` 传递不兼容的新增 CLI 参数（如 `--max-tokens`）。
- 不跑未授权的 `>900s`（如 `1800s`）全量长程实验；真机验证严格控制在 `<=300s`/轮。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：存储归属 `internal/store`，探针归属 `internal/probe`，子进程隔离归属 `internal/proc`，工具面归属 `internal/tools`/`internal/mcp`，网关归属 `internal/gateway`，调度归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面与全部既有测试契约（`campaign_test.go:163-166`、`m4_sweep_synth_test.go`、`trajectory_audit_test.go`、`cmd_campaign_surface_test.go`）。
- 新增辅助函数优先保持包内非导出，符合 `C9` 零孤儿导出门禁；报告与指标保持真实口径。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 通过 `Env` 注入 `MAX_THINKING_TOKENS=2048` 与 `CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384` | 兼容所有 `claude` 版本并把最坏失控输出减半；`winHome` 真机实测 `8192` 会让无视 `budget_tokens` 的 DeepSeek 端点在首轮纯思考截断（`4×8192` 无 `Write`），故上调至 `16384` | 固定 `8192` 或传 `--max-tokens` CLI 参数：前者饥饿截断首轮输出，后者旧版 `claude` 拒收且破坏 `cmd_campaign_surface_test.go` |
| `measureDraft` 改为先暖 `rootBase` 与 `parentBase`、再测候选，且等价父代直返 `1.0x` | 根除 `s0016` 冷卡候选比热卡父代慢 `-41.9%` 的系统性偏差 | 每次 `quick` 强制跑多轮 ABBA：增加 GPU 耗时且拖慢快筛 |
| 仅在 `finish` 且无非 `root` 冠军时自动晋升最佳 `quick` 赢家 | 消除 `300s`/`600s` 短跑早停退回 `1.0x` 盲窗，不破坏手动 `quick` 语义 | `Submit` 中强制改写 `quick` 为 `score`：破坏 `campaign_test.go` 与探索配额 |
| `splitPenalty` 提至 `0.005*N` 并对 `>=3` 段执行 `<1.2%`/例相邻段剪枝 | 保留 `s0012`/`s0024` 跨桶真收益，剪除同核噪声第 3 变体 `s0023` | 直接禁用 3 桶路由：会在真实 3 阶梯工作负载上损失合法收益 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L1` 提示词瘦身与审计去误报 | P2 `L3` 对称计时/晋升/路由剪枝 | P3 `L4` 输出封顶与会话续跑同步 |
|---|---|---|---|
| 1 L1 提示词与审计去误报 | X | | |
| 2 L3 漏斗对称性与路由剪枝 | X | X | |
| 3 L4 输出封顶与续跑同步 | X | X | X |

## 验收标准

1. 当默认提示词与 `trajectory_audit` 运行时，提示词包含局部 `Edit`、精简思考与禁读 `workloads.json` 约束；且当冠军为 `bucket_router_synthesis`、零基准退化且落后档案均早于冠军时，审计不再发出 `per-shape-regression-or-synthesis` 误报，但仍如实保留 `synthesis_headroom_pct`。验证：`go test ./internal/harness/... ./internal/datarsi/...`。
2. 当冷卡首测存在 `1.7x` 惩罚时，`measureDraft` 先测基线/父代再测候选，等价父代自比返回 `parent_speedup=1.0` 且 `verdict=PASS_FASTER` 并附带 `case_us`；`sweep(promote=true)` 拦截低于 `1.5%` 的噪声赢家并在不低于 `1.5%` 时同步等待 `PromotedSubmission` 完成；`finish` 在无非 `root` 冠军时自动晋升最佳 `quick` 赢家并 `CONFIRMED`；路由器在 `long1800_r1` 的 `{s0012,s0023,s0024}` 延迟矩阵上收敛到 2 变体 `{s0012,s0024}`。验证：`go test ./internal/search/...`。
3. 当 `campaign run --agent claude` 启动子进程时，默认注入 `MAX_THINKING_TOKENS=2048` 与 `CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384`（调用方显式设置时尊重覆盖）；会话 `n>0` 或重启续跑（`first>1`）时若工作区 `kernel` 偏离最佳父代，系统自动备份至 `kernel.prev_session.py`（按原扩展名）并同步回父代。验证：`go test ./cmd/kernel-agent-rsi/...`。
4. 当执行全仓门禁与 `winHome` 短周期验收时，系统使 `make build && ./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check` 全部退出 `0`，并在 RX 7900 XTX 上完成零 Token 自比测试（`~1.0x` `PASS_FASTER`）与 `300s` 真实模型短跑验证。验证：命令退出码与真机产物日志。

## 待决定

- 无（所有取舍已按项目长期记忆 `autonomous-delivery.md` 与 `fast-iteration-budget.md` 默认值执行并记录于“关键决策”）。

## 里程碑

- M1：完成 `L1`、`L3`、`L4` 改造与定向回归单测，通过全部本地构建与架构门禁。
- M2：交叉编译至 `winHome` RX 7900 XTX 完成零 Token `s0007` 自比与 `300s` `deepseek-v4.1-flash` 真边界验证，输出审计报告。
- M3：独立审查、归档规格、推送 `origin/main` 并更新 `STATUS.md`。
