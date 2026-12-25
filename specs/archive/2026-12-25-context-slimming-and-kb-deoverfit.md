# 上下文脱水、知识库去过拟合否决门与高倍加速突破

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 2 小时）

## 问题

Muse/DiT 同模型 `deepseek-v4.1-flash` 双盲对照暴露三大瓶颈：`karsi_official_adapter.py` 未按输出满量程缩放浮点 Oracle 采样，将 `|out|≥8` 的 BF16 `1 ULP=0.0625` 误杀（`dit` `8.43x→1.00x`），且 T0 漏拦非 `tl.constexpr` 模块标量；`kb/` 存在基准算子名硬编码及无代价否决的 MLA Dual-BF16 跨算子负迁移（`muse` 算力翻倍丢分 `-22.5%`）并缺变长动态分块与空块早退法则；`claude` 挂载 24 个内置工具、首轮 5 次空转读取及 `workloads`/`kb_search` 大载荷使未缓存输入达 `83K–93K`（`AKA` 的 `1.9x`），`300s` 仅完成 2 次有效提交。

## 目标

1. 在 `karsi-verify` 与 `internal/kb`、`kb/` 实现非 `tl.constexpr` 模块全局 T0 静态拦截、知识卡去算子题名化、全局一票否决（架构/Wave/高代价技巧前提）与 $Q_1/Q_2$ 阶段价值排序，并沉淀变长动态分块及片上状态常驻通用高倍加速卡。
2. 在双 Python 适配器、`internal/probe`、`internal/funnel` 与 `internal/tools` 完成浮点 Oracle `2^k` 满量程幂次归一化、终审参考缓存与 `4→8` 序贯早停、三级 Profiler 探活及 `kb_search` 紧凑决策摘要。
3. 在 `internal/search` 与 `internal/mcp` 实现活跃战役自动硬件/阶段否决绑定、每 case 单行全量 `workloads`、同口径分桶合成及免 Nsight 屋脊线统一瓶颈签名（`dominant_bound` 与 `75%` 饱和掩码）。
4. 在 `internal/harness` 与 `cmd/kernel-agent-rsi` 落地首轮工作区预置源码加内联脱水 `战役快照块`，并为 `claude` 默认物理剥离无关内置工具与宿主命令以消除开局空转与账外脚本死胡同。

## 非目标

- 对冻结 API 模型做权重微调或在战役搜索环内引入 20B 以上重型慢思考裁判模型。
- 在离线包内捆绑闭源厂商剖析器二进制。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：探针归属 `internal/probe`，工具面归属 `internal/tools` 与 `internal/mcp`，SQLite 持久化归属 `internal/store`，子进程隔离归属 `internal/proc`，出站 LLM 网关归属 `internal/gateway`，跨进程排他调度锁归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面、`C12` 主入口 `SurfaceSpec` 可达性契约与终审鲜种隔离确认。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 按 KernelClaw/EvoKernel 引入硬件+信号一票否决与 $Q_1/Q_2$ 阶段重排，剥离算子题名 | 根除 MLA Dual-BF16 在普通 GQA 上的跨算子负迁移与旧题贴牌过拟合 | 完全删除高阶数值卡：会让 `K≥512` MLA/FP8 MoE 丧失必需的残差恢复能力 |
| Oracle 浮点采样按精确 `2^k` 幂次满量程缩放（`max_abs > 1`） | 仅平移 IEEE-754 指数位，保持尾数、余弦与有符号 ULP 恒等，修复 `|out|≥8` BF16 误杀 | 直接放大全局 `max_atol`：会放行 `|out|≤1` 常规算子的真实精度劣化 |
| 启动器内联 `战役快照块` 并默认以 `--tools=Read,Edit,Write` 物理剥离无关工具 | 将首版提交前 `5` 轮探测压至 `1–2` 轮，砍掉 `~8K` 静态前缀并杜绝偷跑 `test.py` 撞权限墙 | 仅设 `--allowedTools`：实测仍下发全部 24 个工具 Schema 且诱发被拒 Bash 调用 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `karsi-verify` T0 常量预检 + `internal/kb` 否决门/$Q_1Q_2$ + `kb/` 去过拟合与高倍法则 | P2 Python 适配器 `2^k` Oracle 归一化 + `probe/funnel/tools` 终审提效与紧凑摘要 | P3 `search/mcp` 战役绑定否决、单行 `workloads`、分桶合成与屋脊线瓶颈签名 | P4 `harness/cmd` 首屏脱水快照注入与 `claude` 无关工具物理剥离 |
|---|---|---|---|---|
| 1 T0 常量预检与知识库去过拟合否决门 | X | | | |
| 2 Oracle 幂次归一化、终审提效与紧凑摘要 | | X | | |
| 3 战役绑定否决、单行负载与瓶颈签名 | X | X | X | |
| 4 首屏脱水快照与无关工具物理剥离 | X | X | X | X |

## 验收标准

1. 当 `@triton.jit` 引用非 `tl.constexpr` 模块顶层标量时，`karsi-verify` 在 T0 零 GPU 拦截；当检索 `kb/` 时，通用卡零基准题名贴牌硬编码，且高代价 Dual-BF16 卡在无精度失败信号的草稿期被默认否决而在 `precision_fail` 信号下正常召回。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml && go test ./internal/kb/...`。
2. 当 `karsi_official_adapter.py` 校验 `|out|≥8`（如 `softcap=30`）合法 BF16 核时，Oracle 按 `2^k` 满量程归一化零误杀通过（同时拦截真实数值错误），且 `doctor` Profiler 探活、`confirm` `4→8` 早停与 `kb_search` `≤360` 字符紧凑摘要生效。验证：`make test-py && go test ./internal/probe/... ./internal/funnel/... ./internal/tools/...`。
3. 当活跃战役下调用 MCP `kb_search`（未显式传 `arch`）或 `campaign_next`/`campaign_submit` 时，系统自动绑定战役 `arch`/Wave/阶段否决，`≤16` 个 cases 以每 case 单行全量展示，回执输出 `dominant_bound` 与 `≥75%` 饱和桶且全量通过 `make check`（含 `C12`）。验证：`go test ./internal/search/... ./internal/mcp/... && make check`。
4. 当运行 `campaign run --agent claude` 并在 RX 7900 XTX 上以 `deepseek-v4.1-flash`（`≤300s`/算子）复测零接触 Muse 与 DiT 时，启动命令默认带 `--tools=Read,Edit,Write` 与脱水 `战役快照块`，两算子均获 `CONFIRMED`、未缓存输入 Token 显著下降且官方四轮 ABBA 几何平均加速比大幅超越旧基线 `4.23x`。验证：`go test ./cmd/kernel-agent-rsi/...` 与 `winHome` RX 7900 XTX 四轮 ABBA 实测。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：Rust T0 非 `constexpr` 顶层常量预检、`internal/kb` 全局否决与 $Q_1/Q_2$ 重排、`kb/` 去过拟合重构与高倍结构卡 | 1 |
| M2 | P2：`karsi_official_adapter.py` `2^k` Oracle 归一化、终审缓存/早停、Profiler 探活与 `kb_search` 紧凑摘要 | 2 |
| M3 | P3：MCP 战役感知否决绑定、单行全量 `workloads`、同口径分桶合成与解析屋脊线 `dominant_bound` 饱和掩码 | 3 |
| M4 | P4：启动器脱水 `战役快照块`、`claude` 无关工具剥离、全量门禁盲审及 RX 7900 XTX Muse/DiT 真机复测 | 1–4 |

## 待决定

- 无（按默认值执行）。
