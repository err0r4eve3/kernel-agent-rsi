# TraceLens 算子源码映射与 Patchability Gate 原生融合

状态：已交付　日期：2026-12-29　时间预算：1 个会话

## 问题

现有 `internal/profiler/timeline.go` 只提取 `correlation_id`，丢弃 `cpu_op`、`kernel_file` 与栈帧；`internal/codeslice` 无法还原 Itanium `_Z...` / `.kd` 混淆符号或识别 `@gluon.jit`；`amdahl_rank` 与 `AllocateAmdahlBudget` 未剔除 Tensile、MIOpen、CK、TorchInductor、cuBLAS/mcBLAS 等不可改算子，会虚高端到端收益上限并浪费提交预算。

## 目标

1. 在 `internal/codeslice` 实现纯 Go Itanium 符号还原、ROCm/CUDA/MACA Patchability Gate、`@gluon.jit`/叠层装饰器识别、`load_inline` 内嵌源码与 Triton 启动器行号解析，并升级 `GroundHotspots`。
2. 在 `crates/karsi-core` 与 `internal/verify` 1:1 扩展 `AmdahlOpInput`/`AmdahlOpRanked`/`AmdahlRankReport` 与 `ProfileKernelInput`/`KernelDiagnosis`，将不可改算子天花板锁死为 `1.0x` 并汇报可改/不可改耗时占比。
3. 在 `internal/profiler` 与 `internal/bench` 默认接通 Trace 上下文提取、全后端源码富化、摘要 `[src=file:line]`/`[non_patchable=kind]` 输出与预算剔除不可改算子。
4. 在 RX 7900 XTX（ROCm）与 MetaX MXN260（MACA）双真机抓取混合负载 Trace 并完成前后同口径实测与审计报告。

## 非目标

- 不引入 `tracelens` Python 包、CGO 或宿主机 `libstdc++.so.6` 动态调用。
- 不新增 CLI 子命令、可选 flag 或 MCP 工具名；默认不扫描全局 `site-packages` 或在 `/tmp` 写缓存。
- 不改写历史旧账本或 SQLite schema 版本。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：`internal/codeslice`、`internal/verify`、`crates/karsi-core`（L0）→ `internal/profiler`（L1）→ `internal/search`、`internal/bench`（L3）→ `cmd/kernel-agent-rsi`（L4）。
- Go 与 Rust IPC 结构体字段和 JSON 键保持 1:1 对齐（过 `real_boundary_audit.sh` C17）；新增导出符号从主入口可达且字段带 JSON tag（过 C9/C14）。
- 保留既有 `LoadAmdahlOps` 签名兼容性，以及合法临时目录内 `.py` 算子的可编辑性判断（受 C9 零孤儿导出门禁约束，合并为单一 `ExtractAmdahlOpsFromTimeline(raw, searchRoots, targetArch)`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 纯 Go 确定性还原与门禁（MIT 思路吸收） | 保持静态编译单二进制与 `CGO_ENABLED=0` | `pip install tracelens` 或 `ctypes` 调 `libstdc++`：破坏静态分发与跨平台稳定性 |
| 不可改算子 `capped_ceiling` 锁死 `1.0` 且不分配预算 | 避免对预编译汇编或编译期生成核虚算收益与浪费提交 | 仅打警告不改排序：仍会抢占 Top-K 预算 |
| 在既有主路径默认开启，不加新 CLI/flag | 遵循零新增子命令与零新增参数契约 | 新增 `karsi resolve-kernel` 子命令：扩大工具表面 |
| 允许工作区显式 `ck` 定义覆写门禁，但不因 `/tmp/` 误杀 `.py` | 防止本地测试目录或自研 CK 源码被误判不可改 | 一刀切拒绝 `/tmp/*.py`：误伤 `t.TempDir()` 与临时战役工作区 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0 codeslice 还原、门禁与解析 | P2 Rust/Go IPC 契约与 `1.0x` 锁死 | P3 profiler/bench/search 接入 | P4 双真机实测与报告 |
|---|---|---|---|---|
| 1 符号还原、门禁与热点锚定 | X | | | |
| 2 Amdahl/Profile 契约与占比 | X | X | | |
| 3 主路径富化与预算过滤 | X | X | X | |
| 4 RX 7900 XTX 与 N260 验证 | X | X | X | X |

## 验收标准

1. 当输入混淆符号、ROCm CK、Tensile `Cijk_*`、MIOpen、TorchInductor、CUDA/MACA 厂商库、通信拷贝、`@triton.jit`/`@gluon.jit` 启动器或 `load_inline` 内嵌源码时，系统正确分类并定位文件与 1-based 行号，且不误伤 `flashck::` 或临时目录合法 `.py`。验证：`go test ./internal/codeslice`。
2. 当 `amdahl_rank` 收到含不可改算子的列表时，系统将其 `capped_ceiling` 与 `theoretical_ceiling` 锁死为 `1.0`，排在可改算子之后，并准确计算 `patchable_share_pct` 与 `non_patchable_share_pct`。验证：`cargo test` 与 `go test ./internal/bench`。
3. 当 `AllocateAmdahlBudget` 与 `profile_analyze` 处理混合 Trace 时，系统将 100% 提交预算分配给可改算子并输出 `source_file`/`source_line`，摘要带 `[src=...]` 或 `[non_patchable=...]`。验证：`go test ./internal/profiler ./internal/bench ./internal/search` 及 `make check`。
4. 当在 RX 7900 XTX 与 MetaX MXN260 上运行真实混合负载并抓取 Trace 后，新二进制能还原并映射自研核定义行、拦截不可改核并产出通过 `research-report-audit.py` 的报告。验证：双卡实跑日志与 `scratch/2026-12-29-tracelens-source-map/report.md`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 规格校验与 L0 `codeslice` 实现 | 1 |
| M2 | Rust `karsi-core` 与 Go `verify` 契约扩展 | 2 |
| M3 | `profiler` / `bench` / `anchor` 主路径接通与全套门禁 | 1–3 |
| M4 | Linux 构建、RX 7900 XTX 与 MXN260 双卡实验、审计与归档 | 4 |

## 待决定

- 无（用户已授权融入并在两张显卡上分别做实验）。
