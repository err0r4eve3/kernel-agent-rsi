# C600 真机探测知识库吸收与知识库版本跟踪

状态：已交付　日期：2026-12-26　时间预算：1 个会话（约 1 小时，0.5–1.5 小时，按同类吸收任务估计）

## 问题

C600-A（`xcore1500`）与双路 Hygon 7490 容器完成了 5 组真机探测（Day-0 拓扑/MMA/FP8、双卡带宽/WSM/全跨度单线程延迟曲线、`libmcpti.so` 硬件计数器剖析 `oproj-T2048`、`prefill_dense` 适配器校准、宿主机 CFS/NUMA/NVMe/NFS/嵌入与向量检索基准），但 `.gitignore` 屏蔽了 `.karsi/`（含 `.karsi/memory/`）与 `.karsi-memory/`，且 `leak.rs` 跳过了 `.karsi-memory` 并漏检 `/sw_home/<uid>/`；同时 `hardware/profiles/` 缺少 `MetaX C600-A` 精确匹配档案，`probe_1c_mem_latency.cu` 因 64 线程 4096 步导致跨级延迟失真。用户原话：“在c600上我让agent做了一些探测 你吸收进知识库一下 顺便知识库不要进gitignore”。

## 目标

1. 在 `.gitignore` 放开 `.karsi/memory/` 与 `.karsi-memory/`（仅忽略缓存、锁与运行时 SQLite），并在 `L0` `crates/karsi-core` 让 `leak-check` 扫描知识库且拦截 `/[a-z]+_home/<uid>/`。
2. 清除工号与容器主机名后，将 5 组 C600 探测落入 `.karsi/memory/`（L2 `episodes`、证据、L1 `notes`、L0 `index.md`）与 `hardware/profiles/c600-xcore1500.json`，打通 `MatchHardwareProfileExact`。
3. 在 `L0` `kb/` 与 `kb/curated/` 沉淀 MCPTI 片上瓶颈诊断、`setup.py`/`ExtensionFileLoader`/原位 `x.copy_` 校准及容器 CFS/NUMA/NVMe 红线，并修复 `probe_1c_mem_latency.cu` 单线程全跨度指针追逐。
4. 在 `scripts/package_release.sh` 同步打包跟踪的 `.karsi/memory` 知识库并通过全量门禁与离线包验收。

## 非目标

- 修改 `internal/store` SQLite Schema（保持 Schema 12）、`internal/scheduler` 或 `internal/gateway`。
- 将未脱敏的员工工号、容器主机名或运行态 `probe_events.sqlite` / `cache/` 提交入库。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角分层：验证与脱敏归属 `L0` `crates/karsi-core` / `internal/verify`，记忆与硬件档案归属 `L0` `internal/memory`，知识卡归属 `L0` `internal/kb`，路径解析归属 `L0` `internal/store`，探针归属 `L0` `internal/probe`，工具暴露归属 `L1` `internal/tools`。
- 保持 `CGO_ENABLED=0` 静态构建与零 Python 控制面；所有 `status="verified"` 实测硬件指标均关联有效 L2 `episode_id` 并通过 `memory verify`。
- 新增/修改的 `.cu` 示例须自过 `C2` `karsi-verify lint kernel`，全仓须通过 `leak-check .` 0 命中。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 用 `.karsi/*` + `!.karsi/memory/` 精确放开知识库 | 既保留 `.karsi/campaigns.db` 等运行态忽略，又让 Git 正常跟踪规范记忆库 | 放开整个 `.karsi/`：会把运行态 SQLite、锁和评测产物混入 Git |
| `c600-xcore1500.json` 的 `ceiling.peak_gflops` 取实测 `122420` 并单列单波 `50000` | 单波单累加器 `8.39 cyc` 仅测依赖延迟，作屋脊线上限会导致真实 GEMM 算出 `245%` SOL | 保留 `50000` 为 `peak_gflops`：使 `profiler` 屋脊线比例失真超 `100%` |
| 在 `leak.rs` 纳入知识库目录并扩展 `/[a-z]+_home/<uid>/` 规则 | 知识库进入 Git 后必须受 `leak-check` 与 `redact_secrets` 统一守护 | 保持跳过 `.karsi-memory`：工号或集群主目录路径可能绕过门禁入库 |
| `probe_1c_mem_latency.cu` 改为单线程 `1<<20` 步加终点校验 | 4096 步仅扫 512 KiB，无法穿透 2 MiB L2 测出 ~460 cyc HBM 延迟 | 保留 64 线程 4096 步：16 KiB 至 256 MiB 全报 ~48 cyc，无法区分缓存层级 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `.gitignore` 与 `L0` `karsi-core` 泄漏门禁 | P2 `L0` `.karsi/memory` 与 `c600-xcore1500` 硬件档 | P3 `L0` `kb/` 知识卡与 `probe_1c` 修复 | P4 离线包集成与全量门禁 |
|---|---|---|---|---|
| 1 知识库取消忽略与防泄漏 | X | | | |
| 2 C600 记忆库与精确硬件档 | X | X | | |
| 3 MACA 知识卡与 1C 探针修复 | X | X | X | |
| 4 离线包与全量边界验收 | X | X | X | X |

## 验收标准

1. 当检查 Git 忽略状态并扫描含集群主目录路径（`/<prefix>_home/<uid>/`）的知识库样本时，`git check-ignore` 放行 `.karsi/memory/` 与 `.karsi-memory/` 下的知识文件并忽略 `cache/`/`*.lock`/`*.sqlite*`，`karsi-verify leak-check` 扫描知识库并拦截该路径。验证：`cargo test --workspace` 与 `git check-ignore` 检查。
2. 当对仓库 `.karsi/memory` 执行 `memory verify`、`memory recall` 及 `MatchHardwareProfileExact(MetaX C600-A, xcore1500)` 时，5 条 episode 哈希校验全过、L1 笔记 `lint memory --strict-sources` 0 错误，精确返回 `c600-xcore1500`（`num_cus=32`、`l2_cache_bytes=2097152`、`peak_gflops=122420`、`copy_bandwidth_gbps=822.09`），且全库零工号残留。验证：`go test ./internal/memory/...` 与 `./bin/kernel-agent-rsi memory verify`。
3. 当以 `RequireArch="xcore1500"` 检索 MCPTI/`ExtensionFileLoader`/延迟层级并对独立探针 `probe_1c_mem_latency.cu` 运行 MACA Wave64 策略（`harness_boundary=false`）下的 `karsi-verify lint kernel` 时，新增 C600 卡片被召回（不跨架构泄漏至 CUDA/ROCm）且 `probe_1c` 静态检查 0 错误。验证：`go test ./internal/kb/...` 与 `karsi-verify lint kernel`。
4. 当执行全量测试、架构审计、防泄漏检查与离线发布包构建验证时，所有命令退出码为 0。验证：`make test && make test-race && make check && ./scripts/package_release.sh --verify`。

## 待决定

- 无（按默认值执行）。
