# 评测适配器收敛：共享库进封存，计时与检查只留一份

状态：已交付　日期：2026-12-29　时间预算：1 个会话

## 问题

计时、清缓存和检查协议在多个 Python 适配器里各抄一份，修复传不开：`ba1efd4` 改清缓存时漏掉 Atrex，Atrex 自带的 `extract_triton_compile_metadata` 至今缺 `scratchsize` 解析，会漏报 spill。封存只覆盖 spec、`harness_files` 和命令点名的文件，`_shared/karsi_py_eval.py` 这类被 import 的裁判代码在战役中途改动后，封存和检查缓存都察觉不到。`c600_polymorphic_bridge.py` 输出 `results` 列表，Go 读 `cases` 映射，也没有 spec 引用它。

## 目标

1. 适配器脚本 import 的本地 Python 文件自动进入封存、检查缓存键和录制指纹。
2. 计时原语、中位数、文件哈希、资源提取和密钥清理只在 `examples/_shared` 定义一份。
3. C600 dense 与 MoE 共用一份宿主评测外壳，多态桥能被 Go 漏斗真实调用。
4. 新增重复实现时，`make test-py` 当场失败。

## 非目标

- 合并 `fi_harness.py` 与 Atrex 的常驻 worker：两者显存释放与缓存策略不同，需要真机逐项对照。
- 改动计时口径、采样数、容差或预载时长。
- 改 SKB 与 `init` 模板：`cmd_doctor_init.go` 正由存储收敛工作树修改。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角：封存逻辑留在 `internal/adapter`（L1），子进程隔离继续走 `internal/proc`。
- `fi_harness.py` 与 `karsi_official_adapter.py` 文件名保持原样，`internal/profiler/runner.go` 按名字识别它们。
- 没有本地 import 的 spec，`HarnessDigest` 与指纹保持原值；CLI flag 与 `internal/tools` 登记的 MCP 工具保持原样。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| Go 静态扫描 import 并递归解析本地文件 | 旧 spec 无需修改即受保护 | 要求 spec 手工列全 `harness_files`：现有 14 份里 13 份漏列 |
| 参考与 trace 的摘要写进 manifest，桥每次启动核对 | Go 封存 manifest，摘要把封存延伸到它点名的文件（2026-12-29 审查后补） | Go 解析 manifest：控制面要认识单个桥的格式 |
| 参考实现只取自 manifest 指定的模块，缺失即报配置错误 | 接入漏斗后，候选自带 `reference` 或缺参考都会造成假通过 | 沿用旧行为：候选可以自己当裁判 |
| 多态桥接通 Go 协议 | 上一轮刚为它补齐双轨计时，三种模式有独立用途 | 删除：C600 内网外部套件失去统一入口 |

## 设计矩阵

| 目标 \ 设计参数 | P1 import 封存 | P2 `_shared` 原语 | P3 C600 外壳与多态桥 | P4 重复门禁 |
|---|---|---|---|---|
| 1 裁判代码全封存 | X | | | |
| 2 原语只有一份 | X | X | | |
| 3 C600 收敛并接通 | X | X | X | |
| 4 防回归 | | X | X | X |

## 验收标准

1. 当适配器脚本 import 的 `_shared` 文件内容改变时，`SealedFiles` 列出该文件，`Runner.Fingerprint` 与检查缓存键随之改变。验证：`go test ./internal/adapter`，新用例在旧代码上失败。
2. 当 FlashInfer 与 Atrex 走 cold、warm、多形状和常驻路径时，预载、清缓存、采样顺序与墙钟重复次数保持原样。验证：现有计时单测与新旧墙钟函数对照测试。
3. 当 Go 漏斗用多态桥 spec 运行时，正确候选得到计时，错误候选被点名拒绝，自带 `reference` 的错误候选同样被拒绝。验证：Go 测试启动真实 Python 子进程。
4. 当适配器重新定义共享函数或自写计时原语时，门禁失败。验证：`make test-py` 与门禁自测。

## 待决定

- 无（范围沿用 2026-12-29 已给出的收敛建议，按默认值执行）。
