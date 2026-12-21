# kernel-opt-harness 开源规格

状态：已交付　日期：2026-12-21　时间预算：1 个会话

## 问题

现有 LLM 算子优化流程常把“通过默认容差测试”和“单进程测速更快”当作真实收益，容易出现漏算绕过检查、外部 GPU 负载污染、编译产物未变化却计入收益、以及历史失败机制反复重试等问题。需要把已经实战验证的“评测器先行”GPU 算子优化工作流抽象为通用、零依赖、可复现的开源工程框架。

## 目标

1. 提供纯 Python 标准库实现的核心包 `kernel_opt/`（评测判决、进程隔离配对基准、变异加固正确性门、AST 预检、实验台账与查重索引、断点续传执行器与统一 CLI）。
2. 提供零 GPU 可运行的稀疏注意力变异测试与配对评测演示（`examples/sparse_attention_demo/`）。
3. 提供中英双语 README、架构与评测器加固文档、可插拔 Agent Skill 与项目模板。
4. 提供自动化单元/端到端测试与防泄漏扫描脚本，公开发布至 `err0r4eve3/kernel-opt-harness`（MIT 协议）。

## 非目标

- 不包含任何私有比赛题面源码、浏览器自动提交脚本或特定平台的提交客户端。
- 不包含任何私人主机名、SSH 配置、Keychain 名称、IP 地址、个人路径或实习/雇主相关信息。
- 不要求第三方依赖才能运行核心包、演示或测试（NumPy/PyTorch 仅作可选 GPU/张量适配器）。
- 不修改源工作区或任何其他本地项目目录。

## 约束与必须保持的契约

- 所有文件仅创建于新仓库目录 `kernel-opt-harness/`（`STATUS.md` 与 `scratch/` 加入 `.git/info/exclude`）。
- 公开战例数据仅保留已确认的脱敏指标（2,314 次机制实验、295 次收益/12.7%、23 次评测脚本加固、42 次规则修订、342 项资格检查、14 形状合计 643→231 µs/2.8×，以及 `scale=0.125` 误差约 0.0027 与 `scale=1.0` 误差约 2.39 的对比）。
- `kernel_opt` 核心包仅依赖 Python >= 3.10 标准库，CLI 入口为 `kernel-opt`。
- 7 态判决语义固定为 `GAIN`、`REGRESSION`、`INCONCLUSIVE`、`NOISY`、`CONTROL_ONLY`、`INCORRECT`、`CHECK_MEASUREMENT`。
- 自动化防泄漏扫描 `scripts/leak_check.py .` 必须返回 0 命中。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 核心零第三方依赖（纯 Python stdlib） | 无 GPU、无 NumPy 环境下也能直接安装、演示与跑通全量测试 | 强依赖 PyTorch/Triton：阻碍 CI 与轻量复现 |
| 单变量漏斗与评测器加固双闭环设计 | 先保证正确性与测量有效性，再允许 Agent 高速搜索 | 只做提示词模板：无法从结构上拦截假收益与噪声误判 |
| 独立进程 ABBA/BAAB 配对与外插式 GPU 监控 | 避免双模块同进程干扰，兼容 NVIDIA/ROCm/MACA/Mock | 同进程交替计时：存在设备代码布局与缓存串扰 |
| 中英双语 README（英主中辅）+ 脱敏案例 | 兼顾国际开源检索与中文社区阅读 | 纯英文或完全去掉实证数据：缺乏直观说服力 |

## 验收标准

1. 当运行 `python3 -m unittest discover -s tests -v` 时，系统覆盖全部 7 态判决、变异检查、物理字节下限、AST 预检、台账校验、隔离配对运行、断点续传 runner 与防泄漏自测且全部通过。验证：`python3 -m unittest discover -s tests -v` 退出码为 0。
2. 当运行 `python3 examples/sparse_attention_demo/run_demo.py` 时，系统复现 `scale=0.125` 默认容差漏检并展示加固检查器拦截 `7/7` 变异体（4 个内置 + 3 个领域），同时生成配对 `VERDICT.md`。验证：运行命令退出码为 0 且输出含 `7/7` 与 `VERDICT`。
3. 当运行 `python3 scripts/leak_check.py .` 时，系统扫描全仓库非 `.git` 文件且零私有信息命中。验证：命令退出码为 0。
4. 当完成独立对照审查并创建推送公开仓库 `err0r4eve3/kernel-opt-harness` 后，系统线上可见且默认分支、描述与开源协议正确。验证：`gh repo view err0r4eve3/kernel-opt-harness --json url,isPrivate,defaultBranchRef,description`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 初始化仓库、核心 `kernel_opt/` 包与 `pyproject.toml` | 1 |
| M2 | 零 GPU 示例、双语文档、Agent Skill 与模板 | 2 |
| M3 | 全量测试、防泄漏扫描、对照审查、归档规格并推送 GitHub | 1,2,3,4 |

## 待决定

- 无（已由用户确认范围、仓库名、双语文档与直接推送节奏）。
