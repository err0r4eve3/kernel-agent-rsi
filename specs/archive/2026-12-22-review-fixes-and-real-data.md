# 审查问题修复 + 真实数据测试（2026-12-22）

来源：scratch/2026-12-22-review/report.md。用户指令“修复一下问题，并套用公开算子数据集做一轮真实数据测试”。

## 目标
1. 环境守卫不再在真机上必然误报。
2. harness 与候选分离；变异体 oracle（ZooAudit 思路）接入主流程。
3. 同一二进制的 check/sanitizer 只跑一次；二进制相同在计时前短路。
4. 选择目标改为加权总耗时；任一 case 退化不算通过；冠军强制复测；FWER 默认开。
5. LLM 能拿到逐候选 profile 摘要和更完整的失败信息。
6. 示例自身能跑通（C 示例 spec、CUDA 示例过 T0）。
7. 用 FlashInfer Trace（DeepSeek-V3 MLA paged decode，真实 workload）在 winHome 7900 XTX 上跑：A/A、已知差异的 A/B、DeepSeek Flash（OpenCode Go）驱动的优化闭环。

## 非目标
- RSI dream/gate 机制重写；KB 扩充；CUDA 真卡验证（本轮只有 AMD）。

## 验收
- `make test` 全绿，新增回归测试覆盖每条修复。
- winHome 实跑：A/A 判 CONTROL_ONLY/不通过；同二进制候选在计时前被短路；已知更快的 Triton 解判 GAIN；作弊候选（改容差/改计时）无法得到 GAIN；闭环至少完成 N 轮并产出复测过的冠军或明确“无收益”。
- 结果写入 scratch/2026-12-22-real-data/report.md 与 STATUS.md。

## 预算
约 6–10 小时（估计）；LLM 走 OpenCode Go 订阅额度。
