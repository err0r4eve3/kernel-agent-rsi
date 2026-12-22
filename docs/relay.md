# 外网顾问中继与弱模型护栏（karsi-relay）

内网只能跑弱模型（GLM、DeepSeek 自部署），外网强模型（ChatGPT 等）碰不到代码和数据。`karsi-relay` 让人当中继：内网把战役状态压成一份脱敏的短咨询包，人贴给外网模型，再把回复贴回来。回复被解析成假设卡，内网弱模型一次只做一张卡，并受编辑护栏约束。

```
内网 optimize ──summary──▶ digest（脱敏，≤6 KB）──人工复制──▶ 外网强模型
     ▲                                                            │
     │ propose：注入当前卡 + 护栏                                   │ JSON 假设
     └──── 队列 q.json ◀── ingest / 网页“入队” ◀──人工粘贴─────────┘
```

## 一轮怎么跑

1. 打开控制台：`bin/karsi-relay serve --queue relay/queue.json --config <optimize-config.json> --summary <out>/optimize-summary.json`，浏览器访问 `http://127.0.0.1:8765`。
2. 在 ① 填目标，复制咨询包，贴给外网模型。复制前先看一遍：路径、IP、内网主机名、密钥和链接已自动打码，项目代号用 `--redact-term` 补充。默认不带 shape 维度，需要时加 `--include-shapes`。
3. 把外网回复整段贴到 ②（JSON 和 Markdown 都能解析），点“预览”核对，再点“入队”。
4. 用中继当 proposer 跑内网闭环：

```bash
KARSI_PROPOSER_TIMEOUT=35m bin/kernel-agent-rsi optimize --config <optimize-config.json> \
  --proposer cmd --proposer-cmd '["bin/karsi-relay","propose","--queue","relay/queue.json",
    "--inner","openai","--base-url","http://<内网模型>/v1","--model","glm-5.3","--allow-no-api-key",
    "--log","relay/guard.jsonl"]'
```

5. 跑完点 ③ 的“同步结果”。每张卡得到候选数、正确数和最佳收益，下一份咨询包会带上这些结果。

命令行等价操作：`digest`、`ingest < reply.txt`、`queue`、`skip H3`、`sync --summary ...`、`export --format aka H3`。

## 弱模型护栏（`propose`）

- 每次请求的 brief 最前面注入当前卡（标题、family、目标 case、步骤、参数），并写明“只做这一条，一次一个小改动”。
- 每张卡的次数用完（默认 4，卡上的 `max_attempts` 可改）自动换下一张。修复轮次不计次数。模型调用失败（429、内层 `--timeout` 到时）退还次数，但外层 `KARSI_PROPOSER_TIMEOUT` 先到时会直接结束中继进程，这次照样计数，所以外层要设得比内层（默认 30 分钟）长；模型答了但内容不可用时照样计一次，`karsi-relay propose` 以退出码 65 告诉 `optimize`。
- 下面几类提案会被拒绝，拒绝理由写进 `error_window` 后再问一次（`--guard-retries`，默认 1 次）：
  - 整文件重写（`candidate_source`）。确实需要时加 `--allow-whole-file`。
  - SEARCH 文本在父代码里找不到原文。
  - 改动落在 `KARSI-PROTECTED-BEGIN/END` 区域内，或者源码有 `KARSI-EDITABLE-BEGIN/END` 区域而改动在区域外。
  - 删除、修改或新增了容差、计时、I/O、进程调用相关的行（`atol`、`EventElapsedTime`、`clock_gettime`、`fopen`、`system(` 等）。
  - 单次编辑超过 4 处，或替换文本超过 6000 B。
- 通过的候选 family 改写为 `H<n>/<family>`，`sync` 按这个前缀把结果回填到卡上。`--log` 记录每次拒绝和放行。

护栏只是第一层。防作弊靠的是 harness 和候选分离、变异体 oracle 和冠军复测（见 `specs/2026-12-22-review-fixes-and-real-data.md`）。

## 接 AKA（Atrex Kernel Agent）

AKA 本身不用改。队列里每张卡都能导出成一段 Direction 提议（网页上的“复制 AKA 版”，或 `karsi-relay export --format aka H3`），贴进 AKA 驱动的代理会话（DSH、Pi 等）。由 AKA 自己的 Reviewer 决定收不收，评测走 AKA 原有的 Evaluate/ABBA 路径。
