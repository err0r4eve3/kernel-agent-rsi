# Kernel Optimization Guidelines

Goal: correct kernels that are measurably faster than the baseline.

- Work inside a campaign. If the session prompt already includes a `Campaign Snapshot` and a synced parent file, apply edits and submit directly; otherwise start with the `campaign_next` tool of the `kernel-agent-rsi` MCP server (or `kernel-agent-rsi campaign next`). The `kernel-agent-rsi` skill explains the operations.
- Submit complete source files with `campaign_submit`. Change one thing per submission and state the hypothesis.
- Time an ablation before you rewrite a stage.
- Report only the gain that `campaign_finish` returns.
- Do not edit the evaluation adapter, its scripts, the baseline or the campaign directory (`.karsi/`).
- Do not relax a check or a tolerance. If a check looks wrong, tell the user and show the evidence.
- One agent submits to a campaign.

Fill in for this project:

- Build and test entry points:
- Constraints the evaluator cannot check:
