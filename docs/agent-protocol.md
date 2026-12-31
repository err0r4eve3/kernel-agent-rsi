# Agent Protocol

Any coding agent can drive this project: Codex, Claude Code, Gemini CLI, Antigravity or your own. The agent reads and writes kernels. The engine selects parents, evaluates, re-tests and keeps the ledger.

## Who does what

| Task | Owner |
|---|---|
| Write, repair and restructure kernels | agent |
| Suggest a parent and a direction, from the ledger and the closed directions | engine (`campaign_next`) |
| Compile, check, time and judge | engine (`campaign_submit`, `campaign_result`) |
| Record tool errors and odd evaluations as workflow frictions | engine |
| Name the root cause of a friction, with evidence (`campaign_friction`, free) | agent |
| Re-test the winner with fresh inputs and close the campaign | engine (`campaign_finish`) |
| Choose the baseline, adapter, cases and budget | whoever starts the campaign; locked from then on |

The agent needs no ledger, candidate list or status file for the engine's sake. A new session calls `campaign_next` and has everything.

## Life of a submission

```mermaid
stateDiagram-v2
  [*] --> queued: campaign_submit copies and hashes the source
  queued --> running: a worker outside the agent session takes the GPU
  running --> done: verdict and diagnostic are in the ledger
  running --> infra: the environment failed; not charged
  running --> void: a sealed file changed, or it was cancelled; not charged
```

- The evaluation does not depend on the agent or the MCP process. Both may exit.
- Server-directed timing: standalone `quick` and `ablate` wait up to 5 seconds inside `campaign_submit` so fast checks return a verdict in one call, whereas `auto_promote=true` or `profile=true` waits up to the server's synchronous cap (90 seconds by default, 240 seconds in managed `campaign run` sessions); standalone `score` returns an ID immediately for background execution (`wait_seconds` overrides any default up to the cap).
- Focused campaign MCP mode exposes all 19 active-session tools (including read-only `read_hashlines` and `lint_and_check_patch` with `hashline_edits`), and all source, compiler/resource, lowered-IR, and offline-profiler diagnostics accept candidate refs (`"root"`, `"best"`, `"parent"`, or `<submission_id>`) without requiring raw shell `stderr`.
- MCP tool responses keep `content[0]` pure JSON and emit watermark-throttled Just-in-Time `<hint>` guidance in `content[1]`; every listed MCP tool declares `annotations.readOnlyHint`.
- The same source with the same purpose, parent and cases is evaluated once. `NOISY` results may be submitted again.
- A result counts only if the adapter, its scripts, the baseline and the source copy have the same hashes before and after the evaluation.
- Free of charge: `score` of a source that passed through `quick`, the first 12 `ablate` runs, the first 6 T0 rejections and the re-test. `ablate` does not make a later `score` free. The launcher counts charged submissions and free ablations as progress; repeated free scores do not count.
- `campaign_finish` first removes changes that slow the best kernel down (2 to 8 separate changes, at most 800 lines). The pruned kernel must be faster in paired timing and must pass the re-test; otherwise the original is re-tested. `final_ablation` in the report says what happened.
- `campaign export` compares the SHA-256 of the source and of the written file with the ledger, and leaves no file when they differ.
- When the submissions, the GPU seconds or the wall clock run out, new submissions are refused. The re-test still runs.

## Purposes

| Purpose | Runs | Can win |
|---|---|---|
| `ablate` | compile and 4 alternating pairs with the parent; wrong results are allowed | no; it gives the upper bound of a stage |
| `quick` | one check and a short timing against the parent and the baseline | no |
| `score` | lint, screening and the isolated paired benchmark | yes |

## Without supervision

`campaign run` starts the agent, waits for the session to end, and starts a new one until the budget is used up. Then it re-tests the best kernel, closes the campaign and prints the report. When something else stops it, such as an agent that cannot start or `--max-sessions`, the campaign stays active: run the same command to continue.

```bash
kernel-agent-rsi campaign run --agent codex --workspace ./work
```

`--agent claude` works the same way. Any other agent runs with `--agent custom -- <command> {prompt} {mcp_config}`. Arguments after `--` also reach Codex and Claude Code. Session logs and token counts are in `<campaign root>/<campaign>/sessions/`. Three sessions in a row without a submission stop the launcher (`--max-idle-sessions`).

Claude Code also gets a `Stop` hook that sends it back to work while the budget lasts, at most twice in a row without a submission. Codex runs a hook only after the user trusted it, so it continues in a new session instead.

## Limits of the protection

Sealing detects changed files. It does not stop an agent that runs as the same user and forges the ledger on purpose. Run the agent in its own sandbox when that matters.
