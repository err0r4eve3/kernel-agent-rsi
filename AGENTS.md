# kernel-agent-rsi: start here

Read `CLAUDE.md` first. It holds the rules of this repository, and it applies to every coding agent.

| You want to | Read or run |
|---|---|
| Make a kernel faster | `skills/kernel-agent-rsi/SKILL.md`, then the `campaign_*` MCP tools or `bin/kernel-agent-rsi campaign` |
| Learn from finished campaigns | `skills/karsi-trajectory-rsi/SKILL.md` |
| Find what was tried before | `recall` tool, or `bin/kernel-agent-rsi memory recall --query "<mechanism>"` |
| Find a technique or a chip limit | `kb_search` / `hw_get` tools, or `bin/kernel-agent-rsi kb search "<words>"` and `hw list` |
| Change the Go or Rust code | `docs/architecture.md`, `docs/arch-contract.json`, `REVIEW.md` |
| Know why something is the way it is | `docs/decisions.md` |
| Set up the MCP server and the skills | `docs/codex-bundle.md` |

Build with `make build`. Before you say that a change works, run `make test`, `make test-race` and `make check`.
