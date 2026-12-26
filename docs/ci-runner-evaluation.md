# CI Runner Evaluation: Stock GitHub Actions vs. Blacksmith vs. Depot

Date: 2026-12-26  
Repository: `err0r4eve3/kernel-agent-rsi` (private, Go + Rust, zero-Docker, zero-CGO control plane)

## Observed 30-Day Workload

Measured from GitHub Actions history (`96` CI runs + `4` Release runs over `4.38` days, `2026-12-21` → `2026-12-25`):

- **CI**: `657 runs / 30 days` (`21.9/day`)
- **Release**: `27 runs / 30 days` (`0.91/day`, builds `linux-amd64`, `linux-arm64`, `darwin-arm64`)
- **Stock baseline (`origin/main` `bd51891`, run `51859025880`)**:
  - CI wall-clock: `8m14s` (`494s`), `9` billable Linux mins/run (`98.6 hrs` / `$35.48` per 30 days at `$0.006/min`)
  - Release wall-clock: `2m08s` (`128s`), `2` billable macOS mins (`$0.062/min`) + `4` Linux mins (`$0.152/release`, `~$4.10/30 days`)

## Provider Comparison (Linux & macOS Hosted Runners)

| Provider | 2 vCPU Linux | 4 vCPU Linux | 8 vCPU Linux | Free Tier | Key Advantage | Fit for `kernel-agent-rsi` |
|---|---:|---:|---:|---|---|---|
| **Stock GitHub Actions** | `$0.006/min` | `$0.012/min` | `$0.022/min` | Plan-included | Zero setup | Baseline (slowest CPU/cache I/O) |
| **Blacksmith** | `$0.004/min` | `$0.008/min` | `$0.016/min` | 3,000 min/mo | ~2x faster bare-metal/gaming CPUs + colocated cache + ARM/macOS | **Best fit** (Go/Rust CPU-bound, zero Docker) |
| **Depot** | `$0.006/min` | `$0.012/min` | `$0.024/min` | 2,000 min/mo (Dev) | Best-in-class Docker Buildx layer caching | Lower ROI (we build zero Docker images) |

*Pricing sources: GitHub Actions docs (private repo rates), `blacksmith.sh`, and `depot.dev` (2025/2026 published rates). Actual speedup depends on cache hit rate and per-job CPU scaling.*

## Why Blacksmith Wins Here

1. **Zero-Docker workload**: `kernel-agent-rsi` compiles pure Go (`modernc.org/sqlite`, zero CGO) and a small Rust crate (`karsi-core`). We do not use Docker Buildx, which is Depot's strongest differentiator.
2. **CPU + Cache latency bound**: Both `go test -race` and `cargo build` scale sharply with single-core IPC, RAM bandwidth, and local NVMe cache speed—exact areas where Blacksmith's hardware (~2x throughput per vCPU) beats stock Azure runners at **33% lower per-minute cost** on Linux.
3. **Proven pattern**: `pingdotgg/t3code` uses `blacksmith-4vcpu-ubuntu-2404`, `blacksmith-8vcpu-ubuntu-2404`, `blacksmith-16vcpu-ubuntu-2404-arm`, and `blacksmith-6vcpu-macos-26` to build/verify multi-platform releases under 10 minutes.
4. **Zero-commit activation option**: Because PR #1 (`ci.yml`) and PR #3 (`release.yml`) parameterize runner labels via repository variables, you can activate Blacksmith **without merging this PR**:
   ```bash
   gh variable set KARSI_RUNNER_LINUX --body blacksmith-4vcpu-ubuntu-2404
   gh variable set KARSI_RUNNER_LINUX_ARM64 --body blacksmith-4vcpu-ubuntu-2404-arm
   gh variable set KARSI_RUNNER_MACOS --body blacksmith-6vcpu-macos-26
   ```

## Activation Checklist (Required Before Merging PR #5)

1. Install the **Blacksmith GitHub App** on `err0r4eve3/kernel-agent-rsi` (otherwise jobs stay queued waiting for `blacksmith-*` labels).
2. Confirm billing tier / free-minute quota (`3,000 min/mo` covers most of the post-optimization monthly footprint).
3. Remove Draft status and re-run CI to verify real Blacksmith timings before merging.
4. Rollback: delete the `KARSI_RUNNER_*` repo variables or revert the `runs-on` defaults back to `ubuntu-latest` / `ubuntu-24.04-arm` / `macos-latest`.
