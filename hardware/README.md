# Public Hardware Knowledge Base (`hardware/profiles/`)

This directory holds **public, unredacted hardware profiles** (`karsi-hardware-profile/v1`) shared across optimization campaigns. It is intentionally separated from `kb/` so structured JSON metrics do not pollute `internal/kb` BM25 text card search.

## Dual-Layer Fingerprint & Staleness

Each profile carries two independent fingerprints:

1. **`hardware` fingerprint** (`backend`, `vendor`, `device_name`, `arch`, `vram_bytes`):
   - `hardware`-scoped facts (`topology.*`, `cache.*`) stay valid across compiler and driver upgrades.
2. **`toolchain` fingerprint** (`driver_version`, `runtime_version`, `compiler`, `compiler_version`, `offload_arch`, filtered `key_env`):
   - `toolchain`-scoped facts (`ceiling.*`, `latency.*`, compiler quirks) are automatically marked `stale` when matched against a drifted driver/compiler/env.

## Provenance Gate

- Seed profiles committed here may use `method: "datasheet"` with `status: "verified"`.
- Agent-recorded empirical measurements marked `status: "verified"` must reference a valid L2 `episode_id` in `.karsi/memory/episodes/episodes.jsonl`.
- Only secrets, tokens, and home-directory paths are scrubbed from free-text notes/evidence; real hardware parameters and measured numbers are preserved verbatim.

## CLI Workflow

```bash
# 1. Probe current host/GPU/toolchain fingerprint into .karsi/memory/hardware/
kernel-agent-rsi hw probe --gpu auto --memory-root .karsi/memory

# 2. Import Day-0 micro-benchmark stdout (archived as an L2 benchmark episode)
kernel-agent-rsi hw import --id <profile-id> --file probe_1a.out --memory-root .karsi/memory

# 3. Record a single metric or finding
kernel-agent-rsi hw record --id <profile-id> --key ceiling.copy_bandwidth_gbps --value 842.5 --unit GB/s --evidence-file bw.log

# 4. Inspect or export ArchSpec / public profile JSON
kernel-agent-rsi hw list --memory-root .karsi/memory
kernel-agent-rsi hw show --id <profile-id> --format arch-spec
kernel-agent-rsi hw export --id <profile-id> --out hardware/profiles/<profile-id>.json
```
