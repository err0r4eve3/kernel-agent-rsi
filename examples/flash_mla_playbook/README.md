# DeepSeek Flash (FlashMLA / DSA) Slow-LLM Optimization Playbook

This playbook runs a `kernel-agent-rsi` campaign with a coding agent backed by a **slow self-hosted LLM** on FlashMLA / FlashAttention / DSA sparse attention kernels.

## 0. Day-0 Preflight & Campaign Checklist (Lessons Learned)

Complete these checks before launching a long loop on C600/MACA or any target GPU (full summary in [docs/campaign-lessons-flash-c600.md](../../docs/campaign-lessons-flash-c600.md)):

1. **Four-way physical ceiling decomposition**: Measure (a) framework-native DRAM copy bandwidth, (b) MMA-only throughput with tiles staged once, (c) full end-to-end operator latency, and (d) single-CTA launch floor. Never treat one hand-written copy kernel as the hardware ceiling.
2. **3-anchor local proxy calibration**: Before filtering with cold-flush, warm, or contention proxies, verify the proxy preserves ranking across at least 3 known target-environment pairwise deltas. Discard proxies that invert order.
3. **Single-source sweep & ablation bound first**: Run `sweep-spec.json` knobs before hand-writing structural kernels, and estimate phase ablation upside before investing in new kernel families.
4. **High-leverage C600/MACA levers**:
   - Check LDS residency redline first (keep per-CTA LDS within half the CU budget to retain 2-CTA residency; diagnose slow fusions by buffer count).
   - Try `R=2` output reuse sharing one KV staging buffer when single-tile geometry saturates LDS (watch register spill at `R=4`).
   - Test direct register-fragment loads for aligned `Q`/`V`, branchless clamp + `-inf` score masking for sparse/tail indices (prevents guarded-load serialization), and align `blockIdx.x` (fast axis) with L2-shared tiles.
5. **Direct baseline stacking & error-ratio gate**: Compose one local delta at a time, re-measure stacked builds directly against the fixed baseline (both orders + A/A), check `cand_err / ctrl_err` alongside `atol`, test both contiguous and random indices, and start `< 2%` micro-edits at `>= 8` pairs.
6. **Host-idle safety**: Never treat GPU util = 0% alone as idle; enforce `flock` plus host memory and runnable-process checks, and reconnect remote watchers until artifact collection finishes.

## 1. Check Analytical Headroom (FP8 NoPE + BF16 RoPE + Split-KV + Waves)

```bash
./bin/kernel-agent-rsi bench attention-roofline \
  --file examples/flash_mla_playbook/workloads_public.json \
  --arch-spec ~/local/my-arch-spec.json
```

Use `regime` (`decode_memory`, `prefill_compute`, `launch_bound`), `headroom_us`, `wave_efficiency`, and `suggested_num_splits` to rank targets before burning GPU or LLM budget.

## 2. Run a Campaign

```bash
./bin/kernel-agent-rsi campaign start \
  --config examples/flash_mla_playbook/optimize-config.slow-llm.json \
  --adapter-spec examples/maca_adapter/adapter-spec.json \
  --arch-spec ~/local/my-arch-spec.json \
  --max-submissions 40

# Zero-LLM parameter sweep over the #define knobs of parent_mla.cu
./bin/kernel-agent-rsi campaign sweep --parent root --wait \
  --params '{"KARSI_TILE_KV":["32","64","128"],"KARSI_BLOCK_THREADS":["128","256"],"KARSI_SPLIT_KV":["1","2","4","8"]}'

# Your coding agent writes the structural candidates
./bin/kernel-agent-rsi campaign run --agent codex --workspace ./work
```

`sweep-spec.json` is a `--tune-space` example for `kernel-agent-rsi autotune`; rename its keys to the parameters of your template.

Set the timeouts and context window for a slow self-hosted model as described in [docs/codex-bundle.md](../../docs/codex-bundle.md).

## 3. Dual-Track Escalation (Triton Ceiling → Native C++/MACA/HIP/CUDA)

When pure Triton stalls at low SOL, plateaus across >=3 submissions, or trails `torch.compile`:

1. Evaluate stagnation via `examples/_shared/karsi_native_cpp.py` (`detect_triton_stagnation`) and query KB card `karsi::generic.native-cpp.triton-ceiling-escalation`.
2. Switch the T0 lint policy to `allow_native_cpp_extension: true` (`examples/maca_adapter/policy-native-cpp-maca.json` or `examples/adapters/policy-native-cpp-{cuda,hip}.json`). Embedded C++/CUDA/HIP/MACA strings remain guarded by `KP09`, `KP15`, and `KP35`.
3. Build through `build_cached_inline` so SHA-256 `.so` caching, lowered IR exports (`.ptx`, `.amdgcn`, `.dlink-asm`), and register/spill/MMA/wait-distance diagnostics feed straight into `karsi-verify diag_ir_diff`.
4. For C600 (`xcore1500`) starter templates covering FlashMLA `656B`, DSA `64-lane`, Soft-FP8 GEMM/MoE, and single-wave Norm+GDN/MTP, start from `examples/maca_adapter/skeletons/` (both FlagTree-Triton and MACA C++ tracks).
