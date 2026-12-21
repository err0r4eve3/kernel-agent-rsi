# DeepSeek Flash (FlashMLA / DSA) Slow-LLM Optimization Playbook

This playbook configures `kernel-agent-rsi` so a **very slow self-hosted OpenAI-compatible LLM** (e.g. 5–15 tok/s behind vLLM/SGLang) gets maximum verified speedup per LLM call on FlashMLA / FlashAttention / DSA sparse attention kernels.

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

## 2. Run Turnkey Slow-LLM Autonomous Loop

```bash
./bin/kernel-agent-rsi optimize \
  --config examples/flash_mla_playbook/optimize-config.slow-llm.json \
  --proposer openai \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model your-self-hosted-model \
  --allow-no-api-key \
  --stream \
  --chunk-timeout 180s \
  --disable-thinking-on-repair \
  --response-format-json \
  --prefetch 1 \
  --batch-size 2 \
  --enable-crossover \
  --devices 0 \
  --arch-spec ~/local/my-arch-spec.json \
  --adapter-spec examples/maca_adapter/adapter-spec.json \
  --memory-root .karsi-memory \
  --kb-dir kb \
  --enable-auto-router
```

What this activates (v0.6–v0.9):
- **APC prefix caching**: static KB/rules prefix in `system`, cache-stable `Parent Source` (outline-focused when large) placed *before* the dynamic brief; tracks `prefix_cache_hit_pct`.
- **SSE sliding keepalive + adaptive thinking budget**: never drops slow multi-minute decodes; `--disable-thinking-on-repair` disables long reasoning traces on quick syntax/scale repair turns.
- **Non-blind repair**: delivers `ErrorWindow` (line-numbered hunks of the broken candidate), deduplicated compiler resource diff (`diag resource-diff`), and numerical failure classification (`diag numerical`).
- **Zero-LLM-turn local evolution**:
  - **IDW surrogate autotune** (`sweep-spec.json`) with static `threads * regs` + `smem` hardware pruning and T1→Top-K T2 promotion (no duplicate T2 re-run).
  - **Orthogonal diff crossover (`A ⊕ B`)**: automatically recombines non-overlapping winning edits from distinct mechanism families without calling the LLM.
  - **Multi-GPU device pool (`--devices 0,1`)**: runs grid/random T1 sweeps in parallel with strict 1-process-per-GPU isolation.
- **Per-case specialist portfolio + C11/C++17 router**: banks mixed-effects decode/prefill winners separately and emits `dispatch_router.h` (`karsi_select_variant` + `karsi_select_variant_name`).
- **Autonomous RSI loop**: periodically runs `dream -> gate (outside $HOME) -> apply` on L1 notes.
