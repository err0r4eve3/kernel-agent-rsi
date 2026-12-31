---
id: rdna3-native-hip-wmma-and-compile
title: RDNA3 native HIP load_inline arch pinning and packed BF16 WMMA intrinsic
backend: rocm
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured
stage: q2_refine
verified: 2026-12-28
sources: [docs/rdna3-flash-kernel-lessons.md]
tags: [hip, load_inline, wmma, bf16, compile-time, pytorch_rocm_arch, uint2, gfx1100, muse_swa_qknorm_gated_decode]
derived_from: [muse_swa_qknorm_gated_decode]
summary: Pin PYTORCH_ROCM_ARCH=gfx1100 for PyTorch HIP load_inline builds (cuts ~101s multi-arch compile to 18.0-18.4s) and use __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 with uint2 packed bf16x4 registers over scalar FMA loops.
boundary: "RX 7900 XTX (gfx1100, ROCm 7.2, PyTorch 2.9.1). Pin PYTORCH_ROCM_ARCH to the exact local target only; never cross-ship single-arch binaries. Native HIP WMMA still trailed Triton (0.615x geomean) on small memory-bound GQA decode."
---

# Native HIP `load_inline` compilation & BF16 WMMA on `gfx1100`

Measured on `winHome` RX 7900 XTX (`gfx1100`, ROCm 7.2, PyTorch 2.9.1, `track2-native-hip-exp`, 4-round cold ABBA):

- **Pin `PYTORCH_ROCM_ARCH=gfx1100`**: Default PyTorch `load_inline` builds target 4 AMD architectures and stall for `~101s` per compile (easily tripping `compile_timeout_sec`). Setting `PYTORCH_ROCM_ARCH=gfx1100` cuts compile wall time to `18.0–18.4s` (`result_v2.json`: `18,356 ms`; `result_v3.json`: `18,018 ms`).
- **Use packed BF16 WMMA intrinsic over scalar FMA loops**: Calling `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` with packed `uint2` (`bf16x4`) register fragments drops decode latency on wider shapes compared to scalar FMA loops (`shape 4`: `178.93 us -> 137.16 us`, `151` VGPRs, `0` spills), lifting native HIP from `0.582x` (`v1`) to `0.615x` (`v3`) relative to the Triton champion (`31.44x` vs eager `reference.py`).
- **Do-no-harm ceiling note**: On small memory-bound grouped decode, Triton already compiles to compact WMMA kernels without C++ wrapper overhead, so escalate to native HIP only after Triton hits a documented compiler ceiling or persistent spill.
