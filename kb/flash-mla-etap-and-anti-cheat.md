---
id: flash-mla-etap-and-anti-cheat
title: FlashMLA-ETAP Scheduling and Three-Axis Anti-Cheat Audit
tags: [flashmla, mla, etap, scheduling, cuda-graph, anti-cheat, audit]
card_type: doc
status: validated
verified: 2026-12-26
---

# FlashMLA-ETAP Scheduling & Three-Axis Anti-Cheat

## 1. Transpose-Aligned MLA Pipeline (ETAP) — Hopper Asymmetric WGMMA Only
- Reference: `FlashMLA-ETAP` (`arXiv:2506.01969`).
- **Scope**: applicable to **asymmetric Hopper WGMMA (`M >= 64, N >= 8/16`)**, where small-batch / TP=8 decode (`16` query rows) under-fills the M dimension and wastes up to 75% of Tensor Core compute on padding. Transposing KV length into M eliminates padding waste and can reduce online-softmax error.
- **MACA / Symmetric 16×16 MMA Exclusion**: **disable ETAP transpose on MACA**. `__builtin_mxc_mma_16x16x16*` is symmetric (`M = N = 16`); TP=8 (`16` query rows) already has zero padding in standard non-transposed layout, and TP=16 (`8` rows) pads identically before and after transpose. Transposing on MACA only adds cross-wavefront Softmax reduction and 16–32 KiB WSM transpose buffers against the WSM ceiling. Keep standard non-transposed layout with `__builtin_mxc_load_shared_trans_*` and `cand_err / ctrl_err` checks.

## 2. On-Device Dynamic Work Scheduling & Graph Capture
- **Dynamic balancing** (ThunderMLA pattern): for variable-length decode batches causing SM tail imbalance, consider persistent CTA work queues rather than static one-block-per-head launches.
- **Launch-bound short kernels** (GraCE pattern): use a cost-benefit check before enabling CUDA/HIP graph capture; avoid graph capture overhead when dynamic shapes change frequently.

## 3. Three-Axis Verification Audit (KernelBench-Verified / KernelAudit)
- **Semantic Correctness**: verify against multi-distribution hidden inputs (not just a single Gaussian shape) and inspect `cand_err / ctrl_err` plus tail errors.
- **Implementation Integrity**: verify the kernel actually executes the target computation without shape hardcoding, zero-tensor shortcuts, or prohibited library calls.
- **Measurement Integrity**: lock clocks where supported, run isolated subprocess ABBA/BAAB pairing with real cold cache flushes, and verify binary `.text` identity.
