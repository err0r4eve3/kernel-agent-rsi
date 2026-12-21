---
id: flash-mla-etap-and-anti-cheat
title: FlashMLA-ETAP Scheduling and Three-Axis Anti-Cheat Audit
tags: [flashmla, mla, etap, scheduling, cuda-graph, anti-cheat, audit]
---

# FlashMLA-ETAP Scheduling & Three-Axis Anti-Cheat

## 1. Transpose-Aligned MLA Pipeline (ETAP)
- Reference: `FlashMLA-ETAP` (`arXiv:2506.01969`).
- Core bottleneck on small-batch / low-SM-head-count GPUs: naive GEMM/MMA layouts under-fill the M dimension and waste tensor-core compute on padding.
- Optimization hypothesis: transpose the attention compute tile so the **KV context length** aligns directly with the matrix instruction's M dimension, eliminating padding waste and improving numerical stability (lower online-softmax error).
- Apply only after verifying shape alignment and running two-sided numerical error-ratio checks (`cand_err / ctrl_err`).

## 2. On-Device Dynamic Work Scheduling & Graph Capture
- **Dynamic balancing** (ThunderMLA pattern): for variable-length decode batches causing SM tail imbalance, consider persistent CTA work queues rather than static one-block-per-head launches.
- **Launch-bound short kernels** (GraCE pattern): use a cost-benefit check before enabling CUDA/HIP graph capture; avoid graph capture overhead when dynamic shapes change frequently.

## 3. Three-Axis Verification Audit (KernelBench-Verified / KernelAudit)
- **Semantic Correctness**: verify against multi-distribution hidden inputs (not just a single Gaussian shape) and inspect `cand_err / ctrl_err` plus tail errors.
- **Implementation Integrity**: verify the kernel actually executes the target computation without shape hardcoding, zero-tensor shortcuts, or prohibited library calls.
- **Measurement Integrity**: lock clocks where supported, run isolated subprocess ABBA/BAAB pairing with real cold cache flushes, and verify binary `.text` identity.
