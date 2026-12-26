---
id: zoo-compressed-sparse-attention-v4
title: Kernel Zoo — Compressed/Hybrid Attention (CSA/HCA/Linear) & Static Graph Metadata
backend: generic
tags: [flash_mla, csa, hca, dsa, mhc, fp4, kv-cache, graph-capture, ragged-metadata, deepseek-v4, linear-attention, engram]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not reuse fixed sparse block tables when ragged sequence metadata shifts across batches or graph capture."
---

# Kernel Zoo: Compressed/Hybrid Attention (CSA/HCA/Linear) & Static Graph Metadata

- **CSA / HCA interleaved compressed attention**: Next-gen long-context MLA architectures alternate Compressed Sparse Attention (e.g. 4:1 learned token compression + FP4 indexer) and Heavy Compressed Attention (e.g. 128:1 compression + recent uncompressed sliding window + sink logits) with FP4 KV cache and Single-Pass mHC residual connections. Fuse compression, quantization, and KV-cache writes to minimize extra HBM passes.
- **Static metadata for graph capture**: Dynamically rebuilding ragged sparse metadata or re-casting projection weights per decode step breaks CUDA/HIP/MACA graph capture. Pre-allocate static metadata buffers and cache target-dtype projection weights so capture remains intact.
- **Linear/hybrid attention prefix-cache constraint**: In 3:1 linear-plus-full hybrid models (e.g. Gated DeltaNet / KDA), recurrent fixed-size state matrices update in-place and cannot rewind token-by-token; prefix reuse requires block-level state snapshots rather than KV-page slicing.
- **Deterministic lookup tables (Engram / PLE)**: Token-hash conditional memory / N-gram tables that depend only on token IDs (not hidden states) can reside in pinned host DRAM with async PCIe prefetch instead of consuming HBM capacity.
