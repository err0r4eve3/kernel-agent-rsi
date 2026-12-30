# Multi-Vendor GPU Kernel Bugfix PR Corpus — Attribution, SPDX Licenses & Redaction Log

All records in `testdata/verifier_pr_corpus/` (`nvidia_pairs.jsonl`, `amd_pairs.jsonl`, `metax_pairs.jsonl`, indexed by `manifest.json`) were harvested via the GitHub REST API on 2026-12-30 exclusively from permissive-licensed open-source operator repositories. Every record retains its exact upstream repository slug, SPDX license identifier, merged PR or fix commit URL, parent (`buggy_commit`) and fixed (`fixed_commit`) 40-character Git SHAs, file path, unified diff hunk, and content-addressed SHA-256 digests (`before_sha256`, `after_sha256`).

## Upstream Repository & SPDX License Table

| Vendor | Backend | Upstream Repository | Verified SPDX License | Purpose in Corpus |
| --- | --- | --- | --- | --- |
| `nvidia` | `cuda` | `fla-org/flash-linear-attention` | `MIT` | Triton Gated DeltaNet / GLA / linear attention stride, mask, int64 offset & precision bugfix PRs |
| `nvidia` | `cuda` | `linkedin/Liger-Kernel` | `BSD-2-Clause` | Triton RMSNorm, RoPE, CrossEntropy, SwiGLU & fused linear non-contiguous stride / int64 overflow PRs |
| `nvidia` | `cuda` | `flashinfer-ai/flashinfer` | `Apache-2.0` | CUDA C++ / CuTe / Triton paged attention, MLA, RoPE, cascade & sampling kernel bugfix PRs |
| `nvidia` | `cuda` | `sgl-project/sglang` | `Apache-2.0` | `sgl-kernel` CUDA C++ & Triton MoE / attention / quantization kernel bugfix PRs |
| `nvidia` | `cuda` | `Dao-AILab/flash-attention` | `BSD-3-Clause` | CUDA C++ / Hopper & Triton FlashAttention boundary, stride, causal mask & split-KV bugfix PRs |
| `nvidia` | `cuda` | `ggml-org/llama.cpp` | `MIT` | `ggml-cuda` FlashAttention, MMQ & quantized matrix multiplication kernel bugfix PRs |
| `amd` | `rocm` | `ROCm/aiter` | `MIT` | AMD Instinct / RDNA HIP C++ & ROCm Triton MLA, MoE, GEMM, PagedAttention & Wave64 bugfix PRs |
| `amd` | `rocm` | `vllm-project/vllm` | `Apache-2.0` | `csrc/rocm` & `rocm_aiter_mla` AMD HIP / Triton kernel bugfix PRs |
| `amd` | `rocm` | `ROCm/flash-attention` | `BSD-3-Clause` | Composable Kernel & `flash_attn_triton_amd` ROCm kernel bugfix PRs |
| `metax` | `maca` | `flagos-ai/FlagGems` | `Apache-2.0` | FlagOS cross-vendor Triton operators & `_metax` runtime backend bugfix PRs |
| `metax` | `maca` | `tile-ai/tilelang-metax` | `MIT` | MetaX `mcTileLang` kernel template, codegen, layout & type-cast bugfix PRs |
| `metax` | `maca` | `MetaX-MACA/vLLM-metax` | `Apache-2.0` | MetaX MACA `csrc` & `vllm_metax` shared-memory, fence, MoE & attention kernel bugfix PRs/commits |
| `metax` | `maca` | `MetaX-MACA/mcoplib` | `Apache-2.0` | MetaX MACA native C++ MoE alignment, barrier sync, RMSNorm non-contiguous & fused MLA bugfix PRs/commits |

## Selection & Redaction Rules Applied

1. **Strict Bugfix Gate**: Excluded feature additions (`feat:`), performance-only tuning (`[Perf]`), reverts, formatting/lint chores, and build-system-only edits; retained only commits modifying actual GPU kernel sources (`@triton.jit`, `@T.prim_func`, `__global__` / `__device__` CUDA/HIP/MACA C++).
2. **Accurate Multi-Vendor Routing**: Commits inside shared multi-backend repositories (such as `tile-ai/tilelang-metax`, `flagos-ai/FlagGems`, and `ggml-org/llama.cpp`) explicitly targeting `[ROCm]` / `HIP` are attributed to `amd` (`rocm`), `[CUDA]` / `PTX` / `SM80+` to `nvidia` (`cuda`), and MACA / `_metax` / cross-vendor FlagOS-MetaX targets to `metax` (`maca`).
3. **Deterministic Path & Secret Redaction**: Any accidental developer home-directory paths or token-like strings inside upstream source comments were scrubbed prior to ingestion and verified with `karsi-verify leak-check` (`0` hits).
