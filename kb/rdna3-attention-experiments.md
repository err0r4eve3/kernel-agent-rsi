---
id: rdna3-attention-experiments
title: RDNA3 attention — variable-length splits and masked merges
backend: triton
arch: [gfx1100]
wave_mode: wave32
card_type: technique-card
status: validated
stage: q2_refine
verified: 2026-12-28
sources: [docs/rdna3-flash-kernel-lessons.md]
tags: [attention, split-kv, sparse, decode, dsa_sparse_attention, mla_paged_decode, mla_decode_attention, muse_swa_qknorm_gated_decode]
derived_from: [dsa_sparse_attention, mla_paged_decode, mla_decode_attention, muse_swa_qknorm_gated_decode]
summary: Compare split occupancy against merge traffic, skew, and the lifetime of shared KV tiles.
boundary: "RX 7900 XTX development traces. Retune with the real length distribution and replay on fresh inputs."
---

# Split attention on gfx1100

- **dsa_sparse_attention**. For scattered valid entries in a mostly padded row, scan once and pack valid IDs. Compare direct split decode on tiny batches. For a bounded top-k, use one tile per split and skip empty tiles before Q loads. Write max = −inf and sum = 0 for inactive splits. Mask their partial output loads in the merge. Check fully empty rows against the operator contract separately.
- **mla_paged_decode**. Read the length distribution in advance for diagnosis. In one trace the median was 82 and the maximum 1223. An average-based split cap left a long serial tail. Try strided blocks per split with a parallel reduction of maxima, sums and weighted partials. Retain an online loop for rows longer than split count times tile width. Never synchronize to read lengths on the host inside the timed call.
- **mla_decode_attention**. Reusing a complete 512-wide KV tile across both dot products lost on all three tested short contexts. Keep a streamed, sliced implementation as a control. Check register usage before attributing the loss to spills.
- **muse_swa_qknorm_gated_decode**. Vectorizing a small split reduction can add more traffic than it saves. Compare against an optimized serial merge, include the one-token case and inspect bimodal launch times before selecting a winner.

Budget the partial buffer as batch × splits × heads × value width × accumulator bytes. At 32 splits, 16 heads and 512 FP32 values this is 1 MiB per row. Compare the whole call including the merge.

## Measured layout control

For paged decode with 16 heads, compare QKᵀ with (KQᵀ)ᵀ for **both** the 512-wide content term and 64-wide position term. Keep the score shape and PV multiply unchanged. With 64 keys per tile, 32 splits and a two-part 256-wide merge, this single edit lowered the compiled split kernel's HIP local allocation from 5636 to 1052 bytes per thread on a synthetic batch of 64. The same direction lost in short contiguous decode. Check resources on the actual launch. The adapter may report the maximum over unrelated cached binaries. Local bytes are not a dynamic spill count.
