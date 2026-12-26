---
id: direct-fragment-and-branchless-guard
title: Kernel Pattern — Direct Fragment Load, Branchless Clamp Guard & Cold Scheduling
backend: generic
tags: [direct-fragment, branchless, clamp, mask, compiler-serialization, cold-scheduling, flash_mla, dsa, sparse_attn, paged-kv]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not apply branchless clamp loads without -inf score masking or when index alignment breaks 128-bit coalescing."
---

# Direct Fragment Load, Branchless Clamp Guard & Cold Scheduling

Transfer checklist for GQA, FlashMLA decode/prefill, paged KV, and DSA sparse attention:

- **Direct register-fragment load**: When an operand satisfies 128-bit coalesced alignment and matches the MMA fragment layout (for example, `Q` or `V` across grouped query heads sharing one latent KV block), load straight from global memory into register fragments to skip the `Global -> Shared -> __syncthreads -> Register` round-trip. Keep only cross-thread shared operands in shared memory / LDS.
- **Branchless guard (address clamp + score mask)**: For sparse/tail indices containing invalid or sentinel values (e.g. DSA top-K `-1`), avoid `if (valid) load()` guards. Guarded loads frequently cause compiler backends to insert per-load wait barriers (serializing loads and sinking them out of prefetch windows). Clamp out-of-bounds indices to a safe in-bounds address, issue unconditional 128-bit loads, and apply `-inf` score masking before softmax. Always verify with irregular, out-of-bounds, and `NaN`-poisoned oracle checks.
- **Cold-call scheduling & index-independent prefetch**: When cold first-call latency counts, hoist reads that do not depend on sparse indices ahead of index-dependent loads, and cycle CTA launch order over ~1 MiB regions to smooth first-touch page misses. Always measure under the target protocol (cold vs warm): prefetch wins can disappear or reverse sign under warm timing.
- **Verify random-index fallback cost**: Any adjacent-token KV reuse path (2-token or 4-token pairing) must be tested on both contiguous and random indices; mismatch fallback overhead can reach 1.1x–1.75x when indices diverge.
