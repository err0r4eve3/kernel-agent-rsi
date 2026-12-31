---
id: karsi::generic.triton.shape-router-binary-dedup
title: Shape Routers — Remove Equal Binaries, Route by Monotonic Limits
backend: triton
tags: [triton, router, dispatch, buckets, overfitting, exact-shape, num_stages, synthesis]
card_type: technique-card
status: measured_single
portable_scope: dsl_portable
dsl: [triton]
verified: 2026-12-24
summary: Drop specialists whose compiled code is equal, and route by one monotonic physical limit, never by a table of exact shapes.
when_narrow: Combining bucket specialists into one router, or a router with many exact-shape branches
boundary: "Applies to the choice between kernels by input shape. It says nothing about one kernel's own tiling."
---

# Shape routers: remove equal binaries and route by monotonic limits

- **Two configurations are one expert when they compile to the same code.** A parameter that the kernel does not use still changes the cache key: `num_stages` in a kernel without a pipelined loop, for example. Compare the compiled `.text` or `.hsaco`, and keep one configuration per distinct binary.
- **A table of exact shapes fits timing noise.** When neighbouring shapes alternate between two experts, the timings did not separate them. Route by one monotonic limit on a physical quantity (rows, `K`, bytes per block) and read it from `x.shape`.
- Measured on an RX 7900 XTX MoE GEMM: a 614-line router with an exact-shape table was 1-3% slower than a 40-line kernel with one merged `k = 0` path on 9 of 9 shapes with `M >= 129`.
- Avoid loops over `*args` in the dispatch path; they cost host time on every call and matter for kernels in the microsecond range.
- Check a router on shapes that the search did not time. A limit that holds only on the timed shapes is noise.
