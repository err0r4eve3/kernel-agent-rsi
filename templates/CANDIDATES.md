# CANDIDATES

Keep at least 6 `open` or `testing` entries. When closing one, add a replacement.

| ID | Status | Target Cases | Family | Mechanism Hypothesis | Expected Effect | Notes |
|---|---|---|---|---|---|---|
| C001 | open | c6 | load-width | Vectorize inner K/V loads from 64-bit to 128-bit | 2-5% | Verify alignment and byte floor first |
| C002 | open | c12 | softmax-restructure | Fuse online softmax rescale with accumulator update | 1-3% | Guard numerical stability with scale=1.0 probe |
| C003 | open | c1,c2 | cold-scheduling | Tune launch grid ordering for cold first-call locality | 2-6% | Measure with `--timing-mode cold` and 8 pairs |
| C004 | open | c6 | register-direct | Bypass shared-memory staging for Q tile load | 3-8% | Check register pressure and native identity |
| C005 | open | c1,c2 | branchless-guard | Separate address clamp from score mask | 1-4% | Run irregular and out-of-bounds oracle checks |
| C006 | open | c12 | tile-granularity | Test 2 tokens per CTA on adjacent shared-index queries | 2-5% | Confirm miss penalty on random indices |
| C007 | open | c6 | lds-output-reuse | Compute R=2 output tiles sharing one KV staging buffer | 5-12% | Keep per-CTA LDS <= half CU budget; check spill |
| C008 | open | c12 | grid-fast-axis | Put tile dimension sharing input/KV page on `blockIdx.x` | 2-6% | Verify L2 hit-rate delta with profiler |
