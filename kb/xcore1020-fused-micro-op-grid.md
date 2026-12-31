---
id: karsi::maca.xcore1020.fused-micro-op-grid
title: N260 Launch Overhead — One Grid for Independent Micro-Operators (Uber-Kernel)
backend: maca
tags: [maca, xcore1020, n260, fusion, launch-overhead, rmsnorm, topk, ssm, conv1d, occupancy]
card_type: technique-card
status: measured_single
verified: 2026-12-30
arch: [xcore1020, n260]
when_guard: "backend == 'maca'"
wave_mode: wave64
summary: Fuse independent short kernels into one grid (3.40x measured), longest blocks first, at most 64 MTregisters.
when_narrow: Several short kernels run one after the other, none reads the output of another, and the launch floor is a large part of the total
boundary: "Measured for norm, top-k and SSM kernels on one N260. Operators that depend on each other still need a barrier."
---

# N260: one grid for independent micro-operators

- Several short kernels that do not depend on each other pay the launch floor (about 3.5 us on this card) and a stream drain each. **Fuse them into one grid** and select the operator by block index.
- Measured: SSM Conv1D, RMSNorm with Q8_1 output, TopK-512, QK-Norm and softcap in one grid of 256-thread blocks saved 4 launches and was 3.40x faster than the separate kernels (confirmed by a paired re-test).
- **Put the blocks that run longest first** in the grid. Short blocks then fill the end, and no single long block delays completion.
- **The widest operator sets the register count for all of them.** Keep the fused kernel at or below 64 MTregisters: at 58, 8 waves fit per PEU, which gives 2 blocks per CU at a time. Above that, occupancy falls for every operator in the grid.
