---
id: c600-xcore1500-day0
verified: 2026-12-24
sources:
  - c600-xcore1500-day0-20261224
---
# MetaX C600-A xcore1500 Day-0 Topology and MMA Probe

- Device topology: 32 xcore1500 APs, 64-lane wavefront, 2048 max threads/AP, 1024 max threads/block, 131072 registers/AP, 128 KiB shared memory (WSM) per AP and per block, 2 MiB L2 cache (128 B line), and 72 GiB HBM3e (2048-bit bus at 1.8 GHz, 1.6 GHz max core clock).
- Single-wave 1-accumulator MMA dependent-chain latency: BF16/FP16 `16x16x16` takes 8.391 cycles, INT8 `16x16x32` takes 8.387 cycles, software FP8 E4M3 takes 52.199 cycles, direct BF8 E5M2 takes 54.24 cycles, and direct FP8 E4M3 takes 61.25 cycles.
- Direct FP8 and BF8 builtins compile and match numerically on `xcore1500`, but direct FP8 is slower than software FP8->BF16 decode (`mctlass` reserves native direct FP8 routing for `xcore1600`). Prefer BF16, INT8, or software FP8 on `xcore1500`.
- Batched 1000-launch floor with `MACA_LAUNCH_MODE=1` averages 5.347 us (`mcEvent`) / 5.771 us (wall), whereas single-event measurements include substantial event overhead.
