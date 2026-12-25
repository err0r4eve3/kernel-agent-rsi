---
id: c600-xcore1500-probe-extension-20261225
verified: 2026-12-25
sources:
  - c600-xcore1500-probe-extension-20261225
---
# MetaX C600-A xcore1500 Memory Bandwidth, WSM, Occupancy, and Latency Curve

- Dual-GPU parity: GPU0 and GPU1 match in topology and differ by ~2% or less across baseline memory modes — pure read 981.1 / 958.9 GB/s, pure write 1047.0 / 1063.7 GB/s, custom 1 GiB copy traffic 822.1 / 821.2 GB/s, and `mcMemcpy` 801.7 / 806.8 GB/s.
- Pinned PCIe Gen5 x16 256 MiB transfers measure 29.1 / 24.8 GB/s H2D and 33.9 / 33.3 GB/s D2H; batched `MACA_LAUNCH_MODE=1` launch floor is 5.308 us on GPU0 and 4.781 us on GPU1 (versus 13.6–20.5 us single-event overhead).
- Dynamic WSM contiguous `uint4` bandwidth at 256 threads/block reaches 5.72–5.74 TB/s read and 3.32–3.39 TB/s write at 8–16 KiB (8 blocks/AP), dropping gently to 5.31–5.32 TB/s read and 3.19 TB/s write at 64 KiB (2 blocks/AP).
- Verified single-thread `1<<20`-step pointer-chase latency curve: 4–32 KiB (32 KiB VL1) is ~52.0 cycles/load, 64 KiB–1 MiB (L2 interior) is 183.8–208.5 cycles/load, 2 MiB (L2 capacity boundary) is 320.7–330.6 cycles/load, >= 4 MiB (4–512 MiB HBM3e) is 441.1–465.3 cycles/load, and WSM is 60.0 cycles/load.
- Empty kernels achieve full 2048-thread/AP occupancy across 64-, 128-, 256-, 512-, and 1024-thread blocks; real kernel occupancy cliffs come from `MTregisters` and WSM footprint rather than a block-size ceiling.
