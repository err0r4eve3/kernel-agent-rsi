---
id: software-pipelining-double-buffer
title: Asynchronous Software Pipelining & Double Buffering
backend: generic
tags: [pipeline, double-buffer, cp.async, latency, scoreboard, prefetch]
---
# Software Pipelining & Double Buffering

When profiler stalls are dominated by long scoreboard / memory latency:
- Overlap global-to-shared prefetch of tile `k+1` with compute on tile `k` using 2–3 ring-buffer stages.
- On NVIDIA Ampere/Hopper/Blackwell, prefer async copy instructions (`cp.async` or TMA bulk copy) to avoid routing data through registers.
- Always bound stage count against `max_shared_mem_per_cu_bytes` so extra buffers do not cause wave quantization regressions.
