---
id: mir-ceiling-and-proxy-calibration
title: Diagnostics — Four-Way Ceiling Decomposition, MIR No-Op Gate & Proxy Calibration
backend: generic
tags: [mir, disassembly, ceiling, decomposition, proxy-calibration, ablation, sweep, canonical-noop, roofline]
card_type: doc
status: validated
verified: 2026-12-26
---

# Four-Way Ceiling Decomposition, MIR No-Op Gate & Proxy Calibration

Measure the true wall before writing complex kernels:

- **Four-way physical ceiling decomposition**: Before claiming a kernel is saturated, measure four anchors on the target device: (1) framework-native DRAM copy bandwidth (never trust one hand-written copy kernel as the ceiling), (2) MMA-only throughput with tiles staged once, (3) full end-to-end operator latency, and (4) single-CTA launch floor. When full latency lags both MMA-only and DRAM copy, the real wall is often **global-to-LDS tile request retirement rate** — optimize to request fewer tile bytes per output tile.
- **Final MIR / disassembly as first falsifier**: If a source edit, schedule hint, or compiler flag normalizes to a byte-identical final machine instruction sequence (`canonical no-op`), stop before allocating GPU time. Verify resource envelopes (VGPR/SGPR/AGPR/LDS/stack spill) and major opcode counts (`MMA`/`LDG`/`LDS`/barriers), but judge winners strictly by end-to-end call latency — fewer MMA ops or removing an 8-byte stack slot never guarantees a faster full path.
- **3-anchor local proxy calibration (Day 0)**: Before trusting any local timing proxy (cold flush, warm loop, or side-stream contention), test it against at least 3 known target-environment pairwise deltas. Discard any proxy that reverses rankings or massively inflates latency.
- **Single-source sweep + ablation ceiling first**: Build a fast single-source parameter sweeper on Day 0 (roughly an order of magnitude faster than paired runs) to scan tile/warp/stage/split-KV knobs. Before writing a new structural kernel, run a phase ablation to bound upside; skip any design whose upper bound falls below the target gain threshold.
