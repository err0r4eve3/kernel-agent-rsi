---
id: hygon-c600-kb-host-bench-20261225
verified: 2026-12-25
sources:
  - hygon-c600-kb-host-bench-20261225
---
# Hygon 7490 + Dual C600-A Container Host and KB Retrieval Benchmark

- Container CPU/RAM limits: 255 SMT threads (2x Hygon C86-4G OPN 7490) are visible, but CFS enforces a 30-core quota (1131.6 GFLOP/s sustained AVX2 FP64 at 3.0 GHz) and 250 GiB memory limit; size build/search pools for 30 threads.
- NUMA placement: 8 NUMA nodes (0–3 socket 0, 4–7 socket 1), with GPU0 on node 0 and GPU1 on node 2. Pointer-chase latency from CPU 64 (node 4) is 113.9 ns local (node 4), 209.4 ns same-socket remote (node 5), and 338.2 ns cross-socket (node 0). Nodes 4+5 with first-touch and `MADV_HUGEPAGE` sustain 101.3 GB/s STREAM read and 94.0 GB/s triad.
- Storage hierarchy cliff: root `/` local NVMe overlay reaches 7083 MiB/s seq read, 4672 MiB/s seq write, and 120K 4K random R/W IOPS (266 us; SQLite 14.2K inserts/s, 57.1K FTS5 queries/s); `/shared` ext4 LVM drops to 646 MiB/s and 32.8K IOPS (976 us); NFS v3 home drops to 169 MiB/s and 903 random-read IOPS (17.7 ms). Keep `.karsi/` SQLite WAL, build dirs, and hot indexes on root `/`.
- Sustained GEMM, embedding, and exact retrieval: single C600-A `32768x768x3072` GEMM sustains 122.42 TFLOP/s BF16 (122.30 TFLOP/s FP16) at 1475 MHz / 44.25 C; BF16 MiniLM-class embedding at batch 64 reaches 1.12M tokens/s on 1 GPU and 2.22M tokens/s across 2 GPUs (~4330 512-token chunks/s); exact 1M x 768 Top-10 search peaks at query batch 16 on GPU (3.15B distances/s, 5.33 ms in FP16/BF16) and reaches 1.52B distances/s in INT8 (2.4x over FP32 634M/s) across 30 CPU threads on NUMA nodes 4+5.
