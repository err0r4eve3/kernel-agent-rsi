// Public educational starter kernel for FlashMLA-style decoding optimization.
// Uses standard CUDA syntax with tunable tile macros and KARSI region markers.
// Contains no proprietary hardware parameters, credentials, or harness I/O.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#ifndef KARSI_TILE_KV
#define KARSI_TILE_KV 64
#endif

#ifndef KARSI_BLOCK_THREADS
#define KARSI_BLOCK_THREADS 128
#endif

#ifndef KARSI_SPLIT_KV
#define KARSI_SPLIT_KV 4
#endif

// KARSI-EDITABLE-BEGIN
__global__ void flash_mla_decode_starter(
    const half* __restrict__ q_nope,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ out_accum,
    float* __restrict__ lse_accum,
    int seq_kv,
    int head_dim_qk,
    int head_dim_v,
    float scale) {
    const int head_idx = blockIdx.x;
    const int split_idx = blockIdx.y;
    const int tid = threadIdx.x;

    const int kv_per_split = (seq_kv + KARSI_SPLIT_KV - 1) / KARSI_SPLIT_KV;
    const int kv_start = split_idx * kv_per_split;
    const int kv_end = min(seq_kv, kv_start + kv_per_split);

    __shared__ float smem_scores[KARSI_TILE_KV];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc_v = 0.0f;

    const int q_base = head_idx * head_dim_qk;
    const int v_lane = tid < head_dim_v ? tid : -1;

    for (int tile_start = kv_start; tile_start < kv_end; tile_start += KARSI_TILE_KV) {
        const int tile_len = min(KARSI_TILE_KV, kv_end - tile_start);

        for (int t = tid; t < tile_len; t += blockDim.x) {
            const int kv_pos = tile_start + t;
            const half* k_ptr = k_cache + kv_pos * head_dim_qk;
            float dot = 0.0f;
            for (int d = 0; d < head_dim_qk; ++d) {
                dot += __half2float(q_nope[q_base + d]) * __half2float(k_ptr[d]);
            }
            smem_scores[t] = dot * scale;
        }
        __syncthreads();

        float tile_max = m_i;
        for (int t = 0; t < tile_len; ++t) {
            tile_max = fmaxf(tile_max, smem_scores[t]);
        }

        const float corr = expf(m_i - tile_max);
        l_i *= corr;
        acc_v *= corr;

        for (int t = 0; t < tile_len; ++t) {
            const float p = expf(smem_scores[t] - tile_max);
            l_i += p;
            if (v_lane >= 0) {
                const int kv_pos = tile_start + t;
                acc_v += p * __half2float(v_cache[kv_pos * head_dim_v + v_lane]);
            }
        }
        m_i = tile_max;
        __syncthreads();
    }

    const int split_offset = (head_idx * KARSI_SPLIT_KV + split_idx);
    if (v_lane >= 0 && l_i > 0.0f) {
        out_accum[split_offset * head_dim_v + v_lane] = acc_v / l_i;
    }
    if (tid == 0) {
        lse_accum[split_offset] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
    }
}
// KARSI-EDITABLE-END
