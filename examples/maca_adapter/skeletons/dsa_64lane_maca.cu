// C600 Wave64 MACA C++ skeleton: DSA 64-lane sparse attention gather & indexer dot.
// Public CLI only (mxcc --offload-arch=xcore1500); zero confidential hardware constants.
// Demonstrates: uint64_t __ballot_sync, offset=32..1 shuffle, branchless -1 clamp + -inf mask,
// async128 gather, and 16x16x16bf16 MMA (no unverified direct FP8 MMA).
#include <mc_runtime.h>
#include <cstdint>

#define STOP_REORDERING() asm volatile("")

using bf16x4_raw = uint32_t __attribute__((vector_size(8)));
using f32x4 = float __attribute__((vector_size(16)));
using u32x4 = uint32_t __attribute__((vector_size(16)));

static constexpr uint64_t kWave64Mask = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ float wave64_max(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kWave64Mask, v, off));
    }
    return v;
}

__global__ __launch_bounds__(256)
void dsa_64lane_sparse_gather_skeleton(
    const uint32_t* __restrict__ q_bf16,
    const uint32_t* __restrict__ kv_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out,
    int topk,
    int head_d_vec4,
    float scale) {
    const int bh = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;

    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
    bf16x4_raw q_frag = {q_bf16[bh * 128 + lane_id], q_bf16[bh * 128 + (lane_id ^ 1)]};
    float row_max = -__builtin_inff();

    for (int i = wave_id; i < topk; i += 4) {
        int raw_idx = topk_indices[bh * topk + i];
        bool valid = raw_idx >= 0;
        uint64_t valid_bits = __ballot_sync(kWave64Mask, valid);
        if (valid_bits == 0ULL) {
            continue;
        }
        int safe_idx = valid ? raw_idx : 0;
        u32x4 kv_vec = __builtin_mxc_load_global_async128(
            reinterpret_cast<const u32x4*>(kv_bf16 + safe_idx * head_d_vec4 * 4 + (lane_id % head_d_vec4) * 4));
        STOP_REORDERING();
        __builtin_mxc_arrive_gvmcnt(0);
        STOP_REORDERING();

        bf16x4_raw k_frag = {kv_vec[0], kv_vec[1]};
        acc = __builtin_mxc_mma_16x16x16bf16(k_frag, q_frag, acc);
        float score = valid ? (acc[0] * scale) : -__builtin_inff();
        row_max = fmaxf(row_max, wave64_max(score));
    }

    if (lane_id == 0) {
        out[bh * 4 + wave_id] = (row_max > -__builtin_inff()) ? row_max : 0.0f;
    }
}
