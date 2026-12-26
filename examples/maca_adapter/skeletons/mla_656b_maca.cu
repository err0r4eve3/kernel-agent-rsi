// C600 Wave64 MACA C++ skeleton: FlashMLA 656B compressed KV page decode/prefill tile.
// Public CLI only (mxcc --offload-arch=xcore1500); zero confidential hardware constants.
// Demonstrates: uint64_t masks, offset=32 shuffle, async128 + STOP_REORDERING() + arrive_gvmcnt,
// compile-time unrolled double buffer, 16x16x16bf16 MMA with FP32 accum, 1-arg __launch_bounds__.
#include <mc_runtime.h>
#include <cstdint>

#define STOP_REORDERING() asm volatile("")

using bf16x4_raw = uint32_t __attribute__((vector_size(8)));
using f32x4 = float __attribute__((vector_size(16)));
using u32x4 = uint32_t __attribute__((vector_size(16)));

static constexpr uint64_t kWave64FullMask = 0xFFFFFFFFFFFFFFFFULL;
static constexpr int kTileKV = 16;
static constexpr int kPaddedDim = 68;  // 64 + 4 bank-conflict pad

__device__ __forceinline__ float wave64_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kWave64FullMask, v, off);
    }
    return v;
}

__global__ __launch_bounds__(256)
void mla_656b_async128_mma_skeleton(
    const uint32_t* __restrict__ q_bf16_packed,
    const uint32_t* __restrict__ kv_page_656b_packed,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    int num_pages) {
    // 2 * 16 * 68 * 4B = 8704 B (well inside 32 KiB 2-CTA budget within 64 KiB WSM ceiling).
    __shared__ uint32_t wsm_kv[2][kTileKV][kPaddedDim];
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;

    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
    bf16x4_raw q_frag = {q_bf16_packed[lane_id & 15], q_bf16_packed[(lane_id & 15) + 1]};

    u32x4 stage0_buf = {0u, 0u, 0u, 0u};
    u32x4 stage1_buf = {0u, 0u, 0u, 0u};

    if (num_pages > 0) {
        stage0_buf = __builtin_mxc_load_global_async128(
            reinterpret_cast<const u32x4*>(kv_page_656b_packed + tid * 4));
    }
    STOP_REORDERING();
    __builtin_mxc_arrive_gvmcnt(0);
    STOP_REORDERING();

    // Unrolled ping-pong using compile-time 0/1 literals (avoids KP29 mxcc register spill).
    for (int p = 0; p < num_pages; p += 2) {
        if (p + 1 < num_pages) {
            stage1_buf = __builtin_mxc_load_global_async128(
                reinterpret_cast<const u32x4*>(kv_page_656b_packed + (p + 1) * 1024 + tid * 4));
        }
        wsm_kv[0][tid & 15][tid >> 4] = stage0_buf[0];
        __syncthreads();
        bf16x4_raw k_frag0 = {wsm_kv[0][wave_id & 15][lane_id & 15], wsm_kv[0][wave_id & 15][(lane_id & 15) + 1]};
        acc = __builtin_mxc_mma_16x16x16bf16(k_frag0, q_frag, acc);

        STOP_REORDERING();
        __builtin_mxc_arrive_gvmcnt(0);
        STOP_REORDERING();

        if (p + 1 < num_pages) {
            if (p + 2 < num_pages) {
                stage0_buf = __builtin_mxc_load_global_async128(
                    reinterpret_cast<const u32x4*>(kv_page_656b_packed + (p + 2) * 1024 + tid * 4));
            }
            wsm_kv[1][tid & 15][tid >> 4] = stage1_buf[0];
            __syncthreads();
            bf16x4_raw k_frag1 = {wsm_kv[1][wave_id & 15][lane_id & 15], wsm_kv[1][wave_id & 15][(lane_id & 15) + 1]};
            acc = __builtin_mxc_mma_16x16x16bf16(k_frag1, q_frag, acc);
        }
    }

    float reduced = wave64_sum(acc[0] + acc[1] + acc[2] + acc[3]);
    if (lane_id == 0) {
        mid_out[blockIdx.x * 4 + wave_id] = reduced;
        mid_lse[blockIdx.x * 4 + wave_id] = (num_pages > 0) ? reduced : -__builtin_inff();
    }
}
