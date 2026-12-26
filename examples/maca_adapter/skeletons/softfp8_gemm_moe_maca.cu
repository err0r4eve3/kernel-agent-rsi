// C600 Wave64 MACA C++ skeleton: Cooperative Soft-FP8 dequant + Persistent MoE GEMM tile.
// Public CLI only (mxcc --offload-arch=xcore1500); zero confidential hardware constants.
// Demonstrates: cooperative producer-side byte_perm + pk_fma_bf16 (0x7b807b80) into WSM,
// snop 0 hazard barrier, compile-time [0]/[1] double buffers, async128 + arrive_gvmcnt,
// __builtin_mxc_mma_16x16x16bf16, runtime prop.multiProcessorCount grid, 1-arg __launch_bounds__.
#include <mc_runtime.h>
#include <cstdint>

#define STOP_REORDERING() asm volatile("")

using bf16x4_raw = uint32_t __attribute__((vector_size(8)));
using f32x4 = float __attribute__((vector_size(16)));
using u32x4 = uint32_t __attribute__((vector_size(16)));

static constexpr int kTileM = 16;
static constexpr int kTileN = 16;
static constexpr int kWsmStride = 68;  // 64 + 4 bank-conflict pad

__device__ __forceinline__ uint32_t softfp8_pair_to_bf16(uint32_t packed_e4m3, uint32_t selector) {
    uint32_t bits = __builtin_mxc_byte_perm(packed_e4m3, 0u, selector);
    uint32_t scale_bias = 0x7b807b80u;
    return __builtin_mxc_pk_fma_bf16(bits, scale_bias, 0u);
}

__global__ __launch_bounds__(256)
void softfp8_persistent_moe_skeleton(
    const uint32_t* __restrict__ a_bf16_packed,
    const uint32_t* __restrict__ w_fp8_packed,
    const float* __restrict__ w_scale,
    float* __restrict__ out_fp32,
    int total_tiles,
    int k_steps,
    int num_aps) {
    // 2 * 16 * 68 * 4B = 8704 B inside 32 KiB 2-CTA budget (64 KiB WSM ceiling).
    __shared__ uint32_t wsm_w_bf16[2][kTileN][kWsmStride];
    const int tid = threadIdx.x;
    const int stride_grid = num_aps > 0 ? num_aps : gridDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += stride_grid) {
        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
        u32x4 w_raw0 = {0u, 0u, 0u, 0u};
        u32x4 w_raw1 = {0u, 0u, 0u, 0u};

        if (k_steps > 0) {
            w_raw0 = __builtin_mxc_load_global_async128(
                reinterpret_cast<const u32x4*>(w_fp8_packed + tile_id * 1024 + tid * 4));
        }
        STOP_REORDERING();
        __builtin_mxc_arrive_gvmcnt(0);
        STOP_REORDERING();

        for (int ks = 0; ks < k_steps; ks += 2) {
            if (ks + 1 < k_steps) {
                w_raw1 = __builtin_mxc_load_global_async128(
                    reinterpret_cast<const u32x4*>(w_fp8_packed + tile_id * 1024 + (ks + 1) * 1024 + tid * 4));
            }
            // Cooperative producer dequantization BEFORE WSM store (avoids consumer ALU amplification).
            uint32_t dq0 = softfp8_pair_to_bf16(w_raw0[0], 0x05010400u);
            wsm_w_bf16[0][tid & 15][tid >> 4] = dq0;
            asm volatile("snop 0");
            __syncthreads();

            bf16x4_raw a_frag = {a_bf16_packed[tid & 15], a_bf16_packed[(tid & 15) + 1]};
            bf16x4_raw w_frag0 = {wsm_w_bf16[0][tid & 15][0], wsm_w_bf16[0][tid & 15][1]};
            acc = __builtin_mxc_mma_16x16x16bf16(w_frag0, a_frag, acc);

            STOP_REORDERING();
            __builtin_mxc_arrive_gvmcnt(0);
            STOP_REORDERING();

            if (ks + 1 < k_steps) {
                uint32_t dq1 = softfp8_pair_to_bf16(w_raw1[0], 0x05010400u);
                wsm_w_bf16[1][tid & 15][tid >> 4] = dq1;
                asm volatile("snop 0");
                __syncthreads();
                bf16x4_raw w_frag1 = {wsm_w_bf16[1][tid & 15][0], wsm_w_bf16[1][tid & 15][1]};
                acc = __builtin_mxc_mma_16x16x16bf16(w_frag1, a_frag, acc);
            }
        }

        float sc = w_scale[tile_id];
        if (tid < kTileM) {
            out_fp32[tile_id * kTileM + tid] = acc[0] * sc;
        }
    }
}
