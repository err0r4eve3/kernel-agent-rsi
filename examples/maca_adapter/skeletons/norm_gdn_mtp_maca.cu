// C600 Wave64 MACA C++ skeleton: Single-wave RMSNorm + in-register k-last GDN/MTP recurrence.
// Public CLI only (mxcc --offload-arch=xcore1500); zero confidential hardware constants.
// Zero shared memory (0 B WSM), zero __syncthreads(), uint64_t masks, offset=32..1 butterfly shuffle,
// 1-arg __launch_bounds__(64).
#include <mc_runtime.h>
#include <cstdint>
#include <math.h>

static constexpr uint64_t kWave64Mask = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kWave64Mask, v, off);
    }
    return v;
}

__global__ __launch_bounds__(64)
void singlewave_norm_gdn_mtp_skeleton(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ norm_w,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    float* __restrict__ out,
    int t_steps,
    int k_dim,
    int v_dim,
    float eps) {
    const int bh = blockIdx.x;
    const int v_row = blockIdx.y;
    const int lane = threadIdx.x & 63;

    // 2 elements per lane cover K=128 in one 64-lane wavefront with 0 B WSM.
    const int k0 = lane;
    const int k1 = lane + 64;
    const int row_off = (bh * v_dim + v_row) * k_dim;
    float s0 = (k0 < k_dim) ? state_in[row_off + k0] : 0.0f;
    float s1 = (k1 < k_dim) ? state_in[row_off + k1] : 0.0f;
    const float w0 = (k0 < k_dim) ? norm_w[k0] : 1.0f;
    const float w1 = (k1 < k_dim) ? norm_w[k1] : 1.0f;

    for (int t = 0; t < t_steps; ++t) {
        const int tok_k = (bh * t_steps + t) * k_dim;
        float q0 = (k0 < k_dim) ? q_in[tok_k + k0] : 0.0f;
        float q1 = (k1 < k_dim) ? q_in[tok_k + k1] : 0.0f;
        float k0v = (k0 < k_dim) ? k_in[tok_k + k0] : 0.0f;
        float k1v = (k1 < k_dim) ? k_in[tok_k + k1] : 0.0f;

        float q_rrms = rsqrtf(wave64_reduce_sum(q0 * q0 + q1 * q1) / float(k_dim) + eps);
        float k_rrms = rsqrtf(wave64_reduce_sum(k0v * k0v + k1v * k1v) / float(k_dim) + eps);
        q0 = q0 * q_rrms * w0;
        q1 = q1 * q_rrms * w1;
        k0v = k0v * k_rrms * w0;
        k1v = k1v * k_rrms * w1;

        const float decay = expf(g_in[bh * t_steps + t]);
        const float beta = beta_in[bh * t_steps + t];
        s0 *= decay;
        s1 *= decay;
        const float old_v = wave64_reduce_sum(s0 * k0v + s1 * k1v);
        const float delta = (v_in[(bh * t_steps + t) * v_dim + v_row] - old_v) * beta;
        s0 += delta * k0v;
        s1 += delta * k1v;
        const float o = wave64_reduce_sum(s0 * q0 + s1 * q1);
        if (lane == 0) {
            out[(bh * t_steps + t) * v_dim + v_row] = o;
        }
    }

    if (k0 < k_dim) {
        state_out[row_off + k0] = s0;
    }
    if (k1 < k_dim) {
        state_out[row_off + k1] = s1;
    }
}
