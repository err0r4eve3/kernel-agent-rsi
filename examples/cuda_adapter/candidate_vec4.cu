// Candidate: float4 vectorized loads/stores. Only the kernel and launcher; see harness.cu.
#include <cuda_runtime.h>
#include <stddef.h>

__global__ void axpby_vec4(const float4 *a, const float4 *b, float4 *out, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 va = a[i];
        float4 vb = b[i];
        float4 vc;
        vc.x = fmaf(va.x, 1.5f, vb.x * 0.75f);
        vc.y = fmaf(va.y, 1.5f, vb.y * 0.75f);
        vc.z = fmaf(va.z, 1.5f, vb.z * 0.75f);
        vc.w = fmaf(va.w, 1.5f, vb.w * 0.75f);
        out[i] = vc;
    }
}

__global__ void axpby_tail(const float *a, const float *b, float *out, size_t start, size_t n) {
    size_t i = start + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaf(a[i], 1.5f, b[i] * 0.75f);
}

void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream) {
    int threads = 256;
    size_t n4 = n / 4;
    if (n4 > 0) {
        int blocks = (int)((n4 + threads - 1) / threads);
        axpby_vec4<<<blocks, threads, 0, stream>>>((const float4 *)a, (const float4 *)b, (float4 *)out, n4);
    }
    size_t tail = n - n4 * 4;
    if (tail > 0) {
        axpby_tail<<<1, threads, 0, stream>>>(a, b, out, n4 * 4, n);
    }
}
