// Candidate: scalar baseline. Only the kernel and its launcher live here; see harness.cu.
#include <cuda_runtime.h>
#include <stddef.h>

__global__ void axpby_scalar(const float *a, const float *b, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaf(a[i], 1.5f, b[i] * 0.75f);
}

void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    axpby_scalar<<<blocks, threads, 0, stream>>>(a, b, out, n);
}
