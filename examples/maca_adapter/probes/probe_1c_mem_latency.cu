// Probe 1C: Pointer-chasing latency probe for WSM vs VL1 / L2C / HBM.
// Pass span bytes via argv[1] (e.g. 16384 for VL1, 2097152 for L2, 268435456 for HBM).
// Compile: mxcc -x maca -O3 --offload-arch=xcore1500 probe_1c_mem_latency.cu -o probe_1c
#include <mc_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void probe_mem_latency(const uint32_t* __restrict__ chase, uint32_t* sink, uint64_t* dt_g, uint64_t* dt_s) {
    __shared__ uint32_t s_chase[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_chase[i] = chase[i] & 4095u;
    }
    __syncthreads();
    uint32_t idx_g = 0, idx_s = 0;
    uint64_t t0 = __builtin_mxc_get_time();
    #pragma unroll 1
    for (int step = 0; step < 4096; ++step) {
        idx_g = chase[idx_g];
    }
    uint64_t t1 = __builtin_mxc_get_time();
    #pragma unroll 1
    for (int step = 0; step < 4096; ++step) {
        idx_s = s_chase[idx_s];
    }
    uint64_t t2 = __builtin_mxc_get_time();
    if (threadIdx.x == 0) {
        *sink = idx_g ^ idx_s;
        *dt_g = t1 - t0;
        *dt_s = t2 - t1;
    }
}

int main(int argc, char** argv) {
    size_t span_bytes = (argc > 1) ? static_cast<size_t>(strtoull(argv[1], nullptr, 10)) : (16u * 1024u);
    if (span_bytes < 16384u) span_bytes = 16384u;
    size_t n = span_bytes / sizeof(uint32_t);
    constexpr size_t kStride = 32;  // 128 B stride to defeat spatial prefetch
    std::vector<uint32_t> h_chase(n, 0);
    for (size_t i = 0; i < n; ++i) {
        h_chase[i] = static_cast<uint32_t>((i + kStride) % n);
    }

    uint32_t* d_chase = nullptr;
    uint32_t* d_sink = nullptr;
    uint64_t* d_dt_g = nullptr;
    uint64_t* d_dt_s = nullptr;
    mcMalloc(&d_chase, span_bytes);
    mcMalloc(&d_sink, sizeof(uint32_t));
    mcMalloc(&d_dt_g, sizeof(uint64_t));
    mcMalloc(&d_dt_s, sizeof(uint64_t));
    mcMemcpy(d_chase, h_chase.data(), span_bytes, mcMemcpyHostToDevice);

    probe_mem_latency<<<1, 64>>>(d_chase, d_sink, d_dt_g, d_dt_s);
    mcDeviceSynchronize();

    uint64_t h_g = 0, h_s = 0;
    mcMemcpy(&h_g, d_dt_g, sizeof(uint64_t), mcMemcpyDeviceToHost);
    mcMemcpy(&h_s, d_dt_s, sizeof(uint64_t), mcMemcpyDeviceToHost);
    printf("{\"span_bytes\": %zu, \"global_cycles_per_load\": %.2f, \"wsm_cycles_per_load\": %.2f}\n",
           span_bytes, static_cast<double>(h_g) / 4096.0, static_cast<double>(h_s) / 4096.0);

    mcFree(d_chase);
    mcFree(d_sink);
    mcFree(d_dt_g);
    mcFree(d_dt_s);
    return 0;
}
