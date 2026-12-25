// Probe 1C: Verified single-thread pointer-chasing latency probe across VL1 / L2C / HBM + WSM.
// Pass span bytes via argv[1] (e.g. 4096..32768 for 32 KiB VL1, 65536..2097152 for 2 MiB L2,
// >=4194304..536870912 for HBM) and optional step count via argv[2] (default 1048576 = 1<<20).
// Note: A 64-thread launch or short 4096-step chase (512 KiB footprint) masks L2/HBM capacity
// cliffs; always use 1-thread >=1M-step dependent chasing with endpoint verification.
// Compile: mxcc -x maca -O3 --offload-arch=xcore1500 probe_1c_mem_latency.cu -o probe_1c
#include <mc_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void probe_mem_latency(const uint32_t* __restrict__ chase,
                                  uint32_t steps,
                                  uint32_t* out_idx_g,
                                  uint32_t* out_idx_s,
                                  uint64_t* dt_g,
                                  uint64_t* dt_s) {
    __shared__ uint32_t s_chase[1024];
    for (uint32_t i = threadIdx.x; i < 1024u; i += blockDim.x) {
        s_chase[i] = (i + 32u) & 1023u;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t idx_g = 0;
        uint64_t t0 = __builtin_mxc_get_time();
        #pragma unroll 1
        for (uint32_t step = 0; step < steps; ++step) {
            idx_g = chase[idx_g];
        }
        uint64_t t1 = __builtin_mxc_get_time();

        uint32_t idx_s = 0;
        #pragma unroll 1
        for (uint32_t step = 0; step < steps; ++step) {
            idx_s = s_chase[idx_s];
        }
        uint64_t t2 = __builtin_mxc_get_time();

        *out_idx_g = idx_g;
        *out_idx_s = idx_s;
        *dt_g = t1 - t0;
        *dt_s = t2 - t1;
    }
}

int main(int argc, char** argv) {
    size_t span_bytes = (argc > 1) ? static_cast<size_t>(strtoull(argv[1], nullptr, 10)) : 4096u;
    if (span_bytes < 4096u) span_bytes = 4096u;
    uint32_t steps = (argc > 2) ? static_cast<uint32_t>(strtoull(argv[2], nullptr, 10)) : (1u << 20);
    if (steps < 65536u) steps = 65536u;

    size_t n = span_bytes / sizeof(uint32_t);
    constexpr size_t kStride = 32u;  // 128 B cache-line stride to defeat spatial prefetch
    std::vector<uint32_t> h_chase(n, 0);
    for (size_t i = 0; i < n; ++i) {
        h_chase[i] = static_cast<uint32_t>((i + kStride) % n);
    }
    const uint32_t expected_idx_g =
        static_cast<uint32_t>((static_cast<uint64_t>(steps) * kStride) % n);

    uint32_t* d_chase = nullptr;
    uint32_t* d_idx_g = nullptr;
    uint32_t* d_idx_s = nullptr;
    uint64_t* d_dt_g = nullptr;
    uint64_t* d_dt_s = nullptr;
    mcMalloc(&d_chase, span_bytes);
    mcMalloc(&d_idx_g, sizeof(uint32_t));
    mcMalloc(&d_idx_s, sizeof(uint32_t));
    mcMalloc(&d_dt_g, sizeof(uint64_t));
    mcMalloc(&d_dt_s, sizeof(uint64_t));
    mcMemcpy(d_chase, h_chase.data(), span_bytes, mcMemcpyHostToDevice);

    probe_mem_latency<<<1, 64>>>(d_chase, steps, d_idx_g, d_idx_s, d_dt_g, d_dt_s);
    mcDeviceSynchronize();

    uint32_t obs_g = 0;
    uint64_t h_g = 0, h_s = 0;
    mcMemcpy(&obs_g, d_idx_g, sizeof(uint32_t), mcMemcpyDeviceToHost);
    mcMemcpy(&h_g, d_dt_g, sizeof(uint64_t), mcMemcpyDeviceToHost);
    mcMemcpy(&h_s, d_dt_s, sizeof(uint64_t), mcMemcpyDeviceToHost);
    const bool verified = (obs_g == expected_idx_g);
    printf("{\"span_bytes\": %zu, \"steps\": %u, \"global_cycles_per_load\": %.3f, "
           "\"wsm_cycles_per_load\": %.3f, \"expected_index\": %u, \"observed_index\": %u, "
           "\"verified\": %s}\n",
           span_bytes,
           steps,
           static_cast<double>(h_g) / static_cast<double>(steps),
           static_cast<double>(h_s) / static_cast<double>(steps),
           expected_idx_g,
           obs_g,
           verified ? "true" : "false");

    mcFree(d_chase);
    mcFree(d_idx_g);
    mcFree(d_idx_s);
    mcFree(d_dt_g);
    mcFree(d_dt_s);
    return verified ? 0 : 1;
}
