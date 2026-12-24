// Probe 1B: Measure BOTH single-wave RAW MMA dependency latency AND full multi-wave / full-device
// 16x16x16 FP16 MMA throughput. Never derive device peak_gflops from a single-wave 1-accumulator
// chain (which underestimates multi-pipeline AP throughput by 4x on XCORE architectures).
//
// Compile with resource dump:
//   mxcc -x maca -O3 --offload-arch=xcore1500 -fgpu-rdc --dlink-asm \
//     -Xmaca-device-linker --verbose probe_1b_mma_ipc.cu -o probe_1b 2> probe_1b_res.log
#include <mc_runtime.h>
#include <cstdint>
#include <cstdio>

using f16x4_raw = uint32_t __attribute__((vector_size(8)));
using f32x4 = float __attribute__((vector_size(16)));

// 1. Single-wave, single-accumulator chain -> measures RAW dependency latency (cycles/MMA).
__global__ void probe_mma_dep_latency(f16x4_raw a, f16x4_raw b, float* out, uint64_t* cyc) {
    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
    __syncthreads();
    uint64_t t0 = __builtin_mxc_get_time();
    #pragma unroll 64
    for (int i = 0; i < 1024; ++i) {
        acc = __builtin_mxc_mma_16x16x16f16(b, a, acc);
    }
    uint64_t t1 = __builtin_mxc_get_time();
    if (threadIdx.x == 0) {
        out[0] = acc[0];
        cyc[0] = t1 - t0;
    }
}

// 2. Multi-wave (8 Wave64 = 512 threads), 4 independent accumulators per wave -> saturates all
// matrix pipelines in an AP and across all APs when launched with grid = num_aps * 4.
template <int Iters>
__global__ void probe_mma_peak_throughput(f16x4_raw a, f16x4_raw b, float* out, uint64_t* cyc) {
    f32x4 acc0 = {0.f, 0.f, 0.f, 0.f};
    f32x4 acc1 = {1.f, 0.f, 0.f, 0.f};
    f32x4 acc2 = {0.f, 1.f, 0.f, 0.f};
    f32x4 acc3 = {0.f, 0.f, 1.f, 0.f};
    __syncthreads();
    uint64_t t0 = __builtin_mxc_get_time();
    #pragma unroll 32
    for (int i = 0; i < Iters; ++i) {
        acc0 = __builtin_mxc_mma_16x16x16f16(b, a, acc0);
        acc1 = __builtin_mxc_mma_16x16x16f16(b, a, acc1);
        acc2 = __builtin_mxc_mma_16x16x16f16(b, a, acc2);
        acc3 = __builtin_mxc_mma_16x16x16f16(b, a, acc3);
    }
    __syncthreads();
    uint64_t t1 = __builtin_mxc_get_time();
    float sum = acc0[0] + acc1[0] + acc2[0] + acc3[0];
    if (sum == -12345.0f) {
        out[blockIdx.x] = sum;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cyc[0] = t1 - t0;
    }
}

int main() {
    mcDeviceProp_t prop{};
    mcGetDeviceProperties(&prop, 0);
    const int num_aps = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 32;

    float* d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    mcMalloc(&d_out, sizeof(float) * num_aps * 4);
    mcMalloc(&d_cyc, sizeof(uint64_t));
    mcMemset(d_out, 0, sizeof(float) * num_aps * 4);
    mcMemset(d_cyc, 0, sizeof(uint64_t));

    f16x4_raw a = {0, 0};
    f16x4_raw b = {0, 0};

    // Warm up DPM clock to steady boost state before timing.
    for (int w = 0; w < 32; ++w) {
        probe_mma_peak_throughput<2048><<<num_aps * 4, 512>>>(a, b, d_out, d_cyc);
    }
    mcDeviceSynchronize();

    probe_mma_dep_latency<<<1, 64>>>(a, b, d_out, d_cyc);
    mcDeviceSynchronize();
    uint64_t dep_cyc = 0;
    mcMemcpy(&dep_cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);

    // Single-AP 8-wave throughput (8 waves * 4 acc * 2048 iters = 65536 MMAs per AP).
    probe_mma_peak_throughput<2048><<<1, 512>>>(a, b, d_out, d_cyc);
    mcDeviceSynchronize();
    uint64_t ap_cyc = 0;
    mcMemcpy(&ap_cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);

    // Full-device event-timed sustained TFLOPS across all APs.
    constexpr int kBatches = 16;
    constexpr int kIters = 2048;
    const int blocks = num_aps * 4;
    const double flops_per_launch =
        static_cast<double>(blocks) * 8.0 /*waves*/ * 4.0 /*acc*/ * kIters * (2.0 * 16.0 * 16.0 * 16.0);

    mcEvent_t ev0, ev1;
    mcEventCreate(&ev0);
    mcEventCreate(&ev1);
    mcEventRecord(ev0, 0);
    for (int b_idx = 0; b_idx < kBatches; ++b_idx) {
        probe_mma_peak_throughput<kIters><<<blocks, 512>>>(a, b, d_out, d_cyc);
    }
    mcEventRecord(ev1, 0);
    mcEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    mcEventElapsedTime(&elapsed_ms, ev0, ev1);

    const double dep_cyc_per_mma = static_cast<double>(dep_cyc) / 1024.0;
    const double ap_eff_cyc_per_mma = static_cast<double>(ap_cyc) / (8.0 * 4.0 * kIters);
    const double sustained_tflops = (flops_per_launch * kBatches) / (elapsed_ms * 1.0e9);

    printf("{\"num_aps\": %d, \"single_wave_dep_cycles_per_mma\": %.3f, "
           "\"ap_8wave_effective_cycles_per_mma\": %.3f, "
           "\"sustained_fp16_tflops\": %.2f, \"sustained_peak_gflops\": %.0f}\n",
           num_aps, dep_cyc_per_mma, ap_eff_cyc_per_mma,
           sustained_tflops, sustained_tflops * 1000.0);

    mcEventDestroy(ev0);
    mcEventDestroy(ev1);
    mcFree(d_out);
    mcFree(d_cyc);
    return 0;
}
