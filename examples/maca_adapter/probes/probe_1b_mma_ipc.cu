// Probe 1B: Measure single-AP 16x16x16 FP16 MMA instruction cycles.
// Compile with resource dump:
//   mxcc -x maca -O3 --offload-arch=xcore1500 -fgpu-rdc --dlink-asm \
//     -Xmaca-device-linker --verbose probe_1b_mma_ipc.cu -o probe_1b 2> probe_1b_res.log
#include <mc_runtime.h>
#include <cstdint>
#include <cstdio>

using f16x4_raw = uint32_t __attribute__((vector_size(8)));
using f32x4 = float __attribute__((vector_size(16)));

__global__ void probe_mma_ipc(f16x4_raw a, f16x4_raw b, float* out, uint64_t* cyc) {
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

int main() {
    float* d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    mcMalloc(&d_out, sizeof(float));
    mcMalloc(&d_cyc, sizeof(uint64_t));
    mcMemset(d_out, 0, sizeof(float));
    mcMemset(d_cyc, 0, sizeof(uint64_t));

    f16x4_raw a = {0, 0};
    f16x4_raw b = {0, 0};
    probe_mma_ipc<<<1, 64>>>(a, b, d_out, d_cyc);
    mcDeviceSynchronize();

    uint64_t h_cyc = 0;
    mcMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), mcMemcpyDeviceToHost);
    printf("{\"iters\": 1024, \"cycles\": %llu, \"cycles_per_mma\": %.3f}\n",
           static_cast<unsigned long long>(h_cyc),
           static_cast<double>(h_cyc) / 1024.0);
    mcFree(d_out);
    mcFree(d_cyc);
    return 0;
}
