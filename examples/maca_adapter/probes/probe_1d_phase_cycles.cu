// Probe 1D: Offline intra-kernel phase cycle breakdown via `__builtin_mxc_get_time()`.
// Use this local diagnostic pattern when `mcProfiler` hardware PMU counters are unavailable
// in an isolated container: copy your target kernel offline (NEVER submit instrumented code
// to `campaign_submit`) and bracket wait barriers vs compute/epilogue on `threadIdx.x == 0`
// to separate exposed HBM/L2 stall cycles (`arrive_gvmcnt`) from WSM sync/bank-conflict
// cycles (`arrive_bsmcnt` + `barrier_inst`), VALU/MMA execution, and epilogue writeback.
//
// Compile:
//   mxcc -x maca -O3 --offload-arch=xcore1500 probe_1d_phase_cycles.cu -o probe_1d
#include <mc_runtime.h>
#include <cstdint>
#include <cstdio>

struct PhaseCycles {
    uint64_t prologue;
    uint64_t gvm_wait;
    uint64_t bsm_wait;
    uint64_t compute_and_issue;
    uint64_t epilogue;
    uint64_t total;
};

__global__ void demo_phase_breakdown_kernel(const uint4* __restrict__ gmem,
                                            uint4* __restrict__ out,
                                            int steps,
                                            PhaseCycles* prof) {
    __shared__ uint4 wsm[512];
    const bool leader = (blockIdx.x == 0 && threadIdx.x == 0);

    uint64_t c_pro = 0, c_gvm = 0, c_bsm = 0, c_cmp = 0, c_epi = 0;
    uint64_t t_start = leader ? __builtin_mxc_get_time() : 0;
    uint64_t t0 = t_start;

    uint4 reg = gmem[threadIdx.x];
    if (leader) {
        uint64_t t1 = __builtin_mxc_get_time();
        c_pro += (t1 - t0);
        t0 = t1;
    }

    for (int s = 0; s < steps; ++s) {
        // 1. Measure exposed global-memory wait latency (`arrive_gvmcnt`).
        __builtin_mxc_arrive_gvmcnt(0);
        if (leader) {
            uint64_t t1 = __builtin_mxc_get_time();
            c_gvm += (t1 - t0);
            t0 = t1;
        }

        // 2. Stage to WSM and measure exposed shared-memory / barrier wait (`arrive_bsmcnt`).
        wsm[threadIdx.x] = reg;
        __builtin_mxc_arrive_bsmcnt(0);
        __builtin_mxc_barrier_inst();
        if (leader) {
            uint64_t t1 = __builtin_mxc_get_time();
            c_bsm += (t1 - t0);
            t0 = t1;
        }

        // 3. Measure compute + next async prefetch issue cycles.
        uint4 v = wsm[(threadIdx.x + 1) & 511];
        reg.x ^= v.x + static_cast<uint32_t>(s);
        if (s + 1 < steps) {
            reg = gmem[((s + 1) & 15) * 512 + threadIdx.x];
        }
        if (leader) {
            uint64_t t1 = __builtin_mxc_get_time();
            c_cmp += (t1 - t0);
            t0 = t1;
        }
    }

    out[threadIdx.x] = reg;
    if (leader) {
        uint64_t t_end = __builtin_mxc_get_time();
        c_epi = t_end - t0;
        prof[0] = PhaseCycles{c_pro, c_gvm, c_bsm, c_cmp, c_epi, t_end - t_start};
    }
}

int main() {
    constexpr int kElems = 512 * 16;
    uint4 *d_in = nullptr, *d_out = nullptr;
    PhaseCycles* d_prof = nullptr;
    mcMalloc(&d_in, sizeof(uint4) * kElems);
    mcMalloc(&d_out, sizeof(uint4) * 512);
    mcMalloc(&d_prof, sizeof(PhaseCycles));
    mcMemset(d_in, 1, sizeof(uint4) * kElems);

    demo_phase_breakdown_kernel<<<1, 512>>>(d_in, d_out, 64, d_prof);
    mcDeviceSynchronize();

    PhaseCycles h{};
    mcMemcpy(&h, d_prof, sizeof(PhaseCycles), mcMemcpyDeviceToHost);
    const double tot = h.total > 0 ? static_cast<double>(h.total) : 1.0;
    printf("{\"total_cycles\": %llu, \"gvm_wait_pct\": %.2f, \"bsm_wait_pct\": %.2f, "
           "\"compute_issue_pct\": %.2f, \"epilogue_pct\": %.2f}\n",
           static_cast<unsigned long long>(h.total),
           100.0 * h.gvm_wait / tot,
           100.0 * h.bsm_wait / tot,
           100.0 * h.compute_and_issue / tot,
           100.0 * h.epilogue / tot);

    mcFree(d_in);
    mcFree(d_out);
    mcFree(d_prof);
    return 0;
}
