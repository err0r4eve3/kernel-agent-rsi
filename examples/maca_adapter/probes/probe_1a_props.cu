// Probe 1A: Query runtime MACA device topology, registers, WSM, L2, and clock.
// Compile: mxcc -x maca -O3 --offload-arch=xcore1500 probe_1a_props.cu -o probe_1a
// Output prints a sanitized JSON snippet you can paste into your local arch-spec.json.
#include <mc_runtime.h>
#include <cstdio>

int main() {
    mcDeviceProp_t p;
    mcError_t err = mcGetDeviceProperties(&p, 0);
    if (err != mcSuccess) {
        fprintf(stderr, "mcGetDeviceProperties failed: %s\n", mcGetErrorString(err));
        return 1;
    }
    printf("{\n");
    printf("  \"arch_name\": \"%s\",\n", p.name);
    printf("  \"num_aps\": %d,\n", p.multiProcessorCount);
    printf("  \"warp_size\": %d,\n", p.warpSize);
    printf("  \"max_threads_per_ap\": %d,\n", p.maxThreadsPerMultiProcessor);
    printf("  \"max_threads_per_block\": %d,\n", p.maxThreadsPerBlock);
    printf("  \"regs_per_ap\": %d,\n", p.regsPerMultiprocessor);
    printf("  \"regs_per_block\": %d,\n", p.regsPerBlock);
    printf("  \"wsm_bytes_per_ap\": %zu,\n", p.sharedMemPerMultiprocessor);
    printf("  \"l2_cache_bytes\": %d,\n", p.l2CacheSize);
    printf("  \"clock_khz\": %d\n", p.clockRate);
    printf("}\n");
    return 0;
}
