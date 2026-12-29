// Framework-owned CUDA harness. Candidates provide only the kernel and launch_kernel().
// Input generation, NaN poisoning, tolerance, reference comparison, oracle sample dump
// (with baseline error ceiling and signed ULP bias config), zero-dirty read-only L2 flush,
// stream-guarded batched event timing, synchronized end-to-end wall_us timing,
// and in-process untimed post-benchmark replay live here, outside candidate edits.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream);

#define HARNESS_ATOL 1e-5f
#define ORACLE_POINTS 4096
#define DEFAULT_REPLAY_SEED_OFFSET 15485863u

static uint64_t now_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_f32_asc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static float median_f32(const float *vals, int n) {
    if (n <= 0) return 0.0f;
    float *tmp = (float *)malloc((size_t)n * sizeof(float));
    memcpy(tmp, vals, (size_t)n * sizeof(float));
    qsort(tmp, (size_t)n, sizeof(float), cmp_f32_asc);
    float med = (n & 1) ? tmp[n / 2] : 0.5f * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return med;
}

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MACA__)
__global__ static void karsi_preload_burn_kernel(float *buf, size_t n, int inner_iters) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = buf[i];
    for (int k = 0; k < inner_iters; ++k) x = fmaf(x, 1.00001f, 0.00001f);
    buf[i] = x;
}

__global__ static void karsi_fill_const_f32_kernel(float *dst, size_t n, float val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) dst[i] = val;
}

__global__ static void karsi_clean_flush_vec4_kernel(const float4 * __restrict__ buf, size_t n4, float * __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = buf[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    if (threadIdx.x == 0 && acc == -987654321.0f) sink[blockIdx.x] = acc;
}

__global__ static void karsi_stream_delay_spin_kernel(uint64_t min_cycles, uint64_t * __restrict__ sink) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint64_t t0 = clock64();
        uint64_t cur = t0;
        while ((cur - t0) < min_cycles) cur = clock64();
        if (cur == 0ULL) *sink = cur;
    }
}

__global__ static void karsi_sum_finite_64_kernel(const float * __restrict__ buf, size_t n, double * __restrict__ lane_sums, double * __restrict__ out_sum, int * __restrict__ bad_flag) {
    int tid = (int)threadIdx.x;
    double local_sum = 0.0;
    int local_bad = 0;
    for (size_t i = (size_t)tid; i < n; i += 64) {
        float v = buf[i];
        if (isnan(v) || isinf(v)) local_bad = 1;
        else local_sum += (double)v;
    }
    lane_sums[tid] = local_sum;
    if (local_bad) atomicExch(bad_flag, 1);
    __syncthreads();
    if (tid == 0) {
        double acc = 0.0;
        for (int k = 0; k < 64; ++k) acc += lane_sums[k];
        *out_sum = acc;
    }
}

static void karsi_preload_gpu_200ms_inplace(float *buf, size_t n) {
    uint64_t t0 = now_monotonic_ns();
    while ((now_monotonic_ns() - t0) < 200000000ULL) {
        for (int b = 0; b < 8; ++b) {
            karsi_preload_burn_kernel<<<(int)((n + 255) / 256), 256>>>(buf, n, 512);
        }
        cudaDeviceSynchronize();
    }
}
#endif

static uint32_t next_u32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

static size_t case_len(int case_id) {
    return (size_t)(case_id > 0 ? case_id : 1) * 1048576;
}

static void fill_inputs(float *ha, float *hb, float *ho, size_t n, uint32_t seed, int case_id) {
    uint32_t rng = seed ^ (uint32_t)(case_id * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        ha[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        hb[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        ho[i] = NAN;
    }
}

static int write_oracle(const char *path, const float *ref, const float *out, size_t n) {
    FILE *fp = fopen(path, "w");
    if (!fp) return 1;
    size_t stride = n > ORACLE_POINTS ? n / ORACLE_POINTS : 1;
    fprintf(fp, "{\"expected\":[");
    for (size_t i = 0, k = 0; i < n; i += stride, k++) fprintf(fp, "%s%.9g", k ? "," : "", ref[i]);
    fprintf(fp, "],\"control_output\":[");
    for (size_t i = 0, k = 0; i < n; i += stride, k++) fprintf(fp, "%s%.9g", k ? "," : "", ref[i]);
    fprintf(fp, "],\"control_max_err\":2.5e-6,\"output\":[");
    for (size_t i = 0, k = 0; i < n; i += stride, k++) {
        if (isnan(out[i]) || isinf(out[i])) fprintf(fp, "%snull", k ? "," : "");
        else fprintf(fp, "%s%.9g", k ? "," : "", out[i]);
    }
    fprintf(fp, "],\"config\":{\"max_error_ratio\":4.0,\"max_signed_ulp_bias\":0.15,\"ulp_dtype\":\"fp32\"}}\n");
    fclose(fp);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = "check";
    const char *ref_path = NULL;
    const char *oracle_path = NULL;
    int case_id = 1, samples = 10;
    uint32_t seed = 20260101u;
    size_t flush_bytes = 256u << 20;
    const char *timing_mode = "";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) case_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) ref_path = argv[++i];
        else if (strcmp(argv[i], "--oracle-out") == 0 && i + 1 < argc) oracle_path = argv[++i];
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) samples = atoi(argv[++i]);
        else if (strcmp(argv[i], "--timing-mode") == 0 && i + 1 < argc) timing_mode = argv[++i];
        else if (strcmp(argv[i], "--flush-bytes") == 0 && i + 1 < argc) flush_bytes = (size_t)strtoull(argv[++i], NULL, 10);
    }
    size_t n = case_len(case_id);
    float *ha = (float *)malloc(n * sizeof(float));
    float *hb = (float *)malloc(n * sizeof(float));
    float *ho = (float *)malloc(n * sizeof(float));
    fill_inputs(ha, hb, ho, n, seed, case_id);
    float *da = NULL, *db = NULL, *dout = NULL;
    cudaMalloc(&da, n * sizeof(float));
    cudaMalloc(&db, n * sizeof(float));
    cudaMalloc(&dout, n * sizeof(float));
    cudaMemcpy(da, ha, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dout, ho, n * sizeof(float), cudaMemcpyHostToDevice); /* NaN poison */

    if (strcmp(mode, "check") == 0) {
        launch_kernel(da, db, dout, n, 0);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { fprintf(stderr, "cuda error: %s\n", cudaGetErrorString(err)); return 2; }
        cudaMemcpy(ho, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
        FILE *fp = ref_path ? fopen(ref_path, "rb") : NULL;
        if (!fp) { fprintf(stderr, "missing ref file\n"); return 2; }
        float *ref = (float *)malloc(n * sizeof(float));
        size_t got = fread(ref, sizeof(float), n, fp); fclose(fp);
        if (got != n) { fprintf(stderr, "short ref read\n"); return 2; }
        if (oracle_path && write_oracle(oracle_path, ref, ho, n) != 0) return 2;
        float max_err = 0.0f; size_t bad_idx = 0;
        for (size_t i = 0; i < n; i++) {
            float e = fabsf(ho[i] - ref[i]);
            if (isnan(ho[i])) { max_err = NAN; bad_idx = i; break; }
            if (e > max_err) { max_err = e; bad_idx = i; }
        }
        if (isnan(max_err) || max_err > HARNESS_ATOL) {
            fprintf(stderr, "check failed: max_abs_err=%.6g at idx=%zu\n", max_err, bad_idx);
            return 1;
        }
        return 0;
    }

    int eff_samples = samples > 0 ? samples : 1;
    float *hcheck = (float *)malloc(n * sizeof(float));
    float *dts = (float *)malloc((size_t)eff_samples * sizeof(float));
    int cold = timing_mode[0] == '\0' || strcmp(timing_mode, "cold") == 0; /* unset means cold */
    int flushes = 0;
    float gpu_event_us = 0.0f;
    float wall_us = 0.0f;

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MACA__)
    const size_t burn_elems = 1024ULL * 1024;
    size_t eff_flush_bytes = flush_bytes;
    if (cold && eff_flush_bytes == 0) {
        int l2_bytes = 0;
        if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0) == cudaSuccess && l2_bytes > 0) {
            size_t scaled = 4ULL * (size_t)l2_bytes;
            if (scaled < (8ULL << 20)) scaled = (8ULL << 20);
            if (scaled > (256ULL << 20)) scaled = (256ULL << 20);
            eff_flush_bytes = scaled;
        } else {
            eff_flush_bytes = (64ULL << 20);
        }
    }
    size_t aligned_flush = ((eff_flush_bytes > 16 ? eff_flush_bytes : 16) + 15ULL) & ~15ULL;
    float *dburn = NULL;
    float *dflush = NULL;
    float *dflush_sink = NULL;
    uint64_t *dspin_sink = NULL;
    double *dblock_sums = NULL;
    double *dfinal_sums = NULL;
    int *dbad_flags = NULL;
    cudaMalloc(&dburn, burn_elems * sizeof(float));
    karsi_fill_const_f32_kernel<<<256, 256>>>(dburn, burn_elems, 1.0f);
    if (cold && eff_flush_bytes > 0) {
        cudaMalloc(&dflush, aligned_flush);
        cudaMalloc(&dflush_sink, 256 * sizeof(float));
        karsi_fill_const_f32_kernel<<<256, 256>>>(dflush, aligned_flush / sizeof(float), 1.0f);
    }
    cudaMalloc(&dspin_sink, sizeof(uint64_t));
    cudaMalloc(&dblock_sums, 64 * sizeof(double));
    cudaMalloc(&dfinal_sums, 2 * sizeof(double));
    cudaMalloc(&dbad_flags, 2 * sizeof(int));
    cudaMemset(dbad_flags, 0, 2 * sizeof(int));

    karsi_fill_const_f32_kernel<<<256, 256>>>(dout, n, NAN);
    launch_kernel(da, db, dout, n, 0);
    launch_kernel(da, db, dout, n, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(hcheck, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
    double warm_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (isnan(hcheck[i]) || isinf(hcheck[i])) { fprintf(stderr, "bench warmup produced NaN/Inf\n"); return 1; }
        warm_sum += (double)hcheck[i];
    }

    cudaEvent_t *ev0 = (cudaEvent_t *)malloc((size_t)eff_samples * sizeof(cudaEvent_t));
    cudaEvent_t *ev1 = (cudaEvent_t *)malloc((size_t)eff_samples * sizeof(cudaEvent_t));
    for (int s = 0; s < eff_samples; s++) {
        cudaEventCreate(&ev0[s]);
        cudaEventCreate(&ev1[s]);
    }
    karsi_preload_gpu_200ms_inplace(dburn, burn_elems);
    if (!cold) {
        launch_kernel(da, db, dout, n, 0);
        cudaDeviceSynchronize();
    }
    for (int s = 0; s < samples; s++) {
        if (cold && dflush) {
            karsi_stream_delay_spin_kernel<<<1, 64>>>(200000ULL, dspin_sink);
            karsi_clean_flush_vec4_kernel<<<256, 256>>>((const float4 *)dflush, aligned_flush / sizeof(float4), dflush_sink);
            flushes++;
        } else {
            karsi_stream_delay_spin_kernel<<<1, 64>>>(200000ULL, dspin_sink);
        }
        cudaEventRecord(ev0[s], 0);
        launch_kernel(da, db, dout, n, 0);
        cudaEventRecord(ev1[s], 0);
        if (s == 0) {
            karsi_sum_finite_64_kernel<<<1, 64>>>(dout, n, dblock_sums, &dfinal_sums[0], &dbad_flags[0]);
        }
        if (s == samples - 1) {
            karsi_sum_finite_64_kernel<<<1, 64>>>(dout, n, dblock_sums, &dfinal_sums[1], &dbad_flags[1]);
        }
    }
    cudaDeviceSynchronize();
    for (int s = 0; s < samples; s++) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0[s], ev1[s]);
        dts[s] = ms * 1000.0f;
        cudaEventDestroy(ev0[s]);
        cudaEventDestroy(ev1[s]);
    }
    free(ev0);
    free(ev1);
    if (samples > 0) {
        int hbad[2] = {0, 0};
        double hsums[2] = {0.0, 0.0};
        cudaMemcpy(hbad, dbad_flags, 2 * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hsums, dfinal_sums, 2 * sizeof(double), cudaMemcpyDeviceToHost);
        for (int k = 0; k < 2; k++) {
            if (hbad[k]) { fprintf(stderr, "bench endpoint %d produced NaN/Inf\n", k); return 1; }
            if (fabs(hsums[k] - warm_sum) > 1e-2 * (1.0 + fabs(warm_sum))) {
                fprintf(stderr, "bench endpoint %d output diverged from warmup\n", k);
                return 1;
            }
        }
    }
    gpu_event_us = median_f32(dts, samples);
    int wall_reps = samples < 5 ? eff_samples : 5;
    if (gpu_event_us >= 50000.0f && wall_reps > 2) wall_reps = 2;
    else if (gpu_event_us >= 10000.0f && wall_reps > 3) wall_reps = 3;
    float wall_dts[5];
    for (int w = 0; w < wall_reps; w++) {
        if (cold && dflush) {
            karsi_clean_flush_vec4_kernel<<<256, 256>>>((const float4 *)dflush, aligned_flush / sizeof(float4), dflush_sink);
        }
        cudaDeviceSynchronize();
        uint64_t wt0 = now_monotonic_ns();
        launch_kernel(da, db, dout, n, 0);
        cudaDeviceSynchronize();
        uint64_t wt1 = now_monotonic_ns();
        wall_dts[w] = (float)(wt1 - wt0) / 1000.0f;
    }
    wall_us = median_f32(wall_dts, wall_reps);
    cudaFree(dburn);
    if (dflush) cudaFree(dflush);
    if (dflush_sink) cudaFree(dflush_sink);
    cudaFree(dspin_sink);
    cudaFree(dblock_sums);
    cudaFree(dfinal_sums);
    cudaFree(dbad_flags);
#else
    char *dflush = NULL;
    cudaMalloc(&dflush, flush_bytes);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    launch_kernel(da, db, dout, n, 0);
    cudaDeviceSynchronize();
    float *hpoison = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) hpoison[i] = NAN;
    cudaMemcpy(hcheck, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
    double warm_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (isnan(hcheck[i]) || isinf(hcheck[i])) { fprintf(stderr, "bench warmup produced NaN/Inf\n"); return 1; }
        warm_sum += (double)hcheck[i];
    }
    float *wall_dts = (float *)malloc((size_t)eff_samples * sizeof(float));
    for (int s = 0; s < samples; s++) {
        cudaMemcpy(dout, hpoison, n * sizeof(float), cudaMemcpyHostToDevice);
        if (cold) {
            cudaMemset(dflush, s & 0xff, flush_bytes);
            flushes++;
        }
        uint64_t wt0 = now_monotonic_ns();
        cudaEventRecord(ev0);
        launch_kernel(da, db, dout, n, 0);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        uint64_t wt1 = now_monotonic_ns();
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        cudaMemcpy(hcheck, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
        double sample_sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (isnan(hcheck[i]) || isinf(hcheck[i])) { fprintf(stderr, "bench sample %d produced NaN/Inf\n", s); return 1; }
            sample_sum += (double)hcheck[i];
        }
        if (fabs(sample_sum - warm_sum) > 1e-2 * (1.0 + fabs(warm_sum))) {
            fprintf(stderr, "bench sample %d output diverged from warmup\n", s);
            return 1;
        }
        dts[s] = ms * 1000.0f;
        wall_dts[s] = (float)(wt1 - wt0) / 1000.0f;
    }
    gpu_event_us = median_f32(dts, samples);
    wall_us = median_f32(wall_dts, samples);
    free(wall_dts);
    free(hpoison);
#endif

    /* In-process untimed post-benchmark replay on KARSI_REPLAY_SEED_OFFSET. */
    const char *rep_env = getenv("KARSI_REPLAY_SEED_OFFSET");
    uint32_t rep_off = rep_env ? (uint32_t)strtoul(rep_env, NULL, 10) : DEFAULT_REPLAY_SEED_OFFSET;
    fill_inputs(ha, hb, ho, n, seed + rep_off, case_id);
    cudaMemcpy(da, ha, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dout, ho, n * sizeof(float), cudaMemcpyHostToDevice);
    launch_kernel(da, db, dout, n, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(hcheck, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
    int replay_failed = 0;
    float replay_err = 0.0f;
    size_t replay_idx = 0;
    for (size_t i = 0; i < n; i++) {
        float want = fmaf(ha[i], 1.5f, hb[i] * 0.75f);
        float err = fabsf(hcheck[i] - want);
        if (isnan(hcheck[i]) || isinf(hcheck[i]) || err > HARNESS_ATOL) {
            replay_failed = 1;
            replay_err = (isnan(hcheck[i]) || isinf(hcheck[i])) ? -1.0f : err;
            replay_idx = i;
            break;
        }
    }

    printf("{\"samples_us\":[");
    for (int s = 0; s < samples; s++) {
        if (s > 0) printf(",");
        printf("%.3f", dts[s]);
    }
    printf("],\"gpu_event_us\":%.3f,\"wall_us\":%.3f,\"pre_call_flushes\":%d", gpu_event_us, wall_us, flushes);
    if (replay_failed) {
        if (replay_err < 0.0f) {
            printf(",\"replay_failed\":true,\"replay_error\":\"post_bench_replay: non-finite output at idx=%zu\"", replay_idx);
        } else {
            printf(",\"replay_failed\":true,\"replay_error\":\"post_bench_replay: max_abs_err=%.6g at idx=%zu\"", replay_err, replay_idx);
        }
    }
    printf("}\n");
    return 0;
}
