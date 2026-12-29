// Framework-owned CUDA harness. Candidates provide only the kernel and launch_kernel().
// Input generation, NaN poisoning, tolerance, reference comparison, oracle sample dump
// (with baseline error ceiling and signed ULP bias config), L2 flush, event timing,
// and in-process untimed post-benchmark replay live here, outside candidate edits.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream);

#define HARNESS_ATOL 1e-5f
#define ORACLE_POINTS 4096
#define DEFAULT_REPLAY_SEED_OFFSET 15485863u

#ifdef __CUDACC__
__global__ static void karsi_clean_flush_kernel(const float * __restrict__ buf, size_t n, float * __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = idx; i < n; i += stride) acc += buf[i];
    if (idx == 0 && acc == -123456789.0f) *sink = acc;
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

    char *dflush = NULL;
    cudaMalloc(&dflush, flush_bytes);
#ifdef __CUDACC__
    float *dflush_sink = NULL;
    cudaMalloc(&dflush_sink, sizeof(float));
    cudaMemset(dflush, 1, flush_bytes); /* initialize once outside timed loop for read-only eviction */
#endif
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    launch_kernel(da, db, dout, n, 0); /* warm-up launch outside timing */
    cudaDeviceSynchronize();
    float *hcheck = (float *)malloc(n * sizeof(float));
    float *hpoison = (float *)malloc(n * sizeof(float));
    float *dts = (float *)malloc((size_t)(samples > 0 ? samples : 1) * sizeof(float));
    for (size_t i = 0; i < n; i++) hpoison[i] = NAN;
    cudaMemcpy(hcheck, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
    double warm_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (isnan(hcheck[i]) || isinf(hcheck[i])) { fprintf(stderr, "bench warmup produced NaN/Inf\n"); return 1; }
        warm_sum += (double)hcheck[i];
    }
    int cold = timing_mode[0] == '\0' || strcmp(timing_mode, "cold") == 0; /* unset means cold */
    int flushes = 0;
    for (int s = 0; s < samples; s++) {
        cudaMemcpy(dout, hpoison, n * sizeof(float), cudaMemcpyHostToDevice); /* re-poison before every sample */
        if (cold) {
#ifdef __CUDACC__
            size_t f_elems = flush_bytes / sizeof(float);
            if (f_elems > 0) {
                karsi_clean_flush_kernel<<<256, 256, 0, 0>>>((const float *)dflush, f_elems, dflush_sink);
            }
#else
            cudaMemset(dflush, s & 0xff, flush_bytes);
#endif
            flushes++;
        }
        cudaEventRecord(ev0);
        launch_kernel(da, db, dout, n, 0);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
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
    }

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
    printf("],\"pre_call_flushes\":%d", flushes);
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
