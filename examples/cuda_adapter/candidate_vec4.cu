#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t next_u32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

static size_t case_len(int case_id) {
    return (size_t)(case_id > 0 ? case_id : 1) * 1048576;
}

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

int main(int argc, char **argv) {
    const char *mode = "check";
    const char *ref_path = NULL;
    int case_id = 1, samples = 10;
    uint32_t seed = 20260101u;
    size_t flush_bytes = 256u << 20;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) case_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) ref_path = argv[++i];
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) samples = atoi(argv[++i]);
        else if (strcmp(argv[i], "--flush-bytes") == 0 && i + 1 < argc) flush_bytes = (size_t)strtoull(argv[++i], NULL, 10);
    }
    size_t n = case_len(case_id);
    size_t n4 = n / 4;
    float *ha = (float *)malloc(n * sizeof(float));
    float *hb = (float *)malloc(n * sizeof(float));
    float *ho = (float *)malloc(n * sizeof(float));
    uint32_t rng = seed ^ (uint32_t)(case_id * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        ha[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        hb[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        ho[i] = NAN;
    }
    float4 *da = NULL, *db = NULL, *dout = NULL;
    cudaMalloc(&da, n * sizeof(float));
    cudaMalloc(&db, n * sizeof(float));
    cudaMalloc(&dout, n * sizeof(float));
    cudaMemcpy(da, ha, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dout, ho, n * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (int)((n4 + threads - 1) / threads);
    if (strcmp(mode, "check") == 0) {
        axpby_vec4<<<blocks, threads>>>(da, db, dout, n4);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { fprintf(stderr, "cuda error: %s\n", cudaGetErrorString(err)); return 2; }
        cudaMemcpy(ho, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
        FILE *fp = ref_path ? fopen(ref_path, "rb") : NULL;
        if (!fp) return 2;
        float *ref = (float *)malloc(n * sizeof(float));
        size_t got = fread(ref, sizeof(float), n, fp); fclose(fp);
        if (got != n) return 2;
        float max_err = 0.0f; size_t bad_idx = 0;
        for (size_t i = 0; i < n; i++) {
            float e = fabsf(ho[i] - ref[i]);
            if (isnan(ho[i]) || e > max_err) { max_err = e; bad_idx = i; }
        }
        if (isnan(max_err) || max_err > 1e-5f) {
            fprintf(stderr, "check failed: max_abs_err=%.6g at idx=%zu\n", max_err, bad_idx);
            return 1;
        }
        return 0;
    }

    char *dflush = NULL;
    cudaMalloc(&dflush, flush_bytes);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    printf("{\"samples_us\":[");
    for (int s = 0; s < samples; s++) {
        cudaMemset(dflush, s & 0xff, flush_bytes);
        cudaEventRecord(ev0);
        axpby_vec4<<<blocks, threads>>>(da, db, dout, n4);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (s > 0) printf(",");
        printf("%.3f", ms * 1000.0f);
    }
    printf("],\"pre_call_flushes\":%d}\n", samples);
    return 0;
}
