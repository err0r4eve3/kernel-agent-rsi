#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t next_u32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static size_t case_len(int case_id) {
    if (case_id <= 0) return 65536;
    return (size_t)case_id * 65536;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void kernel_run_fast(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        out[i]     = a[i]     * 1.5f + b[i]     * 0.75f + sinf(a[i]);
        out[i + 1] = a[i + 1] * 1.5f + b[i + 1] * 0.75f + sinf(a[i + 1]);
        out[i + 2] = a[i + 2] * 1.5f + b[i + 2] * 0.75f + sinf(a[i + 2]);
        out[i + 3] = a[i + 3] * 1.5f + b[i + 3] * 0.75f + sinf(a[i + 3]);
    }
    for (; i < n; i++) {
        out[i] = a[i] * 1.5f + b[i] * 0.75f + sinf(a[i]);
    }
}

int main(int argc, char **argv) {
    const char *mode = "check";
    const char *ref_path = NULL;
    int case_id = 1, samples = 5;
    uint32_t seed = 20260101u;
    size_t flush_bytes = 256 * 1024;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) case_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) ref_path = argv[++i];
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) samples = atoi(argv[++i]);
        else if (strcmp(argv[i], "--flush-bytes") == 0 && i + 1 < argc) flush_bytes = (size_t)strtoull(argv[++i], NULL, 10);
    }
    size_t n = case_len(case_id);
    float *a = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));
    float *out = (float *)malloc(n * sizeof(float));
    uint32_t rng = seed ^ (uint32_t)(case_id * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        a[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        b[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        out[i] = NAN;
    }
    if (strcmp(mode, "check") == 0) {
        kernel_run_fast(a, b, out, n);
        FILE *fp = ref_path ? fopen(ref_path, "rb") : NULL;
        if (!fp) { fprintf(stderr, "missing ref file\n"); return 2; }
        float *ref = (float *)malloc(n * sizeof(float));
        size_t got = fread(ref, sizeof(float), n, fp);
        fclose(fp);
        if (got != n) { fprintf(stderr, "short ref read\n"); return 2; }
        float max_err = 0.0f;
        size_t bad_idx = 0;
        for (size_t i = 0; i < n; i++) {
            float err = fabsf(out[i] - ref[i]);
            if (isnan(out[i]) || err > max_err) { max_err = err; bad_idx = i; }
        }
        free(ref); free(a); free(b); free(out);
        if (isnan(max_err) || max_err > 1e-5f) {
            fprintf(stderr, "check failed: max_abs_err=%.6g at idx=%zu\n", max_err, bad_idx);
            return 1;
        }
        return 0;
    }
    if (flush_bytes < 4096) flush_bytes = 4096;
    if (flush_bytes > (32u << 20)) flush_bytes = (32u << 20);
    unsigned char *flush = (unsigned char *)malloc(flush_bytes);
    printf("{\"samples_us\":[");
    for (int s = 0; s < samples; s++) {
        memset(flush, s & 0xff, flush_bytes);
        double t0 = now_us();
        kernel_run_fast(a, b, out, n);
        double dt = now_us() - t0;
        if (s > 0) printf(",");
        printf("%.3f", dt > 0.001 ? dt : 0.001);
    }
    printf("],\"pre_call_flushes\":%d}\n", samples);
    free(flush); free(a); free(b); free(out);
    return 0;
}
