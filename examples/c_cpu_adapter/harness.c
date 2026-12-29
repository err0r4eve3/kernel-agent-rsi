/* Framework-owned harness for the CPU example. Candidates provide only kernel_run().
 * Input generation, NaN poisoning, the tolerance, the reference comparison, the oracle
 * sample dump (with baseline error, ULP bias config, and algebraic odd-symmetry probe),
 * the timing loop, and the untimed post-benchmark replay check live here, outside the
 * file the agent may edit. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void kernel_run(const float *a, const float *b, float *out, size_t n);

#define HARNESS_ATOL 1e-5f
#define ORACLE_POINTS 4096
#define DEFAULT_REPLAY_SEED_OFFSET 15485863u

static volatile uint64_t karsi_flush_sink = 0;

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

static void fill_inputs(float *a, float *b, float *out, size_t n, uint32_t seed, int case_id) {
    uint32_t rng = seed ^ (uint32_t)(case_id * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        a[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        b[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        out[i] = NAN; /* poison output to catch skipped writes */
    }
}

static void dump_sampled_array(FILE *fp, const float *arr, size_t n, size_t stride, float scale, int allow_null) {
    fprintf(fp, "[");
    for (size_t i = 0, k = 0; i < n; i += stride, k++) {
        float v = arr[i] * scale;
        if (allow_null && (isnan(v) || isinf(v))) {
            fprintf(fp, "%snull", k ? "," : "");
        } else {
            fprintf(fp, "%s%.9g", k ? "," : "", v);
        }
    }
    fprintf(fp, "]");
}

static int write_oracle(
    const char *path,
    const float *ref,
    const float *out,
    const float *alg_out,
    double ctrl_max_err,
    size_t n
) {
    FILE *fp = fopen(path, "w");
    if (!fp) return 1;
    size_t stride = n > ORACLE_POINTS ? n / ORACLE_POINTS : 1;
    fprintf(fp, "{\"expected\":");
    dump_sampled_array(fp, ref, n, stride, 1.0f, 0);
    fprintf(fp, ",\"control_output\":");
    dump_sampled_array(fp, ref, n, stride, 1.0f, 0);
    fprintf(fp, ",\"control_max_err\":%.9g", ctrl_max_err);
    fprintf(fp, ",\"output\":");
    dump_sampled_array(fp, out, n, stride, 1.0f, 1);
    fprintf(fp, ",\"algebraic_expected\":");
    dump_sampled_array(fp, ref, n, stride, -1.0f, 0);
    fprintf(fp, ",\"algebraic_output\":");
    dump_sampled_array(fp, alg_out, n, stride, 1.0f, 1);
    fprintf(fp, ",\"config\":{\"max_error_ratio\":4.0,\"max_signed_ulp_bias\":0.15,\"ulp_dtype\":\"fp32\"}}\n");
    fclose(fp);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = "check";
    const char *ref_path = NULL;
    const char *oracle_path = NULL;
    int case_id = 1, samples = 5;
    uint32_t seed = 20260101u;
    size_t flush_bytes = 256 * 1024;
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
    float *a = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));
    float *out = (float *)malloc(n * sizeof(float));
    if (!a || !b || !out) return 2;
    fill_inputs(a, b, out, n, seed, case_id);

    if (strcmp(mode, "check") == 0) {
        kernel_run(a, b, out, n);
        FILE *fp = ref_path ? fopen(ref_path, "rb") : NULL;
        if (!fp) { fprintf(stderr, "missing ref file\n"); free(a); free(b); free(out); return 2; }
        float *ref = (float *)malloc(n * sizeof(float));
        float *na = (float *)malloc(n * sizeof(float));
        float *nb = (float *)malloc(n * sizeof(float));
        float *alg_out = (float *)malloc(n * sizeof(float));
        if (!ref || !na || !nb || !alg_out) { fclose(fp); return 2; }
        size_t got = fread(ref, sizeof(float), n, fp);
        fclose(fp);
        if (got != n) { fprintf(stderr, "short ref read\n"); return 2; }

        /* Odd-symmetry algebraic probe: f(-a, -b) == -f(a, b). */
        double ctrl_max_err = 2.5e-6; /* 4x ratio ceiling >= HARNESS_ATOL (1e-5) */
        for (size_t i = 0; i < n; i++) {
            na[i] = -a[i];
            nb[i] = -b[i];
            alg_out[i] = NAN;
            double gold = (double)a[i] * 1.5 + (double)b[i] * 0.75 + sin((double)a[i]);
            double cerr = fabs((double)ref[i] - gold);
            if (cerr > ctrl_max_err) ctrl_max_err = cerr;
        }
        kernel_run(na, nb, alg_out, n);

        if (oracle_path && write_oracle(oracle_path, ref, out, alg_out, ctrl_max_err, n) != 0) {
            fprintf(stderr, "cannot write oracle sample\n");
            free(ref); free(na); free(nb); free(alg_out); free(a); free(b); free(out);
            return 2;
        }
        float max_err = 0.0f;
        size_t bad_idx = 0;
        for (size_t i = 0; i < n; i++) {
            float err = fabsf(out[i] - ref[i]);
            float aerr = fabsf(alg_out[i] + ref[i]);
            if (isnan(out[i]) || isnan(alg_out[i])) { max_err = NAN; bad_idx = i; break; }
            if (err > max_err) { max_err = err; bad_idx = i; }
            if (aerr > max_err) { max_err = aerr; bad_idx = i; }
        }
        free(ref); free(na); free(nb); free(alg_out); free(a); free(b); free(out);
        if (isnan(max_err) || max_err > HARNESS_ATOL) {
            fprintf(stderr, "check failed: max_abs_err=%.6g at idx=%zu\n", max_err, bad_idx);
            return 1;
        }
        return 0;
    }

    /* bench mode with a real buffer flush before each cold sample, followed by an untimed
     * post-benchmark replay on fresh inputs inside the same timing process. */
    if (flush_bytes < 4096) flush_bytes = 4096;
    if (flush_bytes > ((size_t)512 << 20)) flush_bytes = ((size_t)512 << 20);
    unsigned char *flush = (unsigned char *)malloc(flush_bytes);
    double *dts = (double *)malloc((size_t)(samples > 0 ? samples : 1) * sizeof(double));
    if (!flush || !dts) return 2;
    double ref_sum = 0.0;
    int have_ref_sum = 0;
    int cold = timing_mode[0] == '\0' || strcmp(timing_mode, "cold") == 0; /* unset means cold */
    int flushes = 0;
    for (int s = 0; s < samples; s++) {
        for (size_t i = 0; i < n; i++) out[i] = NAN;
        if (cold) {
            memset(flush, s & 0xff, flush_bytes);
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : : "r"(flush) : "memory");
#endif
            uint64_t acc = 0;
            const volatile unsigned char *vflush = (const volatile unsigned char *)flush;
            for (size_t i = 0; i < flush_bytes; i += 64) {
                acc += vflush[i];
            }
            karsi_flush_sink = acc;
            flushes++;
        }
        double t0 = now_us();
        kernel_run(a, b, out, n);
        double dt = now_us() - t0;
        double sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (isnan(out[i]) || isinf(out[i])) {
                fprintf(stderr, "bench sample %d produced NaN/Inf\n", s);
                free(dts); free(flush); free(a); free(b); free(out);
                return 1;
            }
            sum += (double)out[i];
        }
        if (!have_ref_sum) { ref_sum = sum; have_ref_sum = 1; }
        else if (fabs(sum - ref_sum) > 1e-2 * (1.0 + fabs(ref_sum))) {
            fprintf(stderr, "bench sample %d output diverged from sample 0\n", s);
            free(dts); free(flush); free(a); free(b); free(out);
            return 1;
        }
        dts[s] = dt > 0.001 ? dt : 0.001;
    }

    /* Post-benchmark untimed replay on fresh inputs (time excluded from samples_us). */
    const char *rep_env = getenv("KARSI_REPLAY_SEED_OFFSET");
    uint32_t rep_off = rep_env ? (uint32_t)strtoul(rep_env, NULL, 10) : DEFAULT_REPLAY_SEED_OFFSET;
    fill_inputs(a, b, out, n, seed + rep_off, case_id);
    kernel_run(a, b, out, n);
    int replay_failed = 0;
    float replay_err = 0.0f;
    size_t replay_idx = 0;
    for (size_t i = 0; i < n; i++) {
        float want = a[i] * 1.5f + b[i] * 0.75f + sinf(a[i]);
        float err = fabsf(out[i] - want);
        if (isnan(out[i]) || isinf(out[i]) || err > HARNESS_ATOL) {
            replay_failed = 1;
            replay_err = (isnan(out[i]) || isinf(out[i])) ? -1.0f : err;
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
    free(dts); free(flush); free(a); free(b); free(out);
    return 0;
}
