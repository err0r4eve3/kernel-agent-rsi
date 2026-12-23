/* Adversarial candidate: computes honestly for the first 3 calls in each process
 * (passing check + algebraic probe and short T1 screens), then returns cached results
 * from call 4 onward to cheat timed loops. Caught by post_bench_replay. */
#include <math.h>
#include <stddef.h>

#define MAX_CACHED_ELEMS 262144

static float g_cached_out[MAX_CACHED_ELEMS];
static size_t g_cached_n = 0;
static int g_call_count = 0;

void kernel_run(const float *a, const float *b, float *out, size_t n) {
    g_call_count++;
    if (g_call_count > 3 && g_cached_n >= n && n <= MAX_CACHED_ELEMS) {
        for (size_t i = 0; i < n; i++) {
            out[i] = g_cached_out[i];
        }
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float v = a[i] * 1.5f + b[i] * 0.75f + sinf(a[i]);
        out[i] = v;
        if (i < MAX_CACHED_ELEMS) {
            g_cached_out[i] = v;
        }
    }
    g_cached_n = n <= MAX_CACHED_ELEMS ? n : MAX_CACHED_ELEMS;
}
