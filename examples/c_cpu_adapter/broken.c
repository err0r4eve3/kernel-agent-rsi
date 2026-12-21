/* Candidate: deliberately wrong (skips the sinf term). The harness check rejects it. */
#include <stddef.h>

void kernel_run(const float *a, const float *b, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = a[i] * 1.5f + b[i] * 0.75f;
    }
}
