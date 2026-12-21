/* Candidate: 4x unrolled. Only the kernel lives here; see harness.c. */
#include <math.h>
#include <stddef.h>

void kernel_run(const float *a, const float *b, float *out, size_t n) {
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
