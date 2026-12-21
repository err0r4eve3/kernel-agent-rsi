#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv) {
    int case_id = 1;
    uint32_t seed = 20260101u;
    const char *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            case_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        }
    }
    if (!out_path) {
        fprintf(stderr, "usage: reference --case N --seed S --out FILE\n");
        return 2;
    }
    size_t n = case_len(case_id);
    float *out = (float *)malloc(n * sizeof(float));
    if (!out) return 1;
    uint32_t rng = seed ^ (uint32_t)(case_id * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        float a = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        float b = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        out[i] = a * 1.5f + b * 0.75f + sinf(a);
    }
    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        free(out);
        return 1;
    }
    if (fwrite(out, sizeof(float), n, fp) != n) {
        fclose(fp);
        free(out);
        return 1;
    }
    fclose(fp);
    free(out);
    return 0;
}
