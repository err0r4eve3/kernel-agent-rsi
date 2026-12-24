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

static int write_one_reference(int case_id, uint32_t seed, const char *out_path) {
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

int main(int argc, char **argv) {
    int case_id = 1;
    uint32_t seed = 20260101u;
    const char *out_path = NULL;
    const char *cases_csv = NULL;
    const char *inspect_csv = NULL;
    const char *ref_dir = NULL;
    const char *mode = "public";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            case_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--cases") == 0 && i + 1 < argc) {
            cases_csv = argv[++i];
        } else if (strcmp(argv[i], "--inspect-cases") == 0 && i + 1 < argc) {
            inspect_csv = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--ref-dir") == 0 && i + 1 < argc) {
            ref_dir = argv[++i];
        }
    }
    if (inspect_csv) {
        char *buf = strdup(inspect_csv);
        if (!buf) return 1;
        printf("{\"cases\":[");
        int first = 1;
        for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
            int cid = atoi(tok);
            size_t n = case_len(cid);
            printf("%s{\"case\":%d,\"axes\":{\"n\":%zu},\"tensors\":[{\"name\":\"a\",\"shape\":[%zu],\"dtype\":\"float32\",\"numel\":%zu}]}", first ? "" : ",", cid, n, n, n);
            first = 0;
        }
        printf("]}\n");
        free(buf);
        return 0;
    }
    if (cases_csv && ref_dir) {
        char *buf = strdup(cases_csv);
        if (!buf) return 1;
        char *tok = strtok(buf, ",");
        while (tok) {
            int cid = atoi(tok);
            uint32_t cseed = seed + (uint32_t)cid;
            char path[1024];
            snprintf(path, sizeof(path), "%s/ref_case_%d_%s_seed_%u.bin", ref_dir, cid, mode, cseed);
            if (write_one_reference(cid, cseed, path) != 0) {
                free(buf);
                return 1;
            }
            tok = strtok(NULL, ",");
        }
        free(buf);
        return 0;
    }
    if (!out_path) {
        fprintf(stderr, "usage: reference --case N --seed S --out FILE | --cases CSV --mode M --seed S --ref-dir DIR\n");
        return 2;
    }
    return write_one_reference(case_id, seed, out_path);
}
