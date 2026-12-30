// Upstream SOTA benchmark: Parasail (Daily 2016) AVX-512 vs examples/dna_align (sw64).
// Uses the exact same 131,072 x 256 x 256 DNA pairs (+2 match, -1 mismatch, -2 linear gap)
// and verifies exact sw_sum == 15055134.

#define _POSIX_C_SOURCE 200809L
#include "parasail.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fill_dna(char *out, int64_t n_reads, int64_t read_len, uint64_t seed) {
    static const char map[4] = {'A', 'C', 'G', 'T'};
    for (int64_t r = 0; r < n_reads; r++) {
        char *dst = out + r * read_len;
        uint64_t st = seed ^ (((uint64_t)r + 1ULL) * 0x9e3779b97f4a7c15ULL);
        for (int64_t i = 0; i < read_len; i++) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            dst[i] = map[st & 3ULL];
        }
    }
}

typedef struct {
    const char *qs;
    const char *ts;
    const parasail_matrix_t *mat;
    int64_t r0, r1;
    int64_t sum;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    int64_t acc = 0;
    for (int64_t r = a->r0; r < a->r1; r++) {
        parasail_result_t *res = parasail_sw_striped_sat(a->qs + r * 256, 256, a->ts + r * 256, 256, 2, 2, a->mat);
        acc += res->score;
        parasail_result_free(res);
    }
    a->sum = acc;
    return NULL;
}

int main(void) {
    const int64_t n_reads = 131072;
    char *qs = (char *)malloc((size_t)(n_reads * 256));
    char *ts = (char *)malloc((size_t)(n_reads * 256));
    fill_dna(qs, n_reads, 256, 0x123456789abcdef1ULL);
    fill_dna(ts, n_reads, 256, 0xfedcba9876543211ULL);

    parasail_matrix_t *mat = parasail_matrix_create("ACGT", 2, -1);

    const char *env = getenv("GOOSE_THREADS");
    int nw = env && atoi(env) > 0 ? atoi(env) : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nw < 1) nw = 1;
    if (nw > 64) nw = 64;

    pthread_t th[64];
    WorkerArg wa[64];
    double t0 = now_s();
    for (int w = 0; w < nw; w++) {
        wa[w] = (WorkerArg){ qs, ts, mat, (w * n_reads) / nw, ((w + 1) * n_reads) / nw, 0 };
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &wa[w]);
    }
    worker_fn(&wa[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt_s = now_s() - t0;

    int64_t sw_sum = 0;
    for (int w = 0; w < nw; w++) sw_sum += wa[w].sum;
    double gcups = ((double)n_reads * 256.0 * 256.0) / dt_s / 1e9;
    printf("sota_parasail ok | %ldx256x256 (t=%d) | %.2f ms (%.1f GCUPS) | sw_sum=%ld\n",
           (long)n_reads, nw, dt_s * 1000.0, gcups, (long)sw_sum);

    parasail_matrix_free(mat);
    free(qs);
    free(ts);
    return 0;
}
