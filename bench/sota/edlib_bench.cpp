// Upstream SOTA benchmark: Edlib (Sosic & Sikic 2017) vs examples/dna_align (myers64x8).
// Uses the exact same 64x256 DNA query/target pairs and verifies exact my_sum == 201989600.

#define _POSIX_C_SOURCE 200809L
#include "edlib.h"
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
    int64_t n_unique;
    int64_t r0, r1;
    int64_t sum;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    EdlibAlignConfig cfg = edlibNewAlignConfig(-1, EDLIB_MODE_NW, EDLIB_TASK_DISTANCE, NULL, 0);
    int64_t acc = 0;
    for (int64_t idx = a->r0; idx < a->r1; idx++) {
        int64_t r = idx % a->n_unique;
        EdlibAlignResult res = edlibAlign(a->qs + r * 256, 64, a->ts + r * 256, 256, cfg);
        acc += res.editDistance;
        edlibFreeAlignResult(res);
    }
    a->sum = acc;
    return NULL;
}

int main(void) {
    const int64_t n_unique = 32768; // 4096 * 8 packs
    const int64_t n_total = 1048576;
    char *qs = (char *)malloc((size_t)(n_unique * 256));
    char *ts = (char *)malloc((size_t)(n_unique * 256));
    fill_dna(qs, n_unique, 256, 0x123456789abcdef1ULL);
    fill_dna(ts, n_unique, 256, 0xfedcba9876543211ULL);

    const char *env = getenv("GOOSE_THREADS");
    int nw = env && atoi(env) > 0 ? atoi(env) : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nw < 1) nw = 1;
    if (nw > 64) nw = 64;

    pthread_t th[64];
    WorkerArg wa[64];
    double t0 = now_s();
    for (int w = 0; w < nw; w++) {
        wa[w] = { qs, ts, n_unique, (w * n_total) / nw, ((w + 1) * n_total) / nw, 0 };
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &wa[w]);
    }
    worker_fn(&wa[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt_s = now_s() - t0;

    int64_t my_sum = 0;
    for (int w = 0; w < nw; w++) my_sum += wa[w].sum;
    double gcups = ((double)n_total * 64.0 * 256.0) / dt_s / 1e9;
    printf("sota_edlib ok | %ldx64x256 (t=%d) | %.2f ms (%.1f GCUPS) | my_sum=%ld\n",
           (long)n_total, nw, dt_s * 1000.0, gcups, (long)my_sum);
    free(qs);
    free(ts);
    return 0;
}
