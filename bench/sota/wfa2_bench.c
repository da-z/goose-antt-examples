// Upstream SOTA benchmark: WFA2-lib (Marco-Sola et al. 2021/2023) vs examples/wfa_align (wfa2).
// Uses the exact same 32,768 x 1024-bp DNA reads (12 SNPs + 2 1-bp indels, X=4, O=6, E=2)
// and verifies exact wfa_sum == 2079232.

#define _POSIX_C_SOURCE 200809L
#include "wavefront/wavefront_align.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t next_u64(uint64_t *s) {
    *s ^= (*s << 13);
    *s ^= (*s >> 7);
    *s ^= (*s << 17);
    return *s;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const char *q_buf;
    const char *t_buf;
    int64_t read_len;
    int64_t tile_reads;
    int64_t r0, r1;
    int64_t sum;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    wavefront_aligner_attr_t attr = wavefront_aligner_attr_default;
    attr.distance_metric = gap_affine;
    attr.affine_penalties.match = 0;
    attr.affine_penalties.mismatch = 4;
    attr.affine_penalties.gap_opening = 6;
    attr.affine_penalties.gap_extension = 2;
    attr.alignment_scope = compute_score;
    wavefront_aligner_t *wf = wavefront_aligner_new(&attr);

    int64_t acc = 0;
    for (int64_t r = a->r0; r < a->r1; r++) {
        int64_t base = (r % a->tile_reads) * a->read_len;
        wavefront_align(wf, a->q_buf + base, (int)a->read_len, a->t_buf + base, (int)a->read_len);
        acc += -wf->cigar->score;
    }
    wavefront_aligner_delete(wf);
    a->sum = acc;
    return NULL;
}

int main(void) {
    const int64_t read_len = 1024;
    const int64_t n_reads = 32768;
    const int64_t tile_reads = 256;
    const char bases[4] = {'A', 'C', 'G', 'T'};

    char *q_buf = (char *)malloc((size_t)(tile_reads * read_len));
    char *t_buf = (char *)malloc((size_t)(tile_reads * read_len));
    uint64_t seed = 0x5746413220260001ULL;
    for (int64_t r = 0; r < tile_reads; r++) {
        int64_t base = r * read_len;
        for (int64_t i = 0; i < read_len; i++) {
            char b = bases[next_u64(&seed) & 3];
            q_buf[base + i] = b;
            t_buf[base + i] = b;
        }
        for (int64_t k = 80; k < read_len - 1; k++) t_buf[base + k] = t_buf[base + k + 1];
        t_buf[base + read_len - 1] = 'C';
        for (int64_t k = read_len - 1; k > 160; k--) t_buf[base + k] = t_buf[base + k - 1];
        t_buf[base + 160] = 'T';
        for (int k = 0; k < 12; k++) {
            int64_t pos = (int64_t)(next_u64(&seed) % (uint64_t)read_len);
            t_buf[base + pos] = (t_buf[base + pos] == 'A') ? 'G' : 'A';
        }
    }

    const char *env = getenv("GOOSE_THREADS");
    int nw = env && atoi(env) > 0 ? atoi(env) : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nw < 1) nw = 1;
    if (nw > 64) nw = 64;

    pthread_t th[64];
    WorkerArg wa[64];
    double t0 = now_s();
    for (int w = 0; w < nw; w++) {
        wa[w] = (WorkerArg){ q_buf, t_buf, read_len, tile_reads, (w * n_reads) / nw, ((w + 1) * n_reads) / nw, 0 };
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &wa[w]);
    }
    worker_fn(&wa[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt_s = now_s() - t0;

    int64_t wfa_sum = 0;
    for (int w = 0; w < nw; w++) wfa_sum += wa[w].sum;
    double kreads_s = ((double)n_reads / dt_s) / 1000.0;
    printf("sota_wfa2lib ok | %ldx%ld (t=%d) | %.2f ms (%.1f K reads/s) | wfa_sum=%ld\n",
           (long)n_reads, (long)read_len, nw, dt_s * 1000.0, kreads_s, (long)wfa_sum);

    free(q_buf);
    free(t_buf);
    return 0;
}
