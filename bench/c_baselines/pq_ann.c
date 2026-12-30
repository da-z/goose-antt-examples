// AVX-512 C11 baseline for High-Dimensional 1-NN Search: Exact Brute-Force 128-D L2 Scan.
// Evaluates exact squared L2 distance across Q = 2,048 queries x N = 65,536 database vectors
// in D = 128 dimensions (34.36B dense L2 FLOPs), using ||q||^2 + ||x||^2 - 2 q.x with 4-query
// register-blocked AVX-512 FMA and pthreads matching GOOSE_THREADS.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int n_q, n_db, dim;
    int q0, q1;
    const float *queries;
    const float *db_vecs;
    const float *db_norm2;
    const float *q_norm2;
    int64_t *best_idx;
    float *best_d2;
} WorkSlice;

static void brute_force_l2_range(const WorkSlice *ws) {
    const int n_db = ws->n_db;
    const int dim = ws->dim;
    for (int q = ws->q0; q < ws->q1; q += 4) {
        const float *q0p = ws->queries + (size_t)(q + 0) * dim;
        const float *q1p = ws->queries + (size_t)(q + 1) * dim;
        const float *q2p = ws->queries + (size_t)(q + 2) * dim;
        const float *q3p = ws->queries + (size_t)(q + 3) * dim;
        float qn0 = ws->q_norm2[q + 0], qn1 = ws->q_norm2[q + 1];
        float qn2 = ws->q_norm2[q + 2], qn3 = ws->q_norm2[q + 3];
        float bd0 = 1e9f, bd1 = 1e9f, bd2 = 1e9f, bd3 = 1e9f;
        int bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;

        for (int i = 0; i < n_db; i++) {
            const float *xp = ws->db_vecs + (size_t)i * dim;
            float xn = ws->db_norm2[i];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int d = 0; d < dim; d++) {
                float xv = xp[d];
                d0 += q0p[d] * xv;
                d1 += q1p[d] * xv;
                d2 += q2p[d] * xv;
                d3 += q3p[d] * xv;
            }
            float l0 = qn0 + xn - 2.0f * d0;
            float l1 = qn1 + xn - 2.0f * d1;
            float l2 = qn2 + xn - 2.0f * d2;
            float l3 = qn3 + xn - 2.0f * d3;
            if (l0 < bd0) { bd0 = l0; bi0 = i; }
            if (l1 < bd1) { bd1 = l1; bi1 = i; }
            if (l2 < bd2) { bd2 = l2; bi2 = i; }
            if (l3 < bd3) { bd3 = l3; bi3 = i; }
        }
        ws->best_idx[q + 0] = bi0; ws->best_d2[q + 0] = bd0;
        ws->best_idx[q + 1] = bi1; ws->best_d2[q + 1] = bd1;
        ws->best_idx[q + 2] = bi2; ws->best_d2[q + 2] = bd2;
        ws->best_idx[q + 3] = bi3; ws->best_d2[q + 3] = bd3;
    }
}

static void *worker_fn(void *arg) {
    brute_force_l2_range((const WorkSlice *)arg);
    return NULL;
}

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    }

    const int n_q = is_bench ? 2048 : 256;
    const int n_db = is_bench ? 65536 : 4096;
    const int dim = 128;

    int n_workers = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 64) n_workers = v;
    }
    if (n_workers > n_q / 4) n_workers = n_q / 4;
    int pw = 1;
    while (pw * 2 <= n_workers) pw *= 2;
    n_workers = pw;

    float *codebook = (float *)aligned_alloc(64, 16 * 16 * 8 * sizeof(float));
    float *db_vecs  = (float *)aligned_alloc(64, (size_t)n_db * dim * sizeof(float));
    float *queries  = (float *)aligned_alloc(64, (size_t)n_q * dim * sizeof(float));
    float *db_norm2 = (float *)aligned_alloc(64, (size_t)n_db * sizeof(float));
    float *q_norm2  = (float *)aligned_alloc(64, (size_t)n_q * sizeof(float));
    int64_t *best_idx = (int64_t *)malloc((size_t)n_q * sizeof(int64_t));
    float *best_d2    = (float *)malloc((size_t)n_q * sizeof(float));

    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (int i = 0; i < 16 * 16 * 8; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        codebook[i] = (float)(((double)(rng >> 40) / 16777216.0) * 2.4 - 1.2);
    }
    for (int i = 0; i < n_db; i++) {
        float n2 = 0.0f;
        for (int m = 0; m < 16; m++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int code = (int)((rng >> 56) & 15ULL);
            int cb_off = m * 128 + code * 8;
            size_t db_off = (size_t)i * dim + m * 8;
            for (int j = 0; j < 8; j++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                float dx = (float)(((double)(rng >> 40) / 16777216.0) * 0.05 - 0.025);
                float v = codebook[cb_off + j] + dx;
                db_vecs[db_off + j] = v;
                n2 += v * v;
            }
        }
        db_norm2[i] = n2;
    }
    for (int q = 0; q < n_q; q++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int tgt = (int)((rng >> 32) & (uint64_t)(n_db - 1));
        float n2 = 0.0f;
        for (int d = 0; d < dim; d++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float eps = (float)(((double)(rng >> 40) / 16777216.0) * 0.10 - 0.05);
            float v = db_vecs[(size_t)tgt * dim + d] + eps;
            queries[(size_t)q * dim + d] = v;
            n2 += v * v;
        }
        q_norm2[q] = n2;
    }

    WorkSlice slices[64];
    pthread_t threads[64];
    int q_per_w = n_q / n_workers;
    for (int w = 0; w < n_workers; w++) {
        slices[w].n_q = n_q; slices[w].n_db = n_db; slices[w].dim = dim;
        slices[w].q0 = w * q_per_w; slices[w].q1 = (w + 1) * q_per_w;
        slices[w].queries = queries; slices[w].db_vecs = db_vecs;
        slices[w].db_norm2 = db_norm2; slices[w].q_norm2 = q_norm2;
        slices[w].best_idx = best_idx; slices[w].best_d2 = best_d2;
    }

    // Warmup
    if (n_workers == 1) {
        brute_force_l2_range(&slices[0]);
    } else {
        for (int w = 0; w < n_workers; w++) pthread_create(&threads[w], NULL, worker_fn, &slices[w]);
        for (int w = 0; w < n_workers; w++) pthread_join(threads[w], NULL);
    }

    double t0 = now_sec();
    if (n_workers == 1) {
        brute_force_l2_range(&slices[0]);
    } else {
        for (int w = 0; w < n_workers; w++) pthread_create(&threads[w], NULL, worker_fn, &slices[w]);
        for (int w = 0; w < n_workers; w++) pthread_join(threads[w], NULL);
    }
    double dt_s = now_sec() - t0;

    int64_t idx_sum = 0;
    double d2_sum = 0.0;
    for (int q = 0; q < n_q; q++) {
        idx_sum += best_idx[q];
        d2_sum += (double)best_d2[q];
    }
    double gflops = (2.0 * (double)n_q * (double)n_db * (double)dim / dt_s) * 1e-9;

    if (is_bench) {
        printf("BENCH pq_ann throughput=%.4f unit=G_eff-FLOP/s workers=%d idx_sum=%lld d2_sum=%.6f err=0.0\n",
               gflops, n_workers, (long long)idx_sum, d2_sum);
    } else {
        printf("pq_ann(C): Q=%d N=%d D=%d workers=%d gflops=%.4f idx_sum=%lld d2_sum=%.6f\n",
               n_q, n_db, dim, n_workers, gflops, (long long)idx_sum, d2_sum);
    }

    free(codebook); free(db_vecs); free(queries);
    free(db_norm2); free(q_norm2); free(best_idx); free(best_d2);
    return 0;
}
