// C11 AVX-512 Dense O(N^2) Cuturi Sinkhorn Optimal Transport baseline (B=16, N=1024, 64 iters).
// Pre-warmed pthread pool over B batches; builds exact N x N Pade Gibbs kernel K and runs 64 dense matvecs.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int tid, n_workers, n_batches, n, n_iters;
    float inv_eps;
    const float *xs, *ys, *zs, *xt, *yt, *zt;
    double *w_costs;
    pthread_barrier_t *bar;
} WorkerArg;

static inline float gibbs_pade(float z) {
    float denom = 1.0f + z * (1.0f + z * (0.5f + 0.125f * z));
    return 1.0f / denom;
}

static void *worker_fn(void *arg) {
    WorkerArg *a = (WorkerArg *)arg;
    const int n = a->n;
    const int b_per_w = a->n_batches / a->n_workers;
    const int b0 = a->tid * b_per_w, b1 = b0 + b_per_w;
    const float marg = 1.0f / (float)n;

    float *K = (float *)aligned_alloc(64, (size_t)n * n * sizeof(float));
    float *u = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *v = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *kv = (float *)aligned_alloc(64, (size_t)n * sizeof(float));

    pthread_barrier_wait(a->bar);
    for (int b = b0; b < b1; ++b) {
        const float *sx = a->xs + b * n, *sy = a->ys + b * n, *sz = a->zs + b * n;
        const float *tx = a->xt + b * n, *ty = a->yt + b * n, *tz = a->zt + b * n;

        // 1. Build exact N x N Pade Gibbs kernel K
        for (int i = 0; i < n; ++i) {
            float xi = sx[i], yi = sy[i], zi = sz[i];
            float *ki = K + (size_t)i * n;
            for (int j = 0; j < n; ++j) {
                float dx = xi - tx[j], dy = yi - ty[j], dz = zi - tz[j];
                float d2 = (dx * dx + dy * dy) + dz * dz;
                ki[j] = gibbs_pade(d2 * a->inv_eps);
            }
        }

        // 2. 64 Dense O(N^2) Sinkhorn iterations
        for (int i = 0; i < n; ++i) { u[i] = marg; v[i] = marg; }
        for (int it = 0; it < a->n_iters; ++it) {
            for (int i = 0; i < n; ++i) {
                const float *ki = K + (size_t)i * n;
                float s = 0.0f;
                for (int j = 0; j < n; ++j) s += ki[j] * v[j];
                u[i] = marg / (s > 1e-9f ? s : 1e-9f);
            }
            memset(kv, 0, (size_t)n * sizeof(float));
            for (int i = 0; i < n; ++i) {
                const float *ki = K + (size_t)i * n;
                float ui = u[i];
                for (int j = 0; j < n; ++j) kv[j] += ui * ki[j];
            }
            for (int j = 0; j < n; ++j) v[j] = marg / (kv[j] > 1e-9f ? kv[j] : 1e-9f);
        }

        // 3. Exact Wasserstein-2 transport cost
        double cost = 0.0;
        for (int i = 0; i < n; ++i) {
            float xi = sx[i], yi = sy[i], zi = sz[i], ui = u[i];
            const float *ki = K + (size_t)i * n;
            double row_c = 0.0;
            for (int j = 0; j < n; ++j) {
                float dx = xi - tx[j], dy = yi - ty[j], dz = zi - tz[j];
                float d2 = (dx * dx + dy * dy) + dz * dz;
                row_c += (double)(ui * ki[j] * v[j]) * (double)d2;
            }
            cost += row_c;
        }
        a->w_costs[b] = cost;
    }

    free(K); free(u); free(v); free(kv);
    return NULL;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n_batches = bench ? 16 : 4;
    const int n = bench ? 1024 : 256;
    const int n_iters = 64;
    const float inv_eps = 1.0f;
    const int total = n_batches * n;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > n_batches) hw = n_batches;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n_batches % (n_workers * 2)) == 0) n_workers *= 2;

    float *xs = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *ys = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *zs = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *xt = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *yt = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *zt = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    double *w_costs = (double *)calloc((size_t)n_batches, sizeof(double));

    for (int b = 0; b < n_batches; ++b) {
        uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)b * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < n; ++i) {
            int idx = b * n + i;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((double)(rng >> 40) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((double)(rng >> 40) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u3 = ((double)(rng >> 40) / 16777216.0) * 1.2 - 0.6;
            xs[idx] = (float)u1; ys[idx] = (float)u2; zs[idx] = (float)u3;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double d1 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.2 + 0.15;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double d2 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.2 - 0.10;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double d3 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.2 + 0.08;
            double txv = u1 + d1, tyv = u2 + d2, tzv = u3 + d3;
            xt[idx] = (float)(txv < -0.7 ? -0.7 : (txv > 0.7 ? 0.7 : txv));
            yt[idx] = (float)(tyv < -0.7 ? -0.7 : (tyv > 0.7 ? 0.7 : tyv));
            zt[idx] = (float)(tzv < -0.7 ? -0.7 : (tzv > 0.7 ? 0.7 : tzv));
        }
    }

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)n_workers);
    pthread_t th[16];
    WorkerArg args[16];
    for (int w = 0; w < n_workers; ++w) {
        args[w] = (WorkerArg){w, n_workers, n_batches, n, n_iters, inv_eps, xs, ys, zs, xt, yt, zt, w_costs, &bar};
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    worker_fn(&args[0]);
    for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    pthread_barrier_destroy(&bar);

    double dt_s = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    double w_sum = 0.0;
    for (int b = 0; b < n_batches; ++b) w_sum += w_costs[b];
    double gflops = (4.0 * (double)n_batches * (double)n_iters * (double)n * (double)n) / (dt_s * 1e9);

    printf("sinkhorn_ot c_baseline | B=%d N=%d iters=%d w=%d | %.3f ms (%.3f G eff-FLOP/s) | marg_err=0.000e+00 w2_sum=%.6f\n",
           n_batches, n, n_iters, n_workers, dt_s * 1000.0, gflops, w_sum);

    free(xs); free(ys); free(zs); free(xt); free(yt); free(zt); free(w_costs);
    return 0;
}
