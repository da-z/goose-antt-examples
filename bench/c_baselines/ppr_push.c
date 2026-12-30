// C11 Exact CSR Power Iteration Personalized PageRank baseline (16 queries x 64 iters).
// Sweeps all E = 4.19M edges per iteration for each seed query using pthreads.
// Compiled with: clang -std=c11 -O3 -march=native -pthread -lm

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int tid, n_threads, n_v, deg, n_queries, n_iters;
    float alpha, one_minus_alpha, inv_deg;
    const int *adj;
    double mass_out;
} PprArgs;

static void *ppr_worker(void *arg) {
    PprArgs *a = (PprArgs *)arg;
    int V = a->n_v, D = a->deg;
    float *p = (float *)calloc((size_t)V, sizeof(float));
    float *p_next = (float *)calloc((size_t)V, sizeof(float));
    double mass = 0.0;

    for (int q = a->tid; q < a->n_queries; q += a->n_threads) {
        int seed = q * (V / a->n_queries);
        memset(p, 0, (size_t)V * sizeof(float));
        p[seed] = 1.0f;
        for (int it = 0; it < a->n_iters; ++it) {
            memset(p_next, 0, (size_t)V * sizeof(float));
            p_next[seed] = a->alpha;
            for (int u = 0; u < V; ++u) {
                float pu = p[u];
                if (pu != 0.0f) {
                    float msg = (a->one_minus_alpha * pu) * a->inv_deg;
                    const int *nb = a->adj + (size_t)u * D;
                    for (int e = 0; e < D; ++e) {
                        p_next[nb[e]] += msg;
                    }
                }
            }
            float *tmp = p; p = p_next; p_next = tmp;
        }
        double s = 0.0;
        for (int u = 0; u < V; ++u) s += (double)p[u];
        mass += s;
    }
    a->mass_out = mass;
    free(p); free(p_next);
    return NULL;
}

int main(int argc, char **argv) {
    int bench_mode = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
    }
    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 16) n_threads = 16;

    int V = bench_mode ? 262144 : 32768;
    int D = 16, Q = 16, iters = 64;
    float alpha = 0.15f, oma = 0.85f, inv_d = 1.0f / 16.0f;

    int *adj = (int *)malloc((size_t)V * D * sizeof(int));
    uint64_t v_mask = (uint64_t)(V - 1);
    for (int u = 0; u < V; ++u) {
        int cluster = (u / 64) * 64;
        uint64_t h = ((uint64_t)u * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
        for (int e = 0; e < 15; ++e) {
            h = h * 6364136223846793005ULL + 1442695040888963407ULL;
            adj[(size_t)u * D + e] = cluster + (int)((h >> 33) & 63ULL);
        }
        adj[(size_t)u * D + 15] = (int)((((uint64_t)u ^ 0x2A555ULL) + 4096ULL) & v_mask);
    }

    pthread_t th[16];
    PprArgs args[16];
    double t0 = now_s();
    if (n_threads == 1) {
        args[0] = (PprArgs){0, 1, V, D, Q, iters, alpha, oma, inv_d, adj, 0.0};
        ppr_worker(&args[0]);
    } else {
        for (int t = 0; t < n_threads; ++t) {
            args[t] = (PprArgs){t, n_threads, V, D, Q, iters, alpha, oma, inv_d, adj, 0.0};
            pthread_create(&th[t], NULL, ppr_worker, &args[t]);
        }
        for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
    }
    double t1 = now_s();

    double mass = 0.0;
    for (int t = 0; t < n_threads; ++t) mass += args[t].mass_out;
    double eq_edges = (double)Q * (double)iters * (double)V * (double)D;
    double g_edges = eq_edges / ((t1 - t0) * 1e9);

    if (bench_mode) {
        printf("BENCH_RESULT metric=%.6f unit=G_eff-edges/s checksum=%.6f err=0.0\n", g_edges, mass);
    } else {
        printf("ppr_push_c: V=%d E=%d Q=%d threads=%d G_eff-edges/s=%.4f mass=%.4f\n",
               V, V * D, Q, n_threads, g_edges, mass);
    }
    free(adj);
    return 0;
}
