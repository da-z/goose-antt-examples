// Upstream SOTA benchmark: Official Libxc (XC_GGA_X_PBE + XC_GGA_C_PBE)
// vs examples/quantum_chem (PBE exchange-correlation on 33,554,432 Becke grid points).
//
// Note: Libxc computes exc in binary64 (double), whereas examples/quantum_chem
// computes exc in binary32 (f32, max relative error ~9e-7 vs f64). Both evaluate
// the exact same 33,554,432 (rho, sigma, w) grid points.

#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <xc.h>
#include <xc_funcs.h>

#define POOL_PACKS 1024
#define PACK_LEN 16
#define POOL_PTS (POOL_PACKS * PACK_LEN)
#define N_PACKS 2097152

typedef struct {
    int tid, n_workers;
    const double *rho_pool;
    const double *sig_pool;
    const double *w_pool;
    double partial_sum;
} WorkerCtx;

static void *worker_fn(void *arg) {
    WorkerCtx *c = (WorkerCtx *)arg;
    xc_func_type fx, fc;
    if (xc_func_init(&fx, XC_GGA_X_PBE, XC_UNPOLARIZED) != 0) exit(2);
    if (xc_func_init(&fc, XC_GGA_C_PBE, XC_UNPOLARIZED) != 0) exit(3);

    double exc_x[POOL_PTS], exc_c[POOL_PTS];
    int p0 = (int)(((int64_t)c->tid * N_PACKS) / c->n_workers);
    int p1 = (int)(((int64_t)(c->tid + 1) * N_PACKS) / c->n_workers);

    double sum = 0.0;
    int p = p0;
    while (p < p1) {
        int start = p & (POOL_PACKS - 1);
        int rem_pool = POOL_PACKS - start;
        int chunk_packs = p1 - p;
        if (chunk_packs > rem_pool) chunk_packs = rem_pool;
        int n = chunk_packs * PACK_LEN;
        int off = start * PACK_LEN;

        xc_gga_exc(&fx, n, c->rho_pool + off, c->sig_pool + off, exc_x);
        xc_gga_exc(&fc, n, c->rho_pool + off, c->sig_pool + off, exc_c);
        for (int i = 0; i < n; i++) {
            sum += c->w_pool[off + i] * c->rho_pool[off + i] * (exc_x[i] + exc_c[i]);
        }
        p += chunk_packs;
    }

    xc_func_end(&fx);
    xc_func_end(&fc);
    c->partial_sum = sum;
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    int n_workers = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_workers = atoi(env);
    if (n_workers > 64) n_workers = 64;

    double *rho_pool = (double *)malloc(POOL_PTS * sizeof(double));
    double *sig_pool = (double *)malloc(POOL_PTS * sizeof(double));
    double *w_pool = (double *)malloc(POOL_PTS * sizeof(double));

    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int p = 0; p < POOL_PACKS; p++) {
        for (int l = 0; l < PACK_LEN; l++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            float u0 = (float)(st & 0xffffffULL) * 5.9604645e-8f;
            float r = 0.001f + u0 * 5.0f;
            float s = r * r * (0.2f + u0 * 2.0f);
            int idx = p * PACK_LEN + l;
            rho_pool[idx] = (double)r;
            sig_pool[idx] = (double)s;
            w_pool[idx] = 0.01;
        }
    }

    pthread_t threads[64];
    WorkerCtx ctxs[64];

    uint64_t t0 = now_ns();
    for (int w = 0; w < n_workers; w++) {
        ctxs[w] = (WorkerCtx){
            .tid = w, .n_workers = n_workers,
            .rho_pool = rho_pool, .sig_pool = sig_pool, .w_pool = w_pool,
            .partial_sum = 0.0,
        };
        if (w > 0) pthread_create(&threads[w], NULL, worker_fn, &ctxs[w]);
    }
    worker_fn(&ctxs[0]);
    for (int w = 1; w < n_workers; w++) pthread_join(threads[w], NULL);
    uint64_t dt_ns = now_ns() - t0;

    double total_sum = 0.0;
    for (int w = 0; w < n_workers; w++) total_sum += ctxs[w].partial_sum;

    double ms = (double)dt_ns / 1e6;
    double mpts = ((double)N_PACKS * PACK_LEN) / (ms * 1000.0);
    printf("sota_libxc ok | pts=%d (t=%d) | %.2f ms (%.1f M pts/s) | pbe_sum=%.1f\n",
           N_PACKS * PACK_LEN, n_workers, ms, mpts, total_sum);

    free(rho_pool); free(sig_pool); free(w_pool);
    return 0;
}
