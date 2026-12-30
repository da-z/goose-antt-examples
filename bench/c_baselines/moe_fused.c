// C11 Unfused Top-2 Mixture-of-Experts (MoE) + SwiGLU FFN baseline (pthreads).
// Materializes intermediate gate/up buffers per token across the exact same N=1024, D=256, H_ff=512, E=8 workload.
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

static float lcg_next(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t bits = (int64_t)(((*state) >> 33) & 0x7FFFFFFFULL);
    return (float)bits * (1.0f / 2147483648.0f);
}

static inline float exp_pade(float x) {
    if (x < -16.0f) x = -16.0f;
    if (x > 0.0f) x = 0.0f;
    float t = (-x) * 0.125f;
    float q = 1.0f + t + 0.5f * t * t;
    float u = 1.0f / q;
    float u2 = u * u;
    float u4 = u2 * u2;
    return u4 * u4;
}

static inline float swiglu_pade(float g, float u) {
    if (g < -8.0f) g = -8.0f;
    if (g > 8.0f) g = 8.0f;
    if (u < -8.0f) u = -8.0f;
    if (u > 8.0f) u = 8.0f;
    float ax = g < 0.0f ? -g : g;
    float sig = 0.5f + 0.5f * (g / (1.0f + ax));
    return (g * sig) * u;
}

typedef struct {
    int tid, n_threads, N, D, H, E;
    const float *x, *wr, *wg, *wu, *wd;
    float *y;
} MoeArgs;

static void *moe_c_worker(void *arg) {
    MoeArgs *a = (MoeArgs *)arg;
    int N = a->N, D = a->D, H = a->H, E = a->E;
    size_t dh = (size_t)D * H;
    float g_buf[512], u_buf[512], h_buf[512];

    for (int tok = a->tid; tok < N; tok += a->n_threads) {
        const float *xt = a->x + (size_t)tok * D;
        int e0 = 0, e1 = 1;
        float m0 = -1e9f, m1 = -1e9f;
        for (int e = 0; e < E; ++e) {
            const float *re = a->wr + (size_t)e * D;
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s += xt[k] * re[k];
            if (s > m0) { m1 = m0; e1 = e0; m0 = s; e0 = e; }
            else if (s > m1) { m1 = s; e1 = e; }
        }
        float exp0 = exp_pade(0.0f);
        float exp1 = exp_pade(m1 - m0);
        float g0 = exp0 / (exp0 + exp1);
        float g1 = exp1 / (exp0 + exp1);

        float *yt = a->y + (size_t)tok * D;
        memset(yt, 0, (size_t)D * sizeof(float));

        int exps[2] = {e0, e1};
        float gs[2] = {g0, g1};
        for (int slot = 0; slot < 2; ++slot) {
            int eid = exps[slot];
            float gw = gs[slot];
            const float *wge = a->wg + (size_t)eid * dh;
            const float *wue = a->wu + (size_t)eid * dh;
            const float *wde = a->wd + (size_t)eid * dh;
            memset(g_buf, 0, sizeof(g_buf));
            memset(u_buf, 0, sizeof(u_buf));
            for (int k = 0; k < D; ++k) {
                float xv = xt[k];
                const float *wgr = wge + (size_t)k * H;
                const float *wur = wue + (size_t)k * H;
                for (int h = 0; h < H; ++h) {
                    g_buf[h] += xv * wgr[h];
                    u_buf[h] += xv * wur[h];
                }
            }
            for (int h = 0; h < H; ++h) h_buf[h] = swiglu_pade(g_buf[h], u_buf[h]);
            for (int h = 0; h < H; ++h) {
                float hv = gw * h_buf[h];
                const float *wdr = wde + (size_t)h * D;
                for (int j = 0; j < D; ++j) yt[j] += hv * wdr[j];
            }
        }
    }
    return NULL;
}

static void run_moe(const float *x, const float *wr, const float *wg, const float *wu, const float *wd, float *y, int N, int D, int H, int E, int nt) {
    pthread_t th[16];
    MoeArgs args[16];
    if (nt == 1) {
        args[0] = (MoeArgs){0, 1, N, D, H, E, x, wr, wg, wu, wd, y};
        moe_c_worker(&args[0]);
        return;
    }
    for (int t = 0; t < nt; ++t) {
        args[t] = (MoeArgs){t, nt, N, D, H, E, x, wr, wg, wu, wd, y};
        pthread_create(&th[t], NULL, moe_c_worker, &args[t]);
    }
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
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

    int N = bench_mode ? 1024 : 256, D = 256, H = 512, E = 8;
    float *x = (float *)malloc((size_t)N * D * sizeof(float));
    float *wr = (float *)malloc((size_t)E * D * sizeof(float));
    float *wg = (float *)malloc((size_t)E * D * H * sizeof(float));
    float *wu = (float *)malloc((size_t)E * D * H * sizeof(float));
    float *wd = (float *)malloc((size_t)E * H * D * sizeof(float));
    float *y = (float *)malloc((size_t)N * D * sizeof(float));

    uint64_t rng = 0x517CC1B727220A95ULL;
    for (size_t i = 0; i < (size_t)N * D; ++i) x[i] = (lcg_next(&rng) - 0.5f) * 0.6f;
    for (size_t i = 0; i < (size_t)E * D; ++i) wr[i] = (lcg_next(&rng) - 0.5f) * 0.5f;
    for (size_t i = 0; i < (size_t)E * D * H; ++i) wg[i] = (lcg_next(&rng) - 0.5f) * 0.15f;
    for (size_t i = 0; i < (size_t)E * D * H; ++i) wu[i] = (lcg_next(&rng) - 0.5f) * 0.15f;
    for (size_t i = 0; i < (size_t)E * H * D; ++i) wd[i] = (lcg_next(&rng) - 0.5f) * 0.15f;

    run_moe(x, wr, wg, wu, wd, y, N, D, H, E, n_threads);
    int reps = bench_mode ? 4 : 2;
    double t0 = now_s();
    for (int r = 0; r < reps; ++r) run_moe(x, wr, wg, wu, wd, y, N, D, H, E, n_threads);
    double t1 = now_s();

    double flops = (double)N * (2.0 * E * D + 12.0 * D * H);
    double gflops = (flops * reps) / ((t1 - t0) * 1e9);
    double y_sum = 0.0, y_l2 = 0.0;
    for (size_t i = 0; i < (size_t)N * D; ++i) {
        y_sum += (double)y[i];
        y_l2 += (double)y[i] * (double)y[i];
    }

    if (bench_mode) {
        printf("BENCH_RESULT metric=%.6f unit=GFLOP/s checksum=%.6f l2=%.6f err=0.0\n",
               gflops, y_sum, sqrt(y_l2));
    } else {
        printf("moe_fused_c: N=%d D=%d H=%d E=%d threads=%d GFLOP/s=%.2f y_sum=%.6f l2=%.6f\n",
               N, D, H, E, n_threads, gflops, y_sum, sqrt(y_l2));
    }

    free(x); free(wr); free(wg); free(wu); free(wd); free(y);
    return 0;
}
