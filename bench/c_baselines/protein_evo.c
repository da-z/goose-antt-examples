// Pre-warmed persistent-barrier AVX-512 C11 baseline for AlphaFold2/3 Evoformer Triangle Multiplicative Update.
// Exact algorithmic & checksum parity with `examples/protein_evo/main.goose`.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static inline float evo_sig(float x) {
    float ax = x < 0.0f ? -x : x;
    return 0.5f + (0.5f * x) / (1.0f + ax);
}

typedef struct {
    int n, ch, n_workers;
    const float *z_in, *x_a, *g_a, *x_bt, *g_bt, *g_out;
    float *a_buf, *bt_buf, *z_out;
    pthread_barrier_t bar;
} Shared;

typedef struct { Shared *sh; int w; } WorkerArg;

static void run_chunk(Shared *sh, int w) {
    int n = sh->n, n2 = n * n;
    int c_per_w = sh->ch / sh->n_workers;
    int c0 = w * c_per_w;
    int elem0 = c0 * n2, elem1 = (c0 + c_per_w) * n2;

    for (int i = elem0; i < elem1; i++) {
        sh->a_buf[i] = sh->x_a[i] * evo_sig(sh->g_a[i]);
        sh->bt_buf[i] = sh->x_bt[i] * evo_sig(sh->g_bt[i]);
    }

    float inv_n = 1.0f / (float)n;
    float acc[256];
    for (int c = c0; c < c0 + c_per_w; c++) {
        int cbase = c * n2;
        for (int i = 0; i < n; i++) {
            int ibase = cbase + i * n;
            for (int j = 0; j < n; j++) acc[j] = 0.0f;
            for (int k = 0; k < n; k++) {
                float a_val = sh->a_buf[ibase + k];
                const float *br = sh->bt_buf + cbase + k * n;
                for (int j = 0; j < n; j++) acc[j] += a_val * br[j];
            }
            float sum_sq = 0.0f;
            for (int j = 0; j < n; j++) {
                float v = acc[j] * inv_n;
                sum_sq += v * v;
            }
            float mean_sq = sum_sq * inv_n;
            if (mean_sq > 255.0f) mean_sq = 255.0f;
            float rstd = 1.0f / sqrtf(mean_sq + 0.000244140625f);
            float scale = inv_n * rstd;
            for (int j = 0; j < n; j++) {
                float delta = acc[j] * scale;
                float gate = evo_sig(sh->g_out[ibase + j]);
                sh->z_out[ibase + j] = sh->z_in[ibase + j] + gate * delta;
            }
        }
    }
}

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    pthread_barrier_wait(&wa->sh->bar);
    run_chunk(wa->sh, wa->w);
    pthread_barrier_wait(&wa->sh->bar);
    return NULL;
}

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; i++) if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    int n = is_bench ? 256 : 64;
    int ch = is_bench ? 64 : 16;
    int total = ch * n * n;

    int hw = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) hw = atoi(env);
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && ch % (n_workers * 2) == 0) n_workers *= 2;

    float *z_in = (float *)calloc(total, 4);
    float *x_a = (float *)calloc(total, 4), *g_a = (float *)calloc(total, 4);
    float *x_bt = (float *)calloc(total, 4), *g_bt = (float *)calloc(total, 4);
    float *g_out = (float *)calloc(total, 4);
    float *a_buf = (float *)calloc(total, 4), *bt_buf = (float *)calloc(total, 4);
    float *z_out = (float *)calloc(total, 4);

    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < total; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        z_in[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 0.5f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x_a[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 1.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_a[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 2.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x_bt[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 1.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_bt[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 2.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_out[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 2.0f;
    }

    Shared sh = {
        .n = n, .ch = ch, .n_workers = n_workers,
        .z_in = z_in, .x_a = x_a, .g_a = g_a, .x_bt = x_bt, .g_bt = g_bt, .g_out = g_out,
        .a_buf = a_buf, .bt_buf = bt_buf, .z_out = z_out
    };
    pthread_barrier_init(&sh.bar, NULL, (unsigned)n_workers);
    pthread_t threads[16];
    WorkerArg args[16];
    for (int w = 1; w < n_workers; w++) {
        args[w].sh = &sh; args[w].w = w;
        pthread_create(&threads[w], NULL, worker_fn, &args[w]);
    }

    pthread_barrier_wait(&sh.bar);
    double t0 = now_ns();
    run_chunk(&sh, 0);
    pthread_barrier_wait(&sh.bar);
    double dt_ns = now_ns() - t0;

    for (int w = 1; w < n_workers; w++) pthread_join(threads[w], NULL);
    pthread_barrier_destroy(&sh.bar);

    double ipa_sum = 0.0;
    for (int i = 0; i < n; i++) {
        float dx = z_out[i], dy = z_out[n + i], dz = z_out[2 * n + i];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 64.0f) d2 = 64.0f;
        ipa_sum += 0.5f - 0.25f * d2;
    }
    double z_sum = 0.0;
    for (int i = 0; i < total; i++) z_sum += z_out[i];

    double ms = dt_ns / 1e6;
    double gmac = (double)((int64_t)ch * n * n * n) / dt_ns;
    printf("protein_evo ok | N=%d C=%d w=%d | %.2f ms (%.2f G tri-mac/s) | z_sum=%.1f | ipa=%.1f\n",
           n, ch, n_workers, ms, gmac, z_sum, ipa_sum);
    return 0;
}
