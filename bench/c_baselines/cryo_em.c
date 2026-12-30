// Pre-warmed persistent-barrier AVX-512 C11 baseline for Cryo-EM 3D Orientation Matching (RELION E-step).
// Exact algorithmic & checksum parity with `examples/cryo_em/main.goose`.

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

typedef struct {
    int n_part, n_refs, d, n_workers;
    const float *obs, *ctf, *refs, *refs_sq;
    int *best_ref;
    float *best_ll;
    float inv_2sig2;
    pthread_barrier_t bar;
} Shared;

typedef struct { Shared *sh; int w; } WorkerArg;

static void run_chunk(Shared *sh, int w) {
    int n_p = sh->n_part / sh->n_workers;
    int p0 = w * n_p;
    int n_refs = sh->n_refs, d = sh->d;
    float sq_acc[512];

    for (int lp = 0; lp < n_p; lp++) {
        int p = p0 + lp;
        const float *op = sh->obs + (size_t)p * d;
        const float *cp = sh->ctf + (size_t)p * d;
        float obs_norm = 0.0f;
        for (int k = 0; k < d; k++) obs_norm += op[k] * op[k];
        for (int r = 0; r < n_refs; r++) sq_acc[r] = obs_norm;
        for (int k = 0; k < d; k++) {
            float ov = op[k], cv = cp[k];
            float m2oc = -2.0f * ov * cv;
            float c2 = cv * cv;
            const float *rr = sh->refs + (size_t)k * n_refs;
            const float *r2 = sh->refs_sq + (size_t)k * n_refs;
            for (int r = 0; r < n_refs; r++) {
                sq_acc[r] = sq_acc[r] + m2oc * rr[r] + c2 * r2[r];
            }
        }
        int best_r = 0;
        float min_sq = sq_acc[0];
        for (int r = 1; r < n_refs; r++) {
            if (sq_acc[r] < min_sq) { min_sq = sq_acc[r]; best_r = r; }
        }
        float clamped = min_sq < 0.0f ? 0.0f : (min_sq > 256.0f ? 256.0f : min_sq);
        sh->best_ref[p] = best_r;
        sh->best_ll[p] = -(clamped * sh->inv_2sig2);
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
    int n_part = is_bench ? 16384 : 256;
    int n_refs = is_bench ? 512 : 128;
    int d = 128;

    int hw = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) hw = atoi(env);
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && n_part % (n_workers * 2) == 0) n_workers *= 2;

    float *s2 = (float *)calloc(d, 4);
    for (int k = 0; k < d; k++) s2[k] = (float)k / (float)d;

    float *defocus = (float *)calloc(n_part, 4);
    float *obs = (float *)calloc((size_t)n_part * d, 4);
    float *ctf = (float *)calloc((size_t)n_part * d, 4);
    float *wiener = (float *)calloc((size_t)n_part * d, 4);
    float *refs = (float *)calloc((size_t)d * n_refs, 4);
    float *refs_sq = (float *)calloc((size_t)d * n_refs, 4);

    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int r = 0; r < n_refs; r++) {
        for (int k = 0; k < d; k++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            float v = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 0.5f;
            refs[(size_t)k * n_refs + r] = v;
            refs_sq[(size_t)k * n_refs + r] = v * v;
        }
    }
    for (int p = 0; p < n_part; p++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        defocus[p] = 2.0f + (float)((double)(st & 0xffffULL) * (8.0 / 65536.0));
        for (int k = 0; k < d; k++) {
            float chi = (defocus[p] - 2.5f * s2[k]) * s2[k];
            float amp = -((1.0f - 0.07f) * sinf(chi) + 0.07f * cosf(chi));
            float env_v = 1.0f / (1.0f + 4.0f * s2[k]);
            float c = amp * env_v;
            ctf[(size_t)p * d + k] = c;
            wiener[(size_t)p * d + k] = c / (c * c + 0.125f);
        }
    }
    int *true_ref = (int *)calloc(n_part, sizeof(int));
    for (int p = 0; p < n_part; p++) {
        int tr = (p * 37 + 13) % n_refs;
        true_ref[p] = tr;
        for (int k = 0; k < d; k++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            float noise = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 0.15f;
            obs[(size_t)p * d + k] = ctf[(size_t)p * d + k] * refs[(size_t)k * n_refs + tr] + noise;
        }
    }

    int *best_ref = (int *)calloc(n_part, sizeof(int));
    float *best_ll = (float *)calloc(n_part, 4);

    Shared sh = {
        .n_part = n_part, .n_refs = n_refs, .d = d, .n_workers = n_workers,
        .obs = obs, .ctf = ctf, .refs = refs, .refs_sq = refs_sq,
        .best_ref = best_ref, .best_ll = best_ll, .inv_2sig2 = 0.5f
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

    int exact_hits = 0;
    double fsc_num = 0.0, fsc_den = 0.0, ll_sum = 0.0;
    for (int p = 0; p < n_part; p++) {
        if (best_ref[p] == true_ref[p]) exact_hits++;
        ll_sum += best_ll[p];
        int r = best_ref[p];
        for (int k = 0; k < d; k++) {
            double wv = wiener[(size_t)p * d + k] * obs[(size_t)p * d + k];
            double rv = refs[(size_t)k * n_refs + r];
            fsc_num += wv * rv;
            fsc_den += wv * wv + rv * rv;
        }
    }
    float fsc_val = (float)(fsc_num / (double)(n_part * d)) / (float)((0.5 * fsc_den) / (double)(n_part * d) + 0.015625);
    double ms = dt_ns / 1e6;
    double gcmp_s = (double)((int64_t)n_part * n_refs * d) / dt_ns;
    printf("cryo_em ok | P=%d R=%d D=%d w=%d | %.2f ms (%.2f G cmp/s) | acc=%.2f%% | fsc=%.4f | ll_sum=%.1f\n",
           n_part, n_refs, d, n_workers, ms, gcmp_s, (double)exact_hits * 100.0 / (double)n_part, fsc_val, ll_sum);
    return 0;
}
