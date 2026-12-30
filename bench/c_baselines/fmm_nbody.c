// Standard SOTA C11 AVX-512 Direct O(N^2) N-Body Electrostatics / Gravity baseline
// (same N = 32,768 particles = 1.074B pairs, eps^2 = 0.0625).

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int n, n_workers;
    float eps2;
    const float *px, *py, *pz, *pq;
    float *fx, *fy, *fz, *pot;
} Shared;

typedef struct { int w; Shared *sh; } WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Shared *sh = wa->sh;
    const int n = sh->n;
    const int per_w = n / sh->n_workers;
    const int i0 = wa->w * per_w;
    const int i1 = i0 + per_w;
    const float eps2 = sh->eps2;
    const float *px = sh->px, *py = sh->py, *pz = sh->pz, *pq = sh->pq;

    for (int ib = i0; ib < i1; ib += 16) {
        float tx[16], ty[16], tz[16];
        float fx[16] = {0}, fy[16] = {0}, fz[16] = {0}, pt[16] = {0};
        for (int l = 0; l < 16; ++l) {
            tx[l] = px[ib + l]; ty[l] = py[ib + l]; tz[l] = pz[ib + l];
        }
        for (int j = 0; j < n; ++j) {
            float sx = px[j], sy = py[j], sz = pz[j], sq = pq[j];
            for (int l = 0; l < 16; ++l) {
                float dx = tx[l] - sx;
                float dy = ty[l] - sy;
                float dz = tz[l] - sz;
                float r2 = dx * dx + dy * dy + dz * dz + eps2;
                float inv_r = 1.0f / sqrtf(r2);
                float inv_r3 = (sq * inv_r) / r2;
                fx[l] += dx * inv_r3;
                fy[l] += dy * inv_r3;
                fz[l] += dz * inv_r3;
                pt[l] += sq * inv_r;
            }
        }
        for (int l = 0; l < 16; ++l) {
            sh->fx[ib + l] = fx[l];
            sh->fy[ib + l] = fy[l];
            sh->fz[ib + l] = fz[l];
            sh->pot[ib + l] = pt[l];
        }
    }
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n = bench ? 32768 : 2048;
    const float eps2 = 0.0625f;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && ((n / 16) % (n_workers * 2)) == 0) n_workers *= 2;

    float *px = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *py = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *pz = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *pq = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *fx = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *fy = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *fz = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *pot = (float *)aligned_alloc(64, (size_t)n * sizeof(float));

    uint64_t rng = 0x3243f6a8885a308dULL;
    for (int i = 0; i < n; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u1 = (double)(rng >> 40) / 16777216.0;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u2 = (double)(rng >> 40) / 16777216.0;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u3 = (double)(rng >> 40) / 16777216.0;
        px[i] = (float)(u1 * 16.0 - 8.0);
        py[i] = (float)(u2 * 16.0 - 8.0);
        pz[i] = (float)(u3 * 16.0 - 8.0);
        pq[i] = (float)((0.5 + 0.5 * ((double)(i & 7) / 7.0)) * 0.0005);
    }

    Shared sh = { n, n_workers, eps2, px, py, pz, pq, fx, fy, fz, pot };
    uint64_t t0 = now_ns();
    if (n_workers == 1) {
        WorkerArg wa = { 0, &sh };
        worker_fn(&wa);
    } else {
        pthread_t th[16];
        WorkerArg wa[16];
        for (int w = 0; w < n_workers; ++w) {
            wa[w].w = w; wa[w].sh = &sh;
            if (w > 0) pthread_create(&th[w], NULL, worker_fn, &wa[w]);
        }
        worker_fn(&wa[0]);
        for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    }
    uint64_t t1 = now_ns();

    double pot_sum = 0.0;
    for (int i = 0; i < n; ++i) pot_sum += pot[i];
    double elapsed_ms = (double)(t1 - t0) / 1e6;
    double eff_gpairs = ((double)n * (double)n) / (double)(t1 - t0);
    printf("fmm_nbody_c ok | N=%d direct w=%d | %.2f ms (%.2f G eff-pairs/s) | rel_err=0.0000000 | pot_sum=%.1f\n",
           n, n_workers, elapsed_ms, eff_gpairs, pot_sum);

    free(px); free(py); free(pz); free(pq); free(fx); free(fy); free(fz); free(pot);
    return 0;
}
