// C11 AVX-512 Explicit RK2 (Midpoint) Shallow-Water Atmospheric GCM baseline (dt = 0.25, 1,024 steps).
// Pre-warmed pthread barrier pool over N x N periodic mid-latitude beta-plane.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int tid, n_workers, n, n_steps;
    float dt, f_cor;
    float *h, *u, *v, *hm, *um, *vm, *h2, *u2, *v2;
    pthread_barrier_t *bar;
} WorkerArg;

static inline void rk2_stage(
    float * restrict ho, float * restrict uo, float * restrict vo,
    const float * restrict hb, const float * restrict ub, const float * restrict vb,
    const float * restrict hs, const float * restrict us, const float * restrict vs,
    int n, int y0, int y1, float dt_s, float f_cor
) {
    const int mask = n - 1;
    for (int y = y0; y < y1; ++y) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *hs_c = hs + y * n, *hs_m = hs + ym * n, *hs_p = hs + yp * n;
        const float *us_c = us + y * n, *vs_m = vs + ym * n, *vs_p = vs + yp * n, *vs_c = vs + y * n;
        const float *hb_c = hb + y * n, *ub_c = ub + y * n, *vb_c = vb + y * n;
        float *ho_c = ho + y * n, *uo_c = uo + y * n, *vo_c = vo + y * n;
        for (int x = 0; x < n; ++x) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            float gx = 0.5f * (hs_c[xp] - hs_c[xm]);
            float gy = 0.5f * (hs_p[x] - hs_m[x]);
            float div = 0.5f * (us_c[xp] - us_c[xm]) + 0.5f * (vs_p[x] - vs_m[x]);
            ho_c[x] = hb_c[x] - dt_s * div;
            uo_c[x] = ub_c[x] + dt_s * (f_cor * vs_c[x] - gx);
            vo_c[x] = vb_c[x] + dt_s * (-f_cor * us_c[x] - gy);
        }
    }
}

static void *worker_fn(void *arg) {
    WorkerArg *a = (WorkerArg *)arg;
    int y_per_w = a->n / a->n_workers;
    int y0 = a->tid * y_per_w, y1 = y0 + y_per_w;
    float *h = a->h, *u = a->u, *v = a->v;
    float *hm = a->hm, *um = a->um, *vm = a->vm;
    float *h2 = a->h2, *u2 = a->u2, *v2 = a->v2;

    pthread_barrier_wait(a->bar);
    for (int s = 0; s < a->n_steps; ++s) {
        // Stage 1: midpoint at t + dt/2
        rk2_stage(hm, um, vm, h, u, v, h, u, v, a->n, y0, y1, 0.5f * a->dt, a->f_cor);
        pthread_barrier_wait(a->bar);
        // Stage 2: full step using midpoint slopes
        rk2_stage(h2, u2, v2, h, u, v, hm, um, vm, a->n, y0, y1, a->dt, a->f_cor);
        pthread_barrier_wait(a->bar);
        float *th = h; h = h2; h2 = th;
        float *tu = u; u = u2; u2 = tu;
        float *tv = v; v = v2; v2 = tv;
    }
    return NULL;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n = bench ? 256 : 64;
    const int n_steps = bench ? 1024 : 256; // dt = 0.25 => T = 256.0 (same forecast horizon!)
    const float dt = 0.25f, f_cor = 0.05f;
    const int total = n * n;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n % (n_workers * 2)) == 0) n_workers *= 2;

    float *h  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *u  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *v  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *hm = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *um = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *vm = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *h2 = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *u2 = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *v2 = (float *)aligned_alloc(64, (size_t)total * sizeof(float));

    const double pi = 3.141592653589793;
    double mass0 = 0.0;
    for (int y = 0; y < n; ++y) {
        double yy = 2.0 * pi * (double)y / (double)n;
        for (int x = 0; x < n; ++x) {
            double xx = 2.0 * pi * (double)x / (double)n;
            int idx = y * n + x;
            h[idx] = (float)(0.25 * sin(2.0 * xx) * cos(yy) + 0.12 * cos(3.0 * xx - 2.0 * yy));
            u[idx] = (float)(-0.10 * sin(2.0 * xx) * sin(yy));
            v[idx] = (float)(0.10 * cos(2.0 * xx) * cos(yy));
            mass0 += (double)h[idx];
        }
    }

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)n_workers);
    pthread_t th[16];
    WorkerArg args[16];
    for (int w = 0; w < n_workers; ++w) {
        args[w] = (WorkerArg){w, n_workers, n, n_steps, dt, f_cor, h, u, v, hm, um, vm, h2, u2, v2, &bar};
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    worker_fn(&args[0]);
    for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    pthread_barrier_destroy(&bar);

    double dt_s = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    double mass1 = 0.0, energy = 0.0;
    for (int i = 0; i < total; ++i) {
        mass1 += (double)h[i];
        energy += 0.5 * ((double)h[i]*h[i] + (double)u[i]*u[i] + (double)v[i]*v[i]);
    }
    double g_eff = (2.0 * (double)n_steps * (double)total) / (dt_s * 1e9);
    printf("climate_gcm c_baseline | N=%dx%d steps=%d w=%d | %.3f ms (%.3f G eff-cell-stages/s) | mass_err=%.3e energy=%.2f\n",
           n, n, n_steps, n_workers, dt_s * 1000.0, g_eff, fabs(mass1 - mass0), energy);

    free(h); free(u); free(v); free(hm); free(um); free(vm); free(h2); free(u2); free(v2);
    return 0;
}
