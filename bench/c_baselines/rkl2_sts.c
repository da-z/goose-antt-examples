// Standard SOTA C11 AVX-512 explicit Forward Euler baseline for 3D Neumann diffusion
// (same 128x128x64 grid, same multi-mode initial condition, same physical time T = 144.0).
// Explicit parabolic CFL (dt_exp = 0.15 <= 1/6) requires 960 explicit 7-point steps.
// Persistent pthread barrier pool (zero per-step thread-creation overhead).

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int nx, ny, nz, n_steps, n_workers;
    float dt;
    float *u0, *u1;
    pthread_barrier_t bar;
} Shared;

typedef struct {
    int w;
    Shared *sh;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Shared *sh = wa->sh;
    const int nx = sh->nx, ny = sh->ny, nz = sh->nz;
    const int plane = nx * ny;
    const int z_per_w = nz / sh->n_workers;
    const int z0 = wa->w * z_per_w;
    const int z1 = z0 + z_per_w;
    const float dt = sh->dt;

    float *in = sh->u0;
    float *out = sh->u1;

    for (int step = 0; step < sh->n_steps; ++step) {
        for (int z = z0; z < z1; ++z) {
            const int zm = z > 0 ? z - 1 : 0;
            const int zp = z + 1 < nz ? z + 1 : nz - 1;
            const int z_off = z * plane;
            const int zm_off = zm * plane;
            const int zp_off = zp * plane;
            for (int y = 0; y < ny; ++y) {
                const int ym = y > 0 ? y - 1 : 0;
                const int yp = y + 1 < ny ? y + 1 : ny - 1;
                const float *rc  = in + z_off + y * nx;
                const float *rym = in + z_off + ym * nx;
                const float *ryp = in + z_off + yp * nx;
                const float *rzm = in + zm_off + y * nx;
                const float *rzp = in + zp_off + y * nx;
                float *dst = out + z_off + y * nx;

                // x = 0 (Neumann zero-flux)
                {
                    float uc = rc[0];
                    float lap = (rc[1] - uc) + (rym[0] - uc) + (ryp[0] - uc) + (rzm[0] - uc) + (rzp[0] - uc);
                    dst[0] = uc + dt * lap;
                }
                // Interior (auto-vectorizes to AVX-512 with -O3 -march=native)
                for (int x = 1; x < nx - 1; ++x) {
                    float uc = rc[x];
                    float lap = ((rc[x - 1] - uc) + (rc[x + 1] - uc))
                              + ((rym[x] - uc) + (ryp[x] - uc))
                              + ((rzm[x] - uc) + (rzp[x] - uc));
                    dst[x] = uc + dt * lap;
                }
                // x = nx - 1
                {
                    int last = nx - 1;
                    float uc = rc[last];
                    float lap = (rc[last - 1] - uc) + (rym[last] - uc) + (ryp[last] - uc) + (rzm[last] - uc) + (rzp[last] - uc);
                    dst[last] = uc + dt * lap;
                }
            }
        }
        if (sh->n_workers > 1) {
            pthread_barrier_wait(&sh->bar);
        }
        float *tmp = in; in = out; out = tmp;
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
    const int nx = bench ? 128 : 64;
    const int ny = bench ? 128 : 64;
    const int nz = bench ? 64 : 32;
    const int total = nx * ny * nz;
    const int plane = nx * ny;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') {
        int v = atoi(env_t);
        if (v >= 1) hw = v;
    }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (nz % (n_workers * 2)) == 0) n_workers *= 2;

    const double t_final = 144.0;
    const int n_steps = 960; // explicit CFL dt = 0.15 <= 1/6
    const float dt = (float)(t_final / (double)n_steps);

    double *cx1 = (double *)malloc((size_t)nx * sizeof(double));
    double *cy1 = (double *)malloc((size_t)ny * sizeof(double));
    double *cz1 = (double *)malloc((size_t)nz * sizeof(double));
    double *cx2 = (double *)malloc((size_t)nx * sizeof(double));
    double *cy2 = (double *)malloc((size_t)ny * sizeof(double));
    double *cz2 = (double *)malloc((size_t)nz * sizeof(double));
    const double pi = 3.14159265358979323846;
    for (int x = 0; x < nx; ++x) {
        cx1[x] = cos(pi * (x + 0.5) / nx);
        cx2[x] = cos(4.0 * pi * (x + 0.5) / nx);
    }
    for (int y = 0; y < ny; ++y) {
        cy1[y] = cos(pi * (y + 0.5) / ny);
        cy2[y] = cos(4.0 * pi * (y + 0.5) / ny);
    }
    for (int z = 0; z < nz; ++z) {
        cz1[z] = cos(pi * (z + 0.5) / nz);
        cz2[z] = cos(2.0 * pi * (z + 0.5) / nz);
    }

    float *u0 = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *u1 = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            int row = z * plane + y * nx;
            for (int x = 0; x < nx; ++x) {
                double m1 = 0.20 * cx1[x] * cy1[y] * cz1[z];
                double m2 = 0.15 * cx2[x] * cy2[y] * cz2[z];
                u0[row + x] = (float)(0.5 + m1 + m2);
            }
        }
    }

    Shared sh = { nx, ny, nz, n_steps, n_workers, dt, u0, u1 };
    if (n_workers > 1) pthread_barrier_init(&sh.bar, NULL, (unsigned)n_workers);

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

    if (n_workers > 1) pthread_barrier_destroy(&sh.bar);
    float *uf = (n_steps % 2 == 0) ? u0 : u1;

    double lam1 = 2.0 * (1.0 - cos(pi / nx)) + 2.0 * (1.0 - cos(pi / ny)) + 2.0 * (1.0 - cos(pi / nz));
    double lam2 = 2.0 * (1.0 - cos(4.0 * pi / nx)) + 2.0 * (1.0 - cos(4.0 * pi / ny)) + 2.0 * (1.0 - cos(2.0 * pi / nz));
    double dec1 = exp(-lam1 * t_final);
    double dec2 = exp(-lam2 * t_final);

    double max_err = 0.0, mass = 0.0;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            int row = z * plane + y * nx;
            for (int x = 0; x < nx; ++x) {
                double exact = 0.5 + 0.20 * cx1[x] * cy1[y] * cz1[z] * dec1
                                   + 0.15 * cx2[x] * cy2[y] * cz2[z] * dec2;
                double got = (double)uf[row + x];
                double d = fabs(got - exact);
                if (d > max_err) max_err = d;
                mass += got;
            }
        }
    }

    double elapsed_ms = (double)(t1 - t0) / 1e6;
    double eff_gvs = ((double)total * (double)n_steps) / (double)(t1 - t0);
    printf("rkl2_sts_c ok | %dx%dx%d T=144.0 euler=%d w=%d | %.2f ms (%.2f G eff-vox-steps/s) | max_err=%.7f | mass=%.1f\n",
           nx, ny, nz, n_steps, n_workers, elapsed_ms, eff_gvs, max_err, mass);

    free(u0); free(u1); free(cx1); free(cy1); free(cz1); free(cx2); free(cy2); free(cz2);
    return 0;
}
