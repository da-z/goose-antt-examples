// Portable C11 + AVX-512/native persistent-barrier baseline for examples/cardiac_mono.
// Mirrors examples/cardiac_mono/main.goose: 128x128x64 3D Aliev-Panfilov monodomain PDE.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    float *u0, *v0, *u1, *v1;
    int64_t nx, ny, nz, z0, z1, n_steps;
    float dx_c, dy_c, dz_c, k_p, a_p, dt;
    pthread_barrier_t *bar;
} PoolArg;

static void step_slab(
    const float *restrict ui, const float *restrict vi,
    float *restrict uo, float *restrict vo,
    int64_t nx, int64_t ny, int64_t nz, int64_t z0, int64_t z1,
    float dx_c, float dy_c, float dz_c, float k_p, float a_p, float dt
) {
    int64_t plane = nx * ny;
    for (int64_t z = z0; z < z1; z++) {
        int64_t zc = z * plane;
        if (z == 0 || z == nz - 1) {
            int64_t sz = (z == 0 ? 1 : nz - 2) * plane;
            memcpy(uo + zc, ui + sz, (size_t)plane * sizeof(float));
            memcpy(vo + zc, vi + sz, (size_t)plane * sizeof(float));
            continue;
        }
        int64_t zb = (z - 1) * plane, zt = (z + 1) * plane;
        for (int64_t iy = 0; iy < ny; iy++) {
            int64_t rc = zc + iy * nx;
            if (iy == 0 || iy == ny - 1) {
                int64_t sr = zc + (iy == 0 ? 1 : ny - 2) * nx;
                memcpy(uo + rc, ui + sr, (size_t)nx * sizeof(float));
                memcpy(vo + rc, vi + sr, (size_t)nx * sizeof(float));
                continue;
            }
            int64_t rs = zc + (iy - 1) * nx, rn = zc + (iy + 1) * nx;
            int64_t rb = zb + iy * nx, rt = zt + iy * nx;
            for (int64_t ix = 1; ix < nx - 1; ix++) {
                float uc = ui[rc + ix], vc = vi[rc + ix];
                float lap = dx_c * (ui[rc + ix - 1] - uc) + dx_c * (ui[rc + ix + 1] - uc)
                          + dy_c * (ui[rs + ix] - uc) + dy_c * (ui[rn + ix] - uc)
                          + dz_c * (ui[rb + ix] - uc) + dz_c * (ui[rt + ix] - uc);
                float react = ((-k_p) * uc) * ((uc - a_p) * (uc - 1.0f)) - uc * vc;
                float eps = 0.015625f + (0.25f * vc) / (uc + 0.25f);
                float un = uc + dt * (lap + react);
                uo[rc + ix] = un < 0.0f ? 0.0f : (un > 1.0f ? 1.0f : un);
                float drv = (-vc) - (k_p * uc) * ((uc - a_p) - 1.0f);
                float vn = vc + (dt * eps) * drv;
                vo[rc + ix] = vn < 0.0f ? 0.0f : (vn > 4.0f ? 4.0f : vn);
            }
            uo[rc] = uo[rc + 1]; vo[rc] = vo[rc + 1];
            uo[rc + nx - 1] = uo[rc + nx - 2]; vo[rc + nx - 1] = vo[rc + nx - 2];
        }
    }
}

static void *pool_worker(void *arg) {
    PoolArg *a = (PoolArg *)arg;
    for (int64_t s = 0; s < a->n_steps; s += 2) {
        step_slab(a->u0, a->v0, a->u1, a->v1, a->nx, a->ny, a->nz, a->z0, a->z1, a->dx_c, a->dy_c, a->dz_c, a->k_p, a->a_p, a->dt);
        if (a->bar) pthread_barrier_wait(a->bar);
        step_slab(a->u1, a->v1, a->u0, a->v0, a->nx, a->ny, a->nz, a->z0, a->z1, a->dx_c, a->dy_c, a->dz_c, a->k_p, a->a_p, a->dt);
        if (a->bar) pthread_barrier_wait(a->bar);
    }
    return NULL;
}

static void run_pool(
    float *u0, float *v0, float *u1, float *v1,
    int64_t nx, int64_t ny, int64_t nz, int64_t n_steps,
    float dx_c, float dy_c, float dz_c, float k_p, float a_p, float dt, int nw
) {
    if (nw == 1) {
        PoolArg a = { u0, v0, u1, v1, nx, ny, nz, 0, nz, n_steps, dx_c, dy_c, dz_c, k_p, a_p, dt, NULL };
        pool_worker(&a);
        return;
    }
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)nw);
    pthread_t th[64];
    PoolArg a[64];
    for (int w = 0; w < nw; w++) {
        a[w] = (PoolArg){ u0, v0, u1, v1, nx, ny, nz, (w * nz) / nw, ((w + 1) * nz) / nw, n_steps, dx_c, dy_c, dz_c, k_p, a_p, dt, &bar };
        pthread_create(&th[w], NULL, pool_worker, &a[w]);
    }
    for (int w = 0; w < nw; w++) pthread_join(th[w], NULL);
    pthread_barrier_destroy(&bar);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t nx = bench ? 128 : 64, ny = bench ? 128 : 64, nz = bench ? 64 : 32, n_steps = bench ? 64 : 32;
    int64_t plane = nx * ny, total = plane * nz;
    float dx_c = 1.0f, dy_c = 0.5f, dz_c = 0.5f, k_p = 8.0f, a_p = 0.125f, dt = 0.02f;

    float *u0 = calloc((size_t)total, sizeof(float)), *v0 = calloc((size_t)total, sizeof(float));
    float *u1 = calloc((size_t)total, sizeof(float)), *v1 = calloc((size_t)total, sizeof(float));

    int nt = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) nt = atoi(env);
    if (nt > 64) nt = 64;
    int nw = 1;
    while (nw * 2 <= nt && (nz % (nw * 2)) == 0) nw *= 2;

    step_slab(u0, v0, u1, v1, nx, ny, nz, 0, nz, dx_c, dy_c, dz_c, k_p, a_p, dt);
    double rest_err = 0.0;
    for (int64_t i = 0; i < total; i++) {
        double e = fabs(u1[i]) + fabs(v1[i]);
        if (e > rest_err) rest_err = e;
    }

    for (int64_t iz = 0; iz < nz; iz++) {
        for (int64_t iy = 0; iy < ny; iy++) {
            for (int64_t ix = 0; ix < nx; ix++) {
                int64_t i = iz * plane + iy * nx + ix;
                u0[i] = (ix < 12 && iy < ny / 2) ? 0.85f : 0.0f;
                v0[i] = (iy >= ny / 2 && iy < ny / 2 + 12) ? 0.5f : 0.0f;
            }
        }
    }

    double t0 = now_s();
    run_pool(u0, v0, u1, v1, nx, ny, nz, n_steps, dx_c, dy_c, dz_c, k_p, a_p, dt, nw);
    double dt_s = now_s() - t0;

    double u_sum = 0.0;
    int64_t excited = 0;
    for (int64_t i = 0; i < total; i++) {
        u_sum += u0[i];
        if (u0[i] > 0.5f) excited++;
    }
    double g_vs = ((double)total * (double)n_steps) / dt_s / 1e9;
    printf("cardiac_mono ok | grid=%ldx%ldx%ld steps=%ld | %.2f ms (%.2f G vox-steps/s) | rest_err=%.7f | excited=%ld | u_sum=%.1f\n",
           (long)nx, (long)ny, (long)nz, (long)n_steps, dt_s * 1000.0, g_vs, rest_err, (long)excited, u_sum);

    free(u0); free(v0); free(u1); free(v1);
    return 0;
}
