// Portable C11 + AVX-512/native persistent-barrier baseline for examples/seismic_fdtd.
// Mirrors examples/seismic_fdtd/main.goose: 128x128x64 3D Virieux staggered-grid elastic FDTD.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    float *vx, *vy, *vz;
    float *sxx, *syy, *szz, *sxy, *sxz, *syz;
    const float *lam, *mu, *inv_rho;
    int64_t nx, ny, nz, z0, z1, n_steps, src_idx;
    float dt_dx;
    int wid;
    pthread_barrier_t *bar;
} PoolArg;

static void *pool_worker(void *arg) {
    PoolArg *a = (PoolArg *)arg;
    float *restrict vx = a->vx, *restrict vy = a->vy, *restrict vz = a->vz;
    float *restrict sxx = a->sxx, *restrict syy = a->syy, *restrict szz = a->szz;
    float *restrict sxy = a->sxy, *restrict sxz = a->sxz, *restrict syz = a->syz;
    const float *restrict lam = a->lam, *restrict mu = a->mu, *restrict inv_rho = a->inv_rho;
    int64_t nx = a->nx, ny = a->ny, nz = a->nz, plane = nx * ny;
    float dt_dx = a->dt_dx;

    for (int64_t step = 0; step < a->n_steps; step++) {
        if (a->wid == 0 && a->src_idx >= 0) {
            double tau = ((double)step - 10.0) * 0.18;
            double c = 3.141592653589793 * tau;
            float ricker = (float)((1.0 - 2.0 * c * c) * exp(-c * c));
            sxx[a->src_idx] += ricker * 10.0f;
            syy[a->src_idx] += ricker * 10.0f;
            szz[a->src_idx] += ricker * 10.0f;
        }
        if (a->bar) pthread_barrier_wait(a->bar);

        // Velocity update
        for (int64_t z = a->z0; z < a->z1; z++) {
            if (z == 0 || z == nz - 1) continue;
            float z_damp = (z < 6 || z >= nz - 6) ? 0.04f : 0.0f;
            int64_t zc = z * plane, zb = (z - 1) * plane;
            for (int64_t iy = 1; iy < ny - 1; iy++) {
                float damp = (iy < 6 || iy >= ny - 6) ? 0.04f : z_damp;
                float keep = 1.0f - damp;
                int64_t rc = zc + iy * nx, rs = zc + (iy - 1) * nx, rb = zb + iy * nx;
                for (int64_t ix = 1; ix < nx - 1; ix++) {
                    float coeff = dt_dx * inv_rho[rc + ix];
                    float div_x = (sxx[rc + ix + 1] - sxx[rc + ix]) + (sxy[rc + ix] - sxy[rs + ix]) + (sxz[rc + ix] - sxz[rb + ix]);
                    float div_y = (sxy[rc + ix] - sxy[rc + ix - 1]) + (syy[rc + ix] - syy[rs + ix]) + (syz[rc + ix] - syz[rb + ix]);
                    float div_z = (sxz[rc + ix] - sxz[rc + ix - 1]) + (syz[rc + ix] - syz[rs + ix]) + (szz[rc + ix] - szz[rb + ix]);
                    vx[rc + ix] = (vx[rc + ix] + coeff * div_x) * keep;
                    vy[rc + ix] = (vy[rc + ix] + coeff * div_y) * keep;
                    vz[rc + ix] = (vz[rc + ix] + coeff * div_z) * keep;
                }
            }
        }
        if (a->bar) pthread_barrier_wait(a->bar);

        // Stress update
        for (int64_t z = a->z0; z < a->z1; z++) {
            if (z == 0 || z == nz - 1) continue;
            int64_t zc = z * plane, zt = (z + 1) * plane;
            for (int64_t iy = 1; iy < ny - 1; iy++) {
                int64_t rc = zc + iy * nx, rn = zc + (iy + 1) * nx, rt = zt + iy * nx;
                for (int64_t ix = 1; ix < nx - 1; ix++) {
                    float l = lam[rc + ix], m = mu[rc + ix], tm = m + m;
                    float dvx_dx = vx[rc + ix] - vx[rc + ix - 1];
                    float dvy_dy = vy[rn + ix] - vy[rc + ix];
                    float dvz_dz = vz[rt + ix] - vz[rc + ix];
                    float div_v = dvx_dx + dvy_dy + dvz_dz;
                    sxx[rc + ix] += dt_dx * (tm * dvx_dx + l * div_v);
                    syy[rc + ix] += dt_dx * (tm * dvy_dy + l * div_v);
                    szz[rc + ix] += dt_dx * (tm * dvz_dz + l * div_v);
                    sxy[rc + ix] += dt_dx * (m * ((vx[rn + ix] - vx[rc + ix]) + (vy[rc + ix + 1] - vy[rc + ix])));
                    sxz[rc + ix] += dt_dx * (m * ((vx[rt + ix] - vx[rc + ix]) + (vz[rc + ix + 1] - vz[rc + ix])));
                    syz[rc + ix] += dt_dx * (m * ((vy[rt + ix] - vy[rc + ix]) + (vz[rn + ix] - vz[rc + ix])));
                }
            }
        }
        if (a->bar) pthread_barrier_wait(a->bar);
    }
    return NULL;
}

static void run_pool(
    float *vx, float *vy, float *vz,
    float *sxx, float *syy, float *szz, float *sxy, float *sxz, float *syz,
    const float *lam, const float *mu, const float *inv_rho,
    int64_t nx, int64_t ny, int64_t nz, int64_t n_steps, int64_t src_idx, float dt_dx, int nw
) {
    if (nw == 1) {
        PoolArg a = { vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, lam, mu, inv_rho, nx, ny, nz, 0, nz, n_steps, src_idx, dt_dx, 0, NULL };
        pool_worker(&a);
        return;
    }
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)nw);
    pthread_t th[64];
    PoolArg a[64];
    for (int w = 0; w < nw; w++) {
        a[w] = (PoolArg){ vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, lam, mu, inv_rho, nx, ny, nz,
                          (w * nz) / nw, ((w + 1) * nz) / nw, n_steps, src_idx, dt_dx, w, &bar };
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
    int64_t nx = bench ? 128 : 64, ny = bench ? 128 : 64, nz = bench ? 64 : 32, n_steps = bench ? 40 : 20;
    int64_t plane = nx * ny, total = plane * nz;
    float dt_dx = 0.06f;

    float *vx = calloc((size_t)total, sizeof(float)), *vy = calloc((size_t)total, sizeof(float)), *vz = calloc((size_t)total, sizeof(float));
    float *sxx = calloc((size_t)total, sizeof(float)), *syy = calloc((size_t)total, sizeof(float)), *szz = calloc((size_t)total, sizeof(float));
    float *sxy = calloc((size_t)total, sizeof(float)), *sxz = calloc((size_t)total, sizeof(float)), *syz = calloc((size_t)total, sizeof(float));
    float *lam = calloc((size_t)total, sizeof(float)), *mu = calloc((size_t)total, sizeof(float)), *inv_rho = calloc((size_t)total, sizeof(float)), *rho = calloc((size_t)total, sizeof(float));

    for (int64_t iz = 0; iz < nz; iz++) {
        int sed = iz < nz / 2;
        float r = sed ? 2.2f : 2.6f, vp = sed ? 3.5f : 5.5f, vs = sed ? 2.0f : 3.2f;
        float m_val = r * vs * vs, l_val = r * vp * vp - 2.0f * m_val, ir = 1.0f / r;
        for (int64_t i = 0; i < plane; i++) {
            rho[iz * plane + i] = r; inv_rho[iz * plane + i] = ir; mu[iz * plane + i] = m_val; lam[iz * plane + i] = l_val;
        }
    }

    int nt = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) nt = atoi(env);
    if (nt > 64) nt = 64;
    int nw = 1;
    while (nw * 2 <= nt && (nz % (nw * 2)) == 0) nw *= 2;

    run_pool(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, lam, mu, inv_rho, nx, ny, nz, 1, -1, dt_dx, nw);
    double eq_err = 0.0;
    for (int64_t i = 0; i < total; i++) {
        double e = fabs(vx[i]) + fabs(vy[i]) + fabs(vz[i]);
        if (e > eq_err) eq_err = e;
    }

    int64_t src_idx = (nz / 2) * plane + (ny / 2) * nx + (nx / 2);
    double t0 = now_s();
    run_pool(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, lam, mu, inv_rho, nx, ny, nz, n_steps, src_idx, dt_dx, nw);
    double dt_s = now_s() - t0;

    double ke = 0.0;
    for (int64_t i = 0; i < total; i++) ke += 0.5 * rho[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    double g_cs = ((double)total * (double)n_steps) / dt_s / 1e9;

    printf("seismic_fdtd ok | grid=%ldx%ldx%ld steps=%ld | %.2f ms (%.2f G cell-steps/s) | eq_err=%.7f | ke=%.2f\n",
           (long)nx, (long)ny, (long)nz, (long)n_steps, dt_s * 1000.0, g_cs, eq_err, ke);

    free(vx); free(vy); free(vz); free(sxx); free(syy); free(szz); free(sxy); free(sxz); free(syz);
    free(lam); free(mu); free(inv_rho); free(rho);
    return 0;
}
