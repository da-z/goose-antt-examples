// Portable C11 + AVX-512/native baseline for examples/tsunami_swe.
// Mirrors examples/tsunami_swe/main.goose: 512x512 2D nonlinear shallow-water
// tsunami solver (Audusse 2004 hydrostatic reconstruction + Kurganov-Petrova + Rusanov).

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define G_ACC 9.8125f
#define HALF_G 4.90625f

static inline uint32_t bits_of_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float f32_of_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static inline float fast_sqrt_pos(float x) {
    float xc = x < 1.0e-12f ? 1.0e-12f : x;
    float y0 = f32_of_bits(0x5f375a86u - (bits_of_f32(xc) >> 1));
    float hx = 0.5f * xc;
    float y1 = y0 * (1.5f - hx * y0 * y0);
    float y2 = y1 * (1.5f - hx * y1 * y1);
    return x <= 1.0e-12f ? 0.0f : xc * y2;
}

static inline float swe_z_star(float a, float b) { return a >= b ? a : b; }
static inline float swe_h_recon(float h, float z, float zs) { float d = h - (zs - z); return d > 0.0f ? d : 0.0f; }
static inline float swe_desing_vel(float hu, float h) { return (hu * h) / (h * h + 0.0009765625f); }
static inline float swe_rusanov_h(float hl, float ul, float hr, float ur, float s) {
    return 0.5f * ((hl * ul + hr * ur) - s * (hr - hl));
}
static inline float swe_rusanov_hu(float hl, float ul, float hr, float ur, float s) {
    float fl = hl * (ul * ul) + HALF_G * (hl * hl);
    float fr = hr * (ur * ur) + HALF_G * (hr * hr);
    return 0.5f * ((fl + fr) - s * (hr * ur - hl * ul));
}

typedef struct {
    float *h0, *hu0, *hv0, *h1, *hu1, *hv1;
    const float *z;
    int64_t nx, ny, y0, y1, n_steps;
    float dt_dx;
    pthread_barrier_t *bar;
} PoolArg;

static void step_rows(
    const float *restrict h_in, const float *restrict hu_in, const float *restrict hv_in,
    const float *restrict z,
    float *restrict h_out, float *restrict hu_out, float *restrict hv_out,
    int64_t nx, int64_t ny, int64_t y0, int64_t y1, float dt_dx
) {
    for (int64_t y = y0; y < y1; y++) {
        int64_t row = y * nx;
        if (y == 0 || y == ny - 1) {
            int64_t sy = (y == 0) ? 1 : ny - 2;
            for (int64_t ix = 0; ix < nx; ix++) {
                h_out[row + ix] = h_in[sy * nx + ix];
                hu_out[row + ix] = hu_in[sy * nx + ix];
                hv_out[row + ix] = -hv_in[sy * nx + ix];
            }
            continue;
        }
        const float *restrict hc_s = h_in + row;
        const float *restrict huc_s = hu_in + row;
        const float *restrict hvc_s = hv_in + row;
        const float *restrict zc_s = z + row;
        const float *restrict hs_s = h_in + (y - 1) * nx;
        const float *restrict hus_s = hu_in + (y - 1) * nx;
        const float *restrict hvs_s = hv_in + (y - 1) * nx;
        const float *restrict zs_s = z + (y - 1) * nx;
        const float *restrict hn_s = h_in + (y + 1) * nx;
        const float *restrict hun_s = hu_in + (y + 1) * nx;
        const float *restrict hvn_s = hv_in + (y + 1) * nx;
        const float *restrict zn_s = z + (y + 1) * nx;
        float *restrict ho_s = h_out + row;
        float *restrict huo_s = hu_out + row;
        float *restrict hvo_s = hv_out + row;

        for (int64_t ix = 1; ix < nx - 1; ix++) {
            float hc = hc_s[ix], huc = huc_s[ix], hvc = hvc_s[ix], zc = zc_s[ix];
            float uc = swe_desing_vel(huc, hc), vc = swe_desing_vel(hvc, hc);

            float hw = hc_s[ix - 1], uw = swe_desing_vel(huc_s[ix - 1], hw), vw = swe_desing_vel(hvc_s[ix - 1], hw), zw = zc_s[ix - 1];
            float zsw = swe_z_star(zw, zc);
            float hwl = swe_h_recon(hw, zw, zsw), hwr = swe_h_recon(hc, zc, zsw);
            float swa = fabsf(uw) + fast_sqrt_pos(G_ACC * hwl), swb = fabsf(uc) + fast_sqrt_pos(G_ACC * hwr);
            float sw = swa > swb ? swa : swb;
            float fw_h = swe_rusanov_h(hwl, uw, hwr, uc, sw);
            float fw_hu = swe_rusanov_hu(hwl, uw, hwr, uc, sw);
            float fw_hv = 0.5f * ((hwl * uw * vw + hwr * uc * vc) - sw * (hwr * vc - hwl * vw));

            float he = hc_s[ix + 1], ue = swe_desing_vel(huc_s[ix + 1], he), ve = swe_desing_vel(hvc_s[ix + 1], he), ze = zc_s[ix + 1];
            float zse = swe_z_star(zc, ze);
            float hel = swe_h_recon(hc, zc, zse), her = swe_h_recon(he, ze, zse);
            float sea = fabsf(uc) + fast_sqrt_pos(G_ACC * hel), seb = fabsf(ue) + fast_sqrt_pos(G_ACC * her);
            float se = sea > seb ? sea : seb;
            float fe_h = swe_rusanov_h(hel, uc, her, ue, se);
            float fe_hu = swe_rusanov_hu(hel, uc, her, ue, se);
            float fe_hv = 0.5f * ((hel * uc * vc + her * ue * ve) - se * (her * ve - hel * vc));

            float hs = hs_s[ix], us = swe_desing_vel(hus_s[ix], hs), vs = swe_desing_vel(hvs_s[ix], hs), zs = zs_s[ix];
            float zss = swe_z_star(zs, zc);
            float hsl = swe_h_recon(hs, zs, zss), hsr = swe_h_recon(hc, zc, zss);
            float ssa = fabsf(vs) + fast_sqrt_pos(G_ACC * hsl), ssb = fabsf(vc) + fast_sqrt_pos(G_ACC * hsr);
            float ss = ssa > ssb ? ssa : ssb;
            float fs_h = swe_rusanov_h(hsl, vs, hsr, vc, ss);
            float fs_hv = swe_rusanov_hu(hsl, vs, hsr, vc, ss);
            float fs_hu = 0.5f * ((hsl * us * vs + hsr * uc * vc) - ss * (hsr * uc - hsl * us));

            float hn = hn_s[ix], un = swe_desing_vel(hun_s[ix], hn), vn = swe_desing_vel(hvn_s[ix], hn), zn = zn_s[ix];
            float zsn = swe_z_star(zc, zn);
            float hnl = swe_h_recon(hc, zc, zsn), hnr = swe_h_recon(hn, zn, zsn);
            float sna = fabsf(vc) + fast_sqrt_pos(G_ACC * hnl), snb = fabsf(vn) + fast_sqrt_pos(G_ACC * hnr);
            float sn = sna > snb ? sna : snb;
            float fn_h = swe_rusanov_h(hnl, vc, hnr, vn, sn);
            float fn_hv = swe_rusanov_hu(hnl, vc, hnr, vn, sn);
            float fn_hu = 0.5f * ((hnl * uc * vc + hnr * un * vn) - sn * (hnr * un - hnl * uc));

            float src_x = HALF_G * (hel * hel - hwr * hwr);
            float src_y = HALF_G * (hnl * hnl - hsr * hsr);
            float raw_h = hc - dt_dx * ((fe_h - fw_h) + (fn_h - fs_h));
            float h_new = raw_h > 0.0f ? raw_h : 0.0f;
            ho_s[ix] = h_new;
            huo_s[ix] = h_new <= 1.0e-6f ? 0.0f : (huc - dt_dx * ((fe_hu - fw_hu) + (fn_hu - fs_hu) - src_x));
            hvo_s[ix] = h_new <= 1.0e-6f ? 0.0f : (hvc - dt_dx * ((fe_hv - fw_hv) + (fn_hv - fs_hv) - src_y));
        }
        ho_s[0] = ho_s[1]; huo_s[0] = -huo_s[1]; hvo_s[0] = hvo_s[1];
        ho_s[nx - 1] = ho_s[nx - 2]; huo_s[nx - 1] = -huo_s[nx - 2]; hvo_s[nx - 1] = hvo_s[nx - 2];
    }
}

static void *pool_worker(void *arg) {
    PoolArg *pa = (PoolArg *)arg;
    for (int64_t s = 0; s < pa->n_steps; s += 2) {
        step_rows(pa->h0, pa->hu0, pa->hv0, pa->z, pa->h1, pa->hu1, pa->hv1,
                  pa->nx, pa->ny, pa->y0, pa->y1, pa->dt_dx);
        if (pa->bar) pthread_barrier_wait(pa->bar);
        step_rows(pa->h1, pa->hu1, pa->hv1, pa->z, pa->h0, pa->hu0, pa->hv0,
                  pa->nx, pa->ny, pa->y0, pa->y1, pa->dt_dx);
        if (pa->bar) pthread_barrier_wait(pa->bar);
    }
    return NULL;
}

static void run_steps(
    float *h0, float *hu0, float *hv0,
    float *h1, float *hu1, float *hv1,
    const float *z,
    int64_t nx, int64_t ny, int64_t n_steps, float dt_dx, int n_workers
) {
    if (n_workers == 1) {
        PoolArg pa = { h0, hu0, hv0, h1, hu1, hv1, z, nx, ny, 0, ny, n_steps, dt_dx, NULL };
        pool_worker(&pa);
        return;
    }
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)n_workers);
    pthread_t th[64];
    PoolArg pa[64];
    for (int w = 0; w < n_workers; w++) {
        pa[w] = (PoolArg){
            h0, hu0, hv0, h1, hu1, hv1, z, nx, ny,
            (w * ny) / n_workers, ((w + 1) * ny) / n_workers,
            n_steps, dt_dx, &bar
        };
        pthread_create(&th[w], NULL, pool_worker, &pa[w]);
    }
    for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
    pthread_barrier_destroy(&bar);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t nx = bench ? 512 : 128, ny = bench ? 512 : 128, n_steps = bench ? 128 : 64;
    int64_t n_cells = nx * ny;
    float dt_dx = 0.015f;

    float *z = (float *)calloc((size_t)n_cells, sizeof(float));
    float *h0 = (float *)calloc((size_t)n_cells, sizeof(float));
    float *hu0 = (float *)calloc((size_t)n_cells, sizeof(float));
    float *hv0 = (float *)calloc((size_t)n_cells, sizeof(float));
    float *h1 = (float *)calloc((size_t)n_cells, sizeof(float));
    float *hu1 = (float *)calloc((size_t)n_cells, sizeof(float));
    float *hv1 = (float *)calloc((size_t)n_cells, sizeof(float));

    for (int64_t iy = 0; iy < ny; iy++) {
        double yf = (double)iy / (double)ny;
        for (int64_t ix = 0; ix < nx; ix++) {
            double xf = (double)ix / (double)nx;
            double dx = xf - 0.55, dy = yf - 0.45;
            z[iy * nx + ix] = (float)(-18.0 + 22.0 * yf + 5.0 * exp(-40.0 * (dx * dx + dy * dy)));
        }
    }
    for (int64_t ix = 0; ix < nx; ix++) { z[ix] = z[nx + ix]; z[(ny - 1) * nx + ix] = z[(ny - 2) * nx + ix]; }
    for (int64_t iy = 0; iy < ny; iy++) { z[iy * nx] = z[iy * nx + 1]; z[iy * nx + nx - 1] = z[iy * nx + nx - 2]; }

    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 64) n_threads = 64;
    int n_workers = 1;
    while (n_workers * 2 <= n_threads && (ny % (n_workers * 2)) == 0) n_workers *= 2;

    for (int64_t i = 0; i < n_cells; i++) { h0[i] = -z[i] > 0.0f ? -z[i] : 0.0f; }
    run_steps(h0, hu0, hv0, h1, hu1, hv1, z, nx, ny, 16, dt_dx, n_workers);
    double lake_err = 0.0;
    for (int64_t i = 0; i < n_cells; i++) {
        double exp_h = -z[i] > 0.0f ? -z[i] : 0.0;
        double e = fabs((double)h0[i] - exp_h);
        if (e > lake_err) lake_err = e;
    }

    double vol_init = 0.0;
    for (int64_t iy = 0; iy < ny; iy++) {
        double yf = (double)iy / (double)ny;
        for (int64_t ix = 0; ix < nx; ix++) {
            double xf = (double)ix / (double)nx;
            int64_t i = iy * nx + ix;
            double dx = xf - 0.35, dy = yf - 0.30;
            double uplift = 3.5 * exp(-80.0 * (dx * dx + dy * dy));
            float bh = -z[i] > 0.0f ? (-z[i] + (float)uplift) : 0.0f;
            h0[i] = bh; hu0[i] = 0.0f; hv0[i] = 0.0f;
            if (ix > 0 && ix < nx - 1 && iy > 0 && iy < ny - 1) vol_init += bh;
        }
    }

    double t0 = now_s();
    run_steps(h0, hu0, hv0, h1, hu1, hv1, z, nx, ny, n_steps, dt_dx, n_workers);
    double dt_s = now_s() - t0;

    double vol_final = 0.0;
    for (int64_t iy = 1; iy < ny - 1; iy++) {
        for (int64_t ix = 1; ix < nx - 1; ix++) vol_final += h0[iy * nx + ix];
    }
    double vol_err = fabs(vol_final - vol_init) / (vol_init > 1.0 ? vol_init : 1.0);
    double g_cs = ((double)n_cells * (double)n_steps) / dt_s / 1e9;

    printf("tsunami_swe ok | grid=%ldx%ld steps=%ld | %.2f ms (%.2f G cell-steps/s) | lake_err=%.7f | vol_err=%.7f | vol=%.1f\n",
           (long)nx, (long)ny, (long)n_steps, dt_s * 1000.0, g_cs, lake_err, vol_err, vol_final);

    free(z); free(h0); free(hu0); free(hv0); free(h1); free(hu1); free(hv1);
    return 0;
}
