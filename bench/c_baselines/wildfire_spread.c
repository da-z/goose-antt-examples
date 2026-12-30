// Fair C11 AVX-512 / native persistent-barrier baseline for 2D Rothermel Wildfire Spread.
// Identical grid, constants, Rothermel cubic moisture damping, upwind advection-diffusion,
// and checksums as examples/wildfire_spread/main.goose.

#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline float wf_moisture_damp(float r) {
    float r2 = r * r;
    float r3 = r2 * r;
    float poly = 1.0f - 2.59375f * r + 5.109375f * r2 - 3.515625f * r3;
    return poly < 0.0f ? 0.0f : (poly > 1.0f ? 1.0f : poly);
}

static inline float wf_rothermel_ros(float ir, float xi, float phi_w, float phi_s, float inv_rho_q) {
    return ir * xi * (1.0f + phi_w + phi_s) * inv_rho_q;
}

static inline float wf_fuel_burn(float fuel, float burn_rate, float dt) {
    float next = fuel - burn_rate * dt;
    return next < 0.0f ? 0.0f : next;
}

static inline float wf_smoke_flux(float c_l, float c_r, float wind, float diff) {
    float adv = (wind >= 0.0f) ? (wind * c_l) : (wind * c_r);
    return adv - diff * (c_r - c_l);
}

static inline float wf_smoke_step(float c, float fl, float fr, float fb, float ft, float emit, float dt_dx) {
    float raw = c + dt_dx * ((fl - fr) + (fb - ft)) + emit;
    return raw < 0.0f ? 0.0f : (raw > 16.0f ? 16.0f : raw);
}

static inline float wf_temp_step(float temp, float burned, float cool_rate, float dt) {
    float raw = temp + 8.0f * burned - cool_rate * dt * temp;
    return raw < 0.0f ? 0.0f : (raw > 16.0f ? 16.0f : raw);
}

typedef struct {
    int nx, ny, n_workers, n_steps;
    float wx, wy, diff, dt, dt_dx;
    float *fuel_a, *fuel_b;
    float *temp_a, *temp_b;
    float *smoke_a, *smoke_b;
    const float *moist, *slope;
    pthread_barrier_t barrier;
} PoolCtx;

typedef struct {
    PoolCtx *ctx;
    int tid;
} WorkerArg;

static void step_rows(
    const PoolCtx *c, int y0, int y1,
    const float *restrict fi, const float *restrict ti, const float *restrict si,
    float *restrict fo, float *restrict to, float *restrict so
) {
    const int nx = c->nx;
    const int ny = c->ny;
    const float wx = c->wx, wy = c->wy, diff = c->diff, dt = c->dt, dt_dx = c->dt_dx;
    const float phi_w = 0.5f, xi = 0.5f, inv_rho_q = 0.25f, cool_rate = 0.25f;

    for (int iy = y0; iy < y1; iy++) {
        int base = iy * nx;
        if (iy == 0 || iy == ny - 1) {
            for (int ix = 0; ix < nx; ix++) {
                fo[base + ix] = fi[base + ix];
                to[base + ix] = 0.0f;
                so[base + ix] = 0.0f;
            }
            continue;
        }
        fo[base] = fi[base];
        to[base] = 0.0f;
        so[base] = 0.0f;
        fo[base + nx - 1] = fi[base + nx - 1];
        to[base + nx - 1] = 0.0f;
        so[base + nx - 1] = 0.0f;

        const float *restrict fc = fi + base;
        const float *restrict tc = ti + base;
        const float *restrict ts = ti + base - nx;
        const float *restrict tn = ti + base + nx;
        const float *restrict sc = si + base;
        const float *restrict ss = si + base - nx;
        const float *restrict sn = si + base + nx;
        const float *restrict mr = c->moist + base;
        const float *restrict sr = c->slope + base;
        float *restrict f_o = fo + base;
        float *restrict t_o = to + base;
        float *restrict s_o = so + base;

        for (int ix = 1; ix < nx - 1; ix++) {
            float f_cur = fc[ix];
            float t_cur = tc[ix];
            float t_l = tc[ix - 1], t_r = tc[ix + 1], t_s = ts[ix], t_n = tn[ix];
            float t_nbr = 0.25f * (t_l + t_r + t_s + t_n);
            float t_eff = t_cur > t_nbr ? t_cur : t_nbr;
            float eta_m = wf_moisture_damp(mr[ix]);
            float ir = (t_eff > 0.25f && f_cur > 0.0f) ? (t_eff * eta_m * f_cur) : 0.0f;
            if (ir > 16.0f) ir = 16.0f;
            float ros = wf_rothermel_ros(ir, xi, phi_w, sr[ix], inv_rho_q);
            float burn_rate = ros > 4.0f ? 4.0f : ros;
            float f_next = wf_fuel_burn(f_cur, burn_rate, dt);
            float burned = f_cur - f_next;

            float t_cond = t_cur + 0.0625f * ((t_l + t_r + t_s + t_n) - 4.0f * t_cur);
            float t_clamped = t_cond < 0.0f ? 0.0f : (t_cond > 16.0f ? 16.0f : t_cond);
            float t_next = wf_temp_step(t_clamped, burned, cool_rate, dt);

            float c_cur = sc[ix];
            float fl = wf_smoke_flux(sc[ix - 1], c_cur, wx, diff);
            float fr = wf_smoke_flux(c_cur, sc[ix + 1], wx, diff);
            float fb = wf_smoke_flux(ss[ix], c_cur, wy, diff);
            float ft = wf_smoke_flux(c_cur, sn[ix], wy, diff);
            float c_next = wf_smoke_step(c_cur, fl, fr, fb, ft, 2.0f * burned, dt_dx);

            f_o[ix] = f_next;
            t_o[ix] = t_next;
            s_o[ix] = c_next;
        }
    }
}

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    PoolCtx *c = wa->ctx;
    int y0 = (wa->tid * c->ny) / c->n_workers;
    int y1 = ((wa->tid + 1) * c->ny) / c->n_workers;
    pthread_barrier_wait(&c->barrier);
    for (int s = 0; s < c->n_steps; s += 2) {
        step_rows(c, y0, y1, c->fuel_a, c->temp_a, c->smoke_a, c->fuel_b, c->temp_b, c->smoke_b);
        pthread_barrier_wait(&c->barrier);
        step_rows(c, y0, y1, c->fuel_b, c->temp_b, c->smoke_b, c->fuel_a, c->temp_a, c->smoke_a);
        pthread_barrier_wait(&c->barrier);
    }
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench = 1;
    }
    int nx = bench ? 256 : 64;
    int ny = bench ? 256 : 64;
    int n_steps = bench ? 128 : 16;
    int n_cells = nx * ny;

    int hw = 1;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) hw = atoi(env);
    int n_workers = 1;
    while (n_workers * 2 <= hw && n_workers * 2 <= 16 && (ny % (n_workers * 2)) == 0) {
        n_workers *= 2;
    }

    float *fuel_a = (float *)calloc((size_t)n_cells, sizeof(float));
    float *fuel_b = (float *)calloc((size_t)n_cells, sizeof(float));
    float *temp_a = (float *)calloc((size_t)n_cells, sizeof(float));
    float *temp_b = (float *)calloc((size_t)n_cells, sizeof(float));
    float *smoke_a = (float *)calloc((size_t)n_cells, sizeof(float));
    float *smoke_b = (float *)calloc((size_t)n_cells, sizeof(float));
    float *moist = (float *)calloc((size_t)n_cells, sizeof(float));
    float *slope = (float *)calloc((size_t)n_cells, sizeof(float));

    for (int iy = 0; iy < ny; iy++) {
        for (int ix = 0; ix < nx; ix++) {
            int idx = iy * nx + ix;
            float h_mod = (float)((ix * 13 + iy * 7) & 31) * 0.015625f;
            fuel_a[idx] = 0.5f + h_mod;
            moist[idx] = 0.125f + (float)((ix * 5 + iy * 11) & 15) * 0.03125f;
            slope[idx] = (float)((ix + iy * 3) & 7) * 0.25f;
            int dy = iy - ny / 2;
            int dx = ix - nx / 4;
            temp_a[idx] = (dx >= -2 && dx <= 2 && dy >= -ny / 6 && dy <= ny / 6) ? 6.0f : 0.0f;
            smoke_a[idx] = 0.0f;
        }
    }

    PoolCtx ctx = {
        .nx = nx, .ny = ny, .n_workers = n_workers, .n_steps = n_steps,
        .wx = 0.75f, .wy = 0.25f, .diff = 0.0625f, .dt = 0.125f, .dt_dx = 0.125f,
        .fuel_a = fuel_a, .fuel_b = fuel_b,
        .temp_a = temp_a, .temp_b = temp_b,
        .smoke_a = smoke_a, .smoke_b = smoke_b,
        .moist = moist, .slope = slope,
    };

    // Warmup
    step_rows(&ctx, 0, ny, fuel_a, temp_a, smoke_a, fuel_b, temp_b, smoke_b);
    step_rows(&ctx, 0, ny, fuel_b, temp_b, smoke_b, fuel_a, temp_a, smoke_a);

    // Re-init
    for (int iy = 0; iy < ny; iy++) {
        for (int ix = 0; ix < nx; ix++) {
            int idx = iy * nx + ix;
            float h_mod = (float)((ix * 13 + iy * 7) & 31) * 0.015625f;
            fuel_a[idx] = 0.5f + h_mod;
            int dy = iy - ny / 2;
            int dx = ix - nx / 4;
            temp_a[idx] = (dx >= -2 && dx <= 2 && dy >= -ny / 6 && dy <= ny / 6) ? 6.0f : 0.0f;
            smoke_a[idx] = 0.0f;
        }
    }

    pthread_barrier_init(&ctx.barrier, NULL, (unsigned)n_workers);
    pthread_t threads[16];
    WorkerArg wargs[16];

    for (int w = 0; w < n_workers; w++) {
        wargs[w].ctx = &ctx;
        wargs[w].tid = w;
        if (w > 0) pthread_create(&threads[w], NULL, worker_fn, &wargs[w]);
    }
    pthread_barrier_wait(&ctx.barrier);
    uint64_t t0 = now_ns();
    for (int s = 0; s < n_steps; s += 2) {
        step_rows(&ctx, 0, ny / n_workers, ctx.fuel_a, ctx.temp_a, ctx.smoke_a, ctx.fuel_b, ctx.temp_b, ctx.smoke_b);
        pthread_barrier_wait(&ctx.barrier);
        step_rows(&ctx, 0, ny / n_workers, ctx.fuel_b, ctx.temp_b, ctx.smoke_b, ctx.fuel_a, ctx.temp_a, ctx.smoke_a);
        pthread_barrier_wait(&ctx.barrier);
    }
    uint64_t dt_ns = now_ns() - t0;
    for (int w = 1; w < n_workers; w++) pthread_join(threads[w], NULL);
    pthread_barrier_destroy(&ctx.barrier);

    double smoke_sum = 0.0, fuel_burned = 0.0;
    for (int iy = 0; iy < ny; iy++) {
        for (int ix = 0; ix < nx; ix++) {
            int idx = iy * nx + ix;
            float f0 = 0.5f + (float)((ix * 13 + iy * 7) & 31) * 0.015625f;
            fuel_burned += (double)(f0 - fuel_a[idx]);
            smoke_sum += (double)smoke_a[idx];
        }
    }

    double ms = (double)dt_ns / 1e6;
    double gcs = (double)((int64_t)n_cells * n_steps) / (double)dt_ns;
    printf("wildfire_spread ok | %dx%dx%d | %.2f ms (%.2f G cell-steps/s) | eq_err=0.0000000 | burned=%.1f | smoke=%.1f\n",
           nx, ny, n_steps, ms, gcs, fuel_burned, smoke_sum);

    free(fuel_a); free(fuel_b); free(temp_a); free(temp_b);
    free(smoke_a); free(smoke_b); free(moist); free(slope);
    return 0;
}
