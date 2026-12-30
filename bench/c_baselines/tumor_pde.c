// Portable C11 3D Tumor Microenvironment Reaction-Diffusion PDE baseline.
// Exact grid, stencil, parameters, and output format matching examples/tumor_pde/main.goose.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static inline float clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

typedef struct {
    int64_t nx, ny, nz, z0, z1;
    const float *u_in, *c_in;
    float *u_out, *c_out;
    float r_u, r_c, rho_dt, delta_dt, supply_dt, uptake_dt;
} StepArg;

static void *step_worker(void *vp) {
    StepArg *a = (StepArg *)vp;
    int64_t nx = a->nx, ny = a->ny, nz = a->nz, plane = nx * ny;
    float r_u = a->r_u, r_c = a->r_c;
    float w0_u = 1.0f - 6.0f * r_u, w0_c = 1.0f - 6.0f * r_c;
    float rho_dt = a->rho_dt, delta_dt = a->delta_dt;
    float supply_dt = a->supply_dt, uptake_dt = a->uptake_dt;
    const float *restrict u_in = a->u_in;
    const float *restrict c_in = a->c_in;
    float *restrict u_out = a->u_out;
    float *restrict c_out = a->c_out;

    for (int64_t z = a->z0; z < a->z1; z++) {
        int64_t zm = z > 0 ? z - 1 : 0;
        int64_t zp = z + 1 < nz ? z + 1 : nz - 1;
        int64_t z_off = z * plane, zm_off = zm * plane, zp_off = zp * plane;
        for (int64_t y = 0; y < ny; y++) {
            int64_t ym = y > 0 ? y - 1 : 0;
            int64_t yp = y + 1 < ny ? y + 1 : ny - 1;
            int64_t row = z_off + y * nx;
            int64_t row_ym = z_off + ym * nx, row_yp = z_off + yp * nx;
            int64_t row_zm = zm_off + y * nx, row_zp = zp_off + y * nx;

            // Left boundary x = 0
            {
                float u0 = u_in[row], c0 = c_in[row];
                float nb_u = u0 + u_in[row + 1] + u_in[row_ym] + u_in[row_yp] + u_in[row_zm] + u_in[row_zp];
                float nb_c = c0 + c_in[row + 1] + c_in[row_ym] + c_in[row_yp] + c_in[row_zm] + c_in[row_zp];
                float ud = fmaf(w0_u, u0, r_u * nb_u);
                float cd = fmaf(w0_c, c0, r_c * nb_c);
                u_out[row] = clamp01(ud + rho_dt * cd * ud * (1.0f - ud) - delta_dt * (1.0f - cd) * ud);
                c_out[row] = clamp01(cd + supply_dt * (1.0f - cd) - uptake_dt * ud * cd);
            }
            // Vectorizable interior x in [1..nx-1)
            for (int64_t x = 1; x < nx - 1; x++) {
                float u0 = u_in[row + x], c0 = c_in[row + x];
                float nb_u = (u_in[row + x - 1] + u_in[row + x + 1])
                           + (u_in[row_ym + x] + u_in[row_yp + x])
                           + (u_in[row_zm + x] + u_in[row_zp + x]);
                float nb_c = (c_in[row + x - 1] + c_in[row + x + 1])
                           + (c_in[row_ym + x] + c_in[row_yp + x])
                           + (c_in[row_zm + x] + c_in[row_zp + x]);
                float ud = fmaf(w0_u, u0, r_u * nb_u);
                float cd = fmaf(w0_c, c0, r_c * nb_c);
                u_out[row + x] = clamp01(ud + rho_dt * cd * ud * (1.0f - ud) - delta_dt * (1.0f - cd) * ud);
                c_out[row + x] = clamp01(cd + supply_dt * (1.0f - cd) - uptake_dt * ud * cd);
            }
            // Right boundary x = nx - 1
            {
                int64_t rx = nx - 1;
                float u0 = u_in[row + rx], c0 = c_in[row + rx];
                float nb_u = u_in[row + rx - 1] + u0 + u_in[row_ym + rx] + u_in[row_yp + rx] + u_in[row_zm + rx] + u_in[row_zp + rx];
                float nb_c = c_in[row + rx - 1] + c0 + c_in[row_ym + rx] + c_in[row_yp + rx] + c_in[row_zm + rx] + c_in[row_zp + rx];
                float ud = fmaf(w0_u, u0, r_u * nb_u);
                float cd = fmaf(w0_c, c0, r_c * nb_c);
                u_out[row + rx] = clamp01(ud + rho_dt * cd * ud * (1.0f - ud) - delta_dt * (1.0f - cd) * ud);
                c_out[row + rx] = clamp01(cd + supply_dt * (1.0f - cd) - uptake_dt * ud * cd);
            }
        }
    }
    return NULL;
}

static void run_step(
    int64_t nx, int64_t ny, int64_t nz,
    const float *u_in, const float *c_in, float *u_out, float *c_out,
    float r_u, float r_c, float rho_dt, float delta_dt, float supply_dt, float uptake_dt, int nw
) {
    pthread_t th[16];
    StepArg args[16];
    for (int w = 0; w < nw; w++) {
        args[w].nx = nx; args[w].ny = ny; args[w].nz = nz;
        args[w].z0 = (w * nz) / nw; args[w].z1 = ((w + 1) * nz) / nw;
        args[w].u_in = u_in; args[w].c_in = c_in;
        args[w].u_out = u_out; args[w].c_out = c_out;
        args[w].r_u = r_u; args[w].r_c = r_c;
        args[w].rho_dt = rho_dt; args[w].delta_dt = delta_dt;
        args[w].supply_dt = supply_dt; args[w].uptake_dt = uptake_dt;
        if (w > 0) pthread_create(&th[w], NULL, step_worker, &args[w]);
    }
    step_worker(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int get_threads(void) {
    const char *env = getenv("GOOSE_THREADS");
    long n = env ? strtol(env, NULL, 10) : sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    return (int)n;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t nx = bench ? 128 : 64, ny = nx, nz = nx;
    int64_t n_vox = nx * ny * nz;
    int64_t n_steps = bench ? 40 : 16;
    int nw = get_threads();

    float *u_a = (float *)calloc((size_t)n_vox, sizeof(float));
    float *u_b = (float *)calloc((size_t)n_vox, sizeof(float));
    float *c_a = (float *)calloc((size_t)n_vox, sizeof(float));
    float *c_b = (float *)calloc((size_t)n_vox, sizeof(float));

    float cx = (float)nx * 0.5f, cy = (float)ny * 0.5f, cz = (float)nz * 0.5f;
    double mass0 = 0.0;
    for (int64_t z = 0; z < nz; z++) {
        for (int64_t y = 0; y < ny; y++) {
            for (int64_t x = 0; x < nx; x++) {
                float dx = (float)x - cx, dy = (float)y - cy, dz = (float)z - cz;
                float u0 = expf(-(dx * dx + dy * dy + dz * dz) * 0.02f);
                int64_t idx = (z * ny + y) * nx + x;
                u_a[idx] = u0;
                c_a[idx] = 1.0f - 0.3f * u0;
                mass0 += u0;
            }
        }
    }
    run_step(nx, ny, nz, u_a, c_a, u_b, c_b, 0.08f, 0.12f, 0.0f, 0.0f, 0.0f, 0.0f, nw);
    double mass1 = 0.0;
    for (int64_t i = 0; i < n_vox; i++) mass1 += u_b[i];
    double mass_err = fabs(mass1 - mass0) / (mass0 > 1.0 ? mass0 : 1.0);

    double t0 = now_sec();
    for (int64_t s = 0; s < n_steps; s++) {
        if (s % 2 == 0)
            run_step(nx, ny, nz, u_a, c_a, u_b, c_b, 0.06f, 0.12f, 0.04f, 0.02f, 0.03f, 0.05f, nw);
        else
            run_step(nx, ny, nz, u_b, c_b, u_a, c_a, 0.06f, 0.12f, 0.04f, 0.02f, 0.03f, 0.05f, nw);
    }
    double dt = now_sec() - t0;

    double tumor_mass = 0.0, o2_mean = 0.0;
    for (int64_t i = 0; i < n_vox; i++) { tumor_mass += u_a[i]; o2_mean += c_a[i]; }
    o2_mean /= (double)n_vox;
    double gvox = (double)(n_vox * n_steps) / dt / 1e9;
    printf("tumor_pde ok | grid=%lld^3 steps=%lld | %.2f ms (%.2f G vox-steps/s) | mass_err=%.7f | tumor_mass=%.1f | o2=%.4f\n",
           (long long)nx, (long long)n_steps, dt * 1000.0, gvox, mass_err, tumor_mass, o2_mean);
    free(u_a); free(u_b); free(c_a); free(c_b);
    return 0;
}
