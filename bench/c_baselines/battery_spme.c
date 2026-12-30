// Portable C11 + AVX-512/native baseline for examples/battery_spme.
// Mirrors examples/battery_spme/main.goose: 262,144 electrode particles x 16
// spherical radial shells x 256 timesteps (1.07B shell-steps) SPMe + Butler-Volmer.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SHELLS 16

typedef struct {
    float c_init[16];
    float c_e[16];
    float eta_app[16];
    float d_scale[16];
    float c_surf[16];
    float v_term[16];
} ParticlePack16;

static inline uint32_t bits_of_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float f32_of_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static inline float fast_sqrt_f32(float x) {
    float y0 = f32_of_bits(0x5f375a86u - (bits_of_f32(x) >> 1));
    float hx = 0.5f * x;
    float y1 = y0 * (1.5f - hx * y0 * y0);
    float y2 = y1 * (1.5f - hx * y1 * y1);
    return x * y2;
}

static inline float clamp_stoich(float x) {
    return x < 0.015625f ? 0.015625f : (x > 0.984375f ? 0.984375f : x);
}

typedef struct {
    ParticlePack16 *packs;
    int64_t p0, p1, n_steps;
    const float *area_d;
    const float *inv_vol;
    float dt;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ParticlePack16 *packs = wa->packs;
    const float *ad = wa->area_d;
    const float *iv = wa->inv_vol;
    float dt = wa->dt;
    int64_t n_steps = wa->n_steps;

    for (int64_t p = wa->p0; p < wa->p1; p++) {
        ParticlePack16 *restrict pk = &packs[p];
        float c[16][16];
        float sinh_u[16], dt_s[16];
        for (int l = 0; l < 16; l++) {
            float ci = pk->c_init[l];
            for (int k = 0; k < 16; k++) c[k][l] = ci;
            float u = pk->eta_app[l];
            float u2 = u * u;
            sinh_u[l] = u * (1.0f + u2 * (0.166656494140625f + u2 * 0.008331298828125f));
            dt_s[l] = dt * pk->d_scale[l];
        }
        for (int64_t s = 0; s < n_steps; s++) {
            for (int l = 0; l < 16; l++) {
                float j0 = fast_sqrt_f32((c[15][l] * (1.0f - c[15][l])) * pk->c_e[l]);
                float f_surf = 0.08f * j0 * sinh_u[l];
                float f[15];
                for (int k = 0; k < 15; k++) f[k] = ad[k] * (c[k + 1][l] - c[k][l]);
                float ds = dt_s[l];
                c[0][l] = clamp_stoich(c[0][l] + ds * iv[0] * f[0]);
                for (int k = 1; k < 15; k++) {
                    c[k][l] = clamp_stoich(c[k][l] + ds * iv[k] * (f[k] - f[k - 1]));
                }
                c[15][l] = clamp_stoich(c[15][l] + ds * iv[15] * (f_surf - f[14]));
            }
        }
        for (int l = 0; l < 16; l++) {
            float cs = c[15][l];
            pk->c_surf[l] = cs;
            pk->v_term[l] = 3.375f + 0.875f * cs - 0.125f * cs * cs + 0.0514f * pk->eta_app[l];
        }
    }
    return NULL;
}

static void ref_particle_f64(
    double ci, double ce, double u_eta, double ds,
    const float *ad, const float *iv, double dt, int64_t n_steps,
    double *out_c, double *out_v
) {
    double c[16];
    for (int k = 0; k < 16; k++) c[k] = ci;
    double u2 = u_eta * u_eta;
    double sinh_u = u_eta * (1.0 + u2 * (0.166656494140625 + u2 * 0.008331298828125));
    double dt_s = dt * ds;
    double f[16];
    for (int64_t s = 0; s < n_steps; s++) {
        double j0 = sqrt((c[15] * (1.0 - c[15])) * ce);
        for (int k = 0; k < 15; k++) f[k] = (double)ad[k] * (c[k + 1] - c[k]);
        f[15] = 0.08 * j0 * sinh_u;
        for (int k = 0; k < 16; k++) {
            double fin = k == 0 ? 0.0 : f[k - 1];
            double cn = c[k] + (dt_s * (double)iv[k]) * (f[k] - fin);
            if (cn < 0.015625) cn = 0.015625;
            if (cn > 0.984375) cn = 0.984375;
            c[k] = cn;
        }
    }
    *out_c = c[15];
    *out_v = 3.375 + 0.875 * c[15] - 0.125 * c[15] * c[15] + 0.0514 * u_eta;
}

static double check_li_conservation(const float *ad, const float *iv, const double *vol, float dt) {
    float c[16], f[15];
    double li0 = 0.0;
    for (int k = 0; k < 16; k++) { c[k] = 0.25f + 0.03f * (float)k; li0 += vol[k] * c[k]; }
    for (int s = 0; s < 64; s++) {
        for (int k = 0; k < 15; k++) f[k] = ad[k] * (c[k + 1] - c[k]);
        for (int k = 0; k < 16; k++) {
            float fin = k == 0 ? 0.0f : f[k - 1];
            float fout = k == 15 ? 0.0f : f[k];
            c[k] = clamp_stoich(c[k] + dt * iv[k] * (fout - fin));
        }
    }
    double li1 = 0.0;
    for (int k = 0; k < 16; k++) li1 += vol[k] * c[k];
    return fabs(li1 - li0) / (li0 > 1.0e-12 ? li0 : 1.0e-12);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t n_particles = bench ? 262144 : 4096;
    int64_t n_steps = bench ? 256 : 64;
    int64_t n_packs = n_particles / 16;

    float area_d[15], inv_vol[16];
    double vol[16];
    double dr = 1.0 / 16.0;
    for (int k = 0; k < 16; k++) {
        double r0 = k * dr, r1 = (k + 1) * dr;
        double vk = (r1 * r1 * r1 - r0 * r0 * r0) / 3.0;
        vol[k] = vk;
        inv_vol[k] = (float)(1.0 / (vk * 256.0));
        if (k < 15) area_d[k] = (float)(r1 * r1 / (dr * 16.0));
    }
    float dt = 0.002f;
    double li_err = check_li_conservation(area_d, inv_vol, vol, dt);

    ParticlePack16 *packs = (ParticlePack16 *)aligned_alloc(64, (size_t)n_packs * sizeof(ParticlePack16));
    uint64_t rng = 0xba77e271503e2026ULL;
    for (int64_t p = 0; p < n_packs; p++) {
        for (int l = 0; l < 16; l++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u0 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u1 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u2 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u3 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            packs[p].c_init[l] = 0.20f + 0.55f * u0;
            packs[p].c_e[l] = 0.70f + 0.60f * u1;
            packs[p].eta_app[l] = -1.2f + 2.4f * u2;
            packs[p].d_scale[l] = 0.60f + 0.80f * u3;
        }
    }

    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 64) n_threads = 64;
    int n_workers = 1;
    while (n_workers * 2 <= n_threads && (n_packs % (n_workers * 2)) == 0) n_workers *= 2;

    pthread_t th[64];
    WorkerArg wa[64];
    for (int iter = 0; iter < 2; iter++) {
        double t0 = now_s();
        for (int w = 0; w < n_workers; w++) {
            wa[w] = (WorkerArg){ packs, (w * n_packs) / n_workers, ((w + 1) * n_packs) / n_workers, n_steps, area_d, inv_vol, dt };
            if (n_workers == 1) worker_fn(&wa[w]);
            else pthread_create(&th[w], NULL, worker_fn, &wa[w]);
        }
        if (n_workers > 1) {
            for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
        }
        if (iter == 1) {
            double dt_s = now_s() - t0;
            double g_ss = ((double)n_particles * N_SHELLS * (double)n_steps) / dt_s / 1e9;
            double v_sum = 0.0;
            for (int64_t p = 0; p < n_packs; p++) {
                for (int l = 0; l < 16; l++) v_sum += packs[p].v_term[l];
            }
            double ref_max_err = 0.0;
            for (int64_t k = 0; k < 256; k++) {
                int64_t p = (k * 257) % n_packs;
                int l = (int)(k & 15);
                double rc, rv;
                ref_particle_f64(packs[p].c_init[l], packs[p].c_e[l], packs[p].eta_app[l], packs[p].d_scale[l], area_d, inv_vol, dt, n_steps, &rc, &rv);
                double ec = fabs((double)packs[p].c_surf[l] - rc);
                double ev = fabs((double)packs[p].v_term[l] - rv);
                if (ec > ref_max_err) ref_max_err = ec;
                if (ev > ref_max_err) ref_max_err = ev;
            }
            printf("battery_spme ok | particles=%ld shells=%d steps=%ld | %.2f ms (%.2f G shell-steps/s) | li_err=%.7f | ref_max_err=%.7f | v_avg=%.4f\n",
                   (long)n_particles, N_SHELLS, (long)n_steps, dt_s * 1000.0, g_ss, li_err, ref_max_err, v_sum / (double)n_particles);
        }
    }

    free(packs);
    return 0;
}
