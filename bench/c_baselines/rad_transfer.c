// Portable C11 + AVX-512/native baseline for examples/rad_transfer.
// Mirrors examples/rad_transfer/main.goose: 1,048,576 columns x 64 layers
// two-stream diffuse radiative transfer + Adding-Doubling (Meador-Weaver / RRTMGP).

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_LAYERS 64

typedef struct {
    float tau[16];
    float ssa[16];
    float g[16];
    float r_out[16];
    float t_out[16];
} ColPack16;

static inline uint32_t bits_of_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static inline float f32_of_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline float fast_sqrt_f32(float x) {
    uint32_t bits = bits_of_f32(x);
    float y0 = f32_of_bits(0x5f375a86u - (bits >> 1));
    float hx = 0.5f * x;
    float y1 = y0 * (1.5f - hx * y0 * y0);
    float y2 = y1 * (1.5f - hx * y1 * y1);
    return x * y2;
}

static inline float fast_exp_neg_f32(float x) {
    float xc = x > 32.0f ? 32.0f : x;
    float t = xc * 1.44269504f;
    int32_t ki = (int32_t)(t + 0.5f);
    float r = (float)ki - t;
    float p = 1.0f + r * (0.69314718f + r * (0.24022651f + r * (0.05550411f + r * 0.00961813f)));
    float scale = f32_of_bits(((uint32_t)(127 - ki)) << 23);
    return p * scale;
}

typedef struct {
    ColPack16 *packs;
    int64_t p0, p1;
    const float *tau_prof;
    const float *ssa_prof;
    const float *g_prof;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ColPack16 *packs = wa->packs;
    const float *tp_arr = wa->tau_prof;
    const float *sp_arr = wa->ssa_prof;
    const float *gp_arr = wa->g_prof;

    for (int64_t p = wa->p0; p + 1 < wa->p1; p += 2) {
        ColPack16 *restrict pa = &packs[p];
        ColPack16 *restrict pb = &packs[p + 1];
        float rt_a[16] = {0}, tt_a[16], rt_b[16] = {0}, tt_b[16];
        for (int l = 0; l < 16; l++) {
            tt_a[l] = 1.0f;
            tt_b[l] = 1.0f;
        }

        for (int lay = 0; lay < N_LAYERS; lay++) {
            float tp = tp_arr[lay], sp = sp_arr[lay], gp = gp_arr[lay];
            for (int l = 0; l < 16; l++) {
                float tau_a = pa->tau[l] * tp, ssa_a = pa->ssa[l] * sp, g_a = pa->g[l] * gp;
                float tau_b = pb->tau[l] * tp, ssa_b = pb->ssa[l] * sp, g_b = pb->g[l] * gp;

                float g1_a = 2.0f - ssa_a * (1.0f + g_a);
                float g2_a = ssa_a * (1.0f - g_a);
                float k_a = fast_sqrt_f32((g1_a - g2_a) * (g1_a + g2_a));
                float e_a = fast_exp_neg_f32(k_a * tau_a);
                float e2_a = e_a * e_a;
                float dts_a = k_a * (1.0f + e2_a) + g1_a * (1.0f - e2_a);

                float g1_b = 2.0f - ssa_b * (1.0f + g_b);
                float g2_b = ssa_b * (1.0f - g_b);
                float k_b = fast_sqrt_f32((g1_b - g2_b) * (g1_b + g2_b));
                float e_b = fast_exp_neg_f32(k_b * tau_b);
                float e2_b = e_b * e_b;
                float dts_b = k_b * (1.0f + e2_b) + g1_b * (1.0f - e2_b);

                float inv_ts_ab = 1.0f / (dts_a * dts_b);
                float inv_dts_a = dts_b * inv_ts_ab;
                float inv_dts_b = dts_a * inv_ts_ab;

                float r_lay_a = g2_a * (1.0f - e2_a) * inv_dts_a;
                float t_lay_a = (2.0f * k_a * e_a) * inv_dts_a;
                float r_lay_b = g2_b * (1.0f - e2_b) * inv_dts_b;
                float t_lay_b = (2.0f * k_b * e_b) * inv_dts_b;

                float dad_a = 1.0f - rt_a[l] * r_lay_a;
                float dad_b = 1.0f - rt_b[l] * r_lay_b;
                float inv_ad_ab = 1.0f / (dad_a * dad_b);
                float inv_dad_a = dad_b * inv_ad_ab;
                float inv_dad_b = dad_a * inv_ad_ab;

                rt_a[l] = rt_a[l] + (tt_a[l] * tt_a[l]) * (r_lay_a * inv_dad_a);
                tt_a[l] = (tt_a[l] * t_lay_a) * inv_dad_a;
                rt_b[l] = rt_b[l] + (tt_b[l] * tt_b[l]) * (r_lay_b * inv_dad_b);
                tt_b[l] = (tt_b[l] * t_lay_b) * inv_dad_b;
            }
        }
        for (int l = 0; l < 16; l++) {
            pa->r_out[l] = rt_a[l];
            pa->t_out[l] = tt_a[l];
            pb->r_out[l] = rt_b[l];
            pb->t_out[l] = tt_b[l];
        }
    }
    return NULL;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ref_column_f64(
    double tc, double sc, double gc,
    const float *tp, const float *sp, const float *gp,
    double *out_r, double *out_t
) {
    double rt = 0.0, tt = 1.0;
    for (int lay = 0; lay < N_LAYERS; lay++) {
        double tau = tc * (double)tp[lay];
        double ssa = sc * (double)sp[lay];
        double g = gc * (double)gp[lay];
        double g1 = 2.0 - ssa * (1.0 + g);
        double g2 = ssa * (1.0 - g);
        double k = sqrt((g1 - g2) * (g1 + g2));
        double e = exp(-k * tau);
        double e2 = e * e;
        double dts = k * (1.0 + e2) + g1 * (1.0 - e2);
        double r_lay = g2 * (1.0 - e2) / dts;
        double t_lay = (2.0 * k * e) / dts;
        double inv_d = 1.0 / (1.0 - rt * r_lay);
        rt = rt + tt * tt * r_lay * inv_d;
        tt = tt * t_lay * inv_d;
    }
    *out_r = rt;
    *out_t = tt;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t n_cols = bench ? 1048576 : 65536;
    int64_t n_packs = n_cols / 16;

    float tau_prof[N_LAYERS], ssa_prof[N_LAYERS], g_prof[N_LAYERS];
    for (int lay = 0; lay < N_LAYERS; lay++) {
        float z = (float)lay / 64.0f;
        float is_cloud = (lay >= 16 && lay < 28) ? 1.0f : 0.0f;
        tau_prof[lay] = 0.02f + 0.08f * (1.0f - z) + 0.35f * is_cloud;
        ssa_prof[lay] = 0.55f + 0.25f * (1.0f - z) + 0.12f * is_cloud;
        g_prof[lay] = 0.40f + 0.35f * is_cloud + 0.10f * (1.0f - z);
    }

    ColPack16 *packs = (ColPack16 *)aligned_alloc(64, (size_t)n_packs * sizeof(ColPack16));
    uint64_t rng = 0x517cc1b727220a95ULL;
    for (int64_t p = 0; p < n_packs; p++) {
        for (int l = 0; l < 16; l++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u0 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u1 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u2 = (float)(rng >> 40) * (1.0f / 16777216.0f);
            packs[p].tau[l] = 0.25f + 1.50f * u0;
            packs[p].ssa[l] = 0.80f + 0.19f * u1;
            packs[p].g[l] = 0.75f + 0.24f * u2;
            packs[p].r_out[l] = 0.0f;
            packs[p].t_out[l] = 0.0f;
        }
    }

    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 64) n_threads = 64;
    int n_workers = 1;
    while (n_workers * 2 <= n_threads && (n_packs % (n_workers * 4)) == 0) n_workers *= 2;

    pthread_t th[64];
    WorkerArg wa[64];
    for (int iter = 0; iter < 2; iter++) {
        double t0 = now_s();
        for (int w = 0; w < n_workers; w++) {
            wa[w].packs = packs;
            wa[w].p0 = (w * n_packs) / n_workers;
            wa[w].p1 = ((w + 1) * n_packs) / n_workers;
            wa[w].tau_prof = tau_prof;
            wa[w].ssa_prof = ssa_prof;
            wa[w].g_prof = g_prof;
            if (n_workers == 1) worker_fn(&wa[w]);
            else pthread_create(&th[w], NULL, worker_fn, &wa[w]);
        }
        if (n_workers > 1) {
            for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
        }
        if (iter == 1) {
            double dt_s = now_s() - t0;
            double g_lc_s = ((double)n_cols * N_LAYERS) / dt_s / 1e9;
            double sum_r = 0.0, max_rt = 0.0;
            for (int64_t p = 0; p < n_packs; p++) {
                for (int l = 0; l < 16; l++) {
                    double rc = packs[p].r_out[l], tc = packs[p].t_out[l];
                    sum_r += rc;
                    if (rc + tc > max_rt) max_rt = rc + tc;
                }
            }
            double ref_max_err = 0.0;
            for (int64_t k = 0; k < 256; k++) {
                int64_t p = (k * 257) % n_packs;
                int lane = (int)(k & 15);
                double rr, rt;
                ref_column_f64(packs[p].tau[lane], packs[p].ssa[lane], packs[p].g[lane], tau_prof, ssa_prof, g_prof, &rr, &rt);
                double er = fabs((double)packs[p].r_out[lane] - rr);
                double et = fabs((double)packs[p].t_out[lane] - rt);
                if (er > ref_max_err) ref_max_err = er;
                if (et > ref_max_err) ref_max_err = et;
            }
            printf("rad_transfer ok | cols=%ld layers=%d | %.2f ms (%.2f G layer-cols/s) | ref_max_err=%.7f | max_RT=%.6f | sum_R=%.1f\n",
                   (long)n_cols, N_LAYERS, dt_s * 1000.0, g_lc_s, ref_max_err, max_rt, sum_r);
        }
    }

    free(packs);
    return 0;
}
