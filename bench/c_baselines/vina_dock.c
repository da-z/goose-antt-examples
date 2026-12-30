// Portable C11 AutoDock Vina virtual drug screening baseline (-O3 -march=native -ffp-contract=fast -pthread).
// Exact workload, PRNG, receptor pocket, ligand poses, and output format matching examples/vina_dock/main.goose.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    float x[16], y[16], z[16], rad[16], is_hyd[16], is_hb[16];
} RecPack16;

typedef struct {
    float x, y, z, rad, is_hyd, is_hb;
} LigAtom;

static inline uint32_t f32_to_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline float rsqrt2_f32(float x) {
    float y0 = bits_to_f32(0x5f375a86u - (f32_to_bits(x) >> 1));
    float hx = 0.5f * x;
    float y1 = y0 * fmaf(-hx, y0 * y0, 1.5f);
    return y1 * fmaf(-hx, y1 * y1, 1.5f);
}

static inline float exp_neg_f32(float x) {
    float xc = x > 88.0f ? 88.0f : x;
    float z = xc * 1.4426950408889634f;
    float magic = z + 12582912.0f;
    float kf = magic - 12582912.0f;
    float r = fmaf(kf, -0.6931471805599453f, xc);
    float nr = -r;
    float p = fmaf(nr, fmaf(nr, fmaf(nr, fmaf(nr, 0.041666668f, 0.16666667f), 0.5f), 1.0f), 1.0f);
    int32_t ki = (int32_t)(f32_to_bits(magic) & 0x3fffffu);
    uint32_t exp_bits = (uint32_t)(127 - ki) << 23;
    float res = p * bits_to_f32(exp_bits);
    return x >= 88.0f ? 0.0f : res;
}

static inline float vina_pair_eval(float r2, float rad_sum, float is_hyd, float is_hb, float *out_coeff) {
    float mask = r2 < 64.0f ? 1.0f : 0.0f;
    float r2_safe = r2 > 0.25f ? r2 : 0.25f;
    float inv_r = rsqrt2_f32(r2_safe);
    float r = r2_safe * inv_r;
    float d = r - rad_sum;

    float g1 = exp_neg_f32(4.0f * d * d);
    float dg1 = -8.0f * d * g1;
    float dm3 = d - 3.0f;
    float g2 = exp_neg_f32(0.25f * dm3 * dm3);
    float dg2 = -0.5f * dm3 * g2;

    float rep = d < 0.0f ? d * d : 0.0f;
    float drep = d < 0.0f ? 2.0f * d : 0.0f;
    float hyd = d <= 0.5f ? 1.0f : (d >= 1.5f ? 0.0f : 1.5f - d);
    float dhyd = (d > 0.5f && d < 1.5f) ? -1.0f : 0.0f;
    float hb = d <= -0.7f ? 1.0f : (d >= 0.0f ? 0.0f : (-d) * 1.4285715f);
    float dhb = (d > -0.7f && d < 0.0f) ? -1.4285715f : 0.0f;

    float e = fmaf(-0.035579f, g1, fmaf(-0.005156f, g2, fmaf(0.840245f, rep, fmaf(-0.035069f, is_hyd * hyd, -0.587439f * (is_hb * hb)))));
    float de = fmaf(-0.035579f, dg1, fmaf(-0.005156f, dg2, fmaf(0.840245f, drep, fmaf(-0.035069f, is_hyd * dhyd, -0.587439f * (is_hb * dhb)))));
    *out_coeff = (-de * inv_r) * mask;
    return e * mask;
}

static double vina_ref_f64(double r2, double rad_sum, double is_hyd, double is_hb, double *out_coeff) {
    if (r2 >= 64.0) { *out_coeff = 0.0; return 0.0; }
    double r2_safe = r2 > 0.25 ? r2 : 0.25;
    double r = sqrt(r2_safe);
    double d = r - rad_sum;
    double g1 = exp(-4.0 * d * d);
    double dg1 = -8.0 * d * g1;
    double dm3 = d - 3.0;
    double g2 = exp(-0.25 * dm3 * dm3);
    double dg2 = -0.5 * dm3 * g2;
    double rep = d < 0.0 ? d * d : 0.0;
    double drep = d < 0.0 ? 2.0 * d : 0.0;
    double hyd = d <= 0.5 ? 1.0 : (d >= 1.5 ? 0.0 : 1.5 - d);
    double dhyd = (d > 0.5 && d < 1.5) ? -1.0 : 0.0;
    double hb = d <= -0.7 ? 1.0 : (d >= 0.0 ? 0.0 : -d / 0.7);
    double dhb = (d > -0.7 && d < 0.0) ? -1.0 / 0.7 : 0.0;
    double e = -0.035579 * g1 - 0.005156 * g2 + 0.840245 * rep - 0.035069 * is_hyd * hyd - 0.587439 * is_hb * hb;
    double de = -0.035579 * dg1 - 0.005156 * dg2 + 0.840245 * drep - 0.035069 * is_hyd * dhyd - 0.587439 * is_hb * dhb;
    *out_coeff = -de / r;
    return e;
}

static uint64_t next_u64(uint64_t *s) {
    uint64_t v = *s;
    v ^= v << 13;
    v ^= v >> 7;
    v ^= v << 17;
    *s = v;
    return v;
}

static float rand_f32_01(uint64_t *s) {
    return (float)(next_u64(s) >> 40) * (1.0f / 16777216.0f);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const RecPack16 *rec;
    const LigAtom *ligs;
    int64_t n_rec_packs;
    int64_t i_start, i_end;
    double sum_e, sum_f;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    float ae[16] = {0}, afx[16] = {0}, afy[16] = {0}, afz[16] = {0};
    for (int64_t i = a->i_start; i < a->i_end; i++) {
        LigAtom lig = a->ligs[i];
        for (int64_t p = 0; p < a->n_rec_packs; p++) {
            const RecPack16 *rp = &a->rec[p];
#if defined(__clang__)
#pragma clang loop vectorize(enable) vectorize_width(16)
#endif
            for (int l = 0; l < 16; l++) {
                float dx = lig.x - rp->x[l];
                float dy = lig.y - rp->y[l];
                float dz = lig.z - rp->z[l];
                float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                float c = 0.0f;
                float e = vina_pair_eval(r2, lig.rad + rp->rad[l], lig.is_hyd * rp->is_hyd[l], lig.is_hb * rp->is_hb[l], &c);
                ae[l] += e;
                afx[l] = fmaf(c, dx, afx[l]);
                afy[l] = fmaf(c, dy, afy[l]);
                afz[l] = fmaf(c, dz, afz[l]);
            }
        }
    }
    double se = 0.0, sf = 0.0;
    for (int l = 0; l < 16; l++) {
        se += ae[l];
        sf += afx[l] + afy[l] + afz[l];
    }
    a->sum_e = se;
    a->sum_f = sf;
    return NULL;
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
    int64_t n_rec = 512;
    int64_t n_rec_packs = n_rec / 16;
    int64_t n_lig = bench ? 65536 : 512;
    int64_t n_pairs = n_lig * n_rec;

    RecPack16 *rec = (RecPack16 *)calloc((size_t)n_rec_packs, sizeof(RecPack16));
    LigAtom *ligs = (LigAtom *)calloc((size_t)n_lig, sizeof(LigAtom));
    uint64_t seed = 0x56494e4120260001ULL;

    for (int64_t p = 0; p < n_rec_packs; p++) {
        for (int l = 0; l < 16; l++) {
            rec[p].x[l] = (rand_f32_01(&seed) * 2.0f - 1.0f) * 10.0f;
            rec[p].y[l] = (rand_f32_01(&seed) * 2.0f - 1.0f) * 10.0f;
            rec[p].z[l] = (rand_f32_01(&seed) * 2.0f - 1.0f) * 10.0f;
            rec[p].rad[l] = 1.4f + rand_f32_01(&seed) * 0.6f;
            rec[p].is_hyd[l] = rand_f32_01(&seed) < 0.55f ? 1.0f : 0.0f;
            rec[p].is_hb[l] = rand_f32_01(&seed) < 0.30f ? 1.0f : 0.0f;
        }
    }
    for (int64_t i = 0; i < n_lig; i++) {
        ligs[i].x = (rand_f32_01(&seed) * 2.0f - 1.0f) * 6.0f;
        ligs[i].y = (rand_f32_01(&seed) * 2.0f - 1.0f) * 6.0f;
        ligs[i].z = (rand_f32_01(&seed) * 2.0f - 1.0f) * 6.0f;
        ligs[i].rad = 1.3f + rand_f32_01(&seed) * 0.6f;
        ligs[i].is_hyd = rand_f32_01(&seed) < 0.60f ? 1.0f : 0.0f;
        ligs[i].is_hb = rand_f32_01(&seed) < 0.35f ? 1.0f : 0.0f;
    }

    double max_err = 0.0;
    for (int64_t i = 0; i < 16; i++) {
        LigAtom lig = ligs[i];
        for (int64_t p = 0; p < n_rec_packs; p++) {
            for (int l = 0; l < 16; l++) {
                float dx = lig.x - rec[p].x[l];
                float dy = lig.y - rec[p].y[l];
                float dz = lig.z - rec[p].z[l];
                float r2 = dx * dx + dy * dy + dz * dz;
                float rsum = lig.rad + rec[p].rad[l];
                float ih = lig.is_hyd * rec[p].is_hyd[l];
                float ib = lig.is_hb * rec[p].is_hb[l];
                float cf32 = 0.0f;
                float ef32 = vina_pair_eval(r2, rsum, ih, ib, &cf32);
                double cf64 = 0.0;
                double ef64 = vina_ref_f64(r2, rsum, ih, ib, &cf64);
                double ee = fabs((double)ef32 - ef64);
                double ce = fabs((double)cf32 - cf64);
                if (ee > max_err) max_err = ee;
                if (ce > max_err) max_err = ce;
            }
        }
    }

    int nw = get_threads();
    pthread_t th[16];
    WorkerArg args[16];
    double t0 = now_sec();
    for (int w = 0; w < nw; w++) {
        args[w].rec = rec;
        args[w].ligs = ligs;
        args[w].n_rec_packs = n_rec_packs;
        args[w].i_start = (w * n_lig) / nw;
        args[w].i_end = ((w + 1) * n_lig) / nw;
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }
    worker_fn(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt = now_sec() - t0;

    double total_e = 0.0, total_f = 0.0;
    for (int w = 0; w < nw; w++) { total_e += args[w].sum_e; total_f += args[w].sum_f; }
    double gpairs = (double)n_pairs / dt / 1e9;
    printf("vina_dock ok | pairs=%lld | %.2f ms (%.2f G pairs/s) | ref_max_err=%.7f | E=%.1f F=%.1f\n",
           (long long)n_pairs, dt * 1000.0, gpairs, max_err, total_e, total_f);
    free(rec);
    free(ligs);
    return 0;
}
