#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    float x;
    float y;
    float z;
} Force3;

typedef struct {
    alignas(64) float dx[16];
    alignas(64) float dy[16];
    alignas(64) float dz[16];
    alignas(64) float qq[16];
    alignas(64) float c12[16];
    alignas(64) float c6[16];
} PairPack16;

typedef struct {
    alignas(64) float fx[16];
    alignas(64) float fy[16];
    alignas(64) float fz[16];
} ForcePack16;

static inline uint32_t bits_of_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float f32_of_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline float fma32(float a, float b, float c) {
    return fmaf(a, b, c);
}

static inline float pme_as_t(float x) {
    const float as_p = (10992133.0f / 4096.0f) / 8192.0f;
    return 1.0f / (1.0f + as_p * x);
}

static inline float pme_erfcx_poly(float t) {
    const float a5 = 4451857.0f / 4194304.0f;
    const float a4 = -12189923.0f / 8388608.0f;
    const float a3 = 11923683.0f / 8388608.0f;
    const float a2 = (-4773063.0f / 4096.0f) / 4096.0f;
    const float a1 = (4275331.0f / 4096.0f) / 4096.0f;
    return t * ((((a5 * t + a4) * t + a3) * t + a2) * t + a1);
}

static inline float pme_damping(float ex2, float erfcx, float x) {
    const float c = 9465531.0f / 8388608.0f;
    return ex2 * (erfcx + c * x);
}

static inline float pme_elec_coeff(float qq, float g, float inv_r, float inv_r2) {
    return (qq * g) * (inv_r * inv_r2);
}

static inline float pme_lj_coeff(float c12, float c6, float inv_r2) {
    const float ir6 = (inv_r2 * inv_r2) * inv_r2;
    return (inv_r2 * ir6) * (c12 * ir6 - c6);
}

static inline float pme_cutoff_mask(float r2, float rc2, float s) {
    return (r2 < rc2) ? s : 0.0f;
}

static inline Force3 pme_pair_force(float dx, float dy, float dz, float s) {
    return (Force3){ s * dx, s * dy, s * dz };
}

static inline float rsqrt2_f32(float x) {
    const uint32_t bits = bits_of_f32(x);
    float y = f32_of_bits(0x5f375a86u - (bits >> 1));
    const float nhx = -0.5f * x;
    y = y * fma32(nhx * y, y, 1.5f);
    y = y * fma32(nhx * y, y, 1.5f);
    return y;
}

static inline float exp_neg_f32(float t) {
    const float tc = (t > 88.0f) ? 88.0f : t;
    const float z = fma32(tc, 1.44269504f, 12582912.0f);
    const uint32_t k = bits_of_f32(z) & 0x3fffffu;
    const float kf = z - 12582912.0f;
    const float r = fma32(-kf, 1.4286068e-6f, fma32(-kf, 0.69314575f, tc));
    const float nr = -r;
    float poly = fma32(nr, 0.008333334f, 0.041666668f);
    poly = fma32(nr, poly, 0.16666667f);
    poly = fma32(nr, poly, 0.5f);
    poly = fma32(nr, poly, 1.0f);
    poly = fma32(nr, poly, 1.0f);
    const float scale = f32_of_bits((127u - k) << 23);
    return poly * scale;
}

static inline float erfcx_as_fma(float t) {
    const float t2 = t * t;
    const float p01 = fma32(-0.28449672f, t, 0.25482959f);
    const float p23 = fma32(-1.4531521f, t, 1.4214138f);
    return t * fma32(fma32(1.0614054f, t2, p23), t2, p01);
}

static ForcePack16 eval_pme_pack16(const PairPack16 *pk, float alpha, float rc2) {
    ForcePack16 out;
    for (int l = 0; l < 16; l++) {
        const float dx = pk->dx[l], dy = pk->dy[l], dz = pk->dz[l];
        const float r2 = fma32(dz, dz, fma32(dy, dy, dx * dx));
        const float r2_safe = (r2 < 0.015625f) ? 0.015625f : r2;
        const float inv_r = rsqrt2_f32(r2_safe);
        const float inv_r2 = inv_r * inv_r;
        const float x = alpha * (r2_safe * inv_r);
        const float t = pme_as_t(x);
        const float ex2 = exp_neg_f32(x * x);
        const float g = pme_damping(ex2, pme_erfcx_poly(t), x);
        const float s_el = pme_elec_coeff(pk->qq[l], g, inv_r, inv_r2);
        const float s_lj = pme_lj_coeff(pk->c12[l], pk->c6[l], inv_r2);
        const float s = pme_cutoff_mask(r2, rc2, s_el + s_lj);
        const Force3 f = pme_pair_force(dx, dy, dz, s);
        out.fx[l] = f.x; out.fy[l] = f.y; out.fz[l] = f.z;
    }
    return out;
}

static inline void pme_accum_2packs(
    const PairPack16 *restrict pa,
    const PairPack16 *restrict pb,
    float alpha, float rc2,
    ForcePack16 *restrict acc
) {
#if defined(__clang__)
#pragma clang loop vectorize(enable) vectorize_width(16)
#endif
    for (int l = 0; l < 16; l++) {
        const float dxa = pa->dx[l], dya = pa->dy[l], dza = pa->dz[l];
        const float dxb = pb->dx[l], dyb = pb->dy[l], dzb = pb->dz[l];
        const float r2a = fma32(dza, dza, fma32(dya, dya, dxa * dxa));
        const float r2b = fma32(dzb, dzb, fma32(dyb, dyb, dxb * dxb));
        const float r2sa = (r2a < 0.015625f) ? 0.015625f : r2a;
        const float r2sb = (r2b < 0.015625f) ? 0.015625f : r2b;

        const float ira = rsqrt2_f32(r2sa), irb = rsqrt2_f32(r2sb);
        const float ir2a = ira * ira, ir2b = irb * irb;
        const float xa = alpha * (r2sa * ira), xb = alpha * (r2sb * irb);

        // 2-way Montgomery batch inversion
        const float da = fma32(0.3275911f, xa, 1.0f);
        const float db = fma32(0.3275911f, xb, 1.0f);
        const float inv_ab = 1.0f / (da * db);
        const float ta = db * inv_ab;
        const float tb = da * inv_ab;

        const float ex2a = exp_neg_f32(xa * xa);
        const float ex2b = exp_neg_f32(xb * xb);
        const float ga = ex2a * fma32(1.1283792f, xa, erfcx_as_fma(ta));
        const float gb = ex2b * fma32(1.1283792f, xb, erfcx_as_fma(tb));

        const float ir6a = (ir2a * ir2a) * ir2a;
        const float ir6b = (ir2b * ir2b) * ir2b;
        const float sa_raw = fma32(pa->qq[l] * ga, ira * ir2a, (ir2a * ir6a) * fma32(pa->c12[l], ir6a, -pa->c6[l]));
        const float sb_raw = fma32(pb->qq[l] * gb, irb * ir2b, (ir2b * ir6b) * fma32(pb->c12[l], ir6b, -pb->c6[l]));
        const float sa = (r2a < rc2) ? sa_raw : 0.0f;
        const float sb = (r2b < rc2) ? sb_raw : 0.0f;

        acc->fx[l] = fma32(sb, dxb, fma32(sa, dxa, acc->fx[l]));
        acc->fy[l] = fma32(sb, dyb, fma32(sa, dya, acc->fy[l]));
        acc->fz[l] = fma32(sb, dzb, fma32(sa, dza, acc->fz[l]));
    }
}

static double erfc_ref_f64(double x) {
    const int n = 256;
    const double h = x / (double)n;
    double acc = 0.0;
    for (int k = 0; k <= n; k++) {
        const double t = (double)k * h;
        const double w = (k == 0 || k == n) ? 1.0 : ((k & 1) ? 4.0 : 2.0);
        acc += w * exp(-t * t);
    }
    const double erf_x = (2.0 / 1.7724538509055159) * acc * (h / 3.0);
    return 1.0 - erf_x;
}

static double pme_ref_s_f64(double r2, double qq, double c12, double c6, double alpha, double rc2) {
    if (r2 >= rc2) return 0.0;
    const double r = sqrt(r2);
    const double x = alpha * r;
    const double g = erfc_ref_f64(x) + (2.0 / 1.7724538509055159) * x * exp(-x * x);
    const double inv_r2 = 1.0 / r2;
    const double ir6 = inv_r2 * inv_r2 * inv_r2;
    return qq * g / (r2 * r) + (inv_r2 * ir6) * (c12 * ir6 - c6);
}

static void verify_kernels(void) {
    if (pme_as_t(0.0f) != 1.0f || pme_as_t(10.0f) <= 0.0f || pme_as_t(10.0f) > 1.0f) exit(1);
    if (pme_cutoff_mask(1.0f, 1.0f, 5.0f) != 0.0f) exit(2);
    const Force3 fp = pme_pair_force(0.3f, -0.4f, 0.5f, 2.5f);
    const Force3 fn = pme_pair_force(-0.3f, 0.4f, -0.5f, 2.5f);
    if (fn.x != -fp.x || fn.y != -fp.y || fn.z != -fp.z) exit(3);
    if (fabsf(pme_elec_coeff(1.0f, 0.5f, 2.0f, 4.0f) - 4.0f) > 1.0e-6f) exit(4);
}

static int get_num_threads(void) {
    const char *env = getenv("GOOSE_THREADS");
    long n = 0;
    if (env && env[0] != '\0') {
        n = strtol(env, NULL, 10);
    } else {
        n = sysconf(_SC_NPROCESSORS_ONLN);
    }
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return (int)n;
}

static double clock_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static void *alloc_aligned64(size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes == 0 ? 64 : bytes) != 0) exit(99);
    memset(ptr, 0, bytes);
    return ptr;
}

typedef struct {
    int tid;
    int n_active;
    int64_t n_workers;
    int64_t n_packs;
    float alpha;
    float rc2;
    const PairPack16 *pool;
    double *wsum;
} PmeArgs;

static void *pme_thread(void *arg) {
    const PmeArgs *a = (const PmeArgs *)arg;
    for (int64_t w = a->tid; w < a->n_workers; w += a->n_active) {
        const int64_t p0 = (w * a->n_packs) / a->n_workers;
        const int64_t p1 = ((w + 1) * a->n_packs) / a->n_workers;
        ForcePack16 acc = { {0}, {0}, {0} };
        int64_t p = p0;
        while (p + 2 <= p1) {
            pme_accum_2packs(&a->pool[p & 1023], &a->pool[(p + 1) & 1023], a->alpha, a->rc2, &acc);
            p += 2;
        }
        while (p < p1) {
            ForcePack16 f = eval_pme_pack16(&a->pool[p & 1023], a->alpha, a->rc2);
            for (int l = 0; l < 16; l++) {
                acc.fx[l] += f.fx[l];
                acc.fy[l] += f.fy[l];
                acc.fz[l] += f.fz[l];
            }
            p += 1;
        }
        double s = 0.0;
        for (int l = 0; l < 16; l++) {
            s += (double)(acc.fx[l] + acc.fy[l] + acc.fz[l]);
        }
        a->wsum[w] = s;
    }
    return NULL;
}

int main(int argc, char **argv) {
    verify_kernels();

    const float alpha = 3.0f;
    const float rc2 = 1.0f;

    // 1. Accuracy check against exact f64 reference.
    const PairPack16 chk = {
        .dx  = {0.25f, 0.30f, 0.35f, 0.40f, 0.45f, 0.50f, 0.55f, 0.60f,
                0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f, 0.95f, 1.05f},
        .dy  = {0.10f, 0.08f, -0.12f, 0.15f, -0.10f, 0.20f, -0.15f, 0.10f,
                -0.20f, 0.15f, -0.10f, 0.05f, 0.10f, -0.05f, 0.05f, 0.10f},
        .dz  = {-0.05f, 0.12f, 0.08f, -0.10f, 0.14f, -0.08f, 0.12f, -0.18f,
                0.06f, -0.12f, 0.08f, -0.04f, 0.05f, 0.04f, -0.03f, 0.05f},
        .qq  = {0.5f, -0.5f, 0.8f, -0.8f, 0.3f, -0.3f, 1.0f, -1.0f,
                0.4f, -0.4f, 0.6f, -0.6f, 0.2f, -0.2f, 0.7f, 0.5f},
        .c12 = {1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f,
                1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f, 1.0e-4f},
        .c6  = {1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f,
                1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f, 1.0e-2f},
    };
    const ForcePack16 got = eval_pme_pack16(&chk, alpha, rc2);
    double max_rel = 0.0;
    for (int l = 0; l < 16; l++) {
        const double dx64 = (double)chk.dx[l];
        const double dy64 = (double)chk.dy[l];
        const double dz64 = (double)chk.dz[l];
        const double r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
        const double ref_s = pme_ref_s_f64(
            r2_64, (double)chk.qq[l], (double)chk.c12[l], (double)chk.c6[l], (double)alpha, (double)rc2
        );
        const double ref_fx = ref_s * dx64;
        const double got_fx = (double)got.fx[l];
        const double rel = fabs(got_fx - ref_fx) / fmax(fabs(ref_fx), 1.0);
        if (rel > max_rel) max_rel = rel;
    }
    if (max_rel > 1.0e-4) exit(5);

    // 2. Multi-core throughput benchmark.
    const bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int64_t n_workers = 16;
    const int64_t n_packs = bench ? 2097152 : 16384;
    const int64_t n_pairs = n_packs * 16;
    const int64_t pool_packs = 1024;

    PairPack16 *pool = alloc_aligned64((size_t)pool_packs * sizeof(PairPack16));
    uint64_t st = 0x517cc1b727220a95ULL;
    for (int64_t p = 0; p < pool_packs; p++) {
        for (int l = 0; l < 16; l++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            const float u0 = (float)(st & 0xffffffULL) * 5.9604645e-8f;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            const float u1 = (float)(st & 0xffffffULL) * 5.9604645e-8f;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            const float u2 = (float)(st & 0xffffffULL) * 5.9604645e-8f;
            pool[p].dx[l] = 0.25f + u0 * 0.65f;
            pool[p].dy[l] = (u1 - 0.5f) * 0.5f;
            pool[p].dz[l] = (u2 - 0.5f) * 0.5f;
            pool[p].qq[l] = ((l & 1) == 0) ? 0.417f : -0.417f;
            pool[p].c12[l] = 1.0e-4f;
            pool[p].c6[l] = 1.0e-2f;
        }
    }

    const int n_threads = get_num_threads();
    const int n_active = n_threads < (int)n_workers ? n_threads : (int)n_workers;
    pthread_t threads[64];
    PmeArgs pargs[64];
    double wsum[16] = {0};

    const double t0 = clock_sec();
    for (int t = 0; t < n_active; t++) {
        pargs[t] = (PmeArgs){
            .tid = t, .n_active = n_active, .n_workers = n_workers,
            .n_packs = n_packs, .alpha = alpha, .rc2 = rc2,
            .pool = pool, .wsum = wsum,
        };
    }
    for (int t = 1; t < n_active; t++) pthread_create(&threads[t], NULL, pme_thread, &pargs[t]);
    pme_thread(&pargs[0]);
    for (int t = 1; t < n_active; t++) pthread_join(threads[t], NULL);
    const double dt = clock_sec() - t0;

    double sum = 0.0;
    for (int w = 0; w < n_workers; w++) sum += wsum[w];
    const double gpairs = (double)n_pairs / dt / 1.0e9;

    printf(
        "pme_electrostatics ok | pairs=%ld | %.2f ms (%.2f G pairs/s) | ref_max_rel=%.7f | sum=%.1f\n",
        (long)n_pairs, dt * 1000.0, gpairs, max_rel, sum
    );

    free(pool);
    return 0;
}
