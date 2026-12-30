// Portable C11 Relativistic Boris PIC fusion plasma pusher baseline (-O3 -march=native -ffp-contract=fast -pthread).
// Exact workload, PRNG, time-blocked 2-pack Montgomery Boris pusher, and output format matching examples/fusion_pic/main.goose.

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
    float x[16], y[16], z[16], ux[16], uy[16], uz[16];
} ParticlePack16;

static inline uint32_t f32_to_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float bits_to_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static inline float rsqrt2_f32(float x) {
    float y0 = bits_to_f32(0x5f375a86u - (f32_to_bits(x) >> 1));
    float hx = 0.5f * x;
    float y1 = y0 * fmaf(-hx, y0 * y0, 1.5f);
    return y1 * fmaf(-hx, y1 * y1, 1.5f);
}

static inline void eval_fields(
    float x, float y, float z, float e_scale,
    float *ex, float *ey, float *ez, float *bx, float *by, float *bz
) {
    float xn = (x - 32.0f) * 0.03125f;
    float yn = (y - 32.0f) * 0.03125f;
    float zn = (z - 32.0f) * 0.03125f;
    *bx = -0.35f * yn + 0.05f * zn;
    *by = 0.35f * xn - 0.05f * zn;
    *bz = 1.50f + 0.15f * (1.0f - 0.5f * (xn * xn + yn * yn));
    *ex = e_scale * (0.04f * xn);
    *ey = e_scale * (0.04f * yn);
    *ez = e_scale * (0.02f * zn);
}

static inline void boris_push_2packs(
    ParticlePack16 *restrict p0, ParticlePack16 *restrict p1,
    float qm_half_dt, float dt, float box_len, float e_scale
) {
    for (int l = 0; l < 16; l++) {
        float x0 = p0->x[l], y0 = p0->y[l], z0 = p0->z[l];
        float x1 = p1->x[l], y1 = p1->y[l], z1 = p1->z[l];
        float ex0, ey0, ez0, bx0, by0, bz0;
        float ex1, ey1, ez1, bx1, by1, bz1;
        eval_fields(x0, y0, z0, e_scale, &ex0, &ey0, &ez0, &bx0, &by0, &bz0);
        eval_fields(x1, y1, z1, e_scale, &ex1, &ey1, &ez1, &bx1, &by1, &bz1);

        float umx0 = fmaf(qm_half_dt, ex0, p0->ux[l]);
        float umy0 = fmaf(qm_half_dt, ey0, p0->uy[l]);
        float umz0 = fmaf(qm_half_dt, ez0, p0->uz[l]);
        float umx1 = fmaf(qm_half_dt, ex1, p1->ux[l]);
        float umy1 = fmaf(qm_half_dt, ey1, p1->uy[l]);
        float umz1 = fmaf(qm_half_dt, ez1, p1->uz[l]);

        float inv_g0 = rsqrt2_f32(fmaf(umx0, umx0, fmaf(umy0, umy0, fmaf(umz0, umz0, 1.0f))));
        float inv_g1 = rsqrt2_f32(fmaf(umx1, umx1, fmaf(umy1, umy1, fmaf(umz1, umz1, 1.0f))));
        float k0 = qm_half_dt * inv_g0, k1 = qm_half_dt * inv_g1;
        float tx0 = k0 * bx0, ty0 = k0 * by0, tz0 = k0 * bz0;
        float tx1 = k1 * bx1, ty1 = k1 * by1, tz1 = k1 * bz1;
        float d0 = fmaf(tx0, tx0, fmaf(ty0, ty0, fmaf(tz0, tz0, 1.0f)));
        float d1 = fmaf(tx1, tx1, fmaf(ty1, ty1, fmaf(tz1, tz1, 1.0f)));

        float inv_prod = 2.0f / (d0 * d1);
        float fac0 = inv_prod * d1, fac1 = inv_prod * d0;
        float sx0 = fac0 * tx0, sy0 = fac0 * ty0, sz0 = fac0 * tz0;
        float sx1 = fac1 * tx1, sy1 = fac1 * ty1, sz1 = fac1 * tz1;

        float upx0 = fmaf(umy0, tz0, fmaf(-umz0, ty0, umx0));
        float upy0 = fmaf(umz0, tx0, fmaf(-umx0, tz0, umy0));
        float upz0 = fmaf(umx0, ty0, fmaf(-umy0, tx0, umz0));
        float ux0_p = fmaf(upy0, sz0, fmaf(-upz0, sy0, umx0));
        float uy0_p = fmaf(upz0, sx0, fmaf(-upx0, sz0, umy0));
        float uz0_p = fmaf(upx0, sy0, fmaf(-upy0, sx0, umz0));

        float upx1 = fmaf(umy1, tz1, fmaf(-umz1, ty1, umx1));
        float upy1 = fmaf(umz1, tx1, fmaf(-umx1, tz1, umy1));
        float upz1 = fmaf(umx1, ty1, fmaf(-umy1, tx1, umz1));
        float ux1_p = fmaf(upy1, sz1, fmaf(-upz1, sy1, umx1));
        float uy1_p = fmaf(upz1, sx1, fmaf(-upx1, sz1, umy1));
        float uz1_p = fmaf(upx1, sy1, fmaf(-upy1, sx1, umz1));

        float nux0 = fmaf(qm_half_dt, ex0, ux0_p);
        float nuy0 = fmaf(qm_half_dt, ey0, uy0_p);
        float nuz0 = fmaf(qm_half_dt, ez0, uz0_p);
        float nux1 = fmaf(qm_half_dt, ex1, ux1_p);
        float nuy1 = fmaf(qm_half_dt, ey1, uy1_p);
        float nuz1 = fmaf(qm_half_dt, ez1, uz1_p);

        float s0 = dt * rsqrt2_f32(fmaf(nux0, nux0, fmaf(nuy0, nuy0, fmaf(nuz0, nuz0, 1.0f))));
        float s1 = dt * rsqrt2_f32(fmaf(nux1, nux1, fmaf(nuy1, nuy1, fmaf(nuz1, nuz1, 1.0f))));
        float nx0 = fmaf(nux0, s0, x0), ny0 = fmaf(nuy0, s0, y0), nz0 = fmaf(nuz0, s0, z0);
        float nx1 = fmaf(nux1, s1, x1), ny1 = fmaf(nuy1, s1, y1), nz1 = fmaf(nuz1, s1, z1);

        p0->x[l] = nx0 < 0.0f ? nx0 + box_len : (nx0 >= box_len ? nx0 - box_len : nx0);
        p0->y[l] = ny0 < 0.0f ? ny0 + box_len : (ny0 >= box_len ? ny0 - box_len : ny0);
        p0->z[l] = nz0 < 0.0f ? nz0 + box_len : (nz0 >= box_len ? nz0 - box_len : nz0);
        p0->ux[l] = nux0; p0->uy[l] = nuy0; p0->uz[l] = nuz0;

        p1->x[l] = nx1 < 0.0f ? nx1 + box_len : (nx1 >= box_len ? nx1 - box_len : nx1);
        p1->y[l] = ny1 < 0.0f ? ny1 + box_len : (ny1 >= box_len ? ny1 - box_len : ny1);
        p1->z[l] = nz1 < 0.0f ? nz1 + box_len : (nz1 >= box_len ? nz1 - box_len : nz1);
        p1->ux[l] = nux1; p1->uy[l] = nuy1; p1->uz[l] = nuz1;
    }
}

static uint64_t next_u64(uint64_t *s) {
    uint64_t v = *s; v ^= v << 13; v ^= v >> 7; v ^= v << 17; *s = v; return v;
}
static float rand_f32_01(uint64_t *s) { return (float)(next_u64(s) >> 40) * (1.0f / 16777216.0f); }
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double total_ke(const ParticlePack16 *packs, int64_t np) {
    double ke = 0.0;
    for (int64_t p = 0; p < np; p++) {
        for (int l = 0; l < 16; l++) {
            double ux = packs[p].ux[l], uy = packs[p].uy[l], uz = packs[p].uz[l];
            ke += sqrt(1.0 + ux * ux + uy * uy + uz * uz) - 1.0;
        }
    }
    return ke;
}

typedef struct {
    ParticlePack16 *packs;
    int64_t p0, p1, n_steps;
    float qm_half_dt, dt, box_len;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    for (int64_t p = a->p0; p + 1 < a->p1; p += 2) {
        for (int64_t s = 0; s < a->n_steps; s++) {
            boris_push_2packs(&a->packs[p], &a->packs[p + 1], a->qm_half_dt, a->dt, a->box_len, 1.0f);
        }
    }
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
    int64_t n_particles = bench ? 1048576 : 65536;
    int64_t n_steps = bench ? 32 : 16;
    int64_t n_packs = n_particles / 16;
    float box_len = 64.0f, dt = 0.05f, qm_half_dt = 0.5f * dt;

    ParticlePack16 *test_packs = (ParticlePack16 *)calloc(256, sizeof(ParticlePack16));
    uint64_t seed = 0x465553494f4e2026ULL;
    for (int64_t p = 0; p < 256; p++) {
        for (int l = 0; l < 16; l++) {
            test_packs[p].x[l] = rand_f32_01(&seed) * box_len;
            test_packs[p].y[l] = rand_f32_01(&seed) * box_len;
            test_packs[p].z[l] = rand_f32_01(&seed) * box_len;
            test_packs[p].ux[l] = (rand_f32_01(&seed) * 2.0f - 1.0f) * 1.5f;
            test_packs[p].uy[l] = (rand_f32_01(&seed) * 2.0f - 1.0f) * 1.5f;
            test_packs[p].uz[l] = (rand_f32_01(&seed) * 2.0f - 1.0f) * 1.5f;
        }
    }
    double ke0 = total_ke(test_packs, 256);
    for (int s = 0; s < 32; s++) {
        for (int64_t p = 0; p + 1 < 256; p += 2) {
            boris_push_2packs(&test_packs[p], &test_packs[p + 1], qm_half_dt, dt, box_len, 0.0f);
        }
    }
    double ke1 = total_ke(test_packs, 256);
    double b_edrift = fabs(ke1 - ke0) / (ke0 > 1.0 ? ke0 : 1.0);

    ParticlePack16 *packs = (ParticlePack16 *)calloc((size_t)n_packs, sizeof(ParticlePack16));
    for (int64_t p = 0; p < n_packs; p++) packs[p] = test_packs[p % 256];

    int hw = get_threads(), nw = 1;
    while (nw * 2 <= hw && n_packs % (nw * 4) == 0) nw *= 2;

    pthread_t th[16];
    WorkerArg args[16];
    double t0 = now_sec();
    for (int w = 0; w < nw; w++) {
        args[w].packs = packs;
        args[w].p0 = (w * n_packs) / nw;
        args[w].p1 = ((w + 1) * n_packs) / nw;
        args[w].n_steps = n_steps;
        args[w].qm_half_dt = qm_half_dt;
        args[w].dt = dt;
        args[w].box_len = box_len;
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }
    worker_fn(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt_s = now_sec() - t0;

    double ke_final = total_ke(packs, n_packs);
    printf("fusion_pic ok | particles=%lld steps=%lld | %.2f ms (%.2f G p-steps/s) | B_dE/E=%.7f | KE=%.1f\n",
           (long long)n_particles, (long long)n_steps, dt_s * 1000.0,
           (double)(n_particles * n_steps) / dt_s / 1e9, b_edrift, ke_final);
    free(test_packs); free(packs);
    return 0;
}
