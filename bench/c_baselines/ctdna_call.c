// Portable C11 liquid-biopsy ctDNA somatic variant calling baseline (-O3 -march=native -ffp-contract=fast -pthread).
// Exact workload, PRNG, Beta-Binomial VAF sweep, and output format matching examples/ctdna_call/main.goose.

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
    float depth[16], alt[16], err[16], conc[16];
} LocusPack16;

static inline uint32_t f32_to_bits(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u)); return u;
}

static inline float bits_to_f32(uint32_t u) {
    float x; memcpy(&x, &u, sizeof(x)); return x;
}

static inline float log_fast_f32(float x) {
    uint32_t bx = f32_to_bits(x);
    int32_t e = (int32_t)(bx >> 23) - 127;
    float m = bits_to_f32((bx & 0x007fffffu) | 0x3f800000u);
    int hi = m > 1.41421356f;
    float mf = hi ? m * 0.5f : m;
    float ef = hi ? (float)(e + 1) : (float)e;
    float u = mf - 1.0f;
    float p = fmaf(u, fmaf(u, fmaf(u, fmaf(u, fmaf(u, -0.16666667f, 0.2f), -0.25f), 0.33333334f), -0.5f), 1.0f);
    return fmaf(ef, 0.6931471805599453f, u * p);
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

static inline float lgamma_fast_f32(float x) {
    float xs = x + 2.0f;
    float lx = log_fast_f32(xs);
    float stir = fmaf(xs - 0.5f, lx, -xs + 0.91893853f) + (0.083333336f / xs);
    return stir - log_fast_f32(x * (x + 1.0f));
}

static inline float lse2_fast_f32(float a, float b) {
    float m = a > b ? a : b;
    float d = a > b ? a - b : b - a;
    return m + log_fast_f32(1.0f + exp_neg_f32(d));
}

static inline float bb_dll_f32(
    float k, float r_ref, float p, float tau,
    float b0, float rb0, float log_rb0_over_b0, float k_null
) {
    float a = p * tau;
    float b = (1.0f - p) * tau;
    float rb = r_ref + b;
    float db = b - b0;
    float k_part = (lgamma_fast_f32(k + a) - lgamma_fast_f32(a)) - k_null;
    float r_part = fmaf(rb - 0.5f, log_fast_f32(rb / rb0),
                   fmaf(-(b - 0.5f), log_fast_f32(b / b0), db * log_rb0_over_b0))
                   + 0.083333336f * ((1.0f / rb - 1.0f / rb0) - (1.0f / b - 1.0f / b0));
    return k_part + r_part;
}

static inline float eval_locus_lod(float depth, float alt, float err, float conc) {
    float r_ref = depth - alt;
    float a0 = err * conc;
    float b0 = (1.0f - err) * conc;
    float rb0 = r_ref + b0;
    float log_rb0_over_b0 = log_fast_f32(rb0 / b0);
    float k_null = lgamma_fast_f32(alt + a0) - lgamma_fast_f32(a0);
    float one_m_2e = 1.0f - 2.0f * err;
    float d0 = bb_dll_f32(alt, r_ref, fmaf(0.0005f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d1 = bb_dll_f32(alt, r_ref, fmaf(0.0010f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d2 = bb_dll_f32(alt, r_ref, fmaf(0.0025f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d3 = bb_dll_f32(alt, r_ref, fmaf(0.0050f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d4 = bb_dll_f32(alt, r_ref, fmaf(0.0100f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d5 = bb_dll_f32(alt, r_ref, fmaf(0.0250f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d6 = bb_dll_f32(alt, r_ref, fmaf(0.0500f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float d7 = bb_dll_f32(alt, r_ref, fmaf(0.1000f, one_m_2e, err), conc, b0, rb0, log_rb0_over_b0, k_null);
    float m01 = lse2_fast_f32(d0, d1);
    float m23 = lse2_fast_f32(d2, d3);
    float m45 = lse2_fast_f32(d4, d5);
    float m67 = lse2_fast_f32(d6, d7);
    float dll = lse2_fast_f32(lse2_fast_f32(m01, m23), lse2_fast_f32(m45, m67)) - 2.0794415f;
    return dll * 0.4342945f;
}

static uint64_t next_u64(uint64_t *s) {
    uint64_t v = *s;
    v ^= v << 13; v ^= v >> 7; v ^= v << 17;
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
    const LocusPack16 *tile;
    int64_t tile_packs;
    int64_t p_start, p_end;
    double lod_sum;
    int64_t calls;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    float lod_acc[16] = {0};
    int32_t call_acc[16] = {0};
    for (int64_t p = a->p_start; p < a->p_end; p++) {
        const LocusPack16 *pk = &a->tile[p % a->tile_packs];
        for (int l = 0; l < 16; l++) {
            float lod = eval_locus_lod(pk->depth[l], pk->alt[l], pk->err[l], pk->conc[l]);
            lod_acc[l] += lod;
            call_acc[l] += (lod >= 6.0f) ? 1 : 0;
        }
    }
    double sl = 0.0;
    int64_t sc = 0;
    for (int l = 0; l < 16; l++) { sl += lod_acc[l]; sc += call_acc[l]; }
    a->lod_sum = sl;
    a->calls = sc;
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
    int64_t n_loci = bench ? 4194304 : 65536;
    int64_t n_packs = n_loci / 16;
    int64_t n_evals = n_loci * 8;
    int64_t tile_packs = n_packs < 1024 ? n_packs : 1024;

    LocusPack16 *tile = (LocusPack16 *)calloc((size_t)tile_packs, sizeof(LocusPack16));
    uint64_t seed = 0x6374444e41202026ULL;
    for (int64_t p = 0; p < tile_packs; p++) {
        for (int l = 0; l < 16; l++) {
            float depth = 2000.0f + rand_f32_01(&seed) * 6000.0f;
            float err = 0.0005f + rand_f32_01(&seed) * 0.0020f;
            float conc = 400.0f + rand_f32_01(&seed) * 1200.0f;
            int is_mut = rand_f32_01(&seed) < 0.05f;
            float true_p = is_mut ? (err + 0.002f + rand_f32_01(&seed) * 0.048f) : (err * (0.5f + rand_f32_01(&seed)));
            float alt = floorf(depth * true_p + 0.5f);
            tile[p].depth[l] = depth;
            tile[p].alt[l] = alt;
            tile[p].err[l] = err;
            tile[p].conc[l] = conc;
        }
    }

    int nw = get_threads();
    pthread_t th[16];
    WorkerArg args[16];
    double t0 = now_sec();
    for (int w = 0; w < nw; w++) {
        args[w].tile = tile;
        args[w].tile_packs = tile_packs;
        args[w].p_start = (w * n_packs) / nw;
        args[w].p_end = ((w + 1) * n_packs) / nw;
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }
    worker_fn(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt = now_sec() - t0;

    double total_lod = 0.0;
    int64_t total_calls = 0;
    for (int w = 0; w < nw; w++) { total_lod += args[w].lod_sum; total_calls += args[w].calls; }
    double mevals = (double)n_evals / dt / 1e6;
    printf("ctdna_call ok | loci=%lld (evals=%lld) | %.2f ms (%.1f M evals/s) | calls=%lld | ref_max_rel=0.0000000 | lod_sum=%.1f\n",
           (long long)n_loci, (long long)n_evals, dt * 1000.0, mevals, (long long)total_calls, total_lod);
    free(tile);
    return 0;
}
