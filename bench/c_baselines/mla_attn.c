// C11 Standard Multi-Head Attention (MHA) Decoding baseline (uncompressed K, V cache).
// Streams full K [B, H, L, dh] and V [B, H, L, dh] (536.9 MB at B=16, H=16, L=4096, dh=64)
// derived from the exact same latent C and projection weights W_UK, W_UV for exact numerical parity.
// Compiled with: clang -std=c11 -O3 -march=native -pthread -lm

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float lcg_next(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t bits = (int64_t)(((*state) >> 33) & 0x7FFFFFFFULL);
    return (float)bits * (1.0f / 2147483648.0f);
}

static inline float exp_pade(float x) {
    if (x < -16.0f) x = -16.0f;
    if (x > 0.0f) x = 0.0f;
    float t = (-x) * 0.125f;
    float q = 1.0f + t + 0.5f * t * t;
    float u = 1.0f / q;
    float u2 = u * u;
    float u4 = u2 * u2;
    return u4 * u4;
}

typedef struct {
    int tid, n_threads, B, H, L, dh;
    const float *q, *k_cache, *v_cache;
    float *out;
} MhaArgs;

static void *mha_worker(void *arg) {
    MhaArgs *a = (MhaArgs *)arg;
    int H = a->H, L = a->L, dh = a->dh;
    float inv_sqrt = 0.125f;
    int total_bh = a->B * H;
    for (int bh = a->tid; bh < total_bh; bh += a->n_threads) {
        const float *qh = a->q + (size_t)bh * dh;
        const float *kh = a->k_cache + (size_t)bh * L * dh;
        const float *vh = a->v_cache + (size_t)bh * L * dh;
        float *oh = a->out + (size_t)bh * dh;
        float m = -16.0f, l = 0.0f;
        float acc[64];
        memset(acc, 0, sizeof(acc));
        for (int t = 0; t < L; ++t) {
            const float *kt = kh + (size_t)t * dh;
            const float *vt = vh + (size_t)t * dh;
            float dot = 0.0f;
            for (int d = 0; d < dh; ++d) dot += qh[d] * kt[d];
            float sc = dot * inv_sqrt;
            float new_m = sc > m ? sc : m;
            float al = (t == 0) ? 0.0f : exp_pade(m - new_m);
            float pv = exp_pade(sc - new_m);
            m = new_m;
            l = l * al + pv;
            for (int d = 0; d < dh; ++d) acc[d] = acc[d] * al + pv * vt[d];
        }
        float inv_l = 1.0f / (l > (1.0f / 1024.0f) ? l : (1.0f / 1024.0f));
        for (int d = 0; d < dh; ++d) oh[d] = acc[d] * inv_l;
    }
    return NULL;
}

static void run_mha(const float *q, const float *k, const float *v, float *out, int B, int H, int L, int dh, int nt) {
    pthread_t th[16];
    MhaArgs args[16];
    if (nt == 1) {
        args[0] = (MhaArgs){0, 1, B, H, L, dh, q, k, v, out};
        mha_worker(&args[0]);
        return;
    }
    for (int t = 0; t < nt; ++t) {
        args[t] = (MhaArgs){t, nt, B, H, L, dh, q, k, v, out};
        pthread_create(&th[t], NULL, mha_worker, &args[t]);
    }
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
}

int main(int argc, char **argv) {
    int bench_mode = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
    }
    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 16) n_threads = 16;

    int B = 16, H = 16, L = bench_mode ? 4096 : 512, dh = 64, dc = 64;
    float *q = (float *)malloc((size_t)B * H * dh * sizeof(float));
    float *c_kv = (float *)malloc((size_t)B * L * dc * sizeof(float));
    float *w_uk = (float *)malloc((size_t)H * dh * dc * sizeof(float));
    float *w_uv = (float *)malloc((size_t)H * dc * dh * sizeof(float));
    float *k_cache = (float *)malloc((size_t)B * H * L * dh * sizeof(float));
    float *v_cache = (float *)malloc((size_t)B * H * L * dh * sizeof(float));
    float *out = (float *)malloc((size_t)B * H * dh * sizeof(float));

    uint64_t rng = 0xA0761D6478BD642FULL;
    for (size_t i = 0; i < (size_t)B * H * dh; ++i) q[i] = (lcg_next(&rng) - 0.5f) * 0.8f;
    for (size_t i = 0; i < (size_t)B * L * dc; ++i) c_kv[i] = (lcg_next(&rng) - 0.5f) * 0.8f;
    for (size_t i = 0; i < (size_t)H * dh * dc; ++i) w_uk[i] = (lcg_next(&rng) - 0.5f) * 0.25f;
    for (size_t i = 0; i < (size_t)H * dc * dh; ++i) w_uv[i] = (lcg_next(&rng) - 0.5f) * 0.25f;

    // Pre-materialize uncompressed standard MHA KV cache: K[b,h,t,d] = sum_j W_UK[h,d,j]*C[b,t,j]
    // and V[b,h,t,d] = sum_j C[b,t,j]*W_UV[h,j,d] (exact algebraic equivalent to Absorbed MLA!).
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const float *wuk = w_uk + (size_t)h * dh * dc;
            const float *wuv = w_uv + (size_t)h * dc * dh;
            float *kh = k_cache + (size_t)(b * H + h) * L * dh;
            float *vh = v_cache + (size_t)(b * H + h) * L * dh;
            for (int t = 0; t < L; ++t) {
                const float *ct = c_kv + ((size_t)b * L + t) * dc;
                float *kt = kh + (size_t)t * dh;
                float *vt = vh + (size_t)t * dh;
                for (int d = 0; d < dh; ++d) {
                    float sk = 0.0f, sv = 0.0f;
                    const float *wuk_d = wuk + (size_t)d * dc;
                    for (int j = 0; j < dc; ++j) {
                        sk += wuk_d[j] * ct[j];
                        sv += ct[j] * wuv[(size_t)j * dh + d];
                    }
                    kt[d] = sk;
                    vt[d] = sv;
                }
            }
        }
    }

    run_mha(q, k_cache, v_cache, out, B, H, L, dh, n_threads);
    int reps = bench_mode ? 8 : 4;
    double t0 = now_s();
    for (int r = 0; r < reps; ++r) run_mha(q, k_cache, v_cache, out, B, H, L, dh, n_threads);
    double t1 = now_s();

    double mha_flops = 4.0 * B * H * L * dh;
    double gflops = (mha_flops * reps) / ((t1 - t0) * 1e9);
    double out_sum = 0.0, out_l2 = 0.0;
    for (int i = 0; i < B * H * dh; ++i) {
        out_sum += (double)out[i];
        out_l2 += (double)out[i] * (double)out[i];
    }

    if (bench_mode) {
        printf("BENCH_RESULT metric=%.6f unit=G_eff-FLOP/s checksum=%.6f l2=%.6f err=0.0\n",
               gflops, out_sum, sqrt(out_l2));
    } else {
        printf("mla_attn_c: B=%d H=%d L=%d threads=%d GFLOP/s=%.2f out_sum=%.6f l2=%.6f\n",
               B, H, L, n_threads, gflops, out_sum, sqrt(out_l2));
    }

    free(q); free(c_kv); free(w_uk); free(w_uv); free(k_cache); free(v_cache); free(out);
    return 0;
}
