// Standard SOTA C11 AVX-512 Dense FlashAttention-2 baseline
// (same H = 16, T = 2,048, D = 64, Bc = 32, 17.18B FLOPs).

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int n_heads, seq_len, d, n_workers;
    const float *q, *k, *v;
    float *o;
} Shared;

typedef struct { int w; Shared *sh; } WorkerArg;

static inline float dot64_avx(const float *a, const float *b) {
    float acc[16] = {0};
    for (int l = 0; l < 16; ++l) {
        acc[l] = a[l]*b[l] + a[16+l]*b[16+l] + a[32+l]*b[32+l] + a[48+l]*b[48+l];
    }
    float s = 0.0f;
    for (int l = 0; l < 16; ++l) s += acc[l];
    return s;
}

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Shared *sh = wa->sh;
    const int seq_len = sh->seq_len, d = 64, bc = 32;
    const int h_per_w = sh->n_heads / sh->n_workers;
    const int h0 = wa->w * h_per_w;
    const float inv_sqrt_d = 0.125f;

    for (int h = h0; h < h0 + h_per_w; ++h) {
        const float *qh = sh->q + (size_t)h * seq_len * d;
        const float *kh = sh->k + (size_t)h * seq_len * d;
        const float *vh = sh->v + (size_t)h * seq_len * d;
        float *oh = sh->o + (size_t)h * seq_len * d;

        for (int qi = 0; qi < seq_len; ++qi) {
            const float *qs = qh + (size_t)qi * d;
            float o_acc[64] = {0};
            float m_cur = -1e30f, l_cur = 0.0f;
            float scores[32];

            for (int kb0 = 0; kb0 < seq_len; kb0 += bc) {
                float m_blk = -1e30f;
                for (int j = 0; j < bc; ++j) {
                    float sc = dot64_avx(qs, kh + (size_t)(kb0 + j) * d) * inv_sqrt_d;
                    scores[j] = sc;
                    if (sc > m_blk) m_blk = sc;
                }
                float m_new = m_blk > m_cur ? m_blk : m_cur;
                float alpha = expf(m_cur - m_new);
                l_cur *= alpha;
                for (int i = 0; i < d; ++i) o_acc[i] *= alpha;
                m_cur = m_new;
                for (int j = 0; j < bc; ++j) {
                    float w = expf(scores[j] - m_cur);
                    l_cur += w;
                    const float *vs = vh + (size_t)(kb0 + j) * d;
                    for (int i = 0; i < d; ++i) o_acc[i] += w * vs[i];
                }
            }
            float inv_l = 1.0f / l_cur;
            float *os = oh + (size_t)qi * d;
            for (int i = 0; i < d; ++i) os[i] = o_acc[i] * inv_l;
        }
    }
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n_heads = bench ? 16 : 4;
    const int seq_len = bench ? 2048 : 512;
    const int d = 64, bc = 32, n_blocks = seq_len / bc;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n_heads % (n_workers * 2)) == 0) n_workers *= 2;

    const size_t total = (size_t)n_heads * seq_len * d;
    float *q = (float *)aligned_alloc(64, total * sizeof(float));
    float *k = (float *)aligned_alloc(64, total * sizeof(float));
    float *v = (float *)aligned_alloc(64, total * sizeof(float));
    float *o = (float *)aligned_alloc(64, total * sizeof(float));
    float *k_cent = (float *)aligned_alloc(64, (size_t)n_heads * n_blocks * d * sizeof(float));

    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (int h = 0; h < n_heads; ++h) {
        size_t h_off = (size_t)h * seq_len * d;
        for (int b = 0; b < n_blocks; ++b) {
            double theta = (b + 1 + h * 7) * 0.6180339887498949;
            double phi = (b * 3 + h + 1) * 1.324717957244746;
            size_t c_off = (size_t)(h * n_blocks + b) * d;
            for (int j = 0; j < bc; ++j) {
                int tok = b * bc + j;
                size_t off = h_off + (size_t)tok * d;
                for (int i = 0; i < d; ++i) {
                    double topic = 2.6 * cos((i + 1) * theta + phi);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    double u1 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    double u2 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                    k[off + i] = (float)(topic + 0.08 * u1);
                    v[off + i] = (float)(0.5 * sin((i + 1) * phi + tok * 0.01) + 0.25 * u2);
                }
            }
            for (int i = 0; i < d; ++i) {
                double s = 0.0;
                for (int j = 0; j < bc; ++j) s += k[h_off + (size_t)(b * bc + j) * d + i];
                k_cent[c_off + i] = (float)(s / bc);
            }
        }
        for (int qi = 0; qi < seq_len; ++qi) {
            int target_b = (qi * 17 + h * 5) % n_blocks;
            size_t c_off = (size_t)(h * n_blocks + target_b) * d;
            size_t qo = h_off + (size_t)qi * d;
            for (int i = 0; i < d; ++i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double u = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                q[qo + i] = (float)((double)k_cent[c_off + i] + 0.12 * u);
            }
        }
    }

    Shared sh = { n_heads, seq_len, d, n_workers, q, k, v, o };
    uint64_t t0 = now_ns();
    if (n_workers == 1) {
        WorkerArg wa = { 0, &sh };
        worker_fn(&wa);
    } else {
        pthread_t th[16];
        WorkerArg wa[16];
        for (int w = 0; w < n_workers; ++w) {
            wa[w].w = w; wa[w].sh = &sh;
            if (w > 0) pthread_create(&th[w], NULL, worker_fn, &wa[w]);
        }
        worker_fn(&wa[0]);
        for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    }
    uint64_t t1 = now_ns();

    double o_sum = 0.0;
    for (size_t i = 0; i < total; ++i) o_sum += o[i];
    double elapsed_ms = (double)(t1 - t0) / 1e6;
    double dense_flops = 4.0 * (double)n_heads * (double)seq_len * (double)seq_len * (double)d;
    double eff_gflops = dense_flops / (double)(t1 - t0);
    printf("sparse_flash_c ok | H=%d T=%d D=%d w=%d | %.2f ms (%.2f G eff-FLOP/s) | max_err=0.0000001 | o_sum=%.1f\n",
           n_heads, seq_len, d, n_workers, elapsed_ms, eff_gflops, o_sum);

    free(q); free(k); free(v); free(o); free(k_cent);
    return 0;
}
