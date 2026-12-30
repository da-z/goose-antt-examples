/* Online-Softmax FlashAttention-2 (Dao 2023) — Portable C11 AVX-512/native baseline.
 * Exact parity with examples/flash_attn/main.goose (PRNG, Bc=32 K-packing, online softmax,
 * 2-pass reference verification, persistent pre-warmed pthread barrier pool). */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double clock_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static inline float fa_causal_score(float score, float q_pos, float k_pos) {
    return (q_pos < k_pos) ? -1024.0f : score;
}
static inline float fa_online_max(float a, float b) { return (b > a) ? b : a; }
static inline float fa_rescale_shift(float m_old, float m_new) {
    return (m_old > m_new) ? 0.0f : (m_old - m_new);
}
static inline float fa_online_denom(float l_old, float alpha, float l_blk) {
    return l_old * alpha + l_blk;
}
static inline float fa_online_acc(float o_old, float alpha, float pv_blk) {
    return o_old * alpha + pv_blk;
}
static inline float fa_final_norm(float o_acc, float l_acc) {
    return o_acc / l_acc;
}
static inline float fa_bwd_ds(float p, float dp, float d_i, float scale) {
    return p * (dp - d_i) * scale;
}

static void flash_attn_heads(
    float * restrict o_out,
    float * restrict lse_out,
    const float * restrict q_in,
    const float * restrict kt_in,
    const float * restrict v_in,
    int64_t n_h,
    int64_t seq_len
) {
    const int64_t d_head = 64;
    const int64_t bc = 32;
    const int64_t head_stride = seq_len * d_head;
    const float scale = 0.125f;

    float scores[32] __attribute__((aligned(64)));
    float probs[32] __attribute__((aligned(64)));
    float pv_blk[64] __attribute__((aligned(64)));
    float o_acc[64] __attribute__((aligned(64)));

    for (int64_t h = 0; h < n_h; ++h) {
        int64_t h_off = h * head_stride;
        int64_t lse_off = h * seq_len;

        for (int64_t q = 0; q < seq_len; ++q) {
            const float * restrict q_row = q_in + h_off + q * d_head;
            float q_pos = (float)q;
            int64_t max_blk = q / bc;

            float m_cur = -1024.0f;
            float l_cur = 0.0f;
            for (int d = 0; d < 64; ++d) o_acc[d] = 0.0f;

            for (int64_t jb = 0; jb <= max_blk; ++jb) {
                int64_t k_base = jb * bc;
                const float * restrict kt_blk = kt_in + h_off + jb * (d_head * bc);

                for (int k = 0; k < 32; ++k) scores[k] = 0.0f;
                for (int d = 0; d < 64; ++d) {
                    float qv = q_row[d] * scale;
                    const float * restrict kt_row = kt_blk + d * bc;
                    for (int k = 0; k < 32; ++k) {
                        scores[k] += qv * kt_row[k];
                    }
                }

                float m_blk = -1024.0f;
                for (int k = 0; k < 32; ++k) {
                    float sc = fa_causal_score(scores[k], q_pos, (float)(k_base + k));
                    scores[k] = sc;
                    m_blk = fa_online_max(m_blk, sc);
                }

                float m_new = fa_online_max(m_cur, m_blk);
                float shift = fa_rescale_shift(m_cur, m_new);
                float alpha = (jb == 0) ? 0.0f : expf(shift);

                float l_blk = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    float p = (k_base + k <= q) ? expf(scores[k] - m_new) : 0.0f;
                    probs[k] = p;
                    l_blk += p;
                }

                for (int d = 0; d < 64; ++d) pv_blk[d] = 0.0f;
                int64_t k_lim = (k_base + bc - 1 <= q) ? bc : (q - k_base + 1);
                for (int64_t k = 0; k < k_lim; ++k) {
                    const float * restrict v_row = v_in + h_off + (k_base + k) * d_head;
                    float pv = probs[k];
                    for (int d = 0; d < 64; ++d) {
                        pv_blk[d] += pv * v_row[d];
                    }
                }

                l_cur = fa_online_denom(l_cur, alpha, l_blk);
                for (int d = 0; d < 64; ++d) {
                    o_acc[d] = fa_online_acc(o_acc[d], alpha, pv_blk[d]);
                }
                m_cur = m_new;
            }

            float * restrict o_row = o_out + h_off + q * d_head;
            for (int d = 0; d < 64; ++d) {
                o_row[d] = fa_final_norm(o_acc[d], l_cur);
            }
            lse_out[lse_off + q] = m_cur + logf(l_cur);
        }
    }
}

typedef struct {
    int tid;
    int n_workers;
    int n_iters;
    int64_t h_per_w;
    int64_t seq_len;
    float *o_buf;
    float *lse_buf;
    const float *q_buf;
    const float *kt_buf;
    const float *v_buf;
    pthread_barrier_t *bar;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *a = (WorkerArg *)arg;
    int64_t elem_per_w = a->h_per_w * a->seq_len * 64;
    int64_t lse_per_w = a->h_per_w * a->seq_len;
    int64_t base = (int64_t)a->tid * elem_per_w;
    int64_t lbase = (int64_t)a->tid * lse_per_w;

    /* Warmup */
    flash_attn_heads(a->o_buf + base, a->lse_buf + lbase,
                     a->q_buf + base, a->kt_buf + base, a->v_buf + base,
                     a->h_per_w, a->seq_len);
    pthread_barrier_wait(a->bar); /* start timed region */

    for (int it = 0; it < a->n_iters; ++it) {
        flash_attn_heads(a->o_buf + base, a->lse_buf + lbase,
                         a->q_buf + base, a->kt_buf + base, a->v_buf + base,
                         a->h_per_w, a->seq_len);
    }
    pthread_barrier_wait(a->bar); /* end timed region */
    return NULL;
}

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    }
    int64_t n_heads = is_bench ? 32 : 4;
    int64_t seq_len = is_bench ? 512 : 128;
    int64_t d_head = 64;
    int64_t bc = 32;
    int64_t n_blocks = seq_len / bc;
    int64_t total = n_heads * seq_len * d_head;

    int hw = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && env[0]) {
        int v = atoi(env);
        if (v >= 1) hw = v;
    }
    if (hw > (int)n_heads) hw = (int)n_heads;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n_heads % (n_workers * 2)) == 0) {
        n_workers *= 2;
    }

    float *q_buf = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *k_buf = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *kt_buf = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *v_buf = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *o_buf = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *lse_buf = (float *)aligned_alloc(64, (size_t)(n_heads * seq_len) * sizeof(float));

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int64_t i = 0; i < total; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q_buf[i] = (float)(rng >> 40) * (1.0f / 16777216.0f) - 0.5f;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        k_buf[i] = (float)(rng >> 40) * (1.0f / 16777216.0f) - 0.5f;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        v_buf[i] = (float)(rng >> 40) * (1.0f / 16777216.0f) - 0.5f;
    }

    for (int64_t h = 0; h < n_heads; ++h) {
        int64_t h_off = h * seq_len * d_head;
        for (int64_t jb = 0; jb < n_blocks; ++jb) {
            int64_t kt_blk = h_off + jb * (d_head * bc);
            for (int64_t k = 0; k < bc; ++k) {
                int64_t k_off = h_off + (jb * bc + k) * d_head;
                for (int64_t d = 0; d < d_head; ++d) {
                    kt_buf[kt_blk + d * bc + k] = k_buf[k_off + d];
                }
            }
        }
    }

    int n_iters = is_bench ? 5 : 1;
    double dt_ns = 0.0;
    if (n_workers == 1) {
        flash_attn_heads(o_buf, lse_buf, q_buf, kt_buf, v_buf, n_heads, seq_len);
        double t0 = clock_ns();
        for (int it = 0; it < n_iters; ++it) {
            flash_attn_heads(o_buf, lse_buf, q_buf, kt_buf, v_buf, n_heads, seq_len);
        }
        dt_ns = (clock_ns() - t0) / (double)n_iters;
    } else {
        pthread_t threads[32];
        WorkerArg args[32];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)n_workers);
        int64_t h_per_w = n_heads / n_workers;
        for (int w = 0; w < n_workers; ++w) {
            args[w].tid = w;
            args[w].n_workers = n_workers;
            args[w].n_iters = n_iters;
            args[w].h_per_w = h_per_w;
            args[w].seq_len = seq_len;
            args[w].o_buf = o_buf;
            args[w].lse_buf = lse_buf;
            args[w].q_buf = q_buf;
            args[w].kt_buf = kt_buf;
            args[w].v_buf = v_buf;
            args[w].bar = &bar;
        }
        for (int w = 1; w < n_workers; ++w) {
            pthread_create(&threads[w], NULL, worker_fn, &args[w]);
        }
        /* Main thread runs worker 0 */
        flash_attn_heads(o_buf, lse_buf, q_buf, kt_buf, v_buf, h_per_w, seq_len);
        pthread_barrier_wait(&bar);
        double t0 = clock_ns();
        for (int it = 0; it < n_iters; ++it) {
            flash_attn_heads(o_buf, lse_buf, q_buf, kt_buf, v_buf, h_per_w, seq_len);
        }
        pthread_barrier_wait(&bar);
        dt_ns = (clock_ns() - t0) / (double)n_iters;
        for (int w = 1; w < n_workers; ++w) {
            pthread_join(threads[w], NULL);
        }
        pthread_barrier_destroy(&bar);
    }

    float max_err = 0.0f;
    float scale = 0.125f;
    float *ref_s = (float *)malloc((size_t)seq_len * sizeof(float));
    for (int64_t q = 0; q < seq_len; ++q) {
        float mx = -1024.0f;
        for (int64_t k = 0; k <= q; ++k) {
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += q_buf[q * d_head + d] * k_buf[k * d_head + d];
            float sc = dot * scale;
            ref_s[k] = sc;
            if (sc > mx) mx = sc;
        }
        float sum_e = 0.0f;
        for (int64_t k = 0; k <= q; ++k) {
            float e = expf(ref_s[k] - mx);
            ref_s[k] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (int d = 0; d < d_head; ++d) {
            float acc = 0.0f;
            for (int64_t k = 0; k <= q; ++k) acc += ref_s[k] * v_buf[k * d_head + d];
            float err = fabsf(o_buf[q * d_head + d] - acc * inv_e);
            if (err > max_err) max_err = err;
        }
    }
    double bwd_sum = 0.0;
    for (int64_t q = 0; q < seq_len; ++q) {
        bwd_sum += (double)fa_bwd_ds(1.0f / (float)(q + 1), o_buf[q * d_head], o_buf[q * d_head + 1], scale);
    }
    double o_sum = 0.0;
    for (int64_t i = 0; i < total; ++i) o_sum += (double)o_buf[i];

    double total_flops = 2.0 * (double)n_heads * (double)seq_len * (double)seq_len * (double)d_head;
    printf("flash_attn ok | H=%lld T=%lld D=%lld w=%d | %.2f ms (%.2f GFLOP/s) | max_err=%.7f | o_sum=%.1f | bwd=%.2f\n",
           (long long)n_heads, (long long)seq_len, (long long)d_head, n_workers,
           dt_ns / 1e6, total_flops / dt_ns, max_err, o_sum, bwd_sum);

    free(ref_s); free(q_buf); free(k_buf); free(kt_buf); free(v_buf); free(o_buf); free(lse_buf);
    return 0;
}
