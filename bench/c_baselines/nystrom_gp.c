// C11 Exact Cholesky Gaussian Process / Kernel Ridge Regression baseline (O(N^3)).
// Forms the full N x N RBF Gram matrix K + sigma^2 I, computes blocked Cholesky L L^T = K,
// solves L L^T alpha = y, and predicts y_hat_* = K_*N alpha.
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

static inline float rbf_pade(float z) {
    if (z > 64.0f) z = 64.0f;
    float t = z * 0.125f;
    float q = 1.0f + t + 0.5f * t * t;
    float u = 1.0f / q;
    float u2 = u * u;
    float u4 = u2 * u2;
    return u4 * u4;
}

static float target_fn(const float *x, int off, int d) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int j = 0; j < d; ++j) {
        float v = x[off + j];
        float a0 = v - 0.5f;
        float a1 = v + 0.45f;
        float a2 = v - ((j & 1) == 0 ? 0.4f : -0.4f);
        float a3 = v - ((j & 2) == 0 ? -0.35f : 0.35f);
        d0 += a0 * a0;
        d1 += a1 * a1;
        d2 += a2 * a2;
        d3 += a3 * a3;
    }
    return 1.4f * rbf_pade(0.18f * d0) - 1.1f * rbf_pade(0.22f * d1)
         + 0.9f * rbf_pade(0.15f * d2) - 0.7f * rbf_pade(0.20f * d3)
         + 0.3f * (float)sin((double)(x[off] + x[off + 1]));
}

typedef struct {
    int tid, n_threads;
    int n_tr, n_te, d;
    float gamma, sigma2;
    const float *x_tr, *x_te;
    float *k_mat;
    const float *alpha;
    float *y_pred;
    int k0, bs;
} WorkerArgs;

static void *build_gram_worker(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    int N = a->n_tr, D = a->d;
    float gamma = a->gamma, sigma2 = a->sigma2;
    for (int i = a->tid; i < N; i += a->n_threads) {
        const float *xi = a->x_tr + (size_t)i * D;
        float *row = a->k_mat + (size_t)i * N;
        for (int j = 0; j <= i; ++j) {
            const float *xj = a->x_tr + (size_t)j * D;
            float dist = 0.0f;
            for (int k = 0; k < D; ++k) {
                float diff = xi[k] - xj[k];
                dist += diff * diff;
            }
            float kv = rbf_pade(gamma * dist);
            row[j] = (i == j) ? (kv + sigma2) : kv;
        }
    }
    return NULL;
}

static void *trailing_update_worker(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    int N = a->n_tr, k0 = a->k0, bs = a->bs;
    int k1 = k0 + bs;
    float *L = a->k_mat;
    for (int i = k1 + a->tid; i < N; i += a->n_threads) {
        float *Li = L + (size_t)i * N;
        for (int j = k1; j <= i; ++j) {
            const float *Lj = L + (size_t)j * N;
            float sum = 0.0f;
            for (int p = k0; p < k1; ++p) {
                sum += Li[p] * Lj[p];
            }
            Li[j] -= sum;
        }
    }
    return NULL;
}

static void *predict_worker(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    int N = a->n_tr, M = a->n_te, D = a->d;
    float gamma = a->gamma;
    for (int i = a->tid; i < M; i += a->n_threads) {
        const float *xi = a->x_te + (size_t)i * D;
        float pred = 0.0f;
        for (int j = 0; j < N; ++j) {
            const float *xj = a->x_tr + (size_t)j * D;
            float dist = 0.0f;
            for (int k = 0; k < D; ++k) {
                float diff = xi[k] - xj[k];
                dist += diff * diff;
            }
            pred += rbf_pade(gamma * dist) * a->alpha[j];
        }
        a->y_pred[i] = pred;
    }
    return NULL;
}

static void run_exact_gp(
    const float *x_tr, const float *y_tr, const float *x_te,
    float *k_mat, float *alpha, float *y_pred,
    int N, int M, int D, float gamma, float sigma2, int n_threads
) {
    pthread_t threads[16];
    WorkerArgs args[16];

    // 1. Build lower triangle of K + sigma^2 I
    if (n_threads == 1) {
        args[0] = (WorkerArgs){0, 1, N, M, D, gamma, sigma2, x_tr, x_te, k_mat, alpha, y_pred, 0, 0};
        build_gram_worker(&args[0]);
    } else {
        for (int t = 0; t < n_threads; ++t) {
            args[t] = (WorkerArgs){t, n_threads, N, M, D, gamma, sigma2, x_tr, x_te, k_mat, alpha, y_pred, 0, 0};
            pthread_create(&threads[t], NULL, build_gram_worker, &args[t]);
        }
        for (int t = 0; t < n_threads; ++t) pthread_join(threads[t], NULL);
    }

    // 2. Blocked Cholesky L L^T = K (block size 64)
    const int BS = 64;
    for (int k0 = 0; k0 < N; k0 += BS) {
        int bs = (k0 + BS <= N) ? BS : (N - k0);
        // Factor diagonal block [k0..k0+bs, k0..k0+bs]
        for (int j = k0; j < k0 + bs; ++j) {
            float *Lj = k_mat + (size_t)j * N;
            float sum = 0.0f;
            for (int p = k0; p < j; ++p) sum += Lj[p] * Lj[p];
            float diag = Lj[j] - sum;
            if (diag < 1e-6f) diag = 1e-6f;
            float ljj = sqrtf(diag);
            Lj[j] = ljj;
            float inv = 1.0f / ljj;
            for (int i = j + 1; i < k0 + bs; ++i) {
                float *Li = k_mat + (size_t)i * N;
                float s = 0.0f;
                for (int p = k0; p < j; ++p) s += Li[p] * Lj[p];
                Li[j] = (Li[j] - s) * inv;
            }
        }
        int k1 = k0 + bs;
        if (k1 < N) {
            // TRSM on panel [k1..N, k0..k1]
            for (int i = k1; i < N; ++i) {
                float *Li = k_mat + (size_t)i * N;
                for (int j = k0; j < k1; ++j) {
                    const float *Lj = k_mat + (size_t)j * N;
                    float s = Li[j];
                    for (int p = k0; p < j; ++p) s -= Li[p] * Lj[p];
                    Li[j] = s / Lj[j];
                }
            }
            // SYRK trailing update on [k1..N, k1..N]
            if (n_threads == 1) {
                args[0].k0 = k0; args[0].bs = bs;
                trailing_update_worker(&args[0]);
            } else {
                for (int t = 0; t < n_threads; ++t) {
                    args[t].k0 = k0; args[t].bs = bs;
                    pthread_create(&threads[t], NULL, trailing_update_worker, &args[t]);
                }
                for (int t = 0; t < n_threads; ++t) pthread_join(threads[t], NULL);
            }
        }
    }

    // 3. Forward & backward triangular solve
    for (int i = 0; i < N; ++i) {
        const float *Li = k_mat + (size_t)i * N;
        float s = y_tr[i];
        for (int k = 0; k < i; ++k) s -= Li[k] * alpha[k];
        alpha[i] = s / Li[i];
    }
    for (int i = N - 1; i >= 0; --i) {
        float s = alpha[i];
        for (int k = i + 1; k < N; ++k) s -= k_mat[(size_t)k * N + i] * alpha[k];
        alpha[i] = s / k_mat[(size_t)i * N + i];
    }

    // 4. Test predictions y_hat_* = K_*N alpha
    if (n_threads == 1) {
        predict_worker(&args[0]);
    } else {
        for (int t = 0; t < n_threads; ++t) {
            pthread_create(&threads[t], NULL, predict_worker, &args[t]);
        }
        for (int t = 0; t < n_threads; ++t) pthread_join(threads[t], NULL);
    }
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

    int N = bench_mode ? 4096 : 1024;
    int M = bench_mode ? 1024 : 256;
    int D = 16;
    float gamma = 0.12f, sigma2 = 0.01f;

    float *x_tr = (float *)malloc((size_t)N * D * sizeof(float));
    float *y_tr = (float *)malloc((size_t)N * sizeof(float));
    float *x_te = (float *)malloc((size_t)M * D * sizeof(float));
    float *y_te = (float *)malloc((size_t)M * sizeof(float));
    float *y_pred = (float *)malloc((size_t)M * sizeof(float));
    float *k_mat = (float *)malloc((size_t)N * N * sizeof(float));
    float *alpha = (float *)malloc((size_t)N * sizeof(float));

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) x_tr[i * D + j] = (lcg_next(&rng) - 0.5f) * 2.4f;
        float noise = (lcg_next(&rng) - 0.5f) * 0.04f;
        y_tr[i] = target_fn(x_tr, i * D, D) + noise;
    }
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < D; ++j) x_te[i * D + j] = (lcg_next(&rng) - 0.5f) * 2.4f;
        y_te[i] = target_fn(x_te, i * D, D);
    }

    double t0 = now_s();
    run_exact_gp(x_tr, y_tr, x_te, k_mat, alpha, y_pred, N, M, D, gamma, sigma2, n_threads);
    double t1 = now_s();
    double elapsed_s = t1 - t0;

    double nf = (double)N, mf = (double)M, df = (double)D;
    double exact_flops = nf * nf * (3.0 * df + 8.0) + (nf * nf * nf) / 3.0 + 2.0 * nf * nf + mf * nf * (3.0 * df + 10.0);
    double gflops = exact_flops / (elapsed_s * 1e9);

    double mse = 0.0, pred_sum = 0.0;
    for (int i = 0; i < M; ++i) {
        double diff = (double)y_pred[i] - (double)y_te[i];
        mse += diff * diff;
        pred_sum += (double)y_pred[i];
    }
    double rmse = sqrt(mse / mf);

    if (bench_mode) {
        printf("BENCH_RESULT metric=%.6f unit=G_eff-FLOP/s checksum=%.6f rmse=%.6f\n", gflops, pred_sum, rmse);
    } else {
        printf("nystrom_gp_c: N=%d M=%d threads=%d GFLOP/s=%.2f rmse=%.6f pred_sum=%.4f\n",
               N, M, n_threads, gflops, rmse, pred_sum);
    }

    free(x_tr); free(y_tr); free(x_te); free(y_te); free(y_pred); free(k_mat); free(alpha);
    return 0;
}
