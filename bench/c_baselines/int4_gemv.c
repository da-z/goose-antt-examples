// C11 pthreads FP32 GEMV baseline on the exact same M=8192, K=4096 LLM decode projection
// (134.22 MB FP32 weights vs 20.97 MB AnTT-verified INT4 packed weights in examples/int4_gemv).

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

static inline float lcg_next(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t bits = (int64_t)((*state >> 33) & 0x7FFFFFFFULL);
    return (float)(bits * (1.0 / 2147483648.0));
}

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const float *w_fp32;
    const float *x_in;
    float *y_out;
    int r_lo, r_hi, k;
} WorkerArgs;

static void *gemv_worker(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    const float *w = a->w_fp32;
    const float *x = a->x_in;
    float *y = a->y_out;
    int K = a->k;
    for (int r = a->r_lo; r < a->r_hi; r++) {
        const float *wr = w + (size_t)r * (size_t)K;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int c = 0; c < K; c += 4) {
            acc0 += wr[c + 0] * x[c + 0];
            acc1 += wr[c + 1] * x[c + 1];
            acc2 += wr[c + 2] * x[c + 2];
            acc3 += wr[c + 3] * x[c + 3];
        }
        y[r] = (acc0 + acc1) + (acc2 + acc3);
    }
    return NULL;
}

int main(int argc, char **argv) {
    int bench_mode = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
    }
    int M = bench_mode ? 8192 : 1024;
    int K = bench_mode ? 4096 : 1024;
    int n_grps = K / 32;

    int n_threads = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 16) n_threads = v;
    }

    float *x_in = (float *)aligned_alloc(64, (size_t)K * sizeof(float));
    float *w_fp32 = (float *)aligned_alloc(64, (size_t)M * (size_t)K * sizeof(float));
    float *y_out = (float *)aligned_alloc(64, (size_t)M * sizeof(float));

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < K; i++) x_in[i] = (lcg_next(&rng) - 0.5f) * 0.8f;

    for (int r = 0; r < M; r++) {
        float *wr = w_fp32 + (size_t)r * (size_t)K;
        for (int g = 0; g < n_grps; g++) {
            uint64_t sh = ((uint64_t)r * 2654435761ULL + (uint64_t)g * 2246822519ULL + 17ULL) & 0xFFFFULL;
            float sc = 0.005f + (float)sh * (0.020f / 65535.0f);
            for (int j = 0; j < 32; j++) {
                int col = g * 32 + j;
                uint64_t h = (uint64_t)r * 6364136223846793005ULL + (uint64_t)col * 1442695040888963407ULL + 0x9E3779B97F4A7C15ULL;
                int q = (int)((h >> 28) & 15ULL) - 8;
                wr[col] = (float)q * sc;
            }
        }
    }

    pthread_t th[16];
    WorkerArgs args[16];
    int r_per = M / n_threads;

    // Warmup
    if (n_threads == 1) {
        args[0] = (WorkerArgs){w_fp32, x_in, y_out, 0, M, K};
        gemv_worker(&args[0]);
    } else {
        for (int w = 0; w < n_threads; w++) {
            args[w] = (WorkerArgs){w_fp32, x_in, y_out, w * r_per, (w + 1 == n_threads) ? M : (w + 1) * r_per, K};
            pthread_create(&th[w], NULL, gemv_worker, &args[w]);
        }
        for (int w = 0; w < n_threads; w++) pthread_join(th[w], NULL);
    }

    int reps = bench_mode ? 32 : 8;
    double t0 = now_sec();
    for (int rep = 0; rep < reps; rep++) {
        if (n_threads == 1) {
            gemv_worker(&args[0]);
        } else {
            for (int w = 0; w < n_threads; w++) pthread_create(&th[w], NULL, gemv_worker, &args[w]);
            for (int w = 0; w < n_threads; w++) pthread_join(th[w], NULL);
        }
    }
    double t1 = now_sec();

    double flops = 2.0 * (double)M * (double)K;
    double gflops = (flops * reps) / ((t1 - t0) * 1e9);

    double y_sum = 0.0, y_l2 = 0.0;
    for (int i = 0; i < M; i++) {
        y_sum += y_out[i];
        y_l2 += (double)y_out[i] * (double)y_out[i];
    }
    printf("BENCH_RESULT metric=%.6f unit=G eff-FLOP/s checksum=%.6f l2=%.6f err=0.0\n",
           gflops, y_sum, sqrt(y_l2));

    free(x_in); free(w_fp32); free(y_out);
    return 0;
}
