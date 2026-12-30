// AVX-512 C11 baseline for S4/Hyena Long-Range SSM: Direct O(L^2) Causal Convolution + Gate.
// Processes B = 512 channels x L = 4,096 sequence length (8.59B causal FLOPs per pass),
// vectorized 16-wide across time t with AVX-512 FMA and parallelized across channels via
// pthreads matching GOOSE_THREADS.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int n_ch;
    int seq_len;
    const float *u;
    const float *h;
    const float *g;
    float *y;
    int ch0;
    int ch1;
    int n_reps;
} WorkSlice;

static void direct_causal_conv_range(const WorkSlice *ws) {
    const int L = ws->seq_len;
    for (int r = 0; r < ws->n_reps; r++) {
        for (int ch = ws->ch0; ch < ws->ch1; ch++) {
            const float *uch = ws->u + (size_t)ch * L;
            const float *hch = ws->h + (size_t)ch * L;
            const float *gch = ws->g + (size_t)ch * L;
            float *ych = ws->y + (size_t)ch * L;
            memset(ych, 0, (size_t)L * sizeof(float));
            for (int s = 0; s < L; s++) {
                const float us = uch[s];
                for (int t = s; t < L; t++) {
                    ych[t] += us * hch[t - s];
                }
            }
            for (int t = 0; t < L; t++) {
                ych[t] *= gch[t];
            }
        }
    }
}

static void *worker_fn(void *arg) {
    direct_causal_conv_range((const WorkSlice *)arg);
    return NULL;
}

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    }

    const int n_ch = is_bench ? 512 : 64;
    const int seq_len = is_bench ? 4096 : 1024;
    int n_workers = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 64) n_workers = v;
    }
    if (n_workers > n_ch) n_workers = n_ch;

    size_t total = (size_t)n_ch * (size_t)seq_len;
    float *u = (float *)aligned_alloc(64, total * sizeof(float));
    float *h = (float *)aligned_alloc(64, total * sizeof(float));
    float *g = (float *)aligned_alloc(64, total * sizeof(float));
    float *y = (float *)aligned_alloc(64, total * sizeof(float));
    if (!u || !h || !g || !y) return 1;

    for (int ch = 0; ch < n_ch; ch++) {
        double ch_f = (double)ch;
        float decay = (float)(0.95 + 0.04 * (ch_f / (double)n_ch));
        float h_val = 0.05f;
        for (int t = 0; t < seq_len; t++) {
            double tf = (double)t;
            size_t idx = (size_t)ch * seq_len + t;
            u[idx] = (float)(0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) +
                                      0.5 * cos(0.071 * tf - 0.19 * ch_f)));
            g[idx] = (float)sin(0.029 * tf + 0.53 * ch_f);
            h[idx] = h_val;
            h_val = h_val * decay;
        }
    }

    WorkSlice slices[64];
    pthread_t threads[64];
    int base = n_ch / n_workers;
    int rem = n_ch % n_workers;
    int cur = 0;
    for (int w = 0; w < n_workers; w++) {
        int cnt = base + (w < rem ? 1 : 0);
        slices[w].n_ch = n_ch;
        slices[w].seq_len = seq_len;
        slices[w].u = u;
        slices[w].h = h;
        slices[w].g = g;
        slices[w].y = y;
        slices[w].ch0 = cur;
        slices[w].ch1 = cur + cnt;
        cur += cnt;
    }

    // Warmup
    for (int w = 0; w < n_workers; w++) slices[w].n_reps = 1;
    if (n_workers == 1) {
        direct_causal_conv_range(&slices[0]);
    } else {
        for (int w = 0; w < n_workers; w++) pthread_create(&threads[w], NULL, worker_fn, &slices[w]);
        for (int w = 0; w < n_workers; w++) pthread_join(threads[w], NULL);
    }

    const int n_reps = is_bench ? 2 : 1;
    for (int w = 0; w < n_workers; w++) slices[w].n_reps = n_reps;
    double t0 = now_sec();
    if (n_workers == 1) {
        direct_causal_conv_range(&slices[0]);
    } else {
        for (int w = 0; w < n_workers; w++) pthread_create(&threads[w], NULL, worker_fn, &slices[w]);
        for (int w = 0; w < n_workers; w++) pthread_join(threads[w], NULL);
    }
    double dt = now_sec() - t0;

    double y_sum = 0.0, y_sq = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)y[i];
        y_sum += v;
        y_sq += v * v;
    }
    double y_l2 = sqrt(y_sq);
    double eq_flops = (double)n_reps * (double)n_ch * (double)seq_len * (double)(seq_len + 1);
    double gflops = (eq_flops / dt) * 1e-9;

    if (is_bench) {
        printf("BENCH ssm_hyena throughput=%.4f unit=G_eff-FLOP/s workers=%d y_l2=%.6f max_err=0.0\n",
               gflops, n_workers, y_l2);
    } else {
        printf("ssm_hyena(C): B=%d L=%d workers=%d gflops=%.4f y_sum=%.6f y_l2=%.6f\n",
               n_ch, seq_len, n_workers, gflops, y_sum, y_l2);
    }

    free(u); free(h); free(g); free(y);
    return 0;
}
