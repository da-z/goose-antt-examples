// SOTA CPU benchmark: FFTW 3.3 (libfftw3f + pthreads, FFTW_MEASURE, R2C/C2R) on the exact
// ssm_hyena workload (B = 512 channels x L = 4,096 tokens, M = 8,192 FFT causal conv + Hyena gate).

#define _POSIX_C_SOURCE 200809L
#include <fftw3.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_CH 512
#define SEQ_LEN 4096
#define M_FFT 8192
#define M_HALF (M_FFT / 2 + 1)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int ch0, ch1, n_reps;
    const float *u, *g;
    const fftwf_complex *h_spec;
    float *y;
    fftwf_plan plan_fwd;
    fftwf_plan plan_inv;
    float *buf_time;
    fftwf_complex *buf_freq;
} Worker;

static void *worker_fn(void *arg) {
    Worker *w = (Worker *)arg;
    const float inv_m = 1.0f / (float)M_FFT;
    for (int r = 0; r < w->n_reps; r++) {
        for (int ch = w->ch0; ch < w->ch1; ch++) {
            const float *uch = w->u + (size_t)ch * SEQ_LEN;
            const float *gch = w->g + (size_t)ch * SEQ_LEN;
            const fftwf_complex *hch = w->h_spec + (size_t)ch * M_HALF;
            float *ych = w->y + (size_t)ch * SEQ_LEN;

            memcpy(w->buf_time, uch, SEQ_LEN * sizeof(float));
            memset(w->buf_time + SEQ_LEN, 0, SEQ_LEN * sizeof(float));
            fftwf_execute_dft_r2c(w->plan_fwd, w->buf_time, w->buf_freq);

            for (int k = 0; k < M_HALF; k++) {
                float ar = w->buf_freq[k][0], ai = w->buf_freq[k][1];
                float br = hch[k][0], bi = hch[k][1];
                w->buf_freq[k][0] = (ar * br - ai * bi) * inv_m;
                w->buf_freq[k][1] = (ar * bi + ai * br) * inv_m;
            }
            fftwf_execute_dft_c2r(w->plan_inv, w->buf_freq, w->buf_time);
            for (int t = 0; t < SEQ_LEN; t++) {
                ych[t] = w->buf_time[t] * gch[t];
            }
        }
    }
    return NULL;
}

int main(void) {
    int n_workers = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 64) n_workers = v;
    }

    float *u = (float *)fftwf_malloc((size_t)N_CH * SEQ_LEN * sizeof(float));
    float *g = (float *)fftwf_malloc((size_t)N_CH * SEQ_LEN * sizeof(float));
    float *y = (float *)fftwf_malloc((size_t)N_CH * SEQ_LEN * sizeof(float));
    fftwf_complex *h_spec = (fftwf_complex *)fftwf_malloc((size_t)N_CH * M_HALF * sizeof(fftwf_complex));
    float *tmp_t = (float *)fftwf_malloc(M_FFT * sizeof(float));
    fftwf_complex *tmp_f = (fftwf_complex *)fftwf_malloc(M_HALF * sizeof(fftwf_complex));

    fftwf_plan plan_fwd = fftwf_plan_dft_r2c_1d(M_FFT, tmp_t, tmp_f, FFTW_MEASURE);
    fftwf_plan plan_inv = fftwf_plan_dft_c2r_1d(M_FFT, tmp_f, tmp_t, FFTW_MEASURE);

    for (int ch = 0; ch < N_CH; ch++) {
        double ch_f = (double)ch;
        float decay = (float)(0.95 + 0.04 * (ch_f / (double)N_CH));
        float h_val = 0.05f;
        for (int t = 0; t < SEQ_LEN; t++) {
            double tf = (double)t;
            size_t idx = (size_t)ch * SEQ_LEN + t;
            u[idx] = (float)(0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) +
                                      0.5 * cos(0.071 * tf - 0.19 * ch_f)));
            g[idx] = (float)sin(0.029 * tf + 0.53 * ch_f);
            tmp_t[t] = h_val;
            h_val *= decay;
        }
        memset(tmp_t + SEQ_LEN, 0, SEQ_LEN * sizeof(float));
        fftwf_execute_dft_r2c(plan_fwd, tmp_t, tmp_f);
        memcpy(h_spec + (size_t)ch * M_HALF, tmp_f, M_HALF * sizeof(fftwf_complex));
    }

    Worker ws[64];
    pthread_t th[64];
    int base = N_CH / n_workers;
    int rem = N_CH % n_workers;
    int cur = 0;
    for (int w = 0; w < n_workers; w++) {
        int cnt = base + (w < rem ? 1 : 0);
        ws[w].ch0 = cur; ws[w].ch1 = cur + cnt;
        cur += cnt;
        ws[w].u = u; ws[w].g = g; ws[w].h_spec = h_spec; ws[w].y = y;
        ws[w].plan_fwd = plan_fwd; ws[w].plan_inv = plan_inv;
        ws[w].buf_time = (float *)fftwf_malloc(M_FFT * sizeof(float));
        ws[w].buf_freq = (fftwf_complex *)fftwf_malloc(M_HALF * sizeof(fftwf_complex));
    }

    // Warmup
    for (int w = 0; w < n_workers; w++) ws[w].n_reps = 1;
    if (n_workers == 1) worker_fn(&ws[0]);
    else {
        for (int w = 0; w < n_workers; w++) pthread_create(&th[w], NULL, worker_fn, &ws[w]);
        for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
    }

    const int n_reps = 16;
    for (int w = 0; w < n_workers; w++) ws[w].n_reps = n_reps;
    double t0 = now_sec();
    if (n_workers == 1) worker_fn(&ws[0]);
    else {
        for (int w = 0; w < n_workers; w++) pthread_create(&th[w], NULL, worker_fn, &ws[w]);
        for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
    }
    double dt = now_sec() - t0;

    double y_sq = 0.0;
    for (size_t i = 0; i < (size_t)N_CH * SEQ_LEN; i++) y_sq += (double)y[i] * (double)y[i];
    double eq_flops = (double)n_reps * (double)N_CH * (double)SEQ_LEN * (double)(SEQ_LEN + 1);
    printf("FFTW3 R2C/C2R (%2dT): %.3f ms/pass | %.2f G eff-FLOP/s | y_l2=%.6f\n",
           n_workers, (dt / n_reps) * 1e3, (eq_flops / dt) * 1e-9, sqrt(y_sq));

    for (int w = 0; w < n_workers; w++) { fftwf_free(ws[w].buf_time); fftwf_free(ws[w].buf_freq); }
    fftwf_destroy_plan(plan_fwd); fftwf_destroy_plan(plan_inv);
    fftwf_free(tmp_t); fftwf_free(tmp_f);
    fftwf_free(u); fftwf_free(g); fftwf_free(y); fftwf_free(h_spec);
    return 0;
}
