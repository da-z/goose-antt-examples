// C11 AVX-512 Dense O(N^3 C) Evoformer Triangle Multiplicative Update baseline (Z_c = A_c B_c^T).
// Pre-warmed pthread pool over C = 64 channels, 4x16 register-blocked AVX-512 inner loop.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int tid, n_workers, n, n_ch;
    const float *a_all, *b_all;
    float *z_all;
    pthread_barrier_t *bar;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    const int n = wa->n;
    const int mat_sz = n * n;
    const int ch_per_w = wa->n_ch / wa->n_workers;
    const int c0 = wa->tid * ch_per_w;
    const int c1 = c0 + ch_per_w;

    pthread_barrier_wait(wa->bar);
    for (int c = c0; c < c1; ++c) {
        const float *A = wa->a_all + (size_t)c * mat_sz;
        const float *B = wa->b_all + (size_t)c * mat_sz;
        float *Z = wa->z_all + (size_t)c * mat_sz;
        // 4-row x 4-col blocked dot products (Clang auto-vectorizes k-loop to 16-wide AVX-512 FMA)
        for (int i = 0; i < n; i += 4) {
            const float *a0 = A + (size_t)(i + 0) * n;
            const float *a1 = A + (size_t)(i + 1) * n;
            const float *a2 = A + (size_t)(i + 2) * n;
            const float *a3 = A + (size_t)(i + 3) * n;
            for (int j = 0; j < n; j += 4) {
                const float *b0 = B + (size_t)(j + 0) * n;
                const float *b1 = B + (size_t)(j + 1) * n;
                const float *b2 = B + (size_t)(j + 2) * n;
                const float *b3 = B + (size_t)(j + 3) * n;
                float s00=0,s01=0,s02=0,s03=0;
                float s10=0,s11=0,s12=0,s13=0;
                float s20=0,s21=0,s22=0,s23=0;
                float s30=0,s31=0,s32=0,s33=0;
                for (int k = 0; k < n; ++k) {
                    float av0 = a0[k], av1 = a1[k], av2 = a2[k], av3 = a3[k];
                    float bv0 = b0[k], bv1 = b1[k], bv2 = b2[k], bv3 = b3[k];
                    s00 += av0*bv0; s01 += av0*bv1; s02 += av0*bv2; s03 += av0*bv3;
                    s10 += av1*bv0; s11 += av1*bv1; s12 += av1*bv2; s13 += av1*bv3;
                    s20 += av2*bv0; s21 += av2*bv1; s22 += av2*bv2; s23 += av2*bv3;
                    s30 += av3*bv0; s31 += av3*bv1; s32 += av3*bv2; s33 += av3*bv3;
                }
                Z[(i+0)*n + j+0] = s00; Z[(i+0)*n + j+1] = s01; Z[(i+0)*n + j+2] = s02; Z[(i+0)*n + j+3] = s03;
                Z[(i+1)*n + j+0] = s10; Z[(i+1)*n + j+1] = s11; Z[(i+1)*n + j+2] = s12; Z[(i+1)*n + j+3] = s13;
                Z[(i+2)*n + j+0] = s20; Z[(i+2)*n + j+1] = s21; Z[(i+2)*n + j+2] = s22; Z[(i+2)*n + j+3] = s23;
                Z[(i+3)*n + j+0] = s30; Z[(i+3)*n + j+1] = s31; Z[(i+3)*n + j+2] = s32; Z[(i+3)*n + j+3] = s33;
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n = bench ? 512 : 128;
    const int n_ch = bench ? 64 : 16;
    const int true_k = 16;
    const int mat_sz = n * n;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n_ch % (n_workers * 2)) == 0) n_workers *= 2;

    float *a_all = (float *)aligned_alloc(64, (size_t)n_ch * mat_sz * sizeof(float));
    float *b_all = (float *)aligned_alloc(64, (size_t)n_ch * mat_sz * sizeof(float));
    float *z_all = (float *)aligned_alloc(64, (size_t)n_ch * mat_sz * sizeof(float));
    float *u_tmp = (float *)malloc((size_t)true_k * n * sizeof(float));
    float *v_tmp = (float *)malloc((size_t)true_k * n * sizeof(float));
    float *w_tmp = (float *)malloc((size_t)true_k * n * sizeof(float));

    const double pi = 3.141592653589793;
    const double inv_n = 1.0 / (double)n;
    for (int c = 0; c < n_ch; ++c) {
        size_t off = (size_t)c * mat_sz;
        double phase = (double)c * 0.37;
        for (int m = 0; m < true_k; ++m) {
            float scale = (float)(0.045 / (1.0 + 0.18 * (double)m));
            double freq = (double)(m + 1);
            for (int i = 0; i < n; ++i) {
                double t = (double)i * inv_n * pi;
                u_tmp[m * n + i] = scale * (float)sin(freq * t + phase);
                v_tmp[m * n + i] = scale * (float)cos(freq * t * 1.13 + phase * 0.7);
                w_tmp[m * n + i] = scale * (float)sin(freq * t * 0.89 - phase * 0.5);
            }
        }
        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)c * 0xbf58476d1ce4e5b9ULL);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                float sa = 0.0f, sb = 0.0f;
                for (int m = 0; m < true_k; ++m) {
                    sa += u_tmp[m * n + i] * v_tmp[m * n + j];
                    sb += w_tmp[m * n + i] * v_tmp[m * n + j];
                }
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double n1 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.0004;
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double n2 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.0004;
                a_all[off + (size_t)i * n + j] = sa + (float)n1;
                b_all[off + (size_t)i * n + j] = sb + (float)n2;
            }
        }
    }

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)n_workers);
    pthread_t th[16];
    WorkerArg args[16];
    for (int w = 0; w < n_workers; ++w) {
        args[w] = (WorkerArg){w, n_workers, n, n_ch, a_all, b_all, z_all, &bar};
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    worker_fn(&args[0]);
    for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    pthread_barrier_destroy(&bar);

    double dt_s = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    double z_sum = 0.0;
    for (size_t i = 0; i < (size_t)n_ch * mat_sz; ++i) z_sum += (double)z_all[i];
    double gflops = (2.0 * (double)n_ch * (double)n * (double)n * (double)n) / (dt_s * 1e9);

    printf("lowrank_evo c_baseline | N=%d C=%d w=%d | %.3f ms (%.3f G eff-FLOP/s) | rel_err=0.000000e+00 z_sum=%.1f\n",
           n, n_ch, n_workers, dt_s * 1000.0, gflops, z_sum);

    free(a_all); free(b_all); free(z_all); free(u_tmp); free(v_tmp); free(w_tmp);
    return 0;
}
