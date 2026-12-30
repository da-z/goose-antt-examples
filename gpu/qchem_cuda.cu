// CUDA 13.5 head-to-head baseline on RTX 5080 for Quantum Chemistry Boys F_0..F_4.
// Benchmarks BOTH:
//   1. Standard CUDA Boys (erff + upward recursion, standard GPU quantum chemistry)
//   2. Same-algorithm CUDA Boys (AnTT-verified [6/6] Pade + downward recursion)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void boys_cuda_std_erff(int n_threads, const float* __restrict__ t_in, float* __restrict__ sum_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_threads) return;
    float t0 = t_in[i & 16383];
    float acc = 0.0f;
    for (int r = 0; r < 64; r++) {
        float t = t0 + (float)r * 0.015625f;
        float f0, f1, f2, f3, f4;
        if (t < 1e-4f) {
            f0 = 1.0f - t * (1.0f / 3.0f);
            f1 = 1.0f / 3.0f - t * 0.2f;
            f2 = 0.2f - t * (1.0f / 7.0f);
            f3 = 1.0f / 7.0f - t * (1.0f / 9.0f);
            f4 = 1.0f / 9.0f - t * (1.0f / 11.0f);
        } else {
            float st = sqrtf(t);
            float e = expf(-t);
            float inv2t = 0.5f / t;
            f0 = 0.88622692545f * erff(st) / st;
            f1 = (f0 - e) * inv2t;
            f2 = (3.0f * f1 - e) * inv2t;
            f3 = (5.0f * f2 - e) * inv2t;
            f4 = (7.0f * f3 - e) * inv2t;
        }
        acc += (f0 + f1 + f2 + f3 + f4);
    }
    sum_out[i] = acc;
}

__global__ void boys_cuda_pade(int n_threads, const float* __restrict__ t_in, float* __restrict__ sum_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_threads) return;
    float t0 = t_in[i & 16383];
    float acc = 0.0f;
    for (int r = 0; r < 64; r++) {
        float t = t0 + (float)r * 0.015625f;
        float f0, f1, f2, f3, f4;
        if (t < 20.0f) {
            float e = expf(-t);
            float u = t * ((13421772.0f / 16384.0f) / 16384.0f);
            float p = ((((((((8629237.0f / 8192.0f) / 16384.0f) * u + (-3063365.0f / 8388608.0f)) * u
                + ((14933433.0f / 4096.0f) / 4096.0f)) * u + (-5052819.0f / 4194304.0f)) * u
                + (8197777.0f / 8388608.0f)) * u + ((-14588603.0f / 4096.0f) / 8192.0f)) * u
                + ((14913081.0f / 8192.0f) / 16384.0f));
            float q = (((((((309231.0f / 128.0f) * u + (9557513.0f / 8192.0f)) * u
                + (12182835.0f / 16384.0f)) * u + (564759.0f / 2048.0f)) * u
                + (4857471.0f / 65536.0f)) * u + (13054989.0f / 1048576.0f)) * u + 1.0f);
            f4 = p / q;
            f3 = (2.0f * t * f4 + e) * (1.0f / 7.0f);
            f2 = (2.0f * t * f3 + e) * (1.0f / 5.0f);
            f1 = (2.0f * t * f2 + e) * (1.0f / 3.0f);
            f0 = (2.0f * t * f1 + e);
        } else {
            float isqrt = rsqrtf(t);
            float inv2t = 0.5f * isqrt * isqrt;
            f0 = ((14868421.0f / 4096.0f) / 4096.0f) * isqrt;
            f1 = (1.0f * inv2t) * f0;
            f2 = (3.0f * inv2t) * f1;
            f3 = (5.0f * inv2t) * f2;
            f4 = (7.0f * inv2t) * f3;
        }
        acc += (f0 + f1 + f2 + f3 + f4);
    }
    sum_out[i] = acc;
}

int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s\n", prop.name);

    const int n_threads = 1048576;
    const int n_reps = 64;
    const int n_iters = 20;
    const int pool_n = 16384;

    float *h_t = (float*)malloc((size_t)pool_n * sizeof(float));
    float *h_o = (float*)malloc((size_t)n_threads * sizeof(float));
    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int k = 0; k < pool_n; k++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_t[k] = (float)(st & 0xffffffULL) * 5.9604645e-8f * 40.0f;
    }

    float *d_t, *d_o;
    cudaMalloc(&d_t, (size_t)pool_n * sizeof(float));
    cudaMalloc(&d_o, (size_t)n_threads * sizeof(float));
    cudaMemcpy(d_t, h_t, (size_t)pool_n * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double total_pts = (double)n_threads * n_reps * n_iters;

    // 1. Standard CUDA (erff)
    for (int i = 0; i < 2; i++) boys_cuda_std_erff<<<n_threads / 256, 256>>>(n_threads, d_t, d_o);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int i = 0; i < n_iters; i++) boys_cuda_std_erff<<<n_threads / 256, 256>>>(n_threads, d_t, d_o);
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms_std = 0.0f; cudaEventElapsedTime(&ms_std, ev0, ev1);
    cudaMemcpy(h_o, d_o, (size_t)n_threads * sizeof(float), cudaMemcpyDeviceToHost);
    double s1 = 0.0; for (int k = 0; k < 16384; k++) s1 += h_o[k];
    printf("CUDA 13.5 (standard erff upward)         | pts=%dx%d | %.2f ms (%.1f G pts/s) | sum16k=%.1f\n",
           n_threads * n_reps, n_iters, ms_std, total_pts / (ms_std * 1e6), s1);

    // 2. Same-algorithm CUDA (AnTT [6/6] Pade + downward)
    for (int i = 0; i < 2; i++) boys_cuda_pade<<<n_threads / 256, 256>>>(n_threads, d_t, d_o);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int i = 0; i < n_iters; i++) boys_cuda_pade<<<n_threads / 256, 256>>>(n_threads, d_t, d_o);
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms_opt = 0.0f; cudaEventElapsedTime(&ms_opt, ev0, ev1);
    cudaMemcpy(h_o, d_o, (size_t)n_threads * sizeof(float), cudaMemcpyDeviceToHost);
    double s2 = 0.0; for (int k = 0; k < 16384; k++) s2 += h_o[k];
    printf("CUDA 13.5 (same-algo [6/6] Pade)         | pts=%dx%d | %.2f ms (%.1f G pts/s) | sum16k=%.1f\n",
           n_threads * n_reps, n_iters, ms_opt, total_pts / (ms_opt * 1e6), s2);

    cudaFree(d_t); cudaFree(d_o); free(h_t); free(h_o);
    return 0;
}
