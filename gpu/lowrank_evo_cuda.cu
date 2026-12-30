// CUDA 13.5 NVIDIA cuBLAS StridedBatched Dense O(N^3 C) Evoformer Triangle Update baseline
// (N = 512, C = 64 => 64 batched 512x512x512 SGEMMs = 17.18B FLOPs).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const int n = 512;
    const int n_ch = 64;
    const int true_k = 16;
    const int mat_sz = n * n;
    const size_t total = (size_t)n_ch * mat_sz;

    float *h_a = (float *)malloc(total * sizeof(float));
    float *h_b = (float *)malloc(total * sizeof(float));
    float *h_z = (float *)malloc(total * sizeof(float));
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
                h_a[off + (size_t)i * n + j] = sa + (float)n1;
                h_b[off + (size_t)i * n + j] = sb + (float)n2;
            }
        }
    }

    float *d_a, *d_b, *d_z;
    cudaMalloc(&d_a, total * sizeof(float));
    cudaMalloc(&d_b, total * sizeof(float));
    cudaMalloc(&d_z, total * sizeof(float));
    cudaMemcpy(d_a, h_a, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, total * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Z = A * B^T  <==>  Col-major Z^T = B * A^T  =>  cublasSgemmStridedBatched(T, N, N, N, N, B, A, Z)
    cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        n, n, n, &alpha, d_b, n, mat_sz, d_a, n, mat_sz, &beta, d_z, n, mat_sz, n_ch);
    cudaDeviceSynchronize();
    cudaMemcpy(h_z, d_z, total * sizeof(float), cudaMemcpyDeviceToHost);

    double z_sum = 0.0;
    for (size_t i = 0; i < total; ++i) z_sum += (double)h_z[i];

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int r = 0; r < 20; ++r) {
        cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n, n, n, &alpha, d_b, n, mat_sz, d_a, n, mat_sz, &beta, d_z, n, mat_sz, n_ch);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_total = 0.0f;
    cudaEventElapsedTime(&ms_total, ev0, ev1);
    double ms = (double)ms_total / 20.0;
    double tflops = (2.0 * (double)n_ch * (double)n * (double)n * (double)n) / (ms * 1e9);

    printf("CUDA 13.5 cuBLAS StridedBatched Dense (N=512, C=64): %.4f ms | %.2f T eff-FLOP/s | z_sum=%.1f\n",
           ms, tflops, z_sum);

    cublasDestroy(handle);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_z);
    free(h_a); free(h_b); free(h_z); free(u_tmp); free(v_tmp); free(w_tmp);
    return 0;
}
