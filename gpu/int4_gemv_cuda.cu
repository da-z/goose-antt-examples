// CUDA 13.5 + NVIDIA cuBLAS FP32 LLM decode GEMV baseline (M=8192, K=4096)
// on the exact same weight matrix as examples/int4_gemv and gpu/int4_gemv_gpu.goose.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

static inline float lcg_next(uint64_t &state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t bits = (int64_t)((state >> 33) & 0x7FFFFFFFULL);
    return (float)(bits * (1.0 / 2147483648.0));
}

int main() {
    const int M = 8192, K = 4096, n_grps = K / 32;
    std::vector<float> h_x(K), h_w((size_t)M * K), h_y(M);

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < K; i++) h_x[i] = (lcg_next(rng) - 0.5f) * 0.8f;

    for (int r = 0; r < M; r++) {
        float *wr = h_w.data() + (size_t)r * K;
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

    float *d_w, *d_x, *d_y;
    cudaMalloc(&d_w, (size_t)M * K * sizeof(float));
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));
    cudaMemcpy(d_w, h_w.data(), (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;

    // Row-major W[M, K] * x[K] == col-major W^T[K, M]^T * x[K] => CUBLAS_OP_T with rows=K, cols=M
    cublasSgemv(handle, CUBLAS_OP_T, K, M, &alpha, d_w, K, d_x, 1, &beta, d_y, 1);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost);

    double y_sum = 0.0, y_l2 = 0.0;
    for (float v : h_y) { y_sum += v; y_l2 += (double)v * v; }
    printf("CUDA cuBLAS FP32 GEMV verify: y_sum=%.6f l2=%.6f\n", y_sum, sqrt(y_l2));

    for (int i = 0; i < 8; i++)
        cublasSgemv(handle, CUBLAS_OP_T, K, M, &alpha, d_w, K, d_x, 1, &beta, d_y, 1);
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double best_ms = 1e9;
    const int reps = 128;
    for (int r = 0; r < 8; r++) {
        cudaEventRecord(ev0);
        for (int i = 0; i < reps; i++)
            cublasSgemv(handle, CUBLAS_OP_T, K, M, &alpha, d_w, K, d_x, 1, &beta, d_y, 1);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double per = (double)ms / reps;
        if (per < best_ms) best_ms = per;
    }
    double flops = 2.0 * (double)M * (double)K;
    double tflops = flops / (best_ms * 1e9);
    printf("CUDA 13.5 cuBLAS FP32 GEMV (M=%d, K=%d): %.4f ms/tok | %.2f TFLOP/s\n",
           M, K, best_ms, tflops);

    cublasDestroy(handle);
    return 0;
}
