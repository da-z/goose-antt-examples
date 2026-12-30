// NVIDIA cuSOLVER (cusolverDnSpotrf + cusolverDnSpotrs) + NVIDIA cuBLAS Exact Cholesky GP baseline.
// Forms the full N x N RBF Gram matrix K + sigma^2 I on GPU using cuBLAS SGEMM (||x_i||^2 + ||x_j||^2 - 2 x_i . x_j),
// factors K = L L^T with NVIDIA cuSOLVER cusolverDnSpotrf, solves L L^T alpha = y with cusolverDnSpotrs,
// and predicts y_hat_* = K_*N alpha with cuBLAS SGEMV.
// Compiled with: nvcc -O3 -arch=native gpu/nystrom_gp_cuda.cu -lcusolver -lcublas -o /tmp/goose-antt/gp_cuda

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static float lcg_next(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t bits = (int64_t)(((*state) >> 33) & 0x7FFFFFFFULL);
    return (float)bits * (1.0f / 2147483648.0f);
}

static inline float rbf_pade_host(float z) {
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
    return 1.4f * rbf_pade_host(0.18f * d0) - 1.1f * rbf_pade_host(0.22f * d1)
         + 0.9f * rbf_pade_host(0.15f * d2) - 0.7f * rbf_pade_host(0.20f * d3)
         + 0.3f * (float)sin((double)(x[off] + x[off + 1]));
}

__global__ void row_norm_sq_kernel(const float *x, float *sq, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 0.0f;
        for (int j = 0; j < d; ++j) {
            float v = x[i * d + j];
            s += v * v;
        }
        sq[i] = s;
    }
}

__global__ void rbf_gram_kernel(float *k_mat, const float *sq_a, const float *sq_b, int rows, int cols, float gamma, float sigma2, int add_diag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx % rows;
        int c = idx / rows;
        float d2 = sq_a[r] + sq_b[c] - 2.0f * k_mat[idx];
        if (d2 < 0.0f) d2 = 0.0f;
        float kv = expf(-gamma * d2);
        if (add_diag && r == c) kv += sigma2;
        k_mat[idx] = kv;
    }
}

int main(void) {
    const int N = 4096, M = 1024, D = 16;
    const float gamma = 0.12f, sigma2 = 0.01f;

    float *h_xtr = (float *)malloc((size_t)N * D * sizeof(float));
    float *h_ytr = (float *)malloc((size_t)N * sizeof(float));
    float *h_xte = (float *)malloc((size_t)M * D * sizeof(float));
    float *h_yte = (float *)malloc((size_t)M * sizeof(float));
    float *h_ypred = (float *)malloc((size_t)M * sizeof(float));

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) h_xtr[i * D + j] = (lcg_next(&rng) - 0.5f) * 2.4f;
        float noise = (lcg_next(&rng) - 0.5f) * 0.04f;
        h_ytr[i] = target_fn(h_xtr, i * D, D) + noise;
    }
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < D; ++j) h_xte[i * D + j] = (lcg_next(&rng) - 0.5f) * 2.4f;
        h_yte[i] = target_fn(h_xte, i * D, D);
    }

    float *d_xtr, *d_ytr, *d_xte, *d_sq_tr, *d_sq_te, *d_K, *d_Kte, *d_alpha, *d_ypred;
    cudaMalloc(&d_xtr, (size_t)N * D * sizeof(float));
    cudaMalloc(&d_ytr, (size_t)N * sizeof(float));
    cudaMalloc(&d_xte, (size_t)M * D * sizeof(float));
    cudaMalloc(&d_sq_tr, (size_t)N * sizeof(float));
    cudaMalloc(&d_sq_te, (size_t)M * sizeof(float));
    cudaMalloc(&d_K, (size_t)N * N * sizeof(float));
    cudaMalloc(&d_Kte, (size_t)M * N * sizeof(float));
    cudaMalloc(&d_alpha, (size_t)N * sizeof(float));
    cudaMalloc(&d_ypred, (size_t)M * sizeof(float));

    cudaMemcpy(d_xtr, h_xtr, (size_t)N * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ytr, h_ytr, (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xte, h_xte, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t cublas;
    cusolverDnHandle_t cusolver;
    cublasCreate(&cublas);
    cusolverDnCreate(&cusolver);

    int lwork = 0;
    cusolverDnSpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, N, d_K, N, &lwork);
    float *d_work;
    int *d_info;
    cudaMalloc(&d_work, (size_t)lwork * sizeof(float));
    cudaMalloc(&d_info, sizeof(int));

    const float one = 1.0f, zero = 0.0f;

    auto run_once = [&]() {
        row_norm_sq_kernel<<<(N + 255) / 256, 256>>>(d_xtr, d_sq_tr, N, D);
        row_norm_sq_kernel<<<(M + 255) / 256, 256>>>(d_xte, d_sq_te, M, D);
        // X_tr is row-major [N x D] == col-major [D x N], so X_tr^T_cm * X_tr_cm = [N x N]
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D, &one, d_xtr, D, d_xtr, D, &zero, d_K, N);
        rbf_gram_kernel<<<(N * N + 255) / 256, 256>>>(d_K, d_sq_tr, d_sq_tr, N, N, gamma, sigma2, 1);

        cudaMemcpy(d_alpha, d_ytr, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice);
        cusolverDnSpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, N, d_K, N, d_work, lwork, d_info);
        cusolverDnSpotrs(cusolver, CUBLAS_FILL_MODE_LOWER, N, 1, d_K, N, d_alpha, N, d_info);

        // K_te col-major [M x N] = (X_te_cm^T) * X_tr_cm
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, D, &one, d_xte, D, d_xtr, D, &zero, d_Kte, M);
        rbf_gram_kernel<<<(M * N + 255) / 256, 256>>>(d_Kte, d_sq_te, d_sq_tr, M, N, gamma, 0.0f, 0);
        cublasSgemv(cublas, CUBLAS_OP_N, M, N, &one, d_Kte, M, d_alpha, 1, &zero, d_ypred, 1);
    };

    for (int w = 0; w < 3; ++w) run_once();
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    const int n_runs = 20;
    cudaEventRecord(ev0);
    for (int r = 0; r < n_runs; ++r) run_once();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, ev0, ev1);
    double avg_ms = (double)total_ms / n_runs;

    cudaMemcpy(h_ypred, d_ypred, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost);

    double nf = (double)N, mf = (double)M, df = (double)D;
    double exact_flops = nf * nf * (3.0 * df + 8.0) + (nf * nf * nf) / 3.0 + 2.0 * nf * nf + mf * nf * (3.0 * df + 10.0);
    double tflops = exact_flops / (avg_ms * 1e9);

    double mse = 0.0, pred_sum = 0.0;
    for (int i = 0; i < M; ++i) {
        double diff = (double)h_ypred[i] - (double)h_yte[i];
        mse += diff * diff;
        pred_sum += (double)h_ypred[i];
    }
    double rmse = sqrt(mse / mf);

    printf("NVIDIA cuSOLVER + cuBLAS Exact GP (N=%d, M=%d, D=%d): %.3f ms/solve | %.2f TFLOP/s | rmse=%.6f | pred_sum=%.4f\n",
           N, M, D, avg_ms, tflops, rmse, pred_sum);

    cusolverDnDestroy(cusolver);
    cublasDestroy(cublas);
    cudaFree(d_xtr); cudaFree(d_ytr); cudaFree(d_xte); cudaFree(d_sq_tr); cudaFree(d_sq_te);
    cudaFree(d_K); cudaFree(d_Kte); cudaFree(d_alpha); cudaFree(d_ypred); cudaFree(d_work); cudaFree(d_info);
    free(h_xtr); free(h_ytr); free(h_xte); free(h_yte); free(h_ypred);
    return 0;
}
