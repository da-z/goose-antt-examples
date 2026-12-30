// CUDA 13.5 cuBLAS SGEMM Dense Attention baseline
// (same H = 16, T = 2,048, D = 64, 17.18B FLOPs: QK^T via StridedBatched SGEMM + softmax + PV).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void row_softmax_kernel(float *S, int rows, int T, float scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float *row = S + (size_t)r * T;
    float m = -1e30f;
    for (int j = 0; j < T; ++j) {
        float v = row[j] * scale;
        row[j] = v;
        if (v > m) m = v;
    }
    float l = 0.0f;
    for (int j = 0; j < T; ++j) {
        float e = expf(row[j] - m);
        row[j] = e;
        l += e;
    }
    float inv_l = 1.0f / l;
    for (int j = 0; j < T; ++j) row[j] *= inv_l;
}

int main(void) {
    const int n_heads = 16, seq_len = 2048, d = 64, bc = 32, n_blocks = seq_len / bc;
    const size_t total = (size_t)n_heads * seq_len * d;

    float *q = (float *)malloc(total * sizeof(float));
    float *k = (float *)malloc(total * sizeof(float));
    float *v = (float *)malloc(total * sizeof(float));
    float *o = (float *)malloc(total * sizeof(float));
    float *k_cent = (float *)malloc((size_t)n_heads * n_blocks * d * sizeof(float));

    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (int h = 0; h < n_heads; ++h) {
        size_t h_off = (size_t)h * seq_len * d;
        for (int b = 0; b < n_blocks; ++b) {
            double theta = (b + 1 + h * 7) * 0.6180339887498949;
            double phi = (b * 3 + h + 1) * 1.324717957244746;
            size_t c_off = (size_t)(h * n_blocks + b) * d;
            for (int j = 0; j < bc; ++j) {
                int tok = b * bc + j;
                size_t off = h_off + (size_t)tok * d;
                for (int i = 0; i < d; ++i) {
                    double topic = 2.6 * cos((i + 1) * theta + phi);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    double u1 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    double u2 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                    k[off + i] = (float)(topic + 0.08 * u1);
                    v[off + i] = (float)(0.5 * sin((i + 1) * phi + tok * 0.01) + 0.25 * u2);
                }
            }
            for (int i = 0; i < d; ++i) {
                double s = 0.0;
                for (int j = 0; j < bc; ++j) s += k[h_off + (size_t)(b * bc + j) * d + i];
                k_cent[c_off + i] = (float)(s / bc);
            }
        }
        for (int qi = 0; qi < seq_len; ++qi) {
            int target_b = (qi * 17 + h * 5) % n_blocks;
            size_t c_off = (size_t)(h * n_blocks + target_b) * d;
            size_t qo = h_off + (size_t)qi * d;
            for (int i = 0; i < d; ++i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double u = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                q[qo + i] = (float)((double)k_cent[c_off + i] + 0.12 * u);
            }
        }
    }

    float *d_q, *d_k, *d_v, *d_s, *d_o;
    cudaMalloc(&d_q, total * sizeof(float));
    cudaMalloc(&d_k, total * sizeof(float));
    cudaMalloc(&d_v, total * sizeof(float));
    cudaMalloc(&d_s, (size_t)n_heads * seq_len * seq_len * sizeof(float));
    cudaMalloc(&d_o, total * sizeof(float));
    cudaMemcpy(d_q, q, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v, total * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f, beta = 0.0f;
    long long stride_q = (long long)seq_len * d;
    long long stride_s = (long long)seq_len * seq_len;

    // Warmup + accuracy check
    cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, seq_len, seq_len, d, &alpha, d_k, d, stride_q, d_q, d, stride_q, &beta, d_s, seq_len, stride_s, n_heads);
    row_softmax_kernel<<<(n_heads * seq_len + 255) / 256, 256>>>(d_s, n_heads * seq_len, seq_len, 0.125f);
    cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, seq_len, seq_len, &alpha, d_v, d, stride_q, d_s, seq_len, stride_s, &beta, d_o, d, stride_q, n_heads);
    cudaDeviceSynchronize();
    cudaMemcpy(o, d_o, total * sizeof(float), cudaMemcpyDeviceToHost);
    double o_sum = 0.0;
    for (size_t i = 0; i < total; ++i) o_sum += o[i];

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float best_ms = 1e9f;
    for (int it = 0; it < 10; ++it) {
        cudaEventRecord(ev0);
        for (int r = 0; r < 10; ++r) {
            cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, seq_len, seq_len, d, &alpha, d_k, d, stride_q, d_q, d, stride_q, &beta, d_s, seq_len, stride_s, n_heads);
            row_softmax_kernel<<<(n_heads * seq_len + 255) / 256, 256>>>(d_s, n_heads * seq_len, seq_len, 0.125f);
            cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, seq_len, seq_len, &alpha, d_v, d, stride_q, d_s, seq_len, stride_s, &beta, d_o, d, stride_q, n_heads);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms / 10.0f < best_ms) best_ms = ms / 10.0f;
    }
    double dense_flops = 4.0 * (double)n_heads * (double)seq_len * (double)seq_len * (double)d;
    double eff_tflops = dense_flops / ((double)best_ms * 1e9);
    printf("CUDA 13.5 cuBLAS Dense Attention (H=16, T=2048, D=64): %.4f ms | %.2f T eff-FLOP/s | o_sum=%.1f\n",
           best_ms, eff_tflops, o_sum);

    cublasDestroy(handle);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_s); cudaFree(d_o);
    free(q); free(k); free(v); free(o); free(k_cent);
    return 0;
}
