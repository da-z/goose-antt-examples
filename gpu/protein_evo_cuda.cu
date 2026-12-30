// Head-to-head CUDA 13.5 + NVIDIA cuBLAS StridedBatched SGEMM baseline for AlphaFold2/3 Evoformer
// Triangle Multiplicative Update (N=256, C=128 = 2.15B triangle MACs) vs Goose GPU (`gpu/protein_evo_gpu.goose`).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __forceinline__ float evo_sig(float x) {
    return 0.5f + (0.5f * x) / (1.0f + fabsf(x));
}

__global__ void k_gate_ab(const float *xa, const float *ga, const float *xbt, const float *gbt, float *a, float *bt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = xa[i] * evo_sig(ga[i]);
    bt[i] = xbt[i] * evo_sig(gbt[i]);
}

__global__ void k_out_res(const float *o, const float *zin, const float *gout, float *zout, float inv_n, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    zout[i] = zin[i] + evo_sig(gout[i]) * (o[i] * inv_n);
}

int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s\n", prop.name);

    const int N = 256, C = 128, total = C * N * N, n_reps = 20;
    float *h_zin = (float *)calloc(total, 4);
    float *h_xa = (float *)calloc(total, 4), *h_ga = (float *)calloc(total, 4);
    float *h_xbt = (float *)calloc(total, 4), *h_gbt = (float *)calloc(total, 4);
    float *h_gout = (float *)calloc(total, 4);

    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < total; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_zin[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 0.5f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_xa[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 1.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_ga[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 2.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_xbt[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 1.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_gbt[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 2.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        h_gout[i] = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 2.0f;
    }

    float *d_zin, *d_xa, *d_ga, *d_xbt, *d_gbt, *d_gout, *d_a, *d_bt, *d_o, *d_zout;
    cudaMalloc(&d_zin, total * 4); cudaMemcpy(d_zin, h_zin, total * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_xa, total * 4); cudaMemcpy(d_xa, h_xa, total * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ga, total * 4); cudaMemcpy(d_ga, h_ga, total * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_xbt, total * 4); cudaMemcpy(d_xbt, h_xbt, total * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_gbt, total * 4); cudaMemcpy(d_gbt, h_gbt, total * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_gout, total * 4); cudaMemcpy(d_gout, h_gout, total * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_a, total * 4);
    cudaMalloc(&d_bt, total * 4);
    cudaMalloc(&d_o, total * 4);
    cudaMalloc(&d_zout, total * 4);

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f, beta = 0.0f;
    long long stride = (long long)N * N;
    int blocks = (total + 255) / 256;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double sum_ms = 0.0;
    for (int rep = 0; rep < n_reps + 5; rep++) {
        cudaEventRecord(ev0);
        k_gate_ab<<<blocks, 256>>>(d_xa, d_ga, d_xbt, d_gbt, d_a, d_bt, total);
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                                  &alpha, d_bt, N, stride, d_a, N, stride,
                                  &beta, d_o, N, stride, C);
        k_out_res<<<blocks, 256>>>(d_o, d_zin, d_gout, d_zout, 1.0f / (float)N, total);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (rep >= 5) sum_ms += ms;
    }

    float *h_zout = (float *)calloc(total, 4);
    cudaMemcpy(h_zout, d_zout, total * 4, cudaMemcpyDeviceToHost);
    double z_sum = 0.0;
    for (int i = 0; i < total; i++) z_sum += h_zout[i];
    double avg_ms = sum_ms / (double)n_reps;
    double tmac = (double)((int64_t)C * N * N * N) / (avg_ms * 1e9);
    printf("CUDA 13.5 + cuBLAS StridedBatched | N=%d C=%d | %.2f ms (%.2f T tri-mac/s) | z_sum=%.1f\n",
           N, C, avg_ms, tmac, z_sum);

    cublasDestroy(handle);
    return 0;
}
