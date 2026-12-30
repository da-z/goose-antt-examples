// Head-to-head CUDA 13.5 + NVIDIA cuBLAS SGEMM (2x) baseline for Cryo-EM 3D Orientation Matching.
// Compares cuBLAS SGEMM dual-GEMM against AnTT-verified idiomatic Goose GPU (`gpu/cryo_em_gpu.goose`)
// on P=16384, R=1024, D=256 (4.29B CTF-modulated comparisons).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void k_prep(const float *obs, const float *ctf, float *oc, float *c2, float *norm, int D) {
    __shared__ float sRed[256];
    int p = blockIdx.x, k = threadIdx.x;
    int idx = p * D + k;
    float ov = obs[idx], cv = ctf[idx];
    oc[idx] = -2.0f * ov * cv;
    c2[idx] = cv * cv;
    sRed[k] = ov * ov;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (k < s) sRed[k] += sRed[k + s];
        __syncthreads();
    }
    if (k == 0) norm[p] = sRed[0];
}

__global__ void k_add_norm_and_best(const float *dist, const float *norm, uint32_t *best_ref, float *best_ll, int R) {
    __shared__ float sVal[256];
    __shared__ uint32_t sIdx[256];
    int p = blockIdx.x, lx = threadIdx.x;
    int base = p * R;
    float on = norm[p];
    float bv = 1e30f;
    uint32_t bi = 0;
    for (int r = lx; r < R; r += 256) {
        float v = dist[base + r] + on;
        if (v < bv) { bv = v; bi = (uint32_t)r; }
    }
    sVal[lx] = bv; sIdx[lx] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (lx < s && sVal[lx + s] < sVal[lx]) { sVal[lx] = sVal[lx + s]; sIdx[lx] = sIdx[lx + s]; }
        __syncthreads();
    }
    if (lx == 0) {
        float cl = fminf(256.0f, fmaxf(0.0f, sVal[0]));
        best_ref[p] = sIdx[0];
        best_ll[p] = -(cl * 0.5f);
    }
}

int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s\n", prop.name);

    const int P = 16384, R = 1024, D = 256, n_reps = 20;
    float *h_s2 = (float *)calloc(D, 4);
    for (int k = 0; k < D; k++) h_s2[k] = (float)k / (float)D;
    float *h_obs = (float *)calloc((size_t)P * D, 4);
    float *h_ctf = (float *)calloc((size_t)P * D, 4);
    float *h_refs = (float *)calloc((size_t)D * R, 4);
    float *h_refs2 = (float *)calloc((size_t)D * R, 4);
    uint32_t *h_true = (uint32_t *)calloc(P, 4);

    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int r = 0; r < R; r++) {
        for (int k = 0; k < D; k++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            float v = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 0.5f;
            h_refs[(size_t)k * R + r] = v;
            h_refs2[(size_t)k * R + r] = v * v;
        }
    }
    for (int p = 0; p < P; p++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        float c_def = 2.0f + (float)((double)(st & 0xffffULL) * (8.0 / 65536.0));
        int tr = (p * 37 + 13) % R;
        h_true[p] = (uint32_t)tr;
        for (int k = 0; k < D; k++) {
            float chi = (c_def - 2.5f * h_s2[k]) * h_s2[k];
            float amp = -((1.0f - 0.07f) * sinf(chi) + 0.07f * cosf(chi));
            float c = amp / (1.0f + 4.0f * h_s2[k]);
            h_ctf[(size_t)p * D + k] = c;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            float noise = (float)((double)(st & 0xffffULL) * (1.0 / 32768.0) - 1.0) * 0.15f;
            h_obs[(size_t)p * D + k] = c * h_refs[(size_t)k * R + tr] + noise;
        }
    }

    float *d_obs, *d_ctf, *d_refs, *d_refs2, *d_oc, *d_c2, *d_norm, *d_dist, *d_bll;
    uint32_t *d_bref;
    cudaMalloc(&d_obs, (size_t)P * D * 4); cudaMemcpy(d_obs, h_obs, (size_t)P * D * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ctf, (size_t)P * D * 4); cudaMemcpy(d_ctf, h_ctf, (size_t)P * D * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_refs, (size_t)D * R * 4); cudaMemcpy(d_refs, h_refs, (size_t)D * R * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_refs2, (size_t)D * R * 4); cudaMemcpy(d_refs2, h_refs2, (size_t)D * R * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_oc, (size_t)P * D * 4);
    cudaMalloc(&d_c2, (size_t)P * D * 4);
    cudaMalloc(&d_norm, (size_t)P * 4);
    cudaMalloc(&d_dist, (size_t)P * R * 4);
    cudaMalloc(&d_bref, (size_t)P * 4);
    cudaMalloc(&d_bll, (size_t)P * 4);

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double sum_ms = 0.0;
    for (int rep = 0; rep < n_reps + 5; rep++) {
        cudaEventRecord(ev0);
        k_prep<<<P, 256>>>(d_obs, d_ctf, d_oc, d_c2, d_norm, D);
        // Row-major C[P, R] = OC[P, D] @ Refs[D, R] + C2[P, D] @ Refs2[D, R]
        // In column-major cuBLAS: C^T[R, P] = Refs^T[R, D] @ OC^T[D, P]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, R, P, D, &alpha, d_refs, R, d_oc, D, &beta0, d_dist, R);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, R, P, D, &alpha, d_refs2, R, d_c2, D, &beta1, d_dist, R);
        k_add_norm_and_best<<<P, 256>>>(d_dist, d_norm, d_bref, d_bll, R);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (rep >= 5) sum_ms += ms;
    }

    uint32_t *h_bref = (uint32_t *)calloc(P, 4);
    float *h_bll = (float *)calloc(P, 4);
    cudaMemcpy(h_bref, d_bref, (size_t)P * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bll, d_bll, (size_t)P * 4, cudaMemcpyDeviceToHost);
    int hits = 0;
    double ll_sum = 0.0;
    for (int p = 0; p < P; p++) {
        if (h_bref[p] == h_true[p]) hits++;
        ll_sum += h_bll[p];
    }
    double avg_ms = sum_ms / (double)n_reps;
    double tcmp = (double)((int64_t)P * R * D) / (avg_ms * 1e9);
    printf("CUDA 13.5 + cuBLAS SGEMM (2x)  | P=%d R=%d D=%d | %.2f ms (%.2f T cmp/s) | acc=%.2f%% | ll_sum=%.1f\n",
           P, R, D, avg_ms, tcmp, (double)hits * 100.0 / (double)P, ll_sum);

    cublasDestroy(handle);
    return 0;
}
