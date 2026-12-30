// NVIDIA cuBLAS SGEMM brute-force Cryo-EM Orientation Matching baseline
// (same 16,384 particles x 2,048 SO(3) references x 128 shells = 4.29B comparisons).
// Computes ||p - r||^2 = ||p||^2 + ||r||^2 - 2 * P * R^T via cuBLAS SGEMM + argmin kernel.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void row_norm2_kernel(const float *X, float *norms, int rows, int d) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float s = 0.0f;
    const float *row = X + (size_t)r * d;
    for (int k = 0; k < d; ++k) s += row[k] * row[k];
    norms[r] = s;
}

__global__ void argmin_dist_kernel(
    const float *dots, const float *p_norm, const float *r_norm,
    int *best_ref, float *best_d2, int n_part, int n_refs
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_part) return;
    float pn = p_norm[p];
    const float *row = dots + (size_t)p * n_refs;
    float bd2 = 1e30f;
    int br = 0;
    for (int r = 0; r < n_refs; ++r) {
        float d2 = pn + r_norm[r] - 2.0f * row[r];
        if (d2 < bd2) { bd2 = d2; br = r; }
    }
    best_ref[p] = br;
    best_d2[p] = bd2;
}

int main(void) {
    const int n_part = 16384, n_clusters = 64, refs_per_c = 32;
    const int n_refs = n_clusters * refs_per_c, d = 128;

    float *centroids = (float *)malloc((size_t)n_clusters * d * sizeof(float));
    float *refs      = (float *)malloc((size_t)n_refs * d * sizeof(float));
    float *parts     = (float *)malloc((size_t)n_part * d * sizeof(float));

    uint64_t rng = 0x517cc1b727220a95ULL;
    for (int c = 0; c < n_clusters; ++c) {
        double theta = (c + 0.5) * 3.1415926535897932 / n_clusters;
        double phi = c * 2.3999632297286533;
        int co = c * d;
        for (int s = 0; s < d; ++s) {
            double decay = s < 32 ? 1.0 : 0.35;
            centroids[co + s] = (float)(decay * (0.7 * cos((s + 1) * theta + phi) + 0.5 * sin((s * 2 + 1) * phi - theta)));
        }
        for (int j = 0; j < refs_per_c; ++j) {
            int ro = (c * refs_per_c + j) * d;
            for (int s = 0; s < d; ++s) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double u = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                refs[ro + s] = (float)((double)centroids[co + s] + (s < 32 ? 0.055 : 0.025) * u);
            }
        }
    }
    for (int p = 0; p < n_part; ++p) {
        int tr = (p * 131 + 17) % n_refs;
        int po = p * d, ro = tr * d;
        for (int s = 0; s < d; ++s) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
            parts[po + s] = (float)((double)refs[ro + s] + 0.045 * (u1 + u2));
        }
    }

    float *d_parts, *d_refs, *d_dots, *d_pn, *d_rn, *d_bd2;
    int *d_bref;
    cudaMalloc(&d_parts, (size_t)n_part * d * sizeof(float));
    cudaMalloc(&d_refs,  (size_t)n_refs * d * sizeof(float));
    cudaMalloc(&d_dots,  (size_t)n_part * n_refs * sizeof(float));
    cudaMalloc(&d_pn,    (size_t)n_part * sizeof(float));
    cudaMalloc(&d_rn,    (size_t)n_refs * sizeof(float));
    cudaMalloc(&d_bref,  (size_t)n_part * sizeof(int));
    cudaMalloc(&d_bd2,   (size_t)n_part * sizeof(float));

    cudaMemcpy(d_parts, parts, (size_t)n_part * d * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_refs,  refs,  (size_t)n_refs * d * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f, beta = 0.0f;

    // Precompute norms once
    row_norm2_kernel<<<(n_part + 255) / 256, 256>>>(d_parts, d_pn, n_part, d);
    row_norm2_kernel<<<(n_refs + 255) / 256, 256>>>(d_refs,  d_rn, n_refs, d);

    // Warmup + accuracy check
    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n_refs, n_part, d, &alpha, d_refs, d, d_parts, d, &beta, d_dots, n_refs);
    argmin_dist_kernel<<<(n_part + 255) / 256, 256>>>(d_dots, d_pn, d_rn, d_bref, d_bd2, n_part, n_refs);
    cudaDeviceSynchronize();

    int *h_bref = (int *)malloc((size_t)n_part * sizeof(int));
    float *h_bd2 = (float *)malloc((size_t)n_part * sizeof(float));
    cudaMemcpy(h_bref, d_bref, (size_t)n_part * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bd2,  d_bd2,  (size_t)n_part * sizeof(float), cudaMemcpyDeviceToHost);
    int64_t ref_sum = 0; double d2_sum = 0.0;
    for (int p = 0; p < n_part; ++p) { ref_sum += h_bref[p]; d2_sum += h_bd2[p]; }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float best_ms = 1e9f;
    for (int it = 0; it < 10; ++it) {
        cudaEventRecord(ev0);
        for (int k = 0; k < 20; ++k) {
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n_refs, n_part, d, &alpha, d_refs, d, d_parts, d, &beta, d_dots, n_refs);
            argmin_dist_kernel<<<(n_part + 255) / 256, 256>>>(d_dots, d_pn, d_rn, d_bref, d_bd2, n_part, n_refs);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms / 20.0f < best_ms) best_ms = ms / 20.0f;
    }
    double eff_tcmp = ((double)n_part * (double)n_refs * (double)d) / ((double)best_ms * 1e9);
    printf("CUDA 13.5 cuBLAS SGEMM Brute-Force: %.4f ms | %.2f T eff-cmp/s | ref_sum=%lld | d2_sum=%.1f\n",
           best_ms, eff_tcmp, (long long)ref_sum, d2_sum);

    cublasDestroy(handle);
    return 0;
}
