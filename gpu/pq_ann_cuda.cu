// CUDA 13.5 cuBLAS SGEMM Exact Brute-Force 128-D L2 1-NN Search baseline.
// Computes D[q, i] = ||q||^2 + ||x_i||^2 - 2 (Q X^T)[q, i] via cublasSgemm + fused argmin
// across Q = 2,048 queries x N = 65,536 database vectors in D = 128 dimensions (34.36B FLOPs).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_Q 2048
#define N_DB 65536
#define DIM 128

__global__ void l2_argmin_kernel(
    uint32_t *__restrict__ out_idx,
    float *__restrict__ out_d2,
    const float *__restrict__ dots,    // [N_Q * N_DB] row-major (q * N_DB + i)
    const float *__restrict__ q_norm2, // [N_Q]
    const float *__restrict__ db_norm2 // [N_DB]
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    const int q = blockIdx.x;
    const int lid = threadIdx.x;
    const float qn = q_norm2[q];
    const float *row = dots + (size_t)q * N_DB;

    float best_d = 1e9f;
    uint32_t best_i = 0;
    for (int i = lid; i < N_DB; i += 256) {
        float d2 = qn + db_norm2[i] - 2.0f * row[i];
        if (d2 < best_d) { best_d = d2; best_i = (uint32_t)i; }
    }
    s_val[lid] = best_d;
    s_idx[lid] = best_i;
    __syncthreads();

    for (int str = 128; str > 0; str >>= 1) {
        if (lid < str) {
            if (s_val[lid + str] < s_val[lid]) {
                s_val[lid] = s_val[lid + str];
                s_idx[lid] = s_idx[lid + str];
            }
        }
        __syncthreads();
    }
    if (lid == 0) {
        out_idx[q] = s_idx[0];
        out_d2[q] = s_val[0];
    }
}

int main(void) {
    float *codebook = (float *)malloc(16 * 16 * 8 * sizeof(float));
    float *db_vecs  = (float *)malloc((size_t)N_DB * DIM * sizeof(float));
    float *queries  = (float *)malloc((size_t)N_Q * DIM * sizeof(float));
    float *db_norm2 = (float *)malloc((size_t)N_DB * sizeof(float));
    float *q_norm2  = (float *)malloc((size_t)N_Q * sizeof(float));
    uint32_t *h_idx = (uint32_t *)malloc((size_t)N_Q * sizeof(uint32_t));
    float *h_d2     = (float *)malloc((size_t)N_Q * sizeof(float));

    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (int i = 0; i < 16 * 16 * 8; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        codebook[i] = (float)(((double)(rng >> 40) / 16777216.0) * 2.4 - 1.2);
    }
    for (int i = 0; i < N_DB; i++) {
        float n2 = 0.0f;
        for (int m = 0; m < 16; m++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int code = (int)((rng >> 56) & 15ULL);
            int cb_off = m * 128 + code * 8;
            size_t db_off = (size_t)i * DIM + m * 8;
            for (int j = 0; j < 8; j++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                float dx = (float)(((double)(rng >> 40) / 16777216.0) * 0.05 - 0.025);
                float v = codebook[cb_off + j] + dx;
                db_vecs[db_off + j] = v;
                n2 += v * v;
            }
        }
        db_norm2[i] = n2;
    }
    for (int q = 0; q < N_Q; q++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int tgt = (int)((rng >> 32) & (uint64_t)(N_DB - 1));
        float n2 = 0.0f;
        for (int d = 0; d < DIM; d++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float eps = (float)(((double)(rng >> 40) / 16777216.0) * 0.10 - 0.05);
            float v = db_vecs[(size_t)tgt * DIM + d] + eps;
            queries[(size_t)q * DIM + d] = v;
            n2 += v * v;
        }
        q_norm2[q] = n2;
    }

    float *d_q, *d_db, *d_dots, *d_qn, *d_dbn, *d_od;
    uint32_t *d_oi;
    cudaMalloc(&d_q,    (size_t)N_Q * DIM * sizeof(float));
    cudaMalloc(&d_db,   (size_t)N_DB * DIM * sizeof(float));
    cudaMalloc(&d_dots, (size_t)N_Q * N_DB * sizeof(float));
    cudaMalloc(&d_qn,   (size_t)N_Q * sizeof(float));
    cudaMalloc(&d_dbn,  (size_t)N_DB * sizeof(float));
    cudaMalloc(&d_oi,   (size_t)N_Q * sizeof(uint32_t));
    cudaMalloc(&d_od,   (size_t)N_Q * sizeof(float));

    cudaMemcpy(d_q,   queries,  (size_t)N_Q * DIM * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_db,  db_vecs,  (size_t)N_DB * DIM * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qn,  q_norm2,  (size_t)N_Q * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dbn, db_norm2, (size_t)N_DB * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;

    // Row-major C[N_Q x N_DB] = Q[N_Q x DIM] * DB^T[DIM x N_DB]
    // In col-major cuBLAS: C^T[N_DB x N_Q] = DB[N_DB x DIM] * Q^T[DIM x N_Q]
    // = (DB^T)^T * Q_col => opA = CUBLAS_OP_T, opB = CUBLAS_OP_N, m = N_DB, n = N_Q, k = DIM
    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N_DB, N_Q, DIM,
                &alpha, d_db, DIM, d_q, DIM, &beta, d_dots, N_DB);
    l2_argmin_kernel<<<N_Q, 256>>>(d_oi, d_od, d_dots, d_qn, d_dbn);
    cudaDeviceSynchronize();

    cudaMemcpy(h_idx, d_oi, (size_t)N_Q * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_d2,  d_od, (size_t)N_Q * sizeof(float), cudaMemcpyDeviceToHost);
    int64_t idx_sum = 0;
    double d2_sum = 0.0;
    for (int q = 0; q < N_Q; q++) { idx_sum += h_idx[q]; d2_sum += (double)h_d2[q]; }

    // Warmup
    for (int w = 0; w < 3; w++) {
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N_DB, N_Q, DIM,
                    &alpha, d_db, DIM, d_q, DIM, &beta, d_dots, N_DB);
        l2_argmin_kernel<<<N_Q, 256>>>(d_oi, d_od, d_dots, d_qn, d_dbn);
    }
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double best_ms = 1e9;
    for (int run = 0; run < 10; run++) {
        cudaEventRecord(ev0);
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N_DB, N_Q, DIM,
                    &alpha, d_db, DIM, d_q, DIM, &beta, d_dots, N_DB);
        l2_argmin_kernel<<<N_Q, 256>>>(d_oi, d_od, d_dots, d_qn, d_dbn);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if ((double)ms < best_ms) best_ms = (double)ms;
    }

    double tflops = (2.0 * (double)N_Q * (double)N_DB * (double)DIM / (best_ms * 1e-3)) * 1e-12;
    printf("CUDA 13.5 cuBLAS SGEMM + L2 Argmin: %.4f ms/pass | %.2f T eff-FLOP/s | idx_sum=%lld | d2_sum=%.6f\n",
           best_ms, tflops, (long long)idx_sum, d2_sum);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cublasDestroy(handle);
    cudaFree(d_q); cudaFree(d_db); cudaFree(d_dots);
    cudaFree(d_qn); cudaFree(d_dbn); cudaFree(d_oi); cudaFree(d_od);
    free(codebook); free(db_vecs); free(queries);
    free(db_norm2); free(q_norm2); free(h_idx); free(h_d2);
    return 0;
}
