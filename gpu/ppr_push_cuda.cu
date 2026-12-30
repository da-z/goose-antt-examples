// NVIDIA cuSPARSE (cusparseSpMM CSR) Personalized PageRank Power Iteration baseline.
// Evaluates 16 seed queries x 64 iterations on V=262,144, E=4,194,304 (same graph as examples/ppr_push).
// Compiled with: nvcc -O3 -arch=native gpu/ppr_push_cuda.cu -lcusparse -o /tmp/goose-antt/ppr_cuda

#include <cuda_runtime.h>
#include <cusparse.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

__global__ void init_seeds_kernel(float *X, int V, int Q) {
    int q = threadIdx.x;
    if (q < Q) {
        int seed = q * (V / Q);
        X[(size_t)q * V + seed] = 1.0f;
    }
}

__global__ void add_teleport_kernel(float *X, int V, int Q, float alpha) {
    int q = threadIdx.x;
    if (q < Q) {
        int seed = q * (V / Q);
        X[(size_t)q * V + seed] += alpha;
    }
}

int main(void) {
    const int V = 262144, D = 16, Q = 16, iters = 64;
    const size_t E = (size_t)V * D;
    const float alpha = 0.15f;

    // Build transposed CSR P^T (column-major X [V x Q] so P^T * X propagates mass u -> nb)
    std::vector<int> counts(V, 0);
    std::vector<int> edges(E);
    uint64_t v_mask = (uint64_t)(V - 1);
    for (int u = 0; u < V; ++u) {
        int cluster = (u / 64) * 64;
        uint64_t h = ((uint64_t)u * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
        for (int e = 0; e < 15; ++e) {
            h = h * 6364136223846793005ULL + 1442695040888963407ULL;
            int nb = cluster + (int)((h >> 33) & 63ULL);
            edges[(size_t)u * D + e] = nb;
            counts[nb]++;
        }
        {
            int nb = (int)((((uint64_t)u ^ 0x2A555ULL) + 4096ULL) & v_mask);
            edges[(size_t)u * D + 15] = nb;
            counts[nb]++;
        }
    }

    std::vector<int> h_rowptr(V + 1, 0);
    for (int v = 0; v < V; ++v) h_rowptr[v + 1] = h_rowptr[v] + counts[v];
    std::vector<int> h_colind(E);
    std::vector<float> h_vals(E, 0.85f / 16.0f);
    std::vector<int> cursor = h_rowptr;
    for (int u = 0; u < V; ++u) {
        for (int e = 0; e < D; ++e) {
            int nb = edges[(size_t)u * D + e];
            h_colind[cursor[nb]++] = u;
        }
    }

    int *d_rowptr, *d_colind;
    float *d_vals, *d_X, *d_Y;
    cudaMalloc(&d_rowptr, (size_t)(V + 1) * sizeof(int));
    cudaMalloc(&d_colind, E * sizeof(int));
    cudaMalloc(&d_vals, E * sizeof(float));
    cudaMalloc(&d_X, (size_t)V * Q * sizeof(float));
    cudaMalloc(&d_Y, (size_t)V * Q * sizeof(float));

    cudaMemcpy(d_rowptr, h_rowptr.data(), (size_t)(V + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colind, h_colind.data(), E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vals, h_vals.data(), E * sizeof(float), cudaMemcpyHostToDevice);

    cusparseHandle_t handle;
    cusparseCreate(&handle);
    cusparseSpMatDescr_t matA;
    cusparseCreateCsr(&matA, V, V, (int64_t)E, d_rowptr, d_colind, d_vals,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseDnMatDescr_t matX, matY;
    cusparseCreateDnMat(&matX, V, Q, V, d_X, CUDA_R_32F, CUSPARSE_ORDER_COL);
    cusparseCreateDnMat(&matY, V, Q, V, d_Y, CUDA_R_32F, CUSPARSE_ORDER_COL);

    float one = 1.0f, zero = 0.0f;
    size_t bufSize = 0;
    cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &one, matA, matX, &zero, matY, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufSize);
    void *d_buf = nullptr;
    cudaMalloc(&d_buf, bufSize);

    auto run_once = [&]() {
        cudaMemset(d_X, 0, (size_t)V * Q * sizeof(float));
        init_seeds_kernel<<<1, Q>>>(d_X, V, Q);
        for (int it = 0; it < iters; ++it) {
            cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &one, matA, matX, &zero, matY, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d_buf);
            add_teleport_kernel<<<1, Q>>>(d_Y, V, Q, alpha);
            // Swap descriptors
            std::swap(d_X, d_Y);
            cusparseDnMatSetValues(matX, d_X);
            cusparseDnMatSetValues(matY, d_Y);
        }
    };

    for (int w = 0; w < 2; ++w) run_once();
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    const int n_runs = 5;
    cudaEventRecord(ev0);
    for (int r = 0; r < n_runs; ++r) run_once();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, ev0, ev1);
    double avg_ms = (double)total_ms / n_runs;
    double eq_edges = (double)Q * (double)iters * (double)V * (double)D;
    double g_edges = eq_edges / (avg_ms * 1e6);

    std::vector<float> h_X((size_t)V * Q);
    cudaMemcpy(h_X.data(), d_X, (size_t)V * Q * sizeof(float), cudaMemcpyDeviceToHost);
    double mass = 0.0;
    for (size_t i = 0; i < h_X.size(); ++i) mass += (double)h_X[i];

    printf("NVIDIA cuSPARSE CSR SpMM PPR (V=%d, E=%zu, Q=%d, %d iters): %.3f ms/batch | %.2f G edges/s | mass=%.4f\n",
           V, E, Q, iters, avg_ms, g_edges, mass);

    cusparseDestroySpMat(matA); cusparseDestroyDnMat(matX); cusparseDestroyDnMat(matY);
    cusparseDestroy(handle);
    cudaFree(d_rowptr); cudaFree(d_colind); cudaFree(d_vals); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_buf);
    return 0;
}
