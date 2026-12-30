// CUDA 13.5 Dense O(N^2) Cuturi Sinkhorn Optimal Transport baseline (B=16, N=1024, 64 iters, CUDA Graph).
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void build_k_kernel(
    float * __restrict__ K_all,
    const float4 * __restrict__ src_xyz,
    const float4 * __restrict__ tgt_xyz
) {
    int b = blockIdx.y;
    int i = blockIdx.x;
    int j = threadIdx.x;
    float4 sp = src_xyz[b * 1024 + i];
    for (int jj = j; jj < 1024; jj += 256) {
        float4 tp = tgt_xyz[b * 1024 + jj];
        float dx = sp.x - tp.x, dy = sp.y - tp.y, dz = sp.z - tp.z;
        float z = (dx * dx + dy * dy) + dz * dz;
        float denom = 1.0f + z * (1.0f + z * (0.5f + 0.125f * z));
        K_all[(size_t)(b * 1024 + i) * 1024 + jj] = 1.0f / denom;
    }
}

__global__ void sinkhorn_u_kernel(
    float * __restrict__ u_all,
    const float * __restrict__ K_all,
    const float * __restrict__ v_all
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    const float *ki = K_all + (size_t)(b * 1024 + i) * 1024;
    const float *vb = v_all + b * 1024;
    float s = 0.0f;
    for (int j = 0; j < 1024; ++j) s += ki[j] * vb[j];
    u_all[b * 1024 + i] = (1.0f / 1024.0f) / (s > 1e-9f ? s : 1e-9f);
}

__global__ void sinkhorn_v_kernel(
    float * __restrict__ v_all,
    const float * __restrict__ K_all,
    const float * __restrict__ u_all
) {
    int b = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 1024) return;
    const float *kb = K_all + (size_t)b * 1024 * 1024 + j;
    const float *ub = u_all + b * 1024;
    float s = 0.0f;
    for (int i = 0; i < 1024; ++i) s += kb[(size_t)i * 1024] * ub[i];
    v_all[b * 1024 + j] = (1.0f / 1024.0f) / (s > 1e-9f ? s : 1e-9f);
}

__global__ void init_uv_kernel(float *u_all, float *v_all) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 16 * 1024) { u_all[idx] = 1.0f / 1024.0f; v_all[idx] = 1.0f / 1024.0f; }
}

__global__ void w2_cost_kernel(
    float * __restrict__ w2_out,
    const float * __restrict__ K_all,
    const float * __restrict__ u_all,
    const float * __restrict__ v_all,
    const float4 * __restrict__ src_xyz,
    const float4 * __restrict__ tgt_xyz
) {
    __shared__ float s_red[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < 1024; i += 256) {
        float4 sp = src_xyz[b * 1024 + i];
        float ui = u_all[b * 1024 + i];
        const float *ki = K_all + (size_t)(b * 1024 + i) * 1024;
        const float *vb = v_all + b * 1024;
        float row_c = 0.0f;
        for (int j = 0; j < 1024; ++j) {
            float4 tp = tgt_xyz[b * 1024 + j];
            float dx = sp.x - tp.x, dy = sp.y - tp.y, dz = sp.z - tp.z;
            row_c += (ui * ki[j] * vb[j]) * ((dx * dx + dy * dy) + dz * dz);
        }
        acc += row_c;
    }
    s_red[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    if (tid == 0) w2_out[b] = s_red[0];
}

int main(void) {
    const int n_batches = 16, n = 1024, n_iters = 64, total = n_batches * n;
    float4 *h_src = (float4 *)malloc((size_t)total * sizeof(float4));
    float4 *h_tgt = (float4 *)malloc((size_t)total * sizeof(float4));
    float h_w2[16];

    for (int b = 0; b < n_batches; ++b) {
        uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)b * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < n; ++i) {
            int idx = b * n + i;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((double)(rng >> 40) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((double)(rng >> 40) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u3 = ((double)(rng >> 40) / 16777216.0) * 1.2 - 0.6;
            h_src[idx] = make_float4((float)u1, (float)u2, (float)u3, 0.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double d1 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.2 + 0.15;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double d2 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.2 - 0.10;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double d3 = (((double)(rng >> 40) / 16777216.0) - 0.5) * 0.2 + 0.08;
            double txv = u1 + d1, tyv = u2 + d2, tzv = u3 + d3;
            h_tgt[idx] = make_float4(
                (float)(txv < -0.7 ? -0.7 : (txv > 0.7 ? 0.7 : txv)),
                (float)(tyv < -0.7 ? -0.7 : (tyv > 0.7 ? 0.7 : tyv)),
                (float)(tzv < -0.7 ? -0.7 : (tzv > 0.7 ? 0.7 : tzv)),
                0.0f
            );
        }
    }

    float4 *d_src, *d_tgt;
    float *d_K, *d_u, *d_v, *d_w2;
    cudaMalloc(&d_src, (size_t)total * sizeof(float4));
    cudaMalloc(&d_tgt, (size_t)total * sizeof(float4));
    cudaMalloc(&d_K, (size_t)n_batches * n * n * sizeof(float));
    cudaMalloc(&d_u, (size_t)total * sizeof(float));
    cudaMalloc(&d_v, (size_t)total * sizeof(float));
    cudaMalloc(&d_w2, (size_t)n_batches * sizeof(float));
    cudaMemcpy(d_src, h_src, (size_t)total * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tgt, h_tgt, (size_t)total * sizeof(float4), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    build_k_kernel<<<dim3(1024, 16), 256, 0, stream>>>(d_K, d_src, d_tgt);
    init_uv_kernel<<<64, 256, 0, stream>>>(d_u, d_v);
    for (int it = 0; it < n_iters; ++it) {
        sinkhorn_u_kernel<<<dim3(4, 16), 256, 0, stream>>>(d_u, d_K, d_v);
        sinkhorn_v_kernel<<<dim3(4, 16), 256, 0, stream>>>(d_v, d_K, d_u);
    }
    w2_cost_kernel<<<16, 256, 0, stream>>>(d_w2, d_K, d_u, d_v, d_src, d_tgt);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_w2, d_w2, (size_t)n_batches * sizeof(float), cudaMemcpyDeviceToHost);
    double w2_sum = 0.0;
    for (int b = 0; b < n_batches; ++b) w2_sum += (double)h_w2[b];

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int r = 0; r < 10; ++r) cudaGraphLaunch(graphExec, stream);
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_tot = 0.0f;
    cudaEventElapsedTime(&ms_tot, ev0, ev1);
    double ms = (double)ms_tot / 10.0;
    double tflops = (4.0 * (double)n_batches * (double)n_iters * (double)n * (double)n) / (ms * 1e9);

    printf("CUDA 13.5 Dense Cuturi Sinkhorn Graph (B=16, N=1024, 64 iters): %.4f ms | %.2f T eff-FLOP/s | w2_sum=%.6f\n",
           ms, tflops, w2_sum);

    cudaGraphExecDestroy(graphExec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(d_src); cudaFree(d_tgt); cudaFree(d_K); cudaFree(d_u); cudaFree(d_v); cudaFree(d_w2);
    free(h_src); free(h_tgt);
    return 0;
}
