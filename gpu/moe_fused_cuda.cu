// CUDA 13.5 + cuBLAS Top-2 Mixture-of-Experts (MoE) SwiGLU baseline on the exact same
// N=1024, D=256, H_ff=512, E=8 workload as examples/moe_fused and gpu/moe_fused_gpu.goose.
//
// Standard cuBLAS MoE pattern: cuBLAS router SGEMM -> Top-2 + bucket count/scatter ->
// host readback of per-expert counts -> 8-expert loop of cuBLAS Gate/Up/Down SGEMMs
// + SwiGLU kernel + Top-2 combine kernel.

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

__device__ __forceinline__ float moe_exp_pade_d(float x) {
    float t = -x * 0.125f;
    float q = 1.0f + t + 0.5f * t * t;
    float u = 1.0f / q;
    float u2 = u * u;
    float u4 = u2 * u2;
    return u4 * u4;
}

__device__ __forceinline__ float moe_act_clamp_d(float x) {
    return x < -8.0f ? -8.0f : (x > 8.0f ? 8.0f : x);
}

__device__ __forceinline__ float moe_swiglu_d(float g, float u) {
    float ax = g < 0.0f ? -g : g;
    float sig = 0.5f + 0.5f * (g / (1.0f + ax));
    return (g * sig) * u;
}

__global__ void top2_route_kernel(
    const float *logits, int *tok_e0, int *tok_e1, float *tok_g0, float *tok_g1, int n_tok
) {
    int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tok) return;
    int e0 = 0, e1 = 1;
    float m0 = -1.0e9f, m1 = -1.0e9f;
    for (int e = 0; e < 8; e++) {
        float v = logits[tok * 8 + e];
        if (v > m0) { m1 = m0; e1 = e0; m0 = v; e0 = e; }
        else if (v > m1) { m1 = v; e1 = e; }
    }
    float dm = m1 - m0;
    if (dm < -16.0f) dm = -16.0f;
    if (dm > 0.0f) dm = 0.0f;
    float ex0 = moe_exp_pade_d(0.0f);
    float ex1 = moe_exp_pade_d(dm);
    tok_e0[tok] = e0;
    tok_e1[tok] = e1;
    tok_g0[tok] = ex0 / (ex0 + ex1);
    tok_g1[tok] = ex1 / (ex0 + ex1);
}

__global__ void bucket_kernel(
    const int *tok_e0, const int *tok_e1, int *exp_off, int *exp_cnt,
    int *grp_tok, int *tok_pos0, int *tok_pos1, int n_tok
) {
    __shared__ int sE0[1024];
    __shared__ int sE1[1024];
    __shared__ int sCnt[8];
    __shared__ int sOff[8];
    int lx = threadIdx.x;
    for (int k = 0; k < 4; k++) {
        int t = lx + k * 256;
        sE0[t] = tok_e0[t];
        sE1[t] = tok_e1[t];
    }
    __syncthreads();
    if (lx < 8) {
        int c = 0;
        for (int t = 0; t < n_tok; t++) {
            if (sE0[t] == lx) c++;
            if (sE1[t] == lx) c++;
        }
        sCnt[lx] = c;
    }
    __syncthreads();
    if (lx == 0) {
        int run = 0;
        for (int e = 0; e < 8; e++) {
            sOff[e] = run;
            exp_off[e] = run;
            exp_cnt[e] = sCnt[e];
            run += sCnt[e];
        }
    }
    __syncthreads();
    if (lx < 8) {
        int pos = sOff[lx];
        for (int t = 0; t < n_tok; t++) {
            if (sE0[t] == lx) { grp_tok[pos] = t; tok_pos0[t] = pos; pos++; }
            if (sE1[t] == lx) { grp_tok[pos] = t; tok_pos1[t] = pos; pos++; }
        }
    }
}

__global__ void gather_x_kernel(const float *x_in, const int *grp_tok, float *x_grp, int n_slots, int D) {
    int slot = blockIdx.x;
    int j = threadIdx.x;
    if (slot < n_slots && j < D) {
        int tok = grp_tok[slot];
        x_grp[slot * D + j] = x_in[tok * D + j];
    }
}

__global__ void swiglu_kernel(const float *g_buf, const float *u_buf, float *h_buf, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        h_buf[idx] = moe_swiglu_d(moe_act_clamp_d(g_buf[idx]), moe_act_clamp_d(u_buf[idx]));
    }
}

__global__ void combine_kernel(
    const float *y_slot, const int *tok_pos0, const int *tok_pos1,
    const float *tok_g0, const float *tok_g1, float *y_out, int n_tok, int D
) {
    int tok = blockIdx.x;
    int j = threadIdx.x;
    if (tok < n_tok && j < D) {
        float a0 = y_slot[tok_pos0[tok] * D + j];
        float a1 = y_slot[tok_pos1[tok] * D + j];
        if (a0 < -68.0f) a0 = -68.0f; else if (a0 > 68.0f) a0 = 68.0f;
        if (a1 < -68.0f) a1 = -68.0f; else if (a1 > 68.0f) a1 = 68.0f;
        y_out[tok * D + j] = tok_g0[tok] * a0 + tok_g1[tok] * a1;
    }
}

int main() {
    const int N = 1024, D = 256, H = 512, E = 8;
    std::vector<float> h_x(N * D), h_wr(E * D), h_wg(E * D * H), h_wu(E * D * H), h_wd(E * H * D), h_y(N * D);
    uint64_t rng = 0x517CC1B727220A95ULL;
    for (auto &v : h_x) v = (lcg_next(rng) - 0.5f) * 0.6f;
    for (auto &v : h_wr) v = (lcg_next(rng) - 0.5f) * 0.5f;
    for (auto &v : h_wg) v = (lcg_next(rng) - 0.5f) * 0.15f;
    for (auto &v : h_wu) v = (lcg_next(rng) - 0.5f) * 0.15f;
    for (auto &v : h_wd) v = (lcg_next(rng) - 0.5f) * 0.15f;

    float *d_x, *d_wr, *d_wg, *d_wu, *d_wd, *d_logits, *d_g0, *d_g1;
    float *d_xgrp, *d_gbuf, *d_ubuf, *d_hbuf, *d_yslot, *d_yout;
    int *d_e0, *d_e1, *d_off, *d_cnt, *d_gtok, *d_pos0, *d_pos1;
    cudaMalloc(&d_x, h_x.size() * 4);
    cudaMalloc(&d_wr, h_wr.size() * 4);
    cudaMalloc(&d_wg, h_wg.size() * 4);
    cudaMalloc(&d_wu, h_wu.size() * 4);
    cudaMalloc(&d_wd, h_wd.size() * 4);
    cudaMalloc(&d_logits, N * E * 4);
    cudaMalloc(&d_e0, N * 4); cudaMalloc(&d_e1, N * 4);
    cudaMalloc(&d_g0, N * 4); cudaMalloc(&d_g1, N * 4);
    cudaMalloc(&d_off, E * 4); cudaMalloc(&d_cnt, E * 4);
    cudaMalloc(&d_gtok, 2 * N * 4);
    cudaMalloc(&d_pos0, N * 4); cudaMalloc(&d_pos1, N * 4);
    cudaMalloc(&d_xgrp, 2 * N * D * 4);
    cudaMalloc(&d_gbuf, 2 * N * H * 4);
    cudaMalloc(&d_ubuf, 2 * N * H * 4);
    cudaMalloc(&d_hbuf, 2 * N * H * 4);
    cudaMalloc(&d_yslot, 2 * N * D * 4);
    cudaMalloc(&d_yout, N * D * 4);

    cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wr, h_wr.data(), h_wr.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 4, cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);

    int h_off[8], h_cnt[8];
    const float alpha = 1.0f, beta = 0.0f;

    auto run_step = [&]() {
        // 1. Router logits [N, E] = X[N, D] * W_router[E, D]^T
        // Row-major: C[N, E] = A[N, D] * B[E, D]^T => col-major C^T[E, N] = B^T[E, D] * A^T[D, N]
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, E, N, D,
                    &alpha, d_wr, D, d_x, D, &beta, d_logits, E);
        top2_route_kernel<<<(N + 255) / 256, 256>>>(d_logits, d_e0, d_e1, d_g0, d_g1, N);
        bucket_kernel<<<1, 256>>>(d_e0, d_e1, d_off, d_cnt, d_gtok, d_pos0, d_pos1, N);
        gather_x_kernel<<<2 * N, D>>>(d_x, d_gtok, d_xgrp, 2 * N, D);
        // Standard cuBLAS MoE requires host readback of dynamic per-expert counts to dispatch SGEMM sizes
        cudaMemcpy(h_off, d_off, E * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_cnt, d_cnt, E * 4, cudaMemcpyDeviceToHost);
        for (int e = 0; e < E; e++) {
            int m = h_cnt[e];
            if (m <= 0) continue;
            int off = h_off[e];
            // Row-major: G[m, H] = X_grp[m, D] * W_gate[D, H] => col-major G^T[H, m] = W_gate^T[H, D] * X_grp^T[D, m]
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, H, m, D,
                        &alpha, d_wg + e * D * H, H, d_xgrp + off * D, D, &beta, d_gbuf + off * H, H);
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, H, m, D,
                        &alpha, d_wu + e * D * H, H, d_xgrp + off * D, D, &beta, d_ubuf + off * H, H);
        }
        swiglu_kernel<<<(2 * N * H + 255) / 256, 256>>>(d_gbuf, d_ubuf, d_hbuf, 2 * N * H);
        for (int e = 0; e < E; e++) {
            int m = h_cnt[e];
            if (m <= 0) continue;
            int off = h_off[e];
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, m, H,
                        &alpha, d_wd + e * H * D, D, d_hbuf + off * H, H, &beta, d_yslot + off * D, D);
        }
        combine_kernel<<<N, D>>>(d_yslot, d_pos0, d_pos1, d_g0, d_g1, d_yout, N, D);
    };

    run_step();
    cudaDeviceSynchronize();
    cudaMemcpy(h_y.data(), d_yout, h_y.size() * 4, cudaMemcpyDeviceToHost);
    double y_sum = 0.0, y_l2 = 0.0;
    for (float v : h_y) { y_sum += v; y_l2 += (double)v * v; }
    printf("CUDA cuBLAS MoE verify: y_sum=%.6f l2=%.6f\n", y_sum, sqrt(y_l2));

    for (int i = 0; i < 4; i++) run_step();
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double best_ms = 1e9;
    const int reps = 32;
    for (int r = 0; r < 8; r++) {
        cudaEventRecord(ev0);
        for (int i = 0; i < reps; i++) run_step();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double per = (double)ms / reps;
        if (per < best_ms) best_ms = per;
    }
    double flops = (double)N * (2.0 * E * D + 12.0 * D * H);
    double tflops = flops / (best_ms * 1e9);
    printf("CUDA 13.5 cuBLAS Top-2 MoE (N=%d, D=%d, H=%d, E=%d): %.4f ms/step | %.2f TFLOP/s\n",
           N, D, H, E, best_ms, tflops);

    cublasDestroy(handle);
    return 0;
}
