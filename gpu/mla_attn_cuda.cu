// NVIDIA cuBLAS StridedBatched + CUDA Standard MHA Decoding baseline (536.9 MB uncompressed KV cache).
// Uses exact same B=16, H=16, L=4096, dh=64 workload and projections as examples/mla_attn.
// Compiled with: nvcc -O3 -arch=native gpu/mla_attn_cuda.cu -lcublas -o /tmp/goose-antt/mla_cuda

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static float lcg_next(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t bits = (int64_t)(((*state) >> 33) & 0x7FFFFFFFULL);
    return (float)bits * (1.0f / 2147483648.0f);
}

__global__ void softmax_row_kernel(float *scores, int n_rows, int L, float scale) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= n_rows) return;
    float *s = scores + (size_t)row * L;
    __shared__ float s_red[256];

    float local_max = -1e20f;
    for (int i = tid; i < L; i += 256) {
        float v = s[i] * scale;
        s[i] = v;
        if (v > local_max) local_max = v;
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_red[tid + off] > s_red[tid]) s_red[tid] = s_red[tid + off];
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < L; i += 256) {
        float e = expf(s[i] - row_max);
        s[i] = e;
        local_sum += e;
    }
    s_red[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float inv_sum = 1.0f / s_red[0];
    for (int i = tid; i < L; i += 256) s[i] *= inv_sum;
}

int main(void) {
    const int B = 16, H = 16, L = 4096, dh = 64, dc = 64;
    const int BH = B * H;
    float *h_q = (float *)malloc((size_t)BH * dh * sizeof(float));
    float *h_c = (float *)malloc((size_t)B * L * dc * sizeof(float));
    float *h_wuk = (float *)malloc((size_t)H * dh * dc * sizeof(float));
    float *h_wuv = (float *)malloc((size_t)H * dc * dh * sizeof(float));
    float *h_k = (float *)malloc((size_t)BH * L * dh * sizeof(float));
    float *h_v = (float *)malloc((size_t)BH * L * dh * sizeof(float));
    float *h_out = (float *)malloc((size_t)BH * dh * sizeof(float));

    uint64_t rng = 0xA0761D6478BD642FULL;
    for (size_t i = 0; i < (size_t)BH * dh; ++i) h_q[i] = (lcg_next(&rng) - 0.5f) * 0.8f;
    for (size_t i = 0; i < (size_t)B * L * dc; ++i) h_c[i] = (lcg_next(&rng) - 0.5f) * 0.8f;
    for (size_t i = 0; i < (size_t)H * dh * dc; ++i) h_wuk[i] = (lcg_next(&rng) - 0.5f) * 0.25f;
    for (size_t i = 0; i < (size_t)H * dc * dh; ++i) h_wuv[i] = (lcg_next(&rng) - 0.5f) * 0.25f;

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const float *wuk = h_wuk + (size_t)h * dh * dc;
            const float *wuv = h_wuv + (size_t)h * dc * dh;
            float *kh = h_k + (size_t)(b * H + h) * L * dh;
            float *vh = h_v + (size_t)(b * H + h) * L * dh;
            for (int t = 0; t < L; ++t) {
                const float *ct = h_c + ((size_t)b * L + t) * dc;
                float *kt = kh + (size_t)t * dh;
                float *vt = vh + (size_t)t * dh;
                for (int d = 0; d < dh; ++d) {
                    float sk = 0.0f, sv = 0.0f;
                    const float *wuk_d = wuk + (size_t)d * dc;
                    for (int j = 0; j < dc; ++j) {
                        sk += wuk_d[j] * ct[j];
                        sv += ct[j] * wuv[(size_t)j * dh + d];
                    }
                    kt[d] = sk;
                    vt[d] = sv;
                }
            }
        }
    }

    float *d_q, *d_k, *d_v, *d_scores, *d_out;
    cudaMalloc(&d_q, (size_t)BH * dh * sizeof(float));
    cudaMalloc(&d_k, (size_t)BH * L * dh * sizeof(float));
    cudaMalloc(&d_v, (size_t)BH * L * dh * sizeof(float));
    cudaMalloc(&d_scores, (size_t)BH * L * sizeof(float));
    cudaMalloc(&d_out, (size_t)BH * dh * sizeof(float));
    cudaMemcpy(d_q, h_q, (size_t)BH * dh * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k, (size_t)BH * L * dh * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, (size_t)BH * L * dh * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float one = 1.0f, zero = 0.0f;

    auto run_once = [&]() {
        // scores[bh, L] = K_rowmajor[bh, L, dh] * q[bh, dh] -> col-major K^T [L x dh] * q [dh x 1]
        cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, L, 1, dh,
                                  &one, d_k, dh, (long long)L * dh,
                                  d_q, dh, dh, &zero, d_scores, L, L, BH);
        softmax_row_kernel<<<BH, 256>>>(d_scores, BH, L, 0.125f);
        // out[bh, dh] = V_colmajor[bh, dh, L] * scores[bh, L]
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, dh, 1, L,
                                  &one, d_v, dh, (long long)L * dh,
                                  d_scores, L, L, &zero, d_out, dh, dh, BH);
    };

    for (int w = 0; w < 5; ++w) run_once();
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    const int n_runs = 50;
    cudaEventRecord(ev0);
    for (int r = 0; r < n_runs; ++r) run_once();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, ev0, ev1);
    double avg_ms = (double)total_ms / n_runs;
    double mha_flops = 4.0 * B * H * L * dh;
    double tflops = mha_flops / (avg_ms * 1e9);

    cudaMemcpy(h_out, d_out, (size_t)BH * dh * sizeof(float), cudaMemcpyDeviceToHost);
    double out_sum = 0.0, out_l2 = 0.0;
    for (int i = 0; i < BH * dh; ++i) {
        out_sum += (double)h_out[i];
        out_l2 += (double)h_out[i] * (double)h_out[i];
    }

    printf("NVIDIA cuBLAS StridedBatched MHA Decode (B=%d, H=%d, L=%d, dh=%d): %.4f ms/step | %.2f TFLOP/s | out_sum=%.6f | l2=%.6f\n",
           B, H, L, dh, avg_ms, tflops, out_sum, sqrt(out_l2));

    cublasDestroy(handle);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_scores); cudaFree(d_out);
    free(h_q); free(h_c); free(h_wuk); free(h_wuv); free(h_k); free(h_v); free(h_out);
    return 0;
}
