// CUDA 13.5 Shared-Memory Tiled Direct O(N^2) N-Body Electrostatics baseline (GPU Gems 3)
// (same N = 32,768 particles = 1.074B pairs, eps^2 = 0.0625).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void nbody_direct_tiled(const float4 *__restrict__ posq, float4 *__restrict__ out_fp, int n, float eps2) {
    __shared__ float4 s_tile[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 my = posq[i];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f, pt = 0.0f;

    for (int tile = 0; tile < n; tile += 256) {
        s_tile[threadIdx.x] = posq[tile + threadIdx.x];
        __syncthreads();
        #pragma unroll 8
        for (int j = 0; j < 256; ++j) {
            float4 sj = s_tile[j];
            float dx = my.x - sj.x;
            float dy = my.y - sj.y;
            float dz = my.z - sj.z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_r = rsqrtf(r2);
            float inv_r3 = sj.w * inv_r * (inv_r * inv_r);
            fx += dx * inv_r3;
            fy += dy * inv_r3;
            fz += dz * inv_r3;
            pt += sj.w * inv_r;
        }
        __syncthreads();
    }
    out_fp[i] = make_float4(fx, fy, fz, pt);
}

int main(void) {
    const int n = 32768;
    const float eps2 = 0.0625f;
    float4 *h_posq = (float4 *)malloc((size_t)n * sizeof(float4));
    float4 *h_out  = (float4 *)malloc((size_t)n * sizeof(float4));

    uint64_t rng = 0x3243f6a8885a308dULL;
    for (int i = 0; i < n; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u1 = (double)(rng >> 40) / 16777216.0;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u2 = (double)(rng >> 40) / 16777216.0;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u3 = (double)(rng >> 40) / 16777216.0;
        h_posq[i] = make_float4(
            (float)(u1 * 16.0 - 8.0),
            (float)(u2 * 16.0 - 8.0),
            (float)(u3 * 16.0 - 8.0),
            (float)((0.5 + 0.5 * ((double)(i & 7) / 7.0)) * 0.0005)
        );
    }

    float4 *d_posq, *d_out;
    cudaMalloc(&d_posq, (size_t)n * sizeof(float4));
    cudaMalloc(&d_out,  (size_t)n * sizeof(float4));
    cudaMemcpy(d_posq, h_posq, (size_t)n * sizeof(float4), cudaMemcpyHostToDevice);

    // Warmup + accuracy
    nbody_direct_tiled<<<n / 256, 256>>>(d_posq, d_out, n, eps2);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, (size_t)n * sizeof(float4), cudaMemcpyDeviceToHost);
    double pot_sum = 0.0;
    for (int i = 0; i < n; ++i) pot_sum += h_out[i].w;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float best_ms = 1e9f;
    for (int it = 0; it < 10; ++it) {
        cudaEventRecord(ev0);
        for (int r = 0; r < 10; ++r) {
            nbody_direct_tiled<<<n / 256, 256>>>(d_posq, d_out, n, eps2);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms / 10.0f < best_ms) best_ms = ms / 10.0f;
    }
    double eff_tpairs = ((double)n * (double)n) / ((double)best_ms * 1e9);
    printf("CUDA 13.5 Tiled Direct O(N^2) N-Body (N=32768): %.4f ms | %.2f T eff-pairs/s | pot_sum=%.1f\n",
           best_ms, eff_tpairs, pot_sum);

    cudaFree(d_posq); cudaFree(d_out); free(h_posq); free(h_out);
    return 0;
}
