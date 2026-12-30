// CUDA 13.5 SMEM-Tiled Direct O(L^2) Causal Convolution + Hyena Gate baseline.
// Computes the exact same B = 512 channels x L = 4,096 sequence length problem (8.59B direct
// causal FLOPs per pass) using shared-memory tiled causal convolution + CUDA Graph replay.

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N_CH 512
#define SEQ_LEN 4096
#define TILE_T 256
#define TILE_S 256

__global__ void direct_causal_conv_kernel(
    float *__restrict__ y_out,
    const float *__restrict__ u_in,
    const float *__restrict__ h_in,
    const float *__restrict__ g_in
) {
    __shared__ float s_u[TILE_S];
    __shared__ float s_h[TILE_T + TILE_S];

    const int ch = blockIdx.y;
    const int t0 = blockIdx.x * TILE_T;
    const int tid = threadIdx.x;
    const int t = t0 + tid;
    const size_t off = (size_t)ch * SEQ_LEN;

    float acc = 0.0f;
    // Only source tiles s0 <= t0 + TILE_T - 1 contribute causally (s <= t).
    for (int s0 = 0; s0 <= t0; s0 += TILE_S) {
        s_u[tid] = u_in[off + s0 + tid];
        // Need h[t - s] for t in [t0, t0 + TILE_T), s in [s0, s0 + TILE_S):
        // index d = t - s ranges from (t0 - s0 - TILE_S + 1) to (t0 - s0 + TILE_T - 1).
        int d_base = t0 - s0 - TILE_S + 1;
        int d0 = d_base + tid;
        int d1 = d_base + tid + TILE_T;
        s_h[tid] = (d0 >= 0 && d0 < SEQ_LEN) ? h_in[off + d0] : 0.0f;
        s_h[tid + TILE_T] = (d1 >= 0 && d1 < SEQ_LEN) ? h_in[off + d1] : 0.0f;
        __syncthreads();

        if (s0 < t0) {
            // Full causal tile: every s in [0, TILE_S) satisfies s0 + s <= t.
            const int h_shift = tid + TILE_S - 1;
            #pragma unroll 8
            for (int k = 0; k < TILE_S; k++) {
                acc = fmaf(s_u[k], s_h[h_shift - k], acc);
            }
        } else {
            // Diagonal causal tile: only k <= tid contributes.
            const int h_shift = tid + TILE_S - 1;
            for (int k = 0; k <= tid; k++) {
                acc = fmaf(s_u[k], s_h[h_shift - k], acc);
            }
        }
        __syncthreads();
    }
    y_out[off + t] = acc * g_in[off + t];
}

int main(void) {
    const size_t total = (size_t)N_CH * SEQ_LEN;
    float *u_h = (float *)malloc(total * sizeof(float));
    float *h_h = (float *)malloc(total * sizeof(float));
    float *g_h = (float *)malloc(total * sizeof(float));
    float *y_h = (float *)malloc(total * sizeof(float));
    if (!u_h || !h_h || !g_h || !y_h) return 1;

    for (int ch = 0; ch < N_CH; ch++) {
        double ch_f = (double)ch;
        float decay = (float)(0.95 + 0.04 * (ch_f / (double)N_CH));
        float h_val = 0.05f;
        for (int t = 0; t < SEQ_LEN; t++) {
            double tf = (double)t;
            size_t idx = (size_t)ch * SEQ_LEN + t;
            u_h[idx] = (float)(0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) +
                                        0.5 * cos(0.071 * tf - 0.19 * ch_f)));
            g_h[idx] = (float)sin(0.029 * tf + 0.53 * ch_f);
            h_h[idx] = h_val;
            h_val = h_val * decay;
        }
    }

    float *d_u, *d_h, *d_g, *d_y;
    cudaMalloc(&d_u, total * sizeof(float));
    cudaMalloc(&d_h, total * sizeof(float));
    cudaMalloc(&d_g, total * sizeof(float));
    cudaMalloc(&d_y, total * sizeof(float));
    cudaMemcpy(d_u, u_h, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h_h, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, g_h, total * sizeof(float), cudaMemcpyHostToDevice);

    dim3 grid(SEQ_LEN / TILE_T, N_CH, 1);
    dim3 block(TILE_T, 1, 1);

    // Verify pass
    direct_causal_conv_kernel<<<grid, block>>>(d_y, d_u, d_h, d_g);
    cudaDeviceSynchronize();
    cudaMemcpy(y_h, d_y, total * sizeof(float), cudaMemcpyDeviceToHost);

    double y_sq = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)y_h[i];
        y_sq += v * v;
    }
    double y_l2 = sqrt(y_sq);

    // Capture 8 passes in a CUDA Graph for zero launch overhead.
    const int batch_reps = 8;
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t instance;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int r = 0; r < batch_reps; r++) {
        direct_causal_conv_kernel<<<grid, block, 0, stream>>>(d_y, d_u, d_h, d_g);
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);

    // Warmup
    for (int w = 0; w < 3; w++) {
        cudaGraphLaunch(instance, stream);
        cudaStreamSynchronize(stream);
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double best_ms = 1e9;
    for (int run = 0; run < 5; run++) {
        cudaEventRecord(ev0, stream);
        cudaGraphLaunch(instance, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double per_pass = (double)ms / (double)batch_reps;
        if (per_pass < best_ms) best_ms = per_pass;
    }

    double eq_flops = (double)N_CH * (double)SEQ_LEN * (double)(SEQ_LEN + 1);
    double tflops = (eq_flops / (best_ms * 1e-3)) * 1e-12;
    printf("CUDA 13.5 (SMEM-Tiled Direct O(L^2) Graph): %.4f ms/pass | %.2f T eff-FLOP/s | y_l2=%.6f\n",
           best_ms, tflops, y_l2);

    cudaGraphExecDestroy(instance);
    cudaGraphDestroy(graph);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    cudaFree(d_u); cudaFree(d_h); cudaFree(d_g); cudaFree(d_y);
    free(u_h); free(h_h); free(g_h); free(y_h);
    return 0;
}
