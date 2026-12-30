// CUDA 13.5 Explicit RK4 baseline for 2D Quantum Time Evolution (CUDA Graph).
// Evolves the exact same 512x512 = 262,144-site 2D quantum double-well wavepacket to T = 32.0
// using dt = 0.25 (128 steps = 512 Hamiltonian H*psi evaluations) captured in a CUDA Graph.

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 512
#define TOTAL (N * N)

__device__ __forceinline__ void apply_neg_i_H(
    const float *__restrict__ src, const float *__restrict__ pot,
    int idx, float &out_r, float &out_i
) {
    const int x = idx & 511;
    const int y = idx >> 9;
    const int xm = (x + 511) & 511;
    const int xp = (x + 1) & 511;
    const int ym = (y + 511) & 511;
    const int yp = (y + 1) & 511;
    const int row = y << 9;
    const int il = row + xm, ir = row + xp;
    const int id = (ym << 9) + x, iu = (yp << 9) + x;

    const float cr = src[idx], ci = src[TOTAL + idx], v = pot[idx];
    const float kin = -0.375f;
    const float hr = kin * ((src[il] + src[ir]) + (src[id] + src[iu]) - 4.0f * cr) + v * cr;
    const float hi = kin * ((src[TOTAL + il] + src[TOTAL + ir]) + (src[TOTAL + id] + src[TOTAL + iu]) - 4.0f * ci) + v * ci;
    out_r = hi;
    out_i = -hr;
}

__global__ void rk4_stage_kernel(
    float *__restrict__ k_out, float *__restrict__ tmp_out,
    const float *__restrict__ psi, const float *__restrict__ src,
    const float *__restrict__ pot, float alpha_dt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < TOTAL) {
        float kr, ki;
        apply_neg_i_H(src, pot, idx, kr, ki);
        k_out[idx] = kr;
        k_out[TOTAL + idx] = ki;
        tmp_out[idx] = psi[idx] + alpha_dt * kr;
        tmp_out[TOTAL + idx] = psi[TOTAL + idx] + alpha_dt * ki;
    }
}

__global__ void rk4_stage4_kernel(
    float *__restrict__ psi,
    const float *__restrict__ src, const float *__restrict__ pot,
    const float *__restrict__ k1, const float *__restrict__ k2, const float *__restrict__ k3,
    float sixth_dt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < TOTAL) {
        float k4r, k4i;
        apply_neg_i_H(src, pot, idx, k4r, k4i);
        psi[idx] += sixth_dt * (k1[idx] + 2.0f * (k2[idx] + k3[idx]) + k4r);
        psi[TOTAL + idx] += sixth_dt * (k1[TOTAL + idx] + 2.0f * (k2[TOTAL + idx] + k3[TOTAL + idx]) + k4i);
    }
}

int main(void) {
    float *psi0 = (float *)malloc(TOTAL * 2 * sizeof(float));
    float *pot  = (float *)malloc(TOTAL * sizeof(float));
    float *psi_out = (float *)malloc(TOTAL * 2 * sizeof(float));
    if (!psi0 || !pot || !psi_out) return 1;

    const double nf = (double)N;
    const double cx = 0.35 * nf, cy = 0.50 * nf;
    const double inv_2sig2 = 1.0 / (2.0 * (0.08 * nf) * (0.08 * nf));
    double norm0 = 0.0;
    for (int y = 0; y < N; y++) {
        double yf = (double)y;
        double dy_v = (yf - 0.5 * nf) / (0.25 * nf);
        double dy_w = yf - cy;
        for (int x = 0; x < N; x++) {
            double xf = (double)x;
            double dx_v = (xf - 0.5 * nf) / (0.25 * nf);
            double dx_w = xf - cx;
            int idx = y * N + x;
            pot[idx] = (float)(0.5 * (1.0 - exp(-0.5 * (dx_v * dx_v + dy_v * dy_v))) +
                               0.4 * exp(-8.0 * dx_v * dx_v));
            double env = exp(-(dx_w * dx_w + dy_w * dy_w) * inv_2sig2);
            double ph = 0.35 * dx_w + 0.20 * dy_w;
            double pr = env * cos(ph), pi = env * sin(ph);
            psi0[idx] = (float)pr;
            psi0[TOTAL + idx] = (float)pi;
            norm0 += pr * pr + pi * pi;
        }
    }
    float inv_n0 = (float)(1.0 / sqrt(norm0));
    for (int i = 0; i < TOTAL * 2; i++) psi0[i] *= inv_n0;

    float *d_psi0, *d_psi, *d_pot, *d_t0, *d_t1, *d_k1, *d_k2, *d_k3;
    cudaMalloc(&d_psi0, TOTAL * 2 * sizeof(float));
    cudaMalloc(&d_psi,  TOTAL * 2 * sizeof(float));
    cudaMalloc(&d_pot,  TOTAL * sizeof(float));
    cudaMalloc(&d_t0,   TOTAL * 2 * sizeof(float));
    cudaMalloc(&d_t1,   TOTAL * 2 * sizeof(float));
    cudaMalloc(&d_k1,   TOTAL * 2 * sizeof(float));
    cudaMalloc(&d_k2,   TOTAL * 2 * sizeof(float));
    cudaMalloc(&d_k3,   TOTAL * 2 * sizeof(float));
    cudaMemcpy(d_psi0, psi0, TOTAL * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pot,  pot,  TOTAL * sizeof(float), cudaMemcpyHostToDevice);

    const int n_steps = 128; // T = 32.0, dt = 0.25 => 512 H*psi stages
    const float dt = 0.25f;
    const float half_dt = 0.5f * dt;
    const float sixth_dt = dt / 6.0f;
    const int gx = TOTAL / 256;

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t instance;

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    cudaMemcpyAsync(d_psi, d_psi0, TOTAL * 2 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    for (int s = 0; s < n_steps; s++) {
        rk4_stage_kernel<<<gx, 256, 0, stream>>>(d_k1, d_t0, d_psi, d_psi, d_pot, half_dt);
        rk4_stage_kernel<<<gx, 256, 0, stream>>>(d_k2, d_t1, d_psi, d_t0,  d_pot, half_dt);
        rk4_stage_kernel<<<gx, 256, 0, stream>>>(d_k3, d_t0, d_psi, d_t1,  d_pot, dt);
        rk4_stage4_kernel<<<gx, 256, 0, stream>>>(d_psi, d_t0, d_pot, d_k1, d_k2, d_k3, sixth_dt);
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);

    // Verify pass
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(psi_out, d_psi, TOTAL * 2 * sizeof(float), cudaMemcpyDeviceToHost);

    double norm_f = 0.0, mean_x = 0.0;
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            double pr = (double)psi_out[idx], pi = (double)psi_out[TOTAL + idx];
            double p = pr * pr + pi * pi;
            norm_f += p;
            mean_x += (double)x * p;
        }
    }
    double norm_err = fabs(norm_f - 1.0);

    // Warmup
    for (int w = 0; w < 3; w++) {
        cudaGraphLaunch(instance, stream);
        cudaStreamSynchronize(stream);
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double best_ms = 1e9;
    for (int run = 0; run < 10; run++) {
        cudaEventRecord(ev0, stream);
        cudaGraphLaunch(instance, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if ((double)ms < best_ms) best_ms = (double)ms;
    }

    double g_stages = ((double)(n_steps * 4) * (double)TOTAL / (best_ms * 1e-3)) * 1e-9;
    printf("CUDA 13.5 (Explicit RK4 Graph, 512 stages): %.4f ms/pass | %.2f G eff-site-stages/s | norm_err=%.3e | mean_x=%.6f\n",
           best_ms, g_stages, norm_err, mean_x);

    cudaGraphExecDestroy(instance);
    cudaGraphDestroy(graph);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    cudaFree(d_psi0); cudaFree(d_psi); cudaFree(d_pot);
    cudaFree(d_t0); cudaFree(d_t1); cudaFree(d_k1); cudaFree(d_k2); cudaFree(d_k3);
    free(psi0); free(pot); free(psi_out);
    return 0;
}
