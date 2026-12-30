// SOTA GPU benchmark: NVIDIA cuFFT R2C/C2R (cufftExecR2C + spectral mul + cufftExecC2R + gate)
// on the exact ssm_hyena workload (B = 512 channels x L = 4,096 tokens, M = 8,192).

#include <cuda_runtime.h>
#include <cufft.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N_CH 512
#define SEQ_LEN 4096
#define M_FFT 8192
#define M_HALF (M_FFT / 2 + 1)

__global__ void pad_causal_kernel(float *__restrict__ dst, const float *__restrict__ u) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = blockIdx.y;
    if (t < M_FFT) {
        dst[(size_t)ch * M_FFT + t] = (t < SEQ_LEN) ? u[(size_t)ch * SEQ_LEN + t] : 0.0f;
    }
}

__global__ void spectral_mul_kernel(cufftComplex *__restrict__ z, const cufftComplex *__restrict__ h) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = blockIdx.y;
    if (k < M_HALF) {
        size_t idx = (size_t)ch * M_HALF + k;
        cufftComplex a = z[idx], b = h[idx];
        const float inv_m = 1.0f / (float)M_FFT;
        cufftComplex c;
        c.x = (a.x * b.x - a.y * b.y) * inv_m;
        c.y = (a.x * b.y + a.y * b.x) * inv_m;
        z[idx] = c;
    }
}

__global__ void gate_crop_kernel(float *__restrict__ y, const float *__restrict__ src, const float *__restrict__ g) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = blockIdx.y;
    if (t < SEQ_LEN) {
        y[(size_t)ch * SEQ_LEN + t] = src[(size_t)ch * M_FFT + t] * g[(size_t)ch * SEQ_LEN + t];
    }
}

int main(void) {
    size_t sz_u = (size_t)N_CH * SEQ_LEN;
    size_t sz_t = (size_t)N_CH * M_FFT;
    size_t sz_f = (size_t)N_CH * M_HALF;

    float *u_h = (float *)malloc(sz_u * sizeof(float));
    float *g_h = (float *)malloc(sz_u * sizeof(float));
    float *h_pad = (float *)calloc(sz_t, sizeof(float));
    float *y_h = (float *)malloc(sz_u * sizeof(float));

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
            h_pad[(size_t)ch * M_FFT + t] = h_val;
            h_val *= decay;
        }
    }

    float *d_u, *d_g, *d_y, *d_time;
    cufftComplex *d_freq, *d_hspec;
    cudaMalloc(&d_u, sz_u * sizeof(float));
    cudaMalloc(&d_g, sz_u * sizeof(float));
    cudaMalloc(&d_y, sz_u * sizeof(float));
    cudaMalloc(&d_time, sz_t * sizeof(float));
    cudaMalloc(&d_freq, sz_f * sizeof(cufftComplex));
    cudaMalloc(&d_hspec, sz_f * sizeof(cufftComplex));

    cudaMemcpy(d_u, u_h, sz_u * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, g_h, sz_u * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_time, h_pad, sz_t * sizeof(float), cudaMemcpyHostToDevice);

    cufftHandle plan_fwd, plan_inv;
    cufftPlan1d(&plan_fwd, M_FFT, CUFFT_R2C, N_CH);
    cufftPlan1d(&plan_inv, M_FFT, CUFFT_C2R, N_CH);
    cufftExecR2C(plan_fwd, d_time, d_hspec);
    cudaDeviceSynchronize();

    dim3 g_pad((M_FFT + 255) / 256, N_CH);
    dim3 g_mul((M_HALF + 255) / 256, N_CH);
    dim3 g_gate((SEQ_LEN + 255) / 256, N_CH);

    // Verify
    pad_causal_kernel<<<g_pad, 256>>>(d_time, d_u);
    cufftExecR2C(plan_fwd, d_time, d_freq);
    spectral_mul_kernel<<<g_mul, 256>>>(d_freq, d_hspec);
    cufftExecC2R(plan_inv, d_freq, d_time);
    gate_crop_kernel<<<g_gate, 256>>>(d_y, d_time, d_g);
    cudaDeviceSynchronize();
    cudaMemcpy(y_h, d_y, sz_u * sizeof(float), cudaMemcpyDeviceToHost);

    double y_sq = 0.0;
    for (size_t i = 0; i < sz_u; i++) y_sq += (double)y_h[i] * (double)y_h[i];

    // Warmup
    for (int w = 0; w < 5; w++) {
        pad_causal_kernel<<<g_pad, 256>>>(d_time, d_u);
        cufftExecR2C(plan_fwd, d_time, d_freq);
        spectral_mul_kernel<<<g_mul, 256>>>(d_freq, d_hspec);
        cufftExecC2R(plan_inv, d_freq, d_time);
        gate_crop_kernel<<<g_gate, 256>>>(d_y, d_time, d_g);
    }
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    const int reps = 16;
    double best_ms = 1e9;
    for (int run = 0; run < 10; run++) {
        cudaEventRecord(ev0);
        for (int r = 0; r < reps; r++) {
            pad_causal_kernel<<<g_pad, 256>>>(d_time, d_u);
            cufftExecR2C(plan_fwd, d_time, d_freq);
            spectral_mul_kernel<<<g_mul, 256>>>(d_freq, d_hspec);
            cufftExecC2R(plan_inv, d_freq, d_time);
            gate_crop_kernel<<<g_gate, 256>>>(d_y, d_time, d_g);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double per = (double)ms / (double)reps;
        if (per < best_ms) best_ms = per;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    double eq_flops = (double)N_CH * (double)SEQ_LEN * (double)(SEQ_LEN + 1);
    printf("NVIDIA cuFFT R2C/C2R (%s): %.4f ms/pass | %.2f T eff-FLOP/s | y_l2=%.6f\n",
           prop.name, best_ms, (eq_flops / (best_ms * 1e-3)) * 1e-12, sqrt(y_sq));

    cufftDestroy(plan_fwd); cufftDestroy(plan_inv);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_u); cudaFree(d_g); cudaFree(d_y); cudaFree(d_time); cudaFree(d_freq); cudaFree(d_hspec);
    free(u_h); free(g_h); free(h_pad); free(y_h);
    return 0;
}
