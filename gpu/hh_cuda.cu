// CUDA 13.5 head-to-head baseline on RTX 5080 for Hodgkin-Huxley Spiking Network.
// Benchmarks BOTH:
//   1. Standard CUDA Rush-Larsen HH (expf-based, GeNN/Brian2CUDA style: 7 expf/step)
//   2. Same-algorithm CUDA HH (our AnTT-verified Monic Triple-Pade + 3-way Montgomery)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __forceinline__ float vtrap_cuda(float x, float y) {
    return (fabsf(x) < 1e-4f) ? (y - 0.5f * x) : (x / (expf(x / y) - 1.0f));
}

__global__ void hh_cuda_std_expf(
    int n_neurons,
    const float* __restrict__ i_ext,
    float* __restrict__ v_out,
    float* __restrict__ spk_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_neurons) return;

    float v = -65.0f, m = 0.052932485f, h = 0.59612075f, n = 0.31767691f;
    float ie = i_ext[i], spk = 0.0f;
    const float dt = 0.025f;

    for (int step = 0; step < 2000; step++) {
        float am = 0.1f * vtrap_cuda(-(v + 40.0f), 10.0f);
        float bm = 4.0f * expf(-(v + 65.0f) / 18.0f);
        float ah = 0.07f * expf(-(v + 65.0f) / 20.0f);
        float bh = 1.0f / (expf(-(v + 35.0f) / 10.0f) + 1.0f);
        float an = 0.01f * vtrap_cuda(-(v + 55.0f), 10.0f);
        float bn = 0.125f * expf(-(v + 65.0f) / 80.0f);

        float rm = am + bm, rh = ah + bh, rn = an + bn;
        float dm = expf(-rm * dt), dh = expf(-rh * dt), dn = expf(-rn * dt);
        m = m * dm + (am / rm) * (1.0f - dm);
        h = h * dh + (ah / rh) * (1.0f - dh);
        n = n * dn + (an / rn) * (1.0f - dn);

        float g_na = 120.0f * m * m * m * h;
        float n2 = n * n;
        float g_k = 36.0f * n2 * n2;
        float g_tot = g_na + g_k + 0.3f;
        float num = g_na * 50.0f + g_k * (-77.0f) + 0.3f * (-54.375f) + ie;
        float v_inf = fmaxf(-77.0f, fminf(50.0f, num / g_tot));
        float dv = expf(-g_tot * dt);
        float v_next = v * dv + v_inf * (1.0f - dv);
        if (v < 0.0f && v_next >= 0.0f) spk += 1.0f;
        v = v_next;
    }
    v_out[i] = v;
    spk_out[i] = spk;
}

__device__ __forceinline__ float estrin4_c(float u, float u2, float u4, float c0, float c1, float c2, float c3, float c4) {
    return fmaf(c4, u4, fmaf(fmaf(c3, u, c2), u2, fmaf(c1, u, c0)));
}
__device__ __forceinline__ float estrin5_c(float u, float u2, float u4, float c0, float c1, float c2, float c3, float c4, float c5) {
    return fmaf(fmaf(c5, u, c4), u4, fmaf(fmaf(c3, u, c2), u2, fmaf(c1, u, c0)));
}

__global__ void hh_cuda_pade_mont(
    int n_neurons,
    const float* __restrict__ i_ext,
    float* __restrict__ v_out,
    float* __restrict__ spk_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_neurons) return;

    float v = -65.0f, m = 0.052932485f, h = 0.59612075f, n = 0.31767691f;
    float ie = i_ext[i], spk = 0.0f;

    for (int step = 0; step < 2000; step++) {
        float u = (v + 13.5f) * 0.0157480315f;
        float u2 = u * u, u4 = u2 * u2;
        float qm = fmaf(fmaf(4.13360819f, u, 7.28262695f), u2, fmaf(6.90774353f, u, 3.49980125f)) + u4;
        float qh = fmaf(4.68470721f + u, u4, fmaf(fmaf(9.04685387f, u, 8.85754143f), u2, fmaf(4.41549036f, u, 1.18029841f)));
        float qn = fmaf(4.8437328f + u, u2, fmaf(6.61861042f, u, 5.08839128f));
        float qmh = qm * qh;
        float inv_all = 1.0f / (qmh * qn);
        float iqm = (qh * qn) * inv_all, iqh = (qm * qn) * inv_all, iqn = qmh * inv_all;

        float pdm = estrin5_c(u, u2, u4, 3.24040355f, 6.019322f, 5.765828f, 2.88368479f, 0.408770277f, -0.0965018083f);
        float pbm = estrin5_c(u, u2, u4, 0.240111212f, 0.919442191f, 1.4904952f, 1.2732288f, 0.569656872f, 0.106013778f);
        m = (m * pdm + pbm) * iqm;

        float pdh = estrin5_c(u, u2, u4, 1.15401405f, 4.30053273f, 8.64015207f, 8.82792016f, 4.5675763f, 0.974009709f);
        float pbh = estrin4_c(u, u2, u4, 0.000155477641f, 8.8296268e-05f, 0.000112964486f, -0.000419874501f, 0.00022829809f);
        h = (h * pdh + pbh) * iqh;

        float pdn = estrin4_c(u, u2, u4, 5.02678121f, 6.46933264f, 4.68350164f, 0.920550907f, -0.0168496045f);
        float pbn = estrin4_c(u, u2, u4, 0.053310587f, 0.145128147f, 0.158284356f, 0.0813670739f, 0.0164809948f);
        n = (n * pdn + pbn) * iqn;

        float g_na = 120.0f * m * m * m * h;
        float n2 = n * n;
        float g_k = 36.0f * n2 * n2;
        float g_tot = g_na + g_k + 0.3f;
        float num = g_na * 50.0f + g_k * (-77.0f) + (-16.3125f) + ie;
        float v_inf = fmaxf(-77.0f, fminf(50.0f, num / g_tot));
        float x = g_tot * 0.00625f, x2 = x * x, x4 = x2 * x2;
        float q = estrin5_c(x, x2, x4, 0.99999958f, -0.99996859f, 0.49962687f, -0.16502942f, 0.038357932f, -0.0051073083f);
        float hh = q * q;
        float dv = hh * hh;
        float v_next = v * dv + v_inf * (1.0f - dv);
        if (v < 0.0f && v_next >= 0.0f) spk += 1.0f;
        v = v_next;
    }
    v_out[i] = v;
    spk_out[i] = spk;
}

int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s\n", prop.name);

    const int n_neurons = 262144;
    const int n_steps = 2000;
    const int n_iters = 4;
    size_t bytes = (size_t)n_neurons * sizeof(float);

    float *h_ie = (float*)malloc(bytes), *h_s = (float*)malloc(bytes);
    for (int k = 0; k < n_neurons; k++) h_ie[k] = 5.0f + (float)(k & 15);

    float *d_ie, *d_v, *d_s;
    cudaMalloc(&d_ie, bytes); cudaMalloc(&d_v, bytes); cudaMalloc(&d_s, bytes);
    cudaMemcpy(d_ie, h_ie, bytes, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double total_ns = (double)n_neurons * n_steps * n_iters;

    // 1. Standard CUDA (expf)
    hh_cuda_std_expf<<<n_neurons / 256, 256>>>(n_neurons, d_ie, d_v, d_s);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < n_iters; it++) hh_cuda_std_expf<<<n_neurons / 256, 256>>>(n_neurons, d_ie, d_v, d_s);
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms_std = 0.0f; cudaEventElapsedTime(&ms_std, ev0, ev1);
    cudaMemcpy(h_s, d_s, bytes, cudaMemcpyDeviceToHost);
    double spk_std = 0.0; for (int k = 0; k < 65536; k++) spk_std += h_s[k];
    printf("CUDA 13.5 (standard expf Rush-Larsen)    | N=%dx%dx%d | %.2f ms (%.1f B neuron-steps/s) | spk64k=%.0f\n",
           n_neurons, n_steps, n_iters, ms_std, total_ns / (ms_std * 1e6), spk_std);

    // 2. Same-algorithm CUDA (AnTT Triple-Pade + Montgomery)
    hh_cuda_pade_mont<<<n_neurons / 256, 256>>>(n_neurons, d_ie, d_v, d_s);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < n_iters; it++) hh_cuda_pade_mont<<<n_neurons / 256, 256>>>(n_neurons, d_ie, d_v, d_s);
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms_opt = 0.0f; cudaEventElapsedTime(&ms_opt, ev0, ev1);
    cudaMemcpy(h_s, d_s, bytes, cudaMemcpyDeviceToHost);
    double spk_opt = 0.0; for (int k = 0; k < 65536; k++) spk_opt += h_s[k];
    printf("CUDA 13.5 (same-algo Triple-Pade+Mont)   | N=%dx%dx%d | %.2f ms (%.1f B neuron-steps/s) | spk64k=%.0f\n",
           n_neurons, n_steps, n_iters, ms_opt, total_ns / (ms_opt * 1e6), spk_opt);

    cudaFree(d_ie); cudaFree(d_v); cudaFree(d_s);
    free(h_ie); free(h_s);
    return 0;
}
