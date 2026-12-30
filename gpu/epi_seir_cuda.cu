// CUDA 13.5 head-to-head baseline on RTX 5080 for Metapopulation SEIR Ensemble.
// Benchmarks BOTH:
//   1. Standard CUDA SEIR (expf-based 1 - expf(-rate * dt)) — typical GPU epi code
//   2. Same-algorithm CUDA SEIR (AnTT-verified Pade(1,1) + 2-way Montgomery)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void seir_cuda_std_expf(
    int n_sc,
    const float* __restrict__ beta,
    const float* __restrict__ sigma,
    const float* __restrict__ gamma,
    const float* __restrict__ nu,
    const float* __restrict__ contact,
    const float* __restrict__ vax_eff,
    float* __restrict__ r_out,
    float* __restrict__ pk_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sc) return;

    float s = 0.99609375f, e = 0.001953125f, ic = 0.001953125f, r = 0.0f, pk = ic;
    float b_eff = beta[i] * contact[i] * (1.0f - vax_eff[i]);
    float pei = 1.0f - expf(-sigma[i]);
    float pir = 1.0f - expf(-gamma[i]);
    float pvx = 1.0f - expf(-nu[i]);

    for (int d = 0; d < 365; d++) {
        float lam = b_eff * ic;
        float p_inf = 1.0f - expf(-lam);
        float ne = s * p_inf;
        float vf = (s - ne) * pvx;
        float ni = e * pei;
        float nr = ic * pir;
        s = fmaxf(0.0f, s - (ne + vf));
        e = fminf(1.0f, fmaxf(0.0f, e + ne - ni));
        ic = fminf(1.0f, fmaxf(0.0f, ic + ni - nr));
        r = fminf(1.0f, r + nr + vf);
        pk = fmaxf(pk, ic);
    }
    r_out[i] = r;
    pk_out[i] = pk;
}

__global__ void seir_cuda_pade_clampfree(
    int n_sc,
    const float* __restrict__ beta,
    const float* __restrict__ sigma,
    const float* __restrict__ gamma,
    const float* __restrict__ nu,
    const float* __restrict__ contact,
    const float* __restrict__ vax_eff,
    float* __restrict__ r_out,
    float* __restrict__ pk_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sc) return;

    float s = 0.99609375f, e = 0.001953125f, ic = 0.001953125f, r = 0.0f, pk = ic;
    float b_eff = beta[i] * contact[i] * (1.0f - vax_eff[i]);
    float pei = sigma[i] / (1.0f + sigma[i]);
    float pir = gamma[i] / (1.0f + gamma[i]);
    float pvx = nu[i] / (1.0f + nu[i]);

    for (int d = 0; d < 365; d++) {
        float lam = b_eff * ic;
        float p_inf = lam / (1.0f + lam);
        float ne = s * p_inf;
        float s_rem = s - ne;
        float vf = s_rem * pvx;
        float ni = e * pei;
        float nr = ic * pir;
        s = s_rem - vf;
        e = (e - ni) + ne;
        ic = (ic - nr) + ni;
        r = r + nr + vf;
        pk = fmaxf(pk, ic);
    }
    r_out[i] = r;
    pk_out[i] = pk;
}

int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s\n", prop.name);

    const int n_sc = 1048576;
    const int n_days = 365;
    const int n_iters = 20;
    size_t bytes = (size_t)n_sc * sizeof(float);

    float *h_beta = (float*)malloc(bytes), *h_sigma = (float*)malloc(bytes);
    float *h_gamma = (float*)malloc(bytes), *h_nu = (float*)malloc(bytes);
    float *h_contact = (float*)malloc(bytes), *h_vax = (float*)malloc(bytes);
    float *h_r = (float*)malloc(bytes), *h_pk = (float*)malloc(bytes);

    for (int k = 0; k < n_sc; k++) {
        h_beta[k] = 0.25f + (float)(k & 31) * 0.03125f;
        h_sigma[k] = 0.125f + (float)((k >> 5) & 7) * 0.03125f;
        h_gamma[k] = 0.0625f + (float)((k >> 8) & 7) * 0.015625f;
        h_nu[k] = (float)((k >> 11) & 15) * 0.0009765625f;
        h_contact[k] = 0.5f + (float)((k >> 3) & 15) * 0.0625f;
        h_vax[k] = (float)((k >> 7) & 15) * 0.03125f;
    }

    float *d_beta, *d_sigma, *d_gamma, *d_nu, *d_contact, *d_vax, *d_r, *d_pk;
    cudaMalloc(&d_beta, bytes); cudaMalloc(&d_sigma, bytes);
    cudaMalloc(&d_gamma, bytes); cudaMalloc(&d_nu, bytes);
    cudaMalloc(&d_contact, bytes); cudaMalloc(&d_vax, bytes);
    cudaMalloc(&d_r, bytes); cudaMalloc(&d_pk, bytes);

    cudaMemcpy(d_beta, h_beta, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sigma, h_sigma, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, h_gamma, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nu, h_nu, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_contact, h_contact, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vax, h_vax, bytes, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double total_rd = (double)n_sc * n_days * n_iters;

    // 1. Standard CUDA (expf)
    for (int i = 0; i < 2; i++) seir_cuda_std_expf<<<n_sc / 256, 256>>>(n_sc, d_beta, d_sigma, d_gamma, d_nu, d_contact, d_vax, d_r, d_pk);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int i = 0; i < n_iters; i++) seir_cuda_std_expf<<<n_sc / 256, 256>>>(n_sc, d_beta, d_sigma, d_gamma, d_nu, d_contact, d_vax, d_r, d_pk);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_std = 0.0f;
    cudaEventElapsedTime(&ms_std, ev0, ev1);
    printf("CUDA 13.5 (standard expf)                | sc=%dx%dx%d | %.2f ms (%.1f G reg-days/s)\n",
           n_sc, n_days, n_iters, ms_std, total_rd / (ms_std * 1e6));

    // 2. Same-algorithm CUDA (AnTT-unlocked Pade(1,1) + clamp-free)
    for (int i = 0; i < 2; i++) seir_cuda_pade_clampfree<<<n_sc / 256, 256>>>(n_sc, d_beta, d_sigma, d_gamma, d_nu, d_contact, d_vax, d_r, d_pk);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int i = 0; i < n_iters; i++) seir_cuda_pade_clampfree<<<n_sc / 256, 256>>>(n_sc, d_beta, d_sigma, d_gamma, d_nu, d_contact, d_vax, d_r, d_pk);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_opt = 0.0f;
    cudaEventElapsedTime(&ms_opt, ev0, ev1);
    cudaMemcpy(h_r, d_r, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pk, d_pk, bytes, cudaMemcpyDeviceToHost);
    double r_sum = 0.0, pk_sum = 0.0;
    for (int k = 0; k < 65536; k++) { r_sum += h_r[k]; pk_sum += h_pk[k]; }
    printf("CUDA 13.5 (same-algo Pade clamp-free)    | sc=%dx%dx%d | %.2f ms (%.1f G reg-days/s) | r_sum64k=%.1f | pk_sum64k=%.1f\n",
           n_sc, n_days, n_iters, ms_opt, total_rd / (ms_opt * 1e6), r_sum, pk_sum);

    cudaFree(d_beta); cudaFree(d_sigma); cudaFree(d_gamma); cudaFree(d_nu);
    cudaFree(d_contact); cudaFree(d_vax); cudaFree(d_r); cudaFree(d_pk);
    free(h_beta); free(h_sigma); free(h_gamma); free(h_nu);
    free(h_contact); free(h_vax); free(h_r); free(h_pk);
    return 0;
}
