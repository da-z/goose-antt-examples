// CUDA 13.5 Explicit RK2 Shallow-Water Atmospheric GCM CUDA Graph baseline (256x256, 1,024 steps = 2,048 stages).
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void rk2_stage_kernel(
    float * __restrict__ ho, float * __restrict__ uo, float * __restrict__ vo,
    const float * __restrict__ hb, const float * __restrict__ ub, const float * __restrict__ vb,
    const float * __restrict__ hs, const float * __restrict__ us, const float * __restrict__ vs,
    float dt_s, float f_cor
) {
    int y = blockIdx.x;
    int x = threadIdx.x;
    int ym = (y + 255) & 255, yp = (y + 1) & 255;
    int xm = (x + 255) & 255, xp = (x + 1) & 255;
    int row = y * 256, idx = row + x;

    float gx = 0.5f * (hs[row + xp] - hs[row + xm]);
    float gy = 0.5f * (hs[yp * 256 + x] - hs[ym * 256 + x]);
    float div = 0.5f * (us[row + xp] - us[row + xm]) + 0.5f * (vs[yp * 256 + x] - vs[ym * 256 + x]);
    ho[idx] = hb[idx] - dt_s * div;
    uo[idx] = ub[idx] + dt_s * (f_cor * vs[idx] - gx);
    vo[idx] = vb[idx] + dt_s * (-f_cor * us[idx] - gy);
}

int main(void) {
    const int n = 256, total = n * n, n_steps = 1024;
    const float dt = 0.25f, f_cor = 0.05f;
    float *h_h = (float *)malloc((size_t)total * sizeof(float));
    float *h_u = (float *)malloc((size_t)total * sizeof(float));
    float *h_v = (float *)malloc((size_t)total * sizeof(float));

    const double pi = 3.141592653589793;
    double mass0 = 0.0;
    for (int y = 0; y < n; ++y) {
        double yy = 2.0 * pi * (double)y / (double)n;
        for (int x = 0; x < n; ++x) {
            double xx = 2.0 * pi * (double)x / (double)n;
            int idx = y * n + x;
            h_h[idx] = (float)(0.25 * sin(2.0 * xx) * cos(yy) + 0.12 * cos(3.0 * xx - 2.0 * yy));
            h_u[idx] = (float)(-0.10 * sin(2.0 * xx) * sin(yy));
            h_v[idx] = (float)(0.10 * cos(2.0 * xx) * cos(yy));
            mass0 += (double)h_h[idx];
        }
    }

    float *d_h, *d_u, *d_v, *d_hm, *d_um, *d_vm, *d_h2, *d_u2, *d_v2;
    cudaMalloc(&d_h, total * sizeof(float)); cudaMalloc(&d_u, total * sizeof(float)); cudaMalloc(&d_v, total * sizeof(float));
    cudaMalloc(&d_hm, total * sizeof(float)); cudaMalloc(&d_um, total * sizeof(float)); cudaMalloc(&d_vm, total * sizeof(float));
    cudaMalloc(&d_h2, total * sizeof(float)); cudaMalloc(&d_u2, total * sizeof(float)); cudaMalloc(&d_v2, total * sizeof(float));
    cudaMemcpy(d_h, h_h, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u, total * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, total * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    float *ph = d_h, *pu = d_u, *pv = d_v;
    float *ph2 = d_h2, *pu2 = d_u2, *pv2 = d_v2;
    for (int s = 0; s < n_steps; ++s) {
        rk2_stage_kernel<<<256, 256, 0, stream>>>(d_hm, d_um, d_vm, ph, pu, pv, ph, pu, pv, 0.5f * dt, f_cor);
        rk2_stage_kernel<<<256, 256, 0, stream>>>(ph2, pu2, pv2, ph, pu, pv, d_hm, d_um, d_vm, dt, f_cor);
        float *t = ph; ph = ph2; ph2 = t;
        t = pu; pu = pu2; pu2 = t;
        t = pv; pv = pv2; pv2 = t;
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_h, d_h, total * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_u, d_u, total * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_v, d_v, total * sizeof(float), cudaMemcpyDeviceToHost);
    double mass1 = 0.0, energy = 0.0;
    for (int i = 0; i < total; ++i) {
        mass1 += (double)h_h[i];
        energy += 0.5 * ((double)h_h[i]*h_h[i] + (double)h_u[i]*h_u[i] + (double)h_v[i]*h_v[i]);
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int r = 0; r < 10; ++r) cudaGraphLaunch(graphExec, stream);
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_tot = 0.0f;
    cudaEventElapsedTime(&ms_tot, ev0, ev1);
    double ms = (double)ms_tot / 10.0;
    double g_eff = (2.0 * (double)n_steps * (double)total) / (ms * 1e6);

    printf("CUDA 13.5 Explicit RK2 Graph (256x256, 1024 steps): %.4f ms | %.2f G eff-cell-stages/s | mass_err=%.3e energy=%.2f\n",
           ms, g_eff, fabs(mass1 - mass0), energy);

    cudaGraphExecDestroy(graphExec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(d_h); cudaFree(d_u); cudaFree(d_v);
    cudaFree(d_hm); cudaFree(d_um); cudaFree(d_vm);
    cudaFree(d_h2); cudaFree(d_u2); cudaFree(d_v2);
    free(h_h); free(h_u); free(h_v);
    return 0;
}
