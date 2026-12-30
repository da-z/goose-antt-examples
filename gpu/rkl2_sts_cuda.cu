// CUDA 13.5 Explicit Forward Euler baseline for 3D Neumann diffusion
// (same 128x128x64 grid, same multi-mode initial condition, same physical time T = 144.0).
// Explicit parabolic CFL (dt = 0.15 <= 1/6) requires 960 explicit 7-point steps.

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void euler_step_3d(const float *__restrict__ in, float *__restrict__ out, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 128 * 128 * 64;
    if (i >= total) return;
    const int nx = 128, ny = 128, nz = 64, plane = 16384;
    int x = i & 127;
    int y = (i >> 7) & 127;
    int z = i >> 14;
    int xm = x > 0 ? i - 1 : i;
    int xp = x + 1 < nx ? i + 1 : i;
    int ym = y > 0 ? i - nx : i;
    int yp = y + 1 < ny ? i + nx : i;
    int zm = z > 0 ? i - plane : i;
    int zp = z + 1 < nz ? i + plane : i;

    float uc = in[i];
    float lap = ((in[xm] - uc) + (in[xp] - uc))
              + ((in[ym] - uc) + (in[yp] - uc))
              + ((in[zm] - uc) + (in[zp] - uc));
    out[i] = uc + dt * lap;
}

int main(void) {
    const int nx = 128, ny = 128, nz = 64, total = nx * ny * nz, plane = nx * ny;
    const double t_final = 144.0;
    const int n_steps = 960;
    const float dt = (float)(t_final / (double)n_steps);

    double cx1[128], cy1[128], cz1[64], cx2[128], cy2[128], cz2[64];
    const double pi = 3.14159265358979323846;
    for (int x = 0; x < nx; ++x) { cx1[x] = cos(pi * (x + 0.5) / nx); cx2[x] = cos(4.0 * pi * (x + 0.5) / nx); }
    for (int y = 0; y < ny; ++y) { cy1[y] = cos(pi * (y + 0.5) / ny); cy2[y] = cos(4.0 * pi * (y + 0.5) / ny); }
    for (int z = 0; z < nz; ++z) { cz1[z] = cos(pi * (z + 0.5) / nz); cz2[z] = cos(2.0 * pi * (z + 0.5) / nz); }

    float *h_u = (float *)malloc((size_t)total * sizeof(float));
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                h_u[z * plane + y * nx + x] = (float)(0.5 + 0.20 * cx1[x] * cy1[y] * cz1[z]
                                                          + 0.15 * cx2[x] * cy2[y] * cz2[z]);

    float *d_u0 = NULL, *d_u1 = NULL;
    cudaMalloc(&d_u0, (size_t)total * sizeof(float));
    cudaMalloc(&d_u1, (size_t)total * sizeof(float));
    cudaMemcpy(d_u0, h_u, (size_t)total * sizeof(float), cudaMemcpyHostToDevice);

    // Capture 960 explicit Euler steps into a CUDA Graph for zero launch overhead
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t instance;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    int grid = total / 256;
    for (int s = 0; s < n_steps; ++s) {
        if ((s & 1) == 0) euler_step_3d<<<grid, 256, 0, stream>>>(d_u0, d_u1, dt);
        else              euler_step_3d<<<grid, 256, 0, stream>>>(d_u1, d_u0, dt);
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);

    // 1. Accuracy check
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_u, d_u0, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);

    double lam1 = 2.0 * (1.0 - cos(pi / nx)) + 2.0 * (1.0 - cos(pi / ny)) + 2.0 * (1.0 - cos(pi / nz));
    double lam2 = 2.0 * (1.0 - cos(4.0 * pi / nx)) + 2.0 * (1.0 - cos(4.0 * pi / ny)) + 2.0 * (1.0 - cos(2.0 * pi / nz));
    double dec1 = exp(-lam1 * t_final), dec2 = exp(-lam2 * t_final);
    double max_err = 0.0, mass = 0.0;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                double exact = 0.5 + 0.20 * cx1[x] * cy1[y] * cz1[z] * dec1
                                   + 0.15 * cx2[x] * cy2[y] * cz2[z] * dec2;
                double got = h_u[z * plane + y * nx + x];
                double d = fabs(got - exact);
                if (d > max_err) max_err = d;
                mass += got;
            }

    // 2. Warmup + 10 timed runs
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float best_ms = 1e9f;
    for (int it = 0; it < 10; ++it) {
        cudaEventRecord(ev0, stream);
        cudaGraphLaunch(instance, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms < best_ms) best_ms = ms;
    }
    double eff_gvs = ((double)total * (double)n_steps) / ((double)best_ms * 1e6);
    printf("CUDA 13.5 Explicit Euler (960 steps, CUDA Graph): %.3f ms | %.2f G eff-vox-steps/s | max_err=%.7f | mass=%.1f\n",
           best_ms, eff_gvs, max_err, mass);

    cudaFree(d_u0); cudaFree(d_u1); free(h_u);
    return 0;
}
