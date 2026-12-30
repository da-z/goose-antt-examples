// CUDA 13.5 Optimal Red-Black SOR (omega = 2 / (1 + sin(pi / (N+1))), 200 sweeps, CUDA Graph)
// baseline for 3D Poisson on 128x128x128 (2.10M voxels) with identical Split Red-Black layout.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void sor_color_kernel(
    float * __restrict__ dst,
    const float * __restrict__ src,
    const float * __restrict__ f_col,
    int n, float h2, float omega, float om1, int color
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = n >> 1;
    int plane = n * half;
    int total = n * plane;
    if (idx >= total) return;

    int z = idx / plane;
    int rem = idx - z * plane;
    int y = rem / half;
    int k = rem - y * half;
    int shift = (y + z + color) & 1;

    float w_v = (shift == 0) ? (k > 0 ? src[idx - 1] : 0.0f) : src[idx];
    float e_v = (shift == 0) ? src[idx] : (k + 1 < half ? src[idx + 1] : 0.0f);
    float ym_v = (y > 0) ? src[idx - half] : 0.0f;
    float yp_v = (y + 1 < n) ? src[idx + half] : 0.0f;
    float zm_v = (z > 0) ? src[idx - plane] : 0.0f;
    float zp_v = (z + 1 < n) ? src[idx + plane] : 0.0f;

    float nb = (w_v + e_v) + (ym_v + yp_v) + (zm_v + zp_v);
    dst[idx] = om1 * dst[idx] + omega * (nb + h2 * f_col[idx]) * (1.0f / 6.0f);
}

int main(void) {
    const int n = 128;
    const int half = n / 2;
    const int pf = n * half;
    const int sz = n * pf;
    const float h = 1.0f / (float)(n + 1);
    const float h2 = h * h;
    const float inv_h2 = 1.0f / h2;
    const double pi = 3.141592653589793;
    const float omega = (float)(2.0 / (1.0 + sin(pi / (double)(n + 1))));
    const float om1 = 1.0f - omega;
    const int sweeps = 200;

    float *h_ur = (float *)calloc((size_t)sz, sizeof(float));
    float *h_ub = (float *)calloc((size_t)sz, sizeof(float));
    float *h_fr = (float *)malloc((size_t)sz * sizeof(float));
    float *h_fb = (float *)malloc((size_t)sz * sizeof(float));
    float *h_uer = (float *)malloc((size_t)sz * sizeof(float));
    float *h_ueb = (float *)malloc((size_t)sz * sizeof(float));

    double hd = 1.0 / (double)(n + 1);
    for (int z = 0; z < n; ++z) {
        double zz = (double)(z + 1) * hd;
        double sz1 = sin(pi * zz), sz2 = sin(2.0 * pi * zz);
        for (int y = 0; y < n; ++y) {
            double yy = (double)(y + 1) * hd;
            double sy1 = sin(pi * yy), sy2 = sin(2.0 * pi * yy);
            int row = (z * n + y) * half;
            for (int x = 0; x < n; ++x) {
                double xx = (double)(x + 1) * hd;
                float uv = (float)(sin(pi * xx) * sy1 * sz1 + 0.25 * sin(3.0 * pi * xx) * sy2 * sz2);
                int k = x / 2;
                if (((x + y + z) & 1) == 0) h_uer[row + k] = uv; else h_ueb[row + k] = uv;
            }
        }
    }
    for (int z = 0; z < n; ++z) {
        int z_off = z * pf;
        for (int y = 0; y < n; ++y) {
            int r_off = z_off + y * half;
            int sh_r = (y + z) & 1, sh_b = 1 - sh_r;
            for (int k = 0; k < half; ++k) {
                int idx = r_off + k;
                float rw = (sh_r == 0) ? (k > 0 ? h_ueb[idx - 1] : 0.0f) : h_ueb[idx];
                float re = (sh_r == 0) ? h_ueb[idx] : (k + 1 < half ? h_ueb[idx + 1] : 0.0f);
                float rym = (y > 0) ? h_ueb[idx - half] : 0.0f;
                float ryp = (y + 1 < n) ? h_ueb[idx + half] : 0.0f;
                float rzm = (z > 0) ? h_ueb[idx - pf] : 0.0f;
                float rzp = (z + 1 < n) ? h_ueb[idx + pf] : 0.0f;
                h_fr[idx] = (6.0f * h_uer[idx] - ((rw + re) + (rym + ryp) + (rzm + rzp))) * inv_h2;

                float bw = (sh_b == 0) ? (k > 0 ? h_uer[idx - 1] : 0.0f) : h_uer[idx];
                float be = (sh_b == 0) ? h_uer[idx] : (k + 1 < half ? h_uer[idx + 1] : 0.0f);
                float bym = (y > 0) ? h_uer[idx - half] : 0.0f;
                float byp = (y + 1 < n) ? h_uer[idx + half] : 0.0f;
                float bzm = (z > 0) ? h_uer[idx - pf] : 0.0f;
                float bzp = (z + 1 < n) ? h_uer[idx + pf] : 0.0f;
                h_fb[idx] = (6.0f * h_ueb[idx] - ((bw + be) + (bym + byp) + (bzm + bzp))) * inv_h2;
            }
        }
    }

    float *d_ur, *d_ub, *d_fr, *d_fb;
    cudaMalloc(&d_ur, (size_t)sz * sizeof(float));
    cudaMalloc(&d_ub, (size_t)sz * sizeof(float));
    cudaMalloc(&d_fr, (size_t)sz * sizeof(float));
    cudaMalloc(&d_fb, (size_t)sz * sizeof(float));
    cudaMemcpy(d_fr, h_fr, (size_t)sz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fb, h_fb, (size_t)sz * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    int blocks = (sz + 255) / 256;

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    cudaMemsetAsync(d_ur, 0, (size_t)sz * sizeof(float), stream);
    cudaMemsetAsync(d_ub, 0, (size_t)sz * sizeof(float), stream);
    for (int s = 0; s < sweeps; ++s) {
        sor_color_kernel<<<blocks, 256, 0, stream>>>(d_ur, d_ub, d_fr, n, h2, omega, om1, 0);
        sor_color_kernel<<<blocks, 256, 0, stream>>>(d_ub, d_ur, d_fb, n, h2, omega, om1, 1);
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Warmup + verify u_sum
    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_ur, d_ur, (size_t)sz * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ub, d_ub, (size_t)sz * sizeof(float), cudaMemcpyDeviceToHost);
    double u_sum = 0.0;
    for (int i = 0; i < sz; ++i) u_sum += (double)h_ur[i] + (double)h_ub[i];

    // Timed 10 runs
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int r = 0; r < 10; ++r) cudaGraphLaunch(graphExec, stream);
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_total = 0.0f;
    cudaEventElapsedTime(&ms_total, ev0, ev1);
    double ms = (double)ms_total / 10.0;
    double g_eff = ((double)sweeps * (double)n * (double)n * (double)n) / (ms * 1e6);

    printf("CUDA 13.5 Optimal RB-SOR Graph (N=128^3, 200 sweeps): %.4f ms | %.2f G eff-vox-steps/s | u_sum=%.1f\n",
           ms, g_eff, u_sum);

    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_ur); cudaFree(d_ub); cudaFree(d_fr); cudaFree(d_fb);
    free(h_ur); free(h_ub); free(h_fr); free(h_fb); free(h_uer); free(h_ueb);
    return 0;
}
