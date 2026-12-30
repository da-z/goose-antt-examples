// CUDA 13.5 Exact 3D Euclidean Distance Transform baseline (standard floating-point Felzenszwalb-Huttenlocher).
// 3-pass separable GPU EDT (1 thread per scanline, 16,384 scanlines per pass) with standard float divisions.
// Compiled with: nvcc -O3 -arch=native gpu/edt_3d_cuda.cu -o /tmp/goose-antt/edt_cuda

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __forceinline__ void fh_1d_dev(const float *f, float *d, int stride, int n) {
    int v[128];
    float z[129];
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; ++q) {
        float fq = f[q * stride];
        float s;
        while (true) {
            int vk = v[k];
            s = ((fq + (float)(q * q)) - (f[vk * stride] + (float)(vk * vk))) / (2.0f * (float)(q - vk));
            if (s <= z[k]) {
                k--;
                if (k < 0) { k = 0; break; }
            } else {
                break;
            }
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < (float)q) k++;
        float dq = (float)(q - v[k]);
        d[q * stride] = dq * dq + f[v[k] * stride];
    }
}

__global__ void edt_pass_x_cuda(const float *in, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;
    int off = idx * n;
    fh_1d_dev(in + off, out + off, 1, n);
}

__global__ void edt_pass_y_cuda(const float *in, float *out, int n) {
    int z = blockIdx.x;
    int x = threadIdx.x;
    int base = z * n * n + x;
    fh_1d_dev(in + base, out + base, n, n);
}

__global__ void edt_pass_z_cuda(const float *in, float *out, int n) {
    int y = blockIdx.x;
    int x = threadIdx.x;
    int base = y * n + x;
    fh_1d_dev(in + base, out + base, n * n, n);
}

int main(void) {
    const int n = 128;
    const size_t total = (size_t)n * n * n;
    float *h_src = (float *)malloc(total * sizeof(float));
    float *h_out = (float *)malloc(total * sizeof(float));

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    int cx[24], cy[24], cz[24], cr2[24];
    for (int s = 0; s < 24; ++s) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        cx[s] = (int)((rng >> 33) & 0xFFFFULL) % n;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        cy[s] = (int)((rng >> 33) & 0xFFFFULL) % n;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        cz[s] = (int)((rng >> 33) & 0xFFFFULL) % n;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int rad = (n / 16) + ((int)((rng >> 33) & 0xFFFFULL) % (n / 16 + 1));
        cr2[s] = rad * rad;
    }
    for (int z = 0; z < n; ++z) {
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                int hit = 0;
                for (int s = 0; s < 24; ++s) {
                    int dx = x - cx[s], dy = y - cy[s], dz = z - cz[s];
                    if (dx * dx + dy * dy + dz * dz <= cr2[s]) { hit = 1; break; }
                }
                h_src[(size_t)(z * n + y) * n + x] = hit ? 0.0f : 65536.0f;
            }
        }
    }

    float *d_src, *d_a, *d_b;
    cudaMalloc(&d_src, total * sizeof(float));
    cudaMalloc(&d_a, total * sizeof(float));
    cudaMalloc(&d_b, total * sizeof(float));
    cudaMemcpy(d_src, h_src, total * sizeof(float), cudaMemcpyHostToDevice);

    for (int w = 0; w < 5; ++w) {
        edt_pass_x_cuda<<<128, 128>>>(d_src, d_a, n);
        edt_pass_y_cuda<<<128, 128>>>(d_a, d_b, n);
        edt_pass_z_cuda<<<128, 128>>>(d_b, d_a, n);
    }
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    const int n_runs = 50;
    cudaEventRecord(ev0);
    for (int r = 0; r < n_runs; ++r) {
        edt_pass_x_cuda<<<128, 128>>>(d_src, d_a, n);
        edt_pass_y_cuda<<<128, 128>>>(d_a, d_b, n);
        edt_pass_z_cuda<<<128, 128>>>(d_b, d_a, n);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, ev0, ev1);
    double avg_ms = (double)total_ms / n_runs;
    double gvox = (double)total / (avg_ms * 1e6);

    cudaMemcpy(h_out, d_a, total * sizeof(float), cudaMemcpyDeviceToHost);
    int64_t d2_sum = 0;
    int max_d2 = 0;
    for (size_t i = 0; i < total; ++i) {
        int v = (int)lroundf(h_out[i]);
        d2_sum += v;
        if (v > max_d2) max_d2 = v;
    }

    printf("CUDA 13.5 Exact 3D EDT (128^3): %.4f ms/vol | %.2f G vox/s | d2_sum=%lld | max_d2=%d\n",
           avg_ms, gvox, (long long)d2_sum, max_d2);

    cudaFree(d_src); cudaFree(d_a); cudaFree(d_b);
    free(h_src); free(h_out);
    return 0;
}
