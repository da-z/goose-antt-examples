// Head-to-head CUDA 13.5 + NVIDIA cuFFT baseline for Compressed Sensing MRI (512x512, 4x accel, 32 FISTA iters).
// Compares both industry-standard cuFFT (cufftExecC2C) and same-algorithm shared-memory Radix-2 FFT
// against AnTT-verified idiomatic Goose GPU (`gpu/mri_cs_gpu.goose`).

#include <cuda_runtime.h>
#include <cufft.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void make_shepp_logan(int n, float *img) {
    float inv_half = 2.0f / (float)n;
    for (int y = 0; y < n; y++) {
        float fy = (float)y * inv_half - 1.0f;
        int row = y * n;
        for (int x = 0; x < n; x++) {
            float fx = (float)x * inv_half - 1.0f;
            float v = 0.0f;
            if ((fx / 0.69f) * (fx / 0.69f) + (fy / 0.92f) * (fy / 0.92f) <= 1.0f) v += 1.0f;
            if ((fx / 0.6624f) * (fx / 0.6624f) + ((fy + 0.0184f) / 0.874f) * ((fy + 0.0184f) / 0.874f) <= 1.0f) v -= 0.55f;
            float x2 = (fx - 0.22f) * 0.9510565f + fy * 0.309017f;
            float y2 = -(fx - 0.22f) * 0.309017f + fy * 0.9510565f;
            if ((x2 / 0.11f) * (x2 / 0.11f) + (y2 / 0.31f) * (y2 / 0.31f) <= 1.0f) v -= 0.20f;
            float x3 = (fx + 0.22f) * 0.9510565f - fy * 0.309017f;
            float y3 = (fx + 0.22f) * 0.309017f + fy * 0.9510565f;
            if ((x3 / 0.16f) * (x3 / 0.16f) + (y3 / 0.41f) * (y3 / 0.41f) <= 1.0f) v -= 0.20f;
            if ((fx / 0.21f) * (fx / 0.21f) + ((fy - 0.35f) / 0.25f) * ((fy - 0.35f) / 0.25f) <= 1.0f) v += 0.25f;
            if ((fx / 0.046f) * (fx / 0.046f) + ((fy - 0.10f) / 0.046f) * ((fy - 0.10f) / 0.046f) <= 1.0f) v += 0.30f;
            if (((fx + 0.08f) / 0.046f) * ((fx + 0.08f) / 0.046f) + ((fy + 0.605f) / 0.023f) * ((fy + 0.605f) / 0.023f) <= 1.0f) v += 0.25f;
            if (((fx - 0.06f) / 0.023f) * ((fx - 0.06f) / 0.023f) + ((fy + 0.605f) / 0.046f) * ((fy + 0.605f) / 0.046f) <= 1.0f) v += 0.25f;
            img[row + x] = v < 0.0f ? 0.0f : (v > 64.0f ? 64.0f : v);
        }
    }
}

static int make_vd_mask_2d(int n, float *mask) {
    int kept = 0;
    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int y = 0; y < n; y++) {
        int dy = (y <= n / 2) ? y : (n - y);
        int row = y * n;
        for (int x = 0; x < n; x++) {
            int dx = (x <= n / 2) ? x : (n - x);
            int r2 = dx * dx + dy * dy;
            int keep = 0;
            if (r2 <= 32 * 32) {
                keep = 1;
            } else {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                uint64_t p_num = (r2 <= 128 * 128) ? 30ULL : 20ULL;
                if ((st % 100ULL) < p_num) keep = 1;
            }
            mask[row + x] = keep ? 1.0f : 0.0f;
            kept += keep;
        }
    }
    return kept;
}

static double compute_psnr(int n2, const float *gt, const float *rec) {
    double mse = 0.0;
    for (int i = 0; i < n2; i++) {
        double d = (double)gt[i] - (double)rec[i];
        mse += d * d;
    }
    mse /= (double)n2;
    return mse < 1e-12 ? 120.0 : 10.0 * log10(1.0 / mse);
}

__device__ __forceinline__ float soft_thresh(float x, float tau) {
    return x > tau ? x - tau : (x < -tau ? x + tau : 0.0f);
}

__global__ void k_fft512_transpose(
    const float *__restrict__ re_in,
    const float *__restrict__ im_in,
    const uint32_t *__restrict__ bitrev,
    const float *__restrict__ tw_re,
    const float *__restrict__ tw_im,
    int inv,
    float *__restrict__ re_out,
    float *__restrict__ im_out
) {
    __shared__ float sRe[512];
    __shared__ float sIm[512];
    uint32_t row = blockIdx.x;
    uint32_t lx = threadIdx.x;
    float sign = inv ? -1.0f : 1.0f;
    float scale = inv ? 0.001953125f : 1.0f;

    uint32_t i0 = lx, i1 = lx + 256u;
    uint32_t rbase = row * 512u;
    uint32_t b0 = bitrev[i0], b1 = bitrev[i1];
    sRe[i0] = re_in[rbase + b0]; sIm[i0] = im_in[rbase + b0];
    sRe[i1] = re_in[rbase + b1]; sIm[i1] = im_in[rbase + b1];
    __syncthreads();

    for (uint32_t s = 0; s < 9u; s++) {
        uint32_t hlen = 1u << s;
        uint32_t len = hlen << 1;
        uint32_t step = 256u >> s;
        uint32_t grp = lx >> s;
        uint32_t j = lx & (hlen - 1u);
        uint32_t a = grp * len + j;
        uint32_t b = a + hlen;
        uint32_t tw = j * step;
        float wr = tw_re[tw], wi = tw_im[tw] * sign;
        float u_re = sRe[a], u_im = sIm[a];
        float v_re = sRe[b], v_im = sIm[b];
        float tr = wr * v_re - wi * v_im;
        float ti = wr * v_im + wi * v_re;
        sRe[a] = u_re + tr; sIm[a] = u_im + ti;
        sRe[b] = u_re - tr; sIm[b] = u_im - ti;
        __syncthreads();
    }
    re_out[i0 * 512u + row] = sRe[i0] * scale;
    im_out[i0 * 512u + row] = sIm[i0] * scale;
    re_out[i1 * 512u + row] = sRe[i1] * scale;
    im_out[i1 * 512u + row] = sIm[i1] * scale;
}

__global__ void k_dc_split(const float *y_re, const float *y_im, const float *mask, float *z_re, float *z_im, int n2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    float a = mask[i];
    z_re[i] = (1.0f - a) * z_re[i] + a * y_re[i];
    z_im[i] = (1.0f - a) * z_im[i] + a * y_im[i];
}

__global__ void k_dc_cufft(const cufftComplex *y_k, const float *mask, cufftComplex *z_k, int n2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    float a = mask[i];
    z_k[i].x = (1.0f - a) * z_k[i].x + a * y_k[i].x;
    z_k[i].y = (1.0f - a) * z_k[i].y + a * y_k[i].y;
}

__global__ void k_prox_split(
    const float *grad_re, float tau, float tv_lam, float beta, uint32_t sh,
    float *x_old, float *z_re, float *z_im
) {
    uint32_t bx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= 256u || by >= 256u) return;
    uint32_t x0 = (bx * 2u + sh) & 511u, x1 = (x0 + 1u) & 511u;
    uint32_t y0 = (by * 2u + sh) & 511u, y1 = (y0 + 1u) & 511u;
    uint32_t i00 = y0 * 512u + x0, i01 = y0 * 512u + x1;
    uint32_t i10 = y1 * 512u + x0, i11 = y1 * 512u + x1;
    const float s2 = 0.70710677f;
    float a00 = grad_re[i00], a01 = grad_re[i01], a10 = grad_re[i10], a11 = grad_re[i11];
    float r0_lo = (a00 + a01) * s2, r0_hi = (a00 - a01) * s2;
    float r1_lo = (a10 + a11) * s2, r1_hi = (a10 - a11) * s2;
    float ll = (r0_lo + r1_lo) * s2, lh = soft_thresh((r0_lo - r1_lo) * s2, tau);
    float hl = soft_thresh((r0_hi + r1_hi) * s2, tau), hh = soft_thresh((r0_hi - r1_hi) * s2, tau);
    float ir0_lo = (ll + lh) * s2, ir1_lo = (ll - lh) * s2;
    float ir0_hi = (hl + hh) * s2, ir1_hi = (hl - hh) * s2;
    float b00 = (ir0_lo + ir0_hi) * s2, b01 = (ir0_lo - ir0_hi) * s2;
    float b10 = (ir1_lo + ir1_hi) * s2, b11 = (ir1_lo - ir1_hi) * s2;
    float avg = 0.25f * (b00 + b01 + b10 + b11);
    float c00 = fminf(64.0f, fmaxf(0.0f, b00 + tv_lam * (avg - b00)));
    float c01 = fminf(64.0f, fmaxf(0.0f, b01 + tv_lam * (avg - b01)));
    float c10 = fminf(64.0f, fmaxf(0.0f, b10 + tv_lam * (avg - b10)));
    float c11 = fminf(64.0f, fmaxf(0.0f, b11 + tv_lam * (avg - b11)));
    float o00 = x_old[i00], o01 = x_old[i01], o10 = x_old[i10], o11 = x_old[i11];
    x_old[i00] = c00; x_old[i01] = c01; x_old[i10] = c10; x_old[i11] = c11;
    z_re[i00] = c00 + beta * (c00 - o00); z_re[i01] = c01 + beta * (c01 - o01);
    z_re[i10] = c10 + beta * (c10 - o10); z_re[i11] = c11 + beta * (c11 - o11);
    z_im[i00] = 0.0f; z_im[i01] = 0.0f; z_im[i10] = 0.0f; z_im[i11] = 0.0f;
}

__global__ void k_prox_cufft(
    cufftComplex *z_k, float tau, float tv_lam, float beta, uint32_t sh, float *x_old
) {
    uint32_t bx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= 256u || by >= 256u) return;
    uint32_t x0 = (bx * 2u + sh) & 511u, x1 = (x0 + 1u) & 511u;
    uint32_t y0 = (by * 2u + sh) & 511u, y1 = (y0 + 1u) & 511u;
    uint32_t i00 = y0 * 512u + x0, i01 = y0 * 512u + x1;
    uint32_t i10 = y1 * 512u + x0, i11 = y1 * 512u + x1;
    const float inv_n2 = 1.0f / (512.0f * 512.0f);
    const float s2 = 0.70710677f;
    float a00 = z_k[i00].x * inv_n2, a01 = z_k[i01].x * inv_n2;
    float a10 = z_k[i10].x * inv_n2, a11 = z_k[i11].x * inv_n2;
    float r0_lo = (a00 + a01) * s2, r0_hi = (a00 - a01) * s2;
    float r1_lo = (a10 + a11) * s2, r1_hi = (a10 - a11) * s2;
    float ll = (r0_lo + r1_lo) * s2, lh = soft_thresh((r0_lo - r1_lo) * s2, tau);
    float hl = soft_thresh((r0_hi + r1_hi) * s2, tau), hh = soft_thresh((r0_hi - r1_hi) * s2, tau);
    float ir0_lo = (ll + lh) * s2, ir1_lo = (ll - lh) * s2;
    float ir0_hi = (hl + hh) * s2, ir1_hi = (hl - hh) * s2;
    float b00 = (ir0_lo + ir0_hi) * s2, b01 = (ir0_lo - ir0_hi) * s2;
    float b10 = (ir1_lo + ir1_hi) * s2, b11 = (ir1_lo - ir1_hi) * s2;
    float avg = 0.25f * (b00 + b01 + b10 + b11);
    float c00 = fminf(64.0f, fmaxf(0.0f, b00 + tv_lam * (avg - b00)));
    float c01 = fminf(64.0f, fmaxf(0.0f, b01 + tv_lam * (avg - b01)));
    float c10 = fminf(64.0f, fmaxf(0.0f, b10 + tv_lam * (avg - b10)));
    float c11 = fminf(64.0f, fmaxf(0.0f, b11 + tv_lam * (avg - b11)));
    float o00 = x_old[i00], o01 = x_old[i01], o10 = x_old[i10], o11 = x_old[i11];
    x_old[i00] = c00; x_old[i01] = c01; x_old[i10] = c10; x_old[i11] = c11;
    z_k[i00].x = c00 + beta * (c00 - o00); z_k[i00].y = 0.0f;
    z_k[i01].x = c01 + beta * (c01 - o01); z_k[i01].y = 0.0f;
    z_k[i10].x = c10 + beta * (c10 - o10); z_k[i10].y = 0.0f;
    z_k[i11].x = c11 + beta * (c11 - o11); z_k[i11].y = 0.0f;
}

__global__ void k_prox_r2c(
    float *z_r, float tau, float tv_lam, float beta, uint32_t sh, float *x_old
) {
    uint32_t bx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= 256u || by >= 256u) return;
    uint32_t x0 = (bx * 2u + sh) & 511u, x1 = (x0 + 1u) & 511u;
    uint32_t y0 = (by * 2u + sh) & 511u, y1 = (y0 + 1u) & 511u;
    uint32_t i00 = y0 * 512u + x0, i01 = y0 * 512u + x1;
    uint32_t i10 = y1 * 512u + x0, i11 = y1 * 512u + x1;
    const float inv_n2 = 1.0f / (512.0f * 512.0f);
    const float s2 = 0.70710675f;
    float a00 = z_r[i00] * inv_n2, a01 = z_r[i01] * inv_n2;
    float a10 = z_r[i10] * inv_n2, a11 = z_r[i11] * inv_n2;
    float r0_lo = (a00 + a01) * s2, r0_hi = (a00 - a01) * s2;
    float r1_lo = (a10 + a11) * s2, r1_hi = (a10 - a11) * s2;
    float ll = (r0_lo + r1_lo) * s2, lh = soft_thresh((r0_lo - r1_lo) * s2, tau);
    float hl = soft_thresh((r0_hi + r1_hi) * s2, tau), hh = soft_thresh((r0_hi - r1_hi) * s2, tau);
    float ir0_lo = (ll + lh) * s2, ir1_lo = (ll - lh) * s2;
    float ir0_hi = (hl + hh) * s2, ir1_hi = (hl - hh) * s2;
    float b00 = (ir0_lo + ir0_hi) * s2, b01 = (ir0_lo - ir0_hi) * s2;
    float b10 = (ir1_lo + ir1_hi) * s2, b11 = (ir1_lo - ir1_hi) * s2;
    float avg = 0.25f * (b00 + b01 + b10 + b11);
    float c00 = fminf(64.0f, fmaxf(0.0f, b00 + tv_lam * (avg - b00)));
    float c01 = fminf(64.0f, fmaxf(0.0f, b01 + tv_lam * (avg - b01)));
    float c10 = fminf(64.0f, fmaxf(0.0f, b10 + tv_lam * (avg - b10)));
    float c11 = fminf(64.0f, fmaxf(0.0f, b11 + tv_lam * (avg - b11)));
    float o00 = x_old[i00], o01 = x_old[i01], o10 = x_old[i10], o11 = x_old[i11];
    x_old[i00] = c00; x_old[i01] = c01; x_old[i10] = c10; x_old[i11] = c11;
    z_r[i00] = c00 + beta * (c00 - o00); z_r[i01] = c01 + beta * (c01 - o01);
    z_r[i10] = c10 + beta * (c10 - o10); z_r[i11] = c11 + beta * (c11 - o11);
}

int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA GPU: %s\n", prop.name);

    const int n = 512, n2 = n * n, n_iters = 32, n_reps = 20;
    float *h_gt = (float *)calloc(n2, sizeof(float));
    float *h_mask = (float *)calloc(n2, sizeof(float));
    float *h_zeros = (float *)calloc(n2, sizeof(float));
    float *h_rec = (float *)calloc(n2, sizeof(float));
    make_shepp_logan(n, h_gt);
    int kept = make_vd_mask_2d(n, h_mask);

    uint32_t h_br[512];
    float h_twr[256], h_twi[256];
    for (int i = 0; i < 512; i++) {
        uint32_t r = 0, v = (uint32_t)i;
        for (int b = 0; b < 9; b++) { r = (r << 1) | (v & 1u); v >>= 1; }
        h_br[i] = r;
    }
    for (int k = 0; k < 256; k++) {
        double ang = -6.28318530717958647692 * (double)k / 512.0;
        h_twr[k] = (float)cos(ang);
        h_twi[k] = (float)sin(ang);
    }

    float betas[32];
    double tk = 1.0;
    for (int it = 0; it < n_iters; it++) {
        double tk_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
        betas[it] = (float)((tk - 1.0) / tk_next);
        tk = tk_next;
    }

    float *d_mask, *d_yre, *d_yim, *d_zre, *d_zim, *d_tre, *d_tim, *d_xold, *d_twr, *d_twi;
    uint32_t *d_br;
    cudaMalloc(&d_mask, n2 * 4); cudaMemcpy(d_mask, h_mask, n2 * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_br, 512 * 4); cudaMemcpy(d_br, h_br, 512 * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_twr, 256 * 4); cudaMemcpy(d_twr, h_twr, 256 * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_twi, 256 * 4); cudaMemcpy(d_twi, h_twi, 256 * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_yre, n2 * 4); cudaMalloc(&d_yim, n2 * 4);
    cudaMalloc(&d_zre, n2 * 4); cudaMalloc(&d_zim, n2 * 4);
    cudaMalloc(&d_tre, n2 * 4); cudaMalloc(&d_tim, n2 * 4);
    cudaMalloc(&d_xold, n2 * 4);

    // Synthesize k-space and zero-filled image
    cudaMemcpy(d_zre, h_gt, n2 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_zim, h_zeros, n2 * 4, cudaMemcpyHostToDevice);
    k_fft512_transpose<<<512, 256>>>(d_zre, d_zim, d_br, d_twr, d_twi, 0, d_tre, d_tim);
    k_fft512_transpose<<<512, 256>>>(d_tre, d_tim, d_br, d_twr, d_twi, 0, d_zre, d_zim);
    float *h_yre = (float *)malloc(n2 * 4), *h_yim = (float *)malloc(n2 * 4), *h_zf = (float *)malloc(n2 * 4);
    cudaMemcpy(h_yre, d_zre, n2 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_yim, d_zim, n2 * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n2; i++) { h_yre[i] *= h_mask[i]; h_yim[i] *= h_mask[i]; }
    cudaMemcpy(d_yre, h_yre, n2 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_yim, h_yim, n2 * 4, cudaMemcpyHostToDevice);

    cudaMemcpy(d_zre, h_yre, n2 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_zim, h_yim, n2 * 4, cudaMemcpyHostToDevice);
    k_fft512_transpose<<<512, 256>>>(d_zre, d_zim, d_br, d_twr, d_twi, 1, d_tre, d_tim);
    k_fft512_transpose<<<512, 256>>>(d_tre, d_tim, d_br, d_twr, d_twi, 1, d_zre, d_zim);
    cudaMemcpy(h_zf, d_zre, n2 * 4, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n2; i++) h_zf[i] = h_zf[i] < 0.0f ? 0.0f : (h_zf[i] > 64.0f ? 64.0f : h_zf[i]);
    double psnr_zf = compute_psnr(n2, h_gt, h_zf);

    // 1. Same-algorithm CUDA SMEM Radix-2 FFT
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double sum_ms = 0.0;
    dim3 g_prox(16, 16), b_prox(16, 16);
    for (int rep = 0; rep < n_reps + 2; rep++) {
        cudaMemcpy(d_xold, h_zf, n2 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_zre, h_zf, n2 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_zim, h_zeros, n2 * 4, cudaMemcpyHostToDevice);
        cudaEventRecord(ev0);
        for (int it = 0; it < n_iters; it++) {
            k_fft512_transpose<<<512, 256>>>(d_zre, d_zim, d_br, d_twr, d_twi, 0, d_tre, d_tim);
            k_fft512_transpose<<<512, 256>>>(d_tre, d_tim, d_br, d_twr, d_twi, 0, d_zre, d_zim);
            k_dc_split<<<1024, 256>>>(d_yre, d_yim, d_mask, d_zre, d_zim, n2);
            k_fft512_transpose<<<512, 256>>>(d_zre, d_zim, d_br, d_twr, d_twi, 1, d_tre, d_tim);
            k_fft512_transpose<<<512, 256>>>(d_tre, d_tim, d_br, d_twr, d_twi, 1, d_zre, d_zim);
            k_prox_split<<<g_prox, b_prox>>>(d_zre, 0.008f, 0.12f, betas[it], (uint32_t)(it & 1), d_xold, d_zre, d_zim);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (rep >= 2) sum_ms += ms;
    }
    cudaMemcpy(h_rec, d_xold, n2 * 4, cudaMemcpyDeviceToHost);
    double avg_ms_smem = sum_ms / (double)n_reps;
    double psnr_smem = compute_psnr(n2, h_gt, h_rec);
    double sum_smem = 0.0; for (int i = 0; i < n2; i++) sum_smem += h_rec[i];
    printf("CUDA 13.5 (Radix-2 SMEM FFT)   | 512x512x%d accel=%dx | %.2f ms/slice (%.1f slices/s, %.2f G pix-iters/s) | PSNR: %.2f -> %.2f dB | sum=%.1f\n",
           n_iters, n2 / kept, avg_ms_smem, 1000.0 / avg_ms_smem, (double)(n2 * n_iters) / (avg_ms_smem * 1e6), psnr_zf, psnr_smem, sum_smem);

    // 2. Industry-standard NVIDIA cuFFT (cufftPlan2d + cufftExecC2C)
    cufftHandle plan;
    cufftPlan2d(&plan, n, n, CUFFT_C2C);
    cufftComplex *d_yc, *d_zc;
    cudaMalloc(&d_yc, n2 * sizeof(cufftComplex));
    cudaMalloc(&d_zc, n2 * sizeof(cufftComplex));
    cufftComplex *h_yc = (cufftComplex *)malloc(n2 * sizeof(cufftComplex));
    cufftComplex *h_zfc = (cufftComplex *)malloc(n2 * sizeof(cufftComplex));
    for (int i = 0; i < n2; i++) {
        h_yc[i].x = h_yre[i]; h_yc[i].y = h_yim[i];
        h_zfc[i].x = h_zf[i]; h_zfc[i].y = 0.0f;
    }
    cudaMemcpy(d_yc, h_yc, n2 * sizeof(cufftComplex), cudaMemcpyHostToDevice);

    double sum_ms_cufft = 0.0;
    for (int rep = 0; rep < n_reps + 2; rep++) {
        cudaMemcpy(d_xold, h_zf, n2 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_zc, h_zfc, n2 * sizeof(cufftComplex), cudaMemcpyHostToDevice);
        cudaEventRecord(ev0);
        for (int it = 0; it < n_iters; it++) {
            cufftExecC2C(plan, d_zc, d_zc, CUFFT_FORWARD);
            k_dc_cufft<<<1024, 256>>>(d_yc, d_mask, d_zc, n2);
            cufftExecC2C(plan, d_zc, d_zc, CUFFT_INVERSE);
            k_prox_cufft<<<g_prox, b_prox>>>(d_zc, 0.008f, 0.12f, betas[it], (uint32_t)(it & 1), d_xold);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (rep >= 2) sum_ms_cufft += ms;
    }
    cudaMemcpy(h_rec, d_xold, n2 * 4, cudaMemcpyDeviceToHost);
    double avg_ms_cufft = sum_ms_cufft / (double)n_reps;
    double psnr_cufft = compute_psnr(n2, h_gt, h_rec);
    double sum_cufft = 0.0; for (int i = 0; i < n2; i++) sum_cufft += h_rec[i];
    printf("CUDA 13.5 + NVIDIA cuFFT C2C   | 512x512x%d accel=%dx | %.2f ms/slice (%.1f slices/s, %.2f G pix-iters/s) | PSNR: %.2f -> %.2f dB | sum=%.1f\n",
           n_iters, n2 / kept, avg_ms_cufft, 1000.0 / avg_ms_cufft, (double)(n2 * n_iters) / (avg_ms_cufft * 1e6), psnr_zf, psnr_cufft, sum_cufft);

    // 3. Industry-standard NVIDIA cuFFT R2C/C2R (real-only input/output Hermitian symmetry)
    cufftHandle plan_r2c, plan_c2r;
    cufftPlan2d(&plan_r2c, n, n, CUFFT_R2C);
    cufftPlan2d(&plan_c2r, n, n, CUFFT_C2R);
    int n_half = n * (n / 2 + 1);
    float *d_zr, *d_mask_r2c;
    cufftComplex *d_yr2c, *d_zr2c;
    cudaMalloc(&d_zr, n2 * 4);
    cudaMalloc(&d_mask_r2c, n_half * 4);
    cudaMalloc(&d_yr2c, n_half * sizeof(cufftComplex));
    cudaMalloc(&d_zr2c, n_half * sizeof(cufftComplex));
    float *h_mask_r2c = (float *)malloc(n_half * 4);
    cufftComplex *h_yr2c = (cufftComplex *)malloc(n_half * sizeof(cufftComplex));
    for (int y = 0; y < n; y++) {
        for (int x = 0; x <= n / 2; x++) {
            int idx_h = y * (n / 2 + 1) + x;
            int idx_f = y * n + x;
            h_mask_r2c[idx_h] = h_mask[idx_f];
            h_yr2c[idx_h].x = h_yre[idx_f];
            h_yr2c[idx_h].y = h_yim[idx_f];
        }
    }
    cudaMemcpy(d_mask_r2c, h_mask_r2c, n_half * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_yr2c, h_yr2c, n_half * sizeof(cufftComplex), cudaMemcpyHostToDevice);

    double sum_ms_r2c = 0.0;
    int g_dc_r2c = (n_half + 255) / 256;
    for (int rep = 0; rep < n_reps + 2; rep++) {
        cudaMemcpy(d_xold, h_zf, n2 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_zr, h_zf, n2 * 4, cudaMemcpyHostToDevice);
        cudaEventRecord(ev0);
        for (int it = 0; it < n_iters; it++) {
            cufftExecR2C(plan_r2c, d_zr, d_zr2c);
            k_dc_cufft<<<g_dc_r2c, 256>>>(d_yr2c, d_mask_r2c, d_zr2c, n_half);
            cufftExecC2R(plan_c2r, d_zr2c, d_zr);
            k_prox_r2c<<<g_prox, b_prox>>>(d_zr, 0.008f, 0.12f, betas[it], (uint32_t)(it & 1), d_xold);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (rep >= 2) sum_ms_r2c += ms;
    }
    cudaMemcpy(h_rec, d_xold, n2 * 4, cudaMemcpyDeviceToHost);
    double avg_ms_r2c = sum_ms_r2c / (double)n_reps;
    double psnr_r2c = compute_psnr(n2, h_gt, h_rec);
    double sum_r2c = 0.0; for (int i = 0; i < n2; i++) sum_r2c += h_rec[i];
    printf("CUDA 13.5 + NVIDIA cuFFT R2C   | 512x512x%d accel=%dx | %.2f ms/slice (%.1f slices/s, %.2f G pix-iters/s) | PSNR: %.2f -> %.2f dB | sum=%.1f\n",
           n_iters, n2 / kept, avg_ms_r2c, 1000.0 / avg_ms_r2c, (double)(n2 * n_iters) / (avg_ms_r2c * 1e6), psnr_zf, psnr_r2c, sum_r2c);

    cufftDestroy(plan_r2c);
    cufftDestroy(plan_c2r);
    cufftDestroy(plan);
    return 0;
}
