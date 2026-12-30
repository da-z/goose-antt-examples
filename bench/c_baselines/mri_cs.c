// Pre-warmed persistent-barrier AVX-512 C11 baseline for Compressed Sensing MRI (FISTA + 2D Haar + TV).
// Exact algorithmic & checksum parity with `examples/mri_cs/main.goose`.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static inline float clamp_mag(float x) {
    return x < 0.0f ? 0.0f : (x > 64.0f ? 64.0f : x);
}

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
            img[row + x] = clamp_mag(v);
        }
    }
}

static int make_vd_mask(int n, float *mask) {
    int kept = 0;
    int center = n / 16;
    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int y = 0; y < n; y++) {
        int dist = (y <= n / 2) ? y : (n - y);
        int keep = 0;
        if (dist < center) {
            keep = 1;
        } else {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            uint64_t p_num = (dist < n / 4) ? 20ULL : 11ULL;
            if ((st % 100ULL) < p_num) keep = 1;
        }
        float mv = keep ? 1.0f : 0.0f;
        kept += keep;
        int row = y * n;
        for (int x = 0; x < n; x++) mask[row + x] = mv;
    }
    return kept;
}

static void init_fft_tables(int n, int *bitrev, float *tw_re, float *tw_im) {
    int logn = 0, t = n;
    while (t > 1) { t >>= 1; logn++; }
    for (int i = 0; i < n; i++) {
        int r = 0, v = i;
        for (int b = 0; b < logn; b++) { r = (r << 1) | (v & 1); v >>= 1; }
        bitrev[i] = r;
    }
    double pi2 = 6.28318530717958647692;
    for (int k = 0; k < n / 2; k++) {
        double ang = -pi2 * (double)k / (double)n;
        tw_re[k] = (float)cos(ang);
        tw_im[k] = (float)sin(ang);
    }
}

static void fft_rows(
    float *__restrict__ re_out, float *__restrict__ im_out,
    const float *__restrict__ re_in, const float *__restrict__ im_in,
    const int *__restrict__ bitrev, const float *__restrict__ tw_re, const float *__restrict__ tw_im,
    int n, int r0, int r1, int inv, float scale
) {
    float sign = inv ? -1.0f : 1.0f;
    int half = n / 2;
    for (int r = r0; r < r1; r++) {
        int off = r * n;
        float *rr = re_out + off;
        float *ri = im_out + off;
        const float *sr = re_in + off;
        const float *si = im_in + off;
        for (int i = 0; i < n; i++) {
            int br = bitrev[i];
            rr[i] = sr[br];
            ri[i] = si[br];
        }
        for (int len = 2; len <= n; len <<= 1) {
            int hlen = len >> 1;
            int step = half / hlen;
            for (int base = 0; base < n; base += len) {
                float *lor = rr + base, *loi = ri + base;
                float *hir = lor + hlen, *hii = loi + hlen;
                for (int j = 0; j < hlen; j++) {
                    int tw_idx = j * step;
                    float wr = tw_re[tw_idx];
                    float wi = tw_im[tw_idx] * sign;
                    float ur = lor[j], ui = loi[j];
                    float vr = hir[j], vi = hii[j];
                    float tr = wr * vr - wi * vi;
                    float ti = wr * vi + wi * vr;
                    lor[j] = ur + tr; loi[j] = ui + ti;
                    hir[j] = ur - tr; hii[j] = ui - ti;
                }
            }
        }
        if (scale != 1.0f) {
            for (int i = 0; i < n; i++) { rr[i] *= scale; ri[i] *= scale; }
        }
    }
}

static void transpose_rows(
    float *__restrict__ re_out, float *__restrict__ im_out,
    const float *__restrict__ re_in, const float *__restrict__ im_in,
    int n, int r0, int r1
) {
    for (int y = r0; y < r1; y++) {
        float *orr = re_out + y * n;
        float *ori = im_out + y * n;
        for (int x = 0; x < n; x++) {
            int s = x * n + y;
            orr[x] = re_in[s];
            ori[x] = im_in[s];
        }
    }
}

typedef struct {
    int n, n_iters, n_workers;
    float *z_re, *z_im, *tmp_re, *tmp_im, *y_re, *y_im, *mask, *x_old, *x_new;
    const int *bitrev;
    const float *tw_re, *tw_im;
    pthread_barrier_t bar;
    volatile int stop;
    float tau, tv_lam;
} Shared;

typedef struct { Shared *sh; int w; } WorkerArg;

static void run_worker_iters(Shared *sh, int w) {
    int n = sh->n, n2 = n * n;
    int r0 = (w * n) / sh->n_workers;
    int r1 = ((w + 1) * n) / sh->n_workers;
    int i0 = r0 * n, i1 = r1 * n;
    const float inv_s2 = 0.70710677f;
    double tk = 1.0;

    for (int it = 0; it < sh->n_iters; it++) {
        float fwd_s = 0.5f / (float)n;
        float inv_s = 2.0f / (float)n;
        // 1. Forward 2D FFT
        fft_rows(sh->tmp_re, sh->tmp_im, sh->z_re, sh->z_im, sh->bitrev, sh->tw_re, sh->tw_im, n, r0, r1, 0, fwd_s);
        pthread_barrier_wait(&sh->bar);
        transpose_rows(sh->z_re, sh->z_im, sh->tmp_re, sh->tmp_im, n, r0, r1);
        pthread_barrier_wait(&sh->bar);
        fft_rows(sh->tmp_re, sh->tmp_im, sh->z_re, sh->z_im, sh->bitrev, sh->tw_re, sh->tw_im, n, r0, r1, 0, 1.0f);
        pthread_barrier_wait(&sh->bar);
        transpose_rows(sh->z_re, sh->z_im, sh->tmp_re, sh->tmp_im, n, r0, r1);
        pthread_barrier_wait(&sh->bar);

        // 2. K-space DC projection
        for (int i = i0; i < i1; i++) {
            float a = sh->mask[i];
            sh->z_re[i] = (1.0f - a) * sh->z_re[i] + a * sh->y_re[i];
            sh->z_im[i] = (1.0f - a) * sh->z_im[i] + a * sh->y_im[i];
        }
        pthread_barrier_wait(&sh->bar);

        // 3. Inverse 2D FFT
        fft_rows(sh->tmp_re, sh->tmp_im, sh->z_re, sh->z_im, sh->bitrev, sh->tw_re, sh->tw_im, n, r0, r1, 1, inv_s);
        pthread_barrier_wait(&sh->bar);
        transpose_rows(sh->z_re, sh->z_im, sh->tmp_re, sh->tmp_im, n, r0, r1);
        pthread_barrier_wait(&sh->bar);
        fft_rows(sh->tmp_re, sh->tmp_im, sh->z_re, sh->z_im, sh->bitrev, sh->tw_re, sh->tw_im, n, r0, r1, 1, 1.0f);
        pthread_barrier_wait(&sh->bar);
        transpose_rows(sh->z_re, sh->z_im, sh->tmp_re, sh->tmp_im, n, r0, r1);
        pthread_barrier_wait(&sh->bar);

        // 4. Proximal 2D Haar + TV + Clamp + FISTA Nesterov momentum
        double tk_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
        float beta = (float)((tk - 1.0) / tk_next);
        tk = tk_next;
        float tau = sh->tau, tv_lam = sh->tv_lam;

        for (int y = r0; y + 1 < r1; y += 2) {
            const float *g0 = sh->z_re + y * n, *g1 = g0 + n;
            const float *o0 = sh->x_old + y * n, *o1 = o0 + n;
            float *xn0 = sh->x_new + y * n, *xn1 = xn0 + n;
            float *zo0 = sh->tmp_re + y * n, *zo1 = zo0 + n;
            for (int x0 = 0; x0 + 1 < n; x0 += 2) {
                int x1 = x0 + 1;
                float a00 = g0[x0], a01 = g0[x1], a10 = g1[x0], a11 = g1[x1];
                float r0_lo = (a00 + a01) * inv_s2, r0_hi = (a00 - a01) * inv_s2;
                float r1_lo = (a10 + a11) * inv_s2, r1_hi = (a10 - a11) * inv_s2;
                float ll = (r0_lo + r1_lo) * inv_s2, lh = (r0_lo - r1_lo) * inv_s2;
                float hl = (r0_hi + r1_hi) * inv_s2, hh = (r0_hi - r1_hi) * inv_s2;
                float lh_s = lh > tau ? lh - tau : (lh < -tau ? lh + tau : 0.0f);
                float hl_s = hl > tau ? hl - tau : (hl < -tau ? hl + tau : 0.0f);
                float hh_s = hh > tau ? hh - tau : (hh < -tau ? hh + tau : 0.0f);
                float ir0_lo = (ll + lh_s) * inv_s2, ir1_lo = (ll - lh_s) * inv_s2;
                float ir0_hi = (hl_s + hh_s) * inv_s2, ir1_hi = (hl_s - hh_s) * inv_s2;
                float b00 = (ir0_lo + ir0_hi) * inv_s2, b01 = (ir0_lo - ir0_hi) * inv_s2;
                float b10 = (ir1_lo + ir1_hi) * inv_s2, b11 = (ir1_lo - ir1_hi) * inv_s2;
                float avg = 0.25f * (b00 + b01 + b10 + b11);
                float c00 = clamp_mag(b00 + tv_lam * (avg - b00));
                float c01 = clamp_mag(b01 + tv_lam * (avg - b01));
                float c10 = clamp_mag(b10 + tv_lam * (avg - b10));
                float c11 = clamp_mag(b11 + tv_lam * (avg - b11));
                xn0[x0] = c00; xn0[x1] = c01; xn1[x0] = c10; xn1[x1] = c11;
                zo0[x0] = c00 + beta * (c00 - o0[x0]);
                zo0[x1] = c01 + beta * (c01 - o0[x1]);
                zo1[x0] = c10 + beta * (c10 - o1[x0]);
                zo1[x1] = c11 + beta * (c11 - o1[x1]);
            }
        }
        pthread_barrier_wait(&sh->bar);
        for (int i = i0; i < i1; i++) {
            sh->x_old[i] = sh->x_new[i];
            sh->z_re[i] = sh->tmp_re[i];
            sh->z_im[i] = 0.0f;
        }
        pthread_barrier_wait(&sh->bar);
    }
    (void)n2;
}

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Shared *sh = wa->sh;
    pthread_barrier_wait(&sh->bar);
    if (!sh->stop) run_worker_iters(sh, wa->w);
    pthread_barrier_wait(&sh->bar);
    return NULL;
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

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; i++) if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    int n = is_bench ? 512 : 128;
    int n_iters = is_bench ? 32 : 16;
    int n2 = n * n;

    int hw = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) hw = atoi(env);
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n / 2) % (n_workers * 2) == 0) n_workers *= 2;

    float *gt = (float *)calloc(n2, 4);
    float *mask = (float *)calloc(n2, 4);
    int *bitrev = (int *)calloc(n, sizeof(int));
    float *tw_re = (float *)calloc(n / 2, 4);
    float *tw_im = (float *)calloc(n / 2, 4);
    make_shepp_logan(n, gt);
    int kept = make_vd_mask(n, mask);
    init_fft_tables(n, bitrev, tw_re, tw_im);

    float *y_re = (float *)calloc(n2, 4), *y_im = (float *)calloc(n2, 4);
    float *tmp_re = (float *)calloc(n2, 4), *tmp_im = (float *)calloc(n2, 4);
    float *z_re = (float *)calloc(n2, 4), *z_im = (float *)calloc(n2, 4);
    float *x_old = (float *)calloc(n2, 4), *x_new = (float *)calloc(n2, 4);

    memcpy(y_re, gt, n2 * 4);
    fft_rows(tmp_re, tmp_im, y_re, y_im, bitrev, tw_re, tw_im, n, 0, n, 0, 0.5f / (float)n);
    transpose_rows(y_re, y_im, tmp_re, tmp_im, n, 0, n);
    fft_rows(tmp_re, tmp_im, y_re, y_im, bitrev, tw_re, tw_im, n, 0, n, 0, 1.0f);
    transpose_rows(y_re, y_im, tmp_re, tmp_im, n, 0, n);
    for (int i = 0; i < n2; i++) { y_re[i] *= mask[i]; y_im[i] *= mask[i]; }

    memcpy(z_re, y_re, n2 * 4); memcpy(z_im, y_im, n2 * 4);
    fft_rows(tmp_re, tmp_im, z_re, z_im, bitrev, tw_re, tw_im, n, 0, n, 1, 2.0f / (float)n);
    transpose_rows(z_re, z_im, tmp_re, tmp_im, n, 0, n);
    fft_rows(tmp_re, tmp_im, z_re, z_im, bitrev, tw_re, tw_im, n, 0, n, 1, 1.0f);
    transpose_rows(z_re, z_im, tmp_re, tmp_im, n, 0, n);
    for (int i = 0; i < n2; i++) {
        float v = clamp_mag(z_re[i]);
        x_old[i] = v; z_re[i] = v; z_im[i] = 0.0f;
    }
    double psnr_zf = compute_psnr(n2, gt, x_old);

    Shared sh = {
        .n = n, .n_iters = n_iters, .n_workers = n_workers,
        .z_re = z_re, .z_im = z_im, .tmp_re = tmp_re, .tmp_im = tmp_im,
        .y_re = y_re, .y_im = y_im, .mask = mask, .x_old = x_old, .x_new = x_new,
        .bitrev = bitrev, .tw_re = tw_re, .tw_im = tw_im,
        .stop = 0, .tau = 0.008f, .tv_lam = 0.12f
    };
    pthread_barrier_init(&sh.bar, NULL, (unsigned)n_workers);
    pthread_t threads[16];
    WorkerArg args[16];
    for (int w = 1; w < n_workers; w++) {
        args[w].sh = &sh; args[w].w = w;
        pthread_create(&threads[w], NULL, worker_fn, &args[w]);
    }

    // Pre-warmed barrier release before timing
    pthread_barrier_wait(&sh.bar);
    double t0 = now_ns();
    run_worker_iters(&sh, 0);
    pthread_barrier_wait(&sh.bar);
    double dt_ns = now_ns() - t0;

    for (int w = 1; w < n_workers; w++) pthread_join(threads[w], NULL);
    pthread_barrier_destroy(&sh.bar);

    double psnr_fista = compute_psnr(n2, gt, x_old);
    double sum_rec = 0.0;
    for (int i = 0; i < n2; i++) sum_rec += x_old[i];

    double ms = dt_ns / 1e6;
    double mpix_s = ((double)(n2 * n_iters)) / (dt_ns / 1e3);
    printf("mri_cs ok | %dx%d iters=%d accel=%dx w=%d | %.2f ms (%.1f M pix-iters/s) | PSNR: %.2f -> %.2f dB | sum=%.1f\n",
           n, n, n_iters, n / kept, n_workers, ms, mpix_s, psnr_zf, psnr_fista, sum_rec);
    return 0;
}
