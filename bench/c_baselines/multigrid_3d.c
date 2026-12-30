// C11 AVX-512 Optimal Red-Black SOR (omega = 2 / (1 + sin(pi / (N+1)))) baseline for 3D Poisson.
// Uses identical Split Red-Black memory layout and pre-warmed pthread barrier pool.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int tid, n_workers, n, sweeps;
    float h2, omega;
    float *u_red, *u_blk;
    const float *f_red, *f_blk;
    pthread_barrier_t *bar;
} WorkerArg;

static inline void sor_row(
    float * restrict dst,
    const float * restrict src_c,
    const float * restrict src_ym, const float * restrict src_yp,
    const float * restrict src_zm, const float * restrict src_zp,
    const float * restrict f_row,
    int half, float h2, float omega, float om1, int shift
) {
    const float inv6 = 1.0f / 6.0f;
    if (shift == 0) {
        float nb0 = src_c[0] + (src_ym[0] + src_yp[0]) + (src_zm[0] + src_zp[0]);
        dst[0] = om1 * dst[0] + omega * (nb0 + h2 * f_row[0]) * inv6;
        for (int k = 1; k < half; ++k) {
            float nb = (src_c[k - 1] + src_c[k]) + (src_ym[k] + src_yp[k]) + (src_zm[k] + src_zp[k]);
            dst[k] = om1 * dst[k] + omega * (nb + h2 * f_row[k]) * inv6;
        }
    } else {
        for (int k = 0; k < half - 1; ++k) {
            float nb = (src_c[k] + src_c[k + 1]) + (src_ym[k] + src_yp[k]) + (src_zm[k] + src_zp[k]);
            dst[k] = om1 * dst[k] + omega * (nb + h2 * f_row[k]) * inv6;
        }
        int last = half - 1;
        float nb_e = src_c[last] + (src_ym[last] + src_yp[last]) + (src_zm[last] + src_zp[last]);
        dst[last] = om1 * dst[last] + omega * (nb_e + h2 * f_row[last]) * inv6;
    }
}

static void *worker_fn(void *arg) {
    WorkerArg *a = (WorkerArg *)arg;
    const int n = a->n;
    const int half = n / 2;
    const int plane = n * half;
    const int z_per_w = n / a->n_workers;
    const int z0 = a->tid * z_per_w;
    const int z1 = z0 + z_per_w;
    const float h2 = a->h2;
    const float omega = a->omega;
    const float om1 = 1.0f - omega;
    float zero_row[64] = {0};

    pthread_barrier_wait(a->bar);
    for (int s = 0; s < a->sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            float *dst = (color == 0) ? a->u_red : a->u_blk;
            const float *src = (color == 0) ? a->u_blk : a->u_red;
            const float *fc  = (color == 0) ? a->f_red : a->f_blk;
            for (int z = z0; z < z1; ++z) {
                int z_off = z * plane;
                for (int y = 0; y < n; ++y) {
                    int r_off = z_off + y * half;
                    int shift = (y + z + color) & 1;
                    const float *ym = (y > 0) ? (src + r_off - half) : zero_row;
                    const float *yp = (y + 1 < n) ? (src + r_off + half) : zero_row;
                    const float *zm = (z > 0) ? (src + r_off - plane) : zero_row;
                    const float *zp = (z + 1 < n) ? (src + r_off + plane) : zero_row;
                    sor_row(dst + r_off, src + r_off, ym, yp, zm, zp, fc + r_off, half, h2, omega, om1, shift);
                }
            }
            pthread_barrier_wait(a->bar);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n = bench ? 128 : 32;
    const int half = n / 2;
    const int pf = n * half;
    const int sz = n * pf;
    const float h = 1.0f / (float)(n + 1);
    const float h2 = h * h;
    const float inv_h2 = 1.0f / h2;
    const double pi = 3.141592653589793;
    // Optimal Red-Black SOR relaxation parameter for 3D Dirichlet Poisson
    const float omega = (float)(2.0 / (1.0 + sin(pi / (double)(n + 1))));
    const int sweeps = 200;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n % (n_workers * 2)) == 0) n_workers *= 2;

    float *u_r = (float *)aligned_alloc(64, (size_t)sz * sizeof(float));
    float *u_b = (float *)aligned_alloc(64, (size_t)sz * sizeof(float));
    float *f_r = (float *)aligned_alloc(64, (size_t)sz * sizeof(float));
    float *f_b = (float *)aligned_alloc(64, (size_t)sz * sizeof(float));
    float *ue_r = (float *)aligned_alloc(64, (size_t)sz * sizeof(float));
    float *ue_b = (float *)aligned_alloc(64, (size_t)sz * sizeof(float));
    memset(u_r, 0, (size_t)sz * sizeof(float));
    memset(u_b, 0, (size_t)sz * sizeof(float));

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
                if (((x + y + z) & 1) == 0) ue_r[row + k] = uv; else ue_b[row + k] = uv;
            }
        }
    }

    double f_norm_sq = 0.0;
    for (int z = 0; z < n; ++z) {
        int z_off = z * pf;
        for (int y = 0; y < n; ++y) {
            int r_off = z_off + y * half;
            int sh_r = (y + z) & 1, sh_b = 1 - sh_r;
            for (int k = 0; k < half; ++k) {
                int idx = r_off + k;
                float rw = (sh_r == 0) ? (k > 0 ? ue_b[idx - 1] : 0.0f) : ue_b[idx];
                float re = (sh_r == 0) ? ue_b[idx] : (k + 1 < half ? ue_b[idx + 1] : 0.0f);
                float rym = (y > 0) ? ue_b[idx - half] : 0.0f;
                float ryp = (y + 1 < n) ? ue_b[idx + half] : 0.0f;
                float rzm = (z > 0) ? ue_b[idx - pf] : 0.0f;
                float rzp = (z + 1 < n) ? ue_b[idx + pf] : 0.0f;
                float fr = (6.0f * ue_r[idx] - ((rw + re) + (rym + ryp) + (rzm + rzp))) * inv_h2;
                f_r[idx] = fr; f_norm_sq += (double)fr * (double)fr;

                float bw = (sh_b == 0) ? (k > 0 ? ue_r[idx - 1] : 0.0f) : ue_r[idx];
                float be = (sh_b == 0) ? ue_r[idx] : (k + 1 < half ? ue_r[idx + 1] : 0.0f);
                float bym = (y > 0) ? ue_r[idx - half] : 0.0f;
                float byp = (y + 1 < n) ? ue_r[idx + half] : 0.0f;
                float bzm = (z > 0) ? ue_r[idx - pf] : 0.0f;
                float bzp = (z + 1 < n) ? ue_r[idx + pf] : 0.0f;
                float fb = (6.0f * ue_b[idx] - ((bw + be) + (bym + byp) + (bzm + bzp))) * inv_h2;
                f_b[idx] = fb; f_norm_sq += (double)fb * (double)fb;
            }
        }
    }

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)n_workers);
    pthread_t th[16];
    WorkerArg args[16];
    for (int w = 0; w < n_workers; ++w) {
        args[w] = (WorkerArg){w, n_workers, n, sweeps, h2, omega, u_r, u_b, f_r, f_b, &bar};
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    worker_fn(&args[0]);
    for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    pthread_barrier_destroy(&bar);

    double dt_s = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;

    double res_norm_sq = 0.0, max_err = 0.0, u_sum = 0.0;
    for (int z = 0; z < n; ++z) {
        int z_off = z * pf;
        for (int y = 0; y < n; ++y) {
            int r_off = z_off + y * half;
            int sh_r = (y + z) & 1, sh_b = 1 - sh_r;
            for (int k = 0; k < half; ++k) {
                int idx = r_off + k;
                float rw = (sh_r == 0) ? (k > 0 ? u_b[idx - 1] : 0.0f) : u_b[idx];
                float re = (sh_r == 0) ? u_b[idx] : (k + 1 < half ? u_b[idx + 1] : 0.0f);
                float rym = (y > 0) ? u_b[idx - half] : 0.0f;
                float ryp = (y + 1 < n) ? u_b[idx + half] : 0.0f;
                float rzm = (z > 0) ? u_b[idx - pf] : 0.0f;
                float rzp = (z + 1 < n) ? u_b[idx + pf] : 0.0f;
                float rr = f_r[idx] - (6.0f * u_r[idx] - ((rw + re) + (rym + ryp) + (rzm + rzp))) * inv_h2;
                res_norm_sq += (double)rr * (double)rr;

                float bw = (sh_b == 0) ? (k > 0 ? u_r[idx - 1] : 0.0f) : u_r[idx];
                float be = (sh_b == 0) ? u_r[idx] : (k + 1 < half ? u_r[idx + 1] : 0.0f);
                float bym = (y > 0) ? u_r[idx - half] : 0.0f;
                float byp = (y + 1 < n) ? u_r[idx + half] : 0.0f;
                float bzm = (z > 0) ? u_r[idx - pf] : 0.0f;
                float bzp = (z + 1 < n) ? u_r[idx + pf] : 0.0f;
                float rb = f_b[idx] - (6.0f * u_b[idx] - ((bw + be) + (bym + byp) + (bzm + bzp))) * inv_h2;
                res_norm_sq += (double)rb * (double)rb;

                double er = fabs((double)u_r[idx] - (double)ue_r[idx]);
                double eb = fabs((double)u_b[idx] - (double)ue_b[idx]);
                if (er > max_err) max_err = er;
                if (eb > max_err) max_err = eb;
                u_sum += (double)u_r[idx] + (double)u_b[idx];
            }
        }
    }
    double rel_res = sqrt(res_norm_sq / f_norm_sq);
    double g_eff = ((double)sweeps * (double)n * (double)n * (double)n) / (dt_s * 1e9);

    printf("multigrid_3d c_baseline | N=%d^3 sweeps=%d omega=%.4f w=%d | %.3f ms (%.3f G eff-vox-steps/s) | rel_res=%.6e max_err=%.6e u_sum=%.1f\n",
           n, sweeps, omega, n_workers, dt_s * 1000.0, g_eff, rel_res, max_err, u_sum);
    free(u_r); free(u_b); free(f_r); free(f_b); free(ue_r); free(ue_b);
    return 0;
}
