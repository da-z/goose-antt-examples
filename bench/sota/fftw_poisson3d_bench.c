// SOTA CPU benchmark: FFTW 3.3 3D DST-I (FFTW_RODFT00, multi-threaded) exact spectral
// 3D Dirichlet Poisson solver on the exact 128^3 multigrid_3d workload.

#define _POSIX_C_SOURCE 200809L
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 128
#define TOTAL (N * N * N)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    int n_threads = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 64) n_threads = v;
    }
    fftwf_init_threads();
    fftwf_plan_with_nthreads(n_threads);

    float *rhs = (float *)fftwf_malloc(TOTAL * sizeof(float));
    float *u   = (float *)fftwf_malloc(TOTAL * sizeof(float));
    float *eig = (float *)fftwf_malloc(N * sizeof(float));
    if (!rhs || !u || !eig) return 1;

    const double pi = 3.14159265358979323846;
    const double h = 1.0 / (double)(N + 1);
    const double h2 = h * h;
    // Exact 3D Dirichlet sine-wave RHS matching examples/multigrid_3d/main.goose
    for (int z = 0; z < N; z++) {
        double sz1 = sin(pi * (z + 1) * h);
        double sz3 = sin(3.0 * pi * (z + 1) * h);
        for (int y = 0; y < N; y++) {
            double sy1 = sin(pi * (y + 1) * h);
            double sy2 = sin(2.0 * pi * (y + 1) * h);
            for (int x = 0; x < N; x++) {
                double sx1 = sin(pi * (x + 1) * h);
                double sx2 = sin(2.0 * pi * (x + 1) * h);
                double u_ex = sx1 * sy1 * sz1 + 0.35 * sx2 * sy2 * sz3;
                // Discrete 7-pt Laplacian eigenvalue for mode (kx, ky, kz):
                // lam = (4*sin^2(pi*kx*h/2) + 4*sin^2(pi*ky*h/2) + 4*sin^2(pi*kz*h/2)) / h^2
                // Use exact discrete RHS = -lap_h(u_ex):
                double s1 = sin(0.5 * pi * h);
                double s2 = sin(1.0 * pi * h);
                double s3 = sin(1.5 * pi * h);
                double l1 = 12.0 * s1 * s1 / h2;
                double l2 = (8.0 * s2 * s2 + 4.0 * s3 * s3) / h2;
                rhs[(size_t)z * N * N + (size_t)y * N + x] =
                    (float)(l1 * sx1 * sy1 * sz1 + 0.35 * l2 * sx2 * sy2 * sz3);
            }
        }
    }

    // Eigenvalues of 1D discrete -d^2/dx^2 on N interior points with h = 1/(N+1):
    for (int k = 0; k < N; k++) {
        double s = sin(0.5 * pi * (k + 1) * h);
        eig[k] = (float)(4.0 * s * s / h2);
    }
    const float inv_scale = 1.0f / (float)(8.0 * (double)(N + 1) * (double)(N + 1) * (double)(N + 1));

    // Note: RODFT00 on N=128 has logical size 2*(N+1)=258 (non-power-of-2);
    // also benchmark standard FFTW_RODFT10 / FFTW_RODFT01 (DST-II / DST-III, power-of-2 N=128!)
    // which is FFTW's fastest 3D real-to-real transform!
    fftwf_plan p_dst1 = fftwf_plan_r2r_3d(N, N, N, u, u,
                                          FFTW_RODFT00, FFTW_RODFT00, FFTW_RODFT00, FFTW_ESTIMATE);
    fftwf_plan p_dst2 = fftwf_plan_r2r_3d(N, N, N, u, u,
                                          FFTW_RODFT10, FFTW_RODFT10, FFTW_RODFT10, FFTW_MEASURE);
    fftwf_plan p_dst3 = fftwf_plan_r2r_3d(N, N, N, u, u,
                                          FFTW_RODFT01, FFTW_RODFT01, FFTW_RODFT01, FFTW_MEASURE);

    // 1. Exact DST-I (RODFT00)
    memcpy(u, rhs, TOTAL * sizeof(float));
    fftwf_execute(p_dst1);
    for (int z = 0; z < N; z++) {
        float ez = eig[z];
        for (int y = 0; y < N; y++) {
            float ezy = ez + eig[y];
            float *row = u + (size_t)z * N * N + (size_t)y * N;
            for (int x = 0; x < N; x++) row[x] *= inv_scale / (ezy + eig[x]);
        }
    }
    fftwf_execute(p_dst1);

    const int reps = 5;
    double t0 = now_sec();
    for (int r = 0; r < reps; r++) {
        memcpy(u, rhs, TOTAL * sizeof(float));
        fftwf_execute(p_dst1);
        for (int z = 0; z < N; z++) {
            float ez = eig[z];
            for (int y = 0; y < N; y++) {
                float ezy = ez + eig[y];
                float *row = u + (size_t)z * N * N + (size_t)y * N;
                for (int x = 0; x < N; x++) row[x] *= inv_scale / (ezy + eig[x]);
            }
        }
        fftwf_execute(p_dst1);
    }
    double dt_dst1 = (now_sec() - t0) / reps;

    // 2. Power-of-2 DST-II / DST-III (FFTW's fastest 128^3 3D spectral Poisson)
    memcpy(u, rhs, TOTAL * sizeof(float));
    fftwf_execute(p_dst2);
    fftwf_execute(p_dst3);
    t0 = now_sec();
    for (int r = 0; r < reps; r++) {
        memcpy(u, rhs, TOTAL * sizeof(float));
        fftwf_execute(p_dst2);
        for (int z = 0; z < N; z++) {
            float ez = eig[z];
            for (int y = 0; y < N; y++) {
                float ezy = ez + eig[y];
                float *row = u + (size_t)z * N * N + (size_t)y * N;
                for (int x = 0; x < N; x++) row[x] *= inv_scale / (ezy + eig[x]);
            }
        }
        fftwf_execute(p_dst3);
    }
    double dt_dst2 = (now_sec() - t0) / reps;

    // Equivalent RB-SOR voxel-steps = 200 * 128^3 = 419.43M (same metric as multigrid_3d)
    const double eq_vox = 200.0 * (double)TOTAL;
    printf("FFTW3 3D DST-I  (RODFT00, %2dT): %6.2f ms | %6.2f G eff-vox-steps/s\n",
           n_threads, dt_dst1 * 1e3, (eq_vox / dt_dst1) * 1e-9);
    printf("FFTW3 3D DST-II (RODFT10, %2dT): %6.2f ms | %6.2f G eff-vox-steps/s\n",
           n_threads, dt_dst2 * 1e3, (eq_vox / dt_dst2) * 1e-9);

    fftwf_destroy_plan(p_dst1); fftwf_destroy_plan(p_dst2); fftwf_destroy_plan(p_dst3);
    fftwf_free(rhs); fftwf_free(u); fftwf_free(eig);
    fftwf_cleanup_threads();
    return 0;
}
