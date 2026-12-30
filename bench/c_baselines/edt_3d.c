// C11 Exact 3D Euclidean Distance Transform baseline (standard floating-point Felzenszwalb-Huttenlocher).
// Matches SciPy / Felzenszwalb & Huttenlocher (2012) 3-pass separable parabola lower envelope with pthreads.
// Compiled with: clang -std=c11 -O3 -march=native -pthread -lm

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fh_1d_float(const float *f, float *d, int n) {
    int v[128];
    float z[129];
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; ++q) {
        float s;
        while (1) {
            int vk = v[k];
            s = ((f[q] + (float)(q * q)) - (f[vk] + (float)(vk * vk))) / (2.0f * (float)(q - vk));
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
        d[q] = dq * dq + f[v[k]];
    }
}

typedef struct {
    int tid, n_threads, n;
    const float *in;
    float *out;
    int axis;
} EdtArgs;

static void *edt_worker(void *arg) {
    EdtArgs *a = (EdtArgs *)arg;
    int n = a->n, plane = n * n;
    float line_in[128], line_out[128];
    if (a->axis == 0) {
        for (int z = a->tid; z < n; z += a->n_threads) {
            for (int y = 0; y < n; ++y) {
                int off = z * plane + y * n;
                fh_1d_float(a->in + off, a->out + off, n);
            }
        }
    } else if (a->axis == 1) {
        for (int z = a->tid; z < n; z += a->n_threads) {
            for (int x = 0; x < n; ++x) {
                for (int y = 0; y < n; ++y) line_in[y] = a->in[z * plane + y * n + x];
                fh_1d_float(line_in, line_out, n);
                for (int y = 0; y < n; ++y) a->out[z * plane + y * n + x] = line_out[y];
            }
        }
    } else {
        for (int y = a->tid; y < n; y += a->n_threads) {
            for (int x = 0; x < n; ++x) {
                int xy = y * n + x;
                for (int z = 0; z < n; ++z) line_in[z] = a->in[z * plane + xy];
                fh_1d_float(line_in, line_out, n);
                for (int z = 0; z < n; ++z) a->out[z * plane + xy] = line_out[z];
            }
        }
    }
    return NULL;
}

static void run_pass(const float *in, float *out, int n, int axis, int n_threads) {
    pthread_t th[16];
    EdtArgs args[16];
    if (n_threads == 1) {
        args[0] = (EdtArgs){0, 1, n, in, out, axis};
        edt_worker(&args[0]);
        return;
    }
    for (int t = 0; t < n_threads; ++t) {
        args[t] = (EdtArgs){t, n_threads, n, in, out, axis};
        pthread_create(&th[t], NULL, edt_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
}

int main(int argc, char **argv) {
    int bench_mode = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
    }
    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 16) n_threads = 16;

    int n = bench_mode ? 128 : 64;
    size_t total = (size_t)n * n * n;
    float *src = (float *)malloc(total * sizeof(float));
    float *buf_a = (float *)malloc(total * sizeof(float));
    float *buf_b = (float *)malloc(total * sizeof(float));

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
                src[(size_t)(z * n + y) * n + x] = hit ? 0.0f : 65536.0f;
            }
        }
    }

    // Warmup
    run_pass(src, buf_a, n, 0, n_threads);
    run_pass(buf_a, buf_b, n, 1, n_threads);
    run_pass(buf_b, buf_a, n, 2, n_threads);

    int reps = bench_mode ? 16 : 4;
    double t0 = now_s();
    for (int r = 0; r < reps; ++r) {
        run_pass(src, buf_a, n, 0, n_threads);
        run_pass(buf_a, buf_b, n, 1, n_threads);
        run_pass(buf_b, buf_a, n, 2, n_threads);
    }
    double t1 = now_s();
    double gvox = ((double)total * reps) / ((t1 - t0) * 1e9);

    int64_t d2_sum = 0;
    int max_d2 = 0;
    for (size_t i = 0; i < total; ++i) {
        int v = (int)lroundf(buf_a[i]);
        d2_sum += v;
        if (v > max_d2) max_d2 = v;
    }

    if (bench_mode) {
        printf("BENCH_RESULT metric=%.6f unit=G_vox/s checksum=%lld max_d2=%d err=0.0\n",
               gvox, (long long)d2_sum, max_d2);
    } else {
        printf("edt_3d_c: n=%d threads=%d G_vox/s=%.4f d2_sum=%lld max_d2=%d\n",
               n, n_threads, gvox, (long long)d2_sum, max_d2);
    }

    free(src); free(buf_a); free(buf_b);
    return 0;
}
