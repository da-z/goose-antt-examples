// Portable C11 + AVX-512/native baseline for examples/ct_recon.
// Mirrors examples/ct_recon/main.goose: 128^3 3D Cone-Beam CT FDK back-projection
// from 128 ramp-filtered projections with 4-Z-slice blocking + 2-proj Montgomery inversion.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DET_U 128
#define DET_V 128
#define DET_STRIDE 16513

static double ellipsoid_chord(
    double sx, double sy, double sz,
    double dx, double dy, double dz,
    double cx, double cy, double cz,
    double rx, double ry, double rz
) {
    double ox = (sx - cx) / rx, oy = (sy - cy) / ry, oz = (sz - cz) / rz;
    double vx = dx / rx, vy = dy / ry, vz = dz / rz;
    double a = vx * vx + vy * vy + vz * vz;
    double b = ox * vx + oy * vy + oz * vz;
    double c = ox * ox + oy * oy + oz * oz - 1.0;
    double disc = b * b - a * c;
    return disc <= 0.0 ? 0.0 : 2.0 * sqrt(disc) / a;
}

static void generate_filtered_sinogram(
    float *sino, const float *cos_t, const float *sin_t,
    int64_t n_proj, double d_so, double d_sd, double det_scale
) {
    double half_u = (DET_U - 1) * 0.5;
    double half_v = (DET_V - 1) * 0.5;
    double row_raw[DET_U];
    double ramp[DET_U];
    const double pi = 3.14159265358979323846;
    memset(ramp, 0, sizeof(ramp));
    ramp[0] = 0.25;
    for (int k = 1; k < DET_U; k++) {
        if (k & 1) ramp[k] = -1.0 / (pi * pi * (double)k * (double)k);
    }

    for (int64_t p = 0; p < n_proj; p++) {
        double ct = cos_t[p], st = sin_t[p];
        double sx = -d_so * ct, sy = -d_so * st, sz = 0.0;
        int64_t base_p = p * DET_STRIDE;
        for (int iv = 0; iv < DET_V; iv++) {
            double v_phys = ((double)iv - half_v) / det_scale;
            for (int iu = 0; iu < DET_U; iu++) {
                double u_phys = ((double)iu - half_u) / det_scale;
                double rx = d_sd * ct - u_phys * st;
                double ry = d_sd * st + u_phys * ct;
                double rz = v_phys;
                double inv_len = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
                double dx = rx * inv_len, dy = ry * inv_len, dz = rz * inv_len;
                double line = 1.0 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, 0.0, 0.0, 0.0, 0.75, 0.60, 0.80);
                line += 1.2 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, 0.0, -0.35, 0.0, 0.14, 0.14, 0.75);
                line -= 0.7 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, -0.28, 0.05, 0.0, 0.22, 0.30, 0.55);
                line += 0.8 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, 0.22, 0.12, 0.10, 0.12, 0.12, 0.12);
                row_raw[iu] = line * (d_sd * inv_len);
            }
            int64_t row_off = base_p + iv * DET_U;
            for (int iu = 0; iu < DET_U; iu++) {
                double acc = row_raw[iu] * ramp[0];
                for (int k = 1; k < DET_U; k++) {
                    double h = ramp[k];
                    if (h != 0.0) {
                        if (iu - k >= 0) acc += row_raw[iu - k] * h;
                        if (iu + k < DET_U) acc += row_raw[iu + k] * h;
                    }
                }
                sino[row_off + iu] = (float)(acc * (2.0 * pi / (double)n_proj));
            }
        }
    }
}

static inline float fdk_bilerp(float p00, float p10, float p01, float p11, float fx, float fy) {
    float top = p00 * (1.0f - fx) + p10 * fx;
    float bot = p01 * (1.0f - fx) + p11 * fx;
    return top * (1.0f - fy) + bot * fy;
}

typedef struct {
    float *vol;
    const float *sino;
    const float *cos_t;
    const float *sin_t;
    int64_t n_vox, n_proj, z0_idx, z1_idx;
    float d_so, d_sd_scale;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    float *restrict vol = wa->vol;
    const float *restrict sino = wa->sino;
    const float *restrict cos_t = wa->cos_t;
    const float *restrict sin_t = wa->sin_t;
    int64_t n_vox = wa->n_vox, n_proj = wa->n_proj;
    int64_t plane = n_vox * n_vox;
    float step = 2.0f / (float)n_vox;
    float start = -1.0f + 0.5f * step;
    float center_u = (DET_U - 1) * 0.5f;
    float center_v = (DET_V - 1) * 0.5f;
    float d_so = wa->d_so, d_sd_scale = wa->d_sd_scale;
    const float max_u = 126.999f, max_v = 126.999f;

    for (int64_t iz = wa->z0_idx; iz + 3 < wa->z1_idx; iz += 4) {
        float z0 = start + (float)iz * step;
        float *restrict s0 = vol + iz * plane;
        float *restrict s1 = vol + (iz + 1) * plane;
        float *restrict s2 = vol + (iz + 2) * plane;
        float *restrict s3 = vol + (iz + 3) * plane;
        for (int64_t iy = 0; iy < n_vox; iy++) {
            float y = start + (float)iy * step;
            int64_t row = iy * n_vox;
            for (int64_t ix = 0; ix + 16 <= n_vox; ix += 16) {
                float x0 = start + (float)ix * step;
                float r0[16] = {0}, r1[16] = {0}, r2[16] = {0}, r3[16] = {0};
                for (int64_t p = 0; p + 1 < n_proj; p += 2) {
                    const float *restrict pa = sino + p * DET_STRIDE;
                    const float *restrict pb = sino + (p + 1) * DET_STRIDE;
                    float ca = cos_t[p], sa = sin_t[p];
                    float cb = cos_t[p + 1], sb = sin_t[p + 1];
                    for (int l = 0; l < 16; l++) {
                        float x = x0 + (float)l * step;
                        float wa_d = d_so + x * ca + y * sa;
                        float wb_d = d_so + x * cb + y * sb;
                        float inv_wab = 1.0f / (wa_d * wb_d);
                        float inv_wa = wb_d * inv_wab;
                        float inv_wb = wa_d * inv_wab;

                        float wf_a = (d_so * inv_wa) * (d_so * inv_wa);
                        float ua = ((-x * sa + y * ca) * inv_wa) * d_sd_scale + center_u;
                        float dv_a = (step * inv_wa) * d_sd_scale;
                        float va = (z0 * inv_wa) * d_sd_scale + center_v;
                        float ua_c = ua < 0.0f ? 0.0f : (ua > max_u ? max_u : ua);
                        int iua = (int)ua_c;
                        float fxa = ua_c - (float)iua;

                        float v0a = va < 0.0f ? 0.0f : (va > max_v ? max_v : va);
                        int iv0a = (int)v0a;
                        int idx0a = (iv0a * 128 + iua) & 16383;
                        float s0a = fdk_bilerp(pa[idx0a], pa[idx0a + 1], pa[idx0a + 128], pa[idx0a + 129], fxa, v0a - (float)iv0a);

                        va += dv_a;
                        float v1a = va < 0.0f ? 0.0f : (va > max_v ? max_v : va);
                        int iv1a = (int)v1a;
                        int idx1a = (iv1a * 128 + iua) & 16383;
                        float s1a = fdk_bilerp(pa[idx1a], pa[idx1a + 1], pa[idx1a + 128], pa[idx1a + 129], fxa, v1a - (float)iv1a);

                        va += dv_a;
                        float v2a = va < 0.0f ? 0.0f : (va > max_v ? max_v : va);
                        int iv2a = (int)v2a;
                        int idx2a = (iv2a * 128 + iua) & 16383;
                        float s2a = fdk_bilerp(pa[idx2a], pa[idx2a + 1], pa[idx2a + 128], pa[idx2a + 129], fxa, v2a - (float)iv2a);

                        va += dv_a;
                        float v3a = va < 0.0f ? 0.0f : (va > max_v ? max_v : va);
                        int iv3a = (int)v3a;
                        int idx3a = (iv3a * 128 + iua) & 16383;
                        float s3a = fdk_bilerp(pa[idx3a], pa[idx3a + 1], pa[idx3a + 128], pa[idx3a + 129], fxa, v3a - (float)iv3a);

                        float wf_b = (d_so * inv_wb) * (d_so * inv_wb);
                        float ub = ((-x * sb + y * cb) * inv_wb) * d_sd_scale + center_u;
                        float dv_b = (step * inv_wb) * d_sd_scale;
                        float vb = (z0 * inv_wb) * d_sd_scale + center_v;
                        float ub_c = ub < 0.0f ? 0.0f : (ub > max_u ? max_u : ub);
                        int iub = (int)ub_c;
                        float fxb = ub_c - (float)iub;

                        float v0b = vb < 0.0f ? 0.0f : (vb > max_v ? max_v : vb);
                        int iv0b = (int)v0b;
                        int idx0b = (iv0b * 128 + iub) & 16383;
                        float s0b = fdk_bilerp(pb[idx0b], pb[idx0b + 1], pb[idx0b + 128], pb[idx0b + 129], fxb, v0b - (float)iv0b);

                        vb += dv_b;
                        float v1b = vb < 0.0f ? 0.0f : (vb > max_v ? max_v : vb);
                        int iv1b = (int)v1b;
                        int idx1b = (iv1b * 128 + iub) & 16383;
                        float s1b = fdk_bilerp(pb[idx1b], pb[idx1b + 1], pb[idx1b + 128], pb[idx1b + 129], fxb, v1b - (float)iv1b);

                        vb += dv_b;
                        float v2b = vb < 0.0f ? 0.0f : (vb > max_v ? max_v : vb);
                        int iv2b = (int)v2b;
                        int idx2b = (iv2b * 128 + iub) & 16383;
                        float s2b = fdk_bilerp(pb[idx2b], pb[idx2b + 1], pb[idx2b + 128], pb[idx2b + 129], fxb, v2b - (float)iv2b);

                        vb += dv_b;
                        float v3b = vb < 0.0f ? 0.0f : (vb > max_v ? max_v : vb);
                        int iv3b = (int)v3b;
                        int idx3b = (iv3b * 128 + iub) & 16383;
                        float s3b = fdk_bilerp(pb[idx3b], pb[idx3b + 1], pb[idx3b + 128], pb[idx3b + 129], fxb, v3b - (float)iv3b);

                        r0[l] += wf_a * s0a + wf_b * s0b;
                        r1[l] += wf_a * s1a + wf_b * s1b;
                        r2[l] += wf_a * s2a + wf_b * s2b;
                        r3[l] += wf_a * s3a + wf_b * s3b;
                    }
                }
                for (int l = 0; l < 16; l++) {
                    s0[row + ix + l] = r0[l];
                    s1[row + ix + l] = r1[l];
                    s2[row + ix + l] = r2[l];
                    s3[row + ix + l] = r3[l];
                }
            }
        }
    }
    return NULL;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double ref_voxel_f64(
    const float *sino, const float *cos_t, const float *sin_t,
    int64_t n_proj, double x, double y, double z, double d_so, double d_sd_scale
) {
    double center_u = (DET_U - 1) * 0.5, center_v = (DET_V - 1) * 0.5;
    double acc = 0.0;
    for (int64_t p = 0; p < n_proj; p++) {
        double ct = cos_t[p], st = sin_t[p];
        double w = d_so + x * ct + y * st;
        double inv_w = 1.0 / w;
        double wf = (d_so * inv_w) * (d_so * inv_w);
        double u = ((-x * st + y * ct) * inv_w) * d_sd_scale + center_u;
        double v = (z * inv_w) * d_sd_scale + center_v;
        if (u < 0.0) u = 0.0;
        if (u > 126.999) u = 126.999;
        if (v < 0.0) v = 0.0;
        if (v > 126.999) v = 126.999;
        int64_t iu = (int64_t)u, iv = (int64_t)v;
        double fx = u - (double)iu, fy = v - (double)iv;
        int64_t idx = p * DET_STRIDE + iv * DET_U + iu;
        double top = sino[idx] * (1.0 - fx) + sino[idx + 1] * fx;
        double bot = sino[idx + DET_U] * (1.0 - fx) + sino[idx + DET_U + 1] * fx;
        acc += wf * (top * (1.0 - fy) + bot * fy);
    }
    return acc;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t n_vox = bench ? 128 : 64;
    int64_t n_proj = bench ? 128 : 64;
    float d_so = 6.0f;
    double d_sd = 10.0, det_scale = 28.0;
    float d_sd_scale = (float)(d_sd * det_scale);

    float *cos_t = (float *)calloc((size_t)n_proj, sizeof(float));
    float *sin_t = (float *)calloc((size_t)n_proj, sizeof(float));
    const double pi = 3.14159265358979323846;
    for (int64_t p = 0; p < n_proj; p++) {
        double th = (2.0 * pi * (double)p) / (double)n_proj;
        cos_t[p] = (float)cos(th);
        sin_t[p] = (float)sin(th);
    }

    float *sino = (float *)calloc((size_t)(n_proj * DET_STRIDE), sizeof(float));
    generate_filtered_sinogram(sino, cos_t, sin_t, n_proj, d_so, d_sd, det_scale);

    int64_t n_total = n_vox * n_vox * n_vox;
    float *vol = (float *)calloc((size_t)n_total, sizeof(float));

    int n_threads = 16;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) n_threads = atoi(env);
    if (n_threads > 64) n_threads = 64;
    int n_workers = 1;
    while (n_workers * 2 <= n_threads && (n_vox % (n_workers * 8)) == 0) n_workers *= 2;

    pthread_t th[64];
    WorkerArg wa[64];
    for (int iter = 0; iter < 2; iter++) {
        double t0 = now_s();
        for (int w = 0; w < n_workers; w++) {
            wa[w].vol = vol;
            wa[w].sino = sino;
            wa[w].cos_t = cos_t;
            wa[w].sin_t = sin_t;
            wa[w].n_vox = n_vox;
            wa[w].n_proj = n_proj;
            wa[w].z0_idx = (w * n_vox) / n_workers;
            wa[w].z1_idx = ((w + 1) * n_vox) / n_workers;
            wa[w].d_so = d_so;
            wa[w].d_sd_scale = d_sd_scale;
            if (n_workers == 1) worker_fn(&wa[w]);
            else pthread_create(&th[w], NULL, worker_fn, &wa[w]);
        }
        if (n_workers > 1) {
            for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
        }
        if (iter == 1) {
            double dt_s = now_s() - t0;
            double g_vp_s = ((double)n_total * (double)n_proj) / dt_s / 1e9;
            double vol_sum = 0.0;
            for (int64_t i = 0; i < n_total; i++) vol_sum += vol[i];
            double step = 2.0 / (double)n_vox, start = -1.0 + 0.5 * step;
            double ref_max_err = 0.0;
            int64_t plane = n_vox * n_vox;
            for (int64_t k = 0; k < 256; k++) {
                int64_t idx = (k * 7919 + 137) % n_total;
                int64_t iz = idx / plane, rem = idx % plane, iy = rem / n_vox, ix = rem % n_vox;
                double rv = ref_voxel_f64(sino, cos_t, sin_t, n_proj, start + ix * step, start + iy * step, start + iz * step, d_so, d_sd * det_scale);
                double err = fabs((double)vol[idx] - rv);
                if (err > ref_max_err) ref_max_err = err;
            }
            printf("ct_recon ok | vol=%ld^3 proj=%ld | %.2f ms (%.2f G vox-proj/s) | ref_max_err=%.7f | sum=%.1f\n",
                   (long)n_vox, (long)n_proj, dt_s * 1000.0, g_vp_s, ref_max_err, vol_sum);
        }
    }

    free(vol);
    free(sino);
    free(cos_t);
    free(sin_t);
    return 0;
}
