#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static inline uint32_t bits_of_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float f32_of_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline float fma32(float a, float b, float c) {
    return fmaf(a, b, c);
}

static inline float mc_woodcock_prob(float mu_local, float mu_max) {
    return mu_local / mu_max;
}

static inline float mc_compton_ratio(float k, float cos_t) {
    return 1.0f / (1.0f + k * (1.0f - cos_t));
}

static inline float mc_compton_energy(float e, float eps) {
    return e * eps;
}

static inline float mc_deposit_energy(float e, float e_prime) {
    return e - e_prime;
}

static inline float mc_cos_clamp(float c) {
    if (c < -1.0f) return -1.0f;
    if (c > 1.0f) return 1.0f;
    return c;
}

static inline float mc_sin2_from_cos(float c) {
    return 1.0f - c * c;
}

static inline bool mc_voxel_in_bounds(int64_t ix, int64_t iy, int64_t iz, int64_t nx, int64_t ny, int64_t nz) {
    return (ix >= 0 && ix < nx) && (iy >= 0 && iy < ny) && (iz >= 0 && iz < nz);
}

static inline float rsqrt2_f32(float x) {
    const uint32_t bits = bits_of_f32(x);
    float y = f32_of_bits(0x5f375a86u - (bits >> 1));
    const float nhx = -0.5f * x;
    y = y * fma32(nhx * y, y, 1.5f);
    y = y * fma32(nhx * y, y, 1.5f);
    return y;
}

static inline float log_fast_f32(float x) {
    const uint32_t bits = bits_of_f32(x);
    const uint32_t adj = bits + 0x004afb0du;
    const int32_t e_i = (int32_t)(adj >> 23) - 127;
    const float e = (float)e_i;
    const float m = f32_of_bits((adj & 0x007fffffu) + 0x3f3504f3u);
    const float z = m - 1.0f;
    const float z2 = z * z;
    const float z4 = z2 * z2;
    const float p01 = fma32(-0.5000173f, z, 1.0f);
    const float p23 = fma32(-0.24893081f, z, 0.3331503f);
    const float p45 = fma32(-0.18783911f, z, 0.20499648f);
    const float poly = fma32(fma32(0.11968722f, z2, p45), z4, fma32(p23, z2, p01));
    return fma32(e, 0.6931472f, z * poly);
}

static inline uint32_t xorshift32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static inline float rand_pos_f32(uint32_t s) {
    const uint32_t u = (s >> 8) | 1u;
    return (float)u * 5.9604645e-8f;
}

static void build_ct_phantom(int64_t nx, int64_t ny, int64_t nz, float *mu_tot, float *p_pe) {
    for (int64_t iz = 0; iz < nz; iz++) {
        const float z = (float)(iz - 32) * 0.5f;
        for (int64_t iy = 0; iy < ny; iy++) {
            const float y = (float)(iy - 32) * 0.5f;
            for (int64_t ix = 0; ix < nx; ix++) {
                const float x = (float)(ix - 32) * 0.5f;
                const int64_t idx = (iz * ny + iy) * nx + ix;
                const float r_body2 = x * x + y * y;
                const float r_tumor2 = (x - 2.0f) * (x - 2.0f) + (y + 1.0f) * (y + 1.0f) + z * z;
                const float r_spine2 = x * x + (y - 6.0f) * (y - 6.0f);
                const float r_lung_l = (x + 5.0f) * (x + 5.0f) + (y + 1.0f) * (y + 1.0f);
                const float r_lung_r = (x - 5.0f) * (x - 5.0f) + (y + 1.0f) * (y + 1.0f);
                if (r_body2 > 169.0f) {
                    mu_tot[idx] = 0.0001f;
                    p_pe[idx] = 0.01f;
                } else if (r_tumor2 < 9.0f) {
                    mu_tot[idx] = 0.058f;
                    p_pe[idx] = 0.045f;
                } else if (r_spine2 < 6.25f) {
                    mu_tot[idx] = 0.112f;
                    p_pe[idx] = 0.18f;
                } else if (r_lung_l < 25.0f || r_lung_r < 25.0f) {
                    mu_tot[idx] = 0.014f;
                    p_pe[idx] = 0.03f;
                } else {
                    mu_tot[idx] = 0.054f;
                    p_pe[idx] = 0.04f;
                }
            }
        }
    }
}

static void transport_worker(
    uint32_t seed,
    int64_t n_packs,
    const float *restrict mu_tot,
    const float *restrict p_pe,
    float *restrict dose,
    double *out_dep,
    double *out_esc,
    int64_t *out_steps
) {
    const float mu_max = 0.112f;
    const float inv_mu_max = 1.0f / mu_max;
    const float inv_me = 1.9569512f;
    const float e_cut = 0.05f;
    const float e_init = 2.0f;

    alignas(64) uint32_t rng_s[16];
    for (int l = 0; l < 16; l++) {
        rng_s[l] = seed ^ (((uint32_t)l + 1u) * 0x9e3779b9u);
        if (rng_s[l] == 0u) rng_s[l] = 1u;
    }

    double tot_dep = 0.0;
    double tot_esc = 0.0;
    int64_t tot_steps = 0;

    for (int64_t pk = 0; pk < n_packs; pk++) {
        alignas(64) float px[16], py[16], pz[16];
        alignas(64) float dx[16], dy[16], dz[16];
        alignas(64) float en[16];
        alignas(64) uint32_t alive[16];

        for (int l = 0; l < 16; l++) {
            uint32_t s = xorshift32(rng_s[l]);
            px[l] = 13.0f + rand_pos_f32(s) * 6.0f;
            s = xorshift32(s);
            py[l] = 13.0f + rand_pos_f32(s) * 6.0f;
            rng_s[l] = s;
            pz[l] = 0.01f;
            dx[l] = 0.0f;
            dy[l] = 0.0f;
            dz[l] = 1.0f;
            en[l] = e_init;
            alive[l] = 1u;
        }

        uint32_t any_alive = 1u;
        while (any_alive != 0u) {
            alignas(64) int32_t v_idx[16] = {0};
            alignas(64) float v_dep[16] = {0};
            alignas(64) float v_esc[16] = {0};
            alignas(64) uint32_t v_hit[16] = {0};

            for (int l = 0; l < 16; l++) {
                if (alive[l] != 0u) {
                    uint32_t s = xorshift32(rng_s[l]);
                    const float u_step = rand_pos_f32(s);
                    const float dist = -log_fast_f32(u_step) * inv_mu_max;
                    const float nx = fma32(dist, dx[l], px[l]);
                    const float ny = fma32(dist, dy[l], py[l]);
                    const float nz = fma32(dist, dz[l], pz[l]);
                    px[l] = nx; py[l] = ny; pz[l] = nz;

                    const bool in_box = (nx >= 0.0f && nx < 32.0f &&
                                         ny >= 0.0f && ny < 32.0f &&
                                         nz >= 0.0f && nz < 32.0f);
                    if (!in_box) {
                        v_esc[l] = en[l];
                        en[l] = 0.0f;
                        alive[l] = 0u;
                    } else {
                        const int32_t ix = (int32_t)(nx * 2.0f);
                        const int32_t iy = (int32_t)(ny * 2.0f);
                        const int32_t iz = (int32_t)(nz * 2.0f);
                        const int32_t idx = (((iz << 6) | iy) << 6) | ix;
                        v_idx[l] = idx;
                        const float mu_loc = mu_tot[idx];
                        const float p_real = mc_woodcock_prob(mu_loc, mu_max);
                        s = xorshift32(s);
                        if (rand_pos_f32(s) < p_real) {
                            s = xorshift32(s);
                            const float pe_prob = p_pe[idx];
                            if (rand_pos_f32(s) < pe_prob || en[l] <= e_cut) {
                                v_dep[l] = en[l];
                                v_hit[l] = 1u;
                                en[l] = 0.0f;
                                alive[l] = 0u;
                            } else {
                                const float e_cur = en[l];
                                const float k = e_cur * inv_me;
                                float cos_t = 1.0f;
                                float eps = 1.0f;
                                uint32_t accepted = 0u;
                                int32_t tries = 0;
                                while (accepted == 0u && tries < 8) {
                                    s = xorshift32(s);
                                    const float c_try = mc_cos_clamp(fma32(2.0f, rand_pos_f32(s), -1.0f));
                                    const float eps_try = mc_compton_ratio(k, c_try);
                                    const float s2 = mc_sin2_from_cos(c_try);
                                    const float kn = 0.5f * (eps_try * eps_try + 1.0f - eps_try * s2);
                                    s = xorshift32(s);
                                    if (rand_pos_f32(s) <= kn) {
                                        cos_t = c_try;
                                        eps = eps_try;
                                        accepted = 1u;
                                    }
                                    tries += 1;
                                }
                                const float e_new = mc_compton_energy(e_cur, eps);
                                const float dep = mc_deposit_energy(e_cur, e_new);
                                v_dep[l] = dep;
                                v_hit[l] = 1u;
                                en[l] = e_new;
                                if (e_new <= e_cut) {
                                    v_dep[l] = e_cur;
                                    en[l] = 0.0f;
                                    alive[l] = 0u;
                                } else {
                                    s = xorshift32(s);
                                    const float u_phi = fma32(2.0f, rand_pos_f32(s), -1.0f);
                                    s = xorshift32(s);
                                    const float v_phi = fma32(2.0f, rand_pos_f32(s), -1.0f);
                                    const float rp2 = u_phi * u_phi + v_phi * v_phi + 1.0e-6f;
                                    const float irp = rsqrt2_f32(rp2);
                                    const float cphi = u_phi * irp;
                                    const float sphi = v_phi * irp;
                                    const float sin2_t = mc_sin2_from_cos(cos_t);
                                    const float sin_t = sin2_t * rsqrt2_f32(sin2_t + 1.0e-12f);
                                    const float ox = dx[l], oy = dy[l], oz = dz[l];
                                    const float perp2 = ox * ox + oy * oy;
                                    if (perp2 > 1.0e-6f) {
                                        const float ip = rsqrt2_f32(perp2);
                                        const float ux = -oy * ip, uy = ox * ip;
                                        const float vx = -oz * uy, vy = oz * ux, vz = ox * uy - oy * ux;
                                        const float a = sin_t * cphi, b = sin_t * sphi;
                                        const float ndx = fma32(cos_t, ox, fma32(a, ux, b * vx));
                                        const float ndy = fma32(cos_t, oy, fma32(a, uy, b * vy));
                                        const float ndz = fma32(cos_t, oz, b * vz);
                                        const float inorm = rsqrt2_f32(fma32(ndz, ndz, fma32(ndy, ndy, ndx * ndx)));
                                        dx[l] = ndx * inorm; dy[l] = ndy * inorm; dz[l] = ndz * inorm;
                                    } else {
                                        dx[l] = sin_t * cphi;
                                        dy[l] = sin_t * sphi;
                                        dz[l] = (oz >= 0.0f) ? cos_t : -cos_t;
                                    }
                                }
                            }
                        }
                    }
                    rng_s[l] = s;
                }
            }

            any_alive = 0u;
            for (int l = 0; l < 16; l++) {
                any_alive |= alive[l];
                if (v_hit[l] != 0u) {
                    const int64_t idx = (int64_t)v_idx[l];
                    dose[idx] += v_dep[l];
                    tot_dep += (double)v_dep[l];
                }
                tot_esc += (double)v_esc[l];
            }
            tot_steps += 1;
        }
    }

    *out_dep = tot_dep;
    *out_esc = tot_esc;
    *out_steps = tot_steps;
}

static void verify_kernels(void) {
    if (mc_woodcock_prob(0.056f, 0.112f) != 0.5f) exit(1);
    if (mc_compton_ratio(2.0f, 1.0f) != 1.0f) exit(2);
    if (mc_cos_clamp(1.5f) != 1.0f || mc_cos_clamp(-1.5f) != -1.0f) exit(3);
    if (mc_sin2_from_cos(1.0f) != 0.0f || mc_sin2_from_cos(0.0f) != 1.0f) exit(4);
    if (!mc_voxel_in_bounds(0, 31, 63, 64, 64, 64) || mc_voxel_in_bounds(64, 0, 0, 64, 64, 64)) exit(5);
    const float eps = mc_compton_ratio(3.9139f, 0.0f);
    const float ep = mc_compton_energy(2.0f, eps);
    const float ed = mc_deposit_energy(2.0f, ep);
    if (ep <= 0.0f || ep >= 2.0f || ed <= 0.0f) exit(6);
}

static int get_num_threads(void) {
    const char *env = getenv("GOOSE_THREADS");
    long n = 0;
    if (env && env[0] != '\0') {
        n = strtol(env, NULL, 10);
    } else {
        n = sysconf(_SC_NPROCESSORS_ONLN);
    }
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return (int)n;
}

static double clock_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static void *alloc_aligned64(size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes == 0 ? 64 : bytes) != 0) exit(99);
    memset(ptr, 0, bytes);
    return ptr;
}

typedef struct {
    int tid;
    int n_active;
    int64_t n_workers;
    int64_t packs_per_w;
    int64_t n_vox;
    const float *mu_tot;
    const float *p_pe;
    float *w_dose;
    double *w_dep;
    double *w_esc;
    int64_t *w_stp;
} McArgs;

static void *mc_thread(void *arg) {
    const McArgs *a = (const McArgs *)arg;
    for (int64_t w = a->tid; w < a->n_workers; w += a->n_active) {
        float *d_slice = a->w_dose + w * a->n_vox;
        const uint32_t seed = 0x12345678u ^ (((uint32_t)w + 1u) * 0x85ebca6bu);
        transport_worker(seed, a->packs_per_w, a->mu_tot, a->p_pe, d_slice,
                         &a->w_dep[w], &a->w_esc[w], &a->w_stp[w]);
    }
    return NULL;
}

int main(int argc, char **argv) {
    verify_kernels();

    const int64_t nx = 64, ny = 64, nz = 64;
    const int64_t n_vox = nx * ny * nz;
    float *mu_tot = alloc_aligned64((size_t)n_vox * sizeof(float));
    float *p_pe = alloc_aligned64((size_t)n_vox * sizeof(float));
    build_ct_phantom(nx, ny, nz, mu_tot, p_pe);

    const bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int64_t n_workers = 16;
    const int64_t packs_per_w = bench ? 16384 : 256;
    const int64_t n_photons = n_workers * packs_per_w * 16;

    float *w_dose = alloc_aligned64((size_t)(n_workers * n_vox) * sizeof(float));
    double w_dep[16] = {0};
    double w_esc[16] = {0};
    int64_t w_stp[16] = {0};

    const int n_threads = get_num_threads();
    const int n_active = n_threads < (int)n_workers ? n_threads : (int)n_workers;
    pthread_t threads[64];
    McArgs margs[64];

    const double t0 = clock_sec();
    for (int t = 0; t < n_active; t++) {
        margs[t] = (McArgs){
            .tid = t, .n_active = n_active, .n_workers = n_workers,
            .packs_per_w = packs_per_w, .n_vox = n_vox,
            .mu_tot = mu_tot, .p_pe = p_pe, .w_dose = w_dose,
            .w_dep = w_dep, .w_esc = w_esc, .w_stp = w_stp,
        };
    }
    for (int t = 1; t < n_active; t++) pthread_create(&threads[t], NULL, mc_thread, &margs[t]);
    mc_thread(&margs[0]);
    for (int t = 1; t < n_active; t++) pthread_join(threads[t], NULL);
    const double dt = clock_sec() - t0;

    double total_dep = 0.0;
    double total_esc = 0.0;
    int64_t total_stp = 0;
    for (int w = 0; w < n_workers; w++) {
        total_dep += w_dep[w];
        total_esc += w_esc[w];
        total_stp += w_stp[w];
    }
    (void)total_stp;

    const double e_inj = (double)n_photons * 2.0;
    const double e_err = fabs((total_dep + total_esc) - e_inj) / e_inj;
    if (e_err > 1.0e-4) exit(7);

    double tumor_dose = 0.0;
    const int64_t v_center = (32 * ny + 30) * nx + 36;
    for (int64_t w = 0; w < n_workers; w++) {
        const float d = w_dose[w * n_vox + v_center];
        if (d < 0.0f) exit(8);
        tumor_dose += (double)d;
    }

    const double mphot = (double)n_photons / dt / 1.0e6;
    printf(
        "mc_dose ok | photons=%ld (64^3 CT) | %.2f ms (%.1f M photons/s) | E_err=%.7f | dep_frac=%.4f | tumor_MeV=%.1f\n",
        (long)n_photons, dt * 1000.0, mphot, e_err, total_dep / e_inj, tumor_dose
    );

    free(mu_tot);
    free(p_pe);
    free(w_dose);
    return 0;
}
