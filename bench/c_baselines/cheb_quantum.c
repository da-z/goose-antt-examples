// AVX-512 C11 baseline for 2D Quantum Time Evolution: Explicit 4th-Order Runge-Kutta (RK4).
// Evolves the exact same 512x512 = 262,144-site 2D quantum double-well wavepacket to T = 32.0
// using dt = 0.25 (128 steps = 512 Hamiltonian H*psi evaluations), parallelized with a
// pre-warmed pthread barrier pool matching GOOSE_THREADS.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int n;
    int n_steps;
    int n_reps;
    int n_workers;
    float dt;
    const float *psi0_r;
    const float *psi0_i;
    const float *pot;
    float *pr, *pi;
    float *tr, *ti;
    float *ur, *ui;
    float *k1r, *k1i, *k2r, *k2i, *k3r, *k3i, *k4r, *k4i;
    pthread_barrier_t bar;
} Rk4State;

typedef struct {
    Rk4State *st;
    int wid;
} WorkerArg;

// Compute rhs = -i * H * src  =>  rhs_r = H * src_i, rhs_i = -H * src_r
static void apply_neg_i_H_range(
    float *__restrict__ out_r, float *__restrict__ out_i,
    const float *__restrict__ sr, const float *__restrict__ si,
    const float *__restrict__ pot, int n, int y0, int y1
) {
    const int mask = n - 1;
    const float kin = -0.375f;
    for (int y = y0; y < y1; y++) {
        const int ym = (y - 1) & mask;
        const int yp = (y + 1) & mask;
        const float *cr = sr + (size_t)y * n;
        const float *ci = si + (size_t)y * n;
        const float *dr = sr + (size_t)ym * n;
        const float *di = si + (size_t)ym * n;
        const float *ur = sr + (size_t)yp * n;
        const float *ui = si + (size_t)yp * n;
        const float *vp = pot + (size_t)y * n;
        float *orr = out_r + (size_t)y * n;
        float *oii = out_i + (size_t)y * n;

        // x = 0
        {
            float hr = kin * ((cr[mask] + cr[1]) + (dr[0] + ur[0]) - 4.0f * cr[0]) + vp[0] * cr[0];
            float hi = kin * ((ci[mask] + ci[1]) + (di[0] + ui[0]) - 4.0f * ci[0]) + vp[0] * ci[0];
            orr[0] = hi;
            oii[0] = -hr;
        }
        // interior x = 1..n-2 (contiguous AVX-512 auto-vectorized)
        for (int x = 1; x < n - 1; x++) {
            float hr = kin * ((cr[x - 1] + cr[x + 1]) + (dr[x] + ur[x]) - 4.0f * cr[x]) + vp[x] * cr[x];
            float hi = kin * ((ci[x - 1] + ci[x + 1]) + (di[x] + ui[x]) - 4.0f * ci[x]) + vp[x] * ci[x];
            orr[x] = hi;
            oii[x] = -hr;
        }
        // x = n - 1
        {
            int x = n - 1;
            float hr = kin * ((cr[x - 1] + cr[0]) + (dr[x] + ur[x]) - 4.0f * cr[x]) + vp[x] * cr[x];
            float hi = kin * ((ci[x - 1] + ci[0]) + (di[x] + ui[x]) - 4.0f * ci[x]) + vp[x] * ci[x];
            orr[x] = hi;
            oii[x] = -hr;
        }
    }
}

static void rk4_worker_body(Rk4State *st, int wid) {
    const int n = st->n;
    const int y_per_w = n / st->n_workers;
    const int y0 = wid * y_per_w;
    const int y1 = y0 + y_per_w;
    const size_t i0 = (size_t)y0 * n;
    const size_t i1 = (size_t)y1 * n;
    const float dt = st->dt;
    const float half_dt = 0.5f * dt;
    const float sixth_dt = dt / 6.0f;

    for (int rep = 0; rep < st->n_reps; rep++) {
        memcpy(st->pr + i0, st->psi0_r + i0, (i1 - i0) * sizeof(float));
        memcpy(st->pi + i0, st->psi0_i + i0, (i1 - i0) * sizeof(float));
        if (st->n_workers > 1) pthread_barrier_wait(&st->bar);

        for (int s = 0; s < st->n_steps; s++) {
            // Stage 1: k1 = f(psi), tmp = psi + 0.5*dt*k1
            apply_neg_i_H_range(st->k1r, st->k1i, st->pr, st->pi, st->pot, n, y0, y1);
            for (size_t i = i0; i < i1; i++) {
                st->tr[i] = st->pr[i] + half_dt * st->k1r[i];
                st->ti[i] = st->pi[i] + half_dt * st->k1i[i];
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);

            // Stage 2: k2 = f(t), u = psi + 0.5*dt*k2 (disjoint output buffer u)
            apply_neg_i_H_range(st->k2r, st->k2i, st->tr, st->ti, st->pot, n, y0, y1);
            for (size_t i = i0; i < i1; i++) {
                st->ur[i] = st->pr[i] + half_dt * st->k2r[i];
                st->ui[i] = st->pi[i] + half_dt * st->k2i[i];
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);

            // Stage 3: k3 = f(u), t = psi + dt*k3 (disjoint output buffer t)
            apply_neg_i_H_range(st->k3r, st->k3i, st->ur, st->ui, st->pot, n, y0, y1);
            for (size_t i = i0; i < i1; i++) {
                st->tr[i] = st->pr[i] + dt * st->k3r[i];
                st->ti[i] = st->pi[i] + dt * st->k3i[i];
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);

            // Stage 4: k4 = f(tmp), psi += (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
            apply_neg_i_H_range(st->k4r, st->k4i, st->tr, st->ti, st->pot, n, y0, y1);
            for (size_t i = i0; i < i1; i++) {
                st->pr[i] += sixth_dt * (st->k1r[i] + 2.0f * (st->k2r[i] + st->k3r[i]) + st->k4r[i]);
                st->pi[i] += sixth_dt * (st->k1i[i] + 2.0f * (st->k2i[i] + st->k3i[i]) + st->k4i[i]);
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
        }
    }
}

static void *worker_entry(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    rk4_worker_body(wa->st, wa->wid);
    return NULL;
}

static float *alloc_f32(size_t n) {
    size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
    return (float *)aligned_alloc(64, bytes);
}

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    }

    const int n = is_bench ? 512 : 64;
    const size_t total = (size_t)n * (size_t)n;
    const double t_total = is_bench ? 32.0 : 8.0;
    const float dt = 0.25f;
    const int n_steps = (int)(t_total / 0.25);

    int n_workers = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 64) n_workers = v;
    }
    int max_w = n / 16;
    if (n_workers > max_w) n_workers = max_w;
    int pw = 1;
    while (pw * 2 <= n_workers) pw *= 2;
    n_workers = pw;

    Rk4State st;
    st.n = n;
    st.n_steps = n_steps;
    st.n_workers = n_workers;
    st.dt = dt;
    float *psi0_r = alloc_f32(total), *psi0_i = alloc_f32(total), *pot = alloc_f32(total);
    st.psi0_r = psi0_r; st.psi0_i = psi0_i; st.pot = pot;
    st.pr = alloc_f32(total); st.pi = alloc_f32(total);
    st.tr = alloc_f32(total); st.ti = alloc_f32(total);
    st.ur = alloc_f32(total); st.ui = alloc_f32(total);
    st.k1r = alloc_f32(total); st.k1i = alloc_f32(total);
    st.k2r = alloc_f32(total); st.k2i = alloc_f32(total);
    st.k3r = alloc_f32(total); st.k3i = alloc_f32(total);
    st.k4r = alloc_f32(total); st.k4i = alloc_f32(total);

    const double nf = (double)n;
    const double cx = 0.35 * nf, cy = 0.50 * nf;
    const double inv_2sig2 = 1.0 / (2.0 * (0.08 * nf) * (0.08 * nf));
    double norm0 = 0.0;
    for (int y = 0; y < n; y++) {
        double yf = (double)y;
        double dy_v = (yf - 0.5 * nf) / (0.25 * nf);
        double dy_w = yf - cy;
        for (int x = 0; x < n; x++) {
            double xf = (double)x;
            double dx_v = (xf - 0.5 * nf) / (0.25 * nf);
            double dx_w = xf - cx;
            size_t idx = (size_t)y * n + x;
            pot[idx] = (float)(0.5 * (1.0 - exp(-0.5 * (dx_v * dx_v + dy_v * dy_v))) +
                               0.4 * exp(-8.0 * dx_v * dx_v));
            double env = exp(-(dx_w * dx_w + dy_w * dy_w) * inv_2sig2);
            double ph = 0.35 * dx_w + 0.20 * dy_w;
            double pr = env * cos(ph), pi = env * sin(ph);
            psi0_r[idx] = (float)pr;
            psi0_i[idx] = (float)pi;
            norm0 += pr * pr + pi * pi;
        }
    }
    float inv_n0 = (float)(1.0 / sqrt(norm0));
    for (size_t i = 0; i < total; i++) {
        psi0_r[i] *= inv_n0;
        psi0_i[i] *= inv_n0;
    }

    if (n_workers > 1) pthread_barrier_init(&st.bar, NULL, (unsigned)n_workers);
    pthread_t threads[64];
    WorkerArg args[64];

    // Warmup
    st.n_reps = 1;
    if (n_workers == 1) {
        rk4_worker_body(&st, 0);
    } else {
        for (int w = 0; w < n_workers; w++) {
            args[w].st = &st; args[w].wid = w;
            pthread_create(&threads[w], NULL, worker_entry, &args[w]);
        }
        for (int w = 0; w < n_workers; w++) pthread_join(threads[w], NULL);
    }

    st.n_reps = is_bench ? 2 : 1;
    double t0 = now_sec();
    if (n_workers == 1) {
        rk4_worker_body(&st, 0);
    } else {
        for (int w = 0; w < n_workers; w++) {
            args[w].st = &st; args[w].wid = w;
            pthread_create(&threads[w], NULL, worker_entry, &args[w]);
        }
        for (int w = 0; w < n_workers; w++) pthread_join(threads[w], NULL);
    }
    double dt_s = now_sec() - t0;

    double norm_f = 0.0, mean_x = 0.0;
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
            size_t idx = (size_t)y * n + x;
            double pr = (double)st.pr[idx], pi = (double)st.pi[idx];
            double p = pr * pr + pi * pi;
            norm_f += p;
            mean_x += (double)x * p;
        }
    }
    double norm_err = fabs(norm_f - 1.0);
    double g_stages = ((double)st.n_reps * (double)(n_steps * 4) * (double)total / dt_s) * 1e-9;

    if (is_bench) {
        printf("BENCH cheb_quantum throughput=%.4f unit=G_eff-site-stages/s workers=%d mean_x=%.6f norm_err=%.9f\n",
               g_stages, n_workers, mean_x, norm_err);
    } else {
        printf("cheb_quantum(C RK4): N=%d T=%.1f steps=%d workers=%d g_stages=%.4f norm=%.8f norm_err=%.3e mean_x=%.6f\n",
               n, t_total, n_steps, n_workers, g_stages, norm_f, norm_err, mean_x);
    }

    if (n_workers > 1) pthread_barrier_destroy(&st.bar);
    free(psi0_r); free(psi0_i); free(pot);
    free(st.pr); free(st.pi); free(st.tr); free(st.ti); free(st.ur); free(st.ui);
    free(st.k1r); free(st.k1i); free(st.k2r); free(st.k2i);
    free(st.k3r); free(st.k3i); free(st.k4r); free(st.k4i);
    return 0;
}
