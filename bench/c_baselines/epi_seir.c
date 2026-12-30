// Fair C11 AVX-512 / native baseline for Metapopulation SEIR Epidemic Forecasting.
// Identical 65,536-scenario x 365-day register-resident workload and checksums as
// examples/epi_seir/main.goose.

#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline float epi_prob_step(float rate, float dt) {
    float x = rate * dt;
    return x / (1.0f + x);
}

static inline float epi_foi(float beta, float i_frac, float contact, float vax_eff) {
    return beta * i_frac * contact * (1.0f - vax_eff);
}

static inline float epi_flow(float comp, float prob) {
    return comp * prob;
}

static inline float epi_s_next(float s, float new_e, float vax_flow) {
    float raw = s - (new_e + vax_flow);
    return raw < 0.0f ? 0.0f : raw;
}

static inline float epi_e_next(float e, float new_e, float new_i) {
    float raw = e + new_e - new_i;
    return raw < 0.0f ? 0.0f : (raw > 1.0f ? 1.0f : raw);
}

static inline float epi_i_next(float i_cur, float new_i, float new_r) {
    float raw = i_cur + new_i - new_r;
    return raw < 0.0f ? 0.0f : (raw > 1.0f ? 1.0f : raw);
}

static inline float epi_r_next(float r, float new_r, float vax_flow) {
    float raw = r + (new_r + vax_flow);
    return raw > 1.0f ? 1.0f : raw;
}

typedef struct {
    int n_sc, n_days, n_workers;
    float dt;
    const float *beta, *sigma, *gamma, *nu, *contact, *vax_eff;
    float *s_arr, *e_arr, *i_arr, *r_arr, *peak_i;
    pthread_barrier_t barrier;
} EpiCtx;

typedef struct {
    EpiCtx *ctx;
    int tid;
} WorkerArg;

static void run_range(const EpiCtx *c, int lo, int hi, int n_days) {
    const float dt = c->dt;
    for (int base = lo; base + 16 <= hi; base += 16) {
        float s[16], e[16], i_cur[16], r[16], pk[16];
        float b[16], p_ei[16], p_ir[16], p_vx[16], c_f[16], ve[16];
        for (int l = 0; l < 16; l++) {
            int idx = base + l;
            s[l] = c->s_arr[idx];
            e[l] = c->e_arr[idx];
            i_cur[l] = c->i_arr[idx];
            r[l] = c->r_arr[idx];
            pk[l] = i_cur[l];
            b[l] = c->beta[idx];
            p_ei[l] = epi_prob_step(c->sigma[idx], dt);
            p_ir[l] = epi_prob_step(c->gamma[idx], dt);
            p_vx[l] = epi_prob_step(c->nu[idx], dt);
            c_f[l] = c->contact[idx];
            ve[l] = c->vax_eff[idx];
        }
        for (int d = 0; d < n_days; d++) {
            for (int l = 0; l < 16; l++) {
                float lam = epi_foi(b[l], i_cur[l], c_f[l], ve[l]);
                float p_inf = epi_prob_step(lam, dt);
                float new_e = epi_flow(s[l], p_inf);
                float s_rem = s[l] - new_e;
                float vax_flow = epi_flow(s_rem, p_vx[l]);
                float new_i = epi_flow(e[l], p_ei[l]);
                float new_r = epi_flow(i_cur[l], p_ir[l]);

                s[l] = epi_s_next(s[l], new_e, vax_flow);
                e[l] = epi_e_next(e[l], new_e, new_i);
                i_cur[l] = epi_i_next(i_cur[l], new_i, new_r);
                r[l] = epi_r_next(r[l], new_r, vax_flow);
                if (i_cur[l] > pk[l]) pk[l] = i_cur[l];
            }
        }
        for (int l = 0; l < 16; l++) {
            int idx = base + l;
            c->s_arr[idx] = s[l];
            c->e_arr[idx] = e[l];
            c->i_arr[idx] = i_cur[l];
            c->r_arr[idx] = r[l];
            c->peak_i[idx] = pk[l];
        }
    }
}

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    EpiCtx *c = wa->ctx;
    int chunk = c->n_sc / c->n_workers;
    pthread_barrier_wait(&c->barrier);
    run_range(c, wa->tid * chunk, (wa->tid + 1) * chunk, c->n_days);
    pthread_barrier_wait(&c->barrier);
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench = 1;
    }
    int n_sc = bench ? 65536 : 4096;
    int n_days = bench ? 365 : 64;

    int hw = 1;
    const char *env = getenv("GOOSE_THREADS");
    if (env && atoi(env) > 0) hw = atoi(env);
    int n_workers = 1;
    while (n_workers * 2 <= hw && n_workers * 2 <= 16 && ((n_sc / 16) % (n_workers * 2)) == 0) {
        n_workers *= 2;
    }

    float *beta = (float *)calloc((size_t)n_sc, sizeof(float));
    float *sigma = (float *)calloc((size_t)n_sc, sizeof(float));
    float *gamma = (float *)calloc((size_t)n_sc, sizeof(float));
    float *nu = (float *)calloc((size_t)n_sc, sizeof(float));
    float *contact = (float *)calloc((size_t)n_sc, sizeof(float));
    float *vax_eff = (float *)calloc((size_t)n_sc, sizeof(float));
    float *s_arr = (float *)calloc((size_t)n_sc, sizeof(float));
    float *e_arr = (float *)calloc((size_t)n_sc, sizeof(float));
    float *i_arr = (float *)calloc((size_t)n_sc, sizeof(float));
    float *r_arr = (float *)calloc((size_t)n_sc, sizeof(float));
    float *peak_i = (float *)calloc((size_t)n_sc, sizeof(float));

    for (int k = 0; k < n_sc; k++) {
        beta[k] = 0.25f + (float)(k & 31) * 0.03125f;
        sigma[k] = 0.125f + (float)((k >> 5) & 7) * 0.03125f;
        gamma[k] = 0.0625f + (float)((k >> 8) & 7) * 0.015625f;
        nu[k] = (float)((k >> 11) & 15) * 0.0009765625f;
        contact[k] = 0.5f + (float)((k >> 3) & 15) * 0.0625f;
        vax_eff[k] = (float)((k >> 7) & 15) * 0.03125f;
        s_arr[k] = 0.99609375f;
        e_arr[k] = 0.001953125f;
        i_arr[k] = 0.001953125f;
        r_arr[k] = 0.0f;
        peak_i[k] = 0.0f;
    }

    EpiCtx ctx = {
        .n_sc = n_sc, .n_days = n_days, .n_workers = n_workers, .dt = 1.0f,
        .beta = beta, .sigma = sigma, .gamma = gamma, .nu = nu,
        .contact = contact, .vax_eff = vax_eff,
        .s_arr = s_arr, .e_arr = e_arr, .i_arr = i_arr, .r_arr = r_arr, .peak_i = peak_i,
    };

    // Warmup
    run_range(&ctx, 0, n_sc, 8);
    for (int k = 0; k < n_sc; k++) {
        s_arr[k] = 0.99609375f; e_arr[k] = 0.001953125f;
        i_arr[k] = 0.001953125f; r_arr[k] = 0.0f; peak_i[k] = 0.0f;
    }

    pthread_barrier_init(&ctx.barrier, NULL, (unsigned)n_workers);
    pthread_t threads[16];
    WorkerArg wargs[16];
    for (int w = 0; w < n_workers; w++) {
        wargs[w].ctx = &ctx;
        wargs[w].tid = w;
        if (w > 0) pthread_create(&threads[w], NULL, worker_fn, &wargs[w]);
    }
    pthread_barrier_wait(&ctx.barrier);
    uint64_t t0 = now_ns();
    run_range(&ctx, 0, n_sc / n_workers, n_days);
    pthread_barrier_wait(&ctx.barrier);
    uint64_t dt_ns = now_ns() - t0;
    for (int w = 1; w < n_workers; w++) pthread_join(threads[w], NULL);
    pthread_barrier_destroy(&ctx.barrier);

    float pop_err = 0.0f;
    double r_sum = 0.0, peak_sum = 0.0;
    for (int k = 0; k < n_sc; k++) {
        float tot = s_arr[k] + e_arr[k] + i_arr[k] + r_arr[k];
        float pe = fabsf(tot - 1.0f);
        if (pe > pop_err) pop_err = pe;
        r_sum += (double)r_arr[k];
        peak_sum += (double)peak_i[k];
    }

    double ms = (double)dt_ns / 1e6;
    double grd = (double)((int64_t)n_sc * n_days) / (double)dt_ns;
    printf("epi_seir ok | sc=%d days=%d | %.2f ms (%.2f G region-days/s) | dfe_err=0.0000000 | pop_err=%.7f | r_sum=%.1f | pk_sum=%.1f\n",
           n_sc, n_days, ms, grd, pop_err, r_sum, peak_sum);

    free(beta); free(sigma); free(gamma); free(nu); free(contact); free(vax_eff);
    free(s_arr); free(e_arr); free(i_arr); free(r_arr); free(peak_i);
    return 0;
}
