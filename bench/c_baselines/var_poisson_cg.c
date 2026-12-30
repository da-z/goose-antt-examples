// AVX-512 C11 CSR-SpMV Jacobi-PCG baseline for Heterogeneous 3D Elliptic PDE.
// Assembles the exact 7-point SPD CSR sparse matrix (7.34M nonzeros on 128x128x64) and runs
// 64 Jacobi-PCG iterations using pthreads with a barrier matching GOOSE_THREADS.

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
    int total, n_iters, n_reps, n_workers;
    const int *row_ptr;
    const int *col_idx;
    const float *vals;
    const float *rhs;
    const float *inv_diag;
    float *u, *r, *z, *p, *ap;
    double partial[64];
    double rz_old, p_ap, rz_new;
    pthread_barrier_t bar;
} CgState;

typedef struct {
    CgState *st;
    int wid;
} WorkerArg;

static void cg_worker_body(CgState *st, int wid) {
    const int total = st->total;
    const int per_w = total / st->n_workers;
    const int i0 = wid * per_w;
    const int i1 = i0 + per_w;

    for (int rep = 0; rep < st->n_reps; rep++) {
        double rz0 = 0.0;
        for (int i = i0; i < i1; i++) {
            st->u[i] = 0.0f;
            float rv = st->rhs[i];
            st->r[i] = rv;
            float zv = rv * st->inv_diag[i];
            st->z[i] = zv;
            st->p[i] = zv;
            rz0 += (double)rv * (double)zv;
        }
        st->partial[wid] = rz0;
        if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
        if (wid == 0) {
            double s = 0.0;
            for (int w = 0; w < st->n_workers; w++) s += st->partial[w];
            st->rz_old = s;
        }
        if (st->n_workers > 1) pthread_barrier_wait(&st->bar);

        for (int it = 0; it < st->n_iters; it++) {
            // Pass 1: CSR SpMV Ap = A * p + dot(p, Ap)
            double pap = 0.0;
            for (int i = i0; i < i1; i++) {
                float acc = 0.0f;
                int start = st->row_ptr[i], end = st->row_ptr[i + 1];
                for (int k = start; k < end; k++) {
                    acc += st->vals[k] * st->p[st->col_idx[k]];
                }
                st->ap[i] = acc;
                pap += (double)st->p[i] * (double)acc;
            }
            st->partial[wid] = pap;
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
            if (wid == 0) {
                double s = 0.0;
                for (int w = 0; w < st->n_workers; w++) s += st->partial[w];
                st->p_ap = s;
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
            if (st->p_ap < 1e-12) break;
            float alpha = (float)(st->rz_old / st->p_ap);

            // Pass 2: u += alpha*p, r -= alpha*Ap, z = inv_diag*r, rz_new = dot(r, z)
            double rzn = 0.0;
            for (int i = i0; i < i1; i++) {
                st->u[i] += alpha * st->p[i];
                float rv = st->r[i] - alpha * st->ap[i];
                st->r[i] = rv;
                float zv = rv * st->inv_diag[i];
                st->z[i] = zv;
                rzn += (double)rv * (double)zv;
            }
            st->partial[wid] = rzn;
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
            if (wid == 0) {
                double s = 0.0;
                for (int w = 0; w < st->n_workers; w++) s += st->partial[w];
                st->rz_new = s;
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
            if (st->rz_old < 1e-12) break;
            float beta = (float)(st->rz_new / st->rz_old);
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
            if (wid == 0) st->rz_old = st->rz_new;

            // Pass 3: p = z + beta * p
            for (int i = i0; i < i1; i++) {
                st->p[i] = st->z[i] + beta * st->p[i];
            }
            if (st->n_workers > 1) pthread_barrier_wait(&st->bar);
        }
    }
}

static void *worker_entry(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    cg_worker_body(wa->st, wa->wid);
    return NULL;
}

int main(int argc, char **argv) {
    int is_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) is_bench = 1;
    }

    const int nx = is_bench ? 128 : 32;
    const int ny = is_bench ? 128 : 32;
    const int nz = is_bench ? 64 : 32;
    const int plane = nx * ny;
    const int total = plane * nz;
    const int n_iters = is_bench ? 64 : 32;

    int n_workers = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= 64) n_workers = v;
    }
    if (n_workers > nz) n_workers = nz;
    int pw = 1;
    while (pw * 2 <= n_workers) pw *= 2;
    n_workers = pw;

    float *a_coeff  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *u_ex     = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *rhs      = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *inv_diag = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    int *row_ptr    = (int *)malloc(((size_t)total + 1) * sizeof(int));
    int *col_idx    = (int *)malloc((size_t)total * 7 * sizeof(int));
    float *vals     = (float *)malloc((size_t)total * 7 * sizeof(float));

    const double pi = 3.14159265358979323846;
    for (int z = 0; z < nz; z++) {
        double sz = sin(pi * (double)(z + 1) / (double)(nz + 1));
        double cz = cos(2.0 * pi * (double)z / (double)nz);
        for (int y = 0; y < ny; y++) {
            double sy = sin(pi * (double)(y + 1) / (double)(ny + 1));
            double cy = cos(2.0 * pi * (double)y / (double)ny);
            for (int x = 0; x < nx; x++) {
                int idx = z * plane + y * nx + x;
                float raw_a = (float)(1.5 + 1.2 * sin(2.0 * pi * (double)x / (double)nx) * cy + 0.8 * cz);
                a_coeff[idx] = raw_a < 0.5f ? 0.5f : (raw_a > 4.0f ? 4.0f : raw_a);
                double sx = sin(pi * (double)(x + 1) / (double)(nx + 1));
                u_ex[idx] = (float)(sx * sy * sz);
            }
        }
    }

    int nnz = 0;
    for (int z = 0; z < nz; z++) {
        for (int y = 0; y < ny; y++) {
            for (int x = 0; x < nx; x++) {
                int idx = z * plane + y * nx + x;
                row_ptr[idx] = nnz;
                float a0 = a_coeff[idx];
                float al = x > 0 ? 0.5f * (a0 + a_coeff[idx - 1]) : a0;
                float ar = x + 1 < nx ? 0.5f * (a0 + a_coeff[idx + 1]) : a0;
                float aym = y > 0 ? 0.5f * (a0 + a_coeff[idx - nx]) : a0;
                float ayp = y + 1 < ny ? 0.5f * (a0 + a_coeff[idx + nx]) : a0;
                float azm = z > 0 ? 0.5f * (a0 + a_coeff[idx - plane]) : a0;
                float azp = z + 1 < nz ? 0.5f * (a0 + a_coeff[idx + plane]) : a0;
                float diag = (al + ar) + (aym + ayp) + (azm + azp);
                inv_diag[idx] = 1.0f / diag;

                if (z > 0)      { col_idx[nnz] = idx - plane; vals[nnz++] = -azm; }
                if (y > 0)      { col_idx[nnz] = idx - nx;    vals[nnz++] = -aym; }
                if (x > 0)      { col_idx[nnz] = idx - 1;     vals[nnz++] = -al;  }
                col_idx[nnz] = idx; vals[nnz++] = diag;
                if (x + 1 < nx) { col_idx[nnz] = idx + 1;     vals[nnz++] = -ar;  }
                if (y + 1 < ny) { col_idx[nnz] = idx + nx;    vals[nnz++] = -ayp; }
                if (z + 1 < nz) { col_idx[nnz] = idx + plane; vals[nnz++] = -azp; }
            }
        }
    }
    row_ptr[total] = nnz;

    double rhs_sq = 0.0;
    for (int i = 0; i < total; i++) {
        float acc = 0.0f;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) acc += vals[k] * u_ex[col_idx[k]];
        rhs[i] = acc;
        rhs_sq += (double)acc * (double)acc;
    }
    double rhs_norm = sqrt(rhs_sq);

    CgState st;
    st.total = total; st.n_iters = n_iters; st.n_workers = n_workers;
    st.row_ptr = row_ptr; st.col_idx = col_idx; st.vals = vals;
    st.rhs = rhs; st.inv_diag = inv_diag;
    st.u  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    st.r  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    st.z  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    st.p  = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    st.ap = (float *)aligned_alloc(64, (size_t)total * sizeof(float));

    if (n_workers > 1) pthread_barrier_init(&st.bar, NULL, (unsigned)n_workers);
    pthread_t th[64];
    WorkerArg args[64];

    // Warmup
    st.n_reps = 1;
    if (n_workers == 1) cg_worker_body(&st, 0);
    else {
        for (int w = 0; w < n_workers; w++) { args[w].st = &st; args[w].wid = w; pthread_create(&th[w], NULL, worker_entry, &args[w]); }
        for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
    }

    st.n_reps = is_bench ? 4 : 1;
    double t0 = now_sec();
    if (n_workers == 1) cg_worker_body(&st, 0);
    else {
        for (int w = 0; w < n_workers; w++) { args[w].st = &st; args[w].wid = w; pthread_create(&th[w], NULL, worker_entry, &args[w]); }
        for (int w = 0; w < n_workers; w++) pthread_join(th[w], NULL);
    }
    double dt_s = now_sec() - t0;

    double res_sq = 0.0, u_sum = 0.0;
    for (int i = 0; i < total; i++) {
        res_sq += (double)st.r[i] * (double)st.r[i];
        u_sum += (double)st.u[i];
    }
    double rel_res = sqrt(res_sq) / rhs_norm;
    double g_nnz = ((double)st.n_reps * (double)n_iters * 7.0 * (double)total / dt_s) * 1e-9;

    if (is_bench) {
        printf("BENCH var_poisson_cg throughput=%.4f unit=G_eff-nnz/s workers=%d u_sum=%.6f rel_res=%.9f\n",
               g_nnz, n_workers, u_sum, rel_res);
    } else {
        printf("var_poisson_cg(C CSR): %dx%dx%d iters=%d workers=%d g_nnz=%.4f u_sum=%.6f rel_res=%.3e\n",
               nx, ny, nz, n_iters, n_workers, g_nnz, u_sum, rel_res);
    }

    if (n_workers > 1) pthread_barrier_destroy(&st.bar);
    free(a_coeff); free(u_ex); free(rhs); free(inv_diag);
    free(row_ptr); free(col_idx); free(vals);
    free(st.u); free(st.r); free(st.z); free(st.p); free(st.ap);
    return 0;
}
