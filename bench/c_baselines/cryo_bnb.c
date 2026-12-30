// Standard SOTA C11 AVX-512 brute-force Cryo-EM Orientation Matching baseline
// (same 16,384 particles x 2,048 SO(3) references x 128 shells = 4.29B comparisons).
// 4-particle register-blocked AVX-512 inner loop (`-O3 -march=native -ffp-contract=fast`).

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int n_part, n_refs, d, n_workers;
    const float *parts;
    const float *refs;
    int64_t *best_ref;
    float *best_d2;
} Shared;

typedef struct {
    int w;
    Shared *sh;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Shared *sh = wa->sh;
    const int n_part = sh->n_part, n_refs = sh->n_refs, d = sh->d;
    const int p_per_w = n_part / sh->n_workers;
    const int p0 = wa->w * p_per_w;
    const int p1 = p0 + p_per_w;
    const float *parts = sh->parts;
    const float *refs = sh->refs;

    for (int p = p0; p < p1; p += 4) {
        const float *pa = parts + (size_t)(p + 0) * d;
        const float *pb = parts + (size_t)(p + 1) * d;
        const float *pc = parts + (size_t)(p + 2) * d;
        const float *pd = parts + (size_t)(p + 3) * d;
        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        int64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;

        for (int r = 0; r < n_refs; ++r) {
            const float *rp = refs + (size_t)r * d;
            float a0[16] = {0}, a1[16] = {0}, a2[16] = {0}, a3[16] = {0};
            for (int blk = 0; blk < d; blk += 16) {
                for (int l = 0; l < 16; ++l) {
                    float rv = rp[blk + l];
                    float d0 = pa[blk + l] - rv; a0[l] += d0 * d0;
                    float d1 = pb[blk + l] - rv; a1[l] += d1 * d1;
                    float d2 = pc[blk + l] - rv; a2[l] += d2 * d2;
                    float d3 = pd[blk + l] - rv; a3[l] += d3 * d3;
                }
            }
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int l = 0; l < 16; ++l) { s0 += a0[l]; s1 += a1[l]; s2 += a2[l]; s3 += a3[l]; }
            if (s0 < b0) { b0 = s0; r0 = r; }
            if (s1 < b1) { b1 = s1; r1 = r; }
            if (s2 < b2) { b2 = s2; r2 = r; }
            if (s3 < b3) { b3 = s3; r3 = r; }
        }
        sh->best_ref[p + 0] = r0; sh->best_d2[p + 0] = b0;
        sh->best_ref[p + 1] = r1; sh->best_d2[p + 1] = b1;
        sh->best_ref[p + 2] = r2; sh->best_d2[p + 2] = b2;
        sh->best_ref[p + 3] = r3; sh->best_d2[p + 3] = b3;
    }
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n_part = bench ? 16384 : 1024;
    const int n_clusters = 64, refs_per_c = 32;
    const int n_refs = n_clusters * refs_per_c;
    const int d = 128;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') {
        int v = atoi(env_t);
        if (v >= 1) hw = v;
    }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n_part % (n_workers * 2)) == 0) n_workers *= 2;

    float *centroids = (float *)aligned_alloc(64, (size_t)n_clusters * d * sizeof(float));
    float *refs      = (float *)aligned_alloc(64, (size_t)n_refs * d * sizeof(float));
    float *parts     = (float *)aligned_alloc(64, (size_t)n_part * d * sizeof(float));
    int64_t *best_ref = (int64_t *)calloc((size_t)n_part, sizeof(int64_t));
    float *best_d2    = (float *)calloc((size_t)n_part, sizeof(float));

    uint64_t rng = 0x517cc1b727220a95ULL;
    for (int c = 0; c < n_clusters; ++c) {
        double theta = (c + 0.5) * 3.1415926535897932 / n_clusters;
        double phi = c * 2.3999632297286533;
        int co = c * d;
        for (int s = 0; s < d; ++s) {
            double decay = s < 32 ? 1.0 : 0.35;
            double v = decay * (0.7 * cos((s + 1) * theta + phi) + 0.5 * sin((s * 2 + 1) * phi - theta));
            centroids[co + s] = (float)v;
        }
        for (int j = 0; j < refs_per_c; ++j) {
            int ro = (c * refs_per_c + j) * d;
            for (int s = 0; s < d; ++s) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double u = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
                double perturb = (s < 32 ? 0.055 : 0.025) * u;
                refs[ro + s] = (float)((double)centroids[co + s] + perturb);
            }
        }
    }
    for (int p = 0; p < n_part; ++p) {
        int tr = (p * 131 + 17) % n_refs;
        int po = p * d, ro = tr * d;
        for (int s = 0; s < d; ++s) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((double)(rng >> 40) / 16777216.0) * 2.0 - 1.0;
            parts[po + s] = (float)((double)refs[ro + s] + 0.045 * (u1 + u2));
        }
    }

    Shared sh = { n_part, n_refs, d, n_workers, parts, refs, best_ref, best_d2 };
    uint64_t t0 = now_ns();
    if (n_workers == 1) {
        WorkerArg wa = { 0, &sh };
        worker_fn(&wa);
    } else {
        pthread_t th[16];
        WorkerArg wa[16];
        for (int w = 0; w < n_workers; ++w) {
            wa[w].w = w; wa[w].sh = &sh;
            if (w > 0) pthread_create(&th[w], NULL, worker_fn, &wa[w]);
        }
        worker_fn(&wa[0]);
        for (int w = 1; w < n_workers; ++w) pthread_join(th[w], NULL);
    }
    uint64_t t1 = now_ns();

    int64_t ref_sum = 0;
    double d2_sum = 0.0;
    for (int p = 0; p < n_part; ++p) { ref_sum += best_ref[p]; d2_sum += best_d2[p]; }

    double elapsed_ms = (double)(t1 - t0) / 1e6;
    double eff_gcmp = ((double)n_part * (double)n_refs * (double)d) / (double)(t1 - t0);
    printf("cryo_bnb_c ok | P=%d R=%d D=%d w=%d | %.2f ms (%.2f G eff-cmp/s) | ref_sum=%lld | d2_sum=%.1f\n",
           n_part, n_refs, d, n_workers, elapsed_ms, eff_gcmp, (long long)ref_sum, d2_sum);

    free(centroids); free(refs); free(parts); free(best_ref); free(best_d2);
    return 0;
}
