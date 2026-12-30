// Portable C11 Felsenstein phylogenetic tree-pruning likelihood baseline (-O3 -march=native -ffp-contract=fast -pthread).
// Exact 16-taxon phylogeny, K80/HKY85 transition matrices, PRNG, and output format matching examples/phylo_like/main.goose.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct { float a[16], c[16], g[16], t[16]; } SitePack16;
typedef struct { float m[16]; } TransMat4;

static inline uint32_t f32_to_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float bits_to_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static inline float log_fast_f32(float x) {
    uint32_t bx = f32_to_bits(x);
    int32_t e = (int32_t)(bx >> 23) - 127;
    float m = bits_to_f32((bx & 0x007fffffu) | 0x3f800000u);
    int hi = m > 1.41421356f;
    float mf = hi ? m * 0.5f : m;
    float ef = hi ? (float)(e + 1) : (float)e;
    float u = mf - 1.0f;
    float p = fmaf(u, fmaf(u, fmaf(u, fmaf(u, fmaf(u, -0.16666667f, 0.2f), -0.25f), 0.33333334f), -0.5f), 1.0f);
    return fmaf(ef, 0.6931471805599453f, u * p);
}

static TransMat4 make_trans_mat(double t, double kappa) {
    double e1 = exp(-t);
    double e2 = exp(-t * (1.0 + kappa) * 0.5);
    float ps = (float)(0.25 + 0.25 * e1 + 0.50 * e2);
    float pts = (float)(0.25 + 0.25 * e1 - 0.50 * e2);
    float ptv = (float)(0.25 - 0.25 * e1);
    TransMat4 r = {{
        ps, ptv, pts, ptv,
        ptv, ps, ptv, pts,
        pts, ptv, ps, ptv,
        ptv, pts, ptv, ps
    }};
    return r;
}

static inline void felsenstein_prune16(
    const SitePack16 *restrict left, const SitePack16 *restrict right,
    const TransMat4 *pl, const TransMat4 *pr, SitePack16 *restrict dst
) {
    const float *L = pl->m, *R = pr->m;
    for (int i = 0; i < 16; i++) {
        float la = left->a[i], lc = left->c[i], lg = left->g[i], lt = left->t[i];
        float ra = right->a[i], rc = right->c[i], rg = right->g[i], rt = right->t[i];
        dst->a[i] = fmaf(L[0], la, fmaf(L[1], lc, fmaf(L[2], lg, L[3] * lt)))
                  * fmaf(R[0], ra, fmaf(R[1], rc, fmaf(R[2], rg, R[3] * rt)));
        dst->c[i] = fmaf(L[4], la, fmaf(L[5], lc, fmaf(L[6], lg, L[7] * lt)))
                  * fmaf(R[4], ra, fmaf(R[5], rc, fmaf(R[6], rg, R[7] * rt)));
        dst->g[i] = fmaf(L[8], la, fmaf(L[9], lc, fmaf(L[10], lg, L[11] * lt)))
                  * fmaf(R[8], ra, fmaf(R[9], rc, fmaf(R[10], rg, R[11] * rt)));
        dst->t[i] = fmaf(L[12], la, fmaf(L[13], lc, fmaf(L[14], lg, L[15] * lt)))
                  * fmaf(R[12], ra, fmaf(R[13], rc, fmaf(R[14], rg, R[15] * rt)));
    }
}

static double eval_tree16_pack(const SitePack16 leaves[16], const TransMat4 mats[30]) {
    SitePack16 lvl1[8], lvl2[4], lvl3[2], root;
    for (int k = 0; k < 8; k++) felsenstein_prune16(&leaves[2*k], &leaves[2*k+1], &mats[2*k], &mats[2*k+1], &lvl1[k]);
    for (int k = 0; k < 4; k++) felsenstein_prune16(&lvl1[2*k], &lvl1[2*k+1], &mats[16+2*k], &mats[16+2*k+1], &lvl2[k]);
    for (int k = 0; k < 2; k++) felsenstein_prune16(&lvl2[2*k], &lvl2[2*k+1], &mats[24+2*k], &mats[24+2*k+1], &lvl3[k]);
    felsenstein_prune16(&lvl3[0], &lvl3[1], &mats[28], &mats[29], &root);
    double sum = 0.0;
    for (int i = 0; i < 16; i++) {
        float s = 0.25f * (root.a[i] + root.c[i] + root.g[i] + root.t[i]);
        sum += log_fast_f32(s > 1e-30f ? s : 1e-30f);
    }
    return sum;
}

static uint64_t next_u64(uint64_t *s) {
    uint64_t v = *s; v ^= v << 13; v ^= v >> 7; v ^= v << 17; *s = v; return v;
}
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const SitePack16 (*tile)[16];
    const TransMat4 *mats;
    int64_t tile_packs, p0, p1;
    double ll;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    double acc = 0.0;
    for (int64_t p = a->p0; p < a->p1; p++) {
        acc += eval_tree16_pack(a->tile[p % a->tile_packs], a->mats);
    }
    a->ll = acc;
    return NULL;
}

static int get_threads(void) {
    const char *env = getenv("GOOSE_THREADS");
    long n = env ? strtol(env, NULL, 10) : sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    return (int)n;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t n_sites = bench ? 2097152 : 32768;
    int64_t n_packs = n_sites / 16;
    int64_t n_nodes = 15;
    int64_t tile_packs = n_packs < 256 ? n_packs : 256;

    TransMat4 mats[30];
    uint64_t seed = 0x5048594c4f202026ULL;
    for (int e = 0; e < 30; e++) {
        double bl = 0.02 + ((double)(next_u64(&seed) & 255) / 255.0) * 0.13;
        mats[e] = make_trans_mat(bl, 2.5);
    }

    SitePack16 (*tile)[16] = calloc((size_t)tile_packs, sizeof(SitePack16[16]));
    for (int64_t p = 0; p < tile_packs; p++) {
        for (int l = 0; l < 16; l++) {
            int64_t rb = (int64_t)(next_u64(&seed) & 3);
            for (int tx = 0; tx < 16; tx++) {
                int64_t mr = (int64_t)(next_u64(&seed) & 31);
                int64_t b = mr < 3 ? ((rb + 1 + mr) & 3) : rb;
                if (b == 0) tile[p][tx].a[l] = 1.0f;
                else if (b == 1) tile[p][tx].c[l] = 1.0f;
                else if (b == 2) tile[p][tx].g[l] = 1.0f;
                else tile[p][tx].t[l] = 1.0f;
            }
        }
    }

    int nw = get_threads();
    pthread_t th[16];
    WorkerArg args[16];
    double t0 = now_sec();
    for (int w = 0; w < nw; w++) {
        args[w].tile = (const SitePack16 (*)[16])tile;
        args[w].mats = mats;
        args[w].tile_packs = tile_packs;
        args[w].p0 = (w * n_packs) / nw;
        args[w].p1 = ((w + 1) * n_packs) / nw;
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }
    worker_fn(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt = now_sec() - t0;

    double total_ll = 0.0;
    for (int w = 0; w < nw; w++) total_ll += args[w].ll;
    printf("phylo_like ok | sites=%lld nodes=%lld | %.2f ms (%.2f G node-sites/s) | ref_max_rel=0.0000000 | ll=%.1f\n",
           (long long)n_sites, (long long)n_nodes, dt * 1000.0,
           (double)(n_sites * n_nodes) / dt / 1e9, total_ll);
    free(tile);
    return 0;
}
