#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct __attribute__((aligned(64))) {
    float x[16];
    float y[16];
    float z[16];
} Pack3;

static void *xaligned_alloc(size_t align, size_t size) {
    if (size == 0) size = align;
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, size) != 0 || !ptr) {
        fprintf(stderr, "out of memory (%zu bytes)\n", size);
        exit(10);
    }
    return ptr;
}

static void *xrealloc_aligned(void *old_ptr, size_t *cap, size_t need, size_t elem_sz) {
    if (need <= *cap && old_ptr != NULL) return old_ptr;
    size_t new_cap = need < 16 ? 16 : need;
    void *p = xaligned_alloc(64, new_cap * elem_sz);
    free(old_ptr);
    *cap = new_cap;
    return p;
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static int64_t detect_threads(void) {
    const char *env = getenv("GOOSE_THREADS");
    int64_t n = 0;
    if (env && env[0] != '\0') {
        char *end = NULL;
        long val = strtol(env, &end, 10);
        if (end && *end == '\0' && val >= 1) {
            n = (int64_t)val;
        }
    }
    if (n <= 0) {
        long hw = sysconf(_SC_NPROCESSORS_ONLN);
        n = hw >= 1 ? (int64_t)hw : 1;
    }
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return n;
}

static inline int64_t min_i64(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t max_i64(int64_t a, int64_t b) { return a > b ? a : b; }
static inline float fmax32(float a, float b) { return a > b ? a : b; }

static inline int64_t chunk_start(int64_t w, int64_t n_workers, int64_t total) {
    int64_t base = total / n_workers;
    int64_t rem = total % n_workers;
    return w * base + min_i64(w, rem);
}

/* Portable persistent pthread pool (zero-syscall atomic generation barrier). */
typedef void (*par_fn_t)(int64_t w, int64_t n_workers, void *ctx);

typedef struct {
    int64_t n_workers;
    pthread_t *threads;
    atomic_int gen;
    atomic_int done_cnt;
    atomic_int stop;
    par_fn_t fn;
    void *ctx;
} ThreadPool;

typedef struct {
    ThreadPool *pool;
    int64_t wid;
} WorkerArg;

static void *pool_worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ThreadPool *p = wa->pool;
    int64_t wid = wa->wid;
    free(wa);
    int last_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        last_gen = g;
        p->fn(wid, p->n_workers, p->ctx);
        atomic_fetch_add_explicit(&p->done_cnt, 1, memory_order_release);
    }
}

static void pool_init(ThreadPool *p, int64_t n_workers) {
    p->n_workers = n_workers;
    p->threads = NULL;
    atomic_init(&p->gen, 0);
    atomic_init(&p->done_cnt, 0);
    atomic_init(&p->stop, 0);
    p->fn = NULL;
    p->ctx = NULL;
    if (n_workers > 1) {
        p->threads = (pthread_t *)malloc((size_t)(n_workers - 1) * sizeof(pthread_t));
        for (int64_t w = 1; w < n_workers; w++) {
            WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
            wa->pool = p;
            wa->wid = w;
            pthread_create(&p->threads[w - 1], NULL, pool_worker_main, wa);
        }
    }
}

static void pool_run(ThreadPool *p, par_fn_t fn, void *ctx) {
    if (p->n_workers == 1) {
        fn(0, 1, ctx);
        return;
    }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done_cnt, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    fn(0, p->n_workers, ctx);
    int expected = (int)(p->n_workers - 1);
    while (atomic_load_explicit(&p->done_cnt, memory_order_acquire) < expected) {
    }
}

static void pool_destroy(ThreadPool *p) {
    if (p->n_workers > 1) {
        atomic_store_explicit(&p->stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
        for (int64_t w = 1; w < p->n_workers; w++) {
            pthread_join(p->threads[w - 1], NULL);
        }
        free(p->threads);
    }
}

/* Core MD physics kernels matching md_core.goose. */
static inline float wrap_pbc(float x, float box_l) {
    if (x >= box_l) return x - box_l;
    if (x < 0.0f) return x + box_l;
    return x;
}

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

static inline float lj_coeff_div_rsqrt_inner(float r2) {
    float inv_r2 = 1.0f / r2;
    float sr6 = inv_r2 * inv_r2 * inv_r2;
    float s_lj = 24.0f * inv_r2 * sr6 * (2.0f * sr6 - 1.0f);
    float y0 = f32_of_bits(0x5f375a86u - (bits_of_f32(r2) >> 1));
    float inv_r = y0 * (1.5f - (0.5f * r2) * (y0 * y0));
    const float fc = (-5234421.0f / 16384.0f) / 8192.0f;
    return s_lj - fc * inv_r;
}

static inline bool cyclic_half_keep(int64_t my_jp, int64_t rp, int64_t n_packs) {
    int64_t diff = rp > my_jp ? (rp - my_jp) : (rp + n_packs - my_jp);
    int64_t twice = diff * 2;
    if (twice < n_packs) return true;
    if (twice > n_packs) return false;
    return my_jp < diff;
}

static inline bool slab_half_keep(
    int64_t my_slab, int64_t j_slab, int64_t my_p, int64_t rp, int64_t n_slabs, int64_t n_packs
) {
    if (my_slab == j_slab) return cyclic_half_keep(my_p, rp, n_packs);
    int64_t next_slab = (my_slab + 1 < n_slabs) ? (my_slab + 1) : 0;
    return j_slab == next_slab;
}

static inline bool keep_pack_pair(
    bool use_slabs, int64_t n_slabs, int64_t my_slab, int64_t j_slab,
    int64_t my_jp, int64_t rp, int64_t n_jpacks, float sx, float sy, float sz
) {
    if (rp == my_jp) {
        return sz > 0.0f || (sz == 0.0f && (sy > 0.0f || (sy == 0.0f && sx > 0.0f)));
    }
    if (use_slabs) {
        return slab_half_keep(my_slab, j_slab, my_jp, rp, n_slabs, n_jpacks);
    }
    return cyclic_half_keep(my_jp, rp, n_jpacks);
}

/* Simulation state container. */
typedef struct {
    int64_t n, nxy, nz_fine, n_cols, n_bins;
    int64_t n_workers, n_slabs;
    bool use_slabs, par_refresh;
    float box_l, r_list, half_skin2;
    int64_t n_jpacks, total_gpacks, f_stride;

    float *px, *py, *pz, *vx, *vy, *vz, *fx0, *fy0, *fz0;
    float *tpx, *tpy, *tpz, *tvx, *tvy, *tvz, *tfx, *tfy, *tfz;
    int64_t *bin_id, *bin_cnt, *bin_off, *col_off, *col_cnt;
    int64_t *col_poff, *col_pcnt, *row_slab;
    int64_t *slab_p0, *slab_p1;

    int64_t *p_col, *p_slab, *p_base, *pack_cnt;
    size_t cap_jp;
    Pack3 *pack_pos, *pack_vel, *pack_f0, *pack_ref;
    float *rmin_x, *rmax_x, *rmin_y, *rmax_y, *rmin_z, *rmax_z;
    float *pack_max_d2;

    int64_t *gcol_off, *gcol_cnt, *dir_gp;
    size_t cap_gcol, cap_dir;

    Pack3 *gpack;
    int64_t *g_real;
    float *g_sx, *g_sy, *g_sz;
    float *gmin_x, *gmax_x, *gmin_y, *gmax_y, *gmin_z, *gmax_z;
    size_t cap_gp;

    int64_t *nbr_off, *nbr_cnt, *nbr_list;
    size_t cap_i4, cap_nbr;

    Pack3 *w_force;
    size_t cap_wf;
} MdState;

static void init_fcc_argon(MdState *s, int64_t m) {
    float cell_a = s->box_l / (float)m;
    const float bx[4] = { 0.0f, 0.5f, 0.5f, 0.0f };
    const float by[4] = { 0.0f, 0.5f, 0.0f, 0.5f };
    const float bz[4] = { 0.0f, 0.0f, 0.5f, 0.5f };
    int64_t idx = 0;
    for (int64_t iz = 0; iz < m; iz++) {
        for (int64_t iy = 0; iy < m; iy++) {
            for (int64_t ix = 0; ix < m; ix++) {
                for (int b = 0; b < 4; b++) {
                    s->px[idx] = ((float)ix + bx[b]) * cell_a;
                    s->py[idx] = ((float)iy + by[b]) * cell_a;
                    s->pz[idx] = ((float)iz + bz[b]) * cell_a;
                    idx++;
                }
            }
        }
    }
    uint64_t st = 0x517cc1b727220a95ULL;
    double svx = 0.0, svy = 0.0, svz = 0.0;
    for (int64_t i = 0; i < s->n; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        float rx = (float)((double)(st & 0xffffULL) / 65536.0) - 0.5f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        float ry = (float)((double)(st & 0xffffULL) / 65536.0) - 0.5f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        float rz = (float)((double)(st & 0xffffULL) / 65536.0) - 0.5f;
        s->vx[i] = rx; s->vy[i] = ry; s->vz[i] = rz;
        svx += rx; svy += ry; svz += rz;
    }
    float mvx = (float)(svx / (double)s->n);
    float mvy = (float)(svy / (double)s->n);
    float mvz = (float)(svz / (double)s->n);
    double ke0 = 0.0;
    for (int64_t i = 0; i < s->n; i++) {
        s->vx[i] -= mvx; s->vy[i] -= mvy; s->vz[i] -= mvz;
        ke0 += 0.5 * ((double)s->vx[i] * s->vx[i] + (double)s->vy[i] * s->vy[i] + (double)s->vz[i] * s->vz[i]);
    }
    float v_scale = (float)sqrt((1.5 * (double)s->n * 0.722) / ke0);
    for (int64_t i = 0; i < s->n; i++) {
        s->vx[i] *= v_scale; s->vy[i] *= v_scale; s->vz[i] *= v_scale;
    }
}

/* Parallel workers for cluster rebuild & simulation steps. */
static void pack_atoms_worker(int64_t w, int64_t n_workers, void *arg) {
    MdState *s = (MdState *)arg;
    int64_t p0 = chunk_start(w, n_workers, s->n_jpacks);
    int64_t p1 = chunk_start(w + 1, n_workers, s->n_jpacks);
    for (int64_t pid = p0; pid < p1; pid++) {
        int64_t base = s->p_base[pid];
        int64_t cnt = s->pack_cnt[pid];
        Pack3 po, ve, fo;
        for (int l = 0; l < 16; l++) {
            po.x[l] = -10000.0f; po.y[l] = -10000.0f; po.z[l] = -10000.0f;
            ve.x[l] = 0.0f; ve.y[l] = 0.0f; ve.z[l] = 0.0f;
            fo.x[l] = 0.0f; fo.y[l] = 0.0f; fo.z[l] = 0.0f;
        }
        float mnx = 1.0e9f, mxx = -1.0e9f;
        float mny = 1.0e9f, mxy = -1.0e9f;
        float mnz = 1.0e9f, mxz = -1.0e9f;
        for (int64_t l = 0; l < cnt; l++) {
            float x = s->tpx[base + l], y = s->tpy[base + l], z = s->tpz[base + l];
            po.x[l] = x; po.y[l] = y; po.z[l] = z;
            ve.x[l] = s->tvx[base + l]; ve.y[l] = s->tvy[base + l]; ve.z[l] = s->tvz[base + l];
            fo.x[l] = s->tfx[base + l]; fo.y[l] = s->tfy[base + l]; fo.z[l] = s->tfz[base + l];
            if (x < mnx) mnx = x;
            if (x > mxx) mxx = x;
            if (y < mny) mny = y;
            if (y > mxy) mxy = y;
            if (z < mnz) mnz = z;
            if (z > mxz) mxz = z;
        }
        s->pack_pos[pid] = po;
        s->pack_ref[pid] = po;
        s->pack_vel[pid] = ve;
        s->pack_f0[pid] = fo;
        s->rmin_x[pid] = mnx; s->rmax_x[pid] = mxx;
        s->rmin_y[pid] = mny; s->rmax_y[pid] = mxy;
        s->rmin_z[pid] = mnz; s->rmax_z[pid] = mxz;
    }
}

static void fill_gpack_worker(int64_t w, int64_t n_workers, void *arg) {
    MdState *s = (MdState *)arg;
    int64_t g0 = chunk_start(w, n_workers, s->total_gpacks);
    int64_t g1 = chunk_start(w + 1, n_workers, s->total_gpacks);
    for (int64_t gp = g0; gp < g1; gp++) {
        int64_t rp = s->g_real[gp];
        float sx = s->g_sx[gp], sy = s->g_sy[gp], sz = s->g_sz[gp];
        Pack3 src = s->pack_pos[rp];
        int64_t cnt = s->pack_cnt[rp];
        Pack3 out;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
        for (int l = 0; l < 16; l++) {
            out.x[l] = src.x[l] + sx;
            out.y[l] = src.y[l] + sy;
            out.z[l] = src.z[l] + sz;
        }
        for (int64_t l = cnt; l < 16; l++) {
            out.x[l] = 10000.0f; out.y[l] = 10000.0f; out.z[l] = 10000.0f;
        }
        s->gpack[gp] = out;
    }
}

typedef struct {
    MdState *s;
    int64_t h;
    float col_w;
    float bin_w;
    int64_t max_per_i4;
} NbrBuildCtx;

static void build_nbr_worker(int64_t w, int64_t n_workers, void *arg) {
    NbrBuildCtx *c = (NbrBuildCtx *)arg;
    MdState *s = c->s;
    int64_t n_i4 = s->n_jpacks * 4;
    int64_t ic0 = chunk_start(w, n_workers, n_i4);
    int64_t ic1 = chunk_start(w + 1, n_workers, n_i4);
    int64_t h = c->h;
    int64_t ngx = s->nxy + 2 * h;
    float r_list = s->r_list;
    float r_list2 = r_list * r_list;
    float col_w = c->col_w;
    float bin_w = c->bin_w;
    int64_t max_per_i4 = c->max_per_i4;

    for (int64_t ic = ic0; ic < ic1; ic++) {
        int64_t my_jp = ic / 4;
        int64_t l0 = (ic % 4) * 4;
        int64_t l1 = min_i64(l0 + 4, s->pack_cnt[my_jp]);
        int64_t *dst = s->nbr_list + ic * max_per_i4;
        if (l0 >= l1) {
            s->nbr_off[ic] = ic * max_per_i4;
            s->nbr_cnt[ic] = 0;
            continue;
        }
        Pack3 ip = s->pack_pos[my_jp];
        float imnx = 1.0e9f, imxx = -1.0e9f;
        float imny = 1.0e9f, imxy = -1.0e9f;
        float imnz = 1.0e9f, imxz = -1.0e9f;
        for (int64_t l = l0; l < l1; l++) {
            float x = ip.x[l], y = ip.y[l], z = ip.z[l];
            if (x < imnx) imnx = x;
            if (x > imxx) imxx = x;
            if (y < imny) imny = y;
            if (y > imxy) imxy = y;
            if (z < imnz) imnz = z;
            if (z > imxz) imxz = z;
        }
        float ix0 = ip.x[l0],     iy0 = ip.y[l0],     iz0 = ip.z[l0];
        float ix1 = ip.x[l0 + 1], iy1 = ip.y[l0 + 1], iz1 = ip.z[l0 + 1];
        float ix2 = ip.x[l0 + 2], iy2 = ip.y[l0 + 2], iz2 = ip.z[l0 + 2];
        float ix3 = ip.x[l0 + 3], iy3 = ip.y[l0 + 3], iz3 = ip.z[l0 + 3];
        float z_lo = imnz - r_list;
        float z_hi_break = imxz + r_list + bin_w;
        int64_t col = s->p_col[my_jp];
        int64_t gcx = (col % s->nxy) + h;
        int64_t gcy = (col / s->nxy) + h;
        int64_t n_nb = 0;

        for (int64_t gy = gcy - h; gy <= gcy + h; gy++) {
            float col_ymin = (float)(gy - h) * col_w;
            float cdy = fmax32(0.0f, fmax32(imny - (col_ymin + col_w), col_ymin - imxy));
            if (cdy * cdy > r_list2) continue;
            float rem_y2 = r_list2 - cdy * cdy;
            for (int64_t gx = gcx - h; gx <= gcx + h; gx++) {
                float col_xmin = (float)(gx - h) * col_w;
                float cdx = fmax32(0.0f, fmax32(imnx - (col_xmin + col_w), col_xmin - imxx));
                if (cdx * cdx > rem_y2) continue;
                int64_t gcol = gy * ngx + gx;
                int64_t d0 = s->gcol_off[gcol];
                int64_t d1 = d0 + s->gcol_cnt[gcol];
                for (int64_t di = d0; di < d1; di++) {
                    int64_t gp = s->dir_gp[di];
                    if (s->gmax_z[gp] < z_lo) continue;
                    if (s->gmin_z[gp] > z_hi_break) break;
                    int64_t rp = s->g_real[gp];
                    if (!keep_pack_pair(s->use_slabs, s->n_slabs, s->p_slab[my_jp], s->p_slab[rp],
                                        my_jp, rp, s->n_jpacks, s->g_sx[gp], s->g_sy[gp], s->g_sz[gp])) {
                        continue;
                    }
                    float dx = fmax32(0.0f, fmax32(imnx - s->gmax_x[gp], s->gmin_x[gp] - imxx));
                    float dy = fmax32(0.0f, fmax32(imny - s->gmax_y[gp], s->gmin_y[gp] - imxy));
                    float dz = fmax32(0.0f, fmax32(imnz - s->gmax_z[gp], s->gmin_z[gp] - imxz));
                    if (dx * dx + dy * dy + dz * dz > r_list2) continue;
                    Pack3 jp = s->gpack[gp];
                    uint32_t ah = 0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                    for (int l = 0; l < 16; l++) {
                        float jx = jp.x[l], jy = jp.y[l], jz = jp.z[l];
                        float q0 = (ix0 - jx) * (ix0 - jx) + (iy0 - jy) * (iy0 - jy) + (iz0 - jz) * (iz0 - jz);
                        float q1 = (ix1 - jx) * (ix1 - jx) + (iy1 - jy) * (iy1 - jy) + (iz1 - jz) * (iz1 - jz);
                        float q2 = (ix2 - jx) * (ix2 - jx) + (iy2 - jy) * (iy2 - jy) + (iz2 - jz) * (iz2 - jz);
                        float q3 = (ix3 - jx) * (ix3 - jx) + (iy3 - jy) * (iy3 - jy) + (iz3 - jz) * (iz3 - jz);
                        ah |= (q0 <= r_list2 || q1 <= r_list2 || q2 <= r_list2 || q3 <= r_list2) ? 1u : 0u;
                    }
                    if (ah != 0) {
                        if (n_nb < max_per_i4) dst[n_nb] = gp;
                        n_nb++;
                    }
                }
            }
        }
        s->nbr_off[ic] = ic * max_per_i4;
        s->nbr_cnt[ic] = n_nb;
    }
}

static void rebuild_clusters(MdState *s, ThreadPool *pool) {
    float inv_xy = (float)s->nxy / s->box_l;
    float inv_z = (float)s->nz_fine / s->box_l;

    memset(s->bin_cnt, 0, (size_t)s->n_bins * sizeof(int64_t));
    for (int64_t i = 0; i < s->n; i++) {
        float wx = wrap_pbc(s->px[i], s->box_l);
        float wy = wrap_pbc(s->py[i], s->box_l);
        float wz = wrap_pbc(s->pz[i], s->box_l);
        s->px[i] = wx; s->py[i] = wy; s->pz[i] = wz;
        int64_t cx = (int64_t)(wx * inv_xy);
        int64_t cy = (int64_t)(wy * inv_xy);
        int64_t cz = (int64_t)(wz * inv_z);
        if (cx < 0) cx = 0;
        if (cx >= s->nxy) cx = s->nxy - 1;
        if (cy < 0) cy = 0;
        if (cy >= s->nxy) cy = s->nxy - 1;
        if (cz < 0) cz = 0;
        if (cz >= s->nz_fine) cz = s->nz_fine - 1;
        int64_t b = ((cy * s->nxy + cx) * s->nz_fine) + cz;
        s->bin_id[i] = b;
        s->bin_cnt[b]++;
    }

    int64_t acc = 0;
    for (int64_t col = 0; col < s->n_cols; col++) {
        s->col_off[col] = acc;
        int64_t csum = 0;
        int64_t b0 = col * s->nz_fine;
        for (int64_t bz = 0; bz < s->nz_fine; bz++) {
            int64_t b = b0 + bz;
            s->bin_off[b] = acc;
            acc += s->bin_cnt[b];
            csum += s->bin_cnt[b];
        }
        s->col_cnt[col] = csum;
    }

    for (int64_t i = 0; i < s->n; i++) {
        int64_t b = s->bin_id[i];
        int64_t dst = s->bin_off[b]++;
        s->tpx[dst] = s->px[i]; s->tpy[dst] = s->py[i]; s->tpz[dst] = s->pz[i];
        s->tvx[dst] = s->vx[i]; s->tvy[dst] = s->vy[i]; s->tvz[dst] = s->vz[i];
        s->tfx[dst] = s->fx0[i]; s->tfy[dst] = s->fy0[i]; s->tfz[dst] = s->fz0[i];
    }

    int64_t n_jpacks = 0;
    for (int64_t col = 0; col < s->n_cols; col++) {
        s->col_poff[col] = n_jpacks;
        int64_t pc = (s->col_cnt[col] + 15) / 16;
        s->col_pcnt[col] = pc;
        n_jpacks += pc;
    }
    s->n_jpacks = n_jpacks;

    for (int64_t sl = 0; sl < s->n_slabs; sl++) {
        int64_t cy0 = (sl * s->nxy) / s->n_slabs;
        int64_t cy1 = ((sl + 1) * s->nxy) / s->n_slabs;
        for (int64_t cy = cy0; cy < cy1; cy++) s->row_slab[cy] = sl;
        s->slab_p0[sl] = s->col_poff[cy0 * s->nxy];
        s->slab_p1[sl] = (cy1 < s->nxy) ? s->col_poff[cy1 * s->nxy] : n_jpacks;
    }

    if ((size_t)n_jpacks > s->cap_jp) {
        size_t nc = (size_t)n_jpacks + 64;
        s->cap_jp = 0; s->pack_pos = (Pack3 *)xrealloc_aligned(s->pack_pos, &s->cap_jp, nc, sizeof(Pack3));
        size_t tmp = 0;
        s->pack_vel = (Pack3 *)xrealloc_aligned(s->pack_vel, &tmp, nc, sizeof(Pack3)); tmp = 0;
        s->pack_f0  = (Pack3 *)xrealloc_aligned(s->pack_f0,  &tmp, nc, sizeof(Pack3)); tmp = 0;
        s->pack_ref = (Pack3 *)xrealloc_aligned(s->pack_ref, &tmp, nc, sizeof(Pack3)); tmp = 0;
        s->p_col    = (int64_t *)xrealloc_aligned(s->p_col,  &tmp, nc, sizeof(int64_t)); tmp = 0;
        s->p_slab   = (int64_t *)xrealloc_aligned(s->p_slab, &tmp, nc, sizeof(int64_t)); tmp = 0;
        s->p_base   = (int64_t *)xrealloc_aligned(s->p_base, &tmp, nc, sizeof(int64_t)); tmp = 0;
        s->pack_cnt = (int64_t *)xrealloc_aligned(s->pack_cnt, &tmp, nc, sizeof(int64_t)); tmp = 0;
        s->rmin_x   = (float *)xrealloc_aligned(s->rmin_x, &tmp, nc, sizeof(float)); tmp = 0;
        s->rmax_x   = (float *)xrealloc_aligned(s->rmax_x, &tmp, nc, sizeof(float)); tmp = 0;
        s->rmin_y   = (float *)xrealloc_aligned(s->rmin_y, &tmp, nc, sizeof(float)); tmp = 0;
        s->rmax_y   = (float *)xrealloc_aligned(s->rmax_y, &tmp, nc, sizeof(float)); tmp = 0;
        s->rmin_z   = (float *)xrealloc_aligned(s->rmin_z, &tmp, nc, sizeof(float)); tmp = 0;
        s->rmax_z   = (float *)xrealloc_aligned(s->rmax_z, &tmp, nc, sizeof(float)); tmp = 0;
        s->pack_max_d2 = (float *)xrealloc_aligned(s->pack_max_d2, &tmp, nc, sizeof(float));
        s->cap_jp = nc;
    }

    for (int64_t col = 0; col < s->n_cols; col++) {
        int64_t sl = s->row_slab[col / s->nxy];
        int64_t a0 = s->col_off[col], ac = s->col_cnt[col];
        int64_t p0 = s->col_poff[col], pc = s->col_pcnt[col];
        for (int64_t k = 0; k < pc; k++) {
            int64_t pid = p0 + k;
            s->p_col[pid] = col;
            s->p_slab[pid] = sl;
            s->p_base[pid] = a0 + k * 16;
            s->pack_cnt[pid] = min_i64(16, ac - k * 16);
        }
    }
    pool_run(pool, pack_atoms_worker, s);

    /* Stage 2: Build ghost directory. */
    float col_w = s->box_l / (float)s->nxy;
    float bin_w = s->box_l / (float)s->nz_fine;
    int64_t h = (int64_t)(s->r_list / col_w) + 1;
    if (2.0f * s->r_list >= s->box_l) exit(5);
    int64_t ngx = s->nxy + 2 * h;
    int64_t n_gcols = ngx * ngx;
    if ((size_t)n_gcols > s->cap_gcol) {
        size_t tmp = 0;
        s->gcol_off = (int64_t *)xrealloc_aligned(s->gcol_off, &tmp, (size_t)n_gcols, sizeof(int64_t)); tmp = 0;
        s->gcol_cnt = (int64_t *)xrealloc_aligned(s->gcol_cnt, &tmp, (size_t)n_gcols, sizeof(int64_t));
        s->cap_gcol = (size_t)n_gcols;
    }

    int64_t n_dir = 0, n_ghosts = 0;
    for (int64_t gy = 0; gy < ngx; gy++) {
        int64_t ry = gy - h;
        bool sh_y = (ry < 0 || ry >= s->nxy);
        while (ry < 0) ry += s->nxy;
        while (ry >= s->nxy) ry -= s->nxy;
        for (int64_t gx = 0; gx < ngx; gx++) {
            int64_t rx = gx - h;
            bool sh_x = (rx < 0 || rx >= s->nxy);
            while (rx < 0) rx += s->nxy;
            while (rx >= s->nxy) rx -= s->nxy;
            int64_t rcol = ry * s->nxy + rx;
            int64_t gcol = gy * ngx + gx;
            s->gcol_off[gcol] = n_dir;
            int64_t p0 = s->col_poff[rcol], pc = s->col_pcnt[rcol];
            int64_t gc = 0;
            for (int64_t k = 0; k < pc; k++) {
                if (s->rmax_z[p0 + k] - s->box_l >= -s->r_list) { gc++; n_ghosts++; }
            }
            gc += pc;
            if (sh_x || sh_y) n_ghosts += pc;
            for (int64_t k = 0; k < pc; k++) {
                if (s->rmin_z[p0 + k] <= s->r_list) { gc++; n_ghosts++; }
            }
            s->gcol_cnt[gcol] = gc;
            n_dir += gc;
        }
    }

    int64_t total_gpacks = n_jpacks + n_ghosts;
    s->total_gpacks = total_gpacks;
    if ((size_t)n_dir > s->cap_dir) {
        size_t tmp = 0;
        s->dir_gp = (int64_t *)xrealloc_aligned(s->dir_gp, &tmp, (size_t)n_dir + 64, sizeof(int64_t));
        s->cap_dir = (size_t)n_dir + 64;
    }
    if ((size_t)total_gpacks > s->cap_gp) {
        size_t nc = (size_t)total_gpacks + 128;
        size_t tmp = 0;
        s->gpack  = (Pack3 *)xrealloc_aligned(s->gpack, &tmp, nc, sizeof(Pack3)); tmp = 0;
        s->g_real = (int64_t *)xrealloc_aligned(s->g_real, &tmp, nc, sizeof(int64_t)); tmp = 0;
        s->g_sx   = (float *)xrealloc_aligned(s->g_sx, &tmp, nc, sizeof(float)); tmp = 0;
        s->g_sy   = (float *)xrealloc_aligned(s->g_sy, &tmp, nc, sizeof(float)); tmp = 0;
        s->g_sz   = (float *)xrealloc_aligned(s->g_sz, &tmp, nc, sizeof(float)); tmp = 0;
        s->gmin_x = (float *)xrealloc_aligned(s->gmin_x, &tmp, nc, sizeof(float)); tmp = 0;
        s->gmax_x = (float *)xrealloc_aligned(s->gmax_x, &tmp, nc, sizeof(float)); tmp = 0;
        s->gmin_y = (float *)xrealloc_aligned(s->gmin_y, &tmp, nc, sizeof(float)); tmp = 0;
        s->gmax_y = (float *)xrealloc_aligned(s->gmax_y, &tmp, nc, sizeof(float)); tmp = 0;
        s->gmin_z = (float *)xrealloc_aligned(s->gmin_z, &tmp, nc, sizeof(float)); tmp = 0;
        s->gmax_z = (float *)xrealloc_aligned(s->gmax_z, &tmp, nc, sizeof(float));
        s->cap_gp = nc;
    }

    for (int64_t p = 0; p < n_jpacks; p++) {
        s->g_real[p] = p;
        s->g_sx[p] = 0.0f; s->g_sy[p] = 0.0f; s->g_sz[p] = 0.0f;
        s->gmin_x[p] = s->rmin_x[p]; s->gmax_x[p] = s->rmax_x[p];
        s->gmin_y[p] = s->rmin_y[p]; s->gmax_y[p] = s->rmax_y[p];
        s->gmin_z[p] = s->rmin_z[p]; s->gmax_z[p] = s->rmax_z[p];
    }

    int64_t gw = n_jpacks;
    for (int64_t gy = 0; gy < ngx; gy++) {
        int64_t ry = gy - h;
        float sy = 0.0f;
        while (ry < 0) { ry += s->nxy; sy -= s->box_l; }
        while (ry >= s->nxy) { ry -= s->nxy; sy += s->box_l; }
        for (int64_t gx = 0; gx < ngx; gx++) {
            int64_t rx = gx - h;
            float sx = 0.0f;
            while (rx < 0) { rx += s->nxy; sx -= s->box_l; }
            while (rx >= s->nxy) { rx -= s->nxy; sx += s->box_l; }
            bool is_real_xy = (sx == 0.0f && sy == 0.0f);
            int64_t rcol = ry * s->nxy + rx;
            int64_t gcol = gy * ngx + gx;
            int64_t p0 = s->col_poff[rcol], pc = s->col_pcnt[rcol];
            int64_t dw = s->gcol_off[gcol];
            for (int64_t k = 0; k < pc; k++) {
                int64_t rpid = p0 + k;
                if (s->rmax_z[rpid] - s->box_l >= -s->r_list) {
                    s->dir_gp[dw++] = gw;
                    s->g_real[gw] = rpid; s->g_sx[gw] = sx; s->g_sy[gw] = sy; s->g_sz[gw] = -s->box_l;
                    s->gmin_x[gw] = s->rmin_x[rpid] + sx; s->gmax_x[gw] = s->rmax_x[rpid] + sx;
                    s->gmin_y[gw] = s->rmin_y[rpid] + sy; s->gmax_y[gw] = s->rmax_y[rpid] + sy;
                    s->gmin_z[gw] = s->rmin_z[rpid] - s->box_l; s->gmax_z[gw] = s->rmax_z[rpid] - s->box_l;
                    gw++;
                }
            }
            for (int64_t k = 0; k < pc; k++) {
                int64_t rpid = p0 + k;
                if (is_real_xy) {
                    s->dir_gp[dw++] = rpid;
                } else {
                    s->dir_gp[dw++] = gw;
                    s->g_real[gw] = rpid; s->g_sx[gw] = sx; s->g_sy[gw] = sy; s->g_sz[gw] = 0.0f;
                    s->gmin_x[gw] = s->rmin_x[rpid] + sx; s->gmax_x[gw] = s->rmax_x[rpid] + sx;
                    s->gmin_y[gw] = s->rmin_y[rpid] + sy; s->gmax_y[gw] = s->rmax_y[rpid] + sy;
                    s->gmin_z[gw] = s->rmin_z[rpid]; s->gmax_z[gw] = s->rmax_z[rpid];
                    gw++;
                }
            }
            for (int64_t k = 0; k < pc; k++) {
                int64_t rpid = p0 + k;
                if (s->rmin_z[rpid] <= s->r_list) {
                    s->dir_gp[dw++] = gw;
                    s->g_real[gw] = rpid; s->g_sx[gw] = sx; s->g_sy[gw] = sy; s->g_sz[gw] = s->box_l;
                    s->gmin_x[gw] = s->rmin_x[rpid] + sx; s->gmax_x[gw] = s->rmax_x[rpid] + sx;
                    s->gmin_y[gw] = s->rmin_y[rpid] + sy; s->gmax_y[gw] = s->rmax_y[rpid] + sy;
                    s->gmin_z[gw] = s->rmin_z[rpid] + s->box_l; s->gmax_z[gw] = s->rmax_z[rpid] + s->box_l;
                    gw++;
                }
            }
        }
    }
    pool_run(pool, fill_gpack_worker, s);

    /* Stage 3: Build 4x16 SIMD-pruned neighbor lists with dynamic retry-and-grow. */
    int64_t n_i4 = n_jpacks * 4;
    if ((size_t)n_i4 > s->cap_i4) {
        size_t nc = (size_t)n_i4 + 256;
        size_t tmp = 0;
        s->nbr_off = (int64_t *)xrealloc_aligned(s->nbr_off, &tmp, nc, sizeof(int64_t)); tmp = 0;
        s->nbr_cnt = (int64_t *)xrealloc_aligned(s->nbr_cnt, &tmp, nc, sizeof(int64_t));
        s->cap_i4 = nc;
    }

    int64_t max_per_i4 = 64;
    for (;;) {
        size_t need = (size_t)(n_i4 * max_per_i4);
        if (need > s->cap_nbr) {
            size_t tmp = 0;
            s->nbr_list = (int64_t *)xrealloc_aligned(s->nbr_list, &tmp, need, sizeof(int64_t));
            s->cap_nbr = need;
        }
        NbrBuildCtx nctx = { s, h, col_w, bin_w, max_per_i4 };
        pool_run(pool, build_nbr_worker, &nctx);
        int64_t max_seen = 0;
        for (int64_t ic = 0; ic < n_i4; ic++) {
            if (s->nbr_cnt[ic] > max_seen) max_seen = s->nbr_cnt[ic];
        }
        if (max_seen <= max_per_i4) break;
        max_per_i4 = max_i64(max_seen + 16, max_per_i4 * 2);
    }

    /* Size per-slab / per-worker force buffer. */
    if (s->use_slabs) {
        int64_t max_need = 1;
        for (int64_t sl = 0; sl < s->n_slabs; sl++) {
            int64_t next_s = (sl + 1 < s->n_slabs) ? (sl + 1) : 0;
            int64_t need = (s->slab_p1[sl] - s->slab_p0[sl]) + (s->slab_p1[next_s] - s->slab_p0[next_s]);
            if (need > max_need) max_need = need;
        }
        s->f_stride = max_need;
        size_t total_wf = (size_t)(s->n_slabs * max_need);
        if (total_wf > s->cap_wf) {
            size_t tmp = 0;
            s->w_force = (Pack3 *)xrealloc_aligned(s->w_force, &tmp, total_wf, sizeof(Pack3));
            s->cap_wf = total_wf;
        }
    } else {
        s->f_stride = n_jpacks;
        size_t total_wf = (size_t)(s->n_workers * n_jpacks);
        if (total_wf > s->cap_wf) {
            size_t tmp = 0;
            s->w_force = (Pack3 *)xrealloc_aligned(s->w_force, &tmp, total_wf, sizeof(Pack3));
            s->cap_wf = total_wf;
        }
    }
}

static void refresh_ghosts_worker(int64_t w, int64_t n_workers, void *arg) {
    MdState *s = (MdState *)arg;
    int64_t n_ghosts = s->total_gpacks - s->n_jpacks;
    int64_t g0 = chunk_start(w, n_workers, n_ghosts);
    int64_t g1 = chunk_start(w + 1, n_workers, n_ghosts);
    for (int64_t gi = g0; gi < g1; gi++) {
        int64_t gp = s->n_jpacks + gi;
        int64_t rp = s->g_real[gp];
        float sx = s->g_sx[gp], sy = s->g_sy[gp], sz = s->g_sz[gp];
        Pack3 src = s->pack_pos[rp];
        int64_t cnt = s->pack_cnt[rp];
        Pack3 out;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
        for (int l = 0; l < 16; l++) {
            out.x[l] = src.x[l] + sx;
            out.y[l] = src.y[l] + sy;
            out.z[l] = src.z[l] + sz;
        }
        for (int64_t l = cnt; l < 16; l++) {
            out.x[l] = 10000.0f; out.y[l] = 10000.0f; out.z[l] = 10000.0f;
        }
        s->gpack[gp] = out;
    }
}

static void refresh_ghosts(MdState *s, ThreadPool *pool) {
    int64_t n_ghosts = s->total_gpacks - s->n_jpacks;
    if (n_ghosts <= 0) return;
    if (s->par_refresh) {
        pool_run(pool, refresh_ghosts_worker, s);
    } else {
        refresh_ghosts_worker(0, 1, s);
    }
}

/* 4x16 SIMD shifted-force LJ kernel with Newton's 3rd Law writeback. */
static void compute_forces_range_4x16(
    int64_t ic0, int64_t ic1, int64_t p_base, int64_t f_len,
    bool use_slabs, int64_t my_slab, int64_t own_cnt, int64_t ns0,
    const MdState *restrict s,
    Pack3 *restrict wf
) {
    memset(wf, 0, (size_t)f_len * sizeof(Pack3));
    const Pack3 *restrict pack_pos = s->pack_pos;
    const int64_t *restrict pack_cnt = s->pack_cnt;
    const Pack3 *restrict gpack = s->gpack;
    const int64_t *restrict g_real = s->g_real;
    const int64_t *restrict p_slab = s->p_slab;
    const int64_t *restrict nbr_off = s->nbr_off;
    const int64_t *restrict nbr_cnt = s->nbr_cnt;
    const int64_t *restrict nbr_list = s->nbr_list;

    for (int64_t ic = ic0; ic < ic1; ic++) {
        int64_t my_jp = ic / 4;
        int64_t l0 = (ic % 4) * 4;
        if (l0 >= pack_cnt[my_jp]) continue;

        Pack3 ip = pack_pos[my_jp];
        float x0 = ip.x[l0],     y0 = ip.y[l0],     z0 = ip.z[l0];
        float x1 = ip.x[l0 + 1], y1 = ip.y[l0 + 1], z1 = ip.z[l0 + 1];
        float x2 = ip.x[l0 + 2], y2 = ip.y[l0 + 2], z2 = ip.z[l0 + 2];
        float x3 = ip.x[l0 + 3], y3 = ip.y[l0 + 3], z3 = ip.z[l0 + 3];

        float fx0[16], fy0[16], fz0[16];
        float fx1[16], fy1[16], fz1[16];
        float fx2[16], fy2[16], fz2[16];
        float fx3[16], fy3[16], fz3[16];

        /* 1. Self-cluster interactions. */
        {
            Pack3 sjp = gpack[my_jp];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 16; l++) {
                float jx = sjp.x[l], jy = sjp.y[l], jz = sjp.z[l];
                float dx0 = x0 - jx, dy0 = y0 - jy, dz0 = z0 - jz;
                float r20 = fmaf(dz0, dz0, fmaf(dy0, dy0, dx0 * dx0));
                bool m0 = (r20 > 1.0e-6f) & (r20 < 6.25f);
                float c0 = m0 ? lj_coeff_div_rsqrt_inner(m0 ? r20 : 1.0f) : 0.0f;
                fx0[l] = c0 * dx0; fy0[l] = c0 * dy0; fz0[l] = c0 * dz0;

                float dx1 = x1 - jx, dy1 = y1 - jy, dz1 = z1 - jz;
                float r21 = fmaf(dz1, dz1, fmaf(dy1, dy1, dx1 * dx1));
                bool m1 = (r21 > 1.0e-6f) & (r21 < 6.25f);
                float c1 = m1 ? lj_coeff_div_rsqrt_inner(m1 ? r21 : 1.0f) : 0.0f;
                fx1[l] = c1 * dx1; fy1[l] = c1 * dy1; fz1[l] = c1 * dz1;

                float dx2 = x2 - jx, dy2 = y2 - jy, dz2 = z2 - jz;
                float r22 = fmaf(dz2, dz2, fmaf(dy2, dy2, dx2 * dx2));
                bool m2 = (r22 > 1.0e-6f) & (r22 < 6.25f);
                float c2 = m2 ? lj_coeff_div_rsqrt_inner(m2 ? r22 : 1.0f) : 0.0f;
                fx2[l] = c2 * dx2; fy2[l] = c2 * dy2; fz2[l] = c2 * dz2;

                float dx3 = x3 - jx, dy3 = y3 - jy, dz3 = z3 - jz;
                float r23 = fmaf(dz3, dz3, fmaf(dy3, dy3, dx3 * dx3));
                bool m3 = (r23 > 1.0e-6f) & (r23 < 6.25f);
                float c3 = m3 ? lj_coeff_div_rsqrt_inner(m3 ? r23 : 1.0f) : 0.0f;
                fx3[l] = c3 * dx3; fy3[l] = c3 * dy3; fz3[l] = c3 * dz3;
            }
        }

        /* 2. External half-list with Newton's 3rd Law writeback. */
        int64_t nb0 = nbr_off[ic];
        int64_t nbc = nbr_cnt[ic];
        for (int64_t k = nb0; k < nb0 + nbc; k++) {
            int64_t gp = nbr_list[k];
            Pack3 jp = gpack[gp];
            int64_t rp = g_real[gp];
            float djx[16], djy[16], djz[16];
            uint32_t any_h = 0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 16; l++) {
                float jx = jp.x[l], jy = jp.y[l], jz = jp.z[l];
                float dx0 = x0 - jx, dy0 = y0 - jy, dz0 = z0 - jz;
                float r20 = fmaf(dz0, dz0, fmaf(dy0, dy0, dx0 * dx0));
                float dx1 = x1 - jx, dy1 = y1 - jy, dz1 = z1 - jz;
                float r21 = fmaf(dz1, dz1, fmaf(dy1, dy1, dx1 * dx1));
                float dx2 = x2 - jx, dy2 = y2 - jy, dz2 = z2 - jz;
                float r22 = fmaf(dz2, dz2, fmaf(dy2, dy2, dx2 * dx2));
                float dx3 = x3 - jx, dy3 = y3 - jy, dz3 = z3 - jz;
                float r23 = fmaf(dz3, dz3, fmaf(dy3, dy3, dx3 * dx3));
                bool m0 = r20 < 6.25f, m1 = r21 < 6.25f, m2 = r22 < 6.25f, m3 = r23 < 6.25f;
                any_h |= (uint32_t)(m0 | m1 | m2 | m3);
                float c0 = m0 ? lj_coeff_div_rsqrt_inner(m0 ? r20 : 1.0f) : 0.0f;
                float c1 = m1 ? lj_coeff_div_rsqrt_inner(m1 ? r21 : 1.0f) : 0.0f;
                float c2 = m2 ? lj_coeff_div_rsqrt_inner(m2 ? r22 : 1.0f) : 0.0f;
                float c3 = m3 ? lj_coeff_div_rsqrt_inner(m3 ? r23 : 1.0f) : 0.0f;
                float tx0 = c0 * dx0, ty0 = c0 * dy0, tz0 = c0 * dz0;
                float tx1 = c1 * dx1, ty1 = c1 * dy1, tz1 = c1 * dz1;
                float tx2 = c2 * dx2, ty2 = c2 * dy2, tz2 = c2 * dz2;
                float tx3 = c3 * dx3, ty3 = c3 * dy3, tz3 = c3 * dz3;
                fx0[l] += tx0; fy0[l] += ty0; fz0[l] += tz0;
                fx1[l] += tx1; fy1[l] += ty1; fz1[l] += tz1;
                fx2[l] += tx2; fy2[l] += ty2; fz2[l] += tz2;
                fx3[l] += tx3; fy3[l] += ty3; fz3[l] += tz3;
                djx[l] = (tx0 + tx1) + (tx2 + tx3);
                djy[l] = (ty0 + ty1) + (ty2 + ty3);
                djz[l] = (tz0 + tz1) + (tz2 + tz3);
            }
            if (any_h != 0) {
                int64_t r_dst = use_slabs
                    ? ((p_slab[rp] == my_slab) ? (rp - p_base) : (own_cnt + (rp - ns0)))
                    : rp;
                Pack3 *jf = &wf[r_dst];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                for (int l = 0; l < 16; l++) {
                    jf->x[l] -= djx[l];
                    jf->y[l] -= djy[l];
                    jf->z[l] -= djz[l];
                }
            }
        }

        float sx0 = 0.0f, sy0 = 0.0f, sz0 = 0.0f;
        float sx1 = 0.0f, sy1 = 0.0f, sz1 = 0.0f;
        float sx2 = 0.0f, sy2 = 0.0f, sz2 = 0.0f;
        float sx3 = 0.0f, sy3 = 0.0f, sz3 = 0.0f;
        for (int l = 0; l < 16; l++) {
            sx0 += fx0[l]; sy0 += fy0[l]; sz0 += fz0[l];
            sx1 += fx1[l]; sy1 += fy1[l]; sz1 += fz1[l];
            sx2 += fx2[l]; sy2 += fy2[l]; sz2 += fz2[l];
            sx3 += fx3[l]; sy3 += fy3[l]; sz3 += fz3[l];
        }
        Pack3 *mf = &wf[my_jp - p_base];
        mf->x[l0]     += sx0; mf->y[l0]     += sy0; mf->z[l0]     += sz0;
        mf->x[l0 + 1] += sx1; mf->y[l0 + 1] += sy1; mf->z[l0 + 1] += sz1;
        mf->x[l0 + 2] += sx2; mf->y[l0 + 2] += sy2; mf->z[l0 + 2] += sz2;
        mf->x[l0 + 3] += sx3; mf->y[l0 + 3] += sy3; mf->z[l0 + 3] += sz3;
    }
}

static void compute_forces_slab_worker(int64_t w, int64_t n_workers, void *arg) {
    (void)n_workers;
    MdState *s = (MdState *)arg;
    if (w >= s->n_slabs) return;
    int64_t p0 = s->slab_p0[w];
    int64_t p1 = s->slab_p1[w];
    int64_t own_cnt = p1 - p0;
    int64_t next_s = (w + 1 < s->n_slabs) ? (w + 1) : 0;
    int64_t ns0 = s->slab_p0[next_s];
    int64_t next_cnt = s->slab_p1[next_s] - ns0;
    Pack3 *wf = s->w_force + w * s->f_stride;
    compute_forces_range_4x16(p0 * 4, p1 * 4, p0, own_cnt + next_cnt, true, w, own_cnt, ns0, s, wf);
}

static void compute_forces_noslab_worker(int64_t w, int64_t n_workers, void *arg) {
    MdState *s = (MdState *)arg;
    int64_t n_i4 = s->n_jpacks * 4;
    int64_t ic0 = (w * n_i4) / n_workers;
    int64_t ic1 = ((w + 1) * n_i4) / n_workers;
    Pack3 *wf = s->w_force + w * s->f_stride;
    compute_forces_range_4x16(ic0, ic1, 0, s->n_jpacks, false, 0, s->n_jpacks, 0, s, wf);
}

static void compute_forces_4x16(MdState *s, ThreadPool *pool) {
    if (s->use_slabs) {
        pool_run(pool, compute_forces_slab_worker, s);
    } else if (s->n_workers == 1) {
        compute_forces_range_4x16(0, s->n_jpacks * 4, 0, s->n_jpacks, false, 0, s->n_jpacks, 0, s, s->w_force);
    } else {
        pool_run(pool, compute_forces_noslab_worker, s);
    }
}

typedef struct {
    MdState *s;
    float dt;
    float half_dt;
    bool do_kick;
    bool do_drift;
} ReduceCtx;

static void reduce_kick_drift_worker(int64_t w, int64_t n_workers, void *arg) {
    ReduceCtx *c = (ReduceCtx *)arg;
    MdState *s = c->s;
    int64_t p0 = chunk_start(w, n_workers, s->n_jpacks);
    int64_t p1 = chunk_start(w + 1, n_workers, s->n_jpacks);
    float dt = c->dt, half_dt = c->half_dt;
    bool do_kick = c->do_kick, do_drift = c->do_drift;

    for (int64_t p = p0; p < p1; p++) {
        Pack3 f;
        if (s->use_slabs) {
            int64_t sl = s->p_slab[p];
            int64_t local_i = p - s->slab_p0[sl];
            int64_t prev_s = (sl > 0) ? (sl - 1) : (s->n_slabs - 1);
            int64_t prev_own = s->slab_p1[prev_s] - s->slab_p0[prev_s];
            const Pack3 *fo = &s->w_force[sl * s->f_stride + local_i];
            const Pack3 *fh = &s->w_force[prev_s * s->f_stride + prev_own + local_i];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 16; l++) {
                f.x[l] = fo->x[l] + fh->x[l];
                f.y[l] = fo->y[l] + fh->y[l];
                f.z[l] = fo->z[l] + fh->z[l];
            }
        } else {
            memset(&f, 0, sizeof(f));
            for (int64_t wi = 0; wi < s->n_workers; wi++) {
                const Pack3 *wf = &s->w_force[wi * s->f_stride + p];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                for (int l = 0; l < 16; l++) {
                    f.x[l] += wf->x[l];
                    f.y[l] += wf->y[l];
                    f.z[l] += wf->z[l];
                }
            }
        }

        Pack3 vel = s->pack_vel[p];
        if (do_kick) {
            Pack3 f0 = s->pack_f0[p];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 16; l++) {
                vel.x[l] = (vel.x[l] + half_dt * f0.x[l]) + half_dt * f.x[l];
                vel.y[l] = (vel.y[l] + half_dt * f0.y[l]) + half_dt * f.y[l];
                vel.z[l] = (vel.z[l] + half_dt * f0.z[l]) + half_dt * f.z[l];
            }
            s->pack_vel[p] = vel;
        }
        s->pack_f0[p] = f;

        float md2 = 0.0f;
        if (do_drift) {
            Pack3 pos = s->pack_pos[p];
            Pack3 rf = s->pack_ref[p];
            Pack3 ox, jx;
            float d2v[16];
            int64_t cnt = s->pack_cnt[p];
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 16; l++) {
                float nx = pos.x[l] + dt * (vel.x[l] + half_dt * f.x[l]);
                float ny = pos.y[l] + dt * (vel.y[l] + half_dt * f.y[l]);
                float nz = pos.z[l] + dt * (vel.z[l] + half_dt * f.z[l]);
                ox.x[l] = nx; ox.y[l] = ny; ox.z[l] = nz;
                jx.x[l] = nx; jx.y[l] = ny; jx.z[l] = nz;
                float dx = nx - rf.x[l], dy = ny - rf.y[l], dz = nz - rf.z[l];
                d2v[l] = dx * dx + dy * dy + dz * dz;
            }
            for (int64_t l = cnt; l < 16; l++) {
                ox.x[l] = -10000.0f; ox.y[l] = -10000.0f; ox.z[l] = -10000.0f;
                jx.x[l] =  10000.0f; jx.y[l] =  10000.0f; jx.z[l] =  10000.0f;
            }
            for (int64_t l = 0; l < cnt; l++) {
                if (d2v[l] > md2) md2 = d2v[l];
            }
            s->pack_pos[p] = ox;
            s->gpack[p] = jx;
        }
        s->pack_max_d2[p] = md2;
    }
}

static void unpack_to_flat(MdState *s) {
    int64_t k = 0;
    for (int64_t p = 0; p < s->n_jpacks; p++) {
        int64_t cnt = s->pack_cnt[p];
        Pack3 po = s->pack_pos[p], ve = s->pack_vel[p], fo = s->pack_f0[p];
        for (int64_t l = 0; l < cnt; l++) {
            s->px[k] = po.x[l]; s->py[k] = po.y[l]; s->pz[k] = po.z[l];
            s->vx[k] = ve.x[l]; s->vy[k] = ve.y[l]; s->vz[k] = ve.z[l];
            s->fx0[k] = fo.x[l]; s->fy0[k] = fo.y[l]; s->fz0[k] = fo.z[l];
            k++;
        }
    }
}

static double compute_pe_exact(const MdState *s) {
    const float fc = (-5234421.0f / 16384.0f) / 8192.0f;
    const float v_rc = -0.016316891f;
    const float rc = 2.5f;
    double total_pe = 0.0;
    int64_t n_i4 = s->n_jpacks * 4;
    for (int64_t ic = 0; ic < n_i4; ic++) {
        int64_t my_jp = ic / 4;
        int64_t l0 = (ic % 4) * 4;
        int64_t l1 = min_i64(l0 + 4, s->pack_cnt[my_jp]);
        if (l0 >= l1) continue;
        Pack3 ip = s->pack_pos[my_jp];
        int64_t cnt = s->pack_cnt[my_jp];
        for (int64_t a = l0; a < l1; a++) {
            float xi = ip.x[a], yi = ip.y[a], zi = ip.z[a];
            for (int64_t l = 0; l < cnt; l++) {
                float dx = xi - ip.x[l], dy = yi - ip.y[l], dz = zi - ip.z[l];
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 1.0e-6f && r2 < 6.25f) {
                    float ir = 1.0f / sqrtf(r2);
                    float ir2 = ir * ir;
                    float s6 = ir2 * ir2 * ir2;
                    total_pe += 0.5 * (double)(4.0f * s6 * (s6 - 1.0f) - v_rc + fc * (r2 * ir - rc));
                }
            }
        }
        int64_t nb0 = s->nbr_off[ic], nbc = s->nbr_cnt[ic];
        for (int64_t k = nb0; k < nb0 + nbc; k++) {
            Pack3 jp = s->gpack[s->nbr_list[k]];
            for (int64_t a = l0; a < l1; a++) {
                float xi = ip.x[a], yi = ip.y[a], zi = ip.z[a];
                for (int l = 0; l < 16; l++) {
                    float dx = xi - jp.x[l], dy = yi - jp.y[l], dz = zi - jp.z[l];
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 > 1.0e-6f && r2 < 6.25f) {
                        float ir = 1.0f / sqrtf(r2);
                        float ir2 = ir * ir;
                        float s6 = ir2 * ir2 * ir2;
                        total_pe += (double)(4.0f * s6 * (s6 - 1.0f) - v_rc + fc * (r2 * ir - rc));
                    }
                }
            }
        }
    }
    return total_pe;
}

int main(int argc, char **argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t m = bench ? 20 : 8;
    int64_t n = 4 * m * m * m;
    int64_t n_steps = bench ? 100 : 40;
    const double rho = 0.8442;
    double vol = (double)n / rho;
    double box_l64 = 10.0;
    for (int i = 0; i < 32; i++) {
        box_l64 = (2.0 * box_l64 + vol / (box_l64 * box_l64)) / 3.0;
    }
    float box_l = (float)box_l64;
    const float r_skin = 0.50f;
    const float r_list = 2.5f + r_skin;
    const float half_skin2 = (0.5f * r_skin) * (0.5f * r_skin);
    int64_t nxy = max_i64(4, (int64_t)(box_l / 2.09f));
    int64_t nz_fine = max_i64(8, (int64_t)(box_l / 1.0f));
    int64_t n_workers = detect_threads();
    float col_w = box_l / (float)nxy;
    int64_t min_cols_per_slab = (int64_t)(r_list / col_w) + 1;
    int64_t max_slabs = nxy / min_cols_per_slab;
    bool use_slabs = (n_workers >= 3 && max_slabs >= 3);
    int64_t n_slabs = use_slabs ? min_i64(n_workers, max_slabs) : 1;
    bool par_refresh = (n_workers > 1 && n_workers <= 8);

    MdState s;
    memset(&s, 0, sizeof(s));
    s.n = n; s.nxy = nxy; s.nz_fine = nz_fine;
    s.n_cols = nxy * nxy; s.n_bins = s.n_cols * nz_fine;
    s.n_workers = n_workers; s.n_slabs = n_slabs;
    s.use_slabs = use_slabs; s.par_refresh = par_refresh;
    s.box_l = box_l; s.r_list = r_list; s.half_skin2 = half_skin2;

    s.px = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.py = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.pz = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.vx = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.vy = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.vz = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.fx0 = (float *)calloc((size_t)n, sizeof(float));
    s.fy0 = (float *)calloc((size_t)n, sizeof(float));
    s.fz0 = (float *)calloc((size_t)n, sizeof(float));
    s.tpx = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tpy = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tpz = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tvx = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tvy = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tvz = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tfx = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tfy = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.tfz = (float *)xaligned_alloc(64, (size_t)n * sizeof(float));
    s.bin_id = (int64_t *)xaligned_alloc(64, (size_t)n * sizeof(int64_t));
    s.bin_cnt = (int64_t *)xaligned_alloc(64, (size_t)s.n_bins * sizeof(int64_t));
    s.bin_off = (int64_t *)xaligned_alloc(64, (size_t)s.n_bins * sizeof(int64_t));
    s.col_off = (int64_t *)xaligned_alloc(64, (size_t)s.n_cols * sizeof(int64_t));
    s.col_cnt = (int64_t *)xaligned_alloc(64, (size_t)s.n_cols * sizeof(int64_t));
    s.col_poff = (int64_t *)xaligned_alloc(64, (size_t)s.n_cols * sizeof(int64_t));
    s.col_pcnt = (int64_t *)xaligned_alloc(64, (size_t)s.n_cols * sizeof(int64_t));
    s.row_slab = (int64_t *)xaligned_alloc(64, (size_t)nxy * sizeof(int64_t));
    s.slab_p0 = (int64_t *)xaligned_alloc(64, (size_t)n_slabs * sizeof(int64_t));
    s.slab_p1 = (int64_t *)xaligned_alloc(64, (size_t)n_slabs * sizeof(int64_t));

    init_fcc_argon(&s, m);

    ThreadPool pool;
    pool_init(&pool, n_workers);

    rebuild_clusters(&s, &pool);

    const float dt = 0.005f;
    const float half_dt = 0.0025f;
    compute_forces_4x16(&s, &pool);
    double pe_init = compute_pe_exact(&s);
    double ke_init = 0.0;
    for (int64_t p = 0; p < s.n_jpacks; p++) {
        Pack3 ve = s.pack_vel[p];
        int64_t cnt = s.pack_cnt[p];
        for (int64_t l = 0; l < cnt; l++) {
            ke_init += 0.5 * ((double)ve.x[l] * ve.x[l] + (double)ve.y[l] * ve.y[l] + (double)ve.z[l] * ve.z[l]);
        }
    }
    double e_init = pe_init + ke_init;

    int64_t rebuilds = 0;
    int64_t t0 = now_ns();
    ReduceCtx rctx0 = { &s, dt, half_dt, false, true };
    pool_run(&pool, reduce_kick_drift_worker, &rctx0);

    for (int64_t step = 0; step < n_steps; step++) {
        float max_d2 = 0.0f;
        for (int64_t p = 0; p < s.n_jpacks; p++) {
            if (s.pack_max_d2[p] > max_d2) max_d2 = s.pack_max_d2[p];
        }
        if (max_d2 > half_skin2) {
            rebuilds++;
            unpack_to_flat(&s);
            rebuild_clusters(&s, &pool);
        } else {
            refresh_ghosts(&s, &pool);
        }
        compute_forces_4x16(&s, &pool);
        ReduceCtx rctx = { &s, dt, half_dt, true, (step + 1 < n_steps) };
        pool_run(&pool, reduce_kick_drift_worker, &rctx);
    }
    int64_t t1 = now_ns();

    pool_destroy(&pool);

    int64_t n_i4 = s.n_jpacks * 4;
    int64_t step_pairs = 0;
    for (int64_t ic = 0; ic < n_i4; ic++) step_pairs += (s.nbr_cnt[ic] + 1) * 64;
    int64_t total_pairs = step_pairs * n_steps;

    double pe_final = compute_pe_exact(&s);
    double ke_final = 0.0;
    double p_x = 0.0, p_y = 0.0, p_z = 0.0;
    for (int64_t p = 0; p < s.n_jpacks; p++) {
        Pack3 ve = s.pack_vel[p];
        int64_t cnt = s.pack_cnt[p];
        for (int64_t l = 0; l < cnt; l++) {
            ke_final += 0.5 * ((double)ve.x[l] * ve.x[l] + (double)ve.y[l] * ve.y[l] + (double)ve.z[l] * ve.z[l]);
            p_x += ve.x[l]; p_y += ve.y[l]; p_z += ve.z[l];
        }
    }
    double e_final = pe_final + ke_final;
    double rel_edrift = fabs(e_final - e_init) / fabs(e_init);
    double mom_per_atom = sqrt(p_x * p_x + p_y * p_y + p_z * p_z) / (double)n;
    if (mom_per_atom > 1.0e-4 || rel_edrift > 2.0e-3) {
        fprintf(stderr, "physics check failed: dE/E=%.6f |p|/N=%.7f\n", rel_edrift, mom_per_atom);
        return 4;
    }

    double elapsed_ms = (double)(t1 - t0) / 1000000.0;
    double matom_steps_s = (double)(n * n_steps) / ((double)(t1 - t0) / 1000.0);
    double gpairs_s = (double)total_pairs / (double)(t1 - t0);

    printf("molecular_dynamics ok | atoms=%lld steps=%lld reb=%lld w=%lld | %.2f ms (%.2f M atom-steps/s, %.2f G pairs/s) | dE/E=%.6f | |p|/N=%.7f\n",
           (long long)n, (long long)n_steps, (long long)rebuilds, (long long)n_workers,
           elapsed_ms, matom_steps_s, gpairs_s, rel_edrift, mom_per_atom);

    free(s.w_force); free(s.nbr_list); free(s.nbr_cnt); free(s.nbr_off);
    free(s.gmax_z); free(s.gmin_z); free(s.gmax_y); free(s.gmin_y); free(s.gmax_x); free(s.gmin_x);
    free(s.g_sz); free(s.g_sy); free(s.g_sx); free(s.g_real); free(s.gpack);
    free(s.dir_gp); free(s.gcol_cnt); free(s.gcol_off);
    free(s.pack_max_d2); free(s.rmax_z); free(s.rmin_z); free(s.rmax_y); free(s.rmin_y); free(s.rmax_x); free(s.rmin_x);
    free(s.pack_cnt); free(s.p_base); free(s.p_slab); free(s.p_col);
    free(s.pack_ref); free(s.pack_f0); free(s.pack_vel); free(s.pack_pos);
    free(s.slab_p1); free(s.slab_p0); free(s.row_slab); free(s.col_pcnt); free(s.col_poff);
    free(s.col_cnt); free(s.col_off); free(s.bin_off); free(s.bin_cnt); free(s.bin_id);
    free(s.tfz); free(s.tfy); free(s.tfx); free(s.tvz); free(s.tvy); free(s.tvx);
    free(s.tpz); free(s.tpy); free(s.tpx); free(s.fz0); free(s.fy0); free(s.fx0);
    free(s.vz); free(s.vy); free(s.vx); free(s.pz); free(s.py); free(s.px);
    return 0;
}
