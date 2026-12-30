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

#ifdef __AVX512F__
#include <immintrin.h>
#endif

typedef struct {
    alignas(64) float m[16];
    alignas(64) float i[16];
    alignas(64) float d[16];
} Col16;

typedef struct {
    alignas(64) uint32_t b[16];
} Bases16;

typedef struct {
    uint32_t b;
    float pm;
    float qm;
    float mm;
    float im;
    float dm;
    float mi;
    float ii;
    float md;
    float dd;
} ReadBase;

static inline float phmm_prior_f32(uint8_t r_base, uint8_t h_base, float p_match, float p_mis) {
    return (r_base == h_base) ? p_match : p_mis;
}

static inline float phmm_cell_m_f32(
    float prior, float mm, float im, float dm,
    float m_diag, float i_diag, float d_diag
) {
    return prior * ((mm * m_diag + im * i_diag) + dm * d_diag);
}

static inline float phmm_cell_i_f32(float mi, float ii, float m_up, float i_up) {
    return mi * m_up + ii * i_up;
}

static inline float phmm_cell_d_f32(float md, float dd, float m_left, float d_left) {
    return md * m_left + dd * d_left;
}

static inline bool phmm_needs_f64(float acc) {
    const float thresh = ((1.0f / 16777216.0f) / 16777216.0f) / (16777216.0f * 2097152.0f);
    return acc < thresh;
}

static inline double phmm_cell_m_f64(
    double prior, double mm, double im, double dm,
    double m_diag, double i_diag, double d_diag
) {
    return prior * ((mm * m_diag + im * i_diag) + dm * d_diag);
}

static inline double phmm_cell_i_f64(double mi, double ii, double m_up, double i_up) {
    return mi * m_up + ii * i_up;
}

static inline double phmm_cell_d_f64(double md, double dd, double m_left, double d_left) {
    return md * m_left + dd * d_left;
}

static void pair_hmm_read_vs_16haps(
    int64_t rlen, int64_t hlen,
    const ReadBase *restrict read,
    const Bases16 *restrict h_cols,
    Col16 *restrict row,
    float *restrict out_sum
) {
    const float init_d = 1.3292279957849159e36f / (float)hlen;
    for (int64_t j = 0; j <= hlen; j++) {
        for (int l = 0; l < 16; l++) {
            row[j].m[l] = 0.0f;
            row[j].i[l] = 0.0f;
            row[j].d[l] = init_d;
        }
    }

    int64_t i = 0;
#ifdef __AVX512F__
    const __m512 zero = _mm512_setzero_ps();
    while (i + 2 <= rlen) {
        const ReadBase r0 = read[i];
        const ReadBase r1 = read[i + 1];

        __m512 md_p = _mm512_load_ps(row[0].m);
        __m512 id_p = _mm512_load_ps(row[0].i);
        __m512 dd_p = _mm512_load_ps(row[0].d);
        _mm512_store_ps(row[0].m, zero);
        _mm512_store_ps(row[0].i, zero);
        _mm512_store_ps(row[0].d, zero);

        __m512 m0_l = zero, i0_l = zero, d0_l = zero;
        __m512 m1_l = zero, d1_l = zero;

        const __m512i r0_b = _mm512_set1_epi32((int)r0.b);
        const __m512 r0_pm = _mm512_set1_ps(r0.pm);
        const __m512 r0_qm = _mm512_set1_ps(r0.qm);
        const __m512 r0_mm = _mm512_set1_ps(r0.mm);
        const __m512 r0_im = _mm512_set1_ps(r0.im);
        const __m512 r0_dm = _mm512_set1_ps(r0.dm);
        const __m512 r0_mi = _mm512_set1_ps(r0.mi);
        const __m512 r0_ii = _mm512_set1_ps(r0.ii);
        const __m512 r0_md = _mm512_set1_ps(r0.md);
        const __m512 r0_dd = _mm512_set1_ps(r0.dd);

        const __m512i r1_b = _mm512_set1_epi32((int)r1.b);
        const __m512 r1_pm = _mm512_set1_ps(r1.pm);
        const __m512 r1_qm = _mm512_set1_ps(r1.qm);
        const __m512 r1_mm = _mm512_set1_ps(r1.mm);
        const __m512 r1_im = _mm512_set1_ps(r1.im);
        const __m512 r1_dm = _mm512_set1_ps(r1.dm);
        const __m512 r1_mi = _mm512_set1_ps(r1.mi);
        const __m512 r1_ii = _mm512_set1_ps(r1.ii);
        const __m512 r1_md = _mm512_set1_ps(r1.md);
        const __m512 r1_dd = _mm512_set1_ps(r1.dd);

        for (int64_t j = 1; j <= hlen; j++) {
            const __m512i hb = _mm512_load_si512((const __m512i *)h_cols[j - 1].b);
            const __m512 up_m = _mm512_load_ps(row[j].m);
            const __m512 up_i = _mm512_load_ps(row[j].i);
            const __m512 up_d = _mm512_load_ps(row[j].d);

            const __mmask16 eq0 = _mm512_cmpeq_epi32_mask(r0_b, hb);
            const __m512 pr0 = _mm512_mask_blend_ps(eq0, r0_qm, r0_pm);
            const __m512 nm0 = _mm512_mul_ps(
                pr0,
                _mm512_fmadd_ps(r0_dm, dd_p, _mm512_fmadd_ps(r0_im, id_p, _mm512_mul_ps(r0_mm, md_p)))
            );
            const __m512 ni0 = _mm512_fmadd_ps(r0_ii, up_i, _mm512_mul_ps(r0_mi, up_m));
            const __m512 nd0 = _mm512_fmadd_ps(r0_dd, d0_l, _mm512_mul_ps(r0_md, m0_l));

            const __mmask16 eq1 = _mm512_cmpeq_epi32_mask(r1_b, hb);
            const __m512 pr1 = _mm512_mask_blend_ps(eq1, r1_qm, r1_pm);
            const __m512 nm1 = _mm512_mul_ps(
                pr1,
                _mm512_fmadd_ps(r1_dm, d0_l, _mm512_fmadd_ps(r1_im, i0_l, _mm512_mul_ps(r1_mm, m0_l)))
            );
            const __m512 ni1 = _mm512_fmadd_ps(r1_ii, ni0, _mm512_mul_ps(r1_mi, nm0));
            const __m512 nd1 = _mm512_fmadd_ps(r1_dd, d1_l, _mm512_mul_ps(r1_md, m1_l));

            md_p = up_m; id_p = up_i; dd_p = up_d;
            m0_l = nm0;  i0_l = ni0;  d0_l = nd0;
            m1_l = nm1;  d1_l = nd1;

            _mm512_store_ps(row[j].m, nm1);
            _mm512_store_ps(row[j].i, ni1);
            _mm512_store_ps(row[j].d, nd1);
        }
        i += 2;
    }

    while (i < rlen) {
        const ReadBase r0 = read[i];
        __m512 md_p = _mm512_load_ps(row[0].m);
        __m512 id_p = _mm512_load_ps(row[0].i);
        __m512 dd_p = _mm512_load_ps(row[0].d);
        _mm512_store_ps(row[0].m, zero);
        _mm512_store_ps(row[0].i, zero);
        _mm512_store_ps(row[0].d, zero);

        __m512 m0_l = zero, d0_l = zero;
        const __m512i r0_b = _mm512_set1_epi32((int)r0.b);
        const __m512 r0_pm = _mm512_set1_ps(r0.pm);
        const __m512 r0_qm = _mm512_set1_ps(r0.qm);
        const __m512 r0_mm = _mm512_set1_ps(r0.mm);
        const __m512 r0_im = _mm512_set1_ps(r0.im);
        const __m512 r0_dm = _mm512_set1_ps(r0.dm);
        const __m512 r0_mi = _mm512_set1_ps(r0.mi);
        const __m512 r0_ii = _mm512_set1_ps(r0.ii);
        const __m512 r0_md = _mm512_set1_ps(r0.md);
        const __m512 r0_dd = _mm512_set1_ps(r0.dd);

        for (int64_t j = 1; j <= hlen; j++) {
            const __m512i hb = _mm512_load_si512((const __m512i *)h_cols[j - 1].b);
            const __m512 up_m = _mm512_load_ps(row[j].m);
            const __m512 up_i = _mm512_load_ps(row[j].i);
            const __m512 up_d = _mm512_load_ps(row[j].d);

            const __mmask16 eq0 = _mm512_cmpeq_epi32_mask(r0_b, hb);
            const __m512 pr0 = _mm512_mask_blend_ps(eq0, r0_qm, r0_pm);
            const __m512 nm0 = _mm512_mul_ps(
                pr0,
                _mm512_fmadd_ps(r0_dm, dd_p, _mm512_fmadd_ps(r0_im, id_p, _mm512_mul_ps(r0_mm, md_p)))
            );
            const __m512 ni0 = _mm512_fmadd_ps(r0_ii, up_i, _mm512_mul_ps(r0_mi, up_m));
            const __m512 nd0 = _mm512_fmadd_ps(r0_dd, d0_l, _mm512_mul_ps(r0_md, m0_l));

            md_p = up_m; id_p = up_i; dd_p = up_d;
            m0_l = nm0;  d0_l = nd0;

            _mm512_store_ps(row[j].m, nm0);
            _mm512_store_ps(row[j].i, ni0);
            _mm512_store_ps(row[j].d, nd0);
        }
        i += 1;
    }

    __m512 acc = zero;
    for (int64_t j = 1; j <= hlen; j++) {
        acc = _mm512_add_ps(acc, _mm512_add_ps(_mm512_load_ps(row[j].m), _mm512_load_ps(row[j].i)));
    }
    _mm512_storeu_ps(out_sum, acc);
#else
    while (i + 2 <= rlen) {
        const ReadBase r0 = read[i];
        const ReadBase r1 = read[i + 1];
        alignas(64) float md_p[16], id_p[16], dd_p[16];
        alignas(64) float m0_l[16] = {0}, i0_l[16] = {0}, d0_l[16] = {0};
        alignas(64) float m1_l[16] = {0}, d1_l[16] = {0};
        for (int l = 0; l < 16; l++) {
            md_p[l] = row[0].m[l]; id_p[l] = row[0].i[l]; dd_p[l] = row[0].d[l];
            row[0].m[l] = 0.0f; row[0].i[l] = 0.0f; row[0].d[l] = 0.0f;
        }
        for (int64_t j = 1; j <= hlen; j++) {
            const uint32_t *restrict hb = h_cols[j - 1].b;
            for (int l = 0; l < 16; l++) {
                float up_m = row[j].m[l], up_i = row[j].i[l], up_d = row[j].d[l];
                float pr0 = (r0.b == hb[l]) ? r0.pm : r0.qm;
                float nm0 = phmm_cell_m_f32(pr0, r0.mm, r0.im, r0.dm, md_p[l], id_p[l], dd_p[l]);
                float ni0 = phmm_cell_i_f32(r0.mi, r0.ii, up_m, up_i);
                float nd0 = phmm_cell_d_f32(r0.md, r0.dd, m0_l[l], d0_l[l]);

                float pr1 = (r1.b == hb[l]) ? r1.pm : r1.qm;
                float nm1 = phmm_cell_m_f32(pr1, r1.mm, r1.im, r1.dm, m0_l[l], i0_l[l], d0_l[l]);
                float ni1 = phmm_cell_i_f32(r1.mi, r1.ii, nm0, ni0);
                float nd1 = phmm_cell_d_f32(r1.md, r1.dd, m1_l[l], d1_l[l]);

                md_p[l] = up_m; id_p[l] = up_i; dd_p[l] = up_d;
                m0_l[l] = nm0;  i0_l[l] = ni0;  d0_l[l] = nd0;
                m1_l[l] = nm1;  d1_l[l] = nd1;
                row[j].m[l] = nm1; row[j].i[l] = ni1; row[j].d[l] = nd1;
            }
        }
        i += 2;
    }

    while (i < rlen) {
        const ReadBase r0 = read[i];
        alignas(64) float md_p[16], id_p[16], dd_p[16];
        alignas(64) float m0_l[16] = {0}, d0_l[16] = {0};
        for (int l = 0; l < 16; l++) {
            md_p[l] = row[0].m[l]; id_p[l] = row[0].i[l]; dd_p[l] = row[0].d[l];
            row[0].m[l] = 0.0f; row[0].i[l] = 0.0f; row[0].d[l] = 0.0f;
        }
        for (int64_t j = 1; j <= hlen; j++) {
            const uint32_t *restrict hb = h_cols[j - 1].b;
            for (int l = 0; l < 16; l++) {
                float up_m = row[j].m[l], up_i = row[j].i[l], up_d = row[j].d[l];
                float pr0 = (r0.b == hb[l]) ? r0.pm : r0.qm;
                float nm0 = phmm_cell_m_f32(pr0, r0.mm, r0.im, r0.dm, md_p[l], id_p[l], dd_p[l]);
                float ni0 = phmm_cell_i_f32(r0.mi, r0.ii, up_m, up_i);
                float nd0 = phmm_cell_d_f32(r0.md, r0.dd, m0_l[l], d0_l[l]);

                md_p[l] = up_m; id_p[l] = up_i; dd_p[l] = up_d;
                m0_l[l] = nm0;  d0_l[l] = nd0;
                row[j].m[l] = nm0; row[j].i[l] = ni0; row[j].d[l] = nd0;
            }
        }
        i += 1;
    }

    float acc[16] = {0};
    for (int64_t j = 1; j <= hlen; j++) {
        for (int l = 0; l < 16; l++) {
            acc[l] += row[j].m[l] + row[j].i[l];
        }
    }
    for (int l = 0; l < 16; l++) out_sum[l] = acc[l];
#endif
}

static double pair_hmm_lane_f64(
    int64_t lane, int64_t rlen, int64_t hlen,
    const ReadBase *restrict read,
    const Bases16 *restrict h_cols,
    double *restrict rm, double *restrict ri, double *restrict rd
) {
    const double init_f64 = 1.0e150;
    const double init_d = init_f64 / (double)hlen;
    for (int64_t j = 0; j <= hlen; j++) {
        rm[j] = 0.0; ri[j] = 0.0; rd[j] = init_d;
    }

    for (int64_t i = 0; i < rlen; i++) {
        const ReadBase r = read[i];
        const uint32_t rb = r.b;
        const double pm = (double)r.pm, qm = (double)r.qm;
        const double mm = (double)r.mm, im = (double)r.im, dm = (double)r.dm;
        const double mi = (double)r.mi, ii = (double)r.ii;
        const double md = (double)r.md, dd = (double)r.dd;
        double md_p = rm[0], id_p = ri[0], dd_p = rd[0];
        rm[0] = 0.0; ri[0] = 0.0; rd[0] = 0.0;
        double ml = 0.0, dl = 0.0;
        for (int64_t j = 1; j <= hlen; j++) {
            double up_m = rm[j], up_i = ri[j], up_d = rd[j];
            double pr = (rb == h_cols[j - 1].b[lane]) ? pm : qm;
            double nm = phmm_cell_m_f64(pr, mm, im, dm, md_p, id_p, dd_p);
            double ni = phmm_cell_i_f64(mi, ii, up_m, up_i);
            double nd = phmm_cell_d_f64(md, dd, ml, dl);
            md_p = up_m; id_p = up_i; dd_p = up_d;
            ml = nm; dl = nd;
            rm[j] = nm; ri[j] = ni; rd[j] = nd;
        }
    }
    double acc = 0.0;
    for (int64_t j = 1; j <= hlen; j++) {
        acc += rm[j] + ri[j];
    }
    return log10(acc) - 150.0;
}

static void fill_region_batch(
    uint64_t seed, int64_t rlen, int64_t hlen, bool force_underflow_lane0,
    ReadBase *read, Bases16 *h_cols
) {
    uint64_t st = seed;
    const float err = force_underflow_lane0 ? 0.0001f : 0.001f;
    const float pm = 1.0f - err;
    const float qm = err / 3.0f;
    for (int64_t i = 0; i < rlen; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        read[i] = (ReadBase){
            .b = (uint32_t)(st & 3ULL),
            .pm = pm, .qm = qm,
            .mm = 0.9998f, .im = 0.90f, .dm = 0.90f,
            .mi = 0.0001f, .ii = 0.10f, .md = 0.0001f, .dd = 0.10f,
        };
    }
    for (int64_t j = 0; j < hlen; j++) {
        const uint32_t rref = read[j < rlen - 1 ? j : rlen - 1].b;
        for (int l = 0; l < 16; l++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            if (force_underflow_lane0 && l == 0) {
                h_cols[j].b[l] = (rref + 1u) & 3u;
            } else {
                h_cols[j].b[l] = ((st & 15ULL) != 0ULL) ? rref : ((rref + 1u) & 3u);
            }
        }
    }
}

static void verify_kernels(void) {
    if (phmm_prior_f32(2, 2, 0.999f, 0.0003f) != 0.999f) exit(1);
    if (phmm_prior_f32(2, 1, 0.999f, 0.0003f) != 0.0003f) exit(1);
    if (!phmm_needs_f64(0.0f) || phmm_needs_f64(1.0f)) exit(2);
    float m1 = phmm_cell_m_f32(0.999f, 0.9998f, 0.9f, 0.9f, 1.0f, 0.5f, 0.25f);
    float i1 = phmm_cell_i_f32(0.0001f, 0.1f, 1.0f, 0.5f);
    float d1 = phmm_cell_d_f32(0.0001f, 0.1f, 1.0f, 0.25f);
    if (m1 <= 0.0f || i1 <= 0.0f || d1 <= 0.0f) exit(3);
    double m2 = phmm_cell_m_f64(0.999, 0.9998, 0.9, 0.9, 1.0, 0.5, 0.25);
    double i2 = phmm_cell_i_f64(0.0001, 0.1, 1.0, 0.5);
    double d2 = phmm_cell_d_f64(0.0001, 0.1, 1.0, 0.25);
    if (m2 <= 0.0 || i2 <= 0.0 || d2 <= 0.0) exit(4);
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

static int64_t clock_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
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
    int64_t rlen;
    int64_t hlen;
    int64_t n_batches;
    int64_t pool_batches;
    const ReadBase *p_rd;
    const Bases16 *p_hb;
    double *out_ll;
    int64_t *fb_cnt;
    Col16 *w_row;
    double *w_rm64;
    double *w_ri64;
    double *w_rd64;
} WorkerArgs;

static void *pair_hmm_thread(void *arg) {
    const WorkerArgs *a = (const WorkerArgs *)arg;
    const double log10_init32 = 120.0 * 0.3010299956639812;
    const int64_t b_per_w = a->n_batches / a->n_workers;
    const int64_t stride = a->hlen + 1;

    for (int64_t w = a->tid; w < a->n_workers; w += a->n_active) {
        Col16 *row = a->w_row + w * stride;
        double *rm64 = a->w_rm64 + w * stride;
        double *ri64 = a->w_ri64 + w * stride;
        double *rd64 = a->w_rd64 + w * stride;
        double *dst_w = a->out_ll + w * b_per_w * 16;
        const int64_t b0 = w * b_per_w;
        int64_t fbs = 0;
        alignas(64) float acc[16];

        for (int64_t bi = 0; bi < b_per_w; bi++) {
            const int64_t pb = (b0 + bi) % a->pool_batches;
            const ReadBase *rd = a->p_rd + pb * a->rlen;
            const Bases16 *hb = a->p_hb + pb * a->hlen;
            pair_hmm_read_vs_16haps(a->rlen, a->hlen, rd, hb, row, acc);
            const int64_t doff = bi * 16;
            for (int l = 0; l < 16; l++) {
                if (phmm_needs_f64(acc[l])) {
                    fbs += 1;
                    dst_w[doff + l] = pair_hmm_lane_f64(l, a->rlen, a->hlen, rd, hb, rm64, ri64, rd64);
                } else {
                    dst_w[doff + l] = log10((double)acc[l]) - log10_init32;
                }
            }
        }
        a->fb_cnt[w] = fbs;
    }
    return NULL;
}

int main(int argc, char **argv) {
    verify_kernels();

    const bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int64_t rlen = 128;
    const int64_t hlen = 160;
    const int64_t n_batches = bench ? 16384 : 64;
    const int64_t n_pairs = n_batches * 16;

    // 1. Accuracy & underflow-fallback self-check against exact f64 reference.
    ReadBase *t_rd = alloc_aligned64((size_t)rlen * sizeof(ReadBase));
    Bases16 *t_hb = alloc_aligned64((size_t)hlen * sizeof(Bases16));
    fill_region_batch(0x9e3779b97f4a7c15ULL, rlen, hlen, true, t_rd, t_hb);

    Col16 *row0 = alloc_aligned64((size_t)(hlen + 1) * sizeof(Col16));
    alignas(64) float acc0[16];
    pair_hmm_read_vs_16haps(rlen, hlen, t_rd, t_hb, row0, acc0);

    double *rm64_0 = alloc_aligned64((size_t)(hlen + 1) * sizeof(double));
    double *ri64_0 = alloc_aligned64((size_t)(hlen + 1) * sizeof(double));
    double *rd64_0 = alloc_aligned64((size_t)(hlen + 1) * sizeof(double));
    const double log10_init32 = 120.0 * 0.3010299956639812;
    double max_err = 0.0;
    int64_t fallback_seen = 0;
    for (int l = 0; l < 16; l++) {
        double ref_ll = pair_hmm_lane_f64(l, rlen, hlen, t_rd, t_hb, rm64_0, ri64_0, rd64_0);
        double got_ll;
        if (phmm_needs_f64(acc0[l])) {
            fallback_seen += 1;
            got_ll = pair_hmm_lane_f64(l, rlen, hlen, t_rd, t_hb, rm64_0, ri64_0, rd64_0);
        } else {
            got_ll = log10((double)acc0[l]) - log10_init32;
        }
        double err = fabs(got_ll - ref_ll);
        if (err > max_err) max_err = err;
    }
    if (fallback_seen < 1 || max_err > 1.0e-4) exit(5);

    free(t_rd); free(t_hb); free(row0);
    free(rm64_0); free(ri64_0); free(rd64_0);

    // 2. Multi-core throughput benchmark over n_batches x 16 pairs.
    const int64_t n_workers = 16;
    const int64_t pool_batches = 64;
    ReadBase *p_rd = alloc_aligned64((size_t)(pool_batches * rlen) * sizeof(ReadBase));
    Bases16 *p_hb = alloc_aligned64((size_t)(pool_batches * hlen) * sizeof(Bases16));
    for (int64_t b = 0; b < pool_batches; b++) {
        fill_region_batch(
            0x517cc1b727220a95ULL + (uint64_t)b * 0x9e3779b97f4a7c15ULL,
            rlen, hlen, false,
            p_rd + b * rlen,
            p_hb + b * hlen
        );
    }

    double *out_ll = alloc_aligned64((size_t)n_pairs * sizeof(double));
    int64_t *fb_cnt = alloc_aligned64((size_t)n_workers * sizeof(int64_t));
    Col16 *w_row = alloc_aligned64((size_t)(n_workers * (hlen + 1)) * sizeof(Col16));
    double *w_rm64 = alloc_aligned64((size_t)(n_workers * (hlen + 1)) * sizeof(double));
    double *w_ri64 = alloc_aligned64((size_t)(n_workers * (hlen + 1)) * sizeof(double));
    double *w_rd64 = alloc_aligned64((size_t)(n_workers * (hlen + 1)) * sizeof(double));

    const int n_threads = get_num_threads();
    const int n_active = n_threads < (int)n_workers ? n_threads : (int)n_workers;
    pthread_t threads[64];
    WorkerArgs args[64];

    const int64_t t0 = clock_ns();
    for (int t = 0; t < n_active; t++) {
        args[t] = (WorkerArgs){
            .tid = t,
            .n_active = n_active,
            .n_workers = n_workers,
            .rlen = rlen,
            .hlen = hlen,
            .n_batches = n_batches,
            .pool_batches = pool_batches,
            .p_rd = p_rd,
            .p_hb = p_hb,
            .out_ll = out_ll,
            .fb_cnt = fb_cnt,
            .w_row = w_row,
            .w_rm64 = w_rm64,
            .w_ri64 = w_ri64,
            .w_rd64 = w_rd64,
        };
    }
    for (int t = 1; t < n_active; t++) {
        pthread_create(&threads[t], NULL, pair_hmm_thread, &args[t]);
    }
    pair_hmm_thread(&args[0]);
    for (int t = 1; t < n_active; t++) {
        pthread_join(threads[t], NULL);
    }
    const int64_t t1 = clock_ns();

    double checksum = 0.0;
    for (int64_t i = 0; i < n_pairs; i++) checksum += out_ll[i];
    int64_t total_fb = 0;
    for (int64_t w = 0; w < n_workers; w++) total_fb += fb_cnt[w];

    const double elapsed_ms = (double)(t1 - t0) / 1000000.0;
    const double total_cells = (double)n_pairs * (double)rlen * (double)hlen;
    const double gcups = total_cells / (double)(t1 - t0);
    printf(
        "pair_hmm ok | pairs=%ld (%ldx%ld) | %.2f ms (%.1f GCUPS) | f64_fb=%ld | ref_max_err=%.7f | sum=%.1f\n",
        (long)n_pairs, (long)rlen, (long)hlen, elapsed_ms, gcups, (long)total_fb, max_err, checksum
    );

    free(p_rd); free(p_hb); free(out_ll); free(fb_cnt);
    free(w_row); free(w_rm64); free(w_ri64); free(w_rd64);
    return 0;
}
