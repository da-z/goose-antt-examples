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

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

typedef struct __attribute__((aligned(64))) {
    uint8_t v[64];
} U8x64;

typedef struct __attribute__((aligned(64))) {
    int16_t v[32];
} I16x32;

typedef struct __attribute__((aligned(64))) {
    int16_t v[64];
} I16x64;

typedef struct __attribute__((aligned(64))) {
    uint64_t v[8];
} U64x8;

static void *xaligned_alloc(size_t align, size_t size) {
    if (size == 0) size = align;
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, size) != 0 || !ptr) {
        fprintf(stderr, "out of memory (%zu bytes)\n", size);
        exit(10);
    }
    return ptr;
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

static inline int64_t chunk_start(int64_t w, int64_t n_workers, int64_t total) {
    int64_t base = total / n_workers;
    int64_t rem = total % n_workers;
    return w * base + min_i64(w, rem);
}

/* Portable persistent pthread pool (zero-overhead parallel-for dispatch). */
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

/* 32-wide i16 overflow-fallback Smith-Waterman. */
static I16x32 sw_align_batch32_i16(
    const I16x32 *restrict q_soa,
    const I16x32 *restrict t_soa,
    I16x32 *restrict row,
    int64_t n,
    int16_t match_s,
    int16_t mismatch_s,
    int16_t gap
) {
    I16x32 best;
    memset(&best, 0, sizeof(best));
    memset(row, 0, (size_t)(n + 1) * sizeof(I16x32));
    for (int64_t i = 0; i < n; i++) {
        I16x32 diag;
        I16x32 left;
        memset(&diag, 0, sizeof(diag));
        memset(&left, 0, sizeof(left));
        I16x32 qv = q_soa[i];
        for (int64_t j = 0; j < n; j++) {
            I16x32 up = row[j + 1];
            I16x32 tv = t_soa[j];
            I16x32 h;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 32; l++) {
                int16_t sub = (qv.v[l] == tv.v[l]) ? match_s : mismatch_s;
                int16_t d = (int16_t)(diag.v[l] + sub);
                int16_t u = (int16_t)(up.v[l] - gap);
                int16_t lf = (int16_t)(left.v[l] - gap);
                int16_t m1 = u > lf ? u : lf;
                int16_t m2 = d > m1 ? d : m1;
                int16_t hv = m2 > 0 ? m2 : 0;
                h.v[l] = hv;
                if (hv > best.v[l]) best.v[l] = hv;
            }
            diag = up;
            left = h;
            row[j + 1] = h;
        }
    }
    return best;
}

/* 64-wide u8 8-row register-blocked Smith-Waterman (match=2, mismatch=-1, gap=2). */
#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline __m512i sw_step64_avx512(
    __m512i diag, __m512i up, __m512i left, __m512i q, __m512i t,
    __m512i v_match, __m512i v_mm, __m512i v_gap
) {
    __mmask64 eq = _mm512_cmpeq_epi8_mask(q, t);
    __m512i d_mm = _mm512_subs_epu8(diag, v_mm);
    __m512i d = _mm512_mask_adds_epu8(d_mm, eq, diag, v_match);
    __m512i ul_max = _mm512_max_epu8(up, left);
    __m512i ul = _mm512_subs_epu8(ul_max, v_gap);
    return _mm512_max_epu8(d, ul);
}

static U8x64 sw_align_batch64_u8(
    const U8x64 *restrict q_soa,
    const U8x64 *restrict t_soa,
    U8x64 *restrict row,
    int64_t n
) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_match = _mm512_set1_epi8(2);
    const __m512i v_mm = _mm512_set1_epi8(1);
    const __m512i v_gap = _mm512_set1_epi8(2);
    __m512i best = zero;
    memset(row, 0, (size_t)(n + 1) * sizeof(U8x64));

    int64_t i = 0;
    while (i + 8 <= n) {
        __m512i q0 = _mm512_load_si512(&q_soa[i + 0]);
        __m512i q1 = _mm512_load_si512(&q_soa[i + 1]);
        __m512i q2 = _mm512_load_si512(&q_soa[i + 2]);
        __m512i q3 = _mm512_load_si512(&q_soa[i + 3]);
        __m512i q4 = _mm512_load_si512(&q_soa[i + 4]);
        __m512i q5 = _mm512_load_si512(&q_soa[i + 5]);
        __m512i q6 = _mm512_load_si512(&q_soa[i + 6]);
        __m512i q7 = _mm512_load_si512(&q_soa[i + 7]);
        __m512i d0 = zero, d1 = zero, d2 = zero, d3 = zero;
        __m512i d4 = zero, d5 = zero, d6 = zero, d7 = zero;
        __m512i l0 = zero, l1 = zero, l2 = zero, l3 = zero;
        __m512i l4 = zero, l5 = zero, l6 = zero, l7 = zero;

        for (int64_t j = 0; j < n; j++) {
            __m512i tv = _mm512_load_si512(&t_soa[j]);
            __m512i u0 = _mm512_load_si512(&row[j + 1]);
            __m512i h0 = sw_step64_avx512(d0, u0, l0, q0, tv, v_match, v_mm, v_gap); d0 = u0; l0 = h0;
            __m512i h1 = sw_step64_avx512(d1, h0, l1, q1, tv, v_match, v_mm, v_gap); d1 = h0; l1 = h1;
            __m512i h2 = sw_step64_avx512(d2, h1, l2, q2, tv, v_match, v_mm, v_gap); d2 = h1; l2 = h2;
            __m512i h3 = sw_step64_avx512(d3, h2, l3, q3, tv, v_match, v_mm, v_gap); d3 = h2; l3 = h3;
            __m512i h4 = sw_step64_avx512(d4, h3, l4, q4, tv, v_match, v_mm, v_gap); d4 = h3; l4 = h4;
            __m512i h5 = sw_step64_avx512(d5, h4, l5, q5, tv, v_match, v_mm, v_gap); d5 = h4; l5 = h5;
            __m512i h6 = sw_step64_avx512(d6, h5, l6, q6, tv, v_match, v_mm, v_gap); d6 = h5; l6 = h6;
            __m512i h7 = sw_step64_avx512(d7, h6, l7, q7, tv, v_match, v_mm, v_gap); d7 = h6; l7 = h7;
            _mm512_store_si512(&row[j + 1], h7);
            __m512i m03 = _mm512_max_epu8(_mm512_max_epu8(h0, h1), _mm512_max_epu8(h2, h3));
            __m512i m47 = _mm512_max_epu8(_mm512_max_epu8(h4, h5), _mm512_max_epu8(h6, h7));
            best = _mm512_max_epu8(best, _mm512_max_epu8(m03, m47));
        }
        i += 8;
    }
    while (i < n) {
        __m512i q0 = _mm512_load_si512(&q_soa[i]);
        __m512i d0 = zero, l0 = zero;
        for (int64_t j = 0; j < n; j++) {
            __m512i tv = _mm512_load_si512(&t_soa[j]);
            __m512i u0 = _mm512_load_si512(&row[j + 1]);
            __m512i h0 = sw_step64_avx512(d0, u0, l0, q0, tv, v_match, v_mm, v_gap);
            d0 = u0; l0 = h0;
            _mm512_store_si512(&row[j + 1], h0);
            best = _mm512_max_epu8(best, h0);
        }
        i += 1;
    }
    U8x64 out;
    _mm512_store_si512(&out, best);
    return out;
}
#else
static inline U8x64 sw_step64_portable(U8x64 diag, U8x64 up, U8x64 left, U8x64 q, U8x64 t) {
    U8x64 out;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (int l = 0; l < 64; l++) {
        uint8_t dl = diag.v[l];
        uint8_t d_mm = dl >= 1 ? (uint8_t)(dl - 1) : 0;
        uint8_t d_m = dl <= 253 ? (uint8_t)(dl + 2) : 255;
        uint8_t d = (q.v[l] == t.v[l]) ? d_m : d_mm;
        uint8_t ul_max = up.v[l] > left.v[l] ? up.v[l] : left.v[l];
        uint8_t ul = ul_max >= 2 ? (uint8_t)(ul_max - 2) : 0;
        out.v[l] = d > ul ? d : ul;
    }
    return out;
}

static U8x64 sw_align_batch64_u8(
    const U8x64 *restrict q_soa,
    const U8x64 *restrict t_soa,
    U8x64 *restrict row,
    int64_t n
) {
    U8x64 best;
    memset(&best, 0, sizeof(best));
    memset(row, 0, (size_t)(n + 1) * sizeof(U8x64));
    U8x64 zero;
    memset(&zero, 0, sizeof(zero));

    int64_t i = 0;
    while (i + 8 <= n) {
        U8x64 q0 = q_soa[i + 0], q1 = q_soa[i + 1], q2 = q_soa[i + 2], q3 = q_soa[i + 3];
        U8x64 q4 = q_soa[i + 4], q5 = q_soa[i + 5], q6 = q_soa[i + 6], q7 = q_soa[i + 7];
        U8x64 d0 = zero, d1 = zero, d2 = zero, d3 = zero;
        U8x64 d4 = zero, d5 = zero, d6 = zero, d7 = zero;
        U8x64 l0 = zero, l1 = zero, l2 = zero, l3 = zero;
        U8x64 l4 = zero, l5 = zero, l6 = zero, l7 = zero;
        for (int64_t j = 0; j < n; j++) {
            U8x64 tv = t_soa[j];
            U8x64 u0 = row[j + 1];
            U8x64 h0 = sw_step64_portable(d0, u0, l0, q0, tv); d0 = u0; l0 = h0;
            U8x64 h1 = sw_step64_portable(d1, h0, l1, q1, tv); d1 = h0; l1 = h1;
            U8x64 h2 = sw_step64_portable(d2, h1, l2, q2, tv); d2 = h1; l2 = h2;
            U8x64 h3 = sw_step64_portable(d3, h2, l3, q3, tv); d3 = h2; l3 = h3;
            U8x64 h4 = sw_step64_portable(d4, h3, l4, q4, tv); d4 = h3; l4 = h4;
            U8x64 h5 = sw_step64_portable(d5, h4, l5, q5, tv); d5 = h4; l5 = h5;
            U8x64 h6 = sw_step64_portable(d6, h5, l6, q6, tv); d6 = h5; l6 = h6;
            U8x64 h7 = sw_step64_portable(d7, h6, l7, q7, tv); d7 = h6; l7 = h7;
            row[j + 1] = h7;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 64; l++) {
                uint8_t m01 = h0.v[l] > h1.v[l] ? h0.v[l] : h1.v[l];
                uint8_t m23 = h2.v[l] > h3.v[l] ? h2.v[l] : h3.v[l];
                uint8_t m45 = h4.v[l] > h5.v[l] ? h4.v[l] : h5.v[l];
                uint8_t m67 = h6.v[l] > h7.v[l] ? h6.v[l] : h7.v[l];
                uint8_t m03 = m01 > m23 ? m01 : m23;
                uint8_t m47 = m45 > m67 ? m45 : m67;
                uint8_t m07 = m03 > m47 ? m03 : m47;
                if (m07 > best.v[l]) best.v[l] = m07;
            }
        }
        i += 8;
    }
    while (i < n) {
        U8x64 q0 = q_soa[i];
        U8x64 d0 = zero, l0 = zero;
        for (int64_t j = 0; j < n; j++) {
            U8x64 u0 = row[j + 1];
            U8x64 h0 = sw_step64_portable(d0, u0, l0, q0, t_soa[j]);
            d0 = u0; l0 = h0;
            row[j + 1] = h0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 64; l++) {
                if (h0.v[l] > best.v[l]) best.v[l] = h0.v[l];
            }
        }
        i += 1;
    }
    return best;
}
#endif

static int64_t sw_fallback_batch64_i16(
    const U8x64 *restrict q_soa,
    const U8x64 *restrict t_soa,
    U8x64 res_u8,
    I16x32 *restrict q32,
    I16x32 *restrict t32,
    I16x32 *restrict row32,
    int64_t n,
    I16x64 *out
) {
    int64_t ovf_lo = 0, ovf_hi = 0;
    for (int l = 0; l < 32; l++) {
        out->v[l] = res_u8.v[l];
        if (res_u8.v[l] >= 253) ovf_lo++;
    }
    for (int l = 32; l < 64; l++) {
        out->v[l] = res_u8.v[l];
        if (res_u8.v[l] >= 253) ovf_hi++;
    }
    if (ovf_lo > 0) {
        for (int64_t k = 0; k < n; k++) {
            for (int l = 0; l < 32; l++) {
                q32[k].v[l] = q_soa[k].v[l];
                t32[k].v[l] = t_soa[k].v[l];
            }
        }
        I16x32 exact = sw_align_batch32_i16(q32, t32, row32, n, 2, -1, 2);
        for (int l = 0; l < 32; l++) out->v[l] = exact.v[l];
    }
    if (ovf_hi > 0) {
        for (int64_t k = 0; k < n; k++) {
            for (int l = 0; l < 32; l++) {
                q32[k].v[l] = q_soa[k].v[32 + l];
                t32[k].v[l] = t_soa[k].v[32 + l];
            }
        }
        I16x32 exact = sw_align_batch32_i16(q32, t32, row32, n, 2, -1, 2);
        for (int l = 0; l < 32; l++) out->v[32 + l] = exact.v[l];
    }
    return ovf_lo + ovf_hi;
}

/* 2-stream interleaved 8-wide Myers 64-bit bit-parallel edit distance. */
#if defined(__AVX512F__)
static inline __m512i myers_eq_select8_avx512(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, __m512i w0, __m512i w1
) {
#if defined(__AVX512DQ__)
    __mmask8 b0 = _mm512_movepi64_mask(w0);
    __mmask8 b1 = _mm512_movepi64_mask(w1);
#else
    const __m512i zero = _mm512_setzero_si512();
    __mmask8 b0 = _mm512_cmplt_epi64_mask(w0, zero);
    __mmask8 b1 = _mm512_cmplt_epi64_mask(w1, zero);
#endif
    __m512i e01 = _mm512_mask_blend_epi64(b0, p0, p1);
    __m512i e23 = _mm512_mask_blend_epi64(b0, p2, p3);
    return _mm512_mask_blend_epi64(b1, e01, e23);
}

static inline void myers_advance8_avx512(
    __m512i *pv, __m512i *mv, __m512i *sc, __m512i eq, __m512i ones
) {
    __m512i p = *pv;
    __m512i m = *mv;
    __m512i xv = _mm512_or_si512(eq, m);
    __m512i xh = _mm512_or_si512(_mm512_xor_si512(_mm512_add_epi64(_mm512_and_si512(eq, p), p), p), eq);
    __m512i ph = _mm512_ternarylogic_epi64(m, xh, p, 0xF1); /* m | ~(xh | p) */
    __m512i mh = _mm512_and_si512(p, xh);
    __m512i ph_s = _mm512_or_si512(_mm512_slli_epi64(ph, 1), ones);
    __m512i mh_s = _mm512_slli_epi64(mh, 1);
    *pv = _mm512_ternarylogic_epi64(mh_s, xv, ph_s, 0xF1); /* mh_s | ~(xv | ph_s) */
    *mv = _mm512_and_si512(ph_s, xv);
    *sc = _mm512_sub_epi64(_mm512_add_epi64(*sc, _mm512_srli_epi64(ph, 63)), _mm512_srli_epi64(mh, 63));
}

static void myers_batch16(
    U64x8 p0a_s, U64x8 p1a_s, U64x8 p2a_s, U64x8 p3a_s,
    const U64x8 *restrict tb0a, const U64x8 *restrict tb1a,
    U64x8 p0b_s, U64x8 p1b_s, U64x8 p2b_s, U64x8 p3b_s,
    const U64x8 *restrict tb0b, const U64x8 *restrict tb1b,
    int64_t n_words,
    U64x8 *out_a, U64x8 *out_b
) {
    __m512i p0a = _mm512_load_si512(&p0a_s), p1a = _mm512_load_si512(&p1a_s);
    __m512i p2a = _mm512_load_si512(&p2a_s), p3a = _mm512_load_si512(&p3a_s);
    __m512i p0b = _mm512_load_si512(&p0b_s), p1b = _mm512_load_si512(&p1b_s);
    __m512i p2b = _mm512_load_si512(&p2b_s), p3b = _mm512_load_si512(&p3b_s);
    __m512i pva = _mm512_set1_epi64(-1LL), mva = _mm512_setzero_si512(), sca = _mm512_set1_epi64(64);
    __m512i pvb = _mm512_set1_epi64(-1LL), mvb = _mm512_setzero_si512(), scb = _mm512_set1_epi64(64);
    const __m512i ones = _mm512_set1_epi64(1);

    for (int64_t w = 0; w < n_words; w++) {
        __m512i w0a = _mm512_load_si512(&tb0a[w]);
        __m512i w1a = _mm512_load_si512(&tb1a[w]);
        __m512i w0b = _mm512_load_si512(&tb0b[w]);
        __m512i w1b = _mm512_load_si512(&tb1b[w]);
        for (int b = 0; b < 64; b++) {
            __m512i eqa = myers_eq_select8_avx512(p0a, p1a, p2a, p3a, w0a, w1a);
            __m512i eqb = myers_eq_select8_avx512(p0b, p1b, p2b, p3b, w0b, w1b);
            w0a = _mm512_add_epi64(w0a, w0a);
            w1a = _mm512_add_epi64(w1a, w1a);
            w0b = _mm512_add_epi64(w0b, w0b);
            w1b = _mm512_add_epi64(w1b, w1b);
            myers_advance8_avx512(&pva, &mva, &sca, eqa, ones);
            myers_advance8_avx512(&pvb, &mvb, &scb, eqb, ones);
        }
    }
    _mm512_store_si512(out_a, sca);
    _mm512_store_si512(out_b, scb);
}
#else
static void myers_batch16(
    U64x8 p0a, U64x8 p1a, U64x8 p2a, U64x8 p3a,
    const U64x8 *restrict tb0a, const U64x8 *restrict tb1a,
    U64x8 p0b, U64x8 p1b, U64x8 p2b, U64x8 p3b,
    const U64x8 *restrict tb0b, const U64x8 *restrict tb1b,
    int64_t n_words,
    U64x8 *out_a, U64x8 *out_b
) {
    U64x8 pva, mva, sca, pvb, mvb, scb;
    for (int l = 0; l < 8; l++) {
        pva.v[l] = ~0ULL; mva.v[l] = 0ULL; sca.v[l] = 64ULL;
        pvb.v[l] = ~0ULL; mvb.v[l] = 0ULL; scb.v[l] = 64ULL;
    }
    for (int64_t w = 0; w < n_words; w++) {
        U64x8 w0a = tb0a[w], w1a = tb1a[w];
        U64x8 w0b = tb0b[w], w1b = tb1b[w];
        for (int b = 0; b < 64; b++) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int l = 0; l < 8; l++) {
                bool b0a = (int64_t)w0a.v[l] < 0;
                bool b1a = (int64_t)w1a.v[l] < 0;
                uint64_t eqa = b1a ? (b0a ? p3a.v[l] : p2a.v[l]) : (b0a ? p1a.v[l] : p0a.v[l]);
                w0a.v[l] += w0a.v[l];
                w1a.v[l] += w1a.v[l];
                uint64_t pa = pva.v[l], ma = mva.v[l];
                uint64_t xva = eqa | ma;
                uint64_t xha = (((eqa & pa) + pa) ^ pa) | eqa;
                uint64_t pha = ma | ~(xha | pa);
                uint64_t mha = pa & xha;
                uint64_t phsa = (pha << 1) | 1ULL;
                uint64_t mhsa = mha << 1;
                pva.v[l] = mhsa | ~(xva | phsa);
                mva.v[l] = phsa & xva;
                sca.v[l] = sca.v[l] + (pha >> 63) - (mha >> 63);

                bool b0b = (int64_t)w0b.v[l] < 0;
                bool b1b = (int64_t)w1b.v[l] < 0;
                uint64_t eqb = b1b ? (b0b ? p3b.v[l] : p2b.v[l]) : (b0b ? p1b.v[l] : p0b.v[l]);
                w0b.v[l] += w0b.v[l];
                w1b.v[l] += w1b.v[l];
                uint64_t pb = pvb.v[l], mb = mvb.v[l];
                uint64_t xvb = eqb | mb;
                uint64_t xhb = (((eqb & pb) + pb) ^ pb) | eqb;
                uint64_t phb = mb | ~(xhb | pb);
                uint64_t mhb = pb & xhb;
                uint64_t phsb = (phb << 1) | 1ULL;
                uint64_t mhsb = mhb << 1;
                pvb.v[l] = mhsb | ~(xvb | phsb);
                mvb.v[l] = phsb & xvb;
                scb.v[l] = scb.v[l] + (phb >> 63) - (mhb >> 63);
            }
        }
    }
    *out_a = sca;
    *out_b = scb;
}
#endif

/* Parallel worker tasks. */
typedef struct {
    uint8_t *out;
    int64_t n_reads;
    int64_t read_len;
    uint64_t seed;
} FillCtx;

static void fill_dna_worker(int64_t w, int64_t n_workers, void *arg) {
    FillCtx *c = (FillCtx *)arg;
    int64_t r0 = chunk_start(w, n_workers, c->n_reads);
    int64_t r1 = chunk_start(w + 1, n_workers, c->n_reads);
    for (int64_t r = r0; r < r1; r++) {
        uint8_t *dst = c->out + r * c->read_len;
        uint64_t st = c->seed ^ (((uint64_t)r + 1ULL) * 0x9e3779b97f4a7c15ULL);
        for (int64_t i = 0; i < c->read_len; i++) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            dst[i] = (uint8_t)(st & 3ULL);
        }
    }
}

typedef struct {
    const uint8_t *qs;
    const uint8_t *ts;
    U8x64 *q_soa;
    U8x64 *t_soa;
    int64_t n_batches;
    int64_t read_len;
} PackSwCtx;

static void pack_sw_worker(int64_t w, int64_t n_workers, void *arg) {
    PackSwCtx *c = (PackSwCtx *)arg;
    int64_t b0 = chunk_start(w, n_workers, c->n_batches);
    int64_t b1 = chunk_start(w + 1, n_workers, c->n_batches);
    for (int64_t b = b0; b < b1; b++) {
        U8x64 *qc = c->q_soa + b * c->read_len;
        U8x64 *tc = c->t_soa + b * c->read_len;
        for (int64_t k = 0; k < c->read_len; k++) {
            for (int l = 0; l < 64; l++) {
                qc[k].v[l] = c->qs[(b * 64 + l) * c->read_len + k];
                tc[k].v[l] = c->ts[(b * 64 + l) * c->read_len + k];
            }
        }
    }
}

typedef struct {
    const uint8_t *qs;
    const uint8_t *ts;
    U64x8 *p0, *p1, *p2, *p3;
    U64x8 *tb0, *tb1;
    int64_t n_mp;
    int64_t read_len;
    int64_t n_words;
} PackMyersCtx;

static void pack_myers_worker(int64_t w, int64_t n_workers, void *arg) {
    PackMyersCtx *c = (PackMyersCtx *)arg;
    int64_t g0 = chunk_start(w, n_workers, c->n_mp);
    int64_t g1 = chunk_start(w + 1, n_workers, c->n_mp);
    for (int64_t g = g0; g < g1; g++) {
        U64x8 a0, a1, a2, a3;
        U64x8 *b0c = c->tb0 + g * c->n_words;
        U64x8 *b1c = c->tb1 + g * c->n_words;
        for (int l = 0; l < 8; l++) {
            int64_t r = g * 8 + l;
            uint64_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
            for (int i = 0; i < 64; i++) {
                uint8_t b = c->qs[r * c->read_len + i] & 3;
                uint64_t bit = 1ULL << i;
                if (b == 0) m0 |= bit;
                else if (b == 1) m1 |= bit;
                else if (b == 2) m2 |= bit;
                else m3 |= bit;
            }
            a0.v[l] = m0; a1.v[l] = m1; a2.v[l] = m2; a3.v[l] = m3;
            for (int64_t wd = 0; wd < c->n_words; wd++) {
                uint64_t w0 = 0, w1 = 0;
                for (int j = 0; j < 64; j++) {
                    uint8_t ch = c->ts[r * c->read_len + wd * 64 + j] & 3;
                    uint64_t bpos = 1ULL << (63 - j);
                    if (ch & 1) w0 |= bpos;
                    if (ch & 2) w1 |= bpos;
                }
                b0c[wd].v[l] = w0;
                b1c[wd].v[l] = w1;
            }
        }
        c->p0[g] = a0; c->p1[g] = a1; c->p2[g] = a2; c->p3[g] = a3;
    }
}

typedef struct {
    const U8x64 *q_soa;
    const U8x64 *t_soa;
    U8x64 *row_scratch;
    I16x32 *q32_scratch;
    I16x32 *t32_scratch;
    I16x32 *r32_scratch;
    I16x64 *sw_out;
    int64_t *w_ovf;
    int64_t n_batches;
    int64_t read_len;
} SwBenchCtx;

static void sw_bench_worker(int64_t w, int64_t n_workers, void *arg) {
    SwBenchCtx *c = (SwBenchCtx *)arg;
    int64_t b0 = chunk_start(w, n_workers, c->n_batches);
    int64_t b1 = chunk_start(w + 1, n_workers, c->n_batches);
    U8x64 *row_w = c->row_scratch + w * (c->read_len + 1);
    I16x32 *q32_w = c->q32_scratch + w * c->read_len;
    I16x32 *t32_w = c->t32_scratch + w * c->read_len;
    I16x32 *r32_w = c->r32_scratch + w * (c->read_len + 1);
    int64_t local_ovf = 0;

    for (int64_t b = b0; b < b1; b++) {
        const U8x64 *q_b = c->q_soa + b * c->read_len;
        const U8x64 *t_b = c->t_soa + b * c->read_len;
        U8x64 res = sw_align_batch64_u8(q_b, t_b, row_w, c->read_len);
        uint8_t mx = 0;
        for (int l = 0; l < 64; l++) {
            if (res.v[l] > mx) mx = res.v[l];
        }
        if (mx >= 253) {
            local_ovf += sw_fallback_batch64_i16(q_b, t_b, res, q32_w, t32_w, r32_w, c->read_len, &c->sw_out[b]);
        } else {
            for (int l = 0; l < 64; l++) c->sw_out[b].v[l] = res.v[l];
        }
    }
    c->w_ovf[w] = local_ovf;
}

typedef struct {
    const U64x8 *p0, *p1, *p2, *p3;
    const U64x8 *tb0, *tb1;
    U64x8 *my_out0, *my_out1;
    int64_t n_iters;
    int64_t n_mp;
    int64_t n_words;
} MyersBenchCtx;

static void myers_bench_worker(int64_t w, int64_t n_workers, void *arg) {
    MyersBenchCtx *c = (MyersBenchCtx *)arg;
    int64_t it0 = chunk_start(w, n_workers, c->n_iters);
    int64_t it1 = chunk_start(w + 1, n_workers, c->n_iters);
    for (int64_t it = it0; it < it1; it++) {
        int64_t g0 = (it * 2) % c->n_mp;
        int64_t g1 = (it * 2 + 1) % c->n_mp;
        myers_batch16(
            c->p0[g0], c->p1[g0], c->p2[g0], c->p3[g0],
            c->tb0 + g0 * c->n_words, c->tb1 + g0 * c->n_words,
            c->p0[g1], c->p1[g1], c->p2[g1], c->p3[g1],
            c->tb0 + g1 * c->n_words, c->tb1 + g1 * c->n_words,
            c->n_words, &c->my_out0[it], &c->my_out1[it]
        );
    }
}

int main(int argc, char **argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    int64_t read_len = bench ? 256 : 64;
    int64_t n_workers = detect_threads();
    int64_t n_batches = bench ? 2048 : 16;
    int64_t n_reads = n_batches * 64;
    int64_t n_mp = min_i64(4096, n_reads / 8);
    int64_t n_words = read_len / 64;
    int64_t n_iters = bench ? 65536 : 16;

    ThreadPool pool;
    pool_init(&pool, n_workers);

    uint8_t *qs = (uint8_t *)xaligned_alloc(64, (size_t)(n_reads * read_len));
    uint8_t *ts = (uint8_t *)xaligned_alloc(64, (size_t)(n_reads * read_len));
    FillCtx fctx_q = { qs, n_reads, read_len, 0x123456789abcdef1ULL };
    FillCtx fctx_t = { ts, n_reads, read_len, 0xfedcba9876543211ULL };
    pool_run(&pool, fill_dna_worker, &fctx_q);
    pool_run(&pool, fill_dna_worker, &fctx_t);

    U8x64 *q_soa = (U8x64 *)xaligned_alloc(64, (size_t)(n_batches * read_len) * sizeof(U8x64));
    U8x64 *t_soa = (U8x64 *)xaligned_alloc(64, (size_t)(n_batches * read_len) * sizeof(U8x64));
    PackSwCtx psw = { qs, ts, q_soa, t_soa, n_batches, read_len };
    pool_run(&pool, pack_sw_worker, &psw);

    U64x8 *p0 = (U64x8 *)xaligned_alloc(64, (size_t)n_mp * sizeof(U64x8));
    U64x8 *p1 = (U64x8 *)xaligned_alloc(64, (size_t)n_mp * sizeof(U64x8));
    U64x8 *p2 = (U64x8 *)xaligned_alloc(64, (size_t)n_mp * sizeof(U64x8));
    U64x8 *p3 = (U64x8 *)xaligned_alloc(64, (size_t)n_mp * sizeof(U64x8));
    U64x8 *tb0 = (U64x8 *)xaligned_alloc(64, (size_t)(n_mp * n_words) * sizeof(U64x8));
    U64x8 *tb1 = (U64x8 *)xaligned_alloc(64, (size_t)(n_mp * n_words) * sizeof(U64x8));
    PackMyersCtx pmy = { qs, ts, p0, p1, p2, p3, tb0, tb1, n_mp, read_len, n_words };
    pool_run(&pool, pack_myers_worker, &pmy);

    U8x64 *row_scratch = (U8x64 *)xaligned_alloc(64, (size_t)(n_workers * (read_len + 1)) * sizeof(U8x64));
    I16x32 *q32_scratch = (I16x32 *)xaligned_alloc(64, (size_t)(n_workers * read_len) * sizeof(I16x32));
    I16x32 *t32_scratch = (I16x32 *)xaligned_alloc(64, (size_t)(n_workers * read_len) * sizeof(I16x32));
    I16x32 *r32_scratch = (I16x32 *)xaligned_alloc(64, (size_t)(n_workers * (read_len + 1)) * sizeof(I16x32));
    I16x64 *sw_out = (I16x64 *)xaligned_alloc(64, (size_t)n_batches * sizeof(I16x64));
    int64_t *w_ovf = (int64_t *)calloc((size_t)n_workers, sizeof(int64_t));

    SwBenchCtx sw_ctx = {
        q_soa, t_soa, row_scratch, q32_scratch, t32_scratch, r32_scratch,
        sw_out, w_ovf, n_batches, read_len
    };
    int64_t t0 = now_ns();
    pool_run(&pool, sw_bench_worker, &sw_ctx);
    int64_t t1 = now_ns();

    int64_t ovf_lanes = 0;
    for (int64_t w = 0; w < n_workers; w++) ovf_lanes += w_ovf[w];

    U64x8 *my_out0 = (U64x8 *)xaligned_alloc(64, (size_t)n_iters * sizeof(U64x8));
    U64x8 *my_out1 = (U64x8 *)xaligned_alloc(64, (size_t)n_iters * sizeof(U64x8));
    MyersBenchCtx my_ctx = { p0, p1, p2, p3, tb0, tb1, my_out0, my_out1, n_iters, n_mp, n_words };
    int64_t t2 = now_ns();
    pool_run(&pool, myers_bench_worker, &my_ctx);
    int64_t t3 = now_ns();

    pool_destroy(&pool);

    double sw_ms = (double)(t1 - t0) / 1000000.0;
    double sw_gcups = (double)(n_reads * read_len * read_len) / (double)(t1 - t0);
    int64_t n_myers = n_iters * 16;
    double my_ms = (double)(t3 - t2) / 1000000.0;
    double my_gcups = (double)(n_myers * 64 * read_len) / (double)(t3 - t2);

    int64_t checksum = 0;
    for (int64_t b = 0; b < n_batches; b++) {
        for (int l = 0; l < 64; l++) checksum += sw_out[b].v[l];
    }
    uint64_t my_sum = 0;
    for (int64_t k = 0; k < n_iters; k++) {
        for (int l = 0; l < 8; l++) my_sum += my_out0[k].v[l] + my_out1[k].v[l];
    }

    printf("dna_align ok | sw64: %lldx%lldx%lld in %.2f ms (%.1f GCUPS, ovf=%lld) | myers64x8: %lldx64x%lld in %.2f ms (%.1f GCUPS) | sw_sum=%lld my_sum=%llu\n",
           (long long)n_reads, (long long)read_len, (long long)read_len,
           sw_ms, sw_gcups, (long long)ovf_lanes,
           (long long)n_myers, (long long)read_len,
           my_ms, my_gcups,
           (long long)checksum, (unsigned long long)my_sum);

    free(my_out1); free(my_out0); free(w_ovf); free(sw_out);
    free(r32_scratch); free(t32_scratch); free(q32_scratch); free(row_scratch);
    free(tb1); free(tb0); free(p3); free(p2); free(p1); free(p0);
    free(t_soa); free(q_soa); free(ts); free(qs);
    return 0;
}
