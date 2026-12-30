// Portable C11 WFA2 affine-gap alignment & Minimap2 anchor chaining DP baseline.
// Exact workload, PRNG, and output format matching examples/wfa_align/main.goose.

#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PEN_X 4
#define PEN_O 6
#define PEN_E 2
#define WFA_NEG (-1000000)

static inline int64_t lcp_extend_u64(const uint8_t *q, const uint8_t *t, int64_t m, int64_t n, int64_t h, int64_t v) {
    while (h + 8 <= n && v + 8 <= m) {
        uint64_t wq, wt;
        memcpy(&wq, q + v, 8);
        memcpy(&wt, t + h, 8);
        uint64_t diff = wq ^ wt;
        if (diff != 0) return h + (__builtin_ctzll(diff) >> 3);
        h += 8; v += 8;
    }
    while (h < n && v < m && t[h] == q[v]) { h++; v++; }
    return h;
}

static int64_t wfa2_align_score(
    const uint8_t *q, const uint8_t *t, int64_t m, int64_t n, int64_t max_s,
    int32_t *M, int32_t *I, int32_t *D
) {
    int64_t target_k = n - m;
    const int64_t half = 64, stride = 128;
    int64_t s_lo[16], s_hi[16];
    for (int i = 0; i < 16; i++) { s_lo[i] = 1; s_hi[i] = -1; }

    int64_t h0 = lcp_extend_u64(q, t, m, n, 0, 0);
    M[half] = (int32_t)h0;
    I[half] = WFA_NEG;
    D[half] = WFA_NEG;
    s_lo[0] = 0; s_hi[0] = 0;
    if (target_k == 0 && h0 >= n) return 0;

    for (int64_t s = 1; s <= max_s; s++) {
        int64_t cur_slot = s & 15, cur = cur_slot * stride;
        int64_t sx_slot = (s - PEN_X) & 15, so_slot = (s - PEN_O - PEN_E) & 15, se_slot = (s - PEN_E) & 15;
        int64_t sx = sx_slot * stride, so = so_slot * stride, se = se_slot * stride;
        int has_x = s >= PEN_X && s_lo[sx_slot] <= s_hi[sx_slot];
        int has_o = s >= PEN_O + PEN_E && s_lo[so_slot] <= s_hi[so_slot];
        int has_e = s >= PEN_E && s_lo[se_slot] <= s_hi[se_slot];
        if (!(has_x || has_o || has_e)) { s_lo[cur_slot] = 1; s_hi[cur_slot] = -1; continue; }

        int64_t next_lo = 64, next_hi = -64;
        if (has_x) { if (s_lo[sx_slot] < next_lo) next_lo = s_lo[sx_slot]; if (s_hi[sx_slot] > next_hi) next_hi = s_hi[sx_slot]; }
        if (has_o) { if (s_lo[so_slot] - 1 < next_lo) next_lo = s_lo[so_slot] - 1; if (s_hi[so_slot] + 1 > next_hi) next_hi = s_hi[so_slot] + 1; }
        if (has_e) { if (s_lo[se_slot] - 1 < next_lo) next_lo = s_lo[se_slot] - 1; if (s_hi[se_slot] + 1 > next_hi) next_hi = s_hi[se_slot] + 1; }
        int64_t lo_k = next_lo > -half + 2 ? next_lo : -half + 2;
        int64_t hi_k = next_hi < half - 2 ? next_hi : half - 2;
        s_lo[cur_slot] = lo_k; s_hi[cur_slot] = hi_k;

        int64_t x_lo = has_x ? half + s_lo[sx_slot] : 1000, x_hi = has_x ? half + s_hi[sx_slot] : -1000;
        int64_t o_lo = has_o ? half + s_lo[so_slot] : 1000, o_hi = has_o ? half + s_hi[so_slot] : -1000;
        int64_t e_lo = has_e ? half + s_lo[se_slot] : 1000, e_hi = has_e ? half + s_hi[se_slot] : -1000;

        int64_t k_start = half + lo_k, k_end = half + hi_k + 1;
        for (int64_t dk = k_start; dk < k_end; dk++) {
            int64_t km1 = dk - 1, kp1 = dk + 1;
            int32_t mo_i = (km1 >= o_lo && km1 <= o_hi) ? M[so + km1] : WFA_NEG;
            int32_t ie = (km1 >= e_lo && km1 <= e_hi) ? I[se + km1] : WFA_NEG;
            int32_t iv_raw = mo_i >= ie ? mo_i : ie;
            int32_t iv = iv_raw >= 0 ? iv_raw + 1 : WFA_NEG;
            int32_t mo_d = (kp1 >= o_lo && kp1 <= o_hi) ? M[so + kp1] : WFA_NEG;
            int32_t de = (kp1 >= e_lo && kp1 <= e_hi) ? D[se + kp1] : WFA_NEG;
            int32_t dv = mo_d >= de ? mo_d : de;
            int32_t mx_raw = (dk >= x_lo && dk <= x_hi) ? M[sx + dk] : WFA_NEG;
            int32_t mx = mx_raw >= 0 ? mx_raw + 1 : WFA_NEG;
            int32_t id_m = iv >= dv ? iv : dv;
            int32_t mv = mx >= id_m ? mx : id_m;
            I[cur + dk] = iv; D[cur + dk] = dv; M[cur + dk] = mv;
        }
        for (int64_t dk = k_start; dk < k_end; dk++) {
            int64_t h = M[cur + dk];
            if (h >= 0) {
                int64_t diag = dk - half;
                int64_t v = h - diag;
                if (v >= 0 && v <= m && h <= n) {
                    int64_t h2 = lcp_extend_u64(q, t, m, n, h, v);
                    M[cur + dk] = (int32_t)h2;
                    if (diag == target_k && h2 >= n) return s;
                }
            }
        }
    }
    return max_s;
}

static int64_t chain_anchors(const int32_t *aq, const int32_t *ar, const int32_t *aw, int32_t *f_out, int64_t n) {
    int64_t best_overall = 0;
    for (int64_t i = 0; i < n; i++) {
        int32_t qi = aq[i], ri = ar[i], wi = aw[i];
        int32_t best = wi;
        int64_t j0 = i > 64 ? i - 64 : 0;
        for (int64_t j = j0; j < i; j++) {
            int32_t dq = qi - aq[j], dr = ri - ar[j];
            if (dq > 0 && dr > 0 && dq < 5000 && dr < 5000) {
                int32_t span = dq <= dr ? dq : dr;
                int32_t alpha = span <= wi ? span : wi;
                int32_t dd = dq >= dr ? dq - dr : dr - dq;
                int32_t pen = (dd >> 4) + (dd > 0 ? 2 : 0);
                int32_t sc = f_out[j] + alpha - pen;
                if (sc > best) best = sc;
            }
        }
        f_out[i] = best;
        if ((int64_t)best > best_overall) best_overall = best;
    }
    return best_overall;
}

static uint64_t next_u64(uint64_t *s) {
    uint64_t v = *s;
    v ^= v << 13; v ^= v >> 7; v ^= v << 17;
    *s = v;
    return v;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const uint8_t *q_buf, *t_buf;
    const int32_t *aq_buf, *ar_buf, *aw_buf;
    int64_t read_len, tile_reads, r0, r1;
    int64_t n_anc, tile_chains, c0, c1;
    int mode;
    int64_t sum;
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    int64_t s = 0;
    if (a->mode == 0) {
        int32_t M[2048], I[2048], D[2048];
        for (int64_t r = a->r0; r < a->r1; r++) {
            int64_t base = (r % a->tile_reads) * a->read_len;
            s += wfa2_align_score(a->q_buf + base, a->t_buf + base, a->read_len, a->read_len, 200, M, I, D);
        }
    } else {
        int32_t f_loc[512];
        for (int64_t c = a->c0; c < a->c1; c++) {
            int64_t base = (c % a->tile_chains) * a->n_anc;
            s += chain_anchors(a->aq_buf + base, a->ar_buf + base, a->aw_buf + base, f_loc, a->n_anc);
        }
    }
    a->sum = s;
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
    int64_t read_len = 1024;
    int64_t n_reads = bench ? 32768 : 512;
    int64_t n_anc = 512;
    int64_t n_chain_reads = bench ? 16384 : 256;
    int64_t tile_reads = n_reads < 256 ? n_reads : 256;
    int64_t tile_chains = n_chain_reads < 64 ? n_chain_reads : 64;

    const uint8_t bases[4] = {'A', 'C', 'G', 'T'};
    uint8_t *q_buf = (uint8_t *)malloc((size_t)(tile_reads * read_len));
    uint8_t *t_buf = (uint8_t *)malloc((size_t)(tile_reads * read_len));
    uint64_t seed = 0x5746413220260001ULL;
    for (int64_t r = 0; r < tile_reads; r++) {
        int64_t base = r * read_len;
        for (int64_t i = 0; i < read_len; i++) {
            uint8_t b = bases[next_u64(&seed) & 3];
            q_buf[base + i] = b; t_buf[base + i] = b;
        }
        for (int64_t k = 80; k < read_len - 1; k++) t_buf[base + k] = t_buf[base + k + 1];
        t_buf[base + read_len - 1] = 'C';
        for (int64_t k = read_len - 1; k > 160; k--) t_buf[base + k] = t_buf[base + k - 1];
        t_buf[base + 160] = 'T';
        for (int k = 0; k < 12; k++) {
            int64_t pos = (int64_t)(next_u64(&seed) % (uint64_t)read_len);
            t_buf[base + pos] = (t_buf[base + pos] == 'A') ? 'G' : 'A';
        }
    }

    int32_t *aq_buf = (int32_t *)malloc((size_t)(tile_chains * n_anc) * sizeof(int32_t));
    int32_t *ar_buf = (int32_t *)malloc((size_t)(tile_chains * n_anc) * sizeof(int32_t));
    int32_t *aw_buf = (int32_t *)malloc((size_t)(tile_chains * n_anc) * sizeof(int32_t));
    for (int64_t c = 0; c < tile_chains; c++) {
        int64_t base = c * n_anc;
        int32_t qp = 20, rp = 20;
        for (int64_t a = 0; a < n_anc; a++) {
            qp += 15 + (int32_t)(next_u64(&seed) & 31);
            rp += 15 + (int32_t)(next_u64(&seed) & 31);
            aq_buf[base + a] = qp;
            ar_buf[base + a] = rp;
            aw_buf[base + a] = 15 + (int32_t)(next_u64(&seed) & 7);
        }
    }

    int nw = get_threads();
    pthread_t th[16];
    WorkerArg args[16];

    double t0 = now_sec();
    for (int w = 0; w < nw; w++) {
        args[w].q_buf = q_buf; args[w].t_buf = t_buf;
        args[w].read_len = read_len; args[w].tile_reads = tile_reads;
        args[w].r0 = (w * n_reads) / nw; args[w].r1 = ((w + 1) * n_reads) / nw;
        args[w].mode = 0;
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }
    worker_fn(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt_wfa = now_sec() - t0;
    int64_t wfa_sum = 0;
    for (int w = 0; w < nw; w++) wfa_sum += args[w].sum;

    double t1 = now_sec();
    for (int w = 0; w < nw; w++) {
        args[w].aq_buf = aq_buf; args[w].ar_buf = ar_buf; args[w].aw_buf = aw_buf;
        args[w].n_anc = n_anc; args[w].tile_chains = tile_chains;
        args[w].c0 = (w * n_chain_reads) / nw; args[w].c1 = ((w + 1) * n_chain_reads) / nw;
        args[w].mode = 1;
        if (w > 0) pthread_create(&th[w], NULL, worker_fn, &args[w]);
    }
    worker_fn(&args[0]);
    for (int w = 1; w < nw; w++) pthread_join(th[w], NULL);
    double dt_chn = now_sec() - t1;
    int64_t chn_sum = 0;
    for (int w = 0; w < nw; w++) chn_sum += args[w].sum;

    printf("wfa_align ok | wfa2: %lldx%lldbp in %.2f ms (%.1f K reads/s) | chain: %lldx%lld in %.2f ms (%.1f M anchors/s) | wfa_sum=%lld chn_sum=%lld\n",
           (long long)n_reads, (long long)read_len, dt_wfa * 1000.0, (double)n_reads / dt_wfa / 1e3,
           (long long)n_chain_reads, (long long)n_anc, dt_chn * 1000.0, (double)(n_chain_reads * n_anc) / dt_chn / 1e6,
           (long long)wfa_sum, (long long)chn_sum);
    free(q_buf); free(t_buf); free(aq_buf); free(ar_buf); free(aw_buf);
    return 0;
}
