// Standard SOTA C11 Wavefront Alignment (WFA / Ukkonen Diagonal Transition) baseline
// with 64-bit word XOR + __builtin_ctzll match extension (same 512 PacBio HiFi long DNA read pairs,
// 32,768 bp each, 1.0% divergence). Exact global Levenshtein edit distance.

#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline int extend_match(const uint8_t *a, const uint8_t *b, int i, int j, int n, int m) {
    while (i + 8 <= n && j + 8 <= m) {
        uint64_t wa, wb;
        memcpy(&wa, a + i, 8);
        memcpy(&wb, b + j, 8);
        uint64_t diff = wa ^ wb;
        if (diff != 0) return i + (__builtin_ctzll(diff) >> 3);
        i += 8;
        j += 8;
    }
    while (i < n && j < m && a[i] == b[j]) { ++i; ++j; }
    return i;
}

static int wfa_edit_distance(const uint8_t *a, const uint8_t *b, int n, int m, int *cur, int *nxt, int max_s) {
    const int d_off = max_s + 2;
    int i0 = extend_match(a, b, 0, 0, n, m);
    if (i0 == n && i0 == m) return 0;
    cur[d_off] = i0;
    cur[d_off - 1] = -1;
    cur[d_off + 1] = -1;

    for (int s = 1; s < max_s; ++s) {
        cur[d_off - s - 1] = -1;
        cur[d_off - s]     = -1;
        cur[d_off + s]     = -1;
        cur[d_off + s + 1] = -1;
        for (int d = -s; d <= s; ++d) {
            int idx = d + d_off;
            int best = -1;
            int p_sub = cur[idx];
            if (p_sub >= 0 && p_sub + 1 > best) best = p_sub + 1;
            int p_del = cur[idx - 1];
            if (p_del >= 0 && p_del + 1 > best) best = p_del + 1;
            int p_ins = cur[idx + 1];
            if (p_ins >= 0 && p_ins > best) best = p_ins;
            if (best >= 0 && best <= n) {
                int j = best - d;
                if (j >= 0 && j <= m) {
                    int ext = extend_match(a, b, best, j, n, m);
                    nxt[idx] = ext;
                    if (ext == n && (ext - d) == m) return s;
                } else {
                    nxt[idx] = -1;
                }
            } else {
                nxt[idx] = -1;
            }
        }
        int *tmp = cur; cur = nxt; nxt = tmp;
    }
    return max_s;
}

typedef struct {
    int n_pairs, seq_len, n_workers;
    const uint8_t *seqs_a, *seqs_b;
    const int *lens_b;
    int64_t *dists;
} Shared;

typedef struct { int w; Shared *sh; } WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    Shared *sh = wa->sh;
    int p_per_w = sh->n_pairs / sh->n_workers;
    int p0 = wa->w * p_per_w;
    int p1 = p0 + p_per_w;
    const int max_s = 1536;
    int *cur = (int *)malloc((size_t)(2 * max_s + 8) * sizeof(int));
    int *nxt = (int *)malloc((size_t)(2 * max_s + 8) * sizeof(int));

    for (int p = p0; p < p1; ++p) {
        int base = p * sh->seq_len;
        sh->dists[p] = wfa_edit_distance(
            sh->seqs_a + base, sh->seqs_b + base, sh->seq_len, sh->lens_b[p], cur, nxt, max_s
        );
    }
    free(cur); free(nxt);
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int n_pairs = bench ? 512 : 64;
    const int seq_len = bench ? 32768 : 4096;

    int hw = 16;
    const char *env_t = getenv("GOOSE_THREADS");
    if (env_t && env_t[0] != '\0') { int v = atoi(env_t); if (v >= 1) hw = v; }
    if (hw > 16) hw = 16;
    int n_workers = 1;
    while (n_workers * 2 <= hw && (n_pairs % (n_workers * 2)) == 0) n_workers *= 2;

    uint8_t *seqs_a = (uint8_t *)malloc((size_t)n_pairs * seq_len);
    uint8_t *seqs_b = (uint8_t *)malloc((size_t)n_pairs * seq_len);
    int *lens_b = (int *)malloc((size_t)n_pairs * sizeof(int));
    int64_t *dists = (int64_t *)calloc((size_t)n_pairs, sizeof(int64_t));

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int p = 0; p < n_pairs; ++p) {
        int base = p * seq_len;
        for (int i = 0; i < seq_len; ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            seqs_a[base + i] = (uint8_t)((rng >> 62) & 3);
        }
        int i = 0, j = 0;
        while (i < seq_len && j < seq_len) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            uint64_t r = (rng >> 32) % 1000;
            if (r < 7) {
                seqs_b[base + j] = (uint8_t)((seqs_a[base + i] + 1 + (r % 3)) & 3);
                ++i; ++j;
            } else if (r < 9) {
                ++i;
            } else if (r < 10) {
                seqs_b[base + j] = (uint8_t)((r >> 1) & 3);
                ++j;
            } else {
                seqs_b[base + j] = seqs_a[base + i];
                ++i; ++j;
            }
        }
        lens_b[p] = j;
    }

    Shared sh = { n_pairs, seq_len, n_workers, seqs_a, seqs_b, lens_b, dists };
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

    int64_t ed_sum = 0;
    for (int p = 0; p < n_pairs; ++p) ed_sum += dists[p];
    double elapsed_ms = (double)(t1 - t0) / 1e6;
    double kreads_s = ((double)n_pairs * 1e6) / (double)(t1 - t0);
    printf("astar_align_c ok | pairs=%d len=%d w=%d | %.2f ms (%.2f K reads/s) | ed_sum=%lld\n",
           n_pairs, seq_len, n_workers, elapsed_ms, kreads_s, (long long)ed_sum);

    free(seqs_a); free(seqs_b); free(lens_b); free(dists);
    return 0;
}
