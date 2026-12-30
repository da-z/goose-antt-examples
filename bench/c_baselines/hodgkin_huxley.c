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
    float v[16];
    float m[16];
    float h[16];
    float n[16];
    float i_ext[16];
    uint32_t spikes[16];
} NeuronPack16;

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

static inline float fmax32(float a, float b) { return a > b ? a : b; }
static inline float fmin32(float a, float b) { return a < b ? a : b; }

static inline float estrin4(
    float u, float u2, float u4,
    float c0, float c1, float c2, float c3, float c4
) {
    return fmaf(c4, u4, fmaf(fmaf(c3, u, c2), u2, fmaf(c1, u, c0)));
}

static inline float estrin5(
    float u, float u2, float u4,
    float c0, float c1, float c2, float c3, float c4, float c5
) {
    return fmaf(fmaf(c5, u, c4), u4, fmaf(fmaf(c3, u, c2), u2, fmaf(c1, u, c0)));
}

static inline float hh_qm(float u, float u2, float u4) {
    return fmaf(fmaf(4.13360819f, u, 7.28262695f), u2, fmaf(6.90774353f, u, 3.49980125f)) + u4;
}

static inline float hh_qh(float u, float u2, float u4) {
    return fmaf(4.68470721f + u, u4,
                fmaf(fmaf(9.04685387f, u, 8.85754143f), u2, fmaf(4.41549036f, u, 1.18029841f)));
}

static inline float hh_qn(float u, float u2) {
    return fmaf(4.8437328f + u, u2, fmaf(6.61861042f, u, 5.08839128f));
}

static inline float exp_volt_decay(float gt) {
    float x = gt * 0.00625f;
    float x2 = x * x;
    float x4 = x2 * x2;
    float q = estrin5(x, x2, x4,
                      0.99999958f, -0.99996859f, 0.49962687f,
                      -0.16502942f, 0.038357932f, -0.0051073083f);
    float h = q * q;
    return h * h;
}

static inline float gate_step_rat(float g, float p_d, float p_b, float inv_q) {
    return (g * p_d + p_b) * inv_q;
}

static inline float voltage_step_scalar(float v, float v_inf, float decay) {
    float one_m_d = 1.0f - decay;
    float raw = v * decay + v_inf * one_m_d;
    return fmax32(-77.0f, fmin32(50.0f, raw));
}

static inline void hh_step_pack16(NeuronPack16 *restrict pk) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (int l = 0; l < 16; l++) {
        float vl = pk->v[l];
        float u = (vl + 13.5f) * 0.0157480315f;
        float u2 = u * u;
        float u4 = u2 * u2;
        float qm = hh_qm(u, u2, u4);
        float qh = hh_qh(u, u2, u4);
        float qn = hh_qn(u, u2);
        float qmh = qm * qh;
        float inv_q = 1.0f / (qmh * qn);
        float iqm = (qh * qn) * inv_q;
        float iqh = (qm * qn) * inv_q;
        float iqn = qmh * inv_q;

        float pdm = estrin5(u, u2, u4, 3.24040355f, 6.019322f, 5.765828f, 2.88368479f, 0.408770277f, -0.0965018083f);
        float pbm = estrin5(u, u2, u4, 0.240111212f, 0.919442191f, 1.4904952f, 1.2732288f, 0.569656872f, 0.106013778f);
        float pdh = estrin5(u, u2, u4, 1.15401405f, 4.30053273f, 8.64015207f, 8.82792016f, 4.5675763f, 0.974009709f);
        float pbh = estrin4(u, u2, u4, 0.000155477641f, 8.8296268e-05f, 0.000112964486f, -0.000419874501f, 0.00022829809f);
        float pdn = estrin4(u, u2, u4, 5.02678121f, 6.46933264f, 4.68350164f, 0.920550907f, -0.0168496045f);
        float pbn = estrin4(u, u2, u4, 0.053310587f, 0.145128147f, 0.158284356f, 0.0813670739f, 0.0164809948f);

        float ml = gate_step_rat(pk->m[l], pdm, pbm, iqm);
        float hl = gate_step_rat(pk->h[l], pdh, pbh, iqh);
        float nl = gate_step_rat(pk->n[l], pdn, pbn, iqn);
        pk->m[l] = ml;
        pk->h[l] = hl;
        pk->n[l] = nl;

        float g_na = 120.0f * ml * ml * ml * hl;
        float n2 = nl * nl;
        float g_k = 36.0f * n2 * n2;
        float g_tot = g_na + g_k + 0.3f;
        float num = g_na * 50.0f + g_k * -77.0f + (-16.3125f) + pk->i_ext[l];
        float v_inf = fmax32(-77.0f, fmin32(50.0f, num / g_tot));
        float dv = exp_volt_decay(g_tot);
        float v_next = voltage_step_scalar(vl, v_inf, dv);
        pk->v[l] = v_next;
        if (vl < 0.0f && v_next >= 0.0f) pk->spikes[l] += 1;
    }
}

static inline void hh_step_2packs_inter(NeuronPack16 *restrict pa, NeuronPack16 *restrict pb) {
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (int l = 0; l < 16; l++) {
        float vla = pa->v[l], vlb = pb->v[l];
        float ua = (vla + 13.5f) * 0.0157480315f;
        float ub = (vlb + 13.5f) * 0.0157480315f;
        float u2a = ua * ua, u2b = ub * ub;
        float u4a = u2a * u2a, u4b = u2b * u2b;

        float qma = hh_qm(ua, u2a, u4a), qmb = hh_qm(ub, u2b, u4b);
        float qha = hh_qh(ua, u2a, u4a), qhb = hh_qh(ub, u2b, u4b);
        float qna = hh_qn(ua, u2a),      qnb = hh_qn(ub, u2b);
        float qmha = qma * qha, qmhb = qmb * qhb;
        float p_a = qmha * qna, p_b = qmhb * qnb;
        float inv_ab = 1.0f / (p_a * p_b);
        float inv_qa = p_b * inv_ab, inv_qb = p_a * inv_ab;
        float iqma = (qha * qna) * inv_qa, iqha = (qma * qna) * inv_qa, iqna = qmha * inv_qa;
        float iqmb = (qhb * qnb) * inv_qb, iqhb = (qmb * qnb) * inv_qb, iqnb = qmhb * inv_qb;

        float pdma = estrin5(ua, u2a, u4a, 3.24040355f, 6.019322f, 5.765828f, 2.88368479f, 0.408770277f, -0.0965018083f);
        float pdmb = estrin5(ub, u2b, u4b, 3.24040355f, 6.019322f, 5.765828f, 2.88368479f, 0.408770277f, -0.0965018083f);
        float pbma = estrin5(ua, u2a, u4a, 0.240111212f, 0.919442191f, 1.4904952f, 1.2732288f, 0.569656872f, 0.106013778f);
        float pbmb = estrin5(ub, u2b, u4b, 0.240111212f, 0.919442191f, 1.4904952f, 1.2732288f, 0.569656872f, 0.106013778f);
        float mla = gate_step_rat(pa->m[l], pdma, pbma, iqma);
        float mlb = gate_step_rat(pb->m[l], pdmb, pbmb, iqmb);

        float pdha = estrin5(ua, u2a, u4a, 1.15401405f, 4.30053273f, 8.64015207f, 8.82792016f, 4.5675763f, 0.974009709f);
        float pdhb = estrin5(ub, u2b, u4b, 1.15401405f, 4.30053273f, 8.64015207f, 8.82792016f, 4.5675763f, 0.974009709f);
        float pbha = estrin4(ua, u2a, u4a, 0.000155477641f, 8.8296268e-05f, 0.000112964486f, -0.000419874501f, 0.00022829809f);
        float pbhb = estrin4(ub, u2b, u4b, 0.000155477641f, 8.8296268e-05f, 0.000112964486f, -0.000419874501f, 0.00022829809f);
        float hla = gate_step_rat(pa->h[l], pdha, pbha, iqha);
        float hlb = gate_step_rat(pb->h[l], pdhb, pbhb, iqhb);

        float pdna = estrin4(ua, u2a, u4a, 5.02678121f, 6.46933264f, 4.68350164f, 0.920550907f, -0.0168496045f);
        float pdnb = estrin4(ub, u2b, u4b, 5.02678121f, 6.46933264f, 4.68350164f, 0.920550907f, -0.0168496045f);
        float pbna = estrin4(ua, u2a, u4a, 0.053310587f, 0.145128147f, 0.158284356f, 0.0813670739f, 0.0164809948f);
        float pbnb = estrin4(ub, u2b, u4b, 0.053310587f, 0.145128147f, 0.158284356f, 0.0813670739f, 0.0164809948f);
        float nla = gate_step_rat(pa->n[l], pdna, pbna, iqna);
        float nlb = gate_step_rat(pb->n[l], pdnb, pbnb, iqnb);

        pa->m[l] = mla; pa->h[l] = hla; pa->n[l] = nla;
        pb->m[l] = mlb; pb->h[l] = hlb; pb->n[l] = nlb;

        float gna_a = 120.0f * mla * mla * mla * hla;
        float gna_b = 120.0f * mlb * mlb * mlb * hlb;
        float n2a = nla * nla, n2b = nlb * nlb;
        float gk_a = 36.0f * n2a * n2a, gk_b = 36.0f * n2b * n2b;
        float gta = gna_a + gk_a + 0.3f, gtb = gna_b + gk_b + 0.3f;
        float numa = gna_a * 50.0f + gk_a * -77.0f + (-16.3125f) + pa->i_ext[l];
        float numb = gna_b * 50.0f + gk_b * -77.0f + (-16.3125f) + pb->i_ext[l];
        float inv_gt = 1.0f / (gta * gtb);
        float vinfa = fmax32(-77.0f, fmin32(50.0f, numa * (gtb * inv_gt)));
        float vinfb = fmax32(-77.0f, fmin32(50.0f, numb * (gta * inv_gt)));
        float dva = exp_volt_decay(gta), dvb = exp_volt_decay(gtb);
        float vnexta = voltage_step_scalar(vla, vinfa, dva);
        float vnextb = voltage_step_scalar(vlb, vinfb, dvb);
        pa->v[l] = vnexta;
        pb->v[l] = vnextb;
        if (vla < 0.0f && vnexta >= 0.0f) pa->spikes[l] += 1;
        if (vlb < 0.0f && vnextb >= 0.0f) pb->spikes[l] += 1;
    }
}

static NeuronPack16 make_resting_pack(float i_base, float i_step) {
    NeuronPack16 pk;
    for (int l = 0; l < 16; l++) {
        pk.v[l] = -65.0f;
        pk.m[l] = 0.0529f;
        pk.h[l] = 0.5961f;
        pk.n[l] = 0.3177f;
        pk.i_ext[l] = i_base + (float)l * i_step;
        pk.spikes[l] = 0;
    }
    return pk;
}

typedef struct {
    NeuronPack16 *pop;
    int64_t n_packs;
    int64_t n_steps;
    int64_t n_workers;
    int64_t wid;
} HhWorkerArg;

static void *hh_worker_main(void *arg) {
    HhWorkerArg *a = (HhWorkerArg *)arg;
    int64_t p0 = chunk_start(a->wid, a->n_workers, a->n_packs);
    int64_t p1 = chunk_start(a->wid + 1, a->n_workers, a->n_packs);
    NeuronPack16 *pc = a->pop + p0;
    int64_t len = p1 - p0;
    int64_t n_steps = a->n_steps;

    int64_t q = 0;
    while (q + 4 <= len) {
        NeuronPack16 pa = pc[q];
        NeuronPack16 pb = pc[q + 1];
        NeuronPack16 pc2 = pc[q + 2];
        NeuronPack16 pd = pc[q + 3];
        for (int64_t s = 0; s < n_steps; s++) {
            hh_step_2packs_inter(&pa, &pb);
            hh_step_2packs_inter(&pc2, &pd);
        }
        pc[q] = pa;
        pc[q + 1] = pb;
        pc[q + 2] = pc2;
        pc[q + 3] = pd;
        q += 4;
    }
    while (q < len) {
        NeuronPack16 pa = pc[q];
        for (int64_t s = 0; s < n_steps; s++) {
            hh_step_pack16(&pa);
        }
        pc[q] = pa;
        q += 1;
    }
    return NULL;
}

int main(int argc, char **argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);

    /* 1. Single-pack physiological probe (50 ms at dt = 0.025 ms). */
    const int64_t test_steps = 2000;
    NeuronPack16 probe = make_resting_pack(0.0f, 1.0f);
    float min_v10 = 50.0f;
    float max_v10 = -77.0f;
    for (int64_t s = 0; s < test_steps; s++) {
        hh_step_pack16(&probe);
        if (probe.v[10] < min_v10) min_v10 = probe.v[10];
        if (probe.v[10] > max_v10) max_v10 = probe.v[10];
        for (int l = 0; l < 16; l++) {
            if (probe.m[l] < 0.0f || probe.m[l] > 1.0f) return 3;
            if (probe.h[l] < 0.0f || probe.h[l] > 1.0f) return 4;
            if (probe.n[l] < 0.0f || probe.n[l] > 1.0f) return 5;
            if (probe.v[l] < -77.0f || probe.v[l] > 50.0f) return 6;
        }
    }
    if (probe.spikes[0] != 0 || probe.spikes[10] < 3 || max_v10 < 25.0f || min_v10 > -72.0f) {
        return 7;
    }

    /* 2. Multi-core 4-pack register-blocked population benchmark. */
    int64_t n_packs = bench ? 4096 : 64;
    int64_t n_steps = bench ? 2000 : 100;
    int64_t n_workers = detect_threads();
    int64_t n_neurons = n_packs * 16;

    NeuronPack16 *pop = (NeuronPack16 *)xaligned_alloc(64, (size_t)n_packs * sizeof(NeuronPack16));
    for (int64_t p = 0; p < n_packs; p++) {
        float base_i = 4.0f + (float)(p % 16) * 0.5f;
        pop[p] = make_resting_pack(base_i, 0.5f);
    }

    pthread_t *threads = NULL;
    HhWorkerArg *wargs = (HhWorkerArg *)malloc((size_t)n_workers * sizeof(HhWorkerArg));
    if (n_workers > 1) {
        threads = (pthread_t *)malloc((size_t)(n_workers - 1) * sizeof(pthread_t));
    }

    int64_t t0 = now_ns();
    for (int64_t w = 0; w < n_workers; w++) {
        wargs[w] = (HhWorkerArg){ pop, n_packs, n_steps, n_workers, w };
    }
    for (int64_t w = 1; w < n_workers; w++) {
        pthread_create(&threads[w - 1], NULL, hh_worker_main, &wargs[w]);
    }
    hh_worker_main(&wargs[0]);
    for (int64_t w = 1; w < n_workers; w++) {
        pthread_join(threads[w - 1], NULL);
    }
    int64_t t1 = now_ns();

    int64_t total_spikes = 0;
    for (int64_t p = 0; p < n_packs; p++) {
        for (int l = 0; l < 16; l++) total_spikes += pop[p].spikes[l];
    }

    double elapsed_ms = (double)(t1 - t0) / 1000000.0;
    double neuron_steps = (double)(n_neurons * n_steps);
    double mns_per_sec = neuron_steps / ((double)(t1 - t0) / 1000.0);

    printf("hodgkin_huxley ok | neurons=%lld steps=%lld | %.2f ms (%.1f M neuron-steps/s) | spikes=%lld | v10=[%.1f, %.1f] mV\n",
           (long long)n_neurons, (long long)n_steps,
           elapsed_ms, mns_per_sec, (long long)total_spikes,
           (double)min_v10, (double)max_v10);

    free(threads);
    free(wargs);
    free(pop);
    return 0;
}
