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

typedef struct {
    alignas(64) float v[16];
} Float16;

typedef struct {
    alignas(64) float f0[16];
    alignas(64) float f1[16];
    alignas(64) float f2[16];
    alignas(64) float f3[16];
    alignas(64) float f4[16];
} BoysPack16;

typedef struct {
    alignas(64) float rho[16];
    alignas(64) float sigma[16];
    alignas(64) float w[16];
} GridPack16;

typedef struct {
    alignas(64) float e_xc[16];
    alignas(64) float v_x_rho[16];
    alignas(64) float v_x_sigma[16];
} PbeOut16;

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

static inline float fma32(float a, float b, float c) {
    return fmaf(a, b, c);
}

static inline float boys_f4_pade(float t) {
    const float inv20 = (13421772.0f / 16384.0f) / 16384.0f;
    const float u = t * inv20;
    const float p6 = (8629237.0f / 8192.0f) / 16384.0f;
    const float p5 = -3063365.0f / 8388608.0f;
    const float p4 = (14933433.0f / 4096.0f) / 4096.0f;
    const float p3 = -5052819.0f / 4194304.0f;
    const float p2 = 8197777.0f / 8388608.0f;
    const float p1 = (-14588603.0f / 4096.0f) / 8192.0f;
    const float p0 = (14913081.0f / 8192.0f) / 16384.0f;
    const float p = (((((p6 * u + p5) * u + p4) * u + p3) * u + p2) * u + p1) * u + p0;
    const float q6 = 309231.0f / 128.0f;
    const float q5 = 9557513.0f / 8192.0f;
    const float q4 = 12182835.0f / 16384.0f;
    const float q3 = 564759.0f / 2048.0f;
    const float q2 = 4857471.0f / 65536.0f;
    const float q1 = 13054989.0f / 1048576.0f;
    const float q = (((((q6 * u + q5) * u + q4) * u + q3) * u + q2) * u + q1) * u + 1.0f;
    return p / q;
}

static inline float boys_downward_step(float t, float fm, float exp_neg_t, float inv_2m_minus_1) {
    return ((2.0f * t) * fm + exp_neg_t) * inv_2m_minus_1;
}

static inline float boys_asymp_f0(float inv_sqrt_t) {
    const float half_sqrt_pi = (14868421.0f / 4096.0f) / 4096.0f;
    return half_sqrt_pi * inv_sqrt_t;
}

static inline float boys_asymp_step(float f_prev, float inv_2t, float odd_factor) {
    return (odd_factor * inv_2t) * f_prev;
}

static inline float pbe_rho_guard(float rho) {
    const float rho_min = (1.0f / 1048576.0f) / 1048576.0f;
    return (rho < rho_min) ? rho_min : rho;
}

static inline float pbe_fx(float s2) {
    const float mu_over_k = (9161319.0f / 4096.0f) / 8192.0f;
    const float kappa = 6744441.0f / 8388608.0f;
    const float one_plus_k = 15133049.0f / 8388608.0f;
    const float denom = 1.0f + mu_over_k * s2;
    return one_plus_k - kappa / denom;
}

static inline float pbe_dfx_ds2(float s2) {
    const float mu_over_k = (9161319.0f / 4096.0f) / 8192.0f;
    const float mu = 1841425.0f / 8388608.0f;
    const float denom = 1.0f + mu_over_k * s2;
    return mu / (denom * denom);
}

static inline float pbe_x_energy(float rho_cbrt, float fx) {
    const float cx = -774435.0f / 1048576.0f;
    return (cx * rho_cbrt) * fx;
}

static inline float rsqrt2_f32(float x) {
    const uint32_t bits = bits_of_f32(x);
    float y = f32_of_bits(0x5f375a86u - (bits >> 1));
    const float nhx = -0.5f * x;
    y = y * fma32(nhx * y, y, 1.5f);
    y = y * fma32(nhx * y, y, 1.5f);
    return y;
}

static inline float rcbrt3_f32(float x) {
    const uint32_t bits = bits_of_f32(x);
    const uint32_t q = (bits >> 2) + (bits >> 4) + (bits >> 6) + (bits >> 8);
    float y = f32_of_bits(0x54958000u - q);
    const float c43 = 1.3333334f;
    const float nc13x = -0.33333334f * x;
    y = y * fma32(nc13x * y, y * y, c43);
    y = y * fma32(nc13x * y, y * y, c43);
    y = y * fma32(nc13x * y, y * y, c43);
    return y;
}

static inline float exp_neg_f32(float t) {
    const float tc = (t > 88.0f) ? 88.0f : t;
    const float z = fma32(tc, 1.44269504f, 12582912.0f);
    const uint32_t k = bits_of_f32(z) & 0x3fffffu;
    const float kf = z - 12582912.0f;
    const float r = fma32(-kf, 1.4286068e-6f, fma32(-kf, 0.69314575f, tc));
    const float nr = -r;
    float poly = fma32(nr, 0.008333334f, 0.041666668f);
    poly = fma32(nr, poly, 0.16666667f);
    poly = fma32(nr, poly, 0.5f);
    poly = fma32(nr, poly, 1.0f);
    poly = fma32(nr, poly, 1.0f);
    const float scale = f32_of_bits((127u - k) << 23);
    return poly * scale;
}

static inline float exp_pos_f32(float x) {
    const float xc = (x > 80.0f) ? 80.0f : x;
    const float z = fma32(xc, 1.44269504f, 12582912.0f);
    const uint32_t k = bits_of_f32(z) & 0x3fffffu;
    const float kf = z - 12582912.0f;
    const float r = fma32(-kf, 1.4286068e-6f, fma32(-kf, 0.69314575f, xc));
    float poly = fma32(r, 0.008333334f, 0.041666668f);
    poly = fma32(r, poly, 0.16666667f);
    poly = fma32(r, poly, 0.5f);
    poly = fma32(r, poly, 1.0f);
    poly = fma32(r, poly, 1.0f);
    const float scale = f32_of_bits((127u + k) << 23);
    return poly * scale;
}

static inline float log_fast_f32(float x) {
    const uint32_t bits = bits_of_f32(x);
    const uint32_t adj = bits + 0x004afb0du;
    const int32_t e_i = (int32_t)(adj >> 23) - 127;
    const float e = (float)e_i;
    const float m = f32_of_bits((adj & 0x007fffffu) + 0x3f3504f3u);
    const float z = m - 1.0f;
    const float z2 = z * z;
    const float z4 = z2 * z2;
    const float p01 = fma32(-0.5000173f, z, 1.0f);
    const float p23 = fma32(-0.24893081f, z, 0.3331503f);
    const float p45 = fma32(-0.18783911f, z, 0.20499648f);
    const float poly = fma32(fma32(0.11968722f, z2, p45), z4, fma32(p23, z2, p01));
    return fma32(e, 0.6931472f, z * poly);
}

static inline float boys_p6_estrin(float u, float u2, float u4) {
    const float a01 = fma32(-0.43477425f, u, 0.11111111f);
    const float a23 = fma32(-1.2046859f, u, 0.97725117f);
    const float a45 = fma32(-0.36518157f, u, 0.89010197f);
    return fma32(fma32(0.064292826f, u2, a45), u4, fma32(a23, u2, a01));
}

static inline float boys_q6_estrin(float u, float u2, float u4) {
    const float b01 = fma32(12.450208f, u, 1.0f);
    const float b23 = fma32(275.76123f, u, 74.119125f);
    const float b45 = fma32(1166.6886f, u, 743.58124f);
    return fma32(fma32(2415.8672f, u2, b45), u4, fma32(b23, u2, b01));
}

static inline void boys_accum_2packs(
    const float *restrict ta,
    const float *restrict tb,
    float *restrict acc
) {
#if defined(__clang__)
#pragma clang loop vectorize(enable) vectorize_width(16)
#endif
    for (int l = 0; l < 16; l++) {
        const float a = (ta[l] < 0.0f) ? 0.0f : ta[l];
        const float b = (tb[l] < 0.0f) ? 0.0f : tb[l];
        const float tsa = (a < 20.0f) ? a : 20.0f;
        const float tsb = (b < 20.0f) ? b : 20.0f;
        const float ua = tsa * 0.049999997f, ub = tsb * 0.049999997f;
        const float u2a = ua * ua, u2b = ub * ub;
        const float u4a = u2a * u2a, u4b = u2b * u2b;
        const float pa = boys_p6_estrin(ua, u2a, u4a), pb = boys_p6_estrin(ub, u2b, u4b);
        const float qa = boys_q6_estrin(ua, u2a, u4a), qb = boys_q6_estrin(ub, u2b, u4b);
        const float inv_qab = 1.0f / (qa * qb);
        const float f4sa = pa * (qb * inv_qab);
        const float f4sb = pb * (qa * inv_qab);

        const float eta = exp_neg_f32(tsa), etb = exp_neg_f32(tsb);
        const float t2a = tsa + tsa, t2b = tsb + tsb;
        const float f3sa = fma32(t2a, f4sa, eta) * 0.14285715f;
        const float f3sb = fma32(t2b, f4sb, etb) * 0.14285715f;
        const float f2sa = fma32(t2a, f3sa, eta) * 0.2f;
        const float f2sb = fma32(t2b, f3sb, etb) * 0.2f;
        const float f1sa = fma32(t2a, f2sa, eta) * 0.33333334f;
        const float f1sb = fma32(t2b, f2sb, etb) * 0.33333334f;
        const float f0sa = fma32(t2a, f1sa, eta);
        const float f0sb = fma32(t2b, f1sb, etb);

        const float tla = (a < 20.0f) ? 20.0f : a;
        const float tlb = (b < 20.0f) ? 20.0f : b;
        const float isqa = rsqrt2_f32(tla), isqb = rsqrt2_f32(tlb);
        const float i2ta = 0.5f * (isqa * isqa), i2tb = 0.5f * (isqb * isqb);
        const float f0aa = boys_asymp_f0(isqa), f0ab = boys_asymp_f0(isqb);
        const float f1aa = i2ta * f0aa, f1ab = i2tb * f0ab;
        const float f2aa = (3.0f * i2ta) * f1aa, f2ab = (3.0f * i2tb) * f1ab;
        const float f3aa = (5.0f * i2ta) * f2aa, f3ab = (5.0f * i2tb) * f2ab;
        const float f4aa = (7.0f * i2ta) * f3aa, f4ab = (7.0f * i2tb) * f3ab;

        const float sa = (a < 20.0f) ? (((f0sa + f1sa) + (f2sa + f3sa)) + f4sa)
                                     : (((f0aa + f1aa) + (f2aa + f3aa)) + f4aa);
        const float sb = (b < 20.0f) ? (((f0sb + f1sb) + (f2sb + f3sb)) + f4sb)
                                     : (((f0ab + f1ab) + (f2ab + f3ab)) + f4ab);
        acc[l] += sa + sb;
    }
}

static inline void pbe_accum_2packs(
    const GridPack16 *restrict ga,
    const GridPack16 *restrict gb,
    float *restrict acc
) {
#if defined(__clang__)
#pragma clang loop vectorize(enable) vectorize_width(16)
#endif
    for (int l = 0; l < 16; l++) {
        const float rhoa = pbe_rho_guard(ga->rho[l]);
        const float rhob = pbe_rho_guard(gb->rho[l]);
        const float siga = (ga->sigma[l] < 0.0f) ? 0.0f : ga->sigma[l];
        const float sigb = (gb->sigma[l] < 0.0f) ? 0.0f : gb->sigma[l];
        const float rca = rcbrt3_f32(rhoa), rcb = rcbrt3_f32(rhob);
        const float rc2a = rca * rca, rc2b = rcb * rcb;
        const float rc4a = rc2a * rc2a, rc4b = rc2b * rc2b;
        const float rc8a = rc4a * rc4a, rc8b = rc4b * rc4b;
        const float r13a = rhoa * rc2a, r13b = rhob * rc2b;

        const float s2a_r = 0.026121173f * siga * rc8a;
        const float s2b_r = 0.026121173f * sigb * rc8b;
        const float s2a = (s2a_r > 1.0e15f) ? 1.0e15f : s2a_r;
        const float s2b = (s2b_r > 1.0e15f) ? 1.0e15f : s2b_r;
        const float dena = fma32(0.27302858f, s2a, 1.0f);
        const float denb = fma32(0.27302858f, s2b, 1.0f);

        const float rsa = 0.6203505f * rca, rsb = 0.6203505f * rcb;
        const float sqa = rsa * rsqrt2_f32(rsa), sqb = rsb * rsqrt2_f32(rsb);
        const float q1a = 0.0621814f * fma32(sqa, fma32(1.6382f, rsa, 7.5957f), rsa * fma32(0.49294f, rsa, 3.5876f));
        const float q1b = 0.0621814f * fma32(sqb, fma32(1.6382f, rsb, 7.5957f), rsb * fma32(0.49294f, rsb, 3.5876f));

        // 4-way Montgomery batch inversion
        const float p_a = dena * q1a, p_b = denb * q1b;
        const float inv_4 = 1.0f / (p_a * p_b);
        const float inv_pa = p_b * inv_4, inv_pb = p_a * inv_4;
        const float idena = q1a * inv_pa, iq1a = dena * inv_pa;
        const float idenb = q1b * inv_pb, iq1b = denb * inv_pb;

        const float fxa = fma32(-0.804f, idena, 1.804f), fxb = fma32(-0.804f, idenb, 1.804f);
        const float dfxa = 0.21951497f * (idena * idena), dfxb = 0.21951497f * (idenb * idenb);
        const float cx_a = -0.73855877f * r13a, cx_b = -0.73855877f * r13b;
        const float exa = cx_a * fxa, exb = cx_b * fxb;
        const float vxra = (1.3333334f * cx_a) * fma32(-2.0f * s2a, dfxa, fxa);
        const float vxrb = (1.3333334f * cx_b) * fma32(-2.0f * s2b, dfxb, fxb);
        const float vxsa = cx_a * rhoa * dfxa * 0.026121173f * rc8a;
        const float vxsb = cx_b * rhob * dfxb * 0.026121173f * rc8b;

        const float ecua = -0.0621814f * fma32(0.2137f, rsa, 1.0f) * log_fast_f32(1.0f + iq1a);
        const float ecub = -0.0621814f * fma32(0.2137f, rsb, 1.0f) * log_fast_f32(1.0f + iq1b);

        const float t2a_r = 0.015867052f * siga * (rc4a * rc2a * rca);
        const float t2b_r = 0.015867052f * sigb * (rc4b * rc2b * rcb);
        const float t2a = (t2a_r > 1.0e15f) ? 1.0e15f : t2a_r;
        const float t2b = (t2b_r > 1.0e15f) ? 1.0e15f : t2b_r;
        const float e1a_r = exp_pos_f32(-ecua * 32.163968f) - 1.0f;
        const float e1b_r = exp_pos_f32(-ecub * 32.163968f) - 1.0f;
        const float e1a = (e1a_r < 1.0e-12f) ? 1.0e-12f : e1a_r;
        const float e1b = (e1b_r < 1.0e-12f) ? 1.0e-12f : e1b_r;

        const float inv_e1 = 1.0f / (e1a * e1b);
        const float aca = 2.1461263f * (e1b * inv_e1);
        const float acb = 2.1461263f * (e1a * inv_e1);
        const float at2a_r = aca * t2a, at2b_r = acb * t2b;
        const float at2a = (at2a_r > 1.0e15f) ? 1.0e15f : at2a_r;
        const float at2b = (at2b_r > 1.0e15f) ? 1.0e15f : at2b_r;
        const float hda = fma32(at2a, at2a, 1.0f + at2a);
        const float hdb = fma32(at2b, at2b, 1.0f + at2b);

        const float inv_hd = 1.0f / (hda * hdb);
        const float ina = 2.1461263f * t2a * (1.0f + at2a) * (hdb * inv_hd);
        const float inb = 2.1461263f * t2b * (1.0f + at2b) * (hda * inv_hd);
        const float ha = 0.031090691f * log_fast_f32(1.0f + ina);
        const float hb = 0.031090691f * log_fast_f32(1.0f + inb);

        const float exca = ga->w[l] * rhoa * (exa + (ecua + ha));
        const float excb = gb->w[l] * rhob * (exb + (ecub + hb));
        acc[l] += fma32(0.001f, vxra + vxsa, exca) + fma32(0.001f, vxrb + vxsb, excb);
    }
}

static BoysPack16 eval_boys_pack16(const float t_in[16]) {
    BoysPack16 out;
    for (int l = 0; l < 16; l++) {
        const float t = (t_in[l] < 0.0f) ? 0.0f : t_in[l];
        const float ts = (t < 20.0f) ? t : 20.0f;
        const float f4_s = boys_f4_pade(ts);
        const float et = exp_neg_f32(ts);
        const float f3_s = boys_downward_step(ts, f4_s, et, 0.14285715f);
        const float f2_s = boys_downward_step(ts, f3_s, et, 0.2f);
        const float f1_s = boys_downward_step(ts, f2_s, et, 0.33333334f);
        const float f0_s = boys_downward_step(ts, f1_s, et, 1.0f);

        const float tl = (t < 20.0f) ? 20.0f : t;
        const float isq = rsqrt2_f32(tl);
        const float inv_2t = 0.5f * isq * isq;
        const float f0_a = boys_asymp_f0(isq);
        const float f1_a = boys_asymp_step(f0_a, inv_2t, 1.0f);
        const float f2_a = boys_asymp_step(f1_a, inv_2t, 3.0f);
        const float f3_a = boys_asymp_step(f2_a, inv_2t, 5.0f);
        const float f4_a = boys_asymp_step(f3_a, inv_2t, 7.0f);

        const bool small = t < 20.0f;
        out.f0[l] = small ? f0_s : f0_a;
        out.f1[l] = small ? f1_s : f1_a;
        out.f2[l] = small ? f2_s : f2_a;
        out.f3[l] = small ? f3_s : f3_a;
        out.f4[l] = small ? f4_s : f4_a;
    }
    return out;
}

static PbeOut16 eval_pbe_pack16(const GridPack16 *g) {
    PbeOut16 out;
    for (int l = 0; l < 16; l++) {
        const float rho = pbe_rho_guard(g->rho[l]);
        const float sig = (g->sigma[l] < 0.0f) ? 0.0f : g->sigma[l];
        const float rc = rcbrt3_f32(rho);
        const float rc2 = rc * rc;
        const float rc4 = rc2 * rc2;
        const float rho13 = rho * rc2;

        const float s2_raw = 0.026121173f * sig * (rc4 * rc4);
        const float s2 = (s2_raw > 1.0e15f) ? 1.0e15f : s2_raw;
        const float fx = pbe_fx(s2);
        const float dfx = pbe_dfx_ds2(s2);
        const float eps_x = pbe_x_energy(rho13, fx);
        const float cx_r13 = -0.73855877f * rho13;
        out.v_x_rho[l] = 1.3333334f * cx_r13 * (fx - 2.0f * s2 * dfx);
        out.v_x_sigma[l] = cx_r13 * rho * dfx * 0.026121173f * (rc4 * rc4);

        const float rs = 0.6203505f * rc;
        const float sq_rs = rs * rsqrt2_f32(rs);
        const float q1 = 0.0621814f * fma32(sq_rs, fma32(1.6382f, rs, 7.5957f), rs * fma32(0.49294f, rs, 3.5876f));
        const float eps_c_unif = -0.0621814f * fma32(0.2137f, rs, 1.0f) * log_fast_f32(1.0f + 1.0f / q1);

        const float t2_raw = 0.015867052f * sig * (rc4 * rc2 * rc);
        const float t2 = (t2_raw > 1.0e15f) ? 1.0e15f : t2_raw;
        const float arg = -eps_c_unif * 32.163968f;
        const float exm1_raw = exp_pos_f32(arg) - 1.0f;
        const float exm1 = (exm1_raw < 1.0e-12f) ? 1.0e-12f : exm1_raw;
        const float ac = 2.1461263f / exm1;
        const float at2_raw = ac * t2;
        const float at2 = (at2_raw > 1.0e15f) ? 1.0e15f : at2_raw;
        const float inner = 2.1461263f * t2 * (1.0f + at2) / (1.0f + at2 + at2 * at2);
        const float h_pbe = 0.031090691f * log_fast_f32(1.0f + inner);
        const float eps_c = eps_c_unif + h_pbe;

        out.e_xc[l] = g->w[l] * rho * (eps_x + eps_c);
    }
    return out;
}

static double boys_ref_f64(int m, double t) {
    const int n = 256;
    const double h = 1.0 / (double)n;
    double acc = 0.0;
    for (int k = 0; k <= n; k++) {
        const double x = (double)k * h;
        double p = 1.0;
        for (int j = 0; j < m; j++) p *= x * x;
        const double w = (k == 0 || k == n) ? 1.0 : ((k & 1) ? 4.0 : 2.0);
        acc += w * p * exp(-t * x * x);
    }
    return acc * (h / 3.0);
}

static double pbe_ref_f64(double rho_in, double sig_in, double w) {
    const double rho = (rho_in < 1.0e-12) ? 1.0e-12 : rho_in;
    const double sig = (sig_in < 0.0) ? 0.0 : sig_in;
    const double pi = 3.14159265358979323846;
    const double cx = -0.75 * pow(3.0 / pi, 1.0 / 3.0);
    const double rho13 = pow(rho, 1.0 / 3.0);
    const double kf = pow(3.0 * pi * pi * rho, 1.0 / 3.0);
    const double s2 = sig / (4.0 * kf * kf * rho * rho);
    const double kappa = 0.804;
    const double mu = 0.2195149727645171;
    const double fx = 1.0 + kappa - kappa / (1.0 + (mu / kappa) * s2);
    const double eps_x = cx * rho13 * fx;

    const double rs = pow(3.0 / (4.0 * pi * rho), 1.0 / 3.0);
    const double sq_rs = sqrt(rs);
    const double q1 = 2.0 * 0.0310907 * (7.5957 * sq_rs + 3.5876 * rs + 1.6382 * rs * sq_rs + 0.49294 * rs * rs);
    const double eps_c_unif = -2.0 * 0.0310907 * (1.0 + 0.21370 * rs) * log(1.0 + 1.0 / q1);

    const double gamma = 0.031090690869654895;
    const double beta = 0.06672455060314922;
    const double ks2 = (4.0 / pi) * kf;
    const double t2 = sig / (16.0 * ks2 * rho * rho);
    const double arg_raw = -eps_c_unif / gamma;
    const double arg = (arg_raw < 80.0) ? arg_raw : 80.0;
    const double exm1_raw = exp(arg) - 1.0;
    const double exm1 = (exm1_raw > 1.0e-30) ? exm1_raw : 1.0e-30;
    const double ac = (beta / gamma) / exm1;
    const double at2 = ac * t2;
    const double h_pbe = gamma * log(1.0 + (beta / gamma) * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2));
    return w * rho * (eps_x + eps_c_unif + h_pbe);
}

static void verify_kernels(void) {
    if (fabsf(boys_f4_pade(0.0f) - 0.11111111f) > 1.0e-7f) exit(1);
    if (fabsf(boys_downward_step(0.0f, 0.11111111f, 1.0f, 1.0f) - 1.0f) > 1.0e-7f) exit(2);
    if (pbe_rho_guard(0.0f) < 1.0e-13f) exit(3);
    if (pbe_fx(0.0f) != 1.0f || pbe_fx(1.0e6f) > 1.805f) exit(4);
    const float f = pbe_fx(0.5f);
    if (f < 1.0f || f > 1.805f || pbe_x_energy(1.0f, f) >= 0.0f) exit(6);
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

static double clock_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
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
    int64_t n_packs;
    const Float16 *t_pool;
    const GridPack16 *g_pool;
    double *wsum;
} BenchArgs;

static void *boys_thread(void *arg) {
    const BenchArgs *a = (const BenchArgs *)arg;
    for (int64_t w = a->tid; w < a->n_workers; w += a->n_active) {
        const int64_t p0 = (w * a->n_packs) / a->n_workers;
        const int64_t p1 = ((w + 1) * a->n_packs) / a->n_workers;
        alignas(64) float acc[16] = {0};
        int64_t p = p0;
        while (p + 2 <= p1) {
            boys_accum_2packs(a->t_pool[p & 1023].v, a->t_pool[(p + 1) & 1023].v, acc);
            p += 2;
        }
        while (p < p1) {
            BoysPack16 bp = eval_boys_pack16(a->t_pool[p & 1023].v);
            for (int l = 0; l < 16; l++) {
                acc[l] += bp.f0[l] + bp.f1[l] + bp.f2[l] + bp.f3[l] + bp.f4[l];
            }
            p += 1;
        }
        double s = 0.0;
        for (int l = 0; l < 16; l++) s += (double)acc[l];
        a->wsum[w] = s;
    }
    return NULL;
}

static void *pbe_thread(void *arg) {
    const BenchArgs *a = (const BenchArgs *)arg;
    for (int64_t w = a->tid; w < a->n_workers; w += a->n_active) {
        const int64_t p0 = (w * a->n_packs) / a->n_workers;
        const int64_t p1 = ((w + 1) * a->n_packs) / a->n_workers;
        alignas(64) float acc[16] = {0};
        int64_t p = p0;
        while (p + 2 <= p1) {
            pbe_accum_2packs(&a->g_pool[p & 1023], &a->g_pool[(p + 1) & 1023], acc);
            p += 2;
        }
        while (p < p1) {
            PbeOut16 po = eval_pbe_pack16(&a->g_pool[p & 1023]);
            for (int l = 0; l < 16; l++) {
                acc[l] += po.e_xc[l] + 0.001f * (po.v_x_rho[l] + po.v_x_sigma[l]);
            }
            p += 1;
        }
        double s = 0.0;
        for (int l = 0; l < 16; l++) s += (double)acc[l];
        a->wsum[w] = s;
    }
    return NULL;
}

int main(int argc, char **argv) {
    verify_kernels();

    // 1. Self-check Boys F_0..F_4 against exact f64 quadrature.
    const alignas(64) float t_check[16] = {
        0.0f, 0.001f, 0.1f, 0.5f, 1.5f, 3.0f, 6.0f, 10.0f,
        14.0f, 18.0f, 19.9f, 20.0f, 22.0f, 30.0f, 45.0f, 60.0f,
    };
    const BoysPack16 bp_chk = eval_boys_pack16(t_check);
    double boys_max_err = 0.0;
    for (int l = 0; l < 16; l++) {
        const double t64 = (double)t_check[l];
        const double e0 = fabs((double)bp_chk.f0[l] - boys_ref_f64(0, t64));
        const double e1 = fabs((double)bp_chk.f1[l] - boys_ref_f64(1, t64));
        const double e2 = fabs((double)bp_chk.f2[l] - boys_ref_f64(2, t64));
        const double e3 = fabs((double)bp_chk.f3[l] - boys_ref_f64(3, t64));
        const double e4 = fabs((double)bp_chk.f4[l] - boys_ref_f64(4, t64));
        if (e0 > boys_max_err) boys_max_err = e0;
        if (e1 > boys_max_err) boys_max_err = e1;
        if (e2 > boys_max_err) boys_max_err = e2;
        if (e3 > boys_max_err) boys_max_err = e3;
        if (e4 > boys_max_err) boys_max_err = e4;
    }
    if (boys_max_err > 1.0e-5) exit(7);

    // 2. Self-check DFT PBE XC against exact f64 reference.
    const GridPack16 g_chk = {
        .rho = {0.0f, 1.0e-14f, 1.0e-6f, 1.0e-3f, 0.01f, 0.05f, 0.1f, 0.25f,
                0.5f, 1.0f, 2.0f, 5.0f, 10.0f, 25.0f, 50.0f, 100.0f},
        .sigma = {1.0e-5f, 1.0e-20f, 1.0e-11f, 1.0e-5f, 0.001f, 0.01f, 0.05f, 0.2f,
                  0.8f, 2.0f, 6.0f, 20.0f, 50.0f, 200.0f, 1000.0f, 5000.0f},
        .w = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
              1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    };
    const PbeOut16 pbe_chk = eval_pbe_pack16(&g_chk);
    double pbe_max_rel = 0.0;
    for (int l = 0; l < 16; l++) {
        const double ref_e = pbe_ref_f64((double)g_chk.rho[l], (double)g_chk.sigma[l], (double)g_chk.w[l]);
        const double got_e = (double)pbe_chk.e_xc[l];
        const double denom = fmax(fabs(ref_e), 1.0e-6);
        const double rel = fabs(got_e - ref_e) / denom;
        if (rel > pbe_max_rel) pbe_max_rel = rel;
    }
    if (pbe_max_rel > 2.0e-4) exit(8);

    // 3. Multi-core throughput benchmarks.
    const bool bench = (argc > 1 && strcmp(argv[1], "--bench") == 0);
    const int64_t n_workers = 16;
    const int64_t n_packs = bench ? 2097152 : 16384;
    const int64_t n_pts = n_packs * 16;
    const int64_t pool_packs = 1024;

    Float16 *t_pool = alloc_aligned64((size_t)pool_packs * sizeof(Float16));
    GridPack16 *g_pool = alloc_aligned64((size_t)pool_packs * sizeof(GridPack16));

    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int64_t p = 0; p < pool_packs; p++) {
        for (int l = 0; l < 16; l++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            const float u0 = (float)(st & 0xffffffULL) * 5.9604645e-8f;
            t_pool[p].v[l] = u0 * 40.0f;
            const float r = 0.001f + u0 * 5.0f;
            g_pool[p].rho[l] = r;
            g_pool[p].sigma[l] = r * r * (0.2f + u0 * 2.0f);
            g_pool[p].w[l] = 0.01f;
        }
    }

    const int n_threads = get_num_threads();
    const int n_active = n_threads < (int)n_workers ? n_threads : (int)n_workers;
    pthread_t threads[64];
    BenchArgs bargs[64];
    double boys_wsum[16] = {0};
    double pbe_wsum[16] = {0};

    // Benchmark A: Boys F_0..F_4
    const double t0 = clock_sec();
    for (int t = 0; t < n_active; t++) {
        bargs[t] = (BenchArgs){
            .tid = t, .n_active = n_active, .n_workers = n_workers,
            .n_packs = n_packs, .t_pool = t_pool, .g_pool = g_pool, .wsum = boys_wsum,
        };
    }
    for (int t = 1; t < n_active; t++) pthread_create(&threads[t], NULL, boys_thread, &bargs[t]);
    boys_thread(&bargs[0]);
    for (int t = 1; t < n_active; t++) pthread_join(threads[t], NULL);
    const double dt_boys = clock_sec() - t0;

    double boys_sum = 0.0;
    for (int w = 0; w < n_workers; w++) boys_sum += boys_wsum[w];
    const double boys_mpts = (double)n_pts / dt_boys / 1.0e6;

    // Benchmark B: DFT PBE XC
    const double t1 = clock_sec();
    for (int t = 0; t < n_active; t++) {
        bargs[t].wsum = pbe_wsum;
    }
    for (int t = 1; t < n_active; t++) pthread_create(&threads[t], NULL, pbe_thread, &bargs[t]);
    pbe_thread(&bargs[0]);
    for (int t = 1; t < n_active; t++) pthread_join(threads[t], NULL);
    const double dt_pbe = clock_sec() - t1;

    double pbe_sum = 0.0;
    for (int w = 0; w < n_workers; w++) pbe_sum += pbe_wsum[w];
    const double pbe_mpts = (double)n_pts / dt_pbe / 1.0e6;

    printf(
        "quantum_chem ok | pts=%ld | boys: %.2f ms (%.1f M pts/s, err=%.7f) | pbe: %.2f ms (%.1f M pts/s, rel=%.7f) | sums=(%.1f, %.1f)\n",
        (long)n_pts, dt_boys * 1000.0, boys_mpts, boys_max_err,
        dt_pbe * 1000.0, pbe_mpts, pbe_max_rel, boys_sum, pbe_sum
    );

    free(t_pool);
    free(g_pool);
    return 0;
}
