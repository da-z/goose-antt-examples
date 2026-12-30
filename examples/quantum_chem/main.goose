import std;
import math;
import binary;
import os;
import time;
import qchem_core;

// SOTA Quantum Chemistry AVX-512 Engine (100% pure Goose, 0 externs, 0 libm calls in hot loops):
// 1. Boys Function F_m(T) (m = 0..4) for Gaussian electron repulsion integrals (ERIs):
//    - Verified [6/6] rational Padé F_4(T) on [0, 20] (exact F_m(0) = 1/(2m+1), 0/0 singularity-free)
//    - Verified downward recursion F_4 -> F_3 -> F_2 -> F_1 -> F_0
//    - Pure-Goose branchless range-reduced exp(-T) + 2-NR bit-cast rsqrt(T) asymptotic branch (T >= 20)
//    - 16-wide AVX-512 `f32[16]` + `par for` multi-core batching
// 2. DFT PBE Exchange-Correlation Functional (Perdew-Burke-Ernzerhof 1996) over 3D Becke grids:
//    - Verified low-density guard `pbe_rho_guard` (vacuum NaN-free)
//    - Verified Lieb-Oxford exchange enhancement `1 <= pbe_fx(s^2) <= 1.804` + derivative `pbe_dfx_ds2`
//    - Pure-Goose 0-division bit-cast `rcbrt(rho)` (rho^(-1/3)), `rsqrt`, `log`, `exp`
//    - Full PBE exchange (eps_x, v_x_rho, v_x_sigma) + PW92/PBE correlation (eps_c) in 16-wide AVX-512

struct BoysPack16 {
    f0: f32[16],
    f1: f32[16],
    f2: f32[16],
    f3: f32[16],
    f4: f32[16],
}

struct GridPack16 {
    rho: f32[16],
    sigma: f32[16],
    w: f32[16],
}

struct PbeOut16 {
    e_xc: f32[16],
    v_x_rho: f32[16],
    v_x_sigma: f32[16],
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    mul_add(a, b, c)
}

// Pure-Goose 2-NR IEEE 754 bit-cast inverse square root (0 `vsqrtps`, 0 `vdivps`, FMA `vfmadd`, ~1 ULP).
inline fn rsqrt2_f32(x: f32) -> f32 {
    let bits: u32 = binary::bits_of_f32(x);
    var y: f32 = binary::f32_of_bits(0x5f375a86 - (bits >> 1));
    let nhx: f32 = -0.5 * x;
    y = y * fma32(nhx * y, y, 1.5);
    y = y * fma32(nhx * y, y, 1.5);
    y
}

// Pure-Goose 0-division IEEE 754 bit-cast reciprocal cube root `x^(-1/3)` (3 NR steps, FMA, ~1.7e-6 rel).
// Uses `(bits >> 2) + (bits >> 4) + (bits >> 6) + (bits >> 8)` to stay 100% 32-bit in AVX-512.
inline fn rcbrt3_f32(x: f32) -> f32 {
    let bits: u32 = binary::bits_of_f32(x);
    let q: u32 = (bits >> 2) + (bits >> 4) + (bits >> 6) + (bits >> 8);
    var y: f32 = binary::f32_of_bits(0x54958000 - q);
    let c43: f32 = 1.3333334;
    let nc13x: f32 = -0.33333334 * x;
    y = y * fma32(nc13x * y, y * y, c43);
    y = y * fma32(nc13x * y, y * y, c43);
    y = y * fma32(nc13x * y, y * y, c43);
    y
}

// Pure-Goose branchless range-reduced `exp(-t)` for `t >= 0` (0 libm, 0 `floor`, 0 float-to-int cast).
// Uses IEEE 754 magic-add `12582912.0` (`3 * 2^22`) to round `t / ln(2)` and extract integer `k` in 1 op.
inline fn exp_neg_f32(t: f32) -> f32 {
    let tc: f32 = min(88.0, t);
    let z: f32 = fma32(tc, 1.44269504, 12582912.0);
    let k: u32 = binary::bits_of_f32(z) & 0x3fffff;
    let kf: f32 = z - 12582912.0;
    let r: f32 = fma32(-kf, 1.4286068e-6, fma32(-kf, 0.69314575, tc));
    let nr: f32 = -r;
    let nr2: f32 = nr * nr;
    let p01: f32 = fma32(nr, 1.0, 1.0);
    let p23: f32 = fma32(nr, 0.16666667, 0.5);
    let p45: f32 = fma32(nr, 0.008333334, 0.041666668);
    let poly: f32 = fma32(p45, nr2 * nr2, fma32(p23, nr2, p01));
    let scale: f32 = binary::f32_of_bits((127 - k) << 23);
    poly * scale
}

// Pure-Goose branchless range-reduced `exp(x)` for `x in [0, 80]` (0 libm, 0 `floor`, 0 float-to-int cast).
inline fn exp_pos_f32(x: f32) -> f32 {
    let xc: f32 = if x > 80.0 { 80.0 } else { x };
    let z: f32 = fma32(xc, 1.44269504, 12582912.0);
    let k: u32 = binary::bits_of_f32(z) & 0x3fffff;
    let kf: f32 = z - 12582912.0;
    let r: f32 = fma32(-kf, 1.4286068e-6, fma32(-kf, 0.69314575, xc));
    var poly: f32 = fma32(r, 0.008333334, 0.041666668);
    poly = fma32(r, poly, 0.16666667);
    poly = fma32(r, poly, 0.5);
    poly = fma32(r, poly, 1.0);
    poly = fma32(r, poly, 1.0);
    let scale: f32 = binary::f32_of_bits((127 + k) << 23);
    poly * scale
}

// Pure-Goose 0-division `log(x)` for `x > 0` via mantissa reduction to `[sqrt(0.5), sqrt(2)]`
// and degree-7 Estrin+FMA minimax polynomial in `z = m - 1` (~3.4e-7 abs err, 0 `vdivps`).
inline fn log_fast_f32(x: f32) -> f32 {
    let bits: u32 = binary::bits_of_f32(x);
    let adj: u32 = bits + 0x004afb0d;
    let e_i: i32 = ((adj >> 23) as! i32) - 127;
    let e: f32 = e_i;
    let m: f32 = binary::f32_of_bits((adj & 0x007fffff) + 0x3f3504f3);
    let z: f32 = m - 1.0;
    let z2: f32 = z * z;
    let z4: f32 = z2 * z2;
    let p01: f32 = fma32(-0.5000173, z, 1.0);
    let p23: f32 = fma32(-0.24893081, z, 0.3331503);
    let p45: f32 = fma32(-0.18783911, z, 0.20499648);
    let poly: f32 = fma32(fma32(0.11968722, z2, p45), z4, fma32(p23, z2, p01));
    fma32(e, 0.6931472, z * poly)
}

// Estrin+FMA evaluation of the verified [6/6] Padé numerator P(u) and denominator Q(u) on u in [0, 1].
inline fn boys_p6_estrin(u: f32, u2: f32, u4: f32) -> f32 {
    let a01: f32 = fma32(-0.43477425, u, 0.11111111);
    let a23: f32 = fma32(-1.2046859, u, 0.97725117);
    let a45: f32 = fma32(-0.36518157, u, 0.89010197);
    fma32(fma32(0.064292826, u2, a45), u4, fma32(a23, u2, a01))
}

inline fn boys_q6_estrin(u: f32, u2: f32, u4: f32) -> f32 {
    let b01: f32 = fma32(12.450208, u, 1.0);
    let b23: f32 = fma32(275.76123, u, 74.119125);
    let b45: f32 = fma32(1166.6886, u, 743.58124);
    fma32(fma32(2415.8672, u2, b45), u4, fma32(b23, u2, b01))
}

// 4-pack interleaved (64 quartets/call) AVX-512 Boys F_0..F_4 accumulator with
// 4-way Montgomery batch inversion (0.25 `vdivps` per 16 quartets!).
checkfree inline fn boys_accum_4packs(
    ta: const f32[16]&, tb: const f32[16]&,
    tc: const f32[16]&, td: const f32[16]&,
    acc: distinct f32[16]&,
) {
    simd for l in 16 {
        let a = max(0.0, ta[l]); let b = max(0.0, tb[l]);
        let c = max(0.0, tc[l]); let d = max(0.0, td[l]);
        let tsa = min(20.0, a); let tsb = min(20.0, b);
        let tsc = min(20.0, c); let tsd = min(20.0, d);
        let ua = tsa * 0.049999997; let ub = tsb * 0.049999997;
        let uc = tsc * 0.049999997; let ud = tsd * 0.049999997;
        let u2a = ua * ua; let u2b = ub * ub; let u2c = uc * uc; let u2d = ud * ud;
        let u4a = u2a * u2a; let u4b = u2b * u2b; let u4c = u2c * u2c; let u4d = u2d * u2d;
        let pa = boys_p6_estrin(ua, u2a, u4a); let pb = boys_p6_estrin(ub, u2b, u4b);
        let pc = boys_p6_estrin(uc, u2c, u4c); let pd = boys_p6_estrin(ud, u2d, u4d);
        let qa = boys_q6_estrin(ua, u2a, u4a); let qb = boys_q6_estrin(ub, u2b, u4b);
        let qc = boys_q6_estrin(uc, u2c, u4c); let qd = boys_q6_estrin(ud, u2d, u4d);
        let pab = qa * qb; let pcd = qc * qd;
        let inv4 = 1.0 / (pab * pcd);
        let iab = pcd * inv4; let icd = pab * inv4;
        let f4sa = pa * (qb * iab); let f4sb = pb * (qa * iab);
        let f4sc = pc * (qd * icd); let f4sd = pd * (qc * icd);

        let eta = exp_neg_f32(tsa); let etb = exp_neg_f32(tsb);
        let etc = exp_neg_f32(tsc); let etd = exp_neg_f32(tsd);
        let t2a = tsa + tsa; let t2b = tsb + tsb; let t2c = tsc + tsc; let t2d = tsd + tsd;
        let f3sa = fma32(t2a, f4sa, eta) * 0.14285715; let f3sb = fma32(t2b, f4sb, etb) * 0.14285715;
        let f3sc = fma32(t2c, f4sc, etc) * 0.14285715; let f3sd = fma32(t2d, f4sd, etd) * 0.14285715;
        let f2sa = fma32(t2a, f3sa, eta) * 0.2; let f2sb = fma32(t2b, f3sb, etb) * 0.2;
        let f2sc = fma32(t2c, f3sc, etc) * 0.2; let f2sd = fma32(t2d, f3sd, etd) * 0.2;
        let f1sa = fma32(t2a, f2sa, eta) * 0.33333334; let f1sb = fma32(t2b, f2sb, etb) * 0.33333334;
        let f1sc = fma32(t2c, f2sc, etc) * 0.33333334; let f1sd = fma32(t2d, f2sd, etd) * 0.33333334;
        let f0sa = fma32(t2a, f1sa, eta); let f0sb = fma32(t2b, f1sb, etb);
        let f0sc = fma32(t2c, f1sc, etc); let f0sd = fma32(t2d, f1sd, etd);

        let isqa = rsqrt2_f32(max(20.0, a)); let isqb = rsqrt2_f32(max(20.0, b));
        let isqc = rsqrt2_f32(max(20.0, c)); let isqd = rsqrt2_f32(max(20.0, d));
        let i2ta = 0.5 * (isqa * isqa); let i2tb = 0.5 * (isqb * isqb);
        let i2tc = 0.5 * (isqc * isqc); let i2td = 0.5 * (isqd * isqd);
        let f0aa = boys_asymp_f0(isqa); let f0ab = boys_asymp_f0(isqb);
        let f0ac = boys_asymp_f0(isqc); let f0ad = boys_asymp_f0(isqd);
        let f1aa = i2ta * f0aa; let f1ab = i2tb * f0ab; let f1ac = i2tc * f0ac; let f1ad = i2td * f0ad;
        let f2aa = (3.0 * i2ta) * f1aa; let f2ab = (3.0 * i2tb) * f1ab;
        let f2ac = (3.0 * i2tc) * f1ac; let f2ad = (3.0 * i2td) * f1ad;
        let f3aa = (5.0 * i2ta) * f2aa; let f3ab = (5.0 * i2tb) * f2ab;
        let f3ac = (5.0 * i2tc) * f2ac; let f3ad = (5.0 * i2td) * f2ad;
        let f4aa = (7.0 * i2ta) * f3aa; let f4ab = (7.0 * i2tb) * f3ab;
        let f4ac = (7.0 * i2tc) * f3ac; let f4ad = (7.0 * i2td) * f3ad;

        let sa = if a < 20.0 { f0sa + f1sa + f2sa + f3sa + f4sa } else { f0aa + f1aa + f2aa + f3aa + f4aa };
        let sb = if b < 20.0 { f0sb + f1sb + f2sb + f3sb + f4sb } else { f0ab + f1ab + f2ab + f3ab + f4ab };
        let sc = if c < 20.0 { f0sc + f1sc + f2sc + f3sc + f4sc } else { f0ac + f1ac + f2ac + f3ac + f4ac };
        let sd = if d < 20.0 { f0sd + f1sd + f2sd + f3sd + f4sd } else { f0ad + f1ad + f2ad + f3ad + f4ad };
        acc[l] += (sa + sb) + (sc + sd);
    }
}

// 2-pack interleaved (32 quartets/call) AVX-512 Boys F_0..F_4 accumulator by const ref
checkfree inline fn boys_accum_2packs(ta: const f32[16]&, tb: const f32[16]&, acc: distinct f32[16]&) {
    simd for l in 16 {
        let a = max(0.0, ta[l]);
        let b = max(0.0, tb[l]);
        let tsa = min(20.0, a);
        let tsb = min(20.0, b);
        let ua = tsa * 0.049999997; let ub = tsb * 0.049999997;
        let u2a = ua * ua; let u2b = ub * ub;
        let u4a = u2a * u2a; let u4b = u2b * u2b;
        let pa = boys_p6_estrin(ua, u2a, u4a); let pb = boys_p6_estrin(ub, u2b, u4b);
        let qa = boys_q6_estrin(ua, u2a, u4a); let qb = boys_q6_estrin(ub, u2b, u4b);
        let inv_qab = 1.0 / (qa * qb);
        let f4sa = pa * (qb * inv_qab);
        let f4sb = pb * (qa * inv_qab);

        let eta = exp_neg_f32(tsa); let etb = exp_neg_f32(tsb);
        let t2a = tsa + tsa; let t2b = tsb + tsb;
        let f3sa = fma32(t2a, f4sa, eta) * 0.14285715;
        let f3sb = fma32(t2b, f4sb, etb) * 0.14285715;
        let f2sa = fma32(t2a, f3sa, eta) * 0.2;
        let f2sb = fma32(t2b, f3sb, etb) * 0.2;
        let f1sa = fma32(t2a, f2sa, eta) * 0.33333334;
        let f1sb = fma32(t2b, f2sb, etb) * 0.33333334;
        let f0sa = fma32(t2a, f1sa, eta);
        let f0sb = fma32(t2b, f1sb, etb);

        let tla = max(20.0, a);
        let tlb = max(20.0, b);
        let isqa = rsqrt2_f32(tla); let isqb = rsqrt2_f32(tlb);
        let i2ta = 0.5 * (isqa * isqa); let i2tb = 0.5 * (isqb * isqb);
        let f0aa = boys_asymp_f0(isqa); let f0ab = boys_asymp_f0(isqb);
        let f1aa = i2ta * f0aa; let f1ab = i2tb * f0ab;
        let f2aa = (3.0 * i2ta) * f1aa; let f2ab = (3.0 * i2tb) * f1ab;
        let f3aa = (5.0 * i2ta) * f2aa; let f3ab = (5.0 * i2tb) * f2ab;
        let f4aa = (7.0 * i2ta) * f3aa; let f4ab = (7.0 * i2tb) * f3ab;

        let sa = if a < 20.0 { ((f0sa + f1sa) + (f2sa + f3sa)) + f4sa } else { ((f0aa + f1aa) + (f2aa + f3aa)) + f4aa };
        let sb = if b < 20.0 { ((f0sb + f1sb) + (f2sb + f3sb)) + f4sb } else { ((f0ab + f1ab) + (f2ab + f3ab)) + f4ab };
        acc[l] += sa + sb;
    }
}

// 2-pack interleaved (32 grid points/call) AVX-512 DFT PBE XC accumulator with
// 0-division log + 4-way/2-way Montgomery batch inversion (1.5 `vdivps` per 16 grid points).
checkfree inline fn pbe_accum_2packs(ga: GridPack16, gb: GridPack16, acc: f32[16]&) {
    simd for l in 16 {
        let rhoa = pbe_rho_guard(ga.rho[l]); let rhob = pbe_rho_guard(gb.rho[l]);
        let siga = if ga.sigma[l] < 0.0 { 0.0 } else { ga.sigma[l] };
        let sigb = if gb.sigma[l] < 0.0 { 0.0 } else { gb.sigma[l] };
        let rca = rcbrt3_f32(rhoa); let rcb = rcbrt3_f32(rhob);
        let rc2a = rca * rca; let rc2b = rcb * rcb;
        let rc4a = rc2a * rc2a; let rc4b = rc2b * rc2b;
        let rc8a = rc4a * rc4a; let rc8b = rc4b * rc4b;
        let r13a = rhoa * rc2a; let r13b = rhob * rc2b;

        let s2a_r = 0.026121173 * siga * rc8a;
        let s2b_r = 0.026121173 * sigb * rc8b;
        let s2a = if s2a_r > 1.0e15 { 1.0e15 } else { s2a_r };
        let s2b = if s2b_r > 1.0e15 { 1.0e15 } else { s2b_r };
        let dena = fma32(0.27302858, s2a, 1.0);
        let denb = fma32(0.27302858, s2b, 1.0);

        let rsa = 0.6203505 * rca; let rsb = 0.6203505 * rcb;
        let sqa = rsa * rsqrt2_f32(rsa); let sqb = rsb * rsqrt2_f32(rsb);
        let q1a = 0.0621814 * fma32(sqa, fma32(1.6382, rsa, 7.5957), rsa * fma32(0.49294, rsa, 3.5876));
        let q1b = 0.0621814 * fma32(sqb, fma32(1.6382, rsb, 7.5957), rsb * fma32(0.49294, rsb, 3.5876));

        // 4-way Montgomery batch inversion: {dena, q1a, denb, q1b} -> 1 `vdivps`!
        let p_a = dena * q1a; let p_b = denb * q1b;
        let inv_4 = 1.0 / (p_a * p_b);
        let inv_pa = p_b * inv_4; let inv_pb = p_a * inv_4;
        let idena = q1a * inv_pa; let iq1a = dena * inv_pa;
        let idenb = q1b * inv_pb; let iq1b = denb * inv_pb;

        let fxa = fma32(-0.804, idena, 1.804); let fxb = fma32(-0.804, idenb, 1.804);
        let dfxa = 0.21951497 * (idena * idena); let dfxb = 0.21951497 * (idenb * idenb);
        let cx_a = -0.73855877 * r13a; let cx_b = -0.73855877 * r13b;
        let exa = cx_a * fxa; let exb = cx_b * fxb;
        let vxra = (1.3333334 * cx_a) * fma32(-2.0 * s2a, dfxa, fxa);
        let vxrb = (1.3333334 * cx_b) * fma32(-2.0 * s2b, dfxb, fxb);
        let vxsa = cx_a * rhoa * dfxa * 0.026121173 * rc8a;
        let vxsb = cx_b * rhob * dfxb * 0.026121173 * rc8b;

        let ecua = -0.0621814 * fma32(0.2137, rsa, 1.0) * log_fast_f32(1.0 + iq1a);
        let ecub = -0.0621814 * fma32(0.2137, rsb, 1.0) * log_fast_f32(1.0 + iq1b);

        let t2a_r = 0.015867052 * siga * (rc4a * rc2a * rca);
        let t2b_r = 0.015867052 * sigb * (rc4b * rc2b * rcb);
        let t2a = if t2a_r > 1.0e15 { 1.0e15 } else { t2a_r };
        let t2b = if t2b_r > 1.0e15 { 1.0e15 } else { t2b_r };
        let e1a_r = exp_pos_f32(-ecua * 32.163968) - 1.0;
        let e1b_r = exp_pos_f32(-ecub * 32.163968) - 1.0;
        let e1a = if e1a_r < 1.0e-12 { 1.0e-12 } else { e1a_r };
        let e1b = if e1b_r < 1.0e-12 { 1.0e-12 } else { e1b_r };
        // 2-way batch inversion for {e1a, e1b} -> 1 `vdivps`!
        let inv_e1 = 1.0 / (e1a * e1b);
        let aca = 2.1461263 * (e1b * inv_e1);
        let acb = 2.1461263 * (e1a * inv_e1);
        let at2a_r = aca * t2a; let at2b_r = acb * t2b;
        let at2a = if at2a_r > 1.0e15 { 1.0e15 } else { at2a_r };
        let at2b = if at2b_r > 1.0e15 { 1.0e15 } else { at2b_r };
        let hda = fma32(at2a, at2a, 1.0 + at2a);
        let hdb = fma32(at2b, at2b, 1.0 + at2b);
        // 2-way batch inversion for {hda, hdb} -> 1 `vdivps`!
        let inv_hd = 1.0 / (hda * hdb);
        let ina = 2.1461263 * t2a * (1.0 + at2a) * (hdb * inv_hd);
        let inb = 2.1461263 * t2b * (1.0 + at2b) * (hda * inv_hd);
        let ha = 0.031090691 * log_fast_f32(1.0 + ina);
        let hb = 0.031090691 * log_fast_f32(1.0 + inb);

        let exca = ga.w[l] * rhoa * (exa + (ecua + ha));
        let excb = gb.w[l] * rhob * (exb + (ecub + hb));
        acc[l] += fma32(0.001, vxra + vxsa, exca) + fma32(0.001, vxrb + vxsb, excb);
    }
}

// 16-wide AVX-512 Boys function F_0..F_4 evaluator for one pack of 16 shell-quartet T values.
checkfree fn eval_boys_pack16(t_in: f32[16]) -> BoysPack16 {
    var f0: f32[16] = [0.0; 16];
    var f1: f32[16] = [0.0; 16];
    var f2: f32[16] = [0.0; 16];
    var f3: f32[16] = [0.0; 16];
    var f4: f32[16] = [0.0; 16];
    simd for l in 16 {
        let t = if t_in[l] < 0.0 { 0.0 } else { t_in[l] };
        let ts = if t < 20.0 { t } else { 20.0 };
        let f4_s = boys_f4_pade(ts);
        let et = exp_neg_f32(ts);
        let f3_s = boys_downward_step(ts, f4_s, et, 0.14285715);
        let f2_s = boys_downward_step(ts, f3_s, et, 0.2);
        let f1_s = boys_downward_step(ts, f2_s, et, 0.33333334);
        let f0_s = boys_downward_step(ts, f1_s, et, 1.0);

        let tl = if t < 20.0 { 20.0 } else { t };
        let isq = rsqrt2_f32(tl);
        let inv_2t = 0.5 * isq * isq;
        let f0_a = boys_asymp_f0(isq);
        let f1_a = boys_asymp_step(f0_a, inv_2t, 1.0);
        let f2_a = boys_asymp_step(f1_a, inv_2t, 3.0);
        let f3_a = boys_asymp_step(f2_a, inv_2t, 5.0);
        let f4_a = boys_asymp_step(f3_a, inv_2t, 7.0);

        let small = t < 20.0;
        f0[l] = if small { f0_s } else { f0_a };
        f1[l] = if small { f1_s } else { f1_a };
        f2[l] = if small { f2_s } else { f2_a };
        f3[l] = if small { f3_s } else { f3_a };
        f4[l] = if small { f4_s } else { f4_a };
    }
    BoysPack16 { f0: f0, f1: f1, f2: f2, f3: f3, f4: f4 }
}

// 16-wide AVX-512 DFT PBE exchange-correlation evaluator over 16 Becke quadrature grid points.
checkfree fn eval_pbe_pack16(g: GridPack16) -> PbeOut16 {
    var e_xc: f32[16] = [0.0; 16];
    var v_xr: f32[16] = [0.0; 16];
    var v_xs: f32[16] = [0.0; 16];
    simd for l in 16 {
        let rho = pbe_rho_guard(g.rho[l]);
        let sig = if g.sigma[l] < 0.0 { 0.0 } else { g.sigma[l] };
        let rc = rcbrt3_f32(rho);
        let rc2 = rc * rc;
        let rc4 = rc2 * rc2;
        let rho13 = rho * rc2;

        // PBE Exchange (verified `pbe_fx`, `pbe_dfx_ds2`, `pbe_x_energy`).
        let s2_raw = 0.026121173 * sig * (rc4 * rc4);
        let s2 = if s2_raw > 1.0e15 { 1.0e15 } else { s2_raw };
        let fx = pbe_fx(s2);
        let dfx = pbe_dfx_ds2(s2);
        let eps_x = pbe_x_energy(rho13, fx);
        let cx_r13 = -0.73855877 * rho13;
        v_xr[l] = 1.3333334 * cx_r13 * (fx - 2.0 * s2 * dfx);
        v_xs[l] = cx_r13 * rho * dfx * 0.026121173 * (rc4 * rc4);

        // PW92 LDA Correlation + PBE Gradient Correction H(r_s, t^2).
        let rs = 0.6203505 * rc;
        let sq_rs = rs * rsqrt2_f32(rs);
        let q1 = 0.0621814 * fma32(sq_rs, fma32(1.6382, rs, 7.5957), rs * fma32(0.49294, rs, 3.5876));
        let eps_c_unif = -0.0621814 * fma32(0.2137, rs, 1.0) * log_fast_f32(1.0 + 1.0 / q1);

        let t2_raw = 0.015867052 * sig * (rc4 * rc2 * rc);
        let t2 = if t2_raw > 1.0e15 { 1.0e15 } else { t2_raw };
        let arg = -eps_c_unif * 32.163968;
        let exm1_raw = exp_pos_f32(arg) - 1.0;
        let exm1 = if exm1_raw < 1.0e-12 { 1.0e-12 } else { exm1_raw };
        let ac = 2.1461263 / exm1;
        let at2_raw = ac * t2;
        let at2 = if at2_raw > 1.0e15 { 1.0e15 } else { at2_raw };
        let inner = 2.1461263 * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2);
        let h_pbe = 0.031090691 * log_fast_f32(1.0 + inner);
        let eps_c = eps_c_unif + h_pbe;

        e_xc[l] = g.w[l] * rho * (eps_x + eps_c);
    }
    PbeOut16 { e_xc: e_xc, v_x_rho: v_xr, v_x_sigma: v_xs }
}

// Reference `f64` Boys F_m(T) via composite Simpson's rule (256 subintervals, < 1e-11 error).
fn boys_ref_f64(m: i64, t: f64) -> f64 {
    let n: i64 = 256;
    let h: f64 = 1.0 / n;
    var acc: f64 = 0.0;
    for k in 0..n + 1 {
        let x = k * h;
        var p: f64 = 1.0;
        for _ in 0..m { p *= x * x; }
        let w: f64 = if k == 0 || k == n { 1.0 } else if (k & 1) == 1 { 4.0 } else { 2.0 };
        acc += w * p * exp(-t * x * x);
    }
    acc * (h / 3.0)
}

// Reference `f64` PBE total exchange-correlation energy density `w * rho * (eps_x + eps_c)`.
fn pbe_ref_f64(rho_in: f64, sig_in: f64, w: f64) -> f64 {
    let rho = if rho_in < 1.0e-12 { 1.0e-12 } else { rho_in };
    let sig = if sig_in < 0.0 { 0.0 } else { sig_in };
    let pi: f64 = 3.14159265358979323846;
    let cx: f64 = -0.75 * pow(3.0 / pi, 1.0 / 3.0);
    let rho13 = pow(rho, 1.0 / 3.0);
    let kf = pow(3.0 * pi * pi * rho, 1.0 / 3.0);
    let s2 = sig / (4.0 * kf * kf * rho * rho);
    let kappa: f64 = 0.804;
    let mu: f64 = 0.2195149727645171;
    let fx = 1.0 + kappa - kappa / (1.0 + (mu / kappa) * s2);
    let eps_x = cx * rho13 * fx;

    let rs = pow(3.0 / (4.0 * pi * rho), 1.0 / 3.0);
    let sq_rs = sqrt(rs);
    let q1 = 2.0 * 0.0310907 * (7.5957 * sq_rs + 3.5876 * rs + 1.6382 * rs * sq_rs + 0.49294 * rs * rs);
    let eps_c_unif = -2.0 * 0.0310907 * (1.0 + 0.21370 * rs) * log(1.0 + 1.0 / q1);

    let gamma: f64 = 0.031090690869654895;
    let beta: f64 = 0.06672455060314922;
    let ks2 = (4.0 / pi) * kf;
    let t2 = sig / (16.0 * ks2 * rho * rho);
    let arg = min(-eps_c_unif / gamma, 80.0);
    let exm1 = max(exp(arg) - 1.0, 1.0e-30);
    let ac = (beta / gamma) / exm1;
    let at2 = ac * t2;
    let h_pbe = gamma * log(1.0 + (beta / gamma) * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2));
    w * rho * (eps_x + eps_c_unif + h_pbe)
}

fn verify_kernels() {
    if abs(boys_f4_pade(0.0) - 0.11111111) > 1.0e-7 { exit(1); }
    if abs(boys_downward_step(0.0, 0.11111111, 1.0, 1.0) - 1.0) > 1.0e-7 { exit(2); }
    if pbe_rho_guard(0.0) < 1.0e-13 { exit(3); }
    if pbe_fx(0.0) != 1.0 || pbe_fx(1.0e6) > 1.805 { exit(4); }
    let d16 = boys_downward16([0.0; 16], [0.11111111; 16], [1.0; 16], [1.0; 16]);
    if abs(d16[0] - 1.0) > 1.0e-7 { exit(5); }
    let p16 = pbe_x_step16([1.0; 16], [0.5; 16]);
    if p16.fx[0] < 1.0 || p16.fx[0] > 1.805 || p16.eps_x[0] >= 0.0 { exit(6); }
}

fn main() {
    verify_kernels();

    // 1. Self-check Boys F_0..F_4 against exact f64 quadrature (including T = 0 singularity).
    var t_check: f32[16] = [
        0.0, 0.001, 0.1, 0.5, 1.5, 3.0, 6.0, 10.0,
        14.0, 18.0, 19.9, 20.0, 22.0, 30.0, 45.0, 60.0,
    ];
    let bp_chk = eval_boys_pack16(t_check);
    var boys_max_err: f64 = 0.0;
    for l in 0..16 {
        let t64: f64 = t_check[l];
        let e0 = abs(bp_chk.f0[l] - boys_ref_f64(0, t64));
        let e1 = abs(bp_chk.f1[l] - boys_ref_f64(1, t64));
        let e2 = abs(bp_chk.f2[l] - boys_ref_f64(2, t64));
        let e3 = abs(bp_chk.f3[l] - boys_ref_f64(3, t64));
        let e4 = abs(bp_chk.f4[l] - boys_ref_f64(4, t64));
        if e0 > boys_max_err { boys_max_err = e0; }
        if e1 > boys_max_err { boys_max_err = e1; }
        if e2 > boys_max_err { boys_max_err = e2; }
        if e3 > boys_max_err { boys_max_err = e3; }
        if e4 > boys_max_err { boys_max_err = e4; }
    }
    if boys_max_err > 1.0e-5 { exit(7); }

    // 2. Self-check DFT PBE XC against exact f64 reference (including rho = 0 vacuum guard with gradient).
    let g_chk = GridPack16 {
        rho: [0.0, 1.0e-14, 1.0e-6, 1.0e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0],
        sigma: [1.0e-5, 1.0e-20, 1.0e-11, 1.0e-5, 0.001, 0.01, 0.05, 0.2, 0.8, 2.0, 6.0, 20.0, 50.0, 200.0, 1000.0, 5000.0],
        w: [1.0; 16],
    };
    let pbe_chk = eval_pbe_pack16(g_chk);
    var pbe_max_rel: f64 = 0.0;
    for l in 0..16 {
        let ref_e = pbe_ref_f64(g_chk.rho[l], g_chk.sigma[l], g_chk.w[l]);
        let got_e: f64 = pbe_chk.e_xc[l];
        let denom = max(abs(ref_e), 1.0e-6);
        let rel = abs(got_e - ref_e) / denom;
        if rel > pbe_max_rel { pbe_max_rel = rel; }
    }
    if pbe_max_rel > 2.0e-4 { exit(8); }

    // 3. Multi-core `par for` throughput benchmarks.
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_packs: i64 = if bench { 2097152 } else { 16384 }; // bench: 33.55M ERI quartets / Becke grid pts
    var hw: i64 = hardware_threads();
    var tbuf: u8[>..] = [];
    if env("GOOSE_THREADS", tbuf) && tbuf.len > 0 {
        var v: i64 = 0; var ok = true;
        for i in 0..tbuf.len {
            let ch = tbuf[i];
            if ch >= 48 && ch <= 57 { v = v * 10 + (ch - 48); } else { ok = false; }
        }
        if ok && v >= 1 { hw = v; }
    }
    let cap = min(hw, 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= cap && (n_packs % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }
    let n_pts = n_packs * 16;
    let pool_packs: i64 = 1024;

    var t_pool: f32[16][>..] = [];
    t_pool.resize(pool_packs, [0.0; 16]);
    var g_pool: GridPack16[>..] = [];
    g_pool.resize(pool_packs, GridPack16 { rho: [0.0; 16], sigma: [0.0; 16], w: [0.0; 16] });

    var st: u64 = 0x9e3779b97f4a7c15;
    for p in 0..pool_packs {
        var tv: f32[16] = [0.0; 16];
        var rv: f32[16] = [0.0; 16];
        var sv: f32[16] = [0.0; 16];
        var wv: f32[16] = [0.0; 16];
        for l in 0..16 {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let u0: f32 = (st & 0xffffff) * 5.9604645e-8;
            tv[l] = u0 * 40.0;
            let r = 0.001 + u0 * 5.0;
            rv[l] = r;
            sv[l] = r * r * (0.2 + u0 * 2.0);
            wv[l] = 0.01;
        }
        t_pool[p] = tv;
        g_pool[p] = GridPack16 { rho: rv, sigma: sv, w: wv };
    }

    // Benchmark A: Boys F_0..F_4 (5 orders per point, 2-pack interleaved Estrin+FMA + batch-inv)
    var boys_wsum: f64[>..] = []; boys_wsum.resize(n_workers, 0.0);
    let t0 = clock();
    par for w in 0..n_workers {
        let p0 = (w * n_packs) / n_workers;
        let p1 = ((w + 1) * n_packs) / n_workers;
        var acc: f32[16] = [0.0; 16];
        var p = p0;
        while p + 4 <= p1 {
            boys_accum_4packs(t_pool[p & 1023], t_pool[(p + 1) & 1023], t_pool[(p + 2) & 1023], t_pool[(p + 3) & 1023], acc);
            p += 4;
        }
        while p + 2 <= p1 {
            boys_accum_2packs(t_pool[p & 1023], t_pool[(p + 1) & 1023], acc);
            p += 2;
        }
        while p < p1 {
            let bp = eval_boys_pack16(t_pool[p & 1023]);
            simd for l in 16 {
                acc[l] += bp.f0[l] + bp.f1[l] + bp.f2[l] + bp.f3[l] + bp.f4[l];
            }
            p += 1;
        }
        var s: f64 = 0.0;
        for l in 0..16 { s += acc[l]; }
        boys_wsum[w] = s;
    }
    let dt_boys = clock() - t0;
    var boys_sum: f64 = 0.0;
    for w in 0..n_workers { boys_sum += boys_wsum[w]; }
    let boys_mpts = n_pts / dt_boys / 1.0e6;

    // Benchmark B: DFT PBE XC (eps_x, v_x_rho, v_x_sigma, eps_c; 2-pack interleaved 0-div log + batch-inv)
    var pbe_wsum: f64[>..] = []; pbe_wsum.resize(n_workers, 0.0);
    let t1 = clock();
    par for w in 0..n_workers {
        let p0 = (w * n_packs) / n_workers;
        let p1 = ((w + 1) * n_packs) / n_workers;
        var acc: f32[16] = [0.0; 16];
        var p = p0;
        while p + 2 <= p1 {
            pbe_accum_2packs(g_pool[p & 1023], g_pool[(p + 1) & 1023], acc);
            p += 2;
        }
        while p < p1 {
            let po = eval_pbe_pack16(g_pool[p & 1023]);
            simd for l in 16 {
                acc[l] += po.e_xc[l] + 0.001 * (po.v_x_rho[l] + po.v_x_sigma[l]);
            }
            p += 1;
        }
        var s: f64 = 0.0;
        for l in 0..16 { s += acc[l]; }
        pbe_wsum[w] = s;
    }
    let dt_pbe = clock() - t1;
    var pbe_sum: f64 = 0.0;
    for w in 0..n_workers { pbe_sum += pbe_wsum[w]; }
    let pbe_mpts = n_pts / dt_pbe / 1.0e6;

    var msg: u8[>..] = [];
    format(msg, "quantum_chem ok | pts=", n_pts, " | boys: ");
    format_flt(msg, dt_boys * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, boys_mpts, 1);
    format(msg, " M pts/s, err=");
    format_flt(msg, boys_max_err, 7);
    format(msg, ") | pbe: ");
    format_flt(msg, dt_pbe * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, pbe_mpts, 1);
    format(msg, " M pts/s, rel=");
    format_flt(msg, pbe_max_rel, 7);
    format(msg, ") | sums=(");
    format_flt(msg, boys_sum, 1);
    format(msg, ", ");
    format_flt(msg, pbe_sum, 1);
    format(msg, ")\n");
    print(msg);
}
