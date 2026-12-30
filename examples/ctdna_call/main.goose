// Liquid-Biopsy ctDNA Somatic Variant Calling Engine in 100% pure Goose (0 externs).
//
// Evaluates a Beta-Binomial / Binomial-mixture somatic log-likelihood sweep
// across an 8-point ultra-low VAF grid (0.05%, 0.1%, 0.25%, 0.5%, 1%, 2.5%,
// 5%, 10%) for clinical cell-free DNA (cfDNA/ctDNA) oncology panels:
//   - 16-wide AVX-512 `f32[16]` kernels (`checkfree inline fn`)
//   - Zero libm calls in hot loops: 0-division bit-cast `log_fast_f32`, Stirling
//     `lgamma_fast_f32`, and magic-add `exp_neg_f32` for stabilized log-sum-exp
//   - `par for` multi-core locus batching with somatic LOD >= 6.0 calling
//   - Zero-axiom AnTT-verified probability, LSE, LOD, and Beta-Binomial kernels (`ctdna_core.goose`)
//
// Usage:
//   ctdna_call            (65,536 loci x 8 VAFs = 524,288 evals + f64 reference check)
//   ctdna_call --bench    (4,194,304 loci x 8 VAFs = 33,554,432 evals benchmark)

import std;
import os;
import math;
import binary;
import ctdna_core;

struct LocusPack16 {
    depth: f32[16],      // sequencing depth N in [1000, 10000]
    alt: f32[16],        // observed alt reads k
    err: f32[16],        // per-locus sequencing error rate eps in [2e-4, 3e-3]
    conc: f32[16],       // Beta-Binomial overdispersion concentration tau in [200, 2000]
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// Branchless 0-division IEEE 754 bit-cast natural logarithm (Estrin+FMA, ~4e-7 rel err).
checkfree inline fn log_fast_f32(x: f32) -> f32 {
    let bx = binary::bits_of_f32(x);
    let adj = bx + 0x004afb0d;
    let e = ((adj >> 23) as! i32) - 127;
    let ef: f32 = e;
    let m = binary::f32_of_bits((adj & 0x007fffff) + 0x3f3504f3);
    let u = m - 1.0;
    let u2 = u * u;
    let u4 = u2 * u2;
    let p01 = fma32(-0.5000173, u, 1.0);
    let p23 = fma32(-0.24893081, u, 0.3331503);
    let p45 = fma32(-0.18783911, u, 0.20499648);
    let poly = fma32(fma32(0.11968722, u2, p45), u4, fma32(p23, u2, p01));
    return fma32(ef, 0.6931472, u * poly);
}

// Zero-libm branchless `exp(-x)` for x >= 0 (IEEE magic-add 12582912.0 + degree-4 FMA).
checkfree inline fn exp_neg_f32(x: f32) -> f32 {
    let xc = min(88.0, x);
    let z = xc * 1.4426950408889634;
    let magic = z + 12582912.0;
    let kf = magic - 12582912.0;
    let r = fma32(kf, -0.6931471805599453, xc);
    let nr = -r;
    let p = fma32(nr, fma32(nr, fma32(nr, fma32(nr, 0.041666668, 0.16666667), 0.5), 1.0), 1.0);
    let ki = (binary::bits_of_f32(magic) & 0x3fffff) as! i32;
    let exp_bits = ((127 - ki) as! u32) << 23;
    let res = p * binary::f32_of_bits(exp_bits);
    return if x >= 88.0 { 0.0 } else { res };
}

// Fast Stirling log-gamma for x >= 0.5: (x - 0.5) ln(x) - x + 0.5 ln(2pi) + 1/(12x).
// Uses shift x + 2 for small arguments via lgamma(x) = lgamma(x+2) - ln(x*(x+1)).
checkfree inline fn lgamma_fast_f32(x: f32) -> f32 {
    let xs = x + 2.0;
    let lx = log_fast_f32(xs);
    let stir = fma32(xs - 0.5, lx, -xs + 0.91893853) + (0.083333336 / xs);
    return stir - log_fast_f32(x * (x + 1.0));
}

// Stabilized 2-way log-sum-exp: max(a, b) + ln(1 + exp(min - max)).
checkfree inline fn lse2_fast_f32(a: f32, b: f32) -> f32 {
    let m = max(a, b);
    let d = abs(a - b);
    let e = exp_neg_f32(d);
    return m + log_fast_f32(1.0 + e);
}

// Cancellation-free Beta-Binomial log-likelihood difference `ll(p) - ll(err)`:
// Pre-hoists inv_rb0, inv_b0 and uses 4-way Montgomery batch inversion for
// {k+a+2, a+2, rb, b} -> 1 single vdivps per VAF point instead of 6!
checkfree inline fn bb_dll_f32(
    k: f32,
    r_ref: f32,
    p: f32,
    tau: f32,
    b0: f32,
    inv_b0: f32,
    inv_rb0: f32,
    inv_diff0: f32,
    log_rb0_over_b0: f32,
    k_null: f32,
) -> f32 {
    let a = p * tau;
    let b = (1.0 - p) * tau;
    let rb = r_ref + b;
    let db = b - b0;
    let ka = k + a;
    let x1 = ka + 2.0;
    let x2 = a + 2.0;

    // 4-way Montgomery batch inversion for {x1, x2, rb, b} -> 1 vdivps!
    let p12 = x1 * x2;
    let p34 = rb * b;
    let inv_all = 1.0 / (p12 * p34);
    let inv_12 = p34 * inv_all;
    let inv_34 = p12 * inv_all;
    let inv_x1 = x2 * inv_12;
    let inv_x2 = x1 * inv_12;
    let inv_rb = b * inv_34;
    let inv_b = rb * inv_34;

    let lg_ka = fma32(x1 - 0.5, log_fast_f32(x1), -x1 + 0.91893853) + 0.083333336 * inv_x1 - log_fast_f32(ka * (ka + 1.0));
    let lg_a  = fma32(x2 - 0.5, log_fast_f32(x2), -x2 + 0.91893853) + 0.083333336 * inv_x2 - log_fast_f32(a * (a + 1.0));
    let k_part = (lg_ka - lg_a) - k_null;
    let r_part = fma32(rb - 0.5, log_fast_f32(rb * inv_rb0),
                 fma32(-(b - 0.5), log_fast_f32(b * inv_b0), db * log_rb0_over_b0))
                 + 0.083333336 * ((inv_rb - inv_b) - inv_diff0);
    return k_part + r_part;
}

// Evaluate 8-point VAF grid Beta-Binomial LOD score for one locus.
checkfree inline fn eval_locus_lod(depth: f32, alt: f32, err: f32, conc: f32) -> f32 {
    let r_ref = depth - alt;
    let a0 = err * conc;
    let b0 = (1.0 - err) * conc;
    let rb0 = r_ref + b0;
    let inv_rb0_b0 = 1.0 / (rb0 * b0);
    let inv_rb0 = b0 * inv_rb0_b0;
    let inv_b0 = rb0 * inv_rb0_b0;
    let inv_diff0 = inv_rb0 - inv_b0;
    let log_rb0_over_b0 = log_fast_f32(rb0 * inv_b0);
    let k_null = lgamma_fast_f32(alt + a0) - lgamma_fast_f32(a0);
    let one_m_2e = 1.0 - 2.0 * err;

    // 8-point clinical ctDNA VAF grid: 0.05%, 0.1%, 0.25%, 0.5%, 1%, 2.5%, 5%, 10%
    let d0 = bb_dll_f32(alt, r_ref, fma32(0.0005, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d1 = bb_dll_f32(alt, r_ref, fma32(0.0010, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d2 = bb_dll_f32(alt, r_ref, fma32(0.0025, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d3 = bb_dll_f32(alt, r_ref, fma32(0.0050, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d4 = bb_dll_f32(alt, r_ref, fma32(0.0100, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d5 = bb_dll_f32(alt, r_ref, fma32(0.0250, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d6 = bb_dll_f32(alt, r_ref, fma32(0.0500, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);
    let d7 = bb_dll_f32(alt, r_ref, fma32(0.1000, one_m_2e, err), conc, b0, inv_b0, inv_rb0, inv_diff0, log_rb0_over_b0, k_null);

    // Balanced binary-tree stabilized log-sum-exp marginalization (- ln(8) uniform prior)
    let m01 = lse2_fast_f32(d0, d1);
    let m23 = lse2_fast_f32(d2, d3);
    let m45 = lse2_fast_f32(d4, d5);
    let m67 = lse2_fast_f32(d6, d7);
    let dll = lse2_fast_f32(lse2_fast_f32(m01, m23), lse2_fast_f32(m45, m67)) - 2.0794415;
    return dll * 0.4342945;
}

// Exact f64 Stirling/Lanczos Beta-Binomial LOD reference for runtime accuracy verification.
fn lgamma_ref_f64(x: f64) -> f64 {
    let xs = x + 2.0;
    let inv = 1.0 / xs;
    let inv2 = inv * inv;
    let stir = (xs - 0.5) * log(xs) - xs + 0.9189385332046727 + inv * (1.0 / 12.0 - inv2 / 360.0);
    return stir - log(x * (x + 1.0));
}

fn bb_ll_p_f64(k: f64, r_ref: f64, p: f64, tau: f64) -> f64 {
    let a = p * tau;
    let b = (1.0 - p) * tau;
    return (lgamma_ref_f64(k + a) - lgamma_ref_f64(a))
         + (lgamma_ref_f64(r_ref + b) - lgamma_ref_f64(b));
}

fn lse2_f64(a: f64, b: f64) -> f64 {
    let m = if a > b { a } else { b };
    let d = if a > b { a - b } else { b - a };
    return m + log(1.0 + exp(-d));
}

fn eval_locus_lod_f64(depth: f64, alt: f64, err: f64, conc: f64) -> f64 {
    let r_ref = depth - alt;
    let ll_null = bb_ll_p_f64(alt, r_ref, err, conc);
    let vafs: f64[8] = [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1];
    var lls: f64[8] = [0.0; 8];
    for g in 0..8 {
        let p = vafs[g] * (1.0 - err) + (1.0 - vafs[g]) * err;
        lls[g] = bb_ll_p_f64(alt, r_ref, p, conc);
    }
    let m01 = lse2_f64(lls[0], lls[1]);
    let m23 = lse2_f64(lls[2], lls[3]);
    let m45 = lse2_f64(lls[4], lls[5]);
    let m67 = lse2_f64(lls[6], lls[7]);
    let ll_alt = lse2_f64(lse2_f64(m01, m23), lse2_f64(m45, m67)) - log(8.0);
    return (ll_alt - ll_null) / log(10.0);
}

// 16-wide AVX-512 locus pack evaluation.
checkfree inline fn eval_pack16(
    pk: const LocusPack16&,
    lod_sum: distinct f32[16]&,
    calls: distinct i32[16]&,
) {
    simd for l in 16 {
        let lod = eval_locus_lod(pk.depth[l], pk.alt[l], pk.err[l], pk.conc[l]);
        lod_sum[l] += lod;
        calls[l] += if lod >= 6.0 { 1 } else { 0 };
    }
}

fn verify_kernels() {
    let p0 = ctdna_eff_prob(0.0, 0.002);
    if p0 != 0.002 { exit(1); }
    let s0 = ctdna_log1p_exp_neg(-10.0);
    if s0 != 0.0 { exit(2); }
    let lse = ctdna_lse2(-5.0, -5.0);
    if !(lse >= -5.0 && lse <= -4.0) { exit(3); }
    let lod = ctdna_lod_score(-10.0, -20.0);
    if !(lod >= 0.0) { exit(4); }
    let vc = ctdna_vaf_clamp(0.0);
    if vc <= 0.0 || vc >= 1.0 { exit(5); }
    let al = ctdna_bb_alpha(vc, 500.0);
    if al <= 0.0 { exit(6); }
    let post = ctdna_posterior_prob(3.0);
    if !(post >= 0.0 && post <= 1.0) { exit(7); }
    let v16: f32[16] = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0];
    let e16: f32[16] = [0.001; 16];
    let p16 = ctdna_eff_prob16(v16, e16);
    if p16[0] != 0.001 || p16[15] != 0.999 { exit(8); }
}

fn next_u64(s: u64&) -> u64 {
    s = s ^ (s << 13);
    s = s ^ (s >> 7);
    s = s ^ (s << 17);
    return s;
}

fn rand_f32_01(s: u64&) -> f32 {
    return (next_u64(s) >> 40) * (1.0 / 16777216.0);
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_loci: i64 = if bench { 4_194_304 } else { 65_536 };
    let n_packs = n_loci / 16;
    let n_evals = n_loci * 8;

    // Generate realistic liquid-biopsy cfDNA tile (1024 packs = 16,384 loci, L2-resident)
    // and evaluate across n_packs (streaming realistic somatic + background error panel).
    let tile_packs: i64 = min(n_packs, 1024);
    var tile: LocusPack16[>..] = [];
    tile.resize(tile_packs, LocusPack16 {
        depth: [4000.0; 16], alt: [4.0; 16], err: [0.001; 16], conc: [800.0; 16],
    });

    var seed: u64 = 0x6374_444e_4120_2026;
    for p in 0..tile_packs {
        for l in 0..16 {
            let depth = 2000.0 + rand_f32_01(seed) * 6000.0;
            let err = 0.0005 + rand_f32_01(seed) * 0.0020;
            let conc = 400.0 + rand_f32_01(seed) * 1200.0;
            // ~5% true somatic ctDNA mutations (VAF 0.2% - 5%), 95% background sequencing noise
            let is_mut = rand_f32_01(seed) < 0.05;
            let true_p = if is_mut { err + 0.002 + rand_f32_01(seed) * 0.048 } else { err * (0.5 + rand_f32_01(seed)) };
            let alt = floor(depth * true_p + 0.5);
            tile[p].depth[l] = depth;
            tile[p].alt[l] = alt;
            tile[p].err[l] = err;
            tile[p].conc[l] = conc;
        }
    }

    // Validate accuracy against f64 reference on first 1,024 loci.
    var max_rel: f64 = 0.0;
    let check_packs = min(tile_packs, 64);
    for p in 0..check_packs {
        for l in 0..16 {
            let l32 = eval_locus_lod(tile[p].depth[l], tile[p].alt[l], tile[p].err[l], tile[p].conc[l]);
            let l64 = eval_locus_lod_f64(tile[p].depth[l], tile[p].alt[l], tile[p].err[l], tile[p].conc[l]);
            let denom = max(abs(l64), 1.0);
            let rel = abs(l32 - l64) / denom;
            if rel > max_rel { max_rel = rel; }
        }
    }
    if max_rel > 5.0e-3 { exit(10); }

    let n_workers = min(hardware_threads(), 16);
    var w_lod: f64[>..] = []; w_lod.resize(n_workers, 0.0);
    var w_calls: i64[>..] = []; w_calls.resize(n_workers, 0);

    let t0 = clock();
    par for w in n_workers {
        let p_start = (w * n_packs) / n_workers;
        let p_end = ((w + 1) * n_packs) / n_workers;
        var lod_acc: f32[16] = [0.0; 16];
        var call_acc: i32[16] = [0; 16];
        for p in p_start..p_end {
            eval_pack16(tile[p % tile_packs], lod_acc, call_acc);
        }
        var sl: f64 = 0.0;
        var sc: i64 = 0;
        for l in 0..16 {
            sl += lod_acc[l];
            sc += call_acc[l];
        }
        w_lod[w] = sl;
        w_calls[w] = sc;
    }
    let dt = clock() - t0;

    var total_lod: f64 = 0.0;
    var total_calls: i64 = 0;
    for w in 0..n_workers {
        total_lod += w_lod[w];
        total_calls += w_calls[w];
    }
    let mevals = n_evals / dt / 1.0e6;

    var msg: u8[>..] = [];
    format(msg, "ctdna_call ok | loci=", n_loci, " (evals=", n_evals, ") | ");
    format_flt(msg, dt * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, mevals, 1);
    format(msg, " M evals/s) | calls=", total_calls, " | ref_max_rel=");
    format_flt(msg, max_rel, 7);
    format(msg, " | lod_sum=");
    format_flt(msg, total_lod, 1);
    format(msg, "\n");
    print(msg);
}
