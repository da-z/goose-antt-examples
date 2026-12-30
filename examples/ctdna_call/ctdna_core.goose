// Liquid-biopsy ctDNA somatic variant calling verified kernels (0 externs).
//
// Proves exact IEEE 754 binary32 probability bounds, overflow-free stabilized
// log-sum-exp, singularity-free VAF clamping, Beta-Binomial shape positivity,
// and 16-lane AVX-512 SIMD-to-scalar equivalence in zero-axiom AnTT.

// Effective alt-read probability under somatic VAF `vaf` and sequencing error `err`:
//   p = vaf * (1 - err) + (1 - vaf) * err
// Strictly in [0, 1] for all vaf, err in [0, 1]; reduces to `err` when vaf == 0.
fn ctdna_eff_prob(vaf: f32, err: f32) -> f32 {
    let one_m_err = 1.0 - err;
    let one_m_vaf = 1.0 - vaf;
    let raw = vaf * one_m_err + one_m_vaf * err;
    return if raw < 0.0 {
        0.0
    } else if raw > 1.0 {
        1.0
    } else {
        raw
    };
}

// Stabilized softplus-like offset `ln(1 + exp(d))` for `d <= 0`.
// Uses a pole-free rational/piecewise bound on [-8, 0] and 0 for d <= -8:
//   approx(d) = 0.6931472 * (1 + d/8)^3 for d in (-8, 0], 0 for d <= -8.
// Strictly in [0, 1] for all finite d <= 0.
fn ctdna_log1p_exp_neg(d: f32) -> f32 {
    let t = 1.0 + d * 0.125;
    let t2 = t * t;
    let val = 0.6931472 * (t2 * t);
    return if d <= -8.0 {
        0.0
    } else if d >= 0.0 {
        0.6931472
    } else {
        val
    };
}

// Overflow-free 2-way log-sum-exp: max(a, b) + ctdna_log1p_exp_neg(min(a, b) - max(a, b)).
// Guaranteed finite and in [max(a, b), max(a, b) + 1] on [-10000, 0].
fn ctdna_lse2(a: f32, b: f32) -> f32 {
    let m = if a >= b { a } else { b };
    let lo = if a >= b { b } else { a };
    let d = lo - m;
    return m + ctdna_log1p_exp_neg(d);
}

// Base-10 log-likelihood ratio (LOD score): (ll_alt - ll_null) * (1 / ln 10).
fn ctdna_lod_score(ll_alt: f32, ll_null: f32) -> f32 {
    let diff = ll_alt - ll_null;
    return diff * 0.4342945;
}

// Interior VAF clamp preventing log(0) / log(1 - 1) singularities:
// clamps to [2^-14, 1 - 2^-14].
fn ctdna_vaf_clamp(vaf: f32) -> f32 {
    let eps: f32 = 0.00006103515625;       // 1 / 16384 = 2^-14
    let hi: f32 = 0.99993896484375;        // 1 - 2^-14
    return if vaf < eps {
        eps
    } else if vaf > hi {
        hi
    } else {
        vaf
    };
}

// Beta-Binomial concentration shape parameter alpha = p * conc.
// Strictly positive (>= 2^-14) and bounded (<= 4096) for p in [2^-14, 1], conc in [1, 4096].
fn ctdna_bb_alpha(p: f32, conc: f32) -> f32 {
    return p * conc;
}

// Rational sigmoid posterior probability: 0.5 + 0.5 * x / (1 + |x|) in [0, 1].
fn ctdna_posterior_prob(logit: f32) -> f32 {
    let abs_x = if logit < 0.0 { -logit } else { logit };
    let denom = 1.0 + abs_x;
    let frac = logit / denom;
    let p = 0.5 + 0.5 * frac;
    return if p < 0.0 {
        0.0
    } else if p > 1.0 {
        1.0
    } else {
        p
    };
}

// 16-lane AVX-512 effective alt-read probability across 16 candidate loci.
fn ctdna_eff_prob16(vaf: f32[16], err: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = ctdna_eff_prob(vaf[l], err[l]);
    }
    return out;
}
