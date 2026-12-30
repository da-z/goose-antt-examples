// Pure-Goose AVX-512 Two-Stream Atmospheric Radiative Transfer & Adding-Doubling
// (Meador-Weaver / RRTMGP diffuse two-stream, 0 externs, 0 libm in hot loop).
//
// Combines a 64-layer vertical atmospheric column (boundary layer + mid-level
// cloud deck + stratosphere) using 2-pack interleaved 16-lane AVX-512
// (32 columns simultaneously), zero-sqrt bit-cast rsqrt, zero-libm range-reduced
// exp(-k*tau), and 2-way Montgomery batch inversion for both the two-stream
// layer solver and the Adding-Doubling vertical combination.

import std;
import os;
import math;
import binary;
import rad_core;

let N_LAYERS: i64 = 64;

struct ColPack16 {
    tau: f32[16],
    ssa: f32[16],
    g: f32[16],
    r_out: f32[16],
    t_out: f32[16],
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// Zero-sqrt fast sqrt(x) = x * rsqrt(x) via IEEE 754 magic bit-cast + 2 NR steps.
// Accurate to ~1e-6 relative error for x in [1e-4, 16].
checkfree inline fn fast_sqrt_f32(x: f32) -> f32 {
    let bits = binary::bits_of_f32(x);
    let y0 = binary::f32_of_bits(0x5f375a86 - (bits >> 1));
    let hx = 0.5 * x;
    let y1 = y0 * fma32(-hx, y0 * y0, 1.5);
    let y2 = y1 * fma32(-hx, y1 * y1, 1.5);
    return x * y2;
}

// Zero-libm exp(-x) for x >= 0 via base-2 range reduction + degree-4 minimax
// polynomial on r in [-0.5, 0.5]. Accurate to < 2e-6 across [0, 32].
checkfree inline fn fast_exp_neg_f32(x: f32) -> f32 {
    let xc = min(32.0, x);
    let t = xc * 1.44269504;
    let ki = (t + 0.5) as! i32;
    let r = ki - t;
    let p = fma32(r, fma32(r, fma32(r, fma32(r, 0.00961813, 0.05550411), 0.24022651), 0.69314718), 1.0);
    let scale = binary::f32_of_bits(((127 - ki) as! u32) << 23);
    return p * scale;
}

// 4-pack interleaved (64 columns x 64 layers) AVX-512 two-stream + Adding-Doubling
// with 4-way Montgomery batch inversion (1 vdivps per 64 columns!).
checkfree inline fn run_rad_quad(
    pa: ColPack16&,
    pb: ColPack16&,
    pc: ColPack16&,
    pd: ColPack16&,
    tau_prof: distinct const f32[64]&,
    ssa_prof: distinct const f32[64]&,
    g_prof: distinct const f32[64]&,
) {
    var a = pa;
    var b = pb;
    var c = pc;
    var d = pd;
    simd for l in 16 {
        let tc_a = a.tau[l]; let sc_a = a.ssa[l]; let gc_a = a.g[l];
        let tc_b = b.tau[l]; let sc_b = b.ssa[l]; let gc_b = b.g[l];
        let tc_c = c.tau[l]; let sc_c = c.ssa[l]; let gc_c = c.g[l];
        let tc_d = d.tau[l]; let sc_d = d.ssa[l]; let gc_d = d.g[l];

        var rt_a: f32 = 0.0; var tt_a: f32 = 1.0;
        var rt_b: f32 = 0.0; var tt_b: f32 = 1.0;
        var rt_c: f32 = 0.0; var tt_c: f32 = 1.0;
        var rt_d: f32 = 0.0; var tt_d: f32 = 1.0;

        for lay in 0..64 {
            let tp = tau_prof[lay]; let sp = ssa_prof[lay]; let gp = g_prof[lay];

            let g1_a = rad_gamma1(sc_a * sp, gc_a * gp); let g2_a = rad_gamma2(sc_a * sp, gc_a * gp);
            let k_a = fast_sqrt_f32((g1_a - g2_a) * (g1_a + g2_a));
            let e_a = fast_exp_neg_f32(k_a * (tc_a * tp)); let e2_a = e_a * e_a;
            let dts_a = rad_two_stream_denom(k_a, g1_a, e2_a);

            let g1_b = rad_gamma1(sc_b * sp, gc_b * gp); let g2_b = rad_gamma2(sc_b * sp, gc_b * gp);
            let k_b = fast_sqrt_f32((g1_b - g2_b) * (g1_b + g2_b));
            let e_b = fast_exp_neg_f32(k_b * (tc_b * tp)); let e2_b = e_b * e_b;
            let dts_b = rad_two_stream_denom(k_b, g1_b, e2_b);

            let g1_c = rad_gamma1(sc_c * sp, gc_c * gp); let g2_c = rad_gamma2(sc_c * sp, gc_c * gp);
            let k_c = fast_sqrt_f32((g1_c - g2_c) * (g1_c + g2_c));
            let e_c = fast_exp_neg_f32(k_c * (tc_c * tp)); let e2_c = e_c * e_c;
            let dts_c = rad_two_stream_denom(k_c, g1_c, e2_c);

            let g1_d = rad_gamma1(sc_d * sp, gc_d * gp); let g2_d = rad_gamma2(sc_d * sp, gc_d * gp);
            let k_d = fast_sqrt_f32((g1_d - g2_d) * (g1_d + g2_d));
            let e_d = fast_exp_neg_f32(k_d * (tc_d * tp)); let e2_d = e_d * e_d;
            let dts_d = rad_two_stream_denom(k_d, g1_d, e2_d);

            // 4-way Montgomery batch inversion (1 vdivps / 64 cols!)
            let pab = dts_a * dts_b;
            let pcd = dts_c * dts_d;
            let inv_all = 1.0 / (pab * pcd);
            let inv_ab = pcd * inv_all;
            let inv_cd = pab * inv_all;
            let inv_dts_a = dts_b * inv_ab; let inv_dts_b = dts_a * inv_ab;
            let inv_dts_c = dts_d * inv_cd; let inv_dts_d = dts_c * inv_cd;

            let r_lay_a = g2_a * (1.0 - e2_a) * inv_dts_a; let t_lay_a = (2.0 * k_a * e_a) * inv_dts_a;
            let r_lay_b = g2_b * (1.0 - e2_b) * inv_dts_b; let t_lay_b = (2.0 * k_b * e_b) * inv_dts_b;
            let r_lay_c = g2_c * (1.0 - e2_c) * inv_dts_c; let t_lay_c = (2.0 * k_c * e_c) * inv_dts_c;
            let r_lay_d = g2_d * (1.0 - e2_d) * inv_dts_d; let t_lay_d = (2.0 * k_d * e_d) * inv_dts_d;

            let dad_a = rad_add_denom(rt_a, r_lay_a); let dad_b = rad_add_denom(rt_b, r_lay_b);
            let dad_c = rad_add_denom(rt_c, r_lay_c); let dad_d = rad_add_denom(rt_d, r_lay_d);
            let qab = dad_a * dad_b;
            let qcd = dad_c * dad_d;
            let inv_q = 1.0 / (qab * qcd);
            let inv_qab = qcd * inv_q;
            let inv_qcd = qab * inv_q;

            let inv_dad_a = dad_b * inv_qab; let inv_dad_b = dad_a * inv_qab;
            let inv_dad_c = dad_d * inv_qcd; let inv_dad_d = dad_c * inv_qcd;

            rt_a = rad_add_refl(rt_a, tt_a, r_lay_a, inv_dad_a); tt_a = rad_add_trans(tt_a, t_lay_a, inv_dad_a);
            rt_b = rad_add_refl(rt_b, tt_b, r_lay_b, inv_dad_b); tt_b = rad_add_trans(tt_b, t_lay_b, inv_dad_b);
            rt_c = rad_add_refl(rt_c, tt_c, r_lay_c, inv_dad_c); tt_c = rad_add_trans(tt_c, t_lay_c, inv_dad_c);
            rt_d = rad_add_refl(rt_d, tt_d, r_lay_d, inv_dad_d); tt_d = rad_add_trans(tt_d, t_lay_d, inv_dad_d);
        }

        a.r_out[l] = rt_a; a.t_out[l] = tt_a;
        b.r_out[l] = rt_b; b.t_out[l] = tt_b;
        c.r_out[l] = rt_c; c.t_out[l] = tt_c;
        d.r_out[l] = rt_d; d.t_out[l] = tt_d;
    }
    pa = a; pb = b; pc = c; pd = d;
}

// 2-pack interleaved (32 columns x 64 layers) AVX-512 two-stream + Adding-Doubling.
checkfree inline fn run_rad_pair(
    pa: ColPack16&,
    pb: ColPack16&,
    tau_prof: distinct const f32[64]&,
    ssa_prof: distinct const f32[64]&,
    g_prof: distinct const f32[64]&,
) {
    var a = pa;
    var b = pb;
    simd for l in 16 {
        let tc_a = a.tau[l];
        let sc_a = a.ssa[l];
        let gc_a = a.g[l];

        let tc_b = b.tau[l];
        let sc_b = b.ssa[l];
        let gc_b = b.g[l];

        var rt_a: f32 = 0.0;
        var tt_a: f32 = 1.0;
        var rt_b: f32 = 0.0;
        var tt_b: f32 = 1.0;

        for lay in 0..64 {
            let tp = tau_prof[lay];
            let sp = ssa_prof[lay];
            let gp = g_prof[lay];

            let tau_a = tc_a * tp;
            let ssa_a = sc_a * sp;
            let g_a = gc_a * gp;

            let tau_b = tc_b * tp;
            let ssa_b = sc_b * sp;
            let g_b = gc_b * gp;

            // Verified two-stream scattering coefficients
            let g1_a = rad_gamma1(ssa_a, g_a);
            let g2_a = rad_gamma2(ssa_a, g_a);
            let k_a = fast_sqrt_f32((g1_a - g2_a) * (g1_a + g2_a));
            let e_a = fast_exp_neg_f32(k_a * tau_a);
            let e2_a = e_a * e_a;
            let dts_a = rad_two_stream_denom(k_a, g1_a, e2_a);

            let g1_b = rad_gamma1(ssa_b, g_b);
            let g2_b = rad_gamma2(ssa_b, g_b);
            let k_b = fast_sqrt_f32((g1_b - g2_b) * (g1_b + g2_b));
            let e_b = fast_exp_neg_f32(k_b * tau_b);
            let e2_b = e_b * e_b;
            let dts_b = rad_two_stream_denom(k_b, g1_b, e2_b);

            // 2-way Montgomery batch inversion for two-stream denominators (1 vdivps / 32 cols)
            let inv_ts_ab = 1.0 / (dts_a * dts_b);
            let inv_dts_a = dts_b * inv_ts_ab;
            let inv_dts_b = dts_a * inv_ts_ab;

            let r_lay_a = g2_a * (1.0 - e2_a) * inv_dts_a;
            let t_lay_a = (2.0 * k_a * e_a) * inv_dts_a;

            let r_lay_b = g2_b * (1.0 - e2_b) * inv_dts_b;
            let t_lay_b = (2.0 * k_b * e_b) * inv_dts_b;

            // Verified Adding-Doubling denominators + 2-way Montgomery batch inversion
            let dad_a = rad_add_denom(rt_a, r_lay_a);
            let dad_b = rad_add_denom(rt_b, r_lay_b);
            let inv_ad_ab = 1.0 / (dad_a * dad_b);
            let inv_dad_a = dad_b * inv_ad_ab;
            let inv_dad_b = dad_a * inv_ad_ab;

            // Verified Adding-Doubling vertical layer combination
            rt_a = rad_add_refl(rt_a, tt_a, r_lay_a, inv_dad_a);
            tt_a = rad_add_trans(tt_a, t_lay_a, inv_dad_a);

            rt_b = rad_add_refl(rt_b, tt_b, r_lay_b, inv_dad_b);
            tt_b = rad_add_trans(tt_b, t_lay_b, inv_dad_b);
        }

        a.r_out[l] = rt_a;
        a.t_out[l] = tt_a;
        b.r_out[l] = rt_b;
        b.t_out[l] = tt_b;
    }
    pa = a;
    pb = b;
}

fn run_all_columns(
    packs: ColPack16[:],
    tau_prof: distinct const f32[64]&,
    ssa_prof: distinct const f32[64]&,
    g_prof: distinct const f32[64]&,
    n_workers: i64,
) {
    par for w in n_workers {
        let my_packs = packs.chunk(w, n_workers);
        let np = my_packs.len;
        var p: i64 = 0;
        while p + 3 < np {
            run_rad_quad(my_packs[p], my_packs[p + 1], my_packs[p + 2], my_packs[p + 3], tau_prof, ssa_prof, g_prof);
            p += 4;
        }
        while p + 1 < np {
            run_rad_pair(my_packs[p], my_packs[p + 1], tau_prof, ssa_prof, g_prof);
            p += 2;
        }
    }
}

// Exact f64 reference for a single 64-layer atmospheric column.
fn ref_column_f64(
    tc: f64,
    sc: f64,
    gc: f64,
    tau_prof: const f32[64]&,
    ssa_prof: const f32[64]&,
    g_prof: const f32[64]&,
) -> f64, f64 {
    var rt: f64 = 0.0;
    var tt: f64 = 1.0;
    for lay in 0..64 {
        let tau = tc * tau_prof[lay];
        let ssa = sc * ssa_prof[lay];
        let g = gc * g_prof[lay];
        let g1 = 2.0 - ssa * (1.0 + g);
        let g2 = ssa * (1.0 - g);
        let k = sqrt((g1 - g2) * (g1 + g2));
        let e = exp(-k * tau);
        let e2 = e * e;
        let dts = k * (1.0 + e2) + g1 * (1.0 - e2);
        let r_lay = g2 * (1.0 - e2) / dts;
        let t_lay = (2.0 * k * e) / dts;
        let inv_d = 1.0 / (1.0 - rt * r_lay);
        rt = rt + tt * tt * r_lay * inv_d;
        tt = tt * t_lay * inv_d;
    }
    return rt, tt;
}

fn verify_kernels() {
    var r1: f32[16] = [0.0; 16];
    var r2: f32[16] = [0.0; 16];
    for i in 0..16 {
        r1[i] = 0.1 + 0.04 * i;
        r2[i] = 0.05 + 0.05 * i;
    }
    let d16 = rad_add_denom16(r1, r2);
    for i in 0..16 {
        if d16[i] < 0.0625 || d16[i] > 1.0 { exit(1); }
    }
    let inv_d = 1.0 / rad_add_denom(0.3, 0.4);
    let e_tot = rad_add_energy(0.3, 0.5, 0.4, 0.4, inv_d);
    if e_tot < 0.0 || e_tot > 1.0 { exit(2); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_cols: i64 = if bench { 1_048_576 } else { 65_536 };
    let n_packs: i64 = n_cols / 16;

    var tau_prof: f32[64] = [0.0; 64];
    var ssa_prof: f32[64] = [0.0; 64];
    var g_prof: f32[64] = [0.0; 64];
    for lay in 0..64 {
        let z = (lay as f32) / 64.0;
        let is_cloud: f32 = if lay >= 16 && lay < 28 { 1.0 } else { 0.0 };
        tau_prof[lay] = 0.02 + 0.08 * (1.0 - z) + 0.35 * is_cloud;
        ssa_prof[lay] = 0.55 + 0.25 * (1.0 - z) + 0.12 * is_cloud;
        g_prof[lay] = 0.40 + 0.35 * is_cloud + 0.10 * (1.0 - z);
    }

    var packs: ColPack16[>..] = [];
    packs.resize(n_packs, ColPack16 {
        tau: [0.0; 16], ssa: [0.0; 16], g: [0.0; 16],
        r_out: [0.0; 16], t_out: [0.0; 16],
    });

    var rng: u64 = 0x517cc1b727220a95;
    for p in 0..n_packs {
        for l in 0..16 {
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u0 = ((rng >> 40) as f32) * (1.0 / 16777216.0);
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u1 = ((rng >> 40) as f32) * (1.0 / 16777216.0);
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u2 = ((rng >> 40) as f32) * (1.0 / 16777216.0);

            packs[p].tau[l] = 0.25 + 1.50 * u0;
            packs[p].ssa[l] = 0.80 + 0.19 * u1;
            packs[p].g[l] = 0.75 + 0.24 * u2;
        }
    }

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && n_packs % (n_workers * 2 * 2) == 0 {
        n_workers *= 2;
    }

    // Warmup
    run_all_columns(packs, tau_prof, ssa_prof, g_prof, n_workers);

    let t0 = clock();
    run_all_columns(packs, tau_prof, ssa_prof, g_prof, n_workers);
    let dt_s = clock() - t0;
    let g_lc_s = (n_cols * N_LAYERS) / dt_s / 1.0e9;

    // Checksums & global energy conservation (R + T <= 1)
    var sum_r: f64 = 0.0;
    var max_rt: f64 = 0.0;
    for p in 0..n_packs {
        for l in 0..16 {
            let rc: f64 = packs[p].r_out[l];
            let tc: f64 = packs[p].t_out[l];
            sum_r += rc;
            let rt = rc + tc;
            if rt > max_rt { max_rt = rt; }
        }
    }
    if max_rt > 1.00001 { exit(10); }

    // Reference f64 accuracy check on 256 strided columns (covers both pa/pb and all 16 lanes)
    var ref_max_err: f64 = 0.0;
    for k in 0..256 {
        let p = (k * 257) % n_packs;
        let lane = k & 15;
        let ref_r, ref_t = ref_column_f64(
            packs[p].tau[lane], packs[p].ssa[lane], packs[p].g[lane],
            tau_prof, ssa_prof, g_prof,
        );
        let er = abs(packs[p].r_out[lane] - ref_r);
        let et = abs(packs[p].t_out[lane] - ref_t);
        if er > ref_max_err { ref_max_err = er; }
        if et > ref_max_err { ref_max_err = et; }
    }
    if ref_max_err > 1.0e-4 { exit(11); }

    var msg: u8[>..] = [];
    format(msg, "rad_transfer ok | cols=", n_cols, " layers=", N_LAYERS, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_lc_s, 2);
    format(msg, " G layer-cols/s) | ref_max_err=");
    format_flt(msg, ref_max_err, 7);
    format(msg, " | max_RT=");
    format_flt(msg, max_rt, 6);
    format(msg, " | sum_R=");
    format_flt(msg, sum_r, 1);
    print(msg);
}
