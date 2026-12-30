// AutoDock Vina Virtual Drug Screening Engine in 100% pure Goose (0 externs).
//
// Screens ligand-pose atoms against a 512-atom receptor binding pocket
// (packed into 32 L1-resident 16-wide `RecPack16` tiles = 12 KiB) using the
// Trott & Olson (2010) AutoDock Vina intermolecular scoring function
// (gauss1, gauss2, steric repulsion, hydrophobic, hydrogen-bond) and
// analytical force gradients:
//   - 2-pack interleaved 16-wide AVX-512 `f32[16]` kernels (`checkfree inline fn`)
//   - Zero `vsqrtps`: 2-NR IEEE 754 bit-cast `rsqrt2_f32` (`r = r2 * inv_r`)
//   - Zero libm calls in hot loops: magic-add `12582912.0` range-reduced FMA `exp_neg_f32`
//   - `par for` multi-core pose screening with per-worker energy & force accumulators
//   - Zero-axiom AnTT-verified scoring & Newton's 3rd law kernels (`vina_core.goose`)
//
// Usage:
//   vina_dock            (512 lig x 512 rec = 262,144 pairs + f64 reference check)
//   vina_dock --bench    (65,536 lig x 512 rec = 33,554,432 pairs virtual screening)

import std;
import os;
import math;
import binary;
import vina_core;

struct RecPack16 {
    x: f32[16],
    y: f32[16],
    z: f32[16],
    rad: f32[16],
    is_hyd: f32[16],    // 1.0 if receptor atom is hydrophobic
    is_hb: f32[16],     // 1.0 if receptor atom is H-bond donor/acceptor
}

struct LigAtom {
    x: f32,
    y: f32,
    z: f32,
    rad: f32,
    is_hyd: f32,
    is_hb: f32,
}

struct VinaAccum16 {
    e: f32[16],
    fx: f32[16],
    fy: f32[16],
    fz: f32[16],
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// 2-Newton-Raphson IEEE 754 bit-cast reciprocal square root (~1e-6 rel err, 0 vsqrtps).
checkfree inline fn rsqrt2_f32(x: f32) -> f32 {
    let y0 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(x) >> 1));
    let hx = 0.5 * x;
    let y1 = y0 * fma32(-hx, y0 * y0, 1.5);
    return y1 * fma32(-hx, y1 * y1, 1.5);
}

// Zero-libm branchless `exp(-x)` for x >= 0 using IEEE magic-add `12582912.0` + degree-4 FMA Horner.
checkfree inline fn exp_neg_f32(x: f32) -> f32 {
    let xc = if x > 88.0 { 88.0 } else { x };
    let z = xc * 1.4426950408889634; // xc / ln(2)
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

// Branchless AutoDock Vina scalar pair kernel (energy + force coefficient c = -(dE/dr)/r).
checkfree inline fn vina_pair_eval(
    r2: f32,
    rad_sum: f32,
    is_hyd: f32,
    is_hb: f32,
    out_coeff: f32&,
) -> f32 {
    let mask = if r2 < 64.0 { 1.0 } else { 0.0 };
    let r2_safe = if r2 > 0.25 { r2 } else { 0.25 };
    let inv_r = rsqrt2_f32(r2_safe);
    let r = r2_safe * inv_r;
    let d = r - rad_sum;

    // Gauss 1: exp(-4 d^2), deriv = -8 d * g1
    let g1 = exp_neg_f32(4.0 * d * d);
    let dg1 = -8.0 * d * g1;

    // Gauss 2: exp(-0.25 (d - 3.0)^2), deriv = -0.5 (d - 3) * g2
    let dm3 = d - 3.0;
    let g2 = exp_neg_f32(0.25 * dm3 * dm3);
    let dg2 = -0.5 * dm3 * g2;

    // Steric repulsion: d^2 if d < 0 else 0
    let rep = if d < 0.0 { d * d } else { 0.0 };
    let drep = if d < 0.0 { 2.0 * d } else { 0.0 };

    // Hydrophobic: 1 for d <= 0.5, 1.5 - d for 0.5 < d < 1.5, 0 for d >= 1.5
    let hyd = if d <= 0.5 { 1.0 } else if d >= 1.5 { 0.0 } else { 1.5 - d };
    let dhyd = if d > 0.5 && d < 1.5 { -1.0 } else { 0.0 };

    // Hydrogen bond: 1 for d <= -0.7, -d/0.7 for -0.7 < d < 0, 0 for d >= 0
    let hb = if d <= -0.7 { 1.0 } else if d >= 0.0 { 0.0 } else { (-d) * 1.4285715 };
    let dhb = if d > -0.7 && d < 0.0 { -1.4285715 } else { 0.0 };

    let e = fma32(-0.035579, g1, fma32(-0.005156, g2, fma32(0.840245, rep, fma32(-0.035069, is_hyd * hyd, -0.587439 * (is_hb * hb)))));
    let de = fma32(-0.035579, dg1, fma32(-0.005156, dg2, fma32(0.840245, drep, fma32(-0.035069, is_hyd * dhyd, -0.587439 * (is_hb * dhb)))));
    out_coeff = (-de * inv_r) * mask;
    return e * mask;
}

// Exact f64 AutoDock Vina reference for runtime accuracy verification.
fn vina_ref_f64(
    r2: f64,
    rad_sum: f64,
    is_hyd: f64,
    is_hb: f64,
    out_coeff: f64&,
) -> f64 {
    if r2 >= 64.0 {
        out_coeff = 0.0;
        return 0.0;
    }
    let r2_safe = if r2 > 0.25 { r2 } else { 0.25 };
    let r = sqrt(r2_safe);
    let d = r - rad_sum;
    let g1 = exp(-4.0 * d * d);
    let dg1 = -8.0 * d * g1;
    let dm3 = d - 3.0;
    let g2 = exp(-0.25 * dm3 * dm3);
    let dg2 = -0.5 * dm3 * g2;
    let rep = if d < 0.0 { d * d } else { 0.0 };
    let drep = if d < 0.0 { 2.0 * d } else { 0.0 };
    let hyd = if d <= 0.5 { 1.0 } else if d >= 1.5 { 0.0 } else { 1.5 - d };
    let dhyd = if d > 0.5 && d < 1.5 { -1.0 } else { 0.0 };
    let hb = if d <= -0.7 { 1.0 } else if d >= 0.0 { 0.0 } else { -d / 0.7 };
    let dhb = if d > -0.7 && d < 0.0 { -1.0 / 0.7 } else { 0.0 };
    let e = -0.035579 * g1 - 0.005156 * g2 + 0.840245 * rep - 0.035069 * is_hyd * hyd - 0.587439 * is_hb * hb;
    let de = -0.035579 * dg1 - 0.005156 * dg2 + 0.840245 * drep - 0.035069 * is_hyd * dhyd - 0.587439 * is_hb * dhb;
    out_coeff = -de / r;
    return e;
}

// 2-ligand x 16-receptor AVX-512 tile evaluation (halves receptor L1 loads, 32 pairs/step).
checkfree inline fn eval_2lig_vs_rec(
    l0: LigAtom,
    l1: LigAtom,
    rec: const RecPack16[:],
    acc: VinaAccum16&,
) {
    let lx0 = l0.x; let ly0 = l0.y; let lz0 = l0.z;
    let lrad0 = l0.rad; let lhyd0 = l0.is_hyd; let lhb0 = l0.is_hb;
    let lx1 = l1.x; let ly1 = l1.y; let lz1 = l1.z;
    let lrad1 = l1.rad; let lhyd1 = l1.is_hyd; let lhb1 = l1.is_hb;
    var ae = acc.e; var afx = acc.fx; var afy = acc.fy; var afz = acc.fz;
    for p in 0..rec.len {
        let rp = rec[p];
        simd for l in 16 {
            let rx = rp.x[l]; let ry = rp.y[l]; let rz = rp.z[l];
            let rrad = rp.rad[l]; let rhyd = rp.is_hyd[l]; let rhb = rp.is_hb[l];

            let dx0 = lx0 - rx; let dy0 = ly0 - ry; let dz0 = lz0 - rz;
            let dx1 = lx1 - rx; let dy1 = ly1 - ry; let dz1 = lz1 - rz;
            let r20 = fma32(dx0, dx0, fma32(dy0, dy0, dz0 * dz0));
            let r21 = fma32(dx1, dx1, fma32(dy1, dy1, dz1 * dz1));
            var c0: f32 = 0.0;
            var c1: f32 = 0.0;
            let e0 = vina_pair_eval(r20, lrad0 + rrad, lhyd0 * rhyd, lhb0 * rhb, c0);
            let e1 = vina_pair_eval(r21, lrad1 + rrad, lhyd1 * rhyd, lhb1 * rhb, c1);
            ae[l] += e0 + e1;
            afx[l] = fma32(c0, dx0, fma32(c1, dx1, afx[l]));
            afy[l] = fma32(c0, dy0, fma32(c1, dy1, afy[l]));
            afz[l] = fma32(c0, dz0, fma32(c1, dz1, afz[l]));
        }
    }
    acc.e = ae; acc.fx = afx; acc.fy = afy; acc.fz = afz;
}

fn verify_kernels() {
    if vina_repulsion(0.5) != 0.0 { exit(1); }
    if vina_repulsion(-1.0) != 1.0 { exit(2); }
    if vina_repulsion_deriv(0.0) != 0.0 { exit(3); }
    if vina_hydrophobic(0.2) != 1.0 || vina_hydrophobic(2.0) != 0.0 { exit(4); }
    if vina_hbond(-1.0) != 1.0 || vina_hbond(0.1) != 0.0 { exit(5); }
    if vina_cutoff_mask(64.0, 64.0) != 0.0 || vina_cutoff_mask(10.0, 64.0) != 1.0 { exit(6); }
    let e = vina_weighted_energy(0.5, 0.5, 0.25, 0.5, 0.5, 1.0, 1.0);
    if !(e >= -1.0 && e <= 64.0) { exit(7); }
    let f1 = vina_pair_force(1.25, -0.5, 0.75, 2.5);
    let f2 = vina_pair_force(-1.25, 0.5, -0.75, 2.5);
    if f1.x != -f2.x || f1.y != -f2.y || f1.z != -f2.z { exit(8); }
    let d16: f32[16] = [-1.0, -0.5, -0.2, 0.0, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, -0.7, 0.1, 0.6, 1.4, 3.0];
    let t16 = vina_terms_step16(d16);
    if t16[0] != 2.0 || t16[15] != 0.0 { exit(9); }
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
    let n_rec: i64 = 512;
    let n_rec_packs = n_rec / 16; // 32 L1-resident tiles (12 KiB)
    let n_lig: i64 = if bench { 65_536 } else { 512 };
    let n_pairs = n_lig * n_rec;

    // 512-atom receptor binding pocket in [-10, 10]^3 Angstrom box.
    var rec: RecPack16[>..] = [];
    rec.resize(n_rec_packs, RecPack16 {
        x: [0.0; 16], y: [0.0; 16], z: [0.0; 16],
        rad: [1.7; 16], is_hyd: [0.0; 16], is_hb: [0.0; 16],
    });
    var seed: u64 = 0x5649_4e41_2026_0001;
    for p in 0..n_rec_packs {
        for l in 0..16 {
            rec[p].x[l] = (rand_f32_01(seed) * 2.0 - 1.0) * 10.0;
            rec[p].y[l] = (rand_f32_01(seed) * 2.0 - 1.0) * 10.0;
            rec[p].z[l] = (rand_f32_01(seed) * 2.0 - 1.0) * 10.0;
            rec[p].rad[l] = 1.4 + rand_f32_01(seed) * 0.6;
            rec[p].is_hyd[l] = if rand_f32_01(seed) < 0.55 { 1.0 } else { 0.0 };
            rec[p].is_hb[l] = if rand_f32_01(seed) < 0.30 { 1.0 } else { 0.0 };
        }
    }

    // Ligand-pose atoms positioned inside the binding pocket [-6, 6]^3 Angstrom.
    var ligs: LigAtom[>..] = [];
    ligs.resize(n_lig, LigAtom { x: 0.0, y: 0.0, z: 0.0, rad: 1.7, is_hyd: 0.0, is_hb: 0.0 });
    for i in 0..n_lig {
        ligs[i] = LigAtom {
            x: (rand_f32_01(seed) * 2.0 - 1.0) * 6.0,
            y: (rand_f32_01(seed) * 2.0 - 1.0) * 6.0,
            z: (rand_f32_01(seed) * 2.0 - 1.0) * 6.0,
            rad: 1.3 + rand_f32_01(seed) * 0.6,
            is_hyd: if rand_f32_01(seed) < 0.60 { 1.0 } else { 0.0 },
            is_hb: if rand_f32_01(seed) < 0.35 { 1.0 } else { 0.0 },
        };
    }

    // Validate accuracy against exact f64 reference on first 16 ligand atoms x 512 receptor atoms.
    var max_err: f64 = 0.0;
    for i in 0..16 {
        let lig = ligs[i];
        for p in 0..n_rec_packs {
            for l in 0..16 {
                let dx = lig.x - rec[p].x[l];
                let dy = lig.y - rec[p].y[l];
                let dz = lig.z - rec[p].z[l];
                let r2 = dx * dx + dy * dy + dz * dz;
                let rsum = lig.rad + rec[p].rad[l];
                let ih = lig.is_hyd * rec[p].is_hyd[l];
                let ib = lig.is_hb * rec[p].is_hb[l];
                var cf32: f32 = 0.0;
                let ef32 = vina_pair_eval(r2, rsum, ih, ib, cf32);
                var cf64: f64 = 0.0;
                let ef64 = vina_ref_f64(r2, rsum, ih, ib, cf64);
                let ee = abs(ef32 - ef64);
                let ce = abs(cf32 - cf64);
                if ee > max_err { max_err = ee; }
                if ce > max_err { max_err = ce; }
            }
        }
    }
    if max_err > 1.0e-4 { exit(10); }

    let n_workers = min(hardware_threads(), 16);
    var we: f64[>..] = []; we.resize(n_workers, 0.0);
    var wf: f64[>..] = []; wf.resize(n_workers, 0.0);

    let t0 = clock();
    par for w in n_workers {
        let i_start = (w * n_lig) / n_workers;
        let i_end = ((w + 1) * n_lig) / n_workers;
        var acc = VinaAccum16 {
            e: [0.0; 16], fx: [0.0; 16], fy: [0.0; 16], fz: [0.0; 16],
        };
        var i = i_start;
        while i + 1 < i_end {
            eval_2lig_vs_rec(ligs[i], ligs[i + 1], rec, acc);
            i += 2;
        }
        if i < i_end {
            let dummy = LigAtom { x: 100.0, y: 100.0, z: 100.0, rad: 1.5, is_hyd: 0.0, is_hb: 0.0 };
            eval_2lig_vs_rec(ligs[i], dummy, rec, acc);
        }
        var se: f64 = 0.0;
        var sf: f64 = 0.0;
        for l in 0..16 {
            se += acc.e[l];
            sf += acc.fx[l] + acc.fy[l] + acc.fz[l];
        }
        we[w] = se;
        wf[w] = sf;
    }
    let dt = clock() - t0;

    var total_e: f64 = 0.0;
    var total_f: f64 = 0.0;
    for w in 0..n_workers {
        total_e += we[w];
        total_f += wf[w];
    }
    let gpairs = n_pairs / dt / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "vina_dock ok | pairs=", n_pairs, " | ");
    format_flt(msg, dt * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, gpairs, 2);
    format(msg, " G pairs/s) | ref_max_err=");
    format_flt(msg, max_err, 7);
    format(msg, " | E=");
    format_flt(msg, total_e, 1);
    format(msg, " F=");
    format_flt(msg, total_f, 1);
    format(msg, "\n");
    print(msg);
}
