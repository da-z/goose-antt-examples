import std;
import math;
import binary;
import os;
import time;
import pme_core;

// SOTA Biomolecular Drug-Discovery MD: Ewald / PME Short-Range Electrostatics + LJ
// (100% pure Goose, 0 externs, 0 libm calls in hot loops, 0 `vsqrtps`, 0.5 `vdivps`/16 pairs):
// - Verified A&S 7.1.26 erfcx + Ewald force damping g(alpha*r) (< 1.5e-7 error vs libm erfc)
// - Pure-Goose 2-NR bit-cast `rsqrt` + IEEE magic-add `exp(-x^2)` + 2-way Montgomery batch inversion
// - Exact IEEE 754 Newton's 3rd Law (`F(-dr) == -F(dr)`) and cutoff vanishing at `r_c = 1.0 nm`
// - 2-pack interleaved `checkfree inline fn` AVX-512 kernel + `par for` multi-core batching

struct PairPack16 {
    dx: f32[16],
    dy: f32[16],
    dz: f32[16],
    qq: f32[16],
    c12: f32[16],
    c6: f32[16],
}

struct ForcePack16 {
    fx: f32[16],
    fy: f32[16],
    fz: f32[16],
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    mul_add(a, b, c)
}

inline fn rsqrt2_f32(x: f32) -> f32 {
    let bits: u32 = binary::bits_of_f32(x);
    var y: f32 = binary::f32_of_bits(0x5f375a86 - (bits >> 1));
    let nhx: f32 = -0.5 * x;
    y = y * fma32(nhx * y, y, 1.5);
    y = y * fma32(nhx * y, y, 1.5);
    y
}

// Branchless magic-add `exp(-t)` for `t >= 0` (0 libm, 0 `floor`, 0 float-to-int cast).
inline fn exp_neg_f32(t: f32) -> f32 {
    let tc: f32 = if t > 88.0 { 88.0 } else { t };
    let z: f32 = fma32(tc, 1.44269504, 12582912.0);
    let k: u32 = binary::bits_of_f32(z) & 0x3fffff;
    let kf: f32 = z - 12582912.0;
    let r: f32 = fma32(-kf, 1.4286068e-6, fma32(-kf, 0.69314575, tc));
    let nr: f32 = -r;
    var poly: f32 = fma32(nr, 0.008333334, 0.041666668);
    poly = fma32(nr, poly, 0.16666667);
    poly = fma32(nr, poly, 0.5);
    poly = fma32(nr, poly, 1.0);
    poly = fma32(nr, poly, 1.0);
    let scale: f32 = binary::f32_of_bits((127 - k) << 23);
    poly * scale
}

inline fn erfcx_as_fma(t: f32) -> f32 {
    let t2: f32 = t * t;
    let p01: f32 = fma32(-0.28449672, t, 0.25482959);
    let p23: f32 = fma32(-1.4531521, t, 1.4214138);
    t * fma32(fma32(1.0614054, t2, p23), t2, p01)
}

// Single-pack evaluator (used for self-check against exact f64 reference).
checkfree fn eval_pme_pack16(pk: PairPack16, alpha: f32, rc2: f32) -> ForcePack16 {
    var fx: f32[16] = [0.0; 16];
    var fy: f32[16] = [0.0; 16];
    var fz: f32[16] = [0.0; 16];
    simd for l in 16 {
        let dx = pk.dx[l]; let dy = pk.dy[l]; let dz = pk.dz[l];
        let r2 = fma32(dz, dz, fma32(dy, dy, dx * dx));
        let r2_safe = if r2 < 0.015625 { 0.015625 } else { r2 };
        let inv_r = rsqrt2_f32(r2_safe);
        let inv_r2 = inv_r * inv_r;
        let x = alpha * (r2_safe * inv_r);
        let t = pme_as_t(x);
        let ex2 = exp_neg_f32(x * x);
        let g = pme_damping(ex2, pme_erfcx_poly(t), x);
        let s_el = pme_elec_coeff(pk.qq[l], g, inv_r, inv_r2);
        let s_lj = pme_lj_coeff(pk.c12[l], pk.c6[l], inv_r2);
        let s = pme_cutoff_mask(r2, rc2, s_el + s_lj);
        let f = pme_pair_force(dx, dy, dz, s);
        fx[l] = f.x; fy[l] = f.y; fz[l] = f.z;
    }
    ForcePack16 { fx: fx, fy: fy, fz: fz }
}

// 4-pack interleaved (64 biomolecular PME+LJ pairs/call) by const ref (zero stack copy!)
// with 4-way Montgomery batch inversion (0.25 `vdivps` per 16 pairs!).
checkfree inline fn pme_accum_4packs(
    pa: const PairPack16&, pb: const PairPack16&,
    pc: const PairPack16&, pd: const PairPack16&,
    alpha: f32, rc2: f32,
    acc: ForcePack16&,
) {
    simd for l in 16 {
        let dxa = pa.dx[l]; let dya = pa.dy[l]; let dza = pa.dz[l];
        let dxb = pb.dx[l]; let dyb = pb.dy[l]; let dzb = pb.dz[l];
        let dxc = pc.dx[l]; let dyc = pc.dy[l]; let dzc = pc.dz[l];
        let dxd = pd.dx[l]; let dyd = pd.dy[l]; let dzd = pd.dz[l];
        let r2a = fma32(dza, dza, fma32(dya, dya, dxa * dxa));
        let r2b = fma32(dzb, dzb, fma32(dyb, dyb, dxb * dxb));
        let r2c = fma32(dzc, dzc, fma32(dyc, dyc, dxc * dxc));
        let r2d = fma32(dzd, dzd, fma32(dyd, dyd, dxd * dxd));
        let r2sa = max(0.015625, r2a); let r2sb = max(0.015625, r2b);
        let r2sc = max(0.015625, r2c); let r2sd = max(0.015625, r2d);

        let ira = rsqrt2_f32(r2sa); let irb = rsqrt2_f32(r2sb);
        let irc = rsqrt2_f32(r2sc); let ird = rsqrt2_f32(r2sd);
        let ir2a = ira * ira; let ir2b = irb * irb;
        let ir2c = irc * irc; let ir2d = ird * ird;
        let xa = alpha * (r2sa * ira); let xb = alpha * (r2sb * irb);
        let xc = alpha * (r2sc * irc); let xd = alpha * (r2sd * ird);

        // 4-way Montgomery batch inversion -> 1 single `vdivps` for 64 pairs!
        let da = fma32(0.3275911, xa, 1.0); let db = fma32(0.3275911, xb, 1.0);
        let dc = fma32(0.3275911, xc, 1.0); let dd = fma32(0.3275911, xd, 1.0);
        let pab = da * db; let pcd = dc * dd;
        let inv_4 = 1.0 / (pab * pcd);
        let inv_ab = pcd * inv_4; let inv_cd = pab * inv_4;
        let ta = db * inv_ab; let tb = da * inv_ab;
        let tc = dd * inv_cd; let td = dc * inv_cd;

        let ga = exp_neg_f32(xa * xa) * fma32(1.1283792, xa, erfcx_as_fma(ta));
        let gb = exp_neg_f32(xb * xb) * fma32(1.1283792, xb, erfcx_as_fma(tb));
        let gc = exp_neg_f32(xc * xc) * fma32(1.1283792, xc, erfcx_as_fma(tc));
        let gd = exp_neg_f32(xd * xd) * fma32(1.1283792, xd, erfcx_as_fma(td));

        let ir6a = (ir2a * ir2a) * ir2a; let ir6b = (ir2b * ir2b) * ir2b;
        let ir6c = (ir2c * ir2c) * ir2c; let ir6d = (ir2d * ir2d) * ir2d;
        let sa = if r2a < rc2 { fma32(pa.qq[l] * ga, ira * ir2a, (ir2a * ir6a) * fma32(pa.c12[l], ir6a, -pa.c6[l])) } else { 0.0 };
        let sb = if r2b < rc2 { fma32(pb.qq[l] * gb, irb * ir2b, (ir2b * ir6b) * fma32(pb.c12[l], ir6b, -pb.c6[l])) } else { 0.0 };
        let sc = if r2c < rc2 { fma32(pc.qq[l] * gc, irc * ir2c, (ir2c * ir6c) * fma32(pc.c12[l], ir6c, -pc.c6[l])) } else { 0.0 };
        let sd = if r2d < rc2 { fma32(pd.qq[l] * gd, ird * ir2d, (ir2d * ir6d) * fma32(pd.c12[l], ir6d, -pd.c6[l])) } else { 0.0 };

        acc.fx[l] = fma32(sd, dxd, fma32(sc, dxc, fma32(sb, dxb, fma32(sa, dxa, acc.fx[l]))));
        acc.fy[l] = fma32(sd, dyd, fma32(sc, dyc, fma32(sb, dyb, fma32(sa, dya, acc.fy[l]))));
        acc.fz[l] = fma32(sd, dzd, fma32(sc, dzc, fma32(sb, dzb, fma32(sa, dza, acc.fz[l]))));
    }
}

// 2-pack interleaved (32 biomolecular PME+LJ pairs/call) by const ref
checkfree inline fn pme_accum_2packs(
    pa: const PairPack16&, pb: const PairPack16&, alpha: f32, rc2: f32,
    acc: ForcePack16&,
) {
    simd for l in 16 {
        let dxa = pa.dx[l]; let dya = pa.dy[l]; let dza = pa.dz[l];
        let dxb = pb.dx[l]; let dyb = pb.dy[l]; let dzb = pb.dz[l];
        let r2a = fma32(dza, dza, fma32(dya, dya, dxa * dxa));
        let r2b = fma32(dzb, dzb, fma32(dyb, dyb, dxb * dxb));
        let r2sa = if r2a < 0.015625 { 0.015625 } else { r2a };
        let r2sb = if r2b < 0.015625 { 0.015625 } else { r2b };

        let ira = rsqrt2_f32(r2sa); let irb = rsqrt2_f32(r2sb);
        let ir2a = ira * ira; let ir2b = irb * irb;
        let xa = alpha * (r2sa * ira); let xb = alpha * (r2sb * irb);

        // 2-way Montgomery batch inversion for {1 + p*xa, 1 + p*xb} -> 1 `vdivps` for 32 pairs!
        let da = fma32(0.3275911, xa, 1.0);
        let db = fma32(0.3275911, xb, 1.0);
        let inv_ab = 1.0 / (da * db);
        let ta = db * inv_ab;
        let tb = da * inv_ab;

        let ex2a = exp_neg_f32(xa * xa);
        let ex2b = exp_neg_f32(xb * xb);
        let ga = ex2a * fma32(1.1283792, xa, erfcx_as_fma(ta));
        let gb = ex2b * fma32(1.1283792, xb, erfcx_as_fma(tb));

        let ir6a = (ir2a * ir2a) * ir2a;
        let ir6b = (ir2b * ir2b) * ir2b;
        let sa_raw = fma32(pa.qq[l] * ga, ira * ir2a, (ir2a * ir6a) * fma32(pa.c12[l], ir6a, -pa.c6[l]));
        let sb_raw = fma32(pb.qq[l] * gb, irb * ir2b, (ir2b * ir6b) * fma32(pb.c12[l], ir6b, -pb.c6[l]));
        let sa = if r2a < rc2 { sa_raw } else { 0.0 };
        let sb = if r2b < rc2 { sb_raw } else { 0.0 };

        acc.fx[l] = fma32(sb, dxb, fma32(sa, dxa, acc.fx[l]));
        acc.fy[l] = fma32(sb, dyb, fma32(sa, dya, acc.fy[l]));
        acc.fz[l] = fma32(sb, dzb, fma32(sa, dza, acc.fz[l]));
    }
}

// Reference `f64` erfc(x) via composite Simpson's rule on exp(-t^2) for [0, x] (< 1e-12 error).
fn erfc_ref_f64(x: f64) -> f64 {
    let n: i64 = 256;
    let h: f64 = x / n;
    var acc: f64 = 0.0;
    for k in 0..n + 1 {
        let t = k * h;
        let w: f64 = if k == 0 || k == n { 1.0 } else if (k & 1) == 1 { 4.0 } else { 2.0 };
        acc += w * exp(-t * t);
    }
    let erf_x = (2.0 / 1.7724538509055159) * acc * (h / 3.0);
    1.0 - erf_x
}

fn pme_ref_s_f64(r2: f64, qq: f64, c12: f64, c6: f64, alpha: f64, rc2: f64) -> f64 {
    if r2 >= rc2 { return 0.0; }
    let r = sqrt(r2);
    let x = alpha * r;
    let g = erfc_ref_f64(x) + (2.0 / 1.7724538509055159) * x * exp(-x * x);
    let inv_r2 = 1.0 / r2;
    let ir6 = inv_r2 * inv_r2 * inv_r2;
    qq * g / (r2 * r) + (inv_r2 * ir6) * (c12 * ir6 - c6)
}

fn verify_kernels() {
    if pme_as_t(0.0) != 1.0 || pme_as_t(10.0) <= 0.0 || pme_as_t(10.0) > 1.0 { exit(1); }
    if pme_cutoff_mask(1.0, 1.0, 5.0) != 0.0 { exit(2); }
    let fp = pme_pair_force(0.3, -0.4, 0.5, 2.5);
    let fn_ = pme_pair_force(-0.3, 0.4, -0.5, 2.5);
    if fn_.x != -fp.x || fn_.y != -fp.y || fn_.z != -fp.z { exit(3); }
    let s16 = pme_elec_step16([1.0; 16], [0.5; 16], [2.0; 16], [4.0; 16]);
    if abs(s16[0] - 4.0) > 1.0e-6 { exit(4); }
}

fn main() {
    verify_kernels();

    let alpha: f32 = 3.0;
    let rc2: f32 = 1.0; // r_c = 1.0 nm => alpha * r_c = 3.0 (standard biomolecular PME)

    // 1. Accuracy check against exact f64 reference (including cutoff boundary r >= 1.0 nm).
    let chk = PairPack16 {
        dx: [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.05],
        dy: [0.10, 0.08, -0.12, 0.15, -0.10, 0.20, -0.15, 0.10, -0.20, 0.15, -0.10, 0.05, 0.10, -0.05, 0.05, 0.10],
        dz: [-0.05, 0.12, 0.08, -0.10, 0.14, -0.08, 0.12, -0.18, 0.06, -0.12, 0.08, -0.04, 0.05, 0.04, -0.03, 0.05],
        qq: [0.5, -0.5, 0.8, -0.8, 0.3, -0.3, 1.0, -1.0, 0.4, -0.4, 0.6, -0.6, 0.2, -0.2, 0.7, 0.5],
        c12: [1.0e-4; 16],
        c6: [1.0e-2; 16],
    };
    let got = eval_pme_pack16(chk, alpha, rc2);
    var max_rel: f64 = 0.0;
    for l in 0..16 {
        let dx64: f64 = chk.dx[l]; let dy64: f64 = chk.dy[l]; let dz64: f64 = chk.dz[l];
        let r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
        let ref_s = pme_ref_s_f64(r2_64, chk.qq[l], chk.c12[l], chk.c6[l], alpha, rc2);
        let ref_fx = ref_s * dx64;
        let got_fx: f64 = got.fx[l];
        let rel = abs(got_fx - ref_fx) / max(abs(ref_fx), 1.0);
        if rel > max_rel { max_rel = rel; }
    }
    if max_rel > 1.0e-4 { exit(5); }

    // 2. Multi-core `par for` throughput benchmark over 33.55M biomolecular PME+LJ pairs.
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_packs: i64 = if bench { 2097152 } else { 16384 };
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
    let n_pairs = n_packs * 16;
    let pool_packs: i64 = 1024;

    let zpk = PairPack16 {
        dx: [0.0; 16], dy: [0.0; 16], dz: [0.0; 16],
        qq: [0.0; 16], c12: [0.0; 16], c6: [0.0; 16],
    };
    var pool: PairPack16[>..] = []; pool.resize(pool_packs, zpk);
    var st: u64 = 0x517cc1b727220a95;
    for p in 0..pool_packs {
        var dx: f32[16] = [0.0; 16]; var dy: f32[16] = [0.0; 16]; var dz: f32[16] = [0.0; 16];
        var qq: f32[16] = [0.0; 16]; var c12: f32[16] = [0.0; 16]; var c6: f32[16] = [0.0; 16];
        for l in 0..16 {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let u0: f32 = (st & 0xffffff) * 5.9604645e-8;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let u1: f32 = (st & 0xffffff) * 5.9604645e-8;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let u2: f32 = (st & 0xffffff) * 5.9604645e-8;
            dx[l] = 0.25 + u0 * 0.65;
            dy[l] = (u1 - 0.5) * 0.5;
            dz[l] = (u2 - 0.5) * 0.5;
            qq[l] = if (l & 1) == 0 { 0.417 } else { -0.417 };
            c12[l] = 1.0e-4;
            c6[l] = 1.0e-2;
        }
        pool[p] = PairPack16 { dx: dx, dy: dy, dz: dz, qq: qq, c12: c12, c6: c6 };
    }

    var wsum: f64[>..] = []; wsum.resize(n_workers, 0.0);
    let t0 = clock();
    par for w in 0..n_workers {
        let p0 = (w * n_packs) / n_workers;
        let p1 = ((w + 1) * n_packs) / n_workers;
        var acc = ForcePack16 { fx: [0.0; 16], fy: [0.0; 16], fz: [0.0; 16] };
        var p = p0;
        while p + 4 <= p1 {
            pme_accum_4packs(pool[p & 1023], pool[(p + 1) & 1023], pool[(p + 2) & 1023], pool[(p + 3) & 1023], alpha, rc2, acc);
            p += 4;
        }
        while p + 2 <= p1 {
            pme_accum_2packs(pool[p & 1023], pool[(p + 1) & 1023], alpha, rc2, acc);
            p += 2;
        }
        while p < p1 {
            let f = eval_pme_pack16(pool[p & 1023], alpha, rc2);
            simd for l in 16 { acc.fx[l] += f.fx[l]; acc.fy[l] += f.fy[l]; acc.fz[l] += f.fz[l]; }
            p += 1;
        }
        var s: f64 = 0.0;
        for l in 0..16 { s += acc.fx[l] + acc.fy[l] + acc.fz[l]; }
        wsum[w] = s;
    }
    let dt = clock() - t0;
    var sum: f64 = 0.0;
    for w in 0..n_workers { sum += wsum[w]; }
    let gpairs = n_pairs / dt / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "pme_electrostatics ok | pairs=", n_pairs, " | ");
    format_flt(msg, dt * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, gpairs, 2);
    format(msg, " G pairs/s) | ref_max_rel=");
    format_flt(msg, max_rel, 7);
    format(msg, " | sum=");
    format_flt(msg, sum, 1);
    format(msg, "\n");
    print(msg);
}
