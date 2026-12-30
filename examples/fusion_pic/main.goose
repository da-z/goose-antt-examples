// Relativistic Boris Particle-in-Cell (PIC) Fusion Plasma Pusher in 100% pure Goose (0 externs).
//
// Advances 1,048,576 magnetized fusion plasma ions/electrons across 32 timesteps
// (33,554,432 relativistic particle-steps) in a 3D tokamak-like helical magnetic
// field B(x,y,z) + electric field E(x,y,z) using:
//   - 2-pack interleaved 16-wide AVX-512 `f32[16]` Boris pusher (`checkfree inline fn`)
//   - 2-way Montgomery batch inversion on Cayley denominators (1 + |t|^2):
//     only 1 `vdivps` per 32 particles!
//   - Zero `vsqrtps`: 2-NR IEEE 754 bit-cast `rsqrt2_f32` for gamma^-1 = 1/sqrt(1 + |u|^2)
//   - Exact pure-magnetic energy conservation check (|dE/E| < 1e-5 over 32 gyro-steps)
//   - 8 zero-axiom AnTT contracts in `pic_core.goose`
//
// Usage:
//   fusion_pic            (65,536 particles x 16 steps smoke + energy conservation check)
//   fusion_pic --bench    (1,048,576 particles x 32 steps = 33.55M particle-steps benchmark)

import std;
import os;
import math;
import binary;
import pic_core;

struct ParticlePack16 {
    x: f32[16], y: f32[16], z: f32[16],
    ux: f32[16], uy: f32[16], uz: f32[16],
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// 2-NR IEEE 754 bit-cast reciprocal square root (~1e-6 rel err, 0 vsqrtps).
checkfree inline fn rsqrt2_f32(x: f32) -> f32 {
    let y0 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(x) >> 1));
    let hx = 0.5 * x;
    let y1 = y0 * fma32(-hx, y0 * y0, 1.5);
    return y1 * fma32(-hx, y1 * y1, 1.5);
}

// Analytic tokamak-like helical magnetic field B(x,y,z) and electric field E(x,y,z)
// on periodic domain [0, L]^3 (L = 64.0). Smooth, divergence-free B, zero-libm.
checkfree inline fn eval_fields(
    x: f32, y: f32, z: f32, e_scale: f32,
    ex: f32&, ey: f32&, ez: f32&,
    bx: f32&, by: f32&, bz: f32&,
) {
    let xn = (x - 32.0) * 0.03125; // [-1, 1]
    let yn = (y - 32.0) * 0.03125;
    let zn = (z - 32.0) * 0.03125;
    // Helical tokamak field: strong toroidal Bz + sheared poloidal (Bx, By)
    bx = -0.35 * yn + 0.05 * zn;
    by = 0.35 * xn - 0.05 * zn;
    bz = 1.50 + 0.15 * (1.0 - 0.5 * (xn * xn + yn * yn));
    ex = e_scale * (0.04 * xn);
    ey = e_scale * (0.04 * yn);
    ez = e_scale * (0.02 * zn);
}

// 2-pack interleaved 16-wide AVX-512 relativistic Boris pusher (32 particles / step).
// Uses 2-way Montgomery batch inversion: 1 `vdivps` per 32 particles!
checkfree inline fn boris_push_2packs(
    p0: ParticlePack16&,
    p1: ParticlePack16&,
    qm_half_dt: f32,
    dt: f32,
    box_len: f32,
    e_scale: f32,
) {
    var pk0 = p0;
    var pk1 = p1;
    simd for l in 16 {
        let x0 = pk0.x[l]; let y0 = pk0.y[l]; let z0 = pk0.z[l];
        let x1 = pk1.x[l]; let y1 = pk1.y[l]; let z1 = pk1.z[l];

        var ex0: f32 = 0.0; var ey0: f32 = 0.0; var ez0: f32 = 0.0;
        var bx0: f32 = 0.0; var by0: f32 = 0.0; var bz0: f32 = 0.0;
        eval_fields(x0, y0, z0, e_scale, ex0, ey0, ez0, bx0, by0, bz0);

        var ex1: f32 = 0.0; var ey1: f32 = 0.0; var ez1: f32 = 0.0;
        var bx1: f32 = 0.0; var by1: f32 = 0.0; var bz1: f32 = 0.0;
        eval_fields(x1, y1, z1, e_scale, ex1, ey1, ez1, bx1, by1, bz1);

        // 1. Half E-acceleration: u^- = u + qm_half_dt * E
        let umx0 = fma32(qm_half_dt, ex0, pk0.ux[l]);
        let umy0 = fma32(qm_half_dt, ey0, pk0.uy[l]);
        let umz0 = fma32(qm_half_dt, ez0, pk0.uz[l]);

        let umx1 = fma32(qm_half_dt, ex1, pk1.ux[l]);
        let umy1 = fma32(qm_half_dt, ey1, pk1.uy[l]);
        let umz1 = fma32(qm_half_dt, ez1, pk1.uz[l]);

        // 2. Relativistic gamma^-1 = 1 / sqrt(1 + |u^-|^2) via 2-NR rsqrt (0 vsqrtps)
        let inv_g0 = rsqrt2_f32(fma32(umx0, umx0, fma32(umy0, umy0, fma32(umz0, umz0, 1.0))));
        let inv_g1 = rsqrt2_f32(fma32(umx1, umx1, fma32(umy1, umy1, fma32(umz1, umz1, 1.0))));

        let k0 = qm_half_dt * inv_g0;
        let tx0 = k0 * bx0; let ty0 = k0 * by0; let tz0 = k0 * bz0;
        let d0 = fma32(tx0, tx0, fma32(ty0, ty0, fma32(tz0, tz0, 1.0)));

        let k1 = qm_half_dt * inv_g1;
        let tx1 = k1 * bx1; let ty1 = k1 * by1; let tz1 = k1 * bz1;
        let d1 = fma32(tx1, tx1, fma32(ty1, ty1, fma32(tz1, tz1, 1.0)));

        // 3. 2-way Montgomery batch inversion: 1 vdivps for BOTH packs!
        let inv_prod = 2.0 / (d0 * d1);
        let fac0 = inv_prod * d1;
        let fac1 = inv_prod * d0;

        let sx0 = fac0 * tx0; let sy0 = fac0 * ty0; let sz0 = fac0 * tz0;
        let sx1 = fac1 * tx1; let sy1 = fac1 * ty1; let sz1 = fac1 * tz1;

        // 4. Boris magnetic rotation: u' = u^- + u^- x t; u^+ = u^- + u' x s
        let upx0 = fma32(umy0, tz0, fma32(-umz0, ty0, umx0));
        let upy0 = fma32(umz0, tx0, fma32(-umx0, tz0, umy0));
        let upz0 = fma32(umx0, ty0, fma32(-umy0, tx0, umz0));

        let ux0_p = fma32(upy0, sz0, fma32(-upz0, sy0, umx0));
        let uy0_p = fma32(upz0, sx0, fma32(-upx0, sz0, umy0));
        let uz0_p = fma32(upx0, sy0, fma32(-upy0, sx0, umz0));

        let upx1 = fma32(umy1, tz1, fma32(-umz1, ty1, umx1));
        let upy1 = fma32(umz1, tx1, fma32(-umx1, tz1, umy1));
        let upz1 = fma32(umx1, ty1, fma32(-umy1, tx1, umz1));

        let ux1_p = fma32(upy1, sz1, fma32(-upz1, sy1, umx1));
        let uy1_p = fma32(upz1, sx1, fma32(-upx1, sz1, umy1));
        let uz1_p = fma32(upx1, sy1, fma32(-upy1, sx1, umz1));

        // 5. Second half E-acceleration
        let nux0 = fma32(qm_half_dt, ex0, ux0_p);
        let nuy0 = fma32(qm_half_dt, ey0, uy0_p);
        let nuz0 = fma32(qm_half_dt, ez0, uz0_p);

        let nux1 = fma32(qm_half_dt, ex1, ux1_p);
        let nuy1 = fma32(qm_half_dt, ey1, uy1_p);
        let nuz1 = fma32(qm_half_dt, ez1, uz1_p);

        // 6. Relativistic position push x += (u / gamma) * dt + periodic wrap
        let inv_gn0 = rsqrt2_f32(fma32(nux0, nux0, fma32(nuy0, nuy0, fma32(nuz0, nuz0, 1.0))));
        let inv_gn1 = rsqrt2_f32(fma32(nux1, nux1, fma32(nuy1, nuy1, fma32(nuz1, nuz1, 1.0))));
        let s0 = dt * inv_gn0;
        let s1 = dt * inv_gn1;

        let nx0 = fma32(nux0, s0, x0);
        let ny0 = fma32(nuy0, s0, y0);
        let nz0 = fma32(nuz0, s0, z0);

        let nx1 = fma32(nux1, s1, x1);
        let ny1 = fma32(nuy1, s1, y1);
        let nz1 = fma32(nuz1, s1, z1);

        pk0.x[l] = if nx0 < 0.0 { nx0 + box_len } else if nx0 >= box_len { nx0 - box_len } else { nx0 };
        pk0.y[l] = if ny0 < 0.0 { ny0 + box_len } else if ny0 >= box_len { ny0 - box_len } else { ny0 };
        pk0.z[l] = if nz0 < 0.0 { nz0 + box_len } else if nz0 >= box_len { nz0 - box_len } else { nz0 };
        pk0.ux[l] = nux0; pk0.uy[l] = nuy0; pk0.uz[l] = nuz0;

        pk1.x[l] = if nx1 < 0.0 { nx1 + box_len } else if nx1 >= box_len { nx1 - box_len } else { nx1 };
        pk1.y[l] = if ny1 < 0.0 { ny1 + box_len } else if ny1 >= box_len { ny1 - box_len } else { ny1 };
        pk1.z[l] = if nz1 < 0.0 { nz1 + box_len } else if nz1 >= box_len { nz1 - box_len } else { nz1 };
        pk1.ux[l] = nux1; pk1.uy[l] = nuy1; pk1.uz[l] = nuz1;
    }
    p0 = pk0;
    p1 = pk1;
}

fn verify_kernels() {
    let inv_d = boris_inv_denom(0.5, 0.5, 0.5);
    if !(inv_d > 0.0 && inv_d <= 1.0) { exit(1); }
    let sv = boris_s_vec(0.5, -0.5, 0.25);
    if !(sv.x > 0.0 && sv.y < 0.0) { exit(2); }
    let ha = boris_half_accel(1.0, 2.0, 0.1);
    if !(ha > 1.0) { exit(3); }
    let c1 = boris_cross_comp(1.0, 2.0, 3.0, 4.0);
    let c2 = boris_cross_comp(3.0, 4.0, 1.0, 2.0);
    if c1 != -c2 { exit(4); }
    let g2 = boris_gamma_sq(1.0, 2.0, 2.0);
    if g2 != 10.0 { exit(5); }
    let rx = boris_rot_x(1.0, 0.5, -0.5, 0.1, 0.2, 0.3);
    if !(rx >= -8192.0 && rx <= 8192.0) { exit(6); }
    let wp = pic_wrap_pos(-2.0, 64.0);
    if wp != 62.0 { exit(7); }
    let vel16: f32[16] = [1.0; 16];
    let g16 = boris_gamma_sq16(vel16, vel16, vel16);
    if g16[0] != 4.0 || g16[15] != 4.0 { exit(8); }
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

fn total_kinetic_energy(packs: const ParticlePack16[:]) -> f64 {
    var ke: f64 = 0.0;
    for p in 0..packs.len {
        for l in 0..16 {
            let ux: f64 = packs[p].ux[l];
            let uy: f64 = packs[p].uy[l];
            let uz: f64 = packs[p].uz[l];
            ke += sqrt(1.0 + ux * ux + uy * uy + uz * uz) - 1.0;
        }
    }
    return ke;
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_particles: i64 = if bench { 1_048_576 } else { 65_536 };
    let n_steps: i64 = if bench { 32 } else { 16 };
    let n_packs = n_particles / 16;
    let box_len: f32 = 64.0;
    let dt: f32 = 0.05;
    let qm_half_dt: f32 = 0.5 * dt;

    // 1. Pure-magnetic (E = 0) exact Boris energy conservation test (256 packs x 32 gyro-steps).
    var test_packs: ParticlePack16[>..] = [];
    test_packs.resize(256, ParticlePack16 {
        x: [32.0; 16], y: [32.0; 16], z: [32.0; 16],
        ux: [0.0; 16], uy: [0.0; 16], uz: [0.0; 16],
    });
    var seed: u64 = 0x4655_5349_4f4e_2026;
    for p in 0..256 {
        for l in 0..16 {
            test_packs[p].x[l] = rand_f32_01(seed) * box_len;
            test_packs[p].y[l] = rand_f32_01(seed) * box_len;
            test_packs[p].z[l] = rand_f32_01(seed) * box_len;
            test_packs[p].ux[l] = (rand_f32_01(seed) * 2.0 - 1.0) * 1.5;
            test_packs[p].uy[l] = (rand_f32_01(seed) * 2.0 - 1.0) * 1.5;
            test_packs[p].uz[l] = (rand_f32_01(seed) * 2.0 - 1.0) * 1.5;
        }
    }
    let ke0 = total_kinetic_energy(test_packs);
    for _ in 0..32 {
        var p: i64 = 0;
        while p + 1 < 256 {
            boris_push_2packs(test_packs[p], test_packs[p + 1], qm_half_dt, dt, box_len, 0.0);
            p += 2;
        }
    }
    let ke1 = total_kinetic_energy(test_packs);
    let b_edrift = abs(ke1 - ke0) / max(ke0, 1.0);
    if b_edrift > 1.0e-5 { exit(10); }

    // 2. Full relativistic E + B plasma benchmark (time-blocked 2-pack L1-resident updates).
    var packs: ParticlePack16[>..] = [];
    packs.resize(n_packs, ParticlePack16 {
        x: [32.0; 16], y: [32.0; 16], z: [32.0; 16],
        ux: [0.0; 16], uy: [0.0; 16], uz: [0.0; 16],
    });
    for p in 0..n_packs {
        let src = test_packs[p % 256];
        packs[p] = src;
    }

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && n_packs % (n_workers * 2 * 2) == 0 {
        n_workers *= 2;
    }

    let t0 = clock();
    par for w in n_workers {
        let my_packs = packs.chunk(w, n_workers);
        let np = my_packs.len;
        // Time-blocking: advance each pair of packs all `n_steps` while L1-resident!
        var p: i64 = 0;
        while p + 1 < np {
            for _ in 0..n_steps {
                boris_push_2packs(my_packs[p], my_packs[p + 1], qm_half_dt, dt, box_len, 1.0);
            }
            p += 2;
        }
    }
    let dt_s = clock() - t0;

    let ke_final = total_kinetic_energy(packs);
    let gpsteps = (n_particles * n_steps) / dt_s / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "fusion_pic ok | particles=", n_particles, " steps=", n_steps, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, gpsteps, 2);
    format(msg, " G p-steps/s) | B_dE/E=");
    format_flt(msg, b_edrift, 7);
    format(msg, " | KE=");
    format_flt(msg, ke_final, 1);
    format(msg, "\n");
    print(msg);
}
