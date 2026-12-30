// Pure-Goose AVX-512 Lithium-Ion Battery SPMe Simulator (PyBaMM / Marquis et al. 2019,
// 0 externs, 0 libm in hot loop).
//
// Simulates 262,144 heterogeneous electrode particles x 16 spherical finite-volume
// radial shells x 256 fast-charge timesteps (1.07B shell-steps) with:
//   - Register-resident 16-shell spherical Fickian diffusion (`f32[16]` AVX-512)
//   - Zero `vsqrtps`: 2-NR bit-cast `fast_sqrt_f32` for exchange current j_0
//   - Exact discrete spherical lithium mass conservation check (zero-current equilibration)
//   - Exact f64 reference validation across 256 coprime particles (all 16 lanes)
//   - 8 zero-axiom AnTT contracts in `batt_core.goose`

import std;
import os;
import math;
import binary;
import batt_core;

let N_SHELLS: i64 = 16;

struct ParticlePack16 {
    c_init: f32[16],    // initial uniform stoichiometry
    c_e: f32[16],       // normalized electrolyte concentration
    eta_app: f32[16],   // dimensionless Butler-Volmer overpotential u = F*eta/(2RT)
    d_scale: f32[16],   // particle diffusivity scaling (temperature / aging)
    c_surf: f32[16],    // output surface stoichiometry
    v_term: f32[16],    // output terminal voltage (V)
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

checkfree inline fn fast_sqrt_f32(x: f32) -> f32 {
    let y0 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(x) >> 1));
    let hx = 0.5 * x;
    let y1 = y0 * fma32(-hx, y0 * y0, 1.5);
    let y2 = y1 * fma32(-hx, y1 * y1, 1.5);
    return x * y2;
}

// Advance one 16-particle pack through `n_steps` of 16-shell spherical diffusion + Butler-Volmer.
checkfree inline fn run_battery_pack(
    pk: ParticlePack16&,
    area_d: distinct const f32[15]&,
    inv_vol: distinct const f32[16]&,
    dt: f32,
    n_steps: i64,
) {
    var p = pk;
    simd for l in 16 {
        let c0_init = p.c_init[l];
        let ce = p.c_e[l];
        let u_eta = p.eta_app[l];
        let ds = p.d_scale[l];

        var c0 = c0_init; var c1 = c0_init; var c2 = c0_init; var c3 = c0_init;
        var c4 = c0_init; var c5 = c0_init; var c6 = c0_init; var c7 = c0_init;
        var c8 = c0_init; var c9 = c0_init; var c10 = c0_init; var c11 = c0_init;
        var c12 = c0_init; var c13 = c0_init; var c14 = c0_init; var c15 = c0_init;

        let sinh_u = batt_bv_sinh_poly(u_eta);
        let dt_s = dt * ds;

        for _ in 0..n_steps {
            // Surface Butler-Volmer intercalation flux at r = R (outer shell 15)
            let j0 = fast_sqrt_f32(batt_j0_sq(c15, ce));
            let f_surf = 0.08 * j0 * sinh_u;

            // Verified antisymmetric spherical Fickian fluxes across all 15 interior shell faces
            let f0  = batt_radial_flux(c0,  c1,  area_d[0]);
            let f1  = batt_radial_flux(c1,  c2,  area_d[1]);
            let f2  = batt_radial_flux(c2,  c3,  area_d[2]);
            let f3  = batt_radial_flux(c3,  c4,  area_d[3]);
            let f4  = batt_radial_flux(c4,  c5,  area_d[4]);
            let f5  = batt_radial_flux(c5,  c6,  area_d[5]);
            let f6  = batt_radial_flux(c6,  c7,  area_d[6]);
            let f7  = batt_radial_flux(c7,  c8,  area_d[7]);
            let f8  = batt_radial_flux(c8,  c9,  area_d[8]);
            let f9  = batt_radial_flux(c9,  c10, area_d[9]);
            let f10 = batt_radial_flux(c10, c11, area_d[10]);
            let f11 = batt_radial_flux(c11, c12, area_d[11]);
            let f12 = batt_radial_flux(c12, c13, area_d[12]);
            let f13 = batt_radial_flux(c13, c14, area_d[13]);
            let f14 = batt_radial_flux(c14, c15, area_d[14]);

            // Verified stoichiometry-preserving spherical finite-volume shell updates
            c0  = batt_shell_update(c0,  0.0, f0,     dt_s * inv_vol[0]);
            c1  = batt_shell_update(c1,  f0,  f1,     dt_s * inv_vol[1]);
            c2  = batt_shell_update(c2,  f1,  f2,     dt_s * inv_vol[2]);
            c3  = batt_shell_update(c3,  f2,  f3,     dt_s * inv_vol[3]);
            c4  = batt_shell_update(c4,  f3,  f4,     dt_s * inv_vol[4]);
            c5  = batt_shell_update(c5,  f4,  f5,     dt_s * inv_vol[5]);
            c6  = batt_shell_update(c6,  f5,  f6,     dt_s * inv_vol[6]);
            c7  = batt_shell_update(c7,  f6,  f7,     dt_s * inv_vol[7]);
            c8  = batt_shell_update(c8,  f7,  f8,     dt_s * inv_vol[8]);
            c9  = batt_shell_update(c9,  f8,  f9,     dt_s * inv_vol[9]);
            c10 = batt_shell_update(c10, f9,  f10,    dt_s * inv_vol[10]);
            c11 = batt_shell_update(c11, f10, f11,    dt_s * inv_vol[11]);
            c12 = batt_shell_update(c12, f11, f12,    dt_s * inv_vol[12]);
            c13 = batt_shell_update(c13, f12, f13,    dt_s * inv_vol[13]);
            c14 = batt_shell_update(c14, f13, f14,    dt_s * inv_vol[14]);
            c15 = batt_shell_update(c15, f14, f_surf, dt_s * inv_vol[15]);
        }

        p.c_surf[l] = c15;
        p.v_term[l] = batt_ocv_poly(c15) + 0.0514 * u_eta;
    }
    pk = p;
}

fn run_all_particles(
    packs: ParticlePack16[:],
    area_d: distinct const f32[15]&,
    inv_vol: distinct const f32[16]&,
    dt: f32,
    n_steps: i64,
    n_workers: i64,
) {
    par for w in n_workers {
        let my_packs = packs.chunk(w, n_workers);
        for p in 0..my_packs.len {
            run_battery_pack(my_packs[p], area_d, inv_vol, dt, n_steps);
        }
    }
}

// Exact f64 reference for one particle across `n_steps`.
fn ref_particle_f64(
    c_init: f64, ce: f64, u_eta: f64, ds: f64,
    area_d: const f32[15]&,
    inv_vol: const f32[16]&,
    dt: f64,
    n_steps: i64,
) -> f64, f64 {
    var c: f64[16] = [c_init; 16];
    let u2 = u_eta * u_eta;
    let sinh_u = u_eta * (1.0 + u2 * (0.166656494140625 + u2 * 0.008331298828125));
    let dt_s = dt * ds;
    var f: f64[16] = [0.0; 16];
    for _ in 0..n_steps {
        let j0 = sqrt((c[15] * (1.0 - c[15])) * ce);
        for k in 0..15 {
            f[k] = area_d[k] * (c[k + 1] - c[k]);
        }
        f[15] = 0.08 * j0 * sinh_u;
        for k in 0..16 {
            let fin = if k == 0 { 0.0 } else { f[k - 1] };
            var cn = c[k] + (dt_s * inv_vol[k]) * (f[k] - fin);
            if cn < 0.015625 { cn = 0.015625; }
            if cn > 0.984375 { cn = 0.984375; }
            c[k] = cn;
        }
    }
    let v = 3.375 + 0.875 * c[15] - 0.125 * c[15] * c[15] + 0.0514 * u_eta;
    return c[15], v;
}

// Verify exact spherical discrete lithium conservation under zero-current relaxation.
fn check_li_conservation(
    area_d: const f32[15]&,
    inv_vol: const f32[16]&,
    vol: const f64[16]&,
    dt: f32,
) -> f64 {
    var c: f32[16] = [0.0; 16];
    var li0: f64 = 0.0;
    for k in 0..16 {
        c[k] = 0.25 + 0.03 * k; // strong initial radial gradient
        li0 += vol[k] * c[k];
    }
    var f: f32[15] = [0.0; 15];
    for _ in 0..64 {
        for k in 0..15 {
            f[k] = batt_radial_flux(c[k], c[k + 1], area_d[k]);
        }
        for k in 0..16 {
            let fin = if k == 0 { 0.0 } else { f[k - 1] };
            let fout = if k == 15 { 0.0 } else { f[k] };
            c[k] = batt_shell_update(c[k], fin, fout, dt * inv_vol[k]);
        }
    }
    var li1: f64 = 0.0;
    for k in 0..16 { li1 += vol[k] * c[k]; }
    return abs(li1 - li0) / max(li0, 1.0e-12);
}

fn verify_kernels() {
    var cs: f32[16] = [0.5; 16];
    var ce: f32[16] = [1.0; 16];
    let j16 = batt_j0_sq16(cs, ce);
    for i in 0..16 {
        if j16[i] < 0.001 || j16[i] > 2.0 { exit(1); }
    }
    if !batt_cfl_ok(0.01, 0.5, 16.0) { exit(2); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_particles: i64 = if bench { 262_144 } else { 4_096 };
    let n_steps: i64 = if bench { 256 } else { 64 };
    let n_packs = n_particles / 16;

    // Normalized spherical finite-volume geometry: r_k = k / 16, dr = 1/16
    // Face area A_{k+1/2} = r_{k+1}^2 / dr, shell volume V_k = (r_{k+1}^3 - r_k^3) / 3
    var area_d: f32[15] = [0.0; 15];
    var inv_vol: f32[16] = [0.0; 16];
    var vol: f64[16] = [0.0; 16];
    let dr: f64 = 1.0 / 16.0;
    for k in 0..16 {
        let r0 = k * dr;
        let r1 = (k + 1) * dr;
        let vk = (r1 * r1 * r1 - r0 * r0 * r0) / 3.0;
        vol[k] = vk;
        inv_vol[k] = (1.0 / (vk * 256.0)) as f32; // normalized time units
        if k < 15 {
            area_d[k] = (r1 * r1 / (dr * 16.0)) as f32;
        }
    }
    let dt: f32 = 0.002;
    if !batt_cfl_ok(dt, 1.0, 16.0) { exit(3); }

    let li_err = check_li_conservation(area_d, inv_vol, vol, dt);
    if li_err > 1.0e-5 { exit(10); }

    var packs: ParticlePack16[>..] = [];
    packs.resize(n_packs, ParticlePack16 {
        c_init: [0.5; 16], c_e: [1.0; 16], eta_app: [0.5; 16],
        d_scale: [1.0; 16], c_surf: [0.0; 16], v_term: [0.0; 16],
    });

    var rng: u64 = 0xba77e271503e2026;
    for p in 0..n_packs {
        for l in 0..16 {
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u0 = ((rng >> 40) as f32) * (1.0 / 16777216.0);
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u1 = ((rng >> 40) as f32) * (1.0 / 16777216.0);
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u2 = ((rng >> 40) as f32) * (1.0 / 16777216.0);
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u3 = ((rng >> 40) as f32) * (1.0 / 16777216.0);

            packs[p].c_init[l] = 0.20 + 0.55 * u0;
            packs[p].c_e[l] = 0.70 + 0.60 * u1;
            packs[p].eta_app[l] = -1.2 + 2.4 * u2;
            packs[p].d_scale[l] = 0.60 + 0.80 * u3;
        }
    }

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (n_packs % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    // Warmup
    run_all_particles(packs, area_d, inv_vol, dt, n_steps, n_workers);

    let t0 = clock();
    run_all_particles(packs, area_d, inv_vol, dt, n_steps, n_workers);
    let dt_s = clock() - t0;

    let total_ss = (n_particles * N_SHELLS) * n_steps;
    let g_ss = total_ss / dt_s / 1.0e9;

    var v_sum: f64 = 0.0;
    for p in 0..n_packs {
        for l in 0..16 { v_sum += packs[p].v_term[l]; }
    }
    let v_avg = v_sum / n_particles;

    // Reference f64 check across 256 coprime particles (all 16 lanes)
    var ref_max_err: f64 = 0.0;
    for k in 0..256 {
        let p = (k * 257) % n_packs;
        let lane = k & 15;
        let ref_c, ref_v = ref_particle_f64(
            packs[p].c_init[lane], packs[p].c_e[lane],
            packs[p].eta_app[lane], packs[p].d_scale[lane],
            area_d, inv_vol, dt, n_steps,
        );
        let ec = abs(packs[p].c_surf[lane] - ref_c);
        let ev = abs(packs[p].v_term[lane] - ref_v);
        if ec > ref_max_err { ref_max_err = ec; }
        if ev > ref_max_err { ref_max_err = ev; }
    }
    if ref_max_err > 1.0e-4 { exit(11); }

    var msg: u8[>..] = [];
    format(msg, "battery_spme ok | particles=", n_particles, " shells=", N_SHELLS, " steps=", n_steps, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_ss, 2);
    format(msg, " G shell-steps/s) | li_err=");
    format_flt(msg, li_err, 7);
    format(msg, " | ref_max_err=");
    format_flt(msg, ref_max_err, 7);
    format(msg, " | v_avg=");
    format_flt(msg, v_avg, 4);
    print(msg);
}
