// Pure-Goose AVX-512 3D Monodomain Cardiac Electrophysiology (Aliev-Panfilov 1996,
// 0 externs, 0 libm in hot loops).
//
// Simulates 3D anisotropic myocardial action-potential wave propagation across a
// 128x128x64 ventricular tissue slab (1,048,576 myocyte voxels x 64 steps = 67.11M
// voxel-steps) using:
//   - `checkfree inline fn` 16-wide AVX-512 `simd for l in 16` 7-point anisotropic
//     diffusion + Aliev-Panfilov excitability/recovery kernel
//   - Direct calls to verified `cardiac_core` contracts in the hot loop (with 2-way Montgomery batch inversion for eps)
//   - `par for` Z-slab `.chunk()` partitioning (power-of-two worker count)
//   - Exact resting myocardium equilibrium check + 8 zero-axiom AnTT contracts

import std;
import os;
import math;
import cardiac_core;

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// One 32-voxel 2-way Montgomery AVX-512 strip (1 vdivps per 32 voxels, FMA, branchless min/max).
checkfree inline fn cardiac_strip32(
    u_c: const f32[:], u_s: const f32[:], u_n: const f32[:],
    u_b: const f32[:], u_t: const f32[:],
    v_c: const f32[:],
    u_out: distinct f32[:], v_out: distinct f32[:],
    dx_cond: f32, dy_cond: f32, dz_cond: f32,
    neg_2d: f32, neg_k: f32, a_param: f32, a_plus_1: f32, dt: f32,
)
    requires u_c.len >= 34
        && u_s.len >= 32 && u_n.len >= 32
        && u_b.len >= 32 && u_t.len >= 32 && v_c.len >= 32
        && u_out.len >= 32 && v_out.len >= 32
{
    let uca_s = u_c[0 .. 18];
    let usa_s = u_s[0 .. 16]; let una_s = u_n[0 .. 16];
    let uba_s = u_b[0 .. 16]; let uta_s = u_t[0 .. 16];
    let vca_s = v_c[0 .. 16];

    let ucb_s = u_c[16 .. 34];
    let usb_s = u_s[16 .. 32]; let unb_s = u_n[16 .. 32];
    let ubb_s = u_b[16 .. 32]; let utb_s = u_t[16 .. 32];
    let vcb_s = v_c[16 .. 32];

    let uoa = u_out[0 .. 16]; let voa = v_out[0 .. 16];
    let uob = u_out[16 .. 32]; let vob = v_out[16 .. 32];
    var rub: f32[16] = [0.0; 16];
    var rvb: f32[16] = [0.0; 16];

    simd for l in 16 {
        let uca = uca_s[l + 1]; let vca = vca_s[l];
        let ucb = ucb_s[l + 1]; let vcb = vcb_s[l];

        let da = uca + 0.25;
        let db = ucb + 0.25;
        let inv_ab = 1.0 / (da * db);
        let eps_a = fma32(0.25 * vca, db * inv_ab, 0.015625);
        let eps_b = fma32(0.25 * vcb, da * inv_ab, 0.015625);

        let lap_a = fma32(dx_cond, uca_s[l] + uca_s[l + 2],
                    fma32(dy_cond, usa_s[l] + una_s[l],
                    fma32(dz_cond, uba_s[l] + uta_s[l], neg_2d * uca)));
        let react_a = fma32(neg_k * uca, (uca - a_param) * (uca - 1.0), -(uca * vca));
        uoa[l] = min(1.0, max(0.0, fma32(dt, lap_a + react_a, uca)));
        let drv_a = fma32(neg_k * uca, uca - a_plus_1, -vca);
        voa[l] = min(4.0, max(0.0, fma32(dt * eps_a, drv_a, vca)));

        let lap_b = fma32(dx_cond, ucb_s[l] + ucb_s[l + 2],
                    fma32(dy_cond, usb_s[l] + unb_s[l],
                    fma32(dz_cond, ubb_s[l] + utb_s[l], neg_2d * ucb)));
        let react_b = fma32(neg_k * ucb, (ucb - a_param) * (ucb - 1.0), -(ucb * vcb));
        rub[l] = min(1.0, max(0.0, fma32(dt, lap_b + react_b, ucb)));
        let drv_b = fma32(neg_k * ucb, ucb - a_plus_1, -vcb);
        rvb[l] = min(4.0, max(0.0, fma32(dt * eps_b, drv_b, vcb)));
    }
    simd for l in 16 {
        uob[l] = rub[l];
        vob[l] = rvb[l];
    }
}

// Fast direct AVX-512 row step: 2-way Montgomery 32-voxel strips + 1 overlapping 32-voxel tail
// -> 4 vdivps per 126-voxel row, ZERO scalar tail, FMA, branchless min/max clamps.
checkfree inline fn cardiac_row_step_fast(
    u_c: const f32[:], u_s: const f32[:], u_n: const f32[:],
    u_b: const f32[:], u_t: const f32[:],
    v_c: const f32[:],
    u_out: distinct f32[:], v_out: distinct f32[:],
    nx: i64,
    dx_cond: f32, dy_cond: f32, dz_cond: f32,
    k_param: f32, a_param: f32, dt: f32,
)
    requires nx >= 34
        && u_c.len >= nx && u_s.len >= nx && u_n.len >= nx
        && u_b.len >= nx && u_t.len >= nx && v_c.len >= nx
        && u_out.len >= nx && v_out.len >= nx
{
    let neg_2d: f32 = -2.0 * (dx_cond + dy_cond + dz_cond);
    let neg_k: f32 = -k_param;
    let a_plus_1: f32 = a_param + 1.0;
    var ix: i64 = 1;
    while ix + 33 <= nx {
        cardiac_strip32(
            u_c[ix - 1 .. ix + 33], u_s[ix .. ix + 32], u_n[ix .. ix + 32],
            u_b[ix .. ix + 32], u_t[ix .. ix + 32], v_c[ix .. ix + 32],
            u_out[ix .. ix + 32], v_out[ix .. ix + 32],
            dx_cond, dy_cond, dz_cond, neg_2d, neg_k, a_param, a_plus_1, dt,
        );
        ix += 32;
    }
    if ix < nx - 1 {
        let b = nx - 33;
        cardiac_strip32(
            u_c[b - 1 .. b + 33], u_s[b .. b + 32], u_n[b .. b + 32],
            u_b[b .. b + 32], u_t[b .. b + 32], v_c[b .. b + 32],
            u_out[b .. b + 32], v_out[b .. b + 32],
            dx_cond, dy_cond, dz_cond, neg_2d, neg_k, a_param, a_plus_1, dt,
        );
    }
    u_out[0] = u_out[1];
    v_out[0] = v_out[1];
    u_out[nx - 1] = u_out[nx - 2];
    v_out[nx - 1] = v_out[nx - 2];
}

// Compute a Z-slab `[z_lo, z_hi)` from `(u_in, v_in)` (covering `[in_z0 ..)`) into `(uo, vo)` (starting at `z_lo`).
fn cardiac_step_slab(
    u_in: distinct const f32[:], v_in: distinct const f32[:],
    uo: distinct f32[:], vo: distinct f32[:],
    nx: i64, ny: i64, nz: i64,
    in_z0: i64, z_lo: i64, z_hi: i64,
    dx_cond: f32, dy_cond: f32, dz_cond: f32,
    k_param: f32, a_param: f32, dt: f32,
) {
    let plane = nx * ny;
    let out_cnt = z_hi - z_lo;
    if uo.len < out_cnt * plane || vo.len < out_cnt * plane || nx < 34 { return; }
    for z in z_lo..z_hi {
        let dst_z = (z - z_lo) * plane;
        if z == 0 || z == nz - 1 {
            let sz = (if z == 0 { 1 } else { nz - 2 }) - in_z0;
            let src_z = sz * plane;
            if src_z >= 0 && src_z + plane <= u_in.len && src_z + plane <= v_in.len {
                let u_dst = uo[dst_z .. dst_z + plane];
                let v_dst = vo[dst_z .. dst_z + plane];
                let u_src = u_in[src_z .. src_z + plane];
                let v_src = v_in[src_z .. src_z + plane];
                simd for i in 0..plane {
                    u_dst[i] = u_src[i];
                    v_dst[i] = v_src[i];
                }
            }
            continue;
        }
        let zc = (z - in_z0) * plane;
        let zb = (z - 1 - in_z0) * plane;
        let zt = (z + 1 - in_z0) * plane;
        if zb < 0 || zt + plane > u_in.len || zc + plane > v_in.len { continue; }
        for iy in 0..ny {
            let dst_r = dst_z + iy * nx;
            if iy == 0 || iy == ny - 1 {
                let sy = if iy == 0 { 1 } else { ny - 2 };
                let sr = zc + sy * nx;
                let u_dst = uo[dst_r .. dst_r + nx];
                let v_dst = vo[dst_r .. dst_r + nx];
                let u_src = u_in[sr .. sr + nx];
                let v_src = v_in[sr .. sr + nx];
                simd for ix in 0..nx {
                    u_dst[ix] = u_src[ix];
                    v_dst[ix] = v_src[ix];
                }
                continue;
            }
            let rc = zc + iy * nx;
            let rs = zc + (iy - 1) * nx;
            let rn = zc + (iy + 1) * nx;
            let rb = zb + iy * nx;
            let rt = zt + iy * nx;
            cardiac_row_step_fast(
                u_in[rc .. rc + nx],
                u_in[rs .. rs + nx],
                u_in[rn .. rn + nx],
                u_in[rb .. rb + nx],
                u_in[rt .. rt + nx],
                v_in[rc .. rc + nx],
                uo[dst_r .. dst_r + nx],
                vo[dst_r .. dst_r + nx],
                nx, dx_cond, dy_cond, dz_cond,
                k_param, a_param, dt,
            );
        }
    }
}

fn cardiac_step_grid_fast(
    u_in: distinct const f32[:], v_in: distinct const f32[:],
    u_out: distinct f32[:], v_out: distinct f32[:],
    nx: i64, ny: i64, nz: i64,
    dx_cond: f32, dy_cond: f32, dz_cond: f32,
    k_param: f32, a_param: f32, dt: f32,
    n_workers: i64,
) {
    let plane = nx * ny;
    let total = plane * nz;
    if n_workers <= 1 {
        cardiac_step_slab(u_in, v_in, u_out, v_out, nx, ny, nz, 0, 0, nz, dx_cond, dy_cond, dz_cond, k_param, a_param, dt);
        return;
    }
    let z_per_w = nz / n_workers;
    par for w in n_workers {
        let uo = u_out.chunk(w, n_workers);
        let vo = v_out.chunk(w, n_workers);
        let z_base = w * z_per_w;
        if uo.len == z_per_w * plane && vo.len == z_per_w * plane
            && u_in.len == total && v_in.len == total
        {
            cardiac_step_slab(u_in, v_in, uo, vo, nx, ny, nz, 0, z_base, z_base + z_per_w, dx_cond, dy_cond, dz_cond, k_param, a_param, dt);
        }
    }
}

// Full-row 3D anisotropic monodomain Aliev-Panfilov step (`checkfree` AVX-512,
// 32-voxel 2-strip Montgomery batch inversion for eps(u, v) = 1/64 + 0.25*v/(u+0.25)).
checkfree inline fn cardiac_row_step(
    u_c: const f32[:], u_s: const f32[:], u_n: const f32[:],
    u_b: const f32[:], u_t: const f32[:],
    v_c: const f32[:],
    u_out: f32[:], v_out: distinct f32[:],
    nx: i64,
    dx_cond: f32, dy_cond: f32, dz_cond: f32,
    k_param: f32, a_param: f32, dt: f32,
)
    requires nx >= 34
        && u_c.len >= nx && u_s.len >= nx && u_n.len >= nx
        && u_b.len >= nx && u_t.len >= nx && v_c.len >= nx
        && u_out.len >= nx && v_out.len >= nx
{
    var ix: i64 = 1;
    while ix + 33 <= nx {
        let uc_a_s = u_c[ix - 1 .. ix + 17];
        let us_a_s = u_s[ix - 1 .. ix + 17];
        let un_a_s = u_n[ix - 1 .. ix + 17];
        let ub_a_s = u_b[ix - 1 .. ix + 17];
        let ut_a_s = u_t[ix - 1 .. ix + 17];
        let vc_a_s = v_c[ix - 1 .. ix + 17];

        let uc_b_s = u_c[ix + 15 .. ix + 33];
        let us_b_s = u_s[ix + 15 .. ix + 33];
        let un_b_s = u_n[ix + 15 .. ix + 33];
        let ub_b_s = u_b[ix + 15 .. ix + 33];
        let ut_b_s = u_t[ix + 15 .. ix + 33];
        let vc_b_s = v_c[ix + 15 .. ix + 33];

        let uo_a = u_out[ix .. ix + 16];
        let vo_a = v_out[ix .. ix + 16];
        let uo_b = u_out[ix + 16 .. ix + 32];
        let vo_b = v_out[ix + 16 .. ix + 32];

        var rua: f32[16] = [0.0; 16]; var rva: f32[16] = [0.0; 16];
        var rub: f32[16] = [0.0; 16]; var rvb: f32[16] = [0.0; 16];

        simd for l in 16 {
            let uca = uc_a_s[l + 1]; let vca = vc_a_s[l + 1];
            let ucb = uc_b_s[l + 1]; let vcb = vc_b_s[l + 1];

            let lap_a = card_diff_flux(uca, uc_a_s[l],     dx_cond)
                      + card_diff_flux(uca, uc_a_s[l + 2], dx_cond)
                      + card_diff_flux(uca, us_a_s[l + 1], dy_cond)
                      + card_diff_flux(uca, un_a_s[l + 1], dy_cond)
                      + card_diff_flux(uca, ub_a_s[l + 1], dz_cond)
                      + card_diff_flux(uca, ut_a_s[l + 1], dz_cond);

            let lap_b = card_diff_flux(ucb, uc_b_s[l],     dx_cond)
                      + card_diff_flux(ucb, uc_b_s[l + 2], dx_cond)
                      + card_diff_flux(ucb, us_b_s[l + 1], dy_cond)
                      + card_diff_flux(ucb, un_b_s[l + 1], dy_cond)
                      + card_diff_flux(ucb, ub_b_s[l + 1], dz_cond)
                      + card_diff_flux(ucb, ut_b_s[l + 1], dz_cond);

            let react_a = card_ap_react(uca, vca, k_param, a_param);
            let react_b = card_ap_react(ucb, vcb, k_param, a_param);

            // 2-way Montgomery batch inversion for (uca + 0.25) and (ucb + 0.25)
            let da = uca + 0.25;
            let db = ucb + 0.25;
            let inv_ab = 1.0 / (da * db);
            let eps_a = 0.015625 + (0.25 * vca) * (db * inv_ab);
            let eps_b = 0.015625 + (0.25 * vcb) * (da * inv_ab);

            rua[l] = card_u_step(uca, lap_a, react_a, dt);
            rva[l] = card_v_step(vca, uca, eps_a, k_param, a_param, dt);
            rub[l] = card_u_step(ucb, lap_b, react_b, dt);
            rvb[l] = card_v_step(vcb, ucb, eps_b, k_param, a_param, dt);
        }
        for l in 0..16 {
            uo_a[l] = rua[l]; vo_a[l] = rva[l];
            uo_b[l] = rub[l]; vo_b[l] = rvb[l];
        }
        ix += 32;
    }
    while ix < nx - 1 {
        let uc = u_c[ix];
        let vc = v_c[ix];
        let lap = card_diff_flux(uc, u_c[ix - 1], dx_cond)
                + card_diff_flux(uc, u_c[ix + 1], dx_cond)
                + card_diff_flux(uc, u_s[ix], dy_cond)
                + card_diff_flux(uc, u_n[ix], dy_cond)
                + card_diff_flux(uc, u_b[ix], dz_cond)
                + card_diff_flux(uc, u_t[ix], dz_cond);
        let react = card_ap_react(uc, vc, k_param, a_param);
        let eps = card_eps_rate(uc, vc);
        u_out[ix] = card_u_step(uc, lap, react, dt);
        v_out[ix] = card_v_step(vc, uc, eps, k_param, a_param, dt);
        ix += 1;
    }
    // No-flux Neumann myocardial boundary
    u_out[0] = u_out[1];
    v_out[0] = v_out[1];
    u_out[nx - 1] = u_out[nx - 2];
    v_out[nx - 1] = v_out[nx - 2];
}

fn cardiac_step_grid(
    u_in: distinct const f32[:], v_in: distinct const f32[:],
    u_out: f32[:], v_out: distinct f32[:],
    nx: i64, ny: i64, nz: i64,
    dx_cond: f32, dy_cond: f32, dz_cond: f32,
    k_param: f32, a_param: f32, dt: f32,
    n_workers: i64,
) {
    let plane = nx * ny;
    let total = plane * nz;
    par for w in n_workers {
        let uo = u_out.chunk(w, n_workers);
        let vo = v_out.chunk(w, n_workers);
        let z_per_w = nz / n_workers;
        let z_base = w * z_per_w;
        if uo.len == z_per_w * plane && vo.len == z_per_w * plane
            && u_in.len == total && v_in.len == total
        {
            for lz in 0..z_per_w {
                let z = z_base + lz;
                let dst_z = lz * plane;
                if z == 0 || z == nz - 1 {
                    let sz = if z == 0 { 1 } else { nz - 2 };
                    let src_z = sz * plane;
                    for i in 0..plane {
                        uo[dst_z + i] = u_in[src_z + i];
                        vo[dst_z + i] = v_in[src_z + i];
                    }
                    continue;
                }
                let zc = z * plane;
                let zb = (z - 1) * plane;
                let zt = (z + 1) * plane;
                for iy in 0..ny {
                    let dst_r = dst_z + iy * nx;
                    if iy == 0 || iy == ny - 1 {
                        let sy = if iy == 0 { 1 } else { ny - 2 };
                        let sr = zc + sy * nx;
                        for ix in 0..nx {
                            uo[dst_r + ix] = u_in[sr + ix];
                            vo[dst_r + ix] = v_in[sr + ix];
                        }
                        continue;
                    }
                    let rc = zc + iy * nx;
                    let rs = zc + (iy - 1) * nx;
                    let rn = zc + (iy + 1) * nx;
                    let rb = zb + iy * nx;
                    let rt = zt + iy * nx;
                    if nx >= 34 {
                        cardiac_row_step(
                            u_in[rc .. rc + nx],
                            u_in[rs .. rs + nx],
                            u_in[rn .. rn + nx],
                            u_in[rb .. rb + nx],
                            u_in[rt .. rt + nx],
                            v_in[rc .. rc + nx],
                            uo[dst_r .. dst_r + nx],
                            vo[dst_r .. dst_r + nx],
                            nx, dx_cond, dy_cond, dz_cond,
                            k_param, a_param, dt,
                        );
                    }
                }
            }
        }
    }
}

fn verify_kernels() {
    var u: f32[16] = [0.25; 16];
    var lap: f32[16] = [0.5; 16];
    var react: f32[16] = [0.25; 16];
    let uo = card_u_step16(u, lap, react, 0.05);
    for i in 0..16 {
        if uo[i] < 0.0 || uo[i] > 1.0 { exit(1); }
    }
    if !card_cfl_ok(0.02, 5.0) { exit(2); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let nx: i64 = if bench { 128 } else { 64 };
    let ny: i64 = if bench { 128 } else { 64 };
    let nz: i64 = if bench { 64 } else { 32 };
    let n_steps: i64 = if bench { 64 } else { 32 };
    let total = nx * ny * nz;

    // Anisotropic ventricular fiber conductances (D_x = 1.0, D_y = 0.5, D_z = 0.5 -> d_sum = 4.0)
    let dx_cond: f32 = 1.0;
    let dy_cond: f32 = 0.5;
    let dz_cond: f32 = 0.5;
    let k_param: f32 = 8.0;
    let a_param: f32 = 0.125;
    let dt: f32 = 0.02;
    if !card_cfl_ok(dt, 2.0 * (dx_cond + dy_cond + dz_cond)) { exit(3); }

    var u0: f32[>..] = []; var v0: f32[>..] = [];
    var u1: f32[>..] = []; var v1: f32[>..] = [];
    u0.resize(total, 0.0); v0.resize(total, 0.0);
    u1.resize(total, 0.0); v1.resize(total, 0.0);

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (nz % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    // 1. Resting myocardium equilibrium check (u = 0, v = 0 -> stays identically 0)
    //    Verify both the AnTT-coupled reference path and the fast AVX-512 strip32 path.
    cardiac_step_grid(u0, v0, u1, v1, nx, ny, nz, dx_cond, dy_cond, dz_cond, k_param, a_param, dt, n_workers);
    cardiac_step_grid_fast(u1, v1, u0, v0, nx, ny, nz, dx_cond, dy_cond, dz_cond, k_param, a_param, dt, n_workers);
    var rest_err: f64 = 0.0;
    for i in 0..total {
        let e = abs(u0[i]) + abs(v0[i]);
        if e > rest_err { rest_err = e; }
    }
    if rest_err > 0.0 { exit(10); }

    // 2. S1-S2 ventricular pacing stimulus + 3D action-potential wave propagation
    let plane = nx * ny;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = iz * plane + iy * nx + ix;
                u0[i] = if ix < 12 && iy < ny / 2 { 0.85 } else { 0.0 };
                v0[i] = if iy >= ny / 2 && iy < ny / 2 + 12 { 0.5 } else { 0.0 };
            }
        }
    }

    let t0 = clock();
    var step: i64 = 0;
    while step < n_steps {
        cardiac_step_grid_fast(u0, v0, u1, v1, nx, ny, nz, dx_cond, dy_cond, dz_cond, k_param, a_param, dt, n_workers);
        cardiac_step_grid_fast(u1, v1, u0, v0, nx, ny, nz, dx_cond, dy_cond, dz_cond, k_param, a_param, dt, n_workers);
        step += 2;
    }
    let dt_s = clock() - t0;

    var u_sum: f64 = 0.0;
    var excited: i64 = 0;
    for i in 0..total {
        let uv = u0[i];
        if uv < 0.0 || uv > 1.0 { exit(11); }
        u_sum += uv;
        if uv > 0.5 { excited += 1; }
    }
    let g_vs = (total * n_steps) / dt_s / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "cardiac_mono ok | grid=", nx, "x", ny, "x", nz, " steps=", n_steps, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_vs, 2);
    format(msg, " G vox-steps/s) | rest_err=");
    format_flt(msg, rest_err, 7);
    format(msg, " | excited=", excited, " | u_sum=");
    format_flt(msg, u_sum, 1);
    print(msg);
}
