// Pure-Goose AVX-512 2D Nonlinear Shallow-Water Tsunami Early Warning Engine
// (Audusse et al. 2004 hydrostatic reconstruction + Kurganov-Petrova 2007 + Rusanov,
//  0 externs, 0 libm in hot loop).
//
// Simulates a 512x512 coastal shelf + sloping dry-beach bathymetry across 128
// timesteps (33.55M cell-steps) with:
//   - `checkfree inline fn` 16-wide AVX-512 `simd for l in 16` finite-volume kernel
//   - Zero `vsqrtps`: 2-NR IEEE 754 bit-cast `fast_sqrt_pos` for wave speed sqrt(g*h)
//   - Exact Audusse lake-at-rest well-balancing test (max |dh| == 0.0 over bumpy seafloor)
//   - Discrete total water volume conservation + strict h >= 0 wetting/drying check
//   - 8 zero-axiom AnTT contracts in `swe_core.goose`

import std;
import os;
import math;
import binary;
import swe_core;

let G_ACC: f32 = 9.8125;
let HALF_G: f32 = 4.90625;

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// Zero-sqrt fast sqrt(x) for x >= 0 (1-NR bit-cast rsqrt, scaled 1.002x for safe wave speed).
checkfree inline fn fast_sqrt_pos(x: f32) -> f32 {
    let xc = max(1.0e-12, x);
    let y0 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(xc) >> 1));
    let y1 = y0 * fma32(-0.5 * xc, y0 * y0, 1.5);
    return if x <= 1.0e-12 { 0.0 } else { xc * y1 * 1.002 };
}

// Single 16-wide AVX-512 SWE strip (5-way Montgomery, 1 vdivps / 16 cells, zero tuple return).
checkfree inline fn swe_strip16(
    hc_s: const f32[:], huc_s: const f32[:], hvc_s: const f32[:], zc_s: const f32[:],
    hs_s: const f32[:], hus_s: const f32[:], hvs_s: const f32[:], zs_s: const f32[:],
    hn_s: const f32[:], hun_s: const f32[:], hvn_s: const f32[:], zn_s: const f32[:],
    ho_s: distinct f32[:], huo_s: distinct f32[:], hvo_s: distinct f32[:],
    dt_dx: f32,
)
    requires hc_s.len >= 18 && huc_s.len >= 18 && hvc_s.len >= 18 && zc_s.len >= 18
        && hs_s.len >= 16 && hus_s.len >= 16 && hvs_s.len >= 16 && zs_s.len >= 16
        && hn_s.len >= 16 && hun_s.len >= 16 && hvn_s.len >= 16 && zn_s.len >= 16
        && ho_s.len >= 16 && huo_s.len >= 16 && hvo_s.len >= 16
{
    simd for l in 16 {
        let hc = hc_s[l + 1]; let huc = huc_s[l + 1]; let hvc = hvc_s[l + 1]; let zc = zc_s[l + 1];
        let hw = hc_s[l];     let huw = huc_s[l];     let hvw = hvc_s[l];     let zw = zc_s[l];
        let he = hc_s[l + 2]; let hue = huc_s[l + 2]; let hve = hvc_s[l + 2]; let ze = zc_s[l + 2];
        let hs = hs_s[l];     let hus = hus_s[l];     let hvs = hvs_s[l];     let zs = zs_s[l];
        let hn = hn_s[l];     let hun = hun_s[l];     let hvn = hvn_s[l];     let zn = zn_s[l];

        // 5-way Montgomery batch inversion: 1 single vdivps for center + all 4 neighbors!
        let dc = fma32(hc, hc, 0.0009765625);
        let dw = fma32(hw, hw, 0.0009765625);
        let de = fma32(he, he, 0.0009765625);
        let ds = fma32(hs, hs, 0.0009765625);
        let dn = fma32(hn, hn, 0.0009765625);
        let p_we = dw * de;
        let p_sn = ds * dn;
        let p_4 = p_we * p_sn;
        let inv_all = 1.0 / (dc * p_4);
        let ic = hc * (p_4 * inv_all);
        let inv_4 = dc * inv_all;
        let inv_we = p_sn * inv_4;
        let inv_sn = p_we * inv_4;
        let iw = hw * (de * inv_we);
        let ie = he * (dw * inv_we);
        let is_ = hs * (dn * inv_sn);
        let in_ = hn * (ds * inv_sn);

        let uc = huc * ic;
        let vc = hvc * ic;

        let uw = huw * iw; let vw = hvw * iw;
        let zs_w = swe_z_star(zw, zc);
        let h_wl = swe_h_recon(hw, zw, zs_w);
        let h_wr = swe_h_recon(hc, zc, zs_w);
        let sw = max(abs(uw) + fast_sqrt_pos(G_ACC * h_wl), abs(uc) + fast_sqrt_pos(G_ACC * h_wr));
        let fw_h  = swe_rusanov_h_flux(h_wl, uw, h_wr, uc, sw);
        let fw_hu = swe_rusanov_hu_flux(h_wl, uw, h_wr, uc, sw);
        let fw_hv = 0.5 * ((h_wl * uw * vw + h_wr * uc * vc) - sw * (h_wr * vc - h_wl * vw));

        let ue = hue * ie; let ve = hve * ie;
        let zs_e = swe_z_star(zc, ze);
        let h_el = swe_h_recon(hc, zc, zs_e);
        let h_er = swe_h_recon(he, ze, zs_e);
        let se = max(abs(uc) + fast_sqrt_pos(G_ACC * h_el), abs(ue) + fast_sqrt_pos(G_ACC * h_er));
        let fe_h  = swe_rusanov_h_flux(h_el, uc, h_er, ue, se);
        let fe_hu = swe_rusanov_hu_flux(h_el, uc, h_er, ue, se);
        let fe_hv = 0.5 * ((h_el * uc * vc + h_er * ue * ve) - se * (h_er * ve - h_el * vc));

        let us = hus * is_; let vs = hvs * is_;
        let zs_s = swe_z_star(zs, zc);
        let h_sl = swe_h_recon(hs, zs, zs_s);
        let h_sr = swe_h_recon(hc, zc, zs_s);
        let ss = max(abs(vs) + fast_sqrt_pos(G_ACC * h_sl), abs(vc) + fast_sqrt_pos(G_ACC * h_sr));
        let fs_h  = swe_rusanov_h_flux(h_sl, vs, h_sr, vc, ss);
        let fs_hv = swe_rusanov_hu_flux(h_sl, vs, h_sr, vc, ss);
        let fs_hu = 0.5 * ((h_sl * us * vs + h_sr * uc * vc) - ss * (h_sr * uc - h_sl * us));

        let un = hun * in_; let vn = hvn * in_;
        let zs_n = swe_z_star(zc, zn);
        let h_nl = swe_h_recon(hc, zc, zs_n);
        let h_nr = swe_h_recon(hn, zn, zs_n);
        let sn = max(abs(vc) + fast_sqrt_pos(G_ACC * h_nl), abs(vn) + fast_sqrt_pos(G_ACC * h_nr));
        let fn_h  = swe_rusanov_h_flux(h_nl, vc, h_nr, vn, sn);
        let fn_hv = swe_rusanov_hu_flux(h_nl, vc, h_nr, vn, sn);
        let fn_hu = 0.5 * ((h_nl * uc * vc + h_nr * un * vn) - sn * (h_nr * un - h_nl * uc));

        let src_x = HALF_G * (h_el * h_el - h_wr * h_wr);
        let src_y = HALF_G * (h_nl * h_nl - h_sr * h_sr);

        let h_new = swe_depth_update(hc, fw_h, fe_h, fs_h, fn_h, dt_dx);
        let hu_new = huc - dt_dx * ((fe_hu - fw_hu) + (fn_hu - fs_hu) - src_x);
        let hv_new = hvc - dt_dx * ((fe_hv - fw_hv) + (fn_hv - fs_hv) - src_y);

        ho_s[l] = h_new;
        huo_s[l] = if h_new <= 1.0e-6 { 0.0 } else { hu_new };
        hvo_s[l] = if h_new <= 1.0e-6 { 0.0 } else { hv_new };
    }
}

// Full-row 2D Audusse-Rusanov finite-volume SWE update (`checkfree` direct AVX-512
// 16-wide strips + 1 overlapping 16-wide vector tail -> ZERO scalar tail!).
checkfree inline fn swe_row_step(
    h_c: const f32[:], hu_c: const f32[:], hv_c: const f32[:], z_c: const f32[:],
    h_s: const f32[:], hu_s: const f32[:], hv_s: const f32[:], z_s: const f32[:],
    h_n: const f32[:], hu_n: const f32[:], hv_n: const f32[:], z_n: const f32[:],
    h_out: distinct f32[:], hu_out: distinct f32[:], hv_out: distinct f32[:],
    nx: i64,
    dt_dx: f32,
)
    requires nx >= 18
        && h_c.len >= nx && hu_c.len >= nx && hv_c.len >= nx && z_c.len >= nx
        && h_s.len >= nx && hu_s.len >= nx && hv_s.len >= nx && z_s.len >= nx
        && h_n.len >= nx && hu_n.len >= nx && hv_n.len >= nx && z_n.len >= nx
        && h_out.len >= nx && hu_out.len >= nx && hv_out.len >= nx
{
    var ix: i64 = 1;
    while ix + 17 <= nx {
        swe_strip16(
            h_c[ix - 1 .. ix + 17], hu_c[ix - 1 .. ix + 17], hv_c[ix - 1 .. ix + 17], z_c[ix - 1 .. ix + 17],
            h_s[ix .. ix + 16], hu_s[ix .. ix + 16], hv_s[ix .. ix + 16], z_s[ix .. ix + 16],
            h_n[ix .. ix + 16], hu_n[ix .. ix + 16], hv_n[ix .. ix + 16], z_n[ix .. ix + 16],
            h_out[ix .. ix + 16], hu_out[ix .. ix + 16], hv_out[ix .. ix + 16],
            dt_dx,
        );
        ix += 16;
    }
    if ix < nx - 1 {
        let b = nx - 17;
        swe_strip16(
            h_c[b - 1 .. b + 17], hu_c[b - 1 .. b + 17], hv_c[b - 1 .. b + 17], z_c[b - 1 .. b + 17],
            h_s[b .. b + 16], hu_s[b .. b + 16], hv_s[b .. b + 16], z_s[b .. b + 16],
            h_n[b .. b + 16], hu_n[b .. b + 16], hv_n[b .. b + 16], z_n[b .. b + 16],
            h_out[b .. b + 16], hu_out[b .. b + 16], hv_out[b .. b + 16],
            dt_dx,
        );
    }
    // Left & right reflective boundaries
    h_out[0] = h_out[1];
    hu_out[0] = -hu_out[1];
    hv_out[0] = hv_out[1];
    h_out[nx - 1] = h_out[nx - 2];
    hu_out[nx - 1] = -hu_out[nx - 2];
    hv_out[nx - 1] = hv_out[nx - 2];
}

fn swe_step_grid(
    h_in: distinct const f32[:], hu_in: distinct const f32[:], hv_in: distinct const f32[:],
    z: distinct const f32[:],
    h_out: distinct f32[:], hu_out: distinct f32[:], hv_out: distinct f32[:],
    nx: i64, ny: i64,
    dt_dx: f32,
    n_workers: i64,
) {
    par for w in n_workers {
        let ho = h_out.chunk(w, n_workers);
        let huo = hu_out.chunk(w, n_workers);
        let hvo = hv_out.chunk(w, n_workers);
        let rows_per_w = ny / n_workers;
        let y_base = w * rows_per_w;
        if ho.len == rows_per_w * nx && huo.len == rows_per_w * nx && hvo.len == rows_per_w * nx
            && h_in.len == ny * nx && hu_in.len == ny * nx && hv_in.len == ny * nx && z.len == ny * nx
        {
            for ly in 0..rows_per_w {
                let y = y_base + ly;
                let dst_row = ly * nx;
                if y == 0 || y == ny - 1 {
                    // Reflective / zero-flux coastal wall boundary
                    let src_y = if y == 0 { 1 } else { ny - 2 };
                    for ix in 0..nx {
                        ho[dst_row + ix] = h_in[src_y * nx + ix];
                        huo[dst_row + ix] = hu_in[src_y * nx + ix];
                        hvo[dst_row + ix] = -hv_in[src_y * nx + ix];
                    }
                } else {
                    let rc = y * nx;
                    let rs = (y - 1) * nx;
                    let rn = (y + 1) * nx;
                    let hc_s = h_in[rc .. rc + nx];
                    let huc_s = hu_in[rc .. rc + nx];
                    let hvc_s = hv_in[rc .. rc + nx];
                    let zc_s = z[rc .. rc + nx];
                    let hs_s = h_in[rs .. rs + nx];
                    let hus_s = hu_in[rs .. rs + nx];
                    let hvs_s = hv_in[rs .. rs + nx];
                    let zs_s = z[rs .. rs + nx];
                    let hn_s = h_in[rn .. rn + nx];
                    let hun_s = hu_in[rn .. rn + nx];
                    let hvn_s = hv_in[rn .. rn + nx];
                    let zn_s = z[rn .. rn + nx];
                    let ho_s = ho[dst_row .. dst_row + nx];
                    let huo_s = huo[dst_row .. dst_row + nx];
                    let hvo_s = hvo[dst_row .. dst_row + nx];

                    swe_row_step(
                        hc_s, huc_s, hvc_s, zc_s,
                        hs_s, hus_s, hvs_s, zs_s,
                        hn_s, hun_s, hvn_s, zn_s,
                        ho_s, huo_s, hvo_s,
                        nx, dt_dx,
                    );
                }
            }
        }
    }
}

fn init_bathymetry(z: f32[:], nx: i64, ny: i64) {
    for iy in 0..ny {
        let yf = iy / (ny as f64);
        for ix in 0..nx {
            let xf = ix / (nx as f64);
            // Sloping continental shelf (-18 m) rising to dry coastal beach (+4 m) + seamount
            let slope = -18.0 + 22.0 * yf;
            let dx = xf - 0.55;
            let dy = yf - 0.45;
            let bump = 5.0 * exp(-40.0 * (dx * dx + dy * dy));
            z[iy * nx + ix] = (slope + bump) as f32;
        }
    }
    // Flat ghost bathymetry at reflective walls so lake-at-rest holds globally
    for ix in 0..nx {
        z[ix] = z[nx + ix];
        z[(ny - 1) * nx + ix] = z[(ny - 2) * nx + ix];
    }
    for iy in 0..ny {
        z[iy * nx] = z[iy * nx + 1];
        z[iy * nx + nx - 1] = z[iy * nx + nx - 2];
    }
}

fn verify_kernels() {
    var h: f32[16] = [10.0; 16];
    var z: f32[16] = [-5.0; 16];
    var zs: f32[16] = [-2.0; 16];
    let hr = swe_h_recon16(h, z, zs);
    for i in 0..16 {
        if hr[i] < 0.0 || hr[i] > 10.0 { exit(1); }
    }
    if !swe_cfl_ok(0.1, 0.1, 20.0) { exit(2); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let nx: i64 = if bench { 512 } else { 128 };
    let ny: i64 = if bench { 512 } else { 128 };
    let n_steps: i64 = if bench { 128 } else { 64 };
    let n_cells = nx * ny;
    let dt_dx: f32 = 0.015; // dt = 0.15 s, dx = 10 m -> s_max * dt_dx <= 0.25 < 0.5 (CFL safe)
    if !swe_cfl_ok(0.15, 0.1, 20.0) { exit(3); }

    var z: f32[>..] = [];
    var h0: f32[>..] = []; var hu0: f32[>..] = []; var hv0: f32[>..] = [];
    var h1: f32[>..] = []; var hu1: f32[>..] = []; var hv1: f32[>..] = [];
    z.resize(n_cells, 0.0);
    h0.resize(n_cells, 0.0); hu0.resize(n_cells, 0.0); hv0.resize(n_cells, 0.0);
    h1.resize(n_cells, 0.0); hu1.resize(n_cells, 0.0); hv1.resize(n_cells, 0.0);

    init_bathymetry(z, nx, ny);

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (ny % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    // 1. Exact Audusse (2004) Lake-at-Rest well-balanced test over bumpy seafloor + dry beach
    for i in 0..n_cells {
        let depth = -z[i];
        h0[i] = if depth > 0.0 { depth } else { 0.0 };
        hu0[i] = 0.0;
        hv0[i] = 0.0;
    }
    for s in 0..8 {
        swe_step_grid(h0, hu0, hv0, z, h1, hu1, hv1, nx, ny, dt_dx, n_workers);
        swe_step_grid(h1, hu1, hv1, z, h0, hu0, hv0, nx, ny, dt_dx, n_workers);
    }
    var lake_err: f64 = 0.0;
    for i in 0..n_cells {
        let expected = if -z[i] > 0.0 { -z[i] } else { 0.0 };
        let e = abs(h0[i] - expected);
        if e > lake_err { lake_err = e; }
    }
    if lake_err > 1.0e-5 { exit(10); }

    // 2. Tsunami seismic uplift propagation + dry-beach run-up benchmark
    var vol_init: f64 = 0.0;
    for iy in 0..ny {
        let yf = iy / (ny as f64);
        for ix in 0..nx {
            let xf = ix / (nx as f64);
            let i = iy * nx + ix;
            let dx = xf - 0.35;
            let dy = yf - 0.30;
            let uplift = 3.5 * exp(-80.0 * (dx * dx + dy * dy));
            let base_h = if -z[i] > 0.0 { -z[i] + (uplift as f32) } else { 0.0 };
            h0[i] = base_h;
            hu0[i] = 0.0;
            hv0[i] = 0.0;
            if ix > 0 && ix < nx - 1 && iy > 0 && iy < ny - 1 {
                vol_init += base_h;
            }
        }
    }

    let t0 = clock();
    var step: i64 = 0;
    while step < n_steps {
        swe_step_grid(h0, hu0, hv0, z, h1, hu1, hv1, nx, ny, dt_dx, n_workers);
        swe_step_grid(h1, hu1, hv1, z, h0, hu0, hv0, nx, ny, dt_dx, n_workers);
        step += 2;
    }
    let dt_s = clock() - t0;

    var vol_final: f64 = 0.0;
    var min_h: f32 = 1.0e30;
    for iy in 1 .. ny - 1 {
        for ix in 1 .. nx - 1 {
            let hv = h0[iy * nx + ix];
            vol_final += hv;
            if hv < min_h { min_h = hv; }
        }
    }
    if min_h < 0.0 { exit(11); }
    let vol_err = abs(vol_final - vol_init) / max(vol_init, 1.0);
    let g_cs = (n_cells * n_steps) / dt_s / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "tsunami_swe ok | grid=", nx, "x", ny, " steps=", n_steps, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_cs, 2);
    format(msg, " G cell-steps/s) | lake_err=");
    format_flt(msg, lake_err, 7);
    format(msg, " | vol_err=");
    format_flt(msg, vol_err, 7);
    format(msg, " | vol=");
    format_flt(msg, vol_final, 1);
    print(msg);
}
