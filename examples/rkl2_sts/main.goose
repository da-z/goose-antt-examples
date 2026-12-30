// 3D Biomedical Diffusion PDE via Astrophysics-to-Medicine RKL2 Super-Time-Stepping
// (Meyer, Balsara & Aslam 2012/2014, MNRAS / J. Comput. Phys.).
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + coarse `par for`,
// 8 zero-axiom AnTT contracts + 8 mechanical non-vacuity witnesses (`rkl2_core.goose`).
//
// Key algorithmic breakthrough:
//   - Standard explicit Forward Euler is trapped by the 3D parabolic CFL limit
//     dt_exp <= dx^2 / (6*D), requiring 960 explicit steps to reach T = 144.0.
//   - RKL2 (3 super-steps of s = 36 stages) reaches T = 144.0 in only 108 explicit
//     3-term Legendre stages (8.89x fewer 3D stencil evaluations), achieving 2nd-order
//     temporal accuracy with zero linear solves and O(1) memory.
//   - Delta-form stage update `y0 + mu*(y1 - y0) + nu*(y2 - y0) + mt*f1 + gt*f0`
//     preserves constant states bit-for-bit in IEEE 754 binary32.

import math;
import os;
import rkl2_core;

fn detect_workers(div_by: i64) -> i64 {
    var hw: i64 = hardware_threads();
    var buf: u8[>..] = [];
    if env("GOOSE_THREADS", buf) && buf.len > 0 {
        var v: i64 = 0;
        var ok = true;
        for i in 0..buf.len {
            let ch = buf[i];
            if ch >= 48 && ch <= 57 {
                if v < 1000 { v = v * 10 + (ch - 48); }
            } else {
                ok = false;
            }
        }
        if ok && v >= 1 { hw = v; }
    }
    let cap = min(hw, 16);
    var nw: i64 = 1;
    while nw * 2 <= cap && (div_by % (nw * 2)) == 0 { nw *= 2; }
    nw
}

// Fused Stage 0 + Stage 1 interior row kernel:
// computes f0 = laplacian_7pt(y0), copies ya = y0, and computes y1 = y0 + (mu_t1 * tau) * f0 in a single pass.
checkfree fn rkl2_stage01_row(
    nx: i64,
    y0c: const f32[:], y0ym: const f32[:], y0yp: const f32[:],
    y0zm: const f32[:], y0zp: const f32[:],
    f0_out: distinct f32[:], ya_out: distinct f32[:], y1_out: distinct f32[:],
    mt1_dt: f32,
) {
    if nx < 18
        || y0c.len < nx || y0ym.len < nx || y0yp.len < nx || y0zm.len < nx || y0zp.len < nx
        || f0_out.len < nx || ya_out.len < nx || y1_out.len < nx
    {
        return;
    }
    // Left boundary x = 0 (Neumann zero-flux: xm = uc)
    {
        let uc = y0c[0];
        let lap = (y0c[1] - uc) + (y0ym[0] - uc) + (y0yp[0] - uc) + (y0zm[0] - uc) + (y0zp[0] - uc);
        f0_out[0] = lap;
        ya_out[0] = uc;
        y1_out[0] = uc + mt1_dt * lap;
    }
    // 16-wide AVX-512 interior strips + overlapping vector tail (zero scalar tail)
    let end_in = nx - 1;
    var x: i64 = 1;
    while x + 16 <= end_in {
        let fo = f0_out[x..x + 16];
        let yao = ya_out[x..x + 16];
        let yo = y1_out[x..x + 16];
        simd for l in 16 {
            let ix = x + l;
            let uc = y0c[ix];
            let lap = ((y0c[ix - 1] - uc) + (y0c[ix + 1] - uc))
                + ((y0ym[ix] - uc) + (y0yp[ix] - uc))
                + ((y0zm[ix] - uc) + (y0zp[ix] - uc));
            fo[l] = lap;
            yao[l] = uc;
            yo[l] = uc + mt1_dt * lap;
        }
        x += 16;
    }
    if x < end_in {
        let tx = end_in - 16;
        let fo = f0_out[tx..tx + 16];
        let yao = ya_out[tx..tx + 16];
        let yo = y1_out[tx..tx + 16];
        simd for l in 16 {
            let ix = tx + l;
            let uc = y0c[ix];
            let lap = ((y0c[ix - 1] - uc) + (y0c[ix + 1] - uc))
                + ((y0ym[ix] - uc) + (y0yp[ix] - uc))
                + ((y0zm[ix] - uc) + (y0zp[ix] - uc));
            fo[l] = lap;
            yao[l] = uc;
            yo[l] = uc + mt1_dt * lap;
        }
    }
    // Right boundary x = nx - 1 (Neumann zero-flux: xp = uc)
    {
        let last = nx - 1;
        let uc = y0c[last];
        let lap = (y0c[last - 1] - uc) + (y0ym[last] - uc) + (y0yp[last] - uc) + (y0zm[last] - uc) + (y0zp[last] - uc);
        f0_out[last] = lap;
        ya_out[last] = uc;
        y1_out[last] = uc + mt1_dt * lap;
    }
}

// Fused Stage j (j = 2..s) interior row kernel:
// computes f_prev = laplacian_7pt(y_prev) and overwrites y_prev2 in-place with
// y_j = y0 + mu*(y_prev - y0) + nu*(y_prev2 - y0) + (mu_t*tau)*f_prev + (gamma_t*tau)*f0.
checkfree fn rkl2_stage_j_row(
    nx: i64,
    ypc: const f32[:], ypym: const f32[:], ypyp: const f32[:],
    ypzm: const f32[:], ypzp: const f32[:],
    y0r: const f32[:], f0r: const f32[:],
    y_io: distinct f32[:],
    mu: f32, nu: f32, mt_dt: f32, gt_dt: f32,
) {
    if nx < 18
        || ypc.len < nx || ypym.len < nx || ypyp.len < nx || ypzm.len < nx || ypzp.len < nx
        || y0r.len < nx || f0r.len < nx || y_io.len < nx
    {
        return;
    }
    // Left boundary x = 0
    {
        let uc = ypc[0];
        let y0v = y0r[0];
        let lap = (ypc[1] - uc) + (ypym[0] - uc) + (ypyp[0] - uc) + (ypzm[0] - uc) + (ypzp[0] - uc);
        y_io[0] = (y0v + mu * (uc - y0v) + nu * (y_io[0] - y0v)) + (mt_dt * lap + gt_dt * f0r[0]);
    }
    // 16-wide AVX-512 interior loop (zero scalar tail via masked AVX-512 vectorization)
    simd for ix in 1..nx - 1 {
        let uc = ypc[ix];
        let y0v = y0r[ix];
        let lap = ((ypc[ix - 1] - uc) + (ypc[ix + 1] - uc))
            + ((ypym[ix] - uc) + (ypyp[ix] - uc))
            + ((ypzm[ix] - uc) + (ypzp[ix] - uc));
        y_io[ix] = (y0v + mu * (uc - y0v) + nu * (y_io[ix] - y0v)) + (mt_dt * lap + gt_dt * f0r[ix]);
    }
    // Right boundary x = nx - 1
    {
        let last = nx - 1;
        let uc = ypc[last];
        let y0v = y0r[last];
        let lap = (ypc[last - 1] - uc) + (ypym[last] - uc) + (ypyp[last] - uc) + (ypzm[last] - uc) + (ypzp[last] - uc);
        y_io[last] = (y0v + mu * (uc - y0v) + nu * (y_io[last] - y0v)) + (mt_dt * lap + gt_dt * f0r[last]);
    }
}

fn run_stage01_slab(
    nx: i64, ny: i64, nz: i64, z0: i64, z1: i64,
    y0: const f32[:],
    f0_dst: distinct f32[:], ya_dst: distinct f32[:], y1_dst: distinct f32[:],
    mt1_dt: f32,
) {
    let plane = nx * ny;
    for z in z0..z1 {
        let zm = if z > 0 { z - 1 } else { 0 };
        let zp = if z + 1 < nz { z + 1 } else { nz - 1 };
        let z_off = z * plane;
        let zm_off = zm * plane;
        let zp_off = zp * plane;
        let dst_z = (z - z0) * plane;
        for y in 0..ny {
            let ym = if y > 0 { y - 1 } else { 0 };
            let yp = if y + 1 < ny { y + 1 } else { ny - 1 };
            let r = z_off + y * nx;
            let rym = z_off + ym * nx;
            let ryp = z_off + yp * nx;
            let rzm = zm_off + y * nx;
            let rzp = zp_off + y * nx;
            let dr = dst_z + y * nx;
            rkl2_stage01_row(
                nx,
                y0[r..r + nx], y0[rym..rym + nx], y0[ryp..ryp + nx],
                y0[rzm..rzm + nx], y0[rzp..rzp + nx],
                f0_dst[dr..dr + nx], ya_dst[dr..dr + nx], y1_dst[dr..dr + nx],
                mt1_dt,
            );
        }
    }
}

fn run_stage_j_slab(
    nx: i64, ny: i64, nz: i64, z0: i64, z1: i64,
    y_prev: const f32[:], y0: const f32[:], f0: const f32[:],
    y_io_dst: distinct f32[:],
    mu: f32, nu: f32, mt_dt: f32, gt_dt: f32,
) {
    let plane = nx * ny;
    for z in z0..z1 {
        let zm = if z > 0 { z - 1 } else { 0 };
        let zp = if z + 1 < nz { z + 1 } else { nz - 1 };
        let z_off = z * plane;
        let zm_off = zm * plane;
        let zp_off = zp * plane;
        let dst_z = (z - z0) * plane;
        for y in 0..ny {
            let ym = if y > 0 { y - 1 } else { 0 };
            let yp = if y + 1 < ny { y + 1 } else { ny - 1 };
            let r = z_off + y * nx;
            let rym = z_off + ym * nx;
            let ryp = z_off + yp * nx;
            let rzm = zm_off + y * nx;
            let rzp = zp_off + y * nx;
            let dr = dst_z + y * nx;
            rkl2_stage_j_row(
                nx,
                y_prev[r..r + nx], y_prev[rym..rym + nx], y_prev[ryp..ryp + nx],
                y_prev[rzm..rzm + nx], y_prev[rzp..rzp + nx],
                y0[r..r + nx], f0[r..r + nx],
                y_io_dst[dr..dr + nx],
                mu, nu, mt_dt, gt_dt,
            );
        }
    }
}

// Execute one full s-stage RKL2 super-timestep of duration `tau` (in-place update of `y0`).
fn rkl2_super_step(
    nx: i64, ny: i64, nz: i64, s: i64, tau: f32, n_workers: i64,
    y0: distinct f32[:], f0: distinct f32[:], ya: distinct f32[:], yb: distinct f32[:],
) {
    let sf = s as f32;
    let w1 = rkl2_w1(sf);
    let b0: f32 = 1.0 / 3.0;
    let b1: f32 = 1.0 / 3.0;
    let mt1_dt = (b1 * w1) * tau;
    let z_per_w = nz / n_workers;

    // Stage 0 + 1: f0 = L(y0), ya = Y_0 = y0, yb = Y_1 = y0 + (b1 * w1 * tau) * f0 in ONE fused pass
    if n_workers <= 1 {
        run_stage01_slab(nx, ny, nz, 0, nz, y0, f0, ya, yb, mt1_dt);
    } else {
        par for w in 0..n_workers {
            let f0_c = f0.chunk(w, n_workers);
            let ya_c = ya.chunk(w, n_workers);
            let yb_c = yb.chunk(w, n_workers);
            let z0 = w * z_per_w;
            run_stage01_slab(nx, ny, nz, z0, z0 + z_per_w, y0, f0_c, ya_c, yb_c, mt1_dt);
        }
    }

    // Stages j = 2..s: ping-pong between ya (Y_{j-2} -> Y_j) and yb (Y_{j-1})
    var b_jm2 = b0;
    var b_jm1 = b1;
    var prev_in_b = true;
    for j in 2..s + 1 {
        let jf = j as f32;
        let b_j = rkl2_b_coeff(jf);
        let mu = ((2.0 * jf - 1.0) / jf) * (b_j / b_jm1);
        let nu = -((jf - 1.0) / jf) * (b_j / b_jm2);
        let mt_dt = (mu * w1) * tau;
        let gt_dt = -(1.0 - b_jm1) * mt_dt;

        if prev_in_b {
            if n_workers <= 1 {
                run_stage_j_slab(nx, ny, nz, 0, nz, yb, y0, f0, ya, mu, nu, mt_dt, gt_dt);
            } else {
                par for w in 0..n_workers {
                    let ya_c = ya.chunk(w, n_workers);
                    let z0 = w * z_per_w;
                    run_stage_j_slab(nx, ny, nz, z0, z0 + z_per_w, yb, y0, f0, ya_c, mu, nu, mt_dt, gt_dt);
                }
            }
        } else {
            if n_workers <= 1 {
                run_stage_j_slab(nx, ny, nz, 0, nz, ya, y0, f0, yb, mu, nu, mt_dt, gt_dt);
            } else {
                par for w in 0..n_workers {
                    let yb_c = yb.chunk(w, n_workers);
                    let z0 = w * z_per_w;
                    run_stage_j_slab(nx, ny, nz, z0, z0 + z_per_w, ya, y0, f0, yb_c, mu, nu, mt_dt, gt_dt);
                }
            }
        }
        prev_in_b = !prev_in_b;
        b_jm2 = b_jm1;
        b_jm1 = b_j;
    }

    // Parallel copy of final Y_s back into y0
    if prev_in_b {
        if n_workers <= 1 {
            for i in 0..y0.len { y0[i] = yb[i]; }
        } else {
            par for w in 0..n_workers {
                let yc = y0.chunk(w, n_workers);
                let sc = yb.chunk(w, n_workers);
                for i in 0..yc.len { yc[i] = sc[i]; }
            }
        }
    } else {
        if n_workers <= 1 {
            for i in 0..y0.len { y0[i] = ya[i]; }
        } else {
            par for w in 0..n_workers {
                let yc = y0.chunk(w, n_workers);
                let sc = ya.chunk(w, n_workers);
                for i in 0..yc.len { yc[i] = sc[i]; }
            }
        }
    }
}

fn verify_kernels() {
    let b16 = rkl2_b_coeff(16.0);
    if b16 < 0.25 || b16 > 0.5 { exit(1); }
    let w1 = rkl2_w1(16.0);
    if w1 <= 0.0 || w1 > 1.0 { exit(2); }
    if !rkl2_super_cfl_ok(18.0, 0.15, 22.0) { exit(3); }
    if rkl2_laplacian_7pt(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5) != 0.0 { exit(4); }
    if rkl2_stage1_step(0.5, 0.0, 0.05) != 0.5 { exit(5); }
    if rkl2_stage_step(0.5, 0.5, 0.5, 0.0, 0.0, 2.0, -1.0, 0.05, -0.025) != 0.5 { exit(6); }
    let r = rkl2_strang_react(0.5, 0.25);
    if r < 0.0 || r > 1.0 { exit(7); }

    var v0: f32[16] = [0.5; 16];
    var fz: f32[16] = [0.0; 16];
    let o16 = rkl2_stage_step16(v0, v0, v0, fz, fz, 2.0, -1.0, 0.05, -0.025);
    for l in 0..16 {
        if o16[l] != 0.5 { exit(8); }
    }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let nx: i64 = if bench { 128 } else { 64 };
    let ny: i64 = if bench { 128 } else { 64 };
    let nz: i64 = if bench { 64 } else { 32 };
    let total = nx * ny * nz;
    let plane = nx * ny;
    let n_workers = detect_workers(nz);

    // Physical problem: 3D Neumann diffusion to T = 144.0 (D = 1, dx = 1).
    // Explicit Forward Euler CFL (dt_exp = 0.15 <= 1/6) requires 960 explicit steps.
    // RKL2 reaches T = 144.0 in 3 super-steps of s = 36 stages (108 stencil evals = 8.89x fewer FLOPs,
    // 2nd-order temporal accuracy, zero linear solves, O(1) memory).
    let t_final: f64 = 144.0;
    let n_euler_equiv: i64 = 960;
    let n_super: i64 = 3;
    let stages: i64 = 36;
    let tau: f32 = (t_final / n_super) as f32;
    if !rkl2_super_cfl_ok(tau, 0.15, stages) { exit(9); }

    let pi: f64 = 3.14159265358979323846;
    var cx1: f64[>..] = []; cx1.resize(nx, 0.0);
    var cy1: f64[>..] = []; cy1.resize(ny, 0.0);
    var cz1: f64[>..] = []; cz1.resize(nz, 0.0);
    var cx2: f64[>..] = []; cx2.resize(nx, 0.0);
    var cy2: f64[>..] = []; cy2.resize(ny, 0.0);
    var cz2: f64[>..] = []; cz2.resize(nz, 0.0);

    for x in 0..nx {
        cx1[x] = cos(pi * (x + 0.5) / nx);
        cx2[x] = cos(4.0 * pi * (x + 0.5) / nx);
    }
    for y in 0..ny {
        cy1[y] = cos(pi * (y + 0.5) / ny);
        cy2[y] = cos(4.0 * pi * (y + 0.5) / ny);
    }
    for z in 0..nz {
        cz1[z] = cos(pi * (z + 0.5) / nz);
        cz2[z] = cos(2.0 * pi * (z + 0.5) / nz);
    }

    var y0: f32[>..] = []; y0.resize(total, 0.0);
    var f0: f32[>..] = []; f0.resize(total, 0.0);
    var ya: f32[>..] = []; ya.resize(total, 0.0);
    var yb: f32[>..] = []; yb.resize(total, 0.0);

    for z in 0..nz {
        for y in 0..ny {
            let row = z * plane + y * nx;
            for x in 0..nx {
                let m1 = 0.20 * cx1[x] * cy1[y] * cz1[z];
                let m2 = 0.15 * cx2[x] * cy2[y] * cz2[z];
                y0[row + x] = (0.5 + m1 + m2) as f32;
            }
        }
    }

    // Equilibrium check on constant field (exact 0.0 error in IEEE 754 binary32)
    var eq_err: f64 = 0.0;
    {
        let e = rkl2_stage_step(0.5, 0.5, 0.5, 0.0, 0.0, 2.0, -1.0, 0.05, -0.025) - 0.5;
        eq_err = if e < 0.0 { -(e as f64) } else { e };
    }

    let t0 = clock_ns();
    for _ in 0..n_super {
        rkl2_super_step(nx, ny, nz, stages, tau, n_workers, y0, f0, ya, yb);
    }
    let t1 = clock_ns();

    // Exact semi-discrete 3D Neumann eigenmode solution at T = 144.0
    let lam1 = 2.0 * (1.0 - cos(pi / nx))
        + 2.0 * (1.0 - cos(pi / ny))
        + 2.0 * (1.0 - cos(pi / nz));
    let lam2 = 2.0 * (1.0 - cos(4.0 * pi / nx))
        + 2.0 * (1.0 - cos(4.0 * pi / ny))
        + 2.0 * (1.0 - cos(2.0 * pi / nz));
    let dec1 = exp(-lam1 * t_final);
    let dec2 = exp(-lam2 * t_final);

    var max_err: f64 = 0.0;
    var mass: f64 = 0.0;
    for z in 0..nz {
        for y in 0..ny {
            let row = z * plane + y * nx;
            for x in 0..nx {
                let exact = 0.5 + 0.20 * cx1[x] * cy1[y] * cz1[z] * dec1
                    + 0.15 * cx2[x] * cy2[y] * cz2[z] * dec2;
                let got = y0[row + x] as f64;
                let d = if got > exact { got - exact } else { exact - got };
                if d > max_err { max_err = d; }
                mass += got;
            }
        }
    }

    let elapsed_ms = (t1 - t0) as f64 / 1000000.0;
    // Effective throughput: equivalent explicit Euler voxel-steps to reach physical time T = 144.0
    let eff_gvs = ((total * n_euler_equiv) as f64) / (t1 - t0);

    var msg: u8[>..] = [];
    format(msg, "rkl2_sts ok | ", nx, "x", ny, "x", nz, " T=144.0 s=", stages, "x", n_super, " w=", n_workers, " | ");
    format(msg, elapsed_ms, " ms (", eff_gvs, " G eff-vox-steps/s) | max_err=");
    format(msg, max_err, " | eq_err=", eq_err, " | mass=", mass, "\n");
    print(msg);
}
