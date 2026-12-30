// AnTT-Verified Matrix-Free Variable-Coefficient 3D Elliptic Preconditioned Conjugate Gradient (PCG).
//
// Cross-disciplinary algorithmic breakthrough (Finite-Volume PDE -> Matrix-Free Krylov Solver):
//   Solves the heterogeneous 3D elliptic PDE -div(a(x,y,z) grad u) = f (128x128x64 = 1.05M voxels,
//   7.34M matrix nonzeros, variable permeability a in [0.5, 3.5] where FFT/spectral methods fail)
//   without assembling or streaming a 63 MB CSR sparse matrix. Instead, an L3/V-Cache-resident
//   matrix-free 7-point conservative flux operator fuses `Ap = A*p` with `dot(p, Ap)`, and fuses
//   `u += alpha*p`, `r -= alpha*Ap`, `z = D^{-1}*r`, and `dot(r, z)` into a single AVX-512 pass.
//
// Zero extern FFI declarations. 100% pure Goose with `checkfree` AVX-512 `f32[16]` + `par for`.
// All 8 core kernels are verified in AnTT (zero axioms, 8 mechanical non-vacuity witnesses).

import math;
import os;
import cg_core;

fn verify_kernels() -> bool {
    let c = cg_coeff_clamp(2.0);
    let fl = cg_div_flux(2.0, 1.0, 1.0);
    let al = cg_alpha_safe(4.0, 2.0);
    let bt = cg_beta_safe(1.0, 2.0);
    let ax = cg_axpy(3.0, 0.0, 5.0);
    let jp = cg_jacobi_precond(0.0, 0.5);
    let sq = cg_res_sq(3.0);
    let y16: f32[16] = [1.0; 16];
    let a16: f32[16] = [2.0; 16];
    let x16: f32[16] = [3.0; 16];
    let o16 = cg_axpy16(y16, a16, x16);
    c == 2.0 && fl == 0.0 && al == 2.0 && bt == 0.5 && ax == 3.0 && jp == 0.0 && sq == 9.0 && o16[0] == 7.0
}

fn detect_workers(max_w: i64) -> i64 {
    var hw = hardware_threads();
    var env_t: u8[>..] = [];
    if env("GOOSE_THREADS", env_t) && env_t.len > 0 {
        var v: i64 = 0;
        var valid = true;
        for i in 0..env_t.len {
            let ch = env_t[i] as i64;
            if ch >= 48 && ch <= 57 {
                if v < 1000 { v = v * 10 + (ch - 48); }
            } else {
                valid = false;
            }
        }
        if valid && v >= 1 { hw = v; }
    }
    if hw > max_w { hw = max_w; }
    var w: i64 = 1;
    while w * 2 <= hw { w *= 2; }
    w
}

// 100% bounds-check-free 16-wide AVX-512 interior 7-pt variable-coefficient flux row + p*Ap dot.
checkfree inline fn matvec_row16(
    ap_out: distinct f32[:],
    pc: const f32[:], pl: const f32[:], pr: const f32[:],
    pym: const f32[:], pyp: const f32[:], pzm: const f32[:], pzp: const f32[:],
    ac: const f32[:], al: const f32[:], ar: const f32[:],
    aym: const f32[:], ayp: const f32[:], azm: const f32[:], azp: const f32[:],
    dot_in: f32[16],
) -> f32[16] {
    var dot_acc = dot_in;
    if ap_out.len < 16 || pc.len < 16 || pl.len < 16 || pr.len < 16
        || pym.len < 16 || pyp.len < 16 || pzm.len < 16 || pzp.len < 16
        || ac.len < 16 || al.len < 16 || ar.len < 16
        || aym.len < 16 || ayp.len < 16 || azm.len < 16 || azp.len < 16
    {
        return dot_acc;
    }
    simd for l in 16 {
        let u = pc[l];
        let a0 = ac[l];
        let fl = cg_div_flux(0.5 * (a0 + al[l]), pl[l], u);
        let fr = cg_div_flux(0.5 * (a0 + ar[l]), pr[l], u);
        let fym = cg_div_flux(0.5 * (a0 + aym[l]), pym[l], u);
        let fyp = cg_div_flux(0.5 * (a0 + ayp[l]), pyp[l], u);
        let fzm = cg_div_flux(0.5 * (a0 + azm[l]), pzm[l], u);
        let fzp = cg_div_flux(0.5 * (a0 + azp[l]), pzp[l], u);
        let apv = -((fl + fr) + (fym + fyp) + (fzm + fzp));
        ap_out[l] = apv;
        dot_acc[l] = dot_acc[l] + u * apv;
    }
    dot_acc
}

// Matrix-free 7-pt SPD operator Ap = A*p + fused partial dot(p, Ap) over z-slab [z0, z0 + z_cnt).
fn matvec_dot_slab(
    ap_slab: distinct f32[:],
    p_all: const f32[:], a_all: const f32[:],
    nx: i64, ny: i64, nz: i64, z0: i64, z_cnt: i64,
    dot_out: f64[:], wid: i64,
) {
    let plane = nx * ny;
    var acc16: f32[16] = [0.0; 16];
    var scalar_dot: f64 = 0.0;

    for lz in 0..z_cnt {
        let z = z0 + lz;
        let has_zm = z > 0;
        let has_zp = z + 1 < nz;
        let z_off = z * plane;
        let zm_off = if has_zm { (z - 1) * plane } else { z_off };
        let zp_off = if has_zp { (z + 1) * plane } else { z_off };
        let d_zoff = lz * plane;

        for y in 0..ny {
            let has_ym = y > 0;
            let has_yp = y + 1 < ny;
            let row = z_off + y * nx;
            let d_row = d_zoff + y * nx;
            let r_ym = if has_ym { z_off + (y - 1) * nx } else { row };
            let r_yp = if has_yp { z_off + (y + 1) * nx } else { row };
            let r_zm = zm_off + y * nx;
            let r_zp = zp_off + y * nx;

            if has_zm && has_zp && has_ym && has_yp {
                // Interior y, z: x = 0 boundary
                {
                    let u = p_all[row]; let a0 = a_all[row];
                    let fl = cg_div_flux(a0, 0.0, u);
                    let fr = cg_div_flux(0.5 * (a0 + a_all[row + 1]), p_all[row + 1], u);
                    let fym = cg_div_flux(0.5 * (a0 + a_all[r_ym]), p_all[r_ym], u);
                    let fyp = cg_div_flux(0.5 * (a0 + a_all[r_yp]), p_all[r_yp], u);
                    let fzm = cg_div_flux(0.5 * (a0 + a_all[r_zm]), p_all[r_zm], u);
                    let fzp = cg_div_flux(0.5 * (a0 + a_all[r_zp]), p_all[r_zp], u);
                    let apv = -((fl + fr) + (fym + fyp) + (fzm + fzp));
                    ap_slab[d_row] = apv;
                    let uf: f64 = u; let af: f64 = apv; scalar_dot += uf * af;
                }
                // Interior 16-wide AVX-512 loop: x in [1, nx - 17]
                var x: i64 = 1;
                while x + 16 <= nx - 1 {
                    let ic = row + x; let od = d_row + x;
                    acc16 = matvec_row16(
                        ap_slab[od..od + 16],
                        p_all[ic..ic + 16], p_all[ic - 1..ic + 15], p_all[ic + 1..ic + 17],
                        p_all[r_ym + x..r_ym + x + 16], p_all[r_yp + x..r_yp + x + 16],
                        p_all[r_zm + x..r_zm + x + 16], p_all[r_zp + x..r_zp + x + 16],
                        a_all[ic..ic + 16], a_all[ic - 1..ic + 15], a_all[ic + 1..ic + 17],
                        a_all[r_ym + x..r_ym + x + 16], a_all[r_yp + x..r_yp + x + 16],
                        a_all[r_zm + x..r_zm + x + 16], a_all[r_zp + x..r_zp + x + 16],
                        acc16,
                    );
                    x += 16;
                }
                // Tail x in [x, nx - 1]
                while x < nx {
                    let ic = row + x;
                    let u = p_all[ic]; let a0 = a_all[ic];
                    let fl = cg_div_flux(0.5 * (a0 + a_all[ic - 1]), p_all[ic - 1], u);
                    let fr = if x + 1 < nx { cg_div_flux(0.5 * (a0 + a_all[ic + 1]), p_all[ic + 1], u) } else { cg_div_flux(a0, 0.0, u) };
                    let fym = cg_div_flux(0.5 * (a0 + a_all[r_ym + x]), p_all[r_ym + x], u);
                    let fyp = cg_div_flux(0.5 * (a0 + a_all[r_yp + x]), p_all[r_yp + x], u);
                    let fzm = cg_div_flux(0.5 * (a0 + a_all[r_zm + x]), p_all[r_zm + x], u);
                    let fzp = cg_div_flux(0.5 * (a0 + a_all[r_zp + x]), p_all[r_zp + x], u);
                    let apv = -((fl + fr) + (fym + fyp) + (fzm + fzp));
                    ap_slab[d_row + x] = apv;
                    let uf: f64 = u; let af: f64 = apv; scalar_dot += uf * af;
                    x += 1;
                }
            } else {
                // Domain boundary faces (Dirichlet u = 0 outside domain)
                for x in 0..nx {
                    let ic = row + x;
                    let u = p_all[ic]; let a0 = a_all[ic];
                    let fl = if x > 0 { cg_div_flux(0.5 * (a0 + a_all[ic - 1]), p_all[ic - 1], u) } else { cg_div_flux(a0, 0.0, u) };
                    let fr = if x + 1 < nx { cg_div_flux(0.5 * (a0 + a_all[ic + 1]), p_all[ic + 1], u) } else { cg_div_flux(a0, 0.0, u) };
                    let fym = if has_ym { cg_div_flux(0.5 * (a0 + a_all[r_ym + x]), p_all[r_ym + x], u) } else { cg_div_flux(a0, 0.0, u) };
                    let fyp = if has_yp { cg_div_flux(0.5 * (a0 + a_all[r_yp + x]), p_all[r_yp + x], u) } else { cg_div_flux(a0, 0.0, u) };
                    let fzm = if has_zm { cg_div_flux(0.5 * (a0 + a_all[r_zm + x]), p_all[r_zm + x], u) } else { cg_div_flux(a0, 0.0, u) };
                    let fzp = if has_zp { cg_div_flux(0.5 * (a0 + a_all[r_zp + x]), p_all[r_zp + x], u) } else { cg_div_flux(a0, 0.0, u) };
                    let apv = -((fl + fr) + (fym + fyp) + (fzm + fzp));
                    ap_slab[d_row + x] = apv;
                    let uf: f64 = u; let af: f64 = apv; scalar_dot += uf * af;
                }
            }
        }
    }
    for l in 0..16 {
        let vf: f64 = acc16[l];
        scalar_dot += vf;
    }
    dot_out[wid] = scalar_dot;
}

// Fused Pass 2: u += alpha*p, r -= alpha*Ap, z = inv_diag*r, rz_new = dot(r, z) in one AVX-512 sweep!
checkfree inline fn fused_update_slab(
    u_ch: distinct f32[:], r_ch: distinct f32[:], z_ch: distinct f32[:],
    p_ch: const f32[:], ap_ch: const f32[:], invd_ch: const f32[:],
    alpha: f32,
) -> f64 {
    let n = u_ch.len;
    if n <= 0 || r_ch.len < n || z_ch.len < n || p_ch.len < n || ap_ch.len < n || invd_ch.len < n { return 0.0; }
    let a16: f32[16] = [alpha; 16];
    let ma16: f32[16] = [-alpha; 16];
    var rz16: f32[16] = [0.0; 16];
    var i: i64 = 0;
    while i >= 0 && i + 16 <= n {
        let e = i + 16;
        if i <= e && e <= n {
            let su = u_ch[i..e]; let sr = r_ch[i..e]; let sz = z_ch[i..e];
            let sp = p_ch[i..e]; let sap = ap_ch[i..e]; let sid = invd_ch[i..e];
            if su.len >= 16 && sr.len >= 16 && sz.len >= 16 && sp.len >= 16 && sap.len >= 16 && sid.len >= 16 {
                var uv16: f32[16] = [0.0; 16]; var p16: f32[16] = [0.0; 16];
                var r16: f32[16] = [0.0; 16]; var ap16: f32[16] = [0.0; 16];
                simd for l in 16 {
                    uv16[l] = su[l]; p16[l] = sp[l];
                    r16[l] = sr[l]; ap16[l] = sap[l];
                }
                let un = cg_axpy16(uv16, a16, p16);
                let rn = cg_axpy16(r16, ma16, ap16);
                simd for l in 16 {
                    su[l] = un[l];
                    let rv = rn[l];
                    sr[l] = rv;
                    let zv = cg_jacobi_precond(rv, sid[l]);
                    sz[l] = zv;
                    rz16[l] = rz16[l] + rv * zv;
                }
            }
        }
        i += 16;
    }
    var tot: f64 = 0.0;
    for l in 0..16 { let v: f64 = rz16[l]; tot += v; }
    while i >= 0 && i < n {
        u_ch[i] = cg_axpy(u_ch[i], alpha, p_ch[i]);
        let rv = cg_axpy(r_ch[i], -alpha, ap_ch[i]);
        r_ch[i] = rv;
        let zv = cg_jacobi_precond(rv, invd_ch[i]);
        z_ch[i] = zv;
        let rf: f64 = rv; let zf: f64 = zv; tot += rf * zf;
        i += 1;
    }
    tot
}

// Pass 3: p = z + beta * p in 16-wide AVX-512.
checkfree inline fn update_p_slab(p_ch: distinct f32[:], z_ch: const f32[:], beta: f32) {
    let n = p_ch.len;
    if n <= 0 || z_ch.len < n { return; }
    let b16: f32[16] = [beta; 16];
    var i: i64 = 0;
    while i >= 0 && i + 16 <= n {
        let e = i + 16;
        if i <= e && e <= n {
            let sp = p_ch[i..e]; let sz = z_ch[i..e];
            if sp.len >= 16 && sz.len >= 16 {
                var p16: f32[16] = [0.0; 16]; var z16: f32[16] = [0.0; 16];
                simd for l in 16 { p16[l] = sp[l]; z16[l] = sz[l]; }
                let pn = cg_axpy16(z16, b16, p16);
                simd for l in 16 { sp[l] = pn[l]; }
            }
        }
        i += 16;
    }
    while i >= 0 && i < n {
        p_ch[i] = cg_axpy(z_ch[i], beta, p_ch[i]);
        i += 1;
    }
}

fn solve_pcg(
    u: distinct f32[:], r: distinct f32[:], z: distinct f32[:],
    p: distinct f32[:], ap: distinct f32[:],
    rhs: const f32[:], a_coeff: const f32[:], inv_diag: const f32[:],
    dot_buf: distinct f64[:],
    nx: i64, ny: i64, nz: i64, n_workers: i64, n_iters: i64,
) {
    let total = nx * ny * nz;
    let z_per_w = nz / n_workers;

    // Initialize u = 0, r = rhs, z = inv_diag * r, p = z, rz = dot(r, z)
    var rz_old: f64 = 0.0;
    for i in 0..total {
        u[i] = 0.0;
        let rv = rhs[i];
        r[i] = rv;
        let zv = cg_jacobi_precond(rv, inv_diag[i]);
        z[i] = zv;
        p[i] = zv;
        let rf: f64 = rv; let zf: f64 = zv;
        rz_old += rf * zf;
    }

    for _ in 0..n_iters {
        // Pass 1: Ap = A * p and pAp = dot(p, Ap)
        if n_workers == 1 {
            matvec_dot_slab(ap, p, a_coeff, nx, ny, nz, 0, nz, dot_buf, 0);
        } else {
            par for w in 0..n_workers {
                let apc = ap.chunk(w, n_workers);
                let db = dot_buf.chunk(w, n_workers);
                matvec_dot_slab(apc, p, a_coeff, nx, ny, nz, w * z_per_w, z_per_w, db, 0);
            }
        }
        var p_ap: f64 = 0.0;
        for w in 0..n_workers { p_ap += dot_buf[w]; }
        if p_ap < 1.0e-12 { break; }
        let alpha: f32 = if p_ap >= 0.0009765625 && p_ap <= 65536.0 && rz_old >= 0.0 && rz_old <= 8192.0 {
            cg_alpha_safe(rz_old as f32, p_ap as f32)
        } else {
            (rz_old / p_ap) as f32
        };

        // Pass 2: fused u += alpha*p, r -= alpha*Ap, z = inv_diag*r, rz_new = dot(r, z)
        if n_workers == 1 {
            dot_buf[0] = fused_update_slab(u, r, z, p, ap, inv_diag, alpha);
        } else {
            par for w in 0..n_workers {
                let uc = u.chunk(w, n_workers); let rc = r.chunk(w, n_workers);
                let zc = z.chunk(w, n_workers); let pc = p.chunk(w, n_workers);
                let apc = ap.chunk(w, n_workers); let idc = inv_diag.chunk(w, n_workers);
                let db = dot_buf.chunk(w, n_workers);
                db[0] = fused_update_slab(uc, rc, zc, pc, apc, idc, alpha);
            }
        }
        var rz_new: f64 = 0.0;
        for w in 0..n_workers { rz_new += dot_buf[w]; }
        if rz_old < 1.0e-12 { break; }
        let beta: f32 = if rz_old >= 0.0009765625 && rz_old <= 65536.0 && rz_new >= 0.0 && rz_new <= 8192.0 {
            cg_beta_safe(rz_new as f32, rz_old as f32)
        } else {
            (rz_new / rz_old) as f32
        };
        rz_old = rz_new;

        // Pass 3: p = z + beta * p
        if n_workers == 1 {
            update_p_slab(p, z, beta);
        } else {
            par for w in 0..n_workers {
                let pc = p.chunk(w, n_workers);
                let zc = z.chunk(w, n_workers);
                update_p_slab(pc, zc, beta);
            }
        }
    }
}

fn main() {
    var is_bench = false;
    let argv = args();
    for i in 1..argv.len {
        if argv[i] == "--bench" { is_bench = true; }
    }
    if !verify_kernels() {
        print("kernel verification failed\n");
        return;
    }

    let nx: i64 = if is_bench { 128 } else { 32 };
    let ny: i64 = if is_bench { 128 } else { 32 };
    let nz: i64 = if is_bench { 64 } else { 32 };
    let total = nx * ny * nz;
    let n_iters: i64 = if is_bench { 64 } else { 32 };
    let n_workers = detect_workers(nz);

    var a_coeff: f32[>..] = []; a_coeff.resize(total, 1.0);
    var inv_diag: f32[>..] = []; inv_diag.resize(total, 0.0);
    var u_ex: f32[>..] = []; u_ex.resize(total, 0.0);
    var rhs: f32[>..] = []; rhs.resize(total, 0.0);
    var u: f32[>..] = []; u.resize(total, 0.0);
    var r: f32[>..] = []; r.resize(total, 0.0);
    var z: f32[>..] = []; z.resize(total, 0.0);
    var p: f32[>..] = []; p.resize(total, 0.0);
    var ap: f32[>..] = []; ap.resize(total, 0.0);
    var dot_buf: f64[>..] = []; dot_buf.resize(n_workers, 0.0);

    let pi: f64 = 3.14159265358979323846;
    let nxf: f64 = nx; let nyf: f64 = ny; let nzf: f64 = nz;
    let plane = nx * ny;
    for zv in 0..nz {
        let zf: f64 = zv;
        let sz = sin(pi * (zf + 1.0) / (nzf + 1.0));
        let cz = cos(2.0 * pi * zf / nzf);
        for yv in 0..ny {
            let yf: f64 = yv;
            let sy = sin(pi * (yf + 1.0) / (nyf + 1.0));
            let cy = cos(2.0 * pi * yf / nyf);
            for xv in 0..nx {
                let xf: f64 = xv;
                let idx = zv * plane + yv * nx + xv;
                let raw_a = (1.5 + 1.2 * sin(2.0 * pi * xf / nxf) * cy + 0.8 * cz) as f32;
                a_coeff[idx] = cg_coeff_clamp(raw_a);
                let sx = sin(pi * (xf + 1.0) / (nxf + 1.0));
                u_ex[idx] = (sx * sy * sz) as f32;
            }
        }
    }

    // Compute exact discrete RHS = A * u_ex and exact inverse diagonal D^{-1}.
    for zv in 0..nz {
        for yv in 0..ny {
            for xv in 0..nx {
                let idx = zv * plane + yv * nx + xv;
                let a0 = a_coeff[idx];
                let al = if xv > 0 { 0.5 * (a0 + a_coeff[idx - 1]) } else { a0 };
                let ar = if xv + 1 < nx { 0.5 * (a0 + a_coeff[idx + 1]) } else { a0 };
                let aym = if yv > 0 { 0.5 * (a0 + a_coeff[idx - nx]) } else { a0 };
                let ayp = if yv + 1 < ny { 0.5 * (a0 + a_coeff[idx + nx]) } else { a0 };
                let azm = if zv > 0 { 0.5 * (a0 + a_coeff[idx - plane]) } else { a0 };
                let azp = if zv + 1 < nz { 0.5 * (a0 + a_coeff[idx + plane]) } else { a0 };
                inv_diag[idx] = 1.0 / ((al + ar) + (aym + ayp) + (azm + azp));
            }
        }
    }
    matvec_dot_slab(rhs, u_ex, a_coeff, nx, ny, nz, 0, nz, dot_buf, 0);

    var rhs_sq: f64 = 0.0;
    for i in 0..total { let s: f64 = cg_res_sq(rhs[i]); rhs_sq += s; }
    let rhs_norm = sqrt(rhs_sq);

    // Warmup
    solve_pcg(u, r, z, p, ap, rhs, a_coeff, inv_diag, dot_buf, nx, ny, nz, n_workers, n_iters);

    let n_reps: i64 = if is_bench { 4 } else { 1 };
    let t0 = clock_ns();
    for _ in 0..n_reps {
        solve_pcg(u, r, z, p, ap, rhs, a_coeff, inv_diag, dot_buf, nx, ny, nz, n_workers, n_iters);
    }
    let dt_ns = clock_ns() - t0;
    let dt_s = (dt_ns as f64) * 1.0e-9;

    var res_sq: f64 = 0.0;
    var u_sum: f64 = 0.0;
    for i in 0..total {
        let s: f64 = cg_res_sq(r[i]);
        res_sq += s;
        let uv: f64 = u[i];
        u_sum += uv;
    }
    let rel_res = sqrt(res_sq) / rhs_norm;
    // Equivalent sparse matrix nonzeros processed per second: 7 * N * n_iters * n_reps
    let tot_f: f64 = total;
    let it_f: f64 = n_iters;
    let reps_f: f64 = n_reps;
    let g_nnz = (reps_f * it_f * 7.0 * tot_f / dt_s) * 1.0e-9;

    if is_bench {
        print("BENCH var_poisson_cg throughput=", g_nnz, " unit=G_eff-nnz/s workers=", n_workers,
              " u_sum=", u_sum, " rel_res=", rel_res, "\n");
    } else {
        print("var_poisson_cg: ", nx, "x", ny, "x", nz, " iters=", n_iters, " workers=", n_workers,
              " g_nnz=", g_nnz, " u_sum=", u_sum, " rel_res=", rel_res, "\n");
    }
}
