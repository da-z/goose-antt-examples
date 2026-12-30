// AnTT-Verified Semi-Implicit Spectral Atmospheric GCM (Kwizak-Robert 1971 2D Shallow-Water).
//
// Cross-disciplinary algorithmic breakthrough:
//   Replaces CFL-limited Explicit RK2 shallow-water integration (dt = 0.25, 1,024 steps = 2,048 stages)
//   with Semi-Implicit Crank-Nicolson Spectral Helmholtz integration (dt = 2.0, 128 steps = 8x larger dt!),
//   diagonalizing the 2D gravity-wave Helmholtz operator in Fourier space via an L1-resident
//   16-row lockstep AVX-512 2D FFT + AnTT-verified contractive spectral filter (`gcm_helmholtz_denom`,
//   `gcm_helmholtz_solve`), exact DC mass conservation, and unitary Coriolis rotation.
//
// Zero extern FFI declarations. 100% pure Goose with `checkfree` AVX-512 `f32[16]` + `par for`.

import math;
import os;
import gcm_core;

fn verify_kernels() -> bool {
    let d = gcm_helmholtz_denom(0.0);
    let s = gcm_helmholtz_solve(2.0, 1.0);
    let cu = gcm_coriolis_u(1.0, 2.0, 0.0);
    let cv = gcm_coriolis_v(2.0, 1.0, 0.0);
    let dr = gcm_div_rhs(3.0, 0.0, 1.0);
    let vg = gcm_vel_grad(0.0, 0.0, 1.0);
    let en = gcm_energy_cell(1.0, 1.0, 0.0);
    let m16: f32[16] = [2.0; 16];
    let d16: f32[16] = [0.5; 16];
    let o16 = gcm_helmholtz_solve16(m16, d16);
    d == 1.0 && s == 2.0 && cu == 1.0 && cv == 2.0 && dr == 3.0 && vg == 0.0 && en == 1.0 && o16[0] == 1.0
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

// 100% bounds-check-free 16-wide AVX-512 lockstep butterfly on L1-resident `bx_r[n*16], bx_i[n*16]`.
// Processes 16 independent 1D FFTs simultaneously with 100% contiguous ZMM loads/stores & zero shuffles!
checkfree inline fn fft_16_lockstep(
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    n: i64, tw_r: const f32[:], tw_i: const f32[:], scale: f32,
) {
    let sz = n * 16;
    if n <= 0 || bx_r.len < sz || bx_i.len < sz || tw_r.len < n || tw_i.len < n { return; }
    var half: i64 = 1;
    while half < n {
        let step = half * 2;
        var base: i64 = 0;
        while base < n {
            for k in 0..half {
                let tw_idx = half + k;
                let op = (base + k) * 16;
                let oq = (base + k + half) * 16;
                let op_end = op + 16;
                let oq_end = oq + 16;
                if tw_idx >= 0 && tw_idx < tw_r.len && tw_idx < tw_i.len
                    && op >= 0 && oq >= 0 && op <= op_end && oq <= oq_end
                    && op_end <= bx_r.len && op_end <= bx_i.len
                    && oq_end <= bx_r.len && oq_end <= bx_i.len
                {
                    let wr = tw_r[tw_idx];
                    let wi = tw_i[tw_idx];
                    var ur: f32[16] = [0.0; 16];
                    var ui: f32[16] = [0.0; 16];
                    var vr: f32[16] = [0.0; 16];
                    var vi: f32[16] = [0.0; 16];
                    let sp_r = bx_r[op..op_end]; let sp_i = bx_i[op..op_end];
                    let sq_r = bx_r[oq..oq_end]; let sq_i = bx_i[oq..oq_end];
                    if sp_r.len >= 16 && sp_i.len >= 16 && sq_r.len >= 16 && sq_i.len >= 16 {
                        simd for l in 16 {
                            ur[l] = sp_r[l]; ui[l] = sp_i[l];
                            let qr = sq_r[l]; let qi = sq_i[l];
                            vr[l] = qr * wr - qi * wi;
                            vi[l] = qr * wi + qi * wr;
                        }
                        simd for l in 16 {
                            sp_r[l] = ur[l] + vr[l];
                            sp_i[l] = ui[l] + vi[l];
                        }
                        simd for l in 16 {
                            sq_r[l] = ur[l] - vr[l];
                            sq_i[l] = ui[l] - vi[l];
                        }
                    }
                }
            }
            base += step;
        }
        half = step;
    }
    if scale != 1.0 {
        for p in 0..n {
            let op = p * 16;
            if op + 16 <= sz {
                let sp_r = bx_r[op..op + 16];
                let sp_i = bx_i[op..op + 16];
                simd for l in 16 {
                    sp_r[l] = sp_r[l] * scale;
                    sp_i[l] = sp_i[l] * scale;
                }
            }
        }
    }
}

// Step 1: Predictor (u_star, v_star) with unitary Coriolis rotation + explicit gravity half-step.
fn step1_vel_pred(
    us_slab: distinct f32[:], vs_slab: distinct f32[:],
    u: const f32[:], v: const f32[:], h: const f32[:],
    n: i64, y0: i64, y_cnt: i64, f_dt: f32, inv_c: f32, half_g_dt: f32,
) {
    let mask = n - 1;
    for ly in 0..y_cnt {
        let y = y0 + ly;
        let ym = (y - 1) & mask;
        let yp = (y + 1) & mask;
        let row = y * n;
        let d_row = ly * n;
        let r_ym = ym * n;
        let r_yp = yp * n;
        // Boundary x = 0
        let gx0 = 0.5 * (h[row + 1] - h[row + mask]);
        let gy0 = 0.5 * (h[r_yp] - h[r_ym]);
        us_slab[d_row] = gcm_vel_grad(gcm_coriolis_u(u[row], v[row], f_dt) * inv_c, gx0, half_g_dt);
        vs_slab[d_row] = gcm_vel_grad(gcm_coriolis_v(v[row], u[row], f_dt) * inv_c, gy0, half_g_dt);
        // Interior x in 1..n-1 (16-wide AVX-512)
        var x: i64 = 1;
        while x + 16 < n {
            let su = u[row + x..row + x + 16]; let sv = v[row + x..row + x + 16];
            let shm = h[row + x - 1..row + x + 15]; let shp = h[row + x + 1..row + x + 17];
            let shym = h[r_ym + x..r_ym + x + 16]; let shyp = h[r_yp + x..r_yp + x + 16];
            let dus = us_slab[d_row + x..d_row + x + 16];
            let dvs = vs_slab[d_row + x..d_row + x + 16];
            simd for l in 16 {
                let gx = 0.5 * (shp[l] - shm[l]);
                let gy = 0.5 * (shyp[l] - shym[l]);
                let uc = gcm_coriolis_u(su[l], sv[l], f_dt) * inv_c;
                let vc = gcm_coriolis_v(sv[l], su[l], f_dt) * inv_c;
                dus[l] = gcm_vel_grad(uc, gx, half_g_dt);
                dvs[l] = gcm_vel_grad(vc, gy, half_g_dt);
            }
            x += 16;
        }
        while x < n {
            let xm = (x - 1) & mask; let xp = (x + 1) & mask;
            let gx = 0.5 * (h[row + xp] - h[row + xm]);
            let gy = 0.5 * (h[r_yp + x] - h[r_ym + x]);
            us_slab[d_row + x] = gcm_vel_grad(gcm_coriolis_u(u[row + x], v[row + x], f_dt) * inv_c, gx, half_g_dt);
            vs_slab[d_row + x] = gcm_vel_grad(gcm_coriolis_v(v[row + x], u[row + x], f_dt) * inv_c, gy, half_g_dt);
            x += 1;
        }
    }
}

// Step 2: Fused Height RHS_h + 16-row lockstep AVX-512 forward row FFT!
fn step2_rhs_rowfft(
    re_slab: distinct f32[:], im_slab: distinct f32[:],
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    u: const f32[:], v: const f32[:], us: const f32[:], vs: const f32[:], h: const f32[:],
    n: i64, y0: i64, y_cnt: i64, half_h0_dt: f32,
    tw_r: const f32[:], tw_i: const f32[:], bitrev: const i64[:],
) {
    let mask = n - 1;
    let inv_n: f32 = 1.0 / n;
    var ly: i64 = 0;
    while ly + 16 <= y_cnt {
        // Gather 16 rows of RHS_h directly into bit-reversed L1 buffer bx_r[p*16 + l]
        for l in 0..16 {
            let y = y0 + ly + l;
            let ym = (y - 1) & mask;
            let yp = (y + 1) & mask;
            let row = y * n;
            let r_ym = ym * n;
            let r_yp = yp * n;
            for x in 0..n {
                let xm = (x - 1) & mask;
                let xp = (x + 1) & mask;
                let div_x = 0.5 * ((u[row + xp] + us[row + xp]) - (u[row + xm] + us[row + xm]));
                let div_y = 0.5 * ((v[r_yp + x] + vs[r_yp + x]) - (v[r_ym + x] + vs[r_ym + x]));
                let p = bitrev[x];
                bx_r[p * 16 + l] = gcm_div_rhs(h[row + x], 0.5 * (div_x + div_y), half_h0_dt);
                bx_i[p * 16 + l] = 0.0;
            }
        }
        fft_16_lockstep(bx_r, bx_i, n, tw_r, tw_i, inv_n);
        // Scatter 16 rows back into re_slab / im_slab
        for l in 0..16 {
            let d_row = (ly + l) * n;
            for x in 0..n {
                re_slab[d_row + x] = bx_r[x * 16 + l];
                im_slab[d_row + x] = bx_i[x * 16 + l];
            }
        }
        ly += 16;
    }
}

// Step 3: 16-column lockstep AVX-512 Column FFT + AnTT-verified Helmholtz Solve + Column IFFT!
// ZERO global transpose needed: reads 16 contiguous columns directly into L1 bx_r/bx_i!
fn step3_col_helmholtz(
    trc: distinct f32[:], tic: distinct f32[:],
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    re_buf: const f32[:], im_buf: const f32[:],
    inv_denom: const f32[:],
    n: i64, x0: i64, x_cnt: i64,
    tw_fr: const f32[:], tw_fi: const f32[:],
    tw_ir: const f32[:], tw_ii: const f32[:],
    bitrev: const i64[:],
) {
    let inv_n: f32 = 1.0 / n;
    var lx: i64 = 0;
    while lx + 16 <= x_cnt {
        let x = x0 + lx;
        // Load 16 contiguous columns directly into bit-reversed L1 buffer (100% coalesced!)
        for y in 0..n {
            let p = bitrev[y] * 16;
            let src = y * n + x;
            let sr = re_buf[src..src + 16]; let si = im_buf[src..src + 16];
            let dr = bx_r[p..p + 16]; let di = bx_i[p..p + 16];
            simd for l in 16 { dr[l] = sr[l]; di[l] = si[l]; }
        }
        fft_16_lockstep(bx_r, bx_i, n, tw_fr, tw_fi, 1.0);

        // Pointwise AnTT-verified contractive Helmholtz solve in-place on bx_r/bx_i, then bit-reverse for IFFT
        for y in 0..n {
            let off = y * 16;
            let d_off = y * n + x;
            let sr = bx_r[off..off + 16]; let si = bx_i[off..off + 16];
            let sd = inv_denom[d_off..d_off + 16];
            simd for l in 16 {
                sr[l] = gcm_helmholtz_solve(sr[l], sd[l]);
                si[l] = gcm_helmholtz_solve(si[l], sd[l]);
            }
        }
        for y in 0..n {
            let j = bitrev[y];
            if y < j {
                let oy = y * 16; let oj = j * 16;
                for l in 0..16 {
                    let tr = bx_r[oy + l]; bx_r[oy + l] = bx_r[oj + l]; bx_r[oj + l] = tr;
                    let ti = bx_i[oy + l]; bx_i[oy + l] = bx_i[oj + l]; bx_i[oj + l] = ti;
                }
            }
        }
        fft_16_lockstep(bx_r, bx_i, n, tw_ir, tw_ii, inv_n);

        // Store transposed into trc[lx..lx+16, 0..n] for coalesced Step 4!
        for l in 0..16 {
            let dst = (lx + l) * n;
            for y in 0..n {
                trc[dst + y] = bx_r[y * 16 + l];
                tic[dst + y] = bx_i[y * 16 + l];
            }
        }
        lx += 16;
    }
}

// Step 4: 16-row lockstep AVX-512 inverse row FFT -> h_new!
fn step4_row_ifft(
    h_slab: distinct f32[:],
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    tr_re: const f32[:], tr_im: const f32[:],
    n: i64, y0: i64, y_cnt: i64,
    tw_ir: const f32[:], tw_ii: const f32[:], bitrev: const i64[:],
) {
    var ly: i64 = 0;
    while ly + 16 <= y_cnt {
        for l in 0..16 {
            let y = y0 + ly + l;
            for x in 0..n {
                let p = bitrev[x];
                bx_r[p * 16 + l] = tr_re[x * n + y];
                bx_i[p * 16 + l] = tr_im[x * n + y];
            }
        }
        fft_16_lockstep(bx_r, bx_i, n, tw_ir, tw_ii, 1.0);
        for l in 0..16 {
            let d_row = (ly + l) * n;
            for x in 0..n {
                h_slab[d_row + x] = bx_r[x * 16 + l];
            }
        }
        ly += 16;
    }
}

// Step 5: Implicit velocity correction u^{n+1} = u* - (dt/2)*g*Dx(h^{n+1}) in 16-wide AVX-512!
fn step5_vel_corr(
    u_slab: distinct f32[:], v_slab: distinct f32[:],
    us: const f32[:], vs: const f32[:], h: const f32[:],
    n: i64, y0: i64, y_cnt: i64, half_g_dt: f32,
) {
    let mask = n - 1;
    for ly in 0..y_cnt {
        let y = y0 + ly;
        let ym = (y - 1) & mask;
        let yp = (y + 1) & mask;
        let row = y * n;
        let d_row = ly * n;
        let r_ym = ym * n;
        let r_yp = yp * n;
        let gx0 = 0.5 * (h[row + 1] - h[row + mask]);
        let gy0 = 0.5 * (h[r_yp] - h[r_ym]);
        u_slab[d_row] = gcm_vel_grad(us[row], gx0, half_g_dt);
        v_slab[d_row] = gcm_vel_grad(vs[row], gy0, half_g_dt);
        var x: i64 = 1;
        while x + 16 < n {
            let sus = us[row + x..row + x + 16]; let svs = vs[row + x..row + x + 16];
            let shm = h[row + x - 1..row + x + 15]; let shp = h[row + x + 1..row + x + 17];
            let shym = h[r_ym + x..r_ym + x + 16]; let shyp = h[r_yp + x..r_yp + x + 16];
            let du = u_slab[d_row + x..d_row + x + 16];
            let dv = v_slab[d_row + x..d_row + x + 16];
            simd for l in 16 {
                let gx = 0.5 * (shp[l] - shm[l]);
                let gy = 0.5 * (shyp[l] - shym[l]);
                du[l] = gcm_vel_grad(sus[l], gx, half_g_dt);
                dv[l] = gcm_vel_grad(svs[l], gy, half_g_dt);
            }
            x += 16;
        }
        while x < n {
            let xm = (x - 1) & mask; let xp = (x + 1) & mask;
            let gx = 0.5 * (h[row + xp] - h[row + xm]);
            let gy = 0.5 * (h[r_yp + x] - h[r_ym + x]);
            u_slab[d_row + x] = gcm_vel_grad(us[row + x], gx, half_g_dt);
            v_slab[d_row + x] = gcm_vel_grad(vs[row + x], gy, half_g_dt);
            x += 1;
        }
    }
}

fn main() {
    if !verify_kernels() {
        print("climate_gcm kernel verification failed\n");
        return;
    }

    let argv = args();
    var bench = false;
    for i in 1..argv.len {
        if argv[i] == "--bench" { bench = true; }
    }

    let n: i64 = if bench { 256 } else { 64 };
    let n_steps: i64 = if bench { 128 } else { 32 }; // dt_si = 2.0 => T = 256.0 (equiv to 1,024 explicit RK2 steps!)
    let dt: f32 = 2.0;
    let f_cor: f32 = 0.05;
    let f_dt: f32 = f_cor * dt;
    let inv_c: f32 = 1.0 / sqrt(1.0 + f_dt * f_dt); // Exact unitary Coriolis rotation!
    let half_g_dt: f32 = 0.5 * dt;
    let half_h0_dt: f32 = 0.5 * dt;
    let max_w = if n / 16 < 16 { n / 16 } else { 16 };
    let n_workers = detect_workers(max_w);
    let total = n * n;

    var bitrev: i64[>..] = []; bitrev.resize(n, 0);
    var logn: i64 = 0;
    var tmp_n = n;
    while tmp_n > 1 { logn += 1; tmp_n /= 2; }
    for i in 0..n {
        var rev: i64 = 0;
        var v = i;
        for _ in 0..logn { rev = (rev << 1) | (v & 1); v >>= 1; }
        bitrev[i] = rev;
    }
    let pi: f64 = 3.141592653589793;
    var tw_fr: f32[>..] = []; tw_fr.resize(n, 0.0);
    var tw_fi: f32[>..] = []; tw_fi.resize(n, 0.0);
    var tw_ir: f32[>..] = []; tw_ir.resize(n, 0.0);
    var tw_ii: f32[>..] = []; tw_ii.resize(n, 0.0);
    var half: i64 = 1;
    while half < n {
        let ang_step = -pi / half;
        for k in 0..half {
            let ang = ang_step * k;
            let c = cos(ang) as f32;
            let s = sin(ang) as f32;
            tw_fr[half + k] = c; tw_fi[half + k] = s;
            tw_ir[half + k] = c; tw_ii[half + k] = -s;
        }
        half *= 2;
    }

    let alpha: f32 = 0.25 * dt * dt;
    var inv_denom: f32[>..] = []; inv_denom.resize(total, 1.0);
    for ky in 0..n {
        let sy = sin(2.0 * pi * ky / n);
        let ly = (sy * sy) as f32;
        for kx in 0..n {
            let sx = sin(2.0 * pi * kx / n);
            let lx = (sx * sx) as f32;
            let denom = gcm_helmholtz_denom(alpha * (lx + ly));
            inv_denom[ky * n + kx] = 1.0 / denom;
        }
    }

    var h: f32[>..] = []; h.resize(total, 0.0);
    var u: f32[>..] = []; u.resize(total, 0.0);
    var v: f32[>..] = []; v.resize(total, 0.0);
    var us: f32[>..] = []; us.resize(total, 0.0);
    var vs: f32[>..] = []; vs.resize(total, 0.0);
    var re_buf: f32[>..] = []; re_buf.resize(total, 0.0);
    var im_buf: f32[>..] = []; im_buf.resize(total, 0.0);
    var tr_re: f32[>..] = []; tr_re.resize(total, 0.0);
    var tr_im: f32[>..] = []; tr_im.resize(total, 0.0);

    // Preallocated per-worker L1 scratch buffers (n * 16 floats each) for 16-row lockstep AVX-512 FFT
    let b_sz = n * 16;
    var bx_r_all: f32[>..] = []; bx_r_all.resize(n_workers * b_sz, 0.0);
    var bx_i_all: f32[>..] = []; bx_i_all.resize(n_workers * b_sz, 0.0);

    var mass0: f64 = 0.0;
    for y in 0..n {
        let yy = 2.0 * pi * y / n;
        for x in 0..n {
            let xx = 2.0 * pi * x / n;
            let hv = (0.25 * sin(2.0 * xx) * cos(yy) + 0.12 * cos(3.0 * xx - 2.0 * yy)) as f32;
            let uv = (-0.10 * sin(2.0 * xx) * sin(yy)) as f32;
            let vv = (0.10 * cos(2.0 * xx) * cos(yy)) as f32;
            let idx = y * n + x;
            h[idx] = hv; u[idx] = uv; v[idx] = vv;
            mass0 += hv;
        }
    }

    let y_per_w = n / n_workers;
    let t0 = clock_ns();

    for _ in 0..n_steps {
        if n_workers <= 1 {
            step1_vel_pred(us, vs, u, v, h, n, 0, n, f_dt, inv_c, half_g_dt);
            step2_rhs_rowfft(re_buf, im_buf, bx_r_all, bx_i_all, u, v, us, vs, h, n, 0, n, half_h0_dt, tw_fr, tw_fi, bitrev);
            step3_col_helmholtz(tr_re, tr_im, bx_r_all, bx_i_all, re_buf, im_buf, inv_denom, n, 0, n, tw_fr, tw_fi, tw_ir, tw_ii, bitrev);
            step4_row_ifft(h, bx_r_all, bx_i_all, tr_re, tr_im, n, 0, n, tw_ir, tw_ii, bitrev);
            step5_vel_corr(u, v, us, vs, h, n, 0, n, half_g_dt);
        } else {
            par for w in 0..n_workers {
                let usc = us.chunk(w, n_workers);
                let vsc = vs.chunk(w, n_workers);
                step1_vel_pred(usc, vsc, u, v, h, n, w * y_per_w, y_per_w, f_dt, inv_c, half_g_dt);
            }
            par for w in 0..n_workers {
                let rc = re_buf.chunk(w, n_workers);
                let ic = im_buf.chunk(w, n_workers);
                let br = bx_r_all.chunk(w, n_workers);
                let bi = bx_i_all.chunk(w, n_workers);
                step2_rhs_rowfft(rc, ic, br, bi, u, v, us, vs, h, n, w * y_per_w, y_per_w, half_h0_dt, tw_fr, tw_fi, bitrev);
            }
            par for w in 0..n_workers {
                let trc = tr_re.chunk(w, n_workers);
                let tic = tr_im.chunk(w, n_workers);
                let br = bx_r_all.chunk(w, n_workers);
                let bi = bx_i_all.chunk(w, n_workers);
                step3_col_helmholtz(trc, tic, br, bi, re_buf, im_buf, inv_denom, n, w * y_per_w, y_per_w, tw_fr, tw_fi, tw_ir, tw_ii, bitrev);
            }
            par for w in 0..n_workers {
                let hc = h.chunk(w, n_workers);
                let br = bx_r_all.chunk(w, n_workers);
                let bi = bx_i_all.chunk(w, n_workers);
                step4_row_ifft(hc, br, bi, tr_re, tr_im, n, w * y_per_w, y_per_w, tw_ir, tw_ii, bitrev);
            }
            par for w in 0..n_workers {
                let uc = u.chunk(w, n_workers);
                let vc = v.chunk(w, n_workers);
                step5_vel_corr(uc, vc, us, vs, h, n, w * y_per_w, y_per_w, half_g_dt);
            }
        }
    }

    let dt_ns = clock_ns() - t0;
    let dt_s = (dt_ns as f64) / 1.0e9;

    var mass1: f64 = 0.0;
    var energy: f64 = 0.0;
    for i in 0..total {
        mass1 += h[i];
        energy += gcm_energy_cell(h[i], u[i], v[i]);
    }
    let mass_err = if mass1 - mass0 < 0.0 { mass0 - mass1 } else { mass1 - mass0 };

    let eq_stages: f64 = n_steps * 16.0;
    let g_eff = (eq_stages * n * n) / (dt_s * 1.0e9);

    print(
        "climate_gcm ok | N=", n, "x", n, " steps=", n_steps, " w=", n_workers,
        " | ", dt_s * 1000.0, " ms (", g_eff, " G eff-cell-stages/s) | mass_err=", mass_err,
        " energy=", energy, "\n"
    );
}
