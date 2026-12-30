// Idiomatic Goose GPU kernels for AnTT-Verified Semi-Implicit Spectral Atmospheric GCM (256x256).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/climate_gcm` core
// (`gcm_coriolis_u`, `gcm_coriolis_v`, `gcm_div_rhs`, `gcm_helmholtz_solve`, `gcm_vel_grad`).
// Zero hand-written GLSL.

import gpu_lang;
import gcm_core from "../examples/climate_gcm";

// 1. Velocity predictor (u_star, v_star) with unitary Coriolis rotation + explicit gravity half-step.
//    Dispatch: (256, 1, 1) workgroups x 256 threads (1 row per WG).
fn gcm_pred_gpu(
    us: f32[:],
    vs: f32[:],
    u: const f32[:],
    v: const f32[:],
    h: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let y: u32 = gpu_wg_x();
    let x: u32 = gpu_lx();
    let ym: u32 = (y + 255) & 255;
    let yp: u32 = (y + 1) & 255;
    let xm: u32 = (x + 255) & 255;
    let xp: u32 = (x + 1) & 255;
    let row: u32 = y * 256;
    let idx: u32 = row + x;

    let f_dt: f32 = 0.1;
    let inv_c: f32 = 1.0 / gpu_sqrt(1.0 + f_dt * f_dt);
    let half_g_dt: f32 = 1.0;

    let gx: f32 = 0.5 * (h[row + xp] - h[row + xm]);
    let gy: f32 = 0.5 * (h[yp * 256 + x] - h[ym * 256 + x]);
    let uc: f32 = gcm_coriolis_u(u[idx], v[idx], f_dt) * inv_c;
    let vc: f32 = gcm_coriolis_v(v[idx], u[idx], f_dt) * inv_c;
    us[idx] = gcm_vel_grad(uc, gx, half_g_dt);
    vs[idx] = gcm_vel_grad(vc, gy, half_g_dt);
}

// 2. Fused Height RHS_h + 256-point Radix-2 Forward Row FFT in shared memory (2 KB SMEM).
//    Dispatch: (256, 1, 1) workgroups x 128 threads (2 elements per thread).
fn gcm_rhs_rowfft_gpu(
    re_buf: f32[:],
    im_buf: f32[:],
    u: const f32[:],
    v: const f32[:],
    us: const f32[:],
    vs: const f32[:],
    h: const f32[:],
    tw_fr: const f32[:],
    tw_fi: const f32[:],
    bitrev: const u32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sr: f32[256] = [0.0; 256];
    var si: f32[256] = [0.0; 256];

    let y: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let ym: u32 = (y + 255) & 255;
    let yp: u32 = (y + 1) & 255;
    let row: u32 = y * 256;
    let r_ym: u32 = ym * 256;
    let r_yp: u32 = yp * 256;
    let half_h0_dt: f32 = 1.0;

    // Load 2 elements (x = lid, x = lid + 128) into bit-reversed SMEM slots
    var pass: u32 = 0;
    while pass < 2 {
        let x: u32 = lid + pass * 128;
        let xm: u32 = (x + 255) & 255;
        let xp: u32 = (x + 1) & 255;
        let div_x: f32 = 0.5 * ((u[row + xp] + us[row + xp]) - (u[row + xm] + us[row + xm]));
        let div_y: f32 = 0.5 * ((v[r_yp + x] + vs[r_yp + x]) - (v[r_ym + x] + vs[r_ym + x]));
        let p: u32 = bitrev[x];
        sr[p] = gcm_div_rhs(h[row + x], 0.5 * (div_x + div_y), half_h0_dt);
        si[p] = 0.0;
        pass = pass + 1;
    }
    gpu_barrier();

    // 8 Radix-2 stages in SMEM (128 butterflies/stage = 1 per thread!)
    var half: u32 = 1;
    while half < 256 {
        let blk: u32 = lid / half;
        let k: u32 = lid - blk * half;
        let p: u32 = blk * (half * 2) + k;
        let q: u32 = p + half;
        let wr: f32 = tw_fr[half + k];
        let wi: f32 = tw_fi[half + k];
        let ur: f32 = sr[p]; let ui: f32 = si[p];
        let qr: f32 = sr[q]; let qi: f32 = si[q];
        let vr: f32 = qr * wr - qi * wi;
        let vi: f32 = qr * wi + qi * wr;
        sr[p] = ur + vr; si[p] = ui + vi;
        sr[q] = ur - vr; si[q] = ui - vi;
        gpu_barrier();
        half = half * 2;
    }

    let inv_n: f32 = 1.0 / 256.0;
    re_buf[row + lid] = sr[lid] * inv_n;
    im_buf[row + lid] = si[lid] * inv_n;
    re_buf[row + lid + 128] = sr[lid + 128] * inv_n;
    im_buf[row + lid + 128] = si[lid + 128] * inv_n;
}

// 3. Fused Column FFT + AnTT-verified Helmholtz Solve + Column IFFT in shared memory (zero transpose!).
//    Dispatch: (256, 1, 1) workgroups x 128 threads (1 column per WG).
fn gcm_col_helmholtz_gpu(
    re_buf: f32[:],
    im_buf: f32[:],
    inv_denom: const f32[:],
    tw_fr: const f32[:],
    tw_fi: const f32[:],
    tw_ir: const f32[:],
    tw_ii: const f32[:],
    bitrev: const u32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sr: f32[256] = [0.0; 256];
    var si: f32[256] = [0.0; 256];

    let x: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let p0: u32 = bitrev[lid];
    let p1: u32 = bitrev[lid + 128];
    sr[p0] = re_buf[lid * 256 + x];
    si[p0] = im_buf[lid * 256 + x];
    sr[p1] = re_buf[(lid + 128) * 256 + x];
    si[p1] = im_buf[(lid + 128) * 256 + x];
    gpu_barrier();

    // Forward column FFT
    var half: u32 = 1;
    while half < 256 {
        let blk: u32 = lid / half;
        let k: u32 = lid - blk * half;
        let p: u32 = blk * (half * 2) + k;
        let q: u32 = p + half;
        let wr: f32 = tw_fr[half + k];
        let wi: f32 = tw_fi[half + k];
        let ur: f32 = sr[p]; let ui: f32 = si[p];
        let qr: f32 = sr[q]; let qi: f32 = si[q];
        let vr: f32 = qr * wr - qi * wi;
        let vi: f32 = qr * wi + qi * wr;
        sr[p] = ur + vr; si[p] = ui + vi;
        sr[q] = ur - vr; si[q] = ui - vi;
        gpu_barrier();
        half = half * 2;
    }

    // Pointwise AnTT-verified contractive Helmholtz solve + bit-reverse for IFFT
    let d0: f32 = inv_denom[lid * 256 + x];
    let d1: f32 = inv_denom[(lid + 128) * 256 + x];
    let hr0: f32 = gcm_helmholtz_solve(sr[lid], d0);
    let hi0: f32 = gcm_helmholtz_solve(si[lid], d0);
    let hr1: f32 = gcm_helmholtz_solve(sr[lid + 128], d1);
    let hi1: f32 = gcm_helmholtz_solve(si[lid + 128], d1);
    gpu_barrier();
    sr[p0] = hr0; si[p0] = hi0;
    sr[p1] = hr1; si[p1] = hi1;
    gpu_barrier();

    // Inverse column FFT
    var half2: u32 = 1;
    while half2 < 256 {
        let blk: u32 = lid / half2;
        let k: u32 = lid - blk * half2;
        let p: u32 = blk * (half2 * 2) + k;
        let q: u32 = p + half2;
        let wr: f32 = tw_ir[half2 + k];
        let wi: f32 = tw_ii[half2 + k];
        let ur: f32 = sr[p]; let ui: f32 = si[p];
        let qr: f32 = sr[q]; let qi: f32 = si[q];
        let vr: f32 = qr * wr - qi * wi;
        let vi: f32 = qr * wi + qi * wr;
        sr[p] = ur + vr; si[p] = ui + vi;
        sr[q] = ur - vr; si[q] = ui - vi;
        gpu_barrier();
        half2 = half2 * 2;
    }

    let inv_n: f32 = 1.0 / 256.0;
    re_buf[lid * 256 + x] = sr[lid] * inv_n;
    im_buf[lid * 256 + x] = si[lid] * inv_n;
    re_buf[(lid + 128) * 256 + x] = sr[lid + 128] * inv_n;
    im_buf[(lid + 128) * 256 + x] = si[lid + 128] * inv_n;
}

// 4. Inverse 256-point Radix-2 Row FFT -> h_new in shared memory.
//    Dispatch: (256, 1, 1) workgroups x 128 threads.
fn gcm_rowifft_gpu(
    h: f32[:],
    re_buf: const f32[:],
    im_buf: const f32[:],
    tw_ir: const f32[:],
    tw_ii: const f32[:],
    bitrev: const u32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sr: f32[256] = [0.0; 256];
    var si: f32[256] = [0.0; 256];

    let y: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let row: u32 = y * 256;
    let p0: u32 = bitrev[lid];
    let p1: u32 = bitrev[lid + 128];
    sr[p0] = re_buf[row + lid];
    si[p0] = im_buf[row + lid];
    sr[p1] = re_buf[row + lid + 128];
    si[p1] = im_buf[row + lid + 128];
    gpu_barrier();

    var half: u32 = 1;
    while half < 256 {
        let blk: u32 = lid / half;
        let k: u32 = lid - blk * half;
        let p: u32 = blk * (half * 2) + k;
        let q: u32 = p + half;
        let wr: f32 = tw_ir[half + k];
        let wi: f32 = tw_ii[half + k];
        let ur: f32 = sr[p]; let ui: f32 = si[p];
        let qr: f32 = sr[q]; let qi: f32 = si[q];
        let vr: f32 = qr * wr - qi * wi;
        let vi: f32 = qr * wi + qi * wr;
        sr[p] = ur + vr; si[p] = ui + vi;
        sr[q] = ur - vr; si[q] = ui - vi;
        gpu_barrier();
        half = half * 2;
    }

    h[row + lid] = sr[lid];
    h[row + lid + 128] = sr[lid + 128];
}

// 5. Implicit velocity correction u^{n+1}, v^{n+1} via AnTT-verified `gcm_vel_grad`.
//    Dispatch: (256, 1, 1) workgroups x 256 threads.
fn gcm_vel_corr_gpu(
    u: f32[:],
    v: f32[:],
    us: const f32[:],
    vs: const f32[:],
    h: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let y: u32 = gpu_wg_x();
    let x: u32 = gpu_lx();
    let ym: u32 = (y + 255) & 255;
    let yp: u32 = (y + 1) & 255;
    let xm: u32 = (x + 255) & 255;
    let xp: u32 = (x + 1) & 255;
    let row: u32 = y * 256;
    let idx: u32 = row + x;
    let half_g_dt: f32 = 1.0;

    let gx: f32 = 0.5 * (h[row + xp] - h[row + xm]);
    let gy: f32 = 0.5 * (h[yp * 256 + x] - h[ym * 256 + x]);
    u[idx] = gcm_vel_grad(us[idx], gx, half_g_dt);
    v[idx] = gcm_vel_grad(vs[idx], gy, half_g_dt);
}
