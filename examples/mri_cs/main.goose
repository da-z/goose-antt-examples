// Compressed Sensing MRI Reconstruction (FISTA + 2D Haar Wavelet + Total Variation).
//
// Reconstructs a 2D Shepp-Logan brain phantom from 4x undersampled variable-density
// Cartesian k-space measurements using Beck & Teboulle (2009) FISTA with:
//   - Radix-2 Cooley-Tukey 2D FFT / IFFT (split real/imag SoA for AVX-512 SIMD)
//   - AnTT-verified k-space data-consistency convex projection (`mri_dc_step`)
//   - AnTT-verified 2D orthonormal Haar wavelet soft-thresholding (`mri_haar_lo/hi`, `mri_soft_thresh`)
//   - AnTT-verified Total Variation divergence smoothing (`mri_tv_step`)
//   - AnTT-verified FISTA Nesterov momentum (`mri_nesterov_extrap`) & magnitude clamp (`mri_mag_clamp`)
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + `par for`.

import std;
import os;
import math;
import mri_core;

fn make_shepp_logan(n: i64, img: f32[:]) {
    let inv_half: f32 = 2.0 / n;
    for y in 0..n {
        let fy: f32 = y * inv_half - 1.0;
        let row = y * n;
        for x in 0..n {
            let fx: f32 = x * inv_half - 1.0;
            var v: f32 = 0.0;
            // Outer skull ellipse
            let e0 = (fx / 0.69) * (fx / 0.69) + (fy / 0.92) * (fy / 0.92);
            if e0 <= 1.0 { v += 1.0; }
            // Inner brain cavity
            let e1 = (fx / 0.6624) * (fx / 0.6624) + ((fy + 0.0184) / 0.874) * ((fy + 0.0184) / 0.874);
            if e1 <= 1.0 { v -= 0.55; }
            // Right ventricle (rotated)
            let x2 = (fx - 0.22) * 0.9510565 + fy * 0.309017;
            let y2 = -(fx - 0.22) * 0.309017 + fy * 0.9510565;
            if (x2 / 0.11) * (x2 / 0.11) + (y2 / 0.31) * (y2 / 0.31) <= 1.0 { v -= 0.20; }
            // Left ventricle (rotated)
            let x3 = (fx + 0.22) * 0.9510565 - fy * 0.309017;
            let y3 = (fx + 0.22) * 0.309017 + fy * 0.9510565;
            if (x3 / 0.16) * (x3 / 0.16) + (y3 / 0.41) * (y3 / 0.41) <= 1.0 { v -= 0.20; }
            // Central gray matter
            if (fx / 0.21) * (fx / 0.21) + ((fy - 0.35) / 0.25) * ((fy - 0.35) / 0.25) <= 1.0 { v += 0.25; }
            // Focal lesion 1 & 2 (diagnostic targets!)
            if (fx / 0.046) * (fx / 0.046) + ((fy - 0.10) / 0.046) * ((fy - 0.10) / 0.046) <= 1.0 { v += 0.30; }
            if ((fx + 0.08) / 0.046) * ((fx + 0.08) / 0.046) + ((fy + 0.605) / 0.023) * ((fy + 0.605) / 0.023) <= 1.0 { v += 0.25; }
            if ((fx - 0.06) / 0.023) * ((fx - 0.06) / 0.023) + ((fy + 0.605) / 0.046) * ((fy + 0.605) / 0.046) <= 1.0 { v += 0.25; }
            img[row + x] = mri_mag_clamp(v);
        }
    }
}

// Variable-density 4x Cartesian phase-encode undersampling mask (fully sampled 1/8th center + pseudo-random outer lines)
fn make_vd_mask(n: i64, mask: f32[:]) -> i64 {
    var kept: i64 = 0;
    let center = n / 16; // central 12.5% lines fully sampled (DC + low freqs)
    var st: u64 = 0x9e3779b97f4a7c15;
    for y in 0..n {
        let dist = if y <= n / 2 { y } else { n - y };
        var keep = false;
        if dist < center {
            keep = true;
        } else {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            // Probability decays gently with distance so total kept ~ 25% (4x acceleration)
            let p_num: u64 = if dist < n / 4 { 20 } else { 11 };
            if (st % 100) < p_num { keep = true; }
        }
        let mv: f32 = if keep { 1.0 } else { 0.0 };
        if keep { kept += 1; }
        let row = y * n;
        for x in 0..n { mask[row + x] = mv; }
    }
    return kept;
}

// Precompute bit-reversal table and radix-2 twiddle factors
fn init_fft_tables(n: i64, bitrev: i64[:], tw_re: f32[:], tw_im: f32[:]) {
    var logn: i64 = 0;
    var t = n;
    while t > 1 { t >>= 1; logn += 1; }
    for i in 0..n {
        var r: i64 = 0;
        var v = i;
        for _ in 0..logn {
            r = (r << 1) | (v & 1);
            v >>= 1;
        }
        bitrev[i] = r;
    }
    let pi2: f64 = 6.28318530717958647692;
    let half = n / 2;
    for k in 0..half {
        let ang = -pi2 * k / n;
        tw_re[k] = cos(ang) as f32;
        tw_im[k] = sin(ang) as f32;
    }
}

// AVX-512 SIMD radix-2 butterfly helper (`checkfree` direct writes)
checkfree inline fn fft_butterfly_simd(
    lo_re: distinct f32[:], lo_im: distinct f32[:],
    hi_re: distinct f32[:], hi_im: distinct f32[:],
    tw_re: const f32[:], tw_im: const f32[:],
    hlen: i64, step: i64, sign: f32,
) {
    if hlen <= 0 || tw_re.len < 256 || tw_im.len < 256 { return; }
    if lo_re.len < hlen || lo_im.len < hlen || hi_re.len < hlen || hi_im.len < hlen { return; }
    simd for j in 0..hlen {
        let tw_idx = (j * step) & 255;
        let wr = tw_re[tw_idx];
        let wi = tw_im[tw_idx] * sign;
        let u_re = lo_re[j];
        let u_im = lo_im[j];
        let v_re = hi_re[j];
        let v_im = hi_im[j];
        let tr = mul_add(wr, v_re, -(wi * v_im));
        let ti = mul_add(wr, v_im, wi * v_re);
        lo_re[j] = u_re + tr;
        lo_im[j] = u_im + ti;
        hi_re[j] = u_re - tr;
        hi_im[j] = u_im - ti;
    }
}

// 1D in-place radix-2 FFT on rows [r0..r1) of an n x n split-complex image
fn fft_rows_chunk(
    re_out: distinct f32[:],
    im_out: distinct f32[:],
    re_in: const f32[:],
    im_in: const f32[:],
    bitrev: const i64[:],
    tw_re: const f32[:],
    tw_im: const f32[:],
    n: i64,
    n_rows: i64,
    r0: i64,
    inv: bool,
    scale: f32,
) {
    let sign: f32 = if inv { -1.0 } else { 1.0 };
    let half = n / 2;
    var tmp_lo_re: f32[256] = [0.0; 256];
    var tmp_lo_im: f32[256] = [0.0; 256];
    var tmp_hi_re: f32[256] = [0.0; 256];
    var tmp_hi_im: f32[256] = [0.0; 256];
    for r in 0..n_rows {
        let src_row = (r0 + r) * n;
        let dst_row = r * n;
        let row_re = re_out[dst_row..dst_row + n];
        let row_im = im_out[dst_row..dst_row + n];
        // Bit-reversal permutation copy
        for i in 0..n {
            let br = bitrev[i];
            row_re[i] = re_in[src_row + br];
            row_im[i] = im_in[src_row + br];
        }
        // Butterfly stages
        var len: i64 = 2;
        while len <= n {
            let hlen = len / 2;
            let step = half / hlen;
            var base: i64 = 0;
            if hlen >= 16 && hlen <= 256 && half == 256 {
                while base < n {
                    let lo_re = row_re[base..base + hlen];
                    let lo_im = row_im[base..base + hlen];
                    let hi_re = row_re[base + hlen..base + len];
                    let hi_im = row_im[base + hlen..base + len];
                    simd for j in 0..hlen {
                        tmp_lo_re[j] = lo_re[j]; tmp_lo_im[j] = lo_im[j];
                        tmp_hi_re[j] = hi_re[j]; tmp_hi_im[j] = hi_im[j];
                    }
                    fft_butterfly_simd(
                        tmp_lo_re[0..hlen], tmp_lo_im[0..hlen],
                        tmp_hi_re[0..hlen], tmp_hi_im[0..hlen],
                        tw_re, tw_im, hlen, step, sign,
                    );
                    simd for j in 0..hlen {
                        lo_re[j] = tmp_lo_re[j]; lo_im[j] = tmp_lo_im[j];
                    }
                    simd for j in 0..hlen {
                        hi_re[j] = tmp_hi_re[j]; hi_im[j] = tmp_hi_im[j];
                    }
                    base += len;
                }
            } else {
                while base < n {
                    let lo_re = row_re[base..base + hlen];
                    let lo_im = row_im[base..base + hlen];
                    let hi_re = row_re[base + hlen..base + len];
                    let hi_im = row_im[base + hlen..base + len];
                    for j in 0..hlen {
                        let tw_idx = j * step;
                        let wr = tw_re[tw_idx];
                        let wi = tw_im[tw_idx] * sign;
                        let u_re = lo_re[j];
                        let u_im = lo_im[j];
                        let v_re = hi_re[j];
                        let v_im = hi_im[j];
                        let tr = mul_add(wr, v_re, -(wi * v_im));
                        let ti = mul_add(wr, v_im, wi * v_re);
                        lo_re[j] = u_re + tr;
                        lo_im[j] = u_im + ti;
                        hi_re[j] = u_re - tr;
                        hi_im[j] = u_im - ti;
                    }
                    base += len;
                }
            }
            len <<= 1;
        }
        if scale != 1.0 {
            simd for i in 0..n {
                row_re[i] = row_re[i] * scale;
                row_im[i] = row_im[i] * scale;
            }
        }
    }
}

// Transpose n x n into chunked rows [r0..r0+n_rows)
fn transpose_chunk(
    re_out: distinct f32[:],
    im_out: distinct f32[:],
    re_in: const f32[:],
    im_in: const f32[:],
    n: i64,
    n_rows: i64,
    r0: i64,
) {
    for r in 0..n_rows {
        let y = r0 + r;
        let dst_row = r * n;
        for x in 0..n {
            let src_idx = x * n + y;
            re_out[dst_row + x] = re_in[src_idx];
            im_out[dst_row + x] = im_in[src_idx];
        }
    }
}

fn fft2d(
    re: distinct f32[:],
    im: distinct f32[:],
    tmp_re: distinct f32[:],
    tmp_im: distinct f32[:],
    bitrev: const i64[:],
    tw_re: const f32[:],
    tw_im: const f32[:],
    n: i64,
    n_workers: i64,
    inv: bool,
) {
    let rows_per_w = n / n_workers;
    let pass1_scale: f32 = if inv { 2.0 / n } else { 0.5 / n };
    // Pass 1: FFT along rows -> tmp (scaled by 0.5/n on fwd, 2.0/n on inv -> k-space in [-64, 64])
    par for w in 0..n_workers {
        let tre = tmp_re.chunk(w, n_workers);
        let tim = tmp_im.chunk(w, n_workers);
        fft_rows_chunk(tre, tim, re, im, bitrev, tw_re, tw_im, n, rows_per_w, w * rows_per_w, inv, pass1_scale);
    }
    // Transpose tmp -> re/im
    par for w in 0..n_workers {
        let ore = re.chunk(w, n_workers);
        let oim = im.chunk(w, n_workers);
        transpose_chunk(ore, oim, tmp_re, tmp_im, n, rows_per_w, w * rows_per_w);
    }
    // Pass 2: FFT along transposed columns -> tmp
    par for w in 0..n_workers {
        let tre = tmp_re.chunk(w, n_workers);
        let tim = tmp_im.chunk(w, n_workers);
        fft_rows_chunk(tre, tim, re, im, bitrev, tw_re, tw_im, n, rows_per_w, w * rows_per_w, inv, 1.0);
    }
    // Transpose back tmp -> re/im
    par for w in 0..n_workers {
        let ore = re.chunk(w, n_workers);
        let oim = im.chunk(w, n_workers);
        transpose_chunk(ore, oim, tmp_re, tmp_im, n, rows_per_w, w * rows_per_w);
    }
}

// AVX-512 SIMD k-space data consistency: x_k = mri_dc_step(x_k, y_k, mask)
checkfree fn dc_step_chunk(
    re: distinct f32[:],
    im: distinct f32[:],
    y_re: const f32[:],
    y_im: const f32[:],
    mask: const f32[:],
) {
    let m = re.len;
    if im.len < m || y_re.len < m || y_im.len < m || mask.len < m { return; }
    simd for i in 0..m {
        let a = mask[i];
        re[i] = mri_dc_step(re[i], y_re[i], a);
        im[i] = mri_dc_step(im[i], y_im[i], a);
    }
}

// 2D Haar wavelet soft-thresholding + TV smoothing + Nesterov momentum
// Operates on 2x2 pixel blocks inside a worker chunk (even number of rows).
fn prox_fista_chunk(
    x_new: distinct f32[:],
    z_out: distinct f32[:],
    x_old: const f32[:],
    grad_re: const f32[:],
    n: i64,
    n_rows: i64,
    tau: f32,
    tv_lam: f32,
    beta: f32,
) {
    let sz = n_rows * n;
    if n < 2 || n_rows < 2 || x_new.len < sz || z_out.len < sz || x_old.len < sz || grad_re.len < sz { return; }
    var y: i64 = 0;
    while y + 1 < n_rows {
        let dy0 = y * n;
        let dy1 = (y + 1) * n;
        if dy1 + n > sz { break; }
        let g0 = grad_re[dy0..dy0 + n];
        let g1 = grad_re[dy1..dy1 + n];
        let o0 = x_old[dy0..dy0 + n];
        let o1 = x_old[dy1..dy1 + n];
        let xn0 = x_new[dy0..dy0 + n];
        let xn1 = x_new[dy1..dy1 + n];
        let zo0 = z_out[dy0..dy0 + n];
        let zo1 = z_out[dy1..dy1 + n];
        var x0: i64 = 0;
        while x0 + 1 < n {
            let x1 = x0 + 1;
            let a00 = g0[x0];
            let a01 = g0[x1];
            let a10 = g1[x0];
            let a11 = g1[x1];

            // 2D orthonormal Haar forward transform (AnTT-verified)
            let r0_lo = mri_haar_lo(a00, a01);
            let r0_hi = mri_haar_hi(a00, a01);
            let r1_lo = mri_haar_lo(a10, a11);
            let r1_hi = mri_haar_hi(a10, a11);

            let ll = mri_haar_lo(r0_lo, r1_lo);
            let lh = mri_haar_hi(r0_lo, r1_lo);
            let hl = mri_haar_lo(r0_hi, r1_hi);
            let hh = mri_haar_hi(r0_hi, r1_hi);

            // Soft-threshold detail subbands (AnTT-verified)
            let lh_s = mri_soft_thresh(lh, tau);
            let hl_s = mri_soft_thresh(hl, tau);
            let hh_s = mri_soft_thresh(hh, tau);

            // Inverse 2D orthonormal Haar transform
            let ir0_lo = mri_haar_lo(ll, lh_s);
            let ir1_lo = mri_haar_hi(ll, lh_s);
            let ir0_hi = mri_haar_lo(hl_s, hh_s);
            let ir1_hi = mri_haar_hi(hl_s, hh_s);

            let b00 = mri_haar_lo(ir0_lo, ir0_hi);
            let b01 = mri_haar_hi(ir0_lo, ir0_hi);
            let b10 = mri_haar_lo(ir1_lo, ir1_hi);
            let b11 = mri_haar_hi(ir1_lo, ir1_hi);

            // Local 2x2 isotropic TV divergence step + physical magnitude clamp (AnTT-verified)
            let avg = 0.25 * (b00 + b01 + b10 + b11);
            let c00 = mri_mag_clamp(mri_tv_step(b00, avg - b00, tv_lam));
            let c01 = mri_mag_clamp(mri_tv_step(b01, avg - b01, tv_lam));
            let c10 = mri_mag_clamp(mri_tv_step(b10, avg - b10, tv_lam));
            let c11 = mri_mag_clamp(mri_tv_step(b11, avg - b11, tv_lam));

            xn0[x0] = c00;
            xn0[x1] = c01;
            xn1[x0] = c10;
            xn1[x1] = c11;

            // FISTA Nesterov momentum extrapolation (AnTT-verified)
            zo0[x0] = mri_nesterov_extrap(c00, o0[x0], beta);
            zo0[x1] = mri_nesterov_extrap(c01, o0[x1], beta);
            zo1[x0] = mri_nesterov_extrap(c10, o1[x0], beta);
            zo1[x1] = mri_nesterov_extrap(c11, o1[x1], beta);
            x0 += 2;
        }
        y += 2;
    }
}

fn compute_psnr(gt: const f32[:], rec: const f32[:]) -> f64 {
    var mse: f64 = 0.0;
    for i in 0..gt.len {
        let d: f64 = gt[i] - rec[i];
        mse += d * d;
    }
    mse /= gt.len;
    if mse < 1e-12 { return 120.0; }
    return 10.0 * log10(1.0 / mse);
}

fn verify_kernels() {
    // Exercise all 8 AnTT-verified kernels at valid boundary points
    let s0 = mri_soft_thresh(0.25, 0.5);
    let s1 = mri_soft_thresh(2.5, 0.5);
    let hlo = mri_haar_lo(1.0, 1.0);
    let hhi = mri_haar_hi(1.0, 1.0);
    let dc0 = mri_dc_step(1.5, 3.0, 0.0);
    let dc1 = mri_dc_step(1.5, 3.0, 1.0);
    let ne0 = mri_nesterov_extrap(2.0, 2.0, 0.5);
    let tv0 = mri_tv_step(1.25, 0.0, 0.25);
    let mc0 = mri_mag_clamp(-0.5);
    let v16: f32[16] = [0.25, -0.25, 2.5, -2.5, 0.0, 1.0, -1.0, 0.5, -0.5, 4.0, -4.0, 0.1, -0.1, 8.0, -8.0, 0.0];
    let r16 = mri_soft_thresh16(v16, 0.5);
    if s0 != 0.0 || s1 != 2.0 || hhi != 0.0 || dc0 != 1.5 || dc1 != 3.0
        || ne0 != 2.0 || tv0 != 1.25 || mc0 != 0.0 || hlo <= 0.0 || r16[2] != 2.0
    {
        print("mri_cs verify_kernels FAILED");
        exit(1);
    }
}

fn main() {
    verify_kernels();
    var is_bench = false;
    for a in args() {
        if a == "--bench" { is_bench = true; }
    }
    let n: i64 = if is_bench { 512 } else { 128 };
    let n_iters: i64 = if is_bench { 32 } else { 16 };
    let n2 = n * n;

    // Power-of-two worker count dividing n / 2 so .chunk() aligns on even row boundaries
    var hw = hardware_threads();
    if hw > 16 { hw = 16; }
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (n / 2) % (n_workers * 2) == 0 {
        n_workers *= 2;
    }

    var gt: f32[>..] = []; gt.resize(n2, 0.0);
    var mask: f32[>..] = []; mask.resize(n2, 0.0);
    var bitrev: i64[>..] = []; bitrev.resize(n, 0);
    var tw_re: f32[>..] = []; tw_re.resize(n / 2, 0.0);
    var tw_im: f32[>..] = []; tw_im.resize(n / 2, 0.0);

    make_shepp_logan(n, gt);
    let kept_lines = make_vd_mask(n, mask);
    init_fft_tables(n, bitrev, tw_re, tw_im);

    var y_re: f32[>..] = []; y_re.resize(n2, 0.0);
    var y_im: f32[>..] = []; y_im.resize(n2, 0.0);
    var tmp_re: f32[>..] = []; tmp_re.resize(n2, 0.0);
    var tmp_im: f32[>..] = []; tmp_im.resize(n2, 0.0);
    for i in 0..n2 { y_re[i] = gt[i]; }

    // Forward 2D FFT of ground-truth phantom -> undersampled k-space y_k
    fft2d(y_re, y_im, tmp_re, tmp_im, bitrev, tw_re, tw_im, n, n_workers, false);
    for i in 0..n2 {
        y_re[i] *= mask[i];
        y_im[i] *= mask[i];
    }

    // Zero-filled baseline reconstruction
    var x_old: f32[>..] = []; x_old.resize(n2, 0.0);
    var x_new: f32[>..] = []; x_new.resize(n2, 0.0);
    var z_re: f32[>..] = []; z_re.resize(n2, 0.0);
    var z_im: f32[>..] = []; z_im.resize(n2, 0.0);
    for i in 0..n2 { z_re[i] = y_re[i]; z_im[i] = y_im[i]; }
    fft2d(z_re, z_im, tmp_re, tmp_im, bitrev, tw_re, tw_im, n, n_workers, true);
    for i in 0..n2 {
        let v = mri_mag_clamp(z_re[i]);
        x_old[i] = v;
        z_re[i] = v;
        z_im[i] = 0.0;
    }
    let psnr_zf = compute_psnr(gt, x_old);

    // Pre-transpose k-space measurements & mask once so fwd-col-FFT + dc_step + inv-col-FFT
    // fuse into one L2-resident `par for` (eliminating 2 transposes + 6 barriers per iter).
    var yt_re: f32[>..] = []; yt_re.resize(n2, 0.0);
    var yt_im: f32[>..] = []; yt_im.resize(n2, 0.0);
    var mask_t: f32[>..] = []; mask_t.resize(n2, 0.0);
    for r in 0..n {
        for c in 0..n {
            yt_re[c * n + r] = y_re[r * n + c];
            yt_im[c * n + r] = y_im[r * n + c];
            mask_t[c * n + r] = mask[r * n + c];
        }
    }

    // Timed FISTA Compressed Sensing MRI reconstruction (4 fused `par for`s/iter, 2 transposes/iter)
    let rows_per_w = n / n_workers;
    let fwd_scale: f32 = 0.5 / n;
    let inv_scale: f32 = 2.0 / n;
    let tau: f32 = 0.008;
    let tv_lam: f32 = 0.12;
    let t0 = clock_ns();
    var tk: f64 = 1.0;

    // Initial forward row FFT: z -> tmp
    par for w in 0..n_workers {
        let tre = tmp_re.chunk(w, n_workers);
        let tim = tmp_im.chunk(w, n_workers);
        let ore = z_re.chunk(w, n_workers);
        let oim = z_im.chunk(w, n_workers);
        fft_rows_chunk(tre, tim, ore, oim, bitrev, tw_re, tw_im, n, rows_per_w, 0, false, fwd_scale);
    }
    for iter in 0..n_iters {
        let tk_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
        let beta = ((tk - 1.0) / tk_next) as f32;
        tk = tk_next;
        let has_next = iter + 1 < n_iters;

        // 1. Transpose tmp -> z
        par for w in 0..n_workers {
            let ore = z_re.chunk(w, n_workers);
            let oim = z_im.chunk(w, n_workers);
            transpose_chunk(ore, oim, tmp_re, tmp_im, n, rows_per_w, w * rows_per_w);
        }
        // 2. Fused col FFT + k-space data consistency + col IFFT (100% L2-resident!)
        par for w in 0..n_workers {
            let tre = tmp_re.chunk(w, n_workers);
            let tim = tmp_im.chunk(w, n_workers);
            let ore = z_re.chunk(w, n_workers);
            let oim = z_im.chunk(w, n_workers);
            let cyr = yt_re.chunk(w, n_workers);
            let cyi = yt_im.chunk(w, n_workers);
            let cmk = mask_t.chunk(w, n_workers);
            fft_rows_chunk(tre, tim, ore, oim, bitrev, tw_re, tw_im, n, rows_per_w, 0, false, 1.0);
            dc_step_chunk(tre, tim, cyr, cyi, cmk);
            fft_rows_chunk(ore, oim, tre, tim, bitrev, tw_re, tw_im, n, rows_per_w, 0, true, inv_scale);
        }
        // 3. Transpose z -> tmp
        par for w in 0..n_workers {
            let tre = tmp_re.chunk(w, n_workers);
            let tim = tmp_im.chunk(w, n_workers);
            transpose_chunk(tre, tim, z_re, z_im, n, rows_per_w, w * rows_per_w);
        }
        // 4. Fused row IFFT + FISTA Haar/TV proximal update + next-iter forward row FFT!
        par for w in 0..n_workers {
            let ore = z_re.chunk(w, n_workers);
            let oim = z_im.chunk(w, n_workers);
            let xn = x_new.chunk(w, n_workers);
            let xo = x_old.chunk(w, n_workers);
            let tr = tmp_re.chunk(w, n_workers);
            let ti = tmp_im.chunk(w, n_workers);
            fft_rows_chunk(ore, oim, tr, ti, bitrev, tw_re, tw_im, n, rows_per_w, 0, true, 1.0);
            prox_fista_chunk(xn, tr, xo, ore, n, rows_per_w, tau, tv_lam, beta);
            simd for i in 0..xo.len {
                xo[i] = xn[i];
                ore[i] = tr[i];
                oim[i] = 0.0;
            }
            if has_next {
                fft_rows_chunk(tr, ti, ore, oim, bitrev, tw_re, tw_im, n, rows_per_w, 0, false, fwd_scale);
            }
        }
    }
    let dt_ns = clock_ns() - t0;

    let psnr_fista = compute_psnr(gt, x_old);
    var sum_rec: f64 = 0.0;
    for i in 0..n2 { sum_rec += x_old[i]; }

    let ms = dt_ns / 1000000.0;
    let mpix_s = ((n2 * n_iters) as f64) / (dt_ns / 1000.0);
    var msg: u8[>..] = [];
    format(msg, "mri_cs ok | ", n, "x", n, " iters=", n_iters, " accel=", n / kept_lines, "x w=", n_workers, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, mpix_s, 1);
    format(msg, " M pix-iters/s) | PSNR: ");
    format_flt(msg, psnr_zf, 2);
    format(msg, " -> ");
    format_flt(msg, psnr_fista, 2);
    format(msg, " dB | sum=");
    format_flt(msg, sum_rec, 1);
    print(msg);
}
