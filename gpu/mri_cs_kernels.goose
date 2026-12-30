// Idiomatic Goose GPU kernels for Compressed Sensing MRI Reconstruction (FISTA + 2D Haar + TV).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/mri_cs` core.
//
// Uses 100% coalesced 3-stage Radix-8 512-pt SMEM FFT (only 2 barriers/FFT, zero transpose!)
// with 8-column FUSED `FFT_col + AnTT mri_dc_step + IFFT_col` keeping k-space in SMEM/registers
// and real-only input/output paths (eliminating imaginary VRAM traffic).

import gpu_lang;
import mri_core from "../examples/mri_cs";

// 1. Row-wise 512-pt Radix-8 DIF Forward FFT (real input -> 100% coalesced complex output, ZERO transpose!)
//    2 rows/WG (64x2 = 128 threads/WG), 256 WGs = 512 rows.
fn row_fft_fwd(
    re_in: const f32[:],
    tw_re: const f32[:],
    tw_im: const f32[:],
    re_out: f32[:],
    im_out: f32[:],
) {
    gpu_workgroup(64, 2, 1);
    var sRe: f32[1040] = [0.0; 1040];
    var sIm: f32[1040] = [0.0; 1040];
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let row: u32 = gpu_wg_x() * 2 + ly;
    let sbase: u32 = ly * 520;
    let rbase: u32 = row * 512;
    let c8: f32 = 0.70710677;

    // Stage 0: Real-only input (im_in == 0!) -> saves 50% loads & 50% Stage 0 math
    let x0: f32 = re_in[rbase + lx];
    let x1: f32 = re_in[rbase + lx + 64];
    let x2: f32 = re_in[rbase + lx + 128];
    let x3: f32 = re_in[rbase + lx + 192];
    let x4: f32 = re_in[rbase + lx + 256];
    let x5: f32 = re_in[rbase + lx + 320];
    let x6: f32 = re_in[rbase + lx + 384];
    let x7: f32 = re_in[rbase + lx + 448];

    let a0: f32 = x0 + x4; let a1: f32 = x0 - x4;
    let a2: f32 = x2 + x6; let a3: f32 = x2 - x6;
    let e0r: f32 = a0 + a2;
    let e2r: f32 = a0 - a2;
    let e1r: f32 = a1; let e1i: f32 = -a3;
    let e3r: f32 = a1; let e3i: f32 = a3;

    let b0: f32 = x1 + x5; let b1: f32 = x1 - x5;
    let b2: f32 = x3 + x7; let b3: f32 = x3 - x7;
    let o0r: f32 = b0 + b2;
    let o2r: f32 = b0 - b2;
    let o1r: f32 = b1; let o1i: f32 = -b3;
    let o3r: f32 = b1; let o3i: f32 = b3;

    let t1r: f32 = c8 * (o1r + o1i); let t1i: f32 = c8 * (o1i - o1r);
    let t2i: f32 = -o2r;
    let t3r: f32 = c8 * (o3i - o3r); let t3i: f32 = c8 * (-o3r - o3i);

    let y0r: f32 = e0r + o0r;
    let y4r: f32 = e0r - o0r;
    let y1r: f32 = e1r + t1r; let y1i: f32 = e1i + t1i;
    let y5r: f32 = e1r - t1r; let y5i: f32 = e1i - t1i;
    let y2r: f32 = e2r;       let y2i: f32 = t2i;
    let y6r: f32 = e2r;       let y6i: f32 = -t2i;
    let y3r: f32 = e3r + t3r; let y3i: f32 = e3i + t3i;
    let y7r: f32 = e3r - t3r; let y7i: f32 = e3i - t3i;

    let w1r: f32 = tw_re[lx];     let w1i: f32 = tw_im[lx];
    let w2r: f32 = tw_re[lx * 2]; let w2i: f32 = tw_im[lx * 2];
    let w3r: f32 = tw_re[lx * 3]; let w3i: f32 = tw_im[lx * 3];
    let w4r: f32 = tw_re[lx * 4]; let w4i: f32 = tw_im[lx * 4];
    let w5r: f32 = tw_re[lx * 5]; let w5i: f32 = tw_im[lx * 5];
    let w6r: f32 = tw_re[lx * 6]; let w6i: f32 = tw_im[lx * 6];
    let w7r: f32 = tw_re[lx * 7]; let w7i: f32 = tw_im[lx * 7];
    sRe[sbase + lx]       = y0r; sIm[sbase + lx] = 0.0;
    sRe[sbase + 65 + lx]  = y1r * w1r - y1i * w1i; sIm[sbase + 65 + lx]  = y1r * w1i + y1i * w1r;
    sRe[sbase + 130 + lx] = y2r * w2r - y2i * w2i; sIm[sbase + 130 + lx] = y2r * w2i + y2i * w2r;
    sRe[sbase + 195 + lx] = y3r * w3r - y3i * w3i; sIm[sbase + 195 + lx] = y3r * w3i + y3i * w3r;
    sRe[sbase + 260 + lx] = y4r * w4r;             sIm[sbase + 260 + lx] = y4r * w4i;
    sRe[sbase + 325 + lx] = y5r * w5r - y5i * w5i; sIm[sbase + 325 + lx] = y5r * w5i + y5i * w5r;
    sRe[sbase + 390 + lx] = y6r * w6r - y6i * w6i; sIm[sbase + 390 + lx] = y6r * w6i + y6i * w6r;
    sRe[sbase + 455 + lx] = y7r * w7r - y7i * w7i; sIm[sbase + 455 + lx] = y7r * w7i + y7i * w7r;
    gpu_barrier();

    // Stage 1
    let grp: u32 = lx >> 3;
    let j: u32 = lx & 7;
    let gbase: u32 = sbase + grp * 65;
    let p0r: f32 = sRe[gbase + j];      let p0i: f32 = sIm[gbase + j];
    let p1r: f32 = sRe[gbase + j + 8];  let p1i: f32 = sIm[gbase + j + 8];
    let p2r: f32 = sRe[gbase + j + 16]; let p2i: f32 = sIm[gbase + j + 16];
    let p3r: f32 = sRe[gbase + j + 24]; let p3i: f32 = sIm[gbase + j + 24];
    let p4r: f32 = sRe[gbase + j + 32]; let p4i: f32 = sIm[gbase + j + 32];
    let p5r: f32 = sRe[gbase + j + 40]; let p5i: f32 = sIm[gbase + j + 40];
    let p6r: f32 = sRe[gbase + j + 48]; let p6i: f32 = sIm[gbase + j + 48];
    let p7r: f32 = sRe[gbase + j + 56]; let p7i: f32 = sIm[gbase + j + 56];

    let qa0r: f32 = p0r + p4r; let qa0i: f32 = p0i + p4i;
    let qa1r: f32 = p0r - p4r; let qa1i: f32 = p0i - p4i;
    let qa2r: f32 = p2r + p6r; let qa2i: f32 = p2i + p6i;
    let qa3r: f32 = p2r - p6r; let qa3i: f32 = p2i - p6i;
    let qe0r: f32 = qa0r + qa2r; let qe0i: f32 = qa0i + qa2i;
    let qe2r: f32 = qa0r - qa2r; let qe2i: f32 = qa0i - qa2i;
    let qe1r: f32 = qa1r + qa3i; let qe1i: f32 = qa1i - qa3r;
    let qe3r: f32 = qa1r - qa3i; let qe3i: f32 = qa1i + qa3r;

    let qb0r: f32 = p1r + p5r; let qb0i: f32 = p1i + p5i;
    let qb1r: f32 = p1r - p5r; let qb1i: f32 = p1i - p5i;
    let qb2r: f32 = p3r + p7r; let qb2i: f32 = p3i + p7i;
    let qb3r: f32 = p3r - p7r; let qb3i: f32 = p3i - p7i;
    let qo0r: f32 = qb0r + qb2r; let qo0i: f32 = qb0i + qb2i;
    let qo2r: f32 = qb0r - qb2r; let qo2i: f32 = qb0i - qb2i;
    let qo1r: f32 = qb1r + qb3i; let qo1i: f32 = qb1i - qb3r;
    let qo3r: f32 = qb1r - qb3i; let qo3i: f32 = qb1i + qb3r;

    let qt1r: f32 = c8 * (qo1r + qo1i); let qt1i: f32 = c8 * (qo1i - qo1r);
    let qt2r: f32 = qo2i;               let qt2i: f32 = -qo2r;
    let qt3r: f32 = c8 * (qo3i - qo3r); let qt3i: f32 = c8 * (-qo3r - qo3i);

    let qy0r: f32 = qe0r + qo0r; let qy0i: f32 = qe0i + qo0i;
    let qy4r: f32 = qe0r - qo0r; let qy4i: f32 = qe0i - qo0i;
    let qy1r: f32 = qe1r + qt1r; let qy1i: f32 = qe1i + qt1i;
    let qy5r: f32 = qe1r - qt1r; let qy5i: f32 = qe1i - qt1i;
    let qy2r: f32 = qe2r + qt2r; let qy2i: f32 = qe2i + qt2i;
    let qy6r: f32 = qe2r - qt2r; let qy6i: f32 = qe2i - qt2i;
    let qy3r: f32 = qe3r + qt3r; let qy3i: f32 = qe3i + qt3i;
    let qy7r: f32 = qe3r - qt3r; let qy7i: f32 = qe3i - qt3i;

    let j8: u32 = j << 3;
    let tw1r: f32 = tw_re[j8];     let tw1i: f32 = tw_im[j8];
    let tw2r: f32 = tw_re[j8 * 2]; let tw2i: f32 = tw_im[j8 * 2];
    let tw3r: f32 = tw_re[j8 * 3]; let tw3i: f32 = tw_im[j8 * 3];
    let tw4r: f32 = tw_re[j8 * 4]; let tw4i: f32 = tw_im[j8 * 4];
    let tw5r: f32 = tw_re[j8 * 5]; let tw5i: f32 = tw_im[j8 * 5];
    let tw6r: f32 = tw_re[j8 * 6]; let tw6i: f32 = tw_im[j8 * 6];
    let tw7r: f32 = tw_re[j8 * 7]; let tw7i: f32 = tw_im[j8 * 7];
    sRe[gbase + j]      = qy0r; sIm[gbase + j]      = qy0i;
    sRe[gbase + j + 8]  = qy1r * tw1r - qy1i * tw1i; sIm[gbase + j + 8]  = qy1r * tw1i + qy1i * tw1r;
    sRe[gbase + j + 16] = qy2r * tw2r - qy2i * tw2i; sIm[gbase + j + 16] = qy2r * tw2i + qy2i * tw2r;
    sRe[gbase + j + 24] = qy3r * tw3r - qy3i * tw3i; sIm[gbase + j + 24] = qy3r * tw3i + qy3i * tw3r;
    sRe[gbase + j + 32] = qy4r * tw4r - qy4i * tw4i; sIm[gbase + j + 32] = qy4r * tw4i + qy4i * tw4r;
    sRe[gbase + j + 40] = qy5r * tw5r - qy5i * tw5i; sIm[gbase + j + 40] = qy5r * tw5i + qy5i * tw5r;
    sRe[gbase + j + 48] = qy6r * tw6r - qy6i * tw6i; sIm[gbase + j + 48] = qy6r * tw6i + qy6i * tw6r;
    sRe[gbase + j + 56] = qy7r * tw7r - qy7i * tw7i; sIm[gbase + j + 56] = qy7r * tw7i + qy7i * tw7r;
    gpu_barrier();

    // Stage 2: 100% COALESCED row-major store (rbase + lx + k * 64)
    let sub8: u32 = j << 3;
    let r0r: f32 = sRe[gbase + sub8];     let r0i: f32 = sIm[gbase + sub8];
    let r1r: f32 = sRe[gbase + sub8 + 1]; let r1i: f32 = sIm[gbase + sub8 + 1];
    let r2r: f32 = sRe[gbase + sub8 + 2]; let r2i: f32 = sIm[gbase + sub8 + 2];
    let r3r: f32 = sRe[gbase + sub8 + 3]; let r3i: f32 = sIm[gbase + sub8 + 3];
    let r4r: f32 = sRe[gbase + sub8 + 4]; let r4i: f32 = sIm[gbase + sub8 + 4];
    let r5r: f32 = sRe[gbase + sub8 + 5]; let r5i: f32 = sIm[gbase + sub8 + 5];
    let r6r: f32 = sRe[gbase + sub8 + 6]; let r6i: f32 = sIm[gbase + sub8 + 6];
    let r7r: f32 = sRe[gbase + sub8 + 7]; let r7i: f32 = sIm[gbase + sub8 + 7];

    let fa0r: f32 = r0r + r4r; let fa0i: f32 = r0i + r4i;
    let fa1r: f32 = r0r - r4r; let fa1i: f32 = r0i - r4i;
    let fa2r: f32 = r2r + r6r; let fa2i: f32 = r2i + r6i;
    let fa3r: f32 = r2r - r6r; let fa3i: f32 = r2i - r6i;
    let fe0r: f32 = fa0r + fa2r; let fe0i: f32 = fa0i + fa2i;
    let fe2r: f32 = fa0r - fa2r; let fe2i: f32 = fa0i - fa2i;
    let fe1r: f32 = fa1r + fa3i; let fe1i: f32 = fa1i - fa3r;
    let fe3r: f32 = fa1r - fa3i; let fe3i: f32 = fa1i + fa3r;

    let fb0r: f32 = r1r + r5r; let fb0i: f32 = r1i + r5i;
    let fb1r: f32 = r1r - r5r; let fb1i: f32 = r1i - r5i;
    let fb2r: f32 = r3r + r7r; let fb2i: f32 = r3i + r7i;
    let fb3r: f32 = r3r - r7r; let fb3i: f32 = r3i - r7i;
    let fo0r: f32 = fb0r + fb2r; let fo0i: f32 = fb0i + fb2i;
    let fo2r: f32 = fb0r - fb2r; let fo2i: f32 = fb0i - fb2i;
    let fo1r: f32 = fb1r + fb3i; let fo1i: f32 = fb1i - fb3r;
    let fo3r: f32 = fb1r - fb3i; let fo3i: f32 = fb1i + fb3r;

    let ft1r: f32 = c8 * (fo1r + fo1i); let ft1i: f32 = c8 * (fo1i - fo1r);
    let ft2r: f32 = fo2i;               let ft2i: f32 = -fo2r;
    let ft3r: f32 = c8 * (fo3i - fo3r); let ft3i: f32 = c8 * (-fo3r - fo3i);

    let o_off: u32 = rbase + lx;
    let fwd_scale: f32 = 0.0009765625; // 1/1024: keeps 512x512 k-space inside AnTT ValidSig [-64, 64]!
    re_out[o_off]       = (fe0r + fo0r) * fwd_scale; im_out[o_off]       = (fe0i + fo0i) * fwd_scale;
    re_out[o_off + 64]  = (fe1r + ft1r) * fwd_scale; im_out[o_off + 64]  = (fe1i + ft1i) * fwd_scale;
    re_out[o_off + 128] = (fe2r + ft2r) * fwd_scale; im_out[o_off + 128] = (fe2i + ft2i) * fwd_scale;
    re_out[o_off + 192] = (fe3r + ft3r) * fwd_scale; im_out[o_off + 192] = (fe3i + ft3i) * fwd_scale;
    re_out[o_off + 256] = (fe0r - fo0r) * fwd_scale; im_out[o_off + 256] = (fe0i - fo0i) * fwd_scale;
    re_out[o_off + 320] = (fe1r - ft1r) * fwd_scale; im_out[o_off + 320] = (fe1i - ft1i) * fwd_scale;
    re_out[o_off + 384] = (fe2r - ft2r) * fwd_scale; im_out[o_off + 384] = (fe2i - ft2i) * fwd_scale;
    re_out[o_off + 448] = (fe3r - ft3r) * fwd_scale; im_out[o_off + 448] = (fe3i - ft3i) * fwd_scale;
}

// 2. 8-Column FUSED Column Forward Radix-8 FFT + AnTT `mri_dc_step` + Column Inverse Radix-8 FFT!
//    gpu_workgroup(8, 64, 1) = 512 threads/WG, 64 WGs = 512 cols (32-byte coalesced L2 sectors!).
fn col_fft_dc_ifft(
    y_re: const f32[:],
    y_im: const f32[:],
    mask: const f32[:],
    tw_re: const f32[:],
    tw_im: const f32[:],
    mode_cfg: const u32[:],
    col_re: f32[:],
    col_im: f32[:],
) {
    gpu_workgroup(8, 64, 1);
    var sRe: f32[4168] = [0.0; 4168]; // 8 cols x 521 (padded stride)
    var sIm: f32[4168] = [0.0; 4168];
    let lx: u32 = gpu_lx(); // 0..7 (8 adjacent columns)
    let ly: u32 = gpu_ly(); // 0..63 (64 FFT threads per column)
    let col: u32 = gpu_wg_x() * 8 + lx;
    let sbase: u32 = lx * 521;
    let c8: f32 = 0.70710677;
    let inv512: f32 = 2.0; // pairs with 1/1024 fwd and 1/512 row_ifft -> exact 1/512^2

    // Row-major coalesced loads across lx=0..7: idx = (ly + k*64) * 512 + col
    let g0: u32 = ly * 512 + col;
    let x0r: f32 = col_re[g0];          let x0i: f32 = col_im[g0];
    let x1r: f32 = col_re[g0 + 32768];  let x1i: f32 = col_im[g0 + 32768];
    let x2r: f32 = col_re[g0 + 65536];  let x2i: f32 = col_im[g0 + 65536];
    let x3r: f32 = col_re[g0 + 98304];  let x3i: f32 = col_im[g0 + 98304];
    let x4r: f32 = col_re[g0 + 131072]; let x4i: f32 = col_im[g0 + 131072];
    let x5r: f32 = col_re[g0 + 163840]; let x5i: f32 = col_im[g0 + 163840];
    let x6r: f32 = col_re[g0 + 196608]; let x6i: f32 = col_im[g0 + 196608];
    let x7r: f32 = col_re[g0 + 229376]; let x7i: f32 = col_im[g0 + 229376];

    // ---- FORWARD DIF STAGE 0 ----
    let a0r: f32 = x0r + x4r; let a0i: f32 = x0i + x4i;
    let a1r: f32 = x0r - x4r; let a1i: f32 = x0i - x4i;
    let a2r: f32 = x2r + x6r; let a2i: f32 = x2i + x6i;
    let a3r: f32 = x2r - x6r; let a3i: f32 = x2i - x6i;
    let e0r: f32 = a0r + a2r; let e0i: f32 = a0i + a2i;
    let e2r: f32 = a0r - a2r; let e2i: f32 = a0i - a2i;
    let e1r: f32 = a1r + a3i; let e1i: f32 = a1i - a3r;
    let e3r: f32 = a1r - a3i; let e3i: f32 = a1i + a3r;

    let b0r: f32 = x1r + x5r; let b0i: f32 = x1i + x5i;
    let b1r: f32 = x1r - x5r; let b1i: f32 = x1i - x5i;
    let b2r: f32 = x3r + x7r; let b2i: f32 = x3i + x7i;
    let b3r: f32 = x3r - x7r; let b3i: f32 = x3i - x7i;
    let o0r: f32 = b0r + b2r; let o0i: f32 = b0i + b2i;
    let o2r: f32 = b0r - b2r; let o2i: f32 = b0i - b2i;
    let o1r: f32 = b1r + b3i; let o1i: f32 = b1i - b3r;
    let o3r: f32 = b1r - b3i; let o3i: f32 = b1i + b3r;

    let t1r: f32 = c8 * (o1r + o1i); let t1i: f32 = c8 * (o1i - o1r);
    let t2r: f32 = o2i;              let t2i: f32 = -o2r;
    let t3r: f32 = c8 * (o3i - o3r); let t3i: f32 = c8 * (-o3r - o3i);

    let y0r: f32 = e0r + o0r; let y0i: f32 = e0i + o0i;
    let y4r: f32 = e0r - o0r; let y4i: f32 = e0i - o0i;
    let y1r: f32 = e1r + t1r; let y1i: f32 = e1i + t1i;
    let y5r: f32 = e1r - t1r; let y5i: f32 = e1i - t1i;
    let y2r: f32 = e2r + t2r; let y2i: f32 = e2i + t2i;
    let y6r: f32 = e2r - t2r; let y6i: f32 = e2i - t2i;
    let y3r: f32 = e3r + t3r; let y3i: f32 = e3i + t3i;
    let y7r: f32 = e3r - t3r; let y7i: f32 = e3i - t3i;

    let w1r: f32 = tw_re[ly];     let w1i: f32 = tw_im[ly];
    let w2r: f32 = tw_re[ly * 2]; let w2i: f32 = tw_im[ly * 2];
    let w3r: f32 = tw_re[ly * 3]; let w3i: f32 = tw_im[ly * 3];
    let w4r: f32 = tw_re[ly * 4]; let w4i: f32 = tw_im[ly * 4];
    let w5r: f32 = tw_re[ly * 5]; let w5i: f32 = tw_im[ly * 5];
    let w6r: f32 = tw_re[ly * 6]; let w6i: f32 = tw_im[ly * 6];
    let w7r: f32 = tw_re[ly * 7]; let w7i: f32 = tw_im[ly * 7];
    sRe[sbase + ly]       = y0r; sIm[sbase + ly]       = y0i;
    sRe[sbase + 65 + ly]  = y1r * w1r - y1i * w1i; sIm[sbase + 65 + ly]  = y1r * w1i + y1i * w1r;
    sRe[sbase + 130 + ly] = y2r * w2r - y2i * w2i; sIm[sbase + 130 + ly] = y2r * w2i + y2i * w2r;
    sRe[sbase + 195 + ly] = y3r * w3r - y3i * w3i; sIm[sbase + 195 + ly] = y3r * w3i + y3i * w3r;
    sRe[sbase + 260 + ly] = y4r * w4r - y4i * w4i; sIm[sbase + 260 + ly] = y4r * w4i + y4i * w4r;
    sRe[sbase + 325 + ly] = y5r * w5r - y5i * w5i; sIm[sbase + 325 + ly] = y5r * w5i + y5i * w5r;
    sRe[sbase + 390 + ly] = y6r * w6r - y6i * w6i; sIm[sbase + 390 + ly] = y6r * w6i + y6i * w6r;
    sRe[sbase + 455 + ly] = y7r * w7r - y7i * w7i; sIm[sbase + 455 + ly] = y7r * w7i + y7i * w7r;
    gpu_barrier();

    // ---- FORWARD DIF STAGE 1 ----
    let grp: u32 = ly >> 3;
    let j: u32 = ly & 7;
    let gbase: u32 = sbase + grp * 65;
    let p0r: f32 = sRe[gbase + j];      let p0i: f32 = sIm[gbase + j];
    let p1r: f32 = sRe[gbase + j + 8];  let p1i: f32 = sIm[gbase + j + 8];
    let p2r: f32 = sRe[gbase + j + 16]; let p2i: f32 = sIm[gbase + j + 16];
    let p3r: f32 = sRe[gbase + j + 24]; let p3i: f32 = sIm[gbase + j + 24];
    let p4r: f32 = sRe[gbase + j + 32]; let p4i: f32 = sIm[gbase + j + 32];
    let p5r: f32 = sRe[gbase + j + 40]; let p5i: f32 = sIm[gbase + j + 40];
    let p6r: f32 = sRe[gbase + j + 48]; let p6i: f32 = sIm[gbase + j + 48];
    let p7r: f32 = sRe[gbase + j + 56]; let p7i: f32 = sIm[gbase + j + 56];

    let qa0r: f32 = p0r + p4r; let qa0i: f32 = p0i + p4i;
    let qa1r: f32 = p0r - p4r; let qa1i: f32 = p0i - p4i;
    let qa2r: f32 = p2r + p6r; let qa2i: f32 = p2i + p6i;
    let qa3r: f32 = p2r - p6r; let qa3i: f32 = p2i - p6i;
    let qe0r: f32 = qa0r + qa2r; let qe0i: f32 = qa0i + qa2i;
    let qe2r: f32 = qa0r - qa2r; let qe2i: f32 = qa0i - qa2i;
    let qe1r: f32 = qa1r + qa3i; let qe1i: f32 = qa1i - qa3r;
    let qe3r: f32 = qa1r - qa3i; let qe3i: f32 = qa1i + qa3r;

    let qb0r: f32 = p1r + p5r; let qb0i: f32 = p1i + p5i;
    let qb1r: f32 = p1r - p5r; let qb1i: f32 = p1i - p5i;
    let qb2r: f32 = p3r + p7r; let qb2i: f32 = p3i + p7i;
    let qb3r: f32 = p3r - p7r; let qb3i: f32 = p3i - p7i;
    let qo0r: f32 = qb0r + qb2r; let qo0i: f32 = qb0i + qb2i;
    let qo2r: f32 = qb0r - qb2r; let qo2i: f32 = qb0i - qb2i;
    let qo1r: f32 = qb1r + qb3i; let qo1i: f32 = qb1i - qb3r;
    let qo3r: f32 = qb1r - qb3i; let qo3i: f32 = qb1i + qb3r;

    let qt1r: f32 = c8 * (qo1r + qo1i); let qt1i: f32 = c8 * (qo1i - qo1r);
    let qt2r: f32 = qo2i;               let qt2i: f32 = -qo2r;
    let qt3r: f32 = c8 * (qo3i - qo3r); let qt3i: f32 = c8 * (-qo3r - qo3i);

    let qy0r: f32 = qe0r + qo0r; let qy0i: f32 = qe0i + qo0i;
    let qy4r: f32 = qe0r - qo0r; let qy4i: f32 = qe0i - qo0i;
    let qy1r: f32 = qe1r + qt1r; let qy1i: f32 = qe1i + qt1i;
    let qy5r: f32 = qe1r - qt1r; let qy5i: f32 = qe1i - qt1i;
    let qy2r: f32 = qe2r + qt2r; let qy2i: f32 = qe2i + qt2i;
    let qy6r: f32 = qe2r - qt2r; let qy6i: f32 = qe2i - qt2i;
    let qy3r: f32 = qe3r + qt3r; let qy3i: f32 = qe3i + qt3i;
    let qy7r: f32 = qe3r - qt3r; let qy7i: f32 = qe3i - qt3i;

    let j8: u32 = j << 3;
    let tw1r: f32 = tw_re[j8];     let tw1i: f32 = tw_im[j8];
    let tw2r: f32 = tw_re[j8 * 2]; let tw2i: f32 = tw_im[j8 * 2];
    let tw3r: f32 = tw_re[j8 * 3]; let tw3i: f32 = tw_im[j8 * 3];
    let tw4r: f32 = tw_re[j8 * 4]; let tw4i: f32 = tw_im[j8 * 4];
    let tw5r: f32 = tw_re[j8 * 5]; let tw5i: f32 = tw_im[j8 * 5];
    let tw6r: f32 = tw_re[j8 * 6]; let tw6i: f32 = tw_im[j8 * 6];
    let tw7r: f32 = tw_re[j8 * 7]; let tw7i: f32 = tw_im[j8 * 7];
    sRe[gbase + j]      = qy0r; sIm[gbase + j]      = qy0i;
    sRe[gbase + j + 8]  = qy1r * tw1r - qy1i * tw1i; sIm[gbase + j + 8]  = qy1r * tw1i + qy1i * tw1r;
    sRe[gbase + j + 16] = qy2r * tw2r - qy2i * tw2i; sIm[gbase + j + 16] = qy2r * tw2i + qy2i * tw2r;
    sRe[gbase + j + 24] = qy3r * tw3r - qy3i * tw3i; sIm[gbase + j + 24] = qy3r * tw3i + qy3i * tw3r;
    sRe[gbase + j + 32] = qy4r * tw4r - qy4i * tw4i; sIm[gbase + j + 32] = qy4r * tw4i + qy4i * tw4r;
    sRe[gbase + j + 40] = qy5r * tw5r - qy5i * tw5i; sIm[gbase + j + 40] = qy5r * tw5i + qy5i * tw5r;
    sRe[gbase + j + 48] = qy6r * tw6r - qy6i * tw6i; sIm[gbase + j + 48] = qy6r * tw6i + qy6i * tw6r;
    sRe[gbase + j + 56] = qy7r * tw7r - qy7i * tw7i; sIm[gbase + j + 56] = qy7r * tw7i + qy7i * tw7r;
    gpu_barrier();

    // ---- FORWARD DIF STAGE 2 ----
    let sub8: u32 = j << 3;
    let r0r: f32 = sRe[gbase + sub8];     let r0i: f32 = sIm[gbase + sub8];
    let r1r: f32 = sRe[gbase + sub8 + 1]; let r1i: f32 = sIm[gbase + sub8 + 1];
    let r2r: f32 = sRe[gbase + sub8 + 2]; let r2i: f32 = sIm[gbase + sub8 + 2];
    let r3r: f32 = sRe[gbase + sub8 + 3]; let r3i: f32 = sIm[gbase + sub8 + 3];
    let r4r: f32 = sRe[gbase + sub8 + 4]; let r4i: f32 = sIm[gbase + sub8 + 4];
    let r5r: f32 = sRe[gbase + sub8 + 5]; let r5i: f32 = sIm[gbase + sub8 + 5];
    let r6r: f32 = sRe[gbase + sub8 + 6]; let r6i: f32 = sIm[gbase + sub8 + 6];
    let r7r: f32 = sRe[gbase + sub8 + 7]; let r7i: f32 = sIm[gbase + sub8 + 7];

    let fa0r: f32 = r0r + r4r; let fa0i: f32 = r0i + r4i;
    let fa1r: f32 = r0r - r4r; let fa1i: f32 = r0i - r4i;
    let fa2r: f32 = r2r + r6r; let fa2i: f32 = r2i + r6i;
    let fa3r: f32 = r2r - r6r; let fa3i: f32 = r2i - r6i;
    let fe0r: f32 = fa0r + fa2r; let fe0i: f32 = fa0i + fa2i;
    let fe2r: f32 = fa0r - fa2r; let fe2i: f32 = fa0i - fa2i;
    let fe1r: f32 = fa1r + fa3i; let fe1i: f32 = fa1i - fa3r;
    let fe3r: f32 = fa1r - fa3i; let fe3i: f32 = fa1i + fa3r;

    let fb0r: f32 = r1r + r5r; let fb0i: f32 = r1i + r5i;
    let fb1r: f32 = r1r - r5r; let fb1i: f32 = r1i - r5i;
    let fb2r: f32 = r3r + r7r; let fb2i: f32 = r3i + r7i;
    let fb3r: f32 = r3r - r7r; let fb3i: f32 = r3i - r7i;
    let fo0r: f32 = fb0r + fb2r; let fo0i: f32 = fb0i + fb2i;
    let fo2r: f32 = fb0r - fb2r; let fo2i: f32 = fb0i - fb2i;
    let fo1r: f32 = fb1r + fb3i; let fo1i: f32 = fb1i - fb3r;
    let fo3r: f32 = fb1r - fb3i; let fo3i: f32 = fb1i + fb3r;

    let ft1r: f32 = c8 * (fo1r + fo1i); let ft1i: f32 = c8 * (fo1i - fo1r);
    let ft2r: f32 = fo2i;               let ft2i: f32 = -fo2r;
    let ft3r: f32 = c8 * (fo3i - fo3r); let ft3i: f32 = c8 * (-fo3r - fo3i);

    var k0r: f32 = fe0r + fo0r; var k0i: f32 = fe0i + fo0i;
    var k1r: f32 = fe1r + ft1r; var k1i: f32 = fe1i + ft1i;
    var k2r: f32 = fe2r + ft2r; var k2i: f32 = fe2i + ft2i;
    var k3r: f32 = fe3r + ft3r; var k3i: f32 = fe3i + ft3i;
    var k4r: f32 = fe0r - fo0r; var k4i: f32 = fe0i - fo0i;
    var k5r: f32 = fe1r - ft1r; var k5i: f32 = fe1i - ft1i;
    var k6r: f32 = fe2r - ft2r; var k6i: f32 = fe2i - ft2i;
    var k7r: f32 = fe3r - ft3r; var k7i: f32 = fe3i - ft3i;

    if mode_cfg[0] == 1 {
        col_re[g0]          = k0r; col_im[g0]          = k0i;
        col_re[g0 + 32768]  = k1r; col_im[g0 + 32768]  = k1i;
        col_re[g0 + 65536]  = k2r; col_im[g0 + 65536]  = k2i;
        col_re[g0 + 98304]  = k3r; col_im[g0 + 98304]  = k3i;
        col_re[g0 + 131072] = k4r; col_im[g0 + 131072] = k4i;
        col_re[g0 + 163840] = k5r; col_im[g0 + 163840] = k5i;
        col_re[g0 + 196608] = k6r; col_im[g0 + 196608] = k6i;
        col_re[g0 + 229376] = k7r; col_im[g0 + 229376] = k7i;
        return;
    }

    // ---- FUSED ANTT-VERIFIED K-SPACE DATA CONSISTENCY IN REGISTERS! ----
    let m0: f32 = mask[g0];          k0r = mri_dc_step(k0r, y_re[g0], m0);          k0i = mri_dc_step(k0i, y_im[g0], m0);
    let m1: f32 = mask[g0 + 32768];  k1r = mri_dc_step(k1r, y_re[g0 + 32768], m1);  k1i = mri_dc_step(k1i, y_im[g0 + 32768], m1);
    let m2: f32 = mask[g0 + 65536];  k2r = mri_dc_step(k2r, y_re[g0 + 65536], m2);  k2i = mri_dc_step(k2i, y_im[g0 + 65536], m2);
    let m3: f32 = mask[g0 + 98304];  k3r = mri_dc_step(k3r, y_re[g0 + 98304], m3);  k3i = mri_dc_step(k3i, y_im[g0 + 98304], m3);
    let m4: f32 = mask[g0 + 131072]; k4r = mri_dc_step(k4r, y_re[g0 + 131072], m4); k4i = mri_dc_step(k4i, y_im[g0 + 131072], m4);
    let m5: f32 = mask[g0 + 163840]; k5r = mri_dc_step(k5r, y_re[g0 + 163840], m5); k5i = mri_dc_step(k5i, y_im[g0 + 163840], m5);
    let m6: f32 = mask[g0 + 196608]; k6r = mri_dc_step(k6r, y_re[g0 + 196608], m6); k6i = mri_dc_step(k6i, y_im[g0 + 196608], m6);
    let m7: f32 = mask[g0 + 229376]; k7r = mri_dc_step(k7r, y_re[g0 + 229376], m7); k7i = mri_dc_step(k7i, y_im[g0 + 229376], m7);

    // ---- INVERSE DIT STAGE 2 ----
    let ia0r: f32 = k0r + k4r; let ia0i: f32 = k0i + k4i;
    let ia1r: f32 = k0r - k4r; let ia1i: f32 = k0i - k4i;
    let ia2r: f32 = k2r + k6r; let ia2i: f32 = k2i + k6i;
    let ia3r: f32 = k2r - k6r; let ia3i: f32 = k2i - k6i;
    let ie0r: f32 = ia0r + ia2r; let ie0i: f32 = ia0i + ia2i;
    let ie2r: f32 = ia0r - ia2r; let ie2i: f32 = ia0i - ia2i;
    let ie1r: f32 = ia1r - ia3i; let ie1i: f32 = ia1i + ia3r;
    let ie3r: f32 = ia1r + ia3i; let ie3i: f32 = ia1i - ia3r;

    let ib0r: f32 = k1r + k5r; let ib0i: f32 = k1i + k5i;
    let ib1r: f32 = k1r - k5r; let ib1i: f32 = k1i - k5i;
    let ib2r: f32 = k3r + k7r; let ib2i: f32 = k3i + k7i;
    let ib3r: f32 = k3r - k7r; let ib3i: f32 = k3i - k7i;
    let io0r: f32 = ib0r + ib2r; let io0i: f32 = ib0i + ib2i;
    let io2r: f32 = ib0r - ib2r; let io2i: f32 = ib0i - ib2i;
    let io1r: f32 = ib1r - ib3i; let io1i: f32 = ib1i + ib3r;
    let io3r: f32 = ib1r + ib3i; let io3i: f32 = ib1i - ib3r;

    let it1r: f32 = c8 * (io1r - io1i);  let it1i: f32 = c8 * (io1i + io1r);
    let it2r: f32 = -io2i;               let it2i: f32 = io2r;
    let it3r: f32 = c8 * (-io3r - io3i); let it3i: f32 = c8 * (io3r - io3i);

    sRe[gbase + sub8]     = ie0r + io0r; sIm[gbase + sub8]     = ie0i + io0i;
    sRe[gbase + sub8 + 1] = ie1r + it1r; sIm[gbase + sub8 + 1] = ie1i + it1i;
    sRe[gbase + sub8 + 2] = ie2r + it2r; sIm[gbase + sub8 + 2] = ie2i + it2i;
    sRe[gbase + sub8 + 3] = ie3r + it3r; sIm[gbase + sub8 + 3] = ie3i + it3i;
    sRe[gbase + sub8 + 4] = ie0r - io0r; sIm[gbase + sub8 + 4] = ie0i - io0i;
    sRe[gbase + sub8 + 5] = ie1r - it1r; sIm[gbase + sub8 + 5] = ie1i - it1i;
    sRe[gbase + sub8 + 6] = ie2r - it2r; sIm[gbase + sub8 + 6] = ie2i - it2i;
    sRe[gbase + sub8 + 7] = ie3r - it3r; sIm[gbase + sub8 + 7] = ie3i - it3i;
    gpu_barrier();

    // ---- INVERSE DIT STAGE 1 ----
    let u0r: f32 = sRe[gbase + j];      let u0i: f32 = sIm[gbase + j];
    let z1r: f32 = sRe[gbase + j + 8];  let z1i: f32 = sIm[gbase + j + 8];
    let z2r: f32 = sRe[gbase + j + 16]; let z2i: f32 = sIm[gbase + j + 16];
    let z3r: f32 = sRe[gbase + j + 24]; let z3i: f32 = sIm[gbase + j + 24];
    let z4r: f32 = sRe[gbase + j + 32]; let z4i: f32 = sIm[gbase + j + 32];
    let z5r: f32 = sRe[gbase + j + 40]; let z5i: f32 = sIm[gbase + j + 40];
    let z6r: f32 = sRe[gbase + j + 48]; let z6i: f32 = sIm[gbase + j + 48];
    let z7r: f32 = sRe[gbase + j + 56]; let z7i: f32 = sIm[gbase + j + 56];

    let u1r: f32 = z1r * tw1r + z1i * tw1i; let u1i: f32 = z1i * tw1r - z1r * tw1i;
    let u2r: f32 = z2r * tw2r + z2i * tw2i; let u2i: f32 = z2i * tw2r - z2r * tw2i;
    let u3r: f32 = z3r * tw3r + z3i * tw3i; let u3i: f32 = z3i * tw3r - z3r * tw3i;
    let u4r: f32 = z4r * tw4r + z4i * tw4i; let u4i: f32 = z4i * tw4r - z4r * tw4i;
    let u5r: f32 = z5r * tw5r + z5i * tw5i; let u5i: f32 = z5i * tw5r - z5r * tw5i;
    let u6r: f32 = z6r * tw6r + z6i * tw6i; let u6i: f32 = z6i * tw6r - z6r * tw6i;
    let u7r: f32 = z7r * tw7r + z7i * tw7i; let u7i: f32 = z7i * tw7r - z7r * tw7i;

    let ja0r: f32 = u0r + u4r; let ja0i: f32 = u0i + u4i;
    let ja1r: f32 = u0r - u4r; let ja1i: f32 = u0i - u4i;
    let ja2r: f32 = u2r + u6r; let ja2i: f32 = u2i + u6i;
    let ja3r: f32 = u2r - u6r; let ja3i: f32 = u2i - u6i;
    let je0r: f32 = ja0r + ja2r; let je0i: f32 = ja0i + ja2i;
    let je2r: f32 = ja0r - ja2r; let je2i: f32 = ja0i - ja2i;
    let je1r: f32 = ja1r - ja3i; let je1i: f32 = ja1i + ja3r;
    let je3r: f32 = ja1r + ja3i; let je3i: f32 = ja1i - ja3r;

    let jb0r: f32 = u1r + u5r; let jb0i: f32 = u1i + u5i;
    let jb1r: f32 = u1r - u5r; let jb1i: f32 = u1i - u5i;
    let jb2r: f32 = u3r + u7r; let jb2i: f32 = u3i + u7i;
    let jb3r: f32 = u3r - u7r; let jb3i: f32 = u3i - u7i;
    let jo0r: f32 = jb0r + jb2r; let jo0i: f32 = jb0i + jb2i;
    let jo2r: f32 = jb0r - jb2r; let jo2i: f32 = jb0i - jb2i;
    let jo1r: f32 = jb1r - jb3i; let jo1i: f32 = jb1i + jb3r;
    let jo3r: f32 = jb1r + jb3i; let jo3i: f32 = jb1i - jb3r;

    let jt1r: f32 = c8 * (jo1r - jo1i);  let jt1i: f32 = c8 * (jo1i + jo1r);
    let jt2r: f32 = -jo2i;               let jt2i: f32 = jo2r;
    let jt3r: f32 = c8 * (-jo3r - jo3i); let jt3i: f32 = c8 * (jo3r - jo3i);

    sRe[gbase + j]      = je0r + jo0r; sIm[gbase + j]      = je0i + jo0i;
    sRe[gbase + j + 8]  = je1r + jt1r; sIm[gbase + j + 8]  = je1i + jt1i;
    sRe[gbase + j + 16] = je2r + jt2r; sIm[gbase + j + 16] = je2i + jt2i;
    sRe[gbase + j + 24] = je3r + jt3r; sIm[gbase + j + 24] = je3i + jt3i;
    sRe[gbase + j + 32] = je0r - jo0r; sIm[gbase + j + 32] = je0i - jo0i;
    sRe[gbase + j + 40] = je1r - jt1r; sIm[gbase + j + 40] = je1i - jt1i;
    sRe[gbase + j + 48] = je2r - jt2r; sIm[gbase + j + 48] = je2i - jt2i;
    sRe[gbase + j + 56] = je3r - jt3r; sIm[gbase + j + 56] = je3i - jt3i;
    gpu_barrier();

    // ---- INVERSE DIT STAGE 0 -> coalesced write back ----
    let v0r: f32 = sRe[sbase + ly];       let v0i: f32 = sIm[sbase + ly];
    let s1r: f32 = sRe[sbase + 65 + ly];  let s1i: f32 = sIm[sbase + 65 + ly];
    let s2r: f32 = sRe[sbase + 130 + ly]; let s2i: f32 = sIm[sbase + 130 + ly];
    let s3r: f32 = sRe[sbase + 195 + ly]; let s3i: f32 = sIm[sbase + 195 + ly];
    let s4r: f32 = sRe[sbase + 260 + ly]; let s4i: f32 = sIm[sbase + 260 + ly];
    let s5r: f32 = sRe[sbase + 325 + ly]; let s5i: f32 = sIm[sbase + 325 + ly];
    let s6r: f32 = sRe[sbase + 390 + ly]; let s6i: f32 = sIm[sbase + 390 + ly];
    let s7r: f32 = sRe[sbase + 455 + ly]; let s7i: f32 = sIm[sbase + 455 + ly];

    let v1r: f32 = s1r * w1r + s1i * w1i; let v1i: f32 = s1i * w1r - s1r * w1i;
    let v2r: f32 = s2r * w2r + s2i * w2i; let v2i: f32 = s2i * w2r - s2r * w2i;
    let v3r: f32 = s3r * w3r + s3i * w3i; let v3i: f32 = s3i * w3r - s3r * w3i;
    let v4r: f32 = s4r * w4r + s4i * w4i; let v4i: f32 = s4i * w4r - s4r * w4i;
    let v5r: f32 = s5r * w5r + s5i * w5i; let v5i: f32 = s5i * w5r - s5r * w5i;
    let v6r: f32 = s6r * w6r + s6i * w6i; let v6i: f32 = s6i * w6r - s6r * w6i;
    let v7r: f32 = s7r * w7r + s7i * w7i; let v7i: f32 = s7i * w7r - s7r * w7i;

    let ka0r: f32 = v0r + v4r; let ka0i: f32 = v0i + v4i;
    let ka1r: f32 = v0r - v4r; let ka1i: f32 = v0i - v4i;
    let ka2r: f32 = v2r + v6r; let ka2i: f32 = v2i + v6i;
    let ka3r: f32 = v2r - v6r; let ka3i: f32 = v2i - v6i;
    let ke0r: f32 = ka0r + ka2r; let ke0i: f32 = ka0i + ka2i;
    let ke2r: f32 = ka0r - ka2r; let ke2i: f32 = ka0i - ka2i;
    let ke1r: f32 = ka1r - ka3i; let ke1i: f32 = ka1i + ka3r;
    let ke3r: f32 = ka1r + ka3i; let ke3i: f32 = ka1i - ka3r;

    let kb0r: f32 = v1r + v5r; let kb0i: f32 = v1i + v5i;
    let kb1r: f32 = v1r - v5r; let kb1i: f32 = v1i - v5i;
    let kb2r: f32 = v3r + v7r; let kb2i: f32 = v3i + v7i;
    let kb3r: f32 = v3r - v7r; let kb3i: f32 = v3i - v7i;
    let ko0r: f32 = kb0r + kb2r; let ko0i: f32 = kb0i + kb2i;
    let ko2r: f32 = kb0r - kb2r; let ko2i: f32 = kb0i - kb2i;
    let ko1r: f32 = kb1r - kb3i; let ko1i: f32 = kb1i + kb3r;
    let ko3r: f32 = kb1r + kb3i; let ko3i: f32 = kb1i - kb3r;

    let kt1r: f32 = c8 * (ko1r - ko1i);  let kt1i: f32 = c8 * (ko1i + ko1r);
    let kt2r: f32 = -ko2i;               let kt2i: f32 = ko2r;
    let kt3r: f32 = c8 * (-ko3r - ko3i); let kt3i: f32 = c8 * (ko3r - ko3i);

    col_re[g0]          = (ke0r + ko0r) * inv512; col_im[g0]          = (ke0i + ko0i) * inv512;
    col_re[g0 + 32768]  = (ke1r + kt1r) * inv512; col_im[g0 + 32768]  = (ke1i + kt1i) * inv512;
    col_re[g0 + 65536]  = (ke2r + kt2r) * inv512; col_im[g0 + 65536]  = (ke2i + kt2i) * inv512;
    col_re[g0 + 98304]  = (ke3r + kt3r) * inv512; col_im[g0 + 98304]  = (ke3i + kt3i) * inv512;
    col_re[g0 + 131072] = (ke0r - ko0r) * inv512; col_im[g0 + 131072] = (ke0i - ko0i) * inv512;
    col_re[g0 + 163840] = (ke1r - kt1r) * inv512; col_im[g0 + 163840] = (ke1i - kt1i) * inv512;
    col_re[g0 + 196608] = (ke2r - kt2r) * inv512; col_im[g0 + 196608] = (ke2i - kt2i) * inv512;
    col_re[g0 + 229376] = (ke3r - kt3r) * inv512; col_im[g0 + 229376] = (ke3i - kt3i) * inv512;
}

// 3. FUSED Row-wise 512-pt Radix-8 DIT Inverse FFT + Cycle-Spinning 2D Haar + TV + Clamp + FISTA Momentum!
//    Eliminates `grad_re` VRAM round-trip and merges 2 dispatches into 1 (ONLY 3 dispatches per FISTA iter!).
//    params = [tau, tv_lam, beta, shift_f32, mode_zf (1 = zero-filled clamp only, 0 = full FISTA)]
fn row_ifft_prox(
    re_in: const f32[:],
    im_in: const f32[:],
    tw_re: const f32[:],
    tw_im: const f32[:],
    params: const f32[:],
    x_old: f32[:],
    z_re: f32[:],
) {
    gpu_workgroup(64, 2, 1);
    var sRe: f32[1040] = [0.0; 1040];
    var sIm: f32[1040] = [0.0; 1040];
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let sh: u32 = params[3] as u32;
    let y0_row: u32 = (gpu_wg_x() * 2 + sh) & 511;
    let y1_row: u32 = (y0_row + 1) & 511;
    let row: u32 = if ly == 0 { y0_row } else { y1_row };
    let sbase: u32 = ly * 520;
    let rbase: u32 = row * 512;
    let c8: f32 = 0.70710677;
    let inv512: f32 = 0.001953125;

    let grp: u32 = lx >> 3;
    let j: u32 = lx & 7;
    let gbase: u32 = sbase + grp * 65;
    let sub8: u32 = j << 3;

    // 100% COALESCED row-major load
    let i_off: u32 = rbase + lx;
    let k0r: f32 = re_in[i_off];       let k0i: f32 = im_in[i_off];
    let k1r: f32 = re_in[i_off + 64];  let k1i: f32 = im_in[i_off + 64];
    let k2r: f32 = re_in[i_off + 128]; let k2i: f32 = im_in[i_off + 128];
    let k3r: f32 = re_in[i_off + 192]; let k3i: f32 = im_in[i_off + 192];
    let k4r: f32 = re_in[i_off + 256]; let k4i: f32 = im_in[i_off + 256];
    let k5r: f32 = re_in[i_off + 320]; let k5i: f32 = im_in[i_off + 320];
    let k6r: f32 = re_in[i_off + 384]; let k6i: f32 = im_in[i_off + 384];
    let k7r: f32 = re_in[i_off + 448]; let k7i: f32 = im_in[i_off + 448];

    // Inverse DIT Stage 2
    let ia0r: f32 = k0r + k4r; let ia0i: f32 = k0i + k4i;
    let ia1r: f32 = k0r - k4r; let ia1i: f32 = k0i - k4i;
    let ia2r: f32 = k2r + k6r; let ia2i: f32 = k2i + k6i;
    let ia3r: f32 = k2r - k6r; let ia3i: f32 = k2i - k6i;
    let ie0r: f32 = ia0r + ia2r; let ie0i: f32 = ia0i + ia2i;
    let ie2r: f32 = ia0r - ia2r; let ie2i: f32 = ia0i - ia2i;
    let ie1r: f32 = ia1r - ia3i; let ie1i: f32 = ia1i + ia3r;
    let ie3r: f32 = ia1r + ia3i; let ie3i: f32 = ia1i - ia3r;

    let ib0r: f32 = k1r + k5r; let ib0i: f32 = k1i + k5i;
    let ib1r: f32 = k1r - k5r; let ib1i: f32 = k1i - k5i;
    let ib2r: f32 = k3r + k7r; let ib2i: f32 = k3i + k7i;
    let ib3r: f32 = k3r - k7r; let ib3i: f32 = k3i - k7i;
    let io0r: f32 = ib0r + ib2r; let io0i: f32 = ib0i + ib2i;
    let io2r: f32 = ib0r - ib2r; let io2i: f32 = ib0i - ib2i;
    let io1r: f32 = ib1r - ib3i; let io1i: f32 = ib1i + ib3r;
    let io3r: f32 = ib1r + ib3i; let io3i: f32 = ib1i - ib3r;

    let it1r: f32 = c8 * (io1r - io1i);  let it1i: f32 = c8 * (io1i + io1r);
    let it2r: f32 = -io2i;               let it2i: f32 = io2r;
    let it3r: f32 = c8 * (-io3r - io3i); let it3i: f32 = c8 * (io3r - io3i);

    sRe[gbase + sub8]     = ie0r + io0r; sIm[gbase + sub8]     = ie0i + io0i;
    sRe[gbase + sub8 + 1] = ie1r + it1r; sIm[gbase + sub8 + 1] = ie1i + it1i;
    sRe[gbase + sub8 + 2] = ie2r + it2r; sIm[gbase + sub8 + 2] = ie2i + it2i;
    sRe[gbase + sub8 + 3] = ie3r + it3r; sIm[gbase + sub8 + 3] = ie3i + it3i;
    sRe[gbase + sub8 + 4] = ie0r - io0r; sIm[gbase + sub8 + 4] = ie0i - io0i;
    sRe[gbase + sub8 + 5] = ie1r - it1r; sIm[gbase + sub8 + 5] = ie1i - it1i;
    sRe[gbase + sub8 + 6] = ie2r - it2r; sIm[gbase + sub8 + 6] = ie2i - it2i;
    sRe[gbase + sub8 + 7] = ie3r - it3r; sIm[gbase + sub8 + 7] = ie3i - it3i;
    gpu_barrier();

    // Inverse DIT Stage 1
    let j8: u32 = j << 3;
    let tw1r: f32 = tw_re[j8];     let tw1i: f32 = tw_im[j8];
    let tw2r: f32 = tw_re[j8 * 2]; let tw2i: f32 = tw_im[j8 * 2];
    let tw3r: f32 = tw_re[j8 * 3]; let tw3i: f32 = tw_im[j8 * 3];
    let tw4r: f32 = tw_re[j8 * 4]; let tw4i: f32 = tw_im[j8 * 4];
    let tw5r: f32 = tw_re[j8 * 5]; let tw5i: f32 = tw_im[j8 * 5];
    let tw6r: f32 = tw_re[j8 * 6]; let tw6i: f32 = tw_im[j8 * 6];
    let tw7r: f32 = tw_re[j8 * 7]; let tw7i: f32 = tw_im[j8 * 7];

    let u0r: f32 = sRe[gbase + j];      let u0i: f32 = sIm[gbase + j];
    let z1r: f32 = sRe[gbase + j + 8];  let z1i: f32 = sIm[gbase + j + 8];
    let z2r: f32 = sRe[gbase + j + 16]; let z2i: f32 = sIm[gbase + j + 16];
    let z3r: f32 = sRe[gbase + j + 24]; let z3i: f32 = sIm[gbase + j + 24];
    let z4r: f32 = sRe[gbase + j + 32]; let z4i: f32 = sIm[gbase + j + 32];
    let z5r: f32 = sRe[gbase + j + 40]; let z5i: f32 = sIm[gbase + j + 40];
    let z6r: f32 = sRe[gbase + j + 48]; let z6i: f32 = sIm[gbase + j + 48];
    let z7r: f32 = sRe[gbase + j + 56]; let z7i: f32 = sIm[gbase + j + 56];

    let u1r: f32 = z1r * tw1r + z1i * tw1i; let u1i: f32 = z1i * tw1r - z1r * tw1i;
    let u2r: f32 = z2r * tw2r + z2i * tw2i; let u2i: f32 = z2i * tw2r - z2r * tw2i;
    let u3r: f32 = z3r * tw3r + z3i * tw3i; let u3i: f32 = z3i * tw3r - z3r * tw3i;
    let u4r: f32 = z4r * tw4r + z4i * tw4i; let u4i: f32 = z4i * tw4r - z4r * tw4i;
    let u5r: f32 = z5r * tw5r + z5i * tw5i; let u5i: f32 = z5i * tw5r - z5r * tw5i;
    let u6r: f32 = z6r * tw6r + z6i * tw6i; let u6i: f32 = z6i * tw6r - z6r * tw6i;
    let u7r: f32 = z7r * tw7r + z7i * tw7i; let u7i: f32 = z7i * tw7r - z7r * tw7i;

    let ja0r: f32 = u0r + u4r; let ja0i: f32 = u0i + u4i;
    let ja1r: f32 = u0r - u4r; let ja1i: f32 = u0i - u4i;
    let ja2r: f32 = u2r + u6r; let ja2i: f32 = u2i + u6i;
    let ja3r: f32 = u2r - u6r; let ja3i: f32 = u2i - u6i;
    let je0r: f32 = ja0r + ja2r; let je0i: f32 = ja0i + ja2i;
    let je2r: f32 = ja0r - ja2r; let je2i: f32 = ja0i - ja2i;
    let je1r: f32 = ja1r - ja3i; let je1i: f32 = ja1i + ja3r;
    let je3r: f32 = ja1r + ja3i; let je3i: f32 = ja1i - ja3r;

    let jb0r: f32 = u1r + u5r; let jb0i: f32 = u1i + u5i;
    let jb1r: f32 = u1r - u5r; let jb1i: f32 = u1i - u5i;
    let jb2r: f32 = u3r + u7r; let jb2i: f32 = u3i + u7i;
    let jb3r: f32 = u3r - u7r; let jb3i: f32 = u3i - u7i;
    let jo0r: f32 = jb0r + jb2r; let jo0i: f32 = jb0i + jb2i;
    let jo2r: f32 = jb0r - jb2r; let jo2i: f32 = jb0i - jb2i;
    let jo1r: f32 = jb1r - jb3i; let jo1i: f32 = jb1i + jb3r;
    let jo3r: f32 = jb1r + jb3i; let jo3i: f32 = jb1i - jb3r;

    let jt1r: f32 = c8 * (jo1r - jo1i);  let jt1i: f32 = c8 * (jo1i + jo1r);
    let jt2r: f32 = -jo2i;               let jt2i: f32 = jo2r;
    let jt3r: f32 = c8 * (-jo3r - jo3i); let jt3i: f32 = c8 * (jo3r - jo3i);

    sRe[gbase + j]      = je0r + jo0r; sIm[gbase + j]      = je0i + jo0i;
    sRe[gbase + j + 8]  = je1r + jt1r; sIm[gbase + j + 8]  = je1i + jt1i;
    sRe[gbase + j + 16] = je2r + jt2r; sIm[gbase + j + 16] = je2i + jt2i;
    sRe[gbase + j + 24] = je3r + jt3r; sIm[gbase + j + 24] = je3i + jt3i;
    sRe[gbase + j + 32] = je0r - jo0r; sIm[gbase + j + 32] = je0i - jo0i;
    sRe[gbase + j + 40] = je1r - jt1r; sIm[gbase + j + 40] = je1i - jt1i;
    sRe[gbase + j + 48] = je2r - jt2r; sIm[gbase + j + 48] = je2i - jt2i;
    sRe[gbase + j + 56] = je3r - jt3r; sIm[gbase + j + 56] = je3i - jt3i;
    gpu_barrier();

    // Inverse DIT Stage 0 -> real part into sRe[ly * 512 + ...]
    let w1r: f32 = tw_re[lx];     let w1i: f32 = tw_im[lx];
    let w2r: f32 = tw_re[lx * 2]; let w2i: f32 = tw_im[lx * 2];
    let w3r: f32 = tw_re[lx * 3]; let w3i: f32 = tw_im[lx * 3];
    let w4r: f32 = tw_re[lx * 4]; let w4i: f32 = tw_im[lx * 4];
    let w5r: f32 = tw_re[lx * 5]; let w5i: f32 = tw_im[lx * 5];
    let w6r: f32 = tw_re[lx * 6]; let w6i: f32 = tw_im[lx * 6];
    let w7r: f32 = tw_re[lx * 7]; let w7i: f32 = tw_im[lx * 7];

    let v0r: f32 = sRe[sbase + lx];
    let s1r: f32 = sRe[sbase + 65 + lx];  let s1i: f32 = sIm[sbase + 65 + lx];
    let s2r: f32 = sRe[sbase + 130 + lx]; let s2i: f32 = sIm[sbase + 130 + lx];
    let s3r: f32 = sRe[sbase + 195 + lx]; let s3i: f32 = sIm[sbase + 195 + lx];
    let s4r: f32 = sRe[sbase + 260 + lx]; let s4i: f32 = sIm[sbase + 260 + lx];
    let s5r: f32 = sRe[sbase + 325 + lx]; let s5i: f32 = sIm[sbase + 325 + lx];
    let s6r: f32 = sRe[sbase + 390 + lx]; let s6i: f32 = sIm[sbase + 390 + lx];
    let s7r: f32 = sRe[sbase + 455 + lx]; let s7i: f32 = sIm[sbase + 455 + lx];

    let v1r: f32 = s1r * w1r + s1i * w1i; let v1i: f32 = s1i * w1r - s1r * w1i;
    let v2r: f32 = s2r * w2r + s2i * w2i; let v2i: f32 = s2i * w2r - s2r * w2i;
    let v3r: f32 = s3r * w3r + s3i * w3i; let v3i: f32 = s3i * w3r - s3r * w3i;
    let v4r: f32 = s4r * w4r + s4i * w4i;
    let v5r: f32 = s5r * w5r + s5i * w5i; let v5i: f32 = s5i * w5r - s5r * w5i;
    let v6r: f32 = s6r * w6r + s6i * w6i; let v6i: f32 = s6i * w6r - s6r * w6i;
    let v7r: f32 = s7r * w7r + s7i * w7i; let v7i: f32 = s7i * w7r - s7r * w7i;

    let ka0r: f32 = v0r + v4r;
    let ka1r: f32 = v0r - v4r;
    let ka2r: f32 = v2r + v6r;
    let ka3i: f32 = v2i - v6i;
    let ke0r: f32 = ka0r + ka2r;
    let ke2r: f32 = ka0r - ka2r;
    let ke1r: f32 = ka1r - ka3i;
    let ke3r: f32 = ka1r + ka3i;

    let kb0r: f32 = v1r + v5r;
    let kb1r: f32 = v1r - v5r; let kb1i: f32 = v1i - v5i;
    let kb2r: f32 = v3r + v7r; let kb2i: f32 = v3i + v7i;
    let kb3r: f32 = v3r - v7r; let kb3i: f32 = v3i - v7i;
    let ko0r: f32 = kb0r + kb2r;
    let ko2i: f32 = (v1i + v5i) - kb2i;
    let ko1r: f32 = kb1r - kb3i; let ko1i: f32 = kb1i + kb3r;
    let ko3r: f32 = kb1r + kb3i; let ko3i: f32 = kb1i - kb3r;

    let kt1r: f32 = c8 * (ko1r - ko1i);
    let kt2r: f32 = -ko2i;
    let kt3r: f32 = c8 * (-ko3r - ko3i);

    let g0_v: f32 = (ke0r + ko0r) * inv512;
    let g1_v: f32 = (ke1r + kt1r) * inv512;
    let g2_v: f32 = (ke2r + kt2r) * inv512;
    let g3_v: f32 = (ke3r + kt3r) * inv512;
    let g4_v: f32 = (ke0r - ko0r) * inv512;
    let g5_v: f32 = (ke1r - kt1r) * inv512;
    let g6_v: f32 = (ke2r - kt2r) * inv512;
    let g7_v: f32 = (ke3r - kt3r) * inv512;

    if params[4] > 0.5 {
        // Zero-filled initialization mode: write clamped magnitude directly to x_old and z_re
        let c0: f32 = mri_mag_clamp(g0_v); x_old[i_off]       = c0; z_re[i_off]       = c0;
        let c1: f32 = mri_mag_clamp(g1_v); x_old[i_off + 64]  = c1; z_re[i_off + 64]  = c1;
        let c2: f32 = mri_mag_clamp(g2_v); x_old[i_off + 128] = c2; z_re[i_off + 128] = c2;
        let c3: f32 = mri_mag_clamp(g3_v); x_old[i_off + 192] = c3; z_re[i_off + 192] = c3;
        let c4: f32 = mri_mag_clamp(g4_v); x_old[i_off + 256] = c4; z_re[i_off + 256] = c4;
        let c5: f32 = mri_mag_clamp(g5_v); x_old[i_off + 320] = c5; z_re[i_off + 320] = c5;
        let c6: f32 = mri_mag_clamp(g6_v); x_old[i_off + 384] = c6; z_re[i_off + 384] = c6;
        let c7: f32 = mri_mag_clamp(g7_v); x_old[i_off + 448] = c7; z_re[i_off + 448] = c7;
        return;
    }

    // Barrier before reusing sIm (all warps finished reading sIm in Stage 0 above)
    gpu_barrier();
    let o_row: u32 = ly * 512;
    sIm[o_row + lx]       = g0_v;
    sIm[o_row + lx + 64]  = g1_v;
    sIm[o_row + lx + 128] = g2_v;
    sIm[o_row + lx + 192] = g3_v;
    sIm[o_row + lx + 256] = g4_v;
    sIm[o_row + lx + 320] = g5_v;
    sIm[o_row + lx + 384] = g6_v;
    sIm[o_row + lx + 448] = g7_v;
    gpu_barrier();

    // Fused 2x2 Cycle-Spinning Haar + TV + Clamp + FISTA Momentum (128 threads x 2 blocks = 256 blocks)
    let tau: f32 = params[0];
    let tv_lam: f32 = params[1];
    let beta: f32 = params[2];
    let tid: u32 = ly * 64 + lx;
    let r0_off: u32 = y0_row * 512;
    let r1_off: u32 = y1_row * 512;

    for p in 0..2 {
        let bx: u32 = tid + (p as u32) * 128;
        let x0: u32 = (bx * 2 + sh) & 511;
        let x1: u32 = (x0 + 1) & 511;

        let a00: f32 = sIm[x0];
        let a01: f32 = sIm[x1];
        let a10: f32 = sIm[512 + x0];
        let a11: f32 = sIm[512 + x1];

        let r0_lo: f32 = mri_haar_lo(a00, a01);
        let r0_hi: f32 = mri_haar_hi(a00, a01);
        let r1_lo: f32 = mri_haar_lo(a10, a11);
        let r1_hi: f32 = mri_haar_hi(a10, a11);

        let ll: f32 = mri_haar_lo(r0_lo, r1_lo);
        let lh: f32 = mri_haar_hi(r0_lo, r1_lo);
        let hl: f32 = mri_haar_lo(r0_hi, r1_hi);
        let hh: f32 = mri_haar_hi(r0_hi, r1_hi);

        let lh_s: f32 = mri_soft_thresh(lh, tau);
        let hl_s: f32 = mri_soft_thresh(hl, tau);
        let hh_s: f32 = mri_soft_thresh(hh, tau);

        let ir0_lo: f32 = mri_haar_lo(ll, lh_s);
        let ir1_lo: f32 = mri_haar_hi(ll, lh_s);
        let ir0_hi: f32 = mri_haar_lo(hl_s, hh_s);
        let ir1_hi: f32 = mri_haar_hi(hl_s, hh_s);

        let b00: f32 = mri_haar_lo(ir0_lo, ir0_hi);
        let b01: f32 = mri_haar_hi(ir0_lo, ir0_hi);
        let b10: f32 = mri_haar_lo(ir1_lo, ir1_hi);
        let b11: f32 = mri_haar_hi(ir1_lo, ir1_hi);

        let avg: f32 = 0.25 * (b00 + b01 + b10 + b11);
        let c00: f32 = mri_mag_clamp(mri_tv_step(b00, avg - b00, tv_lam));
        let c01: f32 = mri_mag_clamp(mri_tv_step(b01, avg - b01, tv_lam));
        let c10: f32 = mri_mag_clamp(mri_tv_step(b10, avg - b10, tv_lam));
        let c11: f32 = mri_mag_clamp(mri_tv_step(b11, avg - b11, tv_lam));

        let idx00: u32 = r0_off + x0;
        let idx01: u32 = r0_off + x1;
        let idx10: u32 = r1_off + x0;
        let idx11: u32 = r1_off + x1;

        let o00: f32 = x_old[idx00];
        let o01: f32 = x_old[idx01];
        let o10: f32 = x_old[idx10];
        let o11: f32 = x_old[idx11];

        x_old[idx00] = c00;
        x_old[idx01] = c01;
        x_old[idx10] = c10;
        x_old[idx11] = c11;

        z_re[idx00] = mri_nesterov_extrap(c00, o00, beta);
        z_re[idx01] = mri_nesterov_extrap(c01, o01, beta);
        z_re[idx10] = mri_nesterov_extrap(c10, o10, beta);
        z_re[idx11] = mri_nesterov_extrap(c11, o11, beta);
    }
}
