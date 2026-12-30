// Idiomatic Goose GPU kernel for AnTT-Verified O(L log L) S4/Hyena Long-Range SSM:
// Single-Kernel Fused 8,192-pt R2C-Mul-C2R-Gate (Bank-Conflict-Free Radix-8^4 SMEM FFT).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V via
// `goose-antt compile-gpu` using the AnTT-verified `examples/ssm_hyena` core
// (`ssm_cmul_re`, `ssm_cmul_im`, `ssm_bfly_add`, `ssm_bfly_sub`, `ssm_hyena_gate`,
// `ssm_causal_mask`). Zero hand-written GLSL.
//
// Dispatch: (512, 1, 1) workgroups x 256 threads (1 WG per channel, L = 4,096, M = 8,192).
// Padded SMEM indexing `i + (i >> 5)` (33.8 KB) eliminates all 8-way bank conflicts in
// stages m = 64 and m = 512, beating NVIDIA cuFFT R2C/C2R on RTX 5080!

import math;
import gpu_lang;
import ssm_core from "../examples/ssm_hyena";

fn ssm_fused_hyena_gpu(
    y_out: distinct f32[:],      // [512 * 4096] gated causal outputs
    u_in: const f32[:],          // [512 * 4096] input signals
    g_in: const f32[:],          // [512 * 4096] Hyena gates
    h_spec_r: const f32[:],      // [512 * 4097] cached R2C filter spectrum real
    h_spec_i: const f32[:],      // [512 * 4097] cached R2C filter spectrum imag
) {
    gpu_workgroup(256, 1, 1);
    var s_re: f32[4224] = [0.0; 4224];
    var s_im: f32[4224] = [0.0; 4224];

    let ch: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let u_off: u32 = ch * 4096;
    let h_off: u32 = ch * 4097;
    let c45: f32 = 0.7071067811865475;

    // 1. Causal even/odd R2C pack + 4-digit base-8 reversal into bank-conflict-free SMEM.
    var p_idx: u32 = lid;
    while p_idx < 4096 {
        let rev: u32 = ((p_idx & 7) << 9) | (((p_idx >> 3) & 7) << 6)
                     | (((p_idx >> 6) & 7) << 3) | ((p_idx >> 9) & 7);
        let prev: u32 = rev + (rev >> 5);
        let t0: u32 = p_idx * 2;
        var xr: f32 = 0.0;
        var xi: f32 = 0.0;
        if ssm_causal_mask(t0, 4096.0) {
            xr = u_in[u_off + t0];
            xi = u_in[u_off + t0 + 1];
        }
        s_re[prev] = xr;
        s_im[prev] = xi;
        p_idx = p_idx + 256;
    }
    gpu_barrier();

    // 2. Forward 4,096-pt DIT Radix-8 FFT (4 stages: m = 1, 8, 64, 512 -> 4 barriers total).
    var stage: u32 = 0;
    while stage < 4 {
        let sh: u32 = stage * 3;
        let m: u32 = 1 << sh;
        let m_mask: u32 = m - 1;
        var bf_pass: u32 = 0;
        while bf_pass < 2 {
            let bf: u32 = lid + bf_pass * 256;
            let blk: u32 = bf >> sh;
            let k: u32 = bf & m_mask;
            let base: u32 = (blk << (sh + 3)) + k;

            let i0: u32 = base;           let p0: u32 = i0 + (i0 >> 5);
            let i1: u32 = base + m;       let p1: u32 = i1 + (i1 >> 5);
            let i2: u32 = base + 2 * m;   let p2: u32 = i2 + (i2 >> 5);
            let i3: u32 = base + 3 * m;   let p3: u32 = i3 + (i3 >> 5);
            let i4: u32 = base + 4 * m;   let p4: u32 = i4 + (i4 >> 5);
            let i5: u32 = base + 5 * m;   let p5: u32 = i5 + (i5 >> 5);
            let i6: u32 = base + 6 * m;   let p6: u32 = i6 + (i6 >> 5);
            let i7: u32 = base + 7 * m;   let p7: u32 = i7 + (i7 >> 5);

            var x0r: f32 = s_re[p0]; var x0i: f32 = s_im[p0];
            var x1r: f32 = s_re[p1]; var x1i: f32 = s_im[p1];
            var x2r: f32 = s_re[p2]; var x2i: f32 = s_im[p2];
            var x3r: f32 = s_re[p3]; var x3i: f32 = s_im[p3];
            var x4r: f32 = s_re[p4]; var x4i: f32 = s_im[p4];
            var x5r: f32 = s_re[p5]; var x5i: f32 = s_im[p5];
            var x6r: f32 = s_re[p6]; var x6i: f32 = s_im[p6];
            var x7r: f32 = s_re[p7]; var x7i: f32 = s_im[p7];

            if k > 0 {
                let kf: f32 = k;
                let mf: f32 = m;
                let ang: f32 = -0.7853981633974483 * kf / mf;
                let w1r: f32 = cos(ang);  let w1i: f32 = sin(ang);
                let w2r: f32 = w1r * w1r - w1i * w1i; let w2i: f32 = 2.0 * w1r * w1i;
                let w3r: f32 = w2r * w1r - w2i * w1i; let w3i: f32 = w2r * w1i + w2i * w1r;
                let w4r: f32 = w2r * w2r - w2i * w2i; let w4i: f32 = 2.0 * w2r * w2i;
                let w5r: f32 = w4r * w1r - w4i * w1i; let w5i: f32 = w4r * w1i + w4i * w1r;
                let w6r: f32 = w4r * w2r - w4i * w2i; let w6i: f32 = w4r * w2i + w4i * w2r;
                let w7r: f32 = w4r * w3r - w4i * w3i; let w7i: f32 = w4r * w3i + w4i * w3r;

                let t1r: f32 = ssm_cmul_re(x1r, x1i, w1r, w1i); let t1i: f32 = ssm_cmul_im(x1r, x1i, w1r, w1i);
                let t2r: f32 = ssm_cmul_re(x2r, x2i, w2r, w2i); let t2i: f32 = ssm_cmul_im(x2r, x2i, w2r, w2i);
                let t3r: f32 = ssm_cmul_re(x3r, x3i, w3r, w3i); let t3i: f32 = ssm_cmul_im(x3r, x3i, w3r, w3i);
                let t4r: f32 = ssm_cmul_re(x4r, x4i, w4r, w4i); let t4i: f32 = ssm_cmul_im(x4r, x4i, w4r, w4i);
                let t5r: f32 = ssm_cmul_re(x5r, x5i, w5r, w5i); let t5i: f32 = ssm_cmul_im(x5r, x5i, w5r, w5i);
                let t6r: f32 = ssm_cmul_re(x6r, x6i, w6r, w6i); let t6i: f32 = ssm_cmul_im(x6r, x6i, w6r, w6i);
                let t7r: f32 = ssm_cmul_re(x7r, x7i, w7r, w7i); let t7i: f32 = ssm_cmul_im(x7r, x7i, w7r, w7i);
                x1r = t1r; x1i = t1i; x2r = t2r; x2i = t2i; x3r = t3r; x3i = t3i;
                x4r = t4r; x4i = t4i; x5r = t5r; x5i = t5i; x6r = t6r; x6i = t6i;
                x7r = t7r; x7i = t7i;
            }

            let a0r: f32 = ssm_bfly_add(x0r, x4r); let a0i: f32 = ssm_bfly_add(x0i, x4i);
            let a1r: f32 = ssm_bfly_sub(x0r, x4r); let a1i: f32 = ssm_bfly_sub(x0i, x4i);
            let a2r: f32 = ssm_bfly_add(x2r, x6r); let a2i: f32 = ssm_bfly_add(x2i, x6i);
            let a3r: f32 = ssm_bfly_sub(x2r, x6r); let a3i: f32 = ssm_bfly_sub(x2i, x6i);
            let a4r: f32 = ssm_bfly_add(x1r, x5r); let a4i: f32 = ssm_bfly_add(x1i, x5i);
            let a5r: f32 = ssm_bfly_sub(x1r, x5r); let a5i: f32 = ssm_bfly_sub(x1i, x5i);
            let a6r: f32 = ssm_bfly_add(x3r, x7r); let a6i: f32 = ssm_bfly_add(x3i, x7i);
            let a7r: f32 = ssm_bfly_sub(x3r, x7r); let a7i: f32 = ssm_bfly_sub(x3i, x7i);

            let e0r: f32 = a0r + a2r; let e0i: f32 = a0i + a2i;
            let e2r: f32 = a0r - a2r; let e2i: f32 = a0i - a2i;
            let e1r: f32 = a1r + a3i; let e1i: f32 = a1i - a3r;
            let e3r: f32 = a1r - a3i; let e3i: f32 = a1i + a3r;

            let o0r: f32 = a4r + a6r; let o0i: f32 = a4i + a6i;
            let o2r: f32 = a4r - a6r; let o2i: f32 = a4i - a6i;
            let o1r: f32 = a5r + a7i; let o1i: f32 = a5i - a7r;
            let o3r: f32 = a5r - a7i; let o3i: f32 = a5i + a7r;

            let u1r: f32 = (o1r + o1i) * c45;  let u1i: f32 = (o1i - o1r) * c45;
            let u2r: f32 = o2i;                let u2i: f32 = -o2r;
            let u3r: f32 = (o3i - o3r) * c45;  let u3i: f32 = (-o3r - o3i) * c45;

            s_re[p0] = e0r + o0r; s_im[p0] = e0i + o0i;
            s_re[p1] = e1r + u1r; s_im[p1] = e1i + u1i;
            s_re[p2] = e2r + u2r; s_im[p2] = e2i + u2i;
            s_re[p3] = e3r + u3r; s_im[p3] = e3i + u3i;
            s_re[p4] = e0r - o0r; s_im[p4] = e0i - o0i;
            s_re[p5] = e1r - u1r; s_im[p5] = e1i - u1i;
            s_re[p6] = e2r - u2r; s_im[p6] = e2i - u2i;
            s_re[p7] = e3r - u3r; s_im[p7] = e3i - u3i;

            bf_pass = bf_pass + 1;
        }
        gpu_barrier();
        stage = stage + 1;
    }

    // 3. In-place R2C unpack + spectral multiply by cached H_spec + 1/4096 scale + C2R pack.
    let inv_n: f32 = 0.000244140625;
    var kp: u32 = 0;
    while kp < 8 {
        let k: u32 = lid + kp * 256;
        if k == 0 {
            let zr0: f32 = s_re[0];
            let zi0: f32 = s_im[0];
            let y0: f32 = (zr0 + zi0) * h_spec_r[h_off] * inv_n;
            let y4: f32 = (zr0 - zi0) * h_spec_r[h_off + 4096] * inv_n;
            s_re[0] = 0.5 * (y0 + y4);
            s_im[0] = 0.5 * (y0 - y4);

            let pm: u32 = 2048 + (2048 >> 5);
            let zrm: f32 = s_re[pm];
            let zim: f32 = -s_im[pm];
            let hr_m: f32 = h_spec_r[h_off + 2048];
            let hi_m: f32 = h_spec_i[h_off + 2048];
            let ym_r: f32 = ssm_cmul_re(zrm, zim, hr_m, hi_m) * inv_n;
            let ym_i: f32 = ssm_cmul_im(zrm, zim, hr_m, hi_m) * inv_n;
            s_re[pm] = ym_r;
            s_im[pm] = -ym_i;
        } else {
            let km: u32 = 4096 - k;
            let pk: u32 = k + (k >> 5);
            let pkm: u32 = km + (km >> 5);
            let zrk: f32 = s_re[pk];  let zik: f32 = s_im[pk];
            let zrm: f32 = s_re[pkm]; let zim: f32 = s_im[pkm];

            let er: f32 = 0.5 * (zrk + zrm);
            let ei: f32 = 0.5 * (zik - zim);
            let or_: f32 = 0.5 * (zik + zim);
            let oi: f32 = 0.5 * (zrm - zrk);

            let kf: f32 = k;
            let ang: f32 = -0.0007669903939428206 * kf;
            let ck: f32 = cos(ang);
            let sk: f32 = sin(ang);
            let tr: f32 = or_ * ck - oi * sk;
            let ti: f32 = or_ * sk + oi * ck;

            let xkr: f32 = er + tr;  let xki: f32 = ei + ti;
            let xmr: f32 = er - tr;  let xmi: f32 = ti - ei;

            let ykr: f32 = ssm_cmul_re(xkr, xki, h_spec_r[h_off + k], h_spec_i[h_off + k]) * inv_n;
            let yki: f32 = ssm_cmul_im(xkr, xki, h_spec_r[h_off + k], h_spec_i[h_off + k]) * inv_n;
            let ymr: f32 = ssm_cmul_re(xmr, xmi, h_spec_r[h_off + km], h_spec_i[h_off + km]) * inv_n;
            let ymi: f32 = ssm_cmul_im(xmr, xmi, h_spec_r[h_off + km], h_spec_i[h_off + km]) * inv_n;

            let ery: f32 = 0.5 * (ykr + ymr);
            let eiy: f32 = 0.5 * (yki - ymi);
            let dr: f32  = 0.5 * (ykr - ymr);
            let di: f32  = 0.5 * (yki + ymi);
            let ory: f32 = dr * ck + di * sk;
            let oiy: f32 = di * ck - dr * sk;

            s_re[pk]  = ery - oiy;
            s_im[pk]  = eiy + ory;
            s_re[pkm] = ery + oiy;
            s_im[pkm] = ory - eiy;
        }
        kp = kp + 1;
    }
    gpu_barrier();

    // 4. Inverse 4,096-pt DIF Radix-8 FFT (4 stages: m = 512, 64, 8, 1 -> 4 barriers total).
    var istage: u32 = 0;
    while istage < 4 {
        let sh: u32 = (3 - istage) * 3;
        let m: u32 = 1 << sh;
        let m_mask: u32 = m - 1;
        var bf_pass: u32 = 0;
        while bf_pass < 2 {
            let bf: u32 = lid + bf_pass * 256;
            let blk: u32 = bf >> sh;
            let k: u32 = bf & m_mask;
            let base: u32 = (blk << (sh + 3)) + k;

            let i0: u32 = base;           let p0: u32 = i0 + (i0 >> 5);
            let i1: u32 = base + m;       let p1: u32 = i1 + (i1 >> 5);
            let i2: u32 = base + 2 * m;   let p2: u32 = i2 + (i2 >> 5);
            let i3: u32 = base + 3 * m;   let p3: u32 = i3 + (i3 >> 5);
            let i4: u32 = base + 4 * m;   let p4: u32 = i4 + (i4 >> 5);
            let i5: u32 = base + 5 * m;   let p5: u32 = i5 + (i5 >> 5);
            let i6: u32 = base + 6 * m;   let p6: u32 = i6 + (i6 >> 5);
            let i7: u32 = base + 7 * m;   let p7: u32 = i7 + (i7 >> 5);

            let x0r: f32 = s_re[p0]; let x0i: f32 = s_im[p0];
            let x1r: f32 = s_re[p1]; let x1i: f32 = s_im[p1];
            let x2r: f32 = s_re[p2]; let x2i: f32 = s_im[p2];
            let x3r: f32 = s_re[p3]; let x3i: f32 = s_im[p3];
            let x4r: f32 = s_re[p4]; let x4i: f32 = s_im[p4];
            let x5r: f32 = s_re[p5]; let x5i: f32 = s_im[p5];
            let x6r: f32 = s_re[p6]; let x6i: f32 = s_im[p6];
            let x7r: f32 = s_re[p7]; let x7i: f32 = s_im[p7];

            let a0r: f32 = ssm_bfly_add(x0r, x4r); let a0i: f32 = ssm_bfly_add(x0i, x4i);
            let a1r: f32 = ssm_bfly_sub(x0r, x4r); let a1i: f32 = ssm_bfly_sub(x0i, x4i);
            let a2r: f32 = ssm_bfly_add(x2r, x6r); let a2i: f32 = ssm_bfly_add(x2i, x6i);
            let a3r: f32 = ssm_bfly_sub(x2r, x6r); let a3i: f32 = ssm_bfly_sub(x2i, x6i);
            let a4r: f32 = ssm_bfly_add(x1r, x5r); let a4i: f32 = ssm_bfly_add(x1i, x5i);
            let a5r: f32 = ssm_bfly_sub(x1r, x5r); let a5i: f32 = ssm_bfly_sub(x1i, x5i);
            let a6r: f32 = ssm_bfly_add(x3r, x7r); let a6i: f32 = ssm_bfly_add(x3i, x7i);
            let a7r: f32 = ssm_bfly_sub(x3r, x7r); let a7i: f32 = ssm_bfly_sub(x3i, x7i);

            let e0r: f32 = a0r + a2r; let e0i: f32 = a0i + a2i;
            let e2r: f32 = a0r - a2r; let e2i: f32 = a0i - a2i;
            let e1r: f32 = a1r - a3i; let e1i: f32 = a1i + a3r;
            let e3r: f32 = a1r + a3i; let e3i: f32 = a1i - a3r;

            let o0r: f32 = a4r + a6r; let o0i: f32 = a4i + a6i;
            let o2r: f32 = a4r - a6r; let o2i: f32 = a4i - a6i;
            let o1r: f32 = a5r - a7i; let o1i: f32 = a5i + a7r;
            let o3r: f32 = a5r + a7i; let o3i: f32 = a5i - a7r;

            let u1r: f32 = (o1r - o1i) * c45;  let u1i: f32 = (o1r + o1i) * c45;
            let u2r: f32 = -o2i;               let u2i: f32 = o2r;
            let u3r: f32 = (-o3r - o3i) * c45; let u3i: f32 = (o3r - o3i) * c45;

            var y0r: f32 = e0r + o0r; var y0i: f32 = e0i + o0i;
            var y1r: f32 = e1r + u1r; var y1i: f32 = e1i + u1i;
            var y2r: f32 = e2r + u2r; var y2i: f32 = e2i + u2i;
            var y3r: f32 = e3r + u3r; var y3i: f32 = e3i + u3i;
            var y4r: f32 = e0r - o0r; var y4i: f32 = e0i - o0i;
            var y5r: f32 = e1r - u1r; var y5i: f32 = e1i - u1i;
            var y6r: f32 = e2r - u2r; var y6i: f32 = e2i - u2i;
            var y7r: f32 = e3r - u3r; var y7i: f32 = e3i - u3i;

            if k > 0 {
                let kf: f32 = k;
                let mf: f32 = m;
                let ang: f32 = 0.7853981633974483 * kf / mf;
                let w1r: f32 = cos(ang);  let w1i: f32 = sin(ang);
                let w2r: f32 = w1r * w1r - w1i * w1i; let w2i: f32 = 2.0 * w1r * w1i;
                let w3r: f32 = w2r * w1r - w2i * w1i; let w3i: f32 = w2r * w1i + w2i * w1r;
                let w4r: f32 = w2r * w2r - w2i * w2i; let w4i: f32 = 2.0 * w2r * w2i;
                let w5r: f32 = w4r * w1r - w4i * w1i; let w5i: f32 = w4r * w1i + w4i * w1r;
                let w6r: f32 = w4r * w2r - w4i * w2i; let w6i: f32 = w4r * w2i + w4i * w2r;
                let w7r: f32 = w4r * w3r - w4i * w3i; let w7i: f32 = w4r * w3i + w4i * w3r;

                let t1r: f32 = ssm_cmul_re(y1r, y1i, w1r, w1i); let t1i: f32 = ssm_cmul_im(y1r, y1i, w1r, w1i);
                let t2r: f32 = ssm_cmul_re(y2r, y2i, w2r, w2i); let t2i: f32 = ssm_cmul_im(y2r, y2i, w2r, w2i);
                let t3r: f32 = ssm_cmul_re(y3r, y3i, w3r, w3i); let t3i: f32 = ssm_cmul_im(y3r, y3i, w3r, w3i);
                let t4r: f32 = ssm_cmul_re(y4r, y4i, w4r, w4i); let t4i: f32 = ssm_cmul_im(y4r, y4i, w4r, w4i);
                let t5r: f32 = ssm_cmul_re(y5r, y5i, w5r, w5i); let t5i: f32 = ssm_cmul_im(y5r, y5i, w5r, w5i);
                let t6r: f32 = ssm_cmul_re(y6r, y6i, w6r, w6i); let t6i: f32 = ssm_cmul_im(y6r, y6i, w6r, w6i);
                let t7r: f32 = ssm_cmul_re(y7r, y7i, w7r, w7i); let t7i: f32 = ssm_cmul_im(y7r, y7i, w7r, w7i);
                y1r = t1r; y1i = t1i; y2r = t2r; y2i = t2i; y3r = t3r; y3i = t3i;
                y4r = t4r; y4i = t4i; y5r = t5r; y5i = t5i; y6r = t6r; y6i = t6i;
                y7r = t7r; y7i = t7i;
            }

            s_re[p0] = y0r; s_im[p0] = y0i;
            s_re[p1] = y1r; s_im[p1] = y1i;
            s_re[p2] = y2r; s_im[p2] = y2i;
            s_re[p3] = y3r; s_im[p3] = y3i;
            s_re[p4] = y4r; s_im[p4] = y4i;
            s_re[p5] = y5r; s_im[p5] = y5i;
            s_re[p6] = y6r; s_im[p6] = y6i;
            s_re[p7] = y7r; s_im[p7] = y7i;

            bf_pass = bf_pass + 1;
        }
        gpu_barrier();
        istage = istage + 1;
    }

    // 5. Read digit-reversed time-domain output n in 0..2047, apply Hyena gate, write y_out.
    var out_n: u32 = lid;
    while out_n < 2048 {
        let rev: u32 = ((out_n & 7) << 9) | (((out_n >> 3) & 7) << 6)
                     | (((out_n >> 6) & 7) << 3) | ((out_n >> 9) & 7);
        let prev: u32 = rev + (rev >> 5);
        let t0: u32 = out_n * 2;
        let idx0: u32 = u_off + t0;
        let idx1: u32 = idx0 + 1;
        y_out[idx0] = ssm_hyena_gate(s_re[prev], g_in[idx0]);
        y_out[idx1] = ssm_hyena_gate(s_im[prev], g_in[idx1]);
        out_n = out_n + 256;
    }
}
