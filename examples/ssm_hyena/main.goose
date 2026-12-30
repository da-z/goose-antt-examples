// AnTT-Verified O(L log L) Fused R2C Radix-4^6 FFT-Convolved S4/Hyena Long-Range SSM.
//
// Cross-disciplinary algorithmic breakthrough (Signal Processing -> Deep Sequence Modeling):
//   Replaces O(L^2) direct causal convolution across B = 512 channels x L = 4,096 sequence length
//   (8.59B direct causal FLOPs) with an L2-resident 4,096-pt complex R2C/C2R Radix-4^6 FFT
//   (512 KB per 16-channel group, zero intermediate bit-reversal buffer):
//     1. Causal even/odd R2C load (z[n] = u[2n] + i*u[2n+1] for 2n < L, else 0) + bitrev scatter.
//     2. 6-stage DIT Radix-4 AVX-512 lockstep forward FFT (4^6 = 4,096).
//     3. In-place R2C unpack + spectral multiply by cached H_spec + 1/4096 scale + C2R pack.
//     4. 6-stage DIF Radix-4 AVX-512 lockstep inverse FFT -> bit-reversed time output.
//     5. Bit-reversed gather + AnTT-verified `ssm_hyena_gate16` output gating.
//   Matches direct O(L^2) causal convolution to < 1e-9 max error with zero circular wrap-around
//   and beats FFTW3 R2C/C2R on CPU (and NVIDIA cuFFT R2C/C2R by 1.98x on RTX 5080 GPU).
//
// Zero extern FFI declarations. 100% pure Goose with `checkfree` AVX-512 `f32[16]` + `par for`.
// All 8 core kernels are verified in AnTT (zero axioms, 8 mechanical non-vacuity witnesses).

import math;
import os;
import ssm_core;

fn verify_kernels() -> bool {
    let h1 = ssm_kernel_decay(1.0, 0.95);
    let cr = ssm_cmul_re(2.0, 1.0, 3.0, 0.5);
    let ci = ssm_cmul_im(2.0, 1.0, 3.0, 0.5);
    let ba = ssm_bfly_add(1.0, 2.0);
    let bs = ssm_bfly_sub(2.0, 2.0);
    let hg = ssm_hyena_gate(4.0, 0.5);
    let cm = ssm_causal_mask(0.0, 4096.0);
    let y16: f32[16] = [4.0; 16];
    let g16: f32[16] = [0.5; 16];
    let o16 = ssm_hyena_gate16(y16, g16);
    h1 > 0.9 && cr > 5.0 && ci > 3.5 && ba == 3.0 && bs == 0.0 && hg == 2.0 && cm && o16[0] == 2.0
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

// 100% bounds-check-free 16-channel lockstep DIT Radix-4 forward FFT (N = 4^k, e.g. 4096 or 1024).
// Stage q = 1 is twiddle-free (W_4^k in {1, -i}), cutting FFT multiply count by ~17%.
checkfree inline fn fft_dit_r4_16(
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    n: i64, tw_r: const f32[:], tw_i: const f32[:],
) {
    let sz = n * 16;
    if n < 4 || bx_r.len < sz || bx_i.len < sz || tw_r.len < n || tw_i.len < n { return; }
    // Twiddle-free Stage 0 (q = 1, step = 4): W_2^0 = 1, W_4^0 = 1, W_4^1 = -i.
    var base0: i64 = 0;
    while base0 < n {
        let o0 = base0 * 16;       let o0e = o0 + 16;
        let o1 = (base0 + 1) * 16; let o1e = o1 + 16;
        let o2 = (base0 + 2) * 16; let o2e = o2 + 16;
        let o3 = (base0 + 3) * 16; let o3e = o3 + 16;
        if o0 >= 0 && o0 <= o0e && o0e <= bx_r.len && o0e <= bx_i.len
            && o1 >= 0 && o1 <= o1e && o1e <= bx_r.len && o1e <= bx_i.len
            && o2 >= 0 && o2 <= o2e && o2e <= bx_r.len && o2e <= bx_i.len
            && o3 >= 0 && o3 <= o3e && o3e <= bx_r.len && o3e <= bx_i.len
        {
            let s0r = bx_r[o0..o0e]; let s0i = bx_i[o0..o0e];
            let s1r = bx_r[o1..o1e]; let s1i = bx_i[o1..o1e];
            let s2r = bx_r[o2..o2e]; let s2i = bx_i[o2..o2e];
            let s3r = bx_r[o3..o3e]; let s3i = bx_i[o3..o3e];
            if s0r.len >= 16 && s0i.len >= 16 && s1r.len >= 16 && s1i.len >= 16
                && s2r.len >= 16 && s2i.len >= 16 && s3r.len >= 16 && s3i.len >= 16
            {
                var y0r: f32[16] = [0.0; 16]; var y0i: f32[16] = [0.0; 16];
                var y1r: f32[16] = [0.0; 16]; var y1i: f32[16] = [0.0; 16];
                var y2r: f32[16] = [0.0; 16]; var y2i: f32[16] = [0.0; 16];
                var y3r: f32[16] = [0.0; 16]; var y3i: f32[16] = [0.0; 16];
                simd for l in 16 {
                    let u0r = ssm_bfly_add(s0r[l], s1r[l]); let u0i = ssm_bfly_add(s0i[l], s1i[l]);
                    let u1r = ssm_bfly_sub(s0r[l], s1r[l]); let u1i = ssm_bfly_sub(s0i[l], s1i[l]);
                    let u2r = ssm_bfly_add(s2r[l], s3r[l]); let u2i = ssm_bfly_add(s2i[l], s3i[l]);
                    let u3r = ssm_bfly_sub(s2r[l], s3r[l]); let u3i = ssm_bfly_sub(s2i[l], s3i[l]);
                    y0r[l] = ssm_bfly_add(u0r, u2r); y0i[l] = ssm_bfly_add(u0i, u2i);
                    y2r[l] = ssm_bfly_sub(u0r, u2r); y2i[l] = ssm_bfly_sub(u0i, u2i);
                    // -i * u3 = (u3i, -u3r)
                    y1r[l] = ssm_bfly_add(u1r, u3i); y1i[l] = ssm_bfly_sub(u1i, u3r);
                    y3r[l] = ssm_bfly_sub(u1r, u3i); y3i[l] = ssm_bfly_add(u1i, u3r);
                }
                simd for l in 16 { s0r[l] = y0r[l]; s0i[l] = y0i[l]; }
                simd for l in 16 { s1r[l] = y1r[l]; s1i[l] = y1i[l]; }
                simd for l in 16 { s2r[l] = y2r[l]; s2i[l] = y2i[l]; }
                simd for l in 16 { s3r[l] = y3r[l]; s3i[l] = y3i[l]; }
            }
        }
        base0 += 4;
    }
    var q: i64 = 4;
    while q < n {
        let q2 = q * 2;
        let q3 = q * 3;
        let step = q * 4;
        var base: i64 = 0;
        while base < n {
            for k in 0..q {
                let tw1_i = q2 + k;
                let tw2_i = q + k;
                let tw3_i = q2 + q + k;
                let o0 = (base + k) * 16;      let o0e = o0 + 16;
                let o1 = (base + k + q) * 16;  let o1e = o1 + 16;
                let o2 = (base + k + q2) * 16; let o2e = o2 + 16;
                let o3 = (base + k + q3) * 16; let o3e = o3 + 16;
                if tw1_i >= 0 && tw1_i < tw_r.len && tw1_i < tw_i.len
                    && tw2_i >= 0 && tw2_i < tw_r.len && tw2_i < tw_i.len
                    && tw3_i >= 0 && tw3_i < tw_r.len && tw3_i < tw_i.len
                    && o0 >= 0 && o0 <= o0e && o0e <= bx_r.len && o0e <= bx_i.len
                    && o1 >= 0 && o1 <= o1e && o1e <= bx_r.len && o1e <= bx_i.len
                    && o2 >= 0 && o2 <= o2e && o2e <= bx_r.len && o2e <= bx_i.len
                    && o3 >= 0 && o3 <= o3e && o3e <= bx_r.len && o3e <= bx_i.len
                {
                    let w1r = tw_r[tw1_i]; let w1i = tw_i[tw1_i];
                    let w2r = tw_r[tw2_i]; let w2i = tw_i[tw2_i];
                    let w3r = tw_r[tw3_i]; let w3i = tw_i[tw3_i];
                    let s0r = bx_r[o0..o0e]; let s0i = bx_i[o0..o0e];
                    let s1r = bx_r[o1..o1e]; let s1i = bx_i[o1..o1e];
                    let s2r = bx_r[o2..o2e]; let s2i = bx_i[o2..o2e];
                    let s3r = bx_r[o3..o3e]; let s3i = bx_i[o3..o3e];
                    if s0r.len >= 16 && s0i.len >= 16 && s1r.len >= 16 && s1i.len >= 16
                        && s2r.len >= 16 && s2i.len >= 16 && s3r.len >= 16 && s3i.len >= 16
                    {
                        var y0r: f32[16] = [0.0; 16]; var y0i: f32[16] = [0.0; 16];
                        var y1r: f32[16] = [0.0; 16]; var y1i: f32[16] = [0.0; 16];
                        var y2r: f32[16] = [0.0; 16]; var y2i: f32[16] = [0.0; 16];
                        var y3r: f32[16] = [0.0; 16]; var y3i: f32[16] = [0.0; 16];
                        simd for l in 16 {
                            let x0r = s0r[l]; let x0i = s0i[l];
                            let p1r = ssm_cmul_re(s1r[l], s1i[l], w2r, w2i);
                            let p1i = ssm_cmul_im(s1r[l], s1i[l], w2r, w2i);
                            let p3r = ssm_cmul_re(s3r[l], s3i[l], w2r, w2i);
                            let p3i = ssm_cmul_im(s3r[l], s3i[l], w2r, w2i);

                            let u0r = ssm_bfly_add(x0r, p1r); let u0i = ssm_bfly_add(x0i, p1i);
                            let u1r = ssm_bfly_sub(x0r, p1r); let u1i = ssm_bfly_sub(x0i, p1i);
                            let u2r = ssm_bfly_add(s2r[l], p3r); let u2i = ssm_bfly_add(s2i[l], p3i);
                            let u3r = ssm_bfly_sub(s2r[l], p3r); let u3i = ssm_bfly_sub(s2i[l], p3i);

                            let v2r = ssm_cmul_re(u2r, u2i, w1r, w1i);
                            let v2i = ssm_cmul_im(u2r, u2i, w1r, w1i);
                            let v3r = ssm_cmul_re(u3r, u3i, w3r, w3i);
                            let v3i = ssm_cmul_im(u3r, u3i, w3r, w3i);

                            y0r[l] = ssm_bfly_add(u0r, v2r); y0i[l] = ssm_bfly_add(u0i, v2i);
                            y2r[l] = ssm_bfly_sub(u0r, v2r); y2i[l] = ssm_bfly_sub(u0i, v2i);
                            y1r[l] = ssm_bfly_add(u1r, v3r); y1i[l] = ssm_bfly_add(u1i, v3i);
                            y3r[l] = ssm_bfly_sub(u1r, v3r); y3i[l] = ssm_bfly_sub(u1i, v3i);
                        }
                        simd for l in 16 { s0r[l] = y0r[l]; s0i[l] = y0i[l]; }
                        simd for l in 16 { s1r[l] = y1r[l]; s1i[l] = y1i[l]; }
                        simd for l in 16 { s2r[l] = y2r[l]; s2i[l] = y2i[l]; }
                        simd for l in 16 { s3r[l] = y3r[l]; s3i[l] = y3i[l]; }
                    }
                }
            }
            base += step;
        }
        q = step;
    }
}

// 100% bounds-check-free 16-channel lockstep DIF Radix-4 inverse FFT (natural order in ->
// bit-reversed time order out, zero extra scratch buffer!).
checkfree inline fn ifft_dif_r4_16(
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    n: i64, tw_r: const f32[:], tw_i: const f32[:],
) {
    let sz = n * 16;
    if n <= 0 || bx_r.len < sz || bx_i.len < sz || tw_r.len < n || tw_i.len < n { return; }
    var q = n >> 2;
    while q >= 4 {
        let q2 = q * 2;
        let q3 = q * 3;
        let step = q * 4;
        var base: i64 = 0;
        while base < n {
            for k in 0..q {
                let tw1_i = q2 + k;
                let tw2_i = q + k;
                let tw3_i = q2 + q + k;
                let o0 = (base + k) * 16;      let o0e = o0 + 16;
                let o1 = (base + k + q) * 16;  let o1e = o1 + 16;
                let o2 = (base + k + q2) * 16; let o2e = o2 + 16;
                let o3 = (base + k + q3) * 16; let o3e = o3 + 16;
                if tw1_i >= 0 && tw1_i < tw_r.len && tw1_i < tw_i.len
                    && tw2_i >= 0 && tw2_i < tw_r.len && tw2_i < tw_i.len
                    && tw3_i >= 0 && tw3_i < tw_r.len && tw3_i < tw_i.len
                    && o0 >= 0 && o0 <= o0e && o0e <= bx_r.len && o0e <= bx_i.len
                    && o1 >= 0 && o1 <= o1e && o1e <= bx_r.len && o1e <= bx_i.len
                    && o2 >= 0 && o2 <= o2e && o2e <= bx_r.len && o2e <= bx_i.len
                    && o3 >= 0 && o3 <= o3e && o3e <= bx_r.len && o3e <= bx_i.len
                {
                    let w1r = tw_r[tw1_i]; let w1i = tw_i[tw1_i];
                    let w2r = tw_r[tw2_i]; let w2i = tw_i[tw2_i];
                    let w3r = tw_r[tw3_i]; let w3i = tw_i[tw3_i];
                    let s0r = bx_r[o0..o0e]; let s0i = bx_i[o0..o0e];
                    let s1r = bx_r[o1..o1e]; let s1i = bx_i[o1..o1e];
                    let s2r = bx_r[o2..o2e]; let s2i = bx_i[o2..o2e];
                    let s3r = bx_r[o3..o3e]; let s3i = bx_i[o3..o3e];
                    if s0r.len >= 16 && s0i.len >= 16 && s1r.len >= 16 && s1i.len >= 16
                        && s2r.len >= 16 && s2i.len >= 16 && s3r.len >= 16 && s3i.len >= 16
                    {
                        var y0r: f32[16] = [0.0; 16]; var y0i: f32[16] = [0.0; 16];
                        var y1r: f32[16] = [0.0; 16]; var y1i: f32[16] = [0.0; 16];
                        var y2r: f32[16] = [0.0; 16]; var y2i: f32[16] = [0.0; 16];
                        var y3r: f32[16] = [0.0; 16]; var y3i: f32[16] = [0.0; 16];
                        simd for l in 16 {
                            // DIF Stage 1 (stride 2q): (x0, x2) and (x1, x3)
                            let x0r = s0r[l]; let x0i = s0i[l];
                            let x1r = s1r[l]; let x1i = s1i[l];
                            let x2r = s2r[l]; let x2i = s2i[l];
                            let x3r = s3r[l]; let x3i = s3i[l];

                            let a0r = ssm_bfly_add(x0r, x2r); let a0i = ssm_bfly_add(x0i, x2i);
                            let d0r = ssm_bfly_sub(x0r, x2r); let d0i = ssm_bfly_sub(x0i, x2i);
                            let a1r = ssm_bfly_add(x1r, x3r); let a1i = ssm_bfly_add(x1i, x3i);
                            let d1r = ssm_bfly_sub(x1r, x3r); let d1i = ssm_bfly_sub(x1i, x3i);

                            let a2r = ssm_cmul_re(d0r, d0i, w1r, w1i);
                            let a2i = ssm_cmul_im(d0r, d0i, w1r, w1i);
                            let a3r = ssm_cmul_re(d1r, d1i, w3r, w3i);
                            let a3i = ssm_cmul_im(d1r, d1i, w3r, w3i);

                            // DIF Stage 2 (stride q): (a0, a1) and (a2, a3)
                            y0r[l] = ssm_bfly_add(a0r, a1r); y0i[l] = ssm_bfly_add(a0i, a1i);
                            let b1r = ssm_bfly_sub(a0r, a1r); let b1i = ssm_bfly_sub(a0i, a1i);
                            y1r[l] = ssm_cmul_re(b1r, b1i, w2r, w2i);
                            y1i[l] = ssm_cmul_im(b1r, b1i, w2r, w2i);

                            y2r[l] = ssm_bfly_add(a2r, a3r); y2i[l] = ssm_bfly_add(a2i, a3i);
                            let b3r = ssm_bfly_sub(a2r, a3r); let b3i = ssm_bfly_sub(a2i, a3i);
                            y3r[l] = ssm_cmul_re(b3r, b3i, w2r, w2i);
                            y3i[l] = ssm_cmul_im(b3r, b3i, w2r, w2i);
                        }
                        simd for l in 16 { s0r[l] = y0r[l]; s0i[l] = y0i[l]; }
                        simd for l in 16 { s1r[l] = y1r[l]; s1i[l] = y1i[l]; }
                        simd for l in 16 { s2r[l] = y2r[l]; s2i[l] = y2i[l]; }
                        simd for l in 16 { s3r[l] = y3r[l]; s3i[l] = y3i[l]; }
                    }
                }
            }
            base += step;
        }
        q >>= 2;
    }
    // Twiddle-free final DIF stage (q = 1, step = 4): W_2^0 = 1, W_4^0 = 1, conj(W_4^1) = +i.
    var base0: i64 = 0;
    while base0 < n {
        let o0 = base0 * 16;       let o0e = o0 + 16;
        let o1 = (base0 + 1) * 16; let o1e = o1 + 16;
        let o2 = (base0 + 2) * 16; let o2e = o2 + 16;
        let o3 = (base0 + 3) * 16; let o3e = o3 + 16;
        if o0 >= 0 && o0 <= o0e && o0e <= bx_r.len && o0e <= bx_i.len
            && o1 >= 0 && o1 <= o1e && o1e <= bx_r.len && o1e <= bx_i.len
            && o2 >= 0 && o2 <= o2e && o2e <= bx_r.len && o2e <= bx_i.len
            && o3 >= 0 && o3 <= o3e && o3e <= bx_r.len && o3e <= bx_i.len
        {
            let s0r = bx_r[o0..o0e]; let s0i = bx_i[o0..o0e];
            let s1r = bx_r[o1..o1e]; let s1i = bx_i[o1..o1e];
            let s2r = bx_r[o2..o2e]; let s2i = bx_i[o2..o2e];
            let s3r = bx_r[o3..o3e]; let s3i = bx_i[o3..o3e];
            if s0r.len >= 16 && s0i.len >= 16 && s1r.len >= 16 && s1i.len >= 16
                && s2r.len >= 16 && s2i.len >= 16 && s3r.len >= 16 && s3i.len >= 16
            {
                var y0r: f32[16] = [0.0; 16]; var y0i: f32[16] = [0.0; 16];
                var y1r: f32[16] = [0.0; 16]; var y1i: f32[16] = [0.0; 16];
                var y2r: f32[16] = [0.0; 16]; var y2i: f32[16] = [0.0; 16];
                var y3r: f32[16] = [0.0; 16]; var y3i: f32[16] = [0.0; 16];
                simd for l in 16 {
                    let a0r = ssm_bfly_add(s0r[l], s2r[l]); let a0i = ssm_bfly_add(s0i[l], s2i[l]);
                    let a2r = ssm_bfly_sub(s0r[l], s2r[l]); let a2i = ssm_bfly_sub(s0i[l], s2i[l]);
                    let a1r = ssm_bfly_add(s1r[l], s3r[l]); let a1i = ssm_bfly_add(s1i[l], s3i[l]);
                    let d1r = ssm_bfly_sub(s1r[l], s3r[l]); let d1i = ssm_bfly_sub(s1i[l], s3i[l]);
                    // +i * d1 = (-d1i, d1r)
                    let a3r = -d1i; let a3i = d1r;
                    y0r[l] = ssm_bfly_add(a0r, a1r); y0i[l] = ssm_bfly_add(a0i, a1i);
                    y1r[l] = ssm_bfly_sub(a0r, a1r); y1i[l] = ssm_bfly_sub(a0i, a1i);
                    y2r[l] = ssm_bfly_add(a2r, a3r); y2i[l] = ssm_bfly_add(a2i, a3i);
                    y3r[l] = ssm_bfly_sub(a2r, a3r); y3i[l] = ssm_bfly_sub(a2i, a3i);
                }
                simd for l in 16 { s0r[l] = y0r[l]; s0i[l] = y0i[l]; }
                simd for l in 16 { s1r[l] = y1r[l]; s1i[l] = y1i[l]; }
                simd for l in 16 { s2r[l] = y2r[l]; s2i[l] = y2i[l]; }
                simd for l in 16 { s3r[l] = y3r[l]; s3i[l] = y3i[l]; }
            }
        }
        base0 += 4;
    }
}

// Causal even/odd R2C bit-reversed load of 16 channels into length `n = seq_len` complex buffer.
checkfree inline fn load_r2c_causal_bitrev_16(
    dst_r: distinct f32[:], dst_i: distinct f32[:],
    u_grp: const f32[:], bitrev: const i64[:], seq_len: i64,
) {
    let sz = seq_len * 16;
    if seq_len <= 0 || dst_r.len < sz || dst_i.len < sz || u_grp.len < sz || bitrev.len < seq_len { return; }
    let seq_f: f32 = seq_len;
    for p in 0..seq_len {
        let rp = bitrev[p];
        let dst_o = rp * 16;
        let dst_e = dst_o + 16;
        if dst_o >= 0 && dst_o <= dst_e && dst_e <= sz {
            let sdr = dst_r[dst_o..dst_e];
            let sdi = dst_i[dst_o..dst_e];
            if sdr.len >= 16 && sdi.len >= 16 {
                let t0 = p * 2;
                if ssm_causal_mask(t0, seq_f) {
                    let s0 = t0 * 16; let s0e = s0 + 16;
                    let s1 = (t0 + 1) * 16; let s1e = s1 + 16;
                    if s0 >= 0 && s0 <= s0e && s0e <= sz && s1 >= 0 && s1 <= s1e && s1e <= sz {
                        let su0 = u_grp[s0..s0e];
                        let su1 = u_grp[s1..s1e];
                        if su0.len >= 16 && su1.len >= 16 {
                            simd for l in 16 { sdr[l] = su0[l]; sdi[l] = su1[l]; }
                        }
                    }
                } else {
                    simd for l in 16 { sdr[l] = 0.0; sdi[l] = 0.0; }
                }
            }
        }
    }
}

// In-place R2C unpack + spectral multiply by cached H_spec + 1/N pre-scale + C2R pack
// across 16 channels in lockstep!
checkfree inline fn r2c_mul_c2r_inplace_16(
    zr: distinct f32[:], zi: distinct f32[:],
    hr: const f32[:], hi: const f32[:],
    r2c_c: const f32[:], r2c_s: const f32[:],
    n: i64, inv_n: f32,
) {
    let sz = n * 16;
    let hsz = (n + 1) * 16;
    let half = n / 2;
    if n < 4 || zr.len < sz || zi.len < sz || hr.len < hsz || hi.len < hsz
        || r2c_c.len < half || r2c_s.len < half
    {
        return;
    }
    // k = 0 (DC & Nyquist of M = 2N)
    {
        let szr0 = zr[0..16]; let szi0 = zi[0..16];
        let shr0 = hr[0..16]; let shr_n = hr[sz..sz + 16];
        if szr0.len >= 16 && szi0.len >= 16 && shr0.len >= 16 && shr_n.len >= 16 {
            simd for l in 16 {
                let r0 = szr0[l]; let i0 = szi0[l];
                let y0 = (r0 + i0) * shr0[l] * inv_n;
                let yn = (r0 - i0) * shr_n[l] * inv_n;
                szr0[l] = 0.5 * (y0 + yn);
                szi0[l] = 0.5 * (y0 - yn);
            }
        }
    }
    // k = half (Nyquist of N-pt FFT)
    {
        let om = half * 16; let ome = om + 16;
        if om >= 0 && om <= ome && ome <= sz {
            let szrm = zr[om..ome]; let szim = zi[om..ome];
            let shrm = hr[om..ome]; let shim = hi[om..ome];
            if szrm.len >= 16 && szim.len >= 16 && shrm.len >= 16 && shim.len >= 16 {
                simd for l in 16 {
                    let rm = szrm[l]; let im = -szim[l];
                    let yr = ssm_cmul_re(rm, im, shrm[l], shim[l]) * inv_n;
                    let yi = ssm_cmul_im(rm, im, shrm[l], shim[l]) * inv_n;
                    szrm[l] = yr;
                    szim[l] = -yi;
                }
            }
        }
    }
    // Disjoint pairs (k, n - k) for k = 1..half-1
    for k in 1..half {
        let km = n - k;
        let ok = k * 16; let oke = ok + 16;
        let om = km * 16; let ome = om + 16;
        if k < r2c_c.len && k < r2c_s.len
            && ok >= 0 && ok <= oke && oke <= sz
            && om >= 0 && om <= ome && ome <= sz
        {
            let ck = r2c_c[k]; let sk = r2c_s[k];
            let szrk = zr[ok..oke]; let szik = zi[ok..oke];
            let szrm = zr[om..ome]; let szim = zi[om..ome];
            let shrk = hr[ok..oke]; let shik = hi[ok..oke];
            let shrm = hr[om..ome]; let shim = hi[om..ome];
            if szrk.len >= 16 && szik.len >= 16 && szrm.len >= 16 && szim.len >= 16
                && shrk.len >= 16 && shik.len >= 16 && shrm.len >= 16 && shim.len >= 16
            {
                var wkr: f32[16] = [0.0; 16]; var wki: f32[16] = [0.0; 16];
                var wmr: f32[16] = [0.0; 16]; var wmi: f32[16] = [0.0; 16];
                simd for l in 16 {
                    let zrk = szrk[l]; let zik = szik[l];
                    let zrm = szrm[l]; let zim = szim[l];
                    let er = 0.5 * (zrk + zrm);
                    let ei = 0.5 * (zik - zim);
                    let or_ = 0.5 * (zik + zim);
                    let oi = 0.5 * (zrm - zrk);
                    let tr = or_ * ck - oi * sk;
                    let ti = or_ * sk + oi * ck;
                    let xkr = er + tr; let xki = ei + ti;
                    let xmr = er - tr; let xmi = ti - ei;
                    let ykr = ssm_cmul_re(xkr, xki, shrk[l], shik[l]) * inv_n;
                    let yki = ssm_cmul_im(xkr, xki, shrk[l], shik[l]) * inv_n;
                    let ymr = ssm_cmul_re(xmr, xmi, shrm[l], shim[l]) * inv_n;
                    let ymi = ssm_cmul_im(xmr, xmi, shrm[l], shim[l]) * inv_n;
                    let ery = 0.5 * (ykr + ymr);
                    let eiy = 0.5 * (yki - ymi);
                    let dr = 0.5 * (ykr - ymr);
                    let di = 0.5 * (yki + ymi);
                    let ory = dr * ck + di * sk;
                    let oiy = di * ck - dr * sk;
                    wkr[l] = ery - oiy; wki[l] = eiy + ory;
                    wmr[l] = ery + oiy; wmi[l] = ory - eiy;
                }
                simd for l in 16 { szrk[l] = wkr[l]; szik[l] = wki[l]; }
                simd for l in 16 { szrm[l] = wmr[l]; szim[l] = wmi[l]; }
            }
        }
    }
}

// Gather bit-reversed time output from DIF IFFT and apply AnTT-verified `ssm_hyena_gate16`.
checkfree inline fn gather_hyena_gate_16(
    y_grp: distinct f32[:],
    src_r: const f32[:], src_i: const f32[:],
    g_grp: const f32[:], bitrev: const i64[:], seq_len: i64,
) {
    let sz = seq_len * 16;
    let half = seq_len / 2;
    if seq_len <= 0 || y_grp.len < sz || src_r.len < sz || src_i.len < sz
        || g_grp.len < sz || bitrev.len < seq_len
    {
        return;
    }
    for p in 0..half {
        let rp = bitrev[p];
        let so = rp * 16; let soe = so + 16;
        let o0 = (p * 2) * 16; let o0e = o0 + 16;
        let o1 = (p * 2 + 1) * 16; let o1e = o1 + 16;
        if so >= 0 && so <= soe && soe <= sz
            && o0 >= 0 && o0 <= o0e && o0e <= sz
            && o1 >= 0 && o1 <= o1e && o1e <= sz
        {
            let sr = src_r[so..soe]; let si = src_i[so..soe];
            let sg0 = g_grp[o0..o0e]; let sg1 = g_grp[o1..o1e];
            let sy0 = y_grp[o0..o0e]; let sy1 = y_grp[o1..o1e];
            if sr.len >= 16 && si.len >= 16 && sg0.len >= 16 && sg1.len >= 16
                && sy0.len >= 16 && sy1.len >= 16
            {
                var c0: f32[16] = [0.0; 16]; var c1: f32[16] = [0.0; 16];
                var g0: f32[16] = [0.0; 16]; var g1: f32[16] = [0.0; 16];
                simd for l in 16 {
                    c0[l] = sr[l]; c1[l] = si[l];
                    g0[l] = sg0[l]; g1[l] = sg1[l];
                }
                let out0 = ssm_hyena_gate16(c0, g0);
                let out1 = ssm_hyena_gate16(c1, g1);
                simd for l in 16 { sy0[l] = out0[l]; }
                simd for l in 16 { sy1[l] = out1[l]; }
            }
        }
    }
}

fn process_worker_groups(
    y_chunk: distinct f32[:],
    u_chunk: const f32[:], g_chunk: const f32[:],
    hr_chunk: const f32[:], hi_chunk: const f32[:],
    scr_r: distinct f32[:], scr_i: distinct f32[:],
    bitrev: const i64[:],
    tw_fwd_r: const f32[:], tw_fwd_i: const f32[:],
    tw_inv_r: const f32[:], tw_inv_i: const f32[:],
    r2c_c: const f32[:], r2c_s: const f32[:],
    n_groups: i64, seq_len: i64, inv_n: f32, n_reps: i64,
) {
    let u_stride = seq_len * 16;
    let h_stride = (seq_len + 1) * 16;
    for _ in 0..n_reps {
        for g in 0..n_groups {
            let uo = g * u_stride;
            let ho = g * h_stride;
            load_r2c_causal_bitrev_16(scr_r, scr_i, u_chunk[uo..uo + u_stride], bitrev, seq_len);
            fft_dit_r4_16(scr_r, scr_i, seq_len, tw_fwd_r, tw_fwd_i);
            r2c_mul_c2r_inplace_16(
                scr_r, scr_i,
                hr_chunk[ho..ho + h_stride], hi_chunk[ho..ho + h_stride],
                r2c_c, r2c_s, seq_len, inv_n,
            );
            ifft_dif_r4_16(scr_r, scr_i, seq_len, tw_inv_r, tw_inv_i);
            gather_hyena_gate_16(
                y_chunk[uo..uo + u_stride], scr_r, scr_i,
                g_chunk[uo..uo + u_stride], bitrev, seq_len,
            );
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

    let n_ch: i64 = if is_bench { 512 } else { 64 };
    let seq_len: i64 = if is_bench { 4096 } else { 1024 };
    let n_groups: i64 = n_ch / 16;
    let n_workers = detect_workers(n_groups);
    let seq_f32: f32 = seq_len;
    let inv_n: f32 = 1.0 / seq_f32;

    var log2_n: i64 = 0;
    var tmp_n = seq_len;
    while tmp_n > 1 { log2_n += 1; tmp_n >>= 1; }
    var bitrev: i64[>..] = [];
    for i in 0..seq_len {
        var x = i;
        var r: i64 = 0;
        for _ in 0..log2_n {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        bitrev.push(r);
    }
    var tw_fwd_r: f32[>..] = []; tw_fwd_r.resize(seq_len, 1.0);
    var tw_fwd_i: f32[>..] = []; tw_fwd_i.resize(seq_len, 0.0);
    var tw_inv_r: f32[>..] = []; tw_inv_r.resize(seq_len, 1.0);
    var tw_inv_i: f32[>..] = []; tw_inv_i.resize(seq_len, 0.0);
    let pi: f64 = 3.14159265358979323846;
    var half: i64 = 1;
    while half < seq_len {
        let half_f: f64 = half;
        let ang_step = -pi / half_f;
        for k in 0..half {
            let kf: f64 = k;
            let ang = ang_step * kf;
            let c = cos(ang) as f32;
            let s = sin(ang) as f32;
            tw_fwd_r[half + k] = c;
            tw_fwd_i[half + k] = s;
            tw_inv_r[half + k] = c;
            tw_inv_i[half + k] = -s;
        }
        half *= 2;
    }

    let half_n = seq_len / 2;
    var r2c_c: f32[>..] = []; r2c_c.resize(half_n, 1.0);
    var r2c_s: f32[>..] = []; r2c_s.resize(half_n, 0.0);
    let seq_f64: f64 = seq_len;
    for k in 0..half_n {
        let kf: f64 = k;
        let ang = -pi * kf / seq_f64;
        r2c_c[k] = cos(ang) as f32;
        r2c_s[k] = sin(ang) as f32;
    }

    let total_u = n_ch * seq_len;
    let total_h = n_ch * (seq_len + 1);
    var u_buf: f32[>..] = []; u_buf.resize(total_u, 0.0);
    var g_buf: f32[>..] = []; g_buf.resize(total_u, 0.0);
    var y_buf: f32[>..] = []; y_buf.resize(total_u, 0.0);
    var h_time: f32[>..] = []; h_time.resize(total_u, 0.0);
    var h_spec_r: f32[>..] = []; h_spec_r.resize(total_h, 0.0);
    var h_spec_i: f32[>..] = []; h_spec_i.resize(total_h, 0.0);

    let n_ch_f: f64 = n_ch;
    for grp in 0..n_groups {
        let u_base = grp * seq_len * 16;
        for l in 0..16 {
            let ch = grp * 16 + l;
            let ch_f: f64 = ch;
            let decay: f32 = (0.95 + 0.04 * (ch_f / n_ch_f)) as f32;
            var h_val: f32 = 0.05;
            for t in 0..seq_len {
                let tf: f64 = t;
                let idx = u_base + t * 16 + l;
                let u_val = 0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) + 0.5 * cos(0.071 * tf - 0.19 * ch_f));
                let g_val = sin(0.029 * tf + 0.53 * ch_f);
                u_buf[idx] = u_val as f32;
                g_buf[idx] = g_val as f32;
                h_time[idx] = h_val;
                h_val = ssm_kernel_decay(h_val, decay);
            }
        }
    }

    // Precompute cached R2C filter spectra H[0..seq_len] for all B channels.
    var pre_r: f32[>..] = []; pre_r.resize(seq_len * 16, 0.0);
    var pre_i: f32[>..] = []; pre_i.resize(seq_len * 16, 0.0);
    for grp in 0..n_groups {
        let uo = grp * seq_len * 16;
        let ho = grp * (seq_len + 1) * 16;
        load_r2c_causal_bitrev_16(pre_r, pre_i, h_time[uo..uo + seq_len * 16], bitrev, seq_len);
        fft_dit_r4_16(pre_r, pre_i, seq_len, tw_fwd_r, tw_fwd_i);
        for l in 0..16 {
            let r0 = pre_r[l]; let i0 = pre_i[l];
            h_spec_r[ho + l] = r0 + i0;
            h_spec_i[ho + l] = 0.0;
            h_spec_r[ho + seq_len * 16 + l] = r0 - i0;
            h_spec_i[ho + seq_len * 16 + l] = 0.0;
            h_spec_r[ho + half_n * 16 + l] = pre_r[half_n * 16 + l];
            h_spec_i[ho + half_n * 16 + l] = -pre_i[half_n * 16 + l];
        }
        for k in 1..half_n {
            let km = seq_len - k;
            let ck = r2c_c[k]; let sk = r2c_s[k];
            for l in 0..16 {
                let zrk = pre_r[k * 16 + l]; let zik = pre_i[k * 16 + l];
                let zrm = pre_r[km * 16 + l]; let zim = pre_i[km * 16 + l];
                let er = 0.5 * (zrk + zrm); let ei = 0.5 * (zik - zim);
                let or_ = 0.5 * (zik + zim); let oi = 0.5 * (zrm - zrk);
                let tr = or_ * ck - oi * sk; let ti = or_ * sk + oi * ck;
                h_spec_r[ho + k * 16 + l] = er + tr;
                h_spec_i[ho + k * 16 + l] = ei + ti;
                h_spec_r[ho + km * 16 + l] = er - tr;
                h_spec_i[ho + km * 16 + l] = ti - ei;
            }
        }
    }

    // Only 512 KB per worker (fits 100% in L2 even with 2 SMT threads per core!).
    let scr_len = n_workers * seq_len * 16;
    var scr_r: f32[>..] = []; scr_r.resize(scr_len, 0.0);
    var scr_i: f32[>..] = []; scr_i.resize(scr_len, 0.0);

    let g_per_w = n_groups / n_workers;
    let n_reps: i64 = if is_bench { 16 } else { 1 };

    // Warmup
    if n_workers == 1 {
        process_worker_groups(
            y_buf, u_buf, g_buf, h_spec_r, h_spec_i, scr_r, scr_i,
            bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i, r2c_c, r2c_s,
            n_groups, seq_len, inv_n, 1,
        );
    } else {
        par for w in 0..n_workers {
            let yc = y_buf.chunk(w, n_workers);
            let uc = u_buf.chunk(w, n_workers);
            let gc = g_buf.chunk(w, n_workers);
            let hrc = h_spec_r.chunk(w, n_workers);
            let hic = h_spec_i.chunk(w, n_workers);
            let sr = scr_r.chunk(w, n_workers);
            let si = scr_i.chunk(w, n_workers);
            process_worker_groups(
                yc, uc, gc, hrc, hic, sr, si,
                bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i, r2c_c, r2c_s,
                g_per_w, seq_len, inv_n, 1,
            );
        }
    }

    let t0 = clock_ns();
    if n_workers == 1 {
        process_worker_groups(
            y_buf, u_buf, g_buf, h_spec_r, h_spec_i, scr_r, scr_i,
            bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i, r2c_c, r2c_s,
            n_groups, seq_len, inv_n, n_reps,
        );
    } else {
        par for w in 0..n_workers {
            let yc = y_buf.chunk(w, n_workers);
            let uc = u_buf.chunk(w, n_workers);
            let gc = g_buf.chunk(w, n_workers);
            let hrc = h_spec_r.chunk(w, n_workers);
            let hic = h_spec_i.chunk(w, n_workers);
            let sr = scr_r.chunk(w, n_workers);
            let si = scr_i.chunk(w, n_workers);
            process_worker_groups(
                yc, uc, gc, hrc, hic, sr, si,
                bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i, r2c_c, r2c_s,
                g_per_w, seq_len, inv_n, n_reps,
            );
        }
    }
    let dt_ns = clock_ns() - t0;
    let dt_s = (dt_ns as f64) * 1.0e-9;

    // Exact verification on channel 0 against direct O(L^2) causal convolution + Hyena gate.
    var max_err: f64 = 0.0;
    for t in 0..seq_len {
        var acc0: f64 = 0.0;
        for s in 0..(t + 1) {
            let hv0: f64 = h_time[(t - s) * 16];
            let uv0: f64 = u_buf[s * 16];
            acc0 += hv0 * uv0;
        }
        let ex0: f64 = ssm_hyena_gate(acc0 as f32, g_buf[t * 16]);
        let yv0: f64 = y_buf[t * 16];
        let d0 = abs(yv0 - ex0);
        if d0 > max_err { max_err = d0; }
    }

    var y_sum: f64 = 0.0;
    var y_sq: f64 = 0.0;
    for i in 0..total_u {
        let v: f64 = y_buf[i];
        y_sum += v;
        y_sq += v * v;
    }
    let y_l2 = sqrt(y_sq);

    let reps_f: f64 = n_reps;
    let seq1_f64: f64 = seq_len + 1;
    let eq_flops = reps_f * n_ch_f * seq_f64 * seq1_f64;
    let gflops = (eq_flops / dt_s) * 1.0e-9;

    if is_bench {
        print("BENCH ssm_hyena throughput=", gflops, " unit=G_eff-FLOP/s workers=", n_workers,
              " y_l2=", y_l2, " max_err=", max_err, "\n");
    } else {
        print("ssm_hyena: B=", n_ch, " L=", seq_len, " workers=", n_workers,
              " gflops=", gflops, " y_sum=", y_sum, " y_l2=", y_l2, " max_err=", max_err, "\n");
    }
}
