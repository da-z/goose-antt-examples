// AnTT-Verified Goose GPU Engine: Compressed Sensing MRI Reconstruction (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Uses `gpu/mri_cs_shaders.goose`, compiled directly from idiomatic Goose (`gpu/mri_cs_kernels.goose`)
// and the AnTT-verified `examples/mri_cs` core (`antt-core --kernel proved`, 0 axioms) via
// `goose-antt compile-gpu`. Zero hand-written GLSL.
//
// Uses 3-stage Radix-8 512-pt SMEM FFT (only 2 barriers/FFT) + FUSED `FFT_col + AnTT mri_dc_step + IFFT_col`
// (zero k-space VRAM round-trip!) to reconstruct a 512x512 brain MRI slice from 4x undersampled k-space.

import std;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import mri_cs_shaders;

fn make_shepp_logan(n: i64, img: f32[:]) {
    let inv_half: f32 = 2.0 / n;
    for y in 0..n {
        let fy: f32 = y * inv_half - 1.0;
        let row = y * n;
        for x in 0..n {
            let fx: f32 = x * inv_half - 1.0;
            var v: f32 = 0.0;
            let e0 = (fx / 0.69) * (fx / 0.69) + (fy / 0.92) * (fy / 0.92);
            if e0 <= 1.0 { v += 1.0; }
            let e1 = (fx / 0.6624) * (fx / 0.6624) + ((fy + 0.0184) / 0.874) * ((fy + 0.0184) / 0.874);
            if e1 <= 1.0 { v -= 0.55; }
            let x2 = (fx - 0.22) * 0.9510565 + fy * 0.309017;
            let y2 = -(fx - 0.22) * 0.309017 + fy * 0.9510565;
            if (x2 / 0.11) * (x2 / 0.11) + (y2 / 0.31) * (y2 / 0.31) <= 1.0 { v -= 0.20; }
            let x3 = (fx + 0.22) * 0.9510565 - fy * 0.309017;
            let y3 = (fx + 0.22) * 0.309017 + fy * 0.9510565;
            if (x3 / 0.16) * (x3 / 0.16) + (y3 / 0.41) * (y3 / 0.41) <= 1.0 { v -= 0.20; }
            if (fx / 0.21) * (fx / 0.21) + ((fy - 0.35) / 0.25) * ((fy - 0.35) / 0.25) <= 1.0 { v += 0.25; }
            if (fx / 0.046) * (fx / 0.046) + ((fy - 0.10) / 0.046) * ((fy - 0.10) / 0.046) <= 1.0 { v += 0.30; }
            if ((fx + 0.08) / 0.046) * ((fx + 0.08) / 0.046) + ((fy + 0.605) / 0.023) * ((fy + 0.605) / 0.023) <= 1.0 { v += 0.25; }
            if ((fx - 0.06) / 0.023) * ((fx - 0.06) / 0.023) + ((fy + 0.605) / 0.046) * ((fy + 0.605) / 0.046) <= 1.0 { v += 0.25; }
            img[row + x] = if v < 0.0 { 0.0 } else if v > 64.0 { 64.0 } else { v };
        }
    }
}

fn make_vd_mask_2d(n: i64, mask: f32[:]) -> i64 {
    var kept: i64 = 0;
    var st: u64 = 0x9e3779b97f4a7c15;
    for y in 0..n {
        let dy = if y <= n / 2 { y } else { n - y };
        let row = y * n;
        for x in 0..n {
            let dx = if x <= n / 2 { x } else { n - x };
            let r2 = dx * dx + dy * dy;
            var keep = false;
            if r2 <= 32 * 32 {
                keep = true;
            } else {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                let p_num: u64 = if r2 <= 128 * 128 { 30 } else { 20 };
                if (st % 100) < p_num { keep = true; }
            }
            if keep {
                mask[row + x] = 1.0;
                kept += 1;
            } else {
                mask[row + x] = 0.0;
            }
        }
    }
    return kept;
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

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n: i64 = 512;
    let n2: i64 = n * n;
    let n_iters: i64 = 32;
    let n_reps: i64 = 20;

    var gt: f32[>..] = []; gt.resize(n2, 0.0);
    var zeros: f32[>..] = []; zeros.resize(n2, 0.0);
    var mask_nat: f32[>..] = []; mask_nat.resize(n2, 0.0);
    var mask_k: f32[>..] = []; mask_k.resize(n2, 0.0);
    make_shepp_logan(n, gt);
    let kept = make_vd_mask_2d(n, mask_nat);

    // Permute mask into row-major coalesced Radix-8 k-space layout [(ly + ky*64) * 512 + (lx + kx*64)]
    for lx in 0..64 {
        let gx = lx >> 3;
        let sx = lx & 7;
        for kx in 0..8 {
            let fx = kx * 64 + sx * 8 + gx;
            let col_idx = lx + kx * 64;
            for ly in 0..64 {
                let gy = ly >> 3;
                let sy = ly & 7;
                for ky in 0..8 {
                    let fy = ky * 64 + sy * 8 + gy;
                    let row_idx = ly + ky * 64;
                    mask_k[row_idx * 512 + col_idx] = mask_nat[fy * 512 + fx];
                }
            }
        }
    }

    // Full 512-entry twiddle table W_512^k = exp(-i 2pi k / 512)
    var tw_re: f32[>..] = []; tw_re.resize(512, 0.0);
    var tw_im: f32[>..] = []; tw_im.resize(512, 0.0);
    let pi2: f64 = 6.28318530717958647692;
    for k in 0..512 {
        let ang = -pi2 * k / 512.0;
        tw_re[k] = cos(ang) as f32;
        tw_im[k] = sin(ang) as f32;
    }

    // GPU buffers
    let b_mask = vk_buf_create(n2 * 4); let _ = vk_upload_f32(b_mask, mask_k);
    let b_twr = vk_buf_create(512 * 4); let _ = vk_upload_f32(b_twr, tw_re);
    let b_twi = vk_buf_create(512 * 4); let _ = vk_upload_f32(b_twi, tw_im);
    let b_mode_fista = vk_buf_create(4); let mf: u32[1] = [0]; let _ = vk_upload_u32(b_mode_fista, mf);
    let b_mode_synth = vk_buf_create(4); let ms_cfg: u32[1] = [1]; let _ = vk_upload_u32(b_mode_synth, ms_cfg);

    let b_yre = vk_buf_create(n2 * 4);
    let b_yim = vk_buf_create(n2 * 4);
    let b_zre = vk_buf_create(n2 * 4);
    let b_tre = vk_buf_create(n2 * 4);
    let b_tim = vk_buf_create(n2 * 4);
    let b_xold = vk_buf_create(n2 * 4);

    // Pre-allocate 32 per-iteration FUSED `row_ifft_prox` pipelines + 1 zero-filled init pipeline
    var p_ifft_prox: i64[>..] = [];
    var tk: f64 = 1.0;
    for it in 0..n_iters {
        let tk_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
        let beta = ((tk - 1.0) / tk_next) as f32;
        tk = tk_next;
        let bp = vk_buf_create(20);
        let pv: f32[5] = [0.008, 0.12, beta, it & 1, 0.0];
        let _ = vk_upload_f32(bp, pv);

        let pp = vk_pipe_create(SHADER_ROW_IFFT_PROX, 5, 2);
        let ro_p: i64[5] = [b_tre, b_tim, b_twr, b_twi, bp];
        let rw_p: i64[2] = [b_xold, b_zre];
        let _ = vk_pipe_bind(pp, ro_p, rw_p);
        p_ifft_prox.push(pp);
    }

    let bp_zf = vk_buf_create(20);
    let pv_zf: f32[5] = [0.0, 0.0, 0.0, 0.0, 1.0];
    let _ = vk_upload_f32(bp_zf, pv_zf);
    let p_ifft_zf = vk_pipe_create(SHADER_ROW_IFFT_PROX, 5, 2);
    let ro_zf: i64[5] = [b_tre, b_tim, b_twr, b_twi, bp_zf];
    let rw_zf: i64[2] = [b_xold, b_zre];
    let _ = vk_pipe_bind(p_ifft_zf, ro_zf, rw_zf);

    let p_row_fwd = vk_pipe_create(SHADER_ROW_FFT_FWD, 3, 2);
    let ro_rf: i64[3] = [b_zre, b_twr, b_twi];
    let rw_rf: i64[2] = [b_tre, b_tim];
    let _ = vk_pipe_bind(p_row_fwd, ro_rf, rw_rf);

    let p_col_synth = vk_pipe_create(SHADER_COL_FFT_DC_IFFT, 6, 2);
    let ro_cs: i64[6] = [b_yre, b_yim, b_mask, b_twr, b_twi, b_mode_synth];
    let rw_cs: i64[2] = [b_tre, b_tim];
    let _ = vk_pipe_bind(p_col_synth, ro_cs, rw_cs);

    let p_col_fused = vk_pipe_create(SHADER_COL_FFT_DC_IFFT, 6, 2);
    let ro_cf: i64[6] = [b_yre, b_yim, b_mask, b_twr, b_twi, b_mode_fista];
    let rw_cf: i64[2] = [b_tre, b_tim];
    let _ = vk_pipe_bind(p_col_fused, ro_cf, rw_cf);

    // 1. Synthesize undersampled k-space y_k in coalesced Radix-8 layout on GPU
    let _ = vk_upload_f32(b_zre, gt);
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(p_row_fwd, 256, 1, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_col_synth, 64, 1, 1);
    let _ = vk_cmd_submit_timed();

    var y_re: f32[>..] = []; y_re.resize(n2, 0.0);
    var y_im: f32[>..] = []; y_im.resize(n2, 0.0);
    let _ = vk_download_f32(b_tre, y_re);
    let _ = vk_download_f32(b_tim, y_im);
    for i in 0..n2 { y_re[i] *= mask_k[i]; y_im[i] *= mask_k[i]; }
    let _ = vk_upload_f32(b_yre, y_re);
    let _ = vk_upload_f32(b_yim, y_im);

    // 2. Zero-filled baseline reconstruction on GPU
    let _ = vk_upload_f32(b_zre, zeros);
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(p_row_fwd, 256, 1, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_col_fused, 64, 1, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_ifft_zf, 256, 1, 1);
    let _ = vk_cmd_submit_timed();

    var zf_img: f32[>..] = []; zf_img.resize(n2, 0.0);
    let _ = vk_download_f32(b_xold, zf_img);
    let psnr_zf = compute_psnr(gt, zf_img);

    // 3. Timed 32-iteration FISTA reconstruction (ONLY 3 coalesced dispatches/iter, ZERO transpose!)
    var total_ns: f64 = 0.0;
    for rep in 0..(n_reps + 2) {
        let _ = vk_upload_f32(b_xold, zf_img);
        let _ = vk_upload_f32(b_zre, zf_img);
        let _ = vk_cmd_begin();
        for it in 0..n_iters {
            let _ = vk_cmd_dispatch(p_row_fwd, 256, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_col_fused, 64, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_ifft_prox[it], 256, 1, 1);
            if it + 1 < n_iters { vk_cmd_barrier(); }
        }
        let dt = vk_cmd_submit_timed();
        if rep >= 2 { total_ns += dt; }
    }

    var rec: f32[>..] = []; rec.resize(n2, 0.0);
    let _ = vk_download_f32(b_xold, rec);
    let psnr_fista = compute_psnr(gt, rec);
    var sum_rec: f64 = 0.0;
    for i in 0..n2 { sum_rec += rec[i]; }

    let avg_ms = total_ns / n_reps / 1000000.0;
    let slices_s = 1000.0 / avg_ms;
    let gpix_s = (n2 * n_iters) / (avg_ms * 1000000.0);
    var msg: u8[>..] = [];
    format(msg, "Goose GPU MRI CS (Radix-8 Fused, AnTT-verified) | 512x512x", n_iters, " accel=", n2 / kept, "x | ");
    format_flt(msg, avg_ms, 2);
    format(msg, " ms/slice (");
    format_flt(msg, slices_s, 1);
    format(msg, " slices/s, ");
    format_flt(msg, gpix_s, 2);
    format(msg, " G pix-iters/s) | PSNR: ");
    format_flt(msg, psnr_zf, 2);
    format(msg, " -> ");
    format_flt(msg, psnr_fista, 2);
    format(msg, " dB | sum=");
    format_flt(msg, sum_rec, 1);
    print(msg);
    vk_shutdown();
}
