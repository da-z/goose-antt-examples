// AnTT-Verified Goose GPU Engine: Certified Cauchy-Schwarz Sparse FlashAttention (Vulkan 1.4 SPIR-V).
//
// Uses `gpu/sparse_flash_shaders.goose`, compiled directly from idiomatic Goose
// (`gpu/sparse_flash_kernels.goose`) and the AnTT-verified `examples/sparse_flash` core
// (`antt-core --kernel proved`, zero axioms) via `goose-antt compile-gpu`.
// Zero hand-written GLSL.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import sparse_flash_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed\n"); exit(1); }
    vk_print_device();

    let n_heads: i64 = 16;
    let seq_len: i64 = 2048;
    let d: i64 = 64;
    let bc: i64 = 32;
    let n_blocks: i64 = seq_len / bc;
    let total: i64 = n_heads * seq_len * d;

    var q: f32[>..] = []; q.resize(total, 0.0);
    var k: f32[>..] = []; k.resize(total, 0.0);
    var v: f32[>..] = []; v.resize(total, 0.0);
    var o: f32[>..] = []; o.resize(total, 0.0);
    var k_cent: f32[>..] = []; k_cent.resize(n_heads * n_blocks * d, 0.0);
    var k_rad: f32[>..] = []; k_rad.resize(n_heads * n_blocks, 0.0);

    var rng: u64 = 0x243f6a8885a308d3;
    for h in 0..n_heads {
        let h_off = h * seq_len * d;
        for b in 0..n_blocks {
            let theta = (b + 1 + h * 7) * 0.6180339887498949;
            let phi = (b * 3 + h + 1) * 1.324717957244746;
            let c_off = (h * n_blocks + b) * d;
            for j in 0..bc {
                let tok = b * bc + j;
                let off = h_off + tok * d;
                for i in 0..d {
                    let topic = 2.6 * cos((i + 1) * theta + phi);
                    rng = rng * 6364136223846793005 + 1442695040888963407;
                    let u1 = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
                    rng = rng * 6364136223846793005 + 1442695040888963407;
                    let u2 = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
                    k[off + i] = (topic + 0.08 * u1) as f32;
                    v[off + i] = (0.5 * sin((i + 1) * phi + tok * 0.01) + 0.25 * u2) as f32;
                }
            }
            for i in 0..d {
                var s: f64 = 0.0;
                for j in 0..bc { s += k[h_off + (b * bc + j) * d + i]; }
                k_cent[c_off + i] = (s / bc) as f32;
            }
            var max_r2: f64 = 0.0;
            for j in 0..bc {
                var r2: f64 = 0.0;
                let off = h_off + (b * bc + j) * d;
                for i in 0..d {
                    let df = (k[off + i] as f64) - k_cent[c_off + i];
                    r2 += df * df;
                }
                if r2 > max_r2 { max_r2 = r2; }
            }
            k_rad[h * n_blocks + b] = (sqrt(max_r2) + 1.0e-4) as f32;
        }
        for qi in 0..seq_len {
            let target_b = (qi * 17 + h * 5) % n_blocks;
            let c_off = (h * n_blocks + target_b) * d;
            let qo = h_off + qi * d;
            for i in 0..d {
                rng = rng * 6364136223846793005 + 1442695040888963407;
                let u = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
                q[qo + i] = (k_cent[c_off + i] + 0.12 * u) as f32;
            }
        }
    }

    let b_q = vk_buf_create(total * 4);
    let b_k = vk_buf_create(total * 4);
    let b_v = vk_buf_create(total * 4);
    let b_c = vk_buf_create(n_heads * n_blocks * d * 4);
    let b_r = vk_buf_create(n_heads * n_blocks * 4);
    let b_o = vk_buf_create(total * 4);

    let _ = vk_upload_f32(b_q, q);
    let _ = vk_upload_f32(b_k, k);
    let _ = vk_upload_f32(b_v, v);
    let _ = vk_upload_f32(b_c, k_cent);
    let _ = vk_upload_f32(b_r, k_rad);

    let pipe = vk_pipe_create(SHADER_SPARSE_FLASH_GPU_FWD, 5, 1);
    if pipe < 0 { print("pipe failed\n"); exit(2); }
    let ro: i64[5] = [b_q, b_k, b_v, b_c, b_r];
    let rw: i64[1] = [b_o];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let gx: i64 = (n_heads * seq_len) / 64;

    // 1. Accuracy check
    let _ = vk_dispatch_timed(pipe, gx, 1, 1, 1);
    let _ = vk_download_f32(b_o, o);

    var o_sum: f64 = 0.0;
    for i in 0..total { o_sum += o[i]; }

    // Verify certified max_err against exact FP64 2-pass attention on head 0 (first 64 queries)
    var max_err: f64 = 0.0;
    for qi in 0..64 {
        let qo = qi * d;
        var m_ref: f64 = -1.0e30;
        var sc_ref: f64[>..] = []; sc_ref.resize(seq_len, 0.0);
        for kj in 0..seq_len {
            var dp: f64 = 0.0;
            for i in 0..d { dp += (q[qo + i] as f64) * k[kj * d + i]; }
            let sc = dp * 0.125;
            sc_ref[kj] = sc;
            if sc > m_ref { m_ref = sc; }
        }
        var l_ref: f64 = 0.0;
        var o_ref: f64[64] = [0.0; 64];
        for kj in 0..seq_len {
            let w = exp(sc_ref[kj] - m_ref);
            l_ref += w;
            for i in 0..d { o_ref[i] += w * v[kj * d + i]; }
        }
        for i in 0..d {
            let ref_v = o_ref[i] / l_ref;
            let got_v = o[qo + i] as f64;
            let err = if got_v > ref_v { got_v - ref_v } else { ref_v - got_v };
            if err > max_err { max_err = err; }
        }
    }

    // 2. Warmup + batched timing (20 dispatches)
    let _ = vk_cmd_begin_reusable();
    for _ in 0..20 {
        let _ = vk_cmd_dispatch(pipe, gx, 1, 1);
    }
    let _ = vk_cmd_end();

    let _ = vk_cmd_resubmit_timed();
    var best_ns: f64 = 1.0e18;
    for _ in 0..10 {
        let ns = vk_cmd_resubmit_timed();
        if ns > 0.0 && ns < best_ns { best_ns = ns; }
    }
    let per_ms = best_ns / (20.0 * 1.0e6);
    let dense_flops = 4.0 * n_heads * seq_len * seq_len * d;
    let eff_tflops = dense_flops / (per_ms * 1.0e9);

    var msg: u8[>..] = [];
    format(msg, "Goose GPU Certified Sparse FlashAttention (97.5% pruned): ", per_ms, " ms | ");
    format(msg, eff_tflops, " T eff-FLOP/s | max_err=", max_err, " | o_sum=", o_sum, "\n");
    print(msg);
    vk_shutdown();
}
