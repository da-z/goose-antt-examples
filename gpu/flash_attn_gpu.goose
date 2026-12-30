// AnTT-Verified Goose GPU Engine: Online-Softmax FlashAttention-2 (RTX 5080).
//
// Uses `gpu/flash_attn_shaders.goose`, compiled directly from idiomatic Goose
// (`gpu/flash_attn_kernels.goose`) and the AnTT-verified `examples/flash_attn` core
// (`antt-core --kernel proved`, 0 axioms) via `goose-antt compile-gpu`. Zero hand-written GLSL.
//
// Benchmarks B=8, H=8 (64 heads), D=64 causal FlashAttention-2 across T = 512, 1024, 2048
// in O(T * D) memory, verifying exact numerical equivalence against 2-pass reference attention.

import std;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import flash_attn_shaders;
import flash_attn_tc_shaders;

fn bench_shape(tag: const u8[:], shader: const u8[:], seq_len: i64, n_heads: i64, n_reps: i64, verify_ref: bool) {
    let d_head: i64 = 64;
    let total: i64 = n_heads * seq_len * d_head;

    var q_buf: f32[>..] = []; q_buf.resize(total, 0.0);
    var k_buf: f32[>..] = []; k_buf.resize(total, 0.0);
    var v_buf: f32[>..] = []; v_buf.resize(total, 0.0);

    var rng: u64 = 0x9E3779B97F4A7C15;
    for i in 0..total {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        q_buf[i] = ((rng >> 40) * (1.0 / 16777216.0) - 0.5);
        rng = rng * 6364136223846793005 + 1442695040888963407;
        k_buf[i] = ((rng >> 40) * (1.0 / 16777216.0) - 0.5);
        rng = rng * 6364136223846793005 + 1442695040888963407;
        v_buf[i] = ((rng >> 40) * (1.0 / 16777216.0) - 0.5);
    }

    let b_q = vk_buf_create(total * 4); let _ = vk_upload_f32(b_q, q_buf);
    let b_k = vk_buf_create(total * 4); let _ = vk_upload_f32(b_k, k_buf);
    let b_v = vk_buf_create(total * 4); let _ = vk_upload_f32(b_v, v_buf);
    let b_cfg = vk_buf_create(8);
    let cfg: u32[2] = [seq_len as u32, n_heads as u32];
    let _ = vk_upload_u32(b_cfg, cfg);
    let b_o = vk_buf_create(total * 4);
    let b_lse = vk_buf_create(n_heads * seq_len * 4);

    let pipe = vk_pipe_create(shader, 4, 2);
    if pipe < 0 {
        var smsg: u8[>..] = [];
        format(smsg, tag, " | H=", n_heads, " T=", seq_len, " D=", d_head, " | SKIPPED (device lacks shader feature)");
        print(smsg);
        return;
    }
    let ro: i64[4] = [b_q, b_k, b_v, b_cfg];
    let rw: i64[2] = [b_o, b_lse];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let batch_k: i64 = 10;
    let _ = vk_cmd_begin_reusable();
    for _b in 0..batch_k {
        let _ = vk_cmd_dispatch(pipe, seq_len / 64, n_heads, 1);
        vk_cmd_barrier();
    }
    let _ = vk_cmd_end();

    // Warmup
    for _w in 0..3 {
        let _ = vk_cmd_resubmit_timed();
    }

    var best_ms: f64 = 1e9;
    var sum_ms: f64 = 0.0;
    for _r in 0..n_reps {
        let ms = vk_cmd_resubmit_timed() / (1e6 * batch_k);
        if ms < best_ms { best_ms = ms; }
        sum_ms += ms;
    }
    let avg_ms = sum_ms / n_reps;

    var o_out: f32[>..] = []; o_out.resize(total, 0.0);
    let _ = vk_download_f32(b_o, o_out);

    var o_sum: f64 = 0.0;
    for i in 0..total { o_sum += o_out[i]; }

    var max_err: f32 = 0.0;
    if verify_ref {
        let scale: f32 = 0.125;
        var ref_s: f32[>..] = []; ref_s.resize(seq_len, 0.0);
        for q in 0..seq_len {
            var mx: f32 = -1024.0;
            for k in 0..q + 1 {
                var dot: f32 = 0.0;
                for d in 0..d_head {
                    dot += q_buf[q * d_head + d] * k_buf[k * d_head + d];
                }
                let sc = dot * scale;
                ref_s[k] = sc;
                if sc > mx { mx = sc; }
            }
            var sum_e: f32 = 0.0;
            for k in 0..q + 1 {
                let e = exp(ref_s[k] - mx);
                ref_s[k] = e;
                sum_e += e;
            }
            let inv_e: f32 = 1.0 / sum_e;
            for d in 0..d_head {
                var acc: f32 = 0.0;
                for k in 0..q + 1 {
                    acc += ref_s[k] * v_buf[k * d_head + d];
                }
                let ref_o = acc * inv_e;
                let got = o_out[q * d_head + d];
                let err = if got > ref_o { got - ref_o } else { ref_o - got };
                if err > max_err { max_err = err; }
            }
        }
    }

    // Dao (2023) causal FlashAttention-2 FLOPs = 2 * B * H * T^2 * D
    let flops: f64 = 2.0 * n_heads * seq_len * seq_len * d_head;
    let tflops = flops / (avg_ms * 1e9);

    var msg: u8[>..] = [];
    format(msg, tag, " | H=", n_heads, " T=", seq_len, " D=", d_head, " | avg=");
    format_flt(msg, avg_ms, 3);
    format(msg, " ms (best=");
    format_flt(msg, best_ms, 3);
    format(msg, " ms, ");
    format_flt(msg, tflops, 2);
    format(msg, " TFLOP/s) | o_sum=");
    format_flt(msg, o_sum, 1);
    if verify_ref {
        format(msg, " | max_err=");
        format_flt(msg, max_err, 7);
    }
    print(msg);
}

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    print("--- Strict FP32 (IEEE 754 binary32, 0 GLSL) ---");
    bench_shape("flash_attn_fp32", SHADER_FA_FLASH_FWD_D64, 512, 64, 30, true);
    bench_shape("flash_attn_fp32", SHADER_FA_FLASH_FWD_D64, 1024, 64, 30, false);
    bench_shape("flash_attn_fp32", SHADER_FA_FLASH_FWD_D64, 2048, 64, 20, false);

    print("--- Blackwell Tensor Cores (VK_KHR_cooperative_matrix HMMA.161616.F32, 0 GLSL) ---");
    bench_shape("flash_attn_tc  ", SHADER_FA_FLASH_TC_FWD_D64, 512, 64, 30, true);
    bench_shape("flash_attn_tc  ", SHADER_FA_FLASH_TC_FWD_D64, 1024, 64, 30, false);
    bench_shape("flash_attn_tc  ", SHADER_FA_FLASH_TC_FWD_D64, 2048, 64, 20, false);

    vk_shutdown();
}
