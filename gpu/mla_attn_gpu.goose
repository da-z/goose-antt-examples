// Goose GPU AnTT-Verified DeepSeek Multi-Head Latent Attention (MLA)
// (Vulkan 1.4 SPIR-V, FlashDecoding Split-KV, zero hand-written GLSL, zero host sync).

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import mla_attn_shaders;

fn lcg_next(state: u64&) -> f32 {
    state = state * 6364136223846793005 + 1442695040888963407;
    let bits = ((state >> 33) & 0x7FFFFFFF) as i64;
    bits * (1.0 / 2147483648.0)
}

fn main() {
    let n_batch: i64 = 16;
    let n_heads: i64 = 16;
    let seq_len: i64 = 4096;
    let dh: i64 = 64;
    let dc: i64 = 64;
    let n_splits: i64 = 16;

    var q_all: f32[>..] = [];
    q_all.resize(n_batch * n_heads * dh, 0.0);
    var c_kv: f32[>..] = [];
    c_kv.resize(n_batch * seq_len * dc, 0.0);
    var w_uk: f32[>..] = [];
    w_uk.resize(n_heads * dh * dc, 0.0);
    var w_uv: f32[>..] = [];
    w_uv.resize(n_heads * dc * dh, 0.0);
    var out_all: f32[>..] = [];
    out_all.resize(n_batch * n_heads * dh, 0.0);

    var rng: u64 = 0xA0761D6478BD642F;
    for i in 0..q_all.len { q_all[i] = (lcg_next(rng) - 0.5) * 0.8; }
    for i in 0..c_kv.len { c_kv[i] = (lcg_next(rng) - 0.5) * 0.8; }
    for i in 0..w_uk.len { w_uk[i] = (lcg_next(rng) - 0.5) * 0.25; }
    for i in 0..w_uv.len { w_uv[i] = (lcg_next(rng) - 0.5) * 0.25; }

    vk_init();

    let b_q    = vk_buf_create(q_all.len * 4);
    let b_ckv  = vk_buf_create(c_kv.len * 4);
    let b_wuk  = vk_buf_create(w_uk.len * 4);
    let b_wuv  = vk_buf_create(w_uv.len * 4);
    let b_qabs = vk_buf_create(q_all.len * 4);
    let b_po   = vk_buf_create(n_batch * n_splits * n_heads * dc * 4);
    let b_pm   = vk_buf_create(n_batch * n_splits * n_heads * 4);
    let b_pl   = vk_buf_create(n_batch * n_splits * n_heads * 4);
    let b_out  = vk_buf_create(out_all.len * 4);

    vk_upload_f32(b_q, q_all);
    vk_upload_f32(b_ckv, c_kv);
    vk_upload_f32(b_wuk, w_uk);
    vk_upload_f32(b_wuv, w_uv);

    let p_abs = vk_pipe_create(SHADER_MLA_ABSORB_Q_GPU, 2, 1);
    let ro_abs: i64[2] = [b_q, b_wuk];
    let rw_abs: i64[1] = [b_qabs];
    vk_pipe_bind(p_abs, ro_abs, rw_abs);

    let p_kv = vk_pipe_create(SHADER_MLA_SPLIT_KV_GPU, 2, 3);
    let ro_kv: i64[2] = [b_qabs, b_ckv];
    let rw_kv: i64[3] = [b_po, b_pm, b_pl];
    vk_pipe_bind(p_kv, ro_kv, rw_kv);

    let p_cmb = vk_pipe_create(SHADER_MLA_COMBINE_PROJ_GPU, 4, 1);
    let ro_cmb: i64[4] = [b_po, b_pm, b_pl, b_wuv];
    let rw_cmb: i64[1] = [b_out];
    vk_pipe_bind(p_cmb, ro_cmb, rw_cmb);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 32 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_abs, n_batch, n_heads, 1);  vk_cmd_barrier();
            vk_cmd_dispatch(p_kv, n_splits, n_batch, 1);  vk_cmd_barrier();
            vk_cmd_dispatch(p_cmb, n_batch, n_heads, 1);  vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_out, out_all);
            var out_sum: f64 = 0.0;
            var out_l2: f64 = 0.0;
            for i in 0..out_all.len {
                let v: f64 = out_all[i];
                out_sum = out_sum + v;
                out_l2 = out_l2 + v * v;
            }
            print("Goose GPU Absorbed MLA verify: out_sum=", out_sum, " l2=", sqrt(out_l2), "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..8 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 32.0;
                if ms < best_ms { best_ms = ms; }
            }
            let mha_flops: f64 = 4.0 * n_batch * n_heads * seq_len * dh;
            let tflops = mha_flops / (best_ms * 1.0e9);
            print("Goose GPU Absorbed MLA Decode (B=16, H=16, L=4096, dc=64): ",
                  best_ms, " ms/step | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
