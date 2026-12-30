// Goose-Torch GPU: AnTT-Verified Karpathy nanoGPT on RTX 5080 (Vulkan SPIR-V).
//
// Complete character-level Pre-LN Transformer Language Model trained end-to-end on
// Karpathy's Tiny Shakespeare dataset (1.11M chars, V=65) directly on the RTX 5080.
// Built from idiomatic Goose GPU kernels (`gpu/nanogpt_kernels.goose`) +
// `examples/goose_torch/` compiled to Vulkan 1.4 SPIR-V via `goose-antt compile-gpu`:
//   - gt_rmsnorm_denom : pole-free RMSNorm denominator
//   - gt_causal_mask   : exact zero future-token leakage in self-attention
//   - gt_softmax_shift : overflow-free max-shifted softmax
//   - gt_gelu_approx   : SFU-free smooth GELU activation
//   - gt_cross_entropy : non-negative cross-entropy loss
//   - gt_adamw_step    : bounded AdamW weight update

import std;
import os;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import nanogpt_shaders;

struct ParamBuf {
    n: i64,
    wd: f32,
    w: i64,
    dw: i64,
    m: i64,
    v: i64,
    cfg: i64,
    pipe: i64,
}

fn make_param(n: i64, std_dev: f32, init_val: f32, wd: f32, lr: f32, g_adam_bc: i64, rng: u64&) -> ParamBuf {
    var host: f32[>..] = []; host.resize(n, init_val);
    if std_dev > 0.0 {
        for i in 0..n {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let u: f32 = ((rng & 0xffffff) * 5.9604645e-8) * 2.0 - 1.0;
            host[i] = u * std_dev;
        }
    }
    var zeros: f32[>..] = []; zeros.resize(n, 0.0);
    let bw = vk_buf_create(n * 4); let _ = vk_upload_f32(bw, host);
    let bdw = vk_buf_create(n * 4);
    let bm = vk_buf_create(n * 4); let _ = vk_upload_f32(bm, zeros);
    let bv = vk_buf_create(n * 4); let _ = vk_upload_f32(bv, zeros);
    let bcfg = vk_buf_create_host(24);
    let _ = vk_upload_f32(bcfg, [n as f32, lr, wd, 0.9, 0.999, 1.0e-8]);
    let p = vk_pipe_create(SHADER_ADAMW, 3, 3);
    let _ = vk_pipe_bind(p, [bdw, bcfg, g_adam_bc], [bw, bm, bv]);
    return ParamBuf { n: n, wd: wd, w: bw, dw: bdw, m: bm, v: bv, cfg: bcfg, pipe: p };
}

fn main() {
    var text: u8[>..] = [];
    if !read_file("/tmp/goose-antt/shakespeare/input.txt", text) || text.len < 10000 {
        print("nanogpt_gpu: failed to read /tmp/goose-antt/shakespeare/input.txt");
        exit(1);
    }

    // Build character vocabulary (exact Karpathy Tiny Shakespeare V=65)
    var seen: u8[256] = [0; 256];
    for ch in text { seen[ch] = 1; }
    var itos: u8[>..] = [];
    var stoi: u32[256] = [0; 256];
    for c in 0..256 {
        if seen[c] != 0 {
            stoi[c] = itos.len as u32;
            itos.push(c as u8);
        }
    }
    let V: i64 = itos.len;
    let V_PAD: i64 = 128; // padded stride for vec4 lm_head GEMMs (cols V..V_PAD-1 ignored by CE/inference, dLogits=0)
    var data: u32[>..] = []; data.resize(text.len, 0);
    for i in 0..text.len { data[i] = stoi[text[i]]; }
    let n_train = (data.len * 9) / 10;

    // Model hyperparameters: 2-layer Pre-LN Transformer (C=128, 4 heads, T=64, B=64)
    let B: i64 = 64;
    let T: i64 = 64;
    let BT: i64 = B * T;
    let C: i64 = 128;
    let H: i64 = 4;
    let FFN: i64 = 512;
    let n_steps: i64 = 1000;

    if vk_init() != 0 { print("vk_init failed"); exit(2); }
    vk_print_device();

    let lr: f32 = 0.003;
    let g_data = vk_buf_create(data.len * 4);
    let _ = vk_upload_u32(g_data, data);
    let g_step_state = vk_buf_create(16);
    let _ = vk_upload_u32(g_step_state, [0 as u32, (n_train - T - 1) as u32, B as u32, T as u32]);
    let g_adam_bc = vk_buf_create(16);

    var rng: u64 = 0x517cc1b727220a95;
    // Embeddings & LM Head
    let p_wte = make_param(V * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_wpe = make_param(T * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_lnf = make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng);
    let p_lmh = make_param(C * V_PAD, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);

    // Layer 0 & Layer 1 parameters (Pre-LN Attention + GELU MLP)
    var p_ln1: ParamBuf[>..] = []; var p_qkv: ParamBuf[>..] = []; var p_prj: ParamBuf[>..] = [];
    var p_ln2: ParamBuf[>..] = []; var p_fc1: ParamBuf[>..] = []; var p_fc2: ParamBuf[>..] = [];
    for _ in 0..2 {
        p_ln1.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_qkv.push(make_param(C * 3 * C, 0.05, 0.0, 0.01, lr, g_adam_bc, rng));
        p_prj.push(make_param(C * C, 0.035, 0.0, 0.01, lr, g_adam_bc, rng));
        p_ln2.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_fc1.push(make_param(C * FFN, 0.05, 0.0, 0.01, lr, g_adam_bc, rng));
        p_fc2.push(make_param(FFN * C, 0.025, 0.0, 0.01, lr, g_adam_bc, rng));
    }

    // Batch input/target buffers (host-mapped for fast zero-staging upload!)
    let g_tok = vk_buf_create_host(BT * 4);
    let g_tgt = vk_buf_create_host(BT * 4);

    // Activations per layer
    let g_x0 = vk_buf_create(BT * C * 4);
    let g_x1 = vk_buf_create(BT * C * 4);
    let g_x2 = vk_buf_create(BT * C * 4);
    let x_in: i64[2] = [g_x0, g_x1];
    let x_out: i64[2] = [g_x1, g_x2];

    var g_ln1y: i64[2] = [0; 2]; var g_rstd1: i64[2] = [0; 2];
    var g_qkv: i64[2] = [0; 2];  var g_att: i64[2] = [0; 2]; var g_P: i64[2] = [0; 2];
    var g_res1: i64[2] = [0; 2];
    var g_ln2y: i64[2] = [0; 2]; var g_rstd2: i64[2] = [0; 2];
    var g_fc1: i64[2] = [0; 2];  var g_gelu: i64[2] = [0; 2];
    for l in 0..2 {
        g_ln1y[l] = vk_buf_create(BT * C * 4); g_rstd1[l] = vk_buf_create(BT * 4);
        g_qkv[l] = vk_buf_create(BT * 3 * C * 4); g_att[l] = vk_buf_create(BT * C * 4);
        g_P[l] = vk_buf_create(B * H * T * T * 4);
        g_res1[l] = vk_buf_create(BT * C * 4);
        g_ln2y[l] = vk_buf_create(BT * C * 4); g_rstd2[l] = vk_buf_create(BT * 4);
        g_fc1[l] = vk_buf_create(BT * FFN * 4); g_gelu[l] = vk_buf_create(BT * FFN * 4);
    }

    let g_lnfy = vk_buf_create(BT * C * 4);
    let g_rstdf = vk_buf_create(BT * 4);
    let g_logits = vk_buf_create(BT * V_PAD * 4);
    let g_logits_inf = vk_buf_create_host(T * V_PAD * 4);
    let g_dlogits = vk_buf_create(BT * V_PAD * 4);
    let g_losses = vk_buf_create_host(BT * 4);

    // Scratch gradient buffers (reused across layers during backward!)
    let g_dx = vk_buf_create(BT * C * 4);
    let g_dx2 = vk_buf_create(BT * C * 4);
    let g_dqkv = vk_buf_create(BT * 3 * C * 4);
    let g_datt = vk_buf_create(BT * C * 4);
    let g_dS = vk_buf_create(B * H * T * T * 4);
    let g_dfc1 = vk_buf_create(BT * FFN * 4);
    let g_dw_part = vk_buf_create(16 * FFN * C * 4); // Split-K=16 scratch for dW reductions
    let g_dg_part = vk_buf_create(16 * C * 4);       // Split-M=16 scratch for RMSNorm dG
    let cfg_dg = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_dg, [0 as u32, 1, C as u32, 0]);

    // Static shape config buffers
    let cfg_emb = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_emb, [B as u32, T as u32, C as u32, 0]);
    let cfg_wte = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_wte, [BT as u32, V as u32, C as u32, 0]);
    let cfg_rms = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_rms, [BT as u32, C as u32, 0, 0]);
    let cfg_rmsa = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_rmsa, [BT as u32, C as u32, 1, 0]);
    let cfg_qkv = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_qkv, [BT as u32, C as u32, (3 * C) as u32, 0]);
    let cfg_att = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_att, [B as u32, T as u32, C as u32, H as u32]);
    let cfg_cc = vk_buf_create_host(16);   let _ = vk_upload_u32(cfg_cc, [BT as u32, C as u32, C as u32, 0]);
    let cfg_fc1 = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_fc1, [BT as u32, C as u32, FFN as u32, 0]);
    let cfg_fc2 = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_fc2, [BT as u32, FFN as u32, C as u32, 0]);
    let cfg_lmh = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_lmh, [BT as u32, C as u32, V_PAD as u32, 0]);
    let cfg_ce = vk_buf_create_host(16);   let _ = vk_upload_u32(cfg_ce, [BT as u32, V as u32, V_PAD as u32, 0]);

    // Build & bind all forward + backward pipelines
    let pi_step_tick = vk_pipe_create(SHADER_STEP_TICK, 0, 2);
    let _ = vk_pipe_bind(pi_step_tick, [], [g_step_state, g_adam_bc]);
    let pi_sample_batch = vk_pipe_create(SHADER_SAMPLE_BATCH, 2, 2);
    let _ = vk_pipe_bind(pi_sample_batch, [g_data, g_step_state], [g_tok, g_tgt]);

    let pi_emb_f = vk_pipe_create(SHADER_EMB_FWD, 4, 1);
    let _ = vk_pipe_bind(pi_emb_f, [g_tok, p_wte.w, p_wpe.w, cfg_emb], [g_x0]);
    let pi_wte_b = vk_pipe_create(SHADER_EMB_BWD_WTE, 3, 1);
    let _ = vk_pipe_bind(pi_wte_b, [g_tok, g_dx, cfg_wte], [g_dw_part]);
    let pi_wte_br = vk_pipe_create(SHADER_WTE_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_wte_br, [g_dw_part, cfg_wte], [p_wte.dw]);
    let pi_wpe_b = vk_pipe_create(SHADER_EMB_BWD_WPE, 2, 1);
    let _ = vk_pipe_bind(pi_wpe_b, [g_dx, cfg_emb], [p_wpe.dw]);

    var pi_ln1_f: i64[2] = [0; 2]; var pi_qkv_f: i64[2] = [0; 2]; var pi_att_f: i64[2] = [0; 2];
    var pi_prj_f: i64[2] = [0; 2];
    var pi_ln2_f: i64[2] = [0; 2]; var pi_fc1_f: i64[2] = [0; 2];
    var pi_fc2_f: i64[2] = [0; 2];

    var pi_fc2_dx: i64[2] = [0; 2]; var pi_fc2_dw: i64[2] = [0; 2]; var pi_fc2_dwr: i64[2] = [0; 2];
    var pi_fc1_dx: i64[2] = [0; 2]; var pi_fc1_dw: i64[2] = [0; 2]; var pi_fc1_dwr: i64[2] = [0; 2];
    var pi_ln2_dx: i64[2] = [0; 2]; var pi_ln2_dg: i64[2] = [0; 2]; var pi_ln2_dgr: i64[2] = [0; 2];
    var pi_prj_dx: i64[2] = [0; 2]; var pi_prj_dw: i64[2] = [0; 2]; var pi_prj_dwr: i64[2] = [0; 2];
    var pi_att_bq: i64[2] = [0; 2]; var pi_att_bkv: i64[2] = [0; 2];
    var pi_qkv_dx: i64[2] = [0; 2]; var pi_qkv_dw: i64[2] = [0; 2]; var pi_qkv_dwr: i64[2] = [0; 2];
    var pi_ln1_dx: i64[2] = [0; 2]; var pi_ln1_dg: i64[2] = [0; 2]; var pi_ln1_dgr: i64[2] = [0; 2];

    for l in 0..2 {
        pi_ln1_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln1_f[l], [x_in[l], p_ln1[l].w, cfg_rms], [g_ln1y[l], g_rstd1[l]]);
        pi_qkv_f[l] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_f[l], [g_ln1y[l], p_qkv[l].w, cfg_qkv], [g_qkv[l]]);
        pi_att_f[l] = vk_pipe_create(SHADER_ATTN_FWD, 2, 2);
        let _ = vk_pipe_bind(pi_att_f[l], [g_qkv[l], cfg_att], [g_att[l], g_P[l]]);
        pi_prj_f[l] = vk_pipe_create(SHADER_GEMM_FWD_ADD, 4, 1);
        let _ = vk_pipe_bind(pi_prj_f[l], [g_att[l], p_prj[l].w, x_in[l], cfg_cc], [g_res1[l]]);
        pi_ln2_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln2_f[l], [g_res1[l], p_ln2[l].w, cfg_rms], [g_ln2y[l], g_rstd2[l]]);
        pi_fc1_f[l] = vk_pipe_create(SHADER_GEMM_FWD_GELU, 3, 2);
        let _ = vk_pipe_bind(pi_fc1_f[l], [g_ln2y[l], p_fc1[l].w, cfg_fc1], [g_fc1[l], g_gelu[l]]);
        pi_fc2_f[l] = vk_pipe_create(SHADER_GEMM_FWD_ADD, 4, 1);
        let _ = vk_pipe_bind(pi_fc2_f[l], [g_gelu[l], p_fc2[l].w, g_res1[l], cfg_fc2], [x_out[l]]);

        // Backward through MLP + residual (g_dx holds incoming d(x_out[l]); fused fc2_dx + gelu_bwd!)
        pi_fc2_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_GELU, 4, 1);
        let _ = vk_pipe_bind(pi_fc2_dx[l], [g_dx, p_fc2[l].w, g_fc1[l], cfg_fc2], [g_dfc1]);
        pi_fc2_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_fc2_dw[l], [g_gelu[l], g_dx, cfg_fc2], [g_dw_part]);
        pi_fc2_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_fc2_dwr[l], [g_dw_part, cfg_fc2], [p_fc2[l].dw]);
        pi_fc1_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_dx[l], [g_dfc1, p_fc1[l].w, cfg_fc1], [g_dx2]);
        pi_fc1_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_dw[l], [g_ln2y[l], g_dfc1, cfg_fc1], [g_dw_part]);
        pi_fc1_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_fc1_dwr[l], [g_dw_part, cfg_fc1], [p_fc1[l].dw]);
        pi_ln2_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln2_dg[l], [g_res1[l], g_rstd2[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln2_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln2_dgr[l], [g_dg_part, cfg_dg], [p_ln2[l].dw]);
        pi_ln2_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln2_dx[l], [g_res1[l], p_ln2[l].w, g_rstd2[l], g_dx2, cfg_rmsa], [g_dx]);

        // Backward through Attention + residual (g_dx now holds d(res1[l]))
        pi_prj_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_prj_dx[l], [g_dx, p_prj[l].w, cfg_cc], [g_datt]);
        pi_prj_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_prj_dw[l], [g_att[l], g_dx, cfg_cc], [g_dw_part]);
        pi_prj_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_prj_dwr[l], [g_dw_part, cfg_cc], [p_prj[l].dw]);
        pi_att_bq[l] = vk_pipe_create(SHADER_ATTN_BWD_Q, 4, 2);
        let _ = vk_pipe_bind(pi_att_bq[l], [g_qkv[l], g_P[l], g_datt, cfg_att], [g_dqkv, g_dS]);
        pi_att_bkv[l] = vk_pipe_create(SHADER_ATTN_BWD_KV, 5, 1);
        let _ = vk_pipe_bind(pi_att_bkv[l], [g_qkv[l], g_P[l], g_datt, g_dS, cfg_att], [g_dqkv]);
        pi_qkv_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_dx[l], [g_dqkv, p_qkv[l].w, cfg_qkv], [g_dx2]);
        pi_qkv_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_dw[l], [g_ln1y[l], g_dqkv, cfg_qkv], [g_dw_part]);
        pi_qkv_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_qkv_dwr[l], [g_dw_part, cfg_qkv], [p_qkv[l].dw]);
        pi_ln1_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln1_dg[l], [x_in[l], g_rstd1[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln1_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln1_dgr[l], [g_dg_part, cfg_dg], [p_ln1[l].dw]);
        pi_ln1_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln1_dx[l], [x_in[l], p_ln1[l].w, g_rstd1[l], g_dx2, cfg_rmsa], [g_dx]);
    }

    let pi_lnf_f = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
    let _ = vk_pipe_bind(pi_lnf_f, [g_x2, p_lnf.w, cfg_rms], [g_lnfy, g_rstdf]);
    let pi_lmh_f = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_f, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits]);
    let pi_lmh_inf = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_inf, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits_inf]);
    let pi_ce = vk_pipe_create(SHADER_CE, 3, 2);
    let _ = vk_pipe_bind(pi_ce, [g_logits, g_tgt, cfg_ce], [g_dlogits, g_losses]);
    let pi_lmh_dx = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_dx, [g_dlogits, p_lmh.w, cfg_lmh], [g_dx2]);
    let pi_lmh_dw = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_dw, [g_lnfy, g_dlogits, cfg_lmh], [g_dw_part]);
    let pi_lmh_dwr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_lmh_dwr, [g_dw_part, cfg_lmh], [p_lmh.dw]);
    let pi_lnf_dg = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
    let _ = vk_pipe_bind(pi_lnf_dg, [g_x2, g_rstdf, g_dx2, cfg_rms], [g_dg_part]);
    let pi_lnf_dgr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_lnf_dgr, [g_dg_part, cfg_dg], [p_lnf.dw]);
    let pi_lnf_dx = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
    let _ = vk_pipe_bind(pi_lnf_dx, [g_x2, p_lnf.w, g_rstdf, g_dx2, cfg_rms], [g_dx]);

    // Collect all 16 parameter tensors for AdamW updates
    var all_params: ParamBuf[>..] = [];
    all_params.push(p_wte); all_params.push(p_wpe); all_params.push(p_lnf); all_params.push(p_lmh);
    for l in 0..2 {
        all_params.push(p_ln1[l]); all_params.push(p_qkv[l]); all_params.push(p_prj[l]);
        all_params.push(p_ln2[l]); all_params.push(p_fc1[l]); all_params.push(p_fc2[l]);
    }
    var total_params: i64 = 0;
    for p in all_params { total_params += p.n; }
    total_params -= C * (V_PAD - V); // exclude zero-padded lm_head columns

    var losses: f32[>..] = []; losses.resize(BT, 0.0);
    var gpu_ns: f64 = 0.0;
    var first_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;

    // Evaluate initial loss (step 0) before training
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(pi_sample_batch, BT / 256, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_emb_f, (BT * C) / 512, 1, 1); vk_cmd_barrier();
    for l in 0..2 {
        let _ = vk_cmd_dispatch(pi_ln1_f[l], BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_f[l], B * H, 4, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_f[l], BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
    }
    let _ = vk_cmd_dispatch(pi_lnf_f, BT, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lmh_f, V_PAD / 64, BT / 32, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_ce, BT / 64, 1, 1);
    let _ = vk_cmd_submit_timed();
    let _ = vk_download_f32(g_losses, losses);
    var sum0: f64 = 0.0;
    for i in 0..BT { sum0 += losses[i]; }
    first_loss = sum0 / BT;
    var lm0: u8[>..] = [];
    format(lm0, "  step 0/", n_steps, " | train_loss=");
    format_flt(lm0, first_loss, 4);
    print(lm0);

    // Record 250 full training steps into ONE reusable Vulkan command buffer (only 4 submits total!)
    let BATCH_STEPS: i64 = 250;
    let _ = vk_cmd_begin_reusable();
    for _ in 0..BATCH_STEPS {
        let _ = vk_cmd_dispatch(pi_step_tick, 1, 1, 1);
        let _ = vk_cmd_dispatch(pi_emb_f, (BT * C) / 512, 1, 1);
        vk_cmd_barrier();
        for l in 0..2 {
            let _ = vk_cmd_dispatch(pi_ln1_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_att_f[l], B * H, 4, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_prj_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln2_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
        }
        let _ = vk_cmd_dispatch(pi_lnf_f, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_f, V_PAD / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ce, BT / 64, 1, 1); vk_cmd_barrier();

        let _ = vk_cmd_dispatch(pi_lmh_dx, C / 64, BT / 32, 1);
        let _ = vk_cmd_dispatch(pi_lmh_dw, V_PAD / 64, C / 32, 16);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_dwr, ((C * V_PAD) / 4 + 255) / 256, 1, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dg, C / 32, 16, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dx, BT, 1, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lnf_dgr, 1, 1, 1);

        var li: i64 = 1;
        while li >= 0 {
            let _ = vk_cmd_dispatch(pi_fc2_dx[li], FFN / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_fc2_dw[li], C / 64, FFN / 32, 16);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc2_dwr[li], ((FFN * C) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_fc1_dx[li], C / 64, BT / 32, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc1_dw[li], FFN / 64, C / 32, 16);
            let _ = vk_cmd_dispatch(pi_ln2_dg[li], C / 32, 16, 1);
            let _ = vk_cmd_dispatch(pi_ln2_dx[li], BT, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc1_dwr[li], ((C * FFN) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln2_dgr[li], 1, 1, 1);
            let _ = vk_cmd_dispatch(pi_prj_dx[li], C / 64, BT / 32, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_prj_dw[li], C / 64, C / 32, 16);
            let _ = vk_cmd_dispatch(pi_att_bq[li], B * H, 4, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_prj_dwr[li], ((C * C) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_att_bkv[li], B * H, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_qkv_dx[li], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_qkv_dw[li], (3 * C) / 64, C / 32, 16);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_qkv_dwr[li], ((C * 3 * C) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln1_dg[li], C / 32, 16, 1);
            let _ = vk_cmd_dispatch(pi_ln1_dx[li], BT, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln1_dgr[li], 1, 1, 1);
            li -= 1;
        }
        let _ = vk_cmd_dispatch(pi_wte_b, V, 8, 1);
        let _ = vk_cmd_dispatch(pi_wpe_b, C / 16, T, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_wte_br, ((V * (C / 4)) + 255) / 256, 1, 1);
        let _ = vk_cmd_dispatch(pi_sample_batch, BT / 256, 1, 1);
        vk_cmd_barrier();
        for p in all_params {
            let _ = vk_cmd_dispatch(p.pipe, (p.n / 4 + 255) / 256, 1, 1);
        }
        vk_cmd_barrier();
    }
    if vk_cmd_end() != 0 { print("nanogpt_gpu: vk_cmd_end failed"); exit(3); }

    let t0 = clock_ns();
    let n_chunks = n_steps / BATCH_STEPS;
    for chunk in 0..n_chunks {
        let chunk_ns = vk_cmd_resubmit_timed();
        if chunk_ns < 0.0 { print("nanogpt_gpu: GPU dispatch failed"); exit(3); }
        gpu_ns += chunk_ns;
        let done = (chunk + 1) * BATCH_STEPS;
        if done == 250 || done == 500 || done == 750 || done == n_steps {
            let _ = vk_download_f32(g_losses, losses);
            var sum_l: f64 = 0.0;
            for i in 0..BT { sum_l += losses[i]; }
            let avg_l = sum_l / BT;
            last_loss = avg_l;
            var lm: u8[>..] = [];
            format(lm, "  step ", done, "/", n_steps, " | train_loss=");
            format_flt(lm, avg_l, 4);
            print(lm);
        }
    }
    let wall_ms = (clock_ns() - t0) / 1000000.0;
    let tok_s = (n_steps * BT) / (gpu_ns / 1.0e9);

    // Autoregressive Shakespeare generation (160 tokens from prompt "ROMEO:\n", B=1 inference!)
    let B_inf: i64 = 1;
    let BT_inf: i64 = B_inf * T;
    let _ = vk_upload_u32(cfg_emb, [B_inf as u32, T as u32, C as u32, 0]);
    let _ = vk_upload_u32(cfg_rms, [BT_inf as u32, C as u32, 0, 0]);
    let _ = vk_upload_u32(cfg_qkv, [BT_inf as u32, C as u32, (3 * C) as u32, 0]);
    let _ = vk_upload_u32(cfg_att, [B_inf as u32, T as u32, C as u32, H as u32]);
    let _ = vk_upload_u32(cfg_cc,  [BT_inf as u32, C as u32, C as u32, 0]);
    let _ = vk_upload_u32(cfg_fc1, [BT_inf as u32, C as u32, FFN as u32, 0]);
    let _ = vk_upload_u32(cfg_fc2, [BT_inf as u32, FFN as u32, C as u32, 0]);
    let _ = vk_upload_u32(cfg_lmh, [BT_inf as u32, C as u32, V_PAD as u32, 0]);

    let prompt = "ROMEO:\n";
    var ctx: u32[>..] = [];
    for ch in prompt { ctx.push(stoi[ch]); }
    let n_gen: i64 = 160;
    var tok_inf: u32[>..] = []; tok_inf.resize(BT_inf, 0);
    var logits_out: f32[>..] = []; logits_out.resize(BT_inf * V_PAD, 0.0);

    // Pre-record the reusable B=1 inference forward graph ONCE!
    let _ = vk_cmd_begin_reusable();
    let _ = vk_cmd_dispatch(pi_emb_f, (BT_inf * C) / 512, 1, 1); vk_cmd_barrier();
    for l in 0..2 {
        let _ = vk_cmd_dispatch(pi_ln1_f[l], BT_inf, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 64, BT_inf / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_f[l], B_inf * H, 4, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_f[l], C / 64, BT_inf / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_f[l], BT_inf, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 64, BT_inf / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 64, BT_inf / 32, 1); vk_cmd_barrier();
    }
    let _ = vk_cmd_dispatch(pi_lnf_f, BT_inf, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lmh_inf, V_PAD / 64, BT_inf / 32, 1);
    if vk_cmd_end() != 0 { print("nanogpt_gpu: inference vk_cmd_end failed"); exit(4); }

    var gen_gpu_ns: f64 = 0.0;
    let t_gen0 = clock_ns();
    for _ in 0..n_gen {
        let start = if ctx.len > T { ctx.len - T } else { 0 };
        let cur_len = ctx.len - start;
        for t in 0..T {
            tok_inf[t] = if t < cur_len { ctx[start + t] } else { 0 };
        }
        let _ = vk_upload_u32(g_tok, tok_inf);
        let g_ns = vk_cmd_resubmit_timed();
        if g_ns < 0.0 { print("nanogpt_gpu: inference dispatch failed"); exit(4); }
        gen_gpu_ns += g_ns;
        let _ = vk_download_f32(g_logits_inf, logits_out);

        // Temperature sampling (T=0.8) from row (cur_len - 1)
        let row_off = (cur_len - 1) * V_PAD;
        var mx: f32 = logits_out[row_off];
        for v in 1..V { if logits_out[row_off + v] > mx { mx = logits_out[row_off + v]; } }
        var probs: f64[>..] = []; probs.resize(V, 0.0);
        var psum: f64 = 0.0;
        for v in 0..V {
            let p = exp(((logits_out[row_off + v] - mx) / 0.8) as f64);
            probs[v] = p;
            psum += p;
        }
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        let r_pick = ((rng & 0xffffff) * 5.9604645e-8) * psum;
        var cdf: f64 = 0.0;
        var next_tok: u32 = 0;
        for v in 0..V {
            cdf += probs[v];
            if cdf >= r_pick { next_tok = v as u32; break; }
        }
        ctx.push(next_tok);
    }
    let gen_wall_ms = (clock_ns() - t_gen0) / 1000000.0;
    let gen_tok_s = n_gen / (gen_wall_ms / 1000.0);

    var sample: u8[>..] = [];
    for tok in ctx { sample.push(itos[tok]); }

    var msg: u8[>..] = [];
    format(msg, "Goose-Torch GPU nanoGPT ok | params=", total_params, " | train ", n_steps, " steps (");
    format(msg, n_steps * BT, " tok): GPU=");
    format_flt(msg, gpu_ns / 1000000.0, 1);
    format(msg, " ms (wall=");
    format_flt(msg, wall_ms, 1);
    format(msg, " ms, ");
    format_flt(msg, tok_s / 1000.0, 1);
    format(msg, " K tok/s) | infer ", n_gen, " tok: ");
    format_flt(msg, gen_wall_ms, 2);
    format(msg, " ms (");
    format_flt(msg, gen_tok_s, 0);
    format(msg, " tok/s, GPU=");
    format_flt(msg, gen_gpu_ns / 1000000.0, 2);
    format(msg, " ms) | loss ");
    format_flt(msg, first_loss, 3);
    format(msg, " -> ");
    format_flt(msg, last_loss, 3);
    print(msg);
    print("--- nanoGPT generated Shakespeare sample ---");
    print(sample);
    vk_shutdown();
}
