// Goose-Torch GPU: End-to-End AnTT-Verified Mini-DeepSeek-V3 (MLA + Top-2 MoE SwiGLU + INT4 Decode).
//
// Complete 2-layer Mini-DeepSeek-V3 Language Model (C=128, H=4, d_h=32, d_c=64 Latent KV Cache,
// E=4 Top-2 MoE SwiGLU H_ff=128, T=64, B=64, V=65) trained end-to-end on Karpathy's Tiny Shakespeare
// dataset on the RTX 5080, post-training quantized to Group-32 INT4, and run for 160-token B=1
// autoregressive text generation in BOTH FP32 and Register-Fused INT4 modes!
//
// Zero Python, zero CUDA, zero hand-written GLSL. All shaders compiled from idiomatic Goose
// (`gpu/nanogpt_kernels.goose` + `gpu/deepseek_kernels.goose`) via `goose-antt compile-gpu`.

import std;
import os;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import nanogpt_shaders;
import deepseek_shaders;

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

// Quantize row-major W[K, N] into col-major Group-32 INT4 W_q4[N, K/8] + W_sc[N, K/32]
// and accumulate squared quantization error for reporting.
fn quantize_matrix_q4(
    w_buf: i64,
    K: i64,
    N: i64,
    q4_out: u32[>..]&,
    sc_out: f32[>..]&,
    sq_err: f64&,
    sq_ref: f64&,
) {
    var w_host: f32[>..] = []; w_host.resize(K * N, 0.0);
    let _ = vk_download_f32(w_buf, w_host);
    let n_grps = K / 32;
    let q_words = K / 8;
    q4_out.resize(N * q_words, 0);
    sc_out.resize(N * n_grps, 0.0);

    for col in 0..N {
        for g in 0..n_grps {
            var amax: f32 = 0.0;
            for j in 0..32 {
                let v = w_host[(g * 32 + j) * N + col];
                let av = if v < 0.0 { -v } else { v };
                if av > amax { amax = av; }
            }
            let sc: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 1.0e-8 };
            let inv_sc: f32 = 1.0 / sc;
            sc_out[col * n_grps + g] = sc;

            for widx in 0..4 {
                var pk: u32 = 0;
                for nib in 0..8 {
                    let v = w_host[(g * 32 + widx * 8 + nib) * N + col];
                    let qf = v * inv_sc;
                    var qi: i64 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i64;
                    if qi < -8 { qi = -8; }
                    if qi > 7 { qi = 7; }
                    let uq: u32 = (qi + 8) as u32;
                    pk = pk | (uq << ((nib * 4) as u32));
                    let deq: f64 = (qi as f64) * sc;
                    let diff: f64 = v - deq;
                    sq_err += diff * diff;
                    sq_ref += (v as f64) * v;
                }
                q4_out[col * q_words + g * 4 + widx] = pk;
            }
        }
    }
}

fn main() {
    var text: u8[>..] = [];
    if !read_file("/tmp/goose-antt/shakespeare/input.txt", text) || text.len < 10000 {
        print("deepseek_gpu: failed to read /tmp/goose-antt/shakespeare/input.txt");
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
    let V_PAD: i64 = 128;
    var data: u32[>..] = []; data.resize(text.len, 0);
    for i in 0..text.len { data[i] = stoi[text[i]]; }
    let n_train = (data.len * 9) / 10;

    // Mini-DeepSeek-V3 hyperparameters
    let B: i64 = 64;
    let T: i64 = 64;
    let BT: i64 = B * T;
    let C: i64 = 128;
    let H: i64 = 4;
    let DC: i64 = 64;      // 4x compressed Latent KV cache (64 vs 2*128=256)
    let E: i64 = 4;        // 4 routed experts, Top-2 active per token
    let H_FF: i64 = 128;   // SwiGLU hidden dim per expert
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
    let p_wte = make_param(V * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_wpe = make_param(T * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_lnf = make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng);
    let p_lmh = make_param(C * V_PAD, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);

    // Per-layer MLA + Top-2 MoE SwiGLU parameters (2 layers)
    var p_ln1: ParamBuf[>..] = [];
    var p_wq: ParamBuf[>..] = [];
    var p_wdkv: ParamBuf[>..] = [];
    var p_wuk: ParamBuf[>..] = [];
    var p_wuv: ParamBuf[>..] = [];
    var p_wo: ParamBuf[>..] = [];
    var p_ln2: ParamBuf[>..] = [];
    var p_wr: ParamBuf[>..] = [];
    var p_wg: ParamBuf[>..] = []; // 2 * 4 = 8
    var p_wu: ParamBuf[>..] = []; // 2 * 4 = 8
    var p_wd: ParamBuf[>..] = []; // 2 * 4 = 8

    for _ in 0..2 {
        p_ln1.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_wq.push(make_param(C * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        p_wdkv.push(make_param(C * DC, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        p_wuk.push(make_param(DC * C, 0.125, 0.0, 0.01, lr, g_adam_bc, rng));
        p_wuv.push(make_param(DC * C, 0.125, 0.0, 0.01, lr, g_adam_bc, rng));
        p_wo.push(make_param(C * C, 0.062, 0.0, 0.01, lr, g_adam_bc, rng));
        p_ln2.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_wr.push(make_param(C * E, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        for _ in 0..4 {
            p_wg.push(make_param(C * H_FF, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
            p_wu.push(make_param(C * H_FF, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
            p_wd.push(make_param(H_FF * C, 0.062, 0.0, 0.01, lr, g_adam_bc, rng));
        }
    }

    var all_params: ParamBuf[>..] = [];
    all_params.push(p_wte); all_params.push(p_wpe); all_params.push(p_lnf); all_params.push(p_lmh);
    for l in 0..2 {
        all_params.push(p_ln1[l]); all_params.push(p_wq[l]); all_params.push(p_wdkv[l]);
        all_params.push(p_wuk[l]); all_params.push(p_wuv[l]); all_params.push(p_wo[l]);
        all_params.push(p_ln2[l]); all_params.push(p_wr[l]);
        for e in 0..4 {
            let idx = l * 4 + e;
            all_params.push(p_wg[idx]); all_params.push(p_wu[idx]); all_params.push(p_wd[idx]);
        }
    }
    var total_params: i64 = 0;
    for p in all_params { total_params += p.n; }

    // Batch input/target buffers
    let g_tok = vk_buf_create_host(BT * 4);
    let g_tgt = vk_buf_create_host(BT * 4);

    // Activations per layer
    let g_x0 = vk_buf_create(BT * C * 4);
    let g_x1 = vk_buf_create(BT * C * 4);
    let g_x2 = vk_buf_create(BT * C * 4);
    let x_in: i64[2] = [g_x0, g_x1];
    let x_out: i64[2] = [g_x1, g_x2];

    var g_ln1y: i64[2] = [0; 2]; var g_rstd1: i64[2] = [0; 2];
    var g_q: i64[2] = [0; 2];    var g_ckv: i64[2] = [0; 2];
    var g_k: i64[2] = [0; 2];    var g_v: i64[2] = [0; 2];
    var g_qkv: i64[2] = [0; 2];  var g_att: i64[2] = [0; 2]; var g_P: i64[2] = [0; 2];
    var g_res1: i64[2] = [0; 2];
    var g_ln2y: i64[2] = [0; 2]; var g_rstd2: i64[2] = [0; 2];
    var g_gates: i64[2] = [0; 2];
    var g_eg: i64[8] = [0; 8];   var g_eu: i64[8] = [0; 8];
    var g_eh: i64[8] = [0; 8];   var g_ey: i64[8] = [0; 8];

    for l in 0..2 {
        g_ln1y[l] = vk_buf_create(BT * C * 4); g_rstd1[l] = vk_buf_create(BT * 4);
        g_q[l] = vk_buf_create(BT * C * 4);    g_ckv[l] = vk_buf_create(BT * DC * 4);
        g_k[l] = vk_buf_create(BT * C * 4);    g_v[l] = vk_buf_create(BT * C * 4);
        g_qkv[l] = vk_buf_create(BT * 3 * C * 4);
        g_att[l] = vk_buf_create(BT * C * 4);  g_P[l] = vk_buf_create(B * H * T * T * 4);
        g_res1[l] = vk_buf_create(BT * C * 4);
        g_ln2y[l] = vk_buf_create(BT * C * 4); g_rstd2[l] = vk_buf_create(BT * 4);
        g_gates[l] = vk_buf_create(BT * E * 4);
        for e in 0..4 {
            let idx = l * 4 + e;
            g_eg[idx] = vk_buf_create(BT * H_FF * 4);
            g_eu[idx] = vk_buf_create(BT * H_FF * 4);
            g_eh[idx] = vk_buf_create(BT * H_FF * 4);
            g_ey[idx] = vk_buf_create(BT * C * 4);
        }
    }

    let g_lnfy = vk_buf_create(BT * C * 4);
    let g_rstdf = vk_buf_create(BT * 4);
    let g_logits = vk_buf_create(BT * V_PAD * 4);
    let g_dlogits = vk_buf_create(BT * V_PAD * 4);
    let g_losses = vk_buf_create_host(BT * 4);

    // Shared backward scratch buffers
    let g_dx = vk_buf_create(BT * C * 4);
    let g_dx2 = vk_buf_create(BT * C * 4);
    let g_dx_tmp = vk_buf_create(BT * C * 4);
    let g_datt = vk_buf_create(BT * C * 4);
    let g_dqkv = vk_buf_create(BT * 3 * C * 4);
    let g_dS = vk_buf_create(B * H * T * T * 4);
    let g_dq = vk_buf_create(BT * C * 4);
    let g_dk = vk_buf_create(BT * C * 4);
    let g_dv = vk_buf_create(BT * C * 4);
    let g_dckv_k = vk_buf_create(BT * DC * 4);
    let g_dckv_v = vk_buf_create(BT * DC * 4);
    let g_dckv = vk_buf_create(BT * DC * 4);
    let g_dy0 = vk_buf_create(BT * C * 4);
    let g_dy1 = vk_buf_create(BT * C * 4);
    let g_dy2 = vk_buf_create(BT * C * 4);
    let g_dy3 = vk_buf_create(BT * C * 4);
    let g_dy_arr: i64[4] = [g_dy0, g_dy1, g_dy2, g_dy3];
    let g_drlog = vk_buf_create(BT * E * 4);
    let g_dh_e = vk_buf_create(BT * H_FF * 4);
    let g_dg_e = vk_buf_create(BT * H_FF * 4);
    let g_du_e = vk_buf_create(BT * H_FF * 4);
    let g_dw_part = vk_buf_create(16 * C * 3 * C * 4);
    let g_dg_part = vk_buf_create(16 * C * 4);

    // Config buffers
    let cfg_dg   = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_dg, [0 as u32, 1, C as u32, 0]);
    let cfg_emb  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_emb, [B as u32, T as u32, C as u32, 0]);
    let cfg_wte  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_wte, [BT as u32, V as u32, C as u32, 0]);
    let cfg_rms  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_rms, [BT as u32, C as u32, 0, 0]);
    let cfg_rmsa = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_rmsa, [BT as u32, C as u32, 1, 0]);
    let cfg_att  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_att, [B as u32, T as u32, C as u32, H as u32]);
    let cfg_cc   = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_cc, [BT as u32, C as u32, C as u32, 0]);
    let cfg_cd   = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_cd, [BT as u32, C as u32, DC as u32, 0]);
    let cfg_dc   = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_dc, [BT as u32, DC as u32, C as u32, 0]);
    let cfg_lmh  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_lmh, [BT as u32, C as u32, V_PAD as u32, 0]);
    let cfg_ce   = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_ce, [BT as u32, V as u32, V_PAD as u32, 0]);
    let cfg_bt   = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_bt, [BT as u32, 0, 0, 0]);

    // Build & bind training pipelines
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

    // Shared helper pipelines
    let pi_add_dckv = vk_pipe_create(SHADER_DS_VEC_ADD, 2, 1);
    let _ = vk_pipe_bind(pi_add_dckv, [g_dckv_k, g_dckv_v], [g_dckv]);
    let pi_add_dx2 = vk_pipe_create(SHADER_DS_VEC_ADD, 2, 1);
    let _ = vk_pipe_bind(pi_add_dx2, [g_dx2, g_dx_tmp], [g_dx2]);
    let pi_unpack_dqkv = vk_pipe_create(SHADER_DS_UNPACK_DQKV, 1, 3);
    let _ = vk_pipe_bind(pi_unpack_dqkv, [g_dqkv], [g_dq, g_dk, g_dv]);

    // Layer pipelines
    var pi_ln1_f: i64[2] = [0; 2]; var pi_wq_f: i64[2] = [0; 2]; var pi_wdkv_f: i64[2] = [0; 2];
    var pi_wuk_f: i64[2] = [0; 2]; var pi_wuv_f: i64[2] = [0; 2]; var pi_pack_qkv: i64[2] = [0; 2];
    var pi_att_f: i64[2] = [0; 2]; var pi_wo_f: i64[2] = [0; 2];
    var pi_ln2_f: i64[2] = [0; 2]; var pi_rtr_f: i64[2] = [0; 2]; var pi_moe_cmb_f: i64[2] = [0; 2];
    var pi_eg_f: i64[8] = [0; 8];  var pi_eu_f: i64[8] = [0; 8];
    var pi_esw_f: i64[8] = [0; 8]; var pi_ed_f: i64[8] = [0; 8];

    var pi_moe_cmb_b: i64[2] = [0; 2]; var pi_rtr_dw: i64[2] = [0; 2]; var pi_rtr_dx: i64[2] = [0; 2];
    var pi_ed_dx: i64[8] = [0; 8]; var pi_ed_dw: i64[8] = [0; 8]; var pi_ed_dwr: i64[8] = [0; 8];
    var pi_esw_b: i64[8] = [0; 8];
    var pi_eg_dx: i64[8] = [0; 8]; var pi_eg_dw: i64[8] = [0; 8]; var pi_eg_dwr: i64[8] = [0; 8];
    var pi_eu_dx: i64[8] = [0; 8]; var pi_eu_dw: i64[8] = [0; 8]; var pi_eu_dwr: i64[8] = [0; 8];
    var pi_ln2_dg: i64[2] = [0; 2]; var pi_ln2_dgr: i64[2] = [0; 2]; var pi_ln2_dx: i64[2] = [0; 2];

    var pi_wo_dx: i64[2] = [0; 2]; var pi_wo_dw: i64[2] = [0; 2]; var pi_wo_dwr: i64[2] = [0; 2];
    var pi_att_bq: i64[2] = [0; 2]; var pi_att_bkv: i64[2] = [0; 2];
    var pi_wuk_dx: i64[2] = [0; 2]; var pi_wuk_dw: i64[2] = [0; 2]; var pi_wuk_dwr: i64[2] = [0; 2];
    var pi_wuv_dx: i64[2] = [0; 2]; var pi_wuv_dw: i64[2] = [0; 2]; var pi_wuv_dwr: i64[2] = [0; 2];
    var pi_wdkv_dx: i64[2] = [0; 2]; var pi_wdkv_dw: i64[2] = [0; 2]; var pi_wdkv_dwr: i64[2] = [0; 2];
    var pi_wq_dx: i64[2] = [0; 2]; var pi_wq_dw: i64[2] = [0; 2]; var pi_wq_dwr: i64[2] = [0; 2];
    var pi_ln1_dg: i64[2] = [0; 2]; var pi_ln1_dgr: i64[2] = [0; 2]; var pi_ln1_dx: i64[2] = [0; 2];

    for l in 0..2 {
        pi_ln1_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln1_f[l], [x_in[l], p_ln1[l].w, cfg_rms], [g_ln1y[l], g_rstd1[l]]);
        pi_wq_f[l] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wq_f[l], [g_ln1y[l], p_wq[l].w, cfg_cc], [g_q[l]]);
        pi_wdkv_f[l] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wdkv_f[l], [g_ln1y[l], p_wdkv[l].w, cfg_cd], [g_ckv[l]]);
        pi_wuk_f[l] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wuk_f[l], [g_ckv[l], p_wuk[l].w, cfg_dc], [g_k[l]]);
        pi_wuv_f[l] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wuv_f[l], [g_ckv[l], p_wuv[l].w, cfg_dc], [g_v[l]]);
        pi_pack_qkv[l] = vk_pipe_create(SHADER_DS_PACK_QKV, 3, 1);
        let _ = vk_pipe_bind(pi_pack_qkv[l], [g_q[l], g_k[l], g_v[l]], [g_qkv[l]]);
        pi_att_f[l] = vk_pipe_create(SHADER_ATTN_FWD, 2, 2);
        let _ = vk_pipe_bind(pi_att_f[l], [g_qkv[l], cfg_att], [g_att[l], g_P[l]]);
        pi_wo_f[l] = vk_pipe_create(SHADER_GEMM_FWD_ADD, 4, 1);
        let _ = vk_pipe_bind(pi_wo_f[l], [g_att[l], p_wo[l].w, x_in[l], cfg_cc], [g_res1[l]]);

        pi_ln2_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln2_f[l], [g_res1[l], p_ln2[l].w, cfg_rms], [g_ln2y[l], g_rstd2[l]]);
        pi_rtr_f[l] = vk_pipe_create(SHADER_DS_MOE_ROUTER_FWD, 2, 1);
        let _ = vk_pipe_bind(pi_rtr_f[l], [g_ln2y[l], p_wr[l].w], [g_gates[l]]);

        for e in 0..4 {
            let idx = l * 4 + e;
            pi_eg_f[idx] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
            let _ = vk_pipe_bind(pi_eg_f[idx], [g_ln2y[l], p_wg[idx].w, cfg_cc], [g_eg[idx]]);
            pi_eu_f[idx] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
            let _ = vk_pipe_bind(pi_eu_f[idx], [g_ln2y[l], p_wu[idx].w, cfg_cc], [g_eu[idx]]);
            pi_esw_f[idx] = vk_pipe_create(SHADER_DS_SWIGLU_FWD, 2, 1);
            let _ = vk_pipe_bind(pi_esw_f[idx], [g_eg[idx], g_eu[idx]], [g_eh[idx]]);
            pi_ed_f[idx] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
            let _ = vk_pipe_bind(pi_ed_f[idx], [g_eh[idx], p_wd[idx].w, cfg_cc], [g_ey[idx]]);
        }
        let b0 = l * 4;
        pi_moe_cmb_f[l] = vk_pipe_create(SHADER_DS_MOE_COMBINE_FWD, 6, 1);
        let _ = vk_pipe_bind(pi_moe_cmb_f[l], [g_res1[l], g_gates[l], g_ey[b0], g_ey[b0 + 1], g_ey[b0 + 2], g_ey[b0 + 3]], [x_out[l]]);

        // Backward MoE
        pi_moe_cmb_b[l] = vk_pipe_create(SHADER_DS_MOE_COMBINE_BWD, 6, 5);
        let _ = vk_pipe_bind(pi_moe_cmb_b[l], [g_dx, g_gates[l], g_ey[b0], g_ey[b0 + 1], g_ey[b0 + 2], g_ey[b0 + 3]], [g_dy0, g_dy1, g_dy2, g_dy3, g_drlog]);
        pi_rtr_dw[l] = vk_pipe_create(SHADER_DS_MOE_ROUTER_BWD_DW, 3, 1);
        let _ = vk_pipe_bind(pi_rtr_dw[l], [g_ln2y[l], g_drlog, cfg_bt], [p_wr[l].dw]);
        pi_rtr_dx[l] = vk_pipe_create(SHADER_DS_MOE_ROUTER_BWD_DX, 2, 1);
        let _ = vk_pipe_bind(pi_rtr_dx[l], [g_drlog, p_wr[l].w], [g_dx2]);

        for e in 0..4 {
            let idx = l * 4 + e;
            pi_ed_dx[idx] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
            let _ = vk_pipe_bind(pi_ed_dx[idx], [g_dy_arr[e], p_wd[idx].w, cfg_cc], [g_dh_e]);
            pi_ed_dw[idx] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
            let _ = vk_pipe_bind(pi_ed_dw[idx], [g_eh[idx], g_dy_arr[e], cfg_cc], [g_dw_part]);
            pi_ed_dwr[idx] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
            let _ = vk_pipe_bind(pi_ed_dwr[idx], [g_dw_part, cfg_cc], [p_wd[idx].dw]);

            pi_esw_b[idx] = vk_pipe_create(SHADER_DS_SWIGLU_BWD, 3, 2);
            let _ = vk_pipe_bind(pi_esw_b[idx], [g_dh_e, g_eg[idx], g_eu[idx]], [g_dg_e, g_du_e]);

            // Expert 0 writes directly into g_dx2, experts 1..3 + u write into g_dx_tmp and add to g_dx2
            let eg_dst = if e == 0 { g_dx2 } else { g_dx_tmp };
            pi_eg_dx[idx] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
            let _ = vk_pipe_bind(pi_eg_dx[idx], [g_dg_e, p_wg[idx].w, cfg_cc], [eg_dst]);
            pi_eg_dw[idx] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
            let _ = vk_pipe_bind(pi_eg_dw[idx], [g_ln2y[l], g_dg_e, cfg_cc], [g_dw_part]);
            pi_eg_dwr[idx] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
            let _ = vk_pipe_bind(pi_eg_dwr[idx], [g_dw_part, cfg_cc], [p_wg[idx].dw]);

            pi_eu_dx[idx] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
            let _ = vk_pipe_bind(pi_eu_dx[idx], [g_du_e, p_wu[idx].w, cfg_cc], [g_dx_tmp]);
            pi_eu_dw[idx] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
            let _ = vk_pipe_bind(pi_eu_dw[idx], [g_ln2y[l], g_du_e, cfg_cc], [g_dw_part]);
            pi_eu_dwr[idx] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
            let _ = vk_pipe_bind(pi_eu_dwr[idx], [g_dw_part, cfg_cc], [p_wu[idx].dw]);
        }

        pi_ln2_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln2_dg[l], [g_res1[l], g_rstd2[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln2_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln2_dgr[l], [g_dg_part, cfg_dg], [p_ln2[l].dw]);
        pi_ln2_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln2_dx[l], [g_res1[l], p_ln2[l].w, g_rstd2[l], g_dx2, cfg_rmsa], [g_dx]);

        // Backward MLA
        pi_wo_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wo_dx[l], [g_dx, p_wo[l].w, cfg_cc], [g_datt]);
        pi_wo_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wo_dw[l], [g_att[l], g_dx, cfg_cc], [g_dw_part]);
        pi_wo_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_wo_dwr[l], [g_dw_part, cfg_cc], [p_wo[l].dw]);

        pi_att_bq[l] = vk_pipe_create(SHADER_ATTN_BWD_Q, 4, 2);
        let _ = vk_pipe_bind(pi_att_bq[l], [g_qkv[l], g_P[l], g_datt, cfg_att], [g_dqkv, g_dS]);
        pi_att_bkv[l] = vk_pipe_create(SHADER_ATTN_BWD_KV, 5, 1);
        let _ = vk_pipe_bind(pi_att_bkv[l], [g_qkv[l], g_P[l], g_datt, g_dS, cfg_att], [g_dqkv]);

        pi_wuk_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wuk_dx[l], [g_dk, p_wuk[l].w, cfg_dc], [g_dckv_k]);
        pi_wuk_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wuk_dw[l], [g_ckv[l], g_dk, cfg_dc], [g_dw_part]);
        pi_wuk_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_wuk_dwr[l], [g_dw_part, cfg_dc], [p_wuk[l].dw]);

        pi_wuv_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wuv_dx[l], [g_dv, p_wuv[l].w, cfg_dc], [g_dckv_v]);
        pi_wuv_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wuv_dw[l], [g_ckv[l], g_dv, cfg_dc], [g_dw_part]);
        pi_wuv_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_wuv_dwr[l], [g_dw_part, cfg_dc], [p_wuv[l].dw]);

        pi_wdkv_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wdkv_dx[l], [g_dckv, p_wdkv[l].w, cfg_cd], [g_dx2]);
        pi_wdkv_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wdkv_dw[l], [g_ln1y[l], g_dckv, cfg_cd], [g_dw_part]);
        pi_wdkv_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_wdkv_dwr[l], [g_dw_part, cfg_cd], [p_wdkv[l].dw]);

        pi_wq_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wq_dx[l], [g_dq, p_wq[l].w, cfg_cc], [g_dx_tmp]);
        pi_wq_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_wq_dw[l], [g_ln1y[l], g_dq, cfg_cc], [g_dw_part]);
        pi_wq_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_wq_dwr[l], [g_dw_part, cfg_cc], [p_wq[l].dw]);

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

    // Record reusable training command buffer (1 step per submit, or 50 steps/submit!)
    let steps_per_submit: i64 = 50;
    if vk_cmd_begin_reusable() != 0 { print("deepseek_gpu: vk_cmd_begin_reusable failed"); exit(3); }
    for _ in 0..steps_per_submit {
        let _ = vk_cmd_dispatch(pi_step_tick, 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_sample_batch, B / 4, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_emb_f, BT, 1, 1); vk_cmd_barrier();

        for l in 0..2 {
            let _ = vk_cmd_dispatch(pi_ln1_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wq_f[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wdkv_f[l], DC / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wuk_f[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wuv_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_pack_qkv[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_att_f[l], B * H, T / 16, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wo_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();

            let _ = vk_cmd_dispatch(pi_ln2_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_rtr_f[l], BT, 1, 1);
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_eg_f[idx], H_FF / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_eu_f[idx], H_FF / 64, BT / 32, 1);
            }
            vk_cmd_barrier();
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_esw_f[idx], (BT * H_FF) / 256, 1, 1);
            }
            vk_cmd_barrier();
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_ed_f[idx], C / 64, BT / 32, 1);
            }
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_moe_cmb_f[l], BT, 1, 1); vk_cmd_barrier();
        }

        let _ = vk_cmd_dispatch(pi_lnf_f, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_f, V_PAD / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ce, BT, 1, 1); vk_cmd_barrier();

        // Backward
        let _ = vk_cmd_dispatch(pi_lmh_dx, C / 64, BT / 32, 1);
        let _ = vk_cmd_dispatch(pi_lmh_dw, V_PAD / 64, C / 32, 16); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_dwr, (C * V_PAD) / 1024, 1, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dg, 16, 1, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dx, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lnf_dgr, 1, 1, 1);

        var l: i64 = 1;
        while l >= 0 {
            let _ = vk_cmd_dispatch(pi_moe_cmb_b[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_rtr_dw[l], E, 1, 1);

            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_ed_dx[idx], H_FF / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_ed_dw[idx], C / 64, H_FF / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_ed_dwr[idx], (H_FF * C) / 1024, 1, 1);
                let _ = vk_cmd_dispatch(pi_esw_b[idx], (BT * H_FF) / 256, 1, 1); vk_cmd_barrier();

                let _ = vk_cmd_dispatch(pi_eg_dx[idx], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_eg_dw[idx], H_FF / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_eg_dwr[idx], (C * H_FF) / 1024, 1, 1);
                if e > 0 {
                    let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1);
                }
                vk_cmd_barrier();

                let _ = vk_cmd_dispatch(pi_eu_dx[idx], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_eu_dw[idx], H_FF / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_eu_dwr[idx], (C * H_FF) / 1024, 1, 1);
                let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1); vk_cmd_barrier();
            }
            let _ = vk_cmd_dispatch(pi_rtr_dx[l], BT, 1, 1); vk_cmd_barrier();

            let _ = vk_cmd_dispatch(pi_ln2_dg[l], 16, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln2_dx[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln2_dgr[l], 1, 1, 1);

            // MLA backward
            let _ = vk_cmd_dispatch(pi_wo_dx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wo_dw[l], C / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wo_dwr[l], (C * C) / 1024, 1, 1);
            let _ = vk_cmd_dispatch(pi_att_bq[l], B * H, T / 16, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_att_bkv[l], B * H, T / 16, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_unpack_dqkv, BT, 1, 1); vk_cmd_barrier();

            let _ = vk_cmd_dispatch(pi_wuk_dx[l], DC / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wuk_dw[l], C / 64, DC / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wuk_dwr[l], (DC * C) / 1024, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wuv_dx[l], DC / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wuv_dw[l], C / 64, DC / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wuv_dwr[l], (DC * C) / 1024, 1, 1);
            let _ = vk_cmd_dispatch(pi_add_dckv, (BT * DC) / 256, 1, 1); vk_cmd_barrier();

            let _ = vk_cmd_dispatch(pi_wdkv_dx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wdkv_dw[l], DC / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wdkv_dwr[l], (C * DC) / 1024, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wq_dx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wq_dw[l], C / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wq_dwr[l], (C * C) / 1024, 1, 1);
            let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1); vk_cmd_barrier();

            let _ = vk_cmd_dispatch(pi_ln1_dg[l], 16, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln1_dx[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln1_dgr[l], 1, 1, 1);
            l -= 1;
        }

        let _ = vk_cmd_dispatch(pi_wte_b, 16, 1, 1);
        let _ = vk_cmd_dispatch(pi_wpe_b, T, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_wte_br, (V * C) / 1024 + 1, 1, 1); vk_cmd_barrier();

        for p in all_params {
            let _ = vk_cmd_dispatch(p.pipe, (p.n + 255) / 256, 1, 1);
        }
        vk_cmd_barrier();
    }
    if vk_cmd_end() != 0 { print("deepseek_gpu: vk_cmd_end failed"); exit(3); }

    // Train for 1,000 steps (20 submits x 50 steps)
    var loss_buf: f32[>..] = []; loss_buf.resize(BT, 0.0);
    var gpu_ns: f64 = 0.0;
    var first_loss: f64 = 0.0;
    var final_loss: f64 = 0.0;
    let n_submits = n_steps / steps_per_submit;

    let t0 = clock_ns();
    for s in 0..n_submits {
        let dt = vk_cmd_resubmit_timed();
        if dt < 0.0 { print("deepseek_gpu: train submit failed"); exit(3); }
        gpu_ns += dt;
        let step_num = (s + 1) * steps_per_submit;
        if s == 0 || step_num == 200 || step_num == 400 || step_num == 600 || step_num == 800 || step_num == n_steps {
            let _ = vk_download_f32(g_losses, loss_buf);
            var sum_l: f64 = 0.0;
            for lv in loss_buf { sum_l += lv; }
            let avg_l = sum_l / BT;
            if s == 0 { first_loss = avg_l; }
            final_loss = avg_l;
            var lmsg: u8[>..] = [];
            format(lmsg, "  step ", step_num, "/", n_steps, " | loss=");
            format_flt(lmsg, avg_l, 4);
            print(lmsg);
        }
    }
    let wall_ms = (clock_ns() - t0) / 1000000.0;
    let train_tok_s = (n_steps * BT) / (wall_ms / 1000.0);

    // -----------------------------------------------------------------------
    // Post-Training Group-32 INT4 Quantization + Stacked Expert Packing
    // -----------------------------------------------------------------------
    var sq_err: f64 = 0.0;
    var sq_ref: f64 = 0.0;

    // Pack FP32 stacked expert weights [4, 128, 128] & INT4 quantized weights for all linear layers
    var b_wg_fp: i64[2] = [0; 2]; var b_wu_fp: i64[2] = [0; 2]; var b_wd_fp: i64[2] = [0; 2];
    var b_wq_q4: i64[2] = [0; 2]; var b_wq_sc: i64[2] = [0; 2];
    var b_wdkv_q4: i64[2] = [0; 2]; var b_wdkv_sc: i64[2] = [0; 2];
    var b_wo_q4: i64[2] = [0; 2]; var b_wo_sc: i64[2] = [0; 2];
    var b_wg_q4: i64[2] = [0; 2]; var b_wg_sc: i64[2] = [0; 2];
    var b_wu_q4: i64[2] = [0; 2]; var b_wu_sc: i64[2] = [0; 2];
    var b_wd_q4: i64[2] = [0; 2]; var b_wd_sc: i64[2] = [0; 2];

    for l in 0..2 {
        var tmp_q4: u32[>..] = []; var tmp_sc: f32[>..] = [];
        quantize_matrix_q4(p_wq[l].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        b_wq_q4[l] = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_wq_q4[l], tmp_q4);
        b_wq_sc[l] = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_wq_sc[l], tmp_sc);

        quantize_matrix_q4(p_wdkv[l].w, C, DC, tmp_q4, tmp_sc, sq_err, sq_ref);
        b_wdkv_q4[l] = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_wdkv_q4[l], tmp_q4);
        b_wdkv_sc[l] = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_wdkv_sc[l], tmp_sc);

        quantize_matrix_q4(p_wo[l].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        b_wo_q4[l] = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_wo_q4[l], tmp_q4);
        b_wo_sc[l] = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_wo_sc[l], tmp_sc);

        // Stack 4 experts for FP32 and INT4 fused sparse Top-2 MoE decode
        var fg_all: f32[>..] = []; var fu_all: f32[>..] = []; var fd_all: f32[>..] = [];
        var qg_all: u32[>..] = []; var sg_all: f32[>..] = [];
        var qu_all: u32[>..] = []; var su_all: f32[>..] = [];
        var qd_all: u32[>..] = []; var sd_all: f32[>..] = [];
        var w_one: f32[>..] = []; w_one.resize(C * C, 0.0);

        for e in 0..4 {
            let idx = l * 4 + e;
            let _ = vk_download_f32(p_wg[idx].w, w_one); for v in w_one { fg_all.push(v); }
            let _ = vk_download_f32(p_wu[idx].w, w_one); for v in w_one { fu_all.push(v); }
            let _ = vk_download_f32(p_wd[idx].w, w_one); for v in w_one { fd_all.push(v); }

            quantize_matrix_q4(p_wg[idx].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
            for v in tmp_q4 { qg_all.push(v); } for v in tmp_sc { sg_all.push(v); }
            quantize_matrix_q4(p_wu[idx].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
            for v in tmp_q4 { qu_all.push(v); } for v in tmp_sc { su_all.push(v); }
            quantize_matrix_q4(p_wd[idx].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
            for v in tmp_q4 { qd_all.push(v); } for v in tmp_sc { sd_all.push(v); }
        }
        b_wg_fp[l] = vk_buf_create(fg_all.len * 4); let _ = vk_upload_f32(b_wg_fp[l], fg_all);
        b_wu_fp[l] = vk_buf_create(fu_all.len * 4); let _ = vk_upload_f32(b_wu_fp[l], fu_all);
        b_wd_fp[l] = vk_buf_create(fd_all.len * 4); let _ = vk_upload_f32(b_wd_fp[l], fd_all);

        b_wg_q4[l] = vk_buf_create(qg_all.len * 4); let _ = vk_upload_u32(b_wg_q4[l], qg_all);
        b_wg_sc[l] = vk_buf_create(sg_all.len * 4); let _ = vk_upload_f32(b_wg_sc[l], sg_all);
        b_wu_q4[l] = vk_buf_create(qu_all.len * 4); let _ = vk_upload_u32(b_wu_q4[l], qu_all);
        b_wu_sc[l] = vk_buf_create(su_all.len * 4); let _ = vk_upload_f32(b_wu_sc[l], su_all);
        b_wd_q4[l] = vk_buf_create(qd_all.len * 4); let _ = vk_upload_u32(b_wd_q4[l], qd_all);
        b_wd_sc[l] = vk_buf_create(sd_all.len * 4); let _ = vk_upload_f32(b_wd_sc[l], sd_all);
    }
    var lmh_q4: u32[>..] = []; var lmh_sc: f32[>..] = [];
    quantize_matrix_q4(p_lmh.w, C, V_PAD, lmh_q4, lmh_sc, sq_err, sq_ref);
    let b_lmh_q4 = vk_buf_create(lmh_q4.len * 4); let _ = vk_upload_u32(b_lmh_q4, lmh_q4);
    let b_lmh_sc = vk_buf_create(lmh_sc.len * 4); let _ = vk_upload_f32(b_lmh_sc, lmh_sc);
    let quant_rel_err = sqrt(sq_err / sq_ref);

    // -----------------------------------------------------------------------
    // Single-Token B=1 Autoregressive Decode (FP32 & INT4, Absorbed MLA KV Cache!)
    // -----------------------------------------------------------------------
    let d_x0 = vk_buf_create(C * 4);
    let d_x1 = vk_buf_create(C * 4);
    let d_x2 = vk_buf_create(C * 4);
    let d_xin: i64[2] = [d_x0, d_x1];
    let d_xout: i64[2] = [d_x1, d_x2];
    let d_h = vk_buf_create(C * 4);
    let d_q = vk_buf_create(C * 4);
    let d_ckv = vk_buf_create(DC * 4);
    let d_att = vk_buf_create(C * 4);
    let d_res = vk_buf_create(C * 4);
    let d_logits = vk_buf_create_host(V_PAD * 4);
    var d_kv_cache: i64[2] = [vk_buf_create(T * DC * 4), vk_buf_create(T * DC * 4)];

    let d_cfg_emb = vk_buf_create_host(8);
    let d_cfg_mla = vk_buf_create_host(8);
    let d_cfg_cc0 = vk_buf_create_host(12); let _ = vk_upload_u32(d_cfg_cc0, [C as u32, C as u32, 0]);
    let d_cfg_cc1 = vk_buf_create_host(12); let _ = vk_upload_u32(d_cfg_cc1, [C as u32, C as u32, 1]);
    let d_cfg_cd0 = vk_buf_create_host(12); let _ = vk_upload_u32(d_cfg_cd0, [C as u32, DC as u32, 0]);

    let pd_emb = vk_pipe_create(SHADER_DS_DEC_EMB, 3, 1);
    let _ = vk_pipe_bind(pd_emb, [p_wte.w, p_wpe.w, d_cfg_emb], [d_x0]);
    let pd_lnf = vk_pipe_create(SHADER_DS_DEC_RMSNORM, 2, 1);
    let _ = vk_pipe_bind(pd_lnf, [d_x2, p_lnf.w], [d_h]);

    let pd_lmh_fp = vk_pipe_create(SHADER_DS_DEC_GEMV_FP32, 4, 1);
    let _ = vk_pipe_bind(pd_lmh_fp, [d_h, p_lmh.w, d_h, d_cfg_cc0], [d_logits]);
    let pd_lmh_q4 = vk_pipe_create(SHADER_DS_DEC_GEMV_Q4, 5, 1);
    let _ = vk_pipe_bind(pd_lmh_q4, [d_h, b_lmh_q4, b_lmh_sc, d_h, d_cfg_cc0], [d_logits]);

    var pd_ln1: i64[2] = [0; 2]; var pd_ln2: i64[2] = [0; 2]; var pd_mla: i64[2] = [0; 2];
    var pd_wq_fp: i64[2] = [0; 2]; var pd_dkv_fp: i64[2] = [0; 2]; var pd_wo_fp: i64[2] = [0; 2]; var pd_moe_fp: i64[2] = [0; 2];
    var pd_wq_q4: i64[2] = [0; 2]; var pd_dkv_q4: i64[2] = [0; 2]; var pd_wo_q4: i64[2] = [0; 2]; var pd_moe_q4: i64[2] = [0; 2];

    for l in 0..2 {
        pd_ln1[l] = vk_pipe_create(SHADER_DS_DEC_RMSNORM, 2, 1);
        let _ = vk_pipe_bind(pd_ln1[l], [d_xin[l], p_ln1[l].w], [d_h]);
        pd_mla[l] = vk_pipe_create(SHADER_DS_DEC_MLA_ATTN, 5, 2);
        let _ = vk_pipe_bind(pd_mla[l], [d_q, d_ckv, p_wuk[l].w, p_wuv[l].w, d_cfg_mla], [d_kv_cache[l], d_att]);
        pd_ln2[l] = vk_pipe_create(SHADER_DS_DEC_RMSNORM, 2, 1);
        let _ = vk_pipe_bind(pd_ln2[l], [d_res, p_ln2[l].w], [d_h]);

        // FP32 decode pipes
        pd_wq_fp[l] = vk_pipe_create(SHADER_DS_DEC_GEMV_FP32, 4, 1);
        let _ = vk_pipe_bind(pd_wq_fp[l], [d_h, p_wq[l].w, d_h, d_cfg_cc0], [d_q]);
        pd_dkv_fp[l] = vk_pipe_create(SHADER_DS_DEC_GEMV_FP32, 4, 1);
        let _ = vk_pipe_bind(pd_dkv_fp[l], [d_h, p_wdkv[l].w, d_h, d_cfg_cd0], [d_ckv]);
        pd_wo_fp[l] = vk_pipe_create(SHADER_DS_DEC_GEMV_FP32, 4, 1);
        let _ = vk_pipe_bind(pd_wo_fp[l], [d_att, p_wo[l].w, d_xin[l], d_cfg_cc1], [d_res]);
        pd_moe_fp[l] = vk_pipe_create(SHADER_DS_DEC_MOE_FP32, 6, 1);
        let _ = vk_pipe_bind(pd_moe_fp[l], [d_h, d_res, p_wr[l].w, b_wg_fp[l], b_wu_fp[l], b_wd_fp[l]], [d_xout[l]]);

        // INT4 decode pipes
        pd_wq_q4[l] = vk_pipe_create(SHADER_DS_DEC_GEMV_Q4, 5, 1);
        let _ = vk_pipe_bind(pd_wq_q4[l], [d_h, b_wq_q4[l], b_wq_sc[l], d_h, d_cfg_cc0], [d_q]);
        pd_dkv_q4[l] = vk_pipe_create(SHADER_DS_DEC_GEMV_Q4, 5, 1);
        let _ = vk_pipe_bind(pd_dkv_q4[l], [d_h, b_wdkv_q4[l], b_wdkv_sc[l], d_h, d_cfg_cd0], [d_ckv]);
        pd_wo_q4[l] = vk_pipe_create(SHADER_DS_DEC_GEMV_Q4, 5, 1);
        let _ = vk_pipe_bind(pd_wo_q4[l], [d_att, b_wo_q4[l], b_wo_sc[l], d_xin[l], d_cfg_cc1], [d_res]);
        pd_moe_q4[l] = vk_pipe_create(SHADER_DS_DEC_MOE_Q4, 9, 1);
        let _ = vk_pipe_bind(pd_moe_q4[l], [d_h, d_res, p_wr[l].w, b_wg_q4[l], b_wg_sc[l], b_wu_q4[l], b_wu_sc[l], b_wd_q4[l], b_wd_sc[l]], [d_xout[l]]);
    }

    let prompt_bytes: u8[7] = [82, 79, 77, 69, 79, 58, 10]; // "ROMEO:\n"
    let n_gen: i64 = 160;
    var logits_out: f32[>..] = []; logits_out.resize(V_PAD, 0.0);

    var fp_tok_s: f64 = 0.0;
    var q4_tok_s: f64 = 0.0;
    var fp_wall_ms: f64 = 0.0;
    var q4_wall_ms: f64 = 0.0;
    var sample_fp: u8[>..] = [];
    var sample_q4: u8[>..] = [];

    for mode in 0..2 {
        // Record 1-token reusable decode command buffer (mode 0 = FP32, mode 1 = INT4)
        if vk_cmd_begin_reusable() != 0 { print("deepseek_gpu: decode cmd begin failed"); exit(4); }
        let _ = vk_cmd_dispatch(pd_emb, 1, 1, 1); vk_cmd_barrier();
        for l in 0..2 {
            let _ = vk_cmd_dispatch(pd_ln1[l], 1, 1, 1); vk_cmd_barrier();
            if mode == 0 {
                let _ = vk_cmd_dispatch(pd_wq_fp[l], 1, 1, 1);
                let _ = vk_cmd_dispatch(pd_dkv_fp[l], 1, 1, 1);
            } else {
                let _ = vk_cmd_dispatch(pd_wq_q4[l], 1, 1, 1);
                let _ = vk_cmd_dispatch(pd_dkv_q4[l], 1, 1, 1);
            }
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_mla[l], 1, 1, 1); vk_cmd_barrier();
            if mode == 0 {
                let _ = vk_cmd_dispatch(pd_wo_fp[l], 1, 1, 1);
            } else {
                let _ = vk_cmd_dispatch(pd_wo_q4[l], 1, 1, 1);
            }
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_ln2[l], 1, 1, 1); vk_cmd_barrier();
            if mode == 0 {
                let _ = vk_cmd_dispatch(pd_moe_fp[l], 1, 1, 1);
            } else {
                let _ = vk_cmd_dispatch(pd_moe_q4[l], 1, 1, 1);
            }
            vk_cmd_barrier();
        }
        let _ = vk_cmd_dispatch(pd_lnf, 1, 1, 1); vk_cmd_barrier();
        if mode == 0 {
            let _ = vk_cmd_dispatch(pd_lmh_fp, 1, 1, 1);
        } else {
            let _ = vk_cmd_dispatch(pd_lmh_q4, 1, 1, 1);
        }
        if vk_cmd_end() != 0 { print("deepseek_gpu: decode cmd end failed"); exit(4); }

        var ctx: u32[>..] = [];
        for ch in prompt_bytes { ctx.push(stoi[ch]); }
        var gen_rng: u64 = 0x123456789ABCDEF1;

        // Prefill prompt tokens into the Latent KV Cache
        for p in 0..(ctx.len - 1) {
            let _ = vk_upload_u32(d_cfg_emb, [ctx[p], p as u32]);
            let _ = vk_upload_u32(d_cfg_mla, [(p + 1) as u32, p as u32]);
            let _ = vk_cmd_resubmit_timed();
        }

        // Autoregressive generation (160 tokens, sliding ring slot in 64-token Latent KV Cache)
        let tg0 = clock_ns();
        for step in 0..n_gen {
            let total_pos = (prompt_bytes.len - 1) + step;
            let pos_emb = if total_pos < T { total_pos } else { T - 1 };
            let slot_mod = total_pos % T;
            let cur_len = if total_pos + 1 < T { total_pos + 1 } else { T };
            let last_tok = ctx[ctx.len - 1];
            let _ = vk_upload_u32(d_cfg_emb, [last_tok, pos_emb as u32]);
            let _ = vk_upload_u32(d_cfg_mla, [cur_len as u32, slot_mod as u32]);
            let _ = vk_cmd_resubmit_timed();
            let _ = vk_download_f32(d_logits, logits_out);

            // Temperature sampling (T=0.8)
            var mx: f32 = logits_out[0];
            for v in 1..V { if logits_out[v] > mx { mx = logits_out[v]; } }
            var probs: f64[>..] = []; probs.resize(V, 0.0);
            var psum: f64 = 0.0;
            for v in 0..V {
                let pr = exp(((logits_out[v] - mx) / 0.8) as f64);
                probs[v] = pr;
                psum += pr;
            }
            gen_rng ^= gen_rng << 13; gen_rng ^= gen_rng >> 7; gen_rng ^= gen_rng << 17;
            let r_pick = ((gen_rng & 0xffffff) * 5.9604645e-8) * psum;
            var cdf: f64 = 0.0;
            var next_tok: u32 = 0;
            for v in 0..V {
                cdf += probs[v];
                if cdf >= r_pick { next_tok = v as u32; break; }
            }
            ctx.push(next_tok);
        }
        let g_ms = (clock_ns() - tg0) / 1000000.0;
        let g_ts = n_gen / (g_ms / 1000.0);
        if mode == 0 {
            fp_wall_ms = g_ms; fp_tok_s = g_ts;
            for tok in ctx { sample_fp.push(itos[tok]); }
        } else {
            q4_wall_ms = g_ms; q4_tok_s = g_ts;
            for tok in ctx { sample_q4.push(itos[tok]); }
        }
    }

    var msg: u8[>..] = [];
    format(msg, "Goose-Torch GPU Mini-DeepSeek-V3 ok | params=", total_params, " (MLA dc=64 + E=4 Top-2 MoE SwiGLU) | ");
    format(msg, "train ", n_steps, " steps (", n_steps * BT, " tok): GPU=");
    format_flt(msg, gpu_ns / 1000000.0, 1);
    format(msg, " ms (wall=");
    format_flt(msg, wall_ms, 1);
    format(msg, " ms, ");
    format_flt(msg, train_tok_s / 1000.0, 1);
    format(msg, " K tok/s) | loss ");
    format_flt(msg, first_loss, 3);
    format(msg, " -> ");
    format_flt(msg, final_loss, 3);
    format(msg, " | INT4 quant_rel_err=");
    format_flt(msg, quant_rel_err, 4);
    print(msg);

    var imsg: u8[>..] = [];
    format(imsg, "  B=1 KV-Cached Decode (", n_gen, " tok): FP32=");
    format_flt(imsg, fp_wall_ms, 2);
    format(imsg, " ms (");
    format_flt(imsg, fp_tok_s, 0);
    format(imsg, " tok/s) | INT4=");
    format_flt(imsg, q4_wall_ms, 2);
    format(imsg, " ms (");
    format_flt(imsg, q4_tok_s, 0);
    format(imsg, " tok/s)");
    print(imsg);

    print("--- Mini-DeepSeek-V3 FP32 sample ---");
    print(sample_fp);
    print("--- Mini-DeepSeek-V3 INT4 sample ---");
    print(sample_q4);

    vk_shutdown();
}
