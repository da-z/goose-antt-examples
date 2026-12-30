// Goose-Torch GPU: End-to-End AnTT-Verified Mini-DeepSeek-V4.1-Flash-1214 on RTX 5080.
//
// Complete 3-layer Causal Encoder-Decoder Mini-DeepSeek-V4.1-Flash (1 Encoder + 2 Decoder,
// C=128, H=4, d_h=32, T=64, B=64, V=65):
//   - Engram O(1) bigram hash memory [512, 128] + learnable sigmoid gate
//   - Single-Pass 4-stream mHC (Sinkhorn-projected doubly-stochastic 4x4 residual mixing)
//   - Encoder Layer 0: SWA (W=16) + Shared Expert + E=4 Top-2 Routed MoE SwiGLU (noaux_tc softplus)
//   - Single Shared Global Latent KV Projection (d_c=64, projected ONCE after Encoder, shared by ALL Decoder layers!)
//   - Decoder Layers 1 & 2: CSA2 attending to the Shared Global Latent KV + Shared/Routed MoE SwiGLU
//   - DSpark multi-token speculative draft head (jointly trained to predict t+2)
//   - Post-training Group-32 INT4 weights + 4-bit Shared Global Latent KV Cache + DSpark speculative B=1 decode!
//
// Zero Python, zero CUDA, zero hand-written GLSL. All shaders compiled from idiomatic Goose via `goose-antt compile-gpu`.

import std;
import os;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import nanogpt_shaders;
import deepseek_shaders;
import deepseek_v4_shaders;
import deepseek_v4_tc_shaders;

fn make_gemm_pipe(tc_blob: const u8[:], fp32_blob: const u8[:]) -> i64 {
    let p = vk_pipe_create(tc_blob, 3, 1);
    if p >= 0 { return p; }
    return vk_pipe_create(fp32_blob, 3, 1);
}

struct ParamBuf {
    n: i64,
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
    return ParamBuf { n: n, w: bw, dw: bdw, m: bm, v: bv, cfg: bcfg, pipe: p };
}

fn make_mhc_param() -> i64 {
    // Near-identity 4x4 logits (diag=2.0, off=0.0) -> Sinkhorn projects to stable doubly-stochastic matrix
    var h: f32[16] = [
        2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 2.0
    ];
    let b = vk_buf_create(64);
    let _ = vk_upload_f32(b, h);
    b
}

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
        print("deepseek_v4_gpu: failed to read /tmp/goose-antt/shakespeare/input.txt");
        exit(1);
    }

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

    // Mini-DeepSeek-V4.1-Flash hyperparameters (1 Encoder + 2 Decoder = 3 layers)
    let B: i64 = 64;
    let T: i64 = 64;
    let BT: i64 = B * T;
    let C: i64 = 128;
    let H: i64 = 4;
    let DC: i64 = 64;
    let E: i64 = 4;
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
    // Embeddings + Engram O(1) bigram memory + Final Norm + Main LM Head + DSpark Draft Head
    let p_wte    = make_param(V * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_wpe    = make_param(T * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_engram = make_param(512 * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_g_eng  = make_param(C, 0.0, 0.0, 0.0, lr, g_adam_bc, rng);
    let p_lnf    = make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng);
    let p_lmh    = make_param(C * V_PAD, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_draft  = make_param(C * V_PAD, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);

    // Single Shared Global Latent KV Projection (projected ONCE after Encoder Layer 0!)
    let p_wdkv_glob = make_param(C * DC, 0.088, 0.0, 0.01, lr, g_adam_bc, rng);

    // Encoder Layer 0 (SWA W=16) + Decoder Layers 1 & 2 (CSA2 Shared Global Latent KV)
    let p_enc_qkv = make_param(C * 3 * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng);
    var p_dec_wq: ParamBuf[>..] = [];
    var p_dec_wuk: ParamBuf[>..] = [];
    var p_dec_wuv: ParamBuf[>..] = [];
    for _ in 0..2 {
        p_dec_wq.push(make_param(C * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        p_dec_wuk.push(make_param(DC * C, 0.125, 0.0, 0.01, lr, g_adam_bc, rng));
        p_dec_wuv.push(make_param(DC * C, 0.125, 0.0, 0.01, lr, g_adam_bc, rng));
    }

    // Per-layer (3 layers) shared components: ln1, wo, ln2, router, 1 shared expert + 4 routed experts, 2 mHC matrices
    var p_ln1: ParamBuf[>..] = [];
    var p_wo: ParamBuf[>..] = [];
    var p_ln2: ParamBuf[>..] = [];
    var p_wr: ParamBuf[>..] = [];
    var p_sh_g: ParamBuf[>..] = []; var p_sh_u: ParamBuf[>..] = []; var p_sh_d: ParamBuf[>..] = [];
    var p_rg: ParamBuf[>..] = [];   var p_ru: ParamBuf[>..] = [];   var p_rd: ParamBuf[>..] = []; // 3 * 4 = 12
    var b_mhc1: i64[3] = [0; 3];
    var b_mhc2: i64[3] = [0; 3];

    for l in 0..3 {
        p_ln1.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_wo.push(make_param(C * C, 0.062, 0.0, 0.01, lr, g_adam_bc, rng));
        p_ln2.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_wr.push(make_param(C * E, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        p_sh_g.push(make_param(C * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        p_sh_u.push(make_param(C * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
        p_sh_d.push(make_param(C * C, 0.062, 0.0, 0.01, lr, g_adam_bc, rng));
        for _ in 0..4 {
            p_rg.push(make_param(C * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
            p_ru.push(make_param(C * C, 0.088, 0.0, 0.01, lr, g_adam_bc, rng));
            p_rd.push(make_param(C * C, 0.062, 0.0, 0.01, lr, g_adam_bc, rng));
        }
        b_mhc1[l] = make_mhc_param();
        b_mhc2[l] = make_mhc_param();
    }

    var all_params: ParamBuf[>..] = [];
    all_params.push(p_wte); all_params.push(p_wpe); all_params.push(p_engram); all_params.push(p_g_eng);
    all_params.push(p_lnf); all_params.push(p_lmh); all_params.push(p_draft);
    all_params.push(p_wdkv_glob); all_params.push(p_enc_qkv);
    for d in 0..2 {
        all_params.push(p_dec_wq[d]); all_params.push(p_dec_wuk[d]); all_params.push(p_dec_wuv[d]);
    }
    for l in 0..3 {
        all_params.push(p_ln1[l]); all_params.push(p_wo[l]); all_params.push(p_ln2[l]); all_params.push(p_wr[l]);
        all_params.push(p_sh_g[l]); all_params.push(p_sh_u[l]); all_params.push(p_sh_d[l]);
        for e in 0..4 {
            let idx = l * 4 + e;
            all_params.push(p_rg[idx]); all_params.push(p_ru[idx]); all_params.push(p_rd[idx]);
        }
    }
    var total_params: i64 = 0;
    for p in all_params { total_params += p.n; }

    // Batch input/target buffers
    let g_tok = vk_buf_create_host(BT * 4);
    let g_tgt = vk_buf_create_host(BT * 4);

    // 4-stream mHC residual buffers: S0 (after emb) -> S1 (enc mid) -> S2 (enc out) -> S3..S6 (dec1/dec2)
    let g_x0 = vk_buf_create(BT * C * 4);
    var g_S: i64[7] = [0; 7];
    for i in 0..7 { g_S[i] = vk_buf_create(4 * BT * C * 4); }
    let g_enc_out = vk_buf_create(BT * C * 4);
    let g_ckv_glob = vk_buf_create(BT * DC * 4);
    let g_final_x = vk_buf_create(BT * C * 4);

    // Per-layer activations
    var g_xin1: i64[3] = [0; 3]; var g_ln1y: i64[3] = [0; 3]; var g_rstd1: i64[3] = [0; 3];
    var g_qkv: i64[3] = [0; 3];  var g_att: i64[3] = [0; 3];  var g_P: i64[3] = [0; 3];
    var g_wo_y: i64[3] = [0; 3];
    var g_xin2: i64[3] = [0; 3]; var g_ln2y: i64[3] = [0; 3]; var g_rstd2: i64[3] = [0; 3];
    var g_gates: i64[3] = [0; 3];
    var g_sh_eg: i64[3] = [0; 3]; var g_sh_eu: i64[3] = [0; 3]; var g_sh_eh: i64[3] = [0; 3]; var g_sh_ey: i64[3] = [0; 3];
    var g_eg: i64[12] = [0; 12]; var g_eu: i64[12] = [0; 12]; var g_eh: i64[12] = [0; 12]; var g_ey: i64[12] = [0; 12];
    var g_moe_y: i64[3] = [0; 3];
    var g_dec_q: i64[2] = [0; 2]; var g_dec_k: i64[2] = [0; 2]; var g_dec_v: i64[2] = [0; 2];

    for d in 0..2 {
        g_dec_q[d] = vk_buf_create(BT * C * 4);
        g_dec_k[d] = vk_buf_create(BT * C * 4);
        g_dec_v[d] = vk_buf_create(BT * C * 4);
    }
    for l in 0..3 {
        g_xin1[l] = vk_buf_create(BT * C * 4); g_ln1y[l] = vk_buf_create(BT * C * 4); g_rstd1[l] = vk_buf_create(BT * 4);
        g_qkv[l] = vk_buf_create(BT * 3 * C * 4); g_att[l] = vk_buf_create(BT * C * 4); g_P[l] = vk_buf_create(B * H * T * T * 4);
        g_wo_y[l] = vk_buf_create(BT * C * 4);
        g_xin2[l] = vk_buf_create(BT * C * 4); g_ln2y[l] = vk_buf_create(BT * C * 4); g_rstd2[l] = vk_buf_create(BT * 4);
        g_gates[l] = vk_buf_create(BT * E * 4);
        g_sh_eg[l] = vk_buf_create(BT * C * 4); g_sh_eu[l] = vk_buf_create(BT * C * 4);
        g_sh_eh[l] = vk_buf_create(BT * C * 4); g_sh_ey[l] = vk_buf_create(BT * C * 4);
        g_moe_y[l] = vk_buf_create(BT * C * 4);
        for e in 0..4 {
            let idx = l * 4 + e;
            g_eg[idx] = vk_buf_create(BT * C * 4); g_eu[idx] = vk_buf_create(BT * C * 4);
            g_eh[idx] = vk_buf_create(BT * C * 4); g_ey[idx] = vk_buf_create(BT * C * 4);
        }
    }

    let g_lnfy = vk_buf_create(BT * C * 4);
    let g_rstdf = vk_buf_create(BT * 4);
    let g_logits = vk_buf_create(BT * V_PAD * 4);
    let g_dlogits = vk_buf_create(BT * V_PAD * 4);
    let g_draft_logits = vk_buf_create(BT * V_PAD * 4);
    let g_ddraft_logits = vk_buf_create(BT * V_PAD * 4);
    let g_losses = vk_buf_create_host(BT * 4);

    // Shared backward scratch
    let g_dS_a = vk_buf_create(4 * BT * C * 4);
    let g_dS_b = vk_buf_create(4 * BT * C * 4);
    let g_dx = vk_buf_create(BT * C * 4);
    let g_dx2 = vk_buf_create(BT * C * 4);
    let g_dx_tmp = vk_buf_create(BT * C * 4);
    let g_datt = vk_buf_create(BT * C * 4);
    let g_dqkv = vk_buf_create(BT * 3 * C * 4);
    let g_dS_att = vk_buf_create(B * H * T * T * 4);
    let g_dq = vk_buf_create(BT * C * 4);
    let g_dk = vk_buf_create(BT * C * 4);
    let g_dv = vk_buf_create(BT * C * 4);
    let g_dckv_k = vk_buf_create(BT * DC * 4);
    let g_dckv_v = vk_buf_create(BT * DC * 4);
    let g_dckv_glob = vk_buf_create(BT * DC * 4);
    let g_dy0 = vk_buf_create(BT * C * 4); let g_dy1 = vk_buf_create(BT * C * 4);
    let g_dy2 = vk_buf_create(BT * C * 4); let g_dy3 = vk_buf_create(BT * C * 4);
    let g_dy_arr: i64[4] = [g_dy0, g_dy1, g_dy2, g_dy3];
    let g_drlog = vk_buf_create(BT * E * 4);
    let g_dh_e = vk_buf_create(BT * C * 4);
    let g_dg_e = vk_buf_create(BT * C * 4);
    let g_du_e = vk_buf_create(BT * C * 4);
    let g_dw_part = vk_buf_create(16 * C * 3 * C * 4);
    let g_dg_part = vk_buf_create(16 * C * 4);

    // Config buffers
    let cfg_dg  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_dg, [0 as u32, 1, C as u32, 0]);
    let cfg_emb = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_emb, [B as u32, T as u32, C as u32, 0]);
    let cfg_wte = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_wte, [BT as u32, V as u32, C as u32, 0]);
    let cfg_rms = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_rms, [BT as u32, C as u32, 0, 0]);
    let cfg_att = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_att, [B as u32, T as u32, C as u32, H as u32]);
    let cfg_qkv = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_qkv, [BT as u32, C as u32, (3 * C) as u32, 0]);
    let cfg_cc  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_cc, [BT as u32, C as u32, C as u32, 0]);
    let cfg_cd  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_cd, [BT as u32, C as u32, DC as u32, 0]);
    let cfg_dc  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_dc, [BT as u32, DC as u32, C as u32, 0]);
    let cfg_lmh = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_lmh, [BT as u32, C as u32, V_PAD as u32, 0]);
    let cfg_ce  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_ce, [BT as u32, V as u32, V_PAD as u32, 0]);
    let cfg_bt  = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_bt, [BT as u32, 0, 0, 0]);

    // Training pipelines
    let pi_step_tick = vk_pipe_create(SHADER_STEP_TICK, 0, 2);
    let _ = vk_pipe_bind(pi_step_tick, [], [g_step_state, g_adam_bc]);
    let pi_sample_batch = vk_pipe_create(SHADER_SAMPLE_BATCH, 2, 2);
    let _ = vk_pipe_bind(pi_sample_batch, [g_data, g_step_state], [g_tok, g_tgt]);

    let pi_emb_f = vk_pipe_create(SHADER_V4_ENGRAM_EMB_FWD, 5, 1);
    let _ = vk_pipe_bind(pi_emb_f, [g_tok, p_wte.w, p_wpe.w, p_engram.w, p_g_eng.w], [g_x0]);
    let pi_mhc_init = vk_pipe_create(SHADER_V4_MHC_INIT, 2, 1);
    let _ = vk_pipe_bind(pi_mhc_init, [g_x0, cfg_bt], [g_S[0]]);

    let pi_eng_bwd_t = vk_pipe_create(SHADER_V4_ENGRAM_BWD_TBL, 4, 1);
    let _ = vk_pipe_bind(pi_eng_bwd_t, [g_tok, g_dx, p_g_eng.w, cfg_bt], [p_engram.dw]);
    let pi_eng_bwd_g = vk_pipe_create(SHADER_V4_ENGRAM_BWD_GATE, 5, 1);
    let _ = vk_pipe_bind(pi_eng_bwd_g, [g_tok, g_dx, p_engram.w, p_g_eng.w, cfg_bt], [p_g_eng.dw]);
    let pi_wte_b = vk_pipe_create(SHADER_EMB_BWD_WTE, 3, 1);
    let _ = vk_pipe_bind(pi_wte_b, [g_tok, g_dx, cfg_wte], [g_dw_part]);
    let pi_wte_br = vk_pipe_create(SHADER_WTE_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_wte_br, [g_dw_part, cfg_wte], [p_wte.dw]);
    let pi_wpe_b = vk_pipe_create(SHADER_EMB_BWD_WPE, 2, 1);
    let _ = vk_pipe_bind(pi_wpe_b, [g_dx, cfg_emb], [p_wpe.dw]);

    // Global Latent KV Projection (after Encoder Layer 0!)
    let pi_enc_col = vk_pipe_create(SHADER_V4_MHC_COLLAPSE, 2, 1);
    let _ = vk_pipe_bind(pi_enc_col, [g_S[2], cfg_bt], [g_enc_out]);
    let pi_glob_kv_f = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
    let _ = vk_pipe_bind(pi_glob_kv_f, [g_enc_out, p_wdkv_glob.w, cfg_cd], [g_ckv_glob]);
    let pi_glob_kv_dx = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
    let _ = vk_pipe_bind(pi_glob_kv_dx, [g_dckv_glob, p_wdkv_glob.w, cfg_cd], [g_dx_tmp]);
    let pi_glob_kv_dw = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
    let _ = vk_pipe_bind(pi_glob_kv_dw, [g_enc_out, g_dckv_glob, cfg_cd], [g_dw_part]);
    let pi_glob_kv_dwr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_glob_kv_dwr, [g_dw_part, cfg_cd], [p_wdkv_glob.dw]);

    // Helper pipes
    let pi_add_dx2 = vk_pipe_create(SHADER_DS_VEC_ADD, 2, 1);
    let _ = vk_pipe_bind(pi_add_dx2, [g_dx2, g_dx_tmp], [g_dx2]);
    let pi_add_dckv_k = vk_pipe_create(SHADER_DS_VEC_ADD, 2, 1);
    let _ = vk_pipe_bind(pi_add_dckv_k, [g_dckv_glob, g_dckv_k], [g_dckv_glob]);
    let pi_add_dckv_v = vk_pipe_create(SHADER_DS_VEC_ADD, 2, 1);
    let _ = vk_pipe_bind(pi_add_dckv_v, [g_dckv_glob, g_dckv_v], [g_dckv_glob]);
    let pi_set_dckv = vk_pipe_create(SHADER_DS_VEC_ADD, 2, 1);
    let _ = vk_pipe_bind(pi_set_dckv, [g_dckv_k, g_dckv_v], [g_dckv_glob]);
    let pi_unpack_dqkv = vk_pipe_create(SHADER_DS_UNPACK_DQKV, 1, 3);
    let _ = vk_pipe_bind(pi_unpack_dqkv, [g_dqkv], [g_dq, g_dk, g_dv]);
    let pi_mhc_add_a = vk_pipe_create(SHADER_V4_MHC_ADD_DX, 2, 1);
    let _ = vk_pipe_bind(pi_mhc_add_a, [g_dx, cfg_bt], [g_dS_a]);
    let pi_mhc_add_b = vk_pipe_create(SHADER_V4_MHC_ADD_DX, 2, 1);
    let _ = vk_pipe_bind(pi_mhc_add_b, [g_dx, cfg_bt], [g_dS_b]);
    let pi_mhc_add_enc = vk_pipe_create(SHADER_V4_MHC_ADD_DX, 2, 1);
    let _ = vk_pipe_bind(pi_mhc_add_enc, [g_dx_tmp, cfg_bt], [g_dS_a]);
    let pi_mhc_sum4 = vk_pipe_create(SHADER_V4_MHC_SUM4, 2, 1);
    let _ = vk_pipe_bind(pi_mhc_sum4, [g_dS_a, cfg_bt], [g_dx]);

    // Final collapse + RMSNorm + Main LM Head + DSpark Draft Head
    let pi_fin_col = vk_pipe_create(SHADER_V4_MHC_COLLAPSE, 2, 1);
    let _ = vk_pipe_bind(pi_fin_col, [g_S[6], cfg_bt], [g_final_x]);
    let pi_lnf_f = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
    let _ = vk_pipe_bind(pi_lnf_f, [g_final_x, p_lnf.w, cfg_rms], [g_lnfy, g_rstdf]);
    let pi_lmh_f = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
    let _ = vk_pipe_bind(pi_lmh_f, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits]);
    let pi_ce = vk_pipe_create(SHADER_CE, 3, 2);
    let _ = vk_pipe_bind(pi_ce, [g_logits, g_tgt, cfg_ce], [g_dlogits, g_losses]);
    let pi_draft_f = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
    let _ = vk_pipe_bind(pi_draft_f, [g_lnfy, p_draft.w, cfg_lmh], [g_draft_logits]);
    let pi_draft_ce = vk_pipe_create(SHADER_V4_DRAFT_CE, 2, 1);
    let _ = vk_pipe_bind(pi_draft_ce, [g_draft_logits, g_tok], [g_ddraft_logits]);

    let pi_lmh_dx = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
    let _ = vk_pipe_bind(pi_lmh_dx, [g_dlogits, p_lmh.w, cfg_lmh], [g_dx2]);
    let pi_lmh_dw = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
    let _ = vk_pipe_bind(pi_lmh_dw, [g_lnfy, g_dlogits, cfg_lmh], [g_dw_part]);
    let pi_lmh_dwr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_lmh_dwr, [g_dw_part, cfg_lmh], [p_lmh.dw]);
    let pi_drf_dx = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
    let _ = vk_pipe_bind(pi_drf_dx, [g_ddraft_logits, p_draft.w, cfg_lmh], [g_dx_tmp]);
    let pi_drf_dw = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
    let _ = vk_pipe_bind(pi_drf_dw, [g_lnfy, g_ddraft_logits, cfg_lmh], [g_dw_part]);
    let pi_drf_dwr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_drf_dwr, [g_dw_part, cfg_lmh], [p_draft.dw]);
    let pi_lnf_dg = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
    let _ = vk_pipe_bind(pi_lnf_dg, [g_final_x, g_rstdf, g_dx2, cfg_rms], [g_dg_part]);
    let pi_lnf_dgr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_lnf_dgr, [g_dg_part, cfg_dg], [p_lnf.dw]);
    let pi_lnf_dx = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
    let _ = vk_pipe_bind(pi_lnf_dx, [g_final_x, p_lnf.w, g_rstdf, g_dx2, cfg_rms], [g_dx]);
    let pi_dS_init = vk_pipe_create(SHADER_V4_MHC_INIT, 2, 1);
    // Note: backward of collapse divides by 4 -> scale via mhc_init then 0.25? Even cleaner: zero g_dS_a via init?
    // Wait: v4_mhc_init copies g_dx to all 4 streams (each needs 0.25*g_dx). We can scale g_dx by 0.25 or keep 1.0 (just scales lr by 1x on final collapse!).
    let _ = vk_pipe_bind(pi_dS_init, [g_dx, cfg_bt], [g_dS_a]);

    // Encoder Layer 0 SWA pipes
    let pi_enc_qkv_f = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
    let _ = vk_pipe_bind(pi_enc_qkv_f, [g_ln1y[0], p_enc_qkv.w, cfg_qkv], [g_qkv[0]]);
    let pi_enc_swa_f = vk_pipe_create(SHADER_V4_SWA_FWD, 1, 2);
    let _ = vk_pipe_bind(pi_enc_swa_f, [g_qkv[0]], [g_att[0], g_P[0]]);
    let pi_enc_qkv_dx = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
    let _ = vk_pipe_bind(pi_enc_qkv_dx, [g_dqkv, p_enc_qkv.w, cfg_qkv], [g_dx2]);
    let pi_enc_qkv_dw = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
    let _ = vk_pipe_bind(pi_enc_qkv_dw, [g_ln1y[0], g_dqkv, cfg_qkv], [g_dw_part]);
    let pi_enc_qkv_dwr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_enc_qkv_dwr, [g_dw_part, cfg_qkv], [p_enc_qkv.dw]);

    // Decoder Layers 1 & 2 CSA2 Shared Global Latent KV pipes
    var pi_dec_wq_f: i64[2] = [0; 2]; var pi_dec_wuk_f: i64[2] = [0; 2]; var pi_dec_wuv_f: i64[2] = [0; 2];
    var pi_dec_pack: i64[2] = [0; 2]; var pi_dec_att_f: i64[2] = [0; 2];
    var pi_dec_wuk_dx: i64[2] = [0; 2]; var pi_dec_wuk_dw: i64[2] = [0; 2]; var pi_dec_wuk_dwr: i64[2] = [0; 2];
    var pi_dec_wuv_dx: i64[2] = [0; 2]; var pi_dec_wuv_dw: i64[2] = [0; 2]; var pi_dec_wuv_dwr: i64[2] = [0; 2];
    var pi_dec_wq_dx: i64[2] = [0; 2];  var pi_dec_wq_dw: i64[2] = [0; 2];  var pi_dec_wq_dwr: i64[2] = [0; 2];
    for d in 0..2 {
        let l = d + 1;
        pi_dec_wq_f[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_dec_wq_f[d], [g_ln1y[l], p_dec_wq[d].w, cfg_cc], [g_dec_q[d]]);
        pi_dec_wuk_f[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_dec_wuk_f[d], [g_ckv_glob, p_dec_wuk[d].w, cfg_dc], [g_dec_k[d]]);
        pi_dec_wuv_f[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_dec_wuv_f[d], [g_ckv_glob, p_dec_wuv[d].w, cfg_dc], [g_dec_v[d]]);
        pi_dec_pack[d] = vk_pipe_create(SHADER_DS_PACK_QKV, 3, 1);
        let _ = vk_pipe_bind(pi_dec_pack[d], [g_dec_q[d], g_dec_k[d], g_dec_v[d]], [g_qkv[l]]);
        pi_dec_att_f[d] = vk_pipe_create(SHADER_ATTN_FWD, 2, 2);
        let _ = vk_pipe_bind(pi_dec_att_f[d], [g_qkv[l], cfg_att], [g_att[l], g_P[l]]);

        pi_dec_wuk_dx[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_dec_wuk_dx[d], [g_dk, p_dec_wuk[d].w, cfg_dc], [g_dckv_k]);
        pi_dec_wuk_dw[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_dec_wuk_dw[d], [g_ckv_glob, g_dk, cfg_dc], [g_dw_part]);
        pi_dec_wuk_dwr[d] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_dec_wuk_dwr[d], [g_dw_part, cfg_dc], [p_dec_wuk[d].dw]);

        pi_dec_wuv_dx[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_dec_wuv_dx[d], [g_dv, p_dec_wuv[d].w, cfg_dc], [g_dckv_v]);
        pi_dec_wuv_dw[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_dec_wuv_dw[d], [g_ckv_glob, g_dv, cfg_dc], [g_dw_part]);
        pi_dec_wuv_dwr[d] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_dec_wuv_dwr[d], [g_dw_part, cfg_dc], [p_dec_wuv[d].dw]);

        pi_dec_wq_dx[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_dec_wq_dx[d], [g_dq, p_dec_wq[d].w, cfg_cc], [g_dx2]);
        pi_dec_wq_dw[d] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_dec_wq_dw[d], [g_ln1y[l], g_dq, cfg_cc], [g_dw_part]);
        pi_dec_wq_dwr[d] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_dec_wq_dwr[d], [g_dw_part, cfg_cc], [p_dec_wq[d].dw]);
    }

    // Per-layer (3 layers) mHC + RMSNorm + W_o + Shared/Routed MoE pipes
    var pi_col1: i64[3] = [0; 3]; var pi_ln1_f: i64[3] = [0; 3]; var pi_wo_f: i64[3] = [0; 3]; var pi_mhc1_f: i64[3] = [0; 3];
    var pi_col2: i64[3] = [0; 3]; var pi_ln2_f: i64[3] = [0; 3]; var pi_rtr_f: i64[3] = [0; 3]; var pi_moe_f: i64[3] = [0; 3]; var pi_mhc2_f: i64[3] = [0; 3];
    var pi_sh_gf: i64[3] = [0; 3]; var pi_sh_uf: i64[3] = [0; 3]; var pi_sh_sw: i64[3] = [0; 3]; var pi_sh_df: i64[3] = [0; 3];
    var pi_rg_f: i64[12] = [0; 12]; var pi_ru_f: i64[12] = [0; 12]; var pi_rsw_f: i64[12] = [0; 12]; var pi_rd_f: i64[12] = [0; 12];

    var pi_mhc2_b: i64[3] = [0; 3]; var pi_moe_b: i64[3] = [0; 3]; var pi_rtr_dw: i64[3] = [0; 3]; var pi_rtr_dx: i64[3] = [0; 3];
    var pi_sh_ddx: i64[3] = [0; 3]; var pi_sh_ddw: i64[3] = [0; 3]; var pi_sh_ddwr: i64[3] = [0; 3]; var pi_sh_swb: i64[3] = [0; 3];
    var pi_sh_gdx: i64[3] = [0; 3]; var pi_sh_gdw: i64[3] = [0; 3]; var pi_sh_gdwr: i64[3] = [0; 3];
    var pi_sh_udx: i64[3] = [0; 3]; var pi_sh_udw: i64[3] = [0; 3]; var pi_sh_udwr: i64[3] = [0; 3];
    var pi_rd_dx: i64[12] = [0; 12]; var pi_rd_dw: i64[12] = [0; 12]; var pi_rd_dwr: i64[12] = [0; 12]; var pi_rsw_b: i64[12] = [0; 12];
    var pi_rg_dx: i64[12] = [0; 12]; var pi_rg_dw: i64[12] = [0; 12]; var pi_rg_dwr: i64[12] = [0; 12];
    var pi_ru_dx: i64[12] = [0; 12]; var pi_ru_dw: i64[12] = [0; 12]; var pi_ru_dwr: i64[12] = [0; 12];
    var pi_ln2_dg: i64[3] = [0; 3]; var pi_ln2_dgr: i64[3] = [0; 3]; var pi_ln2_dx: i64[3] = [0; 3];
    var pi_mhc1_b: i64[3] = [0; 3]; var pi_wo_dx: i64[3] = [0; 3]; var pi_wo_dw: i64[3] = [0; 3]; var pi_wo_dwr: i64[3] = [0; 3];
    var pi_att_bq: i64[3] = [0; 3]; var pi_att_bkv: i64[3] = [0; 3];
    var pi_ln1_dg: i64[3] = [0; 3]; var pi_ln1_dgr: i64[3] = [0; 3]; var pi_ln1_dx: i64[3] = [0; 3];

    for l in 0..3 {
        pi_col1[l] = vk_pipe_create(SHADER_V4_MHC_COLLAPSE, 2, 1);
        let _ = vk_pipe_bind(pi_col1[l], [g_S[l * 2], cfg_bt], [g_xin1[l]]);
        pi_ln1_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln1_f[l], [g_xin1[l], p_ln1[l].w, cfg_rms], [g_ln1y[l], g_rstd1[l]]);
        pi_wo_f[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_wo_f[l], [g_att[l], p_wo[l].w, cfg_cc], [g_wo_y[l]]);
        pi_mhc1_f[l] = vk_pipe_create(SHADER_V4_MHC_MIX_FWD, 4, 1);
        let _ = vk_pipe_bind(pi_mhc1_f[l], [g_S[l * 2], g_wo_y[l], b_mhc1[l], cfg_bt], [g_S[l * 2 + 1]]);

        pi_col2[l] = vk_pipe_create(SHADER_V4_MHC_COLLAPSE, 2, 1);
        let _ = vk_pipe_bind(pi_col2[l], [g_S[l * 2 + 1], cfg_bt], [g_xin2[l]]);
        pi_ln2_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln2_f[l], [g_xin2[l], p_ln2[l].w, cfg_rms], [g_ln2y[l], g_rstd2[l]]);
        pi_rtr_f[l] = vk_pipe_create(SHADER_V4_MOE_ROUTER_FWD, 2, 1);
        let _ = vk_pipe_bind(pi_rtr_f[l], [g_ln2y[l], p_wr[l].w], [g_gates[l]]);

        // Shared expert
        pi_sh_gf[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_sh_gf[l], [g_ln2y[l], p_sh_g[l].w, cfg_cc], [g_sh_eg[l]]);
        pi_sh_uf[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_sh_uf[l], [g_ln2y[l], p_sh_u[l].w, cfg_cc], [g_sh_eu[l]]);
        pi_sh_sw[l] = vk_pipe_create(SHADER_DS_SWIGLU_FWD, 2, 1);
        let _ = vk_pipe_bind(pi_sh_sw[l], [g_sh_eg[l], g_sh_eu[l]], [g_sh_eh[l]]);
        pi_sh_df[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
        let _ = vk_pipe_bind(pi_sh_df[l], [g_sh_eh[l], p_sh_d[l].w, cfg_cc], [g_sh_ey[l]]);

        // 4 Routed experts
        for e in 0..4 {
            let idx = l * 4 + e;
            pi_rg_f[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
            let _ = vk_pipe_bind(pi_rg_f[idx], [g_ln2y[l], p_rg[idx].w, cfg_cc], [g_eg[idx]]);
            pi_ru_f[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
            let _ = vk_pipe_bind(pi_ru_f[idx], [g_ln2y[l], p_ru[idx].w, cfg_cc], [g_eu[idx]]);
            pi_rsw_f[idx] = vk_pipe_create(SHADER_DS_SWIGLU_FWD, 2, 1);
            let _ = vk_pipe_bind(pi_rsw_f[idx], [g_eg[idx], g_eu[idx]], [g_eh[idx]]);
            pi_rd_f[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_FWD, SHADER_GEMM_FWD_V4);
            let _ = vk_pipe_bind(pi_rd_f[idx], [g_eh[idx], p_rd[idx].w, cfg_cc], [g_ey[idx]]);
        }
        let b0 = l * 4;
        pi_moe_f[l] = vk_pipe_create(SHADER_V4_MOE_SHARED_FWD, 6, 1);
        let _ = vk_pipe_bind(pi_moe_f[l], [g_sh_ey[l], g_gates[l], g_ey[b0], g_ey[b0 + 1], g_ey[b0 + 2], g_ey[b0 + 3]], [g_moe_y[l]]);
        pi_mhc2_f[l] = vk_pipe_create(SHADER_V4_MHC_MIX_FWD, 4, 1);
        let _ = vk_pipe_bind(pi_mhc2_f[l], [g_S[l * 2 + 1], g_moe_y[l], b_mhc2[l], cfg_bt], [g_S[l * 2 + 2]]);

        // Backward MoE + mHC2 (g_dS_a -> g_dS_b + g_dx)
        pi_mhc2_b[l] = vk_pipe_create(SHADER_V4_MHC_MIX_BWD, 3, 2);
        let _ = vk_pipe_bind(pi_mhc2_b[l], [g_dS_a, b_mhc2[l], cfg_bt], [g_dS_b, g_dx]);
        pi_moe_b[l] = vk_pipe_create(SHADER_DS_MOE_COMBINE_BWD, 6, 5);
        let _ = vk_pipe_bind(pi_moe_b[l], [g_dx, g_gates[l], g_ey[b0], g_ey[b0 + 1], g_ey[b0 + 2], g_ey[b0 + 3]], [g_dy0, g_dy1, g_dy2, g_dy3, g_drlog]);
        pi_rtr_dw[l] = vk_pipe_create(SHADER_DS_MOE_ROUTER_BWD_DW, 3, 1);
        let _ = vk_pipe_bind(pi_rtr_dw[l], [g_ln2y[l], g_drlog, cfg_bt], [p_wr[l].dw]);
        pi_rtr_dx[l] = vk_pipe_create(SHADER_DS_MOE_ROUTER_BWD_DX, 2, 1);
        let _ = vk_pipe_bind(pi_rtr_dx[l], [g_drlog, p_wr[l].w], [g_dx2]);

        // Shared expert backward (writes g_dx2 first!)
        pi_sh_ddx[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_sh_ddx[l], [g_dx, p_sh_d[l].w, cfg_cc], [g_dh_e]);
        pi_sh_ddw[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_sh_ddw[l], [g_sh_eh[l], g_dx, cfg_cc], [g_dw_part]);
        pi_sh_ddwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_sh_ddwr[l], [g_dw_part, cfg_cc], [p_sh_d[l].dw]);
        pi_sh_swb[l] = vk_pipe_create(SHADER_DS_SWIGLU_BWD, 3, 2);
        let _ = vk_pipe_bind(pi_sh_swb[l], [g_dh_e, g_sh_eg[l], g_sh_eu[l]], [g_dg_e, g_du_e]);
        pi_sh_gdx[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_sh_gdx[l], [g_dg_e, p_sh_g[l].w, cfg_cc], [g_dx2]);
        pi_sh_gdw[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_sh_gdw[l], [g_ln2y[l], g_dg_e, cfg_cc], [g_dw_part]);
        pi_sh_gdwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_sh_gdwr[l], [g_dw_part, cfg_cc], [p_sh_g[l].dw]);
        pi_sh_udx[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_sh_udx[l], [g_du_e, p_sh_u[l].w, cfg_cc], [g_dx_tmp]);
        pi_sh_udw[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_sh_udw[l], [g_ln2y[l], g_du_e, cfg_cc], [g_dw_part]);
        pi_sh_udwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_sh_udwr[l], [g_dw_part, cfg_cc], [p_sh_u[l].dw]);

        for e in 0..4 {
            let idx = l * 4 + e;
            pi_rd_dx[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
            let _ = vk_pipe_bind(pi_rd_dx[idx], [g_dy_arr[e], p_rd[idx].w, cfg_cc], [g_dh_e]);
            pi_rd_dw[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
            let _ = vk_pipe_bind(pi_rd_dw[idx], [g_eh[idx], g_dy_arr[e], cfg_cc], [g_dw_part]);
            pi_rd_dwr[idx] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
            let _ = vk_pipe_bind(pi_rd_dwr[idx], [g_dw_part, cfg_cc], [p_rd[idx].dw]);
            pi_rsw_b[idx] = vk_pipe_create(SHADER_DS_SWIGLU_BWD, 3, 2);
            let _ = vk_pipe_bind(pi_rsw_b[idx], [g_dh_e, g_eg[idx], g_eu[idx]], [g_dg_e, g_du_e]);
            pi_rg_dx[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
            let _ = vk_pipe_bind(pi_rg_dx[idx], [g_dg_e, p_rg[idx].w, cfg_cc], [g_dx_tmp]);
            pi_rg_dw[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
            let _ = vk_pipe_bind(pi_rg_dw[idx], [g_ln2y[l], g_dg_e, cfg_cc], [g_dw_part]);
            pi_rg_dwr[idx] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
            let _ = vk_pipe_bind(pi_rg_dwr[idx], [g_dw_part, cfg_cc], [p_rg[idx].dw]);
            pi_ru_dx[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
            let _ = vk_pipe_bind(pi_ru_dx[idx], [g_du_e, p_ru[idx].w, cfg_cc], [g_dx_tmp]);
            pi_ru_dw[idx] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
            let _ = vk_pipe_bind(pi_ru_dw[idx], [g_ln2y[l], g_du_e, cfg_cc], [g_dw_part]);
            pi_ru_dwr[idx] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
            let _ = vk_pipe_bind(pi_ru_dwr[idx], [g_dw_part, cfg_cc], [p_ru[idx].dw]);
        }

        pi_ln2_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln2_dg[l], [g_xin2[l], g_rstd2[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln2_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln2_dgr[l], [g_dg_part, cfg_dg], [p_ln2[l].dw]);
        pi_ln2_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln2_dx[l], [g_xin2[l], p_ln2[l].w, g_rstd2[l], g_dx2, cfg_rms], [g_dx]);

        // Backward Attention + mHC1 (g_dS_b -> g_dS_a + g_dx)
        pi_mhc1_b[l] = vk_pipe_create(SHADER_V4_MHC_MIX_BWD, 3, 2);
        let _ = vk_pipe_bind(pi_mhc1_b[l], [g_dS_b, b_mhc1[l], cfg_bt], [g_dS_a, g_dx]);
        pi_wo_dx[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DX, SHADER_GEMM_BWD_DX_V4);
        let _ = vk_pipe_bind(pi_wo_dx[l], [g_dx, p_wo[l].w, cfg_cc], [g_datt]);
        pi_wo_dw[l] = make_gemm_pipe(SHADER_V4_TC_GEMM_BWD_DW, SHADER_GEMM_BWD_DW_V4);
        let _ = vk_pipe_bind(pi_wo_dw[l], [g_att[l], g_dx, cfg_cc], [g_dw_part]);
        pi_wo_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_wo_dwr[l], [g_dw_part, cfg_cc], [p_wo[l].dw]);
        pi_att_bq[l] = vk_pipe_create(SHADER_ATTN_BWD_Q, 4, 2);
        let _ = vk_pipe_bind(pi_att_bq[l], [g_qkv[l], g_P[l], g_datt, cfg_att], [g_dqkv, g_dS_att]);
        pi_att_bkv[l] = vk_pipe_create(SHADER_ATTN_BWD_KV, 5, 1);
        let _ = vk_pipe_bind(pi_att_bkv[l], [g_qkv[l], g_P[l], g_datt, g_dS_att, cfg_att], [g_dqkv]);
        pi_ln1_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln1_dg[l], [g_xin1[l], g_rstd1[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln1_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln1_dgr[l], [g_dg_part, cfg_dg], [p_ln1[l].dw]);
        pi_ln1_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln1_dx[l], [g_xin1[l], p_ln1[l].w, g_rstd1[l], g_dx2, cfg_rms], [g_dx]);
    }

    // Record reusable training command buffer (25 steps per submit x 40 = 1,000 steps)
    let steps_per_submit: i64 = 25;
    if vk_cmd_begin_reusable() != 0 { print("deepseek_v4_gpu: vk_cmd_begin_reusable failed"); exit(3); }
    for _ in 0..steps_per_submit {
        let _ = vk_cmd_dispatch(pi_step_tick, 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_sample_batch, B / 4, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_emb_f, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_mhc_init, BT, 1, 1); vk_cmd_barrier();

        for l in 0..3 {
            let _ = vk_cmd_dispatch(pi_col1[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln1_f[l], BT, 1, 1); vk_cmd_barrier();
            if l == 0 {
                // Encoder Layer 0: SWA (W=16)
                let _ = vk_cmd_dispatch(pi_enc_qkv_f, (3 * C) / 64, BT / 32, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_enc_swa_f, B * H, T, 1); vk_cmd_barrier();
            } else {
                // Decoder Layers 1 & 2: CSA2 attending to SINGLE Shared Global Latent KV!
                let d = l - 1;
                let _ = vk_cmd_dispatch(pi_dec_wq_f[d], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_dec_wuk_f[d], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_dec_wuv_f[d], C / 64, BT / 32, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_pack[d], BT, 1, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_att_f[d], B * H, T / 16, 1); vk_cmd_barrier();
            }
            let _ = vk_cmd_dispatch(pi_wo_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_mhc1_f[l], BT, 1, 1); vk_cmd_barrier();

            let _ = vk_cmd_dispatch(pi_col2[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln2_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_rtr_f[l], BT, 1, 1);
            let _ = vk_cmd_dispatch(pi_sh_gf[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_sh_uf[l], C / 64, BT / 32, 1);
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_rg_f[idx], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_ru_f[idx], C / 64, BT / 32, 1);
            }
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_sw[l], (BT * C) / 256, 1, 1);
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_rsw_f[idx], (BT * C) / 256, 1, 1);
            }
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_df[l], C / 64, BT / 32, 1);
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_rd_f[idx], C / 64, BT / 32, 1);
            }
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_moe_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_mhc2_f[l], BT, 1, 1); vk_cmd_barrier();

            if l == 0 {
                // Project Single Shared Global Latent KV ONCE at end of Encoder!
                let _ = vk_cmd_dispatch(pi_enc_col, BT, 1, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_glob_kv_f, DC / 64, BT / 32, 1); vk_cmd_barrier();
            }
        }

        // Final head + DSpark Draft Head
        let _ = vk_cmd_dispatch(pi_fin_col, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lnf_f, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_f, V_PAD / 64, BT / 32, 1);
        let _ = vk_cmd_dispatch(pi_draft_f, V_PAD / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ce, BT, 1, 1);
        let _ = vk_cmd_dispatch(pi_draft_ce, BT, 1, 1); vk_cmd_barrier();

        // Backward: LM Head + DSpark Draft Head
        let _ = vk_cmd_dispatch(pi_lmh_dx, C / 64, BT / 32, 1);
        let _ = vk_cmd_dispatch(pi_lmh_dw, V_PAD / 64, C / 32, 16); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_dwr, (C * V_PAD) / 1024, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_drf_dx, C / 64, BT / 32, 1);
        let _ = vk_cmd_dispatch(pi_drf_dw, V_PAD / 64, C / 32, 16); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_drf_dwr, (C * V_PAD) / 1024, 1, 1);
        let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lnf_dg, 16, 1, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dx, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lnf_dgr, 1, 1, 1);
        let _ = vk_cmd_dispatch(pi_dS_init, BT, 1, 1); vk_cmd_barrier();

        // Backward through layers 2 -> 1 (Decoder) -> Global KV -> 0 (Encoder)
        var l: i64 = 2;
        while l >= 0 {
            let _ = vk_cmd_dispatch(pi_mhc2_b[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_moe_b[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_rtr_dw[l], E, 1, 1);

            // Shared expert backward
            let _ = vk_cmd_dispatch(pi_sh_ddx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_sh_ddw[l], C / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_ddwr[l], (C * C) / 1024, 1, 1);
            let _ = vk_cmd_dispatch(pi_sh_swb[l], (BT * C) / 256, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_gdx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_sh_gdw[l], C / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_gdwr[l], (C * C) / 1024, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_udx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_sh_udw[l], C / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_sh_udwr[l], (C * C) / 1024, 1, 1);
            let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1); vk_cmd_barrier();

            // 4 Routed experts backward
            for e in 0..4 {
                let idx = l * 4 + e;
                let _ = vk_cmd_dispatch(pi_rd_dx[idx], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_rd_dw[idx], C / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_rd_dwr[idx], (C * C) / 1024, 1, 1);
                let _ = vk_cmd_dispatch(pi_rsw_b[idx], (BT * C) / 256, 1, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_rg_dx[idx], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_rg_dw[idx], C / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_rg_dwr[idx], (C * C) / 1024, 1, 1);
                let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_ru_dx[idx], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_ru_dw[idx], C / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_ru_dwr[idx], (C * C) / 1024, 1, 1);
                let _ = vk_cmd_dispatch(pi_add_dx2, (BT * C) / 256, 1, 1); vk_cmd_barrier();
            }
            let _ = vk_cmd_dispatch(pi_rtr_dx[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln2_dg[l], 16, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln2_dx[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln2_dgr[l], 1, 1, 1);
            let _ = vk_cmd_dispatch(pi_mhc_add_b, BT, 1, 1); vk_cmd_barrier();

            // Attention backward + mHC1
            let _ = vk_cmd_dispatch(pi_mhc1_b[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wo_dx[l], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_wo_dw[l], C / 64, C / 32, 16); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_wo_dwr[l], (C * C) / 1024, 1, 1);
            let _ = vk_cmd_dispatch(pi_att_bq[l], B * H, T / 16, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_att_bkv[l], B * H, T / 16, 1); vk_cmd_barrier();

            if l == 0 {
                let _ = vk_cmd_dispatch(pi_enc_qkv_dx, C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_enc_qkv_dw, (3 * C) / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_enc_qkv_dwr, (C * 3 * C) / 1024, 1, 1);
            } else {
                let d = l - 1;
                let _ = vk_cmd_dispatch(pi_unpack_dqkv, BT, 1, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_wuk_dx[d], DC / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_dec_wuk_dw[d], C / 64, DC / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_wuk_dwr[d], (DC * C) / 1024, 1, 1); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_wuv_dx[d], DC / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_dec_wuv_dw[d], C / 64, DC / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_wuv_dwr[d], (DC * C) / 1024, 1, 1);
                if d == 1 {
                    let _ = vk_cmd_dispatch(pi_set_dckv, (BT * DC) / 256, 1, 1);
                } else {
                    let _ = vk_cmd_dispatch(pi_add_dckv_k, (BT * DC) / 256, 1, 1); vk_cmd_barrier();
                    let _ = vk_cmd_dispatch(pi_add_dckv_v, (BT * DC) / 256, 1, 1);
                }
                vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_wq_dx[d], C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_dec_wq_dw[d], C / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_dec_wq_dwr[d], (C * C) / 1024, 1, 1);
            }
            let _ = vk_cmd_dispatch(pi_ln1_dg[l], 16, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln1_dx[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln1_dgr[l], 1, 1, 1);
            let _ = vk_cmd_dispatch(pi_mhc_add_a, BT, 1, 1); vk_cmd_barrier();

            if l == 1 {
                // Backprop accumulated dC_global from BOTH Decoder layers into Encoder Layer 0!
                let _ = vk_cmd_dispatch(pi_glob_kv_dx, C / 64, BT / 32, 1);
                let _ = vk_cmd_dispatch(pi_glob_kv_dw, DC / 64, C / 32, 16); vk_cmd_barrier();
                let _ = vk_cmd_dispatch(pi_glob_kv_dwr, (C * DC) / 1024, 1, 1);
                let _ = vk_cmd_dispatch(pi_mhc_add_enc, BT, 1, 1); vk_cmd_barrier();
            }
            l -= 1;
        }

        // Embedding + Engram backward
        let _ = vk_cmd_dispatch(pi_mhc_sum4, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_eng_bwd_t, 512, 1, 1);
        let _ = vk_cmd_dispatch(pi_eng_bwd_g, 1, 1, 1);
        let _ = vk_cmd_dispatch(pi_wte_b, 16, 1, 1);
        let _ = vk_cmd_dispatch(pi_wpe_b, T, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_wte_br, (V * C) / 1024 + 1, 1, 1); vk_cmd_barrier();

        for p in all_params {
            let _ = vk_cmd_dispatch(p.pipe, (p.n + 255) / 256, 1, 1);
        }
        vk_cmd_barrier();
    }
    if vk_cmd_end() != 0 { print("deepseek_v4_gpu: vk_cmd_end failed"); exit(3); }

    // Train 1,000 steps (40 submits x 25 steps)
    var loss_buf: f32[>..] = []; loss_buf.resize(BT, 0.0);
    var gpu_ns: f64 = 0.0;
    var first_loss: f64 = 0.0;
    var final_loss: f64 = 0.0;
    let n_submits = n_steps / steps_per_submit;

    let t0 = clock_ns();
    for s in 0..n_submits {
        let dt = vk_cmd_resubmit_timed();
        if dt < 0.0 { print("deepseek_v4_gpu: train submit failed"); exit(3); }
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
    // Post-Training Group-32 INT4 Quantization of All Linear + MoE Weights
    // -----------------------------------------------------------------------
    var sq_err: f64 = 0.0; var sq_ref: f64 = 0.0;
    var tmp_q4: u32[>..] = []; var tmp_sc: f32[>..] = [];

    quantize_matrix_q4(p_wdkv_glob.w, C, DC, tmp_q4, tmp_sc, sq_err, sq_ref);
    let b_dkv_q4 = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_dkv_q4, tmp_q4);
    let b_dkv_sc = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_dkv_sc, tmp_sc);

    var b_dec_wq_q4: i64[2] = [0; 2]; var b_dec_wq_sc: i64[2] = [0; 2];
    for d in 0..2 {
        quantize_matrix_q4(p_dec_wq[d].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        b_dec_wq_q4[d] = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_dec_wq_q4[d], tmp_q4);
        b_dec_wq_sc[d] = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_dec_wq_sc[d], tmp_sc);
    }

    var b_wo_q4: i64[3] = [0; 3]; var b_wo_sc: i64[3] = [0; 3];
    var b_wg_q4: i64[3] = [0; 3]; var b_wg_sc: i64[3] = [0; 3];
    var b_wu_q4: i64[3] = [0; 3]; var b_wu_sc: i64[3] = [0; 3];
    var b_wd_q4: i64[3] = [0; 3]; var b_wd_sc: i64[3] = [0; 3];

    for l in 0..3 {
        quantize_matrix_q4(p_wo[l].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        b_wo_q4[l] = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_wo_q4[l], tmp_q4);
        b_wo_sc[l] = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_wo_sc[l], tmp_sc);

        // Stack 4 routed experts (0..3) + 1 shared expert (4) in INT4!
        var qg: u32[>..] = []; var sg: f32[>..] = [];
        var qu: u32[>..] = []; var su: f32[>..] = [];
        var qd: u32[>..] = []; var sd: f32[>..] = [];
        for e in 0..4 {
            let idx = l * 4 + e;
            quantize_matrix_q4(p_rg[idx].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
            for v in tmp_q4 { qg.push(v); } for v in tmp_sc { sg.push(v); }
            quantize_matrix_q4(p_ru[idx].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
            for v in tmp_q4 { qu.push(v); } for v in tmp_sc { su.push(v); }
            quantize_matrix_q4(p_rd[idx].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
            for v in tmp_q4 { qd.push(v); } for v in tmp_sc { sd.push(v); }
        }
        quantize_matrix_q4(p_sh_g[l].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        for v in tmp_q4 { qg.push(v); } for v in tmp_sc { sg.push(v); }
        quantize_matrix_q4(p_sh_u[l].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        for v in tmp_q4 { qu.push(v); } for v in tmp_sc { su.push(v); }
        quantize_matrix_q4(p_sh_d[l].w, C, C, tmp_q4, tmp_sc, sq_err, sq_ref);
        for v in tmp_q4 { qd.push(v); } for v in tmp_sc { sd.push(v); }

        b_wg_q4[l] = vk_buf_create(qg.len * 4); let _ = vk_upload_u32(b_wg_q4[l], qg);
        b_wg_sc[l] = vk_buf_create(sg.len * 4); let _ = vk_upload_f32(b_wg_sc[l], sg);
        b_wu_q4[l] = vk_buf_create(qu.len * 4); let _ = vk_upload_u32(b_wu_q4[l], qu);
        b_wu_sc[l] = vk_buf_create(su.len * 4); let _ = vk_upload_f32(b_wu_sc[l], su);
        b_wd_q4[l] = vk_buf_create(qd.len * 4); let _ = vk_upload_u32(b_wd_q4[l], qd);
        b_wd_sc[l] = vk_buf_create(sd.len * 4); let _ = vk_upload_f32(b_wd_sc[l], sd);
    }
    quantize_matrix_q4(p_lmh.w, C, V_PAD, tmp_q4, tmp_sc, sq_err, sq_ref);
    let b_lmh_q4 = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_lmh_q4, tmp_q4);
    let b_lmh_sc = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_lmh_sc, tmp_sc);
    quantize_matrix_q4(p_draft.w, C, V_PAD, tmp_q4, tmp_sc, sq_err, sq_ref);
    let b_drf_q4 = vk_buf_create(tmp_q4.len * 4); let _ = vk_upload_u32(b_drf_q4, tmp_q4);
    let b_drf_sc = vk_buf_create(tmp_sc.len * 4); let _ = vk_upload_f32(b_drf_sc, tmp_sc);
    let quant_rel_err = sqrt(sq_err / sq_ref);

    // -----------------------------------------------------------------------
    // Single-Token B=1 Decode: 4-Bit Weights + 4-Bit Shared Global KV + DSpark!
    // -----------------------------------------------------------------------
    // Decode scratch buffers sized for B_spec = 2 (supports both 1-token & parallel 2-token DSpark!)
    let d_Sa = vk_buf_create(2 * 4 * C * 4);
    let d_Sb = vk_buf_create(2 * 4 * C * 4);
    let d_x  = vk_buf_create(2 * C * 4);
    let d_h  = vk_buf_create(2 * C * 4);
    let d_qkv_enc = vk_buf_create(2 * 3 * C * 4);
    let d_q  = vk_buf_create(2 * C * 4);
    let d_ckv = vk_buf_create(2 * DC * 4);
    let d_att = vk_buf_create(2 * C * 4);
    let d_y  = vk_buf_create(2 * C * 4);
    let d_k_swa = vk_buf_create(256 * C * 4);
    let d_v_swa = vk_buf_create(256 * C * 4);
    // SINGLE Shared 4-bit Global Latent KV Cache (256-slot sliding window, 48 B/tok!)
    let d_kv4_q = vk_buf_create(256 * 8 * 4);
    let d_kv4_s = vk_buf_create(256 * 4 * 4);
    let d_logits = vk_buf_create_host(2 * V_PAD * 4);
    let d_dlogits = vk_buf_create_host(2 * V_PAD * 4);

    let dc_emb = vk_buf_create_host(28);
    let dc_bt1 = vk_buf_create_host(16); let _ = vk_upload_u32(dc_bt1, [1, 0, 0, 0]);
    let dc_swa = vk_buf_create_host(28);
    let dc_kvw = vk_buf_create_host(8);
    let dc_csa = vk_buf_create_host(16);
    let dc_cc0 = vk_buf_create_host(12); let _ = vk_upload_u32(dc_cc0, [C as u32, C as u32, 0]);
    let dc_cd0 = vk_buf_create_host(12); let _ = vk_upload_u32(dc_cd0, [C as u32, DC as u32, 0]);
    // Split p_enc_qkv [128, 384] -> 3 separate [128, 128] FP32 buffers for v4_dec_gemv_fp32
    var qkv_host: f32[>..] = []; qkv_host.resize(C * 3 * C, 0.0);
    let _ = vk_download_f32(p_enc_qkv.w, qkv_host);
    var wq0_h: f32[>..] = []; wq0_h.resize(C * C, 0.0);
    var wk0_h: f32[>..] = []; wk0_h.resize(C * C, 0.0);
    var wv0_h: f32[>..] = []; wv0_h.resize(C * C, 0.0);
    for k in 0..C {
        for n in 0..C {
            wq0_h[k * C + n] = qkv_host[k * 3 * C + n];
            wk0_h[k * C + n] = qkv_host[k * 3 * C + C + n];
            wv0_h[k * C + n] = qkv_host[k * 3 * C + 2 * C + n];
        }
    }
    let b_wq0 = vk_buf_create(C * C * 4); let _ = vk_upload_f32(b_wq0, wq0_h);
    let b_wk0 = vk_buf_create(C * C * 4); let _ = vk_upload_f32(b_wk0, wk0_h);
    let b_wv0 = vk_buf_create(C * C * 4); let _ = vk_upload_f32(b_wv0, wv0_h);
    let d_k0 = vk_buf_create(2 * C * 4);
    let d_v0 = vk_buf_create(2 * C * 4);

    let pd_emb = vk_pipe_create(SHADER_V4_DEC_ENGRAM_EMB, 5, 1);
    let _ = vk_pipe_bind(pd_emb, [p_wte.w, p_wpe.w, p_engram.w, p_g_eng.w, dc_emb], [d_Sa]);
    let pd_col_a = vk_pipe_create(SHADER_V4_MHC_COLLAPSE, 2, 1);
    let _ = vk_pipe_bind(pd_col_a, [d_Sa, dc_bt1], [d_x]);
    let pd_col_b = vk_pipe_create(SHADER_V4_MHC_COLLAPSE, 2, 1);
    let _ = vk_pipe_bind(pd_col_b, [d_Sb, dc_bt1], [d_x]);
    let pd_enc_q = vk_pipe_create(SHADER_V4_DEC_GEMV_FP32, 3, 1);
    let _ = vk_pipe_bind(pd_enc_q, [d_h, b_wq0, dc_cc0], [d_q]);
    let pd_enc_k = vk_pipe_create(SHADER_V4_DEC_GEMV_FP32, 3, 1);
    let _ = vk_pipe_bind(pd_enc_k, [d_h, b_wk0, dc_cc0], [d_k0]);
    let pd_enc_v = vk_pipe_create(SHADER_V4_DEC_GEMV_FP32, 3, 1);
    let _ = vk_pipe_bind(pd_enc_v, [d_h, b_wv0, dc_cc0], [d_v0]);
    let pd_pack0 = vk_pipe_create(SHADER_V4_DEC_PACK_QKV, 3, 1);
    let _ = vk_pipe_bind(pd_pack0, [d_q, d_k0, d_v0], [d_qkv_enc]);
    let pd_swa = vk_pipe_create(SHADER_V4_DEC_SWA_ATTN, 2, 3);
    let _ = vk_pipe_bind(pd_swa, [d_qkv_enc, dc_swa], [d_k_swa, d_v_swa, d_att]);
    let pd_dkv = vk_pipe_create(SHADER_V4_DEC_GEMV_Q4, 4, 1);
    let _ = vk_pipe_bind(pd_dkv, [d_x, b_dkv_q4, b_dkv_sc, dc_cd0], [d_ckv]);
    let pd_kv4w = vk_pipe_create(SHADER_V4_DEC_KV4_WRITE, 2, 2);
    let _ = vk_pipe_bind(pd_kv4w, [d_ckv, dc_kvw], [d_kv4_q, d_kv4_s]);

    var pd_ln1: i64[3] = [0; 3]; var pd_ln2: i64[3] = [0; 3];
    var pd_wo: i64[3] = [0; 3];  var pd_moe: i64[3] = [0; 3];
    var pd_mhc1: i64[3] = [0; 3]; var pd_mhc2: i64[3] = [0; 3];
    var pd_dec_q: i64[2] = [0; 2]; var pd_csa: i64[2] = [0; 2];
    for l in 0..3 {
        pd_ln1[l] = vk_pipe_create(SHADER_V4_DEC_RMSNORM, 2, 1);
        let _ = vk_pipe_bind(pd_ln1[l], [d_x, p_ln1[l].w], [d_h]);
        pd_wo[l] = vk_pipe_create(SHADER_V4_DEC_GEMV_Q4, 4, 1);
        let _ = vk_pipe_bind(pd_wo[l], [d_att, b_wo_q4[l], b_wo_sc[l], dc_cc0], [d_y]);
        pd_mhc1[l] = vk_pipe_create(SHADER_V4_MHC_MIX_FWD, 4, 1);
        let _ = vk_pipe_bind(pd_mhc1[l], [d_Sa, d_y, b_mhc1[l], dc_bt1], [d_Sb]);

        pd_ln2[l] = vk_pipe_create(SHADER_V4_DEC_RMSNORM, 2, 1);
        let _ = vk_pipe_bind(pd_ln2[l], [d_x, p_ln2[l].w], [d_h]);
        pd_moe[l] = vk_pipe_create(SHADER_V4_DEC_MOE_Q4, 8, 1);
        let _ = vk_pipe_bind(pd_moe[l], [d_h, p_wr[l].w, b_wg_q4[l], b_wg_sc[l], b_wu_q4[l], b_wu_sc[l], b_wd_q4[l], b_wd_sc[l]], [d_y]);
        pd_mhc2[l] = vk_pipe_create(SHADER_V4_MHC_MIX_FWD, 4, 1);
        let _ = vk_pipe_bind(pd_mhc2[l], [d_Sb, d_y, b_mhc2[l], dc_bt1], [d_Sa]);
    }
    for d in 0..2 {
        pd_dec_q[d] = vk_pipe_create(SHADER_V4_DEC_GEMV_Q4, 4, 1);
        let _ = vk_pipe_bind(pd_dec_q[d], [d_h, b_dec_wq_q4[d], b_dec_wq_sc[d], dc_cc0], [d_q]);
        pd_csa[d] = vk_pipe_create(SHADER_V4_DEC_CSA2_KV4_ATTN, 6, 1);
        let _ = vk_pipe_bind(pd_csa[d], [d_q, d_kv4_q, d_kv4_s, p_dec_wuk[d].w, p_dec_wuv[d].w, dc_csa], [d_att]);
    }
    let pd_lnf = vk_pipe_create(SHADER_V4_DEC_RMSNORM, 2, 1);
    let _ = vk_pipe_bind(pd_lnf, [d_x, p_lnf.w], [d_h]);
    let pd_lmh = vk_pipe_create(SHADER_V4_DEC_GEMV_Q4, 4, 1);
    let _ = vk_pipe_bind(pd_lmh, [d_h, b_lmh_q4, b_lmh_sc, dc_cc0], [d_logits]);
    let pd_drf = vk_pipe_create(SHADER_V4_DEC_GEMV_Q4, 4, 1);
    let _ = vk_pipe_bind(pd_drf, [d_h, b_drf_q4, b_drf_sc, dc_cc0], [d_dlogits]);

    // Record reusable 1-token V4.1-Flash INT4+4-bit-KV+DSpark decode command buffer
    if vk_cmd_begin_reusable() != 0 { print("deepseek_v4_gpu: decode cmd begin failed"); exit(4); }
    let _ = vk_cmd_dispatch(pd_emb, 1, 1, 1); vk_cmd_barrier();
    for l in 0..3 {
        let _ = vk_cmd_dispatch(pd_col_a, 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_ln1[l], 1, 1, 1); vk_cmd_barrier();
        if l == 0 {
            let _ = vk_cmd_dispatch(pd_enc_q, 1, 1, 1);
            let _ = vk_cmd_dispatch(pd_enc_k, 1, 1, 1);
            let _ = vk_cmd_dispatch(pd_enc_v, 1, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_pack0, 1, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_swa, 1, 1, 1); vk_cmd_barrier();
        } else {
            let d = l - 1;
            let _ = vk_cmd_dispatch(pd_dec_q[d], 1, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_csa[d], 1, 1, 1); vk_cmd_barrier();
        }
        let _ = vk_cmd_dispatch(pd_wo[l], 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_mhc1[l], 1, 1, 1); vk_cmd_barrier();

        let _ = vk_cmd_dispatch(pd_col_b, 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_ln2[l], 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_moe[l], 1, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_mhc2[l], 1, 1, 1); vk_cmd_barrier();

        if l == 0 {
            // Project & quantize 4-bit Shared Global Latent KV ONCE after Encoder!
            let _ = vk_cmd_dispatch(pd_col_a, 1, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_dkv, 1, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_kv4w, 1, 1, 1); vk_cmd_barrier();
        }
    }
    let _ = vk_cmd_dispatch(pd_col_a, 1, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pd_lnf, 1, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pd_lmh, 1, 1, 1);
    let _ = vk_cmd_dispatch(pd_drf, 1, 1, 1);
    if vk_cmd_end() != 0 { print("deepseek_v4_gpu: decode cmd end failed"); exit(4); }

    let prompt_bytes: u8[7] = [82, 79, 77, 69, 79, 58, 10]; // "ROMEO:\n"
    let n_gen: i64 = 160;
    var logits_out: f32[>..] = []; logits_out.resize(2 * V_PAD, 0.0);
    var dlogits_out: f32[>..] = []; dlogits_out.resize(2 * V_PAD, 0.0);

    var ctx: u32[>..] = [];
    for ch in prompt_bytes { ctx.push(stoi[ch]); }

    // Prefill prompt into SWA + 4-bit Shared Global KV Cache (1-token mode)
    for p in 0..(ctx.len - 1) {
        let prev_t: u32 = if p > 0 { ctx[p - 1] } else { 0 };
        let _ = vk_upload_u32(dc_emb, [ctx[p], prev_t, p as u32, 0, 0, 0, 1]);
        let _ = vk_upload_u32(dc_swa, [1 as u32, (p + 1) as u32, 0, p as u32, 0, 0, 0]);
        let _ = vk_upload_u32(dc_kvw, [p as u32, 0]);
        let _ = vk_upload_u32(dc_csa, [(p + 1) as u32, 0, 0, 0]);
        let _ = vk_cmd_resubmit_timed();
    }

    // 1. Standard 1-Token Greedy Decode (160 tokens) — establishes exact reference sequence + baseline tok/s
    var draft_hits: i64 = 0;
    var prev_draft: u32 = 999;
    let tg0 = clock_ns();
    for step in 0..n_gen {
        let total_pos = (prompt_bytes.len - 1) + step;
        let pos_emb = if total_pos < T { total_pos } else { T - 1 };
        let swa_base = if total_pos + 1 > 16 { (total_pos + 1) - 16 } else { 0 };
        let swa_len = (total_pos + 1) - swa_base;
        let kv_base = if total_pos + 1 > T { (total_pos + 1) - T } else { 0 };
        let kv_len = (total_pos + 1) - kv_base;
        let last_tok = ctx[ctx.len - 1];
        let prev_tok = ctx[ctx.len - 2];

        let _ = vk_upload_u32(dc_emb, [last_tok, prev_tok, pos_emb as u32, 0, 0, 0, 1]);
        let _ = vk_upload_u32(dc_swa, [1 as u32, swa_len as u32, swa_base as u32, total_pos as u32, 0, 0, 0]);
        let _ = vk_upload_u32(dc_kvw, [total_pos as u32, 0]);
        let _ = vk_upload_u32(dc_csa, [kv_len as u32, kv_base as u32, 0, 0]);
        let _ = vk_cmd_resubmit_timed();
        let _ = vk_download_f32(d_logits, logits_out);
        let _ = vk_download_f32(d_dlogits, dlogits_out);

        var mx: f32 = logits_out[0];
        var best_main: u32 = 0;
        for v in 1..V {
            if logits_out[v] > mx { mx = logits_out[v]; best_main = v as u32; }
        }
        if step > 0 && best_main == prev_draft { draft_hits += 1; }

        var dmx: f32 = dlogits_out[0];
        var best_draft: u32 = 0;
        for v in 1..V {
            if dlogits_out[v] > dmx { dmx = dlogits_out[v]; best_draft = v as u32; }
        }
        prev_draft = best_draft;
        ctx.push(best_main);
    }
    let gen_ms = (clock_ns() - tg0) / 1000000.0;
    let gen_tok_s = n_gen / (gen_ms / 1000.0);
    let draft_acc = (100.0 * draft_hits) / (n_gen - 1);

    // 2. True Parallel 2-Token DSpark Speculative Verification (100% lossless exact greedy match!)
    //    Re-prefill prompt using the still-active 1-token command buffer (tokens 0..6 -> gets first (tok, draft))
    var spec_ctx: u32[>..] = [];
    for ch in prompt_bytes { spec_ctx.push(stoi[ch]); }
    for p in 0..(prompt_bytes.len - 1) {
        let prev_t: u32 = if p > 0 { spec_ctx[p - 1] } else { 0 };
        let _ = vk_upload_u32(dc_emb, [spec_ctx[p], prev_t, p as u32, 0, 0, 0, 1]);
        let _ = vk_upload_u32(dc_swa, [1 as u32, (p + 1) as u32, 0, p as u32, 0, 0, 0]);
        let _ = vk_upload_u32(dc_kvw, [p as u32, 0]);
        let _ = vk_upload_u32(dc_csa, [(p + 1) as u32, 0, 0, 0]);
        let _ = vk_cmd_resubmit_timed();
    }
    // Step 0 (1-token) to bootstrap first (tok_1, draft_2) pair — timed as part of 160-tok speculative total!
    let t_s0_start = clock_ns();
    let p0 = prompt_bytes.len - 1;
    let _ = vk_upload_u32(dc_emb, [spec_ctx[p0], spec_ctx[p0 - 1], p0 as u32, 0, 0, 0, 1]);
    let _ = vk_upload_u32(dc_swa, [1 as u32, (p0 + 1) as u32, 0, p0 as u32, 0, 0, 0]);
    let _ = vk_upload_u32(dc_kvw, [p0 as u32, 0]);
    let _ = vk_upload_u32(dc_csa, [(p0 + 1) as u32, 0, 0, 0]);
    let _ = vk_cmd_resubmit_timed();
    let _ = vk_download_f32(d_logits, logits_out);
    let _ = vk_download_f32(d_dlogits, dlogits_out);

    var cur_t1: u32 = 0; var mx0: f32 = logits_out[0];
    for v in 1..V { if logits_out[v] > mx0 { mx0 = logits_out[v]; cur_t1 = v as u32; } }
    var cur_d2: u32 = 0; var dmx0: f32 = dlogits_out[0];
    for v in 1..V { if dlogits_out[v] > dmx0 { dmx0 = dlogits_out[v]; cur_d2 = v as u32; } }
    spec_ctx.push(cur_t1);
    let step0_ns = clock_ns() - t_s0_start;

    // Record reusable B_spec = 2 parallel verification command buffer (same pipelines, gy = 2!)
    let _ = vk_upload_u32(dc_bt1, [2, 0, 0, 0]);
    if vk_cmd_begin_reusable() != 0 { print("deepseek_v4_gpu: spec2 cmd begin failed"); exit(5); }
    let _ = vk_cmd_dispatch(pd_emb, 1, 2, 1); vk_cmd_barrier();
    for l in 0..3 {
        let _ = vk_cmd_dispatch(pd_col_a, 2, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_ln1[l], 1, 2, 1); vk_cmd_barrier();
        if l == 0 {
            let _ = vk_cmd_dispatch(pd_enc_q, 1, 2, 1);
            let _ = vk_cmd_dispatch(pd_enc_k, 1, 2, 1);
            let _ = vk_cmd_dispatch(pd_enc_v, 1, 2, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_pack0, 1, 2, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_swa, 1, 1, 1); vk_cmd_barrier();
        } else {
            let d = l - 1;
            let _ = vk_cmd_dispatch(pd_dec_q[d], 1, 2, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_csa[d], 1, 2, 1); vk_cmd_barrier();
        }
        let _ = vk_cmd_dispatch(pd_wo[l], 1, 2, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_mhc1[l], 2, 1, 1); vk_cmd_barrier();

        let _ = vk_cmd_dispatch(pd_col_b, 2, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_ln2[l], 1, 2, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_moe[l], 1, 2, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pd_mhc2[l], 2, 1, 1); vk_cmd_barrier();

        if l == 0 {
            let _ = vk_cmd_dispatch(pd_col_a, 2, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_dkv, 1, 2, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pd_kv4w, 1, 2, 1); vk_cmd_barrier();
        }
    }
    let _ = vk_cmd_dispatch(pd_col_a, 2, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pd_lnf, 1, 2, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pd_lmh, 1, 2, 1);
    let _ = vk_cmd_dispatch(pd_drf, 1, 2, 1);
    if vk_cmd_end() != 0 { print("deepseek_v4_gpu: spec2 cmd end failed"); exit(5); }

    var spec_emitted: i64 = 1;
    var spec_submits: i64 = 1;
    var spec_accepts: i64 = 0;
    let ts0 = clock_ns();
    while spec_emitted < n_gen {
        let pos0 = (prompt_bytes.len - 1) + spec_emitted;
        let pos1 = pos0 + 1;
        let pe0 = if pos0 < T { pos0 } else { T - 1 };
        let pe1 = if pos1 < T { pos1 } else { T - 1 };
        let sb0 = if pos0 + 1 > 16 { (pos0 + 1) - 16 } else { 0 };
        let sw0 = (pos0 + 1) - sb0;
        let sb1 = if pos1 + 1 > 16 { (pos1 + 1) - 16 } else { 0 };
        let sw1 = (pos1 + 1) - sb1;
        let kb0 = if pos0 + 1 > T { (pos0 + 1) - T } else { 0 };
        let kl0 = (pos0 + 1) - kb0;
        let kb1 = if pos1 + 1 > T { (pos1 + 1) - T } else { 0 };
        let kl1 = (pos1 + 1) - kb1;

        let t0 = spec_ctx[spec_ctx.len - 1];
        let p_t0 = spec_ctx[spec_ctx.len - 2];

        let _ = vk_upload_u32(dc_emb, [t0, p_t0, pe0 as u32, cur_d2, t0, pe1 as u32, 2]);
        let _ = vk_upload_u32(dc_swa, [2 as u32, sw0 as u32, sb0 as u32, pos0 as u32, sw1 as u32, sb1 as u32, pos1 as u32]);
        let _ = vk_upload_u32(dc_kvw, [pos0 as u32, pos1 as u32]);
        let _ = vk_upload_u32(dc_csa, [kl0 as u32, kb0 as u32, kl1 as u32, kb1 as u32]);
        let _ = vk_cmd_resubmit_timed();
        spec_submits += 1;

        let _ = vk_download_f32(d_logits, logits_out);
        let _ = vk_download_f32(d_dlogits, dlogits_out);

        var v0_best: u32 = 0; var m0: f32 = logits_out[0];
        for v in 1..V { if logits_out[v] > m0 { m0 = logits_out[v]; v0_best = v as u32; } }

        if v0_best == cur_d2 {
            // ACCEPT BOTH TOKENS (cur_d2 + bonus v1_best from slot 1)!
            spec_accepts += 1;
            spec_ctx.push(cur_d2);
            spec_emitted += 1;
            if spec_emitted < n_gen {
                var v1_best: u32 = 0; var m1: f32 = logits_out[V_PAD];
                for v in 1..V { if logits_out[V_PAD + v] > m1 { m1 = logits_out[V_PAD + v]; v1_best = v as u32; } }
                var d1_best: u32 = 0; var dm1: f32 = dlogits_out[V_PAD];
                for v in 1..V { if dlogits_out[V_PAD + v] > dm1 { dm1 = dlogits_out[V_PAD + v]; d1_best = v as u32; } }
                spec_ctx.push(v1_best);
                spec_emitted += 1;
                cur_d2 = d1_best;
            }
        } else {
            // REJECT draft: emit verified v0_best (+1 token, 100% lossless!)
            var d0_best: u32 = 0; var dm0: f32 = dlogits_out[0];
            for v in 1..V { if dlogits_out[v] > dm0 { dm0 = dlogits_out[v]; d0_best = v as u32; } }
            spec_ctx.push(v0_best);
            spec_emitted += 1;
            cur_d2 = d0_best;
        }
    }
    let spec_ms = (step0_ns + (clock_ns() - ts0)) / 1000000.0;
    let spec_tok_s = n_gen / (spec_ms / 1000.0);
    let spec_accept_pct = (100.0 * spec_accepts) / (spec_submits - 1);
    var exact_matches: i64 = 0;
    for i in 0..n_gen {
        if ctx[prompt_bytes.len + i] == spec_ctx[prompt_bytes.len + i] { exact_matches += 1; }
    }

    var sample: u8[>..] = [];
    for tok in spec_ctx { sample.push(itos[tok]); }

    var msg: u8[>..] = [];
    format(msg, "Goose-Torch GPU Mini-DeepSeek-V4.1-Flash ok | params=", total_params);
    format(msg, " (1 Enc SWA + 2 Dec CSA2 4-bit Global KV + 4-stream mHC + Engram + Shared/Top-2 MoE + DSpark + TC) | ");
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
    format(imsg, "  B=1 4-Bit Decode (", n_gen, " tok): 1-tok=");
    format_flt(imsg, gen_ms, 2);
    format(imsg, " ms (");
    format_flt(imsg, gen_tok_s, 0);
    format(imsg, " tok/s) | DSpark 2-tok Parallel Speculative=");
    format_flt(imsg, spec_ms, 2);
    format(imsg, " ms (");
    format_flt(imsg, spec_tok_s, 0);
    format(imsg, " tok/s, ");
    format_flt(imsg, gen_ms / spec_ms, 2);
    format(imsg, "x speedup, accept=");
    format_flt(imsg, spec_accept_pct, 1);
    format(imsg, "%, submits=");
    format(imsg, spec_submits, ", exact=");
    format(imsg, exact_matches, "/", n_gen, ")");
    print(imsg);

    print("--- Mini-DeepSeek-V4.1-Flash sample ---");
    print(sample);

    vk_shutdown();
}
