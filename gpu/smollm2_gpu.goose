// Pure-Goose Pretrained Open-Weights LLM Inference on Vulkan 1.4!
//
// Loads real pretrained HuggingFace weights (`HuggingFaceTB/SmolLM2-135M-Instruct`,
// `model.safetensors` BF16 + `tokenizer.json`, 30 layers, C=576, H=9, KV_H=3 3:1 GQA,
// d_h=64, H_ff=1536 SwiGLU, V=49152 tied embeddings, NeoX RoPE theta=100000) directly
// in pure Goose (zero Python, zero CUDA, zero C++, zero hand-written GLSL).
//
// Quantizes all 135M weights to Group-32 INT4 (84.2 MB weights + 23.6 MB KV cache) and executes all
// 30 transformer layers + final RMSNorm + 49152-way LM head + on-device argmax in
// ONE single reusable Vulkan 1.4 command buffer via `goose-antt compile-gpu` shaders.

import std;
import os;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import smollm2_shaders;

fn build_bf16_lut(lut: f32[>..]&) {
    var exp_tbl: f32[256] = [0.0; 256];
    exp_tbl[0] = 0.0;
    for e in 1..255 {
        exp_tbl[e] = pow(2.0, ((e - 127) as f64)) as f32;
    }
    exp_tbl[255] = 0.0;
    lut.resize(65536, 0.0);
    for u in 0..65536 {
        let sign = (u >> 15) & 1;
        let exp_u = (u >> 7) & 255;
        let mant = u & 127;
        var v: f32 = (1.0 + mant * (1.0 / 128.0)) * exp_tbl[exp_u];
        if sign != 0 { v = -v; }
        lut[u] = v;
    }
}

fn parse_u64_le(raw: const u8[:], off: i64) -> i64 {
    var v: i64 = 0;
    for i in 0..8 {
        v = v | ((raw[off + i] as i64) << (i * 8));
    }
    return v;
}

fn bytes_match(raw: const u8[:], pos: i64, pat: const u8[:]) -> bool {
    if pos + pat.len > raw.len { return false; }
    for i in 0..pat.len {
        if raw[pos + i] != pat[i] { return false; }
    }
    return true;
}

// Find byte offset of tensor `name` inside safetensors raw file.
fn find_tensor_off(raw: const u8[:], hlen: i64, name: const u8[:]) -> i64 {
    let hdr_end = 8 + hlen;
    var p: i64 = 8;
    while p < hdr_end - name.len - 2 {
        if raw[p] == 34 && bytes_match(raw, p + 1, name) && raw[p + 1 + name.len] == 34 {
            // Found "<name>", now find "data_offsets":[
            var q: i64 = p + 2 + name.len;
            let key = "data_offsets";
            while q < hdr_end - 16 {
                if bytes_match(raw, q, key) {
                    q = q + key.len;
                    while q < hdr_end && raw[q] != 91 { q = q + 1; } // '['
                    q = q + 1;
                    while q < hdr_end && (raw[q] == 32 || raw[q] == 9) { q = q + 1; }
                    var start_off: i64 = 0;
                    while q < hdr_end && raw[q] >= 48 && raw[q] <= 57 {
                        start_off = start_off * 10 + (raw[q] - 48);
                        q = q + 1;
                    }
                    return 8 + hlen + start_off;
                }
                q = q + 1;
            }
        }
        p = p + 1;
    }
    return -1;
}

fn make_layer_name(layer: i64, suffix: const u8[:], out: u8[>..]&) {
    out.resize(0, 0);
    let prefix = "model.layers.";
    for i in 0..prefix.len { out.push(prefix[i]); }
    if layer >= 10 {
        out.push((48 + (layer / 10)) as u8);
        out.push((48 + (layer % 10)) as u8);
    } else {
        out.push((48 + layer) as u8);
    }
    out.push(46); // '.'
    for i in 0..suffix.len { out.push(suffix[i]); }
}

fn decode_bf16_vec(raw: const u8[:], byte_off: i64, n: i64, lut: const f32[:], out: f32[:], dst_off: i64) {
    for i in 0..n {
        let lo = raw[byte_off + i * 2] as i64;
        let hi = raw[byte_off + i * 2 + 1] as i64;
        out[dst_off + i] = lut[(hi << 8) | lo];
    }
}

// Quantize [n_rows, k_dim] BF16 matrix into Group-32 INT4 (8 nibbles/u32, 1 scale/32 elems).
fn quantize_bf16_rows(
    raw: const u8[:], byte_off: i64, n_rows: i64, k_dim: i64, lut: const f32[:],
    out_q4: u32[:], q_base: i64, out_sc: f32[:], s_base: i64
) {
    let n_grps = k_dim / 32;
    let q_words = k_dim / 8;
    var vals: f32[32] = [0.0; 32];
    for r in 0..n_rows {
        let row_boff = byte_off + r * k_dim * 2;
        let qr = q_base + r * q_words;
        let sr = s_base + r * n_grps;
        for g in 0..n_grps {
            let g_boff = row_boff + g * 64;
            var amax: f32 = 0.0;
            for i in 0..32 {
                let lo = raw[g_boff + i * 2] as i64;
                let hi = raw[g_boff + i * 2 + 1] as i64;
                let v = lut[(hi << 8) | lo];
                vals[i] = v;
                let av = if v < 0.0 { -v } else { v };
                if av > amax { amax = av; }
            }
            let sc: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 1.0e-8 };
            let inv_sc: f32 = 1.0 / sc;
            out_sc[sr + g] = sc;
            for w in 0..4 {
                var pk: u32 = 0;
                for b in 0..8 {
                    let scaled = vals[w * 8 + b] * inv_sc;
                    var q: i64 = (if scaled >= 0.0 { scaled + 0.5 } else { scaled - 0.5 }) as i64;
                    if q < -8 { q = -8; }
                    if q > 7 { q = 7; }
                    pk = pk | (((q + 8) as u32) << ((b * 4) as u32));
                }
                out_q4[qr + g * 4 + w] = pk;
            }
        }
    }
}

// Parse tokenizer.json "vocab":{...} into id -> (byte_offset, byte_len) inside tok_raw.
fn parse_tokenizer_vocab(tok_raw: const u8[:], tok_off: i64[:], tok_len: i64[:]) -> i64 {
    let key = "\"vocab\":";
    var p: i64 = 0;
    while p < tok_raw.len - key.len {
        if bytes_match(tok_raw, p, key) {
            p = p + key.len;
            break;
        }
        p = p + 1;
    }
    while p < tok_raw.len && tok_raw[p] != 123 { p = p + 1; } // '{'
    if p >= tok_raw.len { return 0; }
    p = p + 1;

    var count: i64 = 0;
    while p < tok_raw.len {
        while p < tok_raw.len && (tok_raw[p] == 32 || tok_raw[p] == 10 || tok_raw[p] == 13 || tok_raw[p] == 9 || tok_raw[p] == 44) {
            p = p + 1;
        }
        if p >= tok_raw.len || tok_raw[p] == 125 { break; } // '}'
        if tok_raw[p] != 34 { break; } // '"'
        p = p + 1;
        let s_start = p;
        while p < tok_raw.len {
            if tok_raw[p] == 92 { p = p + 2; } // backslash escape
            else if tok_raw[p] == 34 { break; }
            else { p = p + 1; }
        }
        let s_len = p - s_start;
        p = p + 1; // skip closing '"'
        while p < tok_raw.len && tok_raw[p] != 58 { p = p + 1; } // ':'
        p = p + 1;
        while p < tok_raw.len && (tok_raw[p] == 32 || tok_raw[p] == 9) { p = p + 1; }
        var id: i64 = 0;
        while p < tok_raw.len && tok_raw[p] >= 48 && tok_raw[p] <= 57 {
            id = id * 10 + (tok_raw[p] - 48);
            p = p + 1;
        }
        if id >= 0 && id < tok_off.len {
            tok_off[id] = s_start;
            tok_len[id] = s_len;
            count = count + 1;
        }
    }
    return count;
}

fn hex_val(c: u8) -> i64 {
    if c >= 48 && c <= 57 { return c - 48; }
    if c >= 65 && c <= 70 { return c - 55; }
    if c >= 97 && c <= 102 { return c - 87; }
    return 0;
}

fn append_decoded_token(tok_raw: const u8[:], off: i64, len: i64, out: u8[>..]&) {
    if off < 0 || len <= 0 { return; }
    var i: i64 = 0;
    while i < len {
        let b = tok_raw[off + i];
        if b == 92 && i + 1 < len {
            let n = tok_raw[off + i + 1];
            if n == 34 { out.push(34); i = i + 2; }
            else if n == 92 { out.push(92); i = i + 2; }
            else if n == 110 { out.push(10); i = i + 2; }
            else if n == 116 { out.push(9); i = i + 2; }
            else if n == 114 { out.push(13); i = i + 2; }
            else if n == 117 && i + 5 < len {
                let cp = (hex_val(tok_raw[off + i + 2]) << 12)
                       | (hex_val(tok_raw[off + i + 3]) << 8)
                       | (hex_val(tok_raw[off + i + 4]) << 4)
                       | hex_val(tok_raw[off + i + 5]);
                if cp == 288 { out.push(32); }       // \u0120 = Ġ -> space
                else if cp == 266 { out.push(10); }  // \u010A = Ċ -> newline
                else if cp < 128 { out.push(cp as u8); }
                else { out.push(32); }
                i = i + 6;
            } else {
                out.push(n);
                i = i + 2;
            }
        } else if b == 196 && i + 1 < len {
            // UTF-8 2-byte sequence U+0100..U+013F (GPT-2 byte-level BPE)
            let b2 = tok_raw[off + i + 1];
            if b2 == 160 { out.push(32); }       // Ġ (U+0120) -> ' '
            else if b2 == 138 { out.push(10); }  // Ċ (U+010A) -> '\n'
            else if b2 == 137 { out.push(9); }   // ĉ (U+0109) -> '\t'
            else { out.push(32); }
            i = i + 2;
        } else {
            out.push(b);
            i = i + 1;
        }
    }
}

fn upload_u32_1(a: u32) -> i64 {
    let vals: u32[1] = [a];
    let id = vk_buf_create(4);
    vk_upload_u32(id, vals);
    return id;
}

fn upload_u32_5(a: u32, b: u32, c: u32, d: u32, e: u32) -> i64 {
    let vals: u32[5] = [a, b, c, d, e];
    let id = vk_buf_create(20);
    vk_upload_u32(id, vals);
    return id;
}

fn main() {
    let N_LAYERS: i64 = 30;
    let C: i64 = 576;
    let H_FF: i64 = 1536;
    let V: i64 = 49152;
    let QKV_N: i64 = 960;
    let GU_N: i64 = 3072;
    let MAX_SEQ: i64 = 512;

    if vk_init() != 0 {
        print("vk_init failed");
        return;
    }
    vk_print_device();

    // 1. Load real pretrained SmolLM2-135M-Instruct safetensors + tokenizer.json
    let t_load0 = clock_ns();
    var raw: u8[>..] = [];
    if !read_file("/tmp/goose-antt/smollm2/model.safetensors", raw) || raw.len < 1000000 {
        print("error: /tmp/goose-antt/smollm2/model.safetensors not found");
        vk_shutdown();
        return;
    }
    var tok_raw: u8[>..] = [];
    if !read_file("/tmp/goose-antt/smollm2/tokenizer.json", tok_raw) {
        print("error: /tmp/goose-antt/smollm2/tokenizer.json not found");
        vk_shutdown();
        return;
    }

    var tok_off: i64[>..] = [];
    var tok_len: i64[>..] = [];
    tok_off.resize(V, -1);
    tok_len.resize(V, 0);
    let n_vocab = parse_tokenizer_vocab(tok_raw, tok_off, tok_len);

    var bf16_lut: f32[>..] = [];
    build_bf16_lut(bf16_lut);

    let hlen = parse_u64_le(raw, 0);
    if hlen <= 0 || 8 + hlen >= raw.len {
        print("error: invalid safetensors header length");
        vk_shutdown();
        return;
    }
    var lmsg: u8[>..] = [];
    format(lmsg, "Loaded SmolLM2-135M-Instruct: ", raw.len / 1048576, " MB safetensors (hdr=", hlen, " B), ", n_vocab, " vocab tokens");
    print(lmsg);

    // 2. Quantize all 30 layers + tied embeddings to Group-32 INT4 in pure Goose!
    let t_q0 = clock_ns();
    var embed_q4: u32[>..] = []; embed_q4.resize(V * 72, 0);
    var embed_sc: f32[>..] = []; embed_sc.resize(V * 18, 0.0);
    let off_emb = find_tensor_off(raw, hlen, "model.embed_tokens.weight");
    quantize_bf16_rows(raw, off_emb, V, C, bf16_lut, embed_q4, 0, embed_sc, 0);

    var norm_fin: f32[>..] = []; norm_fin.resize(C, 0.0);
    let off_nfin = find_tensor_off(raw, hlen, "model.norm.weight");
    decode_bf16_vec(raw, off_nfin, C, bf16_lut, norm_fin, 0);

    var norm_att: f32[>..] = []; norm_att.resize(N_LAYERS * C, 0.0);
    var norm_ffn: f32[>..] = []; norm_ffn.resize(N_LAYERS * C, 0.0);
    var qkv_q4: u32[>..] = []; qkv_q4.resize(N_LAYERS * QKV_N * 72, 0);
    var qkv_sc: f32[>..] = []; qkv_sc.resize(N_LAYERS * QKV_N * 18, 0.0);
    var o_q4: u32[>..] = []; o_q4.resize(N_LAYERS * C * 72, 0);
    var o_sc: f32[>..] = []; o_sc.resize(N_LAYERS * C * 18, 0.0);
    var gu_q4: u32[>..] = []; gu_q4.resize(N_LAYERS * GU_N * 72, 0);
    var gu_sc: f32[>..] = []; gu_sc.resize(N_LAYERS * GU_N * 18, 0.0);
    var dn_q4: u32[>..] = []; dn_q4.resize(N_LAYERS * C * 192, 0);
    var dn_sc: f32[>..] = []; dn_sc.resize(N_LAYERS * C * 48, 0.0);

    var name_buf: u8[>..] = [];
    for l in 0..N_LAYERS {
        make_layer_name(l, "input_layernorm.weight", name_buf);
        decode_bf16_vec(raw, find_tensor_off(raw, hlen, name_buf), C, bf16_lut, norm_att, l * C);

        make_layer_name(l, "post_attention_layernorm.weight", name_buf);
        decode_bf16_vec(raw, find_tensor_off(raw, hlen, name_buf), C, bf16_lut, norm_ffn, l * C);

        make_layer_name(l, "self_attn.q_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), 576, C, bf16_lut,
                           qkv_q4, l * QKV_N * 72, qkv_sc, l * QKV_N * 18);
        make_layer_name(l, "self_attn.k_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), 192, C, bf16_lut,
                           qkv_q4, (l * QKV_N + 576) * 72, qkv_sc, (l * QKV_N + 576) * 18);
        make_layer_name(l, "self_attn.v_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), 192, C, bf16_lut,
                           qkv_q4, (l * QKV_N + 768) * 72, qkv_sc, (l * QKV_N + 768) * 18);

        make_layer_name(l, "self_attn.o_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), C, C, bf16_lut,
                           o_q4, l * C * 72, o_sc, l * C * 18);

        make_layer_name(l, "mlp.gate_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), H_FF, C, bf16_lut,
                           gu_q4, l * GU_N * 72, gu_sc, l * GU_N * 18);
        make_layer_name(l, "mlp.up_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), H_FF, C, bf16_lut,
                           gu_q4, (l * GU_N + H_FF) * 72, gu_sc, (l * GU_N + H_FF) * 18);

        make_layer_name(l, "mlp.down_proj.weight", name_buf);
        quantize_bf16_rows(raw, find_tensor_off(raw, hlen, name_buf), C, H_FF, bf16_lut,
                           dn_q4, l * C * 192, dn_sc, l * C * 48);
    }
    let t_q1 = clock_ns();
    var qmsg: u8[>..] = [];
    format(qmsg, "Pure-Goose BF16 -> Group-32 INT4 quantization: ");
    format_flt(qmsg, (t_q1 - t_q0) / 1000000.0, 1);
    format(qmsg, " ms (load+quant ");
    format_flt(qmsg, (t_q1 - t_load0) / 1000000.0, 1);
    format(qmsg, " ms)");
    print(qmsg);

    // 3. Upload quantized mega-buffers to GPU VRAM
    let b_embed_q4 = vk_buf_create(embed_q4.len * 4); vk_upload_u32(b_embed_q4, embed_q4);
    let b_embed_sc = vk_buf_create(embed_sc.len * 4); vk_upload_f32(b_embed_sc, embed_sc);
    let b_norm_att = vk_buf_create(norm_att.len * 4); vk_upload_f32(b_norm_att, norm_att);
    let b_norm_ffn = vk_buf_create(norm_ffn.len * 4); vk_upload_f32(b_norm_ffn, norm_ffn);
    let b_norm_fin = vk_buf_create(norm_fin.len * 4); vk_upload_f32(b_norm_fin, norm_fin);
    let b_qkv_q4 = vk_buf_create(qkv_q4.len * 4); vk_upload_u32(b_qkv_q4, qkv_q4);
    let b_qkv_sc = vk_buf_create(qkv_sc.len * 4); vk_upload_f32(b_qkv_sc, qkv_sc);
    let b_o_q4 = vk_buf_create(o_q4.len * 4); vk_upload_u32(b_o_q4, o_q4);
    let b_o_sc = vk_buf_create(o_sc.len * 4); vk_upload_f32(b_o_sc, o_sc);
    let b_gu_q4 = vk_buf_create(gu_q4.len * 4); vk_upload_u32(b_gu_q4, gu_q4);
    let b_gu_sc = vk_buf_create(gu_sc.len * 4); vk_upload_f32(b_gu_sc, gu_sc);
    let b_dn_q4 = vk_buf_create(dn_q4.len * 4); vk_upload_u32(b_dn_q4, dn_q4);
    let b_dn_sc = vk_buf_create(dn_sc.len * 4); vk_upload_f32(b_dn_sc, dn_sc);

    // Precompute NeoX RoPE cos/sin (theta=100000.0, d_h=64)
    var cossin: f32[>..] = []; cossin.resize(MAX_SEQ * 64, 0.0);
    for pos in 0..MAX_SEQ {
        for d in 0..32 {
            let freq = 1.0 / pow(100000.0, (2 * d) / 64.0);
            let ang = pos * freq;
            cossin[pos * 64 + d] = cos(ang) as f32;
            cossin[pos * 64 + 32 + d] = sin(ang) as f32;
        }
    }
    let b_cossin = vk_buf_create(cossin.len * 4); vk_upload_f32(b_cossin, cossin);
    let b_k_cache = vk_buf_create(N_LAYERS * MAX_SEQ * 192 * 4);
    let b_v_cache = vk_buf_create(N_LAYERS * MAX_SEQ * 192 * 4);

    // Activation scratch buffers
    let b_x = vk_buf_create(C * 4);
    let b_xn = vk_buf_create(C * 4);
    let b_qkv = vk_buf_create(QKV_N * 4);
    let b_qrot = vk_buf_create(C * 4);
    let b_att = vk_buf_create(C * 4);
    let b_gu = vk_buf_create(GU_N * 4);
    let b_h = vk_buf_create(H_FF * 4);
    let b_logits = vk_buf_create(V * 4);

    // Host-visible dynamic control buffers (zero command-buffer re-recording!)
    let b_tok_cfg = vk_buf_create_host(4);
    let b_pos_buf = vk_buf_create_host(8);
    let b_out_tok = vk_buf_create_host(4);

    // 4. Build pipelines + record ONE single reusable Vulkan 1.4 command buffer for all 30 layers!
    let p_embed = vk_pipe_create(SHADER_SMOL_EMBED_Q4, 3, 1);
    vk_pipe_bind(p_embed, [b_embed_q4, b_embed_sc, b_tok_cfg], [b_x]);

    let p_swiglu = vk_pipe_create(SHADER_SMOL_SWIGLU, 1, 1);
    vk_pipe_bind(p_swiglu, [b_gu], [b_h]);

    var p_n1: i64[30] = [0; 30];
    var p_qkv: i64[30] = [0; 30];
    var p_rope: i64[30] = [0; 30];
    var p_gqa: i64[30] = [0; 30];
    var p_o: i64[30] = [0; 30];
    var p_n2: i64[30] = [0; 30];
    var p_gu: i64[30] = [0; 30];
    var p_dn: i64[30] = [0; 30];

    for l in 0..N_LAYERS {
        let lu = l as u32;
        let c_norm = upload_u32_1(lu * 576);
        let c_qkv = upload_u32_5(576, 960, lu * 960 * 72, lu * 960 * 18, 0);
        let c_layer = upload_u32_1(lu);
        let c_o = upload_u32_5(576, 576, lu * 576 * 72, lu * 576 * 18, 1);
        let c_gu = upload_u32_5(576, 3072, lu * 3072 * 72, lu * 3072 * 18, 0);
        let c_dn = upload_u32_5(1536, 576, lu * 576 * 192, lu * 576 * 48, 1);

        p_n1[l] = vk_pipe_create(SHADER_SMOL_RMSNORM, 3, 1);
        vk_pipe_bind(p_n1[l], [b_x, b_norm_att, c_norm], [b_xn]);

        p_qkv[l] = vk_pipe_create(SHADER_SMOL_GEMV_Q4, 5, 1);
        vk_pipe_bind(p_qkv[l], [b_xn, b_qkv_q4, b_qkv_sc, b_x, c_qkv], [b_qkv]);

        p_rope[l] = vk_pipe_create(SHADER_SMOL_ROPE_KV_WRITE, 4, 3);
        vk_pipe_bind(p_rope[l], [b_qkv, b_cossin, c_layer, b_pos_buf], [b_qrot, b_k_cache, b_v_cache]);

        p_gqa[l] = vk_pipe_create(SHADER_SMOL_GQA_ATTN, 5, 1);
        vk_pipe_bind(p_gqa[l], [b_qrot, b_k_cache, b_v_cache, c_layer, b_pos_buf], [b_att]);

        p_o[l] = vk_pipe_create(SHADER_SMOL_GEMV_Q4, 5, 1);
        vk_pipe_bind(p_o[l], [b_att, b_o_q4, b_o_sc, b_x, c_o], [b_x]);

        p_n2[l] = vk_pipe_create(SHADER_SMOL_RMSNORM, 3, 1);
        vk_pipe_bind(p_n2[l], [b_x, b_norm_ffn, c_norm], [b_xn]);

        p_gu[l] = vk_pipe_create(SHADER_SMOL_GEMV_Q4, 5, 1);
        vk_pipe_bind(p_gu[l], [b_xn, b_gu_q4, b_gu_sc, b_x, c_gu], [b_gu]);

        p_dn[l] = vk_pipe_create(SHADER_SMOL_GEMV_Q4, 5, 1);
        vk_pipe_bind(p_dn[l], [b_h, b_dn_q4, b_dn_sc, b_x, c_dn], [b_x]);
    }

    let c_nfin = upload_u32_1(0);
    let p_nfin = vk_pipe_create(SHADER_SMOL_RMSNORM, 3, 1);
    vk_pipe_bind(p_nfin, [b_x, b_norm_fin, c_nfin], [b_xn]);

    let c_lm = upload_u32_5(576, 49152, 0, 0, 0);
    let p_lm = vk_pipe_create(SHADER_SMOL_GEMV_Q4, 5, 1);
    vk_pipe_bind(p_lm, [b_xn, b_embed_q4, b_embed_sc, b_x, c_lm], [b_logits]);

    let p_argmax = vk_pipe_create(SHADER_SMOL_ARGMAX, 1, 1);
    vk_pipe_bind(p_argmax, [b_logits], [b_out_tok]);

    // Record the entire 30-layer transformer forward pass into ONE reusable command buffer!
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_embed, 3, 1, 1); vk_cmd_barrier();
    for l in 0..N_LAYERS {
        vk_cmd_dispatch(p_n1[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_qkv[l], 240, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_rope[l], 12, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_gqa[l], 9, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_o[l], 144, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_n2[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_gu[l], 768, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_swiglu, 6, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_dn[l], 144, 1, 1); vk_cmd_barrier();
    }
    vk_cmd_dispatch(p_nfin, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_lm, 12288, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_argmax, 1, 1, 1);
    vk_cmd_end();

    // 5. Warmup GPU clocks (256 tokens) so RTX 5080 boosts to P0 before timed run
    let prompt: u32[17] = [
        1, 4093, 198, 36971, 638, 9354, 1806, 281, 827, 8545, 30, 2, 198, 1, 520, 9531, 198
    ];
    var tok_in: u32[1] = [0];
    var pos_in: u32[2] = [0, 1];
    var tok_out: u32[1] = [0];

    for w in 0..256 {
        tok_in[0] = prompt[w % 17];
        pos_in[0] = (w % 64) as u32;
        pos_in[1] = ((w % 64) + 1) as u32;
        vk_upload_u32(b_tok_cfg, tok_in);
        vk_upload_u32(b_pos_buf, pos_in);
        vk_cmd_resubmit_timed();
    }

    // 6. Prefill ChatML prompt:
    //    <|im_start|>user\nExplain how gravity works in two sentences.<|im_end|>\n<|im_start|>assistant\n
    var pos: u32 = 0;
    for i in 0..17 {
        tok_in[0] = prompt[i];
        pos_in[0] = pos;
        pos_in[1] = pos + 1;
        vk_upload_u32(b_tok_cfg, tok_in);
        vk_upload_u32(b_pos_buf, pos_in);
        vk_cmd_resubmit_timed();
        pos = pos + 1;
    }
    vk_download_u32(b_out_tok, tok_out);
    var cur_tok: u32 = tok_out[0];

    // 7. Autoregressive B=1 greedy decode (128 tokens) with live timing!
    let GEN_TOKENS: i64 = 128;
    var gen_ids: u32[128] = [0; 128];
    var stopped: bool = false;
    var stop_len: i64 = GEN_TOKENS;

    let t_gen0 = clock_ns();
    var gpu_ns: f64 = 0.0;
    for step in 0..GEN_TOKENS {
        gen_ids[step] = cur_tok;
        if !stopped && (cur_tok == 2 || cur_tok == 0) {
            stopped = true;
            stop_len = step;
        }
        tok_in[0] = cur_tok;
        pos_in[0] = pos;
        pos_in[1] = pos + 1;
        vk_upload_u32(b_tok_cfg, tok_in);
        vk_upload_u32(b_pos_buf, pos_in);
        gpu_ns = gpu_ns + vk_cmd_resubmit_timed();
        vk_download_u32(b_out_tok, tok_out);
        cur_tok = tok_out[0];
        pos = pos + 1;
    }
    let wall_ms = (clock_ns() - t_gen0) / 1000000.0;
    let gpu_ms = gpu_ns / 1000000.0;
    let tok_s_wall = GEN_TOKENS * 1000.0 / wall_ms;
    let tok_s_gpu = GEN_TOKENS * 1000.0 / gpu_ms;

    // Decode generated English completion cleanly
    var out_text: u8[>..] = [];
    for step in 0..stop_len {
        let id = gen_ids[step] as i64;
        append_decoded_token(tok_raw, tok_off[id], tok_len[id], out_text);
    }

    print("");
    print("Prompt: Explain how gravity works in two sentences.");
    print("SmolLM2-135M-Instruct (Pure Goose Vulkan 1.4 INT4):");
    print(out_text);
    print("");
    var dmsg: u8[>..] = [];
    format(dmsg, "Decode (", GEN_TOKENS, " tok, B=1, 30L INT4): wall=");
    format_flt(dmsg, wall_ms, 2);
    format(dmsg, " ms (");
    format_flt(dmsg, wall_ms / GEN_TOKENS, 3);
    format(dmsg, " ms/tok, ");
    format_flt(dmsg, tok_s_wall, 1);
    format(dmsg, " tok/s) | gpu=");
    format_flt(dmsg, gpu_ms, 2);
    format(dmsg, " ms (");
    format_flt(dmsg, tok_s_gpu, 1);
    format(dmsg, " tok/s)");
    print(dmsg);

    vk_shutdown();
}
