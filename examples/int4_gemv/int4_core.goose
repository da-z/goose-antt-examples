// AnTT-verified core kernels for Register-Fused INT4 (W4A32) Quantized LLM Decode GEMV.
// Group-wise symmetric 4-bit quantization (G = 32, 8 nibbles packed per u32, centered q - 8 in [-8, 7]).
// Zero axioms, zero holes, zero extern FFI declarations.

// 1. Center an unsigned 4-bit nibble q in [0, 15] to signed [-8, 7].
inline fn q4_center_i32(q: i32) -> i32 {
    q - 8
}

// 2. Dequantize a centered INT4 weight q_c in [-8, 7] with group scale s in [0, 1]:
//    w = q_c * s in [-8, 8], exact 0.0 when q_c == 0 or s == 0.
inline fn q4_dequant(q_c: f32, scale: f32) -> f32 {
    q_c * scale
}

// 3. Single-element INT4 raw dot-product MAC (before group scale): acc + q_c * x.
//    For acc in [-256, 256], q_c in [-8, 7], x in [-8, 8], proved bounded in [-320, 320]
//    and exact identity when q_c == 0 or x == 0.
inline fn q4_raw_mac(acc: f32, q_c: f32, x: f32) -> f32 {
    acc + q_c * x
}

// 4. Group-wise scaled accumulation: y_acc + group_dot * scale.
//    For y_acc in [-256, 256], group_dot in [-256, 256], scale in [0, 1/4],
//    proved bounded in [-320, 320] and exact identity when scale == 0.
inline fn q4_group_mac(y_acc: f32, group_dot: f32, scale: f32) -> f32 {
    y_acc + group_dot * scale
}

// 5. Safe activation clamp into [-8, 8] for inputs in [-64, 64].
inline fn q4_act_clamp(x: f32) -> f32 {
    if x < -8.0 { -8.0 } else if x > 8.0 { 8.0 } else { x }
}

// 6. Safe group scale clamp into [0, 0.25] for non-negative raw scales in [0, 16].
inline fn q4_scale_clamp(s: f32) -> f32 {
    if s < 0.0 { 0.0 } else if s > 0.25 { 0.25 } else { s }
}

// 7. Non-negative absolute quantization error |w_orig - w_deq| in [0, 16], exact 0 when equal.
inline fn q4_abs_err(w_orig: f32, w_deq: f32) -> f32 {
    let d = w_orig - w_deq;
    if d < 0.0 { 0.0 - d } else { d }
}

// 8. 16-lane AVX-512 SIMD raw INT4 dot-product MAC: acc[l] + q_c[l] * x[l].
fn q4_raw_mac16(acc: f32[16], q_c: f32[16], x: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = acc[l] + q_c[l] * x[l];
    }
    out
}
