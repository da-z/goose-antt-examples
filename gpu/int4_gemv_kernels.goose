// Pure-Goose GPU kernel for AnTT-Verified Register-Fused INT4 (W4A32) Quantized LLM Decode GEMV.
// Transpiled to Vulkan 1.4 SPIR-V by `goose-antt compile-gpu` (zero hand-written GLSL).
//
// Workload: M = 8192 rows x K = 4096 cols (G = 32 group-wise symmetric INT4, 20.97 MB vs 134.22 MB FP32).
// Architecture: 8 warps/workgroup (wg_x=256), 2 rows/warp = 16 rows/workgroup, dispatch (M/16=512, 1, 1).
//   - All 256 threads cooperatively cache x_in[0..4096] into 16 KB SMEM (sX) shared across 16 output rows.
//   - Each warp processes 2 rows simultaneously, reusing each sX[kw..kw+7] register load across both rows
//     (2x lower LDS traffic) with 100% coalesced 128-byte warp loads and AnTT-verified q4_center_i32 / q4_group_mac.

import gpu_lang;
import int4_core from "../examples/int4_gemv";

fn int4_gemv_gpu(
    w_q4: const u32[:],     // [8192 * 512] warp-coalesced: [row, pass(0..3), widx(0..3), lane(0..31)]
    w_sc: const f32[:],     // [8192 * 128] [row, g(0..127)]
    x_in: const f32[:],     // [4096]
    y_out: distinct f32[:], // [8192]
) {
    gpu_workgroup(256, 1, 1);
    var sX: f32[4096] = [0.0; 4096];   // 16 KB SMEM
    var sRed0: f32[256] = [0.0; 256];  // 1 KB SMEM
    var sRed1: f32[256] = [0.0; 256];  // 1 KB SMEM

    let wg: i32 = gpu_wg_x() as i32;
    let lx: i32 = gpu_lx() as i32;
    let wy: i32 = lx >> 5;   // 0..7 (warp within workgroup)
    let lane: i32 = lx & 31; // 0..31

    // Cooperatively load x_in[0..4096] into SMEM (16 floats per thread, coalesced)
    for k in 0..16 {
        let idx: i32 = lx + (k as i32) * 256;
        sX[idx] = x_in[idx];
    }
    gpu_barrier();

    let row0: i32 = wg * 16 + wy * 2;
    let row1: i32 = row0 + 1;
    let q_base0: i32 = row0 * 512;
    let q_base1: i32 = row1 * 512;
    let s_base0: i32 = row0 * 128;
    let s_base1: i32 = row1 * 128;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    for pass in 0..4 {
        let pi: i32 = pass as i32;
        let g: i32 = pi * 32 + lane;
        let k0: i32 = g * 32;
        let sc0: f32 = w_sc[s_base0 + g];
        let sc1: f32 = w_sc[s_base1 + g];
        let qp0: i32 = q_base0 + pi * 128 + lane;
        let qp1: i32 = q_base1 + pi * 128 + lane;

        var dot0: f32 = 0.0;
        var dot1: f32 = 0.0;
        for widx in 0..4 {
            let wi: i32 = widx as i32;
            let pk0: u32 = w_q4[qp0 + wi * 32];
            let pk1: u32 = w_q4[qp1 + wi * 32];
            let kw: i32 = k0 + wi * 8;

            // Load 8 x-values from SMEM ONCE and reuse across both rows!
            let x0: f32 = sX[kw + 0]; let x1: f32 = sX[kw + 1];
            let x2: f32 = sX[kw + 2]; let x3: f32 = sX[kw + 3];
            let x4: f32 = sX[kw + 4]; let x5: f32 = sX[kw + 5];
            let x6: f32 = sX[kw + 6]; let x7: f32 = sX[kw + 7];

            let a0: f32 = q4_center_i32((pk0 & 15) as i32);
            let a1: f32 = q4_center_i32(((pk0 >> 4) & 15) as i32);
            let a2: f32 = q4_center_i32(((pk0 >> 8) & 15) as i32);
            let a3: f32 = q4_center_i32(((pk0 >> 12) & 15) as i32);
            let a4: f32 = q4_center_i32(((pk0 >> 16) & 15) as i32);
            let a5: f32 = q4_center_i32(((pk0 >> 20) & 15) as i32);
            let a6: f32 = q4_center_i32(((pk0 >> 24) & 15) as i32);
            let a7: f32 = q4_center_i32(((pk0 >> 28) & 15) as i32);
            dot0 = dot0 + a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3
                        + a4 * x4 + a5 * x5 + a6 * x6 + a7 * x7;

            let b0: f32 = q4_center_i32((pk1 & 15) as i32);
            let b1: f32 = q4_center_i32(((pk1 >> 4) & 15) as i32);
            let b2: f32 = q4_center_i32(((pk1 >> 8) & 15) as i32);
            let b3: f32 = q4_center_i32(((pk1 >> 12) & 15) as i32);
            let b4: f32 = q4_center_i32(((pk1 >> 16) & 15) as i32);
            let b5: f32 = q4_center_i32(((pk1 >> 20) & 15) as i32);
            let b6: f32 = q4_center_i32(((pk1 >> 24) & 15) as i32);
            let b7: f32 = q4_center_i32(((pk1 >> 28) & 15) as i32);
            dot1 = dot1 + b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3
                        + b4 * x4 + b5 * x5 + b6 * x6 + b7 * x7;
        }
        var d0c: f32 = dot0;
        if d0c < -256.0 { d0c = -256.0; }
        if d0c > 256.0 { d0c = 256.0; }
        var a0c: f32 = acc0;
        if a0c < -256.0 { a0c = -256.0; }
        if a0c > 256.0 { a0c = 256.0; }
        var s0c: f32 = sc0;
        if s0c < 0.0 { s0c = 0.0; }
        if s0c > 16.0 { s0c = 16.0; }
        acc0 = q4_group_mac(a0c, d0c, q4_scale_clamp(s0c));

        var d1c: f32 = dot1;
        if d1c < -256.0 { d1c = -256.0; }
        if d1c > 256.0 { d1c = 256.0; }
        var a1c: f32 = acc1;
        if a1c < -256.0 { a1c = -256.0; }
        if a1c > 256.0 { a1c = 256.0; }
        var s1c: f32 = sc1;
        if s1c < 0.0 { s1c = 0.0; }
        if s1c > 16.0 { s1c = 16.0; }
        acc1 = q4_group_mac(a1c, d1c, q4_scale_clamp(s1c));
    }

    // Intra-warp reduction across 32 lanes for both rows
    sRed0[lx] = acc0;
    sRed1[lx] = acc1;
    gpu_barrier();

    var stride: i32 = 16;
    while stride > 0 {
        if lane < stride {
            sRed0[lx] = sRed0[lx] + sRed0[lx + stride];
            sRed1[lx] = sRed1[lx] + sRed1[lx + stride];
        }
        gpu_barrier();
        stride = stride >> 1;
    }

    if lane == 0 {
        y_out[row0] = sRed0[wy * 32];
        y_out[row1] = sRed1[wy * 32];
    }
}
