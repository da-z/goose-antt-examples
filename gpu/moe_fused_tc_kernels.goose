// Pure-Goose Blackwell Tensor Core (VK_KHR_cooperative_matrix) kernels for
// AnTT-Verified Fused Top-2 Mixture-of-Experts (MoE) + SwiGLU FFN.
//
// Transpiled directly to Vulkan 1.3 SPIR-V by `goose-antt compile-gpu` (zero hand-written GLSL),
// calling AnTT-verified `moe_act_clamp` and `moe_swiglu` in the fused FP32 epilogue!

import gpu_lang;
import moe_core from "../examples/moe_fused";

inline fn clamp64(x: f32) -> f32 {
    if x < -64.0 { -64.0 } else if x > 64.0 { 64.0 } else { x }
}

// Shader 3 (TC): 64x64 Tensor Core Gate+Up GEMM + Fused AnTT-verified SwiGLU.
// Grid: (H/64=8, n_m_tiles=8, E=8), Workgroup: (32, 4, 1) -> 4 warps (each owns 16x64).
// Reuses sA(5KB) across Gate+Up, reuses sB(4.5KB) and sO(17KB) sequentially -> 26.8 KB SMEM!
fn moe_gate_up_swiglu_tc(
    x_in: const Vec4[:],      // [1024 * 64] Vec4 (D=256)
    w_gate: const Vec4[:],    // [8 * 256 * 128] Vec4 (H=512)
    w_up: const Vec4[:],      // [8 * 256 * 128] Vec4 (H=512)
    exp_meta: const u32[:],   // [16]
    grp_tok: const u32[:],    // [2048]
    h_mid: Vec4[:],           // [2048 * 128] Vec4
) {
    gpu_workgroup(32, 4, 1);
    var sA: F16[2560] = [f16_from_f32(0.0); 2560]; // 64 x 40 F16 (5 KB)
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.5 KB)
    var sO: f32[4352] = [0.0; 4352];               // 64 x 68 f32 (17 KB)
    var sTok: u32[64] = [0; 64];

    let h_tile: u32 = gpu_wg_x(); // 0..7
    let m_tile: u32 = gpu_wg_y(); // 0..7
    let exp_id: u32 = gpu_wg_z(); // 0..7
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx;  // 0..127

    let e_off: u32 = exp_meta[exp_id];
    let e_cnt: u32 = exp_meta[8 + exp_id];
    let m_base: u32 = m_tile * 64;
    if m_base >= e_cnt {
        return;
    }

    if tid < 64 {
        let mr: u32 = m_base + tid;
        if mr < e_cnt {
            sTok[tid] = grp_tok[e_off + mr];
        } else {
            sTok[tid] = 0xFFFFFFFF;
        }
    }
    gpu_barrier();

    let warp_a_off: u32 = ly * 16 * 40;
    let h_base_v4: u32 = h_tile * 16;   // 64 floats = 16 Vec4s
    let w_exp_v4: u32 = exp_id * 32768; // 256 * 128 Vec4s

    var g0: CoopMatC = coop_zero_c();
    var g1: CoopMatC = coop_zero_c();
    var g2: CoopMatC = coop_zero_c();
    var g3: CoopMatC = coop_zero_c();

    var u0: CoopMatC = coop_zero_c();
    var u1: CoopMatC = coop_zero_c();
    var u2: CoopMatC = coop_zero_c();
    var u3: CoopMatC = coop_zero_c();

    // K-loop over D=256 in 8 tiles of 32
    for kt in 0..8 {
        let k0: u32 = (kt as u32) * 32;
        let k0_v4: u32 = k0 >> 2;

        // Cooperative 128-bit load of X[64x32] (512 Vec4s = 4 Vec4s/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let ar: u32 = idx >> 3;  // 0..63
            let ac4: u32 = idx & 7;  // 0..7
            let tk: u32 = sTok[ar];
            let dst: u32 = ar * 40 + ac4 * 4;
            if tk != 0xFFFFFFFF {
                let v: Vec4 = x_in[tk * 64 + k0_v4 + ac4];
                sA[dst + 0] = f16_from_f32(v.x);
                sA[dst + 1] = f16_from_f32(v.y);
                sA[dst + 2] = f16_from_f32(v.z);
                sA[dst + 3] = f16_from_f32(v.w);
            } else {
                sA[dst + 0] = f16_from_f32(0.0);
                sA[dst + 1] = f16_from_f32(0.0);
                sA[dst + 2] = f16_from_f32(0.0);
                sA[dst + 3] = f16_from_f32(0.0);
            }
        }

        // Load W_gate[32x64] into sB
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let br: u32 = idx >> 4;  // 0..31
            let bc4: u32 = idx & 15; // 0..15
            let vg: Vec4 = w_gate[w_exp_v4 + (k0 + br) * 128 + h_base_v4 + bc4];
            let dst: u32 = br * 72 + bc4 * 4;
            sB[dst + 0] = f16_from_f32(vg.x);
            sB[dst + 1] = f16_from_f32(vg.y);
            sB[dst + 2] = f16_from_f32(vg.z);
            sB[dst + 3] = f16_from_f32(vg.w);
        }
        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        coop_load_a_row(a0, sA, warp_a_off + 0, 40);
        coop_load_a_row(a1, sA, warp_a_off + 16, 40);

        var bM: CoopMatB = coop_init_b();
        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);   g0 = coop_mma(a0, bM, g0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72);  g0 = coop_mma(a1, bM, g0);
        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  g1 = coop_mma(a0, bM, g1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); g1 = coop_mma(a1, bM, g1);
        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  g2 = coop_mma(a0, bM, g2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); g2 = coop_mma(a1, bM, g2);
        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  g3 = coop_mma(a0, bM, g3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); g3 = coop_mma(a1, bM, g3);
        gpu_barrier();

        // Load W_up[32x64] into sB (reusing a0, a1 already in registers!)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let br: u32 = idx >> 4;
            let bc4: u32 = idx & 15;
            let vu: Vec4 = w_up[w_exp_v4 + (k0 + br) * 128 + h_base_v4 + bc4];
            let dst: u32 = br * 72 + bc4 * 4;
            sB[dst + 0] = f16_from_f32(vu.x);
            sB[dst + 1] = f16_from_f32(vu.y);
            sB[dst + 2] = f16_from_f32(vu.z);
            sB[dst + 3] = f16_from_f32(vu.w);
        }
        gpu_barrier();

        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);   u0 = coop_mma(a0, bM, u0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72);  u0 = coop_mma(a1, bM, u0);
        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  u1 = coop_mma(a0, bM, u1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); u1 = coop_mma(a1, bM, u1);
        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  u2 = coop_mma(a0, bM, u2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); u2 = coop_mma(a1, bM, u2);
        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  u3 = coop_mma(a0, bM, u3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); u3 = coop_mma(a1, bM, u3);
        gpu_barrier();
    }

    // Store Gate FP32 accumulators to sO, read into 8 Vec4 registers per thread
    let warp_o_off: u32 = ly * 16 * 68;
    coop_store_c_row(g0, sO, warp_o_off + 0, 68);
    coop_store_c_row(g1, sO, warp_o_off + 16, 68);
    coop_store_c_row(g2, sO, warp_o_off + 32, 68);
    coop_store_c_row(g3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    let idx0: u32 = 0 * 128 + tid; let sb0: u32 = (idx0 >> 4) * 68 + (idx0 & 15) * 4;
    let gv0: Vec4 = vec4(sO[sb0 + 0], sO[sb0 + 1], sO[sb0 + 2], sO[sb0 + 3]);
    let idx1: u32 = 1 * 128 + tid; let sb1: u32 = (idx1 >> 4) * 68 + (idx1 & 15) * 4;
    let gv1: Vec4 = vec4(sO[sb1 + 0], sO[sb1 + 1], sO[sb1 + 2], sO[sb1 + 3]);
    let idx2: u32 = 2 * 128 + tid; let sb2: u32 = (idx2 >> 4) * 68 + (idx2 & 15) * 4;
    let gv2: Vec4 = vec4(sO[sb2 + 0], sO[sb2 + 1], sO[sb2 + 2], sO[sb2 + 3]);
    let idx3: u32 = 3 * 128 + tid; let sb3: u32 = (idx3 >> 4) * 68 + (idx3 & 15) * 4;
    let gv3: Vec4 = vec4(sO[sb3 + 0], sO[sb3 + 1], sO[sb3 + 2], sO[sb3 + 3]);
    let idx4: u32 = 4 * 128 + tid; let sb4: u32 = (idx4 >> 4) * 68 + (idx4 & 15) * 4;
    let gv4: Vec4 = vec4(sO[sb4 + 0], sO[sb4 + 1], sO[sb4 + 2], sO[sb4 + 3]);
    let idx5: u32 = 5 * 128 + tid; let sb5: u32 = (idx5 >> 4) * 68 + (idx5 & 15) * 4;
    let gv5: Vec4 = vec4(sO[sb5 + 0], sO[sb5 + 1], sO[sb5 + 2], sO[sb5 + 3]);
    let idx6: u32 = 6 * 128 + tid; let sb6: u32 = (idx6 >> 4) * 68 + (idx6 & 15) * 4;
    let gv6: Vec4 = vec4(sO[sb6 + 0], sO[sb6 + 1], sO[sb6 + 2], sO[sb6 + 3]);
    let idx7: u32 = 7 * 128 + tid; let sb7: u32 = (idx7 >> 4) * 68 + (idx7 & 15) * 4;
    let gv7: Vec4 = vec4(sO[sb7 + 0], sO[sb7 + 1], sO[sb7 + 2], sO[sb7 + 3]);
    gpu_barrier();

    // Store Up FP32 accumulators to sO, then apply AnTT-verified SwiGLU and write h_mid
    coop_store_c_row(u0, sO, warp_o_off + 0, 68);
    coop_store_c_row(u1, sO, warp_o_off + 16, 68);
    coop_store_c_row(u2, sO, warp_o_off + 32, 68);
    coop_store_c_row(u3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    let mr0: u32 = m_base + (idx0 >> 4);
    if mr0 < e_cnt {
        h_mid[(e_off + mr0) * 128 + h_base_v4 + (idx0 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv0.x)), moe_act_clamp(clamp64(sO[sb0 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv0.y)), moe_act_clamp(clamp64(sO[sb0 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv0.z)), moe_act_clamp(clamp64(sO[sb0 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv0.w)), moe_act_clamp(clamp64(sO[sb0 + 3]))),
        );
    }
    let mr1: u32 = m_base + (idx1 >> 4);
    if mr1 < e_cnt {
        h_mid[(e_off + mr1) * 128 + h_base_v4 + (idx1 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv1.x)), moe_act_clamp(clamp64(sO[sb1 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv1.y)), moe_act_clamp(clamp64(sO[sb1 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv1.z)), moe_act_clamp(clamp64(sO[sb1 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv1.w)), moe_act_clamp(clamp64(sO[sb1 + 3]))),
        );
    }
    let mr2: u32 = m_base + (idx2 >> 4);
    if mr2 < e_cnt {
        h_mid[(e_off + mr2) * 128 + h_base_v4 + (idx2 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv2.x)), moe_act_clamp(clamp64(sO[sb2 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv2.y)), moe_act_clamp(clamp64(sO[sb2 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv2.z)), moe_act_clamp(clamp64(sO[sb2 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv2.w)), moe_act_clamp(clamp64(sO[sb2 + 3]))),
        );
    }
    let mr3: u32 = m_base + (idx3 >> 4);
    if mr3 < e_cnt {
        h_mid[(e_off + mr3) * 128 + h_base_v4 + (idx3 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv3.x)), moe_act_clamp(clamp64(sO[sb3 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv3.y)), moe_act_clamp(clamp64(sO[sb3 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv3.z)), moe_act_clamp(clamp64(sO[sb3 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv3.w)), moe_act_clamp(clamp64(sO[sb3 + 3]))),
        );
    }
    let mr4: u32 = m_base + (idx4 >> 4);
    if mr4 < e_cnt {
        h_mid[(e_off + mr4) * 128 + h_base_v4 + (idx4 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv4.x)), moe_act_clamp(clamp64(sO[sb4 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv4.y)), moe_act_clamp(clamp64(sO[sb4 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv4.z)), moe_act_clamp(clamp64(sO[sb4 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv4.w)), moe_act_clamp(clamp64(sO[sb4 + 3]))),
        );
    }
    let mr5: u32 = m_base + (idx5 >> 4);
    if mr5 < e_cnt {
        h_mid[(e_off + mr5) * 128 + h_base_v4 + (idx5 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv5.x)), moe_act_clamp(clamp64(sO[sb5 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv5.y)), moe_act_clamp(clamp64(sO[sb5 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv5.z)), moe_act_clamp(clamp64(sO[sb5 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv5.w)), moe_act_clamp(clamp64(sO[sb5 + 3]))),
        );
    }
    let mr6: u32 = m_base + (idx6 >> 4);
    if mr6 < e_cnt {
        h_mid[(e_off + mr6) * 128 + h_base_v4 + (idx6 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv6.x)), moe_act_clamp(clamp64(sO[sb6 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv6.y)), moe_act_clamp(clamp64(sO[sb6 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv6.z)), moe_act_clamp(clamp64(sO[sb6 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv6.w)), moe_act_clamp(clamp64(sO[sb6 + 3]))),
        );
    }
    let mr7: u32 = m_base + (idx7 >> 4);
    if mr7 < e_cnt {
        h_mid[(e_off + mr7) * 128 + h_base_v4 + (idx7 & 15)] = vec4(
            moe_swiglu(moe_act_clamp(clamp64(gv7.x)), moe_act_clamp(clamp64(sO[sb7 + 0]))),
            moe_swiglu(moe_act_clamp(clamp64(gv7.y)), moe_act_clamp(clamp64(sO[sb7 + 1]))),
            moe_swiglu(moe_act_clamp(clamp64(gv7.z)), moe_act_clamp(clamp64(sO[sb7 + 2]))),
            moe_swiglu(moe_act_clamp(clamp64(gv7.w)), moe_act_clamp(clamp64(sO[sb7 + 3]))),
        );
    }
}

// Shader 4 (TC): 64x64 Tensor Core Down GEMM (H_mid @ W_down -> Y_slot).
// Grid: (D/64=4, n_m_tiles=8, E=8), Workgroup: (32, 4, 1).
// SMEM: sA(5KB) + sB(4.5KB) + sO(17KB) = 26.5 KB <= 48 KB.
fn moe_down_tc(
    h_mid: const Vec4[:],     // [2048 * 128] Vec4 (H=512)
    w_down: const Vec4[:],    // [8 * 512 * 64] Vec4 (D=256)
    exp_meta: const u32[:],   // [16]
    y_slot: Vec4[:],          // [2048 * 64] Vec4
) {
    gpu_workgroup(32, 4, 1);
    var sA: F16[2560] = [f16_from_f32(0.0); 2560]; // 64 x 40 F16
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16
    var sO: f32[4352] = [0.0; 4352];               // 64 x 68 f32

    let d_tile: u32 = gpu_wg_x(); // 0..3
    let m_tile: u32 = gpu_wg_y(); // 0..7
    let exp_id: u32 = gpu_wg_z(); // 0..7
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx;  // 0..127

    let e_off: u32 = exp_meta[exp_id];
    let e_cnt: u32 = exp_meta[8 + exp_id];
    let m_base: u32 = m_tile * 64;
    if m_base >= e_cnt {
        return;
    }

    let d_base_v4: u32 = d_tile * 16;   // 64 floats = 16 Vec4s
    let w_exp_v4: u32 = exp_id * 32768; // 512 * 64 Vec4s
    let warp_a_off: u32 = ly * 16 * 40;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    var c2: CoopMatC = coop_zero_c();
    var c3: CoopMatC = coop_zero_c();

    // K-loop over H=512 in 16 tiles of 32
    for kt in 0..16 {
        let k0: u32 = (kt as u32) * 32;
        let k0_v4: u32 = k0 >> 2;

        // Cooperative 128-bit load of H_mid[64x32] (512 Vec4s = 4 Vec4s/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let ar: u32 = idx >> 3;  // 0..63
            let ac4: u32 = idx & 7;  // 0..7
            let mr: u32 = m_base + ar;
            let dst: u32 = ar * 40 + ac4 * 4;
            if mr < e_cnt {
                let v: Vec4 = h_mid[(e_off + mr) * 128 + k0_v4 + ac4];
                sA[dst + 0] = f16_from_f32(v.x);
                sA[dst + 1] = f16_from_f32(v.y);
                sA[dst + 2] = f16_from_f32(v.z);
                sA[dst + 3] = f16_from_f32(v.w);
            } else {
                sA[dst + 0] = f16_from_f32(0.0);
                sA[dst + 1] = f16_from_f32(0.0);
                sA[dst + 2] = f16_from_f32(0.0);
                sA[dst + 3] = f16_from_f32(0.0);
            }
        }

        // Cooperative 128-bit load of W_down[32x64] (512 Vec4s = 4 Vec4s/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let br: u32 = idx >> 4;  // 0..31
            let bc4: u32 = idx & 15; // 0..15
            let v: Vec4 = w_down[w_exp_v4 + (k0 + br) * 64 + d_base_v4 + bc4];
            let dst: u32 = br * 72 + bc4 * 4;
            sB[dst + 0] = f16_from_f32(v.x);
            sB[dst + 1] = f16_from_f32(v.y);
            sB[dst + 2] = f16_from_f32(v.z);
            sB[dst + 3] = f16_from_f32(v.w);
        }

        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        coop_load_a_row(a0, sA, warp_a_off + 0, 40);
        coop_load_a_row(a1, sA, warp_a_off + 16, 40);

        var bM: CoopMatB = coop_init_b();
        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);   c0 = coop_mma(a0, bM, c0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72);  c0 = coop_mma(a1, bM, c0);
        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); c1 = coop_mma(a1, bM, c1);
        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  c2 = coop_mma(a0, bM, c2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); c2 = coop_mma(a1, bM, c2);
        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  c3 = coop_mma(a0, bM, c3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); c3 = coop_mma(a1, bM, c3);

        gpu_barrier();
    }

    let warp_o_off: u32 = ly * 16 * 68;
    coop_store_c_row(c0, sO, warp_o_off + 0, 68);
    coop_store_c_row(c1, sO, warp_o_off + 16, 68);
    coop_store_c_row(c2, sO, warp_o_off + 32, 68);
    coop_store_c_row(c3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    for r in 0..8 {
        let idx: u32 = (r as u32) * 128 + tid;
        let row: u32 = idx >> 4;  // 0..63
        let c4: u32 = idx & 15;   // 0..15
        let mr: u32 = m_base + row;
        if mr < e_cnt {
            let sb: u32 = row * 68 + c4 * 4;
            y_slot[(e_off + mr) * 64 + d_base_v4 + c4] = vec4(
                sO[sb + 0], sO[sb + 1], sO[sb + 2], sO[sb + 3]
            );
        }
    }
}
