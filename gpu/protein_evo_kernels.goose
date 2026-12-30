// Idiomatic Goose GPU kernels for AlphaFold2/3 Evoformer Triangle Multiplicative Update.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/protein_evo` core.
//
// Fuses 32x64 `Vec4` batched triangle contraction `O[c, i, j] = sum_k A[c, i, k] * B_T[c, k, j]`
// directly with AnTT-verified output gating (`evo_sigmoid_pade`) and residual update
// (`evo_res_update`) in registers — eliminating the intermediate `O` VRAM round-trip!

import gpu_lang;
import evo_core from "../examples/protein_evo";

// 1. Fused Vec4 AnTT-verified gated projections for both A and B_T in a single pass
fn evo_gate_ab_v4(
    x_a: const Vec4[:],
    g_a: const Vec4[:],
    x_bt: const Vec4[:],
    g_bt: const Vec4[:],
    a_out: distinct Vec4[:],
    bt_out: distinct Vec4[:],
) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..x_a.len {
        let xa: Vec4 = x_a[i];
        let ga: Vec4 = g_a[i];
        a_out[i] = vec4(
            evo_gate_proj(xa.x, ga.x),
            evo_gate_proj(xa.y, ga.y),
            evo_gate_proj(xa.z, ga.z),
            evo_gate_proj(xa.w, ga.w),
        );
        let xb: Vec4 = x_bt[i];
        let gb: Vec4 = g_bt[i];
        bt_out[i] = vec4(
            evo_gate_proj(xb.x, gb.x),
            evo_gate_proj(xb.y, gb.y),
            evo_gate_proj(xb.z, gb.z),
            evo_gate_proj(xb.w, gb.w),
        );
    }
}

// 2. Fused 32x64 Vec4 Batched Triangle Contraction + Output Gate + Residual Update!
//    Grid: (N/64, N/32, C) = (4, 8, 128) = 4,096 workgroups (saturates all 84 SMs on RTX 5080!).
//    cfg = [N, C] (N = 256 -> N4 = 64, C = 128)
fn evo_tri_mul_fused(
    A: const Vec4[:],      // [C, N, N/4]
    BT: const Vec4[:],     // [C, N, N/4]
    Z_in: const Vec4[:],   // [C, N, N/4]
    G_out: const Vec4[:],  // [C, N, N/4]
    cfg: const u32[:],
    Z_out: Vec4[:],        // [C, N, N/4]
) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256]; // 32 rows x 8 vec4 (K_TILE = 32)
    var sB: Vec4[512] = [vec4_splat(0.0); 512]; // 32 K x 16 vec4 (64 cols)

    let N: u32 = cfg[0];
    let N4: u32 = N >> 2;
    let ch: u32 = gpu_wg_z();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 16 + lx;
    let row0: u32 = gpu_wg_y() * 32;
    let col4: u32 = gpu_wg_x() * 16 + lx;
    let cbase4: u32 = ch * N * N4;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);

    let a_r: u32 = tid >> 3;
    let a_k4: u32 = tid & 7;
    var kt: u32 = 0;
    while kt < N {
        let kt4: u32 = kt >> 2;
        sA[a_r * 8 + a_k4]        = A[cbase4 + (row0 + a_r) * N4 + kt4 + a_k4];
        sA[(a_r + 16) * 8 + a_k4] = A[cbase4 + (row0 + a_r + 16) * N4 + kt4 + a_k4];

        let b_base0: u32 = cbase4 + (kt + ly) * N4 + col4;
        sB[ly * 16 + lx]        = BT[b_base0];
        sB[(ly + 8) * 16 + lx]  = BT[b_base0 + 8 * N4];
        sB[(ly + 16) * 16 + lx] = BT[b_base0 + 16 * N4];
        sB[(ly + 24) * 16 + lx] = BT[b_base0 + 24 * N4];
        gpu_barrier();

        for k4 in 0..8 {
            let kb: u32 = ((k4 as u32) << 6) + lx;
            let b0: Vec4 = sB[kb];
            let b1: Vec4 = sB[kb + 16];
            let b2: Vec4 = sB[kb + 32];
            let b3: Vec4 = sB[kb + 48];

            let ab0: u32 = (ly * 4) * 8 + (k4 as u32);
            let a0: Vec4 = sA[ab0];
            let a1: Vec4 = sA[ab0 + 8];
            let a2: Vec4 = sA[ab0 + 16];
            let a3: Vec4 = sA[ab0 + 24];

            c0 = vec4_fma(a0.x, b0, vec4_fma(a0.y, b1, vec4_fma(a0.z, b2, vec4_fma(a0.w, b3, c0))));
            c1 = vec4_fma(a1.x, b0, vec4_fma(a1.y, b1, vec4_fma(a1.z, b2, vec4_fma(a1.w, b3, c1))));
            c2 = vec4_fma(a2.x, b0, vec4_fma(a2.y, b1, vec4_fma(a2.z, b2, vec4_fma(a2.w, b3, c2))));
            c3 = vec4_fma(a3.x, b0, vec4_fma(a3.y, b1, vec4_fma(a3.z, b2, vec4_fma(a3.w, b3, c3))));
        }
        gpu_barrier();
        kt += 32;
    }

    // Fused scale (1/N) + AnTT-verified output gate + residual update in registers!
    let inv_n: f32 = 1.0 / N;
    let rp: u32 = row0 + ly * 4;
    let o0: u32 = cbase4 + rp * N4 + col4;
    let o1: u32 = o0 + N4;
    let o2: u32 = o1 + N4;
    let o3: u32 = o2 + N4;

    let z0: Vec4 = Z_in[o0]; let g0: Vec4 = G_out[o0];
    let z1: Vec4 = Z_in[o1]; let g1: Vec4 = G_out[o1];
    let z2: Vec4 = Z_in[o2]; let g2: Vec4 = G_out[o2];
    let z3: Vec4 = Z_in[o3]; let g3: Vec4 = G_out[o3];

    Z_out[o0] = vec4(
        evo_res_update(z0.x, c0.x * inv_n, evo_sigmoid_pade(g0.x)),
        evo_res_update(z0.y, c0.y * inv_n, evo_sigmoid_pade(g0.y)),
        evo_res_update(z0.z, c0.z * inv_n, evo_sigmoid_pade(g0.z)),
        evo_res_update(z0.w, c0.w * inv_n, evo_sigmoid_pade(g0.w)),
    );
    Z_out[o1] = vec4(
        evo_res_update(z1.x, c1.x * inv_n, evo_sigmoid_pade(g1.x)),
        evo_res_update(z1.y, c1.y * inv_n, evo_sigmoid_pade(g1.y)),
        evo_res_update(z1.z, c1.z * inv_n, evo_sigmoid_pade(g1.z)),
        evo_res_update(z1.w, c1.w * inv_n, evo_sigmoid_pade(g1.w)),
    );
    Z_out[o2] = vec4(
        evo_res_update(z2.x, c2.x * inv_n, evo_sigmoid_pade(g2.x)),
        evo_res_update(z2.y, c2.y * inv_n, evo_sigmoid_pade(g2.y)),
        evo_res_update(z2.z, c2.z * inv_n, evo_sigmoid_pade(g2.z)),
        evo_res_update(z2.w, c2.w * inv_n, evo_sigmoid_pade(g2.w)),
    );
    Z_out[o3] = vec4(
        evo_res_update(z3.x, c3.x * inv_n, evo_sigmoid_pade(g3.x)),
        evo_res_update(z3.y, c3.y * inv_n, evo_sigmoid_pade(g3.y)),
        evo_res_update(z3.z, c3.z * inv_n, evo_sigmoid_pade(g3.z)),
        evo_res_update(z3.w, c3.w * inv_n, evo_sigmoid_pade(g3.w)),
    );
}
