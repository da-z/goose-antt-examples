// Idiomatic Goose GPU kernel: Blackwell Tensor Core AlphaFold2/3 Evoformer Triangle Update.
//
// 100% pure, `goose check`-verified Goose -> Vulkan 1.3 SPIR-V (`goose-antt compile-gpu`),
// ZERO hand-written GLSL, calling AnTT-verified `examples/protein_evo` kernels
// (`evo_sigmoid_pade`, `evo_res_update`) in the fused register epilogue!
//
// Architecture (64x64 output tile, K_TILE = 32, 4 warps = 128 threads, 26.5 KB SMEM -> 3 WGs/SM):
//   - Grid: (N/64, N/64, C) = (4, 4, 128) = 2,048 workgroups
//   - 8 HMMA.161616.F32 per warp per K-tile; c0..c3 stay pinned in Tensor Core registers
//   - Fused epilogue applies AnTT-verified output gate + residual update (zero O VRAM round-trip!)

import gpu_lang;
import evo_core from "../examples/protein_evo";

// Fused 64x64 Blackwell Tensor Core Batched Triangle Contraction + Output Gate + Residual Update!
// Grid: (N/64, N/64, C), Workgroup: (32, 4, 1).
// cfg = [N, C]
fn evo_tri_mul_tc(
    A: const Vec4[:],      // [C, N, N/4]
    BT: const Vec4[:],     // [C, N, N/4]
    Z_in: const Vec4[:],   // [C, N, N/4]
    G_out: const Vec4[:],  // [C, N, N/4]
    cfg: const u32[:],
    Z_out: Vec4[:],        // [C, N, N/4]
) {
    gpu_workgroup(32, 4, 1);
    var sA: F16[2560] = [f16_from_f32(0.0); 2560]; // 64 x 40 F16 (5 KB, padded stride 40)
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.5 KB, padded stride 72)
    var sO: f32[4352] = [0.0; 4352];               // 64 x 68 f32 (17 KB, padded stride 68)

    let N: u32 = cfg[0];
    let N4: u32 = N >> 2;
    let ch: u32 = gpu_wg_z();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx; // 0..127
    let row0: u32 = gpu_wg_y() * 64;
    let col0_v4: u32 = gpu_wg_x() * 16; // 64 floats = 16 Vec4s
    let cbase: u32 = ch * N * N4;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    var c2: CoopMatC = coop_zero_c();
    var c3: CoopMatC = coop_zero_c();

    let n_k_tiles: u32 = N >> 5; // N / 32
    let warp_a_off: u32 = ly * 16 * 40;

    for kt in 0..n_k_tiles {
        let k0: u32 = kt * 32;
        let k0_v4: u32 = k0 >> 2;

        // Cooperative coalesced 128-bit load of A[64x32] (512 Vec4s = 4 Vec4s/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let ar: u32 = idx >> 3;      // 0..63
            let ac4: u32 = idx & 7;      // 0..7 (x4 = 0..28)
            let v: Vec4 = A[cbase + (row0 + ar) * N4 + k0_v4 + ac4];
            let dst: u32 = ar * 40 + ac4 * 4;
            sA[dst + 0] = f16_from_f32(v.x);
            sA[dst + 1] = f16_from_f32(v.y);
            sA[dst + 2] = f16_from_f32(v.z);
            sA[dst + 3] = f16_from_f32(v.w);
        }

        // Cooperative coalesced 128-bit load of BT[32x64] (512 Vec4s = 4 Vec4s/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 128 + tid;
            let br: u32 = idx >> 4;      // 0..31
            let bc4: u32 = idx & 15;     // 0..15 (x4 = 0..60)
            let v: Vec4 = BT[cbase + (k0 + br) * N4 + col0_v4 + bc4];
            let dst: u32 = br * 72 + bc4 * 4;
            sB[dst + 0] = f16_from_f32(v.x);
            sB[dst + 1] = f16_from_f32(v.y);
            sB[dst + 2] = f16_from_f32(v.z);
            sB[dst + 3] = f16_from_f32(v.w);
        }

        gpu_barrier();

        // 8 Blackwell Tensor Core HMMA.161616.F32 instructions per warp!
        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        coop_load_a_row(a0, sA, warp_a_off + 0, 40);
        coop_load_a_row(a1, sA, warp_a_off + 16, 40);

        var bM: CoopMatB = coop_init_b();
        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);  c0 = coop_mma(a0, bM, c0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72); c0 = coop_mma(a1, bM, c0);

        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); c1 = coop_mma(a1, bM, c1);

        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  c2 = coop_mma(a0, bM, c2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); c2 = coop_mma(a1, bM, c2);

        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  c3 = coop_mma(a0, bM, c3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); c3 = coop_mma(a1, bM, c3);

        gpu_barrier();
    }

    // Store final FP32 accumulators ONCE into sO and apply fused AnTT-verified epilogue!
    let warp_o_off: u32 = ly * 16 * 68;
    coop_store_c_row(c0, sO, warp_o_off + 0, 68);
    coop_store_c_row(c1, sO, warp_o_off + 16, 68);
    coop_store_c_row(c2, sO, warp_o_off + 32, 68);
    coop_store_c_row(c3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    let nf: f32 = N;
    let inv_n: f32 = 1.0 / nf;
    for r in 0..8 {
        let idx: u32 = (r as u32) * 128 + tid;
        let row: u32 = idx >> 4;     // 0..63
        let c4: u32 = idx & 15;      // 0..15
        let g_idx: u32 = cbase + (row0 + row) * N4 + col0_v4 + c4;
        let zi: Vec4 = Z_in[g_idx];
        let go: Vec4 = G_out[g_idx];
        let sb: u32 = row * 68 + c4 * 4;
        Z_out[g_idx] = vec4(
            evo_res_update(zi.x, sO[sb + 0] * inv_n, evo_sigmoid_pade(go.x)),
            evo_res_update(zi.y, sO[sb + 1] * inv_n, evo_sigmoid_pade(go.y)),
            evo_res_update(zi.z, sO[sb + 2] * inv_n, evo_sigmoid_pade(go.z)),
            evo_res_update(zi.w, sO[sb + 3] * inv_n, evo_sigmoid_pade(go.w)),
        );
    }
}
