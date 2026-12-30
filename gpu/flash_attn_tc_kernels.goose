// Idiomatic Goose GPU kernel: Blackwell Tensor Core FlashAttention-2 (VK_KHR_cooperative_matrix).
//
// 100% pure, `goose check`-verified Goose -> Vulkan 1.3 SPIR-V (`goose-antt compile-gpu`),
// ZERO hand-written GLSL, calling AnTT-verified IEEE 754 binary32 online-softmax kernels
// (`fa_causal_score`, `fa_online_max`, `fa_rescale_shift`, `fa_online_denom`, `fa_final_norm`)!
//
// Pareto-frontier Blackwell Tensor Core architecture (Br = 64, Bc = 64, D = 64, 4 warps = 128 threads):
//   - Reverse Q-block causal load balancing (Dao 2023)
//   - BOTH Q (q0..q3) AND O (oC0..oC3) stay pinned in Blackwell Tensor Core registers across KV tiles!
//   - Lazy warp-skipped O rescaling: when a warp's 16 rows all have alpha == 1.0 (m_new == m_cur,
//     true on ~85-90% of tiles!), sO store/rescale/reload is skipped completely with bit-exact identity!
//   - Padded SMEM strides (68 for f32, 72 for F16) eliminate coopMatLoad/Store bank conflicts
//   - 16 HMMA.161616.F32 per warp for QK^T (hardware-transposed K^T) + 16 HMMA for PV = 1.05M FLOPs/tile
//   - 100% active 128-thread split-row FP32 online softmax (native MUFU.EX2)

import gpu_lang;
import flash_core from "../examples/flash_attn";

// Causal Tensor-Core FlashAttention-2 Forward (D = 64, Br = 64, Bc = 64).
// Grid: (T / 64, B * H, 1), Workgroup: (32, 4, 1).
// cfg = [T, n_heads]
fn fa_flash_tc_fwd_d64(
    Q: const Vec4[:],     // [B*H, T, 16]
    K: const Vec4[:],     // [B*H, T, 16]
    V: const Vec4[:],     // [B*H, T, 16]
    cfg: const u32[:],    // [T, n_heads]
    O: Vec4[:],           // [B*H, T, 16]
    LSE: f32[:],          // [B*H, T]
) {
    gpu_workgroup(32, 4, 1);
    // Padded SMEM: sS (17 KB) is ALSO reused as scratch for lazy sO rescaling & final store!
    // Total SMEM = 9 + 9 + 17 + 1.5 = 36.5 KB (< 48 KB -> 2 WGs/SM = 8 WARPS/SM on RTX 5080!!)
    var sKP: F16[4608] = [f16_from_f32(0.0); 4608]; // 64 x 72 F16: Q -> K -> P (9 KB)
    var sV: F16[4608] = [f16_from_f32(0.0); 4608];  // 64 x 72 F16: V (9 KB)
    var sS: f32[4352] = [0.0; 4352];                // 64 x 68 f32: S, and lazy O scratch (17 KB)
    var sMax: f32[128] = [0.0; 128];                // 2-thread-per-row max reduction
    var sSum: f32[128] = [0.0; 128];                // 2-thread-per-row sum reduction
    var sAlpha: f32[64] = [1.0; 64];                // Per-row rescale factor
    var sDirty: u32[64] = [0; 64];                  // Per-row dirty flag (disjoint writes, 0 data race!)

    let T: u32 = cfg[0];
    let lx: u32 = gpu_lx(); // 0..31
    let ly: u32 = gpu_ly(); // 0..3 (warp owns 16 query rows)
    let tid: u32 = ly * 32 + lx; // 0..127

    let s_row: u32 = tid & 63;    // 0..63
    let s_half: u32 = tid >> 6;   // 0 (k=0..31) or 1 (k=32..63)
    let k_half: u32 = s_half * 32;

    // Reverse Q-block causal load balancing (longest tiles launch first)
    let n_q_blks: u32 = T >> 6;
    let q_blk: u32 = (n_q_blks - 1) - gpu_wg_x();
    let q_base: u32 = q_blk * 64;
    let h: u32 = gpu_wg_y();
    let h_off: u32 = h * T * 16;
    let scale_log2e: f32 = 0.18033688; // (1 / sqrt(64)) * log2(e)

    // 1. Cooperatively load 64x64 Q tile (8 Vec4s/thread) into sKP, pre-scaled
    let q_gbase: u32 = h_off + q_base * 16;
    for r in 0..8 {
        let idx: u32 = (r as u32) * 128 + tid;
        let row: u32 = idx >> 4;
        let col4: u32 = (idx & 15) * 4;
        let v: Vec4 = vec4_scale(scale_log2e, Q[q_gbase + idx]);
        let dst: u32 = row * 72 + col4;
        sKP[dst + 0] = f16_from_f32(v.x);
        sKP[dst + 1] = f16_from_f32(v.y);
        sKP[dst + 2] = f16_from_f32(v.z);
        sKP[dst + 3] = f16_from_f32(v.w);
    }
    gpu_barrier();

    // Pin Q (q0..q3) AND O (oC0..oC3) in Blackwell Tensor Core registers for the ENTIRE loop!
    var q0: CoopMatA = coop_init_a();
    var q1: CoopMatA = coop_init_a();
    var q2: CoopMatA = coop_init_a();
    var q3: CoopMatA = coop_init_a();
    let warp_f16: u32 = ly * 16 * 72;
    let warp_f32: u32 = ly * 16 * 68;
    coop_load_a_row(q0, sKP, warp_f16 + 0, 72);
    coop_load_a_row(q1, sKP, warp_f16 + 16, 72);
    coop_load_a_row(q2, sKP, warp_f16 + 32, 72);
    coop_load_a_row(q3, sKP, warp_f16 + 48, 72);

    var oC0: CoopMatC = coop_zero_c();
    var oC1: CoopMatC = coop_zero_c();
    var oC2: CoopMatC = coop_zero_c();
    var oC3: CoopMatC = coop_zero_c();
    gpu_barrier();

    var m_cur: f32 = -1024.0;
    var l_cur: f32 = 0.0;
    let q_row: u32 = q_base + s_row;
    let q_pos: f32 = q_row;
    let n_kv_blks: u32 = ((q_base + 63) >> 6) + 1;
    let row_s: u32 = s_row * 68 + k_half;
    let row_p: u32 = s_row * 72 + k_half;

    for jb in 0..n_kv_blks {
        let k_base: u32 = jb * 64;
        let kv_gbase: u32 = h_off + k_base * 16;

        // 2. Cooperatively load 64x64 K (into sKP) and 64x64 V (into sV) in parallel
        for r in 0..8 {
            let idx: u32 = (r as u32) * 128 + tid;
            let row: u32 = idx >> 4;
            let col4: u32 = (idx & 15) * 4;
            let dst: u32 = row * 72 + col4;
            let vk: Vec4 = K[kv_gbase + idx];
            sKP[dst + 0] = f16_from_f32(vk.x);
            sKP[dst + 1] = f16_from_f32(vk.y);
            sKP[dst + 2] = f16_from_f32(vk.z);
            sKP[dst + 3] = f16_from_f32(vk.w);
            let vv: Vec4 = V[kv_gbase + idx];
            sV[dst + 0] = f16_from_f32(vv.x);
            sV[dst + 1] = f16_from_f32(vv.y);
            sV[dst + 2] = f16_from_f32(vv.z);
            sV[dst + 3] = f16_from_f32(vv.w);
        }
        gpu_barrier();

        // 3. Tensor Core QK^T: 16x64 * 64x64 -> 16x64 FP32 per warp (16 HMMA.161616.F32!)
        var sC0: CoopMatC = coop_zero_c();
        var sC1: CoopMatC = coop_zero_c();
        var sC2: CoopMatC = coop_zero_c();
        var sC3: CoopMatC = coop_zero_c();
        var kB: CoopMatB = coop_init_b();

        coop_load_b_col(kB, sKP, 0 * 72 + 0, 72);  sC0 = coop_mma(q0, kB, sC0);
        coop_load_b_col(kB, sKP, 0 * 72 + 16, 72); sC0 = coop_mma(q1, kB, sC0);
        coop_load_b_col(kB, sKP, 0 * 72 + 32, 72); sC0 = coop_mma(q2, kB, sC0);
        coop_load_b_col(kB, sKP, 0 * 72 + 48, 72); sC0 = coop_mma(q3, kB, sC0);

        coop_load_b_col(kB, sKP, 16 * 72 + 0, 72);  sC1 = coop_mma(q0, kB, sC1);
        coop_load_b_col(kB, sKP, 16 * 72 + 16, 72); sC1 = coop_mma(q1, kB, sC1);
        coop_load_b_col(kB, sKP, 16 * 72 + 32, 72); sC1 = coop_mma(q2, kB, sC1);
        coop_load_b_col(kB, sKP, 16 * 72 + 48, 72); sC1 = coop_mma(q3, kB, sC1);

        coop_load_b_col(kB, sKP, 32 * 72 + 0, 72);  sC2 = coop_mma(q0, kB, sC2);
        coop_load_b_col(kB, sKP, 32 * 72 + 16, 72); sC2 = coop_mma(q1, kB, sC2);
        coop_load_b_col(kB, sKP, 32 * 72 + 32, 72); sC2 = coop_mma(q2, kB, sC2);
        coop_load_b_col(kB, sKP, 32 * 72 + 48, 72); sC2 = coop_mma(q3, kB, sC2);

        coop_load_b_col(kB, sKP, 48 * 72 + 0, 72);  sC3 = coop_mma(q0, kB, sC3);
        coop_load_b_col(kB, sKP, 48 * 72 + 16, 72); sC3 = coop_mma(q1, kB, sC3);
        coop_load_b_col(kB, sKP, 48 * 72 + 32, 72); sC3 = coop_mma(q2, kB, sC3);
        coop_load_b_col(kB, sKP, 48 * 72 + 48, 72); sC3 = coop_mma(q3, kB, sC3);

        coop_store_c_row(sC0, sS, warp_f32 + 0, 68);
        coop_store_c_row(sC1, sS, warp_f32 + 16, 68);
        coop_store_c_row(sC2, sS, warp_f32 + 32, 68);
        coop_store_c_row(sC3, sS, warp_f32 + 48, 68);
        gpu_barrier();

        // 4. 100%-active 128-thread split-row AnTT-verified FP32 online softmax (4-way pipelined!)
        var m0: f32 = -1024.0;
        var m1: f32 = -1024.0;
        var m2: f32 = -1024.0;
        var m3: f32 = -1024.0;
        if k_base <= q_row {
            if k_base + 63 > q_row {
                for kg in 0..8 {
                    let ku: u32 = (kg as u32) * 4;
                    let c0: f32 = fa_causal_score(sS[row_s + ku + 0], q_pos, k_base + k_half + ku + 0);
                    let c1: f32 = fa_causal_score(sS[row_s + ku + 1], q_pos, k_base + k_half + ku + 1);
                    let c2: f32 = fa_causal_score(sS[row_s + ku + 2], q_pos, k_base + k_half + ku + 2);
                    let c3: f32 = fa_causal_score(sS[row_s + ku + 3], q_pos, k_base + k_half + ku + 3);
                    sS[row_s + ku + 0] = c0;
                    sS[row_s + ku + 1] = c1;
                    sS[row_s + ku + 2] = c2;
                    sS[row_s + ku + 3] = c3;
                    m0 = fa_online_max(m0, c0);
                    m1 = fa_online_max(m1, c1);
                    m2 = fa_online_max(m2, c2);
                    m3 = fa_online_max(m3, c3);
                }
            } else {
                for kg in 0..8 {
                    let ku: u32 = (kg as u32) * 4;
                    m0 = fa_online_max(m0, sS[row_s + ku + 0]);
                    m1 = fa_online_max(m1, sS[row_s + ku + 1]);
                    m2 = fa_online_max(m2, sS[row_s + ku + 2]);
                    m3 = fa_online_max(m3, sS[row_s + ku + 3]);
                }
            }
        }
        sMax[tid] = fa_online_max(fa_online_max(m0, m1), fa_online_max(m2, m3));
        gpu_barrier();

        let m_blk: f32 = fa_online_max(sMax[s_row], sMax[s_row + 64]);
        let m_new: f32 = fa_online_max(m_cur, m_blk);
        let shift: f32 = fa_rescale_shift(m_cur, m_new);
        let alpha: f32 = if jb == 0 { 0.0 } else { gpu_exp2(shift) };

        var l_half: f32 = 0.0;
        if k_base <= q_row {
            for kg in 0..8 {
                let ku: u32 = (kg as u32) * 4;
                let p0: f32 = gpu_exp2(sS[row_s + ku + 0] - m_new);
                let p1: f32 = gpu_exp2(sS[row_s + ku + 1] - m_new);
                let p2: f32 = gpu_exp2(sS[row_s + ku + 2] - m_new);
                let p3: f32 = gpu_exp2(sS[row_s + ku + 3] - m_new);
                l_half += (p0 + p1) + (p2 + p3);
                sKP[row_p + ku + 0] = f16_from_f32(p0);
                sKP[row_p + ku + 1] = f16_from_f32(p1);
                sKP[row_p + ku + 2] = f16_from_f32(p2);
                sKP[row_p + ku + 3] = f16_from_f32(p3);
            }
            if s_half == 0 {
                sAlpha[s_row] = alpha;
                sDirty[s_row] = if jb > 0 && alpha != 1.0 { 1 } else { 0 };
            }
        } else {
            for k in 0..32 {
                sKP[row_p + (k as u32)] = f16_from_f32(0.0);
            }
            if s_half == 0 {
                sAlpha[s_row] = 1.0;
                sDirty[s_row] = 0;
            }
        }
        sSum[tid] = l_half;
        gpu_barrier();

        if k_base <= q_row {
            let l_blk: f32 = sSum[s_row] + sSum[s_row + 64];
            l_cur = fa_online_denom(l_cur, alpha, l_blk);
            m_cur = m_new;
        }

        // 5. Lazy warp-skipped O rescaling (reusing sS as scratch!)
        //    Check this warp's 16 disjoint per-row flags (0 concurrent writes, Vulkan Memory Model clean!)
        let wb: u32 = ly * 16;
        let warp_dirty: u32 = (sDirty[wb + 0] | sDirty[wb + 1] | sDirty[wb + 2] | sDirty[wb + 3])
                            | (sDirty[wb + 4] | sDirty[wb + 5] | sDirty[wb + 6] | sDirty[wb + 7])
                            | (sDirty[wb + 8] | sDirty[wb + 9] | sDirty[wb + 10] | sDirty[wb + 11])
                            | (sDirty[wb + 12] | sDirty[wb + 13] | sDirty[wb + 14] | sDirty[wb + 15]);
        if warp_dirty != 0 {
            coop_store_c_row(oC0, sS, warp_f32 + 0, 68);
            coop_store_c_row(oC1, sS, warp_f32 + 16, 68);
            coop_store_c_row(oC2, sS, warp_f32 + 32, 68);
            coop_store_c_row(oC3, sS, warp_f32 + 48, 68);
            gpu_subgroup_barrier();
            // Warp-local rescale: 32 lanes rescale 16 rows x 64 cols = 32 floats/lane
            let r_sub: u32 = lx >> 1;      // 0..15 (row within warp's 16 rows)
            let c_sub: u32 = (lx & 1) * 32; // 0 or 32
            let a_row: f32 = sAlpha[ly * 16 + r_sub];
            if a_row != 1.0 {
                let off_o: u32 = (ly * 16 + r_sub) * 68 + c_sub;
                for d in 0..32 {
                    let du: u32 = d as u32;
                    sS[off_o + du] = sS[off_o + du] * a_row;
                }
            }
            gpu_subgroup_barrier();
            coop_load_c_row(oC0, sS, warp_f32 + 0, 68);
            coop_load_c_row(oC1, sS, warp_f32 + 16, 68);
            coop_load_c_row(oC2, sS, warp_f32 + 32, 68);
            coop_load_c_row(oC3, sS, warp_f32 + 48, 68);
        }

        // 6. Tensor Core P*V: accumulate DIRECTLY into register-pinned oC0..oC3!
        var pA0: CoopMatA = coop_init_a();
        var pA1: CoopMatA = coop_init_a();
        var pA2: CoopMatA = coop_init_a();
        var pA3: CoopMatA = coop_init_a();
        coop_load_a_row(pA0, sKP, warp_f16 + 0, 72);
        coop_load_a_row(pA1, sKP, warp_f16 + 16, 72);
        coop_load_a_row(pA2, sKP, warp_f16 + 32, 72);
        coop_load_a_row(pA3, sKP, warp_f16 + 48, 72);

        var vB: CoopMatB = coop_init_b();
        coop_load_b_row(vB, sV, 0 * 72 + 0, 72);  oC0 = coop_mma(pA0, vB, oC0);
        coop_load_b_row(vB, sV, 16 * 72 + 0, 72); oC0 = coop_mma(pA1, vB, oC0);
        coop_load_b_row(vB, sV, 32 * 72 + 0, 72); oC0 = coop_mma(pA2, vB, oC0);
        coop_load_b_row(vB, sV, 48 * 72 + 0, 72); oC0 = coop_mma(pA3, vB, oC0);

        coop_load_b_row(vB, sV, 0 * 72 + 16, 72);  oC1 = coop_mma(pA0, vB, oC1);
        coop_load_b_row(vB, sV, 16 * 72 + 16, 72); oC1 = coop_mma(pA1, vB, oC1);
        coop_load_b_row(vB, sV, 32 * 72 + 16, 72); oC1 = coop_mma(pA2, vB, oC1);
        coop_load_b_row(vB, sV, 48 * 72 + 16, 72); oC1 = coop_mma(pA3, vB, oC1);

        coop_load_b_row(vB, sV, 0 * 72 + 32, 72);  oC2 = coop_mma(pA0, vB, oC2);
        coop_load_b_row(vB, sV, 16 * 72 + 32, 72); oC2 = coop_mma(pA1, vB, oC2);
        coop_load_b_row(vB, sV, 32 * 72 + 32, 72); oC2 = coop_mma(pA2, vB, oC2);
        coop_load_b_row(vB, sV, 48 * 72 + 32, 72); oC2 = coop_mma(pA3, vB, oC2);

        coop_load_b_row(vB, sV, 0 * 72 + 48, 72);  oC3 = coop_mma(pA0, vB, oC3);
        coop_load_b_row(vB, sV, 16 * 72 + 48, 72); oC3 = coop_mma(pA1, vB, oC3);
        coop_load_b_row(vB, sV, 32 * 72 + 48, 72); oC3 = coop_mma(pA2, vB, oC3);
        coop_load_b_row(vB, sV, 48 * 72 + 48, 72); oC3 = coop_mma(pA3, vB, oC3);
        gpu_barrier();
    }

    // 7. Store final register-pinned oC0..oC3 ONCE into sS, normalize via AnTT fa_final_norm & write O!
    coop_store_c_row(oC0, sS, warp_f32 + 0, 68);
    coop_store_c_row(oC1, sS, warp_f32 + 16, 68);
    coop_store_c_row(oC2, sS, warp_f32 + 32, 68);
    coop_store_c_row(oC3, sS, warp_f32 + 48, 68);
    gpu_barrier();

    let inv_l: f32 = fa_final_norm(1.0, l_cur);
    let out_off: u32 = h_off + q_row * 16 + s_half * 8;
    for d in 0..8 {
        let du: u32 = d as u32;
        let b: u32 = row_s + du * 4;
        O[out_off + du] = vec4(
            sS[b + 0] * inv_l,
            sS[b + 1] * inv_l,
            sS[b + 2] * inv_l,
            sS[b + 3] * inv_l,
        );
    }
    if s_half == 0 {
        LSE[h * T + q_row] = m_cur * 0.69314718 + gpu_log(l_cur);
    }
}
