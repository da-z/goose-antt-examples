// Idiomatic Goose GPU kernel for Online-Softmax FlashAttention-2 (Dao 2023).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/flash_attn` core.
//
// Pareto-frontier strict-FP32 O(T * D) FlashAttention-2 (Br = 64, Bc = 16, D = 64):
//   - Reverse Q-block causal load balancing (longest tiles launch first, eliminating tail effect)
//   - Only 8 KB SMEM total (sK[256] + sV[256], ZERO sP SMEM traffic: s0..s15 stay in registers!)
//   - Native MUFU.EX2 (`gpu_exp2`) with pre-scaled Q (scale * log2(e)), matching Dao (2023)
//   - k-outer interleaved PV FMA (64 independent FMA chains per k, zero 4-cycle FMA stalls!)
//   - Cooperative coalesced 128-bit Vec4 loads (4 Vec4s of K + 4 Vec4s of V per thread)
//   - Zero softmax barriers: each thread owns 1 query row in registers (q0..q15, o0..o15)
//   - Calls AnTT-verified fa_causal_score, fa_online_max, fa_rescale_shift,
//     fa_online_denom, and fa_final_norm directly in the GPU kernel!

import gpu_lang;
import flash_core from "../examples/flash_attn";

// Causal FlashAttention-2 Forward (D = 64, Br = 64, Bc = 16).
// Grid: (T / 64, B * H, 1), Workgroup: (64, 1, 1).
// cfg = [T, n_heads]
fn fa_flash_fwd_d64(
    Q: const Vec4[:],     // [B*H, T, 16]
    K: const Vec4[:],     // [B*H, T, 16]
    V: const Vec4[:],     // [B*H, T, 16]
    cfg: const u32[:],    // [T, n_heads]
    O: Vec4[:],           // [B*H, T, 16]
    LSE: f32[:],          // [B*H, T]
) {
    gpu_workgroup(64, 1, 1);
    var sK: Vec4[256] = [vec4_splat(0.0); 256]; // Bc=16 x 16 Vec4 (4 KB)
    var sV: Vec4[256] = [vec4_splat(0.0); 256]; // Bc=16 x 16 Vec4 (4 KB)

    let T: u32 = cfg[0];
    let lx: u32 = gpu_lx();
    // Reverse Q-block scheduling: longest causal workgroups launch first (Dao 2023)
    let n_q_blks: u32 = T >> 6;
    let q_blk: u32 = (n_q_blks - 1) - gpu_wg_x();
    let q_base: u32 = q_blk * 64;
    let q: u32 = q_base + lx;
    let h: u32 = gpu_wg_y();
    let h_off: u32 = h * T * 16;
    let q_off: u32 = h_off + q * 16;
    // Pre-scale Q by (1/sqrt(64)) * log2(e) so exp2(dot) == exp(dot / sqrt(64))
    let scale_log2e: f32 = 0.18033688;

    let q0: Vec4 = vec4_scale(scale_log2e, Q[q_off + 0]);
    let q1: Vec4 = vec4_scale(scale_log2e, Q[q_off + 1]);
    let q2: Vec4 = vec4_scale(scale_log2e, Q[q_off + 2]);
    let q3: Vec4 = vec4_scale(scale_log2e, Q[q_off + 3]);
    let q4: Vec4 = vec4_scale(scale_log2e, Q[q_off + 4]);
    let q5: Vec4 = vec4_scale(scale_log2e, Q[q_off + 5]);
    let q6: Vec4 = vec4_scale(scale_log2e, Q[q_off + 6]);
    let q7: Vec4 = vec4_scale(scale_log2e, Q[q_off + 7]);
    let q8: Vec4 = vec4_scale(scale_log2e, Q[q_off + 8]);
    let q9: Vec4 = vec4_scale(scale_log2e, Q[q_off + 9]);
    let q10: Vec4 = vec4_scale(scale_log2e, Q[q_off + 10]);
    let q11: Vec4 = vec4_scale(scale_log2e, Q[q_off + 11]);
    let q12: Vec4 = vec4_scale(scale_log2e, Q[q_off + 12]);
    let q13: Vec4 = vec4_scale(scale_log2e, Q[q_off + 13]);
    let q14: Vec4 = vec4_scale(scale_log2e, Q[q_off + 14]);
    let q15: Vec4 = vec4_scale(scale_log2e, Q[q_off + 15]);

    var o0: Vec4 = vec4_splat(0.0);
    var o1: Vec4 = vec4_splat(0.0);
    var o2: Vec4 = vec4_splat(0.0);
    var o3: Vec4 = vec4_splat(0.0);
    var o4: Vec4 = vec4_splat(0.0);
    var o5: Vec4 = vec4_splat(0.0);
    var o6: Vec4 = vec4_splat(0.0);
    var o7: Vec4 = vec4_splat(0.0);
    var o8: Vec4 = vec4_splat(0.0);
    var o9: Vec4 = vec4_splat(0.0);
    var o10: Vec4 = vec4_splat(0.0);
    var o11: Vec4 = vec4_splat(0.0);
    var o12: Vec4 = vec4_splat(0.0);
    var o13: Vec4 = vec4_splat(0.0);
    var o14: Vec4 = vec4_splat(0.0);
    var o15: Vec4 = vec4_splat(0.0);

    var m_cur: f32 = -1024.0;
    var l_cur: f32 = 0.0;
    let q_pos: f32 = q;
    let n_kv_blks: u32 = ((q_base + 63) >> 4) + 1;

    for jb in 0..n_kv_blks {
        let k_base: u32 = jb * 16;
        let kv_gbase: u32 = h_off + k_base * 16;

        // Cooperative coalesced 128-bit load of 16 K rows and 16 V rows (4 Vec4s/thread)
        sK[lx] = K[kv_gbase + lx];
        sK[lx + 64] = K[kv_gbase + lx + 64];
        sK[lx + 128] = K[kv_gbase + lx + 128];
        sK[lx + 192] = K[kv_gbase + lx + 192];
        sV[lx] = V[kv_gbase + lx];
        sV[lx + 64] = V[kv_gbase + lx + 64];
        sV[lx + 128] = V[kv_gbase + lx + 128];
        sV[lx + 192] = V[kv_gbase + lx + 192];

        gpu_barrier();

        if k_base <= q {
            // Compute 16 scores in registers (zero sP SMEM traffic!)
            var s0: f32 = (vec4_dot(q0, sK[0]) + vec4_dot(q1, sK[1])) + (vec4_dot(q2, sK[2]) + vec4_dot(q3, sK[3])) + (vec4_dot(q4, sK[4]) + vec4_dot(q5, sK[5])) + (vec4_dot(q6, sK[6]) + vec4_dot(q7, sK[7])) + (vec4_dot(q8, sK[8]) + vec4_dot(q9, sK[9])) + (vec4_dot(q10, sK[10]) + vec4_dot(q11, sK[11])) + (vec4_dot(q12, sK[12]) + vec4_dot(q13, sK[13])) + (vec4_dot(q14, sK[14]) + vec4_dot(q15, sK[15]));
            var s1: f32 = (vec4_dot(q0, sK[16]) + vec4_dot(q1, sK[17])) + (vec4_dot(q2, sK[18]) + vec4_dot(q3, sK[19])) + (vec4_dot(q4, sK[20]) + vec4_dot(q5, sK[21])) + (vec4_dot(q6, sK[22]) + vec4_dot(q7, sK[23])) + (vec4_dot(q8, sK[24]) + vec4_dot(q9, sK[25])) + (vec4_dot(q10, sK[26]) + vec4_dot(q11, sK[27])) + (vec4_dot(q12, sK[28]) + vec4_dot(q13, sK[29])) + (vec4_dot(q14, sK[30]) + vec4_dot(q15, sK[31]));
            var s2: f32 = (vec4_dot(q0, sK[32]) + vec4_dot(q1, sK[33])) + (vec4_dot(q2, sK[34]) + vec4_dot(q3, sK[35])) + (vec4_dot(q4, sK[36]) + vec4_dot(q5, sK[37])) + (vec4_dot(q6, sK[38]) + vec4_dot(q7, sK[39])) + (vec4_dot(q8, sK[40]) + vec4_dot(q9, sK[41])) + (vec4_dot(q10, sK[42]) + vec4_dot(q11, sK[43])) + (vec4_dot(q12, sK[44]) + vec4_dot(q13, sK[45])) + (vec4_dot(q14, sK[46]) + vec4_dot(q15, sK[47]));
            var s3: f32 = (vec4_dot(q0, sK[48]) + vec4_dot(q1, sK[49])) + (vec4_dot(q2, sK[50]) + vec4_dot(q3, sK[51])) + (vec4_dot(q4, sK[52]) + vec4_dot(q5, sK[53])) + (vec4_dot(q6, sK[54]) + vec4_dot(q7, sK[55])) + (vec4_dot(q8, sK[56]) + vec4_dot(q9, sK[57])) + (vec4_dot(q10, sK[58]) + vec4_dot(q11, sK[59])) + (vec4_dot(q12, sK[60]) + vec4_dot(q13, sK[61])) + (vec4_dot(q14, sK[62]) + vec4_dot(q15, sK[63]));
            var s4: f32 = (vec4_dot(q0, sK[64]) + vec4_dot(q1, sK[65])) + (vec4_dot(q2, sK[66]) + vec4_dot(q3, sK[67])) + (vec4_dot(q4, sK[68]) + vec4_dot(q5, sK[69])) + (vec4_dot(q6, sK[70]) + vec4_dot(q7, sK[71])) + (vec4_dot(q8, sK[72]) + vec4_dot(q9, sK[73])) + (vec4_dot(q10, sK[74]) + vec4_dot(q11, sK[75])) + (vec4_dot(q12, sK[76]) + vec4_dot(q13, sK[77])) + (vec4_dot(q14, sK[78]) + vec4_dot(q15, sK[79]));
            var s5: f32 = (vec4_dot(q0, sK[80]) + vec4_dot(q1, sK[81])) + (vec4_dot(q2, sK[82]) + vec4_dot(q3, sK[83])) + (vec4_dot(q4, sK[84]) + vec4_dot(q5, sK[85])) + (vec4_dot(q6, sK[86]) + vec4_dot(q7, sK[87])) + (vec4_dot(q8, sK[88]) + vec4_dot(q9, sK[89])) + (vec4_dot(q10, sK[90]) + vec4_dot(q11, sK[91])) + (vec4_dot(q12, sK[92]) + vec4_dot(q13, sK[93])) + (vec4_dot(q14, sK[94]) + vec4_dot(q15, sK[95]));
            var s6: f32 = (vec4_dot(q0, sK[96]) + vec4_dot(q1, sK[97])) + (vec4_dot(q2, sK[98]) + vec4_dot(q3, sK[99])) + (vec4_dot(q4, sK[100]) + vec4_dot(q5, sK[101])) + (vec4_dot(q6, sK[102]) + vec4_dot(q7, sK[103])) + (vec4_dot(q8, sK[104]) + vec4_dot(q9, sK[105])) + (vec4_dot(q10, sK[106]) + vec4_dot(q11, sK[107])) + (vec4_dot(q12, sK[108]) + vec4_dot(q13, sK[109])) + (vec4_dot(q14, sK[110]) + vec4_dot(q15, sK[111]));
            var s7: f32 = (vec4_dot(q0, sK[112]) + vec4_dot(q1, sK[113])) + (vec4_dot(q2, sK[114]) + vec4_dot(q3, sK[115])) + (vec4_dot(q4, sK[116]) + vec4_dot(q5, sK[117])) + (vec4_dot(q6, sK[118]) + vec4_dot(q7, sK[119])) + (vec4_dot(q8, sK[120]) + vec4_dot(q9, sK[121])) + (vec4_dot(q10, sK[122]) + vec4_dot(q11, sK[123])) + (vec4_dot(q12, sK[124]) + vec4_dot(q13, sK[125])) + (vec4_dot(q14, sK[126]) + vec4_dot(q15, sK[127]));
            var s8: f32 = (vec4_dot(q0, sK[128]) + vec4_dot(q1, sK[129])) + (vec4_dot(q2, sK[130]) + vec4_dot(q3, sK[131])) + (vec4_dot(q4, sK[132]) + vec4_dot(q5, sK[133])) + (vec4_dot(q6, sK[134]) + vec4_dot(q7, sK[135])) + (vec4_dot(q8, sK[136]) + vec4_dot(q9, sK[137])) + (vec4_dot(q10, sK[138]) + vec4_dot(q11, sK[139])) + (vec4_dot(q12, sK[140]) + vec4_dot(q13, sK[141])) + (vec4_dot(q14, sK[142]) + vec4_dot(q15, sK[143]));
            var s9: f32 = (vec4_dot(q0, sK[144]) + vec4_dot(q1, sK[145])) + (vec4_dot(q2, sK[146]) + vec4_dot(q3, sK[147])) + (vec4_dot(q4, sK[148]) + vec4_dot(q5, sK[149])) + (vec4_dot(q6, sK[150]) + vec4_dot(q7, sK[151])) + (vec4_dot(q8, sK[152]) + vec4_dot(q9, sK[153])) + (vec4_dot(q10, sK[154]) + vec4_dot(q11, sK[155])) + (vec4_dot(q12, sK[156]) + vec4_dot(q13, sK[157])) + (vec4_dot(q14, sK[158]) + vec4_dot(q15, sK[159]));
            var s10: f32 = (vec4_dot(q0, sK[160]) + vec4_dot(q1, sK[161])) + (vec4_dot(q2, sK[162]) + vec4_dot(q3, sK[163])) + (vec4_dot(q4, sK[164]) + vec4_dot(q5, sK[165])) + (vec4_dot(q6, sK[166]) + vec4_dot(q7, sK[167])) + (vec4_dot(q8, sK[168]) + vec4_dot(q9, sK[169])) + (vec4_dot(q10, sK[170]) + vec4_dot(q11, sK[171])) + (vec4_dot(q12, sK[172]) + vec4_dot(q13, sK[173])) + (vec4_dot(q14, sK[174]) + vec4_dot(q15, sK[175]));
            var s11: f32 = (vec4_dot(q0, sK[176]) + vec4_dot(q1, sK[177])) + (vec4_dot(q2, sK[178]) + vec4_dot(q3, sK[179])) + (vec4_dot(q4, sK[180]) + vec4_dot(q5, sK[181])) + (vec4_dot(q6, sK[182]) + vec4_dot(q7, sK[183])) + (vec4_dot(q8, sK[184]) + vec4_dot(q9, sK[185])) + (vec4_dot(q10, sK[186]) + vec4_dot(q11, sK[187])) + (vec4_dot(q12, sK[188]) + vec4_dot(q13, sK[189])) + (vec4_dot(q14, sK[190]) + vec4_dot(q15, sK[191]));
            var s12: f32 = (vec4_dot(q0, sK[192]) + vec4_dot(q1, sK[193])) + (vec4_dot(q2, sK[194]) + vec4_dot(q3, sK[195])) + (vec4_dot(q4, sK[196]) + vec4_dot(q5, sK[197])) + (vec4_dot(q6, sK[198]) + vec4_dot(q7, sK[199])) + (vec4_dot(q8, sK[200]) + vec4_dot(q9, sK[201])) + (vec4_dot(q10, sK[202]) + vec4_dot(q11, sK[203])) + (vec4_dot(q12, sK[204]) + vec4_dot(q13, sK[205])) + (vec4_dot(q14, sK[206]) + vec4_dot(q15, sK[207]));
            var s13: f32 = (vec4_dot(q0, sK[208]) + vec4_dot(q1, sK[209])) + (vec4_dot(q2, sK[210]) + vec4_dot(q3, sK[211])) + (vec4_dot(q4, sK[212]) + vec4_dot(q5, sK[213])) + (vec4_dot(q6, sK[214]) + vec4_dot(q7, sK[215])) + (vec4_dot(q8, sK[216]) + vec4_dot(q9, sK[217])) + (vec4_dot(q10, sK[218]) + vec4_dot(q11, sK[219])) + (vec4_dot(q12, sK[220]) + vec4_dot(q13, sK[221])) + (vec4_dot(q14, sK[222]) + vec4_dot(q15, sK[223]));
            var s14: f32 = (vec4_dot(q0, sK[224]) + vec4_dot(q1, sK[225])) + (vec4_dot(q2, sK[226]) + vec4_dot(q3, sK[227])) + (vec4_dot(q4, sK[228]) + vec4_dot(q5, sK[229])) + (vec4_dot(q6, sK[230]) + vec4_dot(q7, sK[231])) + (vec4_dot(q8, sK[232]) + vec4_dot(q9, sK[233])) + (vec4_dot(q10, sK[234]) + vec4_dot(q11, sK[235])) + (vec4_dot(q12, sK[236]) + vec4_dot(q13, sK[237])) + (vec4_dot(q14, sK[238]) + vec4_dot(q15, sK[239]));
            var s15: f32 = (vec4_dot(q0, sK[240]) + vec4_dot(q1, sK[241])) + (vec4_dot(q2, sK[242]) + vec4_dot(q3, sK[243])) + (vec4_dot(q4, sK[244]) + vec4_dot(q5, sK[245])) + (vec4_dot(q6, sK[246]) + vec4_dot(q7, sK[247])) + (vec4_dot(q8, sK[248]) + vec4_dot(q9, sK[249])) + (vec4_dot(q10, sK[250]) + vec4_dot(q11, sK[251])) + (vec4_dot(q12, sK[252]) + vec4_dot(q13, sK[253])) + (vec4_dot(q14, sK[254]) + vec4_dot(q15, sK[255]));

            if k_base + 15 > q {
                s0 = fa_causal_score(s0, q_pos, k_base + 0);
                s1 = fa_causal_score(s1, q_pos, k_base + 1);
                s2 = fa_causal_score(s2, q_pos, k_base + 2);
                s3 = fa_causal_score(s3, q_pos, k_base + 3);
                s4 = fa_causal_score(s4, q_pos, k_base + 4);
                s5 = fa_causal_score(s5, q_pos, k_base + 5);
                s6 = fa_causal_score(s6, q_pos, k_base + 6);
                s7 = fa_causal_score(s7, q_pos, k_base + 7);
                s8 = fa_causal_score(s8, q_pos, k_base + 8);
                s9 = fa_causal_score(s9, q_pos, k_base + 9);
                s10 = fa_causal_score(s10, q_pos, k_base + 10);
                s11 = fa_causal_score(s11, q_pos, k_base + 11);
                s12 = fa_causal_score(s12, q_pos, k_base + 12);
                s13 = fa_causal_score(s13, q_pos, k_base + 13);
                s14 = fa_causal_score(s14, q_pos, k_base + 14);
                s15 = fa_causal_score(s15, q_pos, k_base + 15);
            }

            let m01: f32 = fa_online_max(s0, s1);
            let m23: f32 = fa_online_max(s2, s3);
            let m45: f32 = fa_online_max(s4, s5);
            let m67: f32 = fa_online_max(s6, s7);
            let m89: f32 = fa_online_max(s8, s9);
            let m1011: f32 = fa_online_max(s10, s11);
            let m1213: f32 = fa_online_max(s12, s13);
            let m1415: f32 = fa_online_max(s14, s15);
            let m_blk: f32 = fa_online_max(
                fa_online_max(fa_online_max(m01, m23), fa_online_max(m45, m67)),
                fa_online_max(fa_online_max(m89, m1011), fa_online_max(m1213, m1415)),
            );

            let m_new: f32 = fa_online_max(m_cur, m_blk);
            let shift: f32 = fa_rescale_shift(m_cur, m_new);
            let alpha: f32 = if jb == 0 { 0.0 } else { gpu_exp2(shift) };

            // Native MUFU.EX2 (zero FMUL overhead!)
            let p0: f32 = gpu_exp2(s0 - m_new);
            let p1: f32 = gpu_exp2(s1 - m_new);
            let p2: f32 = gpu_exp2(s2 - m_new);
            let p3: f32 = gpu_exp2(s3 - m_new);
            let p4: f32 = gpu_exp2(s4 - m_new);
            let p5: f32 = gpu_exp2(s5 - m_new);
            let p6: f32 = gpu_exp2(s6 - m_new);
            let p7: f32 = gpu_exp2(s7 - m_new);
            let p8: f32 = gpu_exp2(s8 - m_new);
            let p9: f32 = gpu_exp2(s9 - m_new);
            let p10: f32 = gpu_exp2(s10 - m_new);
            let p11: f32 = gpu_exp2(s11 - m_new);
            let p12: f32 = gpu_exp2(s12 - m_new);
            let p13: f32 = gpu_exp2(s13 - m_new);
            let p14: f32 = gpu_exp2(s14 - m_new);
            let p15: f32 = gpu_exp2(s15 - m_new);

            let l_blk: f32 = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
                           + ((p8 + p9) + (p10 + p11)) + ((p12 + p13) + (p14 + p15));

            // Rescale o0..o15, then k-outer interleaved FMA across all 16 Vec4 accumulators
            o0 = vec4_scale(alpha, o0); o1 = vec4_scale(alpha, o1); o2 = vec4_scale(alpha, o2); o3 = vec4_scale(alpha, o3);
            o4 = vec4_scale(alpha, o4); o5 = vec4_scale(alpha, o5); o6 = vec4_scale(alpha, o6); o7 = vec4_scale(alpha, o7);
            o8 = vec4_scale(alpha, o8); o9 = vec4_scale(alpha, o9); o10 = vec4_scale(alpha, o10); o11 = vec4_scale(alpha, o11);
            o12 = vec4_scale(alpha, o12); o13 = vec4_scale(alpha, o13); o14 = vec4_scale(alpha, o14); o15 = vec4_scale(alpha, o15);

            o0 = vec4_fma(p0, sV[0], o0); o1 = vec4_fma(p0, sV[1], o1); o2 = vec4_fma(p0, sV[2], o2); o3 = vec4_fma(p0, sV[3], o3);
            o4 = vec4_fma(p0, sV[4], o4); o5 = vec4_fma(p0, sV[5], o5); o6 = vec4_fma(p0, sV[6], o6); o7 = vec4_fma(p0, sV[7], o7);
            o8 = vec4_fma(p0, sV[8], o8); o9 = vec4_fma(p0, sV[9], o9); o10 = vec4_fma(p0, sV[10], o10); o11 = vec4_fma(p0, sV[11], o11);
            o12 = vec4_fma(p0, sV[12], o12); o13 = vec4_fma(p0, sV[13], o13); o14 = vec4_fma(p0, sV[14], o14); o15 = vec4_fma(p0, sV[15], o15);

            o0 = vec4_fma(p1, sV[16], o0); o1 = vec4_fma(p1, sV[17], o1); o2 = vec4_fma(p1, sV[18], o2); o3 = vec4_fma(p1, sV[19], o3);
            o4 = vec4_fma(p1, sV[20], o4); o5 = vec4_fma(p1, sV[21], o5); o6 = vec4_fma(p1, sV[22], o6); o7 = vec4_fma(p1, sV[23], o7);
            o8 = vec4_fma(p1, sV[24], o8); o9 = vec4_fma(p1, sV[25], o9); o10 = vec4_fma(p1, sV[26], o10); o11 = vec4_fma(p1, sV[27], o11);
            o12 = vec4_fma(p1, sV[28], o12); o13 = vec4_fma(p1, sV[29], o13); o14 = vec4_fma(p1, sV[30], o14); o15 = vec4_fma(p1, sV[31], o15);

            o0 = vec4_fma(p2, sV[32], o0); o1 = vec4_fma(p2, sV[33], o1); o2 = vec4_fma(p2, sV[34], o2); o3 = vec4_fma(p2, sV[35], o3);
            o4 = vec4_fma(p2, sV[36], o4); o5 = vec4_fma(p2, sV[37], o5); o6 = vec4_fma(p2, sV[38], o6); o7 = vec4_fma(p2, sV[39], o7);
            o8 = vec4_fma(p2, sV[40], o8); o9 = vec4_fma(p2, sV[41], o9); o10 = vec4_fma(p2, sV[42], o10); o11 = vec4_fma(p2, sV[43], o11);
            o12 = vec4_fma(p2, sV[44], o12); o13 = vec4_fma(p2, sV[45], o13); o14 = vec4_fma(p2, sV[46], o14); o15 = vec4_fma(p2, sV[47], o15);

            o0 = vec4_fma(p3, sV[48], o0); o1 = vec4_fma(p3, sV[49], o1); o2 = vec4_fma(p3, sV[50], o2); o3 = vec4_fma(p3, sV[51], o3);
            o4 = vec4_fma(p3, sV[52], o4); o5 = vec4_fma(p3, sV[53], o5); o6 = vec4_fma(p3, sV[54], o6); o7 = vec4_fma(p3, sV[55], o7);
            o8 = vec4_fma(p3, sV[56], o8); o9 = vec4_fma(p3, sV[57], o9); o10 = vec4_fma(p3, sV[58], o10); o11 = vec4_fma(p3, sV[59], o11);
            o12 = vec4_fma(p3, sV[60], o12); o13 = vec4_fma(p3, sV[61], o13); o14 = vec4_fma(p3, sV[62], o14); o15 = vec4_fma(p3, sV[63], o15);

            o0 = vec4_fma(p4, sV[64], o0); o1 = vec4_fma(p4, sV[65], o1); o2 = vec4_fma(p4, sV[66], o2); o3 = vec4_fma(p4, sV[67], o3);
            o4 = vec4_fma(p4, sV[68], o4); o5 = vec4_fma(p4, sV[69], o5); o6 = vec4_fma(p4, sV[70], o6); o7 = vec4_fma(p4, sV[71], o7);
            o8 = vec4_fma(p4, sV[72], o8); o9 = vec4_fma(p4, sV[73], o9); o10 = vec4_fma(p4, sV[74], o10); o11 = vec4_fma(p4, sV[75], o11);
            o12 = vec4_fma(p4, sV[76], o12); o13 = vec4_fma(p4, sV[77], o13); o14 = vec4_fma(p4, sV[78], o14); o15 = vec4_fma(p4, sV[79], o15);

            o0 = vec4_fma(p5, sV[80], o0); o1 = vec4_fma(p5, sV[81], o1); o2 = vec4_fma(p5, sV[82], o2); o3 = vec4_fma(p5, sV[83], o3);
            o4 = vec4_fma(p5, sV[84], o4); o5 = vec4_fma(p5, sV[85], o5); o6 = vec4_fma(p5, sV[86], o6); o7 = vec4_fma(p5, sV[87], o7);
            o8 = vec4_fma(p5, sV[88], o8); o9 = vec4_fma(p5, sV[89], o9); o10 = vec4_fma(p5, sV[90], o10); o11 = vec4_fma(p5, sV[91], o11);
            o12 = vec4_fma(p5, sV[92], o12); o13 = vec4_fma(p5, sV[93], o13); o14 = vec4_fma(p5, sV[94], o14); o15 = vec4_fma(p5, sV[95], o15);

            o0 = vec4_fma(p6, sV[96], o0); o1 = vec4_fma(p6, sV[97], o1); o2 = vec4_fma(p6, sV[98], o2); o3 = vec4_fma(p6, sV[99], o3);
            o4 = vec4_fma(p6, sV[100], o4); o5 = vec4_fma(p6, sV[101], o5); o6 = vec4_fma(p6, sV[102], o6); o7 = vec4_fma(p6, sV[103], o7);
            o8 = vec4_fma(p6, sV[104], o8); o9 = vec4_fma(p6, sV[105], o9); o10 = vec4_fma(p6, sV[106], o10); o11 = vec4_fma(p6, sV[107], o11);
            o12 = vec4_fma(p6, sV[108], o12); o13 = vec4_fma(p6, sV[109], o13); o14 = vec4_fma(p6, sV[110], o14); o15 = vec4_fma(p6, sV[111], o15);

            o0 = vec4_fma(p7, sV[112], o0); o1 = vec4_fma(p7, sV[113], o1); o2 = vec4_fma(p7, sV[114], o2); o3 = vec4_fma(p7, sV[115], o3);
            o4 = vec4_fma(p7, sV[116], o4); o5 = vec4_fma(p7, sV[117], o5); o6 = vec4_fma(p7, sV[118], o6); o7 = vec4_fma(p7, sV[119], o7);
            o8 = vec4_fma(p7, sV[120], o8); o9 = vec4_fma(p7, sV[121], o9); o10 = vec4_fma(p7, sV[122], o10); o11 = vec4_fma(p7, sV[123], o11);
            o12 = vec4_fma(p7, sV[124], o12); o13 = vec4_fma(p7, sV[125], o13); o14 = vec4_fma(p7, sV[126], o14); o15 = vec4_fma(p7, sV[127], o15);

            o0 = vec4_fma(p8, sV[128], o0); o1 = vec4_fma(p8, sV[129], o1); o2 = vec4_fma(p8, sV[130], o2); o3 = vec4_fma(p8, sV[131], o3);
            o4 = vec4_fma(p8, sV[132], o4); o5 = vec4_fma(p8, sV[133], o5); o6 = vec4_fma(p8, sV[134], o6); o7 = vec4_fma(p8, sV[135], o7);
            o8 = vec4_fma(p8, sV[136], o8); o9 = vec4_fma(p8, sV[137], o9); o10 = vec4_fma(p8, sV[138], o10); o11 = vec4_fma(p8, sV[139], o11);
            o12 = vec4_fma(p8, sV[140], o12); o13 = vec4_fma(p8, sV[141], o13); o14 = vec4_fma(p8, sV[142], o14); o15 = vec4_fma(p8, sV[143], o15);

            o0 = vec4_fma(p9, sV[144], o0); o1 = vec4_fma(p9, sV[145], o1); o2 = vec4_fma(p9, sV[146], o2); o3 = vec4_fma(p9, sV[147], o3);
            o4 = vec4_fma(p9, sV[148], o4); o5 = vec4_fma(p9, sV[149], o5); o6 = vec4_fma(p9, sV[150], o6); o7 = vec4_fma(p9, sV[151], o7);
            o8 = vec4_fma(p9, sV[152], o8); o9 = vec4_fma(p9, sV[153], o9); o10 = vec4_fma(p9, sV[154], o10); o11 = vec4_fma(p9, sV[155], o11);
            o12 = vec4_fma(p9, sV[156], o12); o13 = vec4_fma(p9, sV[157], o13); o14 = vec4_fma(p9, sV[158], o14); o15 = vec4_fma(p9, sV[159], o15);

            o0 = vec4_fma(p10, sV[160], o0); o1 = vec4_fma(p10, sV[161], o1); o2 = vec4_fma(p10, sV[162], o2); o3 = vec4_fma(p10, sV[163], o3);
            o4 = vec4_fma(p10, sV[164], o4); o5 = vec4_fma(p10, sV[165], o5); o6 = vec4_fma(p10, sV[166], o6); o7 = vec4_fma(p10, sV[167], o7);
            o8 = vec4_fma(p10, sV[168], o8); o9 = vec4_fma(p10, sV[169], o9); o10 = vec4_fma(p10, sV[170], o10); o11 = vec4_fma(p10, sV[171], o11);
            o12 = vec4_fma(p10, sV[172], o12); o13 = vec4_fma(p10, sV[173], o13); o14 = vec4_fma(p10, sV[174], o14); o15 = vec4_fma(p10, sV[175], o15);

            o0 = vec4_fma(p11, sV[176], o0); o1 = vec4_fma(p11, sV[177], o1); o2 = vec4_fma(p11, sV[178], o2); o3 = vec4_fma(p11, sV[179], o3);
            o4 = vec4_fma(p11, sV[180], o4); o5 = vec4_fma(p11, sV[181], o5); o6 = vec4_fma(p11, sV[182], o6); o7 = vec4_fma(p11, sV[183], o7);
            o8 = vec4_fma(p11, sV[184], o8); o9 = vec4_fma(p11, sV[185], o9); o10 = vec4_fma(p11, sV[186], o10); o11 = vec4_fma(p11, sV[187], o11);
            o12 = vec4_fma(p11, sV[188], o12); o13 = vec4_fma(p11, sV[189], o13); o14 = vec4_fma(p11, sV[190], o14); o15 = vec4_fma(p11, sV[191], o15);

            o0 = vec4_fma(p12, sV[192], o0); o1 = vec4_fma(p12, sV[193], o1); o2 = vec4_fma(p12, sV[194], o2); o3 = vec4_fma(p12, sV[195], o3);
            o4 = vec4_fma(p12, sV[196], o4); o5 = vec4_fma(p12, sV[197], o5); o6 = vec4_fma(p12, sV[198], o6); o7 = vec4_fma(p12, sV[199], o7);
            o8 = vec4_fma(p12, sV[200], o8); o9 = vec4_fma(p12, sV[201], o9); o10 = vec4_fma(p12, sV[202], o10); o11 = vec4_fma(p12, sV[203], o11);
            o12 = vec4_fma(p12, sV[204], o12); o13 = vec4_fma(p12, sV[205], o13); o14 = vec4_fma(p12, sV[206], o14); o15 = vec4_fma(p12, sV[207], o15);

            o0 = vec4_fma(p13, sV[208], o0); o1 = vec4_fma(p13, sV[209], o1); o2 = vec4_fma(p13, sV[210], o2); o3 = vec4_fma(p13, sV[211], o3);
            o4 = vec4_fma(p13, sV[212], o4); o5 = vec4_fma(p13, sV[213], o5); o6 = vec4_fma(p13, sV[214], o6); o7 = vec4_fma(p13, sV[215], o7);
            o8 = vec4_fma(p13, sV[216], o8); o9 = vec4_fma(p13, sV[217], o9); o10 = vec4_fma(p13, sV[218], o10); o11 = vec4_fma(p13, sV[219], o11);
            o12 = vec4_fma(p13, sV[220], o12); o13 = vec4_fma(p13, sV[221], o13); o14 = vec4_fma(p13, sV[222], o14); o15 = vec4_fma(p13, sV[223], o15);

            o0 = vec4_fma(p14, sV[224], o0); o1 = vec4_fma(p14, sV[225], o1); o2 = vec4_fma(p14, sV[226], o2); o3 = vec4_fma(p14, sV[227], o3);
            o4 = vec4_fma(p14, sV[228], o4); o5 = vec4_fma(p14, sV[229], o5); o6 = vec4_fma(p14, sV[230], o6); o7 = vec4_fma(p14, sV[231], o7);
            o8 = vec4_fma(p14, sV[232], o8); o9 = vec4_fma(p14, sV[233], o9); o10 = vec4_fma(p14, sV[234], o10); o11 = vec4_fma(p14, sV[235], o11);
            o12 = vec4_fma(p14, sV[236], o12); o13 = vec4_fma(p14, sV[237], o13); o14 = vec4_fma(p14, sV[238], o14); o15 = vec4_fma(p14, sV[239], o15);

            o0 = vec4_fma(p15, sV[240], o0); o1 = vec4_fma(p15, sV[241], o1); o2 = vec4_fma(p15, sV[242], o2); o3 = vec4_fma(p15, sV[243], o3);
            o4 = vec4_fma(p15, sV[244], o4); o5 = vec4_fma(p15, sV[245], o5); o6 = vec4_fma(p15, sV[246], o6); o7 = vec4_fma(p15, sV[247], o7);
            o8 = vec4_fma(p15, sV[248], o8); o9 = vec4_fma(p15, sV[249], o9); o10 = vec4_fma(p15, sV[250], o10); o11 = vec4_fma(p15, sV[251], o11);
            o12 = vec4_fma(p15, sV[252], o12); o13 = vec4_fma(p15, sV[253], o13); o14 = vec4_fma(p15, sV[254], o14); o15 = vec4_fma(p15, sV[255], o15);

            l_cur = fa_online_denom(l_cur, alpha, l_blk);
            m_cur = m_new;
        }

        gpu_barrier();
    }

    let inv_l: f32 = fa_final_norm(1.0, l_cur);
    O[q_off + 0] = vec4_scale(inv_l, o0);
    O[q_off + 1] = vec4_scale(inv_l, o1);
    O[q_off + 2] = vec4_scale(inv_l, o2);
    O[q_off + 3] = vec4_scale(inv_l, o3);
    O[q_off + 4] = vec4_scale(inv_l, o4);
    O[q_off + 5] = vec4_scale(inv_l, o5);
    O[q_off + 6] = vec4_scale(inv_l, o6);
    O[q_off + 7] = vec4_scale(inv_l, o7);
    O[q_off + 8] = vec4_scale(inv_l, o8);
    O[q_off + 9] = vec4_scale(inv_l, o9);
    O[q_off + 10] = vec4_scale(inv_l, o10);
    O[q_off + 11] = vec4_scale(inv_l, o11);
    O[q_off + 12] = vec4_scale(inv_l, o12);
    O[q_off + 13] = vec4_scale(inv_l, o13);
    O[q_off + 14] = vec4_scale(inv_l, o14);
    O[q_off + 15] = vec4_scale(inv_l, o15);
    LSE[h * T + q] = m_cur * 0.69314718 + gpu_log(l_cur);
}
