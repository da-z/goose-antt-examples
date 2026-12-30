// Idiomatic Goose GPU kernel for AnTT-Verified Coarse-to-Fine IVF256-PQ16x4
// with Certified Exact 1-NN Reranking (Zero-Sqrt Parallelogram Lower Bound).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V via
// `goose-antt compile-gpu` using the AnTT-verified `examples/pq_ann` core
// (`pq_sub_sq`, `pq_lut_accum`, `pq_cert_lb`, `pq_can_prune`, `pq_exact_update`,
// `pq_res_sq_accum`). Zero hand-written GLSL.
//
// Dispatch: (2048, 1, 1) workgroups x 256 threads (1 WG per query, N = 65,536, D = 128).
// Each WG builds the 16x16 ADC LUT in parallel, seeds exact 1-NN on the top coarse bucket
// (~1 vector/thread), prunes the other 255 buckets in parallel (1 thread/bucket) using
// `pq_cert_lb` + `pq_can_prune`, and cooperatively verifies any surviving buckets.

import gpu_lang;
import pq_core from "../examples/pq_ann";

fn pq_search_gpu(
    out_idx: distinct u32[:],      // [2048] exact 1-NN database index
    out_d2: distinct f32[:],       // [2048] exact 1-NN squared L2 distance
    queries: const f32[:],         // [2048 * 128]
    db_vecs: const f32[:],         // [65536 * 128]
    bkt_clo: const u32[:],         // [65536] bucket-sorted codes m = 2..9 (8 x 4-bit)
    bkt_chi: const u32[:],         // [65536] bucket-sorted codes m = 10..15 (6 x 4-bit)
    bkt_ids: const u32[:],         // [65536] bucket-sorted original db indices
    bkt_rsq: const f32[:],         // [65536] bucket-sorted residual squared radius
    bkt_off: const u32[:],         // [256] bucket start offset
    bkt_len: const u32[:],         // [256] bucket length
    bkt_max_rsq: const f32[:],     // [256] max residual squared radius per bucket
    codebook: const f32[:],        // [16 * 16 * 8]
) {
    gpu_workgroup(256, 1, 1);
    var s_lut: f32[256] = [0.0; 256];
    var s_q: f32[128] = [0.0; 128];
    var s_val: f32[256] = [0.0; 256];
    var s_idx: u32[256] = [0; 256];
    var s_min_m: f32[16] = [0.0; 16];
    var s_arg_m: u32[16] = [0; 16];
    var s_surv_bkt: u32[256] = [0; 256];
    var s_surv_cnt: u32[1] = [0; 1];

    let q_id: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let q_off: u32 = q_id * 128;

    // 1. Load query into SMEM and build 16x16 ADC distance LUT in parallel (1 thread per entry).
    if lid < 128 {
        s_q[lid] = queries[q_off + lid];
    }
    gpu_barrier();

    let m_lut: u32 = lid >> 4;
    let c_lut: u32 = lid & 15;
    let dm_lut: u32 = m_lut * 8;
    let cb_off: u32 = m_lut * 128 + c_lut * 8;
    var lut_s: f32 = 0.0;
    for j in 0..8 {
        lut_s = pq_lut_accum(lut_s, pq_sub_sq(s_q[dm_lut + j], codebook[cb_off + j]));
    }
    s_lut[lid] = lut_s;
    gpu_barrier();

    // 2. Find per-subspace minimum (16 threads in parallel, 1 per subspace) -> best_c0, best_c1, rem_lb.
    if lid < 16 {
        let base_m: u32 = lid * 16;
        var mv: f32 = s_lut[base_m];
        var mc: u32 = 0;
        for c in 1..16 {
            let v: f32 = s_lut[base_m + c];
            if v < mv { mv = v; mc = c as u32; }
        }
        s_min_m[lid] = mv;
        s_arg_m[lid] = mc;
    }
    gpu_barrier();

    let best_c0: u32 = s_arg_m[0];
    let best_c1: u32 = s_arg_m[1];
    let top_b: u32 = best_c0 * 16 + best_c1;
    let top_d01: f32 = pq_lut_accum(s_lut[best_c0], s_lut[16 + best_c1]);
    var rem_lb: f32 = 0.0;
    for m in 2..16 {
        rem_lb = pq_lut_accum(rem_lb, s_min_m[m]);
    }

    // 3. Scan top coarse bucket (~256 vectors => ~1 vector per thread!) to find seed_idx.
    let top_off: u32 = bkt_off[top_b];
    let top_len: u32 = bkt_len[top_b];
    var t_min_hat: f32 = 1024.0;
    var t_min_pos: u32 = top_off;
    var pos: u32 = lid;
    while pos < top_len {
        let slot: u32 = top_off + pos;
        let w0: u32 = bkt_clo[slot];
        let w1: u32 = bkt_chi[slot];
        var dh: f32 = top_d01;
        dh = pq_lut_accum(dh, s_lut[32  + (w0 & 15)]);
        dh = pq_lut_accum(dh, s_lut[48  + ((w0 >> 4) & 15)]);
        dh = pq_lut_accum(dh, s_lut[64  + ((w0 >> 8) & 15)]);
        dh = pq_lut_accum(dh, s_lut[80  + ((w0 >> 12) & 15)]);
        dh = pq_lut_accum(dh, s_lut[96  + ((w0 >> 16) & 15)]);
        dh = pq_lut_accum(dh, s_lut[112 + ((w0 >> 20) & 15)]);
        dh = pq_lut_accum(dh, s_lut[128 + ((w0 >> 24) & 15)]);
        dh = pq_lut_accum(dh, s_lut[144 + ((w0 >> 28) & 15)]);
        dh = pq_lut_accum(dh, s_lut[160 + (w1 & 15)]);
        dh = pq_lut_accum(dh, s_lut[176 + ((w1 >> 4) & 15)]);
        dh = pq_lut_accum(dh, s_lut[192 + ((w1 >> 8) & 15)]);
        dh = pq_lut_accum(dh, s_lut[208 + ((w1 >> 12) & 15)]);
        dh = pq_lut_accum(dh, s_lut[224 + ((w1 >> 16) & 15)]);
        dh = pq_lut_accum(dh, s_lut[240 + ((w1 >> 20) & 15)]);
        if dh < t_min_hat {
            t_min_hat = dh;
            t_min_pos = slot;
        }
        pos = pos + 256;
    }

    s_val[lid] = t_min_hat;
    s_idx[lid] = t_min_pos;
    gpu_barrier();

    var str0: u32 = 128;
    while str0 > 0 {
        if lid < str0 {
            let ov: f32 = s_val[lid + str0];
            if ov < s_val[lid] {
                s_val[lid] = ov;
                s_idx[lid] = s_idx[lid + str0];
            }
        }
        gpu_barrier();
        str0 = str0 >> 1;
    }
    let seed_slot: u32 = if top_len > 0 { s_idx[0] } else { 0xFFFFFFFF };
    let seed_id: u32 = if top_len > 0 { bkt_ids[seed_slot] } else { 0 };
    gpu_barrier();

    // 4. Cooperatively compute exact 128-D L2 distance for `seed_id` (if top_b non-empty).
    var diff_sq: f32 = 0.0;
    if top_len > 0 && lid < 128 {
        let df: f32 = s_q[lid] - db_vecs[seed_id * 128 + lid];
        diff_sq = pq_res_sq_accum(0.0, df);
    }
    s_val[lid] = diff_sq;
    gpu_barrier();

    var rstr: u32 = 64;
    while rstr > 0 {
        if lid < rstr { s_val[lid] = s_val[lid] + s_val[lid + rstr]; }
        gpu_barrier();
        rstr = rstr >> 1;
    }
    let seed_d2: f32 = if top_len > 0 { s_val[0] } else { 1024.0 };
    gpu_barrier();

    // 5. Certified O(1) bucket pruning across all 256 coarse buckets (1 thread per bucket!).
    //    Always include `top_b` plus any other bucket not pruned by `pq_cert_lb` + `pq_can_prune`.
    let b_c0: u32 = lid >> 4;
    let b_c1: u32 = lid & 15;
    let b_dmin: f32 = pq_lut_accum(pq_lut_accum(rem_lb, s_lut[b_c0]), s_lut[16 + b_c1]);
    let b_lb: f32 = pq_cert_lb(b_dmin, bkt_max_rsq[lid]);
    let keep: u32 = if bkt_len[lid] > 0 && (lid == top_b || !pq_can_prune(b_lb, seed_d2)) { 1 } else { 0 };
    s_idx[lid] = keep;
    gpu_barrier();

    // Compact surviving bucket IDs on thread 0 (tiny loop: 256 SMEM reads -> typically 1..2 survivors).
    if lid == 0 {
        var cnt: u32 = 0;
        for b in 0..256 {
            if s_idx[b] != 0 {
                s_surv_bkt[cnt] = b as u32;
                cnt = cnt + 1;
            }
        }
        s_surv_cnt[0] = cnt;
    }
    gpu_barrier();

    // 6. Cooperatively scan all surviving buckets (typically just top_b!) with exact verification.
    let n_surv: u32 = s_surv_cnt[0];
    var best_d2: f32 = seed_d2;
    var best_i: u32 = seed_id;

    var sb: u32 = 0;
    while sb < n_surv {
        let b: u32 = s_surv_bkt[sb];
        let boff: u32 = bkt_off[b];
        let blen: u32 = bkt_len[b];
        let d01: f32 = pq_lut_accum(s_lut[b >> 4], s_lut[16 + (b & 15)]);
        var p: u32 = lid;
        while p < blen {
            let slot: u32 = boff + p;
            if slot != seed_slot {
                let w0: u32 = bkt_clo[slot];
                let w1: u32 = bkt_chi[slot];
                var dh: f32 = d01;
                dh = pq_lut_accum(dh, s_lut[32  + (w0 & 15)]);
                dh = pq_lut_accum(dh, s_lut[48  + ((w0 >> 4) & 15)]);
                dh = pq_lut_accum(dh, s_lut[64  + ((w0 >> 8) & 15)]);
                dh = pq_lut_accum(dh, s_lut[80  + ((w0 >> 12) & 15)]);
                dh = pq_lut_accum(dh, s_lut[96  + ((w0 >> 16) & 15)]);
                dh = pq_lut_accum(dh, s_lut[112 + ((w0 >> 20) & 15)]);
                dh = pq_lut_accum(dh, s_lut[128 + ((w0 >> 24) & 15)]);
                dh = pq_lut_accum(dh, s_lut[144 + ((w0 >> 28) & 15)]);
                dh = pq_lut_accum(dh, s_lut[160 + (w1 & 15)]);
                dh = pq_lut_accum(dh, s_lut[176 + ((w1 >> 4) & 15)]);
                dh = pq_lut_accum(dh, s_lut[192 + ((w1 >> 8) & 15)]);
                dh = pq_lut_accum(dh, s_lut[208 + ((w1 >> 12) & 15)]);
                dh = pq_lut_accum(dh, s_lut[224 + ((w1 >> 16) & 15)]);
                dh = pq_lut_accum(dh, s_lut[240 + ((w1 >> 20) & 15)]);
                let lb: f32 = pq_cert_lb(dh, bkt_rsq[slot]);
                if !pq_can_prune(lb, best_d2) {
                    let orig_id: u32 = bkt_ids[slot];
                    let db_o: u32 = orig_id * 128;
                    var ex: f32 = 0.0;
                    for d in 0..128 {
                        let df: f32 = s_q[d] - db_vecs[db_o + d];
                        ex = pq_res_sq_accum(ex, df);
                    }
                    let upd: f32 = pq_exact_update(best_d2, ex);
                    if ex < best_d2 {
                        best_d2 = upd;
                        best_i = orig_id;
                    }
                }
            }
            p = p + 256;
        }
        sb = sb + 1;
    }

    // 7. Final exact argmin reduction across 256 threads.
    s_val[lid] = best_d2;
    s_idx[lid] = best_i;
    gpu_barrier();

    var fstr: u32 = 128;
    while fstr > 0 {
        if lid < fstr {
            let ov: f32 = s_val[lid + fstr];
            let oi: u32 = s_idx[lid + fstr];
            if ov < s_val[lid] || (ov == s_val[lid] && oi < s_idx[lid]) {
                s_val[lid] = ov;
                s_idx[lid] = oi;
            }
        }
        gpu_barrier();
        fstr = fstr >> 1;
    }

    if lid == 0 {
        out_idx[q_id] = s_idx[0];
        out_d2[q_id] = s_val[0];
    }
}
