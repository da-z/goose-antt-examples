// Idiomatic Goose GPU kernels for AnTT-Verified Active-Cluster SMEM Local-Push PPR.
// Compiled directly to Vulkan 1.4 SPIR-V via `goose-antt compile-gpu` (zero hand-written GLSL).
//
// Architecture:
//   - 4,096 community clusters x 64 vertices = 262,144 vertices, 16 seed queries.
//   - Inactive clusters exit in 1 instruction (zero VRAM traffic).
//   - Active clusters load their 64-vertex (p, r) state and 960 intra-cluster edges into SMEM
//     (4.8 KB total), run 8 fused intra-cluster Local-Push rounds completely in SMEM (15/16 of
//     all edges never touch VRAM!), and push their bijective long-range bridge edge (1-to-1
//     permutation into double-buffered inboxes, zero atomics) into the target cluster's inbox.

import gpu_lang;
import ppr_core from "../examples/ppr_push";

// 1. Initialize seed residuals and activate only the 16 seed clusters (1 per query).
//    Dispatch: (16384, 1, 1) x 256 threads = 4,194,304 threads.
fn ppr_init_gpu(
    p_buf: distinct f32[:],
    r_buf: distinct f32[:],
    bridge_in0: distinct f32[:],
    bridge_in1: distinct f32[:],
    active: distinct u32[:],
    active_next: distinct u32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    if idx < 4194304 {
        let q: u32 = idx >> 18;
        let u: u32 = idx & 262143;
        p_buf[idx] = 0.0;
        r_buf[idx] = if u == q * 16384 { 1.0 } else { 0.0 };
        bridge_in0[idx] = 0.0;
        bridge_in1[idx] = 0.0;
    }
    if idx < 65536 {
        let q: u32 = idx >> 12;
        let c: u32 = idx & 4095;
        active[idx] = if c == q * 256 { 1 } else { 0 };
        active_next[idx] = 0;
    }
}

// 2. Active-Cluster SMEM Local-Push superstep: dispatch (4096, 16, 1) x 64 threads.
//    Inactive clusters exit immediately with zero VRAM reads.
//    Double-buffers bridge_in (reads/clears bridge_in_cur, writes unique 1-to-1 slots in bridge_in_next).
fn ppr_cluster_step_gpu(
    p_buf: distinct f32[:],
    r_buf: distinct f32[:],
    bridge_in_cur: distinct f32[:],
    bridge_in_next: distinct f32[:],
    active_next: distinct u32[:],
    active: const u32[:],
    adj: const u32[:],
) {
    gpu_workgroup(64, 1, 1);
    var s_p: f32[64] = [0.0; 64];
    var s_r: f32[64] = [0.0; 64];
    var s_msg: f32[64] = [0.0; 64];
    var s_nb: u32[960] = [0; 960];
    var s_any: u32[64] = [0; 64];

    let c: u32 = gpu_wg_x();
    let q: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let c_idx: u32 = q * 4096 + c;

    if active[c_idx] == 0 {
        return;
    }

    let u: u32 = c * 64 + lx;
    let v_idx: u32 = q * 262144 + u;
    let eps_node: f32 = 1.0e-5;
    let alpha: f32 = 0.15;
    let oma: f32 = 0.85;
    let inv_deg: f32 = 0.0625;

    // Load 15 intra-cluster neighbor offsets ONCE into SMEM (3.84 KB).
    for e in 0..15 {
        let eu: u32 = e as u32;
        s_nb[lx * 15 + eu] = adj[u * 16 + eu] & 63;
    }

    // Absorb incoming bridge mass from previous superstep and clear bridge_in_cur[v_idx].
    let r_init: f32 = r_buf[v_idx];
    let b_in: f32 = bridge_in_cur[v_idx];
    if b_in > 0.0 {
        bridge_in_cur[v_idx] = 0.0;
    }
    let rc0: f32 = if r_init > 2.0 { 2.0 } else { r_init };
    let bc0: f32 = if b_in > 2.0 { 2.0 } else { b_in };
    s_r[lx] = ppr_accum_res(rc0, bc0);
    s_p[lx] = p_buf[v_idx];
    var bridge_accum: f32 = 0.0;
    gpu_barrier();

    // Run 8 fused intra-cluster local-push rounds completely in SMEM (zero VRAM traffic!).
    for _ in 0..8 {
        let ru: f32 = s_r[lx];
        let ruc: f32 = if ru > 2.0 { 2.0 } else { ru };
        var m: f32 = 0.0;
        if ppr_can_push(ruc, eps_node) > 0.5 {
            s_r[lx] = 0.0;
            let puc: f32 = if s_p[lx] > 2.0 { 2.0 } else { s_p[lx] };
            s_p[lx] = ppr_add_prob(puc, alpha, ruc);
            m = ppr_push_msg(ruc, oma, inv_deg);
            bridge_accum = bridge_accum + m;
        }
        s_msg[lx] = m;
        gpu_barrier();

        // Thread lx pulls incoming intra-cluster messages targeting lx: 100% race-free, zero atomics!
        var add_r: f32 = 0.0;
        for v in 0..64 {
            let vu: u32 = v as u32;
            let mv: f32 = s_msg[vu];
            if mv > 0.0 {
                let nb_base: u32 = vu * 15;
                var cnt: f32 = 0.0;
                for e in 0..15 {
                    if s_nb[nb_base + (e as u32)] == lx {
                        cnt = cnt + 1.0;
                    }
                }
                add_r = add_r + cnt * mv;
            }
        }
        if add_r > 0.0 {
            let cur_r: f32 = if s_r[lx] > 2.0 { 2.0 } else { s_r[lx] };
            let add_c: f32 = if add_r > 2.0 { 2.0 } else { add_r };
            s_r[lx] = ppr_accum_res(cur_r, add_c);
        }
        gpu_barrier();
    }

    p_buf[v_idx] = s_p[lx];
    r_buf[v_idx] = s_r[lx];
    s_any[lx] = if s_r[lx] >= eps_node { 1 } else { 0 };
    gpu_barrier();

    // Push accumulated bijective bridge mass to double-buffered bridge_in_next (unique 1-to-1 slot!).
    if bridge_accum > 0.0 {
        let dst: u32 = ((u ^ 0x2A555) + 4096) & 262143;
        let dst_idx: u32 = q * 262144 + dst;
        bridge_in_next[dst_idx] = bridge_accum;
        active_next[q * 4096 + (dst >> 6)] = 1;
    }

    var s: u32 = 32;
    while s > 0 {
        if lx < s {
            s_any[lx] = s_any[lx] | s_any[lx + s];
        }
        gpu_barrier();
        s = s >> 1;
    }
    if lx == 0 && s_any[0] != 0 {
        active_next[c_idx] = 1;
    }
}

// 3. Clear old active flags before next superstep: dispatch (256, 1, 1) x 256 threads.
fn ppr_clear_active_gpu(
    active_old: distinct u32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    if idx < 65536 {
        active_old[idx] = 0;
    }
}

// 4. Reduce absorbed PPR mass per query: dispatch (16, 1, 1) x 256 threads.
fn ppr_sum_mass_gpu(
    mass_out: distinct f32[:],
    p_buf: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var s_sum: f32[256] = [0.0; 256];
    let q: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let base: u32 = q * 262144;
    var acc: f32 = 0.0;
    var i: u32 = lx;
    while i < 262144 {
        acc = acc + p_buf[base + i];
        i = i + 256;
    }
    s_sum[lx] = acc;
    gpu_barrier();

    var s: u32 = 128;
    while s > 0 {
        if lx < s {
            s_sum[lx] = s_sum[lx] + s_sum[lx + s];
        }
        gpu_barrier();
        s = s >> 1;
    }
    if lx == 0 {
        mass_out[q] = s_sum[0];
    }
}
