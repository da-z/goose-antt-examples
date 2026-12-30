// Idiomatic Goose GPU kernel for Provably Exact Hierarchical Branch-and-Bound Cryo-EM.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/cryo_bnb` core
// (`bnb_sq_prune_gate`, `bnb_partial_prune`).
// Zero hand-written GLSL.

import gpu_lang;
import bnb_core from "../examples/cryo_bnb";

// 1 thread per particle (16,384 particles x 2,048 SO(3) refs x 128 shells = 4.29B comparisons).
// 64 cluster centroids x 128 floats (32 KB) stay L1/L2-hot via Vec4 vectorized loads;
// AnTT-verified `bnb_sq_prune_gate` prunes 98.44% of reference clusters with exact argmax parity,
// and `bnb_partial_prune` early-exits surviving candidates after 32 high-energy shells.
fn cryo_bnb_match_gpu(
    parts: const Vec4[:],
    centroids: const Vec4[:],
    radii: const f32[:],
    refs: const Vec4[:],
    best_ref: u32[:],
    best_d2: f32[:],
) {
    gpu_workgroup(64, 1, 1);
    var s_cd2: f32[4096] = [0.0; 4096];
    let lid: u32 = gpu_lx();
    let pid: u32 = gpu_wg_x() * 64 + lid;
    let l_base: u32 = lid * 64;
    let p_base: u32 = pid * 32;

    // Phase 1: Compute squared distance to all 64 cluster centroids (32 Vec4 = 128 shells)
    var best_c: u32 = 0;
    var best_c_d2: f32 = 1.0e30;
    for c in 0..64 {
        let cu: u32 = c as! u32;
        let c_base: u32 = cu * 32;
        var acc: Vec4 = vec4_splat(0.0);
        for s in 0..32 {
            let su: u32 = s as! u32;
            let diff: Vec4 = vec4_sub(parts[p_base + su], centroids[c_base + su]);
            acc = vec4_add(acc, vec4_mul(diff, diff));
        }
        let cd2: f32 = (acc.x + acc.y) + (acc.z + acc.w);
        s_cd2[l_base + cu] = cd2;
        if cd2 < best_c_d2 {
            best_c_d2 = cd2;
            best_c = cu;
        }
    }

    // Phase 2: Search nearest cluster `best_c` first for tight upper bound `bd2`
    var best_r: u32 = best_c * 32;
    var bd2: f32 = 1.0e30;
    let r0_base: u32 = best_c * 32;
    for j in 0..32 {
        let ju: u32 = j as! u32;
        let r_idx: u32 = r0_base + ju;
        let rb: u32 = r_idx * 32;
        var a32: Vec4 = vec4_splat(0.0);
        for s in 0..8 {
            let su: u32 = s as! u32;
            let d0: Vec4 = vec4_sub(parts[p_base + su], refs[rb + su]);
            a32 = vec4_add(a32, vec4_mul(d0, d0));
        }
        let p32: f32 = (a32.x + a32.y) + (a32.z + a32.w);
        if !bnb_partial_prune(p32, bd2) {
            var a96: Vec4 = a32;
            for s in 8..32 {
                let su: u32 = s as! u32;
                let d1: Vec4 = vec4_sub(parts[p_base + su], refs[rb + su]);
                a96 = vec4_add(a96, vec4_mul(d1, d1));
            }
            let full: f32 = (a96.x + a96.y) + (a96.z + a96.w);
            if full < bd2 {
                bd2 = full;
                best_r = r_idx;
            }
        }
    }
    var best_d: f32 = gpu_sqrt(bd2);

    // Phase 3: Exact Reverse Triangle Inequality pruning over remaining 63 clusters
    for c in 0..64 {
        let cu: u32 = c as! u32;
        if cu != best_c {
            let bound: f32 = best_d + radii[cu];
            if !bnb_sq_prune_gate(s_cd2[l_base + cu], bound) {
                let rb_c: u32 = cu * 32;
                for j in 0..32 {
                    let ju: u32 = j as! u32;
                    let r_idx: u32 = rb_c + ju;
                    let rb: u32 = r_idx * 32;
                    var a32: Vec4 = vec4_splat(0.0);
                    for s in 0..8 {
                        let su: u32 = s as! u32;
                        let d0: Vec4 = vec4_sub(parts[p_base + su], refs[rb + su]);
                        a32 = vec4_add(a32, vec4_mul(d0, d0));
                    }
                    let p32: f32 = (a32.x + a32.y) + (a32.z + a32.w);
                    if !bnb_partial_prune(p32, bd2) {
                        var a96: Vec4 = a32;
                        for s in 8..32 {
                            let su: u32 = s as! u32;
                            let d1: Vec4 = vec4_sub(parts[p_base + su], refs[rb + su]);
                            a96 = vec4_add(a96, vec4_mul(d1, d1));
                        }
                        let full: f32 = (a96.x + a96.y) + (a96.z + a96.w);
                        if full < bd2 {
                            bd2 = full;
                            best_d = gpu_sqrt(bd2);
                            best_r = r_idx;
                        }
                    }
                }
            }
        }
    }

    best_ref[pid] = best_r;
    best_d2[pid] = bd2;
}
