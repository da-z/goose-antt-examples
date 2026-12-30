// Idiomatic Goose GPU kernel for AnTT-Verified O(N log N) Morton-Tree Multipole N-Body.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/fmm_nbody` core
// (`fmm_mac_accept`, `fmm_soft_r2`, `fmm_pair_coeff`, `fmm_pot_term`).
// Zero hand-written GLSL.

import gpu_lang;
import fmm_core from "../examples/fmm_nbody";

// 1 workgroup (64 threads) per 64-particle Morton leaf (512 workgroups = 32,768 particles).
// ALL 64 threads in the workgroup share the EXACT SAME uniform tree walk (zero warp divergence!)
// using the target leaf center `node_cq[512 + wg]` with Barnes-Hut MAC `u_rad^2 < theta^2 * mdist^2`:
//   - Distant tree node passing AnTT-verified `fmm_mac_accept`: 1 lockstep monopole M2P!
//   - Near leaf node: cooperative 64-particle shared-memory tile load + lockstep P2P!
fn fmm_nbody_gpu_eval(
    posq: const Vec4[:],     // N particles: (x, y, z, q)
    node_cq: const Vec4[:],  // 2 * n_leaves nodes: (cx, cy, cz, M)
    node_r: const f32[:],    // 2 * n_leaves bounding radii
    out_fp: Vec4[:],         // N outputs: (fx, fy, fz, pot)
) {
    gpu_workgroup(64, 1, 1);
    var s_src: Vec4[64] = [vec4_splat(0.0); 64];
    var s_stack: u32[64] = [0; 64];

    let wg: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let pid: u32 = wg * 64 + lid;
    let n_leaves: u32 = 512;
    let eps2: f32 = 0.0625;
    let theta2: f32 = 0.25;

    let my_pq: Vec4 = posq[pid];
    let tx: f32 = my_pq.x;
    let ty: f32 = my_pq.y;
    let tz: f32 = my_pq.z;

    // Target leaf center (uniform across all 64 threads in workgroup -> zero divergence!)
    let t_node: u32 = n_leaves + wg;
    let t_cq: Vec4 = node_cq[t_node];

    var fx: f32 = 0.0;
    var fy: f32 = 0.0;
    var fz: f32 = 0.0;
    var pt: f32 = 0.0;

    if lid == 0 { s_stack[0] = 1; }
    gpu_barrier();
    var sp: u32 = 1;

    while sp > 0 {
        sp = sp - 1;
        let u: u32 = s_stack[sp];
        let u_cq: Vec4 = node_cq[u];
        let u_rad: f32 = node_r[u];
        let mdx: f32 = t_cq.x - u_cq.x;
        let mdy: f32 = t_cq.y - u_cq.y;
        let mdz: f32 = t_cq.z - u_cq.z;
        let mdist2: f32 = mdx * mdx + mdy * mdy + mdz * mdz;

        if fmm_mac_accept(u_rad * u_rad, mdist2, theta2) {
            // Distant node accepted: 1 lockstep monopole interaction for all 64 threads!
            let dx: f32 = tx - u_cq.x;
            let dy: f32 = ty - u_cq.y;
            let dz: f32 = tz - u_cq.z;
            let r2: f32 = fmm_soft_r2(dx, dy, dz, eps2);
            let inv_r: f32 = 1.0 / gpu_sqrt(r2);
            let inv_r2: f32 = inv_r * inv_r;
            let c: f32 = fmm_pair_coeff(u_cq.w, inv_r, inv_r2);
            fx = fx + dx * c;
            fy = fy + dy * c;
            fz = fz + dz * c;
            pt = pt + fmm_pot_term(u_cq.w, inv_r);
        } else if u >= n_leaves {
            // Near leaf: cooperative 64-particle shared-memory load + lockstep P2P
            let lf: u32 = u - n_leaves;
            s_src[lid] = posq[lf * 64 + lid];
            gpu_barrier();
            for j in 0..64 {
                let sj: Vec4 = s_src[j];
                let dx: f32 = tx - sj.x;
                let dy: f32 = ty - sj.y;
                let dz: f32 = tz - sj.z;
                let r2: f32 = fmm_soft_r2(dx, dy, dz, eps2);
                let inv_r: f32 = 1.0 / gpu_sqrt(r2);
                let inv_r2: f32 = inv_r * inv_r;
                let c: f32 = fmm_pair_coeff(sj.w, inv_r, inv_r2);
                fx = fx + dx * c;
                fy = fy + dy * c;
                fz = fz + dz * c;
                pt = pt + fmm_pot_term(sj.w, inv_r);
            }
            gpu_barrier();
        } else {
            // Internal node: push right and left children uniformly
            let left: u32 = u * 2;
            let right: u32 = left + 1;
            gpu_barrier();
            if lid == 0 {
                s_stack[sp] = right;
                s_stack[sp + 1] = left;
            }
            gpu_barrier();
            sp = sp + 2;
        }
    }

    out_fp[pid] = vec4(fx, fy, fz, pt);
}
