// AnTT-Verified O(N) 3D Geometric Multigrid V-Cycle on Vulkan 1.4 GPU (128x128x128 = 2.10M voxels).
// Zero hand-written GLSL: all 5 compute shaders compiled from `gpu/multigrid_3d_kernels.goose`
// + AnTT-verified `examples/multigrid_3d` core via `goose-antt compile-gpu`.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import multigrid_3d_shaders;

fn make_f32_buf(vals: const f32[:]) -> i64 {
    let id = vk_buf_create(vals.len * 4);
    vk_upload_f32(id, vals);
    id
}

fn main() {
    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    let ns: i64[6] = [128, 64, 32, 16, 8, 4];
    var sz: i64[6] = [0; 6];
    var h2s: f32[6] = [0.0; 6];
    for lv in 0..6 {
        let n = ns[lv];
        sz[lv] = (n * n * n) / 2;
        let h = 1.0 / ((n + 1) as f32);
        h2s[lv] = h * h;
    }
    let inv6: f32 = 1.0 / 6.0;

    // Build exact manufactured RHS on host (identical to CPU & CUDA baseline)
    let n0 = ns[0];
    let half0 = n0 / 2;
    let pf0 = n0 * half0;
    let sz0 = sz[0];
    var ue_r: f32[>..] = []; ue_r.resize(sz0, 0.0);
    var ue_b: f32[>..] = []; ue_b.resize(sz0, 0.0);
    var f0_r: f32[>..] = []; f0_r.resize(sz0, 0.0);
    var f0_b: f32[>..] = []; f0_b.resize(sz0, 0.0);
    let pi: f64 = 3.141592653589793;
    let h0d = 1.0 / ((n0 + 1) as f64);
    for z in 0..n0 {
        let zz = (z + 1) * h0d;
        let sz1 = sin(pi * zz); let sz2 = sin(2.0 * pi * zz);
        for y in 0..n0 {
            let yy = (y + 1) * h0d;
            let sy1 = sin(pi * yy); let sy2 = sin(2.0 * pi * yy);
            let row = (z * n0 + y) * half0;
            for x in 0..n0 {
                let xx = (x + 1) * h0d;
                let uv = (sin(pi * xx) * sy1 * sz1 + 0.25 * sin(3.0 * pi * xx) * sy2 * sz2) as f32;
                let k = x / 2;
                if ((x + y + z) & 1) == 0 { ue_r[row + k] = uv; } else { ue_b[row + k] = uv; }
            }
        }
    }
    let inv_h2_0 = 1.0 / h2s[0];
    for z in 0..n0 {
        let z_off = z * pf0;
        for y in 0..n0 {
            let r_off = z_off + y * half0;
            let sh_r = (y + z) & 1; let sh_b = 1 - sh_r;
            for k in 0..half0 {
                let idx = r_off + k;
                let rw = if sh_r == 0 { (if k > 0 { ue_b[idx - 1] } else { 0.0 }) } else { ue_b[idx] };
                let re = if sh_r == 0 { ue_b[idx] } else { (if k + 1 < half0 { ue_b[idx + 1] } else { 0.0 }) };
                let rym = if y > 0 { ue_b[idx - half0] } else { 0.0 };
                let ryp = if y + 1 < n0 { ue_b[idx + half0] } else { 0.0 };
                let rzm = if z > 0 { ue_b[idx - pf0] } else { 0.0 };
                let rzp = if z + 1 < n0 { ue_b[idx + pf0] } else { 0.0 };
                f0_r[idx] = (6.0 * ue_r[idx] - ((rw + re) + (rym + ryp) + (rzm + rzp))) * inv_h2_0;

                let bw = if sh_b == 0 { (if k > 0 { ue_r[idx - 1] } else { 0.0 }) } else { ue_r[idx] };
                let be = if sh_b == 0 { ue_r[idx] } else { (if k + 1 < half0 { ue_r[idx + 1] } else { 0.0 }) };
                let bym = if y > 0 { ue_r[idx - half0] } else { 0.0 };
                let byp = if y + 1 < n0 { ue_r[idx + half0] } else { 0.0 };
                let bzm = if z > 0 { ue_r[idx - pf0] } else { 0.0 };
                let bzp = if z + 1 < n0 { ue_r[idx + pf0] } else { 0.0 };
                f0_b[idx] = (6.0 * ue_b[idx] - ((bw + be) + (bym + byp) + (bzm + bzp))) * inv_h2_0;
            }
        }
    }

    // Allocate 6-level VRAM buffers + pipelines
    var b_ur: i64[6] = [0; 6];
    var b_ub: i64[6] = [0; 6];
    var b_fr: i64[6] = [0; 6];
    var b_fb: i64[6] = [0; 6];
    var p_sm_r: i64[6] = [0; 6];
    var p_sm_b: i64[6] = [0; 6];
    var p_zr_r: i64[6] = [0; 6];
    var p_zr_b: i64[6] = [0; 6];
    var p_res: i64[5] = [0; 5];
    var p_pro: i64[5] = [0; 5];
    var gx_sm: i64[6] = [0; 6];
    var gx_res: i64[5] = [0; 5];

    var p_coarse: i64 = 0;
    for lv in 0..6 {
        let bytes = sz[lv] * 4;
        b_ur[lv] = vk_buf_create(bytes);
        b_ub[lv] = vk_buf_create(bytes);
        b_fr[lv] = vk_buf_create(bytes);
        b_fb[lv] = vk_buf_create(bytes);
        gx_sm[lv] = (sz[lv] + 255) / 256;

        let pr_r: f32[4] = [ns[lv], 0.0, h2s[lv], inv6];
        let pr_b: f32[4] = [ns[lv], 1.0, h2s[lv], inv6];
        let bp_r = make_f32_buf(pr_r);
        let bp_b = make_f32_buf(pr_b);

        p_sm_r[lv] = vk_pipe_create(SHADER_MG_SMOOTH_GPU, 3, 1);
        let ro_r: i64[3] = [b_ub[lv], b_fr[lv], bp_r];
        let rw_r: i64[1] = [b_ur[lv]];
        vk_pipe_bind(p_sm_r[lv], ro_r, rw_r);

        p_sm_b[lv] = vk_pipe_create(SHADER_MG_SMOOTH_GPU, 3, 1);
        let ro_b: i64[3] = [b_ur[lv], b_fb[lv], bp_b];
        let rw_b: i64[1] = [b_ub[lv]];
        vk_pipe_bind(p_sm_b[lv], ro_b, rw_b);

        let pz: f32[4] = [sz[lv], 0.0, 0.0, 0.0];
        let bp_z = make_f32_buf(pz);
        p_zr_r[lv] = vk_pipe_create(SHADER_MG_ZERO_GPU, 1, 1);
        let ro_z: i64[1] = [bp_z];
        let rw_zr: i64[1] = [b_ur[lv]];
        vk_pipe_bind(p_zr_r[lv], ro_z, rw_zr);

        p_zr_b[lv] = vk_pipe_create(SHADER_MG_ZERO_GPU, 1, 1);
        let rw_zb: i64[1] = [b_ub[lv]];
        vk_pipe_bind(p_zr_b[lv], ro_z, rw_zb);

        if lv == 5 {
            p_coarse = vk_pipe_create(SHADER_MG_COARSE_SOLVE_GPU, 3, 2);
            let ro_c: i64[3] = [b_fr[5], b_fb[5], bp_r];
            let rw_c: i64[2] = [b_ur[5], b_ub[5]];
            vk_pipe_bind(p_coarse, ro_c, rw_c);
        }
    }

    for lv in 0..5 {
        let nf = ns[lv];
        let nc = ns[lv + 1];
        gx_res[lv] = (nc * nc * nc + 255) / 256;

        let pr_res: f32[4] = [nf, h2s[lv], 1.0 / h2s[lv], 0.0];
        let bp_res = make_f32_buf(pr_res);
        p_res[lv] = vk_pipe_create(SHADER_MG_RESTRICT_GPU, 5, 2);
        let ro_res: i64[5] = [b_ur[lv], b_ub[lv], b_fr[lv], b_fb[lv], bp_res];
        let rw_res: i64[2] = [b_fr[lv + 1], b_fb[lv + 1]];
        vk_pipe_bind(p_res[lv], ro_res, rw_res);

        let pr_pro: f32[4] = [nf, 0.0, 0.0, 0.0];
        let bp_pro = make_f32_buf(pr_pro);
        p_pro[lv] = vk_pipe_create(SHADER_MG_PROLONG_GPU, 3, 2);
        let ro_pro: i64[3] = [b_ur[lv + 1], b_ub[lv + 1], bp_pro];
        let rw_pro: i64[2] = [b_ur[lv], b_ub[lv]];
        vk_pipe_bind(p_pro[lv], ro_pro, rw_pro);
    }

    vk_upload_f32(b_fr[0], f0_r);
    vk_upload_f32(b_fb[0], f0_b);

    // Record ENTIRE 5 V(1,1) Multigrid solve (including zeroing u0) into one reusable command buffer!
    let n_vcycles: i64 = 5;
    // Helper closure-style inline recording via 2 passes: warmup + download, then timed resubmit!
    for pass in 0..2 {
        vk_cmd_begin_reusable();
        // Zero initial guess u0 = 0 (apples-to-apples with CUDA Graph cudaMemsetAsync)
        vk_cmd_dispatch(p_zr_r[0], gx_sm[0], 1, 1);
        vk_cmd_dispatch(p_zr_b[0], gx_sm[0], 1, 1);
        vk_cmd_barrier();

        for _ in 0..n_vcycles {
            // Downward leg: L0 -> L5
            for lv in 0..5 {
                vk_cmd_dispatch(p_sm_r[lv], gx_sm[lv], 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_sm_b[lv], gx_sm[lv], 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_res[lv], gx_res[lv], 1, 1);
                if lv < 4 {
                    vk_cmd_dispatch(p_zr_r[lv + 1], gx_sm[lv + 1], 1, 1);
                    vk_cmd_dispatch(p_zr_b[lv + 1], gx_sm[lv + 1], 1, 1);
                }
                vk_cmd_barrier();
            }
            // Coarsest L5 (4^3): 16 RBGS sweeps fused in 1 shared-memory workgroup dispatch!
            vk_cmd_dispatch(p_coarse, 1, 1, 1);
            vk_cmd_barrier();
            // Upward leg: L4 -> L0
            var lv: i64 = 4;
            while lv >= 0 {
                vk_cmd_dispatch(p_pro[lv], gx_sm[lv], 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_sm_r[lv], gx_sm[lv], 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_sm_b[lv], gx_sm[lv], 1, 1); vk_cmd_barrier();
                lv -= 1;
            }
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            var h_ur: f32[>..] = []; h_ur.resize(sz0, 0.0);
            var h_ub: f32[>..] = []; h_ub.resize(sz0, 0.0);
            vk_download_f32(b_ur[0], h_ur);
            vk_download_f32(b_ub[0], h_ub);
            var u_sum: f64 = 0.0;
            var res_sq: f64 = 0.0;
            var f_sq: f64 = 0.0;
            for z in 0..n0 {
                let z_off = z * pf0;
                for y in 0..n0 {
                    let r_off = z_off + y * half0;
                    let sh_r = (y + z) & 1; let sh_b = 1 - sh_r;
                    for k in 0..half0 {
                        let idx = r_off + k;
                        u_sum += (h_ur[idx] as f64) + h_ub[idx];
                        f_sq += (f0_r[idx] as f64) * f0_r[idx] + (f0_b[idx] as f64) * f0_b[idx];
                        let rw = if sh_r == 0 { (if k > 0 { h_ub[idx - 1] } else { 0.0 }) } else { h_ub[idx] };
                        let re = if sh_r == 0 { h_ub[idx] } else { (if k + 1 < half0 { h_ub[idx + 1] } else { 0.0 }) };
                        let rym = if y > 0 { h_ub[idx - half0] } else { 0.0 };
                        let ryp = if y + 1 < n0 { h_ub[idx + half0] } else { 0.0 };
                        let rzm = if z > 0 { h_ub[idx - pf0] } else { 0.0 };
                        let rzp = if z + 1 < n0 { h_ub[idx + pf0] } else { 0.0 };
                        let rr = (f0_r[idx] - (6.0 * h_ur[idx] - ((rw + re) + (rym + ryp) + (rzm + rzp))) * inv_h2_0) as f64;
                        let bw = if sh_b == 0 { (if k > 0 { h_ur[idx - 1] } else { 0.0 }) } else { h_ur[idx] };
                        let be = if sh_b == 0 { h_ur[idx] } else { (if k + 1 < half0 { h_ur[idx + 1] } else { 0.0 }) };
                        let bym = if y > 0 { h_ur[idx - half0] } else { 0.0 };
                        let byp = if y + 1 < n0 { h_ur[idx + half0] } else { 0.0 };
                        let bzm = if z > 0 { h_ur[idx - pf0] } else { 0.0 };
                        let bzp = if z + 1 < n0 { h_ur[idx + pf0] } else { 0.0 };
                        let rb = (f0_b[idx] - (6.0 * h_ub[idx] - ((bw + be) + (bym + byp) + (bzm + bzp))) * inv_h2_0) as f64;
                        res_sq += rr * rr + rb * rb;
                    }
                }
            }
            print("Goose GPU Multigrid V-Cycle verify: u_sum=", u_sum, " rel_res=", sqrt(res_sq / f_sq), "\n");
        } else {
            // Warmup + 10 timed runs
            let _ = vk_cmd_resubmit_timed();
            var tot_ns: f64 = 0.0;
            for _ in 0..10 { tot_ns += vk_cmd_resubmit_timed(); }
            let ms = (tot_ns / 10.0) / 1.0e6;
            let g_eff = (200.0 * 128.0 * 128.0 * 128.0) / (ms * 1.0e6);
            print("Goose GPU Multigrid V-Cycle (N=128^3, 5 V(1,1)): ", ms, " ms | ", g_eff, " G eff-vox-steps/s\n");
        }
    }

    vk_shutdown();
}
