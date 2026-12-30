// Goose GPU AnTT-Verified Matrix-Free Variable-Coefficient 3D Elliptic PCG
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL).
//
// Solves -div(a(x,y,z) grad u) = f on 128x128x64 = 1,048,576 voxels (7.34M nonzeros)
// for 64 Jacobi-PCG iterations with zero CSR matrix storage and zero host synchronization.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import var_poisson_cg_shaders;

fn main() {
    let nx: i64 = 128;
    let ny: i64 = 128;
    let nz: i64 = 64;
    let plane = nx * ny;
    let total = plane * nz;
    let n_iters: i64 = 64;
    let gx = total / 256;

    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    var a_coeff: f32[>..] = []; a_coeff.resize(total, 1.0);
    var inv_diag: f32[>..] = []; inv_diag.resize(total, 0.0);
    var u_ex: f32[>..] = []; u_ex.resize(total, 0.0);
    var rhs: f32[>..] = []; rhs.resize(total, 0.0);
    var u_out: f32[>..] = []; u_out.resize(total, 0.0);
    var r_out: f32[>..] = []; r_out.resize(total, 0.0);

    let pi: f64 = 3.14159265358979323846;
    let nxf: f64 = nx; let nyf: f64 = ny; let nzf: f64 = nz;
    for zv in 0..nz {
        let zf: f64 = zv;
        let sz = sin(pi * (zf + 1.0) / (nzf + 1.0));
        let cz = cos(2.0 * pi * zf / nzf);
        for yv in 0..ny {
            let yf: f64 = yv;
            let sy = sin(pi * (yf + 1.0) / (nyf + 1.0));
            let cy = cos(2.0 * pi * yf / nyf);
            for xv in 0..nx {
                let xf: f64 = xv;
                let idx = zv * plane + yv * nx + xv;
                let raw_a = (1.5 + 1.2 * sin(2.0 * pi * xf / nxf) * cy + 0.8 * cz) as f32;
                a_coeff[idx] = if raw_a < 0.5 { 0.5 } else if raw_a > 4.0 { 4.0 } else { raw_a };
                let sx = sin(pi * (xf + 1.0) / (nxf + 1.0));
                u_ex[idx] = (sx * sy * sz) as f32;
            }
        }
    }

    var rhs_sq: f64 = 0.0;
    for zv in 0..nz {
        for yv in 0..ny {
            for xv in 0..nx {
                let idx = zv * plane + yv * nx + xv;
                let a0 = a_coeff[idx];
                let uc = u_ex[idx];
                let al = if xv > 0 { 0.5 * (a0 + a_coeff[idx - 1]) } else { a0 };
                let ar = if xv + 1 < nx { 0.5 * (a0 + a_coeff[idx + 1]) } else { a0 };
                let aym = if yv > 0 { 0.5 * (a0 + a_coeff[idx - nx]) } else { a0 };
                let ayp = if yv + 1 < ny { 0.5 * (a0 + a_coeff[idx + nx]) } else { a0 };
                let azm = if zv > 0 { 0.5 * (a0 + a_coeff[idx - plane]) } else { a0 };
                let azp = if zv + 1 < nz { 0.5 * (a0 + a_coeff[idx + plane]) } else { a0 };
                inv_diag[idx] = 1.0 / ((al + ar) + (aym + ayp) + (azm + azp));
                let ul = if xv > 0 { u_ex[idx - 1] } else { 0.0 };
                let ur = if xv + 1 < nx { u_ex[idx + 1] } else { 0.0 };
                let uym = if yv > 0 { u_ex[idx - nx] } else { 0.0 };
                let uyp = if yv + 1 < ny { u_ex[idx + nx] } else { 0.0 };
                let uzm = if zv > 0 { u_ex[idx - plane] } else { 0.0 };
                let uzp = if zv + 1 < nz { u_ex[idx + plane] } else { 0.0 };
                let f = -((al * (ul - uc) + ar * (ur - uc))
                        + (aym * (uym - uc) + ayp * (uyp - uc))
                        + (azm * (uzm - uc) + azp * (uzp - uc)));
                rhs[idx] = f;
                let ff: f64 = f;
                rhs_sq += ff * ff;
            }
        }
    }
    let rhs_norm = sqrt(rhs_sq);

    let b_a    = vk_buf_create(total * 4);
    let b_invd = vk_buf_create(total * 4);
    let b_rhs  = vk_buf_create(total * 4);
    let b_u    = vk_buf_create(total * 4);
    let b_r    = vk_buf_create(total * 4);
    let b_z    = vk_buf_create(total * 4);
    let b_p    = vk_buf_create(total * 4);
    let b_ap   = vk_buf_create(total * 4);
    let b_part = vk_buf_create(gx * 4);
    let b_scal = vk_buf_create(16);

    vk_upload_f32(b_a, a_coeff);
    vk_upload_f32(b_invd, inv_diag);
    vk_upload_f32(b_rhs, rhs);

    let p_init = vk_pipe_create(SHADER_CG_INIT_GPU, 2, 5);
    let ro_init: i64[2] = [b_rhs, b_invd];
    let rw_init: i64[5] = [b_u, b_r, b_z, b_p, b_part];
    vk_pipe_bind(p_init, ro_init, rw_init);

    let p_irz = vk_pipe_create(SHADER_CG_INIT_RZ_GPU, 1, 1);
    let ro_irz: i64[1] = [b_part];
    let rw_irz: i64[1] = [b_scal];
    vk_pipe_bind(p_irz, ro_irz, rw_irz);

    let p_mv = vk_pipe_create(SHADER_CG_MATVEC_DOT_GPU, 2, 2);
    let ro_mv: i64[2] = [b_p, b_a];
    let rw_mv: i64[2] = [b_ap, b_part];
    vk_pipe_bind(p_mv, ro_mv, rw_mv);

    let p_ra = vk_pipe_create(SHADER_CG_REDUCE_ALPHA_GPU, 1, 1);
    let ro_ra: i64[1] = [b_part];
    let rw_ra: i64[1] = [b_scal];
    vk_pipe_bind(p_ra, ro_ra, rw_ra);

    let p_ud = vk_pipe_create(SHADER_CG_UPDATE_DOT_GPU, 4, 4);
    let ro_ud: i64[4] = [b_p, b_ap, b_invd, b_scal];
    let rw_ud: i64[4] = [b_u, b_r, b_z, b_part];
    vk_pipe_bind(p_ud, ro_ud, rw_ud);

    let p_rb = vk_pipe_create(SHADER_CG_REDUCE_BETA_GPU, 1, 1);
    let ro_rb: i64[1] = [b_part];
    let rw_rb: i64[1] = [b_scal];
    vk_pipe_bind(p_rb, ro_rb, rw_rb);

    let p_up = vk_pipe_create(SHADER_CG_UPDATE_P_GPU, 2, 1);
    let ro_up: i64[2] = [b_z, b_scal];
    let rw_up: i64[1] = [b_p];
    vk_pipe_bind(p_up, ro_up, rw_up);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 4 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_init, gx, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_irz, 1, 1, 1);   vk_cmd_barrier();
            for _ in 0..n_iters {
                vk_cmd_dispatch(p_mv, gx, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_ra, 1, 1, 1);  vk_cmd_barrier();
                vk_cmd_dispatch(p_ud, gx, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_rb, 1, 1, 1);  vk_cmd_barrier();
                vk_cmd_dispatch(p_up, gx, 1, 1); vk_cmd_barrier();
            }
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_u, u_out);
            vk_download_f32(b_r, r_out);
            var res_sq: f64 = 0.0;
            var u_sum: f64 = 0.0;
            for i in 0..total {
                let rv: f64 = r_out[i];
                res_sq += rv * rv;
                let uv: f64 = u_out[i];
                u_sum += uv;
            }
            print("Goose GPU Matrix-Free PCG verify: u_sum=", u_sum, " rel_res=", sqrt(res_sq) / rhs_norm, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..8 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 4.0;
                if ms < best_ms { best_ms = ms; }
            }
            let tot_f: f64 = total;
            let it_f: f64 = n_iters;
            let g_nnz = (it_f * 7.0 * tot_f / (best_ms * 1.0e-3)) * 1.0e-9;
            print("Goose GPU Matrix-Free PCG (128x128x64, 64 iters): ",
                  best_ms, " ms/solve | ", g_nnz, " G eff-nnz/s\n");
        }
    }

    vk_shutdown();
}
