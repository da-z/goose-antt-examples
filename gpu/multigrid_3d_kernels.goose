// Idiomatic Goose GPU kernels for AnTT-Verified O(N) 3D Geometric Multigrid V-Cycle.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/multigrid_3d` core
// (`mg_rbgs_step`, `mg_residual_7pt`, `mg_restrict_8pt`, `mg_trilin_blend`, `mg_prolong_add`).
// Zero hand-written GLSL.

import gpu_lang;
import mg_core from "../examples/multigrid_3d";

// 1. Split Red-Black Gauss-Seidel half-sweep (color = 0: red, 1: black).
//    params[0] = n, params[1] = color, params[2] = h2 (as f32), params[3] = inv6 (as f32).
fn mg_smooth_gpu(
    u_dst: f32[:],
    u_src: const f32[:],
    f_col: const f32[:],
    params: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    let n: u32 = params[0] as u32;
    let half: u32 = n / 2;
    let plane: u32 = n * half;
    let total: u32 = n * plane;
    if idx >= total { return; }

    let color: u32 = params[1] as u32;
    let h2: f32 = params[2];
    let inv6: f32 = params[3];

    let z: u32 = idx / plane;
    let rem: u32 = idx - z * plane;
    let y: u32 = rem / half;
    let k: u32 = rem - y * half;
    let shift: u32 = (y + z + color) & 1;

    var w_v: f32 = 0.0;
    var e_v: f32 = 0.0;
    if shift == 0 {
        if k > 0 { w_v = u_src[idx - 1]; }
        e_v = u_src[idx];
    } else {
        w_v = u_src[idx];
        if k + 1 < half { e_v = u_src[idx + 1]; }
    }
    var ym_v: f32 = 0.0;
    var yp_v: f32 = 0.0;
    var zm_v: f32 = 0.0;
    var zp_v: f32 = 0.0;
    if y > 0 { ym_v = u_src[idx - half]; }
    if y + 1 < n { yp_v = u_src[idx + half]; }
    if z > 0 { zm_v = u_src[idx - plane]; }
    if z + 1 < n { zp_v = u_src[idx + plane]; }

    let nb: f32 = (w_v + e_v) + (ym_v + yp_v) + (zm_v + zp_v);
    u_dst[idx] = mg_rbgs_step(nb, f_col[idx], h2, inv6);
}

// 2. Fused 3D 7-point residual + 8-point cell-centered restriction (zero intermediate buffer).
//    params[0] = nf, params[1] = h2, params[2] = inv_h2.
fn mg_restrict_gpu(
    fc_red: f32[:],
    fc_blk: f32[:],
    u_red: const f32[:],
    u_blk: const f32[:],
    f_red: const f32[:],
    f_blk: const f32[:],
    params: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let cid: u32 = gpu_gid_x();
    let nf: u32 = params[0] as u32;
    let nc: u32 = nf / 2;
    let total_c: u32 = nc * nc * nc;
    if cid >= total_c { return; }

    let h2: f32 = params[1];
    let inv_h2: f32 = params[2];
    let hf: u32 = nc;
    let pf: u32 = nf * hf;
    let hc: u32 = nc / 2;
    let pc: u32 = nc * hc;

    let zc: u32 = cid / (nc * nc);
    let rem: u32 = cid - zc * nc * nc;
    let yc: u32 = rem / nc;
    let xc: u32 = rem - yc * nc;

    let z0: u32 = zc * 2;
    let y0: u32 = yc * 2;

    var r0: f32 = 0.0; var r1: f32 = 0.0; var r2: f32 = 0.0; var r3: f32 = 0.0;
    var r4: f32 = 0.0; var r5: f32 = 0.0; var r6: f32 = 0.0; var r7: f32 = 0.0;
    var a: u32 = 0;
    while a < 2 {
        let zf: u32 = z0 + a;
        let zf_off: u32 = zf * pf;
        var b: u32 = 0;
        while b < 2 {
            let yf: u32 = y0 + b;
            let idx: u32 = zf_off + yf * hf + xc;
            let sh_r: u32 = (yf + zf) & 1;

            // Red cell at (zf, yf, k=xc)
            var rw: f32 = 0.0; var re: f32 = 0.0;
            if sh_r == 0 {
                if xc > 0 { rw = u_blk[idx - 1]; }
                re = u_blk[idx];
            } else {
                rw = u_blk[idx];
                if xc + 1 < hf { re = u_blk[idx + 1]; }
            }
            var rym: f32 = 0.0; var ryp: f32 = 0.0; var rzm: f32 = 0.0; var rzp: f32 = 0.0;
            if yf > 0 { rym = u_blk[idx - hf]; }
            if yf + 1 < nf { ryp = u_blk[idx + hf]; }
            if zf > 0 { rzm = u_blk[idx - pf]; }
            if zf + 1 < nf { rzp = u_blk[idx + pf]; }
            let rr: f32 = mg_residual_7pt(u_red[idx], (rw + re) + (rym + ryp) + (rzm + rzp), f_red[idx], h2);

            // Black cell at (zf, yf, k=xc)
            var bw: f32 = 0.0; var be: f32 = 0.0;
            if sh_r == 1 {
                if xc > 0 { bw = u_red[idx - 1]; }
                be = u_red[idx];
            } else {
                bw = u_red[idx];
                if xc + 1 < hf { be = u_red[idx + 1]; }
            }
            var bym: f32 = 0.0; var byp: f32 = 0.0; var bzm: f32 = 0.0; var bzp: f32 = 0.0;
            if yf > 0 { bym = u_red[idx - hf]; }
            if yf + 1 < nf { byp = u_red[idx + hf]; }
            if zf > 0 { bzm = u_red[idx - pf]; }
            if zf + 1 < nf { bzp = u_red[idx + pf]; }
            let rb: f32 = mg_residual_7pt(u_blk[idx], (bw + be) + (bym + byp) + (bzm + bzp), f_blk[idx], h2);

            if a == 0 && b == 0 { r0 = rr; r1 = rb; }
            else if a == 0 && b == 1 { r2 = rr; r3 = rb; }
            else if a == 1 && b == 0 { r4 = rr; r5 = rb; }
            else { r6 = rr; r7 = rb; }
            b = b + 1;
        }
        a = a + 1;
    }

    let r_avg: f32 = mg_restrict_8pt(r0, r1, r2, r3, r4, r5, r6, r7) * inv_h2;
    let c_idx: u32 = zc * pc + yc * hc + (xc / 2);
    if ((xc + yc + zc) & 1) == 0 {
        fc_red[c_idx] = r_avg;
    } else {
        fc_blk[c_idx] = r_avg;
    }
}

// 3. Trilinear 3:1 prolongation with odd Dirichlet reflection (calling AnTT-verified `mg_trilin_blend` + `mg_prolong_add`).
//    params[0] = nf.
fn mg_prolong_gpu(
    uf_red: f32[:],
    uf_blk: f32[:],
    ec_red: const f32[:],
    ec_blk: const f32[:],
    params: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    let nf: u32 = params[0] as u32;
    let nc: u32 = nf / 2;
    let hf: u32 = nc;
    let pf: u32 = nf * hf;
    let total: u32 = nf * pf;
    if idx >= total { return; }

    let hc: u32 = nc / 2;
    let pc: u32 = nc * hc;

    let zf: u32 = idx / pf;
    let rem: u32 = idx - zf * pf;
    let yf: u32 = rem / hf;
    let xc0: u32 = rem - yf * hf;

    let zc0: u32 = zf / 2;
    let yc0: u32 = yf / 2;

    var zc1: u32 = zc0;
    var sz: f32 = 1.0;
    if (zf & 1) == 0 {
        if zc0 > 0 { zc1 = zc0 - 1; } else { sz = -1.0; }
    } else {
        if zc0 + 1 < nc { zc1 = zc0 + 1; } else { sz = -1.0; }
    }

    var yc1: u32 = yc0;
    var sy: f32 = 1.0;
    if (yf & 1) == 0 {
        if yc0 > 0 { yc1 = yc0 - 1; } else { sy = -1.0; }
    } else {
        if yc0 + 1 < nc { yc1 = yc0 + 1; } else { sy = -1.0; }
    }

    var xcl: u32 = xc0;
    var sxl: f32 = 1.0;
    if xc0 > 0 { xcl = xc0 - 1; } else { sxl = -1.0; }

    var xcr: u32 = xc0;
    var sxr: f32 = 1.0;
    if xc0 + 1 < nc { xcr = xc0 + 1; } else { sxr = -1.0; }

    // Blend in Y and Z at x = xc0, xcl, xcr
    let kc0: u32 = xc0 / 2;
    let p00_0: u32 = (xc0 + yc0 + zc0) & 1;
    let v00_0: f32 = if p00_0 == 0 { ec_red[zc0 * pc + yc0 * hc + kc0] } else { ec_blk[zc0 * pc + yc0 * hc + kc0] };
    let p01_0: u32 = (xc0 + yc1 + zc0) & 1;
    let v01_0: f32 = sy * (if p01_0 == 0 { ec_red[zc0 * pc + yc1 * hc + kc0] } else { ec_blk[zc0 * pc + yc1 * hc + kc0] });
    let p10_0: u32 = (xc0 + yc0 + zc1) & 1;
    let v10_0: f32 = sz * (if p10_0 == 0 { ec_red[zc1 * pc + yc0 * hc + kc0] } else { ec_blk[zc1 * pc + yc0 * hc + kc0] });
    let p11_0: u32 = (xc0 + yc1 + zc1) & 1;
    let v11_0: f32 = (sy * sz) * (if p11_0 == 0 { ec_red[zc1 * pc + yc1 * hc + kc0] } else { ec_blk[zc1 * pc + yc1 * hc + kc0] });
    let cyz_0: f32 = mg_trilin_blend(mg_trilin_blend(v00_0, v01_0), mg_trilin_blend(v10_0, v11_0));

    let kcl: u32 = xcl / 2;
    let p00_l: u32 = (xcl + yc0 + zc0) & 1;
    let v00_l: f32 = if p00_l == 0 { ec_red[zc0 * pc + yc0 * hc + kcl] } else { ec_blk[zc0 * pc + yc0 * hc + kcl] };
    let p01_l: u32 = (xcl + yc1 + zc0) & 1;
    let v01_l: f32 = sy * (if p01_l == 0 { ec_red[zc0 * pc + yc1 * hc + kcl] } else { ec_blk[zc0 * pc + yc1 * hc + kcl] });
    let p10_l: u32 = (xcl + yc0 + zc1) & 1;
    let v10_l: f32 = sz * (if p10_l == 0 { ec_red[zc1 * pc + yc0 * hc + kcl] } else { ec_blk[zc1 * pc + yc0 * hc + kcl] });
    let p11_l: u32 = (xcl + yc1 + zc1) & 1;
    let v11_l: f32 = (sy * sz) * (if p11_l == 0 { ec_red[zc1 * pc + yc1 * hc + kcl] } else { ec_blk[zc1 * pc + yc1 * hc + kcl] });
    let cyz_l: f32 = sxl * mg_trilin_blend(mg_trilin_blend(v00_l, v01_l), mg_trilin_blend(v10_l, v11_l));

    let kcr: u32 = xcr / 2;
    let p00_r: u32 = (xcr + yc0 + zc0) & 1;
    let v00_r: f32 = if p00_r == 0 { ec_red[zc0 * pc + yc0 * hc + kcr] } else { ec_blk[zc0 * pc + yc0 * hc + kcr] };
    let p01_r: u32 = (xcr + yc1 + zc0) & 1;
    let v01_r: f32 = sy * (if p01_r == 0 { ec_red[zc0 * pc + yc1 * hc + kcr] } else { ec_blk[zc0 * pc + yc1 * hc + kcr] });
    let p10_r: u32 = (xcr + yc0 + zc1) & 1;
    let v10_r: f32 = sz * (if p10_r == 0 { ec_red[zc1 * pc + yc0 * hc + kcr] } else { ec_blk[zc1 * pc + yc0 * hc + kcr] });
    let p11_r: u32 = (xcr + yc1 + zc1) & 1;
    let v11_r: f32 = (sy * sz) * (if p11_r == 0 { ec_red[zc1 * pc + yc1 * hc + kcr] } else { ec_blk[zc1 * pc + yc1 * hc + kcr] });
    let cyz_r: f32 = sxr * mg_trilin_blend(mg_trilin_blend(v00_r, v01_r), mg_trilin_blend(v10_r, v11_r));

    let e_even: f32 = mg_trilin_blend(cyz_0, cyz_l);
    let e_odd: f32 = mg_trilin_blend(cyz_0, cyz_r);
    if ((yf + zf) & 1) == 0 {
        uf_red[idx] = mg_prolong_add(uf_red[idx], e_even);
        uf_blk[idx] = mg_prolong_add(uf_blk[idx], e_odd);
    } else {
        uf_blk[idx] = mg_prolong_add(uf_blk[idx], e_even);
        uf_red[idx] = mg_prolong_add(uf_red[idx], e_odd);
    }
}

// 4. Zero buffer in VRAM inside reusable command buffer.
fn mg_zero_gpu(buf: f32[:], params: const f32[:]) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    let n: u32 = params[0] as u32;
    if idx < n { buf[idx] = 0.0; }
}

// 5. Fused single-workgroup coarsest-level (4^3 = 32 red + 32 black) exact solver in shared memory.
//    Replaces 32 separate global dispatches + GPU barriers per V-cycle with 1 single dispatch!
fn mg_coarse_solve_gpu(
    u_red: f32[:],
    u_blk: f32[:],
    f_red: const f32[:],
    f_blk: const f32[:],
    params: const f32[:],
) {
    gpu_workgroup(32, 1, 1);
    var sr: f32[32] = [0.0; 32];
    var sb: f32[32] = [0.0; 32];

    let idx: u32 = gpu_lx();
    let h2: f32 = params[2];
    let inv6: f32 = params[3];
    let fr: f32 = f_red[idx];
    let fb: f32 = f_blk[idx];
    sr[idx] = 0.0;
    sb[idx] = 0.0;
    gpu_barrier();

    // n = 4, half = 2, plane = 8
    let z: u32 = idx / 8;
    let rem: u32 = idx - z * 8;
    let y: u32 = rem / 2;
    let k: u32 = rem - y * 2;
    let sh_r: u32 = (y + z) & 1;
    let sh_b: u32 = 1 - sh_r;

    var sw: u32 = 0;
    while sw < 16 {
        // Red sweep
        var rw: f32 = 0.0; var re: f32 = 0.0;
        if sh_r == 0 {
            if k > 0 { rw = sb[idx - 1]; }
            re = sb[idx];
        } else {
            rw = sb[idx];
            if k + 1 < 2 { re = sb[idx + 1]; }
        }
        var rym: f32 = 0.0; var ryp: f32 = 0.0; var rzm: f32 = 0.0; var rzp: f32 = 0.0;
        if y > 0 { rym = sb[idx - 2]; }
        if y + 1 < 4 { ryp = sb[idx + 2]; }
        if z > 0 { rzm = sb[idx - 8]; }
        if z + 1 < 4 { rzp = sb[idx + 8]; }
        sr[idx] = mg_rbgs_step((rw + re) + (rym + ryp) + (rzm + rzp), fr, h2, inv6);
        gpu_barrier();

        // Black sweep
        var bw: f32 = 0.0; var be: f32 = 0.0;
        if sh_b == 0 {
            if k > 0 { bw = sr[idx - 1]; }
            be = sr[idx];
        } else {
            bw = sr[idx];
            if k + 1 < 2 { be = sr[idx + 1]; }
        }
        var bym: f32 = 0.0; var byp: f32 = 0.0; var bzm: f32 = 0.0; var bzp: f32 = 0.0;
        if y > 0 { bym = sr[idx - 2]; }
        if y + 1 < 4 { byp = sr[idx + 2]; }
        if z > 0 { bzm = sr[idx - 8]; }
        if z + 1 < 4 { bzp = sr[idx + 8]; }
        sb[idx] = mg_rbgs_step((bw + be) + (bym + byp) + (bzm + bzp), fb, h2, inv6);
        gpu_barrier();

        sw = sw + 1;
    }

    u_red[idx] = sr[idx];
    u_blk[idx] = sb[idx];
}
