// Idiomatic Goose GPU kernels for AnTT-Verified Tal-Ezer & Kosloff Chebyshev Quantum Propagator.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V via
// `goose-antt compile-gpu` using the AnTT-verified `examples/cheb_quantum` core
// (`qm_laplacian_5pt`, `qm_ham_scale`, `qm_cheb_step`, `qm_bessel_accum`,
// `qm_phase_re`, `qm_phase_im`). Zero hand-written GLSL.
//
// Complex wavefunctions are stored planar inside each f32[:] buffer:
// real part at [0..262144), imag part at [262144..524288) for N = 512 x 512 = 262,144 sites.

import gpu_lang;
import cheb_core from "../examples/cheb_quantum";

// 1. Initialize T_0 = psi0, T_1 = H_tilde * psi0, acc = c0 * T_0 - i * c1 * T_1, st_out[0] = 2.
//    Dispatch: (1024, 1, 1) workgroups x 256 threads (262,144 sites).
fn qm_cheb_init_gpu(
    t0_out: distinct f32[:],
    t1_out: distinct f32[:],
    acc_out: distinct f32[:],
    st_out: distinct u32[:],
    psi0: const f32[:],
    pot: const f32[:],
    coeffs: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    let total: u32 = 262144;
    if idx < total {
        let x: u32 = idx & 511;
        let y: u32 = idx >> 9;
        let xm: u32 = (x + 511) & 511;
        let xp: u32 = (x + 1) & 511;
        let ym: u32 = (y + 511) & 511;
        let yp: u32 = (y + 1) & 511;

        let row: u32 = y << 9;
        let i_l: u32 = row + xm;
        let i_r: u32 = row + xp;
        let i_d: u32 = (ym << 9) + x;
        let i_u: u32 = (yp << 9) + x;

        let cr: f32 = psi0[idx];
        let ci: f32 = psi0[total + idx];
        let v: f32 = pot[idx];
        let kin: f32 = -0.375;

        let hr: f32 = kin * qm_laplacian_5pt(cr, psi0[i_l], psi0[i_r], psi0[i_d], psi0[i_u]) + v * cr;
        let hi: f32 = kin * qm_laplacian_5pt(ci, psi0[total + i_l], psi0[total + i_r], psi0[total + i_d], psi0[total + i_u]) + v * ci;

        let tr1: f32 = qm_ham_scale(hr, 2.0 * cr, 0.5);
        let ti1: f32 = qm_ham_scale(hi, 2.0 * ci, 0.5);
        let c0: f32 = coeffs[0];
        let c1: f32 = coeffs[1];

        t0_out[idx] = cr;
        t0_out[total + idx] = ci;
        t1_out[idx] = tr1;
        t1_out[total + idx] = ti1;
        acc_out[idx] = qm_bessel_accum(c0 * cr, c1, ti1);
        acc_out[total + idx] = qm_bessel_accum(c0 * ci, -c1, tr1);
        if idx == 0 {
            st_out[0] = 2;
        }
    }
}

// 2. Chebyshev recurrence step: T_next = 2 * H_tilde * T_cur - T_prev, acc += (-i)^k * c_k * T_next.
//    Dispatch: (1024, 1, 1) workgroups x 256 threads.
fn qm_cheb_step_gpu(
    t_next: distinct f32[:],
    acc_io: distinct f32[:],
    st_out: distinct u32[:],
    t_cur: const f32[:],
    t_prev: const f32[:],
    pot: const f32[:],
    coeffs: const f32[:],
    st_in: const u32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    let total: u32 = 262144;
    if idx < total {
        let x: u32 = idx & 511;
        let y: u32 = idx >> 9;
        let xm: u32 = (x + 511) & 511;
        let xp: u32 = (x + 1) & 511;
        let ym: u32 = (y + 511) & 511;
        let yp: u32 = (y + 1) & 511;

        let row: u32 = y << 9;
        let i_l: u32 = row + xm;
        let i_r: u32 = row + xp;
        let i_d: u32 = (ym << 9) + x;
        let i_u: u32 = (yp << 9) + x;

        let cr: f32 = t_cur[idx];
        let ci: f32 = t_cur[total + idx];
        let v: f32 = pot[idx];
        let kin: f32 = -0.375;

        let hr: f32 = kin * qm_laplacian_5pt(cr, t_cur[i_l], t_cur[i_r], t_cur[i_d], t_cur[i_u]) + v * cr;
        let hi: f32 = kin * qm_laplacian_5pt(ci, t_cur[total + i_l], t_cur[total + i_r], t_cur[total + i_d], t_cur[total + i_u]) + v * ci;

        let nr: f32 = qm_cheb_step(qm_ham_scale(hr, 2.0 * cr, 0.5), t_prev[idx]);
        let ni: f32 = qm_cheb_step(qm_ham_scale(hi, 2.0 * ci, 0.5), t_prev[total + idx]);

        t_next[idx] = nr;
        t_next[total + idx] = ni;

        let k: u32 = st_in[0];
        let ck: f32 = coeffs[k];
        let mode: u32 = k & 3;
        let ar: f32 = acc_io[idx];
        let ai: f32 = acc_io[total + idx];
        if mode == 0 {
            acc_io[idx] = qm_bessel_accum(ar, ck, nr);
            acc_io[total + idx] = qm_bessel_accum(ai, ck, ni);
        } else if mode == 1 {
            acc_io[idx] = qm_bessel_accum(ar, ck, ni);
            acc_io[total + idx] = qm_bessel_accum(ai, -ck, nr);
        } else if mode == 2 {
            acc_io[idx] = qm_bessel_accum(ar, -ck, nr);
            acc_io[total + idx] = qm_bessel_accum(ai, -ck, ni);
        } else {
            acc_io[idx] = qm_bessel_accum(ar, -ck, ni);
            acc_io[total + idx] = qm_bessel_accum(ai, ck, nr);
        }
        if idx == 0 {
            st_out[0] = k + 1;
        }
    }
}

// 3. Global unitary phase rotation exp(-i * E_mid * T) in-place on `acc_io`.
//    Dispatch: (1024, 1, 1) workgroups x 256 threads.
fn qm_phase_gpu(
    acc_io: distinct f32[:],
    coeffs: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_gid_x();
    let total: u32 = 262144;
    if idx < total {
        let cr: f32 = coeffs[86];
        let ci: f32 = coeffs[87];
        let ar: f32 = acc_io[idx];
        let ai: f32 = acc_io[total + idx];
        acc_io[idx] = qm_phase_re(ar, ai, cr, ci);
        acc_io[total + idx] = qm_phase_im(ar, ai, cr, ci);
    }
}
