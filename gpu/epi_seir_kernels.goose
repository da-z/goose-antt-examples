// Idiomatic Goose GPU kernel for Metapopulation SEIR Ensemble.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/epi_seir` core.

import gpu_lang;
import epi_core from "../examples/epi_seir";


fn epi_seir_step(
    beta: const f32[:],
    sigma: const f32[:],
    gamma: const f32[:],
    nu: const f32[:],
    contact: const f32[:],
    vax_eff: const f32[:],
    r_out: distinct f32[:],
    pk_out: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..beta.len {
        let dt: f32 = 1.0;
        var s: f32 = 0.99609375;
        var e: f32 = 0.001953125;
        var ic: f32 = 0.001953125;
        var r: f32 = 0.0;
        var pk: f32 = ic;

        // Loop-invariant precomputation using AnTT-verified kernels:
        let b_eff: f32 = epi_foi(beta[i], 1.0, contact[i], vax_eff[i]);
        let pei: f32 = epi_prob_step(sigma[i], dt);
        let pir: f32 = epi_prob_step(gamma[i], dt);
        let pvx: f32 = epi_prob_step(nu[i], dt);

        // 365 days register-resident; AnTT proves 0 <= flow <= comp so clamps elide.
        for _ in 0..365 {
            let lam: f32 = b_eff * ic;
            let p_inf: f32 = epi_prob_step(lam, dt);
            let ne: f32 = epi_flow(s, p_inf);
            let s_rem: f32 = s - ne;
            let vf: f32 = epi_flow(s_rem, pvx);
            let ni: f32 = epi_flow(e, pei);
            let nr: f32 = epi_flow(ic, pir);

            s = s_rem - vf;
            e = (e - ni) + ne;
            ic = (ic - nr) + ni;
            r = r + nr + vf;
            pk = gpu_max(pk, ic);
        }

        r_out[i] = r;
        pk_out[i] = pk;
    }
}
