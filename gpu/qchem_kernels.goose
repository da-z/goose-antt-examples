// Idiomatic Goose GPU kernel for Quantum Chemistry Boys F_0..F_4.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/quantum_chem` core.

import gpu_lang;
import qchem_core from "../examples/quantum_chem";

fn qchem_boys(t_in: const f32[:], sum_out: distinct f32[:]) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..sum_out.len {
        let t0: f32 = t_in[i & 16383];
        var acc: f32 = 0.0;
        for r in 0..64 {
            let t: f32 = t0 + r * 0.015625;
            var f0: f32 = 0.0;
            var f1: f32 = 0.0;
            var f2: f32 = 0.0;
            var f3: f32 = 0.0;
            var f4: f32 = 0.0;
            if t < 20.0 {
                let e: f32 = gpu_exp(-t);
                f4 = boys_f4_pade(t);
                f3 = boys_downward_step(t, f4, e, 1.0 / 7.0);
                f2 = boys_downward_step(t, f3, e, 1.0 / 5.0);
                f1 = boys_downward_step(t, f2, e, 1.0 / 3.0);
                f0 = boys_downward_step(t, f1, e, 1.0);
            } else {
                let isqrt: f32 = gpu_rsqrt(t);
                let inv2t: f32 = 0.5 * isqrt * isqrt;
                f0 = boys_asymp_f0(isqrt);
                f1 = boys_asymp_step(f0, inv2t, 1.0);
                f2 = boys_asymp_step(f1, inv2t, 3.0);
                f3 = boys_asymp_step(f2, inv2t, 5.0);
                f4 = boys_asymp_step(f3, inv2t, 7.0);
            }
            acc += (f0 + f1 + f2 + f3 + f4);
        }
        sum_out[i] = acc;
    }
}
