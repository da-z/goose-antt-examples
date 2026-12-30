// Idiomatic Goose GPU kernel for Hodgkin-Huxley Spiking Network.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/hodgkin_huxley` core.

import gpu_lang;
import hh_core from "../examples/hodgkin_huxley";

fn estrin4(u: f32, u2: f32, u4: f32, c0: f32, c1: f32, c2: f32, c3: f32, c4: f32) -> f32 {
    return (c4 * u4) + (((c3 * u + c2) * u2) + (c1 * u + c0));
}

fn estrin5(u: f32, u2: f32, u4: f32, c0: f32, c1: f32, c2: f32, c3: f32, c4: f32, c5: f32) -> f32 {
    return ((c5 * u + c4) * u4) + (((c3 * u + c2) * u2) + (c1 * u + c0));
}

fn hh_qm(u: f32, u2: f32, u4: f32) -> f32 {
    return ((4.13360819 * u + 7.28262695) * u2 + (6.90774353 * u + 3.49980125)) + u4;
}

fn hh_qh(u: f32, u2: f32, u4: f32) -> f32 {
    return (4.68470721 + u) * u4 + ((9.04685387 * u + 8.85754143) * u2 + (4.41549036 * u + 1.18029841));
}

fn hh_qn(u: f32, u2: f32) -> f32 {
    return (4.8437328 + u) * u2 + (6.61861042 * u + 5.08839128);
}

fn exp_volt_decay(gt: f32) -> f32 {
    let x: f32 = gt * 0.00625;
    let x2: f32 = x * x;
    let x4: f32 = x2 * x2;
    let q: f32 = estrin5(x, x2, x4, 0.99999958, -0.99996859, 0.49962687, -0.16502942, 0.038357932, -0.0051073083);
    let h: f32 = q * q;
    return h * h;
}

fn hh_step(i_ext: const f32[:], v_out: distinct f32[:], spk_out: distinct f32[:]) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..i_ext.len {
        var v: f32 = -65.0;
        var m: f32 = 0.052932485;
        var h: f32 = 0.59612075;
        var n: f32 = 0.31767691;
        let ie: f32 = i_ext[i];
        var spk: f32 = 0.0;

        for _ in 0..2000 {
            let u: f32 = (v + 13.5) * 0.0157480315;
            let u2: f32 = u * u;
            let u4: f32 = u2 * u2;

            // 3-way AnTT-verified Montgomery batch inversion for qm, qh, qn (1 reciprocal)
            let qm: f32 = hh_qm(u, u2, u4);
            let qh: f32 = hh_qh(u, u2, u4);
            let qn: f32 = hh_qn(u, u2);
            let qmh: f32 = qm * qh;
            let inv_all: f32 = 1.0 / (qmh * qn);
            let iqm: f32 = (qh * qn) * inv_all;
            let iqh: f32 = (qm * qn) * inv_all;
            let iqn: f32 = qmh * inv_all;

            let pdm: f32 = estrin5(u, u2, u4, 3.24040355, 6.019322, 5.765828, 2.88368479, 0.408770277, -0.0965018083);
            let pbm: f32 = estrin5(u, u2, u4, 0.240111212, 0.919442191, 1.4904952, 1.2732288, 0.569656872, 0.106013778);
            m = gate_step_rat(m, pdm, pbm, iqm);

            let pdh: f32 = estrin5(u, u2, u4, 1.15401405, 4.30053273, 8.64015207, 8.82792016, 4.5675763, 0.974009709);
            let pbh: f32 = estrin4(u, u2, u4, 0.000155477641, 8.8296268e-05, 0.000112964486, -0.000419874501, 0.00022829809);
            h = gate_step_rat(h, pdh, pbh, iqh);

            let pdn: f32 = estrin4(u, u2, u4, 5.02678121, 6.46933264, 4.68350164, 0.920550907, -0.0168496045);
            let pbn: f32 = estrin4(u, u2, u4, 0.053310587, 0.145128147, 0.158284356, 0.0813670739, 0.0164809948);
            n = gate_step_rat(n, pdn, pbn, iqn);

            let g_na: f32 = 120.0 * m * m * m * h;
            let n2: f32 = n * n;
            let g_k: f32 = 36.0 * n2 * n2;
            let g_tot: f32 = g_na + g_k + 0.3;
            let v_inf: f32 = hh_v_inf_ext(g_na, g_k, 0.3, ie);
            let dv: f32 = exp_volt_decay(g_tot);
            let v_next: f32 = voltage_step_scalar(v, v_inf, dv);
            if v < 0.0 && v_next >= 0.0 { spk += 1.0; }
            v = v_next;
        }
        v_out[i] = v;
        spk_out[i] = spk;
    }
}
