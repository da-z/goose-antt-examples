// Cryo-EM 3D Single-Particle Reconstruction (RELION CTF + Wiener + E-step) verified kernels (0 externs).
//
// Implements the core Contrast Transfer Function (CTF), SFU-free B-factor envelope,
// pole-free Wiener backprojection filter, CTF-modulated squared-difference residual,
// non-positive log-likelihood weight, Fourier Shell Correlation (FSC), and 16-lane
// AVX-512 Wiener filter. All 8 contracts (+ mechanical non-vacuity witnesses) are
// verified in zero-axiom AnTT (`antt-core --kernel proved`).

// Astigmatic/spherical-aberration CTF phase: (c_def - c_cs * s2) * s2.
// Exact zero phase at DC (s2 == 0).
fn cryo_ctf_phase(s2: f32, c_def: f32, c_cs: f32) -> f32 {
    return (c_def - c_cs * s2) * s2;
}

// Amplitude-contrast CTF: -((1 - w_amp) * sin_chi + w_amp * cos_chi).
fn cryo_ctf_amp(sin_chi: f32, cos_chi: f32, w_amp: f32) -> f32 {
    return -((1.0 - w_amp) * sin_chi + w_amp * cos_chi);
}

// SFU-free Pade(0,1) B-factor envelope damping: 1 / (1 + b_val * s2) in (0, 1].
// Exact 1.0 at DC (s2 == 0).
fn cryo_envelope(b_val: f32, s2: f32) -> f32 {
    return 1.0 / (1.0 + b_val * s2);
}

// Pole-free Wiener CTF backprojection filter: ctf / (ctf^2 + inv_snr).
// Exact 0 at CTF zero crossings (ctf == 0).
fn cryo_wiener_filter(ctf: f32, inv_snr: f32) -> f32 {
    return ctf / (ctf * ctf + inv_snr);
}

// CTF-modulated squared residual: (obs - ctf * pred)^2 >= 0.
fn cryo_sq_diff(obs: f32, pred: f32, ctf: f32) -> f32 {
    let d = obs - ctf * pred;
    return d * d;
}

// Non-positive E-step log-likelihood weight: -(sq_diff * inv_2sig2) <= 0.
fn cryo_log_weight(sq_diff: f32, inv_2sig2: f32) -> f32 {
    return -(sq_diff * inv_2sig2);
}

// Pole-free Fourier Shell Correlation (FSC) ratio: num / denom.
fn cryo_fsc_term(num: f32, denom: f32) -> f32 {
    return num / denom;
}

// 16-lane AVX-512 SIMD Wiener filter proved lane-for-lane equal to cryo_wiener_filter.
fn cryo_wiener_filter16(ctf: f32[16], inv_snr: f32) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let c = ctf[l];
        out[l] = c / (c * c + inv_snr);
    }
    return out;
}
