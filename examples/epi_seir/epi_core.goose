// Epidemic Metapopulation SEIR Forecasting verified kernels (0 externs).
//
// Implements multi-region age-stratified SEIR transmission with Padé(1,1)
// monotone transition probabilities (zero libm), disease-free equilibrium,
// bounded non-negative compartment flows, and monotone immunity accumulation,
// verified in zero-axiom AnTT.

// Monotone Padé(1,1) transition probability p = (rate * dt) / (1 + rate * dt).
// Strictly in [0, 1] for all rate >= 0, dt >= 0; exactly 0 when rate = 0.
fn epi_prob_step(rate: f32, dt: f32) -> f32 {
    let x = rate * dt;
    let denom = 1.0 + x;
    return x / denom;
}

// Force of infection: lambda = beta * i_frac * contact * (1 - vax_eff).
// Non-negative for all valid inputs; exactly 0 at disease-free equilibrium (i_frac = 0).
fn epi_foi(beta: f32, i_frac: f32, contact: f32, vax_eff: f32) -> f32 {
    let susc_factor = 1.0 - vax_eff;
    return beta * i_frac * contact * susc_factor;
}

// Compartment transition flow: d = comp * prob.
// Guarantees 0 <= d <= comp <= 1 (a compartment never loses more than it holds).
fn epi_flow(comp: f32, prob: f32) -> f32 {
    return comp * prob;
}

// Susceptible compartment update: S_next = max(0, S - (new_e + vax_flow)).
// Guarantees 0 <= S_next <= S <= 1.
fn epi_s_next(s: f32, new_e: f32, vax_flow: f32) -> f32 {
    let out_flow = new_e + vax_flow;
    let raw = s - out_flow;
    return if raw < 0.0 { 0.0 } else { raw };
}

// Exposed compartment update: E_next = clamp(E + new_e - new_i, 0, 1).
fn epi_e_next(e: f32, new_e: f32, new_i: f32) -> f32 {
    let raw = e + new_e - new_i;
    return if raw < 0.0 {
        0.0
    } else if raw > 1.0 {
        1.0
    } else {
        raw
    };
}

// Infectious compartment update: I_next = clamp(I + new_i - new_r, 0, 1).
fn epi_i_next(i_cur: f32, new_i: f32, new_r: f32) -> f32 {
    let raw = i_cur + new_i - new_r;
    return if raw < 0.0 {
        0.0
    } else if raw > 1.0 {
        1.0
    } else {
        raw
    };
}

// Recovered/vaccinated compartment update: R_next = min(1, R + new_r + vax_flow).
// Guarantees R <= R_next <= 1 (monotone immunity accumulation).
fn epi_r_next(r: f32, new_r: f32, vax_flow: f32) -> f32 {
    let gain = new_r + vax_flow;
    let raw = r + gain;
    return if raw > 1.0 { 1.0 } else { raw };
}

// 16-scenario AVX-512 SIMD compartment-flow pack matching scalar epi_flow lane-by-lane.
fn epi_flow16(comp: f32[16], prob: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = epi_flow(comp[l], prob[l]);
    }
    return out;
}
