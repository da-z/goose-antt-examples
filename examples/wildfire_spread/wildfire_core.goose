// Wildfire Spread & Smoke Plume Forecasting verified kernels (0 externs).
//
// Implements Rothermel (1972) surface fire spread (moisture damping, rate of
// spread, monotone fuel consumption) coupled with 2D upwind advection-diffusion
// PM2.5 smoke transport and surface heat balance, verified in zero-axiom AnTT.

// Explicit 2D advection-diffusion CFL stability check:
//   dt * u_max * inv_dx + 4 * dt * diff * inv_dx^2 <= 0.5
fn wf_cfl_ok(dt: f32, u_max: f32, inv_dx: f32, diff: f32) -> f32 {
    let adv = dt * u_max * inv_dx;
    let dif = 4.0 * dt * diff * inv_dx * inv_dx;
    return if adv + dif <= 0.5 { 1.0 } else { 0.0 };
}

// Rothermel (1972) cubic moisture damping coefficient eta_M in [0, 1]
// using exact binary32 dyadic coefficients:
//   eta_M(r) = clamp(1 - 83/32*r + 327/64*r^2 - 225/64*r^3, 0, 1)
// Exact endpoints: eta_M(0) = 1.0, eta_M(1) = 0.0.
fn wf_moisture_damp(r: f32) -> f32 {
    let r2 = r * r;
    let r3 = r2 * r;
    let poly = 1.0 - 2.59375 * r + 5.109375 * r2 - 3.515625 * r3;
    return if poly < 0.0 {
        0.0
    } else if poly > 1.0 {
        1.0
    } else {
        poly
    };
}

// Rothermel (1972) Rate of Spread:
//   R = ir * xi * (1 + phi_w + phi_s) * inv_rho_q
// Non-negative for all valid fuel/wind/slope inputs; exactly 0 when ir = 0.
fn wf_rothermel_ros(ir: f32, xi: f32, phi_w: f32, phi_s: f32, inv_rho_q: f32) -> f32 {
    let factor = 1.0 + phi_w + phi_s;
    return ir * xi * factor * inv_rho_q;
}

// Monotone fuel-load update in [0, 1]:
//   fuel_next = max(0, fuel - burn_rate * dt)
// Guarantees 0 <= fuel_next <= fuel <= 1 (fire never creates fuel).
fn wf_fuel_burn(fuel: f32, burn_rate: f32, dt: f32) -> f32 {
    let burned = burn_rate * dt;
    let next = fuel - burned;
    return if next < 0.0 { 0.0 } else { next };
}

// 1D finite-volume upwind advection + central diffusion smoke flux:
//   F = (wind >= 0 ? wind * c_l : wind * c_r) - diff * (c_r - c_l)
// Exactly 0 when c_l = c_r and wind = 0.
fn wf_smoke_flux(c_l: f32, c_r: f32, wind: f32, diff: f32) -> f32 {
    let adv = if wind >= 0.0 { wind * c_l } else { wind * c_r };
    let dif = diff * (c_r - c_l);
    return adv - dif;
}

// 2D finite-volume PM2.5 smoke concentration update with emission:
//   c_next = clamp(c + dt_dx * ((fl - fr) + (fb - ft)) + emit, 0, 16)
fn wf_smoke_step(c: f32, fl: f32, fr: f32, fb: f32, ft: f32, emit: f32, dt_dx: f32) -> f32 {
    let div_f = (fl - fr) + (fb - ft);
    let raw = c + dt_dx * div_f + emit;
    return if raw < 0.0 {
        0.0
    } else if raw > 16.0 {
        16.0
    } else {
        raw
    };
}

// Surface fire temperature (above ambient, normalized in [0, 16]):
//   T_next = clamp(T + 8 * burned - cool_rate * dt * T, 0, 16)
fn wf_temp_step(temp: f32, burned: f32, cool_rate: f32, dt: f32) -> f32 {
    let heat = 8.0 * burned;
    let cool = cool_rate * dt * temp;
    let raw = temp + heat - cool;
    return if raw < 0.0 {
        0.0
    } else if raw > 16.0 {
        16.0
    } else {
        raw
    };
}

// 16-cell AVX-512 SIMD fuel-burn pack matching scalar wf_fuel_burn lane-by-lane.
fn wf_fuel_burn16(fuel: f32[16], burn_rate: f32[16], dt: f32) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = wf_fuel_burn(fuel[l], burn_rate[l], dt);
    }
    return out;
}
