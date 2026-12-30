// 2D Rothermel Wildfire Spread & PM2.5 Smoke Plume Forecasting Engine (0 externs).
//
// Coupled surface fire propagation (Rothermel 1972 moisture damping, wind/slope
// spread rate, monotone fuel consumption) + 2D upwind advection-diffusion smoke
// plume transport and heat balance.
//
// Modes:
//   default : 64x64 grid x 16 steps (quick smoke & verification)
//   --bench : 256x256 grid x 128 steps (8.39M cell-steps)

import std;
import os;
import wildfire_core;

// Full-row checkfree AVX-512 step for a single interior row `iy`.
checkfree inline fn step_row(
    nx: i64,
    fuel_c: const f32[:],
    temp_c: const f32[:],
    temp_s: const f32[:],
    temp_n: const f32[:],
    smoke_c: const f32[:],
    smoke_s: const f32[:],
    smoke_n: const f32[:],
    moist_r: const f32[:],
    slope_r: const f32[:],
    fuel_o: distinct f32[:],
    temp_o: distinct f32[:],
    smoke_o: distinct f32[:],
    wx: f32,
    wy: f32,
    diff: f32,
    dt: f32,
    dt_dx: f32,
)
    requires nx >= 18
        && fuel_c.len >= nx && temp_c.len >= nx && temp_s.len >= nx && temp_n.len >= nx
        && smoke_c.len >= nx && smoke_s.len >= nx && smoke_n.len >= nx
        && moist_r.len >= nx && slope_r.len >= nx
        && fuel_o.len >= nx && temp_o.len >= nx && smoke_o.len >= nx
{
    let phi_w: f32 = 0.5;
    let xi: f32 = 0.5;
    let inv_rho_q: f32 = 0.25;
    let cool_rate: f32 = 0.25;

    simd for x in 1..nx - 1 {
        let f_cur = fuel_c[x];
        let t_cur = temp_c[x];
        let t_l = temp_c[x - 1];
        let t_r = temp_c[x + 1];
        let t_s = temp_s[x];
        let t_n = temp_n[x];

        // Neighbor heat preheating (upwind-biased) triggers ignition
        let t_nbr = 0.25 * (t_l + t_r + t_s + t_n);
        let t_eff = if t_cur > t_nbr { t_cur } else { t_nbr };
        let eta_m = wf_moisture_damp(moist_r[x]);
        let ir = if t_eff > 0.25 && f_cur > 0.0 {
            let raw_ir = t_eff * eta_m * f_cur;
            if raw_ir > 16.0 { 16.0 } else { raw_ir }
        } else {
            0.0
        };
        let ros = wf_rothermel_ros(ir, xi, phi_w, slope_r[x], inv_rho_q);
        let burn_rate = if ros > 4.0 { 4.0 } else { ros };
        let f_next = wf_fuel_burn(f_cur, burn_rate, dt);
        let burned = f_cur - f_next;

        // Surface temperature update with neighbor heat conduction
        let t_cond = t_cur + 0.0625 * ((t_l + t_r + t_s + t_n) - 4.0 * t_cur);
        let t_clamped = if t_cond < 0.0 { 0.0 } else if t_cond > 16.0 { 16.0 } else { t_cond };
        let t_next = wf_temp_step(t_clamped, burned, cool_rate, dt);

        // 2D finite-volume upwind advection + central diffusion smoke plume
        let c_cur = smoke_c[x];
        let fl = wf_smoke_flux(smoke_c[x - 1], c_cur, wx, diff);
        let fr = wf_smoke_flux(c_cur, smoke_c[x + 1], wx, diff);
        let fb = wf_smoke_flux(smoke_s[x], c_cur, wy, diff);
        let ft = wf_smoke_flux(c_cur, smoke_n[x], wy, diff);
        let emit = 2.0 * burned;
        let c_next = wf_smoke_step(c_cur, fl, fr, fb, ft, emit, dt_dx);

        fuel_o[x] = f_next;
        temp_o[x] = t_next;
        smoke_o[x] = c_next;
    }
}

fn step_grid(
    nx: i64,
    ny: i64,
    n_workers: i64,
    fuel_in: const f32[:],
    temp_in: const f32[:],
    smoke_in: const f32[:],
    moist: const f32[:],
    slope: const f32[:],
    fuel_out: distinct f32[:],
    temp_out: distinct f32[:],
    smoke_out: distinct f32[:],
    wx: f32,
    wy: f32,
    diff: f32,
    dt: f32,
    dt_dx: f32,
) {
    par for w in 0..n_workers {
        let f_dst = fuel_out.chunk(w, n_workers);
        let t_dst = temp_out.chunk(w, n_workers);
        let s_dst = smoke_out.chunk(w, n_workers);
        let y0 = (w * ny) / n_workers;
        let y1 = ((w + 1) * ny) / n_workers;
        for iy in y0..y1 {
            let base = iy * nx;
            let dst_base = (iy - y0) * nx;
            if iy == 0 || iy == ny - 1 {
                for ix in 0..nx {
                    f_dst[dst_base + ix] = fuel_in[base + ix];
                    t_dst[dst_base + ix] = 0.0;
                    s_dst[dst_base + ix] = 0.0;
                }
            } else {
                f_dst[dst_base] = fuel_in[base];
                t_dst[dst_base] = 0.0;
                s_dst[dst_base] = 0.0;
                f_dst[dst_base + nx - 1] = fuel_in[base + nx - 1];
                t_dst[dst_base + nx - 1] = 0.0;
                s_dst[dst_base + nx - 1] = 0.0;
                step_row(
                    nx,
                    fuel_in[base .. base + nx],
                    temp_in[base .. base + nx],
                    temp_in[base - nx .. base],
                    temp_in[base + nx .. base + 2 * nx],
                    smoke_in[base .. base + nx],
                    smoke_in[base - nx .. base],
                    smoke_in[base + nx .. base + 2 * nx],
                    moist[base .. base + nx],
                    slope[base .. base + nx],
                    f_dst[dst_base .. dst_base + nx],
                    t_dst[dst_base .. dst_base + nx],
                    s_dst[dst_base .. dst_base + nx],
                    wx,
                    wy,
                    diff,
                    dt,
                    dt_dx,
                );
            }
        }
    }
}

fn verify_kernels() -> bool {
    let cfl = wf_cfl_ok(0.125, 1.0, 1.0, 0.0625);
    if cfl != 1.0 { return false; }
    let eta0 = wf_moisture_damp(0.0);
    let eta1 = wf_moisture_damp(1.0);
    if eta0 != 1.0 || eta1 != 0.0 { return false; }
    if wf_rothermel_ros(0.0, 0.5, 0.5, 0.5, 0.25) != 0.0 { return false; }
    if wf_smoke_flux(1.0, 1.0, 0.0, 0.0625) != 0.0 { return false; }

    var fv: f32[16] = [0.0; 16];
    var rv: f32[16] = [0.0; 16];
    for l in 0..16 {
        fv[l] = (l + 1) * 0.0625;
        rv[l] = 1.0;
    }
    let out16 = wf_fuel_burn16(fv, rv, 0.125);
    for l in 0..16 {
        let s = wf_fuel_burn(fv[l], rv[l], 0.125);
        if out16[l] != s || out16[l] > fv[l] { return false; }
    }
    return true;
}

fn main() {
    if !verify_kernels() {
        print("wildfire_spread: kernel verification failed");
        exit(1);
    }

    var bench = false;
    let av = args();
    for i in 1..av.len {
        if av[i] == "--bench" { bench = true; }
    }

    let nx: i64 = if bench { 256 } else { 64 };
    let ny: i64 = if bench { 256 } else { 64 };
    let n_steps: i64 = if bench { 128 } else { 16 };
    let n_cells = nx * ny;

    let hw = hardware_threads();
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && n_workers * 2 <= 16 && (ny % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    let wx: f32 = 0.75;
    let wy: f32 = 0.25;
    let diff: f32 = 0.0625;
    let dt: f32 = 0.125;
    let dt_dx: f32 = 0.125;
    if wf_cfl_ok(dt, wx + wy, 1.0, diff) != 1.0 { exit(2); }

    var fuel_a: f32[>..] = []; fuel_a.resize(n_cells, 0.0);
    var fuel_b: f32[>..] = []; fuel_b.resize(n_cells, 0.0);
    var temp_a: f32[>..] = []; temp_a.resize(n_cells, 0.0);
    var temp_b: f32[>..] = []; temp_b.resize(n_cells, 0.0);
    var smoke_a: f32[>..] = []; smoke_a.resize(n_cells, 0.0);
    var smoke_b: f32[>..] = []; smoke_b.resize(n_cells, 0.0);
    var moist: f32[>..] = []; moist.resize(n_cells, 0.0);
    var slope: f32[>..] = []; slope.resize(n_cells, 0.0);

    // 1. Exact quiescent equilibrium test (no fire, zero smoke, zero wind)
    for i in 0..n_cells {
        fuel_a[i] = 0.75;
        temp_a[i] = 0.0;
        smoke_a[i] = 0.0;
        moist[i] = 0.25;
        slope[i] = 0.5;
    }
    step_grid(
        nx, ny, n_workers,
        fuel_a, temp_a, smoke_a, moist, slope,
        fuel_b, temp_b, smoke_b,
        0.0, 0.0, diff, dt, dt_dx,
    );
    var eq_err: f32 = 0.0;
    for i in 0..n_cells {
        let df = abs(fuel_b[i] - fuel_a[i]);
        let dt_e = abs(temp_b[i]);
        let ds_e = abs(smoke_b[i]);
        if df > eq_err { eq_err = df; }
        if dt_e > eq_err { eq_err = dt_e; }
        if ds_e > eq_err { eq_err = ds_e; }
    }

    // 2. Heterogeneous terrain + western canyon ignition line
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            let h_mod = ((ix * 13 + iy * 7) & 31) * 0.015625;
            fuel_a[idx] = 0.5 + h_mod;
            moist[idx] = 0.125 + ((ix * 5 + iy * 11) & 15) * 0.03125;
            slope[idx] = ((ix + iy * 3) & 7) * 0.25;
            let dy = iy - ny / 2;
            let dx = ix - nx / 4;
            temp_a[idx] = if dx >= -2 && dx <= 2 && dy >= -ny / 6 && dy <= ny / 6 { 6.0 } else { 0.0 };
            smoke_a[idx] = 0.0;
        }
    }

    // Warmup 2 steps
    step_grid(nx, ny, n_workers, fuel_a, temp_a, smoke_a, moist, slope, fuel_b, temp_b, smoke_b, wx, wy, diff, dt, dt_dx);
    step_grid(nx, ny, n_workers, fuel_b, temp_b, smoke_b, moist, slope, fuel_a, temp_a, smoke_a, wx, wy, diff, dt, dt_dx);

    // Re-init for clean timed run
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            let h_mod = ((ix * 13 + iy * 7) & 31) as f32 * 0.015625;
            fuel_a[idx] = 0.5 + h_mod;
            let dy = iy - ny / 2;
            let dx = ix - nx / 4;
            temp_a[idx] = if dx >= -2 && dx <= 2 && dy >= -ny / 6 && dy <= ny / 6 { 6.0 } else { 0.0 };
            smoke_a[idx] = 0.0;
        }
    }

    let t0 = clock_ns();
    var step: i64 = 0;
    while step < n_steps {
        step_grid(nx, ny, n_workers, fuel_a, temp_a, smoke_a, moist, slope, fuel_b, temp_b, smoke_b, wx, wy, diff, dt, dt_dx);
        step_grid(nx, ny, n_workers, fuel_b, temp_b, smoke_b, moist, slope, fuel_a, temp_a, smoke_a, wx, wy, diff, dt, dt_dx);
        step += 2;
    }
    let dt_ns = clock_ns() - t0;

    var smoke_sum: f64 = 0.0;
    var fuel_burned: f64 = 0.0;
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            let h_mod = ((ix * 13 + iy * 7) & 31) * 0.015625;
            let f0 = 0.5 + h_mod;
            fuel_burned += f0 - fuel_a[idx];
            smoke_sum += smoke_a[idx];
        }
    }

    let ms = dt_ns / 1000000.0;
    let total_cs = (n_cells * n_steps) as f64;
    let gcs = total_cs / dt_ns;

    var out: u8[>..] = [];
    format(out, "wildfire_spread ok | ", nx, "x", ny, "x", n_steps, " | ");
    format_flt(out, ms, 2);
    format(out, " ms (");
    format_flt(out, gcs, 2);
    format(out, " G cell-steps/s) | eq_err=");
    format_flt(out, eq_err, 7);
    format(out, " | burned=");
    format_flt(out, fuel_burned, 1);
    format(out, " | smoke=");
    format_flt(out, smoke_sum, 1);
    print(out);
}
