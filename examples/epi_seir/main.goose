// Epidemic Metapopulation SEIR Ensemble Forecasting Engine (0 externs).
//
// Simulates 65,536 parameter/intervention scenarios over 365 days (23.92M
// region-days) using register-resident AVX-512 `simd for` with Padé(1,1)
// monotone transition probabilities (zero libm) and verified compartment laws.
//
// Modes:
//   default : 4,096 scenarios x 64 days (quick smoke & verification)
//   --bench : 65,536 scenarios x 365 days (23.92M region-days)

import std;
import os;
import epi_core;

// Register-resident AVX-512 integration of `n_packs` 16-scenario blocks over `n_days`.
checkfree inline fn run_chunk(
    n_sc: i64,
    n_days: i64,
    beta: const f32[:],
    sigma: const f32[:],
    gamma: const f32[:],
    nu: const f32[:],
    contact: const f32[:],
    vax_eff: const f32[:],
    s_arr: distinct f32[:],
    e_arr: distinct f32[:],
    i_arr: distinct f32[:],
    r_arr: distinct f32[:],
    peak_i: distinct f32[:],
    dt: f32,
)
    requires n_sc >= 16
        && beta.len >= n_sc && sigma.len >= n_sc && gamma.len >= n_sc
        && nu.len >= n_sc && contact.len >= n_sc && vax_eff.len >= n_sc
        && s_arr.len >= n_sc && e_arr.len >= n_sc && i_arr.len >= n_sc
        && r_arr.len >= n_sc && peak_i.len >= n_sc
{
    simd for idx in 0..n_sc {
        var s = s_arr[idx];
        var e = e_arr[idx];
        var i_cur = i_arr[idx];
        var r = r_arr[idx];
        var pk = i_cur;

        let b = beta[idx];
        let p_ei = epi_prob_step(sigma[idx], dt);
        let p_ir = epi_prob_step(gamma[idx], dt);
        let p_vx = epi_prob_step(nu[idx], dt);
        let c_f = contact[idx];
        let ve = vax_eff[idx];

        for _ in 0..n_days {
            let lam = epi_foi(b, i_cur, c_f, ve);
            let p_inf = epi_prob_step(lam, dt);
            let new_e = epi_flow(s, p_inf);
            let s_rem = s - new_e;
            let vax_flow = epi_flow(s_rem, p_vx);
            let new_i = epi_flow(e, p_ei);
            let new_r = epi_flow(i_cur, p_ir);

            s = epi_s_next(s, new_e, vax_flow);
            e = epi_e_next(e, new_e, new_i);
            i_cur = epi_i_next(i_cur, new_i, new_r);
            r = epi_r_next(r, new_r, vax_flow);
            if i_cur > pk { pk = i_cur; }
        }

        s_arr[idx] = s;
        e_arr[idx] = e;
        i_arr[idx] = i_cur;
        r_arr[idx] = r;
        peak_i[idx] = pk;
    }
}

fn verify_kernels() -> bool {
    if epi_prob_step(0.0, 1.0) != 0.0 { return false; }
    if epi_foi(0.5, 0.0, 1.0, 0.25) != 0.0 { return false; }
    let f = epi_flow(0.5, 0.25);
    if f < 0.0 || f > 0.5 { return false; }

    var cv: f32[16] = [0.0; 16];
    var pv: f32[16] = [0.0; 16];
    for l in 0..16 {
        cv[l] = (l + 1) * 0.0625;
        pv[l] = 0.25;
    }
    let out16 = epi_flow16(cv, pv);
    for l in 0..16 {
        let s = epi_flow(cv[l], pv[l]);
        if out16[l] != s || out16[l] > cv[l] { return false; }
    }
    return true;
}

fn main() {
    if !verify_kernels() {
        print("epi_seir: kernel verification failed");
        exit(1);
    }

    var bench = false;
    let av = args();
    for i in 1..av.len {
        if av[i] == "--bench" { bench = true; }
    }

    let n_sc: i64 = if bench { 65536 } else { 4096 };
    let n_days: i64 = if bench { 365 } else { 64 };
    let dt: f32 = 1.0;

    let hw = hardware_threads();
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && n_workers * 2 <= 16 && ((n_sc / 16) % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    var beta: f32[>..] = []; beta.resize(n_sc, 0.0);
    var sigma: f32[>..] = []; sigma.resize(n_sc, 0.0);
    var gamma: f32[>..] = []; gamma.resize(n_sc, 0.0);
    var nu: f32[>..] = []; nu.resize(n_sc, 0.0);
    var contact: f32[>..] = []; contact.resize(n_sc, 0.0);
    var vax_eff: f32[>..] = []; vax_eff.resize(n_sc, 0.0);
    var s_arr: f32[>..] = []; s_arr.resize(n_sc, 0.0);
    var e_arr: f32[>..] = []; e_arr.resize(n_sc, 0.0);
    var i_arr: f32[>..] = []; i_arr.resize(n_sc, 0.0);
    var r_arr: f32[>..] = []; r_arr.resize(n_sc, 0.0);
    var peak_i: f32[>..] = []; peak_i.resize(n_sc, 0.0);

    // 1. Exact Disease-Free Equilibrium check (I_0 = 0, E_0 = 0, nu = 0)
    for k in 0..n_sc {
        beta[k] = 0.5;
        sigma[k] = 0.25;
        gamma[k] = 0.125;
        nu[k] = 0.0;
        contact[k] = 1.0;
        vax_eff[k] = 0.0;
        s_arr[k] = 1.0;
        e_arr[k] = 0.0;
        i_arr[k] = 0.0;
        r_arr[k] = 0.0;
        peak_i[k] = 0.0;
    }
    run_chunk(n_sc, 16, beta, sigma, gamma, nu, contact, vax_eff, s_arr, e_arr, i_arr, r_arr, peak_i, dt);
    var dfe_err: f32 = 0.0;
    for k in 0..n_sc {
        let d1 = abs(s_arr[k] - 1.0);
        let d2 = abs(e_arr[k]) + abs(i_arr[k]) + abs(r_arr[k]);
        if d1 > dfe_err { dfe_err = d1; }
        if d2 > dfe_err { dfe_err = d2; }
    }

    // 2. Diverse multi-region intervention ensemble
    for k in 0..n_sc {
        beta[k] = 0.25 + (k & 31) * 0.03125;
        sigma[k] = 0.125 + ((k >> 5) & 7) * 0.03125;
        gamma[k] = 0.0625 + ((k >> 8) & 7) * 0.015625;
        nu[k] = ((k >> 11) & 15) * 0.0009765625;
        contact[k] = 0.5 + ((k >> 3) & 15) * 0.0625;
        vax_eff[k] = ((k >> 7) & 15) * 0.03125;
        s_arr[k] = 0.99609375;
        e_arr[k] = 0.001953125;
        i_arr[k] = 0.001953125;
        r_arr[k] = 0.0;
        peak_i[k] = 0.0;
    }

    let chunk_sz = n_sc / n_workers;

    // Warmup
    par for w in 0..n_workers {
        let off = w * chunk_sz;
        let s_c = s_arr.chunk(w, n_workers);
        let e_c = e_arr.chunk(w, n_workers);
        let i_c = i_arr.chunk(w, n_workers);
        let r_c = r_arr.chunk(w, n_workers);
        let p_c = peak_i.chunk(w, n_workers);
        run_chunk(
            chunk_sz, 8,
            beta[off .. off + chunk_sz], sigma[off .. off + chunk_sz],
            gamma[off .. off + chunk_sz], nu[off .. off + chunk_sz],
            contact[off .. off + chunk_sz], vax_eff[off .. off + chunk_sz],
            s_c, e_c, i_c, r_c, p_c, dt,
        );
    }

    // Re-init for clean timed run
    for k in 0..n_sc {
        s_arr[k] = 0.99609375;
        e_arr[k] = 0.001953125;
        i_arr[k] = 0.001953125;
        r_arr[k] = 0.0;
        peak_i[k] = 0.0;
    }

    let t0 = clock_ns();
    par for w in 0..n_workers {
        let off = w * chunk_sz;
        let s_c = s_arr.chunk(w, n_workers);
        let e_c = e_arr.chunk(w, n_workers);
        let i_c = i_arr.chunk(w, n_workers);
        let r_c = r_arr.chunk(w, n_workers);
        let p_c = peak_i.chunk(w, n_workers);
        run_chunk(
            chunk_sz, n_days,
            beta[off .. off + chunk_sz], sigma[off .. off + chunk_sz],
            gamma[off .. off + chunk_sz], nu[off .. off + chunk_sz],
            contact[off .. off + chunk_sz], vax_eff[off .. off + chunk_sz],
            s_c, e_c, i_c, r_c, p_c, dt,
        );
    }
    let dt_ns = clock_ns() - t0;

    var pop_err: f32 = 0.0;
    var r_sum: f64 = 0.0;
    var peak_sum: f64 = 0.0;
    for k in 0..n_sc {
        let tot = s_arr[k] + e_arr[k] + i_arr[k] + r_arr[k];
        let pe = abs(tot - 1.0);
        if pe > pop_err { pop_err = pe; }
        r_sum += r_arr[k];
        peak_sum += peak_i[k];
    }

    let ms = dt_ns / 1000000.0;
    let total_rd = (n_sc * n_days) as f64;
    let grd = total_rd / dt_ns;

    var out: u8[>..] = [];
    format(out, "epi_seir ok | sc=", n_sc, " days=", n_days, " | ");
    format_flt(out, ms, 2);
    format(out, " ms (");
    format_flt(out, grd, 2);
    format(out, " G region-days/s) | dfe_err=");
    format_flt(out, dfe_err, 7);
    format(out, " | pop_err=");
    format_flt(out, pop_err, 7);
    format(out, " | r_sum=");
    format_flt(out, r_sum, 1);
    format(out, " | pk_sum=");
    format_flt(out, peak_sum, 1);
    print(out);
}
