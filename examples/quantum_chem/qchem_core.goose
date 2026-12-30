// Verified quantum chemistry kernels (Boys function F_m(T) + DFT PBE XC).
// 100% pure Goose, 0 externs, 0 axioms in AnTT proofs.
// All binary32 constants are written as exact dyadic rationals `M / 2^k` so
// Clang folds each to a single binary32 constant while AnTT knows its exact value.

struct PbeX16 {
    eps_x: f32[16],
    fx: f32[16],
    dfx: f32[16],
}

// [6/6] rational Padé approximation to Boys function F_4(T) on T in [0, 20].
// Scaled u = T * (13421772 / 2^28) in [0, 1]; all denominator coefficients q_j > 0
// with q_0 = 1.0, so Q(u) >= 1.0 (zero pole risk) and F_4(0) = 1/9 exact in binary32.
inline fn boys_f4_pade(t: f32) -> f32 {
    let inv20: f32 = (13421772.0 / 16384.0) / 16384.0;
    let u: f32 = t * inv20;
    let p6: f32 = (8629237.0 / 8192.0) / 16384.0;
    let p5: f32 = -3063365.0 / 8388608.0;
    let p4: f32 = (14933433.0 / 4096.0) / 4096.0;
    let p3: f32 = -5052819.0 / 4194304.0;
    let p2: f32 = 8197777.0 / 8388608.0;
    let p1: f32 = (-14588603.0 / 4096.0) / 8192.0;
    let p0: f32 = (14913081.0 / 8192.0) / 16384.0;
    let p: f32 = (((((p6 * u + p5) * u + p4) * u + p3) * u + p2) * u + p1) * u + p0;
    let q6: f32 = 309231.0 / 128.0;
    let q5: f32 = 9557513.0 / 8192.0;
    let q4: f32 = 12182835.0 / 16384.0;
    let q3: f32 = 564759.0 / 2048.0;
    let q2: f32 = 4857471.0 / 65536.0;
    let q1: f32 = 13054989.0 / 1048576.0;
    let q: f32 = (((((q6 * u + q5) * u + q4) * u + q3) * u + q2) * u + q1) * u + 1.0;
    p / q
}

// Unconditionally stable downward Boys recursion:
//   F_{m-1}(T) = (2 * T * F_m(T) + exp(-T)) / (2*m - 1).
inline fn boys_downward_step(t: f32, fm: f32, exp_neg_t: f32, inv_2m_minus_1: f32) -> f32 {
    ((2.0 * t) * fm + exp_neg_t) * inv_2m_minus_1
}

// Asymptotic Boys F_0(T) = (sqrt(pi) / 2) * T^(-1/2) for T >= 16 (inv_sqrt_t <= 0.25).
inline fn boys_asymp_f0(inv_sqrt_t: f32) -> f32 {
    let half_sqrt_pi: f32 = (14868421.0 / 4096.0) / 4096.0;
    half_sqrt_pi * inv_sqrt_t
}

// Asymptotic upward Boys recursion for T >= 16 (where exp(-T) < 1.2e-7):
//   F_m(T) = ((2*m - 1) / (2*T)) * F_{m-1}(T).
inline fn boys_asymp_step(f_prev: f32, inv_2t: f32, odd_factor: f32) -> f32 {
    (odd_factor * inv_2t) * f_prev
}

// 16-lane AVX-512 downward Boys recursion step.
fn boys_downward16(t: f32[16], fm: f32[16], et: f32[16], inv_d: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = boys_downward_step(t[l], fm[l], et[l], inv_d[l]);
    }
    out
}

// Vacuum-region low-density guard on Becke quadrature grids: rho >= 2^-40 (~9.09e-13).
inline fn pbe_rho_guard(rho: f32) -> f32 {
    let rho_min: f32 = (1.0 / 1048576.0) / 1048576.0;
    if rho < rho_min { rho_min } else { rho }
}

// PBE exchange enhancement factor (Perdew-Burke-Ernzerhof 1996, kappa = 0.804, mu = 0.21951497):
//   F_x(s^2) = 1 + kappa - kappa / (1 + (mu / kappa) * s^2).
// Provably satisfies the Lieb-Oxford bound 1.0 <= F_x(s^2) <= 1.805 in binary32
// (exact binary32(1.804) = 15133049 / 2^23) and recovers the exact LDA limit F_x(0) = 1.0.
inline fn pbe_fx(s2: f32) -> f32 {
    let mu_over_k: f32 = (9161319.0 / 4096.0) / 8192.0;
    let kappa: f32 = 6744441.0 / 8388608.0;
    let one_plus_k: f32 = 15133049.0 / 8388608.0;
    let denom: f32 = 1.0 + mu_over_k * s2;
    one_plus_k - kappa / denom
}

// Analytical derivative dF_x / d(s^2) = mu / (1 + (mu / kappa) * s^2)^2 in [0, mu].
inline fn pbe_dfx_ds2(s2: f32) -> f32 {
    let mu_over_k: f32 = (9161319.0 / 4096.0) / 8192.0;
    let mu: f32 = 1841425.0 / 8388608.0;
    let denom: f32 = 1.0 + mu_over_k * s2;
    mu / (denom * denom)
}

// PBE exchange energy per electron: eps_x = -(3/4)*(3/pi)^(1/3) * rho^(1/3) * F_x(s^2) <= 0.
inline fn pbe_x_energy(rho_cbrt: f32, fx: f32) -> f32 {
    let cx: f32 = -774435.0 / 1048576.0;
    (cx * rho_cbrt) * fx
}

// 16-lane AVX-512 PBE exchange kernel across 16 Becke quadrature grid points.
fn pbe_x_step16(rho_cbrt: f32[16], s2: f32[16]) -> PbeX16 {
    var eps_x: f32[16] = [0.0; 16];
    var fx: f32[16] = [0.0; 16];
    var dfx: f32[16] = [0.0; 16];
    simd for l in 16 {
        let f = pbe_fx(s2[l]);
        fx[l] = f;
        dfx[l] = pbe_dfx_ds2(s2[l]);
        eps_x[l] = pbe_x_energy(rho_cbrt[l], f);
    }
    PbeX16 { eps_x: eps_x, fx: fx, dfx: dfx }
}
