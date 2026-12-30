import std;
import math;
import vec;
import binary;

// Verified 3D Lennard-Jones shifted-force Molecular Dynamics kernels (pure Goose, 0 externs).
// Every function below is formally verified in AnTT under exact IEEE 754 binary32 semantics.

// Wrap coordinate `x` into the periodic simulation box `[0, box_l]`.
inline fn wrap_pbc(x: f32, box_l: f32) -> f32 {
    if x >= box_l {
        x - box_l
    } else if x < 0.0 {
        x + box_l
    } else {
        x
    }
}

// Minimum-image displacement in `[-L/2, +L/2]` with exact IEEE 754 antisymmetry.
inline fn min_image(dx: f32, box_l: f32, half_l: f32) -> f32 {
    if dx > half_l {
        dx - box_l
    } else if dx < -half_l {
        dx + box_l
    } else {
        dx
    }
}

// Shifted-force Lennard-Jones radial coefficient `s(r^2)` (reduced units: eps=1, sigma=1,
// cutoff r_cut = 2.5 => r_cut^2 = 6.25, exact binary32 force shift fc = -5234421 / 2^27).
// Returns 0.0 for r^2 >= 6.25 (and vanishes continuously to exact 0.0 at r = 2.5).
inline fn lj_coeff_inner(r2: f32) -> f32 {
    let inv_r2: f32 = 1.0 / r2;
    let sr6: f32 = inv_r2 * inv_r2 * inv_r2;
    let s_lj: f32 = 24.0 * inv_r2 * sr6 * (2.0 * sr6 - 1.0);
    let inv_r: f32 = 1.0 / sqrt(r2);
    let fc: f32 = (-5234421.0 / 16384.0) / 8192.0;
    s_lj - fc * inv_r
}

inline fn lj_coeff_scalar(r2: f32) -> f32 {
    if r2 < 6.25 {
        lj_coeff_inner(r2)
    } else {
        0.0
    }
}

// 16-wide AVX-512 SIMD shifted-force Lennard-Jones radial force coefficient.
inline fn lj_coeff16(r2: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = lj_coeff_scalar(r2[l]);
    }
    out
}

// Pairwise shifted-force Lennard-Jones 3D force vector `F(dr) = coeff(|dr|^2) * dr`.
// Proved to satisfy exact IEEE 754 Newton's 3rd Law `F(-dr) == -F(dr)`.
inline fn lj_pair_force(dx: f32, dy: f32, dz: f32) -> float3 {
    let r2: f32 = dx * dx + dy * dy + dz * dz;
    let c: f32 = lj_coeff_scalar(r2);
    float3 { x: c * dx, y: c * dy, z: c * dz }
}

// Velocity-Verlet half-kick + drift across 16 atoms simultaneously (`f32[16]` AVX-512 ZMM).
inline fn verlet_drift16(
    x: f32[16],
    v: f32[16],
    f: f32[16],
    dt: f32,
    half_dt: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let vh: f32 = v[l] + half_dt * f[l];
        out[l] = x[l] + dt * vh;
    }
    out
}

// Velocity-Verlet full velocity update `(v + half_dt * f0) + half_dt * f1` across 16 atoms.
inline fn verlet_kick16(
    v: f32[16],
    f0: f32[16],
    f1: f32[16],
    half_dt: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let vh: f32 = v[l] + half_dt * f0[l];
        out[l] = vh + half_dt * f1[l];
    }
    out
}

// Single-division shifted-force Lennard-Jones radial coefficient (`1 vsqrtps + 1 vdivps`,
// reusing `inv_r2 = inv_r * inv_r`) used directly in the AVX-512 4x16 force kernel.
inline fn lj_coeff_fast_inner(r2: f32) -> f32 {
    let inv_r: f32 = 1.0 / sqrt(r2);
    let inv_r2: f32 = inv_r * inv_r;
    let sr6: f32 = inv_r2 * inv_r2 * inv_r2;
    let s_lj: f32 = 24.0 * inv_r2 * sr6 * (2.0 * sr6 - 1.0);
    let fc: f32 = (-5234421.0 / 16384.0) / 8192.0;
    s_lj - fc * inv_r
}

inline fn lj_coeff_fast_scalar(r2: f32) -> f32 {
    if r2 < 6.25 {
        lj_coeff_fast_inner(r2)
    } else {
        0.0
    }
}

// Pairwise 3D force vector using single-division `lj_coeff_fast_scalar`:
// proved to satisfy exact IEEE 754 Newton's 3rd Law `F(-dr) == -F(dr)`.
inline fn lj_pair_force_fast(dx: f32, dy: f32, dz: f32) -> float3 {
    let r2: f32 = dx * dx + dy * dy + dz * dz;
    let c: f32 = lj_coeff_fast_scalar(r2);
    float3 { x: c * dx, y: c * dy, z: c * dz }
}

// Symmetric cyclic half-order on cluster indices `0..n_packs-1` for balanced Newton's 3rd Law:
// for every distinct pair `(a, b)` in `0..n_packs-1`, `cyclic_half_keep(a, b, n_packs)` is
// true for exactly one ordering (for both even and odd `n_packs`), guaranteeing zero
// double-counting and zero dropped pairs.
inline fn cyclic_half_keep(my_jp: i64, rp: i64, n_packs: i64) -> bool {
    let diff: i64 = if rp > my_jp { rp - my_jp } else { rp + n_packs - my_jp };
    let twice: i64 = diff * 2;
    if twice < n_packs {
        true
    } else if twice > n_packs {
        false
    } else {
        my_jp < diff
    }
}

// Zero-sqrt shifted-force Lennard-Jones radial coefficient (`1 vdivps`, 0 `vsqrtps`):
// uses exact `1.0 / r2` for the dominant LJ term and 1-step Newton-Raphson IEEE 754 bit-cast
// `rsqrt` (`0x5f375a86 - (bits_of_f32(r2) >> 1)`) for the small force-shift term `-fc * inv_r`.
inline fn lj_coeff_div_rsqrt_inner(r2: f32) -> f32 {
    let inv_r2: f32 = 1.0 / r2;
    let sr6: f32 = inv_r2 * inv_r2 * inv_r2;
    let s_lj: f32 = 24.0 * inv_r2 * sr6 * (2.0 * sr6 - 1.0);
    let y0: f32 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(r2) >> 1));
    let inv_r: f32 = y0 * (1.5 - (0.5 * r2) * (y0 * y0));
    let fc: f32 = (-5234421.0 / 16384.0) / 8192.0;
    s_lj - fc * inv_r
}

inline fn lj_coeff_div_rsqrt_scalar(r2: f32) -> f32 {
    if r2 < 6.25 {
        lj_coeff_div_rsqrt_inner(r2)
    } else {
        0.0
    }
}

// Pairwise 3D force vector using zero-sqrt `lj_coeff_div_rsqrt_scalar`:
// proved to satisfy exact IEEE 754 Newton's 3rd Law `F(-dr) == -F(dr)`.
inline fn lj_pair_force_div_rsqrt(dx: f32, dy: f32, dz: f32) -> float3 {
    let r2: f32 = dx * dx + dy * dy + dz * dz;
    let c: f32 = lj_coeff_div_rsqrt_scalar(r2);
    float3 { x: c * dx, y: c * dy, z: c * dz }
}

// Zero-contention periodic X-slab Newton's 3rd Law half-order scheduler (`n_slabs >= 3`):
// - Within the same slab (`my_slab == j_slab`): delegates to verified `cyclic_half_keep`.
// - Across adjacent slabs: keeps pairs pointing to `(my_slab + 1) % n_slabs` (written to
//   worker `my_slab`'s exclusive `f_halo` buffer) and skips `(my_slab - 1) % n_slabs`.
// Proved strictly antisymmetric & total across all distinct adjacent-slab cluster pairs.
inline fn slab_half_keep(
    my_slab: i64,
    j_slab: i64,
    my_p: i64,
    rp: i64,
    n_slabs: i64,
    n_packs: i64,
) -> bool {
    if my_slab == j_slab {
        cyclic_half_keep(my_p, rp, n_packs)
    } else {
        let next_slab: i64 = if my_slab + 1 < n_slabs { my_slab + 1 } else { 0 };
        j_slab == next_slab
    }
}
