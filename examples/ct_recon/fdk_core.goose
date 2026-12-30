// 3D Cone-Beam CT Feldkamp-Davis-Kress (FDK) verified kernels (0 externs).
//
// Implements pole-free perspective projection denominator, FDK inverse-square
// distance weighting, detector coordinate mapping, convex bilinear resampling,
// detector bounds guard, voxel accumulation, and 16-voxel AVX-512 projection.

// Perspective projection denominator w = d_so + x*cos(theta) + y*sin(theta).
// Strictly positive (>= 1) for d_so in [4, 16] and |x|, |y| <= 1 (pole-free).
fn fdk_proj_denom(d_so: f32, x: f32, y: f32, cos_t: f32, sin_t: f32) -> f32 {
    return d_so + x * cos_t + y * sin_t;
}

// FDK inverse-square distance weight: (d_so / w)^2 = (d_so * inv_w)^2.
fn fdk_inv_w_sq(d_so: f32, inv_w: f32) -> f32 {
    let r = d_so * inv_w;
    return r * r;
}

// Perspective detector coordinate: (num * inv_w) * d_sd + center.
fn fdk_det_coord(num: f32, inv_w: f32, d_sd: f32, center: f32) -> f32 {
    return (num * inv_w) * d_sd + center;
}

// Convex linear interpolation: a * (1 - t) + b * t for t in [0, 1].
fn fdk_lerp1(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

// Convex 2D bilinear detector resampling over 4 neighboring projection pixels.
fn fdk_bilerp(p00: f32, p10: f32, p01: f32, p11: f32, fx: f32, fy: f32) -> f32 {
    let top = fdk_lerp1(p00, p10, fx);
    let bot = fdk_lerp1(p01, p11, fx);
    return fdk_lerp1(top, bot, fy);
}

// Weighted FDK voxel back-projection accumulation.
fn fdk_voxel_accum(acc: f32, weight: f32, sample: f32) -> f32 {
    return acc + weight * sample;
}

// Exact detector bounds guard prior to bilinear pixel indexing.
fn fdk_in_detector(u: f32, v: f32, max_u: f32, max_v: f32) -> bool {
    return u >= 0.0 && u < max_u && v >= 0.0 && v < max_v;
}

// 16-voxel AVX-512 perspective projection denominator along an X-row.
fn fdk_proj_denom16(d_so: f32, x: f32[16], y: f32, cos_t: f32, sin_t: f32) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = fdk_proj_denom(d_so, x[l], y, cos_t, sin_t);
    }
    return out;
}
