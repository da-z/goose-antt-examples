// Verified Hierarchical Branch-and-Bound Cryo-EM Orientation Matching core kernels.
// Cross-disciplinary transfer: 3D Graphics BVH / Metric-Tree Branch-and-Bound
// (Reverse Triangle Inequality + Monotone Partial-Distance Early Exit) applied to
// Structural Biology Cryo-EM 3D Orientation Matching.
//
// Zero `extern` declarations, zero AnTT axioms, 100% pure Goose.

fn bnb_sq_diff(a: f32, b: f32) -> f32 {
    let d = a - b;
    d * d
}

fn bnb_partial_monotone(acc: f32, term: f32) -> f32 {
    acc + term
}

fn bnb_partial_prune(partial_d2: f32, best_d2: f32) -> bool {
    best_d2 < partial_d2
}

fn bnb_tri_lb(dist_c: f32, radius: f32) -> f32 {
    let raw = dist_c - radius;
    if raw < 0.0 { 0.0 } else { raw }
}

fn bnb_cluster_prune(dist_c: f32, radius: f32, best_d: f32) -> bool {
    let lb = dist_c - radius;
    best_d < lb
}

fn bnb_sq_prune_gate(dist_c2: f32, bound_d: f32) -> bool {
    let b2 = bound_d * bound_d;
    b2 < dist_c2
}

fn bnb_best_update(cur_best: f32, cand: f32) -> f32 {
    if cand < cur_best { cand } else { cur_best }
}

fn bnb_sq_diff16(a: f32[16], b: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let d = a[l] - b[l];
        out[l] = d * d;
    }
    out
}
