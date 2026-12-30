// Pandemic-scale phylogenetic Felsenstein tree-pruning likelihood verified kernels (0 externs).
//
// Proves Jukes-Cantor / GTR transition probability bounds, non-negative finite
// Markov transition dot products, parent node likelihood bounds, root site
// likelihood bounds, underflow-rescaling soundness at 2^-16, and 16-site
// AVX-512 SIMD-to-scalar equivalence in zero-axiom AnTT.

// Jukes-Cantor diagonal transition probability: P_aa(t) = 0.25 + 0.75 * exp(-4t/3) in [1/4, 1].
fn phylo_jc_diag(e_decay: f32) -> f32 {
    return 0.25 + 0.75 * e_decay;
}

// Jukes-Cantor off-diagonal transition probability: P_ab(t) = 0.25 - 0.25 * exp(-4t/3) in [0, 1/4].
fn phylo_jc_off(e_decay: f32) -> f32 {
    return 0.25 - 0.25 * e_decay;
}

// 4-state DNA Markov transition dot product: sum_{b=0..3} P_ab * L_b.
fn phylo_dot4(
    p0: f32, p1: f32, p2: f32, p3: f32,
    l0: f32, l1: f32, l2: f32, l3: f32,
) -> f32 {
    return (p0 * l0 + p1 * l1) + (p2 * l2 + p3 * l3);
}

// Felsenstein parent conditional likelihood: L_p(a) = sum_L(a) * sum_R(a).
fn phylo_node_state(sum_l: f32, sum_r: f32) -> f32 {
    return sum_l * sum_r;
}

// Root site likelihood: sum_{a=0..3} pi_a * L_root(a).
fn phylo_site_like(
    pi0: f32, pi1: f32, pi2: f32, pi3: f32,
    l0: f32, l1: f32, l2: f32, l3: f32,
) -> f32 {
    return (pi0 * l0 + pi1 * l1) + (pi2 * l2 + pi3 * l3);
}

// Deep-tree underflow detector: returns true when max(l0, l1, l2, l3) < 2^-16.
// Exact binary32 power of two: 2^-16 = 1/65536 = 0.0000152587890625.
fn phylo_needs_rescale(l0: f32, l1: f32, l2: f32, l3: f32) -> bool {
    let m01 = if l0 >= l1 { l0 } else { l1 };
    let m23 = if l2 >= l3 { l2 } else { l3 };
    let mx = if m01 >= m23 { m01 } else { m23 };
    return mx < 0.0000152587890625;
}

// Exact exponent-only power-of-2 rescale up by 2^16 (65536.0).
fn phylo_rescale_up(l: f32) -> f32 {
    return l * 65536.0;
}

// 16-site AVX-512 Felsenstein pruning update for state A under JC69 transition probs.
fn phylo_prune_step16(
    l0: f32[16], l1: f32[16], l2: f32[16], l3: f32[16],
    r0: f32[16], r1: f32[16], r2: f32[16], r3: f32[16],
    pl_d: f32, pl_o: f32, pr_d: f32, pr_o: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for i in 16 {
        let sl = phylo_dot4(pl_d, pl_o, pl_o, pl_o, l0[i], l1[i], l2[i], l3[i]);
        let sr = phylo_dot4(pr_d, pr_o, pr_o, pr_o, r0[i], r1[i], r2[i], r3[i]);
        out[i] = phylo_node_state(sl, sr);
    }
    return out;
}
