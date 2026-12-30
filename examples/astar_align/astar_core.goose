// Verified A* Seed-Heuristic Pairwise Alignment core kernels.
// Cross-disciplinary transfer: Robotics A* Pathfinding with Admissible & Consistent
// Seed-Chaining Heuristics (Groot Koerkamp & Ivanov 2024, Bioinformatics) applied to
// Exact Long-Read DNA Alignment.
//
// Zero `extern` declarations, zero AnTT axioms, 100% pure Goose.

fn astar_gap_h(rem_a: i32, rem_b: i32) -> i32 {
    if rem_a >= rem_b { rem_a - rem_b } else { rem_b - rem_a }
}

fn astar_combine_h(h_seed: i32, h_gap: i32) -> i32 {
    if h_seed >= h_gap { h_seed } else { h_gap }
}

fn astar_f_score(g: i32, h: i32) -> i32 {
    g + h
}

fn astar_prune_ok(g: i32, h: i32, best_d: i32) -> bool {
    g + h >= best_d
}

fn astar_goal_f(g: i32, rem_a: i32, rem_b: i32) -> i32 {
    let h = if rem_a >= rem_b { rem_a - rem_b } else { rem_b - rem_a };
    g + h
}

fn astar_diag_reach(cur_far: i32, cand_far: i32) -> i32 {
    if cand_far >= cur_far { cand_far } else { cur_far }
}

fn astar_seed_next_h(cur_h: i32, matched: i32) -> i32 {
    if matched == 0 {
        if cur_h > 0 { cur_h - 1 } else { 0 }
    } else {
        cur_h
    }
}

fn astar_gap_h16(rem_a: i32[16], rem_b: i32[16]) -> i32[16] {
    var out: i32[16] = [0; 16];
    simd for l in 16 {
        let a = rem_a[l];
        let b = rem_b[l];
        out[l] = if a >= b { a - b } else { b - a };
    }
    out
}
