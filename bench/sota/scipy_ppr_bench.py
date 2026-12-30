#!/usr/bin/env python3
"""SOTA CPU benchmark: SciPy 1.18.1 CSR SpMM Power Iteration Personalized PageRank
on the exact same V=262,144, E=4,194,304, Q=16, 64-iteration graph as examples/ppr_push."""

import time
import numpy as np
from scipy.sparse import csr_matrix


def build_graph(V=262144, D=16):
    # Vectorized exact match to examples/ppr_push/main.goose
    u = np.arange(V, dtype=np.uint64)
    cluster = (u // 64) * 64
    h = (u * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(0xBF58476D1CE4E5B9)
    cols = np.empty((V, D), dtype=np.int32)
    v_mask = np.uint64(V - 1)
    for e in range(15):
        h = h * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        cols[:, e] = (cluster + ((h >> np.uint64(33)) & np.uint64(63))).astype(np.int32)
    cols[:, 15] = (((u ^ np.uint64(0x2A555)) + np.uint64(4096)) & v_mask).astype(np.int32)

    rows = np.repeat(np.arange(V, dtype=np.int32), D)
    data = np.full(V * D, np.float32(0.85 / 16.0), dtype=np.float32)
    # Transpose transition matrix P^T so P^T @ X propagates mass from u -> nb
    Pt = csr_matrix((data, (cols.ravel(), rows)), shape=(V, V), dtype=np.float32)
    return Pt


def main():
    V, D, Q, iters = 262144, 16, 16, 64
    alpha = np.float32(0.15)
    Pt = build_graph(V, D)
    seeds = [q * (V // Q) for q in range(Q)]

    def run_once():
        X = np.zeros((V, Q), dtype=np.float32)
        for q, s in enumerate(seeds):
            X[s, q] = 1.0
        for _ in range(iters):
            X = Pt @ X
            for q, s in enumerate(seeds):
                X[s, q] += alpha
        return X

    X = run_once()
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        X = run_once()
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    eq_edges = float(Q) * float(iters) * float(V) * float(D)
    g_edges = eq_edges / (med * 1e9)
    print(f"SciPy 1.18.1 CSR SpMM PPR (V={V}, E={V*D}, Q={Q}, {iters} iters): {med*1e3:.2f} ms | {g_edges:.2f} G edges/s | mass={float(X.sum()):.4f}")


if __name__ == "__main__":
    main()
