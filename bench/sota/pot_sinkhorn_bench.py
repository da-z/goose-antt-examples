#!/usr/bin/env python3
"""Head-to-head SOTA benchmark: POT (Python Optimal Transport 0.9.7) on the exact sinkhorn_ot
workload (B = 16 batches, N = 1,024 3D points, reg = 0.1, 64 Sinkhorn iterations)."""
import time
import numpy as np
import ot

B = 16
N = 1024
ITERS = 64

def main():
    gen = np.random.default_rng(7)
    src = gen.uniform(-0.6, 0.6, size=(B, N, 3)).astype(np.float64)
    tgt = np.clip(src + gen.uniform(-0.1, 0.1, size=(B, N, 3)) + np.array([0.15, -0.10, 0.08]), -0.7, 0.7)
    a = np.full(N, 1.0 / N, dtype=np.float64)
    b = np.full(N, 1.0 / N, dtype=np.float64)

    # Precompute cost matrices (same as Sinkhorn kernel)
    Ms = [ot.dist(src[i], tgt[i], metric='sqeuclidean') for i in range(B)]

    # Warmup
    _ = ot.bregman.sinkhorn_knopp(a, b, Ms[0], reg=0.1, numItermax=ITERS, stopThr=0.0)

    t0 = time.perf_counter()
    w2_sum = 0.0
    for i in range(B):
        P = ot.bregman.sinkhorn_knopp(a, b, Ms[i], reg=0.1, numItermax=ITERS, stopThr=0.0)
        w2_sum += np.sum(P * Ms[i])
    dt = time.perf_counter() - t0
    eq_flops = 4.0 * B * ITERS * N * N
    print(f"POT 0.9.7 sinkhorn_knopp (CPU): {dt*1e3:.2f} ms | {(eq_flops/dt)*1e-9:.2f} G eff-FLOP/s | w2_sum={w2_sum:.4f}")

if __name__ == "__main__":
    main()
