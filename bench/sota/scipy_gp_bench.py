#!/usr/bin/env python3
"""SOTA CPU benchmark: SciPy 1.18.1 (OpenBLAS LAPACK cho_factor/cho_solve) Exact Cholesky GP
on the exact same N=4096, M=1024, D=16, gamma=0.12, sigma2=0.01 RBF dataset as examples/nystrom_gp."""

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def generate_data(N=4096, M=1024, D=16):
    # Exact same LCG as examples/nystrom_gp/main.goose and bench/c_baselines/nystrom_gp.c
    state = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1

    def lcg_next():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        bits = (state >> 33) & 0x7FFFFFFF
        return np.float32(bits * (1.0 / 2147483648.0))

    def rbf_pade(z):
        z = np.minimum(z, np.float32(64.0))
        t = z * np.float32(0.125)
        q = np.float32(1.0) + t + np.float32(0.5) * t * t
        u = np.float32(1.0) / q
        u2 = u * u
        u4 = u2 * u2
        return u4 * u4

    def target_fn(x):
        d0 = np.sum((x - np.float32(0.5)) ** 2, axis=1)
        d1 = np.sum((x + np.float32(0.45)) ** 2, axis=1)
        s2 = np.array([0.4 if (j & 1) == 0 else -0.4 for j in range(D)], dtype=np.float32)
        s3 = np.array([-0.35 if (j & 2) == 0 else 0.35 for j in range(D)], dtype=np.float32)
        d2 = np.sum((x - s2) ** 2, axis=1)
        d3 = np.sum((x - s3) ** 2, axis=1)
        return (
            np.float32(1.4) * rbf_pade(np.float32(0.18) * d0)
            - np.float32(1.1) * rbf_pade(np.float32(0.22) * d1)
            + np.float32(0.9) * rbf_pade(np.float32(0.15) * d2)
            - np.float32(0.7) * rbf_pade(np.float32(0.20) * d3)
            + np.float32(0.3) * np.sin((x[:, 0] + x[:, 1]).astype(np.float64)).astype(np.float32)
        )

    x_tr = np.empty((N, D), dtype=np.float32)
    noise = np.empty(N, dtype=np.float32)
    for i in range(N):
        for j in range(D):
            x_tr[i, j] = (lcg_next() - np.float32(0.5)) * np.float32(2.4)
        noise[i] = (lcg_next() - np.float32(0.5)) * np.float32(0.04)
    y_tr = target_fn(x_tr) + noise

    x_te = np.empty((M, D), dtype=np.float32)
    for i in range(M):
        for j in range(D):
            x_te[i, j] = (lcg_next() - np.float32(0.5)) * np.float32(2.4)
    y_te = target_fn(x_te)
    return x_tr, y_tr, x_te, y_te


def exact_gp_scipy(x_tr, y_tr, x_te, gamma=np.float32(0.12), sigma2=np.float32(0.01)):
    # Vectorized BLAS-accelerated squared distance: ||a||^2 + ||b||^2 - 2 a b^T
    sq_tr = np.sum(x_tr * x_tr, axis=1)
    d2 = np.maximum(sq_tr[:, None] + sq_tr[None, :] - np.float32(2.0) * (x_tr @ x_tr.T), np.float32(0.0))
    K = np.exp(-gamma * d2)
    K[np.diag_indices_from(K)] += sigma2
    c, lower = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
    alpha = cho_solve((c, lower), y_tr, check_finite=False)

    sq_te = np.sum(x_te * x_te, axis=1)
    d2_te = np.maximum(sq_te[:, None] + sq_tr[None, :] - np.float32(2.0) * (x_te @ x_tr.T), np.float32(0.0))
    K_te = np.exp(-gamma * d2_te)
    return K_te @ alpha


def main():
    N, M, D = 4096, 1024, 16
    x_tr, y_tr, x_te, y_te = generate_data(N, M, D)
    exact_flops = N * N * (3.0 * D + 8.0) + (N ** 3) / 3.0 + 2.0 * N * N + M * N * (3.0 * D + 10.0)

    # Warmup
    y_pred = exact_gp_scipy(x_tr, y_tr, x_te)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        y_pred = exact_gp_scipy(x_tr, y_tr, x_te)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    gflops = exact_flops / (med * 1e9)
    rmse = float(np.sqrt(np.mean((y_pred - y_te) ** 2)))
    print(f"SciPy 1.18.1 OpenBLAS Exact GP (N={N}, M={M}, D={D}): {med*1e3:.2f} ms | {gflops:.2f} GFLOP/s | rmse={rmse:.6f} | pred_sum={float(np.sum(y_pred)):.4f}")


if __name__ == "__main__":
    main()
