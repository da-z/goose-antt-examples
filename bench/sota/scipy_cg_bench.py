#!/usr/bin/env python3
"""SOTA CPU benchmark: SciPy sparse CSR + scipy.sparse.linalg.cg (Jacobi-preconditioned)
on the exact same 128x128x64 = 1,048,576-voxel heterogeneous 3D elliptic PDE (64 iters)."""
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, LinearOperator

NX, NY, NZ = 128, 128, 64
TOTAL = NX * NY * NZ
N_ITERS = 64

def main():
    z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing='ij')
    raw_a = (1.5 + 1.2 * np.sin(2.0 * np.pi * x / NX) * np.cos(2.0 * np.pi * y / NY)
             + 0.8 * np.cos(2.0 * np.pi * z / NZ)).astype(np.float32)
    a = np.clip(raw_a, 0.5, 4.0)
    u_ex = (np.sin(np.pi * (x + 1) / (NX + 1)) * np.sin(np.pi * (y + 1) / (NY + 1))
            * np.sin(np.pi * (z + 1) / (NZ + 1))).astype(np.float32).ravel()

    # Build 7-pt SPD CSR matrix
    idx = np.arange(TOTAL, dtype=np.int32).reshape(NZ, NY, NX)
    rows, cols, vals = [], [], []
    diag = np.zeros((NZ, NY, NX), dtype=np.float32)

    for axis, size in [(2, NX), (1, NY), (0, NZ)]:
        sl0 = [slice(None)] * 3; sl0[axis] = slice(0, size - 1)
        sl1 = [slice(None)] * 3; sl1[axis] = slice(1, size)
        face = 0.5 * (a[tuple(sl0)] + a[tuple(sl1)])
        i0 = idx[tuple(sl0)].ravel(); i1 = idx[tuple(sl1)].ravel()
        fv = face.ravel()
        rows.extend([i0, i1]); cols.extend([i1, i0]); vals.extend([-fv, -fv])
        diag[tuple(sl0)] += face; diag[tuple(sl1)] += face
        # Dirichlet boundary faces
        sb0 = [slice(None)] * 3; sb0[axis] = 0
        sb1 = [slice(None)] * 3; sb1[axis] = size - 1
        diag[tuple(sb0)] += a[tuple(sb0)]
        diag[tuple(sb1)] += a[tuple(sb1)]

    rows.append(np.arange(TOTAL, dtype=np.int32))
    cols.append(np.arange(TOTAL, dtype=np.int32))
    vals.append(diag.ravel())
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(TOTAL, TOTAL), dtype=np.float32)
    rhs = A @ u_ex
    inv_diag = (1.0 / diag.ravel()).astype(np.float32)
    M = LinearOperator((TOTAL, TOTAL), matvec=lambda v: inv_diag * v, dtype=np.float32)

    # Warmup
    u, _ = cg(A, rhs, M=M, maxiter=N_ITERS, rtol=0.0, atol=0.0)
    t0 = time.perf_counter()
    u, _ = cg(A, rhs, M=M, maxiter=N_ITERS, rtol=0.0, atol=0.0)
    dt = time.perf_counter() - t0
    rel_res = np.linalg.norm(rhs - A @ u) / np.linalg.norm(rhs)
    g_nnz = (N_ITERS * 7.0 * TOTAL / dt) * 1e-9
    print(f"SciPy CSR + cg (128x128x64, 64 iters): {dt*1e3:.2f} ms | {g_nnz:.2f} G eff-nnz/s | u_sum={np.sum(u):.2f} | rel_res={rel_res:.4f}")

if __name__ == "__main__":
    main()
