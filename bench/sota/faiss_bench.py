#!/usr/bin/env python3
"""Head-to-head SOTA benchmark: Meta FAISS 1.16.1 (AVX-512) on the exact pq_ann workload.
Measures:
  1. faiss.IndexFlatL2 (exact 128-D L2 via AVX-512 / BLAS)
  2. faiss.IndexPQFastScan(128, 16, 4) (Meta's production 4-bit SIMD FastScan PQ)
  3. faiss.IndexIVFPQFastScan(256, 16, 4, nprobe=4) (Meta's production coarse-to-fine IVF-PQ FastScan)
  4. faiss.IndexHNSWFlat(128, 32) (production graph ANN)
on Q = 2,048 queries x N = 65,536 database vectors in D = 128 dimensions (34.36B eq FLOPs).
"""
import time
import numpy as np
import faiss

N_Q = 2048
N_DB = 65536
DIM = 128

def gen_dataset():
    # Structured clustered dataset matching examples/pq_ann/main.goose distribution:
    # 16 subspaces x 16 centroids in [-1.2, 1.2], residual [-0.025, 0.025], query noise [-0.05, 0.05].
    gen = np.random.default_rng(42)
    codebook = gen.uniform(-1.2, 1.2, size=(16, 16, 8)).astype(np.float32)
    codes = gen.integers(0, 16, size=(N_DB, 16), dtype=np.int32)
    db = np.empty((N_DB, DIM), dtype=np.float32)
    for m in range(16):
        db[:, m*8:(m+1)*8] = codebook[m, codes[:, m], :]
    db += gen.uniform(-0.025, 0.025, size=(N_DB, DIM)).astype(np.float32)
    targets = gen.integers(0, N_DB, size=N_Q)
    queries = db[targets] + gen.uniform(-0.05, 0.05, size=(N_Q, DIM)).astype(np.float32)
    return db, queries

def bench_index(name, index, queries, ref_I, n_threads, n_reps=4):
    faiss.omp_set_num_threads(n_threads)
    # Warmup
    D, I = index.search(queries, 1)
    t0 = time.perf_counter()
    for _ in range(n_reps):
        D, I = index.search(queries, 1)
    dt = (time.perf_counter() - t0) / n_reps
    eq_flops = 2.0 * N_Q * N_DB * DIM
    gflops = (eq_flops / dt) * 1e-9
    recall = np.mean(I[:, 0] == ref_I[:, 0]) * 100.0 if ref_I is not None else 100.0
    print(f"FAISS {name:22s} ({n_threads:2d}T): {dt*1e3:7.2f} ms | {gflops:8.2f} G eff-FLOP/s | exact_recall={recall:6.2f}%")
    return I

def main():
    db, queries = gen_dataset()
    faiss.omp_set_num_threads(16)

    # 1. Exact IndexFlatL2
    flat = faiss.IndexFlatL2(DIM)
    flat.add(db)
    ref_I = bench_index("IndexFlatL2", flat, queries, None, 1, n_reps=1)
    bench_index("IndexFlatL2", flat, queries, ref_I, 16, n_reps=3)

    # 2. IndexPQFastScan(128, 16, 4) — Meta's production 4-bit AVX-512 FastScan PQ
    pqfs = faiss.IndexPQFastScan(DIM, 16, 4)
    pqfs.train(db)
    pqfs.add(db)
    bench_index("IndexPQFastScan(16x4)", pqfs, queries, ref_I, 1, n_reps=4)
    bench_index("IndexPQFastScan(16x4)", pqfs, queries, ref_I, 16, n_reps=8)

    # 3. IndexIVFPQFastScan(256, 16, 4) — Meta's production IVF256 + 4-bit AVX-512 FastScan PQ
    quantizer = faiss.IndexFlatL2(DIM)
    ivfpq = faiss.IndexIVFPQFastScan(quantizer, DIM, 256, 16, 4)
    ivfpq.train(db)
    ivfpq.add(db)
    ivfpq.nprobe = 4
    bench_index("IndexIVFPQFastScan(p4)", ivfpq, queries, ref_I, 1, n_reps=8)
    bench_index("IndexIVFPQFastScan(p4)", ivfpq, queries, ref_I, 16, n_reps=16)

    # 4. IndexHNSWFlat(128, 32) — production graph ANN (efSearch=64)
    hnsw = faiss.IndexHNSWFlat(DIM, 32)
    hnsw.hnsw.efConstruction = 64
    hnsw.hnsw.efSearch = 64
    hnsw.add(db)
    bench_index("IndexHNSWFlat(M=32)", hnsw, queries, ref_I, 1, n_reps=4)
    bench_index("IndexHNSWFlat(M=32)", hnsw, queries, ref_I, 16, n_reps=8)

if __name__ == "__main__":
    main()
