#!/usr/bin/env python3
"""SOTA GPU benchmark: PyTorch 2.11 FP32 LLM decode GEMV (F.linear, M=8192, K=4096)
on the exact same workload as examples/int4_gemv."""

import torch
import torch.nn.functional as F


def main():
    assert torch.cuda.is_available(), "CUDA required"
    M, K = 8192, 4096
    w = torch.randn(M, K, device="cuda", dtype=torch.float32) * 0.05
    x = torch.randn(1, K, device="cuda", dtype=torch.float32) * 0.2

    for _ in range(10):
        _ = F.linear(x, w)
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    n_runs = 200
    ev0.record()
    for _ in range(n_runs):
        y = F.linear(x, w)
    ev1.record()
    torch.cuda.synchronize()

    avg_ms = ev0.elapsed_time(ev1) / n_runs
    flops = 2.0 * M * K
    tflops = flops / (avg_ms * 1e9)
    print(f"PyTorch {torch.__version__} FP32 Decode GEMV (M={M}, K={K}): "
          f"{avg_ms:.4f} ms | {tflops:.2f} TFLOP/s | y_sum={float(y.sum()):.4f}")


if __name__ == "__main__":
    main()
