#!/usr/bin/env python3
"""SOTA GPU benchmark: PyTorch 2.11 F.scaled_dot_product_attention (Standard MHA Decoding)
on the exact same B=16, H=16, L=4096, dh=64 FP32 decoding workload as examples/mla_attn."""

import torch
import torch.nn.functional as F


def main():
    assert torch.cuda.is_available(), "CUDA required"
    B, H, L, dh = 16, 16, 4096, 64
    q = torch.randn(B, H, 1, dh, device="cuda", dtype=torch.float32) * 0.25
    k = torch.randn(B, H, L, dh, device="cuda", dtype=torch.float32) * 0.25
    v = torch.randn(B, H, L, dh, device="cuda", dtype=torch.float32) * 0.25

    for _ in range(10):
        _ = F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    n_runs = 100
    ev0.record()
    for _ in range(n_runs):
        out = F.scaled_dot_product_attention(q, k, v)
    ev1.record()
    torch.cuda.synchronize()

    avg_ms = ev0.elapsed_time(ev1) / n_runs
    mha_flops = 4.0 * B * H * L * dh
    tflops = mha_flops / (avg_ms * 1e9)
    bw_gb_s = (2.0 * B * H * L * dh * 4.0) / (avg_ms * 1e6)
    print(f"PyTorch {torch.__version__} SDPA FP32 MHA Decode (B={B}, H={H}, L={L}, dh={dh}): "
          f"{avg_ms:.4f} ms | {tflops:.2f} TFLOP/s | {bw_gb_s:.1f} GB/s | out_sum={float(out.sum()):.4f}")


if __name__ == "__main__":
    main()
