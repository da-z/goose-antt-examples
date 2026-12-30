#!/usr/bin/env python3
"""SOTA GPU benchmark: PyTorch 2.11 Top-2 Mixture-of-Experts (Mixtral/DeepSeek style)
loop-over-experts SwiGLU FFN on the exact same N=1024, D=256, H_ff=512, E=8 workload as examples/moe_fused."""

import torch
import torch.nn.functional as F


def main():
    assert torch.cuda.is_available(), "CUDA required"
    N, D, H, E = 1024, 256, 512, 8
    x = torch.randn(N, D, device="cuda", dtype=torch.float32) * 0.2
    w_router = torch.randn(D, E, device="cuda", dtype=torch.float32) * 0.2
    w_gate = torch.randn(E, D, H, device="cuda", dtype=torch.float32) * 0.05
    w_up = torch.randn(E, D, H, device="cuda", dtype=torch.float32) * 0.05
    w_down = torch.randn(E, H, D, device="cuda", dtype=torch.float32) * 0.05

    def moe_forward():
        logits = x @ w_router
        top_v, top_i = torch.topk(logits, 2, dim=-1)
        gates = F.softmax(top_v, dim=-1)
        out = torch.zeros_like(x)
        for e in range(E):
            for slot in range(2):
                mask = top_i[:, slot] == e
                if mask.any():
                    xe = x[mask]
                    h = F.silu(xe @ w_gate[e]) * (xe @ w_up[e])
                    out[mask] += gates[mask, slot : slot + 1] * (h @ w_down[e])
        return out

    for _ in range(5):
        _ = moe_forward()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    n_runs = 50
    ev0.record()
    for _ in range(n_runs):
        y = moe_forward()
    ev1.record()
    torch.cuda.synchronize()

    avg_ms = ev0.elapsed_time(ev1) / n_runs
    flops = float(N) * (2.0 * E * D + 12.0 * D * H)
    tflops = flops / (avg_ms * 1e9)
    print(f"PyTorch {torch.__version__} Top-2 MoE SwiGLU (N={N}, D={D}, H={H}, E={E}): "
          f"{avg_ms:.4f} ms | {tflops:.2f} TFLOP/s | y_sum={float(y.sum()):.4f}")


if __name__ == "__main__":
    main()
