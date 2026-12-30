"""Head-to-head PyTorch 2.11 FP32 SDPA (FlashAttention / Math / MemEfficient) benchmark.

Measures causal multi-head scaled dot-product attention on GPU for B=8, H=8, D=64
across T = 512, 1024, 2048 using torch.nn.functional.scaled_dot_product_attention.
"""

import time
import torch
import torch.nn.functional as F


def bench_shape(B: int, H: int, T: int, D: int, iters: int = 50) -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    q = torch.randn(B, H, T, D, device=device, dtype=torch.float32) * 0.5
    k = torch.randn(B, H, T, D, device=device, dtype=torch.float32) * 0.5
    v = torch.randn(B, H, T, D, device=device, dtype=torch.float32) * 0.5

    # Warmup
    for _ in range(10):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    end.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(end) / iters
    # Dao (2023) causal FlashAttention-2 FLOPs = 2 * B * H * T^2 * D
    flops = 2.0 * B * H * T * T * D
    tflops = flops / (ms * 1e9)
    print(
        f"pytorch_sdpa_fp32 | B={B} H={H} T={T} D={D} | "
        f"{ms:.3f} ms ({tflops:.2f} TFLOP/s) | out_sum={out.sum().item():.1f}"
    )


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name(0)}")
    for T in (512, 1024, 2048):
        bench_shape(8, 8, T, 64, iters=50)
