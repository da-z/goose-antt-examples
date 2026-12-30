#!/usr/bin/env python3
"""Head-to-head benchmark: Karpathy's upstream nanoGPT (model.py, PyTorch CUDA)
vs Goose-Torch GPU nanoGPT (Vulkan SPIR-V) on the exact same RTX 5080,
identical hyperparameters (n_layer=2, n_head=4, n_embd=128, block_size=64,
batch_size=64, vocab_size=65, bias=False, dropout=0.0, fp32, AdamW),
1,000 training steps (4.10M tokens) + 160-token autoregressive inference.
"""
import os
import sys
import time
import torch

sys.path.insert(0, os.environ.get("NANOGPT_DIR", "/tmp/goose-antt/nanoGPT"))
from model import GPT, GPTConfig

def run_bench(use_compile: bool):
    device = "cuda"
    torch.manual_seed(1337)
    torch.cuda.manual_seed(1337)

    with open(os.environ.get("SHAKESPEARE_TXT", "/tmp/goose-antt/shakespeare/input.txt"), "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
    n_train = int(0.9 * len(data))
    train_data = data[:n_train]

    B, T, C, H, L = 64, 64, 128, 4, 2
    V = len(chars)
    n_steps = 1000
    n_gen = 160

    cfg = GPTConfig(block_size=T, vocab_size=V, n_layer=L, n_head=H, n_embd=C, dropout=0.0, bias=False)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if use_compile:
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.999), weight_decay=0.01)

    def get_batch():
        ix = torch.randint(n_train - T - 1, (B,), device=device)
        offs = torch.arange(T, device=device)
        x = train_data[ix[:, None] + offs[None, :]]
        y = train_data[ix[:, None] + offs[None, :] + 1]
        return x, y

    # Warmup (5 steps, includes torch.compile JIT if enabled)
    for _ in range(5):
        x, y = get_batch()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()

    # Timed 1,000 training steps
    first_loss = 0.0
    last_loss = 0.0
    t0 = time.perf_counter()
    for step in range(n_steps):
        x, y = get_batch()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        if step == 0:
            first_loss = float(loss.item())
        elif step == n_steps - 1:
            last_loss = float(loss.item())
    torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1000.0
    train_tok_s = (n_steps * B * T) / (train_ms / 1000.0)

    # Timed 160-token autoregressive inference (B=1, T<=64)
    model.eval()
    prompt_ids = torch.tensor([[stoi[c] for c in "ROMEO:\n"]], dtype=torch.long, device=device)
    # Warmup inference
    with torch.no_grad():
        _ = model.generate(prompt_ids, max_new_tokens=8, temperature=0.8)
    torch.cuda.synchronize()

    t1 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(prompt_ids, max_new_tokens=n_gen, temperature=0.8)
    torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - t1) * 1000.0
    gen_tok_s = n_gen / (gen_ms / 1000.0)

    tag = "torch.compile" if use_compile else "eager"
    print(
        f"Karpathy nanoGPT (PyTorch {torch.__version__} {tag}) | params={n_params} | "
        f"train {n_steps} steps ({n_steps*B*T} tok): {train_ms:.1f} ms ({train_tok_s/1000.0:.1f} K tok/s) | "
        f"infer {n_gen} tok: {gen_ms:.2f} ms ({gen_tok_s:.0f} tok/s) | "
        f"loss {first_loss:.3f} -> {last_loss:.3f}"
    )

if __name__ == "__main__":
    print(f"CUDA GPU: {torch.cuda.get_device_name(0)}")
    run_bench(use_compile=False)
    run_bench(use_compile=True)
