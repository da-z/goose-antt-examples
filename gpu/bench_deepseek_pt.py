#!/usr/bin/env python3
"""Head-to-head PyTorch 2.11 Mini-DeepSeek-V3 benchmark on Tiny Shakespeare (RTX 5080).
Exact same architecture as gpu/deepseek_gpu.goose:
  2 layers, C=128, H=4, d_h=32, MLA d_c=64, E=4 Top-2 MoE SwiGLU H_ff=128, T=64, B=64, V=65."""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(c))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


class MiniMLA(nn.Module):
    def __init__(self, c=128, h=4, dc=64, t=64):
        super().__init__()
        self.h = h
        self.dh = c // h
        self.wq = nn.Linear(c, c, bias=False)
        self.wdkv = nn.Linear(c, dc, bias=False)
        self.wuk = nn.Linear(dc, c, bias=False)
        self.wuv = nn.Linear(dc, c, bias=False)
        self.wo = nn.Linear(c, c, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(t, t)).view(1, 1, t, t))

    def forward(self, x):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.h, self.dh).transpose(1, 2)
        ckv = self.wdkv(x)
        k = self.wuk(ckv).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.wuv(ckv).view(B, T, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)


class Top2MoE(nn.Module):
    def __init__(self, c=128, h_ff=128, n_exp=4):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Linear(c, n_exp, bias=False)
        self.wg = nn.ModuleList([nn.Linear(c, h_ff, bias=False) for _ in range(n_exp)])
        self.wu = nn.ModuleList([nn.Linear(c, h_ff, bias=False) for _ in range(n_exp)])
        self.wd = nn.ModuleList([nn.Linear(h_ff, c, bias=False) for _ in range(n_exp)])

    def forward(self, x):
        logits = self.router(x)
        topv, topi = torch.topk(logits, 2, dim=-1)
        topg = F.softmax(topv, dim=-1)
        gates = torch.zeros_like(logits)
        gates.scatter_(-1, topi, topg)
        out = torch.zeros_like(x)
        for e in range(self.n_exp):
            ye = self.wd[e](F.silu(self.wg[e](x)) * self.wu[e](x))
            out = out + gates[..., e : e + 1] * ye
        return out


class MiniDeepSeekBlock(nn.Module):
    def __init__(self, c=128, h=4, dc=64, h_ff=128, n_exp=4, t=64):
        super().__init__()
        self.ln1 = RMSNorm(c)
        self.mla = MiniMLA(c, h, dc, t)
        self.ln2 = RMSNorm(c)
        self.moe = Top2MoE(c, h_ff, n_exp)

    def forward(self, x):
        x = x + self.mla(self.ln1(x))
        x = x + self.moe(self.ln2(x))
        return x


class MiniDeepSeek(nn.Module):
    def __init__(self, vocab=65, c=128, h=4, dc=64, h_ff=128, n_exp=4, t=64):
        super().__init__()
        self.t = t
        self.wte = nn.Embedding(vocab, c)
        self.wpe = nn.Embedding(t, c)
        self.blocks = nn.ModuleList([MiniDeepSeekBlock(c, h, dc, h_ff, n_exp, t) for _ in range(2)])
        self.ln_f = RMSNorm(c)
        self.lm_head = nn.Linear(c, vocab, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def main():
    assert torch.cuda.is_available(), "CUDA required"
    with open("/tmp/goose-antt/shakespeare/input.txt", "r") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    V = len(chars)
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device="cuda")
    n_train = int(len(data) * 0.9)
    train_data = data[:n_train]

    B, T, n_steps = 64, 64, 1000
    torch.manual_seed(42)
    model = MiniDeepSeek(vocab=V).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    # Warmup
    ix = torch.randint(n_train - T - 1, (B,), device="cuda")
    ar = torch.arange(T, device="cuda")
    xb = train_data[ix[:, None] + ar[None, :]]
    yb = train_data[ix[:, None] + ar[None, :] + 1]
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    first_loss, final_loss = 0.0, 0.0
    for step in range(1, n_steps + 1):
        ix = torch.randint(n_train - T - 1, (B,), device="cuda")
        xb = train_data[ix[:, None] + ar[None, :]]
        yb = train_data[ix[:, None] + ar[None, :] + 1]
        opt.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        opt.step()
        if step == 1:
            first_loss = float(loss.item())
        elif step == n_steps:
            final_loss = float(loss.item())
    torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1000.0
    train_ktok_s = (n_steps * B * T) / (train_ms / 1000.0) / 1000.0

    # B=1 autoregressive generation (160 tokens)
    model.eval()
    prompt = [stoi[c] for c in "ROMEO:\n"]
    ctx = torch.tensor([prompt], dtype=torch.long, device="cuda")
    with torch.no_grad():
        for _ in range(5):
            _ = model(ctx[:, -T:])
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        for _ in range(160):
            logits, _ = model(ctx[:, -T:])
            probs = F.softmax(logits[:, -1, :] / 0.8, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            ctx = torch.cat([ctx, nxt], dim=1)
        torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - tg0) * 1000.0
    gen_tok_s = 160.0 / (gen_ms / 1000.0)

    print(
        f"PyTorch {torch.__version__} Mini-DeepSeek-V3 eager | params={n_params} | "
        f"train {n_steps} steps ({n_steps*B*T} tok): {train_ms:.1f} ms ({train_ktok_s:.1f} K tok/s) | "
        f"loss {first_loss:.3f} -> {final_loss:.3f} | B=1 gen (160 tok): {gen_ms:.2f} ms ({gen_tok_s:.0f} tok/s)"
    )


if __name__ == "__main__":
    main()
