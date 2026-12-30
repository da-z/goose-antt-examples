#!/usr/bin/env python3
"""Head-to-head PyTorch 2.11 Mini-DeepSeek-V4.1-Flash benchmark on Tiny Shakespeare (RTX 5080).
Exact same architecture as gpu/deepseek_v4_gpu.goose:
  1 Causal Encoder (SWA W=16) + Single Shared Global Latent KV (dc=64) + 2 Causal Decoders (CSA2)
  + 4-stream Sinkhorn mHC + Engram[512, 128] bigram memory + 1 Shared + 4 Routed Top-2 MoE (softplus) + DSpark."""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, c=128, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(c))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


class SinglePassMHC(nn.Module):
    def __init__(self):
        super().__init__()
        h = torch.zeros(4, 4)
        h.fill_diagonal_(2.0)
        self.h_raw = nn.Parameter(h)

    def mix(self, s, y):
        # 4-step Sinkhorn-Knopp projection onto 4x4 Birkhoff polytope
        H = torch.exp(self.h_raw.clamp(-4.0, 4.0))
        for _ in range(4):
            H = H / (H.sum(dim=-1, keepdim=True) + 1e-7)
            H = H / (H.sum(dim=-2, keepdim=True) + 1e-7)
        # s: [4, B, T, C]
        mixed = torch.einsum("ij,jbtc->ibtc", H, s)
        return mixed + 0.25 * y.unsqueeze(0)


class SharedRoutedMoE(nn.Module):
    def __init__(self, c=128, n_exp=4):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Linear(c, n_exp, bias=False)
        self.sh_g = nn.Linear(c, c, bias=False)
        self.sh_u = nn.Linear(c, c, bias=False)
        self.sh_d = nn.Linear(c, c, bias=False)
        self.rg = nn.ModuleList([nn.Linear(c, c, bias=False) for _ in range(n_exp)])
        self.ru = nn.ModuleList([nn.Linear(c, c, bias=False) for _ in range(n_exp)])
        self.rd = nn.ModuleList([nn.Linear(c, c, bias=False) for _ in range(n_exp)])

    def forward(self, x):
        y_sh = self.sh_d(F.silu(self.sh_g(x)) * self.sh_u(x))
        logits = self.router(x).clamp(-16.0, 16.0)
        # Rational softplus noaux_tc scoring (NaN-safe for PyTorch autograd)
        neg_branch = 1.0 / (1.0 + (-logits).clamp(min=0.0))
        pos_branch = logits.clamp(min=0.0) + 1.0 / (1.0 + logits.clamp(min=0.0))
        sc = torch.where(logits < 0, neg_branch, pos_branch)
        topv, topi = torch.topk(sc, 2, dim=-1)
        topg = topv / topv.sum(dim=-1, keepdim=True)
        gates = torch.zeros_like(sc)
        gates.scatter_(-1, topi, topg)
        out = y_sh
        for e in range(self.n_exp):
            ye = self.rd[e](F.silu(self.rg[e](x)) * self.ru[e](x))
            out = out + gates[..., e : e + 1] * ye
        return out


class MiniDeepSeekV4(nn.Module):
    def __init__(self, vocab=65, c=128, h=4, dc=64, t=64):
        super().__init__()
        self.h = h
        self.dh = c // h
        self.t = t
        self.wte = nn.Embedding(vocab, c)
        self.wpe = nn.Embedding(t, c)
        self.engram = nn.Embedding(512, c)
        self.g_eng = nn.Parameter(torch.zeros(c))

        # Encoder Layer 0 (SWA W=16)
        self.ln1_0 = RMSNorm(c)
        self.enc_qkv = nn.Linear(c, 3 * c, bias=False)
        self.wo_0 = nn.Linear(c, c, bias=False)
        self.mhc1_0 = SinglePassMHC()
        self.ln2_0 = RMSNorm(c)
        self.moe_0 = SharedRoutedMoE(c)
        self.mhc2_0 = SinglePassMHC()

        # Single Shared Global Latent KV Projection
        self.wdkv_glob = nn.Linear(c, dc, bias=False)

        # Decoder Layers 1 & 2 (CSA2)
        self.ln1_d = nn.ModuleList([RMSNorm(c) for _ in range(2)])
        self.dec_wq = nn.ModuleList([nn.Linear(c, c, bias=False) for _ in range(2)])
        self.dec_wuk = nn.ModuleList([nn.Linear(dc, c, bias=False) for _ in range(2)])
        self.dec_wuv = nn.ModuleList([nn.Linear(dc, c, bias=False) for _ in range(2)])
        self.wo_d = nn.ModuleList([nn.Linear(c, c, bias=False) for _ in range(2)])
        self.mhc1_d = nn.ModuleList([SinglePassMHC() for _ in range(2)])
        self.ln2_d = nn.ModuleList([RMSNorm(c) for _ in range(2)])
        self.moe_d = nn.ModuleList([SharedRoutedMoE(c) for _ in range(2)])
        self.mhc2_d = nn.ModuleList([SinglePassMHC() for _ in range(2)])

        self.ln_f = RMSNorm(c)
        self.lm_head = nn.Linear(c, vocab, bias=False)
        self.draft_head = nn.Linear(c, vocab, bias=False)

        idx = torch.arange(t)
        causal = idx[:, None] >= idx[None, :]
        swa = causal & ((idx[:, None] - idx[None, :]) < 16)
        self.register_buffer("causal_mask", causal.view(1, 1, t, t))
        self.register_buffer("swa_mask", swa.view(1, 1, t, t))

    def forward(self, tok, targets=None):
        B, T = tok.shape
        pos = torch.arange(T, device=tok.device)
        prev = F.pad(tok[:, :-1], (1, 0), value=0)
        h_eng = (prev * 65 + tok) & 511
        x0 = self.wte(tok) + self.wpe(pos) + torch.sigmoid(self.g_eng) * self.engram(h_eng)
        S = x0.unsqueeze(0).expand(4, -1, -1, -1).contiguous()

        # Encoder Layer 0 (SWA W=16)
        x = S.mean(dim=0)
        qkv = self.enc_qkv(self.ln1_0(x)).view(B, T, 3, self.h, self.dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
        att = att.masked_fill(~self.swa_mask[:, :, :T, :T], float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, -1)
        S = self.mhc1_0.mix(S, self.wo_0(y))
        S = self.mhc2_0.mix(S, self.moe_0(self.ln2_0(S.mean(dim=0))))

        # Shared Global Latent KV
        c_glob = self.wdkv_glob(S.mean(dim=0))

        # Decoder Layers 1 & 2 (CSA2)
        for d in range(2):
            x = S.mean(dim=0)
            q = self.dec_wq[d](self.ln1_d[d](x)).view(B, T, self.h, self.dh).transpose(1, 2)
            k = self.dec_wuk[d](c_glob).view(B, T, self.h, self.dh).transpose(1, 2)
            v = self.dec_wuv[d](c_glob).view(B, T, self.h, self.dh).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
            att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
            y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, -1)
            S = self.mhc1_d[d].mix(S, self.wo_d[d](y))
            S = self.mhc2_d[d].mix(S, self.moe_d[d](self.ln2_d[d](S.mean(dim=0))))

        h_f = self.ln_f(S.mean(dim=0))
        logits = self.lm_head(h_f)
        draft_logits = self.draft_head(h_f)
        loss = None
        if targets is not None:
            ce_main = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            ce_draft = F.cross_entropy(draft_logits[:, :-2, :].reshape(-1, draft_logits.size(-1)), tok[:, 2:].reshape(-1))
            loss = ce_main + 0.3 * ce_draft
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
    model = MiniDeepSeekV4(vocab=V).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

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
        f"PyTorch {torch.__version__} Mini-DeepSeek-V4.1-Flash eager | params={n_params} | "
        f"train {n_steps} steps ({n_steps*B*T} tok): {train_ms:.1f} ms ({train_ktok_s:.1f} K tok/s) | "
        f"loss {first_loss:.3f} -> {final_loss:.3f} | B=1 gen (160 tok): {gen_ms:.2f} ms ({gen_tok_s:.0f} tok/s)"
    )


if __name__ == "__main__":
    main()
