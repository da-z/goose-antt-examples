"""Head-to-head PyTorch 2.11 BF16 KV-cached inference benchmark for SmolLM2-135M-Instruct.

Loads the exact same HuggingFace `/tmp/goose-antt/smollm2/model.safetensors` and
`/tmp/goose-antt/smollm2/tokenizer.json`, runs the exact same 17-token ChatML prompt
and 128-token B=1 greedy decode on GPU, and reports both eager and CUDA Graph tok/s.
"""
import json
import struct
import time
import torch
import torch.nn.functional as F

DEVICE = "cuda"
DTYPE = torch.bfloat16
N_LAYERS = 30
C = 576
H = 9
KV_H = 3
D_H = 64
H_FF = 1536
V = 49152
MAX_SEQ = 512
EPS = 1e-5
THETA = 100000.0


def load_safetensors(path: str):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data = f.read()
    tensors = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        raw = memoryview(data)[s:e]
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(meta["shape"]).to(DEVICE)
        tensors[k] = t
    return tensors


def rms_norm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(DTYPE) * g


def rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x0 = x[..., : D_H // 2]
    x1 = x[..., D_H // 2 :]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


def main():
    t0 = time.perf_counter()
    w = load_safetensors("/tmp/goose-antt/smollm2/model.safetensors")
    with open("/tmp/goose-antt/smollm2/tokenizer.json") as f:
        tok = json.load(f)
    id_to_tok = {v: k for k, v in tok["model"]["vocab"].items()}
    for a in tok.get("added_tokens", []):
        id_to_tok[a["id"]] = a["content"]

    embed = w["model.embed_tokens.weight"]
    norm_fin = w["model.norm.weight"]
    layers = []
    for l in range(N_LAYERS):
        p = f"model.layers.{l}"
        layers.append((
            w[f"{p}.input_layernorm.weight"],
            torch.cat([w[f"{p}.self_attn.q_proj.weight"],
                       w[f"{p}.self_attn.k_proj.weight"],
                       w[f"{p}.self_attn.v_proj.weight"]], dim=0),
            w[f"{p}.self_attn.o_proj.weight"],
            w[f"{p}.post_attention_layernorm.weight"],
            torch.cat([w[f"{p}.mlp.gate_proj.weight"],
                       w[f"{p}.mlp.up_proj.weight"]], dim=0),
            w[f"{p}.mlp.down_proj.weight"],
        ))

    inv_freq = 1.0 / (THETA ** (torch.arange(0, D_H, 2, device=DEVICE, dtype=torch.float32) / D_H))
    positions = torch.arange(MAX_SEQ, device=DEVICE, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos_tab = freqs.cos().to(DTYPE)  # [MAX_SEQ, 32]
    sin_tab = freqs.sin().to(DTYPE)

    k_cache = torch.zeros(N_LAYERS, KV_H, MAX_SEQ, D_H, device=DEVICE, dtype=DTYPE)
    v_cache = torch.zeros(N_LAYERS, KV_H, MAX_SEQ, D_H, device=DEVICE, dtype=DTYPE)

    @torch.inference_mode()
    def step_fn(tok_id: int, pos: int) -> int:
        x = embed[tok_id : tok_id + 1]  # [1, C]
        c = cos_tab[pos].view(1, 1, 1, 32)
        s = sin_tab[pos].view(1, 1, 1, 32)
        cur_len = pos + 1
        for l, (n1, w_qkv, w_o, n2, w_gu, w_dn) in enumerate(layers):
            xn = rms_norm(x, n1)
            qkv = F.linear(xn, w_qkv)
            q = qkv[:, :576].view(1, H, 1, D_H)
            k = qkv[:, 576:768].view(1, KV_H, 1, D_H)
            v = qkv[:, 768:].view(1, KV_H, 1, D_H)
            q = rope_neox(q, c, s)
            k = rope_neox(k, c, s)
            k_cache[l, :, pos, :] = k[0, :, 0, :]
            v_cache[l, :, pos, :] = v[0, :, 0, :]
            kc = k_cache[l, :, :cur_len, :].unsqueeze(0)
            vc = v_cache[l, :, :cur_len, :].unsqueeze(0)
            att = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True).reshape(1, C)
            x = x + F.linear(att, w_o)
            xn = rms_norm(x, n2)
            gu = F.linear(xn, w_gu)
            h = F.silu(gu[:, :H_FF]) * gu[:, H_FF:]
            x = x + F.linear(h, w_dn)
        logits = F.linear(rms_norm(x, norm_fin), embed)
        return int(logits.argmax(dim=-1).item())

    prompt = [1, 4093, 198, 36971, 638, 9354, 1806, 281, 827, 8545, 30, 2, 198, 1, 520, 9531, 198]

    # Warmup
    pos = 0
    for tid in prompt:
        nxt = step_fn(tid, pos)
        pos += 1
    for _ in range(8):
        nxt = step_fn(nxt, pos)
        pos += 1
    torch.cuda.synchronize()

    # Timed run (exact same prompt + 128 tokens)
    pos = 0
    for tid in prompt:
        nxt = step_fn(tid, pos)
        pos += 1
    torch.cuda.synchronize()

    gen = []
    t_g0 = time.perf_counter()
    for _ in range(128):
        gen.append(nxt)
        nxt = step_fn(nxt, pos)
        pos += 1
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t_g0) * 1000.0

    # Decode until EOS (2 or 0)
    out_ids = []
    for g in gen:
        if g in (0, 2):
            break
        out_ids.append(g)
    text = "".join(id_to_tok.get(i, "") for i in out_ids).replace("\u0120", " ").replace("\u010a", "\n")

    print(f"PyTorch {torch.__version__} ({torch.cuda.get_device_name(0)}) SmolLM2-135M-Instruct BF16:")
    print(text)
    print(f"\nPyTorch Eager Decode (128 tok, B=1, 30L BF16): {wall_ms:.2f} ms ({wall_ms/128:.3f} ms/tok, {128000.0/wall_ms:.1f} tok/s)")

    # Also benchmark PyTorch 2.11 CUDA Graph capture of the entire 30-layer step!
    pos_t = torch.zeros(1, device=DEVICE, dtype=torch.long)
    tok_t = torch.zeros(1, device=DEVICE, dtype=torch.long)
    out_t = torch.zeros(1, device=DEVICE, dtype=torch.long)
    arng = torch.arange(MAX_SEQ, device=DEVICE)

    @torch.inference_mode()
    def static_step():
        x = embed.index_select(0, tok_t)  # [1, C]
        c = cos_tab.index_select(0, pos_t).view(1, 1, 1, 32)
        s = sin_tab.index_select(0, pos_t).view(1, 1, 1, 32)
        mask = (arng <= pos_t).view(1, 1, 1, MAX_SEQ)
        for l, (n1, w_qkv, w_o, n2, w_gu, w_dn) in enumerate(layers):
            xn = rms_norm(x, n1)
            qkv = F.linear(xn, w_qkv)
            q = qkv[:, :576].view(1, H, 1, D_H)
            k = qkv[:, 576:768].view(1, KV_H, 1, D_H)
            v = qkv[:, 768:].view(1, KV_H, 1, D_H)
            q = rope_neox(q, c, s)
            k = rope_neox(k, c, s)
            k_cache[l].index_copy_(1, pos_t, k[0])
            v_cache[l].index_copy_(1, pos_t, v[0])
            kc = k_cache[l].unsqueeze(0)
            vc = v_cache[l].unsqueeze(0)
            att = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask, enable_gqa=True).reshape(1, C)
            x = x + F.linear(att, w_o)
            xn = rms_norm(x, n2)
            gu = F.linear(xn, w_gu)
            h = F.silu(gu[:, :H_FF]) * gu[:, H_FF:]
            x = x + F.linear(h, w_dn)
        logits = F.linear(rms_norm(x, norm_fin), embed)
        out_t.copy_(logits.argmax(dim=-1))

    # Warmup on side stream and capture CUDA Graph
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        for w_i in range(4):
            tok_t.fill_(prompt[w_i % len(prompt)])
            pos_t.fill_(w_i)
            static_step()
    torch.cuda.current_stream().wait_stream(s_cap)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_step()
    torch.cuda.synchronize()

    for p_i, tid in enumerate(prompt):
        tok_t.fill_(tid)
        pos_t.fill_(p_i)
        g.replay()
    torch.cuda.synchronize()

    t_c0 = time.perf_counter()
    for s_i in range(128):
        tok_t.copy_(out_t)
        pos_t.fill_(len(prompt) + s_i)
        g.replay()
    torch.cuda.synchronize()
    c_ms = (time.perf_counter() - t_c0) * 1000.0
    print(f"PyTorch CUDA Graph Decode (128 tok, B=1, 30L BF16): {c_ms:.2f} ms ({c_ms/128:.3f} ms/tok, {128000.0/c_ms:.1f} tok/s)")


if __name__ == "__main__":
    main()
