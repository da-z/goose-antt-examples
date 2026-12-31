# Online-Softmax FlashAttention-2 (`examples/flash_attn`)

## Problem

Scaled dot-product attention is the core computational bottleneck of modern Transformer architectures (LLMs, genomic foundation models, and protein structure models). Naive attention materializes the full $T \times T$ score matrix $S = Q K^T / \sqrt{d}$ in HBM/RAM, requiring $O(T^2)$ memory traffic and triggering catastrophic `exp(x)` overflow or `0 / 0` division-by-zero NaNs when causal masks or large logits are mishandled.

FlashAttention-2 (Dao, 2023) eliminates the $O(T^2)$ memory bottleneck by tiling $K, V$ into $B_c$-token blocks and maintaining an online running maximum $m$, rescaling shift $\alpha = \exp(m_{\text{old}} - m_{\text{new}}) \in (0, 1]$, strictly positive denominator $\ell$, and rescaled output accumulator $O$ in $O(T \cdot d)$ memory.

## Verified Contracts (8 contracts + 8 mechanical non-vacuity witnesses, 0 axioms, 0 externs)

All 8 numerical kernels in [flash_core.goose](flash_core.goose) are formally verified in zero-axiom IEEE 754 `binary32` AnTT (`antt-core --kernel proved`), with `"check-non-vacuity": true` proving every precondition is mechanically inhabited:

| Kernel | Verified Property |
|---|---|
| `fa_causal_score` | Causal mask returns exact `-1024.0` for future tokens ($q < k$) and exact `score` for causal tokens ($k \le q$) |
| `fa_online_max` | Running maximum dominates both operands (`m_old <= result`, `m_blk <= result`) and stays finite in `ValidScore` |
| `fa_rescale_shift` | Rescaling shift $m_{\text{old}} - m_{\text{new}} \le 0$ (preventing `exp` overflow) and exact `0.0` when $m_{\text{old}} = m_{\text{new}}$ |
| `fa_online_denom` | Online softmax denominator remains strictly positive ($\ge 1/64$, pole-free) and bounded in `[1/64, 5120]` |
| `fa_online_acc` | Online output accumulator stays finite in `[-512, 512]` and is exact identity when $\alpha = 1, pv = 0$ |
| `fa_final_norm` | Pole-free final output normalization $O / \ell \in [-32768, 32768]$ with exact zero preservation |
| `fa_bwd_ds` | Backward $dS = p \cdot (dP - D_i) \cdot \text{scale} \in [-128, 128]$ with exact zero when $p = 0$ |
| `fa_online_max16` | 16-lane AVX-512 SIMD online max proved lane-for-lane equal to `fa_online_max` |

## Verification & Execution

```sh
./upstream/goose-antt/bin/goose-antt verify examples/flash_attn --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/flash_attn
./upstream/goose-antt/bin/goose-antt fuzz examples/flash_attn --max-mutants 16 --strict
goose run --simd native examples/flash_attn/main.goose -- --bench
```
