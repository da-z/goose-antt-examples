# IEEE 754 Binary32 Rounding Tie Mending

## Problem

Deterministic numerical libraries, cross-platform graphics engines, and reproducible scientific pipelines need elementary math functions (`exp2`, `ln`, `log10`, `ln_1p`, `sinh`, `asinh`, `acosh`, `acos`, and `atan`) to return the exact nearest IEEE 754 binary32 value on every machine. This is numerically fragile in practice because table-maker's dilemma inputs lie within a fraction of an ULP of a halfway midpoint, where fast polynomial approximations can round the wrong way by 1 ULP and cause bit-level drift across platforms. This pure-Goose implementation solves the problem with zero externs by matching the raw 32-bit pattern of each known hard-to-round input and substituting the exact nearest binary32 bit pattern, proved against the unmodified `anthropics/rattle` rounding specification in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 13 verification contracts, Rattle specification mounts, and proof directory.
- `rounding.goose` defines the verified bit-level mending functions and `f32` bit-extraction helpers.
- `main.goose` runs a smoke test over `mend_exp2`, `f32_abs_bits`, and `f32_sign_bit`.
- `spec_bridge/` mounts the unmodified upstream `Rattle.core.specs` and `Rattle.rounding.specs` specifications.
- `proofs/` contains the zero-axiom AnTT proof scripts for all 13 contracts.

## Verified Contracts

All 13 contracts in `rounding.goose` are proved with zero axioms and zero holes against `Rattle.rounding.specs` (`specs`).

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `listed` | None (`⊤`) | `result ≡ specs.listed bits` |
| `mend` | None (`⊤`) | `result ≡ specs.mend x near at nearest` |
| `mend_exp2` | None (`⊤`) | Matches nested `specs.mend` at the two `exp2` tie points (`0x3b429d37` and `0xbcf3a937`) |
| `mend_ln` | None (`⊤`) | Matches nested `specs.mend` across all five `ln` tie points |
| `mend_log10` | None (`⊤`) | Matches `specs.mend` at the `log10` tie point (`0x0efeee7a`) |
| `mend_ln_1p` | None (`⊤`) | Matches nested `specs.mend` across all nine `ln_1p` tie points |
| `mend_sinh` | None (`⊤`) | Matches nested `specs.mend` at the two `sinh` tie points (`0x3a1285ff` and `0xba1285ff`) |
| `mend_asinh` | None (`⊤`) | Matches nested `specs.mend` across all six `asinh` tie points |
| `mend_acosh` | None (`⊤`) | Matches nested `specs.mend` at the two `acosh` tie points (`0x655890d3` and `0x6eb1a8ec`) |
| `mend_acos` | None (`⊤`) | Matches nested `specs.mend` at the two `acos` tie points (`0x328885a3` and `0x39826222`) |
| `mend_atan` | None (`⊤`) | Matches nested `specs.mend` at the two `atan` tie points (`0x3d8d6b23` and `0xbd8d6b23`) |
| `f32_abs_bits` | None (`⊤`) | `result < 2147483648` (cleared sign bit) |
| `f32_sign_bit` | None (`⊤`) | `result < 2` (single sign bit, `0` or `1`) |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/rounding --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/rounding

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/rounding --max-mutants 16

# Build and run the native binary
GOOSE_CC=clang goose build --simd native examples/rounding/main.goose -o rounding
./rounding
```
