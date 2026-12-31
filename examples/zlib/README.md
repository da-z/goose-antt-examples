# RFC 1950 / RFC 1951 Zlib Format and Huffman Core

## Problem

Lossless compression libraries, PNG image encoders, HTTP content encoders, and archive tools depend on exact RFC 1950 zlib framing, Adler-32 integrity checksums, RFC 1951 stored block headers, and canonical Huffman code-length validation. Format parsers and encoders are fragile in practice because subtle off-by-one bugs in modulo-31 header checks, stored block complement lengths (`LEN` and `NLEN`), Adler-32 modular arithmetic, or Kraft-inequality Huffman tree checks cause silent data corruption or reject valid compressed streams. This pure-Goose implementation solves the problem with zero externs by implementing the core framing, checksum, stored-block, and Huffman validation routines together with the RFC 1951 lookup tables, and proving all 10 contracts against the unmodified upstream `anthropics/rattle` (`Rattle.format.specs`) specifications in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 10 verification contracts, `Rattle.format.types` lowering mount, Rattle specification mount, and proof directory.
- `tables.goose` defines the RFC 1951 length, distance, and code-length order constant tables lowered into `Rattle.format.types`.
- `zlib_core.goose` implements the verified header validator, stored-stream size formula, Adler-32 checksum and trailer, stored block header encoder, and Huffman code-length queries.
- `main.goose` encodes a sample RFC 1950 stored zlib stream and exercises the verified helpers.
- `spec_bridge/` mounts the unmodified upstream `Rattle.format.specs` (`Adler32`, `Zlib`, `Huffman`, `Tables`) specifications.
- `proofs/` contains the zero-axiom AnTT proof scripts for all 10 contracts.

## Verified Contracts

All 10 contracts in `zlib_core.goose` are proved with zero axioms and zero holes against `Rattle.format.specs`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `is_header` | `cmf < 256` and `flg < 256` | `result ≡ Zlib.is_header cmf flg` |
| `stored_size` | `length bytes < 1000000000000` | `result ≡ Zlib.stored_size (length bytes)` |
| `adler32` | Every element of `bytes` is `< 256` | `result ≡ Adler32.adler32 bytes` |
| `adler32_trailer` | Every element of `bytes` is `< 256` | `result ≡ Zlib.trailer bytes` |
| `stored_block_header` | `block_len < 65536` | Output length is 5, bytes 1 and 2 equal `block_len` in little-endian order, and the sum of bytes 1..2 and bytes 3..4 (as little-endian 16-bit values) equals `65535` |
| `huffman_count` | `length lengths ≤ 320` | `result ≡ Huffman.count lengths target` |
| `huffman_used` | `Huffman.Fits lengths` | `result ≡ Huffman.used lengths` |
| `huffman_is_complete` | `Huffman.Fits lengths` | `result ≡ Huffman.is_complete lengths` |
| `huffman_is_lone` | `Huffman.Fits lengths` | `result ≡ Huffman.is_lone lengths` |
| `huffman_is_empty` | `Huffman.Fits lengths` | `result ≡ Huffman.is_empty lengths` |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/zlib --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/zlib

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/zlib --max-mutants 16

# Build and run the native binary
GOOSE_CC=clang goose build --simd native examples/zlib/main.goose -o zlib
./zlib
```
