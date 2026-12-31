# Parallel Row Numbering (`chunks`)

## Problem

Image processing pipelines, rasterizers, and tile-based renderers routinely split flat pixel buffers into horizontal row slices so multiple CPU threads can fill or transform rows in parallel without locks.

In practice, parallel slice partitioning is prone to off-by-one indexing bugs, overlapping writes that cause data races, and integer overflow when computing flat indices across large buffers. Checking that a chunked parallel loop writes the exact same elements as a direct index formula is easy to get wrong when row counts and widths vary.

This pure Goose implementation solves the problem with zero `extern` declarations by pairing Goose's statically checked `par for` and `.chunk(y, rows)` disjoint-write partitioning with direct index tabulation. Both functions are formally verified in AnTT with zero axioms against the unmodified upstream Rattle specification (`upstream/rattle/rattle/examples/chunks/specs/Lib.antt`), proving length preservation and exact element-wise equality `result[i] = i / w`.

## Files

- `chunks.goose` defines `number_rows_chunked` and `number_rows`.
- `main.goose` runs a small smoke check comparing the output of both functions on an 8-element buffer.
- `goose-antt.json` declares the package sources, upstream Rattle spec bridge mount, native extensions (`nat`, `char`, `string`), and two verification contracts.
- `spec_bridge/chunks/antt-project.json` mounts the unmodified upstream Rattle `chunks` specification.
- `proofs/Lib.antt` proves both contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

Both contracts in `chunks.goose` are proved in AnTT with zero axioms against `Rattle.chunks.specs`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `number_rows_chunked` | `⊤` | For all natural numbers `r > 0` and `w > 0` with `rows = pos r`, `length pixels = r * w`, and `r * w < 2^64`, `length result = length pixels` and `get_or result i 0 = i / w` for every `i < length pixels`. |
| `number_rows` | `⊤` | For every natural number `w > 0` with `width = pos w` and `length pixels < 2^64`, `length result = length pixels` and `get_or result i 0 = i / w` for every `i < length pixels`. |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/chunks --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/chunks

# Run the spec linter and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/chunks --max-mutants 16

# Build and run the smoke check
GOOSE_CC=clang goose build --simd native examples/chunks/main.goose -o /tmp/chunks
/tmp/chunks
```
