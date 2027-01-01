# Performance Results

Environment: macOS arm64 (4 performance + 4 efficiency cores), Nim 2.2.12, `--mm:orc`.
Timings are median-of-5 runs in milliseconds, measured with `perf/bench.nim` on the
synthetic images from `perf/mkpng.nim`. `before` is the original implementation;
`after` includes the SIMD fast filter/LZ77 paths, fast PNG decoder, packed bit
writer and parallel compression changes.

Commands used:

```sh
nim c -r perf/mkpng.nim
nim c -d:release --threads:on --mm:orc -r perf/bench.nim
nim c -d:release --threads:off --mm:orc -r perf/bench.nim
```

## Before / After

| Image | Input bytes | Output bytes | Output identical | Parallel before | Parallel after | Parallel speedup | Sequential before | Sequential after | Sequential speedup |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| photo_1024.png | 1,206,268 | 1,062,831 | yes | 907 ms | 217 ms | 4.18x | 3,160 ms | 798 ms | 3.96x |
| ui_1024.png | 115,026 | 109,971 | yes | 624 ms | 177 ms | 3.53x | 1,850 ms | 500 ms | 3.70x |
| noise_512.png | 916,825 | 908,299 | yes | 222 ms | 48 ms | 4.63x | 575 ms | 117 ms | 4.91x |
| **Total** | | | | **1,753 ms** | **442 ms** | **3.97x** | **5,585 ms** | **1,415 ms** | **3.95x** |

All benchmark outputs are byte-identical to the original implementation.

## Changes included

| Change | File(s) | Main effect |
|---|---|---|
| SIMD PNG filters, MINSUM/ENTROPY scoring, match/zero scans, Adler32 | `src/zopflipng/zsimd.nim`, `src/zopflipng/fastfilter.nim` | Accelerates filter selection and hot byte loops with NEON/SSE2 paths and scalar fallback |
| Fast deflate/LZ77 encoder with packed bit writer | `src/zopflipng/fastcodec.nim` | Replaces slow reference compressor in the optimization path; preserves exact LZ77/deflate output |
| C LZ77 candidate prechecks (3/4-byte masked comparisons) | `src/zopflipng/zsimd.nim` | Rejects impossible hash-chain candidates before full match scans |
| Fast table-driven PNG decoder | `src/zopflipng/fastdecode.nim` | Replaces bit-by-bit inflate with table lookup, slice-by-8 CRC32 and fallback to nimPNG |
| Parallel variant compression and package/test setup | `src/zopflipng.nim`, `tests/`, `zopflipng.nimble` | Compresses filtered variants in parallel; adds Testament matrix and CI |

## Verification

- `nimble check` passed.
- `nimble test -y` passed both configurations: `--mm:orc` and `--threads:on --mm:orc`.
- Scalar fallback build (`--passC:-DZF_DISABLE_SIMD`) produces byte-identical benchmark outputs.
