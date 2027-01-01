# zopflipng

zopflipng-like PNG optimizer for Nim with SIMD-accelerated filtering and
deflate compression (NEON on ARM, SSE2 on x86_64, with scalar fallbacks).

## Usage

```nim
import zopflipng

optimizePNG("input.png", "output.png")
optimizePNGData(bytes, "output.png")
optimizePNG(png, pngDataLen, "output.png")
```

## Development

```sh
nimble install -d
nimble test
```

Tests are run with [Testament](https://nim-lang.org/docs/testament.html) and
cover both the default and `--threads:on --mm:orc` configurations.
