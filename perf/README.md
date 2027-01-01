# Performance benchmarks

Generate the synthetic benchmark images and run the optimizer timing harness:

```sh
nim c -r perf/mkpng.nim
nim c -d:release --threads:on --mm:orc -r perf/bench.nim
```

Benchmark inputs are written to `perf/images/` and optimized outputs to `perf/out/`.
Before/after results and the optimization summary are in `perf/BENCHMARKS.md`.
