# Benchmarks

Reproduce with:

```sh
uv run python -m benchmarks.runner
```

Every number below is a **median of 50 timed launches after 5 warmup iterations**, compared against the equivalent `torch` op on PyTorch's MPS backend, with compilation time excluded (see [Compilation latency](#compilation-latency)). `benchmarks/cases.py` defines the exact shapes, dtypes, and `BLOCK_SIZE`s; `benchmarks/runner.py` has the timing harness itself.

## Hardware & software

Measured on one machine, once. Absolute numbers will shift on different Apple Silicon generations (GPU core count and memory bandwidth both vary significantly M1→M5) and plausibly across macOS/Xcode/PyTorch versions too — if you run this on different hardware, a PR adding your own numbers here (with your own specs) is genuinely useful, not just a nice-to-have.

| | |
|---|---|
| Model | MacBook Air (Mac17,3) |
| Chip | Apple M5 |
| GPU cores | 10 |
| Unified memory | 24 GB |
| macOS | 26.6 (build 25G72) |
| Xcode | 27.1 (Metal 4) |
| PyTorch | 2.14.0 |
| Python | 3.14.7 |

## Execution time

| kernel | size | ocompile_metal | GB/s | torch (MPS) | GB/s | speedup |
|---|---|---|---|---|---|---|
| vector_add | 50,000 | 0.49 ms | 1.2 | 0.45 ms | 1.3 | 0.92x |
| vector_add | 500,000 | 0.26 ms | 23.0 | 0.23 ms | 26.2 | 0.88x |
| vector_add | 5,000,000 | 1.30 ms | 46.2 | 0.76 ms | 78.5 | 0.59x |
| scale_kernel | 50,000 | 0.30 ms | 1.4 | 0.20 ms | 2.0 | 0.68x |
| scale_kernel | 500,000 | 0.25 ms | 15.9 | 0.21 ms | 18.7 | 0.85x |
| scale_kernel | 5,000,000 | 0.88 ms | 45.5 | 0.52 ms | 76.9 | 0.59x |
| reduce_kernel | 4,096 | 0.31 ms | 0.05 | 0.20 ms | 0.08 | 0.64x |
| reduce_kernel | 65,536 | 0.20 ms | 1.3 | 0.20 ms | 1.3 | 0.99x |
| reduce_kernel | 1,048,576 | 0.30 ms | 14.1 | 0.22 ms | 18.9 | 0.75x |
| vector_sum_kernel | 300 | 0.32 ms | 0.00 | 0.20 ms | 0.01 | 0.61x |
| vector_sum_kernel | 3,000 | 0.20 ms | 0.06 | 0.20 ms | 0.06 | 0.97x |
| vector_sum_kernel | 30,000 | 0.29 ms | 0.41 | 0.20 ms | 0.61 | 0.67x |
| softmax_kernel | 800 | 0.20 ms | 0.03 | 0.20 ms | 0.03 | 1.01x |
| softmax_kernel | 25,600 | 0.37 ms | 0.55 | 0.20 ms | 1.00 | 0.55x |
| softmax_kernel | 512,000 | 0.34 ms | 12.0 | 0.23 ms | 18.2 | 0.66x |
| matmul_blocked | M·N·K = 8,388,608 (256·128·256) | 0.22 ms | 10.3 | 0.36 ms | 6.2 | 1.66x |
| matmul_blocked | M·N·K = 67,108,864 (512·256·512) | 0.41 ms | 42.0 | 0.25 ms | 69.7 | 0.60x |
| matmul_blocked | M·N·K = 536,870,912 (1024·512·1024) | 1.97 ms | 69.1 | 0.51 ms | 265.9 | 0.26x |
| matmul_ptr_arith | M·N·K = 8,388,608 (256·128·256) | 0.33 ms | 6.7 | 0.24 ms | 9.4 | 0.71x |
| matmul_ptr_arith | M·N·K = 67,108,864 (512·256·512) | 0.40 ms | 42.8 | 0.24 ms | 71.8 | 0.60x |
| matmul_ptr_arith | M·N·K = 536,870,912 (1024·512·1024) | 1.89 ms | 72.2 | 0.52 ms | 264.0 | 0.27x |

(The smallest size of every kernel is noisy — launch overhead dominates below roughly 100K elements. Repeated runs of `matmul_blocked`'s smallest case alone swung from 0.39x to 1.76x across three consecutive runs; `vector_add` and `scale_kernel`'s smallest cases swing less wildly but still noticeably (confirmed, not assumed, by rerunning each a further three times). Treat the 1.66x in that row as noise in our favor, not a real win, and weight the largest-size rows as the representative comparison. The two matmul kernels otherwise track each other closely at every size; `matmul_ptr_arith`'s pointer-arithmetic addressing used to be 35–700x slower than `matmul_blocked`'s slice-based addressing before deferred lowering fixed it — see [issue #45](https://github.com/trudramukerji14/ocompile_metal/issues/45).)

**The honest read:** on bandwidth-bound, elementwise-shaped kernels (`vector_add`, `scale_kernel`, `reduce_kernel`, `vector_sum_kernel`, `softmax_kernel`), this is within 0.55–1.0x of PyTorch's own MPS backend — close enough that the gap is plausibly dispatch overhead, not an architectural problem. On matmul, the gap widens to 0.26–0.27x at the largest size tested, and that one has a real architectural cause, not just missing tuning: the flatten execution model gives each thread exactly one output element and a serial loop over the K dimension, with no `simdgroup_matrix` hardware-matmul path and no register tiling. Closing that gap needs a different tile-to-thread mapping, not a faster version of the current one — tracked as future work, not hidden.

## Compilation latency

First compile of a new kernel (new source, new constexpr values) takes roughly 30–100ms once Metal's own shader compiler has already seen similar code in the process; a genuinely cold compile — the very first kernel of a given shape compiled in a fresh process — can take several seconds. That's Metal's `newLibraryWithSource` doing real work, not overhead `ocompile_metal` adds; `jit.py` caches the compiled kernel by a hash of source + argument types + constexpr values, so a given kernel only pays this once per process.
