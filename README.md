# ocompile_metal

A small tile-based kernel language that compiles to Metal Shading Language and runs on Apple Silicon GPUs. You write a kernel in Python using a tile-based IR (ranges, loads/stores, reductions, a matmul), and it lowers through a real intermediate representation to a Metal compute kernel, compiled and launched via a generated PyTorch C++ extension.


## Requirements

- macOS with Xcode installed (not just the Command Line Tools — this project compiles generated Objective-C++ against `<Metal/Metal.h>` via `clang`).
- Python 3.12+, [uv](https://docs.astral.sh/uv/).
- An Apple Silicon Mac. Kernels launch through PyTorch's MPS backend for the reference comparisons in the benchmark suite; the generated kernels themselves run on any Metal-capable GPU via the Metal API directly.

If kernel compilation fails with a `clang` error about `Metal/Metal.h` or `Foundation/Foundation.h` not being found, set:

```sh
export CPATH="$(xcrun --show-sdk-path)/usr/include"
```

before running your script. The test suite's `conftest.py` sets this automatically for `pytest`; a standalone script needs it set manually if your `clang` doesn't already search the SDK by default.

## Install

```sh
git clone https://github.com/OCompile/ocompile_metal.git
cd ocompile_metal
uv sync
```

## Quickstart

```python
import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit

@jit
def vector_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: ocml.constexpr):
    pid = ocml.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + ocml.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = ocml.load(x_ptr + offsets, mask=mask)
    y = ocml.load(y_ptr + offsets, mask=mask)
    output = x + y
    ocml.store(out_ptr + offsets, output, mask=mask)


N = 50_000
x = torch.randn(N, dtype=torch.float32)
y = torch.randn(N, dtype=torch.float32)
out = torch.zeros(N, dtype=torch.float32)

grid = lambda meta: ((N + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
vector_add[grid](x, y, out, N, BLOCK_SIZE=1024)

assert torch.allclose(out, x + y, atol=1e-5)
```

Tensor arguments can be **CPU or MPS tensors**. A CPU tensor is read and written in place through its own host memory (`newBufferWithBytesNoCopy` over `data_ptr()`, no copy). An MPS tensor already is a Metal buffer, so it is bound directly. Before an MPS launch the harness synchronizes PyTorch's MPS stream, so a launch is ordered correctly against torch ops on either side of it. Any other device raises an error naming the argument and device; see [Known limitations](#known-limitations).

More worked examples — masked reductions, softmax, blocked and pointer-arithmetic matmul — are in [`tests/`](tests/), each a real `@jit` kernel verified against a PyTorch reference on real hardware. [`tests/README.md`](tests/README.md) explains how to run them individually.

## How it works

```
kernel source (AST)
    -> IRBuilder            (ocompile_metal/compiler.py)   builds a typed SSA IR
    -> analysis passes                                      whole-kernel facts, writability tracing
    -> MSLLowering          (ocompile_metal/msl_lowering.py) IR -> Metal Shading Language text
    -> generated ObjC++ harness, compiled via load_inline, launched through the Metal API
```

The IR carries real type information per value (dtype, shape, strides, and whether a value is a per-thread scalar or a materialized array) rather than walking the Python AST straight to MSL text. That's what makes things like masked pointer arithmetic, deferred elementwise lowering (avoiding materializing an intermediate array when only one element of it is ever read), and typed reductions possible as actual compiler passes instead of one-off special cases.

## Benchmarks

On bandwidth-bound, elementwise-shaped kernels (vector add, scale, reduction, softmax), this runs within 0.55–1.0x of PyTorch's own MPS backend. On matmul, the gap widens to 0.26–0.27x at the largest size tested — a real architectural gap, not missing tuning: the flatten execution model gives each thread exactly one output element and a serial per-thread loop over the K dimension, with no `simdgroup_matrix` hardware-matmul path.

Full numbers, hardware/software specs, and methodology: [**BENCHMARKS.md**](BENCHMARKS.md).

## Known limitations

- **One output element per thread.** No vectorized loads, no register tiling. This is the flatten execution model's core assumption, and the main reason matmul lags behind MPS — see the benchmarks above.
- **`ocml.dot` has no hardware-matmul path.** It lowers to a scalar multiply-add loop with a serial K-reduction per thread, not `simdgroup_matrix`.
- **One `ocml.store` per kernel.** A second store raises `NotImplementedError` rather than silently overwriting or misaddressing.
- **At most 1024 threads per threadgroup** — Metal's API cap; can be lower if the kernel uses a lot of `threadgroup` shared memory.
- **Thread count is inferred from `constexpr` naming conventions** (`BLOCK_SIZE`, `BLOCK_SIZE_M`/`BLOCK_SIZE_N`, `BLOCK_N`) unless you pass `num_warps=` at launch. An unrecognized or ambiguous naming convention raises rather than guessing.
- **Reductions support `float32`, `float16`, and `int32`.** `float16` accumulates in `float32` and casts back on output; `int32` accumulates exactly. `int64` and `bool` raise `NotImplementedError` — Metal's SIMD-group reduction intrinsics don't have an overload for either. Reductions stay within a single threadgroup; there's no grid-wide reduction across threadgroups yet ([issue #8](https://github.com/OCompile/ocompile_metal/issues/8)).
- **Tensor arguments must be CPU or MPS tensors, and written ones must be contiguous.** Any other device raises a clear error naming the argument and device. A tensor the kernel stores to must also be contiguous: the harness would otherwise write into a temporary copy, so it raises instead. Read-only non-contiguous inputs are fine.
- **Each MPS launch synchronizes PyTorch's MPS stream** (`torch::mps::synchronize()`) before running, to order the kernel against surrounding torch ops. That stalls any pending MPS work on every launch; encoding into PyTorch's own command buffer instead is a possible later optimization.
- Unsupported or unrecognized constructs raise an error instead of silently compiling to something wrong. If you hit one, please [open an issue](https://github.com/OCompile/ocompile_metal/issues) — the project's own discipline is to log a gap explicitly rather than guess at it, and a report is the fastest way to get it prioritized.

## Status

Correctness-first: every kernel in `tests/` is verified against a PyTorch reference on real Metal hardware, not just at the IR level. Performance work beyond the numbers in [BENCHMARKS.md](BENCHMARKS.md) is tracked as open issues, not silently deferred — see the [issue tracker](https://github.com/OCompile/ocompile_metal/issues) for the current list of known gaps and in-progress design questions.

## License

[MIT](LICENSE).
