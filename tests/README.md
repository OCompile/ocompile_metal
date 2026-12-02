# tests/

This folder has become a de facto regression suite for `ocompile_metal`'s compiler
pipeline (`jit.py` → `signature.py` → `compiler.py`), not just a place to try
out new kernels. Each `test_compiler_*.py` file exercises one working kernel
end-to-end on real Metal hardware (`torch.allclose` against a PyTorch
reference), and structural changes to the compiler have repeatedly caused
regressions in kernels *other* than the one being worked on (e.g. a
`generate_msl()` signature change breaking `vector_add`/`scale_kernel` while
adding `reduce_kernel` support) — running the whole folder is the way to
catch that.

**Run everything:**
```
uv run pytest tests/ -v
```
`conftest.py` sets `CPATH` automatically (needed for clang to find
`<Metal/Metal.h>`/`<Foundation/Foundation.h>` when compiling the generated
Objective-C++ harness), so no manual env var prefix is needed.

**Run one file directly** (useful for iterating on a single kernel, with
full print output rather than pytest's captured-on-failure-only default).
`conftest.py`'s auto-`CPATH` only applies inside pytest's own process, not
here, so the manual prefix is still needed for a fresh (uncached) compile:
```
CPATH=$(xcrun --show-sdk-path)/usr/include uv run python tests/test_compiler_reduce.py
```
Every test file keeps an `if __name__ == "__main__":` entry point for this.

**Files without a `test_*` function** (currently `test_compiler_dotprod.py`)
represent in-progress kernels — pytest will import them during collection
(harmless; `@jit` only parses the AST, it doesn't compile or run anything)
but won't try to run them as tests, since there's nothing named `test_*`
inside yet. They're intentionally excluded from the suite until finished,
not silently broken.
