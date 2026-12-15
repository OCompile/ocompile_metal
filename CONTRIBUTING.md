# Contributing

Contributions are welcome. This is a small project so the bar is low — if something is broken, missing, or confusing, opening an issue is a contribution too.

## Setup

Requirements: Apple Silicon Mac, macOS with Xcode installed (not just Command Line Tools), Python 3.12+, [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/OCompile/ocompile_metal.git
cd ocompile_metal
uv sync
```

## Running the tests

The test suite compiles and runs real kernels on the GPU. It **must run on Apple Silicon** — hosted CI can't run these tests.

```sh
uv run pytest
```

Run a single test with full output (useful when iterating on a kernel):

```sh
CPATH=$(xcrun --show-sdk-path)/usr/include uv run python tests/test_compiler_vectoradd.py
```

The manual `CPATH` prefix is only needed when running a script directly (not through `pytest`). `conftest.py` sets it automatically for the full suite.

Before opening a PR, make sure the whole suite passes, not just the file you touched. Changes to the IR or lowering have a habit of breaking kernels other than the one you're working on.

## Adding a kernel

Each `tests/test_compiler_*.py` file is a self-contained `@jit` kernel verified against a PyTorch reference. That's the pattern for new kernels too: write the kernel, run it, check correctness with `torch.allclose`, add an `if __name__ == "__main__":` entry point. If the kernel exercises a genuinely new IR path, an IR-level unit test in `tests/test_ir_*.py` is useful alongside it.

## Code style

No formatter is enforced yet. Keep new code consistent with what's around it. If a lowering path hits an unrecognized case, raise an error rather than silently doing something wrong — that's a deliberate design choice throughout the codebase.

## Known gaps

Before adding support for something new, check the open issues. Several gaps — grid-wide reductions, `simdgroup_matrix` acceleration, multi-element-per-thread mapping — are tracked there with context on why they're open and what direction the fix should take.

## Opening a PR

- One thing per PR where possible.
- If you're adding a feature, add a test.
- If you're fixing a correctness bug, add a test that would have caught it.
- Keep the PR description brief but include the kernel shape or IR construct you tested.
