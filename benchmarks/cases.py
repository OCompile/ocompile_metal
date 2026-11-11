from dataclasses import dataclass
from typing import Callable, Any, List, Union
import torch

from tests.test_compiler_vectoradd import vector_add
from tests.test_compiler_scalekernel import scale_kernel
from tests.test_compiler_reduce import reduce_kernel
from tests.test_compiler_vectorsum import vector_sum_kernel
from tests.test_compiler_softmax import softmax_kernel


@dataclass
class BenchCase:
    name: str
    kernel: Any
    size: int
    make_inputs: Callable[[], dict]
    bytes_moved: int
    flops: int
    torch_reference: Callable[[dict], Callable[[], torch.Tensor]]


def _build_cases(kernel, name: str, param_sweeps: List[Any], config_fn: Callable) -> List[BenchCase]:
    """
    Generates a list of BenchCases for a given kernel across multiple parameter configurations.
    """
    cases = []
    for params in param_sweeps:
        size, make_inputs, bytes_moved, flops, torch_ref = config_fn(params)
        cases.append(
            BenchCase(
                name=name,
                kernel=kernel,
                size=size,
                make_inputs=make_inputs,
                bytes_moved=bytes_moved,
                flops=flops,
                torch_reference=torch_ref,
            )
        )
    return cases


# -------------------------------------------------------------------------
# Kernel Configurations & Parameter Sweeps
# -------------------------------------------------------------------------

BENCH_CASES: List[BenchCase] = []

# 1. Vector Add Sweep
BENCH_CASES.extend(
    _build_cases(
        vector_add,
        name="vector_add",
        param_sweeps=[50_000, 500_000, 5_000_000],
        config_fn=lambda n: (
            n,
            lambda: {
                "args": (
                    (x := torch.randn(n, dtype=torch.float32)),
                    (y := torch.randn(n, dtype=torch.float32)),
                    (out := torch.zeros(n, dtype=torch.float32)),
                    n,
                ),
                "kwargs": {"BLOCK_SIZE": 1024},
                "grid": lambda meta: ((n + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],),
                "ref_inputs": {"x": x, "y": y},
            },
            3 * n * 4,  # Read x, read y, write out
            n,
            lambda refs: lambda: refs["x"].to("mps") + refs["y"].to("mps"),
        ),
    )
)

# 2. Scale Kernel Sweep
BENCH_CASES.extend(
    _build_cases(
        scale_kernel,
        name="scale_kernel",
        param_sweeps=[50_000, 500_000, 5_000_000],
        config_fn=lambda n: (
            n,
            lambda: {
                "args": (
                    (x := torch.randn(n, dtype=torch.float32)),
                    (out := torch.zeros(n, dtype=torch.float32)),
                    (scale := torch.rand(())),
                    n,
                ),
                "kwargs": {"BLOCK_SIZE": 1024},
                "grid": lambda meta: ((n + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],),
                "ref_inputs": {"x": x, "scale": scale},
            },
            2 * n * 4,  # Read x, write out
            n,
            lambda refs: lambda: refs["x"].to("mps") * refs["scale"].to("mps"),
        ),
    )
)

# 3. Reduce Kernel Sweep (Parametrized by num_blocks)
BENCH_CASES.extend(
    _build_cases(
        reduce_kernel,
        name="reduce_kernel",
        param_sweeps=[16, 256, 4096],
        config_fn=lambda num_blocks: (
            (n := num_blocks * 256),
            lambda: {
                "args": (
                    (x := torch.randn(n, dtype=torch.float32)),
                    (out := torch.zeros(num_blocks, dtype=torch.float32)),
                    n,
                ),
                "kwargs": {"BLOCK_SIZE": 256},
                "grid": (num_blocks,),
                "ref_inputs": {"x": x, "num_blocks": num_blocks, "block_size": 256},
            },
            n * 4 + num_blocks * 4,
            n - num_blocks,
            lambda refs: lambda: refs["x"].to("mps").view(refs["num_blocks"], refs["block_size"]).sum(dim=1),
        ),
    )
)

# 4. Vector Sum Kernel Sweep
BENCH_CASES.extend(
    _build_cases(
        vector_sum_kernel,
        name="vector_sum_kernel",
        param_sweeps=[300, 3_000, 30_000],
        config_fn=lambda n: (
            n,
            lambda: {
                "args": (
                    (x := torch.randn(n, dtype=torch.float32)),
                    (out := torch.zeros(1, dtype=torch.float32)),
                    n,
                ),
                "kwargs": {"BLOCK_N": 64},
                "grid": (1,),
                "ref_inputs": {"x": x},
            },
            n * 4 + 4,
            n - 1,
            lambda refs: lambda: refs["x"].to("mps").sum(),
        ),
    )
)

# 5. Softmax Kernel Sweep (Parametrized by tuple: (n_rows, n_cols, block_size))
BENCH_CASES.extend(
    _build_cases(
        softmax_kernel,
        name="softmax_kernel",
        param_sweeps=[
            (8, 100, 128),
            (64, 400, 512),
            (512, 1000, 1024),
        ],
        config_fn=lambda dims: (
            (n_rows := dims[0]) * (n_cols := dims[1]),
            lambda: {
                "args": (
                    (out := torch.zeros(n_rows, n_cols, dtype=torch.float32)),
                    (x := torch.randn(n_rows, n_cols, dtype=torch.float32)),
                    x.stride(0),
                    out.stride(0),
                    n_rows,
                    n_cols,
                ),
                "kwargs": {"BLOCK_SIZE": dims[2], "num_stages": 2},
                "grid": (4,),
                "ref_inputs": {"x": x},
            },
            2 * (n_rows * n_cols) * 4,
            (n_rows * n_cols) * 5,
            lambda refs: lambda: torch.softmax(refs["x"].to("mps"), dim=1),
        ),
    )
)