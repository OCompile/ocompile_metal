from dataclasses import dataclass
from typing import Callable, Any, List, Union
import torch

from tests.test_compiler_vectoradd import vector_add
from tests.test_compiler_scalekernel import scale_kernel
from tests.test_compiler_reduce import reduce_kernel
from tests.test_compiler_vectorsum import vector_sum_kernel
from tests.test_compiler_softmax import softmax_kernel
from tests.test_compiler_matmul_blocked import matmul_blocked
from tests.test_compiler_matmul_ptr_arith import matmul_ptr_arith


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
                "ref_inputs": {"x": x.to("mps"), "y": y.to("mps")},
            },
            3 * n * 4,  # Read x, read y, write out
            n,
            lambda refs: lambda: refs["x"] + refs["y"],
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
                "ref_inputs": {"x": x.to("mps"), "scale": scale.to("mps")},
            },
            2 * n * 4,  # Read x, write out
            n,
            lambda refs: lambda: refs["x"] * refs["scale"],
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
                "ref_inputs": {"x": x.to("mps"), "num_blocks": num_blocks, "block_size": 256},
            },
            n * 4 + num_blocks * 4,
            n - num_blocks,
            lambda refs: lambda: refs["x"].view(refs["num_blocks"], refs["block_size"]).sum(dim=1),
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
                "ref_inputs": {"x": x.to("mps")},
            },
            n * 4 + 4,
            n - 1,
            lambda refs: lambda: refs["x"].sum(),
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
                "ref_inputs": {"x": x.to("mps")},
            },
            2 * (n_rows * n_cols) * 4,
            (n_rows * n_cols) * 5,
            lambda refs: lambda: torch.softmax(refs["x"], dim=1),
        ),
    )
)

# 6. Matmul Blocked Sweep (Parametrized by tuple: (M, N, K))
# BLOCK_SIZE_M/N/K fixed at 32 (same as the validated sandbox check) -- M, N,
# K, kept divisible by 32 since this kernel is correctness-only, no masking.
# bytes_moved accounts for the kernel's actual re-read pattern, not an ideal
# one: each threadgroup tile reloads its own A/B slice from scratch (no
# cross-tile shared-memory reuse), so A is reread once per N-tile and B is
# reread once per M-tile.
BENCH_CASES.extend(
    _build_cases(
        matmul_blocked,
        name="matmul_blocked",
        param_sweeps=[
            (256, 128, 256),
            (512, 256, 512),
            (1024, 512, 1024),
        ],
        config_fn=lambda dims: (
            (M := dims[0]) * (N := dims[1]) * (K := dims[2]),
            lambda: {
                "args": (
                    (A := torch.randn(M, K, dtype=torch.float32)),
                    (B := torch.randn(K, N, dtype=torch.float32)),
                    torch.zeros(M, N, dtype=torch.float32),
                ),
                "kwargs": {
                    "M": M, "N": N, "K": K,
                    "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32,
                },
                "grid": lambda meta: (M // meta["BLOCK_SIZE_M"], N // meta["BLOCK_SIZE_N"]),
                "ref_inputs": {"A": A.to("mps"), "B": B.to("mps")},
            },
            (N // 32) * M * K * 4 + (M // 32) * K * N * 4 + M * N * 4,
            2 * M * N * K,
            lambda refs: lambda: refs["A"] @ refs["B"],
        ),
    )
)

# 7. Matmul Pointer-Arithmetic Sweep -- same dims/BLOCK_SIZE as #6 for a
# direct comparison: Triton-tutorial-style offs_m[:,None]*stride_am + ...
# pointer arithmetic and explicit mask=/other= instead of matmul_blocked's
# slice-based sugar. Correctness-wise this one DOES support non-divisible
# M/N/K (via masking) -- kept divisible here anyway, purely so the two
# kernels' numbers are comparable apples-to-apples.
BENCH_CASES.extend(
    _build_cases(
        matmul_ptr_arith,
        name="matmul_ptr_arith",
        param_sweeps=[
            (256, 128, 256),
            (512, 256, 512),
            (1024, 512, 1024),
        ],
        config_fn=lambda dims: (
            (M := dims[0]) * (N := dims[1]) * (K := dims[2]),
            lambda: {
                "args": (
                    (A := torch.randn(M, K, dtype=torch.float32)),
                    (B := torch.randn(K, N, dtype=torch.float32)),
                    (C := torch.zeros(M, N, dtype=torch.float32)),
                ),
                "kwargs": {
                    "M": M, "N": N, "K": K,
                    "stride_am": A.stride(0), "stride_ak": A.stride(1),
                    "stride_bk": B.stride(0), "stride_bn": B.stride(1),
                    "stride_cm": C.stride(0), "stride_cn": C.stride(1),
                    "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32,
                },
                "grid": lambda meta: (M // meta["BLOCK_SIZE_M"], N // meta["BLOCK_SIZE_N"]),
                "ref_inputs": {"A": A.to("mps"), "B": B.to("mps")},
            },
            (N // 32) * M * K * 4 + (M // 32) * K * N * 4 + M * N * 4,
            2 * M * N * K,
            lambda refs: lambda: refs["A"] @ refs["B"],
        ),
    )
)
