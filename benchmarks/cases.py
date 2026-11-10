from dataclasses import dataclass
from typing import Callable, Any
import torch

@dataclass
class BenchCase:
    name: str
    kernel: Any
    size: int
    args: tuple
    kwargs: dict
    grid: Any
    bytes_moved: int
    flops: int
    torch_reference: Callable[[], torch.Tensor]

def create_case(name, kernel, size, make_args, bytes_fn, flops_fn, torch_ref_fn):
    """Generic helper to eliminate boilerplate factories."""
    args, kwargs, grid, ref_inputs = make_args(size)
    return BenchCase(
        name=name,
        kernel=kernel,
        size=size,
        args=args,
        kwargs=kwargs,
        grid=grid,
        bytes_moved=bytes_fn(size),
        flops=flops_fn(size),
        torch_reference=lambda: torch_ref_fn(ref_inputs)
    )