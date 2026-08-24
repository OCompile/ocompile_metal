import torch
import mini_triton.language as tl
from mini_triton.jit import jit


@jit
def matvec_kernel(
    a_ptr, x_ptr, y_ptr,
    M, N,
    stride_am, stride_an,  # Row-major matrix strides
    stride_x,
    stride_y,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pass

