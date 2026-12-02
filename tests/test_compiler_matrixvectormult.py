import torch
import ocompile_metal.language as tl
from ocompile_metal.jit import jit


@jit
def matvec_kernel(
    A_ptr, x_ptr, y_ptr,
    M, N,
    stride_am, stride_an,  # Row-major matrix strides
    stride_x,
    stride_y,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Program identity for a block of rows
    pid = tl.program_id(axis=0)

    # Range of rows processed by this program block
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Mask to prevent out-of-bound row reads
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for n_start in range(0, N, BLOCK_N):
        cols = n_start + offs_n
        mask_n = cols < N

        #2D Mask
        mask_2d = mask_m[:, None] & mask_n[None, :]

        # Load matrix/vector block 
        A_ptrs = A_ptr + (offs_m[:, None] * stride_am + cols[None, :] * stride_an)
        x_ptrs = x_ptr + (cols * stride_x)

        A_vals = tl.load(A_ptrs, mask=mask_2d)
        x_vals = tl.load(x_ptrs, mask=mask_n)

        #Broadcast x_vals across rows and accumulate element-wise products
        acc += A_vals * x_vals[None, :]

    row_sum = tl.sum(acc, axis=1)

    y_ptrs = y_ptr + (offs_m * stride_y)
    tl.store(y_ptrs, row_sum, mask=mask_m)

    





