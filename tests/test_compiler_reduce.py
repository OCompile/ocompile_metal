import torch
import mini_triton.language as tl
from mini_triton.jit import jit

@jit
def reduce_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    s = tl.sum(x)
    tl.store(out_ptr + pid, s)



