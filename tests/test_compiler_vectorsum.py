import torch
import mini_triton.language as tl
from mini_triton.jit import jit


@jit
def vector_sum_kernel(
    x_ptr,           # Pointer to input vector X
    out_ptr,         # Pointer to output scalar (1x1 tensor)
    N,               # Size of vector X
    BLOCK_N: tl.constexpr,
):
    # Allocate a persistent accumulator register initialized to 0.0
    acc = tl.zeros((1,), dtype=tl.float32)

    # Range of offsets for the loop tile
    offs_n = tl.arange(0, BLOCK_N)

    # Accumulate across loop iterations over time
    for n_start in range(0, N, BLOCK_N):
        cols = n_start + offs_n
        mask = cols < N

        # Load slice of X into short-lived registers
        x_vals = tl.load(x_ptr + cols, mask=mask, other=0.0)

        # Add the sum of this tile block into the persistent accumulator register
        acc += tl.sum(x_vals, axis=0)

    # Store the single aggregated result back to memory
    tl.store(out_ptr, acc)


def main():
    pass

if __name__ == "__main__":
    main()
