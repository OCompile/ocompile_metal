import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit


@jit
def vector_sum_kernel(
    x_ptr,           # Pointer to input vector X
    out_ptr,         # Pointer to output scalar (1x1 tensor)
    N,               # Size of vector X
    BLOCK_N: ocml.constexpr,
):
    # Allocate a persistent accumulator register initialized to 0.0
    acc = ocml.zeros((BLOCK_N,), dtype=ocml.float32)

    # Range of offsets for the loop tile
    offs_n = ocml.arange(0, BLOCK_N)

    # Accumulate across loop iterations over time -- plain per-thread scalar
    # add here, no cross-thread reduction yet. Each thread privately sums its
    # own grid-stride slice of X (offs_n, offs_n + BLOCK_N, offs_n + 2*BLOCK_N, ...).
    for n_start in range(0, N, BLOCK_N):
        cols = n_start + offs_n
        mask = cols < N

        # Load slice of X into short-lived registers
        x_vals = ocml.load(x_ptr + cols, mask=mask, other=0.0)

        acc += x_vals

    # Reduce ONCE across the whole threadgroup after the loop, combining every
    # thread's private partial sum into the final total.
    total = ocml.sum(acc, axis=0)

    # Store the single aggregated result back to memory
    ocml.store(out_ptr, total)


def test_vector_sum():
    print("test starting")
    N = 300  # not divisible by BLOCK_N -- exercises the masked/other=0.0 path
    BLOCK_N = 64

    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_out = torch.zeros(1, dtype=torch.float32)

    vector_sum_kernel[(1,)](cpu_x, cpu_out, N, BLOCK_N=BLOCK_N)

    expected = cpu_x.sum()

    print("Verifying GPU mathematical accuracy against PyTorch...")
    print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected.item():.4f}")
    assert torch.allclose(cpu_out[0], expected, atol=1e-3), (
        f"Numerical mismatch encountered between GPU and PyTorch.\nGPU: {cpu_out[0].item()} Expected: {expected.item()}"
    )


if __name__ == "__main__":
    test_vector_sum()
