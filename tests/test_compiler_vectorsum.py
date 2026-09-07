import torch
import mini_triton.language as tl
from mini_triton.jit import jit


@jit
def vector_sum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)
    if tl.program_id(0) == 0:
        tl.store(out_ptr, total)


def main():
    print("test starting")
    N = 256

    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_out = torch.zeros(1, dtype=torch.float32)

    grid = (1,)
    vector_sum_kernel[grid](cpu_x, cpu_out, N)
    expected_out = cpu_x.sum()

    print("Verifying GPU mathematical accuracy against PyTorch...")
    if torch.allclose(cpu_out[0], expected_out, atol=1e-3):
        print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected_out.item():.4f}")
    else:
        print("Numerical mismatch encountered between GPU and PyTorch.")
        print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected_out.item():.4f}")


if __name__ == "__main__":
    main()
