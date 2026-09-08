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


def main():
    print("test starting")
    N = 256
    BLOCK_SIZE = 64
    num_blocks = (N + BLOCK_SIZE - 1) // BLOCK_SIZE  # divides evenly here -- no masking needed yet

    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_out = torch.zeros(num_blocks, dtype=torch.float32)

    grid = (num_blocks,)
    reduce_kernel[grid](cpu_x, cpu_out, N, BLOCK_SIZE=BLOCK_SIZE)

    expected = cpu_x.view(num_blocks, BLOCK_SIZE).sum(dim=1)

    print("Verifying GPU mathematical accuracy against PyTorch...")
    if torch.allclose(cpu_out, expected, atol=1e-3):
        print("   Per-block sums check out:")
        for i in range(num_blocks):
            print(f"   Block {i}: GPU {cpu_out[i].item():.4f} | Expected {expected[i].item():.4f}")
    else:
        print("Numerical mismatch encountered between GPU and PyTorch.")
        print("   GPU:     ", cpu_out)
        print("   Expected:", expected)


if __name__ == "__main__":
    main()
