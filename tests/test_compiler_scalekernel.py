import torch
import mini_triton.language as tl
from mini_triton.jit import jit

@jit
def scale_kernel(x_ptr, out_ptr, scale, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid*BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    output = x * scale
    tl.store(out_ptr + offsets, output, mask=mask)

def main():
    print('test starting')
    N = 50_000
    
    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_scalar = torch.rand(())
    cpu_out = torch.zeros(N, dtype=torch.float32)

    grid = lambda meta: ((N + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
    scale_kernel[grid](cpu_x, cpu_out, cpu_scalar, N, BLOCK_SIZE=1024)
    expected_out = cpu_x * cpu_scalar

    print("Verifying GPU mathematical accuracy against PyTorch...")
    if torch.allclose(cpu_out, expected_out, atol=1e-5):
        print(f"   Sample indices check out:")
        print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected_out[0].item():.4f}")
    else:
        print("Numerical mismatch encountered between GPU and PyTorch.")


if __name__ == "__main__":
    main()

