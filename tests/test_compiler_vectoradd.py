import torch
import mini_triton.language as tl
from mini_triton.jit import jit

@jit
def vector_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)


def main():
    print('test starting')
    N = 50_000

    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_y = torch.randn(N, dtype=torch.float32)
    cpu_out = torch.zeros(N, dtype=torch.float32)

    print(f"Generated two random tensors of size {N:,} elements.")

    grid = lambda meta: ((N + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
    print(f"Invoking MiniJIT launcher with grid configuration: {grid}...")
    vector_add[grid](cpu_x, cpu_y, cpu_out, N, BLOCK_SIZE=1024)

    expected_out = cpu_x + cpu_y

    print("Verifying GPU mathematical accuracy against PyTorch...")
    if torch.allclose(cpu_out, expected_out, atol=1e-5):
        print(f"   Sample indices check out:")
        print(f"   Input X[0]: {cpu_x[0].item():.4f} + Input Y[0]: {cpu_y[0].item():.4f}")
        print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected_out[0].item():.4f}")
    else:
        print("Numerical mismatch encountered between GPU and PyTorch.")


if __name__ == "__main__":
    main()