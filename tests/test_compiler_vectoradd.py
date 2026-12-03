import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit

@jit
def vector_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: ocml.constexpr):
    pid = ocml.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + ocml.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = ocml.load(x_ptr + offsets, mask=mask)
    y = ocml.load(y_ptr + offsets, mask=mask)
    output = x + y
    ocml.store(out_ptr + offsets, output, mask=mask)


def test_vector_add():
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
    print(f"   Input X[0]: {cpu_x[0].item():.4f} + Input Y[0]: {cpu_y[0].item():.4f}")
    print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected_out[0].item():.4f}")
    assert torch.allclose(cpu_out, expected_out, atol=1e-5), "Numerical mismatch encountered between GPU and PyTorch."


if __name__ == "__main__":
    test_vector_add()