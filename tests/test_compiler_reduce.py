import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit

@jit
def reduce_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: ocml.constexpr):
    pid = ocml.program_id(0)
    offsets = pid * BLOCK_SIZE + ocml.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = ocml.load(x_ptr + offsets, mask=mask)
    s = ocml.sum(x)
    ocml.store(out_ptr + pid, s)


def test_reduce_kernel():
    print("test starting")
    N = 300  # not divisible by BLOCK_SIZE -- exercises the masked load's
    BLOCK_SIZE = 64  # out-of-bounds lanes (last block only has 44 of 64 in bounds)
    num_blocks = (N + BLOCK_SIZE - 1) // BLOCK_SIZE

    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_out = torch.zeros(num_blocks, dtype=torch.float32)

    grid = (num_blocks,)
    reduce_kernel[grid](cpu_x, cpu_out, N, BLOCK_SIZE=BLOCK_SIZE)

    # Pad to a full multiple of BLOCK_SIZE with zeros before reshaping, since
    # x itself isn't evenly divisible -- matches the masked load's other=0.0
    # fill for out-of-bounds lanes.
    pad = num_blocks * BLOCK_SIZE - N
    expected = torch.cat([cpu_x, torch.zeros(pad)]).view(num_blocks, BLOCK_SIZE).sum(dim=1)

    print("Verifying GPU mathematical accuracy against PyTorch...")
    for i in range(num_blocks):
        print(f"   Block {i}: GPU {cpu_out[i].item():.4f} | Expected {expected[i].item():.4f}")
    assert torch.allclose(cpu_out, expected, atol=1e-3), (
        f"Numerical mismatch encountered between GPU and PyTorch.\nGPU:     {cpu_out}\nExpected:{expected}"
    )


if __name__ == "__main__":
    test_reduce_kernel()
