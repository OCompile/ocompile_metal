import torch
import mini_triton.language as tl
from mini_triton.jit import jit


@jit
def matvec_add_kernel(
    A_ptr, x_ptr, B_ptr,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for n_start in range(0, N, BLOCK_N):
        cols = n_start + offs_n
        mask_n = cols < N

        #2D Mask
        mask_2d = mask_m[:, None] & mask_n[None, :]

        A_ptrs = A_ptr + (offs_m[:, None] * stride_am + cols[None, :] * stride_an)
        x_ptrs = x_ptr + (cols * stride_x)


        A_vals = tl.load(A_ptrs, mask=mask_2d)
        x_vals = tl.load(x_ptrs, mask=mask_n)

        acc += A_vals + x_vals[:,None]
    
    B_ptrs = B_ptr + + (offs_m * stride_y)
    tl.store(B_ptrs, acc, mask=mask_m)


def main():
    print("test starting")

    N = 256

    cpu_A = torch.randn((N,N), dtype=torch.float32)
    cpu_x = torch.randn(N, dtype=torch.float32)

    cpu_out_B = torch.zeros((N,N), dtype=torch.float32)

    grid = lambda meta: ((N + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)

    matvec_add_kernel[grid](cpu_A, cpu_x, cpu_out_B, N,N, cpu_A.stride(0), cpu_x.stride(0),1,1,N,N)
    

    torch_output = cpuA + cpu_x

    if torch.allclose(cpu_out_B, torch_output, atol=0.125, rtol=0):
        print("✅ Triton and Torch match")
    else:
        print("❌ Triton and Torch differ")

if __name__ == "__main__":
    main()