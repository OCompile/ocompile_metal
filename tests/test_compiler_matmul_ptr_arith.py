import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit


@jit
def matmul_ptr_arith(
    A_ptr, B_ptr, C_ptr,
    M: ocml.constexpr, N: ocml.constexpr, K: ocml.constexpr,
    stride_am: ocml.constexpr, stride_ak: ocml.constexpr,
    stride_bk: ocml.constexpr, stride_bn: ocml.constexpr,
    stride_cm: ocml.constexpr, stride_cn: ocml.constexpr,
    BLOCK_SIZE_M: ocml.constexpr, BLOCK_SIZE_N: ocml.constexpr, BLOCK_SIZE_K: ocml.constexpr,
):
    # Triton-tutorial-style pointer arithmetic + explicit masks, as opposed
    # to matmul_blocked's slice-based sugar (A_ptr[m:m+BM, k:k+BK]) -- the
    # end-to-end real-kernel test for the whole ExpandDimsOp/BroadcastOp/
    # AddPtrOp-chain/masked-load-and-store pipeline built across several
    # prior commits, previously only exercised by IR-level unit tests.
    pid_m = ocml.program_id(0)
    pid_n = ocml.program_id(1)
    m_start = pid_m * BLOCK_SIZE_M
    n_start = pid_n * BLOCK_SIZE_N

    offs_m = m_start + ocml.arange(0, BLOCK_SIZE_M)
    offs_n = n_start + ocml.arange(0, BLOCK_SIZE_N)

    acc = ocml.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=ocml.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + ocml.arange(0, BLOCK_SIZE_K)
        a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        mask_a = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        mask_b = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        a_tile = ocml.load(a_ptrs, mask=mask_a, other=0.0)
        b_tile = ocml.load(b_ptrs, mask=mask_b, other=0.0)
        acc = acc + ocml.dot(a_tile, b_tile)

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    ocml.store(c_ptrs, acc, mask=mask_c)


def test_matmul_ptr_arith():
    # Deliberately NOT evenly divisible on any axis -- this is exactly the
    # case the slice-based matmul_blocked can't handle on its store side
    # (and needed automatic bounds-checking for loads); here every edge
    # relies on an explicit mask= instead.
    M, N, K = 100, 90, 70
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 32, 32, 16

    A = torch.randn((M, K), dtype=torch.float32)
    B = torch.randn((K, N), dtype=torch.float32)
    C = torch.zeros((M, N), dtype=torch.float32)

    grid = (
        (M + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M,
        (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N,
    )
    matmul_ptr_arith[grid](
        A, B, C, M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N, BLOCK_SIZE_K=BLOCK_SIZE_K,
    )

    expected = A @ B
    print("max abs diff:", (C - expected).abs().max().item())
    assert torch.allclose(C, expected, atol=1e-4), "matmul_ptr_arith mismatch against torch.matmul"


if __name__ == "__main__":
    test_matmul_ptr_arith()
