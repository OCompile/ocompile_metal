import torch
import mini_triton.language as tl
from mini_triton.jit import jit


@jit
def matmul_blocked(
    A_ptr, B_ptr, C_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_SIZE_M
    n_start = pid_n * BLOCK_SIZE_N
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        a_slice = A_ptr[m_start:m_start + BLOCK_SIZE_M, k:k + BLOCK_SIZE_K]
        a_tile = tl.load(a_slice)
        b_slice = B_ptr[k:k + BLOCK_SIZE_K, n_start:n_start + BLOCK_SIZE_N]
        b_tile = tl.load(b_slice)
        acc = acc + tl.dot(a_tile, b_tile)
    c_slice = C_ptr[m_start:m_start + BLOCK_SIZE_M, n_start:n_start + BLOCK_SIZE_N]
    tl.store(c_slice, acc)


def test_matmul_blocked():
    # Sizes/block sizes matching sandbox/check_msl_lower_matmul_blocked.py,
    # already verified on real Metal hardware through this exact lowering
    # path -- block sizes divide M/N/K evenly (correctness-only scope, no
    # masking/boundary handling yet).
    M, N, K = 256, 128, 256
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 32, 32, 32

    A = torch.randn((M, K), dtype=torch.float32)
    B = torch.randn((K, N), dtype=torch.float32)
    C = torch.zeros((M, N), dtype=torch.float32)

    grid = lambda meta: (M // meta["BLOCK_SIZE_M"], N // meta["BLOCK_SIZE_N"])
    matmul_blocked[grid](
        A, B, C, M, N, K,
        BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N, BLOCK_SIZE_K=BLOCK_SIZE_K,
    )

    expected = A @ B

    print("max abs diff:", (C - expected).abs().max().item())
    assert torch.allclose(C, expected, atol=1e-4), "matmul_blocked mismatch against torch.matmul"


if __name__ == "__main__":
    test_matmul_blocked()
