import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit


@jit
def matmul_blocked(
    A_ptr, B_ptr, C_ptr,
    M: ocml.constexpr, N: ocml.constexpr, K: ocml.constexpr,
    BLOCK_SIZE_M: ocml.constexpr, BLOCK_SIZE_N: ocml.constexpr, BLOCK_SIZE_K: ocml.constexpr,
):
    pid_m = ocml.program_id(0)
    pid_n = ocml.program_id(1)

    m_start = pid_m * BLOCK_SIZE_M
    n_start = pid_n * BLOCK_SIZE_N

    acc = ocml.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=ocml.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        # No mask=/other= here -- visit_TileLoadOp bounds-checks a sliced
        # load automatically against the base tensor's real shape (see
        # msl_lowering.py), using the slice's own offsets instead of a
        # hand-built boolean mask.
        a_slice = A_ptr[m_start:m_start + BLOCK_SIZE_M, k:k + BLOCK_SIZE_K]
        a_tile = ocml.load(a_slice)
        b_slice = B_ptr[k:k + BLOCK_SIZE_K, n_start:n_start + BLOCK_SIZE_N]
        b_tile = ocml.load(b_slice)
        acc = acc + ocml.dot(a_tile, b_tile)
    c_slice = C_ptr[m_start:m_start + BLOCK_SIZE_M, n_start:n_start + BLOCK_SIZE_N]
    ocml.store(c_slice, acc)


def test_matmul_blocked():
    # M, N stay evenly divisible by their block sizes (the store side has no
    # bounds-check yet -- a separate, still-open gap). K=300 is NOT evenly
    # divisible by BLOCK_SIZE_K=128 (chunks are 0:128, 128:256, 256:384 --
    # the last chunk overruns K by 84), exercising the new automatic
    # load-side bounds-checking in visit_TileLoadOp on both A's and B's
    # K-axis slice.
    M, N, K = 256, 128, 300
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 32, 32, 128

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
