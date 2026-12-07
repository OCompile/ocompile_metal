import math
import torch
import torch.nn.functional as F
import mini_triton.language as tl
from mini_triton.jit import jit

LOG2_E = 1.4426950408889634


@jit
def flash_attention(
    q_ptr, k_ptr, v_ptr, o_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    num_heads, seq_len, SM_SCALE,
    TILE_Q_SIZE: tl.constexpr,
    TILE_K_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PIPELINING: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    # grid: (cdiv(seq_len, TILE_Q_SIZE), batch * num_heads)
    q_tile_id = tl.program_id(0)
    bh_id = tl.program_id(1)
    batch_id = bh_id // num_heads
    head_id = bh_id % num_heads

    q_token_idx = q_tile_id * TILE_Q_SIZE

    # running max, running denominator, output accumulator
    m_i = tl.zeros([TILE_Q_SIZE], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([TILE_Q_SIZE], dtype=tl.float32)
    acc = tl.zeros([TILE_Q_SIZE, HEAD_DIM], dtype=tl.float32)

    q_tile_indices = q_token_idx + tl.arange(0, TILE_Q_SIZE)
    q_lens_mask = q_tile_indices[:, None] < seq_len          # [TQ, 1]

    offs_d = tl.arange(0, HEAD_DIM)

    q_base = q_ptr + batch_id * stride_qb + head_id * stride_qh
    k_base = k_ptr + batch_id * stride_kb + head_id * stride_kh
    v_base = v_ptr + batch_id * stride_vb + head_id * stride_vh
    o_base = o_ptr + batch_id * stride_ob + head_id * stride_oh

    q_tile = tl.load(
        q_base
        + q_tile_indices[:, None] * stride_qs
        + offs_d[None, :] * stride_qd,
        mask=q_lens_mask,
        other=0.0,
    )                                                         # [TQ, D]

    # fold softmax scale and log2(e) together so we can use exp2
    softmax_scale = SM_SCALE * LOG2_E

    tile_k_arange = tl.arange(0, TILE_K_SIZE)

    for kv_tile_idx in tl.range(
        0, tl.cdiv(seq_len, TILE_K_SIZE), num_stages=PIPELINING
    ):
        kv_token_idx = kv_tile_idx * TILE_K_SIZE
        kv_indices = kv_token_idx + tile_k_arange
        kv_mask = kv_indices < seq_len

        # K loaded already transposed: [D, TK]
        kt_tile = tl.load(
            k_base
            + offs_d[:, None] * stride_kd
            + kv_indices[None, :] * stride_ks,
            mask=kv_mask[None, :],
            other=0.0,
        )
        # V: [TK, D]
        v_tile = tl.load(
            v_base
            + kv_indices[:, None] * stride_vs
            + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        )

        qk = tl.dot(
            q_tile * softmax_scale,
            kt_tile,
            input_precision=INPUT_PRECISION,
            out_dtype=tl.float32,
        )                                                     # [TQ, TK]

        mask = q_lens_mask & (kv_indices[None, :] < seq_len)
        qk = tl.where(mask, qk, tl.cast(-float("inf"), qk.dtype))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        # Guard: fully masked rows have m_ij == -inf, and
        # (-inf) - (-inf) = NaN. Shift by 0 for those rows instead.
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)

        p = tl.math.exp2(qk - m_safe[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_safe)

        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        acc += tl.dot(
            p.to(v_tile.dtype),
            v_tile,
            input_precision=INPUT_PRECISION,
            out_dtype=tl.float32,
        )

        m_i = m_ij

    # avoid 0/0 for padded rows
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]
    acc = tl.where(q_lens_mask, acc, 0.0)

    tl.store(
        o_base
        + q_tile_indices[:, None] * stride_os
        + offs_d[None, :] * stride_od,
        acc.to(o_ptr.dtype.element_ty),
        mask=q_lens_mask,
    )


def run_flash_attention(q, k, v, tile_q=64, tile_k=64):
    B, H, S, D = q.shape
    o = torch.empty_like(q)
    grid = (math.ceil(S / tile_q), B * H)
    flash_attention[grid](
        q, k, v, o,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        H, S, 1.0 / math.sqrt(D),
        TILE_Q_SIZE=tile_q,
        TILE_K_SIZE=tile_k,
        HEAD_DIM=D,
        PIPELINING=2,
        INPUT_PRECISION="ieee",
    )
    return o


def test_flash_attention():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # S=100 is deliberately not a multiple of the tile sizes, to exercise masking
    for B, H, S, D in [(2, 4, 100, 64), (1, 2, 128, 32), (3, 1, 17, 64)]:
        q = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        k = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        v = torch.randn(B, H, S, D, device=device, dtype=torch.float16)

        out = run_flash_attention(q, k, v)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())

        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
        print(f"OK  B={B} H={H} S={S} D={D}")


if __name__ == "__main__":
    test_flash_attention()