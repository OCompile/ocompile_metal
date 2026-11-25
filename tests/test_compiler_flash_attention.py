import torch
import mini_triton.language as tl
from mini_triton.jit import jit


@jit
def flash_attention():
    seq_len = ...

    m_i = tl.zeros([TILE_Q_SIZE], dtype=tl.float32) - float("inf")

    l_i = tl.zeros([TILE_Q_SIZE], dtype=tl.float32)

    acc = tl.zeros([TILE_Q_SIZE, HEAD_DIM], dtype=tl.float32)

    q_tile_indices = q_token_idx + tl.arange(0, TILE_Q_SIZE)
    q_lens_mask = (
        q_tile_indices[:, None] < seq_len
    )

    q_tile = ...

    softmax_scale: tl.constexpr = tl.cast(SM_SCALE * log_2(e))

    tile_k_arange = tl.arange(0, TILE_K_SIZE)

    for kv_tile_idx in tl.range(
        0, tl.cdiv(seq_len, TILE_K_SIZE), num_stages=PIPELINING
    ):
        kv_token_idx = kv_tile_idx * TILE_K_SIZE

        kt_tile = ...
        v_tile = ...

        qk = tl.dot(
            q_tile * softmax_scale,
            kt_tile,
            input_precision=INPUT_PRECISION,
            out_dtype=tl.float32
        )

        kv_indices = kv_token_idx + tile_k_arange
        mask = q_lens_mask & (
            kv_indices[None, :] < seq_len
        )

        qk = tl.where(mask, qk, tl.cast(-float("inf"), qk.dtype))

        m_ij = tl.maximum(m_i, tl.max(qk,1))

        p = tl.math.exp2(qk - m_ij[:, None])

        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp2(m_i - m_ij)

        l_i = l_i * alpha + l_ij

        acc =acc * alpha[:, None]

        acc += tl.dot(
            p.to(v_tile.dtype),
            v_tile,
            input_precision=INPUT_PRECISION,
            out_dtype=tl.float32
        )

        m_i = m_ij
    acc = acc / l_i[:,None]

    acc = tl.where(q_lens_mask, acc, 0.0)

    tl.save(acc, ...)
    


def test_flash_attention():
    pass

if __name__ == "__main__":
    test_flash_attention()
