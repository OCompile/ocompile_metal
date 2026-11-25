"""
IR-level unit test for tl.load(..., mask=..., other=...) on an array-shaped
pointer built via AddPtrOp chaining (see test_ir_addptr_chain.py) -- the last
missing piece for the Triton-tutorial-style matmul kernel's load side:

    a_ptrs = A_ptr + offs_m[:,None]*stride_am + offs_k[None,:]*stride_ak
    mask_a = (offs_m[:,None] < M) & (offs_k[None,:] < K)
    a_tile = tl.load(a_ptrs, mask=mask_a, other=0.0)

No real @jit kernel exercises this yet (the kernel-source-level pointer-
arithmetic idiom still needs the store side too), so this builds IR directly
via IRBuilder's make_* methods, same reasoning as the other tests in this
file's family.
"""
import re

from mini_triton.compiler import IRBuilder
from mini_triton.ir import Value, TileType
from mini_triton.msl_lowering import MSLLowering


def const(name: str, val) -> Value:
    is_float = isinstance(val, float)
    return Value(
        name=name, type=TileType(dtype="float32" if is_float else "int32"),
        is_constexpr=True, constant_val=val,
    )


_DECL_RE = re.compile(r"^\s*(?:int|float|bool|half|char|long)\s+(\w+)((?:\[\d+\])+);\s*$")


def assert_subscripts_within_declared_rank(body: str) -> None:
    declared_rank: dict[str, int] = {}
    for line in body.splitlines():
        m = _DECL_RE.match(line)
        if m:
            declared_rank[m.group(1)] = m.group(2).count("[")
    assert declared_rank
    for name, rank in declared_rank.items():
        for usage in re.finditer(rf"\b{re.escape(name)}((?:\[[^\[\];,]+\])+)", body):
            usage_rank = usage.group(1).count("[")
            assert usage_rank <= rank, (
                f"{name} declared with rank {rank} but subscripted with rank "
                f"{usage_rank} in: {usage.group(0)!r}\n\nfull body:\n{body}"
            )


def _build_a_ptrs_and_mask(builder, A_ptr, m_start, k_val, stride_am, stride_ak, M_val, K_val,
                            BLOCK_SIZE_M, BLOCK_SIZE_K):
    offs_m = builder.make_binop("+", m_start, builder.make_range(0, BLOCK_SIZE_M), name_hint="offs_m")
    offs_k = builder.make_binop("+", k_val, builder.make_range(0, BLOCK_SIZE_K), name_hint="offs_k")
    offs_m_e = builder.make_expand_dims(offs_m, axis=1)
    offs_k_e = builder.make_expand_dims(offs_k, axis=0)

    mask_m = builder.make_compare("<", offs_m_e, M_val)
    mask_k = builder.make_compare("<", offs_k_e, K_val)
    mask_a = builder.make_binop("&", mask_m, mask_k, name_hint="mask_a")

    offs_m_scaled = builder.make_binop("*", offs_m_e, stride_am, name_hint="offs_m_scaled")
    offs_k_scaled = builder.make_binop("*", offs_k_e, stride_ak, name_hint="offs_k_scaled")
    hop1 = builder.make_add_ptr(A_ptr, offs_m_scaled)
    a_ptrs = builder.make_add_ptr(hop1, offs_k_scaled)
    return a_ptrs, mask_a


def _setup(BLOCK_SIZE_M, BLOCK_SIZE_K, M, K):
    symbol_table = {
        "BLOCK_SIZE_M": const("BLOCK_SIZE_M", BLOCK_SIZE_M),
        "BLOCK_SIZE_N": const("BLOCK_SIZE_N", BLOCK_SIZE_M),
        "BLOCK_SIZE_K": const("BLOCK_SIZE_K", BLOCK_SIZE_K),
    }
    builder = IRBuilder(func=None, initial_symbol_table=symbol_table)
    A_ptr = Value(name="%A_ptr", type=TileType(dtype="float32", shape=(M, K), memory_space="device"))
    m_start = Value(name="%m_start", type=TileType(dtype="int32"))
    k_val = Value(name="%k", type=TileType(dtype="int32"))
    stride_am = Value(name="%stride_am", type=TileType(dtype="int32"))
    stride_ak = Value(name="%stride_ak", type=TileType(dtype="int32"))
    builder.symbol_table.update({
        "A_ptr": A_ptr, "m_start": m_start, "k": k_val,
        "stride_am": stride_am, "stride_ak": stride_ak,
    })
    return builder, A_ptr, m_start, k_val, stride_am, stride_ak


def test_masked_load_default_other():
    BLOCK_SIZE_M, BLOCK_SIZE_K, M, K = 32, 16, 100, 50
    builder, A_ptr, m_start, k_val, stride_am, stride_ak = _setup(BLOCK_SIZE_M, BLOCK_SIZE_K, M, K)
    a_ptrs, mask_a = _build_a_ptrs_and_mask(
        builder, A_ptr, m_start, k_val, stride_am, stride_ak,
        const("M", M), const("K", K), BLOCK_SIZE_M, BLOCK_SIZE_K,
    )

    a_tile = builder.make_tile_load(a_ptrs, mask_val=mask_a, other_val=None)
    assert a_tile.type.shape == (BLOCK_SIZE_M, BLOCK_SIZE_K)

    lowering = MSLLowering(
        arg_names=["A_ptr", "m_start", "k", "stride_am", "stride_ak"],
        constexpr_values={"BLOCK_SIZE_M": BLOCK_SIZE_M, "BLOCK_SIZE_N": BLOCK_SIZE_M, "BLOCK_SIZE_K": BLOCK_SIZE_K},
        ir_nodes=builder.ir_nodes,
    )
    body = lowering.visit(builder.ir_nodes)
    assert_subscripts_within_declared_rank(body)

    # The final load line must gate on the mask, read through the deferred
    # AddPtrOp-chain address, and default `other` to 0.0f -- with the mask
    # and offsets inlined, never materialized as their own arrays.
    final_line = body.splitlines()[-1]
    assert re.search(r"\btile\d+\[i0\]\[i1\] = ", final_line)
    assert "(((m_start + (i0 + 0)) < 100) & ((k + (i1 + 0)) < 50))) ? " in final_line
    assert "*(A_ptr + ((m_start + (i0 + 0)) * stride_am) + ((k + (i1 + 0)) * stride_ak))" in final_line
    assert "mask_a" not in body
    assert final_line.rstrip(";").endswith("0.0f")


def test_masked_load_explicit_other():
    BLOCK_SIZE_M, BLOCK_SIZE_K, M, K = 32, 16, 100, 50
    builder, A_ptr, m_start, k_val, stride_am, stride_ak = _setup(BLOCK_SIZE_M, BLOCK_SIZE_K, M, K)
    a_ptrs, mask_a = _build_a_ptrs_and_mask(
        builder, A_ptr, m_start, k_val, stride_am, stride_ak,
        const("M", M), const("K", K), BLOCK_SIZE_M, BLOCK_SIZE_K,
    )

    other_val = const("other", -1.0)
    a_tile = builder.make_tile_load(a_ptrs, mask_val=mask_a, other_val=other_val)
    assert a_tile.type.shape == (BLOCK_SIZE_M, BLOCK_SIZE_K)

    lowering = MSLLowering(
        arg_names=["A_ptr", "m_start", "k", "stride_am", "stride_ak"],
        constexpr_values={"BLOCK_SIZE_M": BLOCK_SIZE_M, "BLOCK_SIZE_N": BLOCK_SIZE_M, "BLOCK_SIZE_K": BLOCK_SIZE_K},
        ir_nodes=builder.ir_nodes,
    )
    body = lowering.visit(builder.ir_nodes)
    assert_subscripts_within_declared_rank(body)

    final_line = body.splitlines()[-1]
    assert final_line.rstrip(";").endswith("-1.0")


if __name__ == "__main__":
    test_masked_load_default_other()
    test_masked_load_explicit_other()
    print("ok")
