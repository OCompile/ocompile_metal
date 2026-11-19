"""
IR-level unit test for tl.store(c_ptrs, acc, mask=mask_c) where c_ptrs is
built via AddPtrOp chaining -- the store-side counterpart to
test_ir_masked_load.py/test_ir_addptr_chain.py. No real @jit kernel exercises
this yet, so this builds IR directly via IRBuilder's make_* methods.

The regression this guards against: visit_TileStoreOp originally had no
array-case branch at all -- self.lookup(op.ptr) on an AddPtrOp-chain result
fell through to an undeclared-identifier fallback (visit_AddPtrOp's array
case is deliberately free/unregistered -- see visit_AddPtrOp's own
docstring), and a mask= would get used as a bare array name in an `if`
(array-to-pointer decay, always true, never the real per-element value).
Fixed by detecting the AddPtrOp chain via _trace_addptr_chain and resolving
to THIS thread's single (local_row, local_col) element via flatten_index,
reusing the exact same _resolve_pointer_addressing/_broadcast_subscript
machinery already verified for the load side.
"""
import re

from mini_triton.compiler import IRBuilder
from mini_triton.ir import Value, TileType
from mini_triton.msl_lowering import MSLLowering


def const(name: str, val) -> Value:
    return Value(name=name, type=TileType(dtype="int32"), is_constexpr=True, constant_val=val)


_DECL_RE = re.compile(r"^\s*(?:int|float|bool|half|char|long|uint)\s+(\w+)((?:\[\d+\])+);\s*$")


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


def test_masked_store_through_addptr_chain():
    BLOCK_SIZE_M, BLOCK_SIZE_N = 32, 32
    M, N = 100, 90

    symbol_table = {
        "BLOCK_SIZE_M": const("BLOCK_SIZE_M", BLOCK_SIZE_M),
        "BLOCK_SIZE_N": const("BLOCK_SIZE_N", BLOCK_SIZE_N),
    }
    builder = IRBuilder(func=None, initial_symbol_table=symbol_table)

    C_ptr = Value(name="%C_ptr", type=TileType(dtype="float32", shape=(M, N), memory_space="device"))
    m_start = Value(name="%m_start", type=TileType(dtype="int32"))
    n_start = Value(name="%n_start", type=TileType(dtype="int32"))
    stride_cm = Value(name="%stride_cm", type=TileType(dtype="int32"))
    stride_cn = Value(name="%stride_cn", type=TileType(dtype="int32"))
    builder.symbol_table.update({
        "C_ptr": C_ptr, "m_start": m_start, "n_start": n_start,
        "stride_cm": stride_cm, "stride_cn": stride_cn,
    })

    offs_m = builder.make_binop("+", m_start, builder.make_range(0, BLOCK_SIZE_M), name_hint="offs_m")
    offs_n = builder.make_binop("+", n_start, builder.make_range(0, BLOCK_SIZE_N), name_hint="offs_n")
    offs_m_e = builder.make_expand_dims(offs_m, axis=1)
    offs_n_e = builder.make_expand_dims(offs_n, axis=0)

    mask_m = builder.make_compare("<", offs_m_e, const("M", M))
    mask_n = builder.make_compare("<", offs_n_e, const("N", N))
    mask_c = builder.make_binop("&", mask_m, mask_n, name_hint="mask_c")

    offs_m_scaled = builder.make_binop("*", offs_m_e, stride_cm, name_hint="offs_m_scaled")
    offs_n_scaled = builder.make_binop("*", offs_n_e, stride_cn, name_hint="offs_n_scaled")
    hop1 = builder.make_add_ptr(C_ptr, offs_m_scaled)
    c_ptrs = builder.make_add_ptr(hop1, offs_n_scaled)
    assert c_ptrs.type.shape == (BLOCK_SIZE_M, BLOCK_SIZE_N)

    acc = Value(name="%acc", type=TileType(dtype="float32"))
    builder.symbol_table["acc"] = acc
    builder.make_store(c_ptrs, acc, mask_val=mask_c)

    lowering = MSLLowering(
        arg_names=["C_ptr", "m_start", "n_start", "stride_cm", "stride_cn"],
        constexpr_values={"BLOCK_SIZE_M": BLOCK_SIZE_M, "BLOCK_SIZE_N": BLOCK_SIZE_N},
        ir_nodes=builder.ir_nodes,
    )
    body = lowering.visit(builder.ir_nodes)
    assert_subscripts_within_declared_rank(body)

    # flatten_index's (local_row, local_col) must be declared exactly once,
    # resolving this thread's single position.
    assert re.search(r"uint local_row_0 = thread_index_in_threadgroup / 32;", body)
    assert re.search(r"uint local_col_0 = thread_index_in_threadgroup % 32;", body)

    final_line = body.splitlines()[-1]
    # Gated on the mask read at THIS thread's position (not a bare array
    # name, which would array-to-pointer-decay to always-true), addressed
    # through the base pointer plus each hop's own offset subscripted at
    # (local_row_0, local_col_0), assigning the stored value directly.
    assert re.search(r"if \(mask_c\d+\[local_row_0\]\[local_col_0\]\) \{ \*\(C_ptr \+ ", final_line)
    assert re.search(r"\[local_row_0\]\[0\] \+ ", final_line)
    assert re.search(r"\[0\]\[local_col_0\]\) = acc; \}$", final_line.rstrip())


if __name__ == "__main__":
    test_masked_store_through_addptr_chain()
    print("ok")
