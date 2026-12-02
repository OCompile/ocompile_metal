"""
IR-level unit test for AddPtrOp's deferred/traced pointer-arithmetic
addressing, built directly against IRBuilder's make_* methods -- same
reasoning as test_ir_broadcast.py: there's no real kernel yet that consumes
this (visit_TileLoadOp's auto bounds-check and mask= consumption don't cover
this addressing path), so this is the only way to exercise it today.

Covers: a_ptrs = A_ptr + offs_m[:,None]*stride_am + offs_k[None,:]*stride_ak,
followed by tl.load(a_ptrs) -- the pointer-arithmetic idiom from the
Triton-tutorial-style matmul kernel this is building toward, as opposed to
ocompile_metal's own slice-based sugar (A_ptr[m:m+BM, k:k+BK]).

The regression this guards against: make_add_ptr's first fix attempt
unconditionally unified a pointer operand's own `shape` with its offsets'
shape, which broke every kernel doing `x_ptr + offsets` -- a raw kernel
pointer argument's `shape` is the full underlying BUFFER's extent (used
elsewhere for bounds-checking), not a real tile shape, and must never be
unified against offsets. The fix gates on tile_kind instead (only a
*previous AddPtrOp hop's own result* is tile_kind="array" and has a real
tile shape worth unifying) -- assert_addptr_shape_handling below pins both
halves of that behavior.
"""
import re

from ocompile_metal.compiler import IRBuilder
from ocompile_metal.ir import Value, TileType
from ocompile_metal.msl_lowering import MSLLowering


def const(name: str, val: int) -> Value:
    return Value(name=name, type=TileType(dtype="int32"), is_constexpr=True, constant_val=val)


_DECL_RE = re.compile(r"^\s*(?:int|float|bool|half|char|long)\s+(\w+)((?:\[\d+\])+);\s*$")


def assert_subscripts_within_declared_rank(body: str) -> None:
    """See test_ir_broadcast.py's identical helper -- no array name may be
    subscripted with more dimensions than it was physically declared with."""
    declared_rank: dict[str, int] = {}
    for line in body.splitlines():
        m = _DECL_RE.match(line)
        if m:
            name, dims = m.group(1), m.group(2)
            declared_rank[name] = dims.count("[")

    assert declared_rank, "expected at least one array declaration in generated MSL"

    for name, rank in declared_rank.items():
        for usage in re.finditer(rf"\b{re.escape(name)}((?:\[[^\[\];,]+\])+)", body):
            usage_rank = usage.group(1).count("[")
            assert usage_rank <= rank, (
                f"{name} declared with rank {rank} but subscripted with rank "
                f"{usage_rank} in: {usage.group(0)!r}\n\nfull body:\n{body}"
            )


def test_addptr_chain_shape_unification():
    # x_ptr + offsets, the common single-hop case every existing kernel
    # uses: x_ptr's own shape is its full buffer extent (bookkeeping, since
    # it's tile_kind="scalar"), not a tile shape -- must NOT be unified
    # against offsets' shape.
    builder = IRBuilder(func=None, initial_symbol_table={"BLOCK_SIZE": const("BLOCK_SIZE", 64)}, num_threads=64)
    x_ptr = Value(name="%x_ptr", type=TileType(dtype="float32", shape=(300,), memory_space="device"))
    builder.symbol_table["x_ptr"] = x_ptr
    offsets = builder.make_range(0, 32)  # != BLOCK_SIZE (64) -> materializes as a real array
    assert offsets.type.tile_kind == "array"

    ptr = builder.make_add_ptr(x_ptr, offsets)
    assert ptr.type.shape == (32,), "a raw pointer arg's own buffer shape must not be unified in"

    # A_ptr + offs_m[:,None]*stride_am + offs_k[None,:]*stride_ak: the
    # second hop's ptr operand IS itself a previous AddPtrOp's result
    # (tile_kind="array", a real tile shape) and must be unified.
    BLOCK_SIZE_M, BLOCK_SIZE_K = 32, 16
    builder2 = IRBuilder(func=None, initial_symbol_table={
        "BLOCK_SIZE_M": const("BLOCK_SIZE_M", BLOCK_SIZE_M),
        "BLOCK_SIZE_N": const("BLOCK_SIZE_N", BLOCK_SIZE_M),
        "BLOCK_SIZE_K": const("BLOCK_SIZE_K", BLOCK_SIZE_K),
    }, num_threads=BLOCK_SIZE_M * BLOCK_SIZE_M)
    A_ptr = Value(name="%A_ptr", type=TileType(dtype="float32", shape=(100, 50), memory_space="device"))
    builder2.symbol_table["A_ptr"] = A_ptr
    m_start = Value(name="%m_start", type=TileType(dtype="int32"))
    k_val = Value(name="%k", type=TileType(dtype="int32"))
    stride_am = Value(name="%stride_am", type=TileType(dtype="int32"))
    stride_ak = Value(name="%stride_ak", type=TileType(dtype="int32"))
    builder2.symbol_table.update({"m_start": m_start, "k": k_val, "stride_am": stride_am, "stride_ak": stride_ak})

    offs_m = builder2.make_binop("+", m_start, builder2.make_range(0, BLOCK_SIZE_M), name_hint="offs_m")
    offs_k = builder2.make_binop("+", k_val, builder2.make_range(0, BLOCK_SIZE_K), name_hint="offs_k")
    offs_m_e = builder2.make_expand_dims(offs_m, axis=1)  # (BM, 1)
    offs_k_e = builder2.make_expand_dims(offs_k, axis=0)  # (1, BK)
    offs_m_scaled = builder2.make_binop("*", offs_m_e, stride_am, name_hint="offs_m_scaled")
    offs_k_scaled = builder2.make_binop("*", offs_k_e, stride_ak, name_hint="offs_k_scaled")

    hop1 = builder2.make_add_ptr(A_ptr, offs_m_scaled)
    assert hop1.type.shape == (BLOCK_SIZE_M, 1)
    assert hop1.type.tile_kind == "array"

    a_ptrs = builder2.make_add_ptr(hop1, offs_k_scaled)
    assert a_ptrs.type.shape == (BLOCK_SIZE_M, BLOCK_SIZE_K), "second hop must unify, not drop, hop1's own shape"

    a_tile = builder2.make_tile_load(a_ptrs)
    assert a_tile.type.shape == (BLOCK_SIZE_M, BLOCK_SIZE_K)
    assert a_tile.type.tile_kind == "array"

    lowering = MSLLowering(
        arg_names=["A_ptr", "m_start", "k", "stride_am", "stride_ak"],
        num_threads=BLOCK_SIZE_M * BLOCK_SIZE_M,
        ir_nodes=builder2.ir_nodes,
    )
    body = lowering.visit(builder2.ir_nodes)
    assert_subscripts_within_declared_rank(body)

    # The whole point of Option B (deferred/traced addressing): no
    # materialized array-of-pointers, just the base read once plus each
    # hop's own offset array subscripted per element.
    assert "*(A_ptr +" in body
    assert "device float* " not in body  # no pointer array was ever declared


if __name__ == "__main__":
    test_addptr_chain_shape_unification()
    print("ok")
