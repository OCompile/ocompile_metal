"""
IR-level unit tests for ExpandDimsOp/BroadcastOp broadcasting, built directly
against IRBuilder's make_* methods rather than through a @jit kernel -- there's
no real kernel yet that consumes a 2D mask (visit_TileLoadOp doesn't read
mask=/other= for an array-shaped load), so this is the only way to exercise
the pattern end-to-end today. No Metal hardware is touched: these just build
IR and inspect the generated MSL text, the same way the throwaway probes used
to verify ExpandDimsOp/BroadcastOp were run by hand before committing.

The core regression this guards against: ExpandDimsOp's codegen is free (it
never declares a real array for the axis it inserts), but an earlier version
of make_expand_dims let TileType silently synthesize a real stride for that
axis anyway. That mismatch let visit_TileBinOp's 2D branch double-subscript a
physically 1D array (e.g. `offs_m2[i0][i1]` where offs_m2 is only `int[32]`)
-- invalid C++, same failure class as the BroadcastOp regression this
followed. assert_subscripts_within_declared_rank below catches that class of
bug generically: no array name is ever subscripted with more dimensions than
it was declared with, regardless of which SSA names the builder happens to
assign.
"""
import re

from ocompile_metal.compiler import IRBuilder
from ocompile_metal.ir import Value, TileType
from ocompile_metal.msl_lowering import MSLLowering


def const(name: str, val: int) -> Value:
    return Value(name=name, type=TileType(dtype="int32"), is_constexpr=True, constant_val=val)


_DECL_RE = re.compile(r"^\s*(?:int|float|bool|half|char|long)\s+(\w+)((?:\[\d+\])+);\s*$")


def assert_subscripts_within_declared_rank(body: str) -> None:
    """For every array `name` declared as `dtype name[d0][d1]...;` somewhere
    in body, no occurrence of `name` anywhere else in body may be followed by
    MORE bracket groups than it was declared with -- that would mean
    indexing past the array's real physical rank (invalid C++)."""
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


def test_scalar_into_array_broadcast_1d():
    # offs_m = m_start + tl.arange(0, BLOCK_SIZE_M) -- the degenerate case
    # BroadcastOp originally shipped for: a tile_kind="scalar" value
    # (m_start) combined with a tile_kind="array" one (the arange result).
    BLOCK_SIZE_M, BLOCK_SIZE_N = 32, 32  # BLOCK_SIZE_M != M*N -> arange materializes as array

    symbol_table = {
        "BLOCK_SIZE_M": const("BLOCK_SIZE_M", BLOCK_SIZE_M),
        "BLOCK_SIZE_N": const("BLOCK_SIZE_N", BLOCK_SIZE_N),
    }
    builder = IRBuilder(func=None, initial_symbol_table=symbol_table, num_threads=BLOCK_SIZE_M * BLOCK_SIZE_N)
    m_start = Value(name="%m_start", type=TileType(dtype="int32"))
    builder.symbol_table["m_start"] = m_start

    offs_m_range = builder.make_range(0, BLOCK_SIZE_M)
    assert offs_m_range.type.tile_kind == "array"

    offs_m = builder.make_binop("+", m_start, offs_m_range, name_hint="offs_m")
    assert offs_m.type.shape == (BLOCK_SIZE_M,)
    assert offs_m.type.tile_kind == "array"

    lowering = MSLLowering(
        arg_names=["m_start"],
        num_threads=BLOCK_SIZE_M * BLOCK_SIZE_N,
        ir_nodes=builder.ir_nodes,
    )
    # Deferred: nothing consumes offs_m here, so no MSL is emitted for it.
    # Checked on the rendered body rather than lowering.lines, which also
    # holds the (unrendered) placeholder each deferral reserves for its
    # fallback array -- see DEFER_SLOT_PREFIX in msl_lowering.py.
    assert lowering.visit(builder.ir_nodes) == ""
    assert lowering.element_at(offs_m, (BLOCK_SIZE_M,), ["i"]) == "(m_start + (i + 0))"

    # Forcing the array fallback must still declare/subscript consistently.
    lowering.lookup(offs_m)
    assert_subscripts_within_declared_rank("\n".join(lowering.lines))


def test_2d_mask_broadcast():
    # mask_a = (offs_m[:, None] < M) & (offs_k[None, :] < K) -- the pattern
    # from the Triton-tutorial-style matmul kernel this is building toward.
    # M, K deliberately not divisible by the block sizes so the mask is a
    # genuine, non-trivial boolean pattern.
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 32, 32, 16
    M, K = 100, 50

    symbol_table = {
        "BLOCK_SIZE_M": const("BLOCK_SIZE_M", BLOCK_SIZE_M),
        "BLOCK_SIZE_N": const("BLOCK_SIZE_N", BLOCK_SIZE_N),
        "BLOCK_SIZE_K": const("BLOCK_SIZE_K", BLOCK_SIZE_K),
    }
    builder = IRBuilder(func=None, initial_symbol_table=symbol_table, num_threads=BLOCK_SIZE_M * BLOCK_SIZE_N)
    m_start = Value(name="%m_start", type=TileType(dtype="int32"))
    k_val = Value(name="%k", type=TileType(dtype="int32"))
    builder.symbol_table["m_start"] = m_start
    builder.symbol_table["k"] = k_val

    offs_m = builder.make_binop("+", m_start, builder.make_range(0, BLOCK_SIZE_M), name_hint="offs_m")
    offs_k = builder.make_binop("+", k_val, builder.make_range(0, BLOCK_SIZE_K), name_hint="offs_k")

    offs_m_e = builder.make_expand_dims(offs_m, axis=1)  # shape (BM, 1)
    offs_k_e = builder.make_expand_dims(offs_k, axis=0)  # shape (1, BK)
    assert offs_m_e.type.strides[1] == 0  # the inserted axis has no real backing
    assert offs_k_e.type.strides[0] == 0

    mask_m = builder.make_compare("<", offs_m_e, const("M", M))
    mask_k = builder.make_compare("<", offs_k_e, const("K", K))
    assert mask_m.type.shape == (BLOCK_SIZE_M, 1)
    assert mask_k.type.shape == (1, BLOCK_SIZE_K)

    mask_a = builder.make_binop("&", mask_m, mask_k, name_hint="mask_a")
    assert mask_a.type.shape == (BLOCK_SIZE_M, BLOCK_SIZE_K)
    assert mask_a.type.tile_kind == "array"

    lowering = MSLLowering(
        arg_names=["m_start", "k"],
        num_threads=BLOCK_SIZE_M * BLOCK_SIZE_N,
        ir_nodes=builder.ir_nodes,
    )
    assert lowering.visit(builder.ir_nodes) == ""
    assert lowering.element_at(mask_a, (BLOCK_SIZE_M, BLOCK_SIZE_K), ["r", "c"]) == (
        "(((m_start + (r + 0)) < 100) & ((k + (c + 0)) < 50))"
    )

    # Materializing the ExpandDimsOp results first makes mask_a's fallback
    # read real arrays that carry a stride-0 axis -- the original regression.
    lowering.lookup(offs_m_e)
    lowering.lookup(offs_k_e)
    lowering.lookup(mask_a)
    assert_subscripts_within_declared_rank("\n".join(lowering.lines))


if __name__ == "__main__":
    test_scalar_into_array_broadcast_1d()
    test_2d_mask_broadcast()
    print("ok")
