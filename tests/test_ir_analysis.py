import pytest

from ocompile_metal.compiler import IRBuilder
from ocompile_metal.ir import Value, TileType
from ocompile_metal.msl_lowering import analyze_kernel


def test_second_store_raises():
    # visit_TileSliceViewOp identifies the store target by identity, so a
    # second store would silently lose its local_row/local_col offset.
    builder = IRBuilder(func=None, initial_symbol_table={}, num_threads=64)
    out_ptr = Value(name="%out_ptr", type=TileType(dtype="float32", shape=(64,), memory_space="device"))
    x = Value(name="%x", type=TileType(dtype="float32"))
    builder.make_store(out_ptr, x)
    builder.make_store(out_ptr, x)

    with pytest.raises(NotImplementedError, match="one tl.store per kernel"):
        analyze_kernel(builder.ir_nodes)
