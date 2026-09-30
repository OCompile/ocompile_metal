import ast
import inspect

import torch

import mini_triton.language as tl
from mini_triton.compiler import IRBuilder
from mini_triton.ir import TileSliceViewOp, TileLoadOp, TileBinOp
from mini_triton.signature import get_kernel_param_types, build_tile_signature


def slice_load(A_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Slice the first 16x16 sub-block from the matrix pointer
    A_slice = A_ptr[:16, :16]
    # Load the sliced view into local register tiles
    tile = tl.load(A_slice)


def vector_add(A_ptr, B_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    A_slice = A_ptr[:16, :16]
    B_slice = B_ptr[:16, :16]
    a = tl.load(A_slice)
    b = tl.load(B_slice)
    c = a + b


def make_builder(func, runtime_values: tuple, constexpr_values: dict) -> IRBuilder:
    fn_def = ast.parse(inspect.getsource(func)).body[0]
    runtime_names, constexpr_names = get_kernel_param_types(fn_def)
    initial_symbol_table = build_tile_signature(
        runtime_names, runtime_values, constexpr_names, constexpr_values
    )
    return IRBuilder(func, initial_symbol_table)


def test_slice_then_load_builds_expected_ir():
    A_ptr = torch.randn(128, 128, dtype=torch.float32)
    builder = make_builder(slice_load, (A_ptr,), {"BLOCK_M": 16, "BLOCK_N": 16})
    nodes = builder.build()

    assert [type(n) for n in nodes] == [TileSliceViewOp, TileLoadOp]

    slice_op, load_op = nodes
    assert slice_op.source.name == "%A_ptr"
    assert slice_op.result.type.shape == (16, 16)
    assert slice_op.result.type.memory_space == "device"

    assert load_op.ptr is slice_op.result
    assert load_op.result.type.shape == (16, 16)
    assert load_op.result.type.memory_space == "register"


def test_binop_resolves_named_operands():
    A_ptr = torch.randn(128, 128, dtype=torch.float32)
    B_ptr = torch.randn(128, 128, dtype=torch.float32)
    builder = make_builder(vector_add, (A_ptr, B_ptr), {"BLOCK_M": 16, "BLOCK_N": 16})
    nodes = builder.build()

    bin_op = nodes[-1]
    assert isinstance(bin_op, TileBinOp)
    assert bin_op.op == "+"
    # Regression check: operands must resolve to the Values produced by the
    # earlier `tl.load` calls (via visit_Name), not None.
    assert bin_op.lhs.name == "%a"
    assert bin_op.rhs.name == "%b"
    assert bin_op.result.type.shape == (16, 16)


if __name__ == "__main__":
    test_slice_then_load_builds_expected_ir()
    test_binop_resolves_named_operands()
