import ast
import inspect

import torch

import ocompile_metal.language as ocml
from ocompile_metal.compiler import IRBuilder
from ocompile_metal.ir import TileSliceViewOp, TileLoadOp, TileBinOp, ForOp, IfOp, ZerosOp, DotOp, TileStoreOp
from ocompile_metal.signature import get_kernel_param_types, build_tile_signature


def slice_load(A_ptr, BLOCK_M: ocml.constexpr, BLOCK_N: ocml.constexpr):
    # Slice the first 16x16 sub-block from the matrix pointer
    A_slice = A_ptr[:16, :16]
    # Load the sliced view into local register tiles
    tile = ocml.load(A_slice)


def vector_add(A_ptr, B_ptr, BLOCK_M: ocml.constexpr, BLOCK_N: ocml.constexpr):
    A_slice = A_ptr[:16, :16]
    B_slice = B_ptr[:16, :16]
    a = ocml.load(A_slice)
    b = ocml.load(B_slice)
    c = a + b


def accumulate_loop(acc, BLOCK_K: ocml.constexpr):
    for k in range(0, 4, 1):
        acc = acc + 1
        if k > 1:
            tmp = acc + 100
        elif k > 0:
            tmp2 = acc + 10


def accumulate_loop_with_local(acc, BLOCK_K: ocml.constexpr):
    for k in range(0, 4, 1):
        tmp = acc + 1
        acc = tmp


def dynamic_slice_loop(A_ptr, BLOCK_K: ocml.constexpr):
    for k in range(0, 64, BLOCK_K):
        a = A_ptr[0:16, k:k + BLOCK_K]


def matmul_blocked(
    A_ptr, B_ptr, C_ptr,
    M: ocml.constexpr, N: ocml.constexpr, K: ocml.constexpr,
    BLOCK_SIZE_M: ocml.constexpr, BLOCK_SIZE_N: ocml.constexpr, BLOCK_SIZE_K: ocml.constexpr,
):
    for m in range(0, M, BLOCK_SIZE_M):
        for n in range(0, N, BLOCK_SIZE_N):
            acc = ocml.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=ocml.float32)
            for k in range(0, K, BLOCK_SIZE_K):
                a_slice = A_ptr[m:m + BLOCK_SIZE_M, k:k + BLOCK_SIZE_K]
                a_tile = ocml.load(a_slice)
                b_slice = B_ptr[k:k + BLOCK_SIZE_K, n:n + BLOCK_SIZE_N]
                b_tile = ocml.load(b_slice)
                acc = acc + ocml.dot(a_tile, b_tile)
            c_slice = C_ptr[m:m + BLOCK_SIZE_M, n:n + BLOCK_SIZE_N]
            ocml.store(c_slice, acc)


def make_builder(func, runtime_values: tuple, constexpr_values: dict, num_threads: int) -> IRBuilder:
    fn_def = ast.parse(inspect.getsource(func)).body[0]
    runtime_names, constexpr_names = get_kernel_param_types(fn_def)
    initial_symbol_table = build_tile_signature(
        runtime_names, runtime_values, constexpr_names, constexpr_values
    )
    return IRBuilder(func, initial_symbol_table, num_threads)


def test_slice_then_load_builds_expected_ir():
    A_ptr = torch.randn(128, 128, dtype=torch.float32)
    builder = make_builder(slice_load, (A_ptr,), {"BLOCK_M": 16, "BLOCK_N": 16}, num_threads=16)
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
    builder = make_builder(vector_add, (A_ptr, B_ptr), {"BLOCK_M": 16, "BLOCK_N": 16}, num_threads=16)
    nodes = builder.build()

    bin_op = nodes[-1]
    assert isinstance(bin_op, TileBinOp)
    assert bin_op.op == "+"
    # Regression check: operands must resolve to the Values produced by the
    # earlier `ocml.load` calls (via visit_Name), not None.
    assert bin_op.lhs.name == "%a"
    assert bin_op.rhs.name == "%b"
    assert bin_op.result.type.shape == (16, 16)


def test_for_loop_builds_forop_with_correct_iter_args_and_results():
    builder = make_builder(accumulate_loop, (0,), {"BLOCK_K": 4}, num_threads=4)
    nodes = builder.build()

    assert [type(n) for n in nodes] == [ForOp]
    for_op = nodes[0]

    assert (for_op.start.constant_val, for_op.stop.constant_val, for_op.step.constant_val) == (0, 4, 1)
    assert for_op.induction_var.type.dtype == "int32"

    # Loop-carried: acc enters as %acc (bound by build_tile_signature),
    # is consumed+rebound once inside the body, and the ForOp exposes a
    # fresh SSA value for code after the loop.
    assert len(for_op.iter_args) == 1
    assert for_op.iter_args[0].name == "%acc"
    assert len(for_op.result_values) == 1
    assert for_op.result_values[0].name != for_op.iter_args[0].name

    # operands/results overrides: induction_var and yielded must not leak
    # into operands, and results must be exactly result_values.
    assert for_op.operands == for_op.iter_args
    assert for_op.results == for_op.result_values

    # Body visited exactly once, against the loop's temporary bindings:
    # acc = acc + 1, then an if/elif whose branches only touch locals
    # (tmp/tmp2), so they're not loop-carried and don't add results.
    assert [type(n) for n in for_op.body] == [TileBinOp, TileBinOp, IfOp]
    aug_binop, cmp_binop, if_op = for_op.body
    assert aug_binop.lhs is for_op.iter_args[0]
    assert for_op.yielded[0] is aug_binop.result

    # The if/elif nests structurally, same as a plain ast.If would: no
    # special-casing needed for elif, since `node.orelse` is just [ast.If].
    assert if_op.condition is cmp_binop.result
    assert if_op.operands == [if_op.condition]
    assert if_op.results == []  # v1: statement-only, nothing to merge

    assert [type(n) for n in if_op.then_body] == [TileBinOp]  # tmp = acc + 100

    # else_body holds the elif's own condition compare, then its nested IfOp.
    assert [type(n) for n in if_op.else_body] == [TileBinOp, IfOp]
    elif_cmp, elif_op = if_op.else_body
    assert elif_op.condition is elif_cmp.result
    assert [type(n) for n in elif_op.then_body] == [TileBinOp]  # tmp2 = acc + 10
    assert elif_op.else_body == []  # no trailing `else`


def test_for_loop_excludes_purely_local_names_from_loop_carried():
    builder = make_builder(accumulate_loop_with_local, (0,), {"BLOCK_K": 4}, num_threads=4)
    nodes = builder.build()

    for_op = nodes[0]
    # Only one loop-carried value (acc) -- tmp stays purely local to the body
    # and never shows up in iter_args/result_values.
    assert len(for_op.iter_args) == 1
    assert len(for_op.result_values) == 1
    assert for_op.iter_args[0].name == "%acc"


def test_for_loop_slice_resolves_dynamic_offset_with_static_extent():
    A_ptr = torch.randn(128, 128, dtype=torch.float32)
    builder = make_builder(dynamic_slice_loop, (A_ptr,), {"BLOCK_K": 16}, num_threads=16)
    nodes = builder.build()

    for_op = nodes[0]
    assert [type(n) for n in for_op.body] == [TileSliceViewOp]
    slice_op = for_op.body[0]

    # First axis: plain compile-time slice (0:16), unaffected by this change.
    # Second axis: offset is the induction variable itself (a Value, not an
    # int), but the extent (k+BLOCK_K - k == BLOCK_K) still resolves to a
    # static int, since TileType.shape must be compile-time-known.
    assert slice_op.offsets == [0, for_op.induction_var]
    assert slice_op.slice_shape == [16, 16]
    assert slice_op.result.type.shape == (16, 16)


def test_matmul_blocked_nested_loops_carry_only_acc_through_k():
    A = torch.randn(4, 8, dtype=torch.float32)
    B = torch.randn(8, 4, dtype=torch.float32)
    C = torch.zeros(4, 4, dtype=torch.float32)
    constexpr_values = {
        "M": 4, "N": 4, "K": 8,
        "BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 2, "BLOCK_SIZE_K": 4,
    }
    builder = make_builder(matmul_blocked, (A, B, C), constexpr_values, num_threads=2 * 2)
    nodes = builder.build()

    # Triple-nested for (m -> n -> k), each visited exactly once.
    assert [type(n) for n in nodes] == [ForOp]
    m_for = nodes[0]
    assert [type(n) for n in m_for.body] == [ForOp]
    n_for = m_for.body[0]

    # Neither m nor n carries anything across iterations: acc is created
    # fresh (via ocml.zeros) inside every n-iteration, not threaded through
    # from a previous one -- so result_values/iter_args are both empty.
    assert m_for.iter_args == [] and m_for.result_values == []
    assert n_for.iter_args == [] and n_for.result_values == []

    assert [type(n) for n in n_for.body] == [ZerosOp, ForOp, TileSliceViewOp, TileStoreOp]
    zeros_op, k_for, c_slice_op, store_op = n_for.body

    # acc is loop-carried only for the k-loop: it enters as the ZerosOp
    # result and leaves as whatever the body's last TileBinOp produced.
    assert k_for.iter_args == [zeros_op.result]
    assert [type(n) for n in k_for.body] == [TileSliceViewOp, TileLoadOp, TileSliceViewOp, TileLoadOp, DotOp, TileBinOp]
    acc_binop = k_for.body[-1]
    assert k_for.yielded == [acc_binop.result]
    assert len(k_for.result_values) == 1

    # The dynamic slice offsets (m, n, k) all resolve to the respective
    # loop's induction variable, not a constant.
    a_slice_op, b_slice_op = k_for.body[0], k_for.body[2]
    assert a_slice_op.offsets == [m_for.induction_var, k_for.induction_var]
    assert b_slice_op.offsets == [k_for.induction_var, n_for.induction_var]
    assert c_slice_op.offsets == [m_for.induction_var, n_for.induction_var]

    # The final store writes the k-loop's carried result, not the ZerosOp.
    assert store_op.value is k_for.result_values[0]


if __name__ == "__main__":
    test_slice_then_load_builds_expected_ir()
    test_binop_resolves_named_operands()
    test_for_loop_builds_forop_with_correct_iter_args_and_results()
    test_for_loop_excludes_purely_local_names_from_loop_carried()
    test_for_loop_slice_resolves_dynamic_offset_with_static_extent()
    test_matmul_blocked_nested_loops_carry_only_acc_through_k()
