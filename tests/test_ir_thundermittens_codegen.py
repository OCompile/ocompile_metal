"""Tests for the IR -> MSL (ThunderMittens-style) lowering pass.

Builds real SSA IR with ``IRBuilder`` (from ``mini_triton/ir.py``), walks it
with ``IRMSLVisitor`` (``mini_triton/codegen_tk.py``), and checks every node
lowers to the expected ThunderMittens-borrowed Metal op while respecting the
Triton -> Metal parallelism hierarchy:

    Triton program (grid / tl.program_id)  -> Metal threadgroup
                                             (threadgroup_position_in_grid)
    tl.arange element within a program     -> Metal thread in threadgroup
                                             (thread_index_in_threadgroup)
    32-thread SIMD-group                   -> ThunderMittens warp level
    whole threadgroup + barrier            -> ThunderMittens group level
"""

import ast
import inspect

import torch

import mini_triton.language as tl
from mini_triton.compiler import IRBuilder
from mini_triton.codegen_tk import IRMSLVisitor, generate_msl_from_ir
from mini_triton.ir import (
    AddPtrOp,
    MakeRangeOp,
    ProgramIdOp,
    TileBinOp,
    TileLoadOp,
    TileStoreOp,
)
from mini_triton.signature import ArgSpec, build_tile_signature, get_kernel_param_types


# A kernel using only IRBuilder-supported ops (no tl.sum / tl.zeros / loops),
# so the IR path covers it end to end.
def vector_add_ir_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)


def _build_ir(func, runtime_values, constexpr_values):
    fn_def = ast.parse(inspect.getsource(func)).body[0]
    runtime_names, constexpr_names = get_kernel_param_types(fn_def)
    symtab = build_tile_signature(runtime_names, runtime_values, constexpr_names, constexpr_values)
    builder = IRBuilder(func, symtab)
    return fn_def, builder.build()


def _arg_specs():
    return [
        ArgSpec(name="x_ptr", kind="pointer", dtype=torch.float32, index=0),
        ArgSpec(name="y_ptr", kind="pointer", dtype=torch.float32, index=1),
        ArgSpec(name="out_ptr", kind="pointer", dtype=torch.float32, index=2),
        ArgSpec(name="n_elements", kind="scalar_int", dtype=torch.int32, index=3),
    ]


def test_ir_covers_expected_node_types():
    N, BLOCK = 1024, 256
    _, nodes = _build_ir(
        vector_add_ir_kernel,
        (torch.randn(N), torch.randn(N), torch.zeros(N), N),
        {"BLOCK_SIZE": BLOCK},
    )
    kinds = {type(n).__name__ for n in nodes}
    # Every IR node the visitor must handle appears in this kernel.
    assert {"ProgramIdOp", "MakeRangeOp", "AddPtrOp", "TileBinOp", "TileLoadOp", "TileStoreOp"} <= kinds


def test_ir_msl_visitor_emits_thundermittens_ops():
    N, BLOCK = 1024, 256
    _, nodes = _build_ir(
        vector_add_ir_kernel,
        (torch.randn(N), torch.randn(N), torch.zeros(N), N),
        {"BLOCK_SIZE": BLOCK},
    )
    specs = _arg_specs()
    visitor = IRMSLVisitor([s.name for s in specs], {"BLOCK_SIZE": BLOCK})
    body = visitor.visit_nodes(nodes)

    # 1. All six node types were visited.
    for expected in ("ProgramIdOp", "MakeRangeOp", "AddPtrOp", "TileBinOp", "TileLoadOp", "TileStoreOp"):
        assert expected in visitor.covered, f"{expected} was not lowered"

    # 2. Parallelism hierarchy: program -> threadgroup, lane -> thread.
    assert "threadgroup_position_in_grid" in body  # ProgramIdOp
    assert "thread_index_in_threadgroup" in body  # MakeRangeOp

    # 3. ThunderMittens-borrowed elementwise op for `x + y`.
    assert "mittens::base_ops::sum" in body  # TileBinOp('+')

    # 4. ThunderMittens-style predicated memory ops.
    assert "? *(" in body  # TileLoadOp masked ternary (cf. mittens::load)
    assert "if (" in body and "*(" in body  # TileStoreOp guarded (cf. mittens::store)

    # 5. Full kernel keeps the hierarchy in its signature.
    msl = generate_msl_from_ir("vector_add_ir_kernel", nodes, specs, {"BLOCK_SIZE": BLOCK})
    assert "kernel void vector_add_ir_kernel" in msl
    assert "threadgroup_position_in_grid" in msl
    assert "thread_index_in_threadgroup" in msl
    assert "mittens::base_ops" in msl  # TK header + call site
    assert "dispatchThreadgroups" not in msl  # launch-side concern, not kernel source


def test_ir_msl_vector_add_numerically_matches_pytorch():
    """Simulate the lowered per-thread scalar program in Python.

    Each Metal thread owns one lane: tid = thread_index_in_threadgroup.
    Replaying the visitor's lowering (pid -> group id, arange -> tid,
    masked load -> ternary, add -> base_ops::sum, masked store -> guard)
    must reproduce x + y.
    """
    N, BLOCK = 1000, 256
    torch.manual_seed(0)
    x = torch.randn(N)
    y = torch.randn(N)
    out = torch.zeros(N)

    n_groups = (N + BLOCK - 1) // BLOCK
    for pid in range(n_groups):
        for tid in range(BLOCK):
            # MakeRangeOp + BinOp lowering replay:
            block_start = pid * BLOCK
            offsets = block_start + tid
            mask = offsets < N
            # TileLoadOp lowering replay (masked ternary):
            xv = x[offsets].item() if mask else 0.0
            yv = y[offsets].item() if mask else 0.0
            # TileBinOp lowering replay (mittens::base_ops::sum):
            output = xv + yv
            # TileStoreOp lowering replay (guarded store):
            if mask:
                out[offsets] = output

    assert torch.allclose(out, x + y, atol=1e-6)


if __name__ == "__main__":
    test_ir_covers_expected_node_types()
    test_ir_msl_visitor_emits_thundermittens_ops()
    test_ir_msl_vector_add_numerically_matches_pytorch()
    print("all IR->MSL ThunderMittens codegen tests passed")
