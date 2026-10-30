"""
sandbox/spike_matmul_blocked.py

Third spike, independent of Andreas's feature/ir-metal-builder: proves out
the blocked/tiled matmul under M4's flatten decision (see
project_m4_tile_mapping_decision in memory) -- one program per output
*tile* (grid = (M/BLOCK_SIZE_M, N/BLOCK_SIZE_N, 1)), with each thread in
the threadgroup decoding its own (local_row, local_col) position within
the tile via plain div/mod on thread_index_in_threadgroup, rather than
one program per output element (that's spike_matmul_naive.py's simpler
case, which never needs a tile-to-thread mapping at all).

New IR nodes this exercises that spike_matmul_naive.py didn't need:
ForOp (the k-loop, with acc as a loop-carried value), ZerosOp (acc's
initial value), TileSliceViewOp (A_ptr[m_start:m_start+BLOCK_SIZE_M,
k:k+BLOCK_SIZE_K]-style dynamic slicing), and DotOp (not yet lowered --
see the open Variant A/B design question in memory).

Kernel under test (correctness-only, block sizes assumed to divide
evenly -- no masks, no boundary handling, matching M5's scope):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_SIZE_M
    n_start = pid_n * BLOCK_SIZE_N
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        a_slice = A_ptr[m_start:m_start+BLOCK_SIZE_M, k:k+BLOCK_SIZE_K]
        a_tile = tl.load(a_slice)
        b_slice = B_ptr[k:k+BLOCK_SIZE_K, n_start:n_start+BLOCK_SIZE_N]
        b_tile = tl.load(b_slice)
        acc = acc + tl.dot(a_tile, b_tile)
    c_slice = C_ptr[m_start:m_start+BLOCK_SIZE_M, n_start:n_start+BLOCK_SIZE_N]
    tl.store(c_slice, acc)

run_spike() actually compiles and launches this on real Metal hardware
and checks the result against torch.matmul -- see the "Milestone" entry
in the Variant A/B design note in memory for what it took to get here
(a threadsPerThreadgroup bug in generate_objc_harness, a local_row/
local_col scoping bug, and signature.py's former const-pointer name
heuristic, now replaced by mark_writable_pointers() tracing the IR's
TileStoreOp back to its root argument).
"""
import ast
import inspect

import torch

import mini_triton.language as tl
from mini_triton.compiler import IRBuilder, generate_objc_harness, compile_kernel, infer_threads_per_threadgroup
from mini_triton.ir import (
    AddPtrOp,
    ProgramIdOp,
    MakeRangeOp,
    TileBinOp,
    TileLoadOp,
    TileStoreOp,
    TileSliceViewOp,
    ForOp,
    ZerosOp,
    Value,
)
from mini_triton.runtime_msl import MSL_BASE_HEADER, MSL_REDUCTION_HEADER
from mini_triton.signature import (
    get_kernel_param_types,
    build_signature,
    build_tile_signature,
    mark_writable_pointers,
)

AXIS_SUFFIX = {0: "x", 1: "y", 2: "z"}


def matmul_blocked(
    A_ptr, B_ptr, C_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_SIZE_M
    n_start = pid_n * BLOCK_SIZE_N
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        a_slice = A_ptr[m_start:m_start + BLOCK_SIZE_M, k:k + BLOCK_SIZE_K]
        a_tile = tl.load(a_slice)
        b_slice = B_ptr[k:k + BLOCK_SIZE_K, n_start:n_start + BLOCK_SIZE_N]
        b_tile = tl.load(b_slice)
        acc = acc + tl.dot(a_tile, b_tile)
    c_slice = C_ptr[m_start:m_start + BLOCK_SIZE_M, n_start:n_start + BLOCK_SIZE_N]
    tl.store(c_slice, acc)


def matmul_kernel(
    A, B, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Not yet buildable by IRBuilder -- kept here only as a documented
    reference for the real Triton kernel shape, not something this spike
    runs. Three concrete gaps, in order of what fails first:
      1. tl.cdiv doesn't exist in visit_Call -- range(0, tl.cdiv(...))
         raises NotImplementedError("Unhandled call: tl.cdiv") immediately.
      2. Even with tl.cdiv implemented, K is a runtime (non-constexpr)
         param here, but ForOp bounds must be constexpr -- _eval_const_int
         would raise on it as a loop bound.
      3. offs_m[:, None] (newaxis on an already-computed REGISTER value,
         not a pointer slice) wouldn't raise at all -- visit_Subscript's
         newaxis branch appends to extents/strides but NOT offsets,
         silently producing a TileSliceViewOp with mismatched offsets
         vs shape/strides length. TileSliceViewOp/make_slice only model
         memory-address slicing; [:, None]-style broadcast reshaping is a
         different operation this IR has no separate representation for.
      4. tl.load(..., other=0.0): visit_Call's "tl.load" branch only ever
         extracts `mask`, never `other` -- silently dropped, even though
         TileLoadOp's dataclass has an (unused) `other` field.
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    m_start = pid_m * BLOCK_SIZE_M
    n_start = pid_n * BLOCK_SIZE_N

    offs_m = m_start + tl.arange(0, BLOCK_SIZE_M)
    offs_n = n_start + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = k * BLOCK_SIZE_K
        offs_k_cur = k_start + offs_k

        a_ptrs = A + offs_m[:, None] * stride_am + offs_k_cur[None, :] * stride_ak
        b_ptrs = B + offs_k_cur[:, None] * stride_bk + offs_n[None, :] * stride_bn

        a_mask = (offs_m[:, None] < M) & (offs_k_cur[None, :] < K)
        b_mask = (offs_k_cur[:, None] < K) & (offs_n[None, :] < N)

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc += tl.dot(a, b)

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class MatmulLowering:
    """Same shape as Andreas's IRMSLVisitor (type(node)-dispatched, one
    MSL statement per node) but independently written, in sandbox/, and
    scoped to exactly the ops this kernel needs. DotOp isn't lowered yet --
    see the Variant A/B design note in memory before adding visit_DotOp."""

    def __init__(self, arg_names: list[str], ir_nodes: list | None = None, constexpr_values: dict | None = None):
        self.env: dict[str, str] = {f"%{n}": n for n in arg_names}
        self.lines: list[str] = []
        self.constexpr_values = constexpr_values or {}
        self.declared: set[str] = set()
        self.uses_reduction = False
        self._flatten_shape = None
        self.store_target_id = None
        if ir_nodes is not None:
            for node in ir_nodes:
                if isinstance(node, TileStoreOp):
                    self.store_target_id = id(node.ptr)
                elif isinstance(node, ZerosOp) and self._flatten_shape is None:
                    # Declare local_row/local_col at the top level, before any
                    # loop, so they're still in scope after the loop closes --
                    # c_slice's address (outside the k-loop) needs them too.
                    self.flatten_index(node.result.type.shape)

    def flatten_index(self, shape):
        if self._flatten_shape == None:
            self._flatten_shape = shape
            _, cols = shape
            self.lines.append(f"uint local_row = thread_index_in_threadgroup / {cols};")
            self.lines.append(f"uint local_col = thread_index_in_threadgroup % {cols};")
        return "local_row", "local_col"
        
    def lookup(self, v: Value) -> str:
        if v.is_constexpr:
            return "true" if isinstance(v.constant_val, bool) else str(v.constant_val)
        return self.env.get(v.name, v.name.lstrip("%"))

    def define(self, v: Value) -> str:
        name = v.name.lstrip("%")
        self.env[v.name] = name
        return name

    def assign(self, dst: str, dtype: str, expr: str):
        """Declares dst on first use, reassigns on every later one -- needed
        so a ForOp's loop-carried variable gets mutated in place inside the
        loop body instead of being shadowed by a redeclaration each pass."""
        if dst in self.declared:
            self.lines.append(f"{dst} = {expr};")
        else:
            self.declared.add(dst)
            self.lines.append(f"{dtype} {dst} = {expr};")

    def visit(self, nodes: list) -> str:
        for node in nodes:
            handler = getattr(self, f"visit_{type(node).__name__}", None)
            if handler is None:
                raise NotImplementedError(f"MatmulLowering has no lowering for {type(node).__name__}")
            handler(node)
        return "\n    ".join(self.lines)

    def visit_ProgramIdOp(self, op: ProgramIdOp):
        dst = self.define(op.result)
        axis = AXIS_SUFFIX[op.axis]
        self.lines.append(f"int {dst} = threadgroup_position_in_grid.{axis};")

    def visit_MakeRangeOp(self, op: MakeRangeOp):
        dst = self.define(op.result)
        self.lines.append(f"int {dst} = thread_index_in_threadgroup + ({op.start});")

    def visit_AddPtrOp(self, op: AddPtrOp):
        dst = self.define(op.result)
        base = self.lookup(op.ptr)
        off = self.lookup(op.offsets)
        # `auto` inherits the exact pointer type -- including const-ness --
        # from the base expression, so this stays correct through any number
        # of AddPtrOp hops without tracking mutability as separate metadata.
        self.lines.append(f"auto {dst} = {base} + ({off});")
    
    def visit_DotOp(self, op: DotOp):
        dst = self.define(op.result)
        lhs, rhs = self.lookup(op.lhs), self.lookup(op.rhs)
        dtype = op.result.type.msl_dtype
        K = op.lhs.type.shape[1]
        local_row, local_col =  self.flatten_index(op.result.type.shape)
        self.assign(dst, dtype, "0.0f")
        self.lines.append(f"for (int kk = 0; kk < {K}; kk++) {dst} += {lhs}[{local_row}][kk] * {rhs}[kk][{local_col}];")


    def visit_ForOp(self, op: ForOp):
        idx = self.define(op.induction_var)
        entry_names = [self.lookup(v) for v in op.iter_args]
        for name in entry_names:
            self.declared.add(name)   # mark pre-declared so the body reassigns, not redeclares

        start, stop, step = self.lookup(op.start), self.lookup(op.stop), self.lookup(op.step)
        self.lines.append(f"for (int {idx} = {start}; {idx} < {stop}; {idx} += {step}) {{")
        outer_lines, self.lines = self.lines, []

        self.visit(op.body)

        for entry_name, yielded in zip(entry_names, op.yielded):
            yielded_expr = self.lookup(yielded)
            if yielded_expr != entry_name:
                self.lines.append(f"{entry_name} = {yielded_expr};")

        inner_lines, self.lines = self.lines, outer_lines
        self.lines.extend(f"    {line}" for line in inner_lines)
        self.lines.append("}")

        for entry_name, result_val in zip(entry_names, op.result_values):
            self.env[result_val.name] = entry_name

    def visit_ReduceOp(self, op: ReduceOp):
        dst = self.define(op.result)
        val = self.lookup(op.source)

        self.uses_reduction = True
        fn = {"sum": "mt_block_sum", "max": "mt_block_max"}[op.kind]
        block_size = infer_threads_per_threadgroup(self.constexpr_values)
        num_simd_groups = (block_size + 31) // 32

        self.assign(
            dst, "float",
            f"{fn}({val}, thread_index_in_threadgroup, simd_lane, simd_group, shared_sums, {num_simd_groups})",
        )

    def visit_TileBinOp(self, op: TileBinOp):
        dst = self.define(op.result)
        lhs = self.lookup(op.lhs)
        rhs = self.lookup(op.rhs)
        dtype = op.result.type.msl_dtype
        self.assign(dst, dtype, f"({lhs} {op.op} {rhs})")

    def visit_TileLoadOp(self, op: TileLoadOp):
        dst = self.define(op.result)
        ptr = self.lookup(op.ptr)
        dtype = op.result.type.msl_dtype
        if op.result.type.tile_kind == "scalar":
            if op.mask is None:
                self.assign(dst, dtype, f"*({ptr})")
            else:
                mask_expr = self.lookup(op.mask)
                other_expr = self.lookup(op.other) if op.other is not None else "0.0f"
                self.assign(dst, dtype, f"({mask_expr} ? (*({ptr})) : {other_expr})")
            return
        if op.mask is not None:
            raise NotImplementedError("masked array loads aren't supported yet")
        shape = op.result.type.shape
        strides = op.ptr.type.strides
        dims = "".join(f"[{d}]" for d in shape)
        self.lines.append(f"{dtype} {dst}{dims};")
        self.declared.add(dst)
        if len(shape) == 1:
            self.lines.append(f"for (int i0 = 0; i0 < {shape[0]}; i0++) {dst}[i0] = *({ptr} + i0*{strides[0]});")
        elif len(shape) == 2:
            self.lines.append(f"for (int i0 = 0; i0 < {shape[0]}; i0++) for (int i1 = 0; i1 < {shape[1]}; i1++) "
                           f"{dst}[i0][i1] = *({ptr} + i0*{strides[0]} + i1*{strides[1]});")
        else:
            raise NotImplementedError(f"visit_TileLoadOp only handles 1D/2D under Variant A, got {shape}")

    
    def visit_TileStoreOp(self, op: TileStoreOp):
        ptr = self.lookup(op.ptr)
        val = self.lookup(op.value)
        store_stmt = f"*({ptr}) = {val};"
        if op.mask is not None:
            mask_expr = self.lookup(op.mask)
            store_stmt = f"if ({mask_expr}) {{ {store_stmt} }}"
        if self.uses_reduction:
            self.lines.append(f"if (thread_index_in_threadgroup == 0) {{ {store_stmt} }}")
        else:
            self.lines.append(store_stmt)

    def visit_TileSliceViewOp(self, op: TileSliceViewOp):
        dst = self.define(op.result)
        base = self.lookup(op.source)
        strides = op.result.type.strides   # same per-axis strides as the base buffer
        is_store_target = self.store_target_id is not None and id(op.result) == self.store_target_id

        terms = []
        axis = 0
        for offset, stride in zip(op.offsets, strides):
            if stride == 0:
                continue  # a newaxis dim (visit_Subscript's `None`-index case) -- contributes nothing to the address
            offset_expr = str(offset) if isinstance(offset, int) else self.lookup(offset)
            if is_store_target:
                local_row, local_col = self.flatten_index(self._flatten_shape) # already memoized from DotOp
                extra = local_row if axis == 0 else local_col
                offset_expr = f"{offset_expr} + {extra}"
            terms.append(f"({offset_expr}) * {stride}" if stride != 1 else f"({offset_expr})")
            axis += 1
        offset_expr = " + ".join(terms) if terms else "0"
        # auto inherits the base pointer's exact type (including const-ness),
        # same reasoning as visit_AddPtrOp -- this is just AddPtrOp's single-
        # offset model generalized to however many axes this slice spans.
        self.lines.append(f"auto {dst} = {base} + ({offset_expr});")

    def visit_ZerosOp(self, op: ZerosOp):
        dst = self.define(op.result)
        dtype = op.result.type.msl_dtype
        # Flattening: each thread owns exactly one scalar of the logical
        # tile, so this never allocates an array -- op.result.type.shape is
        # pure IR-level bookkeeping, used elsewhere for offset/stride math.
        self.assign(dst, dtype, "0.0f")


def generate_msl_from_ir(ir_nodes, arg_specs, kernel_name: str, constexpr_values: dict) -> str:
    visitor = MatmulLowering([spec.name for spec in arg_specs], ir_nodes, constexpr_values)
    body = visitor.visit(ir_nodes)

    args = [f"{spec.msl_decl} {spec.name} [[buffer({spec.index})]]" for spec in arg_specs]
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    args.append("uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]")
    if visitor.uses_reduction:
        args.append("uint simd_lane [[thread_index_in_simdgroup]]")
        args.append("uint simd_group [[simdgroup_index_in_threadgroup]]")
    sig = ",\n        ".join(args)

    header = MSL_REDUCTION_HEADER if visitor.uses_reduction else MSL_BASE_HEADER
    shared_decl = "    threadgroup float shared_sums[32];\n" if visitor.uses_reduction else ""

    return f"""{header}

    kernel void {kernel_name}(
        {sig}
    ) {{
    {shared_decl}{body}
    }}
    """


def run_spike():
    M, N, K = 4, 4, 8
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 2, 2, 4

    A = torch.randn(M, K, dtype=torch.float32)
    B = torch.randn(K, N, dtype=torch.float32)
    C = torch.zeros(M, N, dtype=torch.float32)

    fn_def = ast.parse(inspect.getsource(matmul_blocked)).body[0]
    runtime_names, constexpr_names = get_kernel_param_types(fn_def)
    constexpr_values = {
        "M": M, "N": N, "K": K,
        "BLOCK_SIZE_M": BLOCK_SIZE_M, "BLOCK_SIZE_N": BLOCK_SIZE_N, "BLOCK_SIZE_K": BLOCK_SIZE_K,
    }
    runtime_values = (A, B, C)

    arg_specs = build_signature(runtime_names, runtime_values)
    initial_symbol_table = build_tile_signature(
        runtime_names, runtime_values, constexpr_names, constexpr_values
    )

    builder = IRBuilder(matmul_blocked, initial_symbol_table)
    ir_nodes = builder.build()
    mark_writable_pointers(arg_specs, ir_nodes)

    print("IR:")
    for n in ir_nodes:
        print(" ", n)

    msl_code = generate_msl_from_ir(ir_nodes, arg_specs, "matmul_blocked", constexpr_values)
    print("\nGenerated MSL:\n", msl_code)

    cpp_source = generate_objc_harness(msl_code, arg_specs, constexpr_values, kernel_name="matmul_blocked")
    module = compile_kernel(cpp_source, kernel_name="matmul_blocked")

    grid_m = M // BLOCK_SIZE_M
    grid_n = N // BLOCK_SIZE_N
    module.launch(A, B, C, grid_m, grid_n, 1)

    expected = A @ B
    print("\nout:     ", C)
    print("expected:", expected)
    assert torch.allclose(C, expected, atol=1e-4), "Mismatch between kernel output and torch.matmul"
    print("\nPASS: matmul_blocked (flattened blocked matmul, Variant A) matches torch.matmul.")


if __name__ == "__main__":
    run_spike()
