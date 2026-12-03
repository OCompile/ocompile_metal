# ocompile_metal/msl_lowering.py
"""
IR -> MSL lowering. MSLLowering visits the IR built by compiler.IRBuilder and
emits a Metal kernel body under the flatten mapping (one output element per
thread); generate_msl wraps that body in the kernel signature and header.
"""
import math

from ocompile_metal.ir import (
    Value, ProgramIdOp, NumProgramsOp, MakeRangeOp, AddPtrOp, DotOp, TileBinOp, TileLoadOp, TileStoreOp, TileSliceViewOp, ReduceOp,
    ZerosOp, ForOp, UnaryOp, IfOp, ExpandDimsOp, BroadcastOp,
)
from ocompile_metal.ir import walk_ops, build_producer_map
from ocompile_metal.runtime_msl import MSL_BASE_HEADER, MSL_REDUCTION_HEADER
from ocompile_metal.signature import ArgSpec

from contextlib import contextmanager
from dataclasses import dataclass


AXIS_SUFFIX = {0: "x", 1: "y", 2: "z"}

# What a reduction over each tile dtype accumulates in, which is the dtype of
# the threadgroup buffer it accumulates through (mt_block_reduce deduces its
# Acc from that buffer). float16 accumulates in float32 and casts back on
# output -- accumulating a whole block of halves in half loses precision the
# caller never asked to lose, the same reasoning Triton applies. Everything
# else accumulates in its own type, which is what makes an int32 reduction
# exact rather than rounding through float32 (GitHub issue #60).
#
# Membership is also the support check: Metal's __is_valid_simdgroup_type
# rejects long and bool, so simd_sum/simd_max genuinely have no overload for
# them -- any dtype absent here raises in visit_ReduceOp.
REDUCE_ACC_DTYPE = {
    "float32": "float",
    "float16": "float",
    "int32": "int",
}


def shared_sums_name(acc_dtype: str) -> str:
    """The threadgroup reduction buffer for one accumulator type. Named per
    type because a kernel may reduce two dtypes and each needs its own
    buffer -- threadgroup memory is declared once, outside any loop."""
    return f"shared_sums_{acc_dtype}"


# Placeholder line reserved in a scope's line list the moment a value is
# deferred, so _materialize can write the fallback array back at THAT point
# instead of wherever the first consumer happens to sit -- which may be a
# deeper scope (a loop body), leaving the array declared inside braces a
# later use sits outside of. Located by value, not by a stored index, since
# other materializations may splice into the same list in between. Any slot
# still unfilled when the body is rendered is dropped (see MSLLowering.visit).
DEFER_SLOT_PREFIX = "// deferred-slot:"


@dataclass
class DeferredValue:
    """An index -> expression recipe for a value whose array was never
    materialized, plus where it was deferred: the scope's line list, the
    placeholder line reserved in it, and that scope's `declared` set."""
    element: object      # callable: list[str] (index names) -> str (expression)
    lines: list
    slot: str
    declared: set


@dataclass(frozen=True)
class KernelAnalysis:
    """Whole-kernel facts gathered once before lowering; never changes during it."""
    producers: dict
    dot_operand_ids: frozenset
    store_target: Value | None
    loop_carried_names: frozenset[str]
    tile_size: int | None  # threads the flatten mapping needs, derived from the IR


def analyze_kernel(ir_nodes: list) -> KernelAnalysis:
    dot_operand_ids = set()
    loop_carried_names = set()
    store_target = None
    reduce_sizes = set()
    for node in walk_ops(ir_nodes):
        if isinstance(node, ForOp):
            loop_carried_names.update(a.name.lstrip("%") for a in node.iter_args)
        elif isinstance(node, TileStoreOp):
            if store_target is not None:
                raise NotImplementedError(
                    "MSLLowering supports one tl.store per kernel; found a second store "
                    f"to {node.ptr.name} after {store_target.name}"
                )
            store_target = node.ptr
        elif isinstance(node, DotOp):
            # visit_TileLoadOp must know whether its result feeds a DotOp
            # before lowering the load, which a single forward pass can't tell it.
            dot_operand_ids.update((id(node.lhs), id(node.rhs)))
        elif isinstance(node, ReduceOp):
            reduce_sizes.add(math.prod(node.source.type.shape))
    if len(reduce_sizes) > 1:
        raise NotImplementedError(f"reductions over different sizes: {sorted(reduce_sizes)}")
    if reduce_sizes:
        tile_size = reduce_sizes.pop()
    elif store_target is not None and store_target.type.shape:
        tile_size = math.prod(store_target.type.shape)
    else:
        tile_size = None
    return KernelAnalysis(
        producers=build_producer_map(ir_nodes),
        dot_operand_ids=frozenset(dot_operand_ids),
        store_target=store_target,
        loop_carried_names=frozenset(loop_carried_names),
        tile_size=tile_size,
    )


class FlattenMapping:
    """One output element per thread: thread i owns element (i // cols, i % cols)
    of a 2D tile."""

    def __init__(self, num_threads: int, analysis: KernelAnalysis):
        if analysis.tile_size is not None and analysis.tile_size != num_threads:
            raise ValueError(
                f"{num_threads} threads, but the kernel's tile has {analysis.tile_size} "
                f"elements; the flatten mapping needs exactly one element per thread"
            )
        self.num_threads = num_threads
        store_target = analysis.store_target
        self._tile_shapes: list[tuple[int, int]] = []
        self.prologue: list[str] = []
        if store_target is not None and len(store_target.type.shape) == 2:
            # Declared before any loop body is visited, so the names are in
            # scope wherever the store sits.
            _, _, self.prologue = self.tile_position(store_target.type.shape)

    def tile_position(self, shape: tuple[int, int]) -> tuple[str, str, list[str]]:
        """This thread's (row, col) names in a 2D tile of `shape`, plus the
        declaration lines to emit the first time that shape is seen ([] after)."""
        if shape in self._tile_shapes:
            idx = self._tile_shapes.index(shape)
            return f"local_row_{idx}", f"local_col_{idx}", []
        idx = len(self._tile_shapes)
        self._tile_shapes.append(shape)
        _, cols = shape
        row, col = f"local_row_{idx}", f"local_col_{idx}"
        return row, col, [
            f"uint {row} = thread_index_in_threadgroup / {cols};",
            f"uint {col} = thread_index_in_threadgroup % {cols};",
        ]

    def range_element(self, start: int) -> str:
        """This thread's element of a range whose length equals num_threads."""
        return f"thread_index_in_threadgroup + ({start})"

    def cooperative_loop(self, shape: tuple[int, int]) -> list[str]:
        """Opening lines of a loop where the whole threadgroup covers every
        (r, c) of a 2D tile, each thread taking every num_threads-th element.
        The caller writes the body and the closing brace."""
        rows, cols = shape
        return [
            f"for (int lin = thread_index_in_threadgroup; lin < {rows * cols}; lin += {self.num_threads}) {{",
            f"    int r = lin / {cols};",
            f"    int c = lin % {cols};",
        ]

    leader_condition = "thread_index_in_threadgroup == 0"


class MSLLowering:
    def __init__(self, arg_names: list[str], num_threads: int, ir_nodes: list):
        self.analysis = analyze_kernel(ir_nodes)
        self.mapping = FlattenMapping(num_threads, self.analysis)
        self.env: dict[str, str] = {f"%{n}": n for n in arg_names}
        self.lines: list[str] = list(self.mapping.prologue)
        self.declared: set[str] = set()
        self.reduce_result_ids: set = set()
        self.reduce_acc_dtypes: set[str] = set()
        self.shared_tile_decls: list[str] = []
        self.deferred: dict[str, DeferredValue] = {}
        self._defer_slots = 0
        # Every line list currently open, outermost first. A deferred value
        # can only be materialized back into a scope still on this stack --
        # once a nested block exits, its list is detached (its contents were
        # copied into the parent), so splicing into it would write nowhere.
        self._open_scopes: list[list] = [self.lines]

    @contextmanager
    def _nested_block(self):
        outer_lines, outer_declared = self.lines, self.declared      # <- runs on entry
        self.lines, self.declared = [], set(self.declared)           # <- runs on entry
        self._open_scopes.append(self.lines)                         # <- runs on entry
        try:
            yield                                                      # <- pauses here; "with" body runs
        finally:
            inner_lines = self.lines                                  # <- runs on exit
            self._open_scopes.pop()                                   # <- runs on exit
            self.lines, self.declared = outer_lines, outer_declared    # <- runs on exit
            self.lines.extend(f"    {line}" for line in inner_lines)   # <- runs on exit

    def flatten_index(self, shape):
        row, col, decls = self.mapping.tile_position(shape)
        self.lines.extend(decls)
        return row, col

    def define(self, v: Value) -> str:
        """Registers v's MSL variable name (the first time it's produced)
        and returns it, so later lookup() calls for the same Value resolve
        to the same name."""
        name = v.name.lstrip("%")
        self.env[v.name] = name
        return name

    def lookup(self, v: Value) -> str:
        """Resolves a Value already defined elsewhere to its MSL name --
        a constexpr renders as a literal, anything else as its variable name."""
        if v.is_constexpr:
            if isinstance(v.constant_val, bool):
                return "true" if v.constant_val else "false"
            # Python's str() on an infinite float gives "inf"/"-inf", not
            # valid MSL -- Metal (like C/C++) only provides the INFINITY
            # macro; negative infinity is just -INFINITY, not a literal of
            # its own.
            if isinstance(v.constant_val, float) and math.isinf(v.constant_val):
                return "-INFINITY" if v.constant_val < 0 else "INFINITY"
            return str(v.constant_val)
        if v.name in self.deferred:
            self._materialize(v)
        return self._msl_name(v)

    def _msl_name(self, v: Value) -> str:
        return self.env.get(v.name, v.name.lstrip("%"))

    def element_at(self, value: Value, target_shape: tuple,
        loop_vars: list[str]) -> str:
        """Expression for one element of `value` read as if broadcast up to
        target_shape, at loop_vars (one name per target axis)."""
        if value.type.tile_kind != "array":
            return self.lookup(value)
        indices = self._broadcast_indices(value, target_shape, loop_vars)
        if value.name in self.deferred:
            return self.deferred[value.name].element(indices)
        return self.lookup(value) + "".join(f"[{i}]" for i in indices)

    def _defer(self, v: Value, element) -> None:
        """Records an index -> expression recipe for v instead of emitting its
        array, reserving a placeholder line here so a later _materialize --
        which may run from a deeper scope -- writes the fallback array back at
        this point. Every operand the recipe reads is already declared above
        this line (ops are visited in program order, and _can_defer refuses
        anything loop-carried), so the defer site is always a legal place for
        the declaration; the first consumer's position is not."""
        slot = f"{DEFER_SLOT_PREFIX}{self._defer_slots}"
        self._defer_slots += 1
        self.lines.append(slot)
        self.deferred[v.name] = DeferredValue(
            element=element, lines=self.lines, slot=slot, declared=self.declared,
        )


    def _can_defer(self, *operands: Value) -> bool:
        for v in operands:
            if v.is_constexpr or v.name in self.deferred:
                continue
            if self._msl_name(v) in self.analysis.loop_carried_names:
                return False
        return True

    def _emit_array(self, name: str, value: Value, element) -> None:
        """Declares `name` over value's real (non-stride-0) axes and fills it
        from element(own-axis index names)."""
        real_dims = [d for d, s in zip(value.type.shape, value.type.strides) if s != 0]
        loop_vars = [f"i{a}" for a in range(len(real_dims))]
        loops = " ".join(f"for (int {v} = 0; {v} < {n}; {v}++)" for v, n in zip(loop_vars, real_dims))
        subs = "".join(f"[{v}]" for v in loop_vars)
        self.lines.append(f"{value.type.msl_dtype} {name}{''.join(f'[{d}]' for d in real_dims)};")
        self.declared.add(name)
        self.lines.append(f"{loops} {name}{subs} = {element(loop_vars)};")

    def _materialize(self, v: Value) -> None:
        """Fallback for a consumer that needs a deferred value as a real
        array. The array is emitted into a scratch buffer and then spliced
        over the placeholder line reserved at the defer site, NOT appended
        here: this can run from inside a loop body (visit_DotOp,
        visit_UnaryOp and visit_ReduceOp all lookup() their operands
        directly), and a declaration left in that body is out of scope for
        any use after the loop -- GitHub issue #48."""
        record = self.deferred.pop(v.name)
        name = self._msl_name(v)
        if not any(scope is record.lines for scope in self._open_scopes):
            # The defer site's scope has already closed, so its list is
            # detached from the body being built and there's nowhere legal to
            # put the declaration: the value was deferred inside a block and
            # is only now, outside it, being read as a whole array.
            raise NotImplementedError(
                f"{name} was deferred inside a block that has since closed, and is "
                f"first used as a materialized array outside it -- there's no scope "
                f"its declaration could live in. Use it only within that block, or "
                f"build it outside the block instead."
            )
        # The emitted lines belong to the defer site's scope, so they're
        # written against that scope's `declared` set, not this one's.
        outer_lines, outer_declared = self.lines, self.declared
        self.lines, self.declared = [], record.declared
        try:
            self._emit_array(name, v, record.element)
            emitted = self.lines
        finally:
            self.lines, self.declared = outer_lines, outer_declared
        at = record.lines.index(record.slot)
        record.lines[at:at + 1] = emitted
        # Declared above the current scope, so it's visible here too --
        # without this, assign() would redeclare the name further down.
        self.declared.add(name)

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
                raise NotImplementedError(f"MSLLowering has no lowering for {type(node).__name__}")
            handler(node)
        # Deferral working as intended is the common case, so most reserved
        # slots are never filled; they leave no trace in the generated MSL.
        # lstrip() because a nested block's flush indents its lines.
        return "\n    ".join(
            line for line in self.lines if not line.lstrip().startswith(DEFER_SLOT_PREFIX)
        )

    def visit_DotOp(self, op: DotOp):
        dst = self.define(op.result)
        lhs, rhs = self.lookup(op.lhs), self.lookup(op.rhs)
        dtype = op.result.type.msl_dtype
        K = op.lhs.type.shape[1]
        local_row, local_col =  self.flatten_index(op.result.type.shape)
        self.assign(dst, dtype, "0.0f")
        self.lines.append(f"for (int kk = 0; kk < {K}; kk++) {dst} += {lhs}[{local_row}][kk] * {rhs}[kk][{local_col}];")
        # lhs/rhs came from the cooperative shared-memory fill in
        # visit_TileLoadOp (any DotOp operand always does, by construction
        # of self.analysis.dot_operand_ids) -- every thread must finish
        # reading the current k-chunk here before the next iteration's fill
        # overwrites the same shared arrays.
        self.lines.append("threadgroup_barrier(mem_flags::mem_threadgroup);")

    
    def visit_ProgramIdOp(self, op: ProgramIdOp):
        dst = self.define(op.result)
        axis = AXIS_SUFFIX[op.axis]
        self.lines.append(f"int {dst} = threadgroup_position_in_grid.{axis};")

    def visit_NumProgramsOp(self, op: NumProgramsOp):
        dst = self.define(op.result)
        axis = AXIS_SUFFIX[op.axis]
        self.lines.append(f"int {dst} = threadgroups_per_grid.{axis};")

    def visit_MakeRangeOp(self, op: MakeRangeOp):
        dst = self.define(op.result)
        if op.result.type.tile_kind == "scalar":
            self.lines.append(f"int {dst} = {self.mapping.range_element(op.start)};")
        else:
            self._defer(op.result, lambda idx: f"({idx[0]} + {op.start})")
    
    def visit_ExpandDimsOp(self, op: ExpandDimsOp):
        # Free -- inserting a size-1 axis doesn't change what expression to
        # evaluate, only its logical shape (consumed later by whatever
        # broadcasts it against another operand).
        if op.source.name in self.deferred:
            # The inserted axis has stride 0, so element_at hands this
            # result's recipe exactly the source's own indices.
            self.define(op.result)
            # Same recipe as the source, but its own slot at this point: the
            # source's slot may already be filled, and this result's array (if
            # it ever gets materialized) is a separate declaration under its
            # own name.
            self._defer(op.result, self.deferred[op.source.name].element)
            return
        self.env[op.result.name] = self.lookup(op.source)

    def visit_AddPtrOp(self, op: AddPtrOp):
        if op.offsets.type.tile_kind == "array":
            # Deferred, like ExpandDimsOp/TileSliceViewOp: a register-array
            # offsets value (e.g. offs_m[:,None]*stride_am) means there's no
            # single address this op could represent -- the real address
            # depends on which element is being read, which only the
            # eventual TileLoadOp/TileStoreOp knows (see
            # _trace_addptr_chain, which walks back through exactly this
            # case). Nothing is registered in self.env on purpose: the only
            # legitimate way to consume this result is by tracing through
            # it, never by looking it up as a plain pointer expression --
            # aliasing it to op.ptr's own name here would silently drop the
            # offset and produce a plausible-looking but wrong address.
            return
        dst = self.define(op.result)
        base = self.lookup(op.ptr)
        off = self.lookup(op.offsets)
        # `auto` inherits the exact pointer type -- including const-ness --
        # from the base expression, so this stays correct through any number
        # of AddPtrOp hops without tracking mutability as separate metadata.
        self.lines.append(f"auto {dst} = {base} + ({off});")

    def _trace_addptr_chain(self, ptr_value: Value) -> tuple[Value, list[Value]]:
        """Walks ptr_value backward through consecutive array-offsets
        AddPtrOp producers (visit_AddPtrOp leaves these un-lowered -- see
        above), collecting each hop's offsets operand. Stops at the first
        producer that ISN'T an array-offsets AddPtrOp -- a plain kernel
        argument (no producer at all), an already-lowered scalar-offset
        AddPtrOp, or a TileSliceViewOp -- since every one of those lowers
        eagerly and is always safely self.lookup()-able. Returns
        (root_value, offsets) with offsets in root-to-leaf order (the
        order they were textually added in the kernel), so pairing them
        with the final result's own shape via element_at indexes
        each one correctly regardless of which hop it came from."""
        offsets = []
        val = ptr_value
        while True:
            producer = self.analysis.producers.get(id(val))
            if isinstance(producer, AddPtrOp) and producer.offsets.type.tile_kind == "array":
                offsets.append(producer.offsets)
                val = producer.ptr
            else:
                break
        offsets.reverse()
        return val, offsets

    def visit_TileBinOp(self, op: TileBinOp):
        dst = self.define(op.result)
        dtype = op.result.type.msl_dtype

        if op.result.type.tile_kind != "array":
            lhs = self.lookup(op.lhs)
            rhs = self.lookup(op.rhs)
            self.assign(dst, dtype, f"({lhs} {op.op} {rhs})")
            return

        # Array case -- only reachable once make_binop/make_compare's
        # _align_binop_operands has run, so both operands are already the
        # same shape as the result. 1D/2D only for now (matching
        # visit_TileLoadOp's own cap); anything else raises rather than
        # emitting wrong indexing silently.
        shape = op.result.type.shape
        if len(shape) > 2 or op.lhs.type.shape != shape or op.rhs.type.shape != shape:
            raise NotImplementedError(
                f"visit_TileBinOp only handles 1D/2D array results with both operands "
                f"already broadcast to that shape, got result shape {shape}, "
                f"lhs shape {op.lhs.type.shape}, rhs shape {op.rhs.type.shape}"
            )
        if self._can_defer(op.lhs, op.rhs):
            self._defer(op.result, lambda idx: (
                f"({self.element_at(op.lhs, shape, idx)} {op.op} {self.element_at(op.rhs, shape, idx)})"
            ))
            return
        dims = "".join(f"[{d}]" for d in shape)
        self.lines.append(f"{dtype} {dst}{dims};")
        self.declared.add(dst)
        if len(shape) == 1:
            n = shape[0]
            loop_vars = ["i0"]
            lhs = self.element_at(op.lhs, shape, loop_vars)
            rhs = self.element_at(op.rhs, shape, loop_vars)
            self.lines.append(f"for (int i0 = 0; i0 < {n}; i0++) {dst}[i0] = {lhs} {op.op} {rhs};")
        else:
            n0, n1 = shape
            loop_vars = ["i0", "i1"]
            lhs = self.element_at(op.lhs, shape, loop_vars)
            rhs = self.element_at(op.rhs, shape, loop_vars)
            self.lines.append(
                f"for (int i0 = 0; i0 < {n0}; i0++) for (int i1 = 0; i1 < {n1}; i1++) "
                f"{dst}[i0][i1] = {lhs} {op.op} {rhs};"
            )

    def _broadcast_indices(self, value: Value, target_shape: tuple, loop_vars: list[str]) -> list[str]:
        """Per-axis index list (e.g. ["i0", "i1"]) for reading `value`
        as if broadcast up to target_shape, indexed by loop_vars (one name
        per target axis). Used by element_at.

        A tile_kind != "array" value isn't a real indexable C array at all
        regardless of what its own `shape` says (that's pure bookkeeping,
        see TileType.tile_kind's docstring in ir.py) -- read as a bare
        expression, no subscript. A real tile_kind="array" value is
        left-padded numpy-style against target_shape; each of its own
        axes either already matches the corresponding (padded) target
        axis -- indexed with that axis's real loop variable --, is size 1
        and being stretched -- indexed with a literal 0 --, or has stride
        0 -- an ExpandDimsOp-inserted axis never physically materialized
        (see make_expand_dims in compiler.py), so the bracket for it is
        omitted entirely rather than emitted as `[0]`, which would wrongly
        assume a real, if trivial, dimension exists."""
        if value.type.tile_kind != "array":
            return []
        shape = value.type.shape
        strides = value.type.strides
        pad = len(target_shape) - len(shape)
        idx = []
        for axis, size in enumerate(shape):
            target_axis = axis + pad
            if strides[axis] == 0:
                continue
            if size == target_shape[target_axis]:
                idx.append(loop_vars[target_axis])
            elif size == 1:
                idx.append("0")
            else:
                raise NotImplementedError(
                    f"{value.name} axis {axis} (size {size}) doesn't broadcast "
                    f"against target axis {target_axis} (size {target_shape[target_axis]})"
                )
        return idx

    def visit_BroadcastOp(self, op: BroadcastOp):
        """Numpy-style broadcast of op.source up to op.target_shape, capped
        at rank 2 (matching this file's 1D/2D convention). Deferred as a
        recipe unless _can_defer refuses; per-axis indexing is element_at."""
        dst = self.define(op.result)
        dtype = op.result.type.msl_dtype
        target_shape = op.target_shape
        if len(target_shape) > 2:
            raise NotImplementedError(
                f"visit_BroadcastOp only handles up to 2D target shapes, got {target_shape}"
            )

        if self._can_defer(op.source):
            self._defer(op.result, lambda idx: self.element_at(op.source, target_shape, idx))
            return

        dims = "".join(f"[{d}]" for d in target_shape)
        self.lines.append(f"{dtype} {dst}{dims};")
        self.declared.add(dst)

        if len(target_shape) == 1:
            n0 = target_shape[0]
            src =  self.element_at(op.source, target_shape, ["i0"])
            self.lines.append(f"for (int i0 = 0; i0 < {n0}; i0++) {dst}[i0] = {src};")
        else:
            n0, n1 = target_shape
            src = self.element_at(op.source, target_shape, ["i0", "i1"])
            self.lines.append(
                f"for (int i0 = 0; i0 < {n0}; i0++) for (int i1 = 0; i1 < {n1}; i1++) "
                f"{dst}[i0][i1] = {src};"
            )

    def visit_UnaryOp(self, op: UnaryOp):
        dst = self.define(op.result)
        operand = self.lookup(op.operand)
        dtype = op.result.type.msl_dtype
        fn = {"exp": "exp"}[op.kind]
        self.assign(dst, dtype, f"{fn}({operand})")

    def _resolve_pointer_addressing(self, ptr_value: Value, shape: tuple):
        """Returns (address_at, bounds), shared by visit_TileLoadOp (which
        calls address_at in a real (i0,i1) loop) and visit_TileStoreOp's
        AddPtrOp-chain case (which calls it once, at flatten_index's
        (local_row,local_col), since a store is always exactly one
        thread's one element under the flatten model). address_at(index_names)
        returns the bare ADDRESS expression for the element at those
        indices (no dereference -- callers wrap it in *(...) themselves,
        whether reading or writing); bounds, if not None, are the
        (offset_expr, extent) pairs an auto-derived bounds-check guard
        combines.

        Two addressing strategies, chosen by how ptr_value was built:"""
        root, offset_chain = self._trace_addptr_chain(ptr_value)
        if offset_chain:
            # Deferred pointer-arithmetic addressing (e.g.
            # a_ptrs = A_ptr + offs_m[:,None]*stride_am + offs_k[None,:]*stride_ak):
            # there's no single symbolic pointer to add an index*stride onto,
            # so the address is the base plus each hop's offset read at this
            # element via element_at. No automatic bounds-check exists for
            # this path (unlike the TileSliceViewOp case below) -- there's no
            # slice shape to derive one from, so an out-of-bounds read/write
            # here is a real risk unless the kernel supplies its own mask=.
            base_expr = self.lookup(root)

            def address_at(index_names):
                terms = [base_expr]
                for off_val in offset_chain:
                    terms.append(self.element_at(off_val, shape, index_names))
                return " + ".join(terms)

            return address_at, None

        # Existing slice-based addressing: ptr_value is a single symbolic
        # pointer (from visit_TileSliceViewOp), strides on ITS OWN type
        # describe how to walk within it.
        ptr = self.lookup(ptr_value)
        strides = ptr_value.type.strides

        # If ptr_value is a slice of a tensor with a known full shape,
        # bounds-check each element automatically against that shape -- no
        # mask=/other= needed from the kernel author for this case. Only
        # looks one hop back (the slice's own producer), not the full
        # trace_to_root chain -- sufficient for a direct A_ptr[...]-style
        # slice, not for a slice-of-a-slice.
        producer = self.analysis.producers.get(id(ptr_value))
        bounds = None
        if isinstance(producer, TileSliceViewOp):
            base_shape = producer.source.type.shape
            bounds = [
                (str(off) if isinstance(off, int) else self.lookup(off), extent)
                for off, extent in zip(producer.offsets, base_shape)
            ]

        def address_at(index_names):
            offset_expr = " + ".join(f"{idx}*{stride}" for idx, stride in zip(index_names, strides))
            return f"{ptr} + {offset_expr}"

        return address_at, bounds

    def visit_TileLoadOp(self, op: TileLoadOp):
        dst = self.define(op.result)
        dtype = op.result.type.msl_dtype

        if op.result.type.tile_kind == "scalar":
            ptr = self.lookup(op.ptr)
            if op.mask is None:
                self.assign(dst, dtype, f"*({ptr})")
            else:
                mask_expr = self.lookup(op.mask)
                other_expr = self.lookup(op.other) if op.other is not None else "0.0f"
                self.assign(dst, dtype, f"({mask_expr} ? (*({ptr})) : {other_expr})")
            return
        shape = op.result.type.shape
        dims = "".join(f"[{d}]" for d in shape)
        other_expr = self.lookup(op.other) if op.other is not None else "0.0f"

        address_at, bounds = self._resolve_pointer_addressing(op.ptr, shape)

        def access_at(index_names):
            return f"*({address_at(index_names)})"

        def mask_at(index_names):
            # op.mask is itself an array-shaped boolean value (e.g. mask_a
            # from offs_m[:,None] < M & ...) -- read it per-element the same
            # way an AddPtrOp hop's offsets array is read, via element_at,
            # rather than a plain self.lookup() (which would only be correct
            # for a genuinely scalar mask).
            if op.mask is None:
                return None
            return self.element_at(op.mask, shape, index_names)

        def guard(index_names):
            # Two independent sources of a per-element condition, combined
            # when both are present: the auto-derived slice bounds-check
            # (bounds) and an explicit kernel-supplied mask=. Neither,
            # either, or both may apply to a given load.
            terms = []
            if bounds is not None:
                terms.append(
                    " && ".join(f"({off} + {i}) < {extent}" for (off, extent), i in zip(bounds, index_names))
                )
            mask_expr = mask_at(index_names)
            if mask_expr is not None:
                terms.append(mask_expr)
            return " && ".join(terms) if terms else None

        if len(shape) == 2 and id(op.result) in self.analysis.dot_operand_ids:
            # Cooperative fill: the whole threadgroup fills ONE shared copy
            # of this tile together (a grid-stride loop over
            # thread_index_in_threadgroup, each thread writing a handful of
            # elements), instead of every thread redundantly copying the
            # entire tile into its own private memory. Declaration is
            # hoisted into generate_msl's shared_decl -- threadgroup storage
            # can't be redeclared inside the k-loop every iteration the way
            # a private array could be.
            shared_name = f"shared_{dst}"
            self.shared_tile_decls.append(f"threadgroup {dtype} {shared_name}{dims};")
            self.env[op.result.name] = shared_name  # visit_DotOp's lookup() resolves here transparently

            cond = guard(["r", "c"])
            access = access_at(["r", "c"])
            assign = access if cond is None else f"({cond}) ? {access} : {other_expr}"
            self.lines.extend(self.mapping.cooperative_loop(shape))
            self.lines.append(f"    {shared_name}[r][c] = {assign};")
            self.lines.append("}")
            self.lines.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
            return

        self.lines.append(f"{dtype} {dst}{dims};")
        self.declared.add(dst)

        if len(shape) == 1:
            cond = guard(["i0"])
            access = access_at(["i0"])
            assign = access if cond is None else f"({cond}) ? {access} : {other_expr}"
            self.lines.append(f"for (int i0 = 0; i0 < {shape[0]}; i0++) {dst}[i0] = {assign};")
        elif len(shape) == 2:
            cond = guard(["i0", "i1"])
            access = access_at(["i0", "i1"])
            assign = access if cond is None else f"({cond}) ? {access} : {other_expr}"
            self.lines.append(
                f"for (int i0 = 0; i0 < {shape[0]}; i0++) for (int i1 = 0; i1 < {shape[1]}; i1++) "
                f"{dst}[i0][i1] = {assign};"
            )
        else:
            raise NotImplementedError(f"visit_TileLoadOp only handles 1D/2D under Variant A, got {shape}")


    def visit_ReduceOp(self, op: ReduceOp):
        dst = self.define(op.result)
        val = self.lookup(op.source)

        dtype = op.result.type.dtype
        if dtype not in REDUCE_ACC_DTYPE:
            # Metal's __is_valid_simdgroup_type rejects long and bool, so
            # simd_sum/simd_max have no overload for them -- emitting the call
            # anyway would surface as an unreadable template error from the
            # Metal compiler. Reducing through float (what this did for every
            # dtype before) is not an option: it silently returned the wrong
            # integer past 2^24 (issue #60).
            raise NotImplementedError(
                f"tl.{op.kind} over a {dtype} tile isn't supported: Metal's simdgroup "
                f"reduction intrinsics only accept {', '.join(sorted(REDUCE_ACC_DTYPE))}. "
                f"Cast the tile before reducing."
            )
        msl_dtype = op.result.type.msl_dtype
        acc_dtype = REDUCE_ACC_DTYPE[dtype]

        self.reduce_result_ids.add(id(op.result))
        # Which threadgroup buffer this reduction accumulates through, and so
        # (by template deduction on mt_block_reduce's Acc) what it accumulates
        # in. generate_msl declares one per accumulator type actually used.
        self.reduce_acc_dtypes.add(acc_dtype)
        shared = shared_sums_name(acc_dtype)
        fn = {"sum": "mt_block_sum", "max": "mt_block_max"}[op.kind]
        block_size = self.mapping.num_threads
        num_simd_groups = (block_size + 31) // 32

        self.assign(
            dst, msl_dtype,
            f"{fn}({val}, thread_index_in_threadgroup, simd_lane, simd_group, {shared}, {num_simd_groups})",
        )

    def visit_ZerosOp(self, op: ZerosOp):
        # Flattening: each thread owns exactly one scalar of the logical
        # tile under the M4 flatten mapping, regardless of this ZerosOp's
        # declared shape -- a (1,), (BLOCK_N,), or (BLOCK_M, BLOCK_N) zeros
        # all lower to the same single zero-initialized register.
        dst = self.define(op.result)
        dtype = op.result.type.msl_dtype
        self.assign(dst, dtype, "0.0f")

    def visit_ForOp(self, op: ForOp):
        idx = self.define(op.induction_var)
        entry_names = []
        for iter_arg in op.iter_args:
            name = self.lookup(iter_arg)
            if iter_arg.name in self.env:
                self.declared.add(name)  # mark pre-declared so the body reassigns, not redeclares
            else:
                # Never defined by any op -- IRBuilder.visit_For promotes a
                # loop-carried variable that started as a bare literal (e.g.
                # `acc = 0`) to a real, non-constexpr SSA Value before
                # visiting the body (see compiler.py), but that Value still
                # has no backing declaration anywhere, since nothing ever
                # called define() on it. Declare and initialize it here,
                # right before the loop, using the literal constant_val that
                # promotion deliberately preserved.
                init_expr = "true" if isinstance(iter_arg.constant_val, bool) else str(iter_arg.constant_val)
                self.assign(name, iter_arg.type.msl_dtype, init_expr)
            entry_names.append(name)

        start, stop, step = self.lookup(op.start), self.lookup(op.stop), self.lookup(op.step)
        self.lines.append(f"for (int {idx} = {start}; {idx} < {stop}; {idx} += {step}) {{")
        with self._nested_block():
            self.visit(op.body)
            for entry_name, yielded in zip(entry_names, op.yielded):
                yielded_expr = self.lookup(yielded)
                if yielded_expr != entry_name:
                    self.lines.append(f"{entry_name} = {yielded_expr};")

        self.lines.append("}")

        for entry_name, result_val in zip(entry_names, op.result_values):
            self.env[result_val.name] = entry_name
    
    def visit_IfOp(self, op: IfOp):
        # _nested_block rather than swapping self.lines by hand, so each
        # branch is registered as an open scope (what _materialize checks
        # before splicing a deferred array back into a defer site). It also
        # scopes `declared` per branch, which is safe here: IRBuilder's
        # _find_reassigned_names already rejects a v1 if whose branch
        # reassigns an outer-scope name, so nothing has to escape a branch.
        cond = self.lookup(op.condition)
        self.lines.append(f"if ({cond}) {{")
        with self._nested_block():
            self.visit(op.then_body)
        self.lines.append("}")

        if op.else_body:
            self.lines.append("else {")
            with self._nested_block():
                self.visit(op.else_body)
            self.lines.append("}")

    def visit_TileSliceViewOp(self, op: TileSliceViewOp):
        dst = self.define(op.result)
        base = self.lookup(op.source)
        strides = op.result.type.strides   # same per-axis strides as the base buffer
        is_store_target = op.result is self.analysis.store_target

        terms = []
        axis = 0
        for offset, stride in zip(op.offsets, strides):
            if stride == 0:
                continue  # a newaxis dim (visit_Subscript's `None`-index case) -- contributes nothing to the address
            offset_expr = str(offset) if isinstance(offset, int) else self.lookup(offset)
            if is_store_target:
                local_row, local_col = self.flatten_index(tuple(op.slice_shape))
                extra = local_row if axis == 0 else local_col
                offset_expr = f"{offset_expr} + {extra}"
            terms.append(f"({offset_expr}) * {stride}" if stride != 1 else f"({offset_expr})")
            axis += 1
        offset_expr = " + ".join(terms) if terms else "0"
        # auto inherits the base pointer's exact type (including const-ness),
        # same reasoning as visit_AddPtrOp -- this is just AddPtrOp's single-
        # offset model generalized to however many axes this slice spans.
        self.lines.append(f"auto {dst} = {base} + ({offset_expr});")

    def visit_TileStoreOp(self, op: TileStoreOp):
        _, offset_chain = self._trace_addptr_chain(op.ptr)
        if not offset_chain:
            # op.ptr is either a plain scalar pointer, or a
            # TileSliceViewOp-derived address that ALREADY resolved to
            # this thread's single element via its own is_store_target
            # injection (see visit_TileSliceViewOp) -- either way,
            # self.lookup(op.ptr) is already a complete, correct address.
            ptr = self.lookup(op.ptr)
            val = self.lookup(op.value)
            store_stmt = f"*({ptr}) = {val};"
            if op.mask is not None:
                mask_expr = self.lookup(op.mask)
                store_stmt = f"if ({mask_expr}) {{ {store_stmt} }}"
            if id(op.value) in self.reduce_result_ids:
                self.lines.append(f"if ({self.mapping.leader_condition}) {{ {store_stmt} }}")
            else:
                self.lines.append(store_stmt)
            return

        # op.ptr is an AddPtrOp chain (e.g.
        # c_ptrs = C_ptr + offs_m[:,None]*stride_cm + offs_n[None,:]*stride_cn).
        # Under the flatten model a store is exactly this thread's one
        # element, so resolve the address and mask once at flatten_index's
        # (local_row, local_col) instead of looping over the tile.
        shape = op.ptr.type.shape
        if len(shape) != 2:
            raise NotImplementedError(
                f"visit_TileStoreOp's AddPtrOp-chain path only handles 2D targets, got {shape}"
            )
        local_row, local_col = self.flatten_index(shape)
        address_at, _ = self._resolve_pointer_addressing(op.ptr, shape)
        val = self.lookup(op.value)
        store_stmt = f"*({address_at([local_row, local_col])}) = {val};"
        if op.mask is not None:
            mask_expr = self.element_at(op.mask, shape, [local_row, local_col])
            store_stmt = f"if ({mask_expr}) {{ {store_stmt} }}"
        self.lines.append(store_stmt)


def generate_msl(
    ir_nodes: list,
    arg_specs: list[ArgSpec],
    num_threads: int,
    kernel_name: str,
) -> str:
    visitor = MSLLowering([spec.name for spec in arg_specs], num_threads, ir_nodes)
    body = visitor.visit(ir_nodes)

    args = [f"{spec.msl_decl} {spec.name} [[buffer({spec.index})]]" for spec in arg_specs]
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    args.append("uint3 threadgroups_per_grid [[threadgroups_per_grid]]")
    args.append("uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]")
    if visitor.reduce_result_ids:
        args.append("uint simd_lane [[thread_index_in_simdgroup]]")
        args.append("uint simd_group [[simdgroup_index_in_threadgroup]]")
    sig = ",\n        ".join(args)

    header = MSL_REDUCTION_HEADER if visitor.reduce_result_ids else MSL_BASE_HEADER
    # One buffer per accumulator type the kernel's reductions actually use --
    # each one's type is what mt_block_reduce deduces its Acc from. 32 entries
    # covers the largest threadgroup the hardware allows (1024 threads / 32
    # lanes per simdgroup).
    shared_decl = "".join(
        f"    threadgroup {acc} {shared_sums_name(acc)}[32];\n"
        for acc in sorted(visitor.reduce_acc_dtypes)
    )
    shared_decl += "".join(f"    {decl}\n" for decl in visitor.shared_tile_decls)

    return f"""{header}

    kernel void {kernel_name}(
        {sig}
    ) {{
    {shared_decl}{body}
    }}
    """
