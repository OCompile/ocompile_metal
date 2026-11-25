# mini_triton/msl_lowering.py
"""
General IR -> MSL lowering, generalized out of sandbox/spike_matmul_blocked.py's
MatmulLowering. Ports one op (and one kernel from the coverage target --
vector_add, scale_kernel, reduce_kernel, vector_sum_kernel, matmul_blocked,
in that order) at a time, each verified on real Metal hardware before the
next is added. Deliberately starts with no visit_* methods and none of
MatmulLowering's thread-position-decoding machinery (store_target_id,
flatten_index) -- that's tangled up with a known ZerosOp conflation bug
(see memory/project notes) and needs its own fix before it belongs here,
not a straight port.
"""
import math

from mini_triton.compiler import infer_threads_per_threadgroup
from mini_triton.ir import (
    Value, ProgramIdOp, NumProgramsOp, MakeRangeOp, AddPtrOp, DotOp, TileBinOp, TileLoadOp, TileStoreOp, TileSliceViewOp, ReduceOp,
    ZerosOp, ForOp, UnaryOp, IfOp, ExpandDimsOp, BroadcastOp,
)
from mini_triton.ir import walk_ops, build_producer_map
from mini_triton.runtime_msl import MSL_BASE_HEADER, MSL_REDUCTION_HEADER
from mini_triton.signature import ArgSpec

from contextlib import contextmanager


AXIS_SUFFIX = {0: "x", 1: "y", 2: "z"}


class MSLLowering:
    def __init__(self, arg_names: list[str], constexpr_values: dict | None = None, ir_nodes: list | None = None):
        self.env: dict[str, str] = {f"%{n}": n for n in arg_names}
        self.lines: list[str] = []
        self.declared: set[str] = set()
        self.constexpr_values = constexpr_values or {}
        self.uses_reduction = False
        self.reduce_result_ids: set = set()
        self.store_target_id = None
        self._store_target_value = None
        self._flatten_shapes: list[tuple[int, int]] = []
        self.producers: dict = {}
        self.dot_operand_ids: set = set()
        self.shared_tile_decls: list[str] = []
        self.deferred: dict = {}
        self.loop_carried_names: set[str] = set()
        if ir_nodes is not None:
            self.producers = build_producer_map(ir_nodes)
            for node in walk_ops(ir_nodes):
                if isinstance(node, ForOp):
                    self.loop_carried_names.update(a.name.lstrip("%") for a in node.iter_args)
                if isinstance(node, TileStoreOp):
                    self.store_target_id = id(node.ptr)
                    self._store_target_value = node.ptr
                elif isinstance(node, DotOp):
                    # Known ahead of visiting -- visit_TileLoadOp needs to
                    # know whether ITS OWN result will later feed a DotOp
                    # before it decides how to lower the load (cooperative
                    # shared-memory fill vs. the old private-per-thread
                    # copy), which a single forward pass can't tell it.
                    self.dot_operand_ids.add(id(node.lhs))
                    self.dot_operand_ids.add(id(node.rhs))
            if self._store_target_value is not None and len(self._store_target_value.type.shape) == 2:
                # Prime local_row/local_col from the store target's own shape
                # alone -- not from whether a DotOp happens to exist (that was
                # the #31-tier bug: a kernel with a 2D sliced store target but
                # no DotOp, e.g. softmax, would never get primed and crash in
                # flatten_index below), and not from HOW the store pointer was
                # built (TileSliceViewOp vs. an AddPtrOp chain -- gating on
                # isinstance(producer, TileSliceViewOp) here was itself a real
                # bug: a kernel storing through an AddPtrOp chain with a DotOp
                # feeding the same (BM,BN) shape would have its first
                # flatten_index call come from visit_DotOp instead, trapping
                # local_row/local_col's declaration inside the k-loop's own
                # nested block -- undeclared-identifier by the time
                # visit_TileStoreOp reuses the memoized names after the loop
                # closes). This runs at the top level, before any loop body is
                # visited, so the declaration is always in scope regardless of
                # where in the kernel the store target textually sits, or how
                # its pointer was constructed.
                self.flatten_index(self._store_target_value.type.shape)

    @contextmanager
    def _nested_block(self):
        outer_lines, outer_declared = self.lines, self.declared      # <- runs on entry
        self.lines, self.declared = [], set(self.declared)           # <- runs on entry
        try:
            yield                                                      # <- pauses here; "with" body runs
        finally:
            inner_lines = self.lines                                  # <- runs on exit
            self.lines, self.declared = outer_lines, outer_declared    # <- runs on exit
            self.lines.extend(f"    {line}" for line in inner_lines)   # <- runs on exit

    def flatten_index(self, shape):
        """Decodes this thread's (row, col) position within a 2D output
        tile from thread_index_in_threadgroup. Memoized -- only the first
        call (triggered by the store-target pre-scan in __init__) actually
        emits the declaration; later calls (from visit_DotOp, and from
        visit_TileSliceViewOp for the store address) just return the same
        two names. Each distinct shape gets its own uniquely-named pair,
        declared once and reused -- two targets sharing a shape collapse
        onto the same names; different shapes each get their own."""
        if shape in self._flatten_shapes:
            idx = self._flatten_shapes.index(shape)
            return f"local_row_{idx}", f"local_col_{idx}"
        idx = len(self._flatten_shapes)
        self._flatten_shapes.append(shape)
        _, cols = shape
        row_name, col_name = f"local_row_{idx}", f"local_col_{idx}"
        self.lines.append(f"uint {row_name} = thread_index_in_threadgroup / {cols};")
        self.lines.append(f"uint {col_name} = thread_index_in_threadgroup % {cols};")
        return row_name, col_name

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
            
        return self.env.get(v.name, v.name.lstrip("%"))

    def element_at(self, value: Value, target_shape: tuple, 
        loop_vars: list[str]) -> str:
        """Expression for one element of `value` read as if broadcast up to
        target_shape, at loop_vars (one name per target axis)."""
        if value.type.tile_kind != "array":
            return self.lookup(value)
        indices = self._broadcast_indices(value, target_shape, loop_vars)
        if value.name in self.deferred:
            return self.deferred[value.name](indices)
        return self.lookup(value) + "".join(f"[{i}]" for i in indices)
    
    def _can_defer(self, *operands: Value) -> bool:
        for v in operands:
            if v.is_constexpr or v.name in self.deferred:
                continue
            if self.env.get(v.name, v.name.lstrip("%")) in self.loop_carried_names:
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
        element = self.deferred.pop(v.name)
        self._emit_array(self.env.get(v.name, v.name.lstrip("%")), v, element)
    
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
        return "\n    ".join(self.lines)

    # -------------------------------------------------------------------
    # visit_*: ported one op/one coverage-target kernel at a time -- see
    # this module's docstring. vector_add/scale_kernel need the first six;
    # reduce_kernel adds ReduceOp.
    # -------------------------------------------------------------------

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
        # of self.dot_operand_ids) -- every thread must finish reading the
        # current k-chunk here before the next iteration's fill overwrites
        # the same shared arrays.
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
            self.lines.append(f"int {dst} = thread_index_in_threadgroup + ({op.start});")
        else:
            self.deferred[op.result.name] = lambda idx: f"({idx[0]} + {op.start})"
    
    def visit_ExpandDimsOp(self, op: ExpandDimsOp):
        # Free -- inserting a size-1 axis doesn't change what expression to
        # evaluate, only its logical shape (consumed later by whatever
        # broadcasts it against another operand).
        if op.source.name in self.deferred:
            # The inserted axis has stride 0, so element_at hands this
            # result's recipe exactly the source's own indices.
            self.define(op.result)
            self.deferred[op.result.name] = self.deferred[op.source.name]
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
        with the final result's own shape via _broadcast_subscript indexes
        each one correctly regardless of which hop it came from."""
        offsets = []
        val = ptr_value
        while True:
            producer = self.producers.get(id(val))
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
            self.deferred[op.result.name] = lambda idx: (
                f"({self.element_at(op.lhs, shape, idx)} {op.op} {self.element_at(op.rhs, shape, idx)})"
            )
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

    def _broadcast_subscript(self, value: Value, target_shape: tuple, loop_vars: list[str]) -> str:
        """_broadcast_indices joined into a subscript string, e.g. "[i0][i1]"."""
        return "".join(f"[{i}]" for i in self._broadcast_indices(value, target_shape, loop_vars))

    def _broadcast_indices(self, value: Value, target_shape: tuple, loop_vars: list[str]) -> list[str]:
        """Per-axis index list (e.g. ["i0", "i1"]) for reading `value`
        as if broadcast up to target_shape, indexed by loop_vars (one name
        per target axis). Shared by visit_TileBinOp (where value's shape
        is already guaranteed to equal target_shape -- see
        _align_binop_operands -- so this only ever needs to skip phantom
        axes, never stretch), visit_BroadcastOp (where value may be
        smaller-shaped and genuinely need stretching), and
        visit_TileLoadOp's AddPtrOp-chain addressing (same rule again, for
        offset arrays that were never pre-broadcast to the load's shape).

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
        at rank 2 (matching this file's existing 1D/2D convention) --
        per-axis indexing itself is _broadcast_subscript, shared with
        visit_TileBinOp/visit_TileLoadOp."""
        dst = self.define(op.result)
        dtype = op.result.type.msl_dtype
        target_shape = op.target_shape
        if len(target_shape) > 2:
            raise NotImplementedError(
                f"visit_BroadcastOp only handles up to 2D target shapes, got {target_shape}"
            )

        if self._can_defer(op.source):
            self.deferred[op.result.name] = lambda idx: self.element_at(op.source, target_shape, idx)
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
            # there's no single symbolic pointer to add an index*stride onto
            # -- each hop's own offsets array already holds real per-element
            # values (computed by ordinary TileBinOp/BroadcastOp earlier),
            # so the address is just the base plus each one read at this
            # same element, broadcast-subscripted exactly like any other
            # array operand. No automatic bounds-check exists for this path
            # (unlike the TileSliceViewOp case below) -- there's no slice
            # shape to derive one from, so an out-of-bounds read/write here
            # is a real risk unless the kernel supplies its own mask=.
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
        producer = self.producers.get(id(ptr_value))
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
            # (bounds, existing), and an explicit kernel-supplied mask= (new).
            # Neither, either, or both may apply to a given load.
            terms = []
            if bounds is not None:
                terms.append(
                    " && ".join(f"({off} + {i}) < {extent}" for (off, extent), i in zip(bounds, index_names))
                )
            mask_expr = mask_at(index_names)
            if mask_expr is not None:
                terms.append(mask_expr)
            return " && ".join(terms) if terms else None

        if len(shape) == 2 and id(op.result) in self.dot_operand_ids:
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

            num_threads = infer_threads_per_threadgroup(self.constexpr_values)
            total = shape[0] * shape[1]
            cond = guard(["r", "c"])
            access = access_at(["r", "c"])
            assign = access if cond is None else f"({cond}) ? {access} : {other_expr}"
            self.lines.append(f"for (int lin = thread_index_in_threadgroup; lin < {total}; lin += {num_threads}) {{")
            self.lines.append(f"    int r = lin / {shape[1]};")
            self.lines.append(f"    int c = lin % {shape[1]};")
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

        self.uses_reduction = True
        self.reduce_result_ids.add(id(op.result))
        fn = {"sum": "mt_block_sum", "max": "mt_block_max"}[op.kind]
        block_size = infer_threads_per_threadgroup(self.constexpr_values)
        num_simd_groups = (block_size + 31) // 32

        self.assign(
            dst, "float",
            f"{fn}({val}, thread_index_in_threadgroup, simd_lane, simd_group, shared_sums, {num_simd_groups})",
        )

    def visit_ZerosOp(self, op: ZerosOp):
        # Flattening: each thread owns exactly one scalar of the logical
        # tile under the M4 flatten mapping, regardless of this ZerosOp's
        # declared shape -- a (1,), (BLOCK_N,), or (BLOCK_M, BLOCK_N) zeros
        # all lower to the same single zero-initialized register. (A 2D
        # output-tile accumulator whose *consumers* need local_row/local_col
        # decoding -- matmul_blocked's DotOp -- is a separate concern, not
        # ported here yet; see this module's docstring.)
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
        cond = self.lookup(op.condition)
        self.lines.append(f"if ({cond}) {{")
        outer_lines, self.lines = self.lines, []
        self.visit(op.then_body)
        then_lines, self.lines = self.lines, outer_lines
        self.lines.extend(f"    {line}" for line in then_lines)
        self.lines.append("}")

        if op.else_body:
            self.lines.append("else {")
            outer_lines, self.lines = self.lines, []
            self.visit(op.else_body)
            else_lines, self.lines = self.lines, outer_lines
            self.lines.extend(f"    {line}" for line in else_lines)
            self.lines.append("}")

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
            # Unchanged from before this method gained the AddPtrOp-chain
            # branch below.
            ptr = self.lookup(op.ptr)
            val = self.lookup(op.value)
            store_stmt = f"*({ptr}) = {val};"
            if op.mask is not None:
                mask_expr = self.lookup(op.mask)
                store_stmt = f"if ({mask_expr}) {{ {store_stmt} }}"
            if id(op.value) in self.reduce_result_ids:
                self.lines.append(f"if (thread_index_in_threadgroup == 0) {{ {store_stmt} }}")
            else:
                self.lines.append(store_stmt)
            return

        # op.ptr is an AddPtrOp chain (e.g.
        # c_ptrs = C_ptr + offs_m[:,None]*stride_cm + offs_n[None,:]*stride_cn)
        # -- deferred, never resolved to a single address (visit_AddPtrOp's
        # array case is free, same as ExpandDimsOp/TileSliceViewOp defer
        # their own real work). Under the flatten model a store is always
        # exactly "this one thread's single element," never a loop over
        # the whole tile -- resolve via flatten_index's
        # (local_row, local_col) instead of a real (i0, i1) loop, reusing
        # the exact same address/mask-subscripting machinery
        # visit_TileLoadOp uses, just called once instead of in a loop.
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
    constexpr_values: dict,
    kernel_name: str,
) -> str:
    visitor = MSLLowering([spec.name for spec in arg_specs], constexpr_values, ir_nodes)
    body = visitor.visit(ir_nodes)

    args = [f"{spec.msl_decl} {spec.name} [[buffer({spec.index})]]" for spec in arg_specs]
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    args.append("uint3 threadgroups_per_grid [[threadgroups_per_grid]]")
    args.append("uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]")
    if visitor.uses_reduction:
        args.append("uint simd_lane [[thread_index_in_simdgroup]]")
        args.append("uint simd_group [[simdgroup_index_in_threadgroup]]")
    sig = ",\n        ".join(args)

    header = MSL_REDUCTION_HEADER if visitor.uses_reduction else MSL_BASE_HEADER
    shared_decl = "    threadgroup float shared_sums[32];\n" if visitor.uses_reduction else ""
    shared_decl += "".join(f"    {decl}\n" for decl in visitor.shared_tile_decls)

    return f"""{header}

    kernel void {kernel_name}(
        {sig}
    ) {{
    {shared_decl}{body}
    }}
    """
