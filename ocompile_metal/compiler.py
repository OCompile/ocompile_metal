import ast
import hashlib
import inspect
import ocompile_metal.language as _language_module
from ocompile_metal.signature import ArgSpec
from torch.utils.cpp_extension import load_inline
from ocompile_metal.ir import (
    TileType, Value, IRNode,
    MakeRangeOp, AddPtrOp, ProgramIdOp, NumProgramsOp, TileSliceViewOp, TileLoadOp, TileBinOp, TileStoreOp,
    ReduceOp, UnaryOp, DotOp, ForOp, IfOp, ZerosOp, ExpandDimsOp, BroadcastOp
)

from ocompile_metal.ir import unify_shapes

class IRBuilder(ast.NodeVisitor):
    BINOP_MAP = {
        ast.Add: "+",
        ast.Sub: "-",
        ast.Mult: "*",
        ast.Div: "/",
        ast.Mod: "%",
        ast.BitAnd: "&",
        ast.BitOr: "|",
        ast.BitXor: "^",
        ast.LShift: "<<",
        ast.RShift: ">>",
    }

    COMPARE_MAP = {
        ast.Lt: "<",
        ast.LtE: "<=",
        ast.Gt: ">",
        ast.GtE: ">=",
        ast.Eq: "==",
    }

    def __init__(self, func, initial_symbol_table: dict[str, Value], num_threads: int):
        self.func = func
        self.num_threads = num_threads
        self.symbol_table = dict(initial_symbol_table)
        self.ir_nodes = []
        self._ssa_counter = 0

    # -------------------------------------------------------------------
    # Helpers: AST-extraction utilities, region/scoping plumbing, and the
    # make_* builders ("the one place that knows what a valid X looks
    # like" -- construction + validity checks, kept separate from the
    # visit_* dispatch/scoping layer below).
    # -------------------------------------------------------------------

    def build(self):
        tree = ast.parse(inspect.getsource(self.func))
        self.visit(tree)
        return self.ir_nodes

    def new_ssa_name(self, prefix: str = "%") -> str:
        name = f"{prefix}{self._ssa_counter}"
        self._ssa_counter += 1
        return name

    def _map_binop(self, op: ast.operator) -> str:
        op_type = type(op)
        if op_type in self.BINOP_MAP:
            return self.BINOP_MAP[op_type]
        raise NotImplementedError(f"Unsupported binary operator: {op_type.__name__}")

    def _resolve_kwarg(self, node: ast.Call, name: str) -> Value | None:
        for kw in node.keywords:
            if kw.arg == name:
                return self.visit(kw.value)
        return None

    def _eval_const_int(self, node: ast.expr) -> int:
        if isinstance(node, ast.Constant):
            return node.value
        val = self.visit(node)
        if not val.is_constexpr:
            raise NotImplementedError(f"Expected a constant, got {ast.dump(node)}")
        return val.constant_val

    def _extract_arg(self, node: ast.Call, pos: int, kw_name: str) -> ast.expr | None:
        if len(node.args) > pos:
            return node.args[pos]
        for kw in node.keywords:
            if kw.arg == kw_name:
                return kw.value
        return None

    def _build_region(self, stmts: list[ast.stmt]) -> list[IRNode]:
        """Visits a block of statements (a for-loop body, an if/else branch)
        against a fresh ir_nodes buffer, so its ops nest inside the region's
        owning op (ForOp/IfOp) instead of flattening into the surrounding
        scope, then restores the outer buffer. Doesn't touch symbol_table --
        callers bind/unbind whatever temporary names the region needs."""
        outer_ir_nodes = self.ir_nodes
        self.ir_nodes = []
        for stmt in stmts:
            self.visit(stmt)
        region_nodes = self.ir_nodes
        self.ir_nodes = outer_ir_nodes
        return region_nodes

    def _find_reassigned_names(self, body_stmts: list[ast.stmt]) -> list[str]:
        """Names reassigned inside a block of statements that were already
        live outside it -- for a for-loop body these are the loop-carried
        variables (e.g. `acc`); for an if-statement branch, any non-empty
        result here means a value-merging if (not supported yet, v1).
        Anything assigned but not already in scope is local to the block
        and isn't tracked here. A nested `if`/`elif` is skipped, not
        flattened into this scan -- its own branches get checked
        independently when visit_If runs on it (v1 ifs can't reassign
        outer-scope names at all, so there's nothing for them to leak).
        A nested `for`, by contrast, legitimately CAN reassign an
        outer-scope name via its own loop-carried results -- that's the
        entire mechanism ForOp exists for -- so it's recursed into, not
        skipped: whatever the inner loop threads outward has to count
        toward this (outer) loop's own carried names too."""
        assigned = []
        for stmt in body_stmts:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if not isinstance(target, ast.Name):
                        raise NotImplementedError(f"Unsupported assignment target: {ast.dump(target)}")
                    if target.id not in assigned:
                        assigned.append(target.id)
            elif isinstance(stmt, ast.AugAssign):
                if not isinstance(stmt.target, ast.Name):
                    raise NotImplementedError(f"Unsupported augassign target: {ast.dump(stmt.target)}")
                if stmt.target.id not in assigned:
                    assigned.append(stmt.target.id)
            elif isinstance(stmt, ast.If):
                continue
            elif isinstance(stmt, ast.For):
                for name in self._find_reassigned_names(stmt.body):
                    if name not in assigned:
                        assigned.append(name)
            elif isinstance(stmt, ast.Expr):
                continue  # a side-effecting call (e.g. tl.store) reassigns nothing
            else:
                raise NotImplementedError(
                    f"Unsupported statement in for-loop/if body for now: {type(stmt).__name__}"
                )
        return [name for name in assigned if name in self.symbol_table]

    def _match_dynamic_slice_extent(self, lower_node: ast.Name, upper_node: ast.expr | None) -> int:
        """A dynamic slice offset (e.g. a loop induction variable like `m`)
        still needs a compile-time-known extent, so the upper bound must
        literally be `<lower> + <constexpr width>` (the Triton matmul
        tutorial's `m : m+BLOCK_SIZE_M` shape) -- this pulls out and
        evaluates the constexpr side. Anything else raises, same discipline
        as the rest of this file's deliberately-narrow slicing support."""
        if upper_node is None or not (isinstance(upper_node, ast.BinOp) and isinstance(upper_node.op, ast.Add)):
            raise NotImplementedError(
                "A dynamic slice offset (e.g. a loop induction variable) requires an explicit "
                f"upper bound of the form `<offset> + <constexpr width>`, got {ast.dump(upper_node) if upper_node else None}"
            )
        left, right = upper_node.left, upper_node.right
        if isinstance(left, ast.Name) and left.id == lower_node.id:
            width_node = right
        elif isinstance(right, ast.Name) and right.id == lower_node.id:
            width_node = left
        else:
            raise NotImplementedError(
                f"Dynamic slice upper bound must add a constexpr width to the same lower-bound "
                f"name (got {ast.dump(upper_node)})"
            )
        return self._eval_const_int(width_node)

    def _match_constexpr_dtype(self, lhs: Value, rhs: Value) -> tuple[Value, Value]:
        """A bare literal (e.g. the `1` in `x + 1`) has no dtype of its own --
        visit_Constant just guesses int32/float32 from the Python type. If it's
        being combined with a real tile of a different dtype, let it adopt that
        tile's dtype instead of raising. Mismatches between two non-constexpr
        values are a real promotion question and still raise below."""
        if lhs.type.dtype == rhs.type.dtype:
            return lhs, rhs
        if lhs.is_constexpr and not rhs.is_constexpr:
            lhs = Value(
                name=lhs.name,
                type=TileType(dtype=rhs.type.dtype, shape=lhs.type.shape),
                is_constexpr=True,
                constant_val=lhs.constant_val,
            )
        elif rhs.is_constexpr and not lhs.is_constexpr:
            rhs = Value(
                name=rhs.name,
                type=TileType(dtype=lhs.type.dtype, shape=rhs.type.shape),
                is_constexpr=True,
                constant_val=rhs.constant_val,
            )
        return lhs, rhs

    def _resolve_call_target(self, node: ast.Call):
        base = node.func.value
        #must be Name
        if not isinstance(base, ast.Name):
            return None
        bound = self.func.__globals__.get(base.id)
        if bound is not _language_module:
            return None 
        return node.func.attr

    
    def make_add_ptr(self, ptr_val: Value, offsets_val: Value) -> Value:
        """Build (and record) an AddPtrOp. The one place that knows
        what valid pointer arithmetic looks like.

        result_shape is offsets_val's shape alone UNLESS ptr_val is
        itself tile_kind="array" -- i.e. ptr_val is a previous AddPtrOp
        hop's result in a chain (e.g. the first AddPtrOp in
        A_ptr + offs_m[:,None]*stride_am + offs_k[None,:]*stride_ak,
        whose own result is shape (BM,1), consumed by the second hop with
        offsets shape (1,BK) -- that needs unifying into (BM,BK), or the
        second hop would silently drop the first hop's shape). A plain
        kernel pointer argument is tile_kind="scalar" even though its own
        `shape` is non-trivial -- that shape describes the full
        underlying buffer's extent (used elsewhere for bounds-checking,
        e.g. visit_TileLoadOp's producer-derived guard), not a tile shape,
        and must never be unified against offsets_val (gating on shape
        instead of tile_kind here was a real regression caught by the
        existing test suite: x_ptr's buffer shape (300,) and a BLOCK_SIZE
        offsets window of (64,) aren't broadcastable, but they were never
        supposed to be unified in the first place).

        This is still only a type-level fix -- no broadcast is actually
        inserted/materialized here, unlike make_binop's
        _align_binop_operands. The real per-element address math (and
        thus the real broadcasting) is deferred entirely to whichever
        TileLoadOp/TileStoreOp eventually reads through this pointer --
        see visit_AddPtrOp/_trace_addptr_chain in msl_lowering.py."""
        if ptr_val.type.tile_kind == "array":
            result_shape = unify_shapes(ptr_val.type.shape, offsets_val.type.shape)
        else:
            result_shape = offsets_val.type.shape
        result_val = Value(
            name=self.new_ssa_name("%ptr"),
            type=TileType(
                dtype=ptr_val.type.dtype,
                shape=result_shape,
                memory_space=ptr_val.type.memory_space,
                tile_kind=offsets_val.type.tile_kind,  # inherit from offsets, not ptr
            )
        )
        self.ir_nodes.append(AddPtrOp(result=result_val, ptr=ptr_val, offsets=offsets_val))
        return result_val

    def make_binop(self, op_symbol: str, lhs: Value, rhs: Value,
                name_hint: str = "binop") -> Value:
        """Build (and record) a TileBinOp. The one place that knows
        what a valid binary op looks like."""
        lhs, rhs = self._match_constexpr_dtype(lhs, rhs)
        if lhs.type.dtype != rhs.type.dtype:
            raise NotImplementedError(
                f"dtype mismatch: {lhs.type.dtype} vs {rhs.type.dtype} "
                f"— dtype promotion not yet implemented"
            )
        lhs, rhs, result_shape = self._align_binop_operands(lhs, rhs)
        result_type = TileType(
            dtype=lhs.type.dtype, shape=result_shape,
            memory_space=lhs.type.memory_space, tile_kind=lhs.type.tile_kind,
        )
        result_val = Value(name=self.new_ssa_name(f"%{name_hint}"), type=result_type)
        self.ir_nodes.append(TileBinOp(result=result_val, lhs=lhs, rhs=rhs, op=op_symbol))
        return result_val

    def _align_binop_operands(self, lhs: Value, rhs: Value) -> tuple[Value, Value, tuple]:
        """Shared by make_binop/make_compare. First resolves a tile_kind
        mismatch exactly as before (_broadcast_mismatched_kind -- gated on
        tile_kind, not shape, per the regression that shipped with
        BroadcastOp). Once both operands share a tile_kind, a SECOND,
        independent broadcast may still be needed: two operands that are
        BOTH already tile_kind="array" can still have different shapes
        that unify_shapes says broadcast together (e.g. offs_m[:,None] < M
        -> mask_m shape (BM,1) and offs_k[None,:] < K -> mask_k shape
        (1,BK), combined via mask_m & mask_k into (BM,BK)) --
        unify_shapes computes the right result shape but never stretches
        the operand VALUES themselves. This step does that: broadcast
        whichever array operand's shape doesn't already equal the unified
        result shape. A tile_kind="scalar" operand is never subject to
        this second check -- its own shape is bookkeeping, not a real
        array shape, so shape (in)equality is meaningless for it (same
        reasoning as _broadcast_mismatched_kind)."""
        if lhs.type.tile_kind != rhs.type.tile_kind:
            lhs, rhs = self._broadcast_mismatched_kind(lhs, rhs)
        result_shape = unify_shapes(lhs.type.shape, rhs.type.shape)
        if lhs.type.tile_kind == "array" and lhs.type.shape != result_shape:
            lhs = self.make_broadcast(lhs, result_shape)
        if rhs.type.tile_kind == "array" and rhs.type.shape != result_shape:
            rhs = self.make_broadcast(rhs, result_shape)
        return lhs, rhs, result_shape

    def _broadcast_mismatched_kind(self, lhs: Value, rhs: Value) -> tuple[Value, Value]:
        """lhs/rhs have different tile_kind -- broadcast whichever one is
        still "scalar" up to the "array" one's own shape via make_broadcast.
        NOT based on shape equality: a tile_kind="scalar" value (e.g.
        offs_n from tl.arange(0, BLOCK_N) where BLOCK_N == the dispatched
        thread count) can legitimately carry a non-trivial shape already
        (that's bookkeeping for "one value per thread, BLOCK_N threads,"
        not "a materialized array one thread can index into") -- gating on
        tile_kind, not shape, is what keeps that case from being mistaken
        for an already-broadcast array."""
        if lhs.type.tile_kind == "array":
            return lhs, self.make_broadcast(rhs, lhs.type.shape)
        return self.make_broadcast(lhs, rhs.type.shape), rhs

    def make_broadcast(self, val: Value, target_shape: tuple) -> Value:
        """Build (and record) a BroadcastOp. Only ever called on the
        "scalar" side of a tile_kind mismatch (see
        _broadcast_mismatched_kind) -- always builds a real op, no
        shape-equality short-circuit, since a scalar's own shape is never a
        meaningful signal here."""
        result_val = Value(
            name=self.new_ssa_name("%bcast"),
            type=TileType(
                dtype=val.type.dtype, shape=target_shape,
                memory_space=val.type.memory_space, tile_kind="array",
            ),
        )
        self.ir_nodes.append(BroadcastOp(result=result_val, source=val, target_shape=target_shape))
        return result_val

    def make_compare(self, op_symbol: str, lhs: Value, rhs: Value) -> Value:
        lhs, rhs = self._match_constexpr_dtype(lhs, rhs)
        if lhs.type.dtype != rhs.type.dtype:
            raise NotImplementedError(
                f"dtype mismatch: {lhs.type.dtype} vs {rhs.type.dtype} "
                f"— dtype promotion not yet implemented"
            )
        lhs, rhs, result_shape = self._align_binop_operands(lhs, rhs)
        result_type = TileType(
            dtype="bool", shape=result_shape,
            memory_space=lhs.type.memory_space, tile_kind=lhs.type.tile_kind,
        )
        result_val = Value(name=self.new_ssa_name("%cmp"), type=result_type)
        self.ir_nodes.append(TileBinOp(result=result_val, lhs=lhs, rhs=rhs, op=op_symbol))
        return result_val

    def make_dot(self, lhs: Value, rhs: Value) -> Value:
        """Build (and record) a DotOp. The one place that knows what a
        valid tile matmul looks like -- 2D only, dtypes must match, inner
        dims must contract. Not unify_shapes: matmul's shape rule is a
        contraction, not a broadcast."""
        if lhs.type.dtype != rhs.type.dtype:
            raise NotImplementedError(
                f"dtype mismatch: {lhs.type.dtype} vs {rhs.type.dtype} "
                f"— dtype promotion not yet implemented"
            )
        if len(lhs.type.shape) != 2 or len(rhs.type.shape) != 2:
            raise NotImplementedError("tl.dot currently only supports 2D tiles")
        M, K = lhs.type.shape
        K2, N = rhs.type.shape
        if K != K2:
            raise NotImplementedError(
                f"tl.dot shape mismatch: lhs inner dim {K} != rhs inner dim {K2}"
            )
        result_type = TileType(
            dtype=lhs.type.dtype, shape=(M, N), memory_space=lhs.type.memory_space,
            tile_kind="scalar",  # terminates: a_tile/b_tile are "array", the dot product is one scalar per thread
        )
        result_val = Value(name=self.new_ssa_name("%dot"), type=result_type)
        self.ir_nodes.append(DotOp(result=result_val, lhs=lhs, rhs=rhs))
        return result_val

    def make_program_id(self, axis: int) -> Value:
        """Build (and record) a ProgramIdOp."""
        result = Value(name=self.new_ssa_name("%pid"), type=TileType(dtype="int32", shape=()))
        self.ir_nodes.append(ProgramIdOp(result=result, axis=axis))
        return result

    def make_num_programs(self, axis: int) -> Value:
        """Build (and record) a NumProgramsOp."""
        result = Value(name=self.new_ssa_name("%num_programs"), type=TileType(dtype="int32", shape=()))
        self.ir_nodes.append(NumProgramsOp(result=result, axis=axis))
        return result

    def make_range(self, start: int, end: int) -> Value:
        """Build (and record) a MakeRangeOp. tile_kind depends on whether
        this range's length matches the kernel's own dispatched thread
        count: when it does (e.g. vector_add's tl.arange(0, BLOCK_SIZE),
        where BLOCK_SIZE IS the threadgroup size), each thread's own lane
        number already correctly represents one element of the range --
        tile_kind="scalar", lowered to thread_index_in_threadgroup. When it
        doesn't (e.g. a BLOCK_SIZE_K-length range inside a kernel whose
        threadgroup is sized BLOCK_SIZE_M*BLOCK_SIZE_N), there's no
        per-thread value that means the i-th element -- it needs a real,
        loop-materialized local array instead, same as any other
        tile_kind="array" value in this IR."""
        tile_kind = "scalar" if (end - start) == self.num_threads else "array"
        result_val = Value(
            name=self.new_ssa_name("%range"),
            type=TileType(dtype="int32", shape=(end - start,), tile_kind=tile_kind),
        )
        self.ir_nodes.append(MakeRangeOp(result=result_val, start=start, end=end))
        return result_val

    def make_reduce(self, source: Value, axis: int, kind: str) -> Value:
        """Build (and record) a ReduceOp with keep-dims semantics."""
        shape = list(source.type.shape)
        shape[axis] = 1
        result_val = Value(
            name=self.new_ssa_name(f"%{kind}"),
            type=TileType(
                dtype=source.type.dtype, shape=tuple(shape), memory_space=source.type.memory_space,
                tile_kind="scalar",  # terminates, same reasoning as DotOp
            ),
        )
        self.ir_nodes.append(ReduceOp(result=result_val, source=source, axis=axis, kind=kind))
        return result_val

    def make_unary(self, operand: Value, kind: str) -> Value:
        """Build (and record) a UnaryOp. Elementwise, so shape and dtype carry through."""
        if operand.type.dtype not in ("float16", "float32"):
            raise NotImplementedError(f"tl.{kind} requires a float operand, got {operand.type.dtype}")
        result_val = Value(
            name=self.new_ssa_name(f"%{kind}"),
            type=TileType(
                dtype=operand.type.dtype, shape=operand.type.shape, memory_space=operand.type.memory_space,
                tile_kind=operand.type.tile_kind,  # elementwise: inherit, like TileBinOp
            ),
        )
        self.ir_nodes.append(UnaryOp(result=result_val, operand=operand, kind=kind))
        return result_val

    def make_slice(self, base_val: Value, offsets: list[int | Value], extents: list[int], strides: list[int]) -> Value:
        """Build (and record) a TileSliceViewOp. The one place that knows
        what a valid slice view looks like."""
        result_val = Value(
            name=self.new_ssa_name("%slice"),
            type=TileType(
                dtype=base_val.type.dtype,
                shape=tuple(extents),
                strides=tuple(strides),
                memory_space=base_val.type.memory_space,
                tile_kind="array",  # originates: a device sub-tile meant to be materialized in full
            ),
        )
        op = TileSliceViewOp(result=result_val, source=base_val, offsets=offsets, slice_shape=list(extents))
        self.ir_nodes.append(op)
        return result_val

    def make_expand_dims(self, base_val: Value, axis: int) -> Value:
        """Build (and record) an ExpandDimsOp -- codegen is free, the
        underlying expression never changes, only the type's logical shape.
        tile_kind is deliberately left as base_val's own (not promoted to
        "array") -- nothing is materialized by this op alone; that only
        happens once a later op actually broadcasts the new axis against
        something bigger.

        The inserted axis gets an explicit stride of 0 -- it has no real
        backing in memory (visit_ExpandDimsOp's codegen is just an alias
        to base_val's own lowered name, no second dimension is ever
        declared), so a real stride here would claim storage that doesn't
        exist. Without this, TileType.__post_init__ would silently
        synthesize ordinary contiguous strides for the new shape, which is
        exactly the bug a real kernel hit: downstream per-axis indexing
        (visit_TileBinOp/visit_BroadcastOp) trusted that stride to mean
        "there's a real dimension here to subscript into" and generated
        invalid double-subscripting into what's actually still a 1D array.
        base_val's own strides carry through unchanged on every other
        axis -- same reasoning, this op doesn't change the source's real
        layout at all."""
        shape = list(base_val.type.shape) or [1]
        shape.insert(axis, 1)
        strides = list(base_val.type.strides) or [0]
        strides.insert(axis, 0)
        result_val = Value(
            name=self.new_ssa_name("%expand"),
            type=TileType(
                dtype=base_val.type.dtype,
                shape=tuple(shape),
                strides=tuple(strides),
                memory_space=base_val.type.memory_space,
                tile_kind=base_val.type.tile_kind,
            ),
        )
        self.ir_nodes.append(ExpandDimsOp(result=result_val, source=base_val, axis=axis))
        return result_val

    def make_store(self, ptr_val: Value, value_val: Value, mask_val: Value | None = None) -> None:
        """Build (and record) a TileStoreOp. The one place that knows
        what a valid store looks like."""
        self.ir_nodes.append(TileStoreOp(ptr=ptr_val, value=value_val, mask=mask_val))

    def make_tile_load(self, ptr_val: Value, mask_val: Value | None = None, other_val: Value | None = None) -> Value:
        """Build (and record) a TileLoadOp. The one place that knows
        what a valid tile_load looks like."""
        result_val = Value(
            name=self.new_ssa_name("%tile"),
            type=TileType(
                dtype=ptr_val.type.dtype,
                shape=ptr_val.type.shape,
                memory_space="register",
                layout=ptr_val.type.layout,
                tile_kind=ptr_val.type.tile_kind,  # inherit from the pointer being loaded
            )
        )
        op = TileLoadOp(result=result_val, ptr=ptr_val, mask=mask_val, other=other_val)
        self.ir_nodes.append(op)
        return result_val

    def make_if_op(self, condition: Value, then_body: list[IRNode], else_body: list[IRNode]) -> IfOp:
        """Build (and record) an IfOp. The one place that knows what a valid
        conditional looks like -- v1 is statement-only, so the only rule is
        that the condition must be bool-typed; there's nothing else to
        validate since nothing merges across branches yet."""
        if condition.type.dtype != "bool":
            raise NotImplementedError(f"if condition must be bool-typed, got {condition.type.dtype}")
        op = IfOp(condition=condition, then_body=then_body, else_body=else_body)
        self.ir_nodes.append(op)
        return op

    def make_for_op(
        self,
        start: Value,
        stop: Value,
        step: Value,
        induction_var: Value,
        iter_args: list[Value],
        yielded: list[Value],
        names: list[str],
        body: list[IRNode],
    ) -> ForOp:
        """Build (and record) a ForOp. The one place that knows what a valid
        loop nest looks like: each yielded value must match its iter_arg's
        dtype and shape exactly -- a loop-carried variable can't silently
        change type between iterations (mirrors MLIR's scf.for verifier,
        which requires yielded types to equal the iter_arg types)."""
        result_values = []
        for name, iter_arg, yielded_val in zip(names, iter_args, yielded):
            if yielded_val.type.dtype != iter_arg.type.dtype or yielded_val.type.shape != iter_arg.type.shape:
                raise NotImplementedError(
                    f"loop-carried variable '{name}' changed type across iterations: "
                    f"{iter_arg.type} -> {yielded_val.type}"
                )
            result_values.append(Value(name=self.new_ssa_name(f"%{name}"), type=yielded_val.type))

        op = ForOp(
            result_values=result_values,
            start=start,
            stop=stop,
            step=step,
            induction_var=induction_var,
            iter_args=iter_args,
            yielded=yielded,
            body=body,
        )
        self.ir_nodes.append(op)
        return op
    
    def make_zeros(self, shape: tuple[int, ...], dtype: str) -> Value:
        """Build (and record) a ZerosOp. tl.zeros has no fill-value parameter --
        it's always all-zero -- so the result's TileType fully describes it;
        there's nothing else to validate."""
        result_val = Value(
            name=self.new_ssa_name("%zeros"),
            type=TileType(dtype=dtype, shape=shape, memory_space="register"),
        )
        self.ir_nodes.append(ZerosOp(result=result_val))
        return result_val


    # -------------------------------------------------------------------
    # visit_*: AST dispatch. Each one extracts pieces from the AST node,
    # manages symbol_table scoping, and delegates to a make_* builder
    # above for the actual IR construction and validity checks.
    # -------------------------------------------------------------------

    def visit_Assign(self, node: ast.Assign):
        # Handles: target = expr (e.g. A_slice = A_ptr[:16, :16])
        target_name = node.targets[0].id
        value_ir = self.visit(node.value)

        # A bare Name returns an existing Value; renaming it would retarget every earlier use.
        if not isinstance(node.value, ast.Name):
            value_ir.name = f"%{target_name}"
        self.symbol_table[target_name] = value_ir

    def visit_AugAssign(self, node: ast.AugAssign):
        target_name = node.target.id
        lhs_val = self.symbol_table[target_name]
        rhs_val = self.visit(node.value)
        op_symbol = self._map_binop(node.op)
        res_val = self.make_binop(op_symbol, lhs_val, rhs_val, name_hint=f"{target_name}_aug")
        self.symbol_table[target_name] = res_val

    def visit_BinOp(self, node: ast.BinOp) -> Value:
        lhs_val: Value = self.visit(node.left)
        rhs_val: Value = self.visit(node.right)
        op_symbol = self.BINOP_MAP[type(node.op)]

        if op_symbol == "+" and lhs_val.type.is_ptr and not rhs_val.type.is_ptr:
            return self.make_add_ptr(lhs_val, rhs_val)
        if op_symbol == "+" and rhs_val.type.is_ptr and not lhs_val.type.is_ptr:
            return self.make_add_ptr(rhs_val, lhs_val)
        if lhs_val.type.is_ptr or rhs_val.type.is_ptr:
            raise NotImplementedError(
                f"Unsupported pointer arithmetic: {op_symbol} between {lhs_val.type} and {rhs_val.type}"
            )
        return self.make_binop(op_symbol, lhs_val, rhs_val)

    def visit_Call(self, node: ast.Call):
        # A bare `float(...)` call (e.g. `-float('inf')`, Python's idiom for
        # writing infinity -- there's no literal syntax for it) isn't a call
        # into the language module at all; it's a Python builtin we fold at
        # compile time. Checked before _resolve_call_target, which assumes
        # node.func is always an Attribute (tl.foo) and would crash on this
        # bare Name otherwise.
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "float"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
        ):
            val = float(node.args[0].value)
            return Value(name=str(val), type=TileType(dtype="float32"), is_constexpr=True, constant_val=val)

        # Handles: tl.load(A_slice)
        attr = self._resolve_call_target(node)
        if attr is None:
            raise NotImplementedError(f"Unhandled call: not a call into the language module: {ast.dump(node.func)}")

        if attr == "arange":
            start = self._eval_const_int(node.args[0])
            end = self._eval_const_int(node.args[1])
            return self.make_range(start, end)

        if attr == "dot":
            lhs_val = self.visit(node.args[0])
            rhs_val = self.visit(node.args[1])
            return self.make_dot(lhs_val, rhs_val)

        if attr == "exp":
            arg_val = self.visit(node.args[0])
            return self.make_unary(arg_val, "exp")

        if attr == "load":
            arg_val = self.visit(node.args[0])
            mask_val = self._resolve_kwarg(node, "mask")
            other_val = self._resolve_kwarg(node, "other")
            return self.make_tile_load(arg_val, mask_val, other_val)

        if attr == "max":
            arg_val = self.visit(node.args[0])
            axis_node = self._extract_arg(node, 1, "axis")
            # Omitted axis means "reduce the whole tile" -- same convention
            # used for tl.sum below.
            axis = 0 if axis_node is None else self._eval_const_int(axis_node)
            return self.make_reduce(arg_val, axis, "max")

        if attr == "program_id":
            axis_node = self._extract_arg(node, 0, "axis")
            if axis_node is None:
                raise NotImplementedError("tl.program_id requires an axis argument.")
            axis = self._eval_const_int(axis_node)
            return self.make_program_id(axis)

        if attr == "num_programs":
            axis_node = self._extract_arg(node, 0, "axis")
            if axis_node is None:
                raise NotImplementedError("tl.num_programs requires an axis argument.")
            axis = self._eval_const_int(axis_node)
            return self.make_num_programs(axis)

        if attr == "sum":
            arg_val = self.visit(node.args[0])
            axis_node = self._extract_arg(node, 1, "axis")
            axis = 0 if axis_node is None else self._eval_const_int(axis_node)
            return self.make_reduce(arg_val, axis, "sum")

        if attr == "zeros":
            shape_node = self._extract_arg(node, 0, "shape")
            dtype_node = self._extract_arg(node, 1, "dtype")

            if isinstance(shape_node, (ast.Tuple, ast.List)):
                shape = tuple(self._eval_const_int(elt) for elt in shape_node.elts)
            else:
                shape = (self._eval_const_int(shape_node),)

            dtype_name = getattr(dtype_node, "attr", getattr(dtype_node, "id", "float32")) if dtype_node is not None else "float32"
            return self.make_zeros(shape, dtype_name)

        raise NotImplementedError(f"Unhandled call: {attr}")

    def visit_Compare(self, node: ast.Compare) -> Value:
        if len(node.ops) != 1:
            raise NotImplementedError("Only single comparisons are supported.")
        lhs_val = self.visit(node.left)
        rhs_val = self.visit(node.comparators[0])
        op_symbol = self.COMPARE_MAP[type(node.ops[0])]
        return self.make_compare(op_symbol, lhs_val, rhs_val)

    def visit_Constant(self, node: ast.Constant) -> Value:
        val = node.value
        if isinstance(val, bool):
            dtype = "bool"
        elif isinstance(val, int):
            dtype = "int32"
        elif isinstance(val, float):
            dtype = "float32"
        else:
            raise NotImplementedError(f"Unsupported literal: {ast.dump(node)}")
        return Value(name=str(val), type=TileType(dtype=dtype), is_constexpr=True, constant_val=val)

    def visit_Expr(self, node: ast.Expr):
        if not isinstance(node.value, ast.Call):
            return
        call = node.value
        attr = self._resolve_call_target(call)
        if attr is None:
            raise NotImplementedError(
                f"Unhandled expression-statement call: not a call into the language module: {ast.dump(call.func)}"
            )

        if attr == "store":
            ptr_val = self.visit(call.args[0])
            value_val = self.visit(call.args[1])
            mask_val = self._resolve_kwarg(call, "mask")
            self.make_store(ptr_val, value_val, mask_val)
            return

        raise NotImplementedError(f"Unhandled expression-statement call: {attr}")

    def visit_For(self, node: ast.For):
        # node.iter must be the builtin range(...) or the language module's
        # own range(...) (Triton calls this tl.range -- a software-pipelining
        # loop with an extra num_stages=/etc. perf hint on top of plain
        # range() semantics). Its bounds can be any expression, constexpr or
        # a genuine runtime Value (e.g. a kernel's own n_elements parameter),
        # mirroring MLIR's scf.for taking its bounds as plain SSA Values
        # rather than requiring compile-time ints. This pass is correctness-
        # only, so the perf hint is simply ignored: only node.iter.args is
        # ever read below, never node.iter.keywords, so num_stages=... (or
        # any other such kwarg) is silently dropped rather than acted on.
        is_plain_range = (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        )
        is_language_module_range = (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Attribute)
            and self._resolve_call_target(node.iter) == "range"
        )
        if not (is_plain_range or is_language_module_range):
            raise NotImplementedError("for loops must iterate over range(...) or the language module's range(...)")
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError(f"Unsupported for-loop target: {ast.dump(node.target)}")

        def const(n: int) -> Value:
            return Value(name=str(n), type=TileType(dtype="int32"), is_constexpr=True, constant_val=n)

        range_args = node.iter.args
        if len(range_args) == 1:
            start, stop, step = const(0), self.visit(range_args[0]), const(1)
        elif len(range_args) == 2:
            start, stop, step = self.visit(range_args[0]), self.visit(range_args[1]), const(1)
        elif len(range_args) == 3:
            start, stop, step = (
                self.visit(range_args[0]),
                self.visit(range_args[1]),
                self.visit(range_args[2]),
            )
        else:
            raise NotImplementedError("range() takes 1 to 3 arguments")

        target_name = node.target.id
        carried_names = self._find_reassigned_names(node.body)
        for name in carried_names:
            val = self.symbol_table[name]
            if val.is_constexpr:
                # A loop-carried variable needs genuine mutable storage even
                # when its initial value happens to be a compile-time
                # constant, since the loop still runs for real at codegen
                # time (no unrolling) -- lowering a constexpr Value just
                # inlines its literal text wherever it's read, which breaks
                # the moment the body tries to mutate it (e.g. `acc = 0`
                # before `acc = acc + 1` would try to assign into the
                # literal `0`). Promote it to a real SSA-named Value before
                # the body is visited, so every read inside the body resolves
                # to this one variable instead of re-inlining the literal
                # each time. constant_val is deliberately kept (not cleared)
                # even though is_constexpr flips to False -- msl_lowering
                # uses it to emit this variable's one-time initializer right
                # before the loop starts.
                self.symbol_table[name] = Value(
                    name=self.new_ssa_name(f"%{name}"),
                    type=val.type,
                    is_constexpr=False,
                    constant_val=val.constant_val,
                )
        iter_args = [self.symbol_table[name] for name in carried_names]

        induction_var = Value(
            name=self.new_ssa_name(f"%{target_name}"),
            type=TileType(dtype="int32", shape=()),
        )

        # Visit the body exactly once, against temporary bindings.
        self.symbol_table[target_name] = induction_var
        body_nodes = self._build_region(node.body)
        yielded = [self.symbol_table[name] for name in carried_names]
        del self.symbol_table[target_name]

        for_op = self.make_for_op(start, stop, step, induction_var, iter_args, yielded, carried_names, body_nodes)
        for name, result_val in zip(carried_names, for_op.result_values):
            self.symbol_table[name] = result_val

    def visit_FunctionDef(self, node: ast.FunctionDef):
        for stmt in node.body:
            self.visit(stmt)

    def visit_If(self, node: ast.If):
        cond_val = self.visit(node.test)

        reassigned = self._find_reassigned_names(node.body) + self._find_reassigned_names(node.orelse)
        if reassigned:
            raise NotImplementedError(
                f"if-statements that reassign outer-scope names {reassigned} aren't supported yet "
                "-- value-merging across branches needs explicit results, not implemented"
            )

        then_body = self._build_region(node.body)
        else_body = self._build_region(node.orelse)

        self.make_if_op(cond_val, then_body, else_body)

    def visit_Name(self, node: ast.Name) -> Value:
        return self.symbol_table[node.id]

    def visit_Subscript(self, node: ast.Subscript) -> Value:
        base_val = self.visit(node.value)
        dims = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]

        if base_val.type.memory_space != "device":
            # Indexing a register value isn't memory slicing -- there's no
            # address to compute an offset against, so this can only mean a
            # broadcast reshape (x[:, None] / x[None, :]), not a sub-view of
            # memory. Routed separately rather than through the
            # offsets/extents/strides loop below, which assumes a real
            # pointer base throughout.
            return self._visit_register_subscript(base_val, dims)

        offsets: list[int | Value] = []
        extents: list[int] = []
        strides: list[int] = []

        base_axis = 0
        for dim in dims:
            if isinstance(dim, ast.Constant) and dim.value is None:
                extents.append(1)
                strides.append(0)
                continue #no base_axis advance, no offsets entry

            if isinstance(dim, ast.Slice):
                # A bare Name resolving to a non-constexpr Value (e.g. a for-loop's
                # induction variable) is a dynamic slice offset -- the position isn't
                # known until runtime, but the extent still must be (TileType.shape
                # is compile-time), so this is handled as its own narrow case rather
                # than threaded through the constant-folding path below.
                if isinstance(dim.lower, ast.Name) and not self.symbol_table[dim.lower.id].is_constexpr:
                    if dim.step is not None and self._eval_const_int(dim.step) != 1:
                        raise NotImplementedError("Stepped slicing is not yet implemented.")
                    if base_axis >= len(base_val.type.strides):
                        raise NotImplementedError(
                            f"Too many indexed dimensions for base of rank {len(base_val.type.strides)}"
                        )
                    offset_val = self.symbol_table[dim.lower.id]
                    extent = self._match_dynamic_slice_extent(dim.lower, dim.upper)

                    offsets.append(offset_val)
                    extents.append(extent)
                    strides.append(base_val.type.strides[base_axis])
                    base_axis += 1
                    continue

                #resolve start/stop via slice.indices()
                lower = self._eval_const_int(dim.lower) if dim.lower is not None else None
                upper = self._eval_const_int(dim.upper) if dim.upper is not None else None
                step = self._eval_const_int(dim.step) if dim.step is not None else None

                if upper is not None:
                    length = upper
                elif base_axis < len(base_val.type.shape):
                    length = base_val.type.shape[base_axis]
                else:
                    raise NotImplementedError("Cannot resolve an open-ended upper bound against an unranked base.")

                start, stop, resolved_step = slice(lower, upper, step).indices(length)
                if resolved_step != 1:
                    raise NotImplementedError("Stepped slicing is not yet implemented.")

                if base_axis >= len(base_val.type.strides):
                    raise NotImplementedError(
                        f"Too many indexed dimensions for base of rank {len(base_val.type.strides)}"
                    )

                #append
                offsets.append(start)
                extents.append(stop - start)
                strides.append(base_val.type.strides[base_axis])
                base_axis += 1
                continue

            raise NotImplementedError(
                f"Only full slice indexing or newaxis is supported per dimension "
                f"(got {ast.dump(dim)}) -- integer indexing and Ellipsis are not yet implemented."
            )

        return self.make_slice(base_val, offsets, extents, strides)

    def _visit_register_subscript(self, base_val: Value, dims: list) -> Value:
        """x[:, None] / x[None, :] on a register value -- the only
        broadcast-reshape pattern supported today. Rejects anything fancier
        (stepped slices, partial ranges) rather than guessing, matching this
        compiler's general preference for raising over silently assuming."""
        none_positions = [i for i, d in enumerate(dims) if isinstance(d, ast.Constant) and d.value is None]
        if len(dims) != 2 or len(none_positions) != 1:
            raise NotImplementedError(
                "Register-value indexing only supports the `[:, None]` / `[None, :]` "
                "broadcast pattern today."
            )
        axis = none_positions[0]
        other = dims[1 - axis]
        if not (isinstance(other, ast.Slice) and other.lower is None and other.upper is None and other.step is None):
            raise NotImplementedError("Expected a bare ':' alongside None for a register-value broadcast.")
        return self.make_expand_dims(base_val, axis)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Value:
        # Python's own unary operators (-x, not x, ...) -- unrelated to our
        # own IR's UnaryOp dataclass (tl.exp etc.), which is only ever
        # reached via visit_Call. Scoped to just the constexpr case for now
        # (e.g. -float('inf')): negating an already-known compile-time
        # constant is pure constant-folding, same category as
        # visit_Constant, so it builds a Value directly rather than
        # recording a real IR op. Negating a genuine runtime value (e.g.
        # `-x` where x is a loaded tile) isn't handled yet -- that would
        # need an actual op recorded and lowered, not just folded here.
        operand_val = self.visit(node.operand)
        if isinstance(node.op, ast.USub) and operand_val.is_constexpr:
            return Value(
                name=str(-operand_val.constant_val),
                type=operand_val.type,
                is_constexpr=True,
                constant_val=-operand_val.constant_val,
            )
        raise NotImplementedError(f"Unsupported unary op: {ast.dump(node)}")


def infer_threads_per_threadgroup(constexpr_values: dict[str, int | str | bool]) -> int:
    """How many threads a kernel's threadgroup actually needs, inferred from
    its constexpr naming convention. Called via resolve_num_threads, whose
    result the IR builder, lowering and dispatch harness all share, so they
    can't disagree. Raises rather than defaulting to a guess for an
    unrecognized kernel: a wrong dispatched thread count is wasted work at
    best and a correctness bug at worst, so an unrecognized naming
    convention needs to be taught here explicitly, not silently assumed."""
    matches = {}
    if "BLOCK_SIZE" in constexpr_values:
        matches["BLOCK_SIZE"] = constexpr_values["BLOCK_SIZE"]
    if "BLOCK_SIZE_M" in constexpr_values and "BLOCK_SIZE_N" in constexpr_values:
        # Blocked-tile kernels (M4 flatten): one thread per output element
        # within the tile, not a single flat BLOCK_SIZE.
        matches["BLOCK_SIZE_M * BLOCK_SIZE_N"] = constexpr_values["BLOCK_SIZE_M"] * constexpr_values["BLOCK_SIZE_N"]
    if "BLOCK_N" in constexpr_values:
        matches["BLOCK_N"] = constexpr_values["BLOCK_N"]
    if len(matches) > 1:
        # Any one of these could be an unrelated constexpr that happens to
        # share a conventional name; picking by priority would be a silent guess.
        raise NotImplementedError(
            f"infer_threads_per_threadgroup found more than one block-size convention "
            f"({', '.join(matches)}) -- ambiguous thread count."
        )
    if matches:
        return next(iter(matches.values()))
    raise NotImplementedError(
        f"infer_threads_per_threadgroup doesn't recognize a block-size constexpr "
        f"in {sorted(constexpr_values)} -- teach it this kernel's naming convention."
    )


def resolve_num_threads(constexpr_values: dict, num_warps: int | None) -> int:
    """num_warps * 32 if given, otherwise inferred from constexpr names. When
    both are available they must agree."""
    if num_warps is None:
        return infer_threads_per_threadgroup(constexpr_values)
    requested = num_warps * 32
    try:
        inferred = infer_threads_per_threadgroup(constexpr_values)
    except NotImplementedError:
        # Unrecognized or ambiguous names: the override decides.
        return requested
    if requested != inferred:
        raise ValueError(
            f"num_warps={num_warps} gives {requested} threads, but this kernel's "
            f"block sizes need {inferred} under the one-element-per-thread mapping"
        )
    return requested


def generate_objc_harness(
    msl_code: str,
    arg_specs: list[ArgSpec],
    num_threads: int,
    kernel_name: str = "vector_add_kernel",
) -> str:
    cpp_signature_args = []
    prepare_statements = []   # run before the encoder exists (see launch())
    binding_statements = []
    mps_checks = []

    for spec in arg_specs:
        if spec.kind == "pointer":
            cpp_signature_args.append(f"torch::Tensor {spec.name}")
            # Phase 1: .contiguous() may enqueue a torch op when the tensor is
            # on MPS, so every one of these must run before the synchronize
            # below, which in turn must run before anything is encoded.
            prepare_statements.append(f"        auto {spec.name}_contig = {spec.name}.contiguous();")
            mps_checks.append(f"{spec.name}_contig.is_mps()")
            # Phase 2: bind. A CPU tensor is borrowed in place (unified memory,
            # no copy). An MPS tensor already IS a Metal buffer -- its
            # storage().data() is the MTLBuffer handle, not a host address --
            # so it is bound directly at its storage offset instead of being
            # wrapped. The module is device-agnostic: this branches per launch.
            binding_statements.append(f"""
        id<MTLBuffer> buf_{spec.name} = nil;
        NSUInteger off_{spec.name} = 0;
        if ({spec.name}_contig.is_mps()) {{
            buf_{spec.name} = __builtin_bit_cast(id<MTLBuffer>, {spec.name}_contig.storage().data());
            off_{spec.name} = (NSUInteger){spec.name}_contig.storage_offset() * {spec.name}_contig.element_size();
        }} else {{
            buf_{spec.name} = [device newBufferWithBytesNoCopy:{spec.name}_contig.data_ptr()
                                                        length:{spec.name}_contig.nbytes()
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        }}
        TORCH_CHECK(buf_{spec.name} != nil,
                    "ocompile_metal: Metal could not wrap argument '{spec.name}' (",
                    {spec.name}_contig.nbytes(), " bytes) as a buffer");
        [encoder setBuffer:buf_{spec.name} offset:off_{spec.name} atIndex:{spec.index}];""")
        elif spec.kind == "scalar_bool":
            cpp_signature_args.append(f"bool {spec.name}")
            binding_statements.append(f"        [encoder setBytes:&{spec.name} length:sizeof(bool) atIndex:{spec.index}];")
        elif spec.kind == "scalar_int":
            cpp_signature_args.append(f"int {spec.name}")
            binding_statements.append(f"        [encoder setBytes:&{spec.name} length:sizeof(int) atIndex:{spec.index}];")
        elif spec.kind == "scalar_float":
            cpp_signature_args.append(f"float {spec.name}")
            binding_statements.append(f"        [encoder setBytes:&{spec.name} length:sizeof(float) atIndex:{spec.index}];")

    cpp_signature_args.extend(["int grid_x", "int grid_y", "int grid_z"])

    # PyTorch's MPS ops run on their own command queue, separate from the one
    # this harness creates. Without a sync, a kernel could read an input a
    # preceding torch op has not finished writing. Waiting for the MPS stream
    # here (after every .contiguous() copy has been enqueued) orders them; our
    # own waitUntilCompleted below orders everything that comes after.
    sync_statement = (
        f"        if ({' || '.join(mps_checks)}) {{ torch::mps::synchronize(); }}"
        if mps_checks else ""
    )

    return f"""#include <torch/extension.h>
#include <torch/mps.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <iostream>

static NSString *shaderSource = [NSString stringWithUTF8String:R"MSL(
{msl_code}
)MSL"];

// device/queue/pipelineState are built once per process (function-local
// statics, thread-safe init since C++11) and reused across every launch()
// call -- this module is already one-per-kernel (compile_kernel hashes on
// source), so there's no cross-kernel collision. Without this, launch()
// paid a full newLibraryWithSource (MSL shader compile) on every single
// invocation, which swamps actual GPU execution time and makes any
// benchmark number meaningless.
static id<MTLDevice> get_device() {{
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device;
}}

static id<MTLCommandQueue> get_queue(id<MTLDevice> device) {{
    static id<MTLCommandQueue> queue = [device newCommandQueue];
    return queue;
}}

static id<MTLComputePipelineState> get_pipeline_state(id<MTLDevice> device) {{
    static id<MTLComputePipelineState> pipelineState = nil;
    if (pipelineState != nil) {{
        return pipelineState;
    }}

    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:shaderSource options:nil error:&error];
    // Raise instead of printing and returning nil: a nil pipeline used to make
    // launch() return normally with the output untouched, so a kernel whose
    // generated MSL failed to compile looked like it had run.
    TORCH_CHECK(library != nil,
                "ocompile_metal: Metal shader compilation failed:\\n",
                error ? [[error localizedDescription] UTF8String] : "(no error description)");

    id<MTLFunction> function = [library newFunctionWithName:@"{kernel_name}"];
    TORCH_CHECK(function != nil,
                "ocompile_metal: compiled library has no function '{kernel_name}'");
    pipelineState = [device newComputePipelineStateWithFunction:function error:&error];
    TORCH_CHECK(pipelineState != nil,
                "ocompile_metal: Metal pipeline state creation failed:\\n",
                error ? [[error localizedDescription] UTF8String] : "(no error description)");
    return pipelineState;
}}

void launch({", ".join(cpp_signature_args)}) {{
    @autoreleasepool {{
{chr(10).join(prepare_statements)}
{sync_statement}

        id<MTLDevice> device = get_device();
        id<MTLCommandQueue> queue = get_queue(device);
        id<MTLComputePipelineState> pipelineState = get_pipeline_state(device);

        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        [encoder setComputePipelineState:pipelineState];

{"\n".join(binding_statements)}

        [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
                threadsPerThreadgroup:MTLSizeMake({num_threads}, 1, 1)];
        [encoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        // A GPU fault (e.g. an out-of-bounds access) is reported only through
        // the command buffer's status/error; without this check launch()
        // returned normally and the caller saw stale or partial output.
        if (commandBuffer.status != MTLCommandBufferStatusCompleted) {{
            NSString *desc = commandBuffer.error
                ? [commandBuffer.error localizedDescription] : @"no error description";
            TORCH_CHECK(false, "ocompile_metal: GPU command buffer did not complete (status ",
                        (int)commandBuffer.status, "): ", [desc UTF8String]);
        }}
    }}
}}
"""
# NB: no PYBIND11_MODULE block here on purpose -- compile_kernel() passes
# functions=["launch"] to load_inline, which generates its own pybind11
# binding wrapper automatically. Writing one here too caused clang to see
# PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) defined twice.


def compile_kernel(
    cpp_source: str,
    kernel_name: str = "vector_add_kernel",
    verbose: bool = False,
):
    """
    JIT-compiles an Objective-C++ Metal harness using PyTorch's cpp_extension loader.
    """
    src_hash = hashlib.md5(cpp_source.encode("utf-8")).hexdigest()[:8]
    module_name = f"metal_{kernel_name}_{src_hash}"

    extra_cflags = [
        "-O3",
        "-std=c++20",
        "-fobjc-arc",
        "-x", "objective-c++",
    ]

    extra_ldflags = [
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
    ]

    module = load_inline(
        name=module_name,
        cpp_sources=[cpp_source],
        functions=["launch"],
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        with_cuda=False,
        verbose=verbose,
    )

    return module