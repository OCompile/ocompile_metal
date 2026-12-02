"""
ocompile_metal/ir.py

Defines the core typed SSA IR dataclasses for ocompile_metal.
Inspired by MLIR concepts (Values, Types, Operations).
"""

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any, Union, Literal

# -----------------------------------------------------------------------------
# 1. Types & Metadata
# -----------------------------------------------------------------------------

SUPPORTED_DTYPES = frozenset({"float32", "float16", "int32", "int64", "int8", "bool"})
TILE_KINDS = frozenset({"scalar", "array"})

@dataclass(frozen=True)
class TileType:
    dtype: str
    shape: Tuple[int, ...] = ()
    strides: Tuple[int, ...] = ()
    offset: Union[int, "Value"] = 0
    memory_space: str = "register"
    layout: str = "row_major"
    tile_kind: str = "scalar"  # "scalar" (one thread owns one element of this
                                # tile, under the flatten mapping) | "array"
                                # (one thread materializes the whole tile).
                                # Shape alone can't tell these apart -- e.g.
                                # ZerosOp's accumulator and TileSliceViewOp's
                                # device sub-view can share an identical shape
                                # while meaning opposite things -- so it's
                                # tracked explicitly, originated/inherited by
                                # the make_* builders in compiler.py.

    def __post_init__(self):
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")
        if self.tile_kind not in TILE_KINDS:
            raise ValueError(f"Unsupported tile_kind: {self.tile_kind!r}")
        if self.shape and not self.strides:
            # contiguous row-major default, mirrors numpy/torch
            computed = []
            acc = 1
            for dim in reversed(self.shape):
                computed.append(acc)
                acc *= dim
            object.__setattr__(self, "strides", tuple(reversed(computed)))
        elif self.strides and len(self.strides) != len(self.shape):
            raise ValueError(f"strides {self.strides} don't match shape {self.shape}")

    @property
    def is_ptr(self) -> bool:
        return self.memory_space == "device"

    @property
    def is_scalar(self) -> bool:
        return len(self.shape) == 0
    
    @property
    def msl_dtype(self) -> str:
        """Maps internal dtypes directly to MSL C++ scalar types."""
        type_map = {
            "float32": "float",
            "float16": "half",
            "int32": "int",
            "int64": "long",
            "int8": "char",
            "bool": "bool",
        }
        return type_map[self.dtype]

    def __repr__(self) -> str:
        ptr_str = "ptr<" if self.is_ptr else ""
        ptr_end = ">" if self.is_ptr else ""
        shape_str = "x".join(str(s) for s in self.shape)
        shape_prefix = f"{shape_str}x" if shape_str else ""
        return f"{ptr_str}tensor<{shape_prefix}{self.dtype}, #{self.memory_space}>{ptr_end}"


# -----------------------------------------------------------------------------
# 2. SSA Values
# -----------------------------------------------------------------------------

@dataclass
class Value:
    """
    Represents an immutable SSA Value produced by an IR Operation.
    """
    name: str             # Unique SSA identifier (e.g., "%0", "%offsets", "%tile_a")
    type: TileType        # Full type metadata
    is_constexpr: bool = False
    constant_val: Any = None

    def __repr__(self) -> str:
        return f"{self.name} : {self.type}"


# -----------------------------------------------------------------------------
# 3. Base Operation Node
# -----------------------------------------------------------------------------

@dataclass
class IRNode:
    @property
    def operands(self) -> List[Value]:
        found = []
        for f in dataclasses.fields(self):
            if f.name == "result":
                continue
            val = getattr(self, f.name)
            if isinstance(val, Value):
                found.append(val)
            elif isinstance(val, list):
                found.extend(v for v in val if isinstance(v, Value))
        return found
    
    @property
    def results(self) -> List[Value]:
        r = getattr(self, "result", None)
        return [r] if r is not None else []

# -----------------------------------------------------------------------------
# 4. Concrete IR Operations
# -----------------------------------------------------------------------------

@dataclass
class ConstantOp(IRNode):
    result: Value
    value: Any

@dataclass
class MakeRangeOp(IRNode):
    result: Value
    start: int
    end: int

@dataclass
class AddPtrOp(IRNode):
    result: Value         # SSA pointer result (e.g., %ptr_x)
    ptr: Value            # Base pointer SSA value
    offsets: Value        # Offset index tensor SSA value

@dataclass
class ReduceOp(IRNode):
    result: Value
    source: Value
    axis: int 
    kind: Literal["max", "sum"]

@dataclass
class UnaryOp(IRNode):
    result: Value
    operand: Value
    kind: Literal["exp"]

@dataclass
class TileSliceViewOp(IRNode):
    result: Value
    source: Value
    offsets: List[Union[int, Value]]   # Changed from List[int] to support dynamic loop indices
    slice_shape: Tuple[int, ...]

@dataclass
class ExpandDimsOp(IRNode):
    """x[:, None] / x[None, :] on a register value (not a pointer) -- a
    broadcast reshape, not memory slicing. Inserts a size-1 axis into
    source's logical shape at `axis`; codegen is free since the underlying
    expression never changes, only its shape (consumed later by whatever
    broadcasts it against another operand)."""
    result: Value
    source: Value
    axis: int

@dataclass
class BroadcastOp(IRNode):
    """Stretches source (shape must broadcast against target_shape per
    unify_shapes) up to target_shape -- inserted automatically by
    make_binop/make_compare (via _align_binop_operands) when their
    operands' shapes don't already match, so TileBinOp itself never has
    to handle mismatched shapes. Fires in two cases: a tile_kind="scalar"
    operand paired with a tile_kind="array" one (source has no real shape
    of its own, read as a bare expression at every position), and two
    already tile_kind="array" operands whose shapes differ but still
    unify (e.g. (BM,1) and (1,BK) combining into (BM,BK) -- source is
    indexed per-axis, real index where it already matches target, 0 where
    it's being stretched from size 1)."""
    result: Value
    source: Value
    target_shape: Tuple[int, ...]

@dataclass
class TileLoadOp(IRNode):
    result: Value         # Loaded tensor SSA value
    ptr: Value            # Source pointer SSA value
    mask: Optional[Value] = None
    other: Optional[Value] = None  # Fill value for masked-out lanes

@dataclass
class TileBinOp(IRNode):
    result: Value
    lhs: Value
    rhs: Value
    op: str   # "+", "-", "*", ...

@dataclass
class DotOp(IRNode):
    result: Value
    lhs: Value   # shape (M, K)
    rhs: Value   # shape (K, N)

@dataclass
class TileStoreOp(IRNode):
    ptr: Value            # Target pointer SSA value
    value: Value          # Tensor SSA value to store
    mask: Optional[Value] = None

@dataclass
class ProgramIdOp(IRNode):
    result: Value
    axis: int

@dataclass
class NumProgramsOp(IRNode):
    result: Value
    axis: int

@dataclass
class ZerosOp(IRNode):
    """
    A op that carries a information for tl.zeros, 
    the result field's Value entry provides the shape/dtype fully describing it.
    """
    result: Value

@dataclass
class ForOp(IRNode):
    """
    A constexpr-bounded for-loop, modeled after MLIR's scf.for: iter_args are
    the loop-carried values on entry, yielded are their values at the end of
    one body pass (visited exactly once -- the repetition is a codegen-time
    concern, not an IR-build-time one), and result_values are what code after
    the loop sees. body is only ever straight-line (no nested control flow, v1).
    """
    result_values: List[Value]
    start: Value
    stop: Value
    step: Value
    induction_var: Value
    iter_args: List[Value]
    yielded: List[Value]
    body: List[IRNode]

    @property
    def results(self) -> List[Value]:
        return list(self.result_values)

    @property
    def operands(self) -> List[Value]:
        return list(self.iter_args)


@dataclass
class IfOp(IRNode):
    """
    A statement-only conditional, modeled after MLIR's scf.if in its
    side-effecting mode (no value-merging across branches, v1): no name
    already live outside the if may be reassigned in either branch, so
    there's nothing to merge back into the outer scope and no results.
    else_body is empty when there's no `else`/`elif`.
    """
    condition: Value
    then_body: List[IRNode]
    else_body: List[IRNode]

    @property
    def results(self) -> List[Value]:
        return []

    @property
    def operands(self) -> List[Value]:
        return [self.condition]

# -----------------------------------------------------------------------------
# 5. Helper functions
# -----------------------------------------------------------------------------

def walk_ops(ir_nodes: List["IRNode"]):
    """Flattens ir_nodes depth-first, descending into ForOp/IfOp bodies --
    a given op (e.g. TileStoreOp) can live inside a loop or branch, not
    just at the top level, so any pass that needs to see every op in a
    kernel (not just its outermost statements) should walk through this."""
    for node in ir_nodes:
        yield node
        if isinstance(node, ForOp):
            yield from walk_ops(node.body)
        elif isinstance(node, IfOp):
            yield from walk_ops(node.then_body)
            yield from walk_ops(node.else_body)


def build_producer_map(ir_nodes: List["IRNode"]) -> dict:
    """Maps id(value) -> the IRNode that produced it, for every Value
    produced anywhere in ir_nodes (including nested ForOp/IfOp bodies).
    A Value absent from this map wasn't produced by any op in the IR --
    that's the signal a backward walk (see trace_to_root) uses to know
    it has reached an original argument."""
    producers: dict = {}
    for node in walk_ops(ir_nodes):
        for result in node.results:
            producers[id(result)] = node
    return producers


def trace_to_root(value: "Value", producers: dict) -> "Value":
    """Walks a derived pointer Value (e.g. a TileStoreOp.ptr) backward
    through its AddPtrOp/TileSliceViewOp chain until it reaches a Value
    with no producer in `producers` -- an original argument. Those are
    the only two ops that produce a derived pointer Value today; anything
    else landing here means a new one was added without teaching this
    walk how to step through it."""
    val = value
    while id(val) in producers:
        producer = producers[id(val)]
        if isinstance(producer, AddPtrOp):
            val = producer.ptr
        elif isinstance(producer, TileSliceViewOp):
            val = producer.source
        else:
            raise NotImplementedError(
                f"trace_to_root doesn't know how to trace through "
                f"{type(producer).__name__} -- only AddPtrOp and TileSliceViewOp "
                "produce derived pointer Values today."
            )
    return val


def unify_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
    rank = max(len(shape_a), len(shape_b))
    padded_a = (1,) * (rank - len(shape_a)) + shape_a
    padded_b = (1,) * (rank - len(shape_b)) + shape_b

    result = []
    for a, b in zip(padded_a, padded_b):
        if a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        else:
            raise NotImplementedError(f"shapes {shape_a} and {shape_b} are not broadcastable")
    return tuple(result)
