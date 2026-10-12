"""
mini_triton/ir.py

Defines the core typed SSA IR dataclasses for mini_triton.
Inspired by MLIR concepts (Values, Types, Operations).
"""

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any, Union, Literal

# -----------------------------------------------------------------------------
# 1. Types & Metadata
# -----------------------------------------------------------------------------

SUPPORTED_DTYPES = frozenset({"float32", "float16", "int32", "int64", "int8", "bool"})

@dataclass(frozen=True)
class TileType:
    dtype: str
    shape: Tuple[int, ...] = ()
    strides: Tuple[int, ...] = ()
    offset: Union[int, "Value"] = 0
    memory_space: str = "register"
    layout: str = "row_major"

    def __post_init__(self):
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")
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
class TileLoadOp(IRNode):
    result: Value         # Loaded tensor SSA value
    ptr: Value            # Source pointer SSA value
    mask: Optional[Value] = None
    other: Optional[float] = None  # Value for masked-out lanes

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


# -----------------------------------------------------------------------------
# 5. Helper functions
# -----------------------------------------------------------------------------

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
