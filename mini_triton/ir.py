"""
mini_triton/ir.py

Defines the core typed SSA IR dataclasses for mini_triton.
Inspired by MLIR concepts (Values, Types, Operations).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any

# -----------------------------------------------------------------------------
# 1. Types & Metadata
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TileType:
    dtype: str
    shape: Tuple[int, ...] = ()
    strides: Tuple[int, ...] = ()
    offset: Union[int, "Value"] = 0
    memory_space: str = "register"
    layout: str = "row_major"

    def __post_init__(self):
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
        return type_map.get(self.dtype, self.dtype)
    
    @property
    def stride(self) -> int:
        """Returns leading dimension stride for 2D tensors (row-major default)."""
        return self.shape[1] if len(self.shape) > 1 else 1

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
class TileSliceViewOp(IRNode):
    result: Value
    source: Value
    offsets: List[Union[int, Value]]   # per-dimension start, may be dynamic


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

@dataclass
class TileAddOp(IRNode):
    result: Value         # Result tensor SSA value
    lhs: Value            # Left-hand SSA operand
    rhs: Value            # Right-hand SSA operand

@dataclass
class TileStoreOp(IRNode):
    ptr: Value            # Target pointer SSA value
    value: Value          # Tensor SSA value to store
    mask: Optional[Value] = None

