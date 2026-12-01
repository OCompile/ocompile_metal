# ocompile_metal/signature.py
import ast
from dataclasses import dataclass
import torch
from ocompile_metal.ir import TileType, Value, IRNode, TileStoreOp, walk_ops, build_producer_map, trace_to_root

DTYPE_MAP = {
    torch.float32: "float",
    torch.float16: "half",
    torch.int32: "int",
    torch.int64: "long",
    torch.int8: "char",
    torch.bool: "bool",
}

TORCH_DTYPE_TO_TILE_DTYPE = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.int8: "int8",
    torch.bool: "bool",
}

@dataclass
class ArgSpec:
    name: str
    kind: str          # "pointer" | "scalar_int" | "scalar_float" | "scalar_bool"
    dtype: torch.dtype
    index: int         # Buffer slot in MSL: [[ buffer(index) ]]
    writable: bool = False  # Set by mark_writable_pointers() once the IR exists.

    @property
    def msl_type(self) -> str:
        return DTYPE_MAP.get(self.dtype, "float")

    @property
    def msl_decl(self) -> str:
        """Emits the full MSL variable declaration for this parameter."""
        base = self.msl_type

        if self.kind == "pointer":
            # `writable` is set by mark_writable_pointers() by tracing the IR's
            # TileStoreOps back to their root argument -- the real signal for
            # writability. The "out" in name check is a temporary fallback for
            # callers (jit.py) that don't build IR and so never call that pass;
            # it only ever adds writability back, never removes what tracing found.
            if self.writable or "out" in self.name:
                return f"device {base}*"
            return f"device const {base}*"

        elif self.kind == "scalar_int":
            return f"device const int&"
        elif self.kind == "scalar_float":
            return f"device const float&"
        elif self.kind == "scalar_bool":
            return f"device const bool&"
        else:
            raise ValueError(f"Unknown ArgSpec kind: {self.kind}")


def get_kernel_param_types(fn_def: ast.FunctionDef) -> tuple[list[str], list[str]]:
    runtime_arg_names = []
    constexpr_arg_names = []

    for a in fn_def.args.args:
        is_constexpr = False
        
        # 1. Check for explicit AST type annotation (: tl.constexpr)
        if a.annotation is not None:
            if isinstance(a.annotation, ast.Attribute) and a.annotation.attr == "constexpr":
                is_constexpr = True
            elif isinstance(a.annotation, ast.Name) and a.annotation.id == "constexpr":
                is_constexpr = True
        
        if is_constexpr:
            constexpr_arg_names.append(a.arg)
        else:
            runtime_arg_names.append(a.arg)

    return runtime_arg_names, constexpr_arg_names


def _check_host_tensor(name: str, val: torch.Tensor) -> None:
    """Rejects a tensor whose storage isn't host memory.

    generate_objc_harness binds every pointer argument by handing
    `tensor.data_ptr()` to newBufferWithBytesNoCopy -- it borrows the
    tensor's own allocation rather than allocating a device buffer and
    copying into it. That call adopts a CPU virtual address; an MPS tensor's
    data_ptr() isn't one, and Objective-C dereferenced it and took the
    process down with SIGSEGV, no Python traceback (GitHub issue #58).
    Nothing downstream looks at `.device`, so this is the last point that can
    say anything useful.

    Deliberately not silently copying to CPU: that's an H2D/D2H round trip
    per launch hidden inside every benchmark number, and since output tensors
    are written in place through the borrowed allocation, it would need
    copying back as well to preserve what callers already rely on. The caller
    can write `.cpu()` and see the cost.
    """
    if val.device.type != "cpu":
        raise ValueError(
            f"argument '{name}' is on device '{val.device}'; ocompile_metal kernels "
            f"read and write the tensor's own host memory directly (the generated "
            f"harness wraps data_ptr() with newBufferWithBytesNoCopy), so tensor "
            f"arguments must be CPU tensors. Pass '{name}.cpu()' -- results are "
            f"written back into the CPU tensor in place."
        )


def build_signature(
    runtime_arg_names: list[str],
    runtime_values: tuple
) -> list[ArgSpec]:
    """
    Builds ArgSpec metadata exclusively for runtime parameters.
    """
    if len(runtime_arg_names) != len(runtime_values):
        raise ValueError(
            f"Runtime argument count mismatch: Expected {len(runtime_arg_names)} "
            f"runtime arguments ({runtime_arg_names}), but received {len(runtime_values)} values."
        )

    specs = []
    for i, (name, val) in enumerate(zip(runtime_arg_names, runtime_values, strict=True)):
        if isinstance(val, torch.Tensor) and val.ndim == 0:
            val = val.item()

        if isinstance(val, torch.Tensor):
            _check_host_tensor(name, val)
            kind = "pointer"
            dtype = val.dtype
        elif isinstance(val, bool):
            kind = "scalar_bool"
            dtype = torch.bool
        elif isinstance(val, int):
            kind = "scalar_int"
            dtype = torch.int32
        elif isinstance(val, float):
            kind = "scalar_float"
            dtype = torch.float32
        else:
            raise NotImplementedError(
                f"Unsupported runtime argument type for '{name}': {type(val)}"
            )

        specs.append(ArgSpec(name=name, kind=kind, dtype=dtype, index=i))

    return specs



def generate_msl_signature(specs: list[ArgSpec]) -> str:
    lines = []
    for spec in specs:
        lines.append(f"    {spec.msl_decl} {spec.name} [[buffer({spec.index})]],")
        
    # Append thread indexing intrinsics
    lines.append("    uint3 threadgroup_position_in_grid  [[threadgroup_position_in_grid]],")
    lines.append("    uint thread_index_in_threadgroup    [[thread_index_in_threadgroup]],")
    lines.append("    uint simd_lane                     [[thread_index_in_simdgroup]],")
    lines.append("    uint simd_group                    [[simdgroup_index_in_threadgroup]]")
    return "\n".join(lines)


def build_tile_signature(
    runtime_arg_names: list[str],
    runtime_values: tuple,
    constexpr_arg_names: list[str],
    constexpr_values: dict,
) -> dict[str, Value]:
    """
    TileType-native replacement for signature.build_signature(). Same
    call-time classification (isinstance checks on the actual argument
    values), but the output is IR-native (Value/TileType) instead of the
    MSL-ABI-flavored ArgSpec -- no buffer index, no msl_decl string here.
    Those are lowering concerns, derived later from argument position when
    something actually emits MSL from the IR.

    Returns the full initial symbol table for IRBuilder: both runtime
    (pointer/scalar) and constexpr entries.
    """
    if len(runtime_arg_names) != len(runtime_values):
        raise ValueError(
            f"Runtime argument count mismatch: expected {len(runtime_arg_names)}, "
            f"got {len(runtime_values)}"
        )

    values: dict[str, Value] = {}
    for name, val in zip(runtime_arg_names, runtime_values, strict=True):
        if isinstance(val, torch.Tensor) and val.ndim == 0:
            val = val.item()
        if isinstance(val, torch.Tensor):
            tile_type = TileType(
                dtype=TORCH_DTYPE_TO_TILE_DTYPE[val.dtype],
                shape=tuple(val.shape),
                memory_space="device",
            )
        elif isinstance(val, bool):
            tile_type = TileType(dtype="bool", shape=())
        elif isinstance(val, int):
            tile_type = TileType(dtype="int32", shape=())
        elif isinstance(val, float):
            tile_type = TileType(dtype="float32", shape=())
        else:
            raise NotImplementedError(f"Unsupported runtime argument type for '{name}': {type(val)}")

        values[name] = Value(name=f"%{name}", type=tile_type)

    for name in constexpr_arg_names:
        if name not in constexpr_values:
            raise ValueError(f"Missing value for constexpr argument '{name}'")
        val = constexpr_values[name]
        if isinstance(val, bool):
            dtype = "bool"
        elif isinstance(val, int):
            dtype = "int32"
        elif isinstance(val, float):
            dtype = "float32"
        else:
            raise NotImplementedError(f"Unsupported constexpr type for '{name}': {type(val)}")

        values[name] = Value(
            name=str(val),
            type=TileType(dtype=dtype),
            is_constexpr=True,
            constant_val=val,
        )

    return values


def mark_writable_pointers(arg_specs: list[ArgSpec], ir_nodes: list[IRNode]) -> None:
    """Determines pointer writability from the IR instead of guessing from
    the argument name: any TileStoreOp.ptr is traced back through its
    AddPtrOp/TileSliceViewOp chain to the original argument Value it derives
    from, and that argument's ArgSpec is marked writable. Mutates arg_specs
    in place, since ArgSpecs are built before the IR exists (see
    build_signature) -- this is the pass that threads IR information
    backward into them once it's available.
    """
    producers = build_producer_map(ir_nodes)
    store_ptrs = [node.ptr for node in walk_ops(ir_nodes) if isinstance(node, TileStoreOp)]
    arg_specs_by_name = {spec.name: spec for spec in arg_specs}

    for ptr in store_ptrs:
        root_name = trace_to_root(ptr, producers).name.lstrip("%")
        spec = arg_specs_by_name.get(root_name)
        if spec is not None:
            spec.writable = True