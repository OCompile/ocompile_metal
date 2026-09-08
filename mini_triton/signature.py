# mini_triton/signature.py
import ast
from dataclasses import dataclass
import torch

DTYPE_MAP = {
    torch.float32: "float",
    torch.float16: "half",
    torch.int32: "int",
    torch.int64: "long",
    torch.int8: "char",
    torch.bool: "bool",
}

@dataclass
class ArgSpec:
    name: str
    kind: str          # "pointer" | "scalar_int" | "scalar_float" | "scalar_bool"
    dtype: torch.dtype
    index: int         # Buffer slot in MSL: [[ buffer(index) ]]

    @property
    def msl_type(self) -> str:
        return DTYPE_MAP.get(self.dtype, "float")

    @property
    def msl_decl(self) -> str:
        """Emits the full MSL variable declaration for this parameter."""
        base = self.msl_type
        
        if self.kind == "pointer":
            # Check if parameter name implies output (or default to mutable device pointer)
            # Alternatively, treat all pointer arguments as `device <type>*` or `device const <type>*`
            if "out" in self.name:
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
        
        # 2. Fallback heuristic: Treat ALL_CAPS parameter names as constexpr
        elif a.arg.isupper():
            is_constexpr = True

        if is_constexpr:
            constexpr_arg_names.append(a.arg)
        else:
            runtime_arg_names.append(a.arg)

    return runtime_arg_names, constexpr_arg_names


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