# ocompile_metal/jit.py
"""
IR-backed @jit: build_tile_signature -> IRBuilder -> mark_writable_pointers
-> MSLLowering (ocompile_metal/msl_lowering.py). An earlier AST-direct path
(straight to an MSLVisitor, no IR) existed alongside this one for a while
as a reference during the rewrite; it was never kept in sync with
correctness fixes landing here and was removed once this path covered
every kernel it did.
"""
import ast
import inspect
import hashlib
import torch
from typing import Optional, TypeVar, Callable, Generic
from ocompile_metal.compiler import IRBuilder, compile_kernel, generate_objc_harness, resolve_num_threads
from ocompile_metal.msl_lowering import generate_msl
from ocompile_metal.signature import get_kernel_param_types, build_signature, build_tile_signature, mark_writable_pointers

T = TypeVar("T")

class MiniJITFunction(Generic[T]):
    def __init__(self, fn: T):
        self.fn = fn
        # Parse the AST immediately upon decoration (the "JIT" phase)
        self.source_code = inspect.getsource(fn)  # type: ignore
        self.tree = ast.parse(self.source_code)
        self.fn_def = self.tree.body[0]

        # Parse runtime vs constexpr arg names from AST
        self.runtime_names, self.constexpr_names = get_kernel_param_types(self.fn_def)
        self.all_param_names = [a.arg for a in self.fn_def.args.args]
        self.kernel_cache = {}
        # hash_id -> names of pointer args the kernel stores to. Recorded at
        # compile time (mark_writable_pointers only runs on a cache miss) so
        # the contiguity check below can run on every launch, including hits.
        self.writable_args = {}

    def __getitem__(self, grid) -> Callable[..., None]:
        """
        This is triggered when the user writes: my_kernel[grid]
        We return a temporary function that remembers the grid size similar to Triton
        """
        def launcher(*args, **kwargs):
            return self.run(grid, *args, **kwargs)
        return launcher

    def run(self, grid, *args, **kwargs):
        num_warps = kwargs.pop("num_warps", None)

        # 1. Map incoming *args and **kwargs to all named parameters
        bound_args = {}
        for name, val in zip(self.all_param_names[:len(args)], args):
            bound_args[name] = val
        bound_args.update(kwargs)

        # 2. Split values into runtime inputs vs constexpr values
        runtime_values = tuple(bound_args[name] for name in self.runtime_names)
        constexpr_values = {name: bound_args[name] for name in self.constexpr_names if name in bound_args}

        # 3. Build ArgSpecs ONLY for runtime parameters
        arg_specs = build_signature(self.runtime_names, runtime_values)

        # 4. Include constexpr values in Cache Key (Exclude tensor shapes to allow reuse across sequence lengths)
        cache_parts = [self.source_code]
        for spec, val in zip(arg_specs, runtime_values):
            if spec.kind == "pointer":
                cache_parts.append(f"{spec.name}:ptr:{val.dtype}")
            else:
                cache_parts.append(f"{spec.name}:{spec.kind}")

        for k, v in sorted(constexpr_values.items()):
            cache_parts.append(f"constexpr:{k}={v}")
        num_threads = resolve_num_threads(constexpr_values, num_warps)
        cache_parts.append(f"num_threads={num_threads}")

        cache_key = "_".join(cache_parts)
        hash_id = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]

        # 5. Fetch or Compile -- via IRBuilder -> mark_writable_pointers -> MSLLowering
        if hash_id not in self.kernel_cache:
            initial_symbol_table = build_tile_signature(
                self.runtime_names, runtime_values, self.constexpr_names, constexpr_values
            )
            ir_nodes = IRBuilder(self.fn, initial_symbol_table, num_threads).build()
            mark_writable_pointers(arg_specs, ir_nodes)

            msl_code = generate_msl(ir_nodes, arg_specs, num_threads, kernel_name=self.fn.__name__)
            cpp_source = generate_objc_harness(msl_code, arg_specs, num_threads, kernel_name=self.fn.__name__)
            compiled_kernel = compile_kernel(cpp_source, kernel_name=self.fn.__name__)
            self.kernel_cache[hash_id] = compiled_kernel
            self.writable_args[hash_id] = frozenset(
                spec.name for spec in arg_specs if spec.kind == "pointer" and spec.writable
            )

        # The harness wraps each pointer arg in `.contiguous()`. For a
        # non-contiguous tensor that is a copy, so a kernel writing through
        # it would update the copy and leave the caller's tensor untouched,
        # with no error. Strides aren't part of the cache key, so this has
        # to be checked on every launch, not only on compile.
        for name, val in zip(self.runtime_names, runtime_values):
            if (
                name in self.writable_args[hash_id]
                and isinstance(val, torch.Tensor)
                and not val.is_contiguous()
            ):
                raise ValueError(
                    f"argument '{name}' is written by the kernel but is not contiguous "
                    f"(strides {tuple(val.stride())} for shape {tuple(val.shape)}); the "
                    f"launch would write into a temporary copy and leave '{name}' "
                    f"unchanged. Pass a contiguous tensor, e.g. allocate it with "
                    f"torch.empty_like(...) or call '{name}.contiguous()' and copy the "
                    f"result back yourself."
                )

        # 6. Normalize Grid & Launch
        grid_dims = grid(constexpr_values) if callable(grid) else grid
        if isinstance(grid_dims, int):
            grid_dims = (grid_dims, 1, 1)
        elif len(grid_dims) == 1:
            grid_dims = (grid_dims[0], 1, 1)
        elif len(grid_dims) == 2:
            grid_dims = (grid_dims[0], grid_dims[1], 1)

        # Prepare arguments for PyBind11 C++ launch function
        prepared_runtime_args = []
        for val in runtime_values:
            if isinstance(val, torch.Tensor):
                if val.ndim == 0:
                    prepared_runtime_args.append(val.item())
                else:
                    prepared_runtime_args.append(val)
            else:
                prepared_runtime_args.append(val)

        # Launch Metal C++ extension kernel
        self.kernel_cache[hash_id].launch(
            *prepared_runtime_args,
            int(grid_dims[0]),
            int(grid_dims[1]),
            int(grid_dims[2])
        )

def jit(fn: Optional[T] = None) -> MiniJITFunction[T] | Callable[[T], MiniJITFunction[T]]:
    """
    Decorator for JIT-compiling a function using the ocompile_metal compiler.
    """
    def decorator(func: T) -> MiniJITFunction[T]:
        assert callable(func)
        return MiniJITFunction(func)

    # If called without parentheses: @jit
    if fn is not None:
        return decorator(fn)
    # If called with parentheses: @jit()
    else:
        return decorator
