import ast
import inspect
import hashlib  
from typing import Optional, TypeVar, Callable, Generic
from mini_triton.compiler import compile_kernel

T = TypeVar("T")

class MiniJITFunction(Generic[T]):
    def __init__(self, fn: T):
        self.fn = fn
        #Parse the AST immediately upon decoration (The "JIT" phase)
        self.source_code = inspect.getsource(fn) # type: ignore
        self.tree = ast.parse(self.source_code)

        #a cache for kernels
        self.kernel_cache = {}


        
    def __getitem__(self, grid) -> Callable[..., None]:
        """
        This is triggered when the user writes: my_kernel[grid]
        We return a temporary function that remembers the grid size,
        just like the real Triton!
        """
        def launcher(*args, **kwargs):
            return self.run(grid, *args, **kwargs)
        return launcher

    def run(self, grid, *args, **kwargs):
        """
        This is where our compiler pipeline and hardware execution 
        will live.

        grid is not used yet
        """
        tensor_x, tensor_y, tensor_out, n_elements = args
        cache_key = f"{self.source_code}_{tensor_x.dtype}_{tensor_x.shape}_{n_elements}"
        hash_id = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]

        if hash_id in self.kernel_cache:
            print('kernel in cache')
            compiled_kernel = self.kernel_cache[hash_id]
        else:
            _, compiled_kernel = compile_kernel(cache_key, self.tree)
            self.kernel_cache[hash_id] = compiled_kernel
        print("-> JIT: About to call compiled extension launch function...", flush=True)
        compiled_kernel.launch(tensor_x, tensor_y, tensor_out, n_elements)
        print("-> JIT: Call completed!", flush=True)

def jit(fn: Optional[T] = None) -> MiniJITFunction[T] | Callable[[T], MiniJITFunction[T]]:
    """
    Decorator for JIT-compiling a function using the Mini-Triton compiler.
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