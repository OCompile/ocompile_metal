import ast
import inspect
from typing import Optional, TypeVar, Callable, Generic

T = TypeVar("T")

class MiniJITFunction(Generic[T]):
    def __init__(self, fn: T):
        self.fn = fn
        # 1. Parse the AST immediately upon decoration (The "JIT" phase)
        source_code = inspect.getsource(fn) # type: ignore
        self.tree = ast.parse(source_code)
        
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
        will live
        """
        pass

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