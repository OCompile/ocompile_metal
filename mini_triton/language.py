# mini_triton/language.py
"""
Stand-in for triton.language. Never actually executed — mini_triton's
compiler only walks the AST of functions that reference these names,
it doesn't call them. They exist purely so `import mini_triton.language as tl`
and annotations like `BLOCK_SIZE: tl.constexpr` succeed at Python parse time.
"""

class constexpr:
    def __init__(self, val=None):
        self.val = val


def program_id(axis):
    raise NotImplementedError("mini_triton kernels are compiled, not executed as Python")


def arange(start, end):
    raise NotImplementedError("mini_triton kernels are compiled, not executed as Python")


def load(ptr, mask=None):
    raise NotImplementedError("mini_triton kernels are compiled, not executed as Python")


def store(ptr, value, mask=None):
    raise NotImplementedError("mini_triton kernels are compiled, not executed as Python")


def sum(x, axis=None):
    raise NotImplementedError("mini_triton kernels are compiled, not executed as Python")


def zeros(shape, dtype):
    raise NotImplementedError("mini_triton kernels are compiled, not executed as Python")
