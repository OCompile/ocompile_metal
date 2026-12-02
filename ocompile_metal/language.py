# ocompile_metal/language.py
"""
Stand-in for triton.language. Never actually executed — ocompile_metal's
compiler only walks the AST of functions that reference these names,
it doesn't call them. They exist purely so `import ocompile_metal.language as tl`
and annotations like `BLOCK_SIZE: tl.constexpr` succeed at Python parse time.
"""

class constexpr:
    def __init__(self, val=None):
        self.val = val

def arange(start, end):
    raise NotImplementedError("ocompile_metal kernels are compiled, not executed as Python")

def program_id(axis):
    raise NotImplementedError("ocompile_metal kernels are compiled, not executed as Python")

def load(ptr, mask=None):
    raise NotImplementedError("ocompile_metal kernels are compiled, not executed as Python")


def store(ptr, value, mask=None):
    raise NotImplementedError("ocompile_metal kernels are compiled, not executed as Python")


def sum(x, axis=None):
    raise NotImplementedError("ocompile_metal kernels are compiled, not executed as Python")

def zeros(shape, dtype):
     raise NotImplementedError("ocompile_metal kernels are compiled, not executed as Python")
