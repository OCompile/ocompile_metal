# ocompile_metal/language.py
"""
Kernel-source vocabulary for ocompile_metal. Never actually executed --
the compiler only walks the AST of functions that reference these names,
it doesn't call them. They exist purely so `import ocompile_metal.language
as ocm` and annotations like `BLOCK_SIZE: ocm.constexpr` succeed at Python
parse time.

The call shapes below (arange, load/store with mask=, sum/max, zeros, dot)
were ported from Triton's own `tl.*` while building this project's lowering
logic against a known-good reference. Most still describe exactly what they
do here. Where the execution model has since diverged from Triton's --
most importantly, every thread owns exactly one output element rather than
a per-program register tile, and reductions stay within a single
threadgroup -- that's recorded in the top-level README's known-limitations
section, not in a different name here. `dot` is the one name worth reading
that section for before relying on it: it lowers to a scalar multiply-add
loop, not simdgroup_matrix.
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
